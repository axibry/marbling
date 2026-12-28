import type { GpuContext } from '../gpu/context';
import { StorageBuffer, UniformBuffer } from '../gpu/bufferPool';
import { ComputeKernel } from '../gpu/compute';
import type { MacGrid } from './grid';
import type { BoundaryMode } from './types';
import { boundaryModeToInt } from './types';
import multigridWgsl from './shaders/multigrid.wgsl?raw';
import cgOpsWgsl from './shaders/cg_ops.wgsl?raw';

const CG_WG_SIZE = 256;

interface LevelUniformPair {
  red: UniformBuffer;
  black: UniformBuffer;
}

/**
 * GPU-resident Geometric Multigrid V-cycle + MGPCG Poisson solver on a 2D MAC grid.
 * Pre-allocates static per-level/per-parity uniforms so an entire MGPCG solve encodes
 * into a single GPUCommandEncoder with zero CPU-GPU sync stalls.
 */
export class MultigridSolver {
  private readonly gpu: GpuContext;
  private readonly grid: MacGrid;

  private readonly mgKernels: Record<
    | 'build_fine_faces'
    | 'restrict_solid_and_faces'
    | 'rbgs_smooth'
    | 'compute_residual'
    | 'apply_A'
    | 'restrict_residual'
    | 'prolong_add'
    | 'zero_mean_coarse',
    ComputeKernel
  >;
  private readonly cgKernels: Record<
    'cg_dot_reduce' | 'cg_finalize_dot' | 'cg_axpy_x' | 'cg_axpy_r' | 'cg_update_p',
    ComputeKernel
  >;

  private readonly levelUniforms: LevelUniformPair[];
  private readonly cgVecUniform: UniformBuffer;
  private readonly cgFinalizeUniforms: [UniformBuffer, UniformBuffer, UniformBuffer];
  private readonly cgPartial: StorageBuffer;
  private readonly cgScalars: StorageBuffer;

  private bcX: BoundaryMode = 'periodic';
  private bcY: BoundaryMode = 'periodic';
  private solidDirty = true;

  private constructor(
    gpu: GpuContext,
    grid: MacGrid,
    mgKernels: MultigridSolver['mgKernels'],
    cgKernels: MultigridSolver['cgKernels'],
  ) {
    this.gpu = gpu;
    this.grid = grid;
    this.mgKernels = mgKernels;
    this.cgKernels = cgKernels;

    this.levelUniforms = grid.levels.map((lvl) => ({
      red: new UniformBuffer(gpu, `mg:u:L${lvl.level}:red`, 32),
      black: new UniformBuffer(gpu, `mg:u:L${lvl.level}:black`, 32),
    }));

    const cellCount = grid.n * grid.n;
    const dotGroups = Math.ceil(cellCount / CG_WG_SIZE);
    this.cgPartial = new StorageBuffer(gpu, `cg:partial:${grid.n}`, dotGroups, 4);
    this.cgScalars = new StorageBuffer(gpu, `cg:scalars:${grid.n}`, 8, 4);

    this.cgVecUniform = new UniformBuffer(gpu, 'cg:u:vec', 16);
    this.cgVecUniform.write(new Uint32Array([cellCount, 0, 0, 0]));

    this.cgFinalizeUniforms = [
      new UniformBuffer(gpu, 'cg:u:fin0', 16),
      new UniformBuffer(gpu, 'cg:u:fin1', 16),
      new UniformBuffer(gpu, 'cg:u:fin2', 16),
    ];
    for (let mode = 0; mode < 3; mode++) {
      this.cgFinalizeUniforms[mode].write(new Uint32Array([dotGroups, mode, 0, 0]));
    }

    this.writeLevelUniforms();
  }

  static async create(gpu: GpuContext, grid: MacGrid): Promise<MultigridSolver> {
    const [mgKernels, cgKernels] = await Promise.all([
      ComputeKernel.createMany(gpu, 'multigrid.wgsl', multigridWgsl, [
        'build_fine_faces',
        'restrict_solid_and_faces',
        'rbgs_smooth',
        'compute_residual',
        'apply_A',
        'restrict_residual',
        'prolong_add',
        'zero_mean_coarse',
      ] as const),
      ComputeKernel.createMany(gpu, 'cg_ops.wgsl', cgOpsWgsl, [
        'cg_dot_reduce',
        'cg_finalize_dot',
        'cg_axpy_x',
        'cg_axpy_r',
        'cg_update_p',
      ] as const),
    ]);
    return new MultigridSolver(gpu, grid, mgKernels, cgKernels);
  }

  setBoundaryModes(bcX: BoundaryMode, bcY: BoundaryMode): void {
    if (this.bcX === bcX && this.bcY === bcY) return;
    this.bcX = bcX;
    this.bcY = bcY;
    this.writeLevelUniforms();
    // Boundary modes govern domain-edge face apertures (periodic / walled / Dirichlet outflow)
    this.solidDirty = true;
  }

  markSolidDirty(): void {
    this.solidDirty = true;
  }

  private writeLevelUniforms(): void {
    const bx = boundaryModeToInt(this.bcX);
    const by = boundaryModeToInt(this.bcY);
    for (let l = 0; l < this.grid.levels.length; l++) {
      const n = this.grid.levels[l].n;
      const coarseN = Math.max(1, n >> 1);
      this.levelUniforms[l].red.write(new Uint32Array([n, bx, by, 0, coarseN, 0, 0, 0]));
      this.levelUniforms[l].black.write(new Uint32Array([n, bx, by, 1, coarseN, 0, 0, 0]));
    }
  }

  private encodeSolidPyramid(encoder: GPUCommandEncoder): void {
    if (!this.solidDirty) return;
    const pass = encoder.beginComputePass({ label: 'mg:solid-and-faces' });
    const lvl0 = this.grid.levels[0];
    this.mgKernels.build_fine_faces.dispatch2D(
      pass,
      [this.levelUniforms[0].red, null, null, null, null, lvl0.solid, null, lvl0.face],
      lvl0.n,
      lvl0.n,
    );
    for (let l = 0; l < this.grid.levels.length - 1; l++) {
      const fine = this.grid.levels[l];
      const coarse = this.grid.levels[l + 1];
      this.mgKernels.restrict_solid_and_faces.dispatch2D(
        pass,
        [this.levelUniforms[l].red, null, null, null, coarse.solid, fine.solid, fine.face, coarse.face],
        coarse.n,
        coarse.n,
      );
    }
    pass.end();
    this.solidDirty = false;
  }

  private encodeVCycle(
    encoder: GPUCommandEncoder,
    rhsSrc: StorageBuffer,
    zDst: StorageBuffer,
    preSmooth: number,
    postSmooth: number,
    coarseIters: number,
  ): void {
    const levels = this.grid.levels;
    const last = levels.length - 1;
    const hasNullspace = this.bcX !== 'inflow' && this.bcY !== 'inflow';

    levels[0].b.copyFrom(encoder, rhsSrc);
    levels[0].x.clear(encoder);

    // Downstroke
    for (let l = 0; l < last; l++) {
      const lvl = levels[l];
      const next = levels[l + 1];
      const uPair = this.levelUniforms[l];

      const pass = encoder.beginComputePass({ label: `mg:down:L${l}` });
      for (let s = 0; s < preSmooth; s++) {
        this.mgKernels.rbgs_smooth.dispatch2D(
          pass,
          [uPair.red, lvl.x, null, lvl.b, null, lvl.solid, lvl.face],
          lvl.n,
          lvl.n,
        );
        this.mgKernels.rbgs_smooth.dispatch2D(
          pass,
          [uPair.black, lvl.x, null, lvl.b, null, lvl.solid, lvl.face],
          lvl.n,
          lvl.n,
        );
      }

      this.mgKernels.compute_residual.dispatch2D(
        pass,
        [uPair.red, null, lvl.x, lvl.b, lvl.r, lvl.solid, lvl.face],
        lvl.n,
        lvl.n,
      );

      this.mgKernels.restrict_residual.dispatch2D(
        pass,
        [uPair.red, null, lvl.r, null, next.b, lvl.solid, lvl.face, null, next.solid],
        next.n,
        next.n,
      );
      pass.end();

      next.x.clear(encoder);
    }

    // Coarsest solve (symmetric Red->Black then Black->Red, with symmetric zero-mean projection)
    {
      const lvl = levels[last];
      const uPair = this.levelUniforms[last];
      const half = Math.max(2, Math.ceil(coarseIters / 2));
      const pass = encoder.beginComputePass({ label: `mg:coarse:L${last}` });
      if (hasNullspace) {
        this.mgKernels.zero_mean_coarse.dispatch1D(
          pass,
          [uPair.red, lvl.b, null, null, null, lvl.solid],
          1,
          1,
        );
      }
      for (let s = 0; s < half; s++) {
        this.mgKernels.rbgs_smooth.dispatch2D(
          pass,
          [uPair.red, lvl.x, null, lvl.b, null, lvl.solid, lvl.face],
          lvl.n,
          lvl.n,
        );
        this.mgKernels.rbgs_smooth.dispatch2D(
          pass,
          [uPair.black, lvl.x, null, lvl.b, null, lvl.solid, lvl.face],
          lvl.n,
          lvl.n,
        );
      }
      for (let s = 0; s < half; s++) {
        this.mgKernels.rbgs_smooth.dispatch2D(
          pass,
          [uPair.black, lvl.x, null, lvl.b, null, lvl.solid, lvl.face],
          lvl.n,
          lvl.n,
        );
        this.mgKernels.rbgs_smooth.dispatch2D(
          pass,
          [uPair.red, lvl.x, null, lvl.b, null, lvl.solid, lvl.face],
          lvl.n,
          lvl.n,
        );
      }
      if (hasNullspace) {
        this.mgKernels.zero_mean_coarse.dispatch1D(
          pass,
          [uPair.red, lvl.x, null, null, null, lvl.solid],
          1,
          1,
        );
      }
      pass.end();
    }

    // Upstroke (exact reverse RBGS parity for symmetry)
    for (let l = last - 1; l >= 0; l--) {
      const lvl = levels[l];
      const child = levels[l + 1];
      const uPair = this.levelUniforms[l];

      const pass = encoder.beginComputePass({ label: `mg:up:L${l}` });
      this.mgKernels.prolong_add.dispatch2D(
        pass,
        [uPair.red, lvl.x, null, child.x, null, lvl.solid, lvl.face, null, child.solid],
        lvl.n,
        lvl.n,
      );

      for (let s = 0; s < postSmooth; s++) {
        this.mgKernels.rbgs_smooth.dispatch2D(
          pass,
          [uPair.black, lvl.x, null, lvl.b, null, lvl.solid, lvl.face],
          lvl.n,
          lvl.n,
        );
        this.mgKernels.rbgs_smooth.dispatch2D(
          pass,
          [uPair.red, lvl.x, null, lvl.b, null, lvl.solid, lvl.face],
          lvl.n,
          lvl.n,
        );
      }
      pass.end();
    }

    zDst.copyFrom(encoder, levels[0].x);
  }

  private encodeDot(
    encoder: GPUCommandEncoder,
    vecA: StorageBuffer,
    vecB: StorageBuffer,
    mode: 0 | 1 | 2,
  ): void {
    const count = this.grid.n * this.grid.n;
    const pass = encoder.beginComputePass({ label: `cg:dot:m${mode}` });
    this.cgKernels.cg_dot_reduce.dispatch1D(
      pass,
      [this.cgVecUniform, vecA, vecB, this.cgPartial],
      count,
      CG_WG_SIZE,
    );
    this.cgKernels.cg_finalize_dot.dispatch1D(
      pass,
      [this.cgFinalizeUniforms[mode], this.cgPartial, null, this.cgScalars],
      CG_WG_SIZE,
      CG_WG_SIZE,
    );
    pass.end();
  }

  /**
   * Solves A * grid.p = grid.rhs using MGPCG (or a single V-cycle if iters <= 0).
   */
  encodeSolve(
    encoder: GPUCommandEncoder,
    iters: number,
    preSmooth: number,
    postSmooth: number,
    coarseIters: number,
  ): void {
    this.encodeSolidPyramid(encoder);

    const n = this.grid.n;
    const count = n * n;
    const lvl0 = this.grid.levels[0];

    if (iters <= 0) {
      this.encodeVCycle(encoder, this.grid.rhs, this.grid.p, preSmooth, postSmooth, coarseIters);
      return;
    }

    // x = 0, r = b
    this.grid.p.clear(encoder);
    this.grid.cgR.copyFrom(encoder, this.grid.rhs);

    // z = M^-1 r, p_cg = z
    this.encodeVCycle(encoder, this.grid.cgR, this.grid.cgZ, preSmooth, postSmooth, coarseIters);
    this.grid.cgP.copyFrom(encoder, this.grid.cgZ);

    // rho = dot(r, z)
    this.encodeDot(encoder, this.grid.cgR, this.grid.cgZ, 0);

    for (let k = 0; k < iters; k++) {
      // Ap = A * p_cg
      {
        const pass = encoder.beginComputePass({ label: `cg:applyA:${k}` });
        this.mgKernels.apply_A.dispatch2D(
          pass,
          [this.levelUniforms[0].red, null, this.grid.cgP, null, this.grid.cgAp, lvl0.solid, lvl0.face],
          n,
          n,
        );
        pass.end();
      }

      // sigma = dot(p_cg, Ap), alpha = rho / sigma
      this.encodeDot(encoder, this.grid.cgP, this.grid.cgAp, 1);

      // x += alpha * p_cg, r -= alpha * Ap
      {
        const pass = encoder.beginComputePass({ label: `cg:axpy:${k}` });
        this.cgKernels.cg_axpy_x.dispatch1D(
          pass,
          [this.cgVecUniform, this.grid.cgP, this.cgScalars, this.grid.p],
          count,
          CG_WG_SIZE,
        );
        this.cgKernels.cg_axpy_r.dispatch1D(
          pass,
          [this.cgVecUniform, this.grid.cgAp, this.cgScalars, this.grid.cgR],
          count,
          CG_WG_SIZE,
        );
        pass.end();
      }

      if (k + 1 < iters) {
        // z = M^-1 r
        this.encodeVCycle(encoder, this.grid.cgR, this.grid.cgZ, preSmooth, postSmooth, coarseIters);
        // rhoNew = dot(r, z), beta = rhoNew / rho
        this.encodeDot(encoder, this.grid.cgR, this.grid.cgZ, 2);
        // p_cg = z + beta * p_cg
        const pass = encoder.beginComputePass({ label: `cg:updateP:${k}` });
        this.cgKernels.cg_update_p.dispatch1D(
          pass,
          [this.cgVecUniform, this.grid.cgZ, this.cgScalars, this.grid.cgP],
          count,
          CG_WG_SIZE,
        );
        pass.end();
      }
    }
  }

  destroy(): void {
    for (const pair of this.levelUniforms) {
      pair.red.destroy();
      pair.black.destroy();
    }
    this.cgVecUniform.destroy();
    for (const u of this.cgFinalizeUniforms) {
      u.destroy();
    }
    this.cgPartial.destroy();
    this.cgScalars.destroy();
    void this.gpu;
  }
}
