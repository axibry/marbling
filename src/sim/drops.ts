import type { GpuContext } from '../gpu/context';
import { StorageBuffer, UniformBuffer } from '../gpu/bufferPool';
import { ComputeKernel } from '../gpu/compute';
import type { MacGrid } from './grid';
import type { MultigridSolver } from './multigrid';
import type { FlowMapSystem } from './flowMap';
import { computeAnalyticDropBandRows, type PlannedDrop } from './dropMath';
import { boundaryModeToInt, type SimConfig, type SimRes } from './types';
import dropsWgsl from './shaders/drops.wgsl?raw';

const MAX_BATCH_DROPS = 64;
const ANALYTIC_BATCH_BYTES = 32 + MAX_BATCH_DROPS * 32; // 2080 bytes
const PHYSICS_DROP_BYTES = 64;

/**
 * Manages Milestone 3 ink drop pipelines:
 * - Fast batched analytic Jaffer drops (Strang-split finite-tray contraction, up to 64 drops/pass)
 * - Physics-driven divergent-Poisson drops (div(u) = s - c solved via MGPCG + 16-substep RK4
 *   compressible-flow-map conservative thickness transport + live GPU surface-pressure Pi(H))
 */
export class DropSystem {
  private readonly gpu: GpuContext;

  private readonly kernels: Record<
    | 'apply_analytic_drops'
    | 'measure_local_thickness'
    | 'stamp_drop_source'
    | 'finalize_drop_norm'
    | 'normalize_drop_rhs'
    | 'drop_grad_p_u'
    | 'drop_grad_p_v'
    | 'drop_compute_div'
    | 'apply_physics_drop',
    ComputeKernel
  >;

  private dropField: StorageBuffer;
  private partials: StorageBuffer;
  private savedP: StorageBuffer;
  private readonly dropNorm: StorageBuffer;

  private readonly batchUniform: UniformBuffer;
  private readonly batchData = new ArrayBuffer(ANALYTIC_BATCH_BYTES);
  private readonly batchU32 = new Uint32Array(this.batchData);
  private readonly batchI32 = new Int32Array(this.batchData);
  private readonly batchF32 = new Float32Array(this.batchData);

  private readonly physUniform: UniformBuffer;
  private readonly physData = new ArrayBuffer(PHYSICS_DROP_BYTES);
  private readonly physU32 = new Uint32Array(this.physData);
  private readonly physI32 = new Int32Array(this.physData);
  private readonly physF32 = new Float32Array(this.physData);

  private constructor(gpu: GpuContext, simRes: SimRes, kernels: DropSystem['kernels']) {
    this.gpu = gpu;
    this.kernels = kernels;

    const bufs = this.allocateSimBuffers(simRes);
    this.dropField = bufs.dropField;
    this.partials = bufs.partials;
    this.savedP = bufs.savedP;
    this.dropNorm = new StorageBuffer(gpu, 'drops:normState', 8, 4);
    this.batchUniform = new UniformBuffer(gpu, 'drops:analyticBatch', ANALYTIC_BATCH_BYTES);
    this.physUniform = new UniformBuffer(gpu, 'drops:physicsParams', PHYSICS_DROP_BYTES);
  }

  static async create(gpu: GpuContext, simRes: SimRes): Promise<DropSystem> {
    const kernels = await ComputeKernel.createMany(gpu, 'drops.wgsl', dropsWgsl, [
      'apply_analytic_drops',
      'measure_local_thickness',
      'stamp_drop_source',
      'finalize_drop_norm',
      'normalize_drop_rhs',
      'drop_grad_p_u',
      'drop_grad_p_v',
      'drop_compute_div',
      'apply_physics_drop',
    ] as const);
    return new DropSystem(gpu, simRes, kernels);
  }

  private allocateSimBuffers(n: SimRes) {
    const groupsX = Math.ceil(n / 8);
    const groupsY = Math.ceil(n / 8);
    return {
      dropField: new StorageBuffer(this.gpu, `drops:field:${n}`, n * n, 8),
      partials: new StorageBuffer(this.gpu, `drops:partials:${n}`, Math.max(1, groupsX * groupsY), 8),
      savedP: new StorageBuffer(this.gpu, `drops:savedP:${n}`, n * n, 4),
    };
  }

  reallocateSim(newSimRes: SimRes): void {
    const oldField = this.dropField;
    const oldPartials = this.partials;
    const oldSavedP = this.savedP;
    const next = this.allocateSimBuffers(newSimRes);
    this.dropField = next.dropField;
    this.partials = next.partials;
    this.savedP = next.savedP;
    this.clearBindCaches();
    oldField.destroy();
    oldPartials.destroy();
    oldSavedP.destroy();
  }

  clearBindCaches(): void {
    for (const k of Object.values(this.kernels)) {
      k.clearBindGroupCache();
    }
  }

  /**
   * Executes an ordered sequence of analytic Jaffer drops in zero-blur batches of up to 64 drops.
   * High-resolution multi-drop batches are row-banded via `rowOffset` and drained every 2 bands
   * via `onSubmittedWorkDone()` so Vulkan laptop GPUs never hit TDR / `VK_ERROR_DEVICE_LOST`.
   */
  async submitAnalyticDrops(
    drops: readonly PlannedDrop[],
    grid: MacGrid,
    flowMap: FlowMapSystem,
    cfg: SimConfig,
  ): Promise<void> {
    if (drops.length === 0) return;

    const m = flowMap.inkRes;
    const bcX = boundaryModeToInt(cfg.bcX);
    const bcY = boundaryModeToInt(cfg.bcY);
    const hasWalledAxis = bcX !== 0 || bcY !== 0;

    for (let start = 0; start < drops.length; start += MAX_BATCH_DROPS) {
      const slice = drops.slice(start, start + MAX_BATCH_DROPS);
      const isFirstBatch = start === 0;
      const isLastBatch = start + MAX_BATCH_DROPS >= drops.length;
      this.batchU32[0] = m;
      this.batchU32[1] = grid.n;
      this.batchU32[2] = bcX;
      this.batchU32[3] = bcY;
      this.batchU32[4] = slice.length;
      this.batchU32[5] = 0; // rowOffset
      this.batchU32[6] = 0;
      this.batchU32[7] = 0;

      for (let i = 0; i < slice.length; i++) {
        const d = slice[i];
        const off = 8 + i * 8;
        this.batchF32[off] = d.x;
        this.batchF32[off + 1] = d.y;
        this.batchF32[off + 2] = d.radius;
        this.batchF32[off + 3] = d.thickness;
        this.batchI32[off + 4] = d.pigment;
        this.batchU32[off + 5] = 0;
        this.batchU32[off + 6] = 0;
        this.batchU32[off + 7] = 0;
      }

      const bandRows = computeAnalyticDropBandRows(m, slice.length, hasWalledAxis);
      if (bandRows >= m) {
        this.batchUniform.write(new Uint8Array(this.batchData));
        const encoder = this.gpu.device.createCommandEncoder({
          label: `drops:analytic:${slice.length}`,
        });
        if (isFirstBatch) {
          flowMap.bakeInkBeforeSplat(encoder);
        }
        const pass = encoder.beginComputePass({ label: 'drops:analytic' });
        this.kernels.apply_analytic_drops.dispatch2D(
          pass,
          [this.batchUniform, flowMap.dye.read, flowMap.dye.write, grid.solid],
          m,
          m,
        );
        pass.end();
        flowMap.dye.swap();

        if (isLastBatch) {
          flowMap.syncDyeInitFromRead(encoder);
          flowMap.encodeRefreshInkStats(encoder, cfg);
        }
        this.gpu.device.queue.submit([encoder.finish()]);
        continue;
      }

      if (isFirstBatch) {
        const bakeEnc = this.gpu.device.createCommandEncoder({ label: 'drops:analytic-bake' });
        flowMap.bakeInkBeforeSplat(bakeEnc);
        this.gpu.device.queue.submit([bakeEnc.finish()]);
      }

      let bandIndex = 0;
      for (let rowOffset = 0; rowOffset < m; rowOffset += bandRows) {
        const rows = Math.min(bandRows, m - rowOffset);
        this.batchU32[5] = rowOffset;
        this.batchUniform.write(new Uint8Array(this.batchData));
        const encoder = this.gpu.device.createCommandEncoder({
          label: `drops:analytic:${slice.length}:band:${rowOffset}`,
        });
        const pass = encoder.beginComputePass({ label: 'drops:analytic-band' });
        this.kernels.apply_analytic_drops.dispatch2D(
          pass,
          [this.batchUniform, flowMap.dye.read, flowMap.dye.write, grid.solid],
          m,
          rows,
        );
        pass.end();
        this.gpu.device.queue.submit([encoder.finish()]);
        bandIndex++;
        if (bandIndex % 2 === 0 || rowOffset + rows >= m) {
          await this.gpu.device.queue.onSubmittedWorkDone();
        }
      }

      flowMap.dye.swap();
      if (isLastBatch) {
        const postEnc = this.gpu.device.createCommandEncoder({ label: 'drops:analytic-post' });
        flowMap.syncDyeInitFromRead(postEnc);
        flowMap.encodeRefreshInkStats(postEnc, cfg);
        this.gpu.device.queue.submit([postEnc.finish()]);
      }
    }
  }

  /**
   * Executes a single physics-driven divergent-Poisson ink drop:
   *   1. Reads live GPU tray mean + local thickness H -> surface pressure Pi(H) -> effRadius/effThickness
   *   2. Stamps normalized Gaussian source s_1 and compensating contraction c_1 on MAC grid
   *   3. Stashes grid.p, solves A * p = (s_1 - c_1) / N via MGPCG, evaluates u_drop = -grad(p), and restores grid.p
   *   4. Integrates 16-substep backward RK4 compressible flow map with exact Jacobian & Duhamel injection
   *   5. Syncs inkInit/inkBase and refreshes GPU totalInkVolume so consecutive drops see live Pi(H)
   */
  submitPhysicsDrop(
    drop: {
      x: number;
      y: number;
      radius: number;
      thickness: number;
      pigment: number;
      surfactant: number;
      isClosed: boolean;
    },
    grid: MacGrid,
    solver: MultigridSolver,
    flowMap: FlowMapSystem,
    cfg: SimConfig,
  ): void {
    const n = grid.n;
    const m = flowMap.inkRes;
    const groupsX = Math.ceil(n / 8);
    const groupsY = Math.ceil(n / 8);
    const numGroups = groupsX * groupsY;

    this.physU32[0] = n;
    this.physU32[1] = m;
    this.physU32[2] = boundaryModeToInt(cfg.bcX);
    this.physU32[3] = boundaryModeToInt(cfg.bcY);
    this.physI32[4] = drop.pigment;
    this.physU32[5] = numGroups;
    this.physU32[6] = drop.isClosed ? 1 : 0;
    this.physU32[7] = 0;
    this.physF32[8] = drop.x;
    this.physF32[9] = drop.y;
    this.physF32[10] = Math.max(1e-4, drop.radius);
    this.physF32[11] = drop.pigment < 0 ? 0.0 : Math.max(0.0, drop.thickness);
    this.physF32[12] = Math.max(0.0, cfg.surfacePressure);
    this.physF32[13] = Math.max(0.15, drop.surfactant);
    this.physF32[14] = 0.42;
    this.physF32[15] = 0.0;
    this.physUniform.write(new Uint8Array(this.physData));

    const encoder = this.gpu.device.createCommandEncoder({ label: 'drops:physics' });
    flowMap.bakeInkBeforeSplat(encoder);

    // Preserve fluid pressure grid.p across the temporary drop potential solve
    this.savedP.copyFrom(encoder, grid.p);

    // 1. Measure local thickness & build normalized zero-mean Poisson RHS
    {
      const pass = encoder.beginComputePass({ label: 'drops:physics-rhs' });
      this.kernels.measure_local_thickness.dispatch2D(
        pass,
        [
          null,
          flowMap.dye.read,
          null,
          grid.solid,
          null,
          null,
          null,
          null,
          flowMap.mapStatsBuffer,
          this.dropNorm,
          null,
          this.physUniform,
        ],
        16,
        16,
        16,
        16,
      );
      this.kernels.stamp_drop_source.dispatch2D(
        pass,
        [
          null,
          null,
          null,
          grid.solid,
          this.dropField,
          null,
          null,
          null,
          null,
          this.dropNorm,
          this.partials,
          this.physUniform,
        ],
        n,
        n,
      );
      this.kernels.finalize_drop_norm.dispatch1D(
        pass,
        [
          null,
          null,
          null,
          null,
          null,
          null,
          null,
          null,
          null,
          this.dropNorm,
          this.partials,
          this.physUniform,
        ],
        256,
        256,
      );
      this.kernels.normalize_drop_rhs.dispatch2D(
        pass,
        [
          null,
          null,
          null,
          grid.solid,
          this.dropField,
          grid.rhs,
          null,
          null,
          null,
          this.dropNorm,
          null,
          this.physUniform,
        ],
        n,
        n,
      );
      pass.end();
    }

    // 2. Solve divergent Poisson equation A * p = (s_1 - c_1) / N via MGPCG
    solver.encodeSolve(
      encoder,
      Math.max(8, cfg.mgpcgIters),
      cfg.mgPreSmooth,
      cfg.mgPostSmooth,
      cfg.mgCoarseIters,
    );

    // 3. Evaluate u_drop = -grad(p) into scratch grid.u.write/v.write, compute discrete div(u_drop),
    //    and integrate 16-substep conservative compressible-flow-map RK4 pullback
    {
      const pass = encoder.beginComputePass({ label: 'drops:physics-advect' });
      this.kernels.drop_grad_p_u.dispatch2D(
        pass,
        [null, null, null, grid.solid, null, grid.p, grid.u.write, null, null, null, null, this.physUniform],
        n + 1,
        n,
      );
      this.kernels.drop_grad_p_v.dispatch2D(
        pass,
        [null, null, null, grid.solid, null, grid.p, null, grid.v.write, null, null, null, this.physUniform],
        n,
        n + 1,
      );
      this.kernels.drop_compute_div.dispatch2D(
        pass,
        [
          null,
          null,
          null,
          grid.solid,
          this.dropField,
          null,
          grid.u.write,
          grid.v.write,
          null,
          null,
          null,
          this.physUniform,
        ],
        n,
        n,
      );
      this.kernels.apply_physics_drop.dispatch2D(
        pass,
        [
          null,
          flowMap.dye.read,
          flowMap.dye.write,
          grid.solid,
          this.dropField,
          null,
          grid.u.write,
          grid.v.write,
          null,
          this.dropNorm,
          null,
          this.physUniform,
        ],
        m,
        m,
      );
      pass.end();
    }

    // Restore fluid pressure field so pressure view & readField('p') remain unaffected by drops
    grid.p.copyFrom(encoder, this.savedP);

    flowMap.dye.swap();
    flowMap.syncDyeInitFromRead(encoder);
    flowMap.encodeRefreshInkStats(encoder, cfg);
    this.gpu.device.queue.submit([encoder.finish()]);
  }

  destroy(): void {
    this.dropField.destroy();
    this.partials.destroy();
    this.savedP.destroy();
    this.dropNorm.destroy();
    this.batchUniform.destroy();
    this.physUniform.destroy();
  }
}
