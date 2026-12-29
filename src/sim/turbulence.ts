import type { GpuContext } from '../gpu/context';
import { StorageBuffer, UniformBuffer } from '../gpu/bufferPool';
import { ComputeKernel } from '../gpu/compute';
import type { MacGrid } from './grid';
import type { FlowMapSystem } from './flowMap';
import {
  MAX_INK_VISCOSITY_WEIGHT,
  ZONAL_RELAX_RATE,
  computeInkDiffusionPlan,
} from './turbulenceMath';
import {
  boundaryModeToInt,
  computeViscositySorParams,
  type SimConfig,
  type SimRes,
} from './types';

import turbulenceWgsl from './shaders/turbulence.wgsl?raw';

const TURB_UNIFORM_BYTES = 80;

/**
 * Manages Milestone 5 GPU compute kernels and scratch storage:
 * - Zonal-mean Newtonian shear-jet relaxation (`apply_zonal_shear_u`)
 * - Thickness-coupled variable viscosity field (`build_nu_field`) & symmetric SPD Red-Black SOR
 *   (`diffuse_u_var`, `diffuse_v_var`)
 * - Controlled conservative zero-flux 8-channel pigment diffusion (`ink_diffuse_explicit`,
 *   `ink_diffuse_rb`, `ink_clamp_nonneg`)
 */
export class TurbulenceSystem {
  private readonly gpu: GpuContext;
  private simRes: SimRes;
  private nuField: StorageBuffer;

  private readonly kernels: Record<
    | 'apply_zonal_shear_u'
    | 'build_nu_field'
    | 'diffuse_u_var'
    | 'diffuse_v_var'
    | 'ink_diffuse_explicit'
    | 'ink_diffuse_rb'
    | 'ink_clamp_nonneg',
    ComputeKernel
  >;

  // Pre-allocated uniform buffers so no buffer is ever written twice inside one command encoder
  private readonly shearMidUniform: UniformBuffer;
  private readonly shearFullUniform: UniformBuffer;
  private readonly nuFieldUniform: UniformBuffer;
  private readonly varViscRedUniform: UniformBuffer;
  private readonly varViscBlackUniform: UniformBuffer;
  private readonly inkDiffExpUniform: UniformBuffer;
  private readonly inkDiffGsRedUniform: UniformBuffer;
  private readonly inkDiffGsBlackUniform: UniformBuffer;
  private readonly inkDiffSorRedUniform: UniformBuffer;
  private readonly inkDiffSorBlackUniform: UniformBuffer;

  private readonly uniformData = new ArrayBuffer(TURB_UNIFORM_BYTES);
  private readonly u32 = new Uint32Array(this.uniformData);
  private readonly f32 = new Float32Array(this.uniformData);

  private constructor(
    gpu: GpuContext,
    simRes: SimRes,
    kernels: TurbulenceSystem['kernels'],
  ) {
    this.gpu = gpu;
    this.simRes = simRes;
    this.kernels = kernels;
    this.nuField = new StorageBuffer(gpu, `turb:nuField:${simRes}`, simRes * simRes, 4);

    this.shearMidUniform = new UniformBuffer(gpu, 'turb:shearMid', TURB_UNIFORM_BYTES);
    this.shearFullUniform = new UniformBuffer(gpu, 'turb:shearFull', TURB_UNIFORM_BYTES);
    this.nuFieldUniform = new UniformBuffer(gpu, 'turb:nuFieldParams', TURB_UNIFORM_BYTES);
    this.varViscRedUniform = new UniformBuffer(gpu, 'turb:varViscRed', TURB_UNIFORM_BYTES);
    this.varViscBlackUniform = new UniformBuffer(gpu, 'turb:varViscBlack', TURB_UNIFORM_BYTES);
    this.inkDiffExpUniform = new UniformBuffer(gpu, 'turb:inkDiffExp', TURB_UNIFORM_BYTES);
    this.inkDiffGsRedUniform = new UniformBuffer(gpu, 'turb:inkDiffGsRed', TURB_UNIFORM_BYTES);
    this.inkDiffGsBlackUniform = new UniformBuffer(gpu, 'turb:inkDiffGsBlack', TURB_UNIFORM_BYTES);
    this.inkDiffSorRedUniform = new UniformBuffer(gpu, 'turb:inkDiffSorRed', TURB_UNIFORM_BYTES);
    this.inkDiffSorBlackUniform = new UniformBuffer(gpu, 'turb:inkDiffSorBlack', TURB_UNIFORM_BYTES);
  }

  static async create(gpu: GpuContext, simRes: SimRes): Promise<TurbulenceSystem> {
    const kernels = await ComputeKernel.createMany(gpu, 'turbulence.wgsl', turbulenceWgsl, [
      'apply_zonal_shear_u',
      'build_nu_field',
      'diffuse_u_var',
      'diffuse_v_var',
      'ink_diffuse_explicit',
      'ink_diffuse_rb',
      'ink_clamp_nonneg',
    ] as const);
    return new TurbulenceSystem(gpu, simRes, kernels);
  }

  reallocateSim(newSimRes: SimRes): void {
    const old = this.nuField;
    this.simRes = newSimRes;
    this.nuField = new StorageBuffer(this.gpu, `turb:nuField:${newSimRes}`, newSimRes * newSimRes, 4);
    this.clearBindCaches();
    old.destroy();
  }

  clearBindCaches(): void {
    for (const k of Object.values(this.kernels)) {
      k.clearBindGroupCache();
    }
  }

  private writeUniform(
    dest: UniformBuffer,
    cfg: SimConfig,
    inkRes: number,
    opts: {
      parity?: number;
      flags?: number;
      paramA?: number;
      paramB?: number;
      includeViscWeights?: boolean;
    },
  ): void {
    this.u32[0] = this.simRes;
    this.u32[1] = inkRes;
    this.u32[2] = boundaryModeToInt(cfg.bcX);
    this.u32[3] = boundaryModeToInt(cfg.bcY);
    this.u32[4] = opts.parity ?? 0;
    this.u32[5] = cfg.wallSlip === 'no-slip' ? 1 : 0;
    this.u32[6] = Math.max(1, Math.min(8, Math.round(cfg.shearJetBands)));
    this.u32[7] = opts.flags ?? 0;
    this.f32[8] = opts.paramA ?? 0;
    this.f32[9] = opts.paramB ?? 0;
    this.f32[10] = cfg.inflowSpeed;
    this.f32[11] = 0;
    if (opts.includeViscWeights) {
      for (let k = 0; k < 8; k++) {
        this.f32[12 + k] = Math.max(0, cfg.pigments[k]?.viscosity ?? 1.0);
      }
    } else {
      for (let k = 0; k < 8; k++) {
        this.f32[12 + k] = 0;
      }
    }
    dest.write(new Uint8Array(this.uniformData));
  }

  /**
   * Relaxes each row's fluid zonal mean u_bar(y) toward shearJetStrength * sin(2*pi*bands*y)
   * without damping Kelvin-Helmholtz eddy perturbations u' = u - u_bar.
   */
  encodeZonalShear(
    encoder: GPUCommandEncoder,
    grid: MacGrid,
    cfg: SimConfig,
    stepDt: number,
    isMidpoint: boolean,
  ): void {
    if (cfg.shearJetStrength <= 1e-9 || stepDt <= 0) return;
    const n = grid.n;
    const relaxFactor = 1.0 - Math.exp(-ZONAL_RELAX_RATE * stepDt);
    const uniform = isMidpoint ? this.shearMidUniform : this.shearFullUniform;
    this.writeUniform(uniform, cfg, cfg.inkRes, {
      paramA: relaxFactor,
      paramB: cfg.shearJetStrength,
    });
    const pass = encoder.beginComputePass({ label: isMidpoint ? 'turb:shear-mid' : 'turb:shear-full' });
    // Dispatch 1 workgroup of 256 threads per horizontal row j in [0..n-1]
    this.kernels.apply_zonal_shear_u.dispatch1D(
      pass,
      [uniform, null, grid.u.read, grid.solid],
      n * 256,
      256,
    );
    pass.end();
  }

  /**
   * Applies spatially varying thickness-coupled viscosity nu_eff(x) = nu_base + nu_ink * clamp(sum w_k h_k, 0, 4)
   * via symmetric SPD Red-Black SOR on MAC u and v faces.
   */
  encodeVariableViscosity(
    encoder: GPUCommandEncoder,
    grid: MacGrid,
    flowMap: FlowMapSystem,
    cfg: SimConfig,
    dt: number,
  ): void {
    const n = grid.n;
    const n2dt = dt * n * n;
    const baseAlpha = Math.max(0, cfg.viscosity) * n2dt;
    const thickAlpha = Math.max(0, cfg.thicknessViscosity) * n2dt;
    const maxAlpha = baseAlpha + thickAlpha * MAX_INK_VISCOSITY_WEIGHT;
    if (maxAlpha <= 1e-9) return;

    const sor = computeViscositySorParams(maxAlpha);
    this.writeUniform(this.nuFieldUniform, cfg, flowMap.inkRes, {
      paramA: baseAlpha,
      paramB: thickAlpha,
      includeViscWeights: true,
    });
    this.writeUniform(this.varViscRedUniform, cfg, flowMap.inkRes, {
      parity: 0,
      paramB: sor.omega,
    });
    this.writeUniform(this.varViscBlackUniform, cfg, flowMap.inkRes, {
      parity: 1,
      paramB: sor.omega,
    });

    // Save un-diffused velocity as RHS in the write slots
    grid.u.write.copyFrom(encoder, grid.u.read);
    grid.v.write.copyFrom(encoder, grid.v.read);

    const pass = encoder.beginComputePass({ label: 'turb:var-viscosity' });
    this.kernels.build_nu_field.dispatch2D(
      pass,
      [this.nuFieldUniform, null, null, null, this.nuField, flowMap.dye.read],
      n,
      n,
    );

    for (let it = 0; it < sor.iters; it++) {
      this.kernels.diffuse_u_var.dispatch2D(
        pass,
        [this.varViscRedUniform, grid.u.write, grid.u.read, grid.solid, null, null, null, this.nuField],
        n + 1,
        n,
      );
      this.kernels.diffuse_u_var.dispatch2D(
        pass,
        [this.varViscBlackUniform, grid.u.write, grid.u.read, grid.solid, null, null, null, this.nuField],
        n + 1,
        n,
      );
      this.kernels.diffuse_v_var.dispatch2D(
        pass,
        [this.varViscRedUniform, grid.v.write, grid.v.read, grid.solid, null, null, null, this.nuField],
        n,
        n + 1,
      );
      this.kernels.diffuse_v_var.dispatch2D(
        pass,
        [this.varViscBlackUniform, grid.v.write, grid.v.read, grid.solid, null, null, null, this.nuField],
        n,
        n + 1,
      );
    }
    pass.end();
  }

  /**
   * Applies controlled conservative zero-flux 8-channel pigment diffusion D * laplacian(h_k) at `inkRes`:
   * - Small alpha (<= 1.6): explicit flux-form substeps (exact volume conservation + positivity).
   * - Large alpha (> 1.6): implicit Red-Black SOR (1 GS warm-up + SOR sweeps + 1 GS polish + final clamp).
   */
  encodeInkDiffusion(
    encoder: GPUCommandEncoder,
    grid: MacGrid,
    flowMap: FlowMapSystem,
    cfg: SimConfig,
    dt: number,
  ): void {
    const m = flowMap.inkRes;
    const plan = computeInkDiffusionPlan(cfg.inkDiffusion, dt, m);
    if (plan.mode === 'none') return;

    if (plan.mode === 'explicit') {
      this.writeUniform(this.inkDiffExpUniform, cfg, m, {
        paramA: plan.subAlpha,
      });
      const pass = encoder.beginComputePass({ label: 'turb:ink-diff-explicit' });
      for (let s = 0; s < plan.substeps; s++) {
        this.kernels.ink_diffuse_explicit.dispatch2D(
          pass,
          [this.inkDiffExpUniform, null, null, grid.solid, null, flowMap.dye.read, flowMap.dye.write],
          m,
          m,
        );
        flowMap.dye.swap();
      }
      pass.end();
      return;
    }

    // Implicit Red-Black SOR: copy advected dye.read -> dye.write as immutable RHS, solve in-place on dye.read
    flowMap.dye.write.copyFrom(encoder, flowMap.dye.read);
    this.writeUniform(this.inkDiffGsRedUniform, cfg, m, { parity: 0, paramA: plan.alpha, paramB: 1.0 });
    this.writeUniform(this.inkDiffGsBlackUniform, cfg, m, { parity: 1, paramA: plan.alpha, paramB: 1.0 });
    this.writeUniform(this.inkDiffSorRedUniform, cfg, m, { parity: 0, paramA: plan.alpha, paramB: plan.omega });
    this.writeUniform(this.inkDiffSorBlackUniform, cfg, m, { parity: 1, paramA: plan.alpha, paramB: plan.omega });

    const pass = encoder.beginComputePass({ label: 'turb:ink-diff-implicit' });
    // 1 Gauss-Seidel warm-up sweep
    this.kernels.ink_diffuse_rb.dispatch2D(
      pass,
      [this.inkDiffGsRedUniform, null, null, grid.solid, null, flowMap.dye.write, flowMap.dye.read],
      m,
      m,
    );
    this.kernels.ink_diffuse_rb.dispatch2D(
      pass,
      [this.inkDiffGsBlackUniform, null, null, grid.solid, null, flowMap.dye.write, flowMap.dye.read],
      m,
      m,
    );
    // Over-relaxed SOR sweeps
    for (let it = 0; it < plan.iters; it++) {
      this.kernels.ink_diffuse_rb.dispatch2D(
        pass,
        [this.inkDiffSorRedUniform, null, null, grid.solid, null, flowMap.dye.write, flowMap.dye.read],
        m,
        m,
      );
      this.kernels.ink_diffuse_rb.dispatch2D(
        pass,
        [this.inkDiffSorBlackUniform, null, null, grid.solid, null, flowMap.dye.write, flowMap.dye.read],
        m,
        m,
      );
    }
    // 1 Gauss-Seidel polish sweep + single post-solve non-negativity clamp
    this.kernels.ink_diffuse_rb.dispatch2D(
      pass,
      [this.inkDiffGsRedUniform, null, null, grid.solid, null, flowMap.dye.write, flowMap.dye.read],
      m,
      m,
    );
    this.kernels.ink_diffuse_rb.dispatch2D(
      pass,
      [this.inkDiffGsBlackUniform, null, null, grid.solid, null, flowMap.dye.write, flowMap.dye.read],
      m,
      m,
    );
    this.kernels.ink_clamp_nonneg.dispatch2D(
      pass,
      [this.inkDiffGsRedUniform, null, null, grid.solid, null, null, flowMap.dye.read],
      m,
      m,
    );
    pass.end();
  }

  destroy(): void {
    this.nuField.destroy();
    this.shearMidUniform.destroy();
    this.shearFullUniform.destroy();
    this.nuFieldUniform.destroy();
    this.varViscRedUniform.destroy();
    this.varViscBlackUniform.destroy();
    this.inkDiffExpUniform.destroy();
    this.inkDiffGsRedUniform.destroy();
    this.inkDiffGsBlackUniform.destroy();
    this.inkDiffSorRedUniform.destroy();
    this.inkDiffSorBlackUniform.destroy();
  }
}
