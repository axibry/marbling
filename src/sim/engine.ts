import type { GpuContext } from '../gpu/context';
import { StorageBuffer, UniformBuffer } from '../gpu/bufferPool';
import { ComputeKernel } from '../gpu/compute';
import { MacGrid } from './grid';
import { MultigridSolver } from './multigrid';
import { MetricsCollector } from './metrics';
import { FluidRenderer } from './renderer';
import { SeededRng } from './prng';
import {
  DEFAULT_SIM_CONFIG,
  boundaryModeToInt,
  type FieldRect,
  type InspectableField,
  type PresetName,
  type RecipeOp,
  type SimConfig,
  type SimMetrics,
  type ViewMode,
} from './types';

import macBcWgsl from './shaders/mac_bc.wgsl?raw';
import advectWgsl from './shaders/advect.wgsl?raw';
import advectDyeWgsl from './shaders/advect_dye.wgsl?raw';
import viscosityWgsl from './shaders/viscosity.wgsl?raw';
import divProjectWgsl from './shaders/divergence_project.wgsl?raw';
import interactWgsl from './shaders/interact.wgsl?raw';

const PRESET_TO_INT: Record<PresetName, number> = {
  swirl: 0,
  'vortex-pair': 1,
  'shear-jet': 2,
  'channel-obstacle': 3,
};

export class SimulationEngine {
  readonly gpu: GpuContext;
  private config: SimConfig;
  private grid: MacGrid;
  private solver: MultigridSolver;
  private metricsCollector: MetricsCollector;
  private readonly renderer: FluidRenderer;
  private readonly rng: SeededRng;

  private readonly bcKernels: Record<'bc_u' | 'bc_v', ComputeKernel>;
  private readonly advectKernels: Record<'advect_u' | 'advect_v', ComputeKernel>;
  private readonly advectDyeKernel: ComputeKernel;
  private readonly viscKernels: Record<'diffuse_u' | 'diffuse_v', ComputeKernel>;
  private readonly divProjKernels: Record<
    'compute_div_rhs' | 'project_u' | 'project_v' | 'compute_div_and_vort',
    ComputeKernel
  >;
  private readonly interactKernels: Record<
    'stir_u' | 'stir_v' | 'splat_dye' | 'paint_obstacle' | 'init_preset_cells' | 'init_preset_u' | 'init_preset_v',
    ComputeKernel
  >;

  private readonly simParamsBuf: UniformBuffer;
  private readonly simParamsData = new ArrayBuffer(32);
  private readonly simParamsU32 = new Uint32Array(this.simParamsData);
  private readonly simParamsF32 = new Float32Array(this.simParamsData);

  private readonly viscParamsRed: UniformBuffer;
  private readonly viscParamsBlack: UniformBuffer;

  private readonly interactBuf: UniformBuffer;
  private readonly interactData = new ArrayBuffer(64);
  private readonly interactU32 = new Uint32Array(this.interactData);
  private readonly interactF32 = new Float32Array(this.interactData);

  private stepCount = 0;
  private simTime = 0;
  private lastStepMs = 0;
  private fps = 60;
  private paused = false;
  private recipeLog: RecipeOp[] = [];
  private configListeners = new Set<(cfg: SimConfig) => void>();

  private constructor(
    gpu: GpuContext,
    config: SimConfig,
    grid: MacGrid,
    solver: MultigridSolver,
    metricsCollector: MetricsCollector,
    renderer: FluidRenderer,
    bcKernels: SimulationEngine['bcKernels'],
    advectKernels: SimulationEngine['advectKernels'],
    advectDyeKernel: ComputeKernel,
    viscKernels: SimulationEngine['viscKernels'],
    divProjKernels: SimulationEngine['divProjKernels'],
    interactKernels: SimulationEngine['interactKernels'],
  ) {
    this.gpu = gpu;
    this.config = { ...config };
    this.grid = grid;
    this.solver = solver;
    this.metricsCollector = metricsCollector;
    this.renderer = renderer;
    this.rng = new SeededRng(config.seed);

    this.bcKernels = bcKernels;
    this.advectKernels = advectKernels;
    this.advectDyeKernel = advectDyeKernel;
    this.viscKernels = viscKernels;
    this.divProjKernels = divProjKernels;
    this.interactKernels = interactKernels;

    this.simParamsBuf = new UniformBuffer(gpu, 'sim:params', 32);
    this.viscParamsRed = new UniformBuffer(gpu, 'visc:params:red', 32);
    this.viscParamsBlack = new UniformBuffer(gpu, 'visc:params:black', 32);
    this.interactBuf = new UniformBuffer(gpu, 'interact:params', 64);

    this.solver.setBoundaryModes(this.config.bcX, this.config.bcY);
    this.writeSimParams(this.config.dt);
  }

  static async create(
    gpu: GpuContext,
    initialConfig: Partial<SimConfig> = {},
  ): Promise<SimulationEngine> {
    const config: SimConfig = { ...DEFAULT_SIM_CONFIG, ...initialConfig };
    const grid = new MacGrid(gpu, config.simRes);

    const [
      solver,
      metricsCollector,
      renderer,
      bcKernels,
      advectKernels,
      advectDyeKernel,
      viscKernels,
      divProjKernels,
      interactKernels,
    ] = await Promise.all([
      MultigridSolver.create(gpu, grid),
      MetricsCollector.create(gpu, grid),
      FluidRenderer.create(gpu),
      ComputeKernel.createMany(gpu, 'mac_bc.wgsl', macBcWgsl, ['bc_u', 'bc_v'] as const),
      ComputeKernel.createMany(gpu, 'advect.wgsl', advectWgsl, ['advect_u', 'advect_v'] as const),
      ComputeKernel.create(gpu, 'advect_dye.wgsl', advectDyeWgsl, 'advect_dye'),
      ComputeKernel.createMany(gpu, 'viscosity.wgsl', viscosityWgsl, ['diffuse_u', 'diffuse_v'] as const),
      ComputeKernel.createMany(gpu, 'divergence_project.wgsl', divProjectWgsl, [
        'compute_div_rhs',
        'project_u',
        'project_v',
        'compute_div_and_vort',
      ] as const),
      ComputeKernel.createMany(gpu, 'interact.wgsl', interactWgsl, [
        'stir_u',
        'stir_v',
        'splat_dye',
        'paint_obstacle',
        'init_preset_cells',
        'init_preset_u',
        'init_preset_v',
      ] as const),
    ]);

    const engine = new SimulationEngine(
      gpu,
      config,
      grid,
      solver,
      metricsCollector,
      renderer,
      bcKernels,
      advectKernels,
      advectDyeKernel,
      viscKernels,
      divProjKernels,
      interactKernels,
    );
    await engine.loadPreset(config.preset, false);
    return engine;
  }

  onConfigChange(listener: (cfg: SimConfig) => void): () => void {
    this.configListeners.add(listener);
    return () => this.configListeners.delete(listener);
  }

  private emitConfig(): void {
    const snap = this.getConfig();
    for (const listener of this.configListeners) {
      listener(snap);
    }
  }

  getConfig(): SimConfig {
    return { ...this.config };
  }

  isPaused(): boolean {
    return this.paused;
  }

  pause(): void {
    this.paused = true;
  }

  resume(): void {
    this.paused = false;
  }

  setFps(fps: number): void {
    this.fps = fps;
  }

  setSeed(seed: number): void {
    this.config.seed = seed >>> 0;
    this.rng.reseed(this.config.seed);
    this.emitConfig();
  }

  setViewMode(mode: ViewMode): void {
    this.config.viewMode = mode;
    this.emitConfig();
  }

  exportRecipe(): RecipeOp[] {
    return this.recipeLog.map((op) => structuredClone(op));
  }

  async setConfig(patch: Partial<SimConfig>, record = false): Promise<void> {
    const prevRes = this.config.simRes;
    const prevPreset = this.config.preset;
    Object.assign(this.config, patch);

    if (patch.seed !== undefined) {
      this.rng.reseed(this.config.seed);
    }

    if (this.config.simRes !== prevRes) {
      await this.reallocateGrid(this.config.simRes);
    } else {
      this.solver.setBoundaryModes(this.config.bcX, this.config.bcY);
      this.writeSimParams(this.config.dt);
    }

    if (patch.preset !== undefined && patch.preset !== prevPreset) {
      await this.loadPreset(patch.preset, false);
    }

    if (record) {
      this.recipeLog.push({ type: 'config', patch: { ...patch } });
    }
    this.emitConfig();
  }

  private async reallocateGrid(newRes: SimConfig['simRes']): Promise<void> {
    const oldGrid = this.grid;
    const oldSolver = this.solver;
    const oldMetrics = this.metricsCollector;

    this.grid = new MacGrid(this.gpu, newRes);
    this.solver = await MultigridSolver.create(this.gpu, this.grid);
    this.metricsCollector = await MetricsCollector.create(this.gpu, this.grid);

    this.solver.setBoundaryModes(this.config.bcX, this.config.bcY);
    this.renderer.clearCache();
    this.clearKernelBindCaches();

    oldMetrics.destroy();
    oldSolver.destroy();
    oldGrid.destroy();

    this.writeSimParams(this.config.dt);
    await this.loadPreset(this.config.preset, false);
  }

  private clearKernelBindCaches(): void {
    this.bcKernels.bc_u.clearBindGroupCache();
    this.bcKernels.bc_v.clearBindGroupCache();
    this.advectKernels.advect_u.clearBindGroupCache();
    this.advectKernels.advect_v.clearBindGroupCache();
    this.advectDyeKernel.clearBindGroupCache();
    this.viscKernels.diffuse_u.clearBindGroupCache();
    this.viscKernels.diffuse_v.clearBindGroupCache();
    this.divProjKernels.compute_div_rhs.clearBindGroupCache();
    this.divProjKernels.project_u.clearBindGroupCache();
    this.divProjKernels.project_v.clearBindGroupCache();
    this.divProjKernels.compute_div_and_vort.clearBindGroupCache();
    for (const k of Object.values(this.interactKernels)) {
      k.clearBindGroupCache();
    }
  }

  private writeSimParams(dt: number): void {
    this.simParamsU32[0] = this.grid.n;
    this.simParamsU32[1] = boundaryModeToInt(this.config.bcX);
    this.simParamsU32[2] = boundaryModeToInt(this.config.bcY);
    this.simParamsU32[3] = this.config.wallSlip === 'no-slip' ? 1 : 0;
    this.simParamsF32[4] = dt;
    this.simParamsF32[5] = this.config.damping;
    this.simParamsF32[6] = this.config.viscosity;
    this.simParamsF32[7] = this.config.inflowSpeed;
    this.simParamsBuf.write(new Uint8Array(this.simParamsData));

    const alpha = Math.max(0, this.config.viscosity) * dt * this.grid.n * this.grid.n;
    const writeVisc = (buf: UniformBuffer, parity: number) => {
      const ab = new ArrayBuffer(32);
      const u32 = new Uint32Array(ab);
      const f32 = new Float32Array(ab);
      u32[0] = this.grid.n;
      u32[1] = boundaryModeToInt(this.config.bcX);
      u32[2] = boundaryModeToInt(this.config.bcY);
      u32[3] = parity;
      f32[4] = alpha;
      f32[5] = this.config.inflowSpeed;
      u32[6] = this.config.wallSlip === 'no-slip' ? 1 : 0;
      u32[7] = 0;
      buf.write(new Uint8Array(ab));
    };
    writeVisc(this.viscParamsRed, 0);
    writeVisc(this.viscParamsBlack, 1);
  }

  private writeInteractParams(opts: {
    mode?: number;
    x0?: number;
    y0?: number;
    x1?: number;
    y1?: number;
    radius?: number;
    strength?: number;
    fx?: number;
    fy?: number;
    color?: [number, number, number];
    solidVal?: number;
  }): void {
    this.interactU32[0] = this.grid.n;
    this.interactU32[1] = boundaryModeToInt(this.config.bcX);
    this.interactU32[2] = boundaryModeToInt(this.config.bcY);
    this.interactU32[3] = opts.mode ?? 0;
    this.interactF32[4] = opts.x0 ?? 0;
    this.interactF32[5] = opts.y0 ?? 0;
    this.interactF32[6] = opts.x1 ?? 0;
    this.interactF32[7] = opts.y1 ?? 0;
    this.interactF32[8] = opts.radius ?? 0.05;
    this.interactF32[9] = opts.strength ?? 1.0;
    this.interactF32[10] = opts.fx ?? 0;
    this.interactF32[11] = opts.fy ?? 0;
    this.interactF32[12] = opts.color?.[0] ?? 1;
    this.interactF32[13] = opts.color?.[1] ?? 1;
    this.interactF32[14] = opts.color?.[2] ?? 1;
    this.interactF32[15] = opts.solidVal ?? 1;
    this.interactBuf.write(new Uint8Array(this.interactData));
  }

  async loadPreset(name: PresetName, record = true, applyDefaults = true): Promise<void> {
    this.config.preset = name;

    if (applyDefaults) {
      if (name === 'channel-obstacle') {
        this.config.bcX = 'inflow';
        this.config.bcY = 'walled';
      } else if (name === 'shear-jet') {
        this.config.bcX = 'periodic';
        this.config.bcY = 'walled';
      } else {
        this.config.bcX = 'periodic';
        this.config.bcY = 'periodic';
      }
    }

    this.solver.setBoundaryModes(this.config.bcX, this.config.bcY);
    this.writeSimParams(this.config.dt);

    this.rng.reseed(this.config.seed);
    const phase = this.rng.next() * Math.PI * 2;

    const n = this.grid.n;
    this.writeInteractParams({
      mode: PRESET_TO_INT[name],
      strength: phase,
      fx: this.config.inflowSpeed,
    });

    const encoder = this.gpu.device.createCommandEncoder({ label: `preset:${name}` });
    this.grid.clearAll(encoder);

    const pass = encoder.beginComputePass({ label: `preset:init:${name}` });
    this.interactKernels.init_preset_cells.dispatch2D(
      pass,
      [this.interactBuf, null, null, this.grid.dye.read, this.grid.solid],
      n,
      n,
    );
    this.interactKernels.init_preset_u.dispatch2D(
      pass,
      [this.interactBuf, this.grid.u.read],
      n + 1,
      n,
    );
    this.interactKernels.init_preset_v.dispatch2D(
      pass,
      [this.interactBuf, null, this.grid.v.read],
      n,
      n + 1,
    );
    pass.end();

    this.solver.markSolidDirty();
    this.encodeBoundaryAndProject(encoder);
    this.gpu.device.queue.submit([encoder.finish()]);
    await this.gpu.device.queue.onSubmittedWorkDone();

    this.stepCount = 0;
    this.simTime = 0;
    if (record) {
      this.recipeLog = [{ type: 'preset', name }];
    }
    this.emitConfig();
  }

  async reset(): Promise<void> {
    await this.loadPreset(this.config.preset, true, false);
  }

  private encodeBoundaryAndProject(encoder: GPUCommandEncoder): void {
    const n = this.grid.n;

    // Enforce MAC BCs
    {
      const pass = encoder.beginComputePass({ label: 'sim:bc-pre' });
      this.bcKernels.bc_u.dispatch2D(
        pass,
        [this.simParamsBuf, this.grid.u.read, null, this.grid.solid],
        n + 1,
        n,
      );
      this.bcKernels.bc_v.dispatch2D(
        pass,
        [this.simParamsBuf, null, this.grid.v.read, this.grid.solid],
        n,
        n + 1,
      );
      pass.end();
    }

    // Compute divergence & Poisson RHS
    {
      const pass = encoder.beginComputePass({ label: 'sim:div-rhs' });
      this.divProjKernels.compute_div_rhs.dispatch2D(
        pass,
        [
          this.simParamsBuf,
          this.grid.u.read,
          this.grid.v.read,
          null,
          this.grid.solid,
          this.grid.div,
          this.grid.rhs,
        ],
        n,
        n,
      );
      pass.end();
    }

    // MGPCG pressure solve
    this.solver.encodeSolve(
      encoder,
      this.config.mgpcgIters,
      this.config.mgPreSmooth,
      this.config.mgPostSmooth,
      this.config.mgCoarseIters,
    );

    // Subtract pressure gradient & compute post-projection divergence/vorticity
    {
      const pass = encoder.beginComputePass({ label: 'sim:project' });
      this.divProjKernels.project_u.dispatch2D(
        pass,
        [this.simParamsBuf, this.grid.u.read, null, this.grid.p, this.grid.solid],
        n + 1,
        n,
      );
      this.divProjKernels.project_v.dispatch2D(
        pass,
        [this.simParamsBuf, null, this.grid.v.read, this.grid.p, this.grid.solid],
        n,
        n + 1,
      );
      this.divProjKernels.compute_div_and_vort.dispatch2D(
        pass,
        [
          this.simParamsBuf,
          this.grid.u.read,
          this.grid.v.read,
          null,
          this.grid.solid,
          this.grid.div,
          this.grid.vort,
        ],
        n,
        n,
      );
      pass.end();
    }
  }

  /**
   * Advances the simulation by a single timestep on the GPU.
   */
  encodeStep(encoder: GPUCommandEncoder, dt = this.config.dt): void {
    const n = this.grid.n;
    this.writeSimParams(dt);

    // 1. Advect MAC velocities u, v (RK2 semi-Lagrangian + damping)
    {
      const pass = encoder.beginComputePass({ label: 'sim:advect-vel' });
      this.advectKernels.advect_u.dispatch2D(
        pass,
        [
          this.simParamsBuf,
          this.grid.u.read,
          this.grid.v.read,
          this.grid.solid,
          this.grid.u.write,
        ],
        n + 1,
        n,
      );
      this.advectKernels.advect_v.dispatch2D(
        pass,
        [
          this.simParamsBuf,
          this.grid.u.read,
          this.grid.v.read,
          this.grid.solid,
          this.grid.v.write,
        ],
        n,
        n + 1,
      );
      pass.end();
    }
    this.grid.u.swap();
    this.grid.v.swap();

    // 2. Implicit Red-Black Gauss-Seidel viscosity (when viscosity > 0)
    if (this.config.viscosity > 1e-9) {
      // Save un-diffused velocity as RHS in the write slot
      this.grid.u.write.copyFrom(encoder, this.grid.u.read);
      this.grid.v.write.copyFrom(encoder, this.grid.v.read);
      const pass = encoder.beginComputePass({ label: 'sim:viscosity' });
      const viscIters = 6;
      for (let it = 0; it < viscIters; it++) {
        this.viscKernels.diffuse_u.dispatch2D(
          pass,
          [this.viscParamsRed, this.grid.u.write, this.grid.u.read, this.grid.solid],
          n + 1,
          n,
        );
        this.viscKernels.diffuse_u.dispatch2D(
          pass,
          [this.viscParamsBlack, this.grid.u.write, this.grid.u.read, this.grid.solid],
          n + 1,
          n,
        );
        this.viscKernels.diffuse_v.dispatch2D(
          pass,
          [this.viscParamsRed, this.grid.v.write, this.grid.v.read, this.grid.solid],
          n,
          n + 1,
        );
        this.viscKernels.diffuse_v.dispatch2D(
          pass,
          [this.viscParamsBlack, this.grid.v.write, this.grid.v.read, this.grid.solid],
          n,
          n + 1,
        );
      }
      pass.end();
    }

    // 3. Boundary enforcement + MGPCG pressure projection + divergence/vorticity update
    this.encodeBoundaryAndProject(encoder);

    // 4. Advect dye with the newly projected divergence-free velocity field
    {
      const pass = encoder.beginComputePass({ label: 'sim:advect-dye' });
      this.advectDyeKernel.dispatch2D(
        pass,
        [
          this.simParamsBuf,
          this.grid.u.read,
          this.grid.v.read,
          this.grid.solid,
          this.grid.dye.read,
          this.grid.dye.write,
        ],
        n,
        n,
      );
      pass.end();
    }
    this.grid.dye.swap();

    this.stepCount++;
    this.simTime += dt;
  }

  /**
   * Advances `count` deterministic fixed timesteps and waits for GPU work completion.
   */
  async step(count = 1, dt = this.config.dt, record = false): Promise<SimMetrics> {
    const t0 = performance.now();
    const steps = Math.max(0, Math.floor(count));
    await this.gpu.runChecked('engine:step', async () => {
      for (let i = 0; i < steps; i++) {
        const encoder = this.gpu.device.createCommandEncoder({ label: `step:${this.stepCount}` });
        this.encodeStep(encoder, dt);
        this.gpu.device.queue.submit([encoder.finish()]);
      }
      await this.gpu.device.queue.onSubmittedWorkDone();
    });
    const elapsed = performance.now() - t0;
    this.lastStepMs = steps > 0 ? elapsed / steps : 0;

    if (record && steps > 0) {
      this.recipeLog.push({ type: 'step', count: steps, dt });
    }
    return this.getMetrics();
  }

  /**
   * Synchronous non-blocking single frame submit for the interactive rAF loop.
   */
  submitInteractiveStep(): void {
    const t0 = performance.now();
    const encoder = this.gpu.device.createCommandEncoder({ label: `frame:${this.stepCount}` });
    this.encodeStep(encoder, this.config.dt);
    this.gpu.device.queue.submit([encoder.finish()]);
    this.lastStepMs = performance.now() - t0;
  }

  async applyOp(op: RecipeOp, record = true): Promise<void> {
    const n = this.grid.n;
    switch (op.type) {
      case 'stir': {
        const dx = op.x1 - op.x0;
        const dy = op.y1 - op.y0;
        const fx = dx / Math.max(this.config.dt, 1 / 240);
        const fy = dy / Math.max(this.config.dt, 1 / 240);
        // Clamp impulse speed so wild drags stay numerically smooth
        const maxImp = 8.0;
        const mag = Math.hypot(fx, fy);
        const scale = mag > maxImp ? maxImp / mag : 1.0;

        this.writeInteractParams({
          x0: op.x0,
          y0: op.y0,
          x1: op.x1,
          y1: op.y1,
          radius: op.radius,
          strength: op.strength * 0.25,
          fx: fx * scale,
          fy: fy * scale,
        });

        const encoder = this.gpu.device.createCommandEncoder({ label: 'op:stir' });
        const pass = encoder.beginComputePass({ label: 'op:stir' });
        this.interactKernels.stir_u.dispatch2D(
          pass,
          [this.interactBuf, this.grid.u.read],
          n + 1,
          n,
        );
        this.interactKernels.stir_v.dispatch2D(
          pass,
          [this.interactBuf, null, this.grid.v.read],
          n,
          n + 1,
        );
        pass.end();
        this.encodeBoundaryAndProject(encoder);
        this.gpu.device.queue.submit([encoder.finish()]);
        break;
      }

      case 'splat-dye': {
        this.writeInteractParams({
          x0: op.x,
          y0: op.y,
          radius: op.radius,
          color: op.color,
        });
        const encoder = this.gpu.device.createCommandEncoder({ label: 'op:splat-dye' });
        const pass = encoder.beginComputePass({ label: 'op:splat-dye' });
        this.interactKernels.splat_dye.dispatch2D(
          pass,
          [this.interactBuf, null, null, this.grid.dye.read, this.grid.solid],
          n,
          n,
        );
        pass.end();
        this.gpu.device.queue.submit([encoder.finish()]);
        break;
      }

      case 'set-obstacle': {
        this.writeInteractParams({
          x0: op.x,
          y0: op.y,
          radius: op.radius,
          solidVal: op.solid ? 1.0 : 0.0,
        });
        const encoder = this.gpu.device.createCommandEncoder({ label: 'op:set-obstacle' });
        const pass = encoder.beginComputePass({ label: 'op:set-obstacle' });
        this.interactKernels.paint_obstacle.dispatch2D(
          pass,
          [this.interactBuf, null, null, null, this.grid.solid],
          n,
          n,
        );
        pass.end();
        this.solver.markSolidDirty();
        this.encodeBoundaryAndProject(encoder);
        this.gpu.device.queue.submit([encoder.finish()]);
        break;
      }

      case 'clear-obstacles': {
        const encoder = this.gpu.device.createCommandEncoder({ label: 'op:clear-obstacles' });
        this.grid.solid.clear(encoder);
        this.solver.markSolidDirty();
        this.encodeBoundaryAndProject(encoder);
        this.gpu.device.queue.submit([encoder.finish()]);
        break;
      }

      case 'step': {
        await this.step(op.count, op.dt ?? this.config.dt, false);
        break;
      }

      case 'config': {
        await this.setConfig(op.patch, false);
        break;
      }

      case 'preset': {
        await this.loadPreset(op.name, false);
        break;
      }
    }

    if (record) {
      this.recipeLog.push(structuredClone(op));
    }
  }

  async runRecipe(ops: RecipeOp[]): Promise<SimMetrics> {
    for (const op of ops) {
      await this.applyOp(op, true);
    }
    await this.gpu.device.queue.onSubmittedWorkDone();
    return this.getMetrics();
  }

  render(): void {
    this.renderer.renderToCanvas(
      this.grid,
      this.config.viewMode,
      this.config.tiledPreview,
      this.config.bcX,
      this.config.bcY,
      this.config.viewGain,
    );
  }

  async capturePNG(opts: { viewMode?: ViewMode; tiled?: boolean; size?: number } = {}): Promise<string> {
    return this.renderer.capturePNG(
      this.grid,
      opts.viewMode ?? this.config.viewMode,
      opts.tiled ?? this.config.tiledPreview,
      this.config.bcX,
      this.config.bcY,
      this.config.viewGain,
      opts.size ?? Math.max(512, this.grid.n),
    );
  }

  async getMetrics(): Promise<SimMetrics> {
    const raw = await this.metricsCollector.measure();
    return {
      step: this.stepCount,
      simTime: this.simTime,
      simRes: this.grid.n,
      maxDivergence: raw.maxDivergence,
      meanDivergence: raw.meanDivergence,
      maxSpeed: raw.maxSpeed,
      kineticEnergy: raw.kineticEnergy,
      enstrophy: raw.enstrophy,
      nanCount: raw.nanCount,
      fluidCells: raw.fluidCells,
      lastStepMs: this.lastStepMs,
      fps: this.fps,
    };
  }

  async readField(field: InspectableField, rect?: FieldRect): Promise<Float32Array> {
    const n = this.grid.n;
    let buf: StorageBuffer;
    let width = n;
    let height = n;
    let components = 1;

    switch (field) {
      case 'u':
        buf = this.grid.u.read;
        width = n + 1;
        height = n;
        break;
      case 'v':
        buf = this.grid.v.read;
        width = n;
        height = n + 1;
        break;
      case 'p':
        buf = this.grid.p;
        break;
      case 'div':
        buf = this.grid.div;
        break;
      case 'vort':
        buf = this.grid.vort;
        break;
      case 'solid':
        buf = this.grid.solid;
        break;
      case 'dye':
        buf = this.grid.dye.read;
        components = 4;
        break;
    }

    const full = await buf.readFloat32(0, width * height * components);
    if (!rect) return full;

    const x0 = Math.max(0, Math.min(width - 1, Math.floor(rect.x)));
    const y0 = Math.max(0, Math.min(height - 1, Math.floor(rect.y)));
    const rw = Math.max(0, Math.min(width - x0, Math.floor(rect.width)));
    const rh = Math.max(0, Math.min(height - y0, Math.floor(rect.height)));

    const out = new Float32Array(rw * rh * components);
    for (let row = 0; row < rh; row++) {
      const srcOffset = ((y0 + row) * width + x0) * components;
      const dstOffset = row * rw * components;
      out.set(full.subarray(srcOffset, srcOffset + rw * components), dstOffset);
    }
    return out;
  }

  destroy(): void {
    this.metricsCollector.destroy();
    this.solver.destroy();
    this.grid.destroy();
    this.renderer.destroy();
    this.simParamsBuf.destroy();
    this.viscParamsRed.destroy();
    this.viscParamsBlack.destroy();
    this.interactBuf.destroy();
  }
}
