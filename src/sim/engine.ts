import type { GpuContext } from '../gpu/context';
import { StorageBuffer, UniformBuffer } from '../gpu/bufferPool';
import { ComputeKernel } from '../gpu/compute';
import { MacGrid } from './grid';
import { MultigridSolver } from './multigrid';
import { MetricsCollector } from './metrics';
import { FluidRenderer } from './renderer';
import { FlowMapSystem, MAX_LFM_WINDOW } from './flowMap';
import { SeededRng } from './prng';
import { computeInflowMask } from './inflowMask';
import {
  DEFAULT_SIM_CONFIG,
  VALID_ADVECTION_MODES,
  VALID_BOUNDARY_MODES,
  VALID_INK_RES,
  VALID_PRESETS,
  VALID_SIM_RES,
  VALID_VIEW_MODES,
  VALID_WALL_SLIP_MODES,
  boundaryModeToInt,
  computeViscositySorParams,
  getDefaultBoundaryModes,
  getDefaultPresetBuoyancy,
  isValidAdvectionMode,
  isValidBoundaryMode,
  isValidInkRes,
  isValidPreset,
  isValidSimRes,
  isValidViewMode,
  isValidWallSlipMode,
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
import viscosityWgsl from './shaders/viscosity.wgsl?raw';
import divProjectWgsl from './shaders/divergence_project.wgsl?raw';
import interactWgsl from './shaders/interact.wgsl?raw';

const PRESET_TO_INT: Record<PresetName, number> = {
  swirl: 0,
  'vortex-pair': 1,
  'shear-jet': 2,
  'channel-obstacle': 3,
  'rayleigh-taylor': 4,
};

const RECIPE_STATE_KEYS = [
  'simRes',
  'inkRes',
  'advectionMode',
  'lfmWindow',
  'reinitThreshold',
  'localReinit',
  'buoyancy',
  'seed',
  'dt',
  'damping',
  'viscosity',
  'wallSlip',
  'inflowSpeed',
  'mgpcgIters',
  'mgPreSmooth',
  'mgPostSmooth',
  'mgCoarseIters',
] as const;

const KNOWN_CONFIG_KEYS = new Set<string>(Object.keys(DEFAULT_SIM_CONFIG));

function assertFiniteNumber(val: unknown, name: string): number {
  if (typeof val !== 'number' || !Number.isFinite(val)) {
    throw new Error(`Invalid ${name} "${String(val)}". Expected a finite number.`);
  }
  return val;
}

function validateConfigPatch(patch: Partial<SimConfig>): void {
  if (!patch || typeof patch !== 'object' || Array.isArray(patch)) {
    throw new Error('Config patch must be a plain object.');
  }
  const raw = patch as Record<string, unknown>;
  for (const key of Object.keys(raw)) {
    if (!KNOWN_CONFIG_KEYS.has(key)) {
      throw new Error(`Unknown config key "${key}".`);
    }
    if (raw[key] === undefined) {
      throw new Error(`Invalid ${key} "undefined". Omit keys instead of passing undefined.`);
    }
  }
  if ('simRes' in raw && !isValidSimRes(patch.simRes)) {
    throw new Error(
      `Invalid simRes "${String(patch.simRes)}". Expected one of: ${VALID_SIM_RES.join(', ')}`,
    );
  }
  if ('inkRes' in raw && !isValidInkRes(patch.inkRes)) {
    throw new Error(
      `Invalid inkRes "${String(patch.inkRes)}". Expected one of: ${VALID_INK_RES.join(', ')}`,
    );
  }
  if ('advectionMode' in raw && !isValidAdvectionMode(patch.advectionMode)) {
    throw new Error(
      `Invalid advectionMode "${String(patch.advectionMode)}". Expected one of: ${VALID_ADVECTION_MODES.join(', ')}`,
    );
  }
  if (
    'lfmWindow' in raw &&
    (!Number.isInteger(patch.lfmWindow) ||
      (patch.lfmWindow as number) < 1 ||
      (patch.lfmWindow as number) > MAX_LFM_WINDOW)
  ) {
    throw new Error(
      `Invalid lfmWindow "${String(patch.lfmWindow)}". Expected an integer in [1, ${MAX_LFM_WINDOW}].`,
    );
  }
  if (
    'reinitThreshold' in raw &&
    (typeof patch.reinitThreshold !== 'number' ||
      !Number.isFinite(patch.reinitThreshold) ||
      patch.reinitThreshold <= 0)
  ) {
    throw new Error(
      `Invalid reinitThreshold "${String(patch.reinitThreshold)}". Expected a positive finite number.`,
    );
  }
  if ('localReinit' in raw && typeof patch.localReinit !== 'boolean') {
    throw new Error(`Invalid localReinit "${String(patch.localReinit)}". Expected a boolean.`);
  }
  if ('buoyancy' in raw && (typeof patch.buoyancy !== 'number' || !Number.isFinite(patch.buoyancy))) {
    throw new Error(`Invalid buoyancy "${String(patch.buoyancy)}". Expected a finite number.`);
  }
  if ('preset' in raw && !isValidPreset(patch.preset)) {
    throw new Error(
      `Invalid preset "${String(patch.preset)}". Expected one of: ${VALID_PRESETS.join(', ')}`,
    );
  }
  if ('bcX' in raw && !isValidBoundaryMode(patch.bcX)) {
    throw new Error(
      `Invalid bcX "${String(patch.bcX)}". Expected one of: ${VALID_BOUNDARY_MODES.join(', ')}`,
    );
  }
  if ('bcY' in raw && !isValidBoundaryMode(patch.bcY)) {
    throw new Error(
      `Invalid bcY "${String(patch.bcY)}". Expected one of: ${VALID_BOUNDARY_MODES.join(', ')}`,
    );
  }
  if ('wallSlip' in raw && !isValidWallSlipMode(patch.wallSlip)) {
    throw new Error(
      `Invalid wallSlip "${String(patch.wallSlip)}". Expected one of: ${VALID_WALL_SLIP_MODES.join(', ')}`,
    );
  }
  if ('viewMode' in raw && !isValidViewMode(patch.viewMode)) {
    throw new Error(
      `Invalid viewMode "${String(patch.viewMode)}". Expected one of: ${VALID_VIEW_MODES.join(', ')}`,
    );
  }
  if ('dt' in raw && (typeof patch.dt !== 'number' || !Number.isFinite(patch.dt) || patch.dt <= 0)) {
    throw new Error(`Invalid dt "${String(patch.dt)}". Expected a positive finite number.`);
  }
  if ('damping' in raw && (typeof patch.damping !== 'number' || !Number.isFinite(patch.damping) || patch.damping < 0)) {
    throw new Error(`Invalid damping "${String(patch.damping)}". Expected a non-negative finite number.`);
  }
  if (
    'viscosity' in raw &&
    (typeof patch.viscosity !== 'number' || !Number.isFinite(patch.viscosity) || patch.viscosity < 0)
  ) {
    throw new Error(`Invalid viscosity "${String(patch.viscosity)}". Expected a non-negative finite number.`);
  }
  if ('inflowSpeed' in raw && (typeof patch.inflowSpeed !== 'number' || !Number.isFinite(patch.inflowSpeed))) {
    throw new Error(`Invalid inflowSpeed "${String(patch.inflowSpeed)}". Expected a finite number.`);
  }
  if ('mgpcgIters' in raw && (!Number.isInteger(patch.mgpcgIters) || (patch.mgpcgIters as number) < 0)) {
    throw new Error(`Invalid mgpcgIters "${String(patch.mgpcgIters)}". Expected a non-negative integer.`);
  }
  if ('mgPreSmooth' in raw && (!Number.isInteger(patch.mgPreSmooth) || (patch.mgPreSmooth as number) < 1)) {
    throw new Error(`Invalid mgPreSmooth "${String(patch.mgPreSmooth)}". Expected an integer >= 1.`);
  }
  if ('mgPostSmooth' in raw && (!Number.isInteger(patch.mgPostSmooth) || (patch.mgPostSmooth as number) < 1)) {
    throw new Error(`Invalid mgPostSmooth "${String(patch.mgPostSmooth)}". Expected an integer >= 1.`);
  }
  if ('mgCoarseIters' in raw && (!Number.isInteger(patch.mgCoarseIters) || (patch.mgCoarseIters as number) < 2)) {
    throw new Error(`Invalid mgCoarseIters "${String(patch.mgCoarseIters)}". Expected an integer >= 2.`);
  }
  if ('seed' in raw && (typeof patch.seed !== 'number' || !Number.isFinite(patch.seed))) {
    throw new Error(`Invalid seed "${String(patch.seed)}". Expected a finite number.`);
  }
  if (
    'brushRadius' in raw &&
    (typeof patch.brushRadius !== 'number' || !Number.isFinite(patch.brushRadius) || patch.brushRadius <= 0)
  ) {
    throw new Error(`Invalid brushRadius "${String(patch.brushRadius)}". Expected a positive finite number.`);
  }
  if (
    'stirStrength' in raw &&
    (typeof patch.stirStrength !== 'number' || !Number.isFinite(patch.stirStrength) || patch.stirStrength < 0)
  ) {
    throw new Error(`Invalid stirStrength "${String(patch.stirStrength)}". Expected a non-negative finite number.`);
  }
  if (
    'viewGain' in raw &&
    (typeof patch.viewGain !== 'number' || !Number.isFinite(patch.viewGain) || patch.viewGain <= 0)
  ) {
    throw new Error(`Invalid viewGain "${String(patch.viewGain)}". Expected a positive finite number.`);
  }
  if ('tiledPreview' in raw && typeof patch.tiledPreview !== 'boolean') {
    throw new Error(`Invalid tiledPreview "${String(patch.tiledPreview)}". Expected a boolean.`);
  }
  if ('dyeColor' in raw && typeof patch.dyeColor !== 'string') {
    throw new Error(`Invalid dyeColor "${String(patch.dyeColor)}". Expected a hex color string.`);
  }
}

function validateRecipeOp(op: RecipeOp): void {
  if (!op || typeof op !== 'object') {
    throw new Error('Recipe op must be an object.');
  }
  switch (op.type) {
    case 'stir': {
      assertFiniteNumber(op.x0, 'stir.x0');
      assertFiniteNumber(op.y0, 'stir.y0');
      assertFiniteNumber(op.x1, 'stir.x1');
      assertFiniteNumber(op.y1, 'stir.y1');
      const r = assertFiniteNumber(op.radius, 'stir.radius');
      if (r <= 0) throw new Error(`Invalid stir.radius "${r}". Expected a positive number.`);
      assertFiniteNumber(op.strength, 'stir.strength');
      if (op.project !== undefined && typeof op.project !== 'boolean') {
        throw new Error(`Invalid stir.project "${String(op.project)}". Expected a boolean.`);
      }
      return;
    }
    case 'splat-dye': {
      assertFiniteNumber(op.x, 'splat-dye.x');
      assertFiniteNumber(op.y, 'splat-dye.y');
      if (op.x1 !== undefined) assertFiniteNumber(op.x1, 'splat-dye.x1');
      if (op.y1 !== undefined) assertFiniteNumber(op.y1, 'splat-dye.y1');
      const r = assertFiniteNumber(op.radius, 'splat-dye.radius');
      if (r <= 0) throw new Error(`Invalid splat-dye.radius "${r}". Expected a positive number.`);
      if (
        !Array.isArray(op.color) ||
        op.color.length !== 3 ||
        !op.color.every((c) => typeof c === 'number' && Number.isFinite(c))
      ) {
        throw new Error(`Invalid splat-dye.color "${String(op.color)}". Expected [r, g, b] finite numbers.`);
      }
      return;
    }
    case 'set-obstacle': {
      assertFiniteNumber(op.x, 'set-obstacle.x');
      assertFiniteNumber(op.y, 'set-obstacle.y');
      if (op.x1 !== undefined) assertFiniteNumber(op.x1, 'set-obstacle.x1');
      if (op.y1 !== undefined) assertFiniteNumber(op.y1, 'set-obstacle.y1');
      const r = assertFiniteNumber(op.radius, 'set-obstacle.radius');
      if (r <= 0) throw new Error(`Invalid set-obstacle.radius "${r}". Expected a positive number.`);
      if (typeof op.solid !== 'boolean') {
        throw new Error(`Invalid set-obstacle.solid "${String(op.solid)}". Expected a boolean.`);
      }
      if (op.project !== undefined && typeof op.project !== 'boolean') {
        throw new Error(`Invalid set-obstacle.project "${String(op.project)}". Expected a boolean.`);
      }
      return;
    }
    case 'clear-obstacles':
      return;
    case 'step': {
      const c = assertFiniteNumber(op.count, 'step.count');
      if (c < 0) throw new Error(`Invalid step count "${c}". Expected a non-negative finite number.`);
      if (op.dt !== undefined) {
        const dt = assertFiniteNumber(op.dt, 'step.dt');
        if (dt <= 0) throw new Error(`Invalid step dt "${dt}". Expected a positive finite number.`);
      }
      return;
    }
    case 'config':
      validateConfigPatch(op.patch);
      return;
    case 'preset':
      if (!isValidPreset(op.name)) {
        throw new Error(`Invalid preset "${String(op.name)}". Expected one of: ${VALID_PRESETS.join(', ')}`);
      }
      if (op.keepBoundaries !== undefined && typeof op.keepBoundaries !== 'boolean') {
        throw new Error(`Invalid preset.keepBoundaries "${String(op.keepBoundaries)}". Expected a boolean.`);
      }
      if (op.keepBuoyancy !== undefined && typeof op.keepBuoyancy !== 'boolean') {
        throw new Error(`Invalid preset.keepBuoyancy "${String(op.keepBuoyancy)}". Expected a boolean.`);
      }
      return;
    default: {
      const badType = (op as { type?: unknown }).type;
      throw new Error(`Unknown recipe op type: "${String(badType)}"`);
    }
  }
}

export class SimulationEngine {
  readonly gpu: GpuContext;
  private config: SimConfig;
  private grid: MacGrid;
  private solver: MultigridSolver;
  private metricsCollector: MetricsCollector;
  private readonly renderer: FluidRenderer;
  private readonly flowMap: FlowMapSystem;
  private readonly rng: SeededRng;

  private readonly bcKernels: Record<'bc_u' | 'bc_v', ComputeKernel>;
  private readonly advectKernels: Record<'advect_u' | 'advect_v', ComputeKernel>;
  private readonly viscKernels: Record<'diffuse_u' | 'diffuse_v', ComputeKernel>;
  private readonly divProjKernels: Record<
    'compute_div_rhs' | 'project_u' | 'project_v' | 'compute_div_and_vort',
    ComputeKernel
  >;
  private readonly interactKernels: Record<
    | 'stir_u'
    | 'stir_v'
    | 'splat_dye'
    | 'paint_obstacle'
    | 'init_preset_solid'
    | 'init_preset_dye'
    | 'init_preset_u'
    | 'init_preset_v',
    ComputeKernel
  >;

  private readonly simParamsBuf: UniformBuffer;
  private readonly simParamsHalfBuf: UniformBuffer;
  private readonly simParamsData = new ArrayBuffer(32);
  private readonly simParamsU32 = new Uint32Array(this.simParamsData);
  private readonly simParamsF32 = new Float32Array(this.simParamsData);

  private readonly viscParamsRed: UniformBuffer;
  private readonly viscParamsBlack: UniformBuffer;
  private viscIters = 6;

  private readonly interactBuf: UniformBuffer;
  private readonly interactInkBuf: UniformBuffer;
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

  private exclusiveChain: Promise<void> = Promise.resolve();
  private busyCount = 0;
  private pendingInteractiveOps: RecipeOp[] = [];
  private interactiveFlushActive = false;
  private interactiveRenderDirty = false;
  private pendingObstacleFinalize = false;
  private pendingVelWindowReset = false;
  private destroyed = false;
  private renderDirty = true;
  private diagnosticsDirty = true;

  private constructor(
    gpu: GpuContext,
    config: SimConfig,
    grid: MacGrid,
    solver: MultigridSolver,
    metricsCollector: MetricsCollector,
    renderer: FluidRenderer,
    flowMap: FlowMapSystem,
    bcKernels: SimulationEngine['bcKernels'],
    advectKernels: SimulationEngine['advectKernels'],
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
    this.flowMap = flowMap;
    this.rng = new SeededRng(config.seed);

    this.bcKernels = bcKernels;
    this.advectKernels = advectKernels;
    this.viscKernels = viscKernels;
    this.divProjKernels = divProjKernels;
    this.interactKernels = interactKernels;

    this.simParamsBuf = new UniformBuffer(gpu, 'sim:params', 32);
    this.simParamsHalfBuf = new UniformBuffer(gpu, 'sim:paramsHalf', 32);
    this.viscParamsRed = new UniformBuffer(gpu, 'visc:params:red', 32);
    this.viscParamsBlack = new UniformBuffer(gpu, 'visc:params:black', 32);
    this.interactBuf = new UniformBuffer(gpu, 'interact:params', 64);
    this.interactInkBuf = new UniformBuffer(gpu, 'interact:inkParams', 64);

    this.solver.setBoundaryModes(this.config.bcX, this.config.bcY);
    this.writeSimParams(this.config.dt);
  }

  static async create(
    gpu: GpuContext,
    initialConfig: Partial<SimConfig> = {},
  ): Promise<SimulationEngine> {
    validateConfigPatch(initialConfig);
    const preset = initialConfig.preset ?? DEFAULT_SIM_CONFIG.preset;
    const presetBcs = getDefaultBoundaryModes(preset);
    const presetBuoyancy = getDefaultPresetBuoyancy(preset);
    const config: SimConfig = {
      ...DEFAULT_SIM_CONFIG,
      ...presetBcs,
      buoyancy: presetBuoyancy,
      ...initialConfig,
    };
    const grid = new MacGrid(gpu, config.simRes);

    const [
      solver,
      metricsCollector,
      renderer,
      flowMap,
      bcKernels,
      advectKernels,
      viscKernels,
      divProjKernels,
      interactKernels,
    ] = await Promise.all([
      MultigridSolver.create(gpu, grid),
      MetricsCollector.create(gpu, grid),
      FluidRenderer.create(gpu),
      FlowMapSystem.create(gpu, config.simRes, config.inkRes),
      ComputeKernel.createMany(gpu, 'mac_bc.wgsl', macBcWgsl, ['bc_u', 'bc_v'] as const),
      ComputeKernel.createMany(gpu, 'advect.wgsl', advectWgsl, ['advect_u', 'advect_v'] as const),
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
        'init_preset_solid',
        'init_preset_dye',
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
      flowMap,
      bcKernels,
      advectKernels,
      viscKernels,
      divProjKernels,
      interactKernels,
    );
    await engine.loadPresetUnlocked(config.preset, true, false);
    return engine;
  }

  /**
   * True while an async simulation mutation (step, runRecipe, setConfig, loadPreset, reset, applyOp)
   * holds the exclusive lock; used by the rAF loop to avoid interleaving mutations.
   */
  isBusy(): boolean {
    return this.busyCount > 0;
  }

  private async runExclusive<T>(fn: () => Promise<T>, drainInteractive = true): Promise<T> {
    this.busyCount++;
    const prev = this.exclusiveChain;
    let release!: () => void;
    this.exclusiveChain = new Promise<void>((resolve) => {
      release = resolve;
    });
    try {
      await prev;
      if (drainInteractive && this.pendingInteractiveOps.length > 0) {
        await this.drainInteractiveOpsUnlocked();
      }
      return await fn();
    } finally {
      this.busyCount--;
      release();
    }
  }

  private async drainInteractiveOpsUnlocked(): Promise<boolean> {
    if (this.pendingInteractiveOps.length === 0) return false;
    while (this.pendingInteractiveOps.length > 0) {
      const batch = this.pendingInteractiveOps.splice(0, this.pendingInteractiveOps.length);
      await this.applyOpBatchUnlocked(batch, true);
    }
    this.interactiveRenderDirty = true;
    return true;
  }

  /**
   * Queues interactive pointer ops to be coalesced and flushed in strict FIFO order.
   * Subsequent serialized engine calls automatically drain queued interactive ops first
   * so reads, steps, or resets never cut in line ahead of a stroke, while GPU backpressure
   * waits outside the lock so interactive stepping never freezes during a drag.
   */
  enqueueInteractiveOps(ops: RecipeOp[]): void {
    if (ops.length === 0 || this.destroyed) return;
    this.pendingInteractiveOps.push(...ops);
    if (this.interactiveFlushActive) return;
    this.interactiveFlushActive = true;
    queueMicrotask(() => {
      void this.runInteractiveFlushLoop();
    });
  }

  private async runInteractiveFlushLoop(): Promise<void> {
    try {
      while (!this.destroyed && (this.pendingInteractiveOps.length > 0 || this.interactiveRenderDirty)) {
        const shouldWaitGpu = await this.runExclusive(async () => {
          const hadOps = await this.drainInteractiveOpsUnlocked();
          if (hadOps || this.interactiveRenderDirty) {
            this.interactiveRenderDirty = false;
            return true;
          }
          return false;
        }, false);
        if (!shouldWaitGpu || this.destroyed) break;
        await this.gpu.device.queue.onSubmittedWorkDone();
        if (!this.destroyed && !this.isBusy()) {
          this.render();
        }
      }
    } finally {
      this.interactiveFlushActive = false;
      if (!this.destroyed && this.pendingInteractiveOps.length > 0) {
        this.interactiveFlushActive = true;
        queueMicrotask(() => {
          void this.runInteractiveFlushLoop();
        });
      }
    }
  }

  onConfigChange(listener: (cfg: SimConfig) => void): () => void {
    this.configListeners.add(listener);
    return () => this.configListeners.delete(listener);
  }

  private markStateDirty(): void {
    this.renderDirty = true;
    this.diagnosticsDirty = true;
  }

  markRenderDirty(): void {
    this.renderDirty = true;
  }

  needsRender(): boolean {
    return this.renderDirty;
  }

  needsDiagnostics(): boolean {
    return this.diagnosticsDirty;
  }

  private emitConfig(): void {
    this.markStateDirty();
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
    if (!this.paused) {
      this.paused = true;
      this.diagnosticsDirty = true;
    }
  }

  resume(): void {
    this.paused = false;
  }

  setFps(fps: number): void {
    this.fps = fps;
  }

  recordInteractiveStepDuration(ms: number): void {
    if (Number.isFinite(ms) && ms >= 0) {
      this.lastStepMs = this.lastStepMs > 0 ? this.lastStepMs * 0.8 + ms * 0.2 : ms;
    }
  }

  setSeed(seed: number): void {
    if (!Number.isFinite(seed)) {
      throw new Error(`Invalid seed "${String(seed)}". Expected a finite number.`);
    }
    this.config.seed = seed >>> 0;
    this.rng.reseed(this.config.seed);
    this.recipeLog.push({ type: 'config', patch: { seed: this.config.seed } });
    this.emitConfig();
  }

  setViewMode(mode: ViewMode): void {
    if (!isValidViewMode(mode)) {
      throw new Error(
        `Invalid viewMode "${String(mode)}". Expected one of: ${VALID_VIEW_MODES.join(', ')}`,
      );
    }
    this.config.viewMode = mode;
    this.emitConfig();
  }

  exportRecipe(): RecipeOp[] {
    return this.recipeLog.map((op) => structuredClone(op));
  }

  private recordStep(count: number, dt: number): void {
    const steps = Math.floor(count);
    if (steps <= 0) return;
    const last = this.recipeLog[this.recipeLog.length - 1];
    if (last && last.type === 'step' && Math.abs((last.dt ?? this.config.dt) - dt) < 1e-9) {
      last.count += steps;
    } else {
      this.recipeLog.push({ type: 'step', count: steps, dt });
    }
  }

  private buildInitialRecipe(name: PresetName): RecipeOp[] {
    const patch: Partial<SimConfig> = {
      bcX: this.config.bcX,
      bcY: this.config.bcY,
    };
    for (const key of RECIPE_STATE_KEYS) {
      (patch as Record<string, unknown>)[key] = this.config[key];
    }
    return [
      { type: 'config', patch },
      { type: 'preset', name, keepBoundaries: true, keepBuoyancy: true },
    ];
  }

  async setConfig(patch: Partial<SimConfig>, record = true): Promise<void> {
    return this.runExclusive(() => this.setConfigUnlocked(patch, record));
  }

  private async setConfigUnlocked(patch: Partial<SimConfig>, record: boolean): Promise<void> {
    validateConfigPatch(patch);

    const prevRes = this.config.simRes;
    const prevInkRes = this.config.inkRes;
    const prevPreset = this.config.preset;
    const prevBcX = this.config.bcX;
    const prevBcY = this.config.bcY;
    const prevInflowSpeed = this.config.inflowSpeed;
    const prevAdvection = this.config.advectionMode;
    const prevDamping = this.config.damping;
    const prevViscosity = this.config.viscosity;
    const prevBuoyancy = this.config.buoyancy;
    const prevWallSlip = this.config.wallSlip;
    const prevLfmWindow = this.config.lfmWindow;

    if (patch.preset !== undefined && patch.preset !== prevPreset) {
      const defaults = getDefaultBoundaryModes(patch.preset);
      if (patch.bcX === undefined) this.config.bcX = defaults.bcX;
      if (patch.bcY === undefined) this.config.bcY = defaults.bcY;
      if (patch.buoyancy === undefined) this.config.buoyancy = getDefaultPresetBuoyancy(patch.preset);
    }

    Object.assign(this.config, patch);

    if (patch.seed !== undefined) {
      this.config.seed = this.config.seed >>> 0;
      this.rng.reseed(this.config.seed);
    }

    let didResetGrid = false;
    if (this.config.simRes !== prevRes) {
      await this.reallocateGrid(this.config.simRes, this.config.inkRes);
      didResetGrid = true;
    } else if (this.config.inkRes !== prevInkRes) {
      await this.gpu.device.queue.onSubmittedWorkDone();
      this.flowMap.reallocateInk(this.config.inkRes);
      this.renderer.clearCache();
      this.clearKernelBindCaches();
      await this.loadPresetUnlocked(this.config.preset, false, false);
      didResetGrid = true;
    } else if (patch.preset !== undefined && patch.preset !== prevPreset) {
      await this.loadPresetUnlocked(this.config.preset, false, false);
      didResetGrid = true;
    } else {
      this.solver.setBoundaryModes(this.config.bcX, this.config.bcY);
      this.writeSimParams(this.config.dt);
      const bcChanged = this.config.bcX !== prevBcX || this.config.bcY !== prevBcY;
      const inflowChanged =
        this.config.inflowSpeed !== prevInflowSpeed &&
        (this.config.bcX === 'inflow' || this.config.bcY === 'inflow');
      const advectionChanged = this.config.advectionMode !== prevAdvection;
      const physicsChanged =
        this.config.damping !== prevDamping ||
        this.config.viscosity !== prevViscosity ||
        this.config.buoyancy !== prevBuoyancy ||
        this.config.wallSlip !== prevWallSlip;
      const windowShrunk = this.config.lfmWindow < prevLfmWindow;

      if (bcChanged || inflowChanged) {
        if (bcChanged) {
          await this.refreshInflowMask(true);
        }
        const encoder = this.gpu.device.createCommandEncoder({ label: 'config:bc-reproject' });
        this.encodeBoundaryAndProject(encoder);
        this.flowMap.resetVelocityWindow(encoder, this.grid);
        if (bcChanged || advectionChanged) {
          this.flowMap.resetInkMaps(encoder, true, false);
        }
        this.gpu.device.queue.submit([encoder.finish()]);
        await this.gpu.device.queue.onSubmittedWorkDone();
      } else if (advectionChanged || windowShrunk || physicsChanged) {
        const encoder = this.gpu.device.createCommandEncoder({ label: 'config:flowmap-reset' });
        this.flowMap.resetVelocityWindow(encoder, this.grid);
        if (advectionChanged) {
          this.flowMap.resetInkMaps(encoder, true, false);
        }
        this.gpu.device.queue.submit([encoder.finish()]);
        await this.gpu.device.queue.onSubmittedWorkDone();
      }
    }

    if (record) {
      if (didResetGrid) {
        // Resizing or switching preset resets the tray to step 0; start a clean self-contained recipe
        this.recipeLog = this.buildInitialRecipe(this.config.preset);
      } else {
        this.recipeLog.push({ type: 'config', patch: structuredClone(patch) });
      }
    }
    this.emitConfig();
  }

  private async reallocateGrid(newRes: SimConfig['simRes'], newInkRes: SimConfig['inkRes']): Promise<void> {
    // Wait for any already-submitted interactive frame to finish using old buffers before destroying them
    await this.gpu.device.queue.onSubmittedWorkDone();

    const oldGrid = this.grid;
    const oldSolver = this.solver;
    const oldMetrics = this.metricsCollector;

    this.grid = new MacGrid(this.gpu, newRes);
    this.solver = await MultigridSolver.create(this.gpu, this.grid);
    this.metricsCollector = await MetricsCollector.create(this.gpu, this.grid);
    this.flowMap.reallocateSim(newRes);
    if (newInkRes !== this.flowMap.inkRes) {
      this.flowMap.reallocateInk(newInkRes);
    }

    this.solver.setBoundaryModes(this.config.bcX, this.config.bcY);
    this.renderer.clearCache();
    this.clearKernelBindCaches();

    oldMetrics.destroy();
    oldSolver.destroy();
    oldGrid.destroy();

    this.writeSimParams(this.config.dt);
    // Preserve current bcX/bcY across resolution changes
    await this.loadPresetUnlocked(this.config.preset, false, false);
  }

  private clearKernelBindCaches(): void {
    this.bcKernels.bc_u.clearBindGroupCache();
    this.bcKernels.bc_v.clearBindGroupCache();
    this.advectKernels.advect_u.clearBindGroupCache();
    this.advectKernels.advect_v.clearBindGroupCache();
    this.viscKernels.diffuse_u.clearBindGroupCache();
    this.viscKernels.diffuse_v.clearBindGroupCache();
    this.divProjKernels.compute_div_rhs.clearBindGroupCache();
    this.divProjKernels.project_u.clearBindGroupCache();
    this.divProjKernels.project_v.clearBindGroupCache();
    this.divProjKernels.compute_div_and_vort.clearBindGroupCache();
    for (const k of Object.values(this.interactKernels)) {
      k.clearBindGroupCache();
    }
    this.flowMap.clearBindCaches();
  }

  private async refreshInflowMask(readSolidFromGpu: boolean): Promise<void> {
    const n = this.grid.n;
    const hasInflow = this.config.bcX === 'inflow' || this.config.bcY === 'inflow';
    if (!readSolidFromGpu || !hasInflow) {
      const ones = new Float32Array(2 * n);
      ones.fill(1.0);
      this.grid.inflowMask.write(ones);
      return;
    }
    const solid = await this.grid.solid.readFloat32(0, n * n);
    const { mask } = computeInflowMask(solid, n, this.config.bcX, this.config.bcY);
    this.grid.inflowMask.write(mask);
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

    // Separate half-step uniform for LFM midpoint Semi-Lagrangian predictor (never overwrites simParamsBuf)
    this.simParamsF32[4] = dt * 0.5;
    this.simParamsHalfBuf.write(new Uint8Array(this.simParamsData));
    this.simParamsF32[4] = dt;

    const alpha = Math.max(0, this.config.viscosity) * dt * this.grid.n * this.grid.n;
    const sor = computeViscositySorParams(alpha);
    this.viscIters = sor.iters;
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
      f32[7] = sor.omega;
      buf.write(new Uint8Array(ab));
    };
    writeVisc(this.viscParamsRed, 0);
    writeVisc(this.viscParamsBlack, 1);
  }

  private writeInteractParams(
    opts: {
      n?: number;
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
    },
    target: UniformBuffer = this.interactBuf,
  ): void {
    this.interactU32[0] = opts.n ?? this.grid.n;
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
    target.write(new Uint8Array(this.interactData));
  }

  async loadPreset(
    name: PresetName,
    record = true,
    applyBoundaryDefaults = true,
    applyBuoyancyDefault = applyBoundaryDefaults,
  ): Promise<void> {
    return this.runExclusive(() =>
      this.loadPresetUnlocked(name, record, applyBoundaryDefaults, applyBuoyancyDefault),
    );
  }

  private async loadPresetUnlocked(
    name: PresetName,
    record: boolean,
    applyBoundaryDefaults: boolean,
    applyBuoyancyDefault = applyBoundaryDefaults,
  ): Promise<void> {
    if (!isValidPreset(name)) {
      throw new Error(`Invalid preset "${String(name)}". Expected one of: ${VALID_PRESETS.join(', ')}`);
    }

    this.config.preset = name;
    this.pendingObstacleFinalize = false;
    this.pendingVelWindowReset = false;

    if (applyBoundaryDefaults) {
      const defaults = getDefaultBoundaryModes(name);
      this.config.bcX = defaults.bcX;
      this.config.bcY = defaults.bcY;
    }
    if (applyBuoyancyDefault) {
      this.config.buoyancy = getDefaultPresetBuoyancy(name);
    }

    this.solver.setBoundaryModes(this.config.bcX, this.config.bcY);
    this.writeSimParams(this.config.dt);

    this.rng.reseed(this.config.seed);
    const phase = this.rng.next() * Math.PI * 2;

    const n = this.grid.n;
    const m = this.flowMap.inkRes;
    this.writeInteractParams(
      {
        n,
        mode: PRESET_TO_INT[name],
        strength: phase,
        fx: this.config.inflowSpeed,
      },
      this.interactBuf,
    );
    this.writeInteractParams(
      {
        n: m,
        mode: PRESET_TO_INT[name],
        strength: phase,
      },
      this.interactInkBuf,
    );

    {
      const encoder = this.gpu.device.createCommandEncoder({ label: `preset:init:${name}` });
      this.grid.clearAll(encoder);
      this.flowMap.dye.clearBoth(encoder);

      const pass = encoder.beginComputePass({ label: `preset:init:${name}` });
      this.interactKernels.init_preset_solid.dispatch2D(
        pass,
        [this.interactBuf, null, null, null, this.grid.solid],
        n,
        n,
      );
      this.interactKernels.init_preset_dye.dispatch2D(
        pass,
        [this.interactInkBuf, null, null, this.flowMap.dye.read],
        m,
        m,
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
      this.gpu.device.queue.submit([encoder.finish()]);
    }

    await this.refreshInflowMask(true);

    {
      const encoder = this.gpu.device.createCommandEncoder({ label: `preset:project:${name}` });
      this.solver.markSolidDirty();
      this.encodeBoundaryAndProject(encoder);
      this.flowMap.resetVelocityWindow(encoder, this.grid);
      this.flowMap.resetInkMaps(encoder, true, true);
      this.gpu.device.queue.submit([encoder.finish()]);
    }
    await this.gpu.device.queue.onSubmittedWorkDone();

    this.stepCount = 0;
    this.simTime = 0;
    if (record) {
      this.recipeLog = this.buildInitialRecipe(name);
    }
    this.emitConfig();
  }

  async reset(): Promise<void> {
    return this.runExclusive(() => this.loadPresetUnlocked(this.config.preset, true, false));
  }

  private encodeBoundaryAndProject(
    encoder: GPUCommandEncoder,
    iters = this.config.mgpcgIters,
    polishIters = 0,
  ): void {
    const n = this.grid.n;

    // Enforce MAC BCs
    {
      const pass = encoder.beginComputePass({ label: 'sim:bc-pre' });
      this.bcKernels.bc_u.dispatch2D(
        pass,
        [this.simParamsBuf, this.grid.u.read, null, this.grid.solid, this.grid.inflowMask],
        n + 1,
        n,
      );
      this.bcKernels.bc_v.dispatch2D(
        pass,
        [this.simParamsBuf, null, this.grid.v.read, this.grid.solid, this.grid.inflowMask],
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
      iters,
      this.config.mgPreSmooth,
      this.config.mgPostSmooth,
      this.config.mgCoarseIters,
    );

    // Subtract pressure gradient
    {
      const pass = encoder.beginComputePass({ label: 'sim:project' });
      this.divProjKernels.project_u.dispatch2D(
        pass,
        [
          this.simParamsBuf,
          this.grid.u.read,
          null,
          this.grid.p,
          this.grid.solid,
          null,
          null,
          this.grid.inflowMask,
        ],
        n + 1,
        n,
      );
      this.divProjKernels.project_v.dispatch2D(
        pass,
        [
          this.simParamsBuf,
          null,
          this.grid.v.read,
          this.grid.p,
          this.grid.solid,
          null,
          null,
          this.grid.inflowMask,
        ],
        n,
        n + 1,
      );
      if (polishIters <= 0) {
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
      }
      pass.end();
    }

    // Optional iterative-refinement polish pass: eliminates f32 pressure-gradient cancellation
    // when projecting large multi-step covector potentials m = T^T u_0 = u + grad(q).
    if (polishIters > 0) {
      // Stash primary physical pressure in vort (untouched by solver/project, overwritten below)
      this.grid.vort.copyFrom(encoder, this.grid.p);
      {
        const pass = encoder.beginComputePass({ label: 'sim:div-rhs-polish' });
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
      this.solver.encodeSolve(
        encoder,
        polishIters,
        this.config.mgPreSmooth,
        this.config.mgPostSmooth,
        this.config.mgCoarseIters,
      );
      {
        const pass = encoder.beginComputePass({ label: 'sim:project-polish' });
        this.divProjKernels.project_u.dispatch2D(
          pass,
          [
            this.simParamsBuf,
            this.grid.u.read,
            null,
            this.grid.p,
            this.grid.solid,
            null,
            null,
            this.grid.inflowMask,
          ],
          n + 1,
          n,
        );
        this.divProjKernels.project_v.dispatch2D(
          pass,
          [
            this.simParamsBuf,
            null,
            this.grid.v.read,
            this.grid.p,
            this.grid.solid,
            null,
            null,
            this.grid.inflowMask,
          ],
          n,
          n + 1,
        );
        pass.end();
      }
      // Restore primary physical pressure before recomputing final div and vort
      this.grid.p.copyFrom(encoder, this.grid.vort);
      {
        const pass = encoder.beginComputePass({ label: 'sim:div-vort-post' });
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
  }

  private encodeSemiLagrangianVelAdvect(encoder: GPUCommandEncoder, paramsBuf: UniformBuffer): void {
    const n = this.grid.n;
    const pass = encoder.beginComputePass({ label: 'sim:advect-vel' });
    this.advectKernels.advect_u.dispatch2D(
      pass,
      [
        paramsBuf,
        this.grid.u.read,
        this.grid.v.read,
        this.grid.solid,
        this.grid.u.write,
        this.grid.inflowMask,
      ],
      n + 1,
      n,
    );
    this.advectKernels.advect_v.dispatch2D(
      pass,
      [
        paramsBuf,
        this.grid.u.read,
        this.grid.v.read,
        this.grid.solid,
        this.grid.v.write,
        this.grid.inflowMask,
      ],
      n,
      n + 1,
    );
    pass.end();
    this.grid.u.swap();
    this.grid.v.swap();
  }

  private encodeViscosity(encoder: GPUCommandEncoder): void {
    if (this.config.viscosity <= 1e-9) return;
    const n = this.grid.n;
    // Save un-diffused velocity as RHS in the write slot
    this.grid.u.write.copyFrom(encoder, this.grid.u.read);
    this.grid.v.write.copyFrom(encoder, this.grid.v.read);
    const pass = encoder.beginComputePass({ label: 'sim:viscosity' });
    for (let it = 0; it < this.viscIters; it++) {
      this.viscKernels.diffuse_u.dispatch2D(
        pass,
        [this.viscParamsRed, this.grid.u.write, this.grid.u.read, this.grid.solid, this.grid.inflowMask],
        n + 1,
        n,
      );
      this.viscKernels.diffuse_u.dispatch2D(
        pass,
        [this.viscParamsBlack, this.grid.u.write, this.grid.u.read, this.grid.solid, this.grid.inflowMask],
        n + 1,
        n,
      );
      this.viscKernels.diffuse_v.dispatch2D(
        pass,
        [this.viscParamsRed, this.grid.v.write, this.grid.v.read, this.grid.solid, this.grid.inflowMask],
        n,
        n + 1,
      );
      this.viscKernels.diffuse_v.dispatch2D(
        pass,
        [this.viscParamsBlack, this.grid.v.write, this.grid.v.read, this.grid.solid, this.grid.inflowMask],
        n,
        n + 1,
      );
    }
    pass.end();
  }

  /**
   * Advances the simulation by a single timestep on the GPU.
   */
  encodeStep(encoder: GPUCommandEncoder, dt = this.config.dt): void {
    this.writeSimParams(dt);

    if (this.pendingVelWindowReset) {
      this.flowMap.resetVelocityWindow(encoder, this.grid);
      this.pendingVelWindowReset = false;
    }

    const hasBuoyancy = Math.abs(this.config.buoyancy) > 1e-9;
    const hasViscosity = this.config.viscosity > 1e-9;

    if (this.config.advectionMode === 'lfm') {
      // Prepare shared full-step LFM uniform once for this command encoder
      this.flowMap.prepareLfmStepUniform(this.config, dt);

      // 1. Midpoint velocity predictor u^k -> u^{k+1/2} (RK2 SL half-step + half buoyancy + MGPCG)
      this.encodeSemiLagrangianVelAdvect(encoder, this.simParamsHalfBuf);
      if (hasBuoyancy) {
        this.flowMap.encodeBuoyancy(encoder, this.grid, this.config, dt * 0.5, true);
      }
      this.encodeBoundaryAndProject(encoder, Math.min(this.config.mgpcgIters, 6), 0);
      this.flowMap.storeMidpointVelocity(encoder, this.grid);

      // 2. Coupled RK4 backward flow-map + pure SL(2) Jacobian covector pullback through velocity ring
      this.flowMap.encodeLfmVelocityPullback(encoder, this.grid);

      // 3. Apply non-gradient external/viscous impulses and record Duhamel delta into ring buffer.
      // When viscosity is active, project m = u + grad(q) to divergence-free u* BEFORE implicit
      // diffusion so wall/obstacle Laplacian stencils never diffuse the multi-step Bernoulli potential grad(q).
      if (hasViscosity) {
        this.encodeBoundaryAndProject(encoder, this.config.mgpcgIters, 0);
        this.flowMap.encodeSnapshotPreDelta(encoder, this.grid);
        if (hasBuoyancy) {
          this.flowMap.encodeBuoyancy(encoder, this.grid, this.config, dt, false);
        }
        this.encodeViscosity(encoder);
        this.flowMap.encodeRecordDelta(encoder, this.grid);
      } else if (hasBuoyancy) {
        this.flowMap.encodeSnapshotPreDelta(encoder, this.grid);
        this.flowMap.encodeBuoyancy(encoder, this.grid, this.config, dt, false);
        this.flowMap.encodeRecordDelta(encoder, this.grid);
      }

      // 4. Boundary enforcement + MGPCG pressure projection + 2-iter polish + divergence/vorticity
      this.encodeBoundaryAndProject(
        encoder,
        this.config.mgpcgIters,
        this.config.mgpcgIters >= 6 ? 2 : 0,
      );

      // 5. GPU-resident adaptive velocity-window reset (when activeLen >= lfmWindow or peak ||J||_F^2 > threshold)
      this.flowMap.maybeResetWindowAfterStep(encoder, this.grid);

      // 6. Decoupled inkRes bidirectional flow maps + clamped Catmull-Rom + adaptive tile/global reinit
      this.flowMap.encodeInkStep(encoder, this.grid, this.config, dt);
    } else {
      // Baseline Semi-Lagrangian path (with same Boussinesq buoyancy & decoupled inkRes for fair A/B)
      this.encodeSemiLagrangianVelAdvect(encoder, this.simParamsBuf);
      if (hasBuoyancy) {
        this.flowMap.encodeBuoyancy(encoder, this.grid, this.config, dt, false);
      }
      if (hasViscosity) {
        this.encodeViscosity(encoder);
      }
      this.encodeBoundaryAndProject(encoder);
      this.flowMap.encodeInkStep(encoder, this.grid, this.config, dt);
    }

    this.stepCount++;
    this.simTime += dt;
    this.markStateDirty();
  }

  /**
   * Advances `count` deterministic fixed timesteps and waits for GPU work completion.
   */
  async step(count = 1, dt = this.config.dt, record = true): Promise<SimMetrics> {
    return this.runExclusive(() => this.stepUnlocked(count, dt, record));
  }

  private async stepUnlocked(count: number, dt: number, record: boolean): Promise<SimMetrics> {
    if (typeof count !== 'number' || !Number.isFinite(count) || count < 0) {
      throw new Error(`Invalid step count "${String(count)}". Expected a non-negative finite number.`);
    }
    if (typeof dt !== 'number' || !Number.isFinite(dt) || dt <= 0) {
      throw new Error(`Invalid step dt "${String(dt)}". Expected a positive finite number.`);
    }
    if (this.pendingObstacleFinalize) {
      await this.finalizeObstacleUnlocked();
    }
    const t0 = performance.now();
    const steps = Math.floor(count);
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
      this.recordStep(steps, dt);
    }
    return this.getMetricsUnlocked();
  }

  /**
   * Synchronous non-blocking single frame submit for the interactive rAF loop.
   */
  submitInteractiveStep(): void {
    if (this.pendingObstacleFinalize) {
      void this.runExclusive(async () => {
        if (this.pendingObstacleFinalize) {
          await this.finalizeObstacleUnlocked();
          await this.gpu.device.queue.onSubmittedWorkDone();
        }
      });
      return;
    }
    const dt = this.config.dt;
    const encoder = this.gpu.device.createCommandEncoder({ label: `frame:${this.stepCount}` });
    this.encodeStep(encoder, dt);
    this.gpu.device.queue.submit([encoder.finish()]);
    this.recordStep(1, dt);
  }

  private submitStirDispatch(op: Extract<RecipeOp, { type: 'stir' }>): void {
    const n = this.grid.n;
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
    this.gpu.device.queue.submit([encoder.finish()]);
  }

  private submitSplatDyeDispatch(op: Extract<RecipeOp, { type: 'splat-dye' }>, syncInit: boolean): void {
    const m = this.flowMap.inkRes;
    this.writeInteractParams(
      {
        n: m,
        mode: this.grid.n,
        x0: op.x,
        y0: op.y,
        x1: op.x1 ?? op.x,
        y1: op.y1 ?? op.y,
        radius: op.radius,
        color: op.color,
      },
      this.interactInkBuf,
    );
    const encoder = this.gpu.device.createCommandEncoder({ label: 'op:splat-dye' });
    this.flowMap.bakeInkBeforeSplat(encoder);
    const pass = encoder.beginComputePass({ label: 'op:splat-dye' });
    this.interactKernels.splat_dye.dispatch2D(
      pass,
      [this.interactInkBuf, null, null, this.flowMap.dye.read, this.grid.solid],
      m,
      m,
    );
    pass.end();
    if (syncInit) {
      this.flowMap.syncDyeInitFromRead(encoder);
    }
    this.gpu.device.queue.submit([encoder.finish()]);
  }

  private submitPaintObstacleDispatch(op: Extract<RecipeOp, { type: 'set-obstacle' }>): void {
    const n = this.grid.n;
    this.writeInteractParams({
      x0: op.x,
      y0: op.y,
      x1: op.x1 ?? op.x,
      y1: op.y1 ?? op.y,
      radius: op.radius,
      solidVal: op.solid ? 1.0 : 0.0,
    });
    const encoder = this.gpu.device.createCommandEncoder({ label: 'op:paint-obstacle' });
    const pass = encoder.beginComputePass({ label: 'op:paint-obstacle' });
    this.interactKernels.paint_obstacle.dispatch2D(
      pass,
      [this.interactBuf, null, null, null, this.grid.solid],
      n,
      n,
    );
    pass.end();
    this.gpu.device.queue.submit([encoder.finish()]);
  }

  private async finalizeObstacleUnlocked(): Promise<void> {
    this.pendingObstacleFinalize = false;
    await this.refreshInflowMask(true);
    const encoder = this.gpu.device.createCommandEncoder({ label: 'op:obstacle-project' });
    this.solver.markSolidDirty();
    this.encodeBoundaryAndProject(encoder);
    this.flowMap.resetVelocityWindow(encoder, this.grid);
    this.flowMap.resetInkMaps(encoder, true, false);
    this.pendingVelWindowReset = false;
    this.gpu.device.queue.submit([encoder.finish()]);
  }

  async applyOp(op: RecipeOp, record = true): Promise<void> {
    return this.runExclusive(() => this.applyOpUnlocked(op, record));
  }

  /**
   * Executes a batch of ops while coalescing consecutive same-mode interactive stamps
   * (`stir`, `splat-dye`, `set-obstacle`) into a single inflow-mask refresh + MGPCG solve.
   * Non-final ops in a coalesced group are recorded with `project: false` so `runRecipe`
   * replays the exact same solve boundaries bit-for-bit.
   */
  async applyOpBatch(ops: RecipeOp[], record = true): Promise<void> {
    return this.runExclusive(async () => {
      await this.applyOpBatchUnlocked(ops, record);
      await this.gpu.device.queue.onSubmittedWorkDone();
    });
  }

  private async applyOpBatchUnlocked(ops: RecipeOp[], record: boolean): Promise<void> {
    if (!Array.isArray(ops)) {
      throw new Error('Recipe ops must be an array.');
    }
    for (const op of ops) {
      validateRecipeOp(op);
    }

    let i = 0;
    let explicitBuoyancy = false;
    while (i < ops.length) {
      const op = ops[i];
      if (op.type === 'stir') {
        explicitBuoyancy = false;
        if (this.pendingObstacleFinalize) {
          await this.finalizeObstacleUnlocked();
        }
        const runStart = i;
        while (i < ops.length && ops[i].type === 'stir') {
          i++;
        }
        for (let k = runStart; k < i; k++) {
          const cur = ops[k] as Extract<RecipeOp, { type: 'stir' }>;
          const isLast = k === i - 1;
          this.submitStirDispatch(cur);
          if (record) {
            const logged = structuredClone(cur);
            if (!isLast) {
              logged.project = false;
            } else {
              delete logged.project;
            }
            this.recipeLog.push(logged);
          }
        }
        const encoder = this.gpu.device.createCommandEncoder({ label: 'op:stir-project' });
        this.encodeBoundaryAndProject(encoder);
        this.flowMap.resetVelocityWindow(encoder, this.grid);
        this.pendingVelWindowReset = false;
        this.gpu.device.queue.submit([encoder.finish()]);
        continue;
      }

      if (op.type === 'splat-dye') {
        explicitBuoyancy = false;
        if (this.pendingObstacleFinalize) {
          await this.finalizeObstacleUnlocked();
        }
        const runStart = i;
        while (i < ops.length && ops[i].type === 'splat-dye') {
          i++;
        }
        for (let k = runStart; k < i; k++) {
          const cur = ops[k] as Extract<RecipeOp, { type: 'splat-dye' }>;
          this.submitSplatDyeDispatch(cur, k === i - 1);
          if (record) this.recipeLog.push(structuredClone(cur));
        }
        continue;
      }

      if (op.type === 'set-obstacle') {
        explicitBuoyancy = false;
        const targetSolid = op.solid;
        const runStart = i;
        while (
          i < ops.length &&
          ops[i].type === 'set-obstacle' &&
          (ops[i] as Extract<RecipeOp, { type: 'set-obstacle' }>).solid === targetSolid
        ) {
          i++;
        }
        for (let k = runStart; k < i; k++) {
          const cur = ops[k] as Extract<RecipeOp, { type: 'set-obstacle' }>;
          const isLast = k === i - 1;
          this.submitPaintObstacleDispatch(cur);
          if (record) {
            const logged = structuredClone(cur);
            if (!isLast) {
              logged.project = false;
            } else {
              delete logged.project;
            }
            this.recipeLog.push(logged);
          }
        }
        await this.finalizeObstacleUnlocked();
        continue;
      }

      const preserveBuoyancy = op.type === 'preset' && explicitBuoyancy;
      await this.applyOpUnlocked(op, record, preserveBuoyancy);
      explicitBuoyancy = this.nextExplicitBuoyancy(explicitBuoyancy, op);
      i++;
    }
    if (ops.length > 0) {
      this.markStateDirty();
    }
  }

  /**
   * Tracks whether consecutive `config` ops immediately preceding a `preset` op explicitly
   * configured `buoyancy`. Any non-`config` op (or a `config` preset switch without buoyancy)
   * clears the flag so buoyancy never leaks across multi-phase recipes.
   */
  private nextExplicitBuoyancy(prev: boolean, op: RecipeOp): boolean {
    if (op.type === 'config') {
      if (op.patch.buoyancy !== undefined) return true;
      if (op.patch.preset !== undefined) return false;
      return prev;
    }
    return false;
  }

  private async applyOpUnlocked(
    op: RecipeOp,
    record: boolean,
    preserveBuoyancyOnPreset = false,
  ): Promise<void> {
    validateRecipeOp(op);

    if (
      this.pendingObstacleFinalize &&
      op.type !== 'set-obstacle' &&
      op.type !== 'clear-obstacles' &&
      op.type !== 'preset'
    ) {
      await this.finalizeObstacleUnlocked();
    }

    switch (op.type) {
      case 'stir': {
        this.submitStirDispatch(op);
        if (op.project !== false) {
          const encoder = this.gpu.device.createCommandEncoder({ label: 'op:stir-project' });
          this.encodeBoundaryAndProject(encoder);
          this.flowMap.resetVelocityWindow(encoder, this.grid);
          this.pendingVelWindowReset = false;
          this.gpu.device.queue.submit([encoder.finish()]);
        } else {
          this.pendingVelWindowReset = true;
        }
        break;
      }

      case 'splat-dye': {
        this.submitSplatDyeDispatch(op, true);
        break;
      }

      case 'set-obstacle': {
        this.submitPaintObstacleDispatch(op);
        if (op.project === false) {
          this.pendingObstacleFinalize = true;
        } else {
          await this.finalizeObstacleUnlocked();
        }
        break;
      }

      case 'clear-obstacles': {
        this.pendingObstacleFinalize = false;
        {
          const encoder = this.gpu.device.createCommandEncoder({ label: 'op:clear-obstacles' });
          this.grid.solid.clear(encoder);
          this.gpu.device.queue.submit([encoder.finish()]);
        }
        await this.refreshInflowMask(false);
        {
          const encoder = this.gpu.device.createCommandEncoder({ label: 'op:clear-project' });
          this.solver.markSolidDirty();
          this.encodeBoundaryAndProject(encoder);
          this.flowMap.resetVelocityWindow(encoder, this.grid);
          this.flowMap.resetInkMaps(encoder, true, false);
          this.pendingVelWindowReset = false;
          this.gpu.device.queue.submit([encoder.finish()]);
        }
        break;
      }

      case 'step': {
        const dt = op.dt ?? this.config.dt;
        await this.stepUnlocked(Math.floor(op.count), dt, false);
        break;
      }

      case 'config': {
        await this.setConfigUnlocked(op.patch, record);
        return;
      }

      case 'preset': {
        const keepBuoyancy = op.keepBuoyancy ?? preserveBuoyancyOnPreset;
        await this.loadPresetUnlocked(op.name, record, !op.keepBoundaries, !keepBuoyancy);
        return;
      }
    }

    if (record) {
      if (op.type === 'step') {
        this.recordStep(Math.floor(op.count), op.dt ?? this.config.dt);
      } else {
        const logged = structuredClone(op);
        if ((logged.type === 'stir' || logged.type === 'set-obstacle') && logged.project === true) {
          delete logged.project;
        }
        this.recipeLog.push(logged);
      }
    }
    this.markStateDirty();
  }

  async runRecipe(ops: RecipeOp[]): Promise<SimMetrics> {
    return this.runExclusive(async () => {
      if (!Array.isArray(ops)) {
        throw new Error('Recipe ops must be an array.');
      }
      for (const op of ops) {
        validateRecipeOp(op);
      }
      let explicitBuoyancy = false;
      for (const op of ops) {
        const preserveBuoyancy = op.type === 'preset' && explicitBuoyancy;
        await this.applyOpUnlocked(op, true, preserveBuoyancy);
        explicitBuoyancy = this.nextExplicitBuoyancy(explicitBuoyancy, op);
      }
      if (this.pendingObstacleFinalize) {
        await this.finalizeObstacleUnlocked();
      }
      await this.gpu.device.queue.onSubmittedWorkDone();
      return this.getMetricsUnlocked();
    });
  }

  /**
   * Internal test helper to verify GPU IEEE-754 NaN/Inf detection without weakening public op validation.
   */
  async injectNaNForTest(field: 'u' | 'dye'): Promise<void> {
    return this.runExclusive(async () => {
      const nanVal = new Float32Array([Number.NaN]);
      if (field === 'u') {
        this.grid.u.read.write(nanVal, 0);
      } else {
        this.flowMap.dye.read.write(nanVal, 0);
        this.flowMap.markInkNanDirty();
      }
      this.markStateDirty();
      await this.gpu.device.queue.onSubmittedWorkDone();
    });
  }

  render(): void {
    const rendered = this.renderer.renderToCanvas(
      this.grid,
      this.flowMap,
      this.config.viewMode,
      this.config.tiledPreview,
      this.config.bcX,
      this.config.bcY,
      this.config.viewGain,
    );
    if (rendered) {
      this.renderDirty = false;
    }
  }

  async capturePNG(opts: { viewMode?: ViewMode; tiled?: boolean; size?: number } = {}): Promise<string> {
    return this.runExclusive(() =>
      this.renderer.capturePNG(
        this.grid,
        this.flowMap,
        opts.viewMode ?? this.config.viewMode,
        opts.tiled ?? this.config.tiledPreview,
        this.config.bcX,
        this.config.bcY,
        this.config.viewGain,
        opts.size ?? Math.max(512, this.grid.n),
      ),
    );
  }

  async getMetrics(): Promise<SimMetrics> {
    return this.runExclusive(() => this.getMetricsUnlocked());
  }

  private async getMetricsUnlocked(): Promise<SimMetrics> {
    this.diagnosticsDirty = false;
    const snapStep = this.stepCount;
    const snapTime = this.simTime;
    const snapRes = this.grid.n;
    const snapInkRes = this.flowMap.inkRes;
    const snapLastStepMs = this.lastStepMs;
    const snapFps = this.fps;
    const [raw, mapStats] = await Promise.all([
      this.metricsCollector.measure(),
      this.flowMap.readMapStats(this.config),
    ]);
    return {
      step: snapStep,
      simTime: snapTime,
      simRes: snapRes,
      inkRes: snapInkRes,
      maxDivergence: raw.maxDivergence,
      maxCellDivergence: raw.maxDivergence / snapRes,
      meanDivergence: raw.meanDivergence,
      maxSpeed: raw.maxSpeed,
      kineticEnergy: raw.kineticEnergy,
      enstrophy: raw.enstrophy,
      maxMapDistortion: mapStats.maxMapDistortion,
      inkReinitCount: mapStats.inkReinitCount,
      lastReinitTiles: mapStats.lastReinitTiles,
      nanCount: raw.nanCount + mapStats.inkNanCount,
      fluidCells: raw.fluidCells,
      lastStepMs: snapLastStepMs,
      fps: snapFps,
    };
  }

  async readField(field: InspectableField, rect?: FieldRect): Promise<Float32Array> {
    return this.runExclusive(() => this.readFieldUnlocked(field, rect));
  }

  private async readFieldUnlocked(field: InspectableField, rect?: FieldRect): Promise<Float32Array> {
    const n = this.grid.n;
    const m = this.flowMap.inkRes;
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
        buf = this.flowMap.dye.read;
        width = m;
        height = m;
        components = 4;
        break;
      case 'psi':
        buf = this.flowMap.psi.read;
        width = m;
        height = m;
        components = 2;
        break;
      case 'phi':
        buf = this.flowMap.phi.read;
        width = m;
        height = m;
        components = 2;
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
    this.destroyed = true;
    this.pendingInteractiveOps.length = 0;
    this.metricsCollector.destroy();
    this.solver.destroy();
    this.flowMap.destroy();
    this.grid.destroy();
    this.renderer.destroy();
    this.simParamsBuf.destroy();
    this.simParamsHalfBuf.destroy();
    this.viscParamsRed.destroy();
    this.viscParamsBlack.destroy();
    this.interactBuf.destroy();
    this.interactInkBuf.destroy();
  }
}
