import type { GpuContext } from '../gpu/context';
import { StorageBuffer, UniformBuffer } from '../gpu/bufferPool';
import { ComputeKernel } from '../gpu/compute';
import { MacGrid } from './grid';
import { MultigridSolver } from './multigrid';
import { MetricsCollector } from './metrics';
import { FluidRenderer } from './renderer';
import { FlowMapSystem } from './flowMap';
import { DropSystem } from './drops';
import { CombSystem } from './combs';
import { TurbulenceSystem } from './turbulence';
import { VelocityFieldSystem } from './velocityField';
import { computePrintExportPlan, preparePrintReplayRecipe } from './offlineExport';
import {
  applyTimelineRowEdit,
  buildActivePlaybackRecipe,
  buildTimelineRows,
  computeLockedPrefixLength,
  deleteTimelineRange,
  inferSumiNextIsClearFromOps,
  moveTimelineRow,
  normalizeScrubHeadIndex,
  toggleTimelineRange,
  type TimelineSnapshot,
  type TimelineUiSnapshot,
} from './timeline';
import {
  buildWorkflowRecipe,
  buildWorkflowResetOverrides,
  inferSceneFromPreset,
  isValidScene,
  sanitizeWorkflowOverrides,
  type SceneId,
} from './workflows';
import {
  UndoHistory,
  WORKFLOW_UNDO_KEYS,
  applyScopedUndoConfig,
  diffUndoKeptRecipeConfig,
  extractUndoConfigSnapshot,
  type UndoConfigSnapshot,
  type UndoRestoreScope,
} from './history';
import { bytesToDataUrl, dataUrlToBytes, dpiToPixelsPerMeter, injectPngDpi } from './pngMetadata';
import { generateCombPattern } from './combPatterns';
import { parseSvgCombingPattern } from './svgCombing';
import {
  evalKubelkaMunkRgb,
  generateMarblingPalette,
  hexToLinearRgb,
  pigmentToKubelkaMunk,
} from './kubelkaMunk';
import {
  computeEffectiveDropParams,
  generateStoneDrops,
  generateSuminagashiDrops,
  type PlannedDrop,
} from './dropMath';
import { SeededRng } from './prng';
import {
  cloneObstacles,
  computeDraggedObstaclePos,
  diagnoseDomainTopology,
  findObstacleAtPoint,
  getPresetObstacles,
  hasFluidNearPoint,
  isDomainConnectedAndUnsealed,
  normalizeObstacle,
  pruneObstaclesForDomain,
  rasterizeObstacles,
} from './obstacles';
import {
  PRESET_TO_INT,
  applyPresetConfigDefaults,
  applyPresetSwitchDefaults,
  resolveInitialConfig,
} from './presets';
import {
  NO_EXPLICIT_PALETTE,
  NO_EXPLICIT_TURBULENCE,
  RECIPE_REPLAY_STEP_CHUNK,
  RECIPE_STATE_KEYS,
  RecipeLog,
  TOOL_ONLY_CONFIG_KEYS,
  countRecipeProgressUnits,
  describeRecipeOpProgress,
  nextExplicitBuoyancy,
  nextExplicitPalette,
  nextExplicitTurbulence,
  type ExplicitPaletteFlags,
  type ExplicitTurbulenceFlags,
} from './recipeLog';
import {
  parseRecipeJson,
  validateConfigPatch,
  validateObstacle,
  validateRecipeOp,
  validateWorkflowOverrides,
} from './validation';
import {
  DEFAULT_SIM_CONFIG,
  MAX_OBSTACLES,
  MAX_PIGMENTS,
  VALID_PRESETS,
  VALID_VIEW_MODES,
  VALID_WORKFLOWS,
  boundaryModeToInt,
  clonePigments,
  computeViscositySorParams,
  isValidPreset,
  isValidViewMode,
  isValidWorkflow,
  type CombMode,
  type CombPass,
  type CombPatternName,
  type FieldRect,
  type InkRes,
  type InspectableField,
  type ParametricObstacle,
  type PigmentSpec,
  type PresetName,
  type RecipeOp,
  type SimConfig,
  type SimMetrics,
  type VelocityFieldSpec,
  type ViewMode,
  type WorkflowName,
} from './types';

import macBcWgsl from './shaders/mac_bc.wgsl?raw';
import advectWgsl from './shaders/advect.wgsl?raw';
import viscosityWgsl from './shaders/viscosity.wgsl?raw';
import divProjectWgsl from './shaders/divergence_project.wgsl?raw';
import interactWgsl from './shaders/interact.wgsl?raw';

const RECIPE_CONFIG_KEYS = new Set<string>([...RECIPE_STATE_KEYS, 'bcX', 'bcY', 'preset']);

export class SimulationEngine {
  readonly gpu: GpuContext;
  private config: SimConfig;
  private grid: MacGrid;
  private solver: MultigridSolver;
  private metricsCollector: MetricsCollector;
  private readonly renderer: FluidRenderer;
  private readonly flowMap: FlowMapSystem;
  private readonly dropSystem: DropSystem;
  private readonly combSystem: CombSystem;
  private readonly turbulence: TurbulenceSystem;
  private readonly velocityField: VelocityFieldSystem;
  private readonly undoHistory: UndoHistory;
  private readonly rng: SeededRng;

  private readonly bcKernels: Record<'bc_u' | 'bc_v', ComputeKernel>;
  private readonly advectKernels: Record<'advect_u' | 'advect_v', ComputeKernel>;
  private readonly viscKernels: Record<'diffuse_u' | 'diffuse_v', ComputeKernel>;
  private readonly divProjKernels: Record<
    'compute_div_rhs' | 'project_u' | 'project_v' | 'compute_div_and_vort',
    ComputeKernel
  >;
  private readonly interactKernels: Record<
    'stir_u' | 'stir_v' | 'splat_dye' | 'init_preset_dye' | 'init_preset_u' | 'init_preset_v',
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
  private readonly recipeLog = new RecipeLog();
  private timelineDisabledIndices = new Set<number>();
  private timelineHeadIndex: number | null = null;
  private configListeners = new Set<(cfg: SimConfig) => void>();
  private noticeListeners = new Set<(message: string) => void>();
  private undoListeners = new Set<() => void>();
  private timelineListeners = new Set<(hint?: 'step-tick' | 'full') => void>();
  private nextStrokeId = 1;
  private nextScrubBatchSeq = 1;
  private activeScrubBatchId = 0;

  private exclusiveChain: Promise<void> = Promise.resolve();
  private busyCount = 0;
  private pendingInteractiveOps: Array<
    | { kind: 'op'; op: RecipeOp; autoPigmentCursor?: number; sumiNextIsClear?: boolean }
    | { kind: 'undo-checkpoint'; autoPigmentCursor?: number; sumiNextIsClear?: boolean }
    | {
        kind: 'obstacle-pointer-down';
        sessionId: number;
        x: number;
        y: number;
        fallbackObstacle: ParametricObstacle;
        hitMargin: number;
      }
    | { kind: 'remove-obstacle-at'; x: number; y: number }
    | { kind: 'drag-obstacle-move'; sessionId: number; dx: number; dy: number }
    | { kind: 'drag-obstacle-end'; sessionId: number }
  > = [];
  private interactiveFlushActive = false;
  private interactiveRenderDirty = false;
  private pendingVelWindowReset = false;
  private velocityIdenticallyZero = false;
  private velDecayUpperBound = 0;
  private suspendUndoReset = false;
  private suppressConfigEmit = false;
  private pendingPaletteRestore = false;
  private dragObstacleSessionId = 0;
  private dragObstacleTargetIndex = -1;
  private dragObstacleOrigin: [number, number] = [0.5, 0.5];
  private dragObstacleActive = false;
  private dragObstacleUndoPushed = false;
  private dragPreBurstU: StorageBuffer | null = null;
  private dragPreBurstV: StorageBuffer | null = null;
  private destroyed = false;
  private renderDirty = true;
  private diagnosticsVersion = 1;

  // CPU-authoritative parametric obstacles & rasterized solid mask (guaranteed 1-connected & unsealed)
  private obstacles: ParametricObstacle[] = [];
  private solidCpu: Float32Array;
  private solidCount = 0;

  // Milestone 3 & 4 deterministic cursors and UI-only ink volume preview
  private autoPigmentCursor = 0;
  private sumiNextIsClear = false;
  private paletteSeedCounter = 1;
  private stoneSeedCounter = 1;
  private curlNoiseSeedCounter = 0;
  private uiPreviewInkVolume = 0;

  private constructor(
    gpu: GpuContext,
    config: SimConfig,
    grid: MacGrid,
    solver: MultigridSolver,
    metricsCollector: MetricsCollector,
    renderer: FluidRenderer,
    flowMap: FlowMapSystem,
    dropSystem: DropSystem,
    combSystem: CombSystem,
    turbulence: TurbulenceSystem,
    velocityField: VelocityFieldSystem,
    bcKernels: SimulationEngine['bcKernels'],
    advectKernels: SimulationEngine['advectKernels'],
    viscKernels: SimulationEngine['viscKernels'],
    divProjKernels: SimulationEngine['divProjKernels'],
    interactKernels: SimulationEngine['interactKernels'],
  ) {
    this.gpu = gpu;
    this.config = { ...config, pigments: clonePigments(config.pigments) };
    this.grid = grid;
    this.solver = solver;
    this.metricsCollector = metricsCollector;
    this.renderer = renderer;
    this.flowMap = flowMap;
    this.dropSystem = dropSystem;
    this.combSystem = combSystem;
    this.turbulence = turbulence;
    this.velocityField = velocityField;
    this.undoHistory = new UndoHistory(gpu, grid.n, flowMap.inkRes);
    this.rng = new SeededRng(config.seed);
    this.solidCpu = new Float32Array(grid.n * grid.n);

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
    this.renderer.updatePalette(this.config.pigments, this.config.paperColor, this.config.opticalMode);
  }

  static async create(
    gpu: GpuContext,
    initialConfig: Partial<SimConfig> = {},
  ): Promise<SimulationEngine> {
    validateConfigPatch(initialConfig);
    const config = resolveInitialConfig(initialConfig);
    const grid = new MacGrid(gpu, config.simRes);

    const [
      solver,
      metricsCollector,
      renderer,
      flowMap,
      dropSystem,
      combSystem,
      turbulence,
      velocityField,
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
      DropSystem.create(gpu, config.simRes),
      CombSystem.create(gpu),
      TurbulenceSystem.create(gpu, config.simRes),
      VelocityFieldSystem.create(gpu),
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
      dropSystem,
      combSystem,
      turbulence,
      velocityField,
      bcKernels,
      advectKernels,
      viscKernels,
      divProjKernels,
      interactKernels,
    );
    await engine.loadPresetUnlocked(config.preset, true, false, false, false, false);
    return engine;
  }

  /**
   * True while an async simulation mutation (step, runRecipe, setConfig, loadPreset, reset, applyOp)
   * holds the exclusive lock; used by the rAF loop to avoid interleaving mutations.
   */
  isBusy(): boolean {
    return this.busyCount > 0;
  }

  /**
   * True while an engine mutation or queued interactive GPU flush is still in flight;
   * used by press-and-hold tools (Suminagashi contact growth, vortex/radial velocity hold)
   * so pulses never pile up ahead of the GPU.
   */
  hasPendingInteractiveOps(): boolean {
    return this.busyCount > 0 || this.pendingInteractiveOps.length > 0 || this.interactiveFlushActive;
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
      const shouldRestorePalette =
        this.busyCount === 0 && this.pendingPaletteRestore && !this.destroyed;
      if (shouldRestorePalette) {
        this.pendingPaletteRestore = false;
      }
      release();
      if (shouldRestorePalette) {
        this.renderer.updatePalette(
          this.config.pigments,
          this.config.paperColor,
          this.config.opticalMode,
        );
        this.render();
      }
    }
  }

  private async drainInteractiveOpsUnlocked(): Promise<boolean> {
    if (this.pendingInteractiveOps.length === 0) return false;
    while (this.pendingInteractiveOps.length > 0) {
      const items = this.pendingInteractiveOps.splice(0, this.pendingInteractiveOps.length);
      let opBatch: RecipeOp[] = [];
      const flushOpBatch = async (): Promise<void> => {
        if (opBatch.length === 0) return;
        const toRun = opBatch;
        opBatch = [];
        // Continuous drags (stir/splat-dye) queue an explicit undo-checkpoint on pointerdown;
        // discrete interactive ops (drop/suminagashi/comb-pass/etc.) checkpoint per op.
        await this.applyOpBatchUnlocked(toRun, true, true, 'discrete');
      };
      for (let idx = 0; idx < items.length; idx++) {
        const item = items[idx];
        if (item.kind === 'op') {
          if (item.autoPigmentCursor !== undefined || item.sumiNextIsClear !== undefined) {
            await flushOpBatch();
            this.pushUndoSnapshotUnlocked(
              'canvas',
              item.autoPigmentCursor,
              undefined,
              item.sumiNextIsClear,
            );
            await this.applyOpUnlocked(item.op, true, false, NO_EXPLICIT_PALETTE, false);
          } else {
            opBatch.push(item.op);
          }
        } else if (item.kind === 'undo-checkpoint') {
          await flushOpBatch();
          this.pushUndoSnapshotUnlocked(
            'canvas',
            item.autoPigmentCursor,
            undefined,
            item.sumiNextIsClear,
          );
        } else if (item.kind === 'obstacle-pointer-down') {
          await flushOpBatch();
          this.clearDragObstacleSession();
          const hitIdx = findObstacleAtPoint(
            this.obstacles,
            item.x,
            item.y,
            this.config.bcX,
            this.config.bcY,
            item.hitMargin,
          );
          if (hitIdx >= 0) {
            const obs = this.obstacles[hitIdx];
            this.dragObstacleSessionId = item.sessionId;
            this.dragObstacleTargetIndex = hitIdx;
            this.dragObstacleOrigin = [obs.x, obs.y];
          } else {
            const reason = this.diagnoseAddObstacle(item.fallbackObstacle);
            if (reason !== null) {
              this.emitNotice(reason);
            } else {
              this.pushUndoSnapshotUnlocked('canvas');
              await this.applyOpUnlocked(
                { type: 'add-obstacle', obstacle: item.fallbackObstacle },
                true,
              );
            }
          }
        } else if (item.kind === 'drag-obstacle-move') {
          await flushOpBatch();
          // Coalesce consecutive drag moves targeting the same session so GPU reprojection never falls behind
          let moveItem = item;
          while (
            idx + 1 < items.length &&
            items[idx + 1].kind === 'drag-obstacle-move' &&
            (items[idx + 1] as { kind: 'drag-obstacle-move'; sessionId: number }).sessionId ===
              moveItem.sessionId
          ) {
            idx++;
            moveItem = items[idx] as typeof item;
          }
          const obsIdx = this.dragObstacleTargetIndex;
          if (
            this.dragObstacleSessionId === moveItem.sessionId &&
            obsIdx >= 0 &&
            obsIdx < this.obstacles.length &&
            Number.isFinite(moveItem.dx) &&
            Number.isFinite(moveItem.dy)
          ) {
            const [nx, ny] = computeDraggedObstaclePos(
              this.dragObstacleOrigin[0],
              this.dragObstacleOrigin[1],
              moveItem.dx,
              moveItem.dy,
              this.config.bcX,
              this.config.bcY,
            );
            const nextList = cloneObstacles(this.obstacles);
            nextList[obsIdx] = normalizeObstacle({
              ...nextList[obsIdx],
              x: nx,
              y: ny,
            });
            const n = this.grid.n;
            const cand = new Float32Array(n * n);
            rasterizeObstacles(nextList, cand, n, this.config.bcX, this.config.bcY);
            const status = diagnoseDomainTopology(cand, n, this.config.bcX, this.config.bcY);
            if (status !== 'ok') {
              const reason =
                status === 'empty'
                  ? 'Obstacle blocked: no open fluid would remain.'
                  : status === 'sealed-edge'
                    ? 'Obstacle blocked: would seal an inflow or outflow edge.'
                    : status === 'split-outflow'
                      ? 'Obstacle blocked: would split an open outflow edge.'
                      : 'Obstacle blocked: would trap a pocket of fluid.';
              this.emitNotice(reason);
            } else {
              const pushUndo = !this.dragObstacleUndoPushed;
              let preBurstVel: { mode: 'capture' | 'restore'; u: StorageBuffer; v: StorageBuffer };
              if (this.dragObstacleActive && this.dragPreBurstU && this.dragPreBurstV) {
                preBurstVel = {
                  mode: 'restore',
                  u: this.dragPreBurstU,
                  v: this.dragPreBurstV,
                };
              } else {
                this.releaseDragPreBurstVelocity();
                this.dragPreBurstU = new StorageBuffer(this.gpu, 'drag:preBurst:u', (n + 1) * n, 4);
                this.dragPreBurstV = new StorageBuffer(this.gpu, 'drag:preBurst:v', n * (n + 1), 4);
                preBurstVel = {
                  mode: 'capture',
                  u: this.dragPreBurstU,
                  v: this.dragPreBurstV,
                };
              }
              this.applyObstaclesUnlocked(nextList, pushUndo, preBurstVel);
              if (pushUndo) {
                this.dragObstacleUndoPushed = true;
              }
              const logOp: Extract<RecipeOp, { type: 'set-obstacles' }> = {
                type: 'set-obstacles',
                obstacles: cloneObstacles(this.obstacles),
              };
              this.activeScrubBatchId = 0;
              this.truncateTimelineToHeadIfScrubbed();
              if (this.dragObstacleActive) {
                this.recipeLog.replaceOrPushDragObstacles(logOp, !this.isTrailingOpMuted());
              } else {
                this.recipeLog.push(logOp);
                this.dragObstacleActive = true;
              }
              this.emitTimelineChange();
              this.markStateDirty();
            }
          }
        } else if (item.kind === 'drag-obstacle-end') {
          await flushOpBatch();
          if (this.dragObstacleSessionId === item.sessionId) {
            this.clearDragObstacleSession();
          }
        } else {
          await flushOpBatch();
          this.clearDragObstacleSession();
          const hitIdx = findObstacleAtPoint(
            this.obstacles,
            item.x,
            item.y,
            this.config.bcX,
            this.config.bcY,
          );
          if (hitIdx >= 0) {
            const remaining = this.obstacles.filter((_, oIdx) => oIdx !== hitIdx);
            try {
              await this.applyOpUnlocked(
                { type: 'set-obstacles', obstacles: remaining },
                true,
                false,
                NO_EXPLICIT_PALETTE,
                true,
              );
            } catch {
              this.emitNotice('Cannot remove obstacle: would expose a trapped pocket of fluid.');
            }
          }
        }
      }
      await flushOpBatch();
    }
    this.interactiveRenderDirty = true;
    return true;
  }

  private releaseDragPreBurstVelocity(sync = false): void {
    const oldU = this.dragPreBurstU;
    const oldV = this.dragPreBurstV;
    this.dragPreBurstU = null;
    this.dragPreBurstV = null;
    if (!oldU && !oldV) return;
    const cleanup = () => {
      oldU?.destroy();
      oldV?.destroy();
    };
    if (sync) {
      cleanup();
    } else {
      void this.gpu.device.queue.onSubmittedWorkDone().then(cleanup, cleanup);
    }
  }

  private resetDragObstacleBurst(sync = false): void {
    this.dragObstacleActive = false;
    this.releaseDragPreBurstVelocity(sync);
  }

  private clearDragObstacleSession(sync = false): void {
    this.dragObstacleSessionId = 0;
    this.dragObstacleTargetIndex = -1;
    this.dragObstacleActive = false;
    this.dragObstacleUndoPushed = false;
    this.releaseDragPreBurstVelocity(sync);
  }

  /** Returns whether the given interactive obstacle drag session is still active or pending start. */
  isDragObstacleSessionActive(sessionId: number): boolean {
    if (!Number.isInteger(sessionId) || sessionId <= 0) return false;
    if (this.dragObstacleSessionId === sessionId && this.dragObstacleTargetIndex >= 0) {
      return true;
    }
    return this.pendingInteractiveOps.some(
      (item) => item.kind === 'obstacle-pointer-down' && item.sessionId === sessionId,
    );
  }

  private scheduleInteractiveFlush(): void {
    if (this.interactiveFlushActive || this.destroyed) return;
    this.interactiveFlushActive = true;
    queueMicrotask(() => {
      void this.runInteractiveFlushLoop();
    });
  }

  /**
   * Queues a single GPU undo checkpoint in strict FIFO order (used on pointerdown for drag tools
   * so an entire multi-frame stir or dye stroke undoes in one step).
   */
  enqueueInteractiveUndoCheckpoint(autoPigmentCursor?: number, sumiNextIsClear?: boolean): void {
    if (this.destroyed || this.gpu.isLost) return;
    this.pendingInteractiveOps.push({
      kind: 'undo-checkpoint',
      autoPigmentCursor,
      sumiNextIsClear,
    });
    this.scheduleInteractiveFlush();
  }

  /**
   * Queues interactive pointer ops to be coalesced and flushed in strict FIFO order.
   * Subsequent serialized engine calls automatically drain queued interactive ops first
   * so reads, steps, or resets never cut in line ahead of a stroke, while GPU backpressure
   * waits outside the lock so interactive stepping never freezes during a drag.
   */
  enqueueInteractiveOps(
    ops: RecipeOp[],
    autoPigmentCursor?: number,
    sumiNextIsClear?: boolean,
  ): void {
    if (ops.length === 0 || this.destroyed || this.gpu.isLost) return;
    for (let i = 0; i < ops.length; i++) {
      this.pendingInteractiveOps.push({
        kind: 'op',
        op: ops[i],
        autoPigmentCursor: i === 0 ? autoPigmentCursor : undefined,
        sumiNextIsClear: i === 0 ? sumiNextIsClear : undefined,
      });
    }
    this.scheduleInteractiveFlush();
  }

  /**
   * Queues an interactive obstacle pointerdown whose hit-test (drag existing) vs placement
   * (domain-connectivity & MAX_OBSTACLES check) runs atomically inside the exclusive lock
   * against live `this.obstacles` in strict FIFO order.
   */
  enqueueInteractiveObstaclePointerDown(
    sessionId: number,
    x: number,
    y: number,
    fallbackObstacle: ParametricObstacle,
    hitMargin = 0.015,
  ): void {
    if (
      this.destroyed ||
      !Number.isInteger(sessionId) ||
      sessionId <= 0 ||
      !Number.isFinite(x) ||
      !Number.isFinite(y)
    ) {
      return;
    }
    this.pendingInteractiveOps.push({
      kind: 'obstacle-pointer-down',
      sessionId,
      x,
      y,
      fallbackObstacle: { ...fallbackObstacle },
      hitMargin,
    });
    this.scheduleInteractiveFlush();
  }

  /**
   * Queues an interactive obstacle drag delta for `sessionId`; consecutive moves are coalesced
   * inside the lock, domain topology is validated before mutating, and the entire drag pushes
   * a single undo checkpoint.
   */
  enqueueInteractiveDragObstacleMove(sessionId: number, dx: number, dy: number): void {
    if (
      this.destroyed ||
      !Number.isInteger(sessionId) ||
      sessionId <= 0 ||
      !Number.isFinite(dx) ||
      !Number.isFinite(dy)
    ) {
      return;
    }
    this.pendingInteractiveOps.push({ kind: 'drag-obstacle-move', sessionId, dx, dy });
    this.scheduleInteractiveFlush();
  }

  /** Ends an active interactive obstacle drag session so the next drag starts a fresh undo step. */
  enqueueInteractiveDragObstacleEnd(sessionId: number): void {
    if (this.destroyed || !Number.isInteger(sessionId) || sessionId <= 0) return;
    this.pendingInteractiveOps.push({ kind: 'drag-obstacle-end', sessionId });
    this.scheduleInteractiveFlush();
  }

  /**
   * Queues an interactive Alt/right-click obstacle removal whose hit-test runs atomically
   * inside the exclusive lock against live `this.obstacles` in strict FIFO order.
   */
  enqueueInteractiveRemoveObstacleAt(x: number, y: number): void {
    if (this.destroyed) return;
    this.pendingInteractiveOps.push({ kind: 'remove-obstacle-at', x, y });
    this.scheduleInteractiveFlush();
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

  /**
   * Subscribes to non-fatal user-facing notices (such as refused interactive obstacle edits).
   * Passing an empty string clears any active notice in the UI.
   */
  onNotice(listener: (message: string) => void): () => void {
    this.noticeListeners.add(listener);
    return () => this.noticeListeners.delete(listener);
  }

  private emitNotice(message: string): void {
    for (const listener of this.noticeListeners) {
      listener(message);
    }
  }

  /** Subscribes to GPU undo stack depth changes (push, pop, clear, resize). */
  onUndoChange(listener: () => void): () => void {
    this.undoListeners.add(listener);
    return () => this.undoListeners.delete(listener);
  }

  private emitUndoChange(): void {
    for (const listener of this.undoListeners) {
      listener();
    }
  }

  /** Subscribes to non-destructive timeline recipe/mute/scrub updates. */
  onTimelineChange(listener: (hint?: 'step-tick' | 'full') => void): () => void {
    this.timelineListeners.add(listener);
    return () => this.timelineListeners.delete(listener);
  }

  private emitTimelineChange(hint: 'step-tick' | 'full' = 'full'): void {
    if (this.suppressConfigEmit) return;
    for (const listener of this.timelineListeners) {
      listener(hint);
    }
  }

  allocateStrokeId(): number {
    return this.nextStrokeId++;
  }

  private bumpStrokeIdAbove(ops: readonly RecipeOp[]): void {
    for (const op of ops) {
      if (
        op.type === 'stir' ||
        op.type === 'velocity-brush' ||
        op.type === 'splat-dye' ||
        op.type === 'drop'
      ) {
        if (op.strokeId !== undefined && op.strokeId >= this.nextStrokeId) {
          this.nextStrokeId = op.strokeId + 1;
        }
      }
    }
  }

  private isTrailingOpMuted(): boolean {
    const len = this.recipeLog.length;
    return len > 0 && this.timelineDisabledIndices.has(len - 1);
  }

  private clearTimelinePlaybackState(): void {
    this.timelineDisabledIndices.clear();
    this.timelineHeadIndex = null;
  }

  private truncateTimelineToHeadIfScrubbed(): void {
    if (this.timelineHeadIndex === null) return;
    const ops = this.recipeLog.export();
    const keepCount = Math.max(0, Math.min(ops.length, this.timelineHeadIndex + 1));
    const removed = ops.length - keepCount;
    this.recipeLog.replace(ops.slice(0, keepCount));
    for (const idx of [...this.timelineDisabledIndices]) {
      if (idx >= keepCount) this.timelineDisabledIndices.delete(idx);
    }
    this.timelineHeadIndex = null;
    if (removed > 0) {
      this.emitNotice(
        `Discarded ${removed} future timeline ${removed === 1 ? 'op' : 'ops'} after editing from scrubbed point.`,
      );
    }
  }

  getTrailingStepTick(): { index: number; count: number; dt: number | undefined } | null {
    if (this.timelineHeadIndex !== null || this.isTrailingOpMuted()) return null;
    return this.recipeLog.peekTrailingStepInfo();
  }

  getTimelineUiSnapshot(): TimelineUiSnapshot {
    const ops = this.recipeLog.peekOps();
    const disabledSorted = [...this.timelineDisabledIndices].sort((a, b) => a - b);
    const rows = buildTimelineRows(ops, this.timelineDisabledIndices, this.timelineHeadIndex, {
      stripVectors: true,
    });
    return {
      rows,
      disabledIndices: disabledSorted,
      headIndex: this.timelineHeadIndex,
      lockedPrefixLength: computeLockedPrefixLength(ops),
      opCount: ops.length,
    };
  }

  getTimeline(): TimelineSnapshot {
    const ops = this.recipeLog.export();
    const disabledSorted = [...this.timelineDisabledIndices].sort((a, b) => a - b);
    const rows = buildTimelineRows(ops, this.timelineDisabledIndices, this.timelineHeadIndex);
    return {
      ops,
      rows,
      disabledIndices: disabledSorted,
      headIndex: this.timelineHeadIndex,
      lockedPrefixLength: computeLockedPrefixLength(ops),
    };
  }

  getObstacles(): ParametricObstacle[] {
    return cloneObstacles(this.obstacles);
  }

  /**
   * Returns a human-readable refusal reason if adding `obstacle` would exceed `MAX_OBSTACLES`,
   * fail validation, seal an inflow/outflow edge, or trap a disconnected pocket of fluid;
   * returns `null` when placement is allowed.
   */
  diagnoseAddObstacle(obstacle: ParametricObstacle): string | null {
    if (this.obstacles.length >= MAX_OBSTACLES) {
      return `Obstacle limit reached (max ${MAX_OBSTACLES}). Right-click or Alt-click an obstacle to remove it.`;
    }
    try {
      validateObstacle(obstacle, 'obstacle');
    } catch (err) {
      return err instanceof Error ? err.message : String(err);
    }
    const n = this.grid.n;
    const candidate = new Float32Array(n * n);
    rasterizeObstacles(
      [...this.obstacles, normalizeObstacle(obstacle)],
      candidate,
      n,
      this.config.bcX,
      this.config.bcY,
    );
    const status = diagnoseDomainTopology(candidate, n, this.config.bcX, this.config.bcY);
    if (status === 'ok') return null;
    if (status === 'empty') return 'Obstacle blocked: no open fluid would remain.';
    if (status === 'sealed-edge') return 'Obstacle blocked: would seal an inflow or outflow edge.';
    if (status === 'split-outflow') return 'Obstacle blocked: would split an open outflow edge.';
    return 'Obstacle blocked: would trap a pocket of fluid.';
  }

  /**
   * Synchronously checks whether adding `obstacle` respects `MAX_OBSTACLES` and keeps the
   * fluid domain 1-connected and unsealed (used by interactive Obstacle clicks).
   */
  canAddObstacle(obstacle: ParametricObstacle): boolean {
    return this.diagnoseAddObstacle(obstacle) === null;
  }

  private markStateDirty(): void {
    this.renderDirty = true;
    this.diagnosticsVersion++;
  }

  markRenderDirty(): void {
    this.renderDirty = true;
  }

  needsRender(): boolean {
    return this.renderDirty;
  }

  getDiagnosticsVersion(): number {
    return this.diagnosticsVersion;
  }

  getCachedTotalInkVolume(): number {
    return this.uiPreviewInkVolume;
  }

  getAutoPigmentCursor(): number {
    return this.autoPigmentCursor;
  }

  getSumiNextIsClear(): boolean {
    return this.sumiNextIsClear;
  }

  setSumiNextIsClear(nextIsClear: boolean): void {
    this.sumiNextIsClear = Boolean(nextIsClear);
  }

  peekNextDropPigment(): number {
    if (this.config.activePigment >= 0) {
      return Math.min(MAX_PIGMENTS - 1, this.config.activePigment);
    }
    const colors = Math.max(1, Math.min(MAX_PIGMENTS, this.config.numColors));
    return this.autoPigmentCursor % colors;
  }

  consumeNextDropPigment(): number {
    const slot = this.peekNextDropPigment();
    if (this.config.activePigment < 0) {
      this.autoPigmentCursor = (this.autoPigmentCursor + 1) % Math.max(1, this.config.numColors);
    }
    return slot;
  }

  private emitConfig(): void {
    this.markStateDirty();
    if (this.suppressConfigEmit) return;
    const snap = this.getConfig();
    for (const listener of this.configListeners) {
      listener(snap);
    }
  }

  getConfig(): SimConfig {
    return {
      ...this.config,
      pigments: clonePigments(this.config.pigments),
    };
  }

  isPaused(): boolean {
    return this.paused;
  }

  pause(): void {
    if (!this.paused) {
      this.paused = true;
      this.diagnosticsVersion++;
      this.emitTimelineChange('full');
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
    this.paletteSeedCounter = 1;
    this.stoneSeedCounter = 1;
    this.curlNoiseSeedCounter = 0;
    this.resetDragObstacleBurst();
    this.truncateTimelineToHeadIfScrubbed();
    this.activeScrubBatchId = 0;
    this.recipeLog.push({ type: 'config', patch: { seed: this.config.seed } });
    this.emitTimelineChange();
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

  /** Updates only the GPU Kubelka-Munk palette uniform and renders immediately (no config/recipe/undo mutation). */
  previewPalette(pigments: readonly PigmentSpec[], paperColor?: string): void {
    if (this.destroyed || this.isBusy()) return;
    this.pendingPaletteRestore = false;
    this.renderer.updatePalette(
      pigments,
      paperColor ?? this.config.paperColor,
      this.config.opticalMode,
    );
    this.render();
  }

  /** Restores the committed `config` palette uniform to the renderer after a cancelled preview. */
  cancelPalettePreview(): void {
    if (this.destroyed) return;
    if (this.isBusy()) {
      this.pendingPaletteRestore = true;
      return;
    }
    this.pendingPaletteRestore = false;
    this.renderer.updatePalette(
      this.config.pigments,
      this.config.paperColor,
      this.config.opticalMode,
    );
    this.render();
  }

  /**
   * Generates a fresh deterministic pigment palette and live-recolors the tray without re-simulating,
   * preserving each slot's physical properties (density, viscosity, surfactant).
   */
  async refreshColors(style: 'marbling' | 'suminagashi' | 'jovian' = 'marbling'): Promise<void> {
    await this.runExclusive(async () => {
      const seed = (this.config.seed + this.paletteSeedCounter * 7919) >>> 0;
      const { pigments: generated, paperColor } = generateMarblingPalette(seed, this.config.numColors, style);
      const pigments: PigmentSpec[] = generated.map((gen, idx) => {
        const cur = this.config.pigments[idx];
        return {
          color: gen.color,
          opacity: gen.opacity,
          density: cur ? cur.density : gen.density,
          viscosity: cur ? cur.viscosity : gen.viscosity,
          surfactant: cur ? cur.surfactant : gen.surfactant,
        };
      });
      await this.applyOpUnlocked(
        { type: 'set-palette', pigments, paperColor, numColors: this.config.numColors },
        true,
        false,
        NO_EXPLICIT_PALETTE,
        true,
      );
      this.paletteSeedCounter++;
    });
  }

  /**
   * Regenerates an instant analytic multi-drop "Stone" marbling base using current drop settings.
   */
  async refreshDrops(): Promise<void> {
    await this.runExclusive(async () => {
      const seed = (this.config.seed + this.stoneSeedCounter * 104729) >>> 0;
      await this.applyOpUnlocked(
        {
          type: 'generate-stone',
          numDrops: this.config.numDrops,
          dropRadius: this.config.dropRadius,
          dropThickness: this.config.dropThickness,
          seed,
          clearFirst: true,
        },
        true,
        false,
        NO_EXPLICIT_PALETTE,
        true,
      );
      this.stoneSeedCounter++;
    });
  }

  /** Executes a single simultaneous multi-tine comb pass in analytic, hybrid, or physical mode. */
  async applyCombPass(pass: CombPass, mode?: CombMode): Promise<void> {
    await this.applyOp({ type: 'comb-pass', pass, mode }, true);
  }

  /** Applies one of the 8 built-in traditional/modern marbling pattern presets. */
  async applyCombPattern(
    name?: CombPatternName,
    opts: { mode?: CombMode; tineWidthScale?: number } = {},
  ): Promise<void> {
    await this.runExclusive(async () => {
      await this.applyOpUnlocked(
        {
          type: 'comb-pattern',
          name: name ?? this.config.combPattern,
          mode: opts.mode,
          tineWidthScale: opts.tineWidthScale,
        },
        true,
        false,
        NO_EXPLICIT_PALETTE,
        true,
      );
      await this.gpu.device.queue.onSubmittedWorkDone();
    });
  }

  /**
   * Parses an SVG combing pattern document into ordered simultaneous passes and executes them.
   * Records self-contained `comb-pass` ops into the recipe log so exported JSON recipes replay cleanly,
   * and pushes a single undo checkpoint so the entire imported SVG undoes atomically.
   */
  async importSvgPattern(
    svgText: string,
    opts: { tineWidthScale?: number; mode?: CombMode } = {},
  ): Promise<CombPass[]> {
    return this.runExclusive(async () => {
      const scale = opts.tineWidthScale ?? this.config.combTineWidthScale;
      const passes = parseSvgCombingPattern(svgText, scale);
      const ops: RecipeOp[] = passes.map((pass) => ({
        type: 'comb-pass',
        pass,
        mode: opts.mode ?? pass.mode ?? this.config.combMode,
      }));
      // Validate every generated pass before snapshotting so rejected SVGs never push empty undo entries
      for (const op of ops) {
        validateRecipeOp(op);
      }
      this.pushUndoSnapshotUnlocked('canvas');
      await this.applyOpBatchUnlocked(ops, true, false, 'none');
      await this.gpu.device.queue.onSubmittedWorkDone();
      return passes;
    });
  }

  /** Injects divergence-free 2D curl-noise velocity distortion (and optional advection steps). */
  async applyCurlNoise(
    opts: { strength?: number; scale?: number; seed?: number; steps?: number } = {},
  ): Promise<void> {
    await this.applyOp(
      {
        type: 'curl-noise',
        strength: opts.strength,
        scale: opts.scale,
        seed: opts.seed,
        steps: opts.steps,
      },
      true,
    );
  }

  /** Injects an arbitrary 2D vector field (e.g. from image import or preset) into the MAC velocity grid. */
  async applyVelocityField(field: VelocityFieldSpec): Promise<void> {
    await this.applyOp({ type: 'apply-velocity-field', field }, true);
  }

  /**
   * Resets marbling strokes/velocity cleanly while preserving the active palette, paper color,
   * and settings (reloads the active workflow scene or current preset base). Undoable via the
   * snapshot stack.
   */
  async resetMarbling(): Promise<void> {
    await this.runExclusive(async () => {
      await this.resetActiveSceneUnlocked();
    });
  }

  /** Returns current GPU snapshot undo stack depth. */
  getUndoDepth(): number {
    return this.undoHistory.depth;
  }

  /** Returns current GPU snapshot undo stack capacity for active resolution. */
  getUndoCapacity(): number {
    return this.undoHistory.capacity;
  }

  /** True when at least one GPU undo snapshot is available. */
  canUndo(): boolean {
    return this.undoHistory.canUndo;
  }

  private markVelocityActive(impulseBound: number): void {
    this.velocityIdenticallyZero = false;
    const inc = Number.isFinite(impulseBound) ? Math.max(0.25, Math.abs(impulseBound)) : 1e6;
    this.velDecayUpperBound = Math.min(1e6, this.velDecayUpperBound + inc);
  }

  private encodePostStateRestore(
    encoder: GPUCommandEncoder,
    reprojectVelocity = false,
    preserveDeferredInkInit = false,
  ): void {
    const n = this.grid.n;
    this.grid.p.clear(encoder);
    if (reprojectVelocity) {
      this.encodeBoundaryAndProject(encoder, Math.max(this.config.mgpcgIters, 12), 2);
    } else {
      const pass = encoder.beginComputePass({ label: 'history:restore-bc-div-vort' });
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
    this.flowMap.resetVelocityWindow(encoder, this.grid);
    if (preserveDeferredInkInit) {
      this.flowMap.resetInkMaps(encoder, false, false);
      this.flowMap.syncDyeBaseFromInit(encoder);
    } else {
      this.flowMap.resetInkMaps(encoder, true, false);
      this.flowMap.encodeRefreshInkStats(encoder, this.config);
    }
  }

  /**
   * Restores the most recent GPU snapshot (ink thickness, MAC velocity, obstacles, recipe history,
   * deferred analytic comb chain, and only the config fields owned by the snapshot's scope so
   * unrelated settings edited afterward stay intact). Returns true if a snapshot was restored.
   */
  async undo(): Promise<boolean> {
    return this.runExclusive(async () => {
      if (!this.undoHistory.canUndo) {
        return false;
      }
      const topCombChain = this.undoHistory.peekTopMeta()?.combChain;
      const hasCombChain = Boolean(topCombChain && topCombChain.length > 0);
      const encoder = this.gpu.device.createCommandEncoder({ label: 'history:undo-restore' });
      const popped = this.undoHistory.popAndRestore(
        encoder,
        hasCombChain ? this.flowMap.dyeInit : this.flowMap.dye.read,
        this.grid.u.read,
        this.grid.v.read,
      );
      if (!popped) {
        return false;
      }

      const { meta: restored, release } = popped;
      let submitted = false;
      try {
        const n = this.grid.n;
        let forceRestoreBcs = false;
        if (restored.scope !== 'preset' && restored.scope !== 'workflow' && restored.obstacles.length > 0) {
          const candSolid = new Float32Array(n * n);
          rasterizeObstacles(restored.obstacles, candSolid, n, this.config.bcX, this.config.bcY);
          if (!isDomainConnectedAndUnsealed(candSolid, n, this.config.bcX, this.config.bcY)) {
            forceRestoreBcs = true;
          }
        }

        // Restore only config fields owned by this snapshot's scope (plus workflow override keys, postActionConfig for timeline scope, and BCs if needed for obstacle validity)
        applyScopedUndoConfig(
          this.config,
          restored.config,
          restored.scope,
          forceRestoreBcs,
          restored.extraUndoKeys,
          restored.postActionConfig,
        );
        const bcDiffersFromSnap =
          this.config.bcX !== restored.config.bcX || this.config.bcY !== restored.config.bcY;
        const inflowDiffersFromSnap =
          this.config.inflowSpeed !== restored.config.inflowSpeed &&
          (this.config.bcX === 'inflow' || this.config.bcY === 'inflow');
        const advectionDiffersFromSnap =
          restored.config.advectionMode !== undefined &&
          this.config.advectionMode !== restored.config.advectionMode;
        const inkDiffusionToggledFromSnap =
          restored.config.inkDiffusion !== undefined &&
          (this.config.inkDiffusion > 1e-9) !== (restored.config.inkDiffusion > 1e-9);

        this.solver.setBoundaryModes(this.config.bcX, this.config.bcY);
        this.writeSimParams(this.config.dt);
        this.renderer.updatePalette(this.config.pigments, this.config.paperColor, this.config.opticalMode);

        this.obstacles = cloneObstacles(restored.obstacles);
        const restoreChain =
          hasCombChain && restored.combChain && restored.combChain.length > 0
            ? restored.combChain
            : null;
        this.pendingVelWindowReset = false;
        const hasInflow = this.config.bcX === 'inflow' || this.config.bcY === 'inflow';
        this.velocityIdenticallyZero = Boolean(restored.velocityIdenticallyZero) && !hasInflow;
        this.velDecayUpperBound = this.velocityIdenticallyZero
          ? 0
          : Math.max(restored.velDecayUpperBound ?? 10.0, hasInflow ? 20.0 : 0);
        this.clearDragObstacleSession();

        if (restoreChain && bcDiffersFromSnap && this.obstacles.length > 0) {
          // Evaluate the snapshotted comb chain against the snapshot's original BC solid mask first
          // (matching recipe replay where the comb ran before the kept BC switch), then commit and
          // rasterize/reproject against the kept post-undo BCs.
          rasterizeObstacles(
            this.obstacles,
            this.solidCpu,
            n,
            restored.config.bcX,
            restored.config.bcY,
          );
          this.grid.solid.write(this.solidCpu);
          this.flowMap.resetInkMaps(encoder, false, false);
          this.flowMap.syncDyeBaseFromInit(encoder);
          this.gpu.device.queue.submit([encoder.finish()]);
          submitted = true;
          await this.combSystem.restoreAndDispatchChain(
            restoreChain,
            this.grid,
            this.flowMap,
            this.config,
          );
          this.solidCount = rasterizeObstacles(
            this.obstacles,
            this.solidCpu,
            n,
            this.config.bcX,
            this.config.bcY,
          );
          this.grid.solid.write(this.solidCpu);
          this.solver.markSolidDirty();
          const postEnc = this.gpu.device.createCommandEncoder({
            label: 'history:undo-kept-bc-post-restore',
          });
          this.encodePostStateRestore(postEnc, true, false);
          this.gpu.device.queue.submit([postEnc.finish()]);
        } else {
          this.solidCount = rasterizeObstacles(
            this.obstacles,
            this.solidCpu,
            n,
            this.config.bcX,
            this.config.bcY,
          );
          // Queue-ordered before submit([encoder.finish()]) so subsequent kernels see restored solid mask
          this.grid.solid.write(this.solidCpu);
          this.solver.markSolidDirty();

          this.encodePostStateRestore(
            encoder,
            bcDiffersFromSnap || inflowDiffersFromSnap,
            Boolean(restoreChain),
          );
          this.gpu.device.queue.submit([encoder.finish()]);
          submitted = true;
          if (restoreChain) {
            await this.combSystem.restoreAndDispatchChain(
              restoreChain,
              this.grid,
              this.flowMap,
              this.config,
            );
            // If a kept post-snapshot config change would call resetInkMaps during recipe replay
            // (BC, advectionMode, or inkDiffusion toggle), commit the restored chain so replay matches bit-for-bit.
            if (bcDiffersFromSnap || advectionDiffersFromSnap || inkDiffusionToggledFromSnap) {
              const commitEnc = this.gpu.device.createCommandEncoder({
                label: 'history:undo-commit-kept-config',
              });
              this.flowMap.commitDeferredInk(commitEnc);
              this.gpu.device.queue.submit([commitEnc.finish()]);
            }
          }
        }
        await this.gpu.device.queue.onSubmittedWorkDone();
        release(true);

        this.stepCount = restored.stepCount;
        this.simTime = restored.simTime;
        this.timelineDisabledIndices = new Set(restored.timelineDisabledIndices ?? []);
        this.timelineHeadIndex = restored.timelineHeadIndex ?? null;
        this.activeScrubBatchId = 0;
        this.recipeLog.replace(restored.recipeOps);
        this.bumpStrokeIdAbove(restored.recipeOps);
        const keptPatch = diffUndoKeptRecipeConfig(restored.config, this.config);
        if (Object.keys(keptPatch).length > 0) {
          if (this.timelineHeadIndex !== null) {
            const opsWithKept = this.recipeLog.export();
            const insertIdx = Math.max(0, Math.min(opsWithKept.length, this.timelineHeadIndex + 1));
            opsWithKept.splice(insertIdx, 0, { type: 'config', patch: keptPatch });
            const shifted = new Set<number>();
            for (const d of this.timelineDisabledIndices) {
              shifted.add(d >= insertIdx ? d + 1 : d);
            }
            this.timelineDisabledIndices = shifted;
            this.recipeLog.replace(opsWithKept);
            this.timelineHeadIndex = insertIdx >= opsWithKept.length - 1 ? null : insertIdx;
          } else {
            this.recipeLog.push({ type: 'config', patch: keptPatch });
          }
        }
        this.autoPigmentCursor = restored.autoPigmentCursor;
        this.sumiNextIsClear =
          restored.sumiNextIsClear ??
          inferSumiNextIsClearFromOps(
            this.recipeLog.peekOps(),
            this.timelineDisabledIndices,
            this.timelineHeadIndex,
          );
        if (restored.scope !== 'canvas') {
          this.paletteSeedCounter = restored.paletteSeedCounter;
        }
        this.stoneSeedCounter = restored.stoneSeedCounter;
        this.curlNoiseSeedCounter = restored.curlNoiseSeedCounter;
        this.uiPreviewInkVolume = restored.uiPreviewInkVolume;

        this.markStateDirty();
        this.emitConfig();
        this.emitTimelineChange();
        return true;
      } catch (err) {
        release(!submitted);
        throw err;
      } finally {
        this.emitUndoChange();
      }
    });
  }

  private pushUndoSnapshotUnlocked(
    scope: UndoRestoreScope = 'canvas',
    autoPigmentCursorOverride?: number,
    extraUndoKeys?: readonly (keyof UndoConfigSnapshot)[],
    sumiNextIsClearOverride?: boolean,
  ): void {
    const combChain = this.flowMap.isDeferredInkActive ? this.combSystem.snapshotChain() : null;
    const dyeSrc = combChain ? this.flowMap.dyeInit : this.flowMap.dye.read;
    const encoder = this.gpu.device.createCommandEncoder({ label: 'history:push-snapshot' });
    this.undoHistory.pushSnapshot(
      encoder,
      dyeSrc,
      this.grid.u.read,
      this.grid.v.read,
      {
        scope,
        ...(extraUndoKeys && extraUndoKeys.length > 0 ? { extraUndoKeys } : {}),
        config: extractUndoConfigSnapshot(this.config),
        obstacles: this.obstacles,
        stepCount: this.stepCount,
        simTime: this.simTime,
        recipeOps: this.recipeLog.export(),
        autoPigmentCursor: autoPigmentCursorOverride ?? this.autoPigmentCursor,
        sumiNextIsClear: sumiNextIsClearOverride ?? this.sumiNextIsClear,
        paletteSeedCounter: this.paletteSeedCounter,
        stoneSeedCounter: this.stoneSeedCounter,
        curlNoiseSeedCounter: this.curlNoiseSeedCounter,
        uiPreviewInkVolume: this.uiPreviewInkVolume,
        timelineDisabledIndices: [...this.timelineDisabledIndices],
        timelineHeadIndex: this.timelineHeadIndex,
        velocityIdenticallyZero: this.velocityIdenticallyZero,
        velDecayUpperBound: this.velDecayUpperBound,
        ...(combChain ? { combChain } : {}),
      },
    );
    this.gpu.device.queue.submit([encoder.finish()]);
    this.emitUndoChange();
  }

  exportRecipe(): RecipeOp[] {
    return buildActivePlaybackRecipe(
      this.recipeLog.export(),
      this.timelineDisabledIndices,
      this.timelineHeadIndex,
    );
  }

  private async yieldToEventLoop(): Promise<void> {
    if (typeof MessageChannel === 'function') {
      await new Promise<void>((resolve) => {
        const ch = new MessageChannel();
        ch.port1.onmessage = () => {
          ch.port1.close();
          ch.port2.close();
          resolve();
        };
        ch.port2.postMessage(null);
      });
      return;
    }
    await Promise.resolve();
  }

  private async executeReplayOpsUnlocked(
    ops: readonly RecipeOp[],
    opts: {
      signal?: AbortSignal;
      abortMessage: string;
      onProgress?: (done: number, total: number) => void;
    },
  ): Promise<void> {
    const totalUnits = countRecipeProgressUnits(ops, RECIPE_REPLAY_STEP_CHUNK);
    let doneUnits = 0;
    let explicitBuoyancy = false;
    let explicitPalette: ExplicitPaletteFlags = { ...NO_EXPLICIT_PALETTE };
    let explicitTurbulence: ExplicitTurbulenceFlags = { ...NO_EXPLICIT_TURBULENCE };

    for (let i = 0; i < ops.length; i++) {
      if (opts.signal?.aborted) {
        throw new Error(opts.abortMessage);
      }
      const op = ops[i];
      const nextOp = ops[i + 1];
      if (op.type === 'step') {
        let remaining = Math.floor(op.count);
        if (remaining <= 0) {
          doneUnits++;
          opts.onProgress?.(doneUnits, totalUnits);
        } else {
          while (remaining > 0) {
            if (opts.signal?.aborted) {
              throw new Error(opts.abortMessage);
            }
            const chunk = Math.min(remaining, RECIPE_REPLAY_STEP_CHUNK);
            await this.applyOpUnlocked(
              { type: 'step', count: chunk, ...(op.dt !== undefined ? { dt: op.dt } : {}) },
              false,
              false,
              NO_EXPLICIT_PALETTE,
              false,
              NO_EXPLICIT_TURBULENCE,
              false,
              true,
            );
            remaining -= chunk;
            doneUnits++;
            opts.onProgress?.(doneUnits, totalUnits);
            if (opts.signal) {
              await this.yieldToEventLoop();
            }
          }
        }
      } else {
        const skipPresetReload =
          op.type === 'config' && (nextOp?.type === 'preset' || nextOp?.type === 'workflow');
        const skipStoneDrops =
          op.type === 'preset' && op.name === 'stone' && nextOp?.type === 'clear-ink';
        const preserveBuoyancy = op.type === 'preset' && explicitBuoyancy;
        const preservePalette = op.type === 'preset' ? explicitPalette : NO_EXPLICIT_PALETTE;
        const preserveTurbulence =
          op.type === 'preset' ? explicitTurbulence : NO_EXPLICIT_TURBULENCE;
        await this.applyOpUnlocked(
          op,
          false,
          preserveBuoyancy,
          preservePalette,
          false,
          preserveTurbulence,
          skipPresetReload,
          true,
          skipStoneDrops,
        );
        doneUnits++;
        opts.onProgress?.(doneUnits, totalUnits);
        if (opts.signal) {
          await this.yieldToEventLoop();
        }
      }
      explicitBuoyancy = nextExplicitBuoyancy(explicitBuoyancy, op);
      explicitPalette = nextExplicitPalette(explicitPalette, op);
      explicitTurbulence = nextExplicitTurbulence(explicitTurbulence, op);
    }
  }

  /**
   * Replays `nextOps` filtered by `nextDisabled` and `nextHead` atomically, backing up live GPU
   * state (`dye`, `u`, `v`, `p`, `mapStats`) so failures/cancellations roll back cleanly and
   * successful edits push (or coalesce, for scrubs) a `'timeline'` undo snapshot.
   */
  private async replayTimelineUnlocked(
    nextOps: readonly RecipeOp[],
    nextDisabled: ReadonlySet<number>,
    nextHead: number | null,
    pushUndo = true,
    opts?: { signal?: AbortSignal; onProgress?: (done: number, total: number) => void },
    scrubMeta?: { isScrub: boolean; coalescingScrub: boolean },
  ): Promise<void> {
    if (opts?.signal?.aborted) {
      throw new Error('Timeline replay cancelled.');
    }
    const activeOps = buildActivePlaybackRecipe(nextOps, nextDisabled, nextHead);
    for (const op of activeOps) {
      validateRecipeOp(op);
    }

    const backupConfig = this.getConfig();
    const backupObstacles = cloneObstacles(this.obstacles);
    const backupRecipe = this.recipeLog.export();
    const backupDisabled = new Set(this.timelineDisabledIndices);
    const backupHead = this.timelineHeadIndex;
    const backupStepCount = this.stepCount;
    const backupSimTime = this.simTime;
    const backupAutoPigmentCursor = this.autoPigmentCursor;
    const backupSumiNextIsClear = this.sumiNextIsClear;
    const backupPaletteSeedCounter = this.paletteSeedCounter;
    const backupStoneSeedCounter = this.stoneSeedCounter;
    const backupCurlNoiseSeedCounter = this.curlNoiseSeedCounter;
    const backupUiPreviewInkVolume = this.uiPreviewInkVolume;
    const backupPendingVelWindowReset = this.pendingVelWindowReset;
    const backupVelocityIdenticallyZero = this.velocityIdenticallyZero;
    const backupVelDecayUpperBound = this.velDecayUpperBound;
    const backupCombChain = this.flowMap.isDeferredInkActive ? this.combSystem.snapshotChain() : null;
    const backupN = this.grid.n;
    const backupM = this.flowMap.inkRes;

    const allocatedBackups: StorageBuffer[] = [];
    let backupDye: StorageBuffer;
    let backupU: StorageBuffer;
    let backupV: StorageBuffer;
    let backupP: StorageBuffer;
    let backupMapStats: StorageBuffer;
    try {
      backupDye = new StorageBuffer(this.gpu, 'timeline:backup:dye', backupM * backupM * 2, 16);
      allocatedBackups.push(backupDye);
      backupU = new StorageBuffer(this.gpu, 'timeline:backup:u', (backupN + 1) * backupN, 4);
      allocatedBackups.push(backupU);
      backupV = new StorageBuffer(this.gpu, 'timeline:backup:v', backupN * (backupN + 1), 4);
      allocatedBackups.push(backupV);
      backupP = new StorageBuffer(this.gpu, 'timeline:backup:p', backupN * backupN, 4);
      allocatedBackups.push(backupP);
      backupMapStats = new StorageBuffer(this.gpu, 'timeline:backup:mapStats', 8, 4);
      allocatedBackups.push(backupMapStats);
    } catch (err) {
      for (const buf of allocatedBackups) buf.destroy();
      throw err;
    }

    {
      const capEnc = this.gpu.device.createCommandEncoder({ label: 'timeline:backup-capture' });
      backupDye.copyFrom(capEnc, backupCombChain ? this.flowMap.dyeInit : this.flowMap.dye.read);
      backupU.copyFrom(capEnc, this.grid.u.read);
      backupV.copyFrom(capEnc, this.grid.v.read);
      backupP.copyFrom(capEnc, this.grid.p);
      this.flowMap.copyMapStatsTo(capEnc, backupMapStats);
      this.gpu.device.queue.submit([capEnc.finish()]);
    }

    let backupSynced = false;
    this.suspendUndoReset = true;
    this.suppressConfigEmit = true;
    try {
      if (activeOps.length === 0) {
        this.obstacles = [];
        this.solidCpu.fill(0);
        this.solidCount = 0;
        this.grid.solid.write(this.solidCpu);
        this.solver.markSolidDirty();
        const clearEnc = this.gpu.device.createCommandEncoder({ label: 'timeline:clear-empty' });
        this.grid.clearAll(clearEnc);
        this.flowMap.dye.clearBoth(clearEnc);
        this.flowMap.resetVelocityWindow(clearEnc, this.grid);
        this.flowMap.resetInkMaps(clearEnc, true, true);
        this.flowMap.encodeRefreshInkStats(clearEnc, this.config);
        this.gpu.device.queue.submit([clearEnc.finish()]);
        this.pendingVelWindowReset = false;
        this.velocityIdenticallyZero = this.config.bcX !== 'inflow' && this.config.bcY !== 'inflow';
        this.velDecayUpperBound = this.velocityIdenticallyZero ? 0 : 20.0;
        this.stepCount = 0;
        this.simTime = 0;
        this.uiPreviewInkVolume = 0;
      }

      await this.executeReplayOpsUnlocked(activeOps, {
        signal: opts?.signal,
        abortMessage: 'Timeline replay cancelled.',
        onProgress: opts?.onProgress,
      });

      const postActionConfig = extractUndoConfigSnapshot(this.config);
      if (this.grid.n !== backupN || this.flowMap.inkRes !== backupM) {
        this.undoHistory.resetDimensions(this.grid.n, this.flowMap.inkRes);
        this.activeScrubBatchId = 0;
      } else if (scrubMeta?.coalescingScrub) {
        const topHead = this.undoHistory.peekTopMeta()?.timelineHeadIndex ?? null;
        if (nextHead === topHead) {
          this.undoHistory.discardTop();
          this.activeScrubBatchId = 0;
        } else {
          this.undoHistory.updateTopPostActionConfig(postActionConfig);
        }
      } else if (pushUndo) {
        const isScrub = Boolean(scrubMeta?.isScrub);
        const scrubBatchId = isScrub ? this.nextScrubBatchSeq++ : 0;
        this.activeScrubBatchId = scrubBatchId;
        const snapEnc = this.gpu.device.createCommandEncoder({
          label: 'history:push-timeline-snapshot',
        });
        this.undoHistory.pushSnapshot(snapEnc, backupDye, backupU, backupV, {
          scope: 'timeline',
          config: extractUndoConfigSnapshot(backupConfig),
          postActionConfig,
          ...(isScrub ? { isScrub: true, scrubBatchId } : {}),
          obstacles: backupObstacles,
          stepCount: backupStepCount,
          simTime: backupSimTime,
          recipeOps: backupRecipe,
          autoPigmentCursor: backupAutoPigmentCursor,
          sumiNextIsClear: backupSumiNextIsClear,
          paletteSeedCounter: backupPaletteSeedCounter,
          stoneSeedCounter: backupStoneSeedCounter,
          curlNoiseSeedCounter: backupCurlNoiseSeedCounter,
          uiPreviewInkVolume: backupUiPreviewInkVolume,
          timelineDisabledIndices: [...backupDisabled],
          timelineHeadIndex: backupHead,
          velocityIdenticallyZero: backupVelocityIdenticallyZero,
          velDecayUpperBound: backupVelDecayUpperBound,
          ...(backupCombChain ? { combChain: backupCombChain } : {}),
        });
        this.gpu.device.queue.submit([snapEnc.finish()]);
      }

      await this.gpu.device.queue.onSubmittedWorkDone();
      backupSynced = true;

      this.recipeLog.replace(nextOps);
      this.bumpStrokeIdAbove(nextOps);
      this.timelineDisabledIndices = new Set(nextDisabled);
      this.timelineHeadIndex = nextHead;
      this.sumiNextIsClear = inferSumiNextIsClearFromOps(
        nextOps,
        this.timelineDisabledIndices,
        this.timelineHeadIndex,
      );

      this.suppressConfigEmit = false;
      this.emitNotice('');
      this.emitConfig();
      this.emitUndoChange();
      this.emitTimelineChange();
    } catch (err) {
      this.config = {
        ...backupConfig,
        pigments: clonePigments(backupConfig.pigments),
      };
      if (this.grid.n !== backupN) {
        await this.reallocateGrid(backupConfig.simRes, backupConfig.inkRes, false);
      } else if (this.flowMap.inkRes !== backupM) {
        await this.gpu.device.queue.onSubmittedWorkDone();
        this.flowMap.reallocateInk(backupConfig.inkRes);
        this.renderer.clearCache();
        this.clearKernelBindCaches();
      }
      this.rng.reseed(this.config.seed);
      this.solver.setBoundaryModes(this.config.bcX, this.config.bcY);
      this.writeSimParams(this.config.dt);
      this.renderer.updatePalette(
        this.config.pigments,
        this.config.paperColor,
        this.config.opticalMode,
      );

      this.obstacles = cloneObstacles(backupObstacles);
      this.solidCount = rasterizeObstacles(
        this.obstacles,
        this.solidCpu,
        this.grid.n,
        this.config.bcX,
        this.config.bcY,
      );
      this.grid.solid.write(this.solidCpu);
      this.solver.markSolidDirty();

      const hasCombChain = Boolean(backupCombChain && backupCombChain.length > 0);
      const restoreEnc = this.gpu.device.createCommandEncoder({
        label: 'timeline:rollback-restore',
      });
      (hasCombChain ? this.flowMap.dyeInit : this.flowMap.dye.read).copyFrom(restoreEnc, backupDye);
      this.grid.u.read.copyFrom(restoreEnc, backupU);
      this.grid.v.read.copyFrom(restoreEnc, backupV);
      this.encodePostStateRestore(restoreEnc, false, hasCombChain);
      this.grid.p.copyFrom(restoreEnc, backupP);
      this.flowMap.restoreMapStatsReinitCount(restoreEnc, backupMapStats);
      this.pendingVelWindowReset = backupPendingVelWindowReset;
      this.velocityIdenticallyZero = backupVelocityIdenticallyZero;
      this.velDecayUpperBound = backupVelDecayUpperBound;
      this.gpu.device.queue.submit([restoreEnc.finish()]);
      if (hasCombChain) {
        await this.combSystem.restoreAndDispatchChain(
          backupCombChain!,
          this.grid,
          this.flowMap,
          this.config,
        );
      }

      this.stepCount = backupStepCount;
      this.simTime = backupSimTime;
      this.recipeLog.replace(backupRecipe);
      this.timelineDisabledIndices = backupDisabled;
      this.timelineHeadIndex = backupHead;
      this.autoPigmentCursor = backupAutoPigmentCursor;
      this.sumiNextIsClear = backupSumiNextIsClear;
      this.paletteSeedCounter = backupPaletteSeedCounter;
      this.stoneSeedCounter = backupStoneSeedCounter;
      this.curlNoiseSeedCounter = backupCurlNoiseSeedCounter;
      this.uiPreviewInkVolume = backupUiPreviewInkVolume;

      await this.gpu.device.queue.onSubmittedWorkDone();
      backupSynced = true;
      this.suppressConfigEmit = false;
      this.markStateDirty();
      this.emitConfig();
      this.emitTimelineChange();
      throw err;
    } finally {
      this.suppressConfigEmit = false;
      this.suspendUndoReset = false;
      this.clearDragObstacleSession();
      const destroyBackups = () => {
        for (const buf of allocatedBackups) buf.destroy();
      };
      if (backupSynced) {
        destroyBackups();
      } else {
        void this.gpu.device.queue.onSubmittedWorkDone().then(destroyBackups, destroyBackups);
      }
    }
  }

  /** Edits a parameter on timeline range `[startIndex..endIndex]` and replays non-destructively. */
  async editTimelineOp(
    startIndex: number,
    endIndex: number,
    fieldKey: string,
    value: string | number | boolean,
    opts?: { signal?: AbortSignal; onProgress?: (done: number, total: number) => void },
  ): Promise<void> {
    return this.runExclusive(async () => {
      const nextOps = applyTimelineRowEdit(
        this.recipeLog.export(),
        startIndex,
        endIndex,
        fieldKey,
        value,
      );
      this.activeScrubBatchId = 0;
      await this.replayTimelineUnlocked(
        nextOps,
        this.timelineDisabledIndices,
        this.timelineHeadIndex,
        true,
        opts,
      );
    });
  }

  /** Mutes or unmutes timeline range `[startIndex..endIndex]` and replays non-destructively. */
  async toggleTimelineOp(
    startIndex: number,
    endIndex: number,
    enabled?: boolean,
    opts?: { signal?: AbortSignal; onProgress?: (done: number, total: number) => void },
  ): Promise<void> {
    return this.runExclusive(async () => {
      const ops = this.recipeLog.export();
      const nextDisabled = toggleTimelineRange(
        ops,
        this.timelineDisabledIndices,
        startIndex,
        endIndex,
        enabled,
      );
      this.activeScrubBatchId = 0;
      await this.replayTimelineUnlocked(ops, nextDisabled, this.timelineHeadIndex, true, opts);
    });
  }

  /** Deletes unlocked timeline range `[startIndex..endIndex]` and replays non-destructively. */
  async deleteTimelineOp(
    startIndex: number,
    endIndex: number,
    opts?: { signal?: AbortSignal; onProgress?: (done: number, total: number) => void },
  ): Promise<void> {
    return this.runExclusive(async () => {
      const res = deleteTimelineRange(
        this.recipeLog.export(),
        this.timelineDisabledIndices,
        this.timelineHeadIndex,
        startIndex,
        endIndex,
      );
      this.activeScrubBatchId = 0;
      await this.replayTimelineUnlocked(res.ops, res.disabledIndices, res.headIndex, true, opts);
    });
  }

  /** Moves unlocked timeline range `[fromStart..fromEnd]` before `insertBeforeIndex` and replays. */
  async moveTimelineRow(
    fromStart: number,
    fromEnd: number,
    insertBeforeIndex: number,
    opts?: { signal?: AbortSignal; onProgress?: (done: number, total: number) => void },
  ): Promise<void> {
    return this.runExclusive(async () => {
      const res = moveTimelineRow(
        this.recipeLog.export(),
        this.timelineDisabledIndices,
        this.timelineHeadIndex,
        fromStart,
        fromEnd,
        insertBeforeIndex,
      );
      this.activeScrubBatchId = 0;
      await this.replayTimelineUnlocked(res.ops, res.disabledIndices, res.headIndex, true, opts);
    });
  }

  /** Scrubs playback head to `headIndex` (snapped to row boundary; `null` returns to live tip). */
  async scrubTimeline(
    headIndex: number | null,
    opts?: { signal?: AbortSignal; onProgress?: (done: number, total: number) => void },
  ): Promise<void> {
    return this.runExclusive(async () => {
      const ops = this.recipeLog.export();
      const nextHead = normalizeScrubHeadIndex(ops, headIndex);
      if (nextHead === this.timelineHeadIndex) return;
      const wasPaused = this.paused;
      if (nextHead !== null) {
        this.pause();
      }
      const top = this.undoHistory.peekTopMeta();
      const coalescingScrub =
        this.activeScrubBatchId > 0 &&
        top?.scope === 'timeline' &&
        top.isScrub === true &&
        top.scrubBatchId === this.activeScrubBatchId;
      try {
        await this.replayTimelineUnlocked(
          ops,
          this.timelineDisabledIndices,
          nextHead,
          !coalescingScrub,
          opts,
          { isScrub: true, coalescingScrub },
        );
      } catch (err) {
        if (!wasPaused) {
          this.resume();
        }
        throw err;
      }
    });
  }

  /**
   * Parses, validates, and replays a JSON recipe string. Validation runs completely before any
   * state mutation so invalid JSON never corrupts the active session.
   */
  async importRecipeJson(
    jsonText: string,
    opts?: {
      signal?: AbortSignal;
      onProgress?: (done: number, total: number, detail?: string) => void;
    },
  ): Promise<SimMetrics> {
    const ops = parseRecipeJson(jsonText);
    return this.runRecipe(ops, opts);
  }

  async setConfig(patch: Partial<SimConfig>, record = true): Promise<void> {
    return this.runExclusive(() => this.setConfigUnlocked(patch, record));
  }

  private async setConfigUnlocked(
    patch: Partial<SimConfig>,
    record: boolean,
    pushUndo = record,
    skipPresetReload = false,
  ): Promise<void> {
    validateConfigPatch(patch);
    this.resetDragObstacleBurst();

    const prevRes = this.config.simRes;
    const prevInkRes = this.config.inkRes;
    const prevPreset = this.config.preset;
    const prevBcX = this.config.bcX;
    const prevBcY = this.config.bcY;
    const prevInflowSpeed = this.config.inflowSpeed;
    const prevAdvection = this.config.advectionMode;
    const prevDamping = this.config.damping;
    const prevViscosity = this.config.viscosity;
    const prevThicknessViscosity = this.config.thicknessViscosity;
    const prevInkDiffusion = this.config.inkDiffusion;
    const prevBuoyancy = this.config.buoyancy;
    const prevShearJetStrength = this.config.shearJetStrength;
    const prevShearJetBands = this.config.shearJetBands;
    const prevWallSlip = this.config.wallSlip;
    const prevLfmWindow = this.config.lfmWindow;
    const prevDensities = this.config.pigments.map((p) => p.density);
    const prevViscWeights = this.config.pigments.map((p) => p.viscosity);

    const nextSimRes = patch.simRes ?? prevRes;
    const nextInkRes = patch.inkRes ?? prevInkRes;
    // Snapshot pre-switch state when switching presets without resizing grids so preset switches undo cleanly
    if (
      pushUndo &&
      patch.preset !== undefined &&
      patch.preset !== prevPreset &&
      nextSimRes === prevRes &&
      nextInkRes === prevInkRes
    ) {
      this.pushUndoSnapshotUnlocked('preset');
    }

    if (patch.preset !== undefined && patch.preset !== prevPreset) {
      applyPresetSwitchDefaults(this.config, patch);
    }

    Object.assign(this.config, patch);
    if (patch.pigments !== undefined) {
      this.config.pigments = clonePigments(patch.pigments);
    }

    if (patch.seed !== undefined) {
      this.config.seed = this.config.seed >>> 0;
      this.rng.reseed(this.config.seed);
      this.paletteSeedCounter = 1;
      this.stoneSeedCounter = 1;
      this.curlNoiseSeedCounter = 0;
    }

    // Always upload live Kubelka-Munk palette uniform immediately (zero re-simulation for color/opacity/optical changes)
    this.renderer.updatePalette(this.config.pigments, this.config.paperColor, this.config.opticalMode);

    let didResetGrid = false;
    if (this.config.simRes !== prevRes) {
      await this.reallocateGrid(this.config.simRes, this.config.inkRes, !skipPresetReload);
      didResetGrid = true;
    } else if (this.config.inkRes !== prevInkRes) {
      await this.gpu.device.queue.onSubmittedWorkDone();
      this.flowMap.reallocateInk(this.config.inkRes);
      if (!this.suspendUndoReset) {
        this.undoHistory.resetDimensions(this.config.simRes, this.config.inkRes);
        this.emitUndoChange();
      }
      this.renderer.clearCache();
      this.clearKernelBindCaches();
      if (!skipPresetReload) {
        await this.loadPresetUnlocked(this.config.preset, false, false, false, false, false);
      }
      didResetGrid = true;
    } else if (patch.preset !== undefined && patch.preset !== prevPreset) {
      await this.loadPresetUnlocked(this.config.preset, false, false, false, false, false);
      didResetGrid = true;
    } else {
      this.solver.setBoundaryModes(this.config.bcX, this.config.bcY);
      this.writeSimParams(this.config.dt);
      if (!skipPresetReload) {
        const bcChanged = this.config.bcX !== prevBcX || this.config.bcY !== prevBcY;
        const inflowChanged =
          this.config.inflowSpeed !== prevInflowSpeed &&
          (this.config.bcX === 'inflow' || this.config.bcY === 'inflow');
        const advectionChanged = this.config.advectionMode !== prevAdvection;
        const inkDiffusionToggled = (prevInkDiffusion > 1e-9) !== (this.config.inkDiffusion > 1e-9);
        const densityChanged =
          Math.abs(this.config.buoyancy) > 1e-9 &&
          this.config.pigments.some((p, idx) => p.density !== prevDensities[idx]);
        const viscWeightsChanged =
          this.config.thicknessViscosity > 1e-9 &&
          this.config.pigments.some((p, idx) => p.viscosity !== prevViscWeights[idx]);
        const physicsChanged =
          this.config.damping !== prevDamping ||
          this.config.viscosity !== prevViscosity ||
          this.config.thicknessViscosity !== prevThicknessViscosity ||
          this.config.buoyancy !== prevBuoyancy ||
          this.config.shearJetStrength !== prevShearJetStrength ||
          this.config.shearJetBands !== prevShearJetBands ||
          this.config.wallSlip !== prevWallSlip ||
          densityChanged ||
          viscWeightsChanged;
        const windowShrunk = this.config.lfmWindow < prevLfmWindow;

        if (bcChanged || inflowChanged) {
          if (bcChanged && this.obstacles.length > 0) {
            const pruned = pruneObstaclesForDomain(
              this.obstacles,
              this.solidCpu,
              this.grid.n,
              this.config.bcX,
              this.config.bcY,
            );
            this.obstacles = pruned.obstacles;
            this.solidCount = pruned.solidCount;
            this.clearDragObstacleSession();
            this.grid.solid.write(this.solidCpu);
            this.solver.markSolidDirty();
          }
          const encoder = this.gpu.device.createCommandEncoder({ label: 'config:bc-reproject' });
          this.encodeBoundaryAndProject(encoder, Math.max(this.config.mgpcgIters, 12), 2);
          this.flowMap.resetVelocityWindow(encoder, this.grid);
          this.pendingVelWindowReset = false;
          if (this.config.bcX === 'inflow' || this.config.bcY === 'inflow') {
            this.velocityIdenticallyZero = false;
            this.velDecayUpperBound = Math.max(this.velDecayUpperBound, 20.0);
          }
          if (bcChanged || advectionChanged || inkDiffusionToggled) {
            this.flowMap.resetInkMaps(encoder, true, false);
          }
          this.gpu.device.queue.submit([encoder.finish()]);
          await this.gpu.device.queue.onSubmittedWorkDone();
        } else if (advectionChanged || windowShrunk || physicsChanged || inkDiffusionToggled) {
          const encoder = this.gpu.device.createCommandEncoder({ label: 'config:flowmap-reset' });
          if (advectionChanged || windowShrunk || physicsChanged) {
            this.flowMap.resetVelocityWindow(encoder, this.grid);
            this.pendingVelWindowReset = false;
          }
          if (advectionChanged || inkDiffusionToggled) {
            this.flowMap.resetInkMaps(encoder, true, false);
          }
          this.gpu.device.queue.submit([encoder.finish()]);
          await this.gpu.device.queue.onSubmittedWorkDone();
        }
      }
    }

    if (record) {
      if (didResetGrid) {
        this.activeScrubBatchId = 0;
        this.recipeLog.resetFromPreset(this.config, this.config.preset);
        this.clearTimelinePlaybackState();
        this.emitTimelineChange();
      } else {
        const recipePatchKeys = Object.keys(patch).filter((k) => RECIPE_CONFIG_KEYS.has(k));
        if (recipePatchKeys.length > 0) {
          const isToolOnlyWhileScrubbed =
            this.timelineHeadIndex !== null &&
            recipePatchKeys.every((k) => TOOL_ONLY_CONFIG_KEYS.has(k));
          if (!isToolOnlyWhileScrubbed) {
            this.activeScrubBatchId = 0;
            this.truncateTimelineToHeadIfScrubbed();
            this.recipeLog.push({ type: 'config', patch });
            this.emitTimelineChange();
          }
        }
      }
    }
    this.emitConfig();
  }

  private async reallocateGrid(
    newRes: SimConfig['simRes'],
    newInkRes: SimConfig['inkRes'],
    loadPreset = true,
  ): Promise<void> {
    await this.gpu.device.queue.onSubmittedWorkDone();
    this.clearDragObstacleSession(true);

    const oldGrid = this.grid;
    const oldSolver = this.solver;
    const oldMetrics = this.metricsCollector;

    this.grid = new MacGrid(this.gpu, newRes);
    this.obstacles = [];
    this.solidCpu = new Float32Array(newRes * newRes);
    this.solidCount = 0;

    this.solver = await MultigridSolver.create(this.gpu, this.grid);
    this.metricsCollector = await MetricsCollector.create(this.gpu, this.grid);
    this.flowMap.reallocateSim(newRes);
    this.dropSystem.reallocateSim(newRes);
    this.turbulence.reallocateSim(newRes);
    if (newInkRes !== this.flowMap.inkRes) {
      this.flowMap.reallocateInk(newInkRes);
    }
    if (!this.suspendUndoReset) {
      this.undoHistory.resetDimensions(newRes, newInkRes);
      this.emitUndoChange();
    }

    this.solver.setBoundaryModes(this.config.bcX, this.config.bcY);
    this.renderer.clearCache();
    this.clearKernelBindCaches();

    oldMetrics.destroy();
    oldSolver.destroy();
    oldGrid.destroy();

    this.writeSimParams(this.config.dt);
    if (loadPreset) {
      // Preserve current bcX/bcY/palette/turbulence across resolution changes
      await this.loadPresetUnlocked(this.config.preset, false, false, false, false, false);
    }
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
    this.dropSystem.clearBindCaches();
    this.combSystem.clearBindCaches();
    this.turbulence.clearBindCaches();
    this.velocityField.clearBindCaches();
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
    this.interactF32[15] = 0;
    target.write(new Uint8Array(this.interactData));
  }

  async loadPreset(
    name: PresetName,
    record = true,
    applyBoundaryDefaults = true,
    applyBuoyancyDefault = applyBoundaryDefaults,
    applyPaletteDefault: boolean | ExplicitPaletteFlags = applyBoundaryDefaults,
    applyTurbulenceDefault: boolean | ExplicitTurbulenceFlags = applyBoundaryDefaults,
  ): Promise<void> {
    if (!isValidPreset(name)) {
      throw new Error(`Invalid preset "${String(name)}". Expected one of: ${VALID_PRESETS.join(', ')}`);
    }
    return this.runExclusive(async () => {
      if (record) {
        this.pushUndoSnapshotUnlocked('preset');
      }
      await this.loadPresetUnlocked(
        name,
        record,
        applyBoundaryDefaults,
        applyBuoyancyDefault,
        applyPaletteDefault,
        applyTurbulenceDefault,
      );
    });
  }

  /**
   * Loads one of the 6 curated workflow presets (Traditional Marbling, Suminagashi Pond, Blank Bath,
   * Rayleigh-Taylor Plumes, Jovian Bands, von Karman Vortex Street) while preserving `simRes`/`inkRes`.
   * Pushes a single `'workflow'` undo snapshot by default so the entire workflow switch undoes atomically.
   */
  async applyWorkflow(
    name: WorkflowName,
    opts: {
      seed?: number;
      overrides?: Partial<SimConfig>;
      record?: boolean;
      recordUndo?: boolean;
    } = {},
  ): Promise<void> {
    if (!isValidWorkflow(name)) {
      throw new Error(`Invalid workflow "${String(name)}". Expected one of: ${VALID_WORKFLOWS.join(', ')}`);
    }
    if (opts.seed !== undefined && (typeof opts.seed !== 'number' || !Number.isFinite(opts.seed))) {
      throw new Error('workflow.seed must be a finite number.');
    }
    if (opts.overrides !== undefined) {
      validateWorkflowOverrides(opts.overrides);
    }
    const record = opts.record !== false;
    const pushUndo = opts.recordUndo !== undefined ? opts.recordUndo : record;
    return this.runExclusive(async () => {
      await this.applyWorkflowUnlocked(name, opts.seed, record, pushUndo, opts.overrides);
    });
  }

  /**
   * Returns the active workflow name if the most recent active scene setup op in the recipe log is
   * a `workflow` op, or `null` if the session was initialized from a standalone `preset` op.
   */
  private getActiveWorkflowName(): WorkflowName | null {
    const ops = this.recipeLog.peekOps();
    const limit =
      this.timelineHeadIndex !== null
        ? Math.min(ops.length - 1, this.timelineHeadIndex)
        : ops.length - 1;
    for (let i = limit; i >= 0; i--) {
      if (this.timelineDisabledIndices.has(i)) continue;
      const op = ops[i];
      if (op.type === 'workflow') return op.name;
      if (op.type === 'preset') return null;
    }
    return null;
  }

  /**
   * Derives the active unified Scene ID directly from the active recipe log and current preset so
   * scene state stays automatically accurate across workflows, presets, undo, and timeline scrubs.
   */
  getActiveScene(): SceneId {
    const activeWorkflow = this.getActiveWorkflowName();
    if (activeWorkflow) return activeWorkflow;
    const ops = this.recipeLog.peekOps();
    const limit =
      this.timelineHeadIndex !== null
        ? Math.min(ops.length - 1, this.timelineHeadIndex)
        : ops.length - 1;
    for (let i = limit; i >= 0; i--) {
      if (this.timelineDisabledIndices.has(i)) continue;
      const op = ops[i];
      if (op.type === 'preset') return inferSceneFromPreset(op.name);
    }
    return inferSceneFromPreset(this.config.preset);
  }

  /**
   * Loads any unified scene (curated marbling/turbulent workflow or classic fluid preset).
   * For non-workflow presets (`swirl`, `vortex-pair`), resets all workflow-owned settings in
   * `WORKFLOW_UNDO_KEYS` (leaving `seed` intact and letting the preset set its own boundaries,
   * buoyancy, and palette) atomically in one `'workflow'` undo step so switching away from
   * Suminagashi Pond, Traditional Stone, or Jovian never inherits stale drop/comb/flow settings.
   */
  async loadScene(id: SceneId): Promise<void> {
    if (!isValidScene(id)) {
      throw new Error(`Invalid scene "${String(id)}".`);
    }
    if (isValidWorkflow(id)) {
      await this.applyWorkflow(id);
      return;
    }
    await this.runExclusive(async () => {
      this.pushUndoSnapshotUnlocked('workflow');
      const resetPatch: Partial<SimConfig> = {};
      for (const key of WORKFLOW_UNDO_KEYS) {
        if (
          key === 'preset' ||
          key === 'seed' ||
          key === 'bcX' ||
          key === 'bcY' ||
          key === 'buoyancy' ||
          key === 'pigments' ||
          key === 'paperColor' ||
          key === 'numColors'
        ) {
          continue;
        }
        (resetPatch as Record<string, unknown>)[key] = DEFAULT_SIM_CONFIG[key];
      }
      await this.setConfigUnlocked(resetPatch, false, false, true);
      await this.loadPresetUnlocked(id, true, true, true, true, true);
    });
  }

  private async applyWorkflowUnlocked(
    name: WorkflowName,
    seedOverride: number | undefined,
    record: boolean,
    pushUndo = false,
    overrides?: Partial<SimConfig>,
    skipBackup = false,
    undoScope: UndoRestoreScope = 'workflow',
  ): Promise<void> {
    if (!isValidWorkflow(name)) {
      throw new Error(`Invalid workflow "${String(name)}". Expected one of: ${VALID_WORKFLOWS.join(', ')}`);
    }
    if (
      seedOverride !== undefined &&
      (typeof seedOverride !== 'number' || !Number.isFinite(seedOverride))
    ) {
      throw new Error('workflow.seed must be a finite number.');
    }
    if (overrides !== undefined) {
      validateWorkflowOverrides(overrides);
    }
    const wfSeed = (seedOverride ?? this.config.seed) >>> 0;
    const ops = buildWorkflowRecipe(name, wfSeed, overrides);
    for (const op of ops) {
      validateRecipeOp(op);
    }

    if (skipBackup && !pushUndo) {
      try {
        let explicitBuoyancy = false;
        let explicitPalette: ExplicitPaletteFlags = { ...NO_EXPLICIT_PALETTE };
        let explicitTurbulence: ExplicitTurbulenceFlags = { ...NO_EXPLICIT_TURBULENCE };
        for (let i = 0; i < ops.length; i++) {
          const op = ops[i];
          const nextOp = ops[i + 1];
          const skipPresetReload = op.type === 'config' && nextOp?.type === 'preset';
          const skipStoneDrops =
            op.type === 'preset' && op.name === 'stone' && nextOp?.type === 'clear-ink';
          const preserveBuoyancy = op.type === 'preset' && explicitBuoyancy;
          const preservePalette = op.type === 'preset' ? explicitPalette : NO_EXPLICIT_PALETTE;
          const preserveTurbulence = op.type === 'preset' ? explicitTurbulence : NO_EXPLICIT_TURBULENCE;
          await this.applyOpUnlocked(
            op,
            false,
            preserveBuoyancy,
            preservePalette,
            false,
            preserveTurbulence,
            skipPresetReload,
            false,
            skipStoneDrops,
          );
          explicitBuoyancy = nextExplicitBuoyancy(explicitBuoyancy, op);
          explicitPalette = nextExplicitPalette(explicitPalette, op);
          explicitTurbulence = nextExplicitTurbulence(explicitTurbulence, op);
        }
        await this.gpu.device.queue.onSubmittedWorkDone();
        if (record) {
          this.recipeLog.resetFromWorkflow(this.config, name, wfSeed, overrides);
          this.activeScrubBatchId = 0;
          this.clearTimelinePlaybackState();
          this.emitTimelineChange();
        }
        this.emitNotice('');
        this.emitConfig();
        return;
      } finally {
        this.clearDragObstacleSession();
      }
    }

    const backupConfig = this.getConfig();
    const backupObstacles = cloneObstacles(this.obstacles);
    const backupRecipe = this.recipeLog.export();
    const backupDisabled = [...this.timelineDisabledIndices];
    const backupHead = this.timelineHeadIndex;
    const backupStepCount = this.stepCount;
    const backupSimTime = this.simTime;
    const backupAutoPigmentCursor = this.autoPigmentCursor;
    const backupSumiNextIsClear = this.sumiNextIsClear;
    const backupPaletteSeedCounter = this.paletteSeedCounter;
    const backupStoneSeedCounter = this.stoneSeedCounter;
    const backupCurlNoiseSeedCounter = this.curlNoiseSeedCounter;
    const backupUiPreviewInkVolume = this.uiPreviewInkVolume;
    const backupPendingVelWindowReset = this.pendingVelWindowReset;
    const backupVelocityIdenticallyZero = this.velocityIdenticallyZero;
    const backupVelDecayUpperBound = this.velDecayUpperBound;
    const backupCombChain = this.flowMap.isDeferredInkActive ? this.combSystem.snapshotChain() : null;

    const backupN = this.grid.n;
    const backupM = this.flowMap.inkRes;
    const backupDye = new StorageBuffer(this.gpu, 'workflow:backup:dye', backupM * backupM * 2, 16);
    const backupU = new StorageBuffer(this.gpu, 'workflow:backup:u', (backupN + 1) * backupN, 4);
    const backupV = new StorageBuffer(this.gpu, 'workflow:backup:v', backupN * (backupN + 1), 4);
    {
      const capEnc = this.gpu.device.createCommandEncoder({ label: 'workflow:backup-capture' });
      backupDye.copyFrom(capEnc, backupCombChain ? this.flowMap.dyeInit : this.flowMap.dye.read);
      backupU.copyFrom(capEnc, this.grid.u.read);
      backupV.copyFrom(capEnc, this.grid.v.read);
      this.gpu.device.queue.submit([capEnc.finish()]);
    }

    let backupSynced = false;
    try {
      let explicitBuoyancy = false;
      let explicitPalette: ExplicitPaletteFlags = { ...NO_EXPLICIT_PALETTE };
      let explicitTurbulence: ExplicitTurbulenceFlags = { ...NO_EXPLICIT_TURBULENCE };
      for (let i = 0; i < ops.length; i++) {
        const op = ops[i];
        const nextOp = ops[i + 1];
        const skipPresetReload = op.type === 'config' && nextOp?.type === 'preset';
        const skipStoneDrops =
          op.type === 'preset' && op.name === 'stone' && nextOp?.type === 'clear-ink';
        const preserveBuoyancy = op.type === 'preset' && explicitBuoyancy;
        const preservePalette = op.type === 'preset' ? explicitPalette : NO_EXPLICIT_PALETTE;
        const preserveTurbulence = op.type === 'preset' ? explicitTurbulence : NO_EXPLICIT_TURBULENCE;
        await this.applyOpUnlocked(
          op,
          false,
          preserveBuoyancy,
          preservePalette,
          false,
          preserveTurbulence,
          skipPresetReload,
          false,
          skipStoneDrops,
        );
        explicitBuoyancy = nextExplicitBuoyancy(explicitBuoyancy, op);
        explicitPalette = nextExplicitPalette(explicitPalette, op);
        explicitTurbulence = nextExplicitTurbulence(explicitTurbulence, op);
      }

      if (pushUndo) {
        const extraKeys =
          undoScope === 'workflow'
            ? (Object.keys(sanitizeWorkflowOverrides(overrides)) as (keyof UndoConfigSnapshot)[])
            : [];
        const snapEnc = this.gpu.device.createCommandEncoder({
          label: 'history:push-workflow-snapshot',
        });
        this.undoHistory.pushSnapshot(snapEnc, backupDye, backupU, backupV, {
          scope: undoScope,
          ...(extraKeys.length > 0 ? { extraUndoKeys: extraKeys } : {}),
          config: extractUndoConfigSnapshot(backupConfig),
          obstacles: backupObstacles,
          stepCount: backupStepCount,
          simTime: backupSimTime,
          recipeOps: backupRecipe,
          autoPigmentCursor: backupAutoPigmentCursor,
          sumiNextIsClear: backupSumiNextIsClear,
          paletteSeedCounter: backupPaletteSeedCounter,
          stoneSeedCounter: backupStoneSeedCounter,
          curlNoiseSeedCounter: backupCurlNoiseSeedCounter,
          uiPreviewInkVolume: backupUiPreviewInkVolume,
          timelineDisabledIndices: backupDisabled,
          timelineHeadIndex: backupHead,
          velocityIdenticallyZero: backupVelocityIdenticallyZero,
          velDecayUpperBound: backupVelDecayUpperBound,
          ...(backupCombChain ? { combChain: backupCombChain } : {}),
        });
        this.gpu.device.queue.submit([snapEnc.finish()]);
        this.emitUndoChange();
      }

      await this.gpu.device.queue.onSubmittedWorkDone();
      backupSynced = true;
      if (record) {
        this.recipeLog.resetFromWorkflow(this.config, name, wfSeed, overrides);
        this.activeScrubBatchId = 0;
        this.clearTimelinePlaybackState();
        this.emitTimelineChange();
      }
      this.emitNotice('');
      this.emitConfig();
    } catch (err) {
      this.config = {
        ...backupConfig,
        pigments: clonePigments(backupConfig.pigments),
      };
      if (this.grid.n !== backupN) {
        await this.reallocateGrid(backupConfig.simRes, backupConfig.inkRes, false);
      } else if (this.flowMap.inkRes !== backupM) {
        await this.gpu.device.queue.onSubmittedWorkDone();
        this.flowMap.reallocateInk(backupConfig.inkRes);
        this.renderer.clearCache();
        this.clearKernelBindCaches();
      }
      this.rng.reseed(this.config.seed);
      this.solver.setBoundaryModes(this.config.bcX, this.config.bcY);
      this.writeSimParams(this.config.dt);
      this.renderer.updatePalette(
        this.config.pigments,
        this.config.paperColor,
        this.config.opticalMode,
      );

      this.obstacles = cloneObstacles(backupObstacles);
      this.solidCount = rasterizeObstacles(
        this.obstacles,
        this.solidCpu,
        this.grid.n,
        this.config.bcX,
        this.config.bcY,
      );
      this.grid.solid.write(this.solidCpu);
      this.solver.markSolidDirty();

      const hasCombChain = Boolean(backupCombChain && backupCombChain.length > 0);
      const restoreEnc = this.gpu.device.createCommandEncoder({ label: 'workflow:rollback-restore' });
      (hasCombChain ? this.flowMap.dyeInit : this.flowMap.dye.read).copyFrom(restoreEnc, backupDye);
      this.grid.u.read.copyFrom(restoreEnc, backupU);
      this.grid.v.read.copyFrom(restoreEnc, backupV);
      this.encodePostStateRestore(restoreEnc, false, hasCombChain);
      this.pendingVelWindowReset = backupPendingVelWindowReset;
      this.velocityIdenticallyZero = backupVelocityIdenticallyZero;
      this.velDecayUpperBound = backupVelDecayUpperBound;
      this.gpu.device.queue.submit([restoreEnc.finish()]);
      if (hasCombChain) {
        await this.combSystem.restoreAndDispatchChain(
          backupCombChain!,
          this.grid,
          this.flowMap,
          this.config,
        );
      }

      this.stepCount = backupStepCount;
      this.simTime = backupSimTime;
      this.recipeLog.replace(backupRecipe);
      this.autoPigmentCursor = backupAutoPigmentCursor;
      this.sumiNextIsClear = backupSumiNextIsClear;
      this.paletteSeedCounter = backupPaletteSeedCounter;
      this.stoneSeedCounter = backupStoneSeedCounter;
      this.curlNoiseSeedCounter = backupCurlNoiseSeedCounter;
      this.uiPreviewInkVolume = backupUiPreviewInkVolume;

      await this.gpu.device.queue.onSubmittedWorkDone();
      backupSynced = true;
      this.markStateDirty();
      this.emitNotice('');
      this.emitConfig();
      throw err;
    } finally {
      this.clearDragObstacleSession();
      const destroyBackups = () => {
        backupDye.destroy();
        backupU.destroy();
        backupV.destroy();
      };
      if (backupSynced) {
        destroyBackups();
      } else {
        void this.gpu.device.queue.onSubmittedWorkDone().then(destroyBackups, destroyBackups);
      }
    }
  }

  private async loadPresetUnlocked(
    name: PresetName,
    record: boolean,
    applyBoundaryDefaults: boolean,
    applyBuoyancyDefault = applyBoundaryDefaults,
    applyPaletteDefault: boolean | ExplicitPaletteFlags = applyBoundaryDefaults,
    applyTurbulenceDefault: boolean | ExplicitTurbulenceFlags = applyBoundaryDefaults,
    skipStoneDrops = false,
  ): Promise<void> {
    if (!isValidPreset(name)) {
      throw new Error(`Invalid preset "${String(name)}". Expected one of: ${VALID_PRESETS.join(', ')}`);
    }

    this.config.preset = name;
    this.pendingVelWindowReset = false;
    this.clearDragObstacleSession();
    this.autoPigmentCursor = 0;
    this.sumiNextIsClear = false;
    this.paletteSeedCounter = 1;
    this.stoneSeedCounter = 1;
    this.curlNoiseSeedCounter = 0;

    applyPresetConfigDefaults(
      this.config,
      name,
      applyBoundaryDefaults,
      applyBuoyancyDefault,
      applyPaletteDefault,
      applyTurbulenceDefault,
    );

    this.renderer.updatePalette(this.config.pigments, this.config.paperColor, this.config.opticalMode);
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

    // Populate CPU-authoritative parametric obstacles & solid mask
    this.obstacles = getPresetObstacles(name);
    this.solidCount = rasterizeObstacles(this.obstacles, this.solidCpu, n, this.config.bcX, this.config.bcY);

    {
      const encoder = this.gpu.device.createCommandEncoder({ label: `preset:init:${name}` });
      this.grid.clearAll(encoder);
      this.flowMap.dye.clearBoth(encoder);

      const pass = encoder.beginComputePass({ label: `preset:init:${name}` });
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

    if (this.solidCount > 0) {
      this.grid.solid.write(this.solidCpu);
    }

    {
      const encoder = this.gpu.device.createCommandEncoder({ label: `preset:project:${name}` });
      this.solver.markSolidDirty();
      this.encodeBoundaryAndProject(encoder);
      this.flowMap.resetVelocityWindow(encoder, this.grid);
      this.flowMap.resetInkMaps(encoder, true, true);
      if (name !== 'stone' || skipStoneDrops) {
        this.flowMap.encodeRefreshInkStats(encoder, this.config);
      }
      this.gpu.device.queue.submit([encoder.finish()]);
    }
    const hasInflow = this.config.bcX === 'inflow' || this.config.bcY === 'inflow';
    this.velocityIdenticallyZero = name === 'stone' && !hasInflow;
    this.velDecayUpperBound = this.velocityIdenticallyZero ? 0 : hasInflow ? 20.0 : 10.0;

    if (name === 'stone' && !skipStoneDrops) {
      const stoneDrops = generateStoneDrops(
        this.config.seed,
        this.config.numDrops,
        this.config.numColors,
        this.config.dropRadius,
        this.config.dropThickness,
        this.config.surfacePressure,
        this.config.pigments,
        this.config.dropSurfactant,
        this.config.bcX,
        this.config.bcY,
        0,
      );
      if (stoneDrops.length > 0) {
        await this.dropSystem.submitAnalyticDrops(stoneDrops, this.grid, this.flowMap, this.config);
      } else {
        const encoder = this.gpu.device.createCommandEncoder({ label: 'preset:stone-empty-stats' });
        this.flowMap.encodeRefreshInkStats(encoder, this.config);
        this.gpu.device.queue.submit([encoder.finish()]);
      }
    }

    await this.gpu.device.queue.onSubmittedWorkDone();
    const initStats = await this.flowMap.readMapStats(this.config);
    this.uiPreviewInkVolume = initStats.totalInkVolume;

    this.stepCount = 0;
    this.simTime = 0;
    if (record) {
      this.recipeLog.resetFromPreset(this.config, name);
      this.activeScrubBatchId = 0;
      this.clearTimelinePlaybackState();
      this.emitTimelineChange();
    }
    this.emitNotice('');
    this.emitConfig();
  }

  private async resetActiveSceneUnlocked(): Promise<void> {
    const activeWorkflow = this.getActiveWorkflowName();
    if (activeWorkflow) {
      const overrides = buildWorkflowResetOverrides(activeWorkflow, this.config.seed, this.config);
      await this.applyWorkflowUnlocked(
        activeWorkflow,
        this.config.seed,
        true,
        true,
        overrides,
        false,
        'canvas',
      );
      return;
    }
    this.pushUndoSnapshotUnlocked('canvas');
    await this.loadPresetUnlocked(this.config.preset, true, false, false, false, false);
  }

  async reset(): Promise<void> {
    return this.runExclusive(async () => {
      await this.resetActiveSceneUnlocked();
    });
  }

  private encodeBoundaryAndProject(
    encoder: GPUCommandEncoder,
    iters = this.config.mgpcgIters,
    polishIters = 0,
    useOutflowGauge = false,
  ): void {
    const n = this.grid.n;
    const pOutPrimary = useOutflowGauge
      ? this.flowMap.outflowPressureBuffer
      : this.flowMap.zeroOutflowPressureBuffer;
    const pOutZero = this.flowMap.zeroOutflowPressureBuffer;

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
          pOutPrimary,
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
          pOutPrimary,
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
          pOutPrimary,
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
    // when projecting large multi-step covector potentials m = T^T u_0 = u - grad(varphi).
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
            pOutZero,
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
            pOutZero,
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
            pOutZero,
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
      ],
      n,
      n + 1,
    );
    pass.end();
    this.grid.u.swap();
    this.grid.v.swap();
  }

  private encodeViscosity(encoder: GPUCommandEncoder, dt: number): void {
    const hasBase = this.config.viscosity > 1e-9;
    const hasThick = this.config.thicknessViscosity > 1e-9;
    if (!hasBase && !hasThick) return;
    const n = this.grid.n;
    if (hasThick) {
      this.turbulence.encodeVariableViscosity(encoder, this.grid, this.flowMap, this.config, dt);
    } else {
      // Save un-diffused velocity as RHS in the write slot
      this.grid.u.write.copyFrom(encoder, this.grid.u.read);
      this.grid.v.write.copyFrom(encoder, this.grid.v.read);
      const pass = encoder.beginComputePass({ label: 'sim:viscosity' });
      for (let it = 0; it < this.viscIters; it++) {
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
    if (this.config.bcX === 'periodic' || this.config.bcY === 'periodic') {
      const bcPass = encoder.beginComputePass({ label: 'sim:viscosity-bc-sync' });
      this.bcKernels.bc_u.dispatch2D(
        bcPass,
        [this.simParamsBuf, this.grid.u.read, null, this.grid.solid],
        n + 1,
        n,
      );
      this.bcKernels.bc_v.dispatch2D(
        bcPass,
        [this.simParamsBuf, null, this.grid.v.read, this.grid.solid],
        n,
        n + 1,
      );
      bcPass.end();
    }
  }

  private encodeInkAdvance(encoder: GPUCommandEncoder, dt: number): void {
    if (this.config.inkDiffusion > 1e-9) {
      this.flowMap.encodeInkDirectAdvect(encoder, this.grid, this.config, dt);
      this.turbulence.encodeInkDiffusion(encoder, this.grid, this.flowMap, this.config, dt);
      this.flowMap.encodeInkSlStats(encoder, this.config);
    } else {
      this.flowMap.encodeInkStep(encoder, this.grid, this.config, dt);
    }
  }

  /**
   * Advances the simulation by a single timestep on the GPU.
   */
  encodeStep(encoder: GPUCommandEncoder, dt = this.config.dt): void {
    const hasBuoyancy = Math.abs(this.config.buoyancy) > 1e-9;
    const hasShearJet = this.config.shearJetStrength > 1e-9;
    const hasOutflow = this.config.bcX === 'inflow' || this.config.bcY === 'inflow';
    if (hasBuoyancy || hasShearJet || hasOutflow) {
      this.velocityIdenticallyZero = false;
      this.velDecayUpperBound = Math.max(this.velDecayUpperBound, 20.0);
    } else if (
      !this.velocityIdenticallyZero &&
      this.config.damping > 1e-9 &&
      Number.isFinite(this.velDecayUpperBound)
    ) {
      this.velDecayUpperBound *= Math.exp(-this.config.damping * dt);
      if (this.velDecayUpperBound < 1e-5) {
        // Exponential damping has extinguished residual velocity (< 1e-5): snap MAC fields to
        // exact zero so subsequent analytic combs regain zero-blur deferred still-bath chaining.
        this.grid.u.clearBoth(encoder);
        this.grid.v.clearBoth(encoder);
        this.grid.p.clear(encoder);
        this.grid.div.clear(encoder);
        this.grid.vort.clear(encoder);
        this.flowMap.resetVelocityWindow(encoder, this.grid);
        this.pendingVelWindowReset = false;
        this.velocityIdenticallyZero = true;
        this.velDecayUpperBound = 0;
      }
    }
    if (this.velocityIdenticallyZero && this.config.inkDiffusion <= 1e-9) {
      // Still bath (u === 0, v === 0, zero forcing, zero ink diffusion): exact PDE evolution is
      // identity. Clear pressure (e.g. from prior physics drops) without baking any deferred comb chain.
      this.grid.p.clear(encoder);
      this.stepCount++;
      this.simTime += dt;
      this.markStateDirty();
      return;
    }

    this.writeSimParams(dt);

    if (this.pendingVelWindowReset) {
      this.flowMap.resetVelocityWindow(encoder, this.grid);
      this.pendingVelWindowReset = false;
    }

    const hasViscosity = this.config.viscosity > 1e-9 || this.config.thicknessViscosity > 1e-9;

    if (this.config.advectionMode === 'lfm') {
      // Prepare shared full-step LFM uniform once for this command encoder
      this.flowMap.prepareLfmStepUniform(this.config, dt);

      // 1. Midpoint velocity predictor u^k -> u^{k+1/2} (RK2 SL half-step + half buoyancy/shear + MGPCG)
      this.encodeSemiLagrangianVelAdvect(encoder, this.simParamsHalfBuf);
      if (hasBuoyancy) {
        this.flowMap.encodeBuoyancy(encoder, this.grid, this.config, dt * 0.5, true);
      }
      if (hasShearJet) {
        this.turbulence.encodeZonalShear(encoder, this.grid, this.config, dt * 0.5, true);
      }
      this.encodeBoundaryAndProject(encoder, Math.min(this.config.mgpcgIters, 6), 0);
      this.flowMap.storeMidpointVelocity(encoder, this.grid);

      // 1b. When open outflow boundaries are active, compute 1-step midpoint-RK2 SL velocities along
      // the outflow strip while grid.u/v.write still holds u^k, v^k (before pullback overwrites .write).
      if (hasOutflow) {
        this.flowMap.encodeOutflowSl(encoder, this.grid);
      }

      // 2. Coupled RK4 backward flow-map + pure SL(2) Jacobian covector pullback through velocity ring
      this.flowMap.encodeLfmVelocityPullback(encoder, this.grid);

      // 2b. Extract exact discrete Weber gauge potential p_out = -varphi + C along open outflow edges
      // so Dirichlet pressure projection cancels the covector gauge and preserves physical p_phys = 0.
      if (hasOutflow) {
        this.flowMap.encodeBuildOutflowGauge(encoder, this.grid);
      }

      // 3. Apply non-gradient external/viscous impulses and record Duhamel delta into ring buffer.
      // When viscosity or zonal shear-jet forcing is active, project m = u - grad(varphi) to divergence-free u*
      // first so neither Laplacian wall stencils nor zonal row-mean calculations see the Weber potential grad(varphi).
      if (hasViscosity || hasShearJet) {
        this.encodeBoundaryAndProject(encoder, this.config.mgpcgIters, 0, hasOutflow);
        this.flowMap.encodeSnapshotPreDelta(encoder, this.grid);
        if (hasBuoyancy) {
          this.flowMap.encodeBuoyancy(encoder, this.grid, this.config, dt, false);
        }
        if (hasShearJet) {
          this.turbulence.encodeZonalShear(encoder, this.grid, this.config, dt, false);
        }
        if (hasViscosity) {
          this.encodeViscosity(encoder, dt);
        }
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
        hasOutflow && !(hasViscosity || hasShearJet),
      );

      // 5. GPU-resident adaptive velocity-window reset (when activeLen >= lfmWindow or peak ||J||_F^2 > threshold)
      this.flowMap.maybeResetWindowAfterStep(encoder, this.grid);

      // 6. Decoupled inkRes transport (bidirectional flow maps or direct RK4 Catmull-Rom + controlled diffusion)
      this.encodeInkAdvance(encoder, dt);
    } else {
      // Baseline Semi-Lagrangian path (with same buoyancy, shear jets, variable viscosity & decoupled inkRes)
      this.encodeSemiLagrangianVelAdvect(encoder, this.simParamsBuf);
      if (hasBuoyancy) {
        this.flowMap.encodeBuoyancy(encoder, this.grid, this.config, dt, false);
      }
      if (hasShearJet) {
        this.turbulence.encodeZonalShear(encoder, this.grid, this.config, dt, false);
      }
      if (hasViscosity) {
        this.encodeViscosity(encoder, dt);
      }
      this.encodeBoundaryAndProject(encoder);
      this.encodeInkAdvance(encoder, dt);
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
    const t0 = performance.now();
    const steps = Math.floor(count);
    if (steps > 0) {
      this.resetDragObstacleBurst();
    }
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
      this.truncateTimelineToHeadIfScrubbed();
      this.activeScrubBatchId = 0;
      this.recipeLog.recordStep(steps, dt, this.config.dt, !this.isTrailingOpMuted());
      this.emitTimelineChange();
    }
    return this.getMetricsUnlocked();
  }

  /**
   * Synchronous non-blocking single frame submit for the interactive rAF loop.
   */
  submitInteractiveStep(): void {
    this.resetDragObstacleBurst();
    const dt = this.config.dt;
    const encoder = this.gpu.device.createCommandEncoder({ label: `frame:${this.stepCount}` });
    this.encodeStep(encoder, dt);
    this.gpu.device.queue.submit([encoder.finish()]);
    const wasScrubbed = this.timelineHeadIndex !== null;
    this.truncateTimelineToHeadIfScrubbed();
    this.activeScrubBatchId = 0;
    const coalesced = this.recipeLog.recordStep(1, dt, dt, !this.isTrailingOpMuted());
    this.emitTimelineChange(!wasScrubbed && coalesced ? 'step-tick' : 'full');
  }

  private submitStirDispatch(op: Extract<RecipeOp, { type: 'stir' }>): void {
    this.markVelocityActive(op.strength * 8.0);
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

  /**
   * Reads exact GPU-integrated tray ink volume without relying on any UI/metrics cache,
   * keeping analytic drop sizing bit-identical whether or not getMetrics() was polled.
   */
  private async readLiveTotalInkVolume(): Promise<number> {
    const stats = await this.flowMap.readMapStats(this.config);
    this.uiPreviewInkVolume = stats.totalInkVolume;
    return stats.totalInkVolume;
  }

  /**
   * Dispatches a divergent-Poisson physics drop over the 1-connected fluid domain.
   * Returns false if the drop lands deep inside a solid obstacle with no fluid support.
   */
  private submitPhysicsDrop(drop: PlannedDrop): boolean {
    if (
      this.solidCount > 0 &&
      !hasFluidNearPoint(
        this.solidCpu,
        this.grid.n,
        drop.x,
        drop.y,
        drop.radius,
        this.config.bcX,
        this.config.bcY,
      )
    ) {
      return false;
    }
    const isClosed = this.config.bcX !== 'inflow' && this.config.bcY !== 'inflow';
    this.dropSystem.submitPhysicsDrop(
      { ...drop, isClosed },
      this.grid,
      this.solver,
      this.flowMap,
      this.config,
    );
    if (drop.pigment >= 0 && drop.pigment < MAX_PIGMENTS) {
      this.uiPreviewInkVolume += Math.PI * drop.radius * drop.radius * drop.thickness;
    }
    return true;
  }

  private submitSplatDyeDispatch(
    op: Extract<RecipeOp, { type: 'splat-dye' }>,
    syncInit: boolean,
  ): Extract<RecipeOp, { type: 'splat-dye' }> {
    const m = this.flowMap.inkRes;
    const slot = op.pigment !== undefined ? Math.round(op.pigment) : this.consumeNextDropPigment();
    const thickness = op.thickness ?? 1.0;
    this.writeInteractParams(
      {
        n: m,
        mode: this.grid.n,
        x0: op.x,
        y0: op.y,
        x1: op.x1 ?? op.x,
        y1: op.y1 ?? op.y,
        radius: op.radius,
        strength: thickness,
        color: [slot, 0, 0],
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
      this.flowMap.encodeRefreshInkStats(encoder, this.config);
    } else {
      this.flowMap.markInkNanDirty();
    }
    this.gpu.device.queue.submit([encoder.finish()]);
    const logged: Extract<RecipeOp, { type: 'splat-dye' }> = {
      type: 'splat-dye',
      x: op.x,
      y: op.y,
      radius: op.radius,
      pigment: slot,
      thickness,
    };
    if (op.x1 !== undefined) logged.x1 = op.x1;
    if (op.y1 !== undefined) logged.y1 = op.y1;
    if (op.strokeId !== undefined) logged.strokeId = op.strokeId;
    return logged;
  }

  /**
   * Validates domain topology, rasterizes `nextObstacles` into `solidCpu` / `grid.solid`,
   * and re-projects velocity + resets flow maps.
   */
  private applyObstaclesUnlocked(
    nextObstacles: readonly ParametricObstacle[],
    pushUndo = false,
    preBurstVel?: { mode: 'capture' | 'restore'; u: StorageBuffer; v: StorageBuffer },
  ): void {
    if (nextObstacles.length > MAX_OBSTACLES) {
      throw new Error(`Too many obstacles (${nextObstacles.length}). Maximum allowed is ${MAX_OBSTACLES}.`);
    }
    const normalized = cloneObstacles(nextObstacles);
    const n = this.grid.n;
    const candidate = new Float32Array(n * n);
    const nextSolidCount = rasterizeObstacles(normalized, candidate, n, this.config.bcX, this.config.bcY);
    if (!isDomainConnectedAndUnsealed(candidate, n, this.config.bcX, this.config.bcY)) {
      throw new Error('Obstacle placement would disconnect the fluid domain, seal an edge, or split an open outflow edge.');
    }

    if (pushUndo) {
      this.pushUndoSnapshotUnlocked('canvas');
    }

    this.obstacles = normalized;
    this.solidCpu.set(candidate);
    this.solidCount = nextSolidCount;
    this.grid.solid.write(this.solidCpu);
    this.solver.markSolidDirty();

    const encoder = this.gpu.device.createCommandEncoder({ label: 'op:obstacles-project' });
    if (preBurstVel?.mode === 'capture') {
      preBurstVel.u.copyFrom(encoder, this.grid.u.read);
      preBurstVel.v.copyFrom(encoder, this.grid.v.read);
    } else if (preBurstVel?.mode === 'restore') {
      this.grid.u.read.copyFrom(encoder, preBurstVel.u);
      this.grid.v.read.copyFrom(encoder, preBurstVel.v);
    }
    this.encodeBoundaryAndProject(encoder, Math.max(this.config.mgpcgIters, 12), 2);
    this.flowMap.resetVelocityWindow(encoder, this.grid);
    this.flowMap.resetInkMaps(encoder, true, false);
    this.pendingVelWindowReset = false;
    this.gpu.device.queue.submit([encoder.finish()]);
    this.emitNotice('');
  }

  async applyOp(op: RecipeOp, record = true): Promise<void> {
    return this.runExclusive(() =>
      this.applyOpUnlocked(op, record, false, NO_EXPLICIT_PALETTE, record),
    );
  }

  /**
   * Executes a batch of ops while coalescing consecutive same-mode interactive stamps
   * (`stir`, `splat-dye`) into a single MGPCG solve. Non-final `stir` ops in a coalesced
   * group are recorded with `project: false` so `runRecipe` replays exact solve boundaries.
   */
  async applyOpBatch(ops: RecipeOp[], record = true): Promise<void> {
    return this.runExclusive(async () => {
      await this.applyOpBatchUnlocked(ops, record, false, record ? 'batch' : 'none');
      await this.gpu.device.queue.onSubmittedWorkDone();
    });
  }

  private async applyOpBatchUnlocked(
    ops: RecipeOp[],
    record: boolean,
    skipInvalidInteractiveObstacles = false,
    undoPolicy: 'none' | 'discrete' | 'batch' = 'none',
  ): Promise<void> {
    if (!Array.isArray(ops)) {
      throw new Error('Recipe ops must be an array.');
    }
    for (const op of ops) {
      validateRecipeOp(op);
    }

    if (undoPolicy === 'batch' && ops.length > 0) {
      const hasMutating = ops.some(
        (o) =>
          o.type !== 'step' &&
          (o.type !== 'config' ||
            (o.patch.preset !== undefined &&
              o.patch.preset !== this.config.preset &&
              (o.patch.simRes ?? this.config.simRes) === this.config.simRes &&
              (o.patch.inkRes ?? this.config.inkRes) === this.config.inkRes)),
      );
      if (hasMutating) {
        // Pre-validate obstacle ops before snapshotting so throwing batches never leave spurious no-op entries.
        // Stop pre-validation if an earlier op changes preset, workflow, simRes, or BCs (whose effective domain is established on execution).
        let simObstacles = cloneObstacles(this.obstacles);
        for (const o of ops) {
          if (
            o.type === 'preset' ||
            o.type === 'workflow' ||
            (o.type === 'config' &&
              (o.patch.preset !== undefined ||
                o.patch.simRes !== undefined ||
                o.patch.bcX !== undefined ||
                o.patch.bcY !== undefined))
          ) {
            break;
          }
          if (o.type === 'add-obstacle' || o.type === 'set-obstacles' || o.type === 'clear-obstacles') {
            simObstacles =
              o.type === 'clear-obstacles'
                ? []
                : o.type === 'set-obstacles'
                  ? cloneObstacles(o.obstacles)
                  : [...simObstacles, normalizeObstacle(o.obstacle)];
            if (simObstacles.length > MAX_OBSTACLES) {
              throw new Error(`Too many obstacles (${simObstacles.length}). Maximum allowed is ${MAX_OBSTACLES}.`);
            }
            const cand = new Float32Array(this.grid.n * this.grid.n);
            rasterizeObstacles(simObstacles, cand, this.grid.n, this.config.bcX, this.config.bcY);
            if (!isDomainConnectedAndUnsealed(cand, this.grid.n, this.config.bcX, this.config.bcY)) {
              throw new Error('Obstacle placement would disconnect the fluid domain, seal an edge, or split an open outflow edge.');
            }
          }
        }
        const batchScope: UndoRestoreScope = ops.some((o) => o.type === 'workflow')
          ? 'workflow'
          : ops.some(
                (o) =>
                  o.type === 'preset' ||
                  (o.type === 'config' && o.patch.preset !== undefined && o.patch.preset !== this.config.preset),
              )
            ? 'preset'
            : ops.some((o) => o.type === 'set-palette')
              ? 'palette'
              : 'canvas';
        const batchExtraKeys = new Set<keyof UndoConfigSnapshot>();
        for (const o of ops) {
          if (o.type === 'workflow' && o.overrides) {
            for (const key of Object.keys(sanitizeWorkflowOverrides(o.overrides))) {
              batchExtraKeys.add(key as keyof UndoConfigSnapshot);
            }
          }
        }
        this.pushUndoSnapshotUnlocked(
          batchScope,
          undefined,
          batchExtraKeys.size > 0 ? Array.from(batchExtraKeys) : undefined,
        );
      }
    }

    let i = 0;
    let explicitBuoyancy = false;
    let explicitPalette: ExplicitPaletteFlags = { ...NO_EXPLICIT_PALETTE };
    let explicitTurbulence: ExplicitTurbulenceFlags = { ...NO_EXPLICIT_TURBULENCE };
    while (i < ops.length) {
      const op = ops[i];
      if (op.type === 'stir') {
        this.resetDragObstacleBurst();
        explicitBuoyancy = false;
        explicitPalette = { ...NO_EXPLICIT_PALETTE };
        explicitTurbulence = { ...NO_EXPLICIT_TURBULENCE };
        const runStart = i;
        while (i < ops.length && ops[i].type === 'stir') {
          i++;
        }
        if (record) {
          this.truncateTimelineToHeadIfScrubbed();
          this.activeScrubBatchId = 0;
        }
        for (let k = runStart; k < i; k++) {
          const cur = ops[k] as Extract<RecipeOp, { type: 'stir' }>;
          const isLast = k === i - 1;
          this.submitStirDispatch(cur);
          if (record) {
            const logged: Extract<RecipeOp, { type: 'stir' }> = { ...cur };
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

      if (op.type === 'velocity-brush') {
        this.resetDragObstacleBurst();
        explicitBuoyancy = false;
        explicitPalette = { ...NO_EXPLICIT_PALETTE };
        explicitTurbulence = { ...NO_EXPLICIT_TURBULENCE };
        const runStart = i;
        while (i < ops.length && ops[i].type === 'velocity-brush') {
          i++;
        }
        if (record) {
          this.truncateTimelineToHeadIfScrubbed();
          this.activeScrubBatchId = 0;
        }
        for (let k = runStart; k < i; k++) {
          const cur = ops[k] as Extract<RecipeOp, { type: 'velocity-brush' }>;
          const isLast = k === i - 1;
          this.markVelocityActive(cur.strength * 4.0);
          this.velocityField.submitVelocityBrush(
            this.grid,
            boundaryModeToInt(this.config.bcX),
            boundaryModeToInt(this.config.bcY),
            cur,
          );
          if (record) {
            const logged: Extract<RecipeOp, { type: 'velocity-brush' }> = { ...cur };
            if (!isLast) {
              logged.project = false;
            } else {
              delete logged.project;
            }
            this.recipeLog.push(logged);
          }
        }
        const encoder = this.gpu.device.createCommandEncoder({ label: 'op:velocity-brush-project' });
        const polish = this.config.mgpcgIters > 0 ? Math.min(2, this.config.mgpcgIters) : 0;
        this.encodeBoundaryAndProject(encoder, this.config.mgpcgIters, polish);
        this.flowMap.resetVelocityWindow(encoder, this.grid);
        this.pendingVelWindowReset = false;
        this.gpu.device.queue.submit([encoder.finish()]);
        continue;
      }

      if (op.type === 'splat-dye') {
        this.resetDragObstacleBurst();
        explicitBuoyancy = false;
        explicitPalette = { ...NO_EXPLICIT_PALETTE };
        explicitTurbulence = { ...NO_EXPLICIT_TURBULENCE };
        const runStart = i;
        while (i < ops.length && ops[i].type === 'splat-dye') {
          i++;
        }
        if (record) {
          this.truncateTimelineToHeadIfScrubbed();
          this.activeScrubBatchId = 0;
        }
        for (let k = runStart; k < i; k++) {
          const cur = ops[k] as Extract<RecipeOp, { type: 'splat-dye' }>;
          const logged = this.submitSplatDyeDispatch(cur, k === i - 1);
          if (record) this.recipeLog.push(logged);
        }
        continue;
      }

      const preserveBuoyancy = op.type === 'preset' && explicitBuoyancy;
      const preservePalette = op.type === 'preset' ? explicitPalette : NO_EXPLICIT_PALETTE;
      const preserveTurbulence = op.type === 'preset' ? explicitTurbulence : NO_EXPLICIT_TURBULENCE;
      const opPushUndo =
        undoPolicy === 'discrete' && !(op.type === 'drop' && op.strokeId !== undefined);
      if (
        skipInvalidInteractiveObstacles &&
        (op.type === 'add-obstacle' || op.type === 'set-obstacles')
      ) {
        try {
          await this.applyOpUnlocked(
            op,
            record,
            preserveBuoyancy,
            preservePalette,
            opPushUndo,
            preserveTurbulence,
          );
        } catch (err) {
          this.emitNotice(err instanceof Error ? err.message : String(err));
        }
      } else {
        await this.applyOpUnlocked(
          op,
          record,
          preserveBuoyancy,
          preservePalette,
          opPushUndo,
          preserveTurbulence,
        );
      }
      explicitBuoyancy = nextExplicitBuoyancy(explicitBuoyancy, op);
      explicitPalette = nextExplicitPalette(explicitPalette, op);
      explicitTurbulence = nextExplicitTurbulence(explicitTurbulence, op);
      i++;
    }
    if (ops.length > 0) {
      if (record) this.emitTimelineChange();
      this.markStateDirty();
    }
  }

  private async applyOpUnlocked(
    op: RecipeOp,
    record: boolean,
    preserveBuoyancyOnPreset = false,
    preservePaletteOnPreset: ExplicitPaletteFlags = NO_EXPLICIT_PALETTE,
    pushUndo = false,
    preserveTurbulenceOnPreset: ExplicitTurbulenceFlags = NO_EXPLICIT_TURBULENCE,
    skipPresetReload = false,
    skipWorkflowBackup = false,
    skipStoneDrops = false,
  ): Promise<void> {
    validateRecipeOp(op);
    this.resetDragObstacleBurst();

    // Push undo checkpoint before mutating ops (obstacle & workflow ops validate/handle undo below)
    if (
      pushUndo &&
      op.type !== 'step' &&
      op.type !== 'config' &&
      op.type !== 'workflow' &&
      op.type !== 'add-obstacle' &&
      op.type !== 'set-obstacles' &&
      op.type !== 'clear-obstacles'
    ) {
      const scope: UndoRestoreScope =
        op.type === 'preset' ? 'preset' : op.type === 'set-palette' ? 'palette' : 'canvas';
      this.pushUndoSnapshotUnlocked(scope);
    }

    let loggedOverride: RecipeOp | null = null;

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

      case 'velocity-brush': {
        this.markVelocityActive(op.strength * 4.0);
        this.velocityField.submitVelocityBrush(
          this.grid,
          boundaryModeToInt(this.config.bcX),
          boundaryModeToInt(this.config.bcY),
          op,
        );
        if (op.project !== false) {
          const encoder = this.gpu.device.createCommandEncoder({ label: 'op:velocity-brush-project' });
          const polish = this.config.mgpcgIters > 0 ? Math.min(2, this.config.mgpcgIters) : 0;
          this.encodeBoundaryAndProject(encoder, this.config.mgpcgIters, polish);
          this.flowMap.resetVelocityWindow(encoder, this.grid);
          this.pendingVelWindowReset = false;
          this.gpu.device.queue.submit([encoder.finish()]);
        } else {
          this.pendingVelWindowReset = true;
        }
        break;
      }

      case 'apply-velocity-field': {
        const fieldStrength = op.field.strength ?? 1.0;
        let maxComp = 0;
        for (let k = 0; k < op.field.vectors.length; k++) {
          const a = Math.abs(op.field.vectors[k]);
          if (a > maxComp) maxComp = a;
        }
        this.markVelocityActive(Math.max(1.0, maxComp * Math.SQRT2 * fieldStrength * 4.0));
        this.velocityField.submitInjectVelocityField(
          this.grid,
          boundaryModeToInt(this.config.bcX),
          boundaryModeToInt(this.config.bcY),
          op.field,
          (encoder) => {
            const iters = Math.max(this.config.mgpcgIters, 10);
            const polish = iters > 0 ? Math.min(2, iters) : 0;
            this.encodeBoundaryAndProject(encoder, iters, polish);
            this.flowMap.resetVelocityWindow(encoder, this.grid);
            this.pendingVelWindowReset = false;
          },
        );
        loggedOverride = {
          type: 'apply-velocity-field',
          field: structuredClone(op.field),
        };
        break;
      }

      case 'splat-dye': {
        loggedOverride = this.submitSplatDyeDispatch(op, true);
        break;
      }

      case 'drop': {
        const pigment = Math.round(op.pigment);
        const mode = op.mode ?? this.config.dropMode;
        const radius = op.radius ?? this.config.dropRadius;
        const thickness = pigment < 0 ? 0 : (op.thickness ?? this.config.dropThickness);
        const defaultSurf =
          pigment >= 0
            ? (this.config.pigments[pigment]?.surfactant ?? 1.0) * this.config.dropSurfactant
            : this.config.dropSurfactant * 1.15;
        const surfactant = op.surfactant ?? defaultSurf;
        // Route through the boundary-respecting divergent-Poisson solver whenever obstacles exist so ink flows around them cleanly
        const effectiveMode = this.solidCount > 0 ? 'physics' : mode;

        if (effectiveMode === 'physics') {
          this.submitPhysicsDrop({ x: op.x, y: op.y, radius, thickness, pigment, surfactant });
        } else {
          const meanH = await this.readLiveTotalInkVolume();
          const eff = computeEffectiveDropParams(
            radius,
            thickness,
            meanH,
            this.config.surfacePressure,
            surfactant,
          );
          const planned: PlannedDrop = {
            x: op.x,
            y: op.y,
            radius: eff.radius,
            thickness: pigment < 0 ? 0 : eff.thickness,
            pigment,
            surfactant,
          };
          await this.dropSystem.submitAnalyticDrops([planned], this.grid, this.flowMap, this.config);
          if (pigment >= 0) {
            this.uiPreviewInkVolume = meanH + eff.volume;
          }
        }
        loggedOverride = {
          type: 'drop',
          x: op.x,
          y: op.y,
          radius,
          pigment,
          thickness,
          surfactant,
          mode,
          ...(op.strokeId !== undefined ? { strokeId: op.strokeId } : {}),
        };
        break;
      }

      case 'suminagashi': {
        const pigment = op.pigment !== undefined ? Math.round(op.pigment) : this.consumeNextDropPigment();
        const mode = op.mode ?? this.config.dropMode;
        const rings = op.rings ?? this.config.suminagashiRings;
        const radius = op.radius ?? this.config.dropRadius;
        const thickness = op.thickness ?? this.config.dropThickness;
        const defaultPigSurf = (this.config.pigments[pigment]?.surfactant ?? 1.0) * this.config.dropSurfactant;
        const pigSurf = op.surfactant ?? defaultPigSurf;
        const clearSurf = op.clearSurfactant ?? (op.surfactant ?? this.config.dropSurfactant) * 1.25;
        const effectiveMode = this.solidCount > 0 ? 'physics' : mode;

        const nominalDrops = generateSuminagashiDrops(
          op.x,
          op.y,
          radius,
          rings,
          pigment,
          thickness,
          pigSurf,
          clearSurf,
        );

        if (effectiveMode === 'physics') {
          for (let dIdx = 0; dIdx < nominalDrops.length; dIdx++) {
            this.submitPhysicsDrop(nominalDrops[dIdx]);
            if ((dIdx + 1) % 4 === 0 && dIdx + 1 < nominalDrops.length) {
              await this.gpu.device.queue.onSubmittedWorkDone();
            }
          }
        } else {
          let runningH = await this.readLiveTotalInkVolume();
          const attenuated: PlannedDrop[] = [];
          for (const d of nominalDrops) {
            const eff = computeEffectiveDropParams(
              d.radius,
              d.thickness,
              runningH,
              this.config.surfacePressure,
              d.surfactant,
            );
            attenuated.push({
              x: d.x,
              y: d.y,
              radius: eff.radius,
              thickness: d.pigment < 0 ? 0 : eff.thickness,
              pigment: d.pigment,
              surfactant: d.surfactant,
            });
            if (d.pigment >= 0) {
              runningH += eff.volume;
            }
          }
          await this.dropSystem.submitAnalyticDrops(attenuated, this.grid, this.flowMap, this.config);
          this.uiPreviewInkVolume = runningH;
        }
        loggedOverride = {
          type: 'suminagashi',
          x: op.x,
          y: op.y,
          radius,
          rings,
          pigment,
          thickness,
          surfactant: pigSurf,
          clearSurfactant: clearSurf,
          mode,
        };
        break;
      }

      case 'generate-stone': {
        const clearFirst = op.clearFirst !== false;
        const seed = (op.seed ?? this.config.seed) >>> 0;
        const numDrops = op.numDrops ?? this.config.numDrops;
        const dropRadius = op.dropRadius ?? this.config.dropRadius;
        const dropThickness = op.dropThickness ?? this.config.dropThickness;
        const hasObs = this.solidCount > 0;

        let initialMeanH = 0;
        if (clearFirst) {
          const encoder = this.gpu.device.createCommandEncoder({ label: 'op:stone-clear' });
          this.flowMap.dye.clearBoth(encoder);
          this.flowMap.resetInkMaps(encoder, true, false);
          this.flowMap.encodeRefreshInkStats(encoder, this.config);
          this.gpu.device.queue.submit([encoder.finish()]);
          this.uiPreviewInkVolume = 0;
          this.sumiNextIsClear = false;
        } else if (!hasObs) {
          initialMeanH = await this.readLiveTotalInkVolume();
        }

        if (hasObs) {
          // Pass surfacePressure=0 so nominal radii/thicknesses are attenuated once by GPU physics drops
          const nominalStoneDrops = generateStoneDrops(
            seed,
            numDrops,
            this.config.numColors,
            dropRadius,
            dropThickness,
            0,
            this.config.pigments,
            this.config.dropSurfactant,
            this.config.bcX,
            this.config.bcY,
            0,
          );
          for (let dIdx = 0; dIdx < nominalStoneDrops.length; dIdx++) {
            this.submitPhysicsDrop(nominalStoneDrops[dIdx]);
            if ((dIdx + 1) % 4 === 0 && dIdx + 1 < nominalStoneDrops.length) {
              await this.gpu.device.queue.onSubmittedWorkDone();
            }
          }
        } else {
          const stoneDrops = generateStoneDrops(
            seed,
            numDrops,
            this.config.numColors,
            dropRadius,
            dropThickness,
            this.config.surfacePressure,
            this.config.pigments,
            this.config.dropSurfactant,
            this.config.bcX,
            this.config.bcY,
            initialMeanH,
          );
          if (stoneDrops.length > 0) {
            await this.dropSystem.submitAnalyticDrops(stoneDrops, this.grid, this.flowMap, this.config);
            let nextVol = initialMeanH;
            for (const d of stoneDrops) {
              if (d.pigment >= 0) {
                nextVol += Math.PI * d.radius * d.radius * d.thickness;
              }
            }
            this.uiPreviewInkVolume = nextVol;
          } else if (!clearFirst) {
            const encoder = this.gpu.device.createCommandEncoder({ label: 'op:stone-empty-stats' });
            this.flowMap.encodeRefreshInkStats(encoder, this.config);
            this.gpu.device.queue.submit([encoder.finish()]);
          }
        }
        loggedOverride = {
          type: 'generate-stone',
          numDrops,
          dropRadius,
          dropThickness,
          seed,
          clearFirst,
        };
        break;
      }

      case 'comb-pass': {
        const mode = op.mode ?? op.pass.mode ?? this.config.combMode;
        await this.executeCombPassUnlocked(op.pass, mode);
        loggedOverride = {
          type: 'comb-pass',
          pass: structuredClone(op.pass),
          mode,
        };
        break;
      }

      case 'comb-pattern': {
        const mode = op.mode ?? this.config.combMode;
        const tineWidthScale = op.tineWidthScale ?? this.config.combTineWidthScale;
        const passes = generateCombPattern(op.name, tineWidthScale, mode);
        if (passes.every((pass) => (pass.mode ?? mode) === 'analytic')) {
          await this.combSystem.submitAnalyticCombPasses(passes, this.grid, this.flowMap, this.config);
        } else {
          for (const pass of passes) {
            await this.executeCombPassUnlocked(pass, pass.mode ?? mode);
          }
        }
        loggedOverride = {
          type: 'comb-pattern',
          name: op.name,
          mode,
          tineWidthScale,
        };
        break;
      }

      case 'curl-noise': {
        const strength = op.strength ?? this.config.curlNoiseStrength;
        const scale = op.scale ?? this.config.curlNoiseScale;
        const seed =
          op.seed !== undefined
            ? Math.trunc(op.seed) | 0
            : (this.config.seed + ++this.curlNoiseSeedCounter * 7919) | 0;
        const steps = op.steps ?? 0;

        if (strength > 0) {
          this.markVelocityActive(strength * 4.0);
        }
        this.combSystem.submitCurlNoise(
          this.grid,
          this.config,
          strength,
          scale,
          seed,
          (encoder) => {
            this.encodeBoundaryAndProject(encoder);
            this.flowMap.resetVelocityWindow(encoder, this.grid);
            this.pendingVelWindowReset = false;
          },
        );
        if (steps > 0) {
          await this.stepUnlocked(steps, this.config.dt, false);
        }
        loggedOverride = {
          type: 'curl-noise',
          strength,
          scale,
          seed,
          steps,
        };
        break;
      }

      case 'set-palette': {
        const prevDensities = this.config.pigments.map((p) => p.density);
        const prevViscWeights = this.config.pigments.map((p) => p.viscosity);
        this.config.pigments = clonePigments(op.pigments);
        if (op.paperColor !== undefined) {
          this.config.paperColor = op.paperColor;
        }
        if (op.numColors !== undefined) {
          this.config.numColors = Math.max(1, Math.min(MAX_PIGMENTS, Math.round(op.numColors)));
        }
        this.renderer.updatePalette(this.config.pigments, this.config.paperColor, this.config.opticalMode);
        const densityChanged =
          Math.abs(this.config.buoyancy) > 1e-9 &&
          this.config.pigments.some((p, idx) => p.density !== prevDensities[idx]);
        const viscChanged =
          this.config.thicknessViscosity > 1e-9 &&
          this.config.pigments.some((p, idx) => p.viscosity !== prevViscWeights[idx]);
        if (densityChanged || viscChanged) {
          const encoder = this.gpu.device.createCommandEncoder({ label: 'op:palette-physics-reset' });
          this.flowMap.resetVelocityWindow(encoder, this.grid);
          this.pendingVelWindowReset = false;
          this.gpu.device.queue.submit([encoder.finish()]);
        }
        if (record) {
          this.truncateTimelineToHeadIfScrubbed();
          this.activeScrubBatchId = 0;
          this.recipeLog.push(op);
          this.emitTimelineChange();
        }
        this.emitConfig();
        return;
      }

      case 'clear-ink': {
        const encoder = this.gpu.device.createCommandEncoder({ label: 'op:clear-ink' });
        this.flowMap.dye.clearBoth(encoder);
        this.flowMap.resetInkMaps(encoder, true, false);
        this.flowMap.encodeRefreshInkStats(encoder, this.config);
        this.gpu.device.queue.submit([encoder.finish()]);
        this.uiPreviewInkVolume = 0;
        this.autoPigmentCursor = 0;
        this.sumiNextIsClear = false;
        break;
      }

      case 'add-obstacle': {
        const norm = normalizeObstacle(op.obstacle);
        this.applyObstaclesUnlocked([...this.obstacles, norm], pushUndo);
        this.clearDragObstacleSession();
        loggedOverride = { type: 'add-obstacle', obstacle: norm };
        break;
      }

      case 'set-obstacles': {
        const normList = cloneObstacles(op.obstacles);
        this.applyObstaclesUnlocked(normList, pushUndo);
        this.clearDragObstacleSession();
        loggedOverride = { type: 'set-obstacles', obstacles: normList };
        break;
      }

      case 'clear-obstacles': {
        this.applyObstaclesUnlocked([], pushUndo && this.obstacles.length > 0);
        this.clearDragObstacleSession();
        break;
      }

      case 'step': {
        const dt = op.dt ?? this.config.dt;
        await this.stepUnlocked(Math.floor(op.count), dt, false);
        break;
      }

      case 'config': {
        await this.setConfigUnlocked(op.patch, record, pushUndo, skipPresetReload);
        return;
      }

      case 'preset': {
        const keepBuoyancy = op.keepBuoyancy ?? preserveBuoyancyOnPreset;
        const applyPaletteDefaults: boolean | ExplicitPaletteFlags =
          op.keepPalette !== undefined
            ? !op.keepPalette
            : {
                pigments: !preservePaletteOnPreset.pigments,
                paperColor: !preservePaletteOnPreset.paperColor,
                numColors: !preservePaletteOnPreset.numColors,
              };
        const applyTurbulenceDefaults: boolean | ExplicitTurbulenceFlags =
          op.keepTurbulence !== undefined
            ? !op.keepTurbulence
            : {
                shearJetStrength: !preserveTurbulenceOnPreset.shearJetStrength,
                thicknessViscosity: !preserveTurbulenceOnPreset.thicknessViscosity,
                inkDiffusion: !preserveTurbulenceOnPreset.inkDiffusion,
              };
        await this.loadPresetUnlocked(
          op.name,
          record,
          !op.keepBoundaries,
          !keepBuoyancy,
          applyPaletteDefaults,
          applyTurbulenceDefaults,
          skipStoneDrops,
        );
        return;
      }

      case 'workflow': {
        await this.applyWorkflowUnlocked(
          op.name,
          op.seed,
          record,
          pushUndo,
          op.overrides,
          skipWorkflowBackup,
        );
        return;
      }
    }

    if (record) {
      this.truncateTimelineToHeadIfScrubbed();
      this.activeScrubBatchId = 0;
      this.recipeLog.recordAppliedOp(op, loggedOverride, this.config.dt, !this.isTrailingOpMuted());
      this.emitTimelineChange();
    }
    this.markStateDirty();
  }

  async runRecipe(
    ops: RecipeOp[],
    opts?: {
      signal?: AbortSignal;
      onProgress?: (done: number, total: number, detail?: string) => void;
    },
  ): Promise<SimMetrics> {
    return this.runExclusive(async () => {
      if (opts?.signal?.aborted) {
        throw new Error('Recipe import cancelled.');
      }
      if (!Array.isArray(ops)) {
        throw new Error('Recipe ops must be an array.');
      }
      for (const op of ops) {
        validateRecipeOp(op);
      }
      if (ops.length === 0) {
        this.undoHistory.clear(false);
        this.emitUndoChange();
        return this.getMetricsUnlocked();
      }

      // Capture a standalone GPU + CPU rollback snapshot before mutating any state so a mid-recipe
      // failure or cancellation leaves current artwork, map stats & undo intact.
      const backupConfig = this.getConfig();
      const backupObstacles = cloneObstacles(this.obstacles);
      const backupRecipe = this.recipeLog.export();
      const backupDisabled = new Set(this.timelineDisabledIndices);
      const backupHead = this.timelineHeadIndex;
      const backupActiveScrubBatchId = this.activeScrubBatchId;
      const backupStepCount = this.stepCount;
      const backupSimTime = this.simTime;
      const backupAutoPigmentCursor = this.autoPigmentCursor;
      const backupSumiNextIsClear = this.sumiNextIsClear;
      const backupPaletteSeedCounter = this.paletteSeedCounter;
      const backupStoneSeedCounter = this.stoneSeedCounter;
      const backupCurlNoiseSeedCounter = this.curlNoiseSeedCounter;
      const backupUiPreviewInkVolume = this.uiPreviewInkVolume;
      const backupPendingVelWindowReset = this.pendingVelWindowReset;
      const backupVelocityIdenticallyZero = this.velocityIdenticallyZero;
      const backupVelDecayUpperBound = this.velDecayUpperBound;
      const backupCombChain = this.flowMap.isDeferredInkActive ? this.combSystem.snapshotChain() : null;

      const backupN = this.grid.n;
      const backupM = this.flowMap.inkRes;
      const allocatedBackups: StorageBuffer[] = [];
      let backupDye: StorageBuffer;
      let backupU: StorageBuffer;
      let backupV: StorageBuffer;
      let backupP: StorageBuffer;
      let backupMapStats: StorageBuffer;
      try {
        backupDye = new StorageBuffer(this.gpu, 'recipe:backup:dye', backupM * backupM * 2, 16);
        allocatedBackups.push(backupDye);
        backupU = new StorageBuffer(this.gpu, 'recipe:backup:u', (backupN + 1) * backupN, 4);
        allocatedBackups.push(backupU);
        backupV = new StorageBuffer(this.gpu, 'recipe:backup:v', backupN * (backupN + 1), 4);
        allocatedBackups.push(backupV);
        backupP = new StorageBuffer(this.gpu, 'recipe:backup:p', backupN * backupN, 4);
        allocatedBackups.push(backupP);
        backupMapStats = new StorageBuffer(this.gpu, 'recipe:backup:mapStats', 8, 4);
        allocatedBackups.push(backupMapStats);
      } catch (err) {
        for (const buf of allocatedBackups) buf.destroy();
        throw err;
      }

      {
        const capEnc = this.gpu.device.createCommandEncoder({ label: 'recipe:backup-capture' });
        backupDye.copyFrom(capEnc, backupCombChain ? this.flowMap.dyeInit : this.flowMap.dye.read);
        backupU.copyFrom(capEnc, this.grid.u.read);
        backupV.copyFrom(capEnc, this.grid.v.read);
        backupP.copyFrom(capEnc, this.grid.p);
        this.flowMap.copyMapStatsTo(capEnc, backupMapStats);
        this.gpu.device.queue.submit([capEnc.finish()]);
      }

      let backupSynced = false;
      this.suspendUndoReset = true;
      this.suppressConfigEmit = true;
      try {
        const totalUnits = countRecipeProgressUnits(ops, RECIPE_REPLAY_STEP_CHUNK);
        const shouldYield = Boolean(opts?.signal || opts?.onProgress);
        let doneUnits = 0;
        let explicitBuoyancy = false;
        let explicitPalette: ExplicitPaletteFlags = { ...NO_EXPLICIT_PALETTE };
        let explicitTurbulence: ExplicitTurbulenceFlags = { ...NO_EXPLICIT_TURBULENCE };

        opts?.onProgress?.(0, totalUnits, describeRecipeOpProgress(ops[0]));
        if (shouldYield) {
          await this.yieldToEventLoop();
        }

        for (let i = 0; i < ops.length; i++) {
          if (opts?.signal?.aborted) {
            throw new Error('Recipe import cancelled.');
          }
          const op = ops[i];
          const nextOp = ops[i + 1];

          if (op.type === 'step') {
            const totalSteps = Math.floor(op.count);
            let remaining = totalSteps;
            if (remaining <= 0) {
              doneUnits++;
              opts?.onProgress?.(doneUnits, totalUnits, 'Replaying steps');
            } else {
              let stepsDone = 0;
              if (shouldYield && i > 0) {
                opts?.onProgress?.(doneUnits, totalUnits, `Replaying steps (0/${totalSteps})`);
                await this.yieldToEventLoop();
              }
              while (remaining > 0) {
                if (opts?.signal?.aborted) {
                  throw new Error('Recipe import cancelled.');
                }
                const chunk = Math.min(remaining, RECIPE_REPLAY_STEP_CHUNK);
                await this.applyOpUnlocked(
                  { type: 'step', count: chunk, ...(op.dt !== undefined ? { dt: op.dt } : {}) },
                  true,
                  false,
                  NO_EXPLICIT_PALETTE,
                  false,
                  NO_EXPLICIT_TURBULENCE,
                  false,
                  true,
                );
                stepsDone += chunk;
                remaining -= chunk;
                doneUnits++;
                opts?.onProgress?.(
                  doneUnits,
                  totalUnits,
                  `Replaying steps (${stepsDone}/${totalSteps})`,
                );
                if (shouldYield) {
                  await this.yieldToEventLoop();
                }
              }
            }
          } else {
            const detail = describeRecipeOpProgress(op);
            if (shouldYield && i > 0) {
              opts?.onProgress?.(doneUnits, totalUnits, detail);
              await this.yieldToEventLoop();
              if (opts?.signal?.aborted) {
                throw new Error('Recipe import cancelled.');
              }
            }
            const skipPresetReload =
              op.type === 'config' && (nextOp?.type === 'preset' || nextOp?.type === 'workflow');
            const skipStoneDrops =
              op.type === 'preset' && op.name === 'stone' && nextOp?.type === 'clear-ink';
            const preserveBuoyancy = op.type === 'preset' && explicitBuoyancy;
            const preservePalette = op.type === 'preset' ? explicitPalette : NO_EXPLICIT_PALETTE;
            const preserveTurbulence =
              op.type === 'preset' ? explicitTurbulence : NO_EXPLICIT_TURBULENCE;
            await this.applyOpUnlocked(
              op,
              true,
              preserveBuoyancy,
              preservePalette,
              false,
              preserveTurbulence,
              skipPresetReload,
              true,
              skipStoneDrops,
            );
            doneUnits++;
            opts?.onProgress?.(doneUnits, totalUnits, detail);
            if (shouldYield) {
              await this.yieldToEventLoop();
            }
          }
          explicitBuoyancy = nextExplicitBuoyancy(explicitBuoyancy, op);
          explicitPalette = nextExplicitPalette(explicitPalette, op);
          explicitTurbulence = nextExplicitTurbulence(explicitTurbulence, op);
        }

        if (opts?.signal?.aborted) {
          throw new Error('Recipe import cancelled.');
        }
        await this.gpu.device.queue.onSubmittedWorkDone();
        backupSynced = true;
      } catch (err) {
        this.config = {
          ...backupConfig,
          pigments: clonePigments(backupConfig.pigments),
        };
        if (this.grid.n !== backupN) {
          await this.reallocateGrid(backupConfig.simRes, backupConfig.inkRes, false);
        } else if (this.flowMap.inkRes !== backupM) {
          await this.gpu.device.queue.onSubmittedWorkDone();
          this.flowMap.reallocateInk(backupConfig.inkRes);
          this.renderer.clearCache();
          this.clearKernelBindCaches();
        }
        this.rng.reseed(this.config.seed);
        this.solver.setBoundaryModes(this.config.bcX, this.config.bcY);
        this.writeSimParams(this.config.dt);
        this.renderer.updatePalette(
          this.config.pigments,
          this.config.paperColor,
          this.config.opticalMode,
        );

        this.obstacles = cloneObstacles(backupObstacles);
        this.solidCount = rasterizeObstacles(
          this.obstacles,
          this.solidCpu,
          this.grid.n,
          this.config.bcX,
          this.config.bcY,
        );
        this.grid.solid.write(this.solidCpu);
        this.solver.markSolidDirty();

        const hasCombChain = Boolean(backupCombChain && backupCombChain.length > 0);
        const restoreEnc = this.gpu.device.createCommandEncoder({ label: 'recipe:rollback-restore' });
        (hasCombChain ? this.flowMap.dyeInit : this.flowMap.dye.read).copyFrom(restoreEnc, backupDye);
        this.grid.u.read.copyFrom(restoreEnc, backupU);
        this.grid.v.read.copyFrom(restoreEnc, backupV);
        this.encodePostStateRestore(restoreEnc, false, hasCombChain);
        this.grid.p.copyFrom(restoreEnc, backupP);
        this.flowMap.restoreMapStatsReinitCount(restoreEnc, backupMapStats);
        this.pendingVelWindowReset = backupPendingVelWindowReset;
        this.velocityIdenticallyZero = backupVelocityIdenticallyZero;
        this.velDecayUpperBound = backupVelDecayUpperBound;
        this.gpu.device.queue.submit([restoreEnc.finish()]);
        if (hasCombChain) {
          await this.combSystem.restoreAndDispatchChain(
            backupCombChain!,
            this.grid,
            this.flowMap,
            this.config,
          );
        }

        this.stepCount = backupStepCount;
        this.simTime = backupSimTime;
        this.recipeLog.replace(backupRecipe);
        this.timelineDisabledIndices = backupDisabled;
        this.timelineHeadIndex = backupHead;
        this.activeScrubBatchId = backupActiveScrubBatchId;
        this.autoPigmentCursor = backupAutoPigmentCursor;
        this.sumiNextIsClear = backupSumiNextIsClear;
        this.paletteSeedCounter = backupPaletteSeedCounter;
        this.stoneSeedCounter = backupStoneSeedCounter;
        this.curlNoiseSeedCounter = backupCurlNoiseSeedCounter;
        this.uiPreviewInkVolume = backupUiPreviewInkVolume;

        await this.gpu.device.queue.onSubmittedWorkDone();
        backupSynced = true;
        this.suppressConfigEmit = false;
        this.markStateDirty();
        this.emitNotice('');
        this.emitConfig();
        this.emitUndoChange();
        this.emitTimelineChange();
        throw err;
      } finally {
        this.suppressConfigEmit = false;
        this.suspendUndoReset = false;
        this.clearDragObstacleSession();
        const destroyBackups = () => {
          for (const buf of allocatedBackups) buf.destroy();
        };
        if (backupSynced) {
          destroyBackups();
        } else {
          void this.gpu.device.queue.onSubmittedWorkDone().then(destroyBackups, destroyBackups);
        }
      }

      // Recipe succeeded: reset or clear undo stack cleanly for the newly loaded recipe
      this.activeScrubBatchId = 0;
      const loadedOps = this.recipeLog.peekOps();
      this.bumpStrokeIdAbove(loadedOps);
      this.sumiNextIsClear = inferSumiNextIsClearFromOps(loadedOps);
      if (this.grid.n !== backupN || this.flowMap.inkRes !== backupM) {
        this.undoHistory.resetDimensions(this.grid.n, this.flowMap.inkRes);
      } else {
        this.undoHistory.clear(false);
      }
      this.emitConfig();
      this.emitUndoChange();
      this.emitTimelineChange();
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
        this.velocityIdenticallyZero = false;
        this.velDecayUpperBound = Number.POSITIVE_INFINITY;
        this.grid.u.read.write(nanVal, 0);
      } else {
        this.flowMap.invalidateDeferredInk();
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

  async capturePNG(
    opts: { viewMode?: ViewMode; tiled?: boolean; size?: number; dpi?: number } = {},
  ): Promise<string> {
    if (opts.viewMode !== undefined && !isValidViewMode(opts.viewMode)) {
      throw new Error(
        `Invalid viewMode "${String(opts.viewMode)}". Expected one of: ${VALID_VIEW_MODES.join(', ')}`,
      );
    }
    if (opts.dpi !== undefined) {
      // Validate 31-bit PNG pHYs PPM range upfront before paying for an offscreen GPU render
      dpiToPixelsPerMeter(opts.dpi);
    }
    const rawDataUrl = await this.runExclusive(() =>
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
    if (opts.dpi !== undefined) {
      const injected = injectPngDpi(dataUrlToBytes(rawDataUrl), opts.dpi);
      return bytesToDataUrl(injected, 'image/png');
    }
    return rawDataUrl;
  }

  /**
   * Renders a high-resolution (up to 8K) tiled PNG with injected `pHYs` DPI metadata.
   * When `replayInkRes` differs from the live `inkRes`, atomically backs up the live session
   * (`dye`, `u`, `v`, `p`, and `mapStats.inkReinitCount`), replays the active recipe at the target
   * resolution (keeping the live undo stack untouched and suppressing intermediate UI emits),
   * renders all tiles, and unconditionally restores the live state in `finally`. Like `undo()`,
   * restoring rebakes the flow-map/LFM windows to identity on top of the restored fields.
   */
  async exportPrintPNG(opts: {
    size: number;
    dpi?: number;
    tiled?: boolean;
    replayInkRes?: InkRes | 'current';
    tileSize?: number;
    viewMode?: ViewMode;
    onProgress?: (phase: 'replay' | 'render', done: number, total: number) => void;
    signal?: AbortSignal;
  }): Promise<{
    bytes: Uint8Array;
    width: number;
    height: number;
    dpi: number;
    replayInkRes: InkRes;
    tilesRendered: number;
  }> {
    if (opts.viewMode !== undefined && !isValidViewMode(opts.viewMode)) {
      throw new Error(
        `Invalid viewMode "${String(opts.viewMode)}". Expected one of: ${VALID_VIEW_MODES.join(', ')}`,
      );
    }
    return this.runExclusive(async () => {
      if (opts.signal?.aborted) {
        throw new Error('Print export cancelled.');
      }
      const dpi = opts.dpi ?? this.config.exportDpi;
      const limits = {
        maxStorageBufferBindingSize: this.gpu.device.limits.maxStorageBufferBindingSize,
        maxTextureDimension2D: this.gpu.device.limits.maxTextureDimension2D,
      };
      const plan = computePrintExportPlan(
        {
          size: opts.size,
          dpi,
          tileSize: opts.tileSize,
          currentInkRes: this.flowMap.inkRes,
          replayInkRes: opts.replayInkRes,
        },
        limits,
      );
      const viewMode = opts.viewMode ?? this.config.viewMode;
      const tiled = opts.tiled ?? this.config.tiledPreview;
      const viewGain = this.config.viewGain;

      const liveRecipe = plan.needsReplay ? this.exportRecipe() : [];
      if (!plan.needsReplay || liveRecipe.length === 0) {
        const rawBytes = await this.renderer.captureTiledPngBytes(
          this.grid,
          this.flowMap,
          viewMode,
          tiled,
          this.config.bcX,
          this.config.bcY,
          viewGain,
          plan,
          (done, total) => opts.onProgress?.('render', done, total),
          opts.signal,
        );
        const bytes = injectPngDpi(rawBytes, plan.dpi);
        return {
          bytes,
          width: plan.size,
          height: plan.size,
          dpi: plan.dpi,
          replayInkRes: this.flowMap.inkRes,
          tilesRendered: plan.tiles.length,
        };
      }

      const backupConfig = this.getConfig();
      const backupObstacles = cloneObstacles(this.obstacles);
      const backupRecipe = this.recipeLog.export();
      const backupStepCount = this.stepCount;
      const backupSimTime = this.simTime;
      const backupAutoPigmentCursor = this.autoPigmentCursor;
      const backupSumiNextIsClear = this.sumiNextIsClear;
      const backupPaletteSeedCounter = this.paletteSeedCounter;
      const backupStoneSeedCounter = this.stoneSeedCounter;
      const backupCurlNoiseSeedCounter = this.curlNoiseSeedCounter;
      const backupUiPreviewInkVolume = this.uiPreviewInkVolume;
      const backupPendingVelWindowReset = this.pendingVelWindowReset;
      const backupVelocityIdenticallyZero = this.velocityIdenticallyZero;
      const backupVelDecayUpperBound = this.velDecayUpperBound;
      const backupCombChain = this.flowMap.isDeferredInkActive ? this.combSystem.snapshotChain() : null;
      const backupN = this.grid.n;
      const backupM = this.flowMap.inkRes;

      const allocatedBackups: StorageBuffer[] = [];
      let backupDye: StorageBuffer;
      let backupU: StorageBuffer;
      let backupV: StorageBuffer;
      let backupP: StorageBuffer;
      let backupMapStats: StorageBuffer;
      try {
        backupDye = new StorageBuffer(this.gpu, 'print:backup:dye', backupM * backupM * 2, 16);
        allocatedBackups.push(backupDye);
        backupU = new StorageBuffer(this.gpu, 'print:backup:u', (backupN + 1) * backupN, 4);
        allocatedBackups.push(backupU);
        backupV = new StorageBuffer(this.gpu, 'print:backup:v', backupN * (backupN + 1), 4);
        allocatedBackups.push(backupV);
        backupP = new StorageBuffer(this.gpu, 'print:backup:p', backupN * backupN, 4);
        allocatedBackups.push(backupP);
        backupMapStats = new StorageBuffer(this.gpu, 'print:backup:mapStats', 8, 4);
        allocatedBackups.push(backupMapStats);
      } catch (err) {
        for (const buf of allocatedBackups) {
          buf.destroy();
        }
        throw err;
      }

      {
        const capEnc = this.gpu.device.createCommandEncoder({ label: 'print:backup-capture' });
        backupDye.copyFrom(capEnc, backupCombChain ? this.flowMap.dyeInit : this.flowMap.dye.read);
        backupU.copyFrom(capEnc, this.grid.u.read);
        backupV.copyFrom(capEnc, this.grid.v.read);
        backupP.copyFrom(capEnc, this.grid.p);
        this.flowMap.copyMapStatsTo(capEnc, backupMapStats);
        this.gpu.device.queue.submit([capEnc.finish()]);
      }

      let backupSynced = false;
      this.suspendUndoReset = true;
      this.suppressConfigEmit = true;
      try {
        const replayOps = preparePrintReplayRecipe(liveRecipe, plan.replayInkRes);
        for (const op of replayOps) {
          validateRecipeOp(op);
        }

        await this.executeReplayOpsUnlocked(replayOps, {
          signal: opts.signal,
          abortMessage: 'Print export cancelled.',
          onProgress: (done, total) => opts.onProgress?.('replay', done, total),
        });
        await this.gpu.device.queue.onSubmittedWorkDone();

        const rawBytes = await this.renderer.captureTiledPngBytes(
          this.grid,
          this.flowMap,
          viewMode,
          tiled,
          this.config.bcX,
          this.config.bcY,
          viewGain,
          plan,
          (done, total) => opts.onProgress?.('render', done, total),
          opts.signal,
        );
        const bytes = injectPngDpi(rawBytes, plan.dpi);
        return {
          bytes,
          width: plan.size,
          height: plan.size,
          dpi: plan.dpi,
          replayInkRes: plan.replayInkRes,
          tilesRendered: plan.tiles.length,
        };
      } finally {
        try {
          this.config = {
            ...backupConfig,
            pigments: clonePigments(backupConfig.pigments),
          };
          if (this.grid.n !== backupN) {
            await this.reallocateGrid(backupConfig.simRes, backupConfig.inkRes, false);
          } else if (this.flowMap.inkRes !== backupM) {
            await this.gpu.device.queue.onSubmittedWorkDone();
            this.flowMap.reallocateInk(backupConfig.inkRes);
            this.renderer.clearCache();
            this.clearKernelBindCaches();
          }
          this.rng.reseed(this.config.seed);
          this.solver.setBoundaryModes(this.config.bcX, this.config.bcY);
          this.writeSimParams(this.config.dt);
          this.renderer.updatePalette(
            this.config.pigments,
            this.config.paperColor,
            this.config.opticalMode,
          );

          this.obstacles = cloneObstacles(backupObstacles);
          this.solidCount = rasterizeObstacles(
            this.obstacles,
            this.solidCpu,
            this.grid.n,
            this.config.bcX,
            this.config.bcY,
          );
          this.grid.solid.write(this.solidCpu);
          this.solver.markSolidDirty();

          const hasCombChain = Boolean(backupCombChain && backupCombChain.length > 0);
          const restoreEnc = this.gpu.device.createCommandEncoder({
            label: 'print:rollback-restore',
          });
          (hasCombChain ? this.flowMap.dyeInit : this.flowMap.dye.read).copyFrom(restoreEnc, backupDye);
          this.grid.u.read.copyFrom(restoreEnc, backupU);
          this.grid.v.read.copyFrom(restoreEnc, backupV);
          this.encodePostStateRestore(restoreEnc, false, hasCombChain);
          this.grid.p.copyFrom(restoreEnc, backupP);
          this.flowMap.restoreMapStatsReinitCount(restoreEnc, backupMapStats);
          this.pendingVelWindowReset = backupPendingVelWindowReset;
          this.velocityIdenticallyZero = backupVelocityIdenticallyZero;
          this.velDecayUpperBound = backupVelDecayUpperBound;
          this.gpu.device.queue.submit([restoreEnc.finish()]);
          if (hasCombChain) {
            await this.combSystem.restoreAndDispatchChain(
              backupCombChain!,
              this.grid,
              this.flowMap,
              this.config,
            );
          }

          this.stepCount = backupStepCount;
          this.simTime = backupSimTime;
          this.recipeLog.replace(backupRecipe);
          this.autoPigmentCursor = backupAutoPigmentCursor;
          this.sumiNextIsClear = backupSumiNextIsClear;
          this.paletteSeedCounter = backupPaletteSeedCounter;
          this.stoneSeedCounter = backupStoneSeedCounter;
          this.curlNoiseSeedCounter = backupCurlNoiseSeedCounter;
          this.uiPreviewInkVolume = backupUiPreviewInkVolume;

          await this.gpu.device.queue.onSubmittedWorkDone();
          backupSynced = true;
          this.suppressConfigEmit = false;
          this.markStateDirty();
          this.emitConfig();
        } finally {
          this.suppressConfigEmit = false;
          this.suspendUndoReset = false;
          this.clearDragObstacleSession();
          const destroyBackups = () => {
            for (const buf of allocatedBackups) {
              buf.destroy();
            }
          };
          if (backupSynced) {
            destroyBackups();
          } else {
            void this.gpu.device.queue.onSubmittedWorkDone().then(destroyBackups, destroyBackups);
          }
        }
      }
    });
  }

  async getMetrics(): Promise<SimMetrics> {
    return this.runExclusive(() => this.getMetricsUnlocked());
  }

  private async getMetricsUnlocked(): Promise<SimMetrics> {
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
    this.uiPreviewInkVolume = mapStats.totalInkVolume;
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
      totalInkVolume: mapStats.totalInkVolume,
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

    if (field === 'dye') {
      const fullThick = await this.flowMap.dye.read.readFloat32(0, m * m * MAX_PIGMENTS);
      const x0 = rect ? Math.max(0, Math.min(m - 1, Math.floor(rect.x))) : 0;
      const y0 = rect ? Math.max(0, Math.min(m - 1, Math.floor(rect.y))) : 0;
      const rw = rect ? Math.max(0, Math.min(m - x0, Math.floor(rect.width))) : m;
      const rh = rect ? Math.max(0, Math.min(m - y0, Math.floor(rect.height))) : m;

      const kmPigments = this.config.pigments.map((p) => pigmentToKubelkaMunk(p));
      const paperLinear = hexToLinearRgb(this.config.paperColor);
      const depthScale = this.config.opticalMode === 'turbulent' ? 0.78 : 1.0;
      const densities = this.config.pigments.map((p) => p.density);

      const out = new Float32Array(rw * rh * 4);
      for (let row = 0; row < rh; row++) {
        for (let col = 0; col < rw; col++) {
          const srcIdx = ((y0 + row) * m + (x0 + col)) * MAX_PIGMENTS;
          const hSlice = fullThick.subarray(srcIdx, srcIdx + MAX_PIGMENTS);
          const [r, g, b] = evalKubelkaMunkRgb(hSlice, kmPigments, paperLinear, depthScale);
          let weightedDens = 0;
          for (let k = 0; k < MAX_PIGMENTS; k++) {
            weightedDens += hSlice[k] * densities[k];
          }
          const dstIdx = (row * rw + col) * 4;
          out[dstIdx] = r;
          out[dstIdx + 1] = g;
          out[dstIdx + 2] = b;
          out[dstIdx + 3] = Math.max(0, Math.min(1, 0.5 + 0.5 * weightedDens));
        }
      }
      return out;
    }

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
      case 'thickness':
        buf = this.flowMap.dye.read;
        width = m;
        height = m;
        components = MAX_PIGMENTS;
        break;
      case 'psi':
        buf = this.flowMap.psi.read;
        width = m;
        height = m;
        components = 2;
        break;
      case 'phi':
        buf = this.flowMap.phi;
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

  private async executeCombPassUnlocked(pass: CombPass, mode: CombMode): Promise<void> {
    if (mode === 'analytic') {
      await this.combSystem.submitAnalyticCombPass(pass, this.grid, this.flowMap, this.config);
      return;
    }
    if (mode === 'hybrid') {
      await this.combSystem.submitAnalyticCombPass(pass, this.grid, this.flowMap, this.config);
      if (this.config.combWakeStrength > 0) {
        const passSpeed = pass.speed ?? 1.0;
        let speedSum = 0;
        for (const s of pass.strokes) {
          speedSum += Math.abs(s.speed ?? passSpeed);
        }
        this.markVelocityActive(this.config.combWakeStrength * Math.max(1.0, speedSum) * 4.0);
      }
      this.combSystem.submitHybridWakeImpulse(pass, this.grid, this.config, (encoder) => {
        // 2-iter residual polish eliminates the f32 cancellation / rho0*1e-12 stopping floor
        // caused by strong localized source/sink divergence at comb stroke endpoints.
        const polish = this.config.mgpcgIters > 0 ? Math.min(2, this.config.mgpcgIters) : 0;
        this.encodeBoundaryAndProject(encoder, this.config.mgpcgIters, polish);
        this.flowMap.resetVelocityWindow(encoder, this.grid);
        this.pendingVelWindowReset = false;
      });
      return;
    }
    // Physical mode: immersed-boundary moving cylindrical tines stepping through the fluid solver
    this.markVelocityActive(10.0);
    await this.combSystem.runPhysicalCombPass(
      pass,
      this.grid,
      this.config,
      (subDt) => {
        // Every physical substep injects fresh moving-tine velocity (up to 3.5); refresh the
        // quiescence upper bound so strong damping cannot extinguish the comb mid-sweep.
        this.velocityIdenticallyZero = false;
        this.velDecayUpperBound = Math.max(this.velDecayUpperBound, 10.0);
        const encoder = this.gpu.device.createCommandEncoder({ label: `combs:physical-step:${this.stepCount}` });
        this.encodeStep(encoder, subDt);
        this.gpu.device.queue.submit([encoder.finish()]);
      },
      () => {
        this.pendingVelWindowReset = true;
      },
    );
  }

  destroy(): void {
    this.destroyed = true;
    this.pendingInteractiveOps.length = 0;
    this.clearDragObstacleSession(true);
    this.undoHistory.destroy();
    this.metricsCollector.destroy();
    this.solver.destroy();
    this.dropSystem.destroy();
    this.combSystem.destroy();
    this.turbulence.destroy();
    this.velocityField.destroy();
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
