import type { GpuContext } from '../gpu/context';
import { StorageBuffer } from '../gpu/bufferPool';
import { cloneCombChain, type CombChainSnapshot } from './combs';
import { cloneObstacles } from './obstacles';
import { RECIPE_STATE_KEYS } from './recipeLog';
import {
  MAX_PIGMENTS,
  clonePigments,
  type BoundaryMode,
  type ParametricObstacle,
  type PigmentSpec,
  type PresetName,
  type RecipeOp,
  type SimConfig,
} from './types';

/** Default maximum number of GPU undo snapshots kept in memory (spec: 10–15 steps). */
export const DEFAULT_MAX_UNDO_STEPS = 15;
/** Soft GPU memory budget (~420 MB) so <=512² holds 15, 1024² holds 10–12, and 2048² caps at 3. */
export const DEFAULT_UNDO_BYTE_BUDGET = 420_000_000;

/** Non-resolution recipe/physics config fields captured & restored atomically with each GPU snapshot. */
export type UndoConfigSnapshot = {
  preset: PresetName;
  bcX: BoundaryMode;
  bcY: BoundaryMode;
} & Partial<Omit<SimConfig, 'simRes' | 'inkRes' | 'preset' | 'bcX' | 'bcY'>>;

/**
 * Declares which config settings a snapshot owns and should revert on `undo()`:
 * - `'canvas'`: ink/velocity/obstacle ops — keeps user setting tweaks made after the snapshot.
 * - `'palette'`: palette mutations (`set-palette` / `refreshColors`) — reverts palette fields only.
 * - `'preset'`: preset switches (`loadPreset` / `setConfig({ preset })`) — reverts preset-owned fields only.
 * - `'workflow'`: one-click workflow switches (`applyWorkflow`) — reverts all workflow-owned physics/optics/palette/BC fields.
 */
export type UndoRestoreScope = 'canvas' | 'palette' | 'preset' | 'workflow' | 'timeline';

export const PALETTE_UNDO_KEYS = ['pigments', 'paperColor', 'numColors'] as const;
export const PRESET_UNDO_KEYS = [
  'preset',
  'bcX',
  'bcY',
  'buoyancy',
  'shearJetStrength',
  'thicknessViscosity',
  'inkDiffusion',
  'pigments',
  'paperColor',
  'numColors',
] as const;
export const WORKFLOW_UNDO_KEYS = [
  'preset',
  'bcX',
  'bcY',
  'wallSlip',
  'inflowSpeed',
  'advectionMode',
  'lfmWindow',
  'buoyancy',
  'shearJetStrength',
  'shearJetBands',
  'damping',
  'viscosity',
  'thicknessViscosity',
  'inkDiffusion',
  'opticalMode',
  'pigments',
  'paperColor',
  'numColors',
  'dropMode',
  'numDrops',
  'dropRadius',
  'dropThickness',
  'dropSurfactant',
  'surfacePressure',
  'suminagashiRings',
  'combMode',
  'seed',
] as const;
export const TIMELINE_UNDO_KEYS: readonly (keyof UndoConfigSnapshot)[] = [
  'preset',
  'bcX',
  'bcY',
  ...(RECIPE_STATE_KEYS.filter(
    (k) => k !== 'simRes' && k !== 'inkRes',
  ) as readonly (keyof UndoConfigSnapshot)[]),
];

export interface UndoMetadata {
  scope: UndoRestoreScope;
  /** Optional per-snapshot extra config keys (e.g. workflow setup overrides outside WORKFLOW_UNDO_KEYS). */
  extraUndoKeys?: readonly (keyof UndoConfigSnapshot)[];
  config: UndoConfigSnapshot;
  /** Config immediately after a `'timeline'` action finishes, used to preserve later setting edits on undo. */
  postActionConfig?: UndoConfigSnapshot;
  /** True when pushed by `scrubTimeline` so consecutive scrubs coalesce into one undo entry. */
  isScrub?: boolean;
  /** Batch identifier matching consecutive scrub operations. */
  scrubBatchId?: number;
  obstacles: ParametricObstacle[];
  stepCount: number;
  simTime: number;
  recipeOps: RecipeOp[];
  autoPigmentCursor: number;
  sumiNextIsClear?: boolean;
  paletteSeedCounter: number;
  stoneSeedCounter: number;
  curlNoiseSeedCounter: number;
  uiPreviewInkVolume: number;
  timelineDisabledIndices?: number[];
  timelineHeadIndex?: number | null;
  velocityIdenticallyZero?: boolean;
  velDecayUpperBound?: number;
  /** Non-empty when `snap.dye` stores pre-chain `dyeInit` alongside a live deferred analytic comb chain. */
  combChain?: CombChainSnapshot;
}

export interface PoppedUndoRestore {
  meta: UndoMetadata;
  /**
   * Releases the popped snapshot's GPU buffers. Callers MUST invoke this AFTER submitting the
   * command encoder passed to `popAndRestore` (pass `sync = true` after awaiting `onSubmittedWorkDone()`,
   * or `sync = false` right after `queue.submit()` to defer destruction until queue completion).
   */
  release: (sync?: boolean) => void;
}

export type SnapshotBufferFactory = (
  label: string,
  count: number,
  elementBytes: number,
) => StorageBuffer;

interface UndoSnapshot {
  dye: StorageBuffer;
  u: StorageBuffer;
  v: StorageBuffer;
  meta: UndoMetadata;
}

/**
 * Extracts all non-resolution recipe & physics config fields from a live `SimConfig`
 * (deep-cloning `pigments`) so `undo()` can restore scoped fields and diff preserved settings.
 */
export function extractUndoConfigSnapshot(cfg: SimConfig): UndoConfigSnapshot {
  const snap: UndoConfigSnapshot = {
    preset: cfg.preset,
    bcX: cfg.bcX,
    bcY: cfg.bcY,
  };
  for (const key of RECIPE_STATE_KEYS) {
    if (key === 'simRes' || key === 'inkRes') continue;
    const val = cfg[key];
    (snap as Record<string, unknown>)[key] =
      key === 'pigments' ? clonePigments(val as PigmentSpec[]) : val;
  }
  return snap;
}

function pigmentsEqual(a: readonly PigmentSpec[] | undefined, b: readonly PigmentSpec[]): boolean {
  if (!a || a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) {
    if (
      a[i].color !== b[i].color ||
      a[i].opacity !== b[i].opacity ||
      a[i].density !== b[i].density ||
      a[i].surfactant !== b[i].surfactant ||
      a[i].viscosity !== b[i].viscosity
    ) {
      return false;
    }
  }
  return true;
}

/**
 * Applies only the config fields owned by `scope` (plus any per-snapshot `extraUndoKeys` such as
 * workflow setup overrides and `bcX`/`bcY` when `forceRestoreBcs` is set for obstacle topology
 * safety) from `snapCfg` onto `liveCfg`, leaving unrelated post-snapshot user edits intact.
 * For `'timeline'` scope with `postActionCfg`, keys edited after the timeline action are kept.
 */
export function applyScopedUndoConfig(
  liveCfg: SimConfig,
  snapCfg: UndoConfigSnapshot,
  scope: UndoRestoreScope,
  forceRestoreBcs = false,
  extraUndoKeys?: readonly (keyof UndoConfigSnapshot)[],
  postActionCfg?: UndoConfigSnapshot,
): void {
  const keys: readonly (keyof UndoConfigSnapshot)[] =
    scope === 'timeline'
      ? TIMELINE_UNDO_KEYS
      : scope === 'workflow'
        ? WORKFLOW_UNDO_KEYS
        : scope === 'preset'
          ? PRESET_UNDO_KEYS
          : scope === 'palette'
            ? PALETTE_UNDO_KEYS
            : [];

  const restoreKey = (key: keyof UndoConfigSnapshot) => {
    const val = snapCfg[key];
    if (val === undefined) return;
    (liveCfg as unknown as Record<string, unknown>)[key] =
      key === 'pigments' ? clonePigments(val as PigmentSpec[]) : val;
  };

  for (const key of keys) {
    if (scope === 'timeline' && postActionCfg !== undefined) {
      const postVal = postActionCfg[key];
      if (postVal !== undefined) {
        const unchanged =
          key === 'pigments'
            ? pigmentsEqual(postVal as PigmentSpec[], liveCfg.pigments)
            : liveCfg[key] === postVal;
        if (!unchanged) continue;
      }
    }
    restoreKey(key);
  }
  if (extraUndoKeys) {
    for (const key of extraUndoKeys) {
      restoreKey(key);
    }
  }
  if (forceRestoreBcs) {
    liveCfg.bcX = snapCfg.bcX;
    liveCfg.bcY = snapCfg.bcY;
  }
}

/**
 * Computes the minimal recipe-state config patch for settings kept across a scoped undo
 * (i.e. fields that differ between the snapshot's original config and the post-undo live config).
 */
export function diffUndoKeptRecipeConfig(
  snapCfg: UndoConfigSnapshot,
  postUndoCfg: SimConfig,
): Partial<SimConfig> {
  const diff: Partial<SimConfig> = {};
  if (postUndoCfg.bcX !== snapCfg.bcX) diff.bcX = postUndoCfg.bcX;
  if (postUndoCfg.bcY !== snapCfg.bcY) diff.bcY = postUndoCfg.bcY;
  for (const key of RECIPE_STATE_KEYS) {
    if (key === 'simRes' || key === 'inkRes') continue;
    if (key === 'pigments') {
      if (!pigmentsEqual(snapCfg.pigments, postUndoCfg.pigments)) {
        diff.pigments = clonePigments(postUndoCfg.pigments);
      }
    } else if (postUndoCfg[key] !== snapCfg[key]) {
      (diff as Record<string, unknown>)[key] = postUndoCfg[key];
    }
  }
  return diff;
}

function cloneUndoConfigSnapshot(cfg: UndoConfigSnapshot): UndoConfigSnapshot {
  const out: UndoConfigSnapshot = { ...cfg };
  if (cfg.pigments !== undefined) {
    out.pigments = clonePigments(cfg.pigments);
  }
  return out;
}

/**
 * Computes memory-safe undo capacity for `(simRes, inkRes)`:
 * - `<= 512²` ink: 15 snapshots (<= 135 MB)
 * - `(256, 1024)` ink: 12 snapshots; `(1024, 1024)`: 10 snapshots (within 10–15 spec)
 * - `2048²` ink: 3 snapshots (prevents VRAM exhaustion)
 */
export function computeUndoCapacity(
  simRes: number,
  inkRes: number,
  maxSteps = DEFAULT_MAX_UNDO_STEPS,
  byteBudget = DEFAULT_UNDO_BYTE_BUDGET,
): number {
  const capMax = Math.max(1, Math.floor(maxSteps));
  const dyeBytes = inkRes * inkRes * MAX_PIGMENTS * 4;
  const velBytes = ((simRes + 1) * simRes + simRes * (simRes + 1)) * 4;
  const snapshotBytes = Math.max(1, dyeBytes + velBytes);
  const byBudget = Math.floor(byteBudget / snapshotBytes);
  return Math.min(capMax, Math.max(3, byBudget));
}

function cloneUndoMetadata(meta: UndoMetadata): UndoMetadata {
  return {
    scope: meta.scope,
    ...(meta.extraUndoKeys ? { extraUndoKeys: [...meta.extraUndoKeys] } : {}),
    config: cloneUndoConfigSnapshot(meta.config),
    ...(meta.postActionConfig !== undefined
      ? { postActionConfig: cloneUndoConfigSnapshot(meta.postActionConfig) }
      : {}),
    ...(meta.isScrub !== undefined ? { isScrub: meta.isScrub } : {}),
    ...(meta.scrubBatchId !== undefined ? { scrubBatchId: meta.scrubBatchId } : {}),
    obstacles: cloneObstacles(meta.obstacles),
    stepCount: meta.stepCount,
    simTime: meta.simTime,
    recipeOps: meta.recipeOps.map((op) => structuredClone(op)),
    autoPigmentCursor: meta.autoPigmentCursor,
    ...(meta.sumiNextIsClear !== undefined ? { sumiNextIsClear: meta.sumiNextIsClear } : {}),
    paletteSeedCounter: meta.paletteSeedCounter,
    stoneSeedCounter: meta.stoneSeedCounter,
    curlNoiseSeedCounter: meta.curlNoiseSeedCounter,
    uiPreviewInkVolume: meta.uiPreviewInkVolume,
    ...(meta.timelineDisabledIndices !== undefined
      ? { timelineDisabledIndices: [...meta.timelineDisabledIndices] }
      : {}),
    ...(meta.timelineHeadIndex !== undefined ? { timelineHeadIndex: meta.timelineHeadIndex } : {}),
    ...(meta.velocityIdenticallyZero !== undefined
      ? { velocityIdenticallyZero: meta.velocityIdenticallyZero }
      : {}),
    ...(meta.velDecayUpperBound !== undefined
      ? { velDecayUpperBound: meta.velDecayUpperBound }
      : {}),
    ...(meta.combChain !== undefined && meta.combChain.length > 0
      ? { combChain: cloneCombChain(meta.combChain) }
      : {}),
  };
}

/**
 * Lazy GPU snapshot undo stack capturing full 8-channel ink thickness (`dye`), staggered MAC
 * velocity (`u`, `v`), full non-resolution physics/palette config, obstacles, recipe history,
 * and deterministic counters.
 *
 * Recycles evicted oldest snapshot GPU buffers when at capacity to avoid reallocation churn,
 * and ensures popped/cleared GPU buffers are never destroyed before their copy work finishes.
 */
export class UndoHistory {
  private readonly gpu: GpuContext;
  private readonly makeBuffer: SnapshotBufferFactory;
  private simRes: number;
  private inkRes: number;
  private _capacity: number;
  private stack: UndoSnapshot[] = [];
  private serial = 0;

  constructor(
    gpu: GpuContext,
    simRes: number,
    inkRes: number,
    bufferFactory?: SnapshotBufferFactory,
  ) {
    this.gpu = gpu;
    this.simRes = simRes;
    this.inkRes = inkRes;
    this._capacity = computeUndoCapacity(simRes, inkRes);
    this.makeBuffer =
      bufferFactory ?? ((label, count, elementBytes) => new StorageBuffer(gpu, label, count, elementBytes));
  }

  get depth(): number {
    return this.stack.length;
  }

  get capacity(): number {
    return this._capacity;
  }

  get canUndo(): boolean {
    return this.stack.length > 0;
  }

  peekTopMeta(): Readonly<UndoMetadata> | null {
    if (this.stack.length === 0) return null;
    return this.stack[this.stack.length - 1].meta;
  }

  updateTopPostActionConfig(cfg: UndoConfigSnapshot): void {
    if (this.stack.length === 0) return;
    this.stack[this.stack.length - 1].meta.postActionConfig = cloneUndoConfigSnapshot(cfg);
  }

  discardTop(): boolean {
    const snap = this.stack.pop();
    if (!snap) return false;
    this.destroySnapshot(snap, false);
    return true;
  }

  private destroySnapshot(snap: UndoSnapshot, sync: boolean): void {
    const destroyAll = () => {
      snap.dye.destroy();
      snap.u.destroy();
      snap.v.destroy();
    };
    if (sync) {
      destroyAll();
      return;
    }
    void this.gpu.device.queue.onSubmittedWorkDone().then(destroyAll, destroyAll);
  }

  /**
   * Encodes GPU copies of `dye`, `u`, `v` into a snapshot (recycling the oldest evicted slot
   * if already at capacity) and deep-clones CPU metadata.
   */
  pushSnapshot(
    encoder: GPUCommandEncoder,
    dyeSrc: StorageBuffer,
    uSrc: StorageBuffer,
    vSrc: StorageBuffer,
    meta: UndoMetadata,
  ): void {
    let dye: StorageBuffer;
    let u: StorageBuffer;
    let v: StorageBuffer;

    if (this.stack.length >= this._capacity) {
      const recycled = this.stack.shift()!;
      dye = recycled.dye;
      u = recycled.u;
      v = recycled.v;
    } else {
      const id = ++this.serial;
      const m = this.inkRes;
      const n = this.simRes;
      dye = this.makeBuffer(`undo:dye:${id}`, m * m * 2, 16);
      u = this.makeBuffer(`undo:u:${id}`, (n + 1) * n, 4);
      v = this.makeBuffer(`undo:v:${id}`, n * (n + 1), 4);
    }

    dye.copyFrom(encoder, dyeSrc);
    u.copyFrom(encoder, uSrc);
    v.copyFrom(encoder, vSrc);

    this.stack.push({
      dye,
      u,
      v,
      meta: cloneUndoMetadata(meta),
    });
  }

  /**
   * Pops the most recent snapshot and encodes GPU restoration copies into `dyeDst`/`uDst`/`vDst`.
   * Returns `{ meta, release }` without scheduling buffer destruction yet; the caller MUST invoke
   * `release(false)` AFTER submitting `encoder` (or `release(true)` after awaiting `onSubmittedWorkDone`).
   */
  popAndRestore(
    encoder: GPUCommandEncoder,
    dyeDst: StorageBuffer,
    uDst: StorageBuffer,
    vDst: StorageBuffer,
  ): PoppedUndoRestore | null {
    const snap = this.stack.pop();
    if (!snap) return null;

    dyeDst.copyFrom(encoder, snap.dye);
    uDst.copyFrom(encoder, snap.u);
    vDst.copyFrom(encoder, snap.v);

    let released = false;
    return {
      meta: cloneUndoMetadata(snap.meta),
      release: (sync = false) => {
        if (released) return;
        released = true;
        this.destroySnapshot(snap, sync);
      },
    };
  }

  /** Clears all stored snapshots and destroys their GPU buffers (deferred by default). */
  clear(sync = false): void {
    const old = this.stack;
    this.stack = [];
    for (const snap of old) {
      this.destroySnapshot(snap, sync);
    }
  }

  /** Clears stale snapshots and updates capacity after a `simRes` or `inkRes` change. */
  resetDimensions(newSimRes: number, newInkRes: number): void {
    this.clear(false);
    this.simRes = newSimRes;
    this.inkRes = newInkRes;
    this._capacity = computeUndoCapacity(newSimRes, newInkRes);
  }

  destroy(): void {
    this.clear(true);
  }
}
