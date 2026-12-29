import {
  clonePigments,
  type PigmentSpec,
  type PresetName,
  type RecipeOp,
  type SimConfig,
  type WorkflowName,
} from './types';

export interface ExplicitPaletteFlags {
  pigments: boolean;
  paperColor: boolean;
  numColors: boolean;
}

export const NO_EXPLICIT_PALETTE: ExplicitPaletteFlags = {
  pigments: false,
  paperColor: false,
  numColors: false,
};

export interface ExplicitTurbulenceFlags {
  shearJetStrength: boolean;
  thicknessViscosity: boolean;
  inkDiffusion: boolean;
}

export const NO_EXPLICIT_TURBULENCE: ExplicitTurbulenceFlags = {
  shearJetStrength: false,
  thicknessViscosity: false,
  inkDiffusion: false,
};

export const RECIPE_STATE_KEYS = [
  'simRes',
  'inkRes',
  'advectionMode',
  'lfmWindow',
  'reinitThreshold',
  'localReinit',
  'buoyancy',
  'shearJetStrength',
  'shearJetBands',
  'seed',
  'dt',
  'damping',
  'viscosity',
  'thicknessViscosity',
  'inkDiffusion',
  'wallSlip',
  'inflowSpeed',
  'mgpcgIters',
  'mgPreSmooth',
  'mgPostSmooth',
  'mgCoarseIters',
  'opticalMode',
  'paperColor',
  'numColors',
  'activePigment',
  'pigments',
  'dropMode',
  'numDrops',
  'dropRadius',
  'dropThickness',
  'dropSurfactant',
  'surfacePressure',
  'suminagashiRings',
  'combMode',
  'combTines',
  'combSpacing',
  'combTineRadius',
  'combTineWidthScale',
  'combWakeStrength',
  'combPattern',
  'curlNoiseStrength',
  'curlNoiseScale',
  'velocityBrushMode',
  'velocityFieldStrength',
] as const;

export const TOOL_ONLY_CONFIG_KEYS = new Set<string>([
  'activePigment',
  'dropMode',
  'numDrops',
  'dropRadius',
  'dropThickness',
  'suminagashiRings',
  'combMode',
  'combTines',
  'combSpacing',
  'combTineRadius',
  'combTineWidthScale',
  'combPattern',
  'curlNoiseStrength',
  'curlNoiseScale',
  'velocityBrushMode',
  'velocityFieldStrength',
]);

export function buildInitialRecipe(config: SimConfig, name: PresetName): RecipeOp[] {
  const patch: Partial<SimConfig> = {
    bcX: config.bcX,
    bcY: config.bcY,
  };
  for (const key of RECIPE_STATE_KEYS) {
    const val = config[key];
    (patch as Record<string, unknown>)[key] =
      key === 'pigments' ? clonePigments(val as PigmentSpec[]) : val;
  }
  return [
    { type: 'config', patch },
    {
      type: 'preset',
      name,
      keepBoundaries: true,
      keepBuoyancy: true,
      keepPalette: true,
      keepTurbulence: true,
    },
  ];
}

export function buildWorkflowInitialRecipe(
  config: SimConfig,
  name: WorkflowName,
  seed: number,
  overrides?: Partial<SimConfig>,
): RecipeOp[] {
  const patch: Partial<SimConfig> = {
    bcX: config.bcX,
    bcY: config.bcY,
  };
  for (const key of RECIPE_STATE_KEYS) {
    const val = config[key];
    (patch as Record<string, unknown>)[key] =
      key === 'pigments' ? clonePigments(val as PigmentSpec[]) : val;
  }
  patch.seed = seed >>> 0;
  let cleanOverrides: Partial<SimConfig> | undefined;
  if (overrides) {
    const out: Partial<SimConfig> = {};
    for (const [k, v] of Object.entries(overrides)) {
      if (v === undefined || k === 'simRes' || k === 'inkRes' || k === 'preset' || k === 'seed') {
        continue;
      }
      (out as Record<string, unknown>)[k] =
        k === 'pigments' && Array.isArray(v) ? clonePigments(v) : v;
    }
    if (Object.keys(out).length > 0) {
      cleanOverrides = out;
    }
  }
  const wfOp: Extract<RecipeOp, { type: 'workflow' }> = cleanOverrides
    ? { type: 'workflow', name, seed: seed >>> 0, overrides: cleanOverrides }
    : { type: 'workflow', name, seed: seed >>> 0 };
  return [
    { type: 'config', patch },
    wfOp,
  ];
}

/**
 * Tracks whether consecutive `config` ops immediately preceding a `preset` op explicitly
 * configured `buoyancy`. Any non-`config` op (or a `config` preset switch without buoyancy)
 * clears the flag so buoyancy never leaks across multi-phase recipes.
 */
export function nextExplicitBuoyancy(prev: boolean, op: RecipeOp): boolean {
  if (op.type === 'config') {
    if (op.patch.buoyancy !== undefined) return true;
    if (op.patch.preset !== undefined) return false;
    return prev;
  }
  return false;
}

export function nextExplicitPalette(prev: ExplicitPaletteFlags, op: RecipeOp): ExplicitPaletteFlags {
  if (op.type === 'set-palette') {
    return {
      pigments: true,
      paperColor: op.paperColor !== undefined ? true : prev.paperColor,
      numColors: op.numColors !== undefined ? true : prev.numColors,
    };
  }
  if (op.type === 'config') {
    const base = op.patch.preset !== undefined ? NO_EXPLICIT_PALETTE : prev;
    return {
      pigments: op.patch.pigments !== undefined ? true : base.pigments,
      paperColor: op.patch.paperColor !== undefined ? true : base.paperColor,
      numColors: op.patch.numColors !== undefined ? true : base.numColors,
    };
  }
  return { ...NO_EXPLICIT_PALETTE };
}

/**
 * Tracks whether consecutive `config` ops immediately preceding a `preset` op explicitly
 * configured workflow turbulence fields (`shearJetStrength`, `thicknessViscosity`, `inkDiffusion`).
 */
export function nextExplicitTurbulence(
  prev: ExplicitTurbulenceFlags,
  op: RecipeOp,
): ExplicitTurbulenceFlags {
  if (op.type === 'config') {
    const base = op.patch.preset !== undefined ? NO_EXPLICIT_TURBULENCE : prev;
    return {
      shearJetStrength: op.patch.shearJetStrength !== undefined ? true : base.shearJetStrength,
      thicknessViscosity:
        op.patch.thicknessViscosity !== undefined ? true : base.thicknessViscosity,
      inkDiffusion: op.patch.inkDiffusion !== undefined ? true : base.inkDiffusion,
    };
  }
  return { ...NO_EXPLICIT_TURBULENCE };
}

/**
 * Owns the canonical, replayable `RecipeOp[]` history for a simulation session,
 * coalescing consecutive fixed-dt steps and cloning records on insert and export.
 */
export class RecipeLog {
  private ops: RecipeOp[] = [];

  get length(): number {
    return this.ops.length;
  }

  /** Zero-clone read-only view of the live op array for read-only UI projections. */
  peekOps(): readonly RecipeOp[] {
    return this.ops;
  }

  /** O(1) zero-allocation summary of the trailing `step` op (if present). */
  peekTrailingStepInfo(): { index: number; count: number; dt: number | undefined } | null {
    if (this.ops.length === 0) return null;
    const idx = this.ops.length - 1;
    const last = this.ops[idx];
    if (last.type !== 'step') return null;
    return { index: idx, count: last.count, dt: last.dt };
  }

  resetFromPreset(config: SimConfig, name: PresetName): void {
    this.ops = buildInitialRecipe(config, name);
  }

  resetFromWorkflow(
    config: SimConfig,
    name: WorkflowName,
    seed: number,
    overrides?: Partial<SimConfig>,
  ): void {
    this.ops = buildWorkflowInitialRecipe(config, name, seed, overrides);
  }

  /** Replaces the trailing `set-obstacles` op during an interactive obstacle drag (or appends if absent or disallowed). */
  replaceOrPushDragObstacles(
    op: Extract<RecipeOp, { type: 'set-obstacles' }>,
    allowReplace = true,
  ): void {
    const last = this.ops[this.ops.length - 1];
    if (allowReplace && last && last.type === 'set-obstacles') {
      this.ops[this.ops.length - 1] = structuredClone(op);
    } else {
      this.ops.push(structuredClone(op));
    }
  }

  push(op: RecipeOp): void {
    this.ops.push(structuredClone(op));
  }

  /** Records steps; returns true when coalesced into the trailing `step` op, false when appended or ignored. */
  recordStep(count: number, dt: number, defaultDt: number, allowCoalesce = true): boolean {
    const steps = Math.floor(count);
    if (steps <= 0) return false;
    const last = this.ops[this.ops.length - 1];
    if (allowCoalesce && last && last.type === 'step' && Math.abs((last.dt ?? defaultDt) - dt) < 1e-9) {
      last.count += steps;
      return true;
    }
    this.ops.push({ type: 'step', count: steps, dt });
    return false;
  }

  recordAppliedOp(
    op: RecipeOp,
    loggedOverride: RecipeOp | null,
    defaultDt: number,
    allowCoalesce = true,
  ): void {
    if (op.type === 'step') {
      this.recordStep(Math.floor(op.count), op.dt ?? defaultDt, defaultDt, allowCoalesce);
      return;
    }
    const logged = structuredClone(loggedOverride ?? op);
    if ((logged.type === 'stir' || logged.type === 'velocity-brush') && logged.project === true) {
      delete logged.project;
    }
    this.ops.push(logged);
  }

  replace(ops: readonly RecipeOp[]): void {
    this.ops = ops.map((op) => structuredClone(op));
  }

  export(): RecipeOp[] {
    return this.ops.map((op) => structuredClone(op));
  }
}
