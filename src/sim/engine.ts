import type { GpuContext } from '../gpu/context';
import { StorageBuffer, UniformBuffer } from '../gpu/bufferPool';
import { ComputeKernel } from '../gpu/compute';
import { MacGrid } from './grid';
import { MultigridSolver } from './multigrid';
import { MetricsCollector } from './metrics';
import { FluidRenderer } from './renderer';
import { FlowMapSystem, MAX_LFM_WINDOW } from './flowMap';
import { DropSystem } from './drops';
import {
  buildDefaultPresetPalette,
  evalKubelkaMunkRgb,
  generateMarblingPalette,
  hexToLinearRgb,
  pigmentToKubelkaMunk,
  rgbToHex,
} from './kubelkaMunk';
import {
  computeEffectiveDropParams,
  generateStoneDrops,
  generateSuminagashiDrops,
  type PlannedDrop,
} from './dropMath';
import { SeededRng } from './prng';
import {
  computeFluidRegions,
  findDropFluidRegion,
  initPresetSolidCpu,
  makeOpenFluidRegions,
  paintObstacleCpu,
  type FluidRegionsResult,
} from './inflowMask';
import {
  DEFAULT_SIM_CONFIG,
  MAX_PIGMENTS,
  VALID_ADVECTION_MODES,
  VALID_BOUNDARY_MODES,
  VALID_DROP_MODES,
  VALID_INK_RES,
  VALID_OPTICAL_MODES,
  VALID_PRESETS,
  VALID_SIM_RES,
  VALID_VIEW_MODES,
  VALID_WALL_SLIP_MODES,
  boundaryModeToInt,
  clonePigments,
  computeViscositySorParams,
  getDefaultBoundaryModes,
  getDefaultPresetBuoyancy,
  hexToRgbNormalized,
  isValidAdvectionMode,
  isValidBoundaryMode,
  isValidDropMode,
  isValidHexColor,
  isValidInkRes,
  isValidOpticalMode,
  isValidPreset,
  isValidSimRes,
  isValidViewMode,
  isValidWallSlipMode,
  type FieldRect,
  type InspectableField,
  type PigmentSpec,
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

interface ExplicitPaletteFlags {
  pigments: boolean;
  paperColor: boolean;
  numColors: boolean;
}

const NO_EXPLICIT_PALETTE: ExplicitPaletteFlags = {
  pigments: false,
  paperColor: false,
  numColors: false,
};

const PRESET_TO_INT: Record<PresetName, number> = {
  swirl: 0,
  'vortex-pair': 1,
  'shear-jet': 2,
  'channel-obstacle': 3,
  'rayleigh-taylor': 4,
  stone: 5,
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
] as const;

const KNOWN_CONFIG_KEYS = new Set<string>(Object.keys(DEFAULT_SIM_CONFIG));

function assertFiniteNumber(val: unknown, name: string): number {
  if (typeof val !== 'number' || !Number.isFinite(val)) {
    throw new Error(`Invalid ${name} "${String(val)}". Expected a finite number.`);
  }
  return val;
}

function validatePigmentsArray(pigments: unknown, label = 'pigments'): void {
  if (!Array.isArray(pigments) || pigments.length !== MAX_PIGMENTS) {
    throw new Error(`Invalid ${label}. Expected an array of ${MAX_PIGMENTS} PigmentSpec entries.`);
  }
  for (let i = 0; i < pigments.length; i++) {
    const p = pigments[i] as Partial<PigmentSpec> | null;
    if (!p || typeof p !== 'object') {
      throw new Error(`Invalid ${label}[${i}]. Expected a PigmentSpec object.`);
    }
    if (!isValidHexColor(p.color)) {
      throw new Error(`Invalid ${label}[${i}].color "${String(p.color)}". Expected a 3- or 6-digit hex color string.`);
    }
    if (p.rgb !== undefined) {
      if (
        !Array.isArray(p.rgb) ||
        p.rgb.length !== 3 ||
        !p.rgb.every((c) => typeof c === 'number' && Number.isFinite(c))
      ) {
        throw new Error(`Invalid ${label}[${i}].rgb. Expected [r, g, b] finite numbers.`);
      }
    }
    const op = assertFiniteNumber(p.opacity, `${label}[${i}].opacity`);
    if (op < 0 || op > 1) {
      throw new Error(`Invalid ${label}[${i}].opacity "${op}". Expected a number in [0, 1].`);
    }
    assertFiniteNumber(p.density, `${label}[${i}].density`);
    const visc = assertFiniteNumber(p.viscosity, `${label}[${i}].viscosity`);
    if (visc < 0) {
      throw new Error(`Invalid ${label}[${i}].viscosity "${visc}". Expected a non-negative number.`);
    }
    const surf = assertFiniteNumber(p.surfactant, `${label}[${i}].surfactant`);
    if (surf < 0) {
      throw new Error(`Invalid ${label}[${i}].surfactant "${surf}". Expected a non-negative number.`);
    }
  }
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
  if ('opticalMode' in raw && !isValidOpticalMode(patch.opticalMode)) {
    throw new Error(
      `Invalid opticalMode "${String(patch.opticalMode)}". Expected one of: ${VALID_OPTICAL_MODES.join(', ')}`,
    );
  }
  if ('dropMode' in raw && !isValidDropMode(patch.dropMode)) {
    throw new Error(
      `Invalid dropMode "${String(patch.dropMode)}". Expected one of: ${VALID_DROP_MODES.join(', ')}`,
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
  if ('dyeColor' in raw && !isValidHexColor(patch.dyeColor)) {
    throw new Error(`Invalid dyeColor "${String(patch.dyeColor)}". Expected a 3- or 6-digit hex color string.`);
  }
  if ('paperColor' in raw && !isValidHexColor(patch.paperColor)) {
    throw new Error(`Invalid paperColor "${String(patch.paperColor)}". Expected a 3- or 6-digit hex color string.`);
  }
  if (
    'numColors' in raw &&
    (!Number.isInteger(patch.numColors) || (patch.numColors as number) < 1 || (patch.numColors as number) > MAX_PIGMENTS)
  ) {
    throw new Error(`Invalid numColors "${String(patch.numColors)}". Expected an integer in [1, ${MAX_PIGMENTS}].`);
  }
  if (
    'activePigment' in raw &&
    (!Number.isInteger(patch.activePigment) ||
      (patch.activePigment as number) < -1 ||
      (patch.activePigment as number) >= MAX_PIGMENTS)
  ) {
    throw new Error(`Invalid activePigment "${String(patch.activePigment)}". Expected an integer in [-1, ${MAX_PIGMENTS - 1}].`);
  }
  if ('pigments' in raw) {
    validatePigmentsArray(patch.pigments);
  }
  if (
    'numDrops' in raw &&
    (!Number.isInteger(patch.numDrops) || (patch.numDrops as number) < 1 || (patch.numDrops as number) > 512)
  ) {
    throw new Error(`Invalid numDrops "${String(patch.numDrops)}". Expected an integer in [1, 512].`);
  }
  if (
    'dropRadius' in raw &&
    (typeof patch.dropRadius !== 'number' ||
      !Number.isFinite(patch.dropRadius) ||
      patch.dropRadius <= 0 ||
      patch.dropRadius > 0.45)
  ) {
    throw new Error(`Invalid dropRadius "${String(patch.dropRadius)}". Expected a number in (0, 0.45].`);
  }
  if (
    'dropThickness' in raw &&
    (typeof patch.dropThickness !== 'number' || !Number.isFinite(patch.dropThickness) || patch.dropThickness <= 0)
  ) {
    throw new Error(`Invalid dropThickness "${String(patch.dropThickness)}". Expected a positive finite number.`);
  }
  if (
    'dropSurfactant' in raw &&
    (typeof patch.dropSurfactant !== 'number' || !Number.isFinite(patch.dropSurfactant) || patch.dropSurfactant < 0)
  ) {
    throw new Error(`Invalid dropSurfactant "${String(patch.dropSurfactant)}". Expected a non-negative finite number.`);
  }
  if (
    'surfacePressure' in raw &&
    (typeof patch.surfacePressure !== 'number' || !Number.isFinite(patch.surfacePressure) || patch.surfacePressure < 0)
  ) {
    throw new Error(`Invalid surfacePressure "${String(patch.surfacePressure)}". Expected a non-negative finite number.`);
  }
  if (
    'suminagashiRings' in raw &&
    (!Number.isInteger(patch.suminagashiRings) ||
      (patch.suminagashiRings as number) < 1 ||
      (patch.suminagashiRings as number) > 32)
  ) {
    throw new Error(`Invalid suminagashiRings "${String(patch.suminagashiRings)}". Expected an integer in [1, 32].`);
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
    case 'drop': {
      assertFiniteNumber(op.x, 'drop.x');
      assertFiniteNumber(op.y, 'drop.y');
      const r = assertFiniteNumber(op.radius, 'drop.radius');
      if (r <= 0 || r > 0.45) throw new Error(`Invalid drop.radius "${r}". Expected a number in (0, 0.45].`);
      if (!Number.isInteger(op.pigment) || op.pigment < -1 || op.pigment >= MAX_PIGMENTS) {
        throw new Error(`Invalid drop.pigment "${String(op.pigment)}". Expected an integer in [-1, ${MAX_PIGMENTS - 1}].`);
      }
      if (op.thickness !== undefined) {
        const th = assertFiniteNumber(op.thickness, 'drop.thickness');
        if (th < 0) throw new Error(`Invalid drop.thickness "${th}". Expected a non-negative number.`);
      }
      if (op.surfactant !== undefined) {
        const sf = assertFiniteNumber(op.surfactant, 'drop.surfactant');
        if (sf < 0) throw new Error(`Invalid drop.surfactant "${sf}". Expected a non-negative number.`);
      }
      if (op.mode !== undefined && !isValidDropMode(op.mode)) {
        throw new Error(`Invalid drop.mode "${String(op.mode)}". Expected one of: ${VALID_DROP_MODES.join(', ')}`);
      }
      return;
    }
    case 'suminagashi': {
      assertFiniteNumber(op.x, 'suminagashi.x');
      assertFiniteNumber(op.y, 'suminagashi.y');
      const r = assertFiniteNumber(op.radius, 'suminagashi.radius');
      if (r <= 0 || r > 0.45) throw new Error(`Invalid suminagashi.radius "${r}". Expected a number in (0, 0.45].`);
      if (!Number.isInteger(op.rings) || op.rings < 1 || op.rings > 32) {
        throw new Error(`Invalid suminagashi.rings "${String(op.rings)}". Expected an integer in [1, 32].`);
      }
      if (op.pigment !== undefined && (!Number.isInteger(op.pigment) || op.pigment < 0 || op.pigment >= MAX_PIGMENTS)) {
        throw new Error(`Invalid suminagashi.pigment "${String(op.pigment)}". Expected an integer in [0, ${MAX_PIGMENTS - 1}].`);
      }
      if (op.thickness !== undefined) {
        const th = assertFiniteNumber(op.thickness, 'suminagashi.thickness');
        if (th <= 0) throw new Error(`Invalid suminagashi.thickness "${th}". Expected a positive number.`);
      }
      if (op.surfactant !== undefined) {
        const sf = assertFiniteNumber(op.surfactant, 'suminagashi.surfactant');
        if (sf < 0) throw new Error(`Invalid suminagashi.surfactant "${sf}". Expected a non-negative number.`);
      }
      if (op.clearSurfactant !== undefined) {
        const csf = assertFiniteNumber(op.clearSurfactant, 'suminagashi.clearSurfactant');
        if (csf < 0) throw new Error(`Invalid suminagashi.clearSurfactant "${csf}". Expected a non-negative number.`);
      }
      if (op.mode !== undefined && !isValidDropMode(op.mode)) {
        throw new Error(`Invalid suminagashi.mode "${String(op.mode)}". Expected one of: ${VALID_DROP_MODES.join(', ')}`);
      }
      return;
    }
    case 'generate-stone': {
      if (op.numDrops !== undefined && (!Number.isInteger(op.numDrops) || op.numDrops < 1 || op.numDrops > 512)) {
        throw new Error(`Invalid generate-stone.numDrops "${String(op.numDrops)}". Expected an integer in [1, 512].`);
      }
      if (op.dropRadius !== undefined) {
        const r = assertFiniteNumber(op.dropRadius, 'generate-stone.dropRadius');
        if (r <= 0 || r > 0.45) throw new Error(`Invalid generate-stone.dropRadius "${r}".`);
      }
      if (op.dropThickness !== undefined) {
        const th = assertFiniteNumber(op.dropThickness, 'generate-stone.dropThickness');
        if (th <= 0) throw new Error(`Invalid generate-stone.dropThickness "${th}".`);
      }
      if (op.seed !== undefined) assertFiniteNumber(op.seed, 'generate-stone.seed');
      if (op.clearFirst !== undefined && typeof op.clearFirst !== 'boolean') {
        throw new Error(`Invalid generate-stone.clearFirst "${String(op.clearFirst)}". Expected a boolean.`);
      }
      return;
    }
    case 'set-palette': {
      validatePigmentsArray(op.pigments, 'set-palette.pigments');
      if (op.paperColor !== undefined && !isValidHexColor(op.paperColor)) {
        throw new Error(`Invalid set-palette.paperColor "${String(op.paperColor)}". Expected a 3- or 6-digit hex string.`);
      }
      if (op.numColors !== undefined && (!Number.isInteger(op.numColors) || op.numColors < 1 || op.numColors > MAX_PIGMENTS)) {
        throw new Error(`Invalid set-palette.numColors "${String(op.numColors)}". Expected an integer in [1, ${MAX_PIGMENTS}].`);
      }
      return;
    }
    case 'clear-ink':
      return;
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
      if (op.keepPalette !== undefined && typeof op.keepPalette !== 'boolean') {
        throw new Error(`Invalid preset.keepPalette "${String(op.keepPalette)}". Expected a boolean.`);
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
  private readonly dropSystem: DropSystem;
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
  private noticeListeners = new Set<(message: string) => void>();

  private exclusiveChain: Promise<void> = Promise.resolve();
  private busyCount = 0;
  private pendingInteractiveOps: RecipeOp[] = [];
  private interactiveFlushActive = false;
  private interactiveRenderDirty = false;
  private pendingObstacleFinalize = false;
  private pendingVelWindowReset = false;
  private destroyed = false;
  private renderDirty = true;
  private diagnosticsVersion = 1;

  // CPU-authoritative solid mask & lazy connected fluid components (zero GPU readbacks on wall drags)
  private solidCpu: Float32Array;
  private solidCount = 0;
  private fluidRegions: FluidRegionsResult;
  private fluidRegionsDirty = false;
  private cellRegionDirty = false;

  // Milestone 3 pigment/drop cursors, splat slot tracking, and UI-only previews
  private occupiedInkSlots = new Uint8Array(MAX_PIGMENTS);
  private splatPaletteBackup = new Map<number, PigmentSpec>();
  private autoPigmentCursor = 0;
  private paletteSeedCounter = 1;
  private stoneSeedCounter = 1;
  private uiPreviewInkVolume = 0;
  private uiPreviewOccupiedMask: number | null = null;

  private constructor(
    gpu: GpuContext,
    config: SimConfig,
    grid: MacGrid,
    solver: MultigridSolver,
    metricsCollector: MetricsCollector,
    renderer: FluidRenderer,
    flowMap: FlowMapSystem,
    dropSystem: DropSystem,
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
    this.rng = new SeededRng(config.seed);
    this.solidCpu = new Float32Array(grid.n * grid.n);
    this.fluidRegions = makeOpenFluidRegions(grid.n, this.config.bcX, this.config.bcY);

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
    const preset = initialConfig.preset ?? DEFAULT_SIM_CONFIG.preset;
    const presetBcs = getDefaultBoundaryModes(preset);
    const presetBuoyancy = getDefaultPresetBuoyancy(preset);
    const presetPalette = buildDefaultPresetPalette(preset);
    const config: SimConfig = {
      ...DEFAULT_SIM_CONFIG,
      ...presetBcs,
      buoyancy: presetBuoyancy,
      paperColor: presetPalette.paperColor,
      numColors: presetPalette.numColors,
      pigments: clonePigments(presetPalette.pigments),
      ...initialConfig,
      ...(initialConfig.pigments ? { pigments: clonePigments(initialConfig.pigments) } : {}),
    };
    const grid = new MacGrid(gpu, config.simRes);

    const [
      solver,
      metricsCollector,
      renderer,
      flowMap,
      dropSystem,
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
      dropSystem,
      bcKernels,
      advectKernels,
      viscKernels,
      divProjKernels,
      interactKernels,
    );
    await engine.loadPresetUnlocked(config.preset, true, false, false, false);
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

  onNotice(listener: (message: string) => void): () => void {
    this.noticeListeners.add(listener);
    return () => this.noticeListeners.delete(listener);
  }

  private emitNotice(message: string): void {
    for (const listener of this.noticeListeners) {
      listener(message);
    }
  }

  private hasInflowAxis(): boolean {
    return this.config.bcX === 'inflow' || this.config.bcY === 'inflow';
  }

  private isSlotOccupiedForSplat(k: number, maskOverride?: number | null): boolean {
    if (this.hasInflowAxis() && (k === 0 || k === 1)) return true;
    if (maskOverride !== undefined && maskOverride !== null) {
      return (maskOverride & (1 << k)) !== 0;
    }
    return this.occupiedInkSlots[k] !== 0;
  }

  private findNearestPigmentSlot(rgb: [number, number, number]): number {
    let bestSlot = 0;
    let bestDistSq = Infinity;
    for (let k = 0; k < MAX_PIGMENTS; k++) {
      const p = this.config.pigments[k];
      if (!p) continue;
      const prgb = p.rgb ?? hexToRgbNormalized(p.color);
      const dr = prgb[0] - rgb[0];
      const dg = prgb[1] - rgb[1];
      const db = prgb[2] - rgb[2];
      const d2 = dr * dr + dg * dg + db * db;
      if (d2 < bestDistSq) {
        bestDistSq = d2;
        bestSlot = k;
      }
    }
    return bestSlot;
  }

  /**
   * Read-only prediction of the actual color the Dye tool will paint for a requested hex color
   * so the cursor ring shows the exact resolved color (and whether it snaps to a palette pigment).
   */
  previewDyeColor(hex: string): { color: string; snapped: boolean } {
    const rgb = hexToRgbNormalized(hex);
    for (let k = 0; k < MAX_PIGMENTS; k++) {
      const p = this.config.pigments[k];
      if (p && p.opacity >= 0.99 && p.rgb) {
        if (
          Math.abs(p.rgb[0] - rgb[0]) < 1e-4 &&
          Math.abs(p.rgb[1] - rgb[1]) < 1e-4 &&
          Math.abs(p.rgb[2] - rgb[2]) < 1e-4
        ) {
          return { color: hex, snapped: false };
        }
      }
    }
    for (let k = 0; k < MAX_PIGMENTS; k++) {
      if (!this.isSlotOccupiedForSplat(k, this.uiPreviewOccupiedMask)) {
        return { color: hex, snapped: false };
      }
    }
    const bestSlot = this.findNearestPigmentSlot(rgb);
    return {
      color: this.config.pigments[bestSlot]?.color ?? hex,
      snapped: true,
    };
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

  /**
   * Generates a fresh deterministic pigment palette and live-recolors the tray without re-simulating,
   * preserving each slot's physical properties (density, viscosity, surfactant).
   */
  async refreshColors(style: 'marbling' | 'suminagashi' | 'jovian' = 'marbling'): Promise<void> {
    await this.runExclusive(async () => {
      const seed = (this.config.seed + this.paletteSeedCounter++ * 7919) >>> 0;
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
      );
    });
  }

  /**
   * Regenerates an instant analytic multi-drop "Stone" marbling base using current drop settings.
   */
  async refreshDrops(): Promise<void> {
    await this.runExclusive(async () => {
      const seed = (this.config.seed + this.stoneSeedCounter++ * 104729) >>> 0;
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
      );
    });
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
      const val = this.config[key];
      (patch as Record<string, unknown>)[key] = key === 'pigments' ? clonePigments(val as PigmentSpec[]) : val;
    }
    return [
      { type: 'config', patch },
      { type: 'preset', name, keepBoundaries: true, keepBuoyancy: true, keepPalette: true },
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
    const prevPigments = clonePigments(this.config.pigments);
    const prevDensities = prevPigments.map((p) => p.density);

    if (patch.preset !== undefined && patch.preset !== prevPreset) {
      const defaults = getDefaultBoundaryModes(patch.preset);
      if (patch.bcX === undefined) this.config.bcX = defaults.bcX;
      if (patch.bcY === undefined) this.config.bcY = defaults.bcY;
      if (patch.buoyancy === undefined) this.config.buoyancy = getDefaultPresetBuoyancy(patch.preset);
      const pal = buildDefaultPresetPalette(patch.preset);
      if (patch.pigments === undefined) {
        this.config.pigments = clonePigments(pal.pigments);
        this.splatPaletteBackup.clear();
      }
      if (patch.paperColor === undefined) this.config.paperColor = pal.paperColor;
      if (patch.numColors === undefined) this.config.numColors = pal.numColors;
    }

    Object.assign(this.config, patch);
    if (patch.pigments !== undefined) {
      this.config.pigments = clonePigments(patch.pigments);
      if (patch.preset !== undefined && patch.preset !== prevPreset) {
        this.splatPaletteBackup.clear();
      } else {
        this.pruneSplatPaletteBackup(prevPigments, this.config.pigments);
      }
    }

    if (patch.seed !== undefined) {
      this.config.seed = this.config.seed >>> 0;
      this.rng.reseed(this.config.seed);
    }

    // Always upload live Kubelka-Munk palette uniform immediately (zero re-simulation for color/opacity/optical changes)
    this.renderer.updatePalette(this.config.pigments, this.config.paperColor, this.config.opticalMode);

    let didResetGrid = false;
    if (this.config.simRes !== prevRes) {
      await this.reallocateGrid(this.config.simRes, this.config.inkRes);
      didResetGrid = true;
    } else if (this.config.inkRes !== prevInkRes) {
      await this.gpu.device.queue.onSubmittedWorkDone();
      this.flowMap.reallocateInk(this.config.inkRes);
      this.renderer.clearCache();
      this.clearKernelBindCaches();
      await this.loadPresetUnlocked(this.config.preset, false, false, false, false);
      didResetGrid = true;
    } else if (patch.preset !== undefined && patch.preset !== prevPreset) {
      await this.loadPresetUnlocked(this.config.preset, false, false, false, false);
      didResetGrid = true;
    } else {
      this.solver.setBoundaryModes(this.config.bcX, this.config.bcY);
      this.writeSimParams(this.config.dt);
      const bcChanged = this.config.bcX !== prevBcX || this.config.bcY !== prevBcY;
      const inflowChanged =
        this.config.inflowSpeed !== prevInflowSpeed &&
        (this.config.bcX === 'inflow' || this.config.bcY === 'inflow');
      const advectionChanged = this.config.advectionMode !== prevAdvection;
      const densityChanged =
        Math.abs(this.config.buoyancy) > 1e-9 &&
        this.config.pigments.some((p, idx) => p.density !== prevDensities[idx]);
      const physicsChanged =
        this.config.damping !== prevDamping ||
        this.config.viscosity !== prevViscosity ||
        this.config.buoyancy !== prevBuoyancy ||
        this.config.wallSlip !== prevWallSlip ||
        densityChanged;
      const windowShrunk = this.config.lfmWindow < prevLfmWindow;

      if (bcChanged || inflowChanged) {
        const finalizedObstacle = this.pendingObstacleFinalize;
        if (finalizedObstacle) {
          this.pendingObstacleFinalize = false;
          this.solver.markSolidDirty();
          this.syncRegionsSync(false);
        } else if (bcChanged) {
          this.syncRegionsSync(false);
        }
        const encoder = this.gpu.device.createCommandEncoder({ label: 'config:bc-reproject' });
        this.encodeBoundaryAndProject(encoder);
        this.flowMap.resetVelocityWindow(encoder, this.grid);
        this.pendingVelWindowReset = false;
        if (bcChanged || advectionChanged || finalizedObstacle) {
          this.flowMap.resetInkMaps(encoder, true, false);
        }
        this.gpu.device.queue.submit([encoder.finish()]);
        await this.gpu.device.queue.onSubmittedWorkDone();
      } else if (advectionChanged || windowShrunk || physicsChanged) {
        const encoder = this.gpu.device.createCommandEncoder({ label: 'config:flowmap-reset' });
        this.flowMap.resetVelocityWindow(encoder, this.grid);
        this.pendingVelWindowReset = false;
        if (advectionChanged) {
          this.flowMap.resetInkMaps(encoder, true, false);
        }
        this.gpu.device.queue.submit([encoder.finish()]);
        await this.gpu.device.queue.onSubmittedWorkDone();
      }
    }

    if (record) {
      if (didResetGrid) {
        this.recipeLog = this.buildInitialRecipe(this.config.preset);
      } else {
        this.recipeLog.push({ type: 'config', patch: structuredClone(patch) });
      }
    }
    this.emitConfig();
  }

  private async reallocateGrid(newRes: SimConfig['simRes'], newInkRes: SimConfig['inkRes']): Promise<void> {
    await this.gpu.device.queue.onSubmittedWorkDone();

    const oldGrid = this.grid;
    const oldSolver = this.solver;
    const oldMetrics = this.metricsCollector;

    this.grid = new MacGrid(this.gpu, newRes);
    this.solidCpu = new Float32Array(newRes * newRes);
    this.solidCount = 0;
    this.fluidRegions = makeOpenFluidRegions(newRes, this.config.bcX, this.config.bcY);
    this.fluidRegionsDirty = false;
    this.cellRegionDirty = false;

    this.solver = await MultigridSolver.create(this.gpu, this.grid);
    this.metricsCollector = await MetricsCollector.create(this.gpu, this.grid);
    this.flowMap.reallocateSim(newRes);
    this.dropSystem.reallocateSim(newRes);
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
    // Preserve current bcX/bcY/palette across resolution changes
    await this.loadPresetUnlocked(this.config.preset, false, false, false, false);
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
  }

  /**
   * Synchronously updates `inflowMask` (and optionally `cellRegion`) from the CPU-authoritative
   * `solidCpu` mirror with ZERO GPU readbacks. On non-inflow scenes with obstacles, defers BFS
   * and `cellRegion` upload lazily until a drop actually needs them so wall drags stay fast.
   */
  private syncRegionsSync(uploadCellRegionNow: boolean): void {
    const n = this.grid.n;
    if (this.solidCount === 0) {
      this.fluidRegions = makeOpenFluidRegions(n, this.config.bcX, this.config.bcY);
      this.grid.inflowMask.write(this.fluidRegions.mask);
      this.fluidRegionsDirty = false;
      if (uploadCellRegionNow) {
        this.grid.cellRegion.write(this.fluidRegions.regionId);
        this.cellRegionDirty = false;
      } else {
        this.cellRegionDirty = true;
      }
      return;
    }

    if (this.hasInflowAxis() || uploadCellRegionNow) {
      this.fluidRegions = computeFluidRegions(this.solidCpu, n, this.config.bcX, this.config.bcY);
      this.grid.inflowMask.write(this.fluidRegions.mask);
      this.fluidRegionsDirty = false;
      if (uploadCellRegionNow) {
        this.grid.cellRegion.write(this.fluidRegions.regionId);
        this.cellRegionDirty = false;
      } else {
        this.cellRegionDirty = true;
      }
    } else {
      // Non-inflow scene with obstacles: inflowMask is unused, so defer BFS & cellRegion upload until a drop runs
      this.fluidRegionsDirty = true;
      this.cellRegionDirty = true;
    }
  }

  /**
   * Lazily computes connected fluid regions from `solidCpu` and uploads `grid.cellRegion`
   * right before executing a physics drop (zero GPU readback).
   */
  private ensureFluidRegionsForDrop(): void {
    if (this.fluidRegionsDirty) {
      const n = this.grid.n;
      this.fluidRegions =
        this.solidCount === 0
          ? makeOpenFluidRegions(n, this.config.bcX, this.config.bcY)
          : computeFluidRegions(this.solidCpu, n, this.config.bcX, this.config.bcY);
      this.fluidRegionsDirty = false;
      this.cellRegionDirty = true;
    }
    if (this.cellRegionDirty) {
      this.grid.cellRegion.write(this.fluidRegions.regionId);
      this.cellRegionDirty = false;
    }
  }

  private markPresetOccupiedSlots(name: PresetName): void {
    this.occupiedInkSlots.fill(0);
    this.uiPreviewOccupiedMask = null;
    if (name === 'swirl' || name === 'vortex-pair') {
      for (let k = 0; k < 5; k++) this.occupiedInkSlots[k] = 1;
    } else if (name === 'shear-jet') {
      for (let k = 0; k < 4; k++) this.occupiedInkSlots[k] = 1;
    } else if (name === 'channel-obstacle' || name === 'rayleigh-taylor') {
      this.occupiedInkSlots[0] = 1;
      this.occupiedInkSlots[1] = 1;
    }
  }

  private restoreSplatPaletteBackup(syncRendererAndUi = false): boolean {
    if (this.splatPaletteBackup.size === 0) return false;
    let densityChanged = false;
    for (const [slot, orig] of this.splatPaletteBackup.entries()) {
      const prevDensity = this.config.pigments[slot]?.density ?? 0;
      if (prevDensity !== orig.density) densityChanged = true;
      this.config.pigments[slot] = {
        ...orig,
        ...(orig.rgb ? { rgb: [...orig.rgb] as [number, number, number] } : {}),
      };
    }
    this.splatPaletteBackup.clear();
    if (syncRendererAndUi) {
      this.renderer.updatePalette(this.config.pigments, this.config.paperColor, this.config.opticalMode);
      if (Math.abs(this.config.buoyancy) > 1e-9 && densityChanged) {
        this.pendingVelWindowReset = true;
      }
      this.emitConfig();
    }
    return true;
  }

  private pruneSplatPaletteBackup(prevPigments: PigmentSpec[], nextPigments: PigmentSpec[]): void {
    if (this.splatPaletteBackup.size === 0) return;
    for (const slot of Array.from(this.splatPaletteBackup.keys())) {
      const prev = prevPigments[slot];
      const next = nextPigments[slot];
      if (!prev || !next) {
        this.splatPaletteBackup.delete(slot);
        continue;
      }
      const sameRgb =
        (prev.rgb === undefined && next.rgb === undefined) ||
        (prev.rgb !== undefined &&
          next.rgb !== undefined &&
          Math.abs(prev.rgb[0] - next.rgb[0]) < 1e-6 &&
          Math.abs(prev.rgb[1] - next.rgb[1]) < 1e-6 &&
          Math.abs(prev.rgb[2] - next.rgb[2]) < 1e-6);
      const unchanged =
        prev.color.toLowerCase() === next.color.toLowerCase() &&
        sameRgb &&
        Math.abs(prev.opacity - next.opacity) < 1e-6 &&
        Math.abs(prev.density - next.density) < 1e-6 &&
        Math.abs(prev.viscosity - next.viscosity) < 1e-6 &&
        Math.abs(prev.surfactant - next.surfactant) < 1e-6;
      if (!unchanged) {
        this.splatPaletteBackup.delete(slot);
      }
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
    applyPaletteDefault: boolean | ExplicitPaletteFlags = applyBoundaryDefaults,
  ): Promise<void> {
    return this.runExclusive(() =>
      this.loadPresetUnlocked(
        name,
        record,
        applyBoundaryDefaults,
        applyBuoyancyDefault,
        applyPaletteDefault,
      ),
    );
  }

  private async loadPresetUnlocked(
    name: PresetName,
    record: boolean,
    applyBoundaryDefaults: boolean,
    applyBuoyancyDefault = applyBoundaryDefaults,
    applyPaletteDefault: boolean | ExplicitPaletteFlags = applyBoundaryDefaults,
  ): Promise<void> {
    if (!isValidPreset(name)) {
      throw new Error(`Invalid preset "${String(name)}". Expected one of: ${VALID_PRESETS.join(', ')}`);
    }

    this.config.preset = name;
    this.pendingObstacleFinalize = false;
    this.pendingVelWindowReset = false;
    this.autoPigmentCursor = 0;
    this.paletteSeedCounter = 1;
    this.stoneSeedCounter = 1;

    if (applyBoundaryDefaults) {
      const defaults = getDefaultBoundaryModes(name);
      this.config.bcX = defaults.bcX;
      this.config.bcY = defaults.bcY;
    }
    if (applyBuoyancyDefault) {
      this.config.buoyancy = getDefaultPresetBuoyancy(name);
    }

    const applyPalFlags: ExplicitPaletteFlags =
      typeof applyPaletteDefault === 'boolean'
        ? {
            pigments: applyPaletteDefault,
            paperColor: applyPaletteDefault,
            numColors: applyPaletteDefault,
          }
        : applyPaletteDefault;

    if (applyPalFlags.pigments) {
      this.splatPaletteBackup.clear();
    } else {
      // Restore any spare slots temporarily mutated by the Dye tool on reset / resolution reload
      this.restoreSplatPaletteBackup();
    }

    if (applyPalFlags.pigments || applyPalFlags.paperColor || applyPalFlags.numColors) {
      const pal = buildDefaultPresetPalette(name);
      if (applyPalFlags.pigments) this.config.pigments = clonePigments(pal.pigments);
      if (applyPalFlags.paperColor) this.config.paperColor = pal.paperColor;
      if (applyPalFlags.numColors) this.config.numColors = pal.numColors;
    }

    this.markPresetOccupiedSlots(name);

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

    // Populate CPU-authoritative solid mask (zero GPU readback needed)
    this.solidCount = initPresetSolidCpu(this.solidCpu, n, name);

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
    this.syncRegionsSync(true);

    {
      const encoder = this.gpu.device.createCommandEncoder({ label: `preset:project:${name}` });
      this.solver.markSolidDirty();
      this.encodeBoundaryAndProject(encoder);
      this.flowMap.resetVelocityWindow(encoder, this.grid);
      this.flowMap.resetInkMaps(encoder, true, true);
      if (name !== 'stone') {
        this.flowMap.encodeRefreshInkStats(encoder, this.config);
      }
      this.gpu.device.queue.submit([encoder.finish()]);
    }

    if (name === 'stone') {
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
        this.dropSystem.submitAnalyticDrops(stoneDrops, this.grid, this.flowMap, this.config);
        for (const d of stoneDrops) {
          if (d.pigment >= 0 && d.pigment < MAX_PIGMENTS) {
            this.occupiedInkSlots[d.pigment] = 1;
          }
        }
      } else {
        const encoder = this.gpu.device.createCommandEncoder({ label: 'preset:stone-empty-stats' });
        this.flowMap.encodeRefreshInkStats(encoder, this.config);
        this.gpu.device.queue.submit([encoder.finish()]);
      }
    }

    await this.gpu.device.queue.onSubmittedWorkDone();
    const initStats = await this.flowMap.readMapStats(this.config);
    this.uiPreviewInkVolume = initStats.totalInkVolume;
    this.uiPreviewOccupiedMask = initStats.occupiedMask;

    this.stepCount = 0;
    this.simTime = 0;
    if (record) {
      this.recipeLog = this.buildInitialRecipe(name);
    }
    this.emitNotice('');
    this.emitConfig();
  }

  async reset(): Promise<void> {
    return this.runExclusive(() => this.loadPresetUnlocked(this.config.preset, true, false, false, false));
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

    if (this.hasInflowAxis()) {
      this.occupiedInkSlots[0] = 1;
      this.occupiedInkSlots[1] = 1;
      if (this.uiPreviewOccupiedMask !== null) {
        this.uiPreviewOccupiedMask |= 0b11;
      }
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
      this.finalizeObstacleUnlocked();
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
      this.finalizeObstacleUnlocked();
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

  private async allocateSplatPigmentSlot(
    rgb: [number, number, number],
    coversWholeTray: boolean,
  ): Promise<number> {
    if (coversWholeTray) {
      this.occupiedInkSlots.fill(0);
    }

    // 1. Reuse an existing exact opaque splat color match
    for (let k = 0; k < MAX_PIGMENTS; k++) {
      const p = this.config.pigments[k];
      if (p && p.opacity >= 0.99 && p.rgb) {
        if (
          Math.abs(p.rgb[0] - rgb[0]) < 1e-4 &&
          Math.abs(p.rgb[1] - rgb[1]) < 1e-4 &&
          Math.abs(p.rgb[2] - rgb[2]) < 1e-4
        ) {
          this.occupiedInkSlots[k] = 1;
          this.uiPreviewOccupiedMask = null;
          return k;
        }
      }
    }

    // Helper: strictly prefer unoccupied spare slots outside active marbling colors (k >= numColors)
    // before borrowing unoccupied slots (< numColors, e.g. after clear-ink or full-tray cover).
    // Slots 0 and 1 are always treated as occupied while an inflow axis is active.
    const activeCount = Math.max(1, Math.min(MAX_PIGMENTS, this.config.numColors));
    const findFreeSlot = (): number => {
      for (let k = MAX_PIGMENTS - 1; k >= activeCount; k--) {
        if (!this.isSlotOccupiedForSplat(k)) return k;
      }
      for (let k = activeCount - 1; k >= 0; k--) {
        if (!this.isSlotOccupiedForSplat(k)) return k;
      }
      return -1;
    };

    // 2. Allocate a free slot; if all 8 appear occupied, deterministically query GPU occupiedMask
    //    to reclaim any channels whose ink was painted over or washed out through an outlet.
    let freeSlot = findFreeSlot();
    if (freeSlot < 0) {
      const stats = await this.flowMap.readMapStats(this.config);
      for (let k = 0; k < MAX_PIGMENTS; k++) {
        this.occupiedInkSlots[k] = (stats.occupiedMask & (1 << k)) !== 0 ? 1 : 0;
      }
      freeSlot = findFreeSlot();
    }

    if (freeSlot >= 0) {
      if (!this.splatPaletteBackup.has(freeSlot)) {
        const orig = this.config.pigments[freeSlot];
        this.splatPaletteBackup.set(freeSlot, {
          ...orig,
          ...(orig.rgb ? { rgb: [...orig.rgb] as [number, number, number] } : {}),
        });
      }
      const prevDensity = this.config.pigments[freeSlot]?.density ?? 0;
      this.config.pigments[freeSlot] = {
        color: rgbToHex(rgb[0], rgb[1], rgb[2]),
        rgb: [rgb[0], rgb[1], rgb[2]],
        opacity: 1.0,
        density: 0.0,
        viscosity: 1.0,
        surfactant: 1.0,
      };
      this.occupiedInkSlots[freeSlot] = 1;
      this.uiPreviewOccupiedMask = null;
      this.renderer.updatePalette(this.config.pigments, this.config.paperColor, this.config.opticalMode);
      if (Math.abs(this.config.buoyancy) > 1e-9 && prevDensity !== 0) {
        this.pendingVelWindowReset = true;
      }
      this.emitConfig();
      return freeSlot;
    }

    // 3. All 8 channels genuinely hold live ink: map to nearest existing pigment and notify the user
    const bestSlot = this.findNearestPigmentSlot(rgb);
    this.occupiedInkSlots[bestSlot] = 1;
    this.uiPreviewOccupiedMask = null;
    const resolvedHex = this.config.pigments[bestSlot]?.color ?? rgbToHex(rgb[0], rgb[1], rgb[2]);
    this.emitNotice(
      `All 8 pigment channels are in use — painting with nearest palette color (${resolvedHex}). Clear Ink or Reset to free channels.`,
    );
    return bestSlot;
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
   * Resolves the drop's connected fluid component (lazily from CPU solidCpu) and dispatches a
   * region-balanced physics drop. Returns false if the drop lands completely inside solid.
   */
  private submitRegionPhysicsDrop(drop: PlannedDrop): boolean {
    this.ensureFluidRegionsForDrop();
    const { regionId, isClosed } = findDropFluidRegion(
      this.fluidRegions,
      this.grid.n,
      drop.x,
      drop.y,
      drop.radius,
      this.config.bcX,
      this.config.bcY,
    );
    if (regionId === 0) return false;
    this.dropSystem.submitPhysicsDrop(
      { ...drop, targetRegion: regionId, isClosed },
      this.grid,
      this.solver,
      this.flowMap,
      this.config,
    );
    if (drop.pigment >= 0 && drop.pigment < MAX_PIGMENTS) {
      this.occupiedInkSlots[drop.pigment] = 1;
      this.uiPreviewInkVolume += Math.PI * drop.radius * drop.radius * drop.thickness;
    }
    this.uiPreviewOccupiedMask = null;
    return true;
  }

  private async submitSplatDyeDispatch(
    op: Extract<RecipeOp, { type: 'splat-dye' }>,
    syncInit: boolean,
  ): Promise<void> {
    const m = this.flowMap.inkRes;
    const maxCornerDist = Math.hypot(Math.max(op.x, 1 - op.x), Math.max(op.y, 1 - op.y));
    const coversWholeTray = this.solidCount === 0 && op.radius * 0.88 >= maxCornerDist;
    const slot = await this.allocateSplatPigmentSlot(op.color, coversWholeTray);
    this.writeInteractParams(
      {
        n: m,
        mode: this.grid.n,
        x0: op.x,
        y0: op.y,
        x1: op.x1 ?? op.x,
        y1: op.y1 ?? op.y,
        radius: op.radius,
        strength: 4.0,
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
  }

  private paintObstacleIntoCpu(op: Extract<RecipeOp, { type: 'set-obstacle' }>): {
    minRow: number;
    maxRow: number;
  } {
    const n = this.grid.n;
    const res = paintObstacleCpu(
      this.solidCpu,
      n,
      op.x,
      op.y,
      op.x1 ?? op.x,
      op.y1 ?? op.y,
      op.radius,
      op.solid ? 1.0 : 0.0,
      this.config.bcX,
      this.config.bcY,
    );
    this.solidCount = Math.max(0, this.solidCount + res.deltaSolid);
    return { minRow: res.minRow, maxRow: res.maxRow };
  }

  private uploadSolidRows(minRow: number, maxRow: number): void {
    if (minRow > maxRow) return;
    const n = this.grid.n;
    const start = minRow * n;
    const end = (maxRow + 1) * n;
    this.grid.solid.write(this.solidCpu.subarray(start, end), start * 4);
  }

  private submitPaintObstacleDispatch(op: Extract<RecipeOp, { type: 'set-obstacle' }>): void {
    const { minRow, maxRow } = this.paintObstacleIntoCpu(op);
    this.uploadSolidRows(minRow, maxRow);
  }

  private finalizeObstacleUnlocked(): void {
    this.pendingObstacleFinalize = false;
    this.syncRegionsSync(false);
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
    let explicitPalette: ExplicitPaletteFlags = { ...NO_EXPLICIT_PALETTE };
    while (i < ops.length) {
      const op = ops[i];
      if (op.type === 'stir') {
        explicitBuoyancy = false;
        explicitPalette = { ...NO_EXPLICIT_PALETTE };
        if (this.pendingObstacleFinalize) {
          this.finalizeObstacleUnlocked();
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
        explicitPalette = { ...NO_EXPLICIT_PALETTE };
        if (this.pendingObstacleFinalize) {
          this.finalizeObstacleUnlocked();
        }
        const runStart = i;
        while (i < ops.length && ops[i].type === 'splat-dye') {
          i++;
        }
        for (let k = runStart; k < i; k++) {
          const cur = ops[k] as Extract<RecipeOp, { type: 'splat-dye' }>;
          await this.submitSplatDyeDispatch(cur, k === i - 1);
          if (record) this.recipeLog.push(structuredClone(cur));
        }
        continue;
      }

      if (op.type === 'set-obstacle') {
        explicitBuoyancy = false;
        explicitPalette = { ...NO_EXPLICIT_PALETTE };
        const targetSolid = op.solid;
        const runStart = i;
        while (
          i < ops.length &&
          ops[i].type === 'set-obstacle' &&
          (ops[i] as Extract<RecipeOp, { type: 'set-obstacle' }>).solid === targetSolid
        ) {
          i++;
        }
        let batchMinRow = this.grid.n;
        let batchMaxRow = -1;
        for (let k = runStart; k < i; k++) {
          const cur = ops[k] as Extract<RecipeOp, { type: 'set-obstacle' }>;
          const isLast = k === i - 1;
          const { minRow, maxRow } = this.paintObstacleIntoCpu(cur);
          if (minRow < batchMinRow) batchMinRow = minRow;
          if (maxRow > batchMaxRow) batchMaxRow = maxRow;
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
        this.uploadSolidRows(batchMinRow, batchMaxRow);
        this.finalizeObstacleUnlocked();
        continue;
      }

      const preserveBuoyancy = op.type === 'preset' && explicitBuoyancy;
      const preservePalette = op.type === 'preset' ? explicitPalette : NO_EXPLICIT_PALETTE;
      await this.applyOpUnlocked(op, record, preserveBuoyancy, preservePalette);
      explicitBuoyancy = this.nextExplicitBuoyancy(explicitBuoyancy, op);
      explicitPalette = this.nextExplicitPalette(explicitPalette, op);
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

  private nextExplicitPalette(prev: ExplicitPaletteFlags, op: RecipeOp): ExplicitPaletteFlags {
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

  private async applyOpUnlocked(
    op: RecipeOp,
    record: boolean,
    preserveBuoyancyOnPreset = false,
    preservePaletteOnPreset: ExplicitPaletteFlags = NO_EXPLICIT_PALETTE,
  ): Promise<void> {
    validateRecipeOp(op);

    if (
      this.pendingObstacleFinalize &&
      op.type !== 'set-obstacle' &&
      op.type !== 'clear-obstacles' &&
      op.type !== 'preset'
    ) {
      this.finalizeObstacleUnlocked();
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

      case 'splat-dye': {
        await this.submitSplatDyeDispatch(op, true);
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
        // Route through the per-region divergent-Poisson solver whenever obstacles exist so ink flows around walls cleanly
        const effectiveMode = this.solidCount > 0 ? 'physics' : mode;

        if (effectiveMode === 'physics') {
          this.submitRegionPhysicsDrop({ x: op.x, y: op.y, radius, thickness, pigment, surfactant });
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
          this.dropSystem.submitAnalyticDrops([planned], this.grid, this.flowMap, this.config);
          if (pigment >= 0) {
            if (pigment < MAX_PIGMENTS) this.occupiedInkSlots[pigment] = 1;
            this.uiPreviewInkVolume = meanH + eff.volume;
          }
          this.uiPreviewOccupiedMask = null;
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
          for (const d of nominalDrops) {
            this.submitRegionPhysicsDrop(d);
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
              if (d.pigment < MAX_PIGMENTS) this.occupiedInkSlots[d.pigment] = 1;
              runningH += eff.volume;
            }
          }
          this.dropSystem.submitAnalyticDrops(attenuated, this.grid, this.flowMap, this.config);
          this.uiPreviewInkVolume = runningH;
          this.uiPreviewOccupiedMask = null;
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
          this.occupiedInkSlots.fill(0);
          this.uiPreviewInkVolume = 0;
          this.uiPreviewOccupiedMask = 0;
          this.restoreSplatPaletteBackup(true);
          this.emitNotice('');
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
          for (const d of nominalStoneDrops) {
            this.submitRegionPhysicsDrop(d);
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
            this.dropSystem.submitAnalyticDrops(stoneDrops, this.grid, this.flowMap, this.config);
            let nextVol = initialMeanH;
            for (const d of stoneDrops) {
              if (d.pigment >= 0) {
                if (d.pigment < MAX_PIGMENTS) this.occupiedInkSlots[d.pigment] = 1;
                nextVol += Math.PI * d.radius * d.radius * d.thickness;
              }
            }
            this.uiPreviewInkVolume = nextVol;
            this.uiPreviewOccupiedMask = null;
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

      case 'set-palette': {
        const prevPigments = clonePigments(this.config.pigments);
        const prevDensities = prevPigments.map((p) => p.density);
        this.config.pigments = clonePigments(op.pigments);
        this.pruneSplatPaletteBackup(prevPigments, this.config.pigments);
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
        if (densityChanged) {
          const encoder = this.gpu.device.createCommandEncoder({ label: 'op:palette-density-reset' });
          this.flowMap.resetVelocityWindow(encoder, this.grid);
          this.gpu.device.queue.submit([encoder.finish()]);
        }
        if (record) {
          this.recipeLog.push(structuredClone(op));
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
        this.occupiedInkSlots.fill(0);
        this.uiPreviewInkVolume = 0;
        this.uiPreviewOccupiedMask = 0;
        this.autoPigmentCursor = 0;
        this.restoreSplatPaletteBackup(true);
        this.emitNotice('');
        break;
      }

      case 'set-obstacle': {
        this.submitPaintObstacleDispatch(op);
        if (op.project === false) {
          this.pendingObstacleFinalize = true;
        } else {
          this.finalizeObstacleUnlocked();
        }
        break;
      }

      case 'clear-obstacles': {
        this.pendingObstacleFinalize = false;
        this.solidCpu.fill(0);
        this.solidCount = 0;
        {
          const encoder = this.gpu.device.createCommandEncoder({ label: 'op:clear-obstacles' });
          this.grid.solid.clear(encoder);
          this.gpu.device.queue.submit([encoder.finish()]);
        }
        this.syncRegionsSync(false);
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
        const applyPaletteDefaults: boolean | ExplicitPaletteFlags =
          op.keepPalette !== undefined
            ? !op.keepPalette
            : {
                pigments: !preservePaletteOnPreset.pigments,
                paperColor: !preservePaletteOnPreset.paperColor,
                numColors: !preservePaletteOnPreset.numColors,
              };
        await this.loadPresetUnlocked(
          op.name,
          record,
          !op.keepBoundaries,
          !keepBuoyancy,
          applyPaletteDefaults,
        );
        return;
      }
    }

    if (record) {
      if (op.type === 'step') {
        this.recordStep(Math.floor(op.count), op.dt ?? this.config.dt);
      } else {
        const logged = structuredClone(loggedOverride ?? op);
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
      let explicitPalette: ExplicitPaletteFlags = { ...NO_EXPLICIT_PALETTE };
      for (const op of ops) {
        const preserveBuoyancy = op.type === 'preset' && explicitBuoyancy;
        const preservePalette = op.type === 'preset' ? explicitPalette : NO_EXPLICIT_PALETTE;
        await this.applyOpUnlocked(op, true, preserveBuoyancy, preservePalette);
        explicitBuoyancy = this.nextExplicitBuoyancy(explicitBuoyancy, op);
        explicitPalette = this.nextExplicitPalette(explicitPalette, op);
      }
      if (this.pendingObstacleFinalize) {
        this.finalizeObstacleUnlocked();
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
    this.uiPreviewOccupiedMask = mapStats.occupiedMask;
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

  destroy(): void {
    this.destroyed = true;
    this.pendingInteractiveOps.length = 0;
    this.metricsCollector.destroy();
    this.solver.destroy();
    this.dropSystem.destroy();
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
