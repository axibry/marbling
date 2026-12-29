import {
  OBSTACLE_ASPECT_MAX,
  OBSTACLE_ASPECT_MIN,
  OBSTACLE_RADIUS_MAX,
  OBSTACLE_RADIUS_MIN,
} from './obstacles';
import {
  VELOCITY_FIELD_MAX_RES,
  VELOCITY_FIELD_MAX_STRENGTH,
  VELOCITY_FIELD_MIN_RES,
  isValidVelocityBrushMode,
  isValidVelocityFieldBlend,
  VALID_VELOCITY_BRUSH_MODES,
  VALID_VELOCITY_FIELD_BLENDS,
  type VelocityFieldSpec,
} from './velocityField';
import {
  DEFAULT_SIM_CONFIG,
  MAX_LFM_WINDOW,
  MAX_OBSTACLES,
  MAX_PIGMENTS,
  VALID_ADVECTION_MODES,
  VALID_BOUNDARY_MODES,
  VALID_COMB_MODES,
  VALID_COMB_PATTERNS,
  VALID_DROP_MODES,
  VALID_INK_RES,
  VALID_OBSTACLE_SHAPES,
  VALID_OPTICAL_MODES,
  VALID_PRESETS,
  VALID_SIM_RES,
  VALID_VIEW_MODES,
  VALID_WALL_SLIP_MODES,
  VALID_WORKFLOWS,
  isValidAdvectionMode,
  isValidBoundaryMode,
  isValidCombMode,
  isValidCombPattern,
  isValidDropMode,
  isValidHexColor,
  isValidInkRes,
  isValidObstacleShape,
  isValidOpticalMode,
  isValidPreset,
  isValidSimRes,
  isValidViewMode,
  isValidWallSlipMode,
  isValidWorkflow,
  type CombPass,
  type PigmentSpec,
  type RecipeOp,
  type SimConfig,
} from './types';

export const KNOWN_CONFIG_KEYS = new Set<string>(Object.keys(DEFAULT_SIM_CONFIG));

export function assertFiniteNumber(val: unknown, name: string): number {
  if (typeof val !== 'number' || !Number.isFinite(val)) {
    throw new Error(`Invalid ${name} "${String(val)}". Expected a finite number.`);
  }
  return val;
}

export function validatePigmentsArray(pigments: unknown, label = 'pigments'): void {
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

export function validateObstacle(obs: unknown, label: string): void {
  if (!obs || typeof obs !== 'object' || Array.isArray(obs)) {
    throw new Error(`Invalid ${label}: expected an obstacle object.`);
  }
  const o = obs as Record<string, unknown>;
  if (!isValidObstacleShape(o.shape)) {
    throw new Error(
      `Invalid ${label}.shape "${String(o.shape)}". Expected one of: ${VALID_OBSTACLE_SHAPES.join(', ')}`,
    );
  }
  assertFiniteNumber(o.x, `${label}.x`);
  assertFiniteNumber(o.y, `${label}.y`);
  const r = assertFiniteNumber(o.radius, `${label}.radius`);
  if (r < OBSTACLE_RADIUS_MIN || r > OBSTACLE_RADIUS_MAX) {
    throw new Error(
      `Invalid ${label}.radius "${r}". Expected a number in [${OBSTACLE_RADIUS_MIN}, ${OBSTACLE_RADIUS_MAX}].`,
    );
  }
  if (o.aspect !== undefined) {
    const a = assertFiniteNumber(o.aspect, `${label}.aspect`);
    if (a < OBSTACLE_ASPECT_MIN || a > OBSTACLE_ASPECT_MAX) {
      throw new Error(
        `Invalid ${label}.aspect "${a}". Expected a number in [${OBSTACLE_ASPECT_MIN}, ${OBSTACLE_ASPECT_MAX}].`,
      );
    }
  }
  if (o.angle !== undefined) {
    assertFiniteNumber(o.angle, `${label}.angle`);
  }
}

export function validateConfigPatch(patch: Partial<SimConfig>): void {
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
  if (
    'shearJetStrength' in raw &&
    (typeof patch.shearJetStrength !== 'number' ||
      !Number.isFinite(patch.shearJetStrength) ||
      patch.shearJetStrength < 0 ||
      patch.shearJetStrength > 5)
  ) {
    throw new Error(`Invalid shearJetStrength "${String(patch.shearJetStrength)}". Expected a number in [0, 5].`);
  }
  if (
    'shearJetBands' in raw &&
    (!Number.isInteger(patch.shearJetBands) ||
      (patch.shearJetBands as number) < 1 ||
      (patch.shearJetBands as number) > 8)
  ) {
    throw new Error(`Invalid shearJetBands "${String(patch.shearJetBands)}". Expected an integer in [1, 8].`);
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
  if (
    'thicknessViscosity' in raw &&
    (typeof patch.thicknessViscosity !== 'number' ||
      !Number.isFinite(patch.thicknessViscosity) ||
      patch.thicknessViscosity < 0 ||
      patch.thicknessViscosity > 0.1)
  ) {
    throw new Error(
      `Invalid thicknessViscosity "${String(patch.thicknessViscosity)}". Expected a number in [0, 0.1].`,
    );
  }
  if (
    'inkDiffusion' in raw &&
    (typeof patch.inkDiffusion !== 'number' ||
      !Number.isFinite(patch.inkDiffusion) ||
      patch.inkDiffusion < 0 ||
      patch.inkDiffusion > 0.05)
  ) {
    throw new Error(`Invalid inkDiffusion "${String(patch.inkDiffusion)}". Expected a number in [0, 0.05].`);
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
  if ('obstacleShape' in raw && !isValidObstacleShape(patch.obstacleShape)) {
    throw new Error(
      `Invalid obstacleShape "${String(patch.obstacleShape)}". Expected one of: ${VALID_OBSTACLE_SHAPES.join(', ')}`,
    );
  }
  if (
    'obstacleAngle' in raw &&
    (typeof patch.obstacleAngle !== 'number' || !Number.isFinite(patch.obstacleAngle))
  ) {
    throw new Error(`Invalid obstacleAngle "${String(patch.obstacleAngle)}". Expected a finite number.`);
  }
  if (
    'obstacleAspect' in raw &&
    (typeof patch.obstacleAspect !== 'number' ||
      !Number.isFinite(patch.obstacleAspect) ||
      patch.obstacleAspect < OBSTACLE_ASPECT_MIN ||
      patch.obstacleAspect > OBSTACLE_ASPECT_MAX)
  ) {
    throw new Error(
      `Invalid obstacleAspect "${String(patch.obstacleAspect)}". Expected a number in [${OBSTACLE_ASPECT_MIN}, ${OBSTACLE_ASPECT_MAX}].`,
    );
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
  if ('combMode' in raw && !isValidCombMode(patch.combMode)) {
    throw new Error(
      `Invalid combMode "${String(patch.combMode)}". Expected one of: ${VALID_COMB_MODES.join(', ')}`,
    );
  }
  if (
    'combTines' in raw &&
    (!Number.isInteger(patch.combTines) || (patch.combTines as number) < 1 || (patch.combTines as number) > 64)
  ) {
    throw new Error(`Invalid combTines "${String(patch.combTines)}". Expected an integer in [1, 64].`);
  }
  if (
    'combSpacing' in raw &&
    (typeof patch.combSpacing !== 'number' ||
      !Number.isFinite(patch.combSpacing) ||
      patch.combSpacing <= 0 ||
      patch.combSpacing > 0.5)
  ) {
    throw new Error(`Invalid combSpacing "${String(patch.combSpacing)}". Expected a number in (0, 0.5].`);
  }
  if (
    'combTineRadius' in raw &&
    (typeof patch.combTineRadius !== 'number' ||
      !Number.isFinite(patch.combTineRadius) ||
      patch.combTineRadius < 0.001 ||
      patch.combTineRadius > 0.2)
  ) {
    throw new Error(`Invalid combTineRadius "${String(patch.combTineRadius)}". Expected a number in [0.001, 0.2].`);
  }
  if (
    'combTineWidthScale' in raw &&
    (typeof patch.combTineWidthScale !== 'number' ||
      !Number.isFinite(patch.combTineWidthScale) ||
      patch.combTineWidthScale < 0.1 ||
      patch.combTineWidthScale > 5.0)
  ) {
    throw new Error(`Invalid combTineWidthScale "${String(patch.combTineWidthScale)}". Expected a number in [0.1, 5.0].`);
  }
  if (
    'combWakeStrength' in raw &&
    (typeof patch.combWakeStrength !== 'number' ||
      !Number.isFinite(patch.combWakeStrength) ||
      patch.combWakeStrength < 0 ||
      patch.combWakeStrength > 10)
  ) {
    throw new Error(`Invalid combWakeStrength "${String(patch.combWakeStrength)}". Expected a number in [0, 10].`);
  }
  if ('combPattern' in raw && !isValidCombPattern(patch.combPattern)) {
    throw new Error(
      `Invalid combPattern "${String(patch.combPattern)}". Expected one of: ${VALID_COMB_PATTERNS.join(', ')}`,
    );
  }
  if (
    'curlNoiseStrength' in raw &&
    (typeof patch.curlNoiseStrength !== 'number' ||
      !Number.isFinite(patch.curlNoiseStrength) ||
      patch.curlNoiseStrength < 0 ||
      patch.curlNoiseStrength > 10)
  ) {
    throw new Error(`Invalid curlNoiseStrength "${String(patch.curlNoiseStrength)}". Expected a number in [0, 10].`);
  }
  if (
    'curlNoiseScale' in raw &&
    (typeof patch.curlNoiseScale !== 'number' ||
      !Number.isFinite(patch.curlNoiseScale) ||
      patch.curlNoiseScale < 1 ||
      patch.curlNoiseScale > 32)
  ) {
    throw new Error(`Invalid curlNoiseScale "${String(patch.curlNoiseScale)}". Expected a number in [1, 32].`);
  }
  if ('velocityBrushMode' in raw && !isValidVelocityBrushMode(patch.velocityBrushMode)) {
    throw new Error(
      `Invalid velocityBrushMode "${String(patch.velocityBrushMode)}". Expected one of: ${VALID_VELOCITY_BRUSH_MODES.join(', ')}`,
    );
  }
  if (
    'velocityFieldStrength' in raw &&
    (typeof patch.velocityFieldStrength !== 'number' ||
      !Number.isFinite(patch.velocityFieldStrength) ||
      patch.velocityFieldStrength <= 0 ||
      patch.velocityFieldStrength > VELOCITY_FIELD_MAX_STRENGTH)
  ) {
    throw new Error(
      `Invalid velocityFieldStrength "${String(patch.velocityFieldStrength)}". Expected a number in (0, ${VELOCITY_FIELD_MAX_STRENGTH}].`,
    );
  }
  if (
    'exportDpi' in raw &&
    (!Number.isInteger(patch.exportDpi) || (patch.exportDpi as number) < 72 || (patch.exportDpi as number) > 1200)
  ) {
    throw new Error(`Invalid exportDpi "${String(patch.exportDpi)}". Expected an integer in [72, 1200].`);
  }
}

const WORKFLOW_DISALLOWED_OVERRIDE_KEYS = new Set(['simRes', 'inkRes', 'preset', 'seed']);

/**
 * Validates setup-time workflow overrides. Accepts any valid `SimConfig` field except
 * resolution/preset/seed keys (`simRes`, `inkRes`, `preset`, `seed`) which workflows preserve
 * or receive via `workflow.seed`.
 */
export function validateWorkflowOverrides(overrides: unknown): void {
  validateConfigPatch(overrides as Partial<SimConfig>);
  const raw = overrides as Record<string, unknown>;
  for (const key of Object.keys(raw)) {
    if (WORKFLOW_DISALLOWED_OVERRIDE_KEYS.has(key)) {
      throw new Error(
        `Invalid workflow.overrides key "${key}": workflows preserve caller resolution and choose their own preset/seed.`,
      );
    }
  }
}

export function validateCombPass(pass: unknown, label = 'comb-pass.pass'): void {
  if (!pass || typeof pass !== 'object' || Array.isArray(pass)) {
    throw new Error(`Invalid ${label}: expected a CombPass object.`);
  }
  const p = pass as Partial<CombPass>;
  if (!Array.isArray(p.strokes) || p.strokes.length === 0) {
    throw new Error(`Invalid ${label}.strokes: expected a non-empty array of strokes.`);
  }
  if (p.strokes.length > 512) {
    throw new Error(`Invalid ${label}.strokes length (${p.strokes.length}). Maximum allowed is 512.`);
  }
  if (p.mode !== undefined && !isValidCombMode(p.mode)) {
    throw new Error(`Invalid ${label}.mode "${String(p.mode)}". Expected one of: ${VALID_COMB_MODES.join(', ')}`);
  }
  if (p.speed !== undefined) {
    const sp = assertFiniteNumber(p.speed, `${label}.speed`);
    if (sp <= 0) throw new Error(`Invalid ${label}.speed "${sp}". Expected a positive finite number.`);
  }
  if (p.label !== undefined && typeof p.label !== 'string') {
    throw new Error(`Invalid ${label}.label "${String(p.label)}". Expected a string.`);
  }
  let totalPoints = 0;
  for (let i = 0; i < p.strokes.length; i++) {
    const s = p.strokes[i] as unknown as Record<string, unknown> | null;
    if (!s || typeof s !== 'object' || Array.isArray(s)) {
      throw new Error(`Invalid ${label}.strokes[${i}]: expected a CombStroke object.`);
    }
    if (!Array.isArray(s.points) || s.points.length < 2) {
      throw new Error(`Invalid ${label}.strokes[${i}].points: expected at least 2 [x, y] points.`);
    }
    if (s.points.length > 8192) {
      throw new Error(`Invalid ${label}.strokes[${i}].points length (${s.points.length}). Maximum allowed is 8192.`);
    }
    totalPoints += s.points.length;
    if (totalPoints > 65536) {
      throw new Error(`Invalid ${label} total vertex count (${totalPoints}). Maximum allowed per pass is 65536.`);
    }
    for (let j = 0; j < s.points.length; j++) {
      const pt = s.points[j];
      if (!Array.isArray(pt) || pt.length !== 2) {
        throw new Error(`Invalid ${label}.strokes[${i}].points[${j}]: expected [x, y] tuple.`);
      }
      assertFiniteNumber(pt[0], `${label}.strokes[${i}].points[${j}][0]`);
      assertFiniteNumber(pt[1], `${label}.strokes[${i}].points[${j}][1]`);
    }
    const r = assertFiniteNumber(s.radius, `${label}.strokes[${i}].radius`);
    if (r <= 0 || r > 0.25) {
      throw new Error(`Invalid ${label}.strokes[${i}].radius "${r}". Expected a number in (0, 0.25].`);
    }
    if (s.speed !== undefined) {
      const sp = assertFiniteNumber(s.speed, `${label}.strokes[${i}].speed`);
      if (sp <= 0) throw new Error(`Invalid ${label}.strokes[${i}].speed "${sp}". Expected a positive number.`);
    }
    if (s.infinite !== undefined && typeof s.infinite !== 'boolean') {
      throw new Error(`Invalid ${label}.strokes[${i}].infinite "${String(s.infinite)}". Expected a boolean.`);
    }
  }
}

export const MAX_RECIPE_STEP_COUNT = 50_000;

function assertOptionalStrokeId(strokeId: unknown, label: string): void {
  if (strokeId !== undefined && (!Number.isInteger(strokeId) || (strokeId as number) < 1)) {
    throw new Error(`Invalid ${label}.strokeId "${String(strokeId)}". Expected a positive integer.`);
  }
}

export function validateRecipeOp(op: RecipeOp): void {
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
      assertOptionalStrokeId(op.strokeId, 'stir');
      return;
    }
    case 'splat-dye': {
      assertFiniteNumber(op.x, 'splat-dye.x');
      assertFiniteNumber(op.y, 'splat-dye.y');
      if (op.x1 !== undefined) assertFiniteNumber(op.x1, 'splat-dye.x1');
      if (op.y1 !== undefined) assertFiniteNumber(op.y1, 'splat-dye.y1');
      const r = assertFiniteNumber(op.radius, 'splat-dye.radius');
      if (r <= 0) throw new Error(`Invalid splat-dye.radius "${r}". Expected a positive number.`);
      if ('color' in op && (op as Record<string, unknown>).color !== undefined) {
        throw new Error('Invalid splat-dye.color: splat-dye uses 8-pigment slot indices (pigment: 0..7), not raw RGB arrays.');
      }
      if (op.pigment !== undefined) {
        if (!Number.isInteger(op.pigment) || op.pigment < 0 || op.pigment >= MAX_PIGMENTS) {
          throw new Error(
            `Invalid splat-dye.pigment "${String(op.pigment)}". Expected an integer in [0, ${MAX_PIGMENTS - 1}].`,
          );
        }
      }
      if (op.thickness !== undefined) {
        const th = assertFiniteNumber(op.thickness, 'splat-dye.thickness');
        if (th <= 0) throw new Error(`Invalid splat-dye.thickness "${th}". Expected a positive number.`);
      }
      assertOptionalStrokeId(op.strokeId, 'splat-dye');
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
      assertOptionalStrokeId(op.strokeId, 'drop');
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
    case 'comb-pass': {
      validateCombPass(op.pass, 'comb-pass.pass');
      if (op.mode !== undefined && !isValidCombMode(op.mode)) {
        throw new Error(`Invalid comb-pass.mode "${String(op.mode)}". Expected one of: ${VALID_COMB_MODES.join(', ')}`);
      }
      return;
    }
    case 'comb-pattern': {
      if (!isValidCombPattern(op.name)) {
        throw new Error(
          `Invalid comb-pattern.name "${String(op.name)}". Expected one of: ${VALID_COMB_PATTERNS.join(', ')}`,
        );
      }
      if (op.mode !== undefined && !isValidCombMode(op.mode)) {
        throw new Error(`Invalid comb-pattern.mode "${String(op.mode)}". Expected one of: ${VALID_COMB_MODES.join(', ')}`);
      }
      if (op.tineWidthScale !== undefined) {
        const s = assertFiniteNumber(op.tineWidthScale, 'comb-pattern.tineWidthScale');
        if (s < 0.1 || s > 5.0) {
          throw new Error(`Invalid comb-pattern.tineWidthScale "${s}". Expected a number in [0.1, 5.0].`);
        }
      }
      return;
    }
    case 'curl-noise': {
      if (op.strength !== undefined) {
        const st = assertFiniteNumber(op.strength, 'curl-noise.strength');
        if (st < 0 || st > 10) {
          throw new Error(`Invalid curl-noise.strength "${st}". Expected a number in [0, 10].`);
        }
      }
      if (op.scale !== undefined) {
        const sc = assertFiniteNumber(op.scale, 'curl-noise.scale');
        if (sc < 1 || sc > 32) {
          throw new Error(`Invalid curl-noise.scale "${sc}". Expected a number in [1, 32].`);
        }
      }
      if (op.seed !== undefined) {
        assertFiniteNumber(op.seed, 'curl-noise.seed');
      }
      if (op.steps !== undefined) {
        const steps = assertFiniteNumber(op.steps, 'curl-noise.steps');
        if (!Number.isInteger(steps) || steps < 0 || steps > 200) {
          throw new Error(`Invalid curl-noise.steps "${steps}". Expected an integer in [0, 200].`);
        }
      }
      return;
    }
    case 'velocity-brush': {
      assertFiniteNumber(op.x0, 'velocity-brush.x0');
      assertFiniteNumber(op.y0, 'velocity-brush.y0');
      assertFiniteNumber(op.x1, 'velocity-brush.x1');
      assertFiniteNumber(op.y1, 'velocity-brush.y1');
      const r = assertFiniteNumber(op.radius, 'velocity-brush.radius');
      if (r <= 0 || r > 0.5) {
        throw new Error(`Invalid velocity-brush.radius "${r}". Expected a number in (0, 0.5].`);
      }
      const st = assertFiniteNumber(op.strength, 'velocity-brush.strength');
      if (Math.abs(st) > VELOCITY_FIELD_MAX_STRENGTH) {
        throw new Error(
          `Invalid velocity-brush.strength "${st}". Expected |strength| <= ${VELOCITY_FIELD_MAX_STRENGTH}.`,
        );
      }
      if (!isValidVelocityBrushMode(op.mode)) {
        throw new Error(
          `Invalid velocity-brush.mode "${String(op.mode)}". Expected one of: ${VALID_VELOCITY_BRUSH_MODES.join(', ')}`,
        );
      }
      if (op.project !== undefined && typeof op.project !== 'boolean') {
        throw new Error(`Invalid velocity-brush.project "${String(op.project)}". Expected a boolean.`);
      }
      assertOptionalStrokeId(op.strokeId, 'velocity-brush');
      return;
    }
    case 'apply-velocity-field': {
      const f = op.field as Partial<VelocityFieldSpec> | null;
      if (!f || typeof f !== 'object' || Array.isArray(f)) {
        throw new Error('Invalid apply-velocity-field.field: expected a VelocityFieldSpec object.');
      }
      if (
        !Number.isInteger(f.width) ||
        (f.width as number) < VELOCITY_FIELD_MIN_RES ||
        (f.width as number) > VELOCITY_FIELD_MAX_RES
      ) {
        throw new Error(
          `Invalid apply-velocity-field.field.width "${String(f.width)}". Expected an integer in [${VELOCITY_FIELD_MIN_RES}, ${VELOCITY_FIELD_MAX_RES}].`,
        );
      }
      if (
        !Number.isInteger(f.height) ||
        (f.height as number) < VELOCITY_FIELD_MIN_RES ||
        (f.height as number) > VELOCITY_FIELD_MAX_RES
      ) {
        throw new Error(
          `Invalid apply-velocity-field.field.height "${String(f.height)}". Expected an integer in [${VELOCITY_FIELD_MIN_RES}, ${VELOCITY_FIELD_MAX_RES}].`,
        );
      }
      const expectedLen = (f.width as number) * (f.height as number) * 2;
      if (!Array.isArray(f.vectors) || f.vectors.length !== expectedLen) {
        throw new Error(
          `Invalid apply-velocity-field.field.vectors length (${Array.isArray(f.vectors) ? f.vectors.length : typeof f.vectors}). Expected ${expectedLen}.`,
        );
      }
      for (let i = 0; i < f.vectors.length; i++) {
        const v = assertFiniteNumber(f.vectors[i], `apply-velocity-field.field.vectors[${i}]`);
        if (Math.abs(v) > 100) {
          throw new Error(
            `Invalid apply-velocity-field.field.vectors[${i}] "${v}". Expected |v| <= 100.`,
          );
        }
      }
      if (f.strength !== undefined) {
        const st = assertFiniteNumber(f.strength, 'apply-velocity-field.field.strength');
        if (st <= 0 || st > VELOCITY_FIELD_MAX_STRENGTH) {
          throw new Error(
            `Invalid apply-velocity-field.field.strength "${st}". Expected a number in (0, ${VELOCITY_FIELD_MAX_STRENGTH}].`,
          );
        }
      }
      if (f.blend !== undefined && !isValidVelocityFieldBlend(f.blend)) {
        throw new Error(
          `Invalid apply-velocity-field.field.blend "${String(f.blend)}". Expected one of: ${VALID_VELOCITY_FIELD_BLENDS.join(', ')}`,
        );
      }
      if (f.label !== undefined && typeof f.label !== 'string') {
        throw new Error(
          `Invalid apply-velocity-field.field.label "${String(f.label)}". Expected a string.`,
        );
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
    case 'add-obstacle': {
      validateObstacle(op.obstacle, 'add-obstacle.obstacle');
      return;
    }
    case 'set-obstacles': {
      if (!Array.isArray(op.obstacles)) {
        throw new Error('Invalid set-obstacles.obstacles: expected an array of ParametricObstacle entries.');
      }
      if (op.obstacles.length > MAX_OBSTACLES) {
        throw new Error(
          `Invalid set-obstacles.obstacles length (${op.obstacles.length}). Maximum allowed is ${MAX_OBSTACLES}.`,
        );
      }
      for (let i = 0; i < op.obstacles.length; i++) {
        validateObstacle(op.obstacles[i], `set-obstacles.obstacles[${i}]`);
      }
      return;
    }
    case 'clear-obstacles':
      return;
    case 'step': {
      const c = assertFiniteNumber(op.count, 'step.count');
      if (c < 0) throw new Error(`Invalid step count "${c}". Expected a non-negative finite number.`);
      if (c > MAX_RECIPE_STEP_COUNT) {
        throw new Error(
          `Invalid step count "${c}". Maximum allowed is ${MAX_RECIPE_STEP_COUNT}.`,
        );
      }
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
      if (op.keepTurbulence !== undefined && typeof op.keepTurbulence !== 'boolean') {
        throw new Error(`Invalid preset.keepTurbulence "${String(op.keepTurbulence)}". Expected a boolean.`);
      }
      return;
    case 'workflow':
      if (!isValidWorkflow(op.name)) {
        throw new Error(`Invalid workflow.name "${String(op.name)}". Expected one of: ${VALID_WORKFLOWS.join(', ')}`);
      }
      if (op.seed !== undefined) {
        assertFiniteNumber(op.seed, 'workflow.seed');
      }
      if (op.overrides !== undefined) {
        validateWorkflowOverrides(op.overrides);
      }
      return;
    default: {
      const badType = (op as { type?: unknown }).type;
      throw new Error(`Unknown recipe op type: "${String(badType)}"`);
    }
  }
}

/**
 * Parses and strictly validates a JSON recipe string (array of canonical `RecipeOp` entries)
 * before any simulation state is mutated.
 */
export function parseRecipeJson(jsonText: string): RecipeOp[] {
  if (typeof jsonText !== 'string' || !jsonText.trim()) {
    throw new Error('Invalid recipe JSON: input is empty.');
  }
  let parsed: unknown;
  try {
    parsed = JSON.parse(jsonText);
  } catch (err) {
    throw new Error(
      `Invalid recipe JSON: ${err instanceof Error ? err.message : String(err)}`,
    );
  }
  if (!Array.isArray(parsed)) {
    throw new Error('Invalid recipe JSON: expected a JSON array of recipe ops.');
  }
  if (parsed.length === 0) {
    throw new Error('Invalid recipe JSON: recipe array is empty.');
  }
  for (const op of parsed) {
    validateRecipeOp(op as RecipeOp);
  }
  return parsed as RecipeOp[];
}
