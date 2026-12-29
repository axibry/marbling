import { OBSTACLE_ASPECT_MAX, OBSTACLE_ASPECT_MIN } from './obstacles';
import { VELOCITY_FIELD_MAX_STRENGTH } from './velocityField';
import {
  MAX_PIGMENTS,
  isValidAdvectionMode,
  isValidBoundaryMode,
  isValidCombMode,
  isValidCombPattern,
  isValidDropMode,
  isValidInkRes,
  isValidOpticalMode,
  isValidPreset,
  isValidSimRes,
  isValidVelocityBrushMode,
  isValidViewMode,
  isValidWallSlipMode,
  isValidWorkflow,
  type BoundaryMode,
  type SimConfig,
  type WorkflowName,
} from './types';

export interface ParsedUrlState {
  configPatch: Partial<SimConfig>;
  bcOverride: { bcX?: BoundaryMode; bcY?: BoundaryMode };
  workflow?: WorkflowName;
  steps: number;
  paused: boolean;
}

function parseBool(v: string | null): boolean | undefined {
  if (v === null) return undefined;
  if (v === '1' || v === 'true' || v === 'yes') return true;
  if (v === '0' || v === 'false' || v === 'no') return false;
  return undefined;
}

function parseNum(v: string | null): number | undefined {
  if (v === null) return undefined;
  const n = Number(v);
  return Number.isFinite(n) ? n : undefined;
}

function parseHexColor(v: string | null): string | undefined {
  if (!v) return undefined;
  const clean = v.startsWith('#') ? v.slice(1) : v;
  if (/^[0-9a-fA-F]{6}$/.test(clean) || /^[0-9a-fA-F]{3}$/.test(clean)) {
    return `#${clean.toLowerCase()}`;
  }
  return undefined;
}

export function parseUrlState(search: string): ParsedUrlState {
  const qs = new URLSearchParams(search.startsWith('?') ? search.slice(1) : search);
  const configPatch: Partial<SimConfig> = {};
  const bcOverride: { bcX?: BoundaryMode; bcY?: BoundaryMode } = {};

  const workflowRaw = qs.get('workflow');
  const workflow = isValidWorkflow(workflowRaw) ? workflowRaw : undefined;

  const simRes = parseNum(qs.get('simRes'));
  if (isValidSimRes(simRes)) {
    configPatch.simRes = simRes;
  }

  const inkRes = parseNum(qs.get('inkRes'));
  if (isValidInkRes(inkRes)) {
    configPatch.inkRes = inkRes;
  }

  const advection = qs.get('advection') ?? qs.get('advectionMode');
  if (isValidAdvectionMode(advection)) {
    configPatch.advectionMode = advection;
  }

  const lfmWindow = parseNum(qs.get('lfmWindow'));
  if (lfmWindow !== undefined && Number.isInteger(lfmWindow) && lfmWindow >= 1 && lfmWindow <= 16) {
    configPatch.lfmWindow = lfmWindow;
  }

  const reinitThreshold = parseNum(qs.get('reinitThreshold'));
  if (reinitThreshold !== undefined && reinitThreshold > 0) {
    configPatch.reinitThreshold = reinitThreshold;
  }

  const localReinit = parseBool(qs.get('localReinit'));
  if (localReinit !== undefined) {
    configPatch.localReinit = localReinit;
  }

  const buoyancy = parseNum(qs.get('buoyancy'));
  if (buoyancy !== undefined) {
    configPatch.buoyancy = buoyancy;
  }

  const shearJetStrength = parseNum(qs.get('shearJetStrength'));
  if (shearJetStrength !== undefined && shearJetStrength >= 0 && shearJetStrength <= 5) {
    configPatch.shearJetStrength = shearJetStrength;
  }

  const shearJetBands = parseNum(qs.get('shearJetBands'));
  if (shearJetBands !== undefined && Number.isInteger(shearJetBands) && shearJetBands >= 1 && shearJetBands <= 8) {
    configPatch.shearJetBands = shearJetBands;
  }

  const thicknessViscosity = parseNum(qs.get('thicknessViscosity'));
  if (thicknessViscosity !== undefined && thicknessViscosity >= 0 && thicknessViscosity <= 0.1) {
    configPatch.thicknessViscosity = thicknessViscosity;
  }

  const inkDiffusion = parseNum(qs.get('inkDiffusion'));
  if (inkDiffusion !== undefined && inkDiffusion >= 0 && inkDiffusion <= 0.05) {
    configPatch.inkDiffusion = inkDiffusion;
  }

  const obstacleAspect = parseNum(qs.get('obstacleAspect'));
  if (
    obstacleAspect !== undefined &&
    obstacleAspect >= OBSTACLE_ASPECT_MIN &&
    obstacleAspect <= OBSTACLE_ASPECT_MAX
  ) {
    configPatch.obstacleAspect = obstacleAspect;
  }

  const preset = qs.get('preset');
  if (isValidPreset(preset)) {
    configPatch.preset = preset;
  }

  const bcX = qs.get('bcX');
  if (isValidBoundaryMode(bcX)) {
    bcOverride.bcX = bcX;
  }

  const bcY = qs.get('bcY');
  if (isValidBoundaryMode(bcY)) {
    bcOverride.bcY = bcY;
  }

  const wallSlip = qs.get('wallSlip');
  if (isValidWallSlipMode(wallSlip)) {
    configPatch.wallSlip = wallSlip;
  }

  const view = qs.get('view') ?? qs.get('viewMode');
  if (isValidViewMode(view)) {
    configPatch.viewMode = view;
  }

  const optical = qs.get('optical') ?? qs.get('opticalMode');
  if (isValidOpticalMode(optical)) {
    configPatch.opticalMode = optical;
  }

  const dropMode = qs.get('dropMode');
  if (isValidDropMode(dropMode)) {
    configPatch.dropMode = dropMode;
  }

  const numDrops = parseNum(qs.get('numDrops'));
  if (numDrops !== undefined && Number.isInteger(numDrops) && numDrops >= 1 && numDrops <= 512) {
    configPatch.numDrops = numDrops;
  }

  const dropRadius = parseNum(qs.get('dropRadius'));
  if (dropRadius !== undefined && dropRadius > 0 && dropRadius <= 0.45) {
    configPatch.dropRadius = dropRadius;
  }

  const dropThickness = parseNum(qs.get('dropThickness'));
  if (dropThickness !== undefined && dropThickness > 0 && dropThickness <= 10) {
    configPatch.dropThickness = dropThickness;
  }

  const dropSurfactant = parseNum(qs.get('dropSurfactant'));
  if (dropSurfactant !== undefined && dropSurfactant >= 0 && dropSurfactant <= 10) {
    configPatch.dropSurfactant = dropSurfactant;
  }

  const surfacePressure = parseNum(qs.get('surfacePressure'));
  if (surfacePressure !== undefined && surfacePressure >= 0 && surfacePressure <= 20) {
    configPatch.surfacePressure = surfacePressure;
  }

  const numColors = parseNum(qs.get('numColors'));
  if (numColors !== undefined && Number.isInteger(numColors) && numColors >= 1 && numColors <= MAX_PIGMENTS) {
    configPatch.numColors = numColors;
  }

  const paperColor = parseHexColor(qs.get('paperColor'));
  if (paperColor !== undefined) {
    configPatch.paperColor = paperColor;
  }

  const combMode = qs.get('combMode');
  if (isValidCombMode(combMode)) {
    configPatch.combMode = combMode;
  }

  const combPattern = qs.get('combPattern');
  if (isValidCombPattern(combPattern)) {
    configPatch.combPattern = combPattern;
  }

  const combTines = parseNum(qs.get('combTines'));
  if (combTines !== undefined && Number.isInteger(combTines) && combTines >= 1 && combTines <= 64) {
    configPatch.combTines = combTines;
  }

  const combSpacing = parseNum(qs.get('combSpacing'));
  if (combSpacing !== undefined && combSpacing > 0 && combSpacing <= 0.5) {
    configPatch.combSpacing = combSpacing;
  }

  const combTineRadius = parseNum(qs.get('combTineRadius'));
  if (combTineRadius !== undefined && combTineRadius >= 0.001 && combTineRadius <= 0.2) {
    configPatch.combTineRadius = combTineRadius;
  }

  const combTineWidthScale = parseNum(qs.get('combTineWidthScale'));
  if (combTineWidthScale !== undefined && combTineWidthScale >= 0.1 && combTineWidthScale <= 5.0) {
    configPatch.combTineWidthScale = combTineWidthScale;
  }

  const combWakeStrength = parseNum(qs.get('combWakeStrength'));
  if (combWakeStrength !== undefined && combWakeStrength >= 0 && combWakeStrength <= 10) {
    configPatch.combWakeStrength = combWakeStrength;
  }

  const curlNoiseScale = parseNum(qs.get('curlNoiseScale'));
  if (curlNoiseScale !== undefined && curlNoiseScale >= 1 && curlNoiseScale <= 32) {
    configPatch.curlNoiseScale = curlNoiseScale;
  }

  const curlNoiseStrength = parseNum(qs.get('curlNoiseStrength'));
  if (curlNoiseStrength !== undefined && curlNoiseStrength >= 0 && curlNoiseStrength <= 10) {
    configPatch.curlNoiseStrength = curlNoiseStrength;
  }

  const velocityBrushMode = qs.get('velocityBrushMode');
  if (isValidVelocityBrushMode(velocityBrushMode)) {
    configPatch.velocityBrushMode = velocityBrushMode;
  }

  const velocityFieldStrength = parseNum(qs.get('velocityFieldStrength'));
  if (
    velocityFieldStrength !== undefined &&
    velocityFieldStrength > 0 &&
    velocityFieldStrength <= VELOCITY_FIELD_MAX_STRENGTH
  ) {
    configPatch.velocityFieldStrength = velocityFieldStrength;
  }

  const exportDpi = parseNum(qs.get('exportDpi'));
  if (exportDpi !== undefined && Number.isInteger(exportDpi) && exportDpi >= 72 && exportDpi <= 1200) {
    configPatch.exportDpi = exportDpi;
  }

  const seed = parseNum(qs.get('seed'));
  if (seed !== undefined) configPatch.seed = Math.floor(seed);

  const dt = parseNum(qs.get('dt'));
  if (dt !== undefined && dt > 0 && dt <= 0.1) configPatch.dt = dt;

  const damping = parseNum(qs.get('damping'));
  if (damping !== undefined && damping >= 0) configPatch.damping = damping;

  const viscosity = parseNum(qs.get('viscosity'));
  if (viscosity !== undefined && viscosity >= 0) configPatch.viscosity = viscosity;

  const inflowSpeed = parseNum(qs.get('inflowSpeed'));
  if (inflowSpeed !== undefined) configPatch.inflowSpeed = inflowSpeed;

  const mgpcgIters = parseNum(qs.get('mgpcgIters'));
  if (mgpcgIters !== undefined && mgpcgIters >= 0 && mgpcgIters <= 20) {
    configPatch.mgpcgIters = Math.floor(mgpcgIters);
  }

  const viewGain = parseNum(qs.get('viewGain'));
  if (viewGain !== undefined && viewGain > 0) configPatch.viewGain = viewGain;

  const tiled = parseBool(qs.get('tiled'));
  if (tiled !== undefined) configPatch.tiledPreview = tiled;

  const stepsRaw = parseNum(qs.get('steps'));
  const steps = stepsRaw !== undefined && stepsRaw > 0 ? Math.min(10000, Math.floor(stepsRaw)) : 0;
  const paused = parseBool(qs.get('paused')) ?? false;

  return { configPatch, bcOverride, workflow, steps, paused };
}
