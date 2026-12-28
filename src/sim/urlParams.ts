import {
  isValidAdvectionMode,
  isValidBoundaryMode,
  isValidInkRes,
  isValidPreset,
  isValidSimRes,
  isValidViewMode,
  isValidWallSlipMode,
  type BoundaryMode,
  type SimConfig,
} from './types';

export interface ParsedUrlState {
  configPatch: Partial<SimConfig>;
  bcOverride: { bcX?: BoundaryMode; bcY?: BoundaryMode };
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

export function parseUrlState(search: string): ParsedUrlState {
  const qs = new URLSearchParams(search.startsWith('?') ? search.slice(1) : search);
  const configPatch: Partial<SimConfig> = {};
  const bcOverride: { bcX?: BoundaryMode; bcY?: BoundaryMode } = {};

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
  if (reinitThreshold !== undefined && reinitThreshold > 0 && reinitThreshold <= 10) {
    configPatch.reinitThreshold = reinitThreshold;
  }

  const localReinit = parseBool(qs.get('localReinit'));
  if (localReinit !== undefined) {
    configPatch.localReinit = localReinit;
  }

  const buoyancy = parseNum(qs.get('buoyancy'));
  if (buoyancy !== undefined && buoyancy >= 0 && buoyancy <= 20) {
    configPatch.buoyancy = buoyancy;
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

  return { configPatch, bcOverride, steps, paused };
}
