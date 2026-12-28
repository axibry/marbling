export const VALID_BOUNDARY_MODES = ['periodic', 'walled', 'inflow'] as const;
export type BoundaryMode = (typeof VALID_BOUNDARY_MODES)[number];

export const VALID_VIEW_MODES = [
  'dye',
  'velocity',
  'vorticity',
  'pressure',
  'divergence',
  'displacement',
] as const;
export type ViewMode = (typeof VALID_VIEW_MODES)[number];

export type ToolMode = 'stir' | 'dye' | 'obstacle';

export const VALID_PRESETS = [
  'swirl',
  'vortex-pair',
  'shear-jet',
  'channel-obstacle',
  'rayleigh-taylor',
] as const;
export type PresetName = (typeof VALID_PRESETS)[number];

export const VALID_WALL_SLIP_MODES = ['free-slip', 'no-slip'] as const;
export type WallSlipMode = (typeof VALID_WALL_SLIP_MODES)[number];

export const VALID_ADVECTION_MODES = ['semi-lagrangian', 'lfm'] as const;
export type AdvectionMode = (typeof VALID_ADVECTION_MODES)[number];

export const VALID_SIM_RES = [64, 128, 256, 512, 1024] as const;
export type SimRes = (typeof VALID_SIM_RES)[number];

export const VALID_INK_RES = [64, 128, 256, 512, 1024, 2048] as const;
export type InkRes = (typeof VALID_INK_RES)[number];

export function isValidSimRes(value: unknown): value is SimRes {
  return typeof value === 'number' && (VALID_SIM_RES as readonly number[]).includes(value);
}

export function isValidInkRes(value: unknown): value is InkRes {
  return typeof value === 'number' && (VALID_INK_RES as readonly number[]).includes(value);
}

export function isValidBoundaryMode(value: unknown): value is BoundaryMode {
  return typeof value === 'string' && (VALID_BOUNDARY_MODES as readonly string[]).includes(value);
}

export function isValidViewMode(value: unknown): value is ViewMode {
  return typeof value === 'string' && (VALID_VIEW_MODES as readonly string[]).includes(value);
}

export function isValidPreset(value: unknown): value is PresetName {
  return typeof value === 'string' && (VALID_PRESETS as readonly string[]).includes(value);
}

export function isValidWallSlipMode(value: unknown): value is WallSlipMode {
  return typeof value === 'string' && (VALID_WALL_SLIP_MODES as readonly string[]).includes(value);
}

export function isValidAdvectionMode(value: unknown): value is AdvectionMode {
  return typeof value === 'string' && (VALID_ADVECTION_MODES as readonly string[]).includes(value);
}

export function getDefaultBoundaryModes(preset: PresetName): {
  bcX: BoundaryMode;
  bcY: BoundaryMode;
} {
  if (preset === 'channel-obstacle') {
    return { bcX: 'inflow', bcY: 'walled' };
  }
  if (preset === 'shear-jet' || preset === 'rayleigh-taylor') {
    return { bcX: 'periodic', bcY: 'walled' };
  }
  return { bcX: 'periodic', bcY: 'periodic' };
}

export function getDefaultPresetBuoyancy(preset: PresetName): number {
  return preset === 'rayleigh-taylor' ? 1.8 : 0.0;
}

/**
 * Resolution- and speed-aware f32 physical divergence target:
 * In the unscaled discrete Poisson system, |p| = O(N * U), so f32 pressure
 * cancellation in (p[i] - p[i-1]) introduces O(N * U * eps) cell-flux rounding
 * and O(N^2 * U * eps) physical |div u| = |d_cell| * N rounding error.
 */
export function defaultMaxDivergenceLimit(simRes: number, maxSpeed = 1): number {
  const speedScale = Number.isFinite(maxSpeed) ? Math.max(1, maxSpeed) : 1;
  return Math.max(1e-4, simRes * simRes * 1.5e-8 * speedScale);
}

/**
 * Optimal Red-Black SOR over-relaxation parameter omega and sweep count for
 * (I - alpha * Laplacian) u = rhs, where alpha = viscosity * dt * N^2.
 * Uses the exact Jacobi spectral-radius bound rho_J = 4*alpha / (1 + 4*alpha),
 * guaranteeing unconditional convergence across all resolutions and BCs.
 */
export function computeViscositySorParams(alpha: number): { omega: number; iters: number } {
  if (!Number.isFinite(alpha) || alpha <= 1e-9) {
    return { omega: 1.0, iters: 6 };
  }
  const rhoJ = (4 * alpha) / (1 + 4 * alpha);
  const omega = Math.min(1.92, 2.0 / (1.0 + Math.sqrt(Math.max(1e-12, 1.0 - rhoJ * rhoJ))));
  const r = Math.max(omega - 1.0, 1e-4);
  const iters = Math.max(6, Math.min(48, Math.ceil(5.5 / -Math.log(r))));
  return { omega, iters };
}

export interface SimConfig {
  simRes: SimRes;
  inkRes: InkRes;
  advectionMode: AdvectionMode;
  lfmWindow: number;
  reinitThreshold: number;
  localReinit: boolean;
  buoyancy: number;
  dt: number;
  damping: number;
  viscosity: number;
  bcX: BoundaryMode;
  bcY: BoundaryMode;
  wallSlip: WallSlipMode;
  inflowSpeed: number;
  mgpcgIters: number;
  mgPreSmooth: number;
  mgPostSmooth: number;
  mgCoarseIters: number;
  viewMode: ViewMode;
  viewGain: number;
  tiledPreview: boolean;
  brushRadius: number;
  stirStrength: number;
  dyeColor: string;
  seed: number;
  preset: PresetName;
}

export const DEFAULT_SIM_CONFIG: SimConfig = {
  simRes: 256,
  inkRes: 1024,
  advectionMode: 'lfm',
  lfmWindow: 8,
  reinitThreshold: 0.5,
  localReinit: true,
  buoyancy: 0.0,
  dt: 1 / 60,
  damping: 0.02,
  viscosity: 0.0,
  bcX: 'periodic',
  bcY: 'periodic',
  wallSlip: 'free-slip',
  inflowSpeed: 0.45,
  mgpcgIters: 10,
  mgPreSmooth: 2,
  mgPostSmooth: 2,
  mgCoarseIters: 20,
  viewMode: 'dye',
  viewGain: 1.0,
  tiledPreview: false,
  brushRadius: 0.06,
  stirStrength: 1.6,
  dyeColor: '#e85d75',
  seed: 42,
  preset: 'swirl',
};

export type RecipeOp =
  | {
      type: 'stir';
      x0: number;
      y0: number;
      x1: number;
      y1: number;
      radius: number;
      strength: number;
      /** When false, applies velocity impulse without running pressure projection (part of a coalesced batch). Defaults to true. */
      project?: boolean;
    }
  | {
      type: 'splat-dye';
      x: number;
      y: number;
      x1?: number;
      y1?: number;
      radius: number;
      color: [number, number, number];
    }
  | {
      type: 'set-obstacle';
      x: number;
      y: number;
      x1?: number;
      y1?: number;
      radius: number;
      solid: boolean;
      /** When false, stamps obstacle cells without refreshing inflow mask / projecting (part of a coalesced batch). Defaults to true. */
      project?: boolean;
    }
  | {
      type: 'clear-obstacles';
    }
  | {
      type: 'step';
      count: number;
      dt?: number;
    }
  | {
      type: 'config';
      patch: Partial<SimConfig>;
    }
  | {
      type: 'preset';
      name: PresetName;
      keepBoundaries?: boolean;
      keepBuoyancy?: boolean;
    };

export interface SimMetrics {
  step: number;
  simTime: number;
  simRes: number;
  inkRes: number;
  maxDivergence: number;
  /** Resolution-independent cell flux residual: maxDivergence / simRes. */
  maxCellDivergence: number;
  meanDivergence: number;
  maxSpeed: number;
  kineticEnergy: number;
  enstrophy: number;
  /** Max round-trip bidirectional ink map distortion ||psi(phi(x)) - x|| in sim-grid cells. */
  maxMapDistortion: number;
  /** Cumulative number of ink reinitialization events since preset load. */
  inkReinitCount: number;
  /** Number of 16x16 ink tiles reinitialized on the most recent reinitialization step. */
  lastReinitTiles: number;
  nanCount: number;
  fluidCells: number;
  lastStepMs: number;
  fps: number;
}

export type InspectableField = 'u' | 'v' | 'p' | 'div' | 'vort' | 'solid' | 'dye' | 'psi' | 'phi';

export interface FieldRect {
  x: number;
  y: number;
  width: number;
  height: number;
}

export function boundaryModeToInt(mode: BoundaryMode): number {
  switch (mode) {
    case 'periodic':
      return 0;
    case 'walled':
      return 1;
    case 'inflow':
      return 2;
  }
}

export function viewModeToInt(mode: ViewMode): number {
  switch (mode) {
    case 'dye':
      return 0;
    case 'velocity':
      return 1;
    case 'vorticity':
      return 2;
    case 'pressure':
      return 3;
    case 'divergence':
      return 4;
    case 'displacement':
      return 5;
  }
}

export function hexToRgbNormalized(hex: string): [number, number, number] {
  const clean = hex.replace('#', '').trim();
  if (clean.length === 3) {
    const r = parseInt(clean[0] + clean[0], 16) / 255;
    const g = parseInt(clean[1] + clean[1], 16) / 255;
    const b = parseInt(clean[2] + clean[2], 16) / 255;
    return [r, g, b];
  }
  const num = parseInt(clean.slice(0, 6), 16);
  if (Number.isNaN(num)) return [0.9, 0.35, 0.45];
  return [((num >> 16) & 255) / 255, ((num >> 8) & 255) / 255, (num & 255) / 255];
}
