export const VALID_BOUNDARY_MODES = ['periodic', 'walled', 'inflow'] as const;
export type BoundaryMode = (typeof VALID_BOUNDARY_MODES)[number];

export const VALID_VIEW_MODES = ['dye', 'velocity', 'vorticity', 'pressure', 'divergence'] as const;
export type ViewMode = (typeof VALID_VIEW_MODES)[number];

export type ToolMode = 'stir' | 'dye' | 'obstacle';

export const VALID_PRESETS = ['swirl', 'vortex-pair', 'shear-jet', 'channel-obstacle'] as const;
export type PresetName = (typeof VALID_PRESETS)[number];

export const VALID_WALL_SLIP_MODES = ['free-slip', 'no-slip'] as const;
export type WallSlipMode = (typeof VALID_WALL_SLIP_MODES)[number];

export const VALID_SIM_RES = [64, 128, 256, 512, 1024] as const;
export type SimRes = (typeof VALID_SIM_RES)[number];

export function isValidSimRes(value: unknown): value is SimRes {
  return typeof value === 'number' && (VALID_SIM_RES as readonly number[]).includes(value);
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

export function getDefaultBoundaryModes(preset: PresetName): {
  bcX: BoundaryMode;
  bcY: BoundaryMode;
} {
  if (preset === 'channel-obstacle') {
    return { bcX: 'inflow', bcY: 'walled' };
  }
  if (preset === 'shear-jet') {
    return { bcX: 'periodic', bcY: 'walled' };
  }
  return { bcX: 'periodic', bcY: 'periodic' };
}

/**
 * Resolution-aware f32 physical divergence target:
 * discrete cell flux error |d_cell| hits an O(1e-6) f32 floor, so physical
 * |div u| = |d_cell| * N scales linearly with N.
 */
export function defaultMaxDivergenceLimit(simRes: number): number {
  return Math.max(1e-4, simRes * 2e-6);
}

export interface SimConfig {
  simRes: SimRes;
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
    };

export interface SimMetrics {
  step: number;
  simTime: number;
  simRes: number;
  maxDivergence: number;
  /** Resolution-independent cell flux residual: maxDivergence / simRes. */
  maxCellDivergence: number;
  meanDivergence: number;
  maxSpeed: number;
  kineticEnergy: number;
  enstrophy: number;
  nanCount: number;
  fluidCells: number;
  lastStepMs: number;
  fps: number;
}

export type InspectableField = 'u' | 'v' | 'p' | 'div' | 'vort' | 'solid' | 'dye';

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
