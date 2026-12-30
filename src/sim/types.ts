import type { CombMode, CombPass, CombPatternName } from './combMath';
import type { VelocityBrushMode, VelocityFieldSpec } from './velocityField';
export {
  VALID_COMB_MODES,
  VALID_COMB_PATTERNS,
  isValidCombMode,
  isValidCombPattern,
  type CombMode,
  type CombPass,
  type CombPatternName,
  type CombStroke,
} from './combMath';
export {
  VALID_VELOCITY_BRUSH_MODES,
  VALID_VELOCITY_FIELD_BLENDS,
  VALID_VELOCITY_IMAGE_MODES,
  isValidVelocityBrushMode,
  isValidVelocityFieldBlend,
  isValidVelocityImageMode,
  type VelocityBrushMode,
  type VelocityFieldBlend,
  type VelocityFieldSpec,
  type VelocityImageMode,
} from './velocityField';

export const VALID_BOUNDARY_MODES = ['periodic', 'walled', 'inflow'] as const;
export type BoundaryMode = (typeof VALID_BOUNDARY_MODES)[number];

export const VALID_VIEW_MODES = [
  'dye',
  'velocity',
  'vorticity',
  'pressure',
  'divergence',
  'displacement',
  'thickness',
] as const;
export type ViewMode = (typeof VALID_VIEW_MODES)[number];

export type ToolMode = 'stir' | 'dye' | 'obstacle' | 'drop' | 'suminagashi' | 'comb' | 'velocity';

export const VALID_PRESETS = [
  'swirl',
  'vortex-pair',
  'shear-jet',
  'channel-obstacle',
  'rayleigh-taylor',
  'stone',
] as const;
export type PresetName = (typeof VALID_PRESETS)[number];

export const VALID_WALL_SLIP_MODES = ['free-slip', 'no-slip'] as const;
export type WallSlipMode = (typeof VALID_WALL_SLIP_MODES)[number];

export const VALID_ADVECTION_MODES = ['semi-lagrangian', 'lfm'] as const;
export type AdvectionMode = (typeof VALID_ADVECTION_MODES)[number];

export const VALID_OPTICAL_MODES = ['marbling', 'turbulent'] as const;
export type OpticalMode = (typeof VALID_OPTICAL_MODES)[number];

export const VALID_DROP_MODES = ['physics', 'analytic'] as const;
export type DropMode = (typeof VALID_DROP_MODES)[number];

export const VALID_OBSTACLE_SHAPES = ['circle', 'ellipse', 'airfoil'] as const;
export type ObstacleShape = (typeof VALID_OBSTACLE_SHAPES)[number];

export const VALID_WORKFLOWS = [
  'traditional-marbling',
  'suminagashi-pond',
  'blank-bath',
  'rayleigh-taylor-plumes',
  'jovian-bands',
  'von-karman-vortex-street',
] as const;
export type WorkflowName = (typeof VALID_WORKFLOWS)[number];

export const MAX_OBSTACLES = 8;
export const MAX_LFM_WINDOW = 16;

export interface ParametricObstacle {
  shape: ObstacleShape;
  /** Center X in [0, 1] tray coordinates. */
  x: number;
  /** Center Y in [0, 1] tray coordinates. */
  y: number;
  /** Characteristic radius (circle radius, ellipse semi-major axis, or airfoil half-chord) in [0.02, 0.25]. */
  radius: number;
  /** Thickness-to-length ratio in [0.1, 1.0] (ellipse b/a or NACA airfoil t/c). Ignored for circle. */
  aspect?: number;
  /** Orientation angle in radians (CCW from +X, default 0). Ignored for circle. */
  angle?: number;
}

export const VALID_SIM_RES = [64, 128, 256, 512, 1024] as const;
export type SimRes = (typeof VALID_SIM_RES)[number];

export const VALID_INK_RES = [64, 128, 256, 512, 1024, 2048] as const;
export type InkRes = (typeof VALID_INK_RES)[number];

export const MAX_PIGMENTS = 8;

export interface PigmentSpec {
  /** Hex RGB masstone color, e.g. '#174061'. */
  color: string;
  /** Scattering / hiding power in [0, 1] (0 = transparent Beer-Lambert suminagashi, 1 = opaque paint). */
  opacity: number;
  /** Buoyancy density anomaly in [-1, 1] (0 = neutral, +1 = heavy sinking, -1 = light rising). */
  density: number;
  /** Viscosity weight in [0, 2] (stored for per-pigment rheology coupling). */
  viscosity: number;
  /** Spreading / ox-gall surfactant strength in [0, 3] (counteracts surface pressure Pi(H)). */
  surfactant: number;
}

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

export function isValidOpticalMode(value: unknown): value is OpticalMode {
  return typeof value === 'string' && (VALID_OPTICAL_MODES as readonly string[]).includes(value);
}

export function isValidDropMode(value: unknown): value is DropMode {
  return typeof value === 'string' && (VALID_DROP_MODES as readonly string[]).includes(value);
}

export function isValidObstacleShape(value: unknown): value is ObstacleShape {
  return typeof value === 'string' && (VALID_OBSTACLE_SHAPES as readonly string[]).includes(value);
}

export function isValidWorkflow(value: unknown): value is WorkflowName {
  return typeof value === 'string' && (VALID_WORKFLOWS as readonly string[]).includes(value);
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
  if (preset === 'stone') {
    return { bcX: 'walled', bcY: 'walled' };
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

export const DEFAULT_PIGMENTS: readonly PigmentSpec[] = [
  { color: '#1d3550', opacity: 0.74, density: 0.0, viscosity: 1.0, surfactant: 1.0 },
  { color: '#d8a856', opacity: 0.66, density: 0.0, viscosity: 1.0, surfactant: 1.0 },
  { color: '#5a8178', opacity: 0.66, density: 0.0, viscosity: 1.0, surfactant: 1.0 },
  { color: '#c45c44', opacity: 0.68, density: 0.0, viscosity: 1.0, surfactant: 1.0 },
  { color: '#ede4d2', opacity: 0.72, density: 0.0, viscosity: 1.0, surfactant: 1.0 },
  { color: '#3d5f73', opacity: 0.68, density: 0.0, viscosity: 1.0, surfactant: 1.0 },
  { color: '#8f463b', opacity: 0.72, density: 0.0, viscosity: 1.0, surfactant: 1.0 },
  { color: '#2a2c34', opacity: 0.78, density: 0.0, viscosity: 1.0, surfactant: 1.0 },
];

export function clonePigments(pigments: readonly PigmentSpec[]): PigmentSpec[] {
  return pigments.map((p) => ({ ...p }));
}

export interface SimConfig {
  simRes: SimRes;
  inkRes: InkRes;
  advectionMode: AdvectionMode;
  lfmWindow: number;
  reinitThreshold: number;
  localReinit: boolean;
  buoyancy: number;
  /** Zonal shear-jet forcing peak velocity in [0, 5] (0 disables sustained jet forcing). */
  shearJetStrength: number;
  /** Number of sinusoidal zonal jet band pairs across Y in [1, 8]. */
  shearJetBands: number;
  dt: number;
  damping: number;
  viscosity: number;
  /** Additive thickness-coupled viscosity coefficient nu_ink in nu_eff = nu + nu_ink * clamp(sum w_k h_k, 0, 4). */
  thicknessViscosity: number;
  /** Controlled sub-grid 8-channel pigment diffusivity D in D * laplacian(h_k) (0 = sharp immiscible flow maps). */
  inkDiffusion: number;
  bcX: BoundaryMode;
  bcY: BoundaryMode;
  wallSlip: WallSlipMode;
  inflowSpeed: number;
  mgpcgIters: number;
  mgPreSmooth: number;
  mgPostSmooth: number;
  mgCoarseIters: number;
  viewMode: ViewMode;
  opticalMode: OpticalMode;
  viewGain: number;
  tiledPreview: boolean;
  brushRadius: number;
  stirStrength: number;
  obstacleShape: ObstacleShape;
  /** Orientation angle in degrees for UI obstacle placement (converted to radians for ParametricObstacle.angle). */
  obstacleAngle: number;
  /** Thickness-to-length ratio in [0.1, 1.0] for UI ellipse/airfoil obstacle placement. */
  obstacleAspect: number;
  paperColor: string;
  numColors: number;
  activePigment: number;
  pigments: PigmentSpec[];
  dropMode: DropMode;
  numDrops: number;
  dropRadius: number;
  dropThickness: number;
  dropSurfactant: number;
  surfacePressure: number;
  suminagashiRings: number;
  combMode: CombMode;
  combTines: number;
  combSpacing: number;
  combTineRadius: number;
  combTineWidthScale: number;
  combWakeStrength: number;
  combPattern: CombPatternName;
  curlNoiseStrength: number;
  curlNoiseScale: number;
  velocityBrushMode: VelocityBrushMode;
  velocityFieldStrength: number;
  exportDpi: number;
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
  shearJetStrength: 0.0,
  shearJetBands: 2,
  dt: 1 / 60,
  damping: 0.02,
  viscosity: 0.0,
  thicknessViscosity: 0.0,
  inkDiffusion: 0.0,
  bcX: 'periodic',
  bcY: 'periodic',
  wallSlip: 'free-slip',
  inflowSpeed: 0.45,
  mgpcgIters: 10,
  mgPreSmooth: 2,
  mgPostSmooth: 2,
  mgCoarseIters: 20,
  viewMode: 'dye',
  opticalMode: 'marbling',
  viewGain: 1.0,
  tiledPreview: false,
  brushRadius: 0.06,
  stirStrength: 1.6,
  obstacleShape: 'circle',
  obstacleAngle: 0,
  obstacleAspect: 0.5,
  paperColor: '#f5f0e6',
  numColors: 5,
  activePigment: -1,
  pigments: clonePigments(DEFAULT_PIGMENTS),
  dropMode: 'physics',
  numDrops: 48,
  dropRadius: 0.065,
  dropThickness: 0.6,
  dropSurfactant: 1.0,
  surfacePressure: 1.0,
  suminagashiRings: 5,
  combMode: 'analytic',
  combTines: 8,
  combSpacing: 0.06,
  combTineRadius: 0.012,
  combTineWidthScale: 1.0,
  combWakeStrength: 1.2,
  combPattern: 'bouquet',
  curlNoiseStrength: 0.9,
  curlNoiseScale: 4,
  velocityBrushMode: 'vortex-cw',
  velocityFieldStrength: 1.0,
  exportDpi: 300,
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
      /** Optional interactive stroke ID grouping multi-batch pointer drags into one timeline row. */
      strokeId?: number;
    }
  | {
      type: 'splat-dye';
      x: number;
      y: number;
      x1?: number;
      y1?: number;
      radius: number;
      /** Pigment channel in [0..7] to paint (uses activePigment / auto-cycle when omitted). */
      pigment?: number;
      /** Optional ink thickness to paint (defaults to 1.0). */
      thickness?: number;
      /** Optional interactive stroke ID grouping multi-batch pointer drags into one timeline row. */
      strokeId?: number;
    }
  | {
      type: 'drop';
      x: number;
      y: number;
      radius: number;
      /** Pigment channel in [0..7], or -1 for a clear surfactant drop (displaces ink without adding pigment). */
      pigment: number;
      thickness?: number;
      surfactant?: number;
      mode?: DropMode;
      /** Optional interactive stroke ID grouping held Suminagashi growth pulses into one timeline row. */
      strokeId?: number;
    }
  | {
      type: 'suminagashi';
      x: number;
      y: number;
      radius: number;
      rings: number;
      pigment?: number;
      thickness?: number;
      surfactant?: number;
      clearSurfactant?: number;
      mode?: DropMode;
    }
  | {
      type: 'generate-stone';
      numDrops?: number;
      dropRadius?: number;
      dropThickness?: number;
      seed?: number;
      clearFirst?: boolean;
    }
  | {
      type: 'comb-pass';
      pass: CombPass;
      mode?: CombMode;
    }
  | {
      type: 'comb-pattern';
      name: CombPatternName;
      mode?: CombMode;
      tineWidthScale?: number;
    }
  | {
      type: 'curl-noise';
      strength?: number;
      scale?: number;
      seed?: number;
      steps?: number;
    }
  | {
      type: 'velocity-brush';
      x0: number;
      y0: number;
      x1: number;
      y1: number;
      radius: number;
      strength: number;
      mode: VelocityBrushMode;
      /** When false, applies velocity brush without running pressure projection (part of a coalesced batch). Defaults to true. */
      project?: boolean;
      /** Optional interactive stroke ID grouping multi-batch pointer drags into one timeline row. */
      strokeId?: number;
    }
  | {
      type: 'apply-velocity-field';
      field: VelocityFieldSpec;
    }
  | {
      type: 'set-palette';
      pigments: PigmentSpec[];
      paperColor?: string;
      numColors?: number;
    }
  | {
      type: 'clear-ink';
    }
  | {
      type: 'add-obstacle';
      obstacle: ParametricObstacle;
    }
  | {
      type: 'set-obstacles';
      obstacles: ParametricObstacle[];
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
      keepPalette?: boolean;
      keepTurbulence?: boolean;
    }
  | {
      type: 'workflow';
      name: WorkflowName;
      seed?: number;
      overrides?: Partial<SimConfig>;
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
  /** Tray-integrated total ink volume (1/M^2) * sum_{i,j} sum_{k=0..7} h_k across all 8 pigment channels. */
  totalInkVolume: number;
  nanCount: number;
  fluidCells: number;
  lastStepMs: number;
  fps: number;
}

export type InspectableField =
  | 'u'
  | 'v'
  | 'p'
  | 'div'
  | 'vort'
  | 'solid'
  | 'dye'
  | 'thickness'
  | 'psi'
  | 'phi';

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
    case 'thickness':
      return 6;
  }
}

export function opticalModeToInt(mode: OpticalMode): number {
  return mode === 'turbulent' ? 1 : 0;
}

export function isValidHexColor(value: unknown): value is string {
  if (typeof value !== 'string') return false;
  const clean = value.trim().replace(/^#/, '');
  return /^[0-9a-fA-F]{3}$|^[0-9a-fA-F]{6}$/.test(clean);
}

export function hexToRgbNormalized(hex: string): [number, number, number] {
  const clean = hex.trim().replace(/^#/, '');
  if (/^[0-9a-fA-F]{3}$/.test(clean)) {
    const r = parseInt(clean[0] + clean[0], 16) / 255;
    const g = parseInt(clean[1] + clean[1], 16) / 255;
    const b = parseInt(clean[2] + clean[2], 16) / 255;
    return [r, g, b];
  }
  if (/^[0-9a-fA-F]{6}$/.test(clean)) {
    const num = parseInt(clean, 16);
    return [((num >> 16) & 255) / 255, ((num >> 8) & 255) / 255, (num & 255) / 255];
  }
  return [0.9, 0.35, 0.45];
}
