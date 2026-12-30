import { buildDefaultPresetPalette, generateMarblingPalette } from './kubelkaMunk';
import {
  VALID_WORKFLOWS,
  clonePigments,
  isValidWorkflow,
  type PresetName,
  type RecipeOp,
  type SimConfig,
  type WorkflowName,
} from './types';

export { VALID_WORKFLOWS, isValidWorkflow, type WorkflowName };

export interface WorkflowPresetMeta {
  id: WorkflowName;
  label: string;
  description: string;
}

export const WORKFLOW_PRESETS: Record<WorkflowName, WorkflowPresetMeta> = {
  'traditional-marbling': {
    id: 'traditional-marbling',
    label: 'Traditional Marbling',
    description: 'High damping, thick paint rheology, walled stone base, crisp Kubelka–Munk optics.',
  },
  'suminagashi-pond': {
    id: 'suminagashi-pond',
    label: 'Suminagashi Pond',
    description: 'Walled pond with low-pressure surfactant concentric sumi rings and gentle curl puffs.',
  },
  'blank-bath': {
    id: 'blank-bath',
    label: 'Blank Bath',
    description: 'Clean quiescent walled tray with warm mineral Ebru palette, ready for fresh drops & suminagashi.',
  },
  'rayleigh-taylor-plumes': {
    id: 'rayleigh-taylor-plumes',
    label: 'Rayleigh–Taylor Plumes',
    description: 'Heavy cobalt over light amber pigments with gravity-driven buoyancy overturning.',
  },
  'jovian-bands': {
    id: 'jovian-bands',
    label: 'Jovian Bands',
    description: 'Sustained zonal shear jets, Kelvin–Helmholtz cloud eddies, soft atmospheric K–M blending.',
  },
  'von-karman-vortex-street': {
    id: 'von-karman-vortex-street',
    label: 'von Kármán Vortex Street',
    description: 'Inflow/outflow channel with cylinder obstacle and low-viscosity high-Re LFM shedding.',
  },
};

export const VALID_SCENES = [
  'traditional-marbling',
  'suminagashi-pond',
  'blank-bath',
  'swirl',
  'vortex-pair',
  'rayleigh-taylor-plumes',
  'jovian-bands',
  'von-karman-vortex-street',
] as const;
export type SceneId = (typeof VALID_SCENES)[number];

export interface SceneCatalogEntry {
  id: SceneId;
  group: 'marbling' | 'fluid';
  label: string;
  description: string;
}

export const SCENE_CATALOG: readonly SceneCatalogEntry[] = [
  {
    id: 'traditional-marbling',
    group: 'marbling',
    label: 'Traditional Stone',
    description: WORKFLOW_PRESETS['traditional-marbling'].description,
  },
  {
    id: 'suminagashi-pond',
    group: 'marbling',
    label: 'Suminagashi Pond',
    description: WORKFLOW_PRESETS['suminagashi-pond'].description,
  },
  {
    id: 'blank-bath',
    group: 'marbling',
    label: 'Blank Bath',
    description: WORKFLOW_PRESETS['blank-bath'].description,
  },
  {
    id: 'swirl',
    group: 'fluid',
    label: 'Swirl',
    description: 'Periodic Taylor–Green vortex swirl.',
  },
  {
    id: 'vortex-pair',
    group: 'fluid',
    label: 'Vortex Pair',
    description: 'Periodic counter-rotating Lamb–Oseen dipole.',
  },
  {
    id: 'rayleigh-taylor-plumes',
    group: 'fluid',
    label: 'Rayleigh–Taylor',
    description: WORKFLOW_PRESETS['rayleigh-taylor-plumes'].description,
  },
  {
    id: 'jovian-bands',
    group: 'fluid',
    label: 'Jovian Bands',
    description: WORKFLOW_PRESETS['jovian-bands'].description,
  },
  {
    id: 'von-karman-vortex-street',
    group: 'fluid',
    label: 'von Kármán Street',
    description: WORKFLOW_PRESETS['von-karman-vortex-street'].description,
  },
];

export function isValidScene(value: unknown): value is SceneId {
  return typeof value === 'string' && (VALID_SCENES as readonly string[]).includes(value);
}

export function inferSceneFromPreset(preset: PresetName): SceneId {
  switch (preset) {
    case 'stone':
      return 'traditional-marbling';
    case 'rayleigh-taylor':
      return 'rayleigh-taylor-plumes';
    case 'shear-jet':
      return 'jovian-bands';
    case 'channel-obstacle':
      return 'von-karman-vortex-street';
    case 'vortex-pair':
      return 'vortex-pair';
    case 'swirl':
    default:
      return 'swirl';
  }
}

/**
 * Strips non-overridable workflow fields (`simRes`, `inkRes`, `preset`, `seed`) and deep-clones
 * `pigments` so workflow recipes always preserve caller resolutions and never alias caller objects.
 */
export function sanitizeWorkflowOverrides(overrides?: Partial<SimConfig>): Partial<SimConfig> {
  if (!overrides) return {};
  const clean: Partial<SimConfig> = {};
  for (const [k, v] of Object.entries(overrides)) {
    if (v === undefined || k === 'simRes' || k === 'inkRes' || k === 'preset' || k === 'seed') {
      continue;
    }
    (clean as Record<string, unknown>)[k] =
      k === 'pigments' && Array.isArray(v) ? clonePigments(v) : v;
  }
  return clean;
}

function pigmentsMatch(a: readonly SimConfig['pigments'][number][], b: readonly SimConfig['pigments'][number][]): boolean {
  if (a.length !== b.length) return false;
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
 * Computes the minimal setup overrides needed to reset an active workflow while preserving
 * any user-modified palette, boundary, physics, or drop settings relative to the workflow's
 * own defaults. Only keys owned by the workflow's base config patch are compared so unmodified
 * defaults (e.g. `suminagashi-pond`'s fast analytic seed rings) stay clean.
 */
export function buildWorkflowResetOverrides(
  name: WorkflowName,
  seed: number,
  config: SimConfig,
): Partial<SimConfig> | undefined {
  const baseOps = buildWorkflowRecipe(name, seed);
  const first = baseOps[0];
  if (!first || first.type !== 'config') return undefined;

  const overrides: Partial<SimConfig> = {};
  for (const [key, defaultVal] of Object.entries(first.patch)) {
    if (
      defaultVal === undefined ||
      key === 'simRes' ||
      key === 'inkRes' ||
      key === 'preset' ||
      key === 'seed'
    ) {
      continue;
    }
    const liveVal = (config as unknown as Record<string, unknown>)[key];
    if (liveVal === undefined) continue;
    if (key === 'pigments') {
      if (
        Array.isArray(liveVal) &&
        Array.isArray(defaultVal) &&
        !pigmentsMatch(liveVal, defaultVal)
      ) {
        overrides.pigments = clonePigments(liveVal);
      }
    } else if (liveVal !== defaultVal) {
      (overrides as Record<string, unknown>)[key] = liveVal;
    }
  }
  return Object.keys(overrides).length > 0 ? overrides : undefined;
}

/**
 * Builds the canonical, deterministic `RecipeOp[]` setup sequence for any of the curated
 * workflow presets. Intentionally preserves caller `simRes` and `inkRes`, while
 * merging any setup-time `overrides` before preset/drop initialization runs.
 */
export function buildWorkflowRecipe(
  name: WorkflowName,
  seed = 42,
  overrides?: Partial<SimConfig>,
): RecipeOp[] {
  const s = seed >>> 0;
  const ov = sanitizeWorkflowOverrides(overrides);

  switch (name) {
    case 'traditional-marbling': {
      const pal = buildDefaultPresetPalette('stone');
      const pigments = clonePigments(pal.pigments);
      for (const p of pigments) {
        p.viscosity = 1.25;
        p.density = 0.0;
      }
      return [
        {
          type: 'config',
          patch: {
            seed: s,
            bcX: 'walled',
            bcY: 'walled',
            wallSlip: 'free-slip',
            advectionMode: 'lfm',
            lfmWindow: 8,
            buoyancy: 0.0,
            shearJetStrength: 0.0,
            shearJetBands: 2,
            damping: 0.38,
            viscosity: 0.0003,
            thicknessViscosity: 0.0006,
            inkDiffusion: 0.0,
            opticalMode: 'marbling',
            dropMode: 'physics',
            numDrops: 48,
            dropRadius: 0.065,
            dropThickness: 0.65,
            dropSurfactant: 1.0,
            surfacePressure: 1.2,
            combMode: 'analytic',
            paperColor: pal.paperColor,
            numColors: pal.numColors,
            pigments,
            ...ov,
          },
        },
        {
          type: 'preset',
          name: 'stone',
          keepBoundaries: true,
          keepBuoyancy: true,
          keepPalette: true,
          keepTurbulence: true,
        },
      ];
    }

    case 'suminagashi-pond': {
      const numColors = ov.numColors ?? 4;
      const pal = generateMarblingPalette(s, numColors, 'suminagashi');
      const pigments = clonePigments(pal.pigments);
      for (const p of pigments) {
        p.viscosity = 0.6;
        p.density = 0.0;
      }
      const rScale = ov.dropRadius !== undefined ? ov.dropRadius / 0.075 : 1.0;
      const clampRadius = (r: number) => Math.max(0.005, Math.min(0.45, r));
      const rings0 = ov.suminagashiRings ?? 6;
      const rings12 = ov.suminagashiRings !== undefined ? Math.max(1, ov.suminagashiRings - 1) : 5;
      const thick0 = ov.dropThickness ?? 0.6;
      const thick12 = ov.dropThickness ?? 0.55;
      const surfScale = ov.dropSurfactant !== undefined ? ov.dropSurfactant / 1.35 : 1.0;
      const sumiMode = ov.dropMode ?? 'analytic';
      const curlStrength = ov.curlNoiseStrength ?? 0.45;
      const curlScale = ov.curlNoiseScale ?? 3;
      const activeColors = Math.max(1, numColors);
      return [
        {
          type: 'config',
          patch: {
            seed: s,
            bcX: 'walled',
            bcY: 'walled',
            wallSlip: 'free-slip',
            advectionMode: 'lfm',
            lfmWindow: 8,
            buoyancy: 0.0,
            shearJetStrength: 0.0,
            shearJetBands: 2,
            damping: 0.18,
            viscosity: 0.0001,
            thicknessViscosity: 0.0,
            inkDiffusion: 0.0,
            opticalMode: 'marbling',
            dropMode: 'physics',
            dropRadius: 0.075,
            dropThickness: 0.55,
            dropSurfactant: 1.35,
            surfacePressure: 0.35,
            suminagashiRings: 6,
            combMode: 'analytic',
            paperColor: pal.paperColor,
            numColors,
            pigments,
            ...ov,
          },
        },
        // Start from quiescent walled 'stone' base (u=v=0, no obstacles), then clear to bare pond
        {
          type: 'preset',
          name: 'stone',
          keepBoundaries: true,
          keepBuoyancy: true,
          keepPalette: true,
          keepTurbulence: true,
        },
        { type: 'clear-ink' },
        {
          type: 'suminagashi',
          x: 0.34,
          y: 0.58,
          radius: clampRadius(0.075 * rScale),
          rings: rings0,
          pigment: 0 % activeColors,
          thickness: thick0,
          surfactant: 1.2 * surfScale,
          clearSurfactant: 1.5 * surfScale,
          mode: sumiMode,
        },
        {
          type: 'suminagashi',
          x: 0.67,
          y: 0.44,
          radius: clampRadius(0.07 * rScale),
          rings: rings12,
          pigment: 1 % activeColors,
          thickness: thick12,
          surfactant: 1.15 * surfScale,
          clearSurfactant: 1.45 * surfScale,
          mode: sumiMode,
        },
        {
          type: 'suminagashi',
          x: 0.48,
          y: 0.28,
          radius: clampRadius(0.06 * rScale),
          rings: rings12,
          pigment: 2 % activeColors,
          thickness: thick12,
          surfactant: 1.15 * surfScale,
          clearSurfactant: 1.4 * surfScale,
          mode: sumiMode,
        },
        {
          type: 'curl-noise',
          strength: curlStrength,
          scale: curlScale,
          seed: (s + 1337) >>> 0,
          steps: 2,
        },
      ];
    }

    case 'blank-bath': {
      const pal = buildDefaultPresetPalette('stone');
      const pigments = clonePigments(pal.pigments);
      for (const p of pigments) {
        p.viscosity = 1.0;
        p.density = 0.0;
      }
      return [
        {
          type: 'config',
          patch: {
            seed: s,
            bcX: 'walled',
            bcY: 'walled',
            wallSlip: 'free-slip',
            advectionMode: 'lfm',
            lfmWindow: 8,
            buoyancy: 0.0,
            shearJetStrength: 0.0,
            shearJetBands: 2,
            damping: 0.32,
            viscosity: 0.0002,
            thicknessViscosity: 0.0003,
            inkDiffusion: 0.0,
            opticalMode: 'marbling',
            dropMode: 'physics',
            dropRadius: 0.065,
            dropThickness: 0.65,
            dropSurfactant: 1.0,
            surfacePressure: 0.85,
            combMode: 'analytic',
            paperColor: pal.paperColor,
            numColors: pal.numColors,
            pigments,
            ...ov,
          },
        },
        // Quiescent walled bath (skipStoneDrops fast-path since immediately followed by clear-ink)
        {
          type: 'preset',
          name: 'stone',
          keepBoundaries: true,
          keepBuoyancy: true,
          keepPalette: true,
          keepTurbulence: true,
        },
        { type: 'clear-ink' },
      ];
    }

    case 'rayleigh-taylor-plumes': {
      const pal = buildDefaultPresetPalette('rayleigh-taylor');
      return [
        {
          type: 'config',
          patch: {
            seed: s,
            bcX: 'periodic',
            bcY: 'walled',
            wallSlip: 'free-slip',
            advectionMode: 'lfm',
            lfmWindow: 8,
            buoyancy: 2.2,
            shearJetStrength: 0.0,
            shearJetBands: 2,
            damping: 0.008,
            viscosity: 0.00005,
            thicknessViscosity: 0.0,
            inkDiffusion: 0.0,
            opticalMode: 'marbling',
            paperColor: pal.paperColor,
            numColors: pal.numColors,
            pigments: clonePigments(pal.pigments),
            ...ov,
          },
        },
        {
          type: 'preset',
          name: 'rayleigh-taylor',
          keepBoundaries: true,
          keepBuoyancy: true,
          keepPalette: true,
          keepTurbulence: true,
        },
      ];
    }

    case 'jovian-bands': {
      const pal = buildDefaultPresetPalette('shear-jet');
      const pigments = clonePigments(pal.pigments);
      // Warm cream/terracotta/umber/ivory cloud bands with gentle opposing buoyancy & varied rheology
      const densities = [-0.3, 0.35, 0.15, -0.2, 0.2, -0.15, 0.1, -0.1];
      const viscosities = [0.75, 1.35, 1.2, 0.7, 1.1, 1.0, 0.9, 1.0];
      for (let i = 0; i < pigments.length; i++) {
        pigments[i].density = densities[i];
        pigments[i].viscosity = viscosities[i];
      }
      return [
        {
          type: 'config',
          patch: {
            seed: s,
            bcX: 'periodic',
            bcY: 'walled',
            wallSlip: 'free-slip',
            advectionMode: 'lfm',
            lfmWindow: 8,
            buoyancy: 0.18,
            shearJetStrength: 0.75,
            shearJetBands: 2,
            damping: 0.015,
            viscosity: 0.00004,
            thicknessViscosity: 0.00012,
            inkDiffusion: 0.00003,
            opticalMode: 'turbulent',
            paperColor: pal.paperColor,
            numColors: pal.numColors,
            pigments,
            ...ov,
          },
        },
        {
          type: 'preset',
          name: 'shear-jet',
          keepBoundaries: true,
          keepBuoyancy: true,
          keepPalette: true,
          keepTurbulence: true,
        },
      ];
    }

    case 'von-karman-vortex-street': {
      const pal = buildDefaultPresetPalette('channel-obstacle');
      return [
        {
          type: 'config',
          patch: {
            seed: s,
            bcX: 'inflow',
            bcY: 'walled',
            wallSlip: 'no-slip',
            inflowSpeed: 0.95,
            advectionMode: 'lfm',
            lfmWindow: 8,
            buoyancy: 0.0,
            shearJetStrength: 0.0,
            shearJetBands: 2,
            damping: 0.004,
            viscosity: 0.00008,
            thicknessViscosity: 0.0,
            inkDiffusion: 0.0,
            opticalMode: 'marbling',
            paperColor: pal.paperColor,
            numColors: pal.numColors,
            pigments: clonePigments(pal.pigments),
            ...ov,
          },
        },
        {
          type: 'preset',
          name: 'channel-obstacle',
          keepBoundaries: true,
          keepBuoyancy: true,
          keepPalette: true,
          keepTurbulence: true,
        },
      ];
    }
  }
}
