import { buildDefaultPresetPalette, generateMarblingPalette } from './kubelkaMunk';
import {
  VALID_WORKFLOWS,
  clonePigments,
  isValidWorkflow,
  type RecipeOp,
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

/**
 * Builds the canonical, deterministic `RecipeOp[]` setup sequence for any of the 5 one-click
 * Milestone 5 workflow presets. Intentionally preserves caller `simRes` and `inkRes`.
 */
export function buildWorkflowRecipe(name: WorkflowName, seed = 42): RecipeOp[] {
  const s = seed >>> 0;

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
          },
        },
        {
          type: 'preset',
          name: 'stone',
          keepBoundaries: true,
          keepBuoyancy: true,
          keepPalette: true,
        },
      ];
    }

    case 'suminagashi-pond': {
      const pal = generateMarblingPalette(s, 4, 'suminagashi');
      const pigments = clonePigments(pal.pigments);
      for (const p of pigments) {
        p.viscosity = 0.6;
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
            numColors: 4,
            pigments,
          },
        },
        // Start from quiescent walled 'stone' base (u=v=0, no obstacles), then clear to bare pond
        {
          type: 'preset',
          name: 'stone',
          keepBoundaries: true,
          keepBuoyancy: true,
          keepPalette: true,
        },
        { type: 'clear-ink' },
        {
          type: 'suminagashi',
          x: 0.34,
          y: 0.58,
          radius: 0.075,
          rings: 6,
          pigment: 0,
          thickness: 0.6,
          surfactant: 1.2,
          clearSurfactant: 1.5,
          mode: 'analytic',
        },
        {
          type: 'suminagashi',
          x: 0.67,
          y: 0.44,
          radius: 0.07,
          rings: 5,
          pigment: 1,
          thickness: 0.55,
          surfactant: 1.15,
          clearSurfactant: 1.45,
          mode: 'analytic',
        },
        {
          type: 'suminagashi',
          x: 0.48,
          y: 0.28,
          radius: 0.06,
          rings: 5,
          pigment: 2,
          thickness: 0.55,
          surfactant: 1.15,
          clearSurfactant: 1.4,
          mode: 'analytic',
        },
        {
          type: 'curl-noise',
          strength: 0.45,
          scale: 3,
          seed: (s + 1337) >>> 0,
          steps: 2,
        },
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
          },
        },
        {
          type: 'preset',
          name: 'rayleigh-taylor',
          keepBoundaries: true,
          keepBuoyancy: true,
          keepPalette: true,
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
          },
        },
        {
          type: 'preset',
          name: 'shear-jet',
          keepBoundaries: true,
          keepBuoyancy: true,
          keepPalette: true,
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
          },
        },
        {
          type: 'preset',
          name: 'channel-obstacle',
          keepBoundaries: true,
          keepBuoyancy: true,
          keepPalette: true,
        },
      ];
    }
  }
}
