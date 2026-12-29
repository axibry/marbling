import { buildDefaultPresetPalette } from './kubelkaMunk';
import type { ExplicitPaletteFlags, ExplicitTurbulenceFlags } from './recipeLog';
import {
  DEFAULT_SIM_CONFIG,
  clonePigments,
  getDefaultBoundaryModes,
  getDefaultPresetBuoyancy,
  type PresetName,
  type SimConfig,
} from './types';

export const PRESET_TO_INT: Record<PresetName, number> = {
  swirl: 0,
  'vortex-pair': 1,
  'shear-jet': 2,
  'channel-obstacle': 3,
  'rayleigh-taylor': 4,
  stone: 5,
};

/**
 * Resolves a complete `SimConfig` for engine bootstrap by layering `DEFAULT_SIM_CONFIG`,
 * the chosen preset's boundary/buoyancy/palette defaults, and explicit user overrides.
 */
export function resolveInitialConfig(initialConfig: Partial<SimConfig> = {}): SimConfig {
  const preset = initialConfig.preset ?? DEFAULT_SIM_CONFIG.preset;
  const presetBcs = getDefaultBoundaryModes(preset);
  const presetBuoyancy = getDefaultPresetBuoyancy(preset);
  const presetPalette = buildDefaultPresetPalette(preset);
  return {
    ...DEFAULT_SIM_CONFIG,
    ...presetBcs,
    buoyancy: presetBuoyancy,
    paperColor: presetPalette.paperColor,
    numColors: presetPalette.numColors,
    pigments: clonePigments(presetPalette.pigments),
    ...initialConfig,
    ...(initialConfig.pigments ? { pigments: clonePigments(initialConfig.pigments) } : {}),
  };
}

/**
 * Applies preset defaults for boundaries, buoyancy, palette, and workflow turbulence fields onto
 * `config` respecting per-field preservation flags used by `loadPreset` and `runRecipe`.
 */
export function applyPresetConfigDefaults(
  config: SimConfig,
  name: PresetName,
  applyBoundaryDefaults: boolean,
  applyBuoyancyDefault: boolean,
  applyPaletteDefault: boolean | ExplicitPaletteFlags,
  applyTurbulenceDefault: boolean | ExplicitTurbulenceFlags = applyBoundaryDefaults,
): void {
  if (applyBoundaryDefaults) {
    const defaults = getDefaultBoundaryModes(name);
    config.bcX = defaults.bcX;
    config.bcY = defaults.bcY;
  }
  if (applyBuoyancyDefault) {
    config.buoyancy = getDefaultPresetBuoyancy(name);
  }

  const applyPalFlags: ExplicitPaletteFlags =
    typeof applyPaletteDefault === 'boolean'
      ? {
          pigments: applyPaletteDefault,
          paperColor: applyPaletteDefault,
          numColors: applyPaletteDefault,
        }
      : applyPaletteDefault;

  if (applyPalFlags.pigments || applyPalFlags.paperColor || applyPalFlags.numColors) {
    const pal = buildDefaultPresetPalette(name);
    if (applyPalFlags.pigments) config.pigments = clonePigments(pal.pigments);
    if (applyPalFlags.paperColor) config.paperColor = pal.paperColor;
    if (applyPalFlags.numColors) config.numColors = pal.numColors;
  }

  const applyTurbFlags: ExplicitTurbulenceFlags =
    typeof applyTurbulenceDefault === 'boolean'
      ? {
          shearJetStrength: applyTurbulenceDefault,
          thicknessViscosity: applyTurbulenceDefault,
          inkDiffusion: applyTurbulenceDefault,
        }
      : applyTurbulenceDefault;

  if (applyTurbFlags.shearJetStrength) config.shearJetStrength = 0;
  if (applyTurbFlags.thicknessViscosity) config.thicknessViscosity = 0;
  if (applyTurbFlags.inkDiffusion) config.inkDiffusion = 0;
}

/**
 * Applies preset defaults when `setConfig` switches `preset` while preserving any
 * boundary, buoyancy, palette, or turbulence fields explicitly supplied in the same `patch`.
 */
export function applyPresetSwitchDefaults(config: SimConfig, patch: Partial<SimConfig>): void {
  if (patch.preset === undefined || patch.preset === config.preset) return;
  const defaults = getDefaultBoundaryModes(patch.preset);
  if (patch.bcX === undefined) config.bcX = defaults.bcX;
  if (patch.bcY === undefined) config.bcY = defaults.bcY;
  if (patch.buoyancy === undefined) config.buoyancy = getDefaultPresetBuoyancy(patch.preset);
  const pal = buildDefaultPresetPalette(patch.preset);
  if (patch.pigments === undefined) config.pigments = clonePigments(pal.pigments);
  if (patch.paperColor === undefined) config.paperColor = pal.paperColor;
  if (patch.numColors === undefined) config.numColors = pal.numColors;
  if (patch.shearJetStrength === undefined) config.shearJetStrength = 0;
  if (patch.thicknessViscosity === undefined) config.thicknessViscosity = 0;
  if (patch.inkDiffusion === undefined) config.inkDiffusion = 0;
}
