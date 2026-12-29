import { Pane } from 'tweakpane';
import type { SimulationEngine } from '../sim/engine';
import { DEFAULT_AIRFOIL_ASPECT, DEFAULT_ELLIPSE_ASPECT } from '../sim/obstacles';
import { computeReynoldsNumber } from '../sim/turbulenceMath';
import {
  decodeRgbaToVelocityField,
  generatePresetVelocityField,
  type VelocityFieldBlend,
  type VelocityImageMode,
} from '../sim/velocityField';
import { clonePigments, type InkRes, type SimConfig, type SimMetrics } from '../sim/types';
import { VALID_WORKFLOWS, WORKFLOW_PRESETS } from '../sim/workflows';
import {
  exportPngFile,
  exportPrintPngFile,
  exportRecipeFile,
  promptImageFile,
  promptTextFile,
} from './export';

export interface PaneController {
  syncFromEngine(): void;
  syncUndoState(): void;
  updateDiagnostics(metrics: SimMetrics): void;
  dispose(): void;
}

export function formatReynoldsNumber(re: number): string {
  if (re === Number.POSITIVE_INFINITY) return '∞';
  if (!Number.isFinite(re) || re <= 0) return '0';
  if (re >= 1e5) return re.toExponential(2);
  if (re >= 100) return Math.round(re).toLocaleString('en-US');
  return re.toFixed(1);
}

export function createControlPane(
  container: HTMLElement,
  engine: SimulationEngine,
  onNotice?: (message: string) => void,
): PaneController {
  const pane = new Pane({
    container,
    title: 'Controls',
    expanded: typeof window === 'undefined' ? true : window.innerWidth > 720,
  });

  const state: SimConfig = engine.getConfig();
  const initTps = Math.max(1, state.inkRes >> 4);
  const paletteEdit = {
    slot: 0,
    color: state.pigments[0]?.color ?? '#174b78',
    opacity: state.pigments[0]?.opacity ?? 0.65,
    density: state.pigments[0]?.density ?? 0.0,
    viscosity: state.pigments[0]?.viscosity ?? 1.0,
    surfactant: state.pigments[0]?.surfactant ?? 1.0,
  };
  const historyUi = {
    undoDepth: `${engine.getUndoDepth()}/${engine.getUndoCapacity()}`,
  };
  const diag = {
    step: 0,
    fps: 60,
    stepMs: 0,
    maxDiv: '0.00e+0',
    ke: '0.0000',
    reynolds: '0',
    inkVol: '0.0000',
    mapErr: '0.000',
    reinits: 0,
    reinitTiles: `0/${initTps * initTps}`,
    nans: 0,
  };

  let syncing = false;
  const applyPatch = (patch: Partial<SimConfig>) => {
    if (syncing) return;
    void engine.setConfig(patch).then(() => {
      engine.render();
      syncFromEngine();
    });
  };

  const syncPaletteEditFromState = () => {
    const idx = Math.max(0, Math.min(7, paletteEdit.slot));
    const p = state.pigments[idx];
    if (!p) return;
    paletteEdit.color = p.color;
    paletteEdit.opacity = p.opacity;
    paletteEdit.density = p.density;
    paletteEdit.viscosity = p.viscosity;
    paletteEdit.surfactant = p.surfactant;
  };

  const updateSelectedPigment = (
    patch: Partial<{ color: string; opacity: number; density: number; viscosity: number; surfactant: number }>,
  ) => {
    if (syncing) return;
    const next = clonePigments(engine.getConfig().pigments);
    const idx = Math.max(0, Math.min(7, paletteEdit.slot));
    const target = { ...next[idx], ...patch };
    next[idx] = target;
    applyPatch({ pigments: next });
  };

  // --- One-Click Curated Workflows ---
  const workflowFolder = pane.addFolder({ title: 'Workflows', expanded: true });
  for (const wfId of VALID_WORKFLOWS) {
    const meta = WORKFLOW_PRESETS[wfId];
    const btn = workflowFolder.addButton({ title: meta.label });
    btn.element.title = meta.description;
    btn.on('click', () => {
      void engine
        .applyWorkflow(wfId)
        .then(() => {
          engine.render();
          syncFromEngine();
        })
        .catch((err) => {
          onNotice?.(`Workflow failed: ${err instanceof Error ? err.message : String(err)}`);
        });
    });
  }

  // --- Preset & Domain ---
  const domainFolder = pane.addFolder({ title: 'Domain & Preset', expanded: true });
  domainFolder
    .addBinding(state, 'preset', {
      label: 'Preset',
      options: {
        Swirl: 'swirl',
        'Stone (Drops)': 'stone',
        'Vortex Pair': 'vortex-pair',
        'Shear Jet': 'shear-jet',
        'Channel Obstacle': 'channel-obstacle',
        'Rayleigh-Taylor': 'rayleigh-taylor',
      },
    })
    .on('change', (ev) => {
      if (syncing) return;
      void engine.loadPreset(ev.value).then(() => {
        engine.render();
        syncFromEngine();
      });
    });

  domainFolder
    .addBinding(state, 'simRes', {
      label: 'Grid Res',
      options: {
        '64×64': 64,
        '128×128': 128,
        '256×256': 256,
        '512×512': 512,
        '1024×1024': 1024,
      },
    })
    .on('change', (ev) => applyPatch({ simRes: ev.value }));

  domainFolder
    .addBinding(state, 'inkRes', {
      label: 'Ink Res',
      options: {
        '64×64': 64,
        '128×128': 128,
        '256×256': 256,
        '512×512': 512,
        '1024×1024': 1024,
        '2048×2048': 2048,
      },
    })
    .on('change', (ev) => applyPatch({ inkRes: ev.value }));

  domainFolder
    .addBinding(state, 'bcX', {
      label: 'BC X',
      options: { Periodic: 'periodic', Walled: 'walled', 'Inflow/Out': 'inflow' },
    })
    .on('change', (ev) => applyPatch({ bcX: ev.value }));

  domainFolder
    .addBinding(state, 'bcY', {
      label: 'BC Y',
      options: { Periodic: 'periodic', Walled: 'walled', 'Inflow/Out': 'inflow' },
    })
    .on('change', (ev) => applyPatch({ bcY: ev.value }));

  domainFolder
    .addBinding(state, 'wallSlip', {
      label: 'Wall Slip',
      options: { 'Free-Slip': 'free-slip', 'No-Slip': 'no-slip' },
    })
    .on('change', (ev) => applyPatch({ wallSlip: ev.value }));

  domainFolder
    .addBinding(state, 'inflowSpeed', { label: 'Inflow U', min: 0, max: 2.0, step: 0.05 })
    .on('change', (ev) => applyPatch({ inflowSpeed: ev.value }));

  // --- Combing, Patterns & Curl Noise ---
  const combFolder = pane.addFolder({ title: 'Combing & Patterns', expanded: false });
  combFolder
    .addBinding(state, 'combMode', {
      label: 'Comb Mode',
      options: {
        'Analytic (Mixwell RDF)': 'analytic',
        'Hybrid (RDF + Wake)': 'hybrid',
        'Physical (Moving Tines)': 'physical',
      },
    })
    .on('change', (ev) => applyPatch({ combMode: ev.value }));

  combFolder
    .addBinding(state, 'combTines', { label: 'Tines', min: 1, max: 32, step: 1 })
    .on('change', (ev) => applyPatch({ combTines: ev.value }));

  combFolder
    .addBinding(state, 'combSpacing', { label: 'Tine Spacing', min: 0.01, max: 0.2, step: 0.005 })
    .on('change', (ev) => applyPatch({ combSpacing: ev.value }));

  combFolder
    .addBinding(state, 'combTineRadius', { label: 'Tine Radius', min: 0.002, max: 0.05, step: 0.001 })
    .on('change', (ev) => applyPatch({ combTineRadius: ev.value }));

  combFolder
    .addBinding(state, 'combTineWidthScale', { label: 'Width Scale', min: 0.2, max: 3.0, step: 0.05 })
    .on('change', (ev) => applyPatch({ combTineWidthScale: ev.value }));

  combFolder
    .addBinding(state, 'combWakeStrength', { label: 'Wake Force', min: 0, max: 4.0, step: 0.1 })
    .on('change', (ev) => applyPatch({ combWakeStrength: ev.value }));

  combFolder
    .addBinding(state, 'combPattern', {
      label: 'Pattern',
      options: {
        'Bouquet (Nonpareil)': 'bouquet',
        'Two-Way Bouquet': 'bouquet2way',
        Birdwing: 'birdwing',
        'Two-Way Birdwing': 'birdwing2way',
        'Dovetail (Chevron)': 'dovetail',
        Chrysanthemum: 'chrysanthemum',
        'Spiked (Star)': 'spiked',
        'Brushed (Fine)': 'brushed',
        'Truchet (Weave)': 'truchet',
        'Hexagonal (Honeycomb)': 'hexagonal',
        'Hyperbolic (Poincaré)': 'hyperbolic',
      },
    })
    .on('change', (ev) => applyPatch({ combPattern: ev.value }));

  combFolder.addButton({ title: 'Apply Pattern' }).on('click', () => {
    void engine
      .applyCombPattern(state.combPattern)
      .then(() => {
        engine.render();
        syncFromEngine();
      })
      .catch((err) => {
        onNotice?.(`Pattern failed: ${err instanceof Error ? err.message : String(err)}`);
      });
  });

  combFolder.addButton({ title: 'Import SVG file' }).on('click', () => {
    promptTextFile(
      '.svg,image/svg+xml',
      async (svgText, filename) => {
        const passes = await engine.importSvgPattern(svgText);
        engine.render();
        syncFromEngine();
        onNotice?.(
          `Applied ${filename} (${passes.length} ${passes.length === 1 ? 'pass' : 'passes'}).`,
        );
      },
      (err) => {
        onNotice?.(`SVG import failed: ${err instanceof Error ? err.message : String(err)}`);
      },
    );
  });

  combFolder.addButton({ title: 'Reset marbling' }).on('click', () => {
    void engine
      .resetMarbling()
      .then(() => {
        engine.render();
        syncFromEngine();
      })
      .catch((err) => {
        onNotice?.(`Reset failed: ${err instanceof Error ? err.message : String(err)}`);
      });
  });

  combFolder.addBlade({ view: 'separator' });

  combFolder
    .addBinding(state, 'curlNoiseScale', { label: 'Noise Scale', min: 1, max: 16, step: 1 })
    .on('change', (ev) => applyPatch({ curlNoiseScale: ev.value }));

  combFolder
    .addBinding(state, 'curlNoiseStrength', { label: 'Noise Force', min: 0, max: 3.0, step: 0.05 })
    .on('change', (ev) => applyPatch({ curlNoiseStrength: ev.value }));

  combFolder.addButton({ title: 'Distort (D)' }).on('click', () => {
    void engine
      .applyCurlNoise({ steps: engine.isPaused() ? 2 : 0 })
      .then(() => {
        engine.render();
        syncFromEngine();
      })
      .catch((err) => {
        onNotice?.(`Curl noise failed: ${err instanceof Error ? err.message : String(err)}`);
      });
  });

  // --- Ink Drops & Suminagashi ---
  const dropFolder = pane.addFolder({ title: 'Ink Drops & Suminagashi', expanded: false });
  dropFolder
    .addBinding(state, 'dropMode', {
      label: 'Drop Mode',
      options: {
        'Physics (Poisson)': 'physics',
        'Analytic (Jaffer)': 'analytic',
      },
    })
    .on('change', (ev) => applyPatch({ dropMode: ev.value }));

  dropFolder
    .addBinding(state, 'numDrops', { label: 'Num Drops', min: 1, max: 200, step: 1 })
    .on('change', (ev) => applyPatch({ numDrops: ev.value }));

  dropFolder
    .addBinding(state, 'dropRadius', { label: 'Drop Radius', min: 0.01, max: 0.2, step: 0.005 })
    .on('change', (ev) => applyPatch({ dropRadius: ev.value }));

  dropFolder
    .addBinding(state, 'dropThickness', { label: 'Thickness', min: 0.1, max: 2.0, step: 0.05 })
    .on('change', (ev) => applyPatch({ dropThickness: ev.value }));

  dropFolder
    .addBinding(state, 'dropSurfactant', { label: 'Surfactant', min: 0.1, max: 3.0, step: 0.05 })
    .on('change', (ev) => applyPatch({ dropSurfactant: ev.value }));

  dropFolder
    .addBinding(state, 'surfacePressure', { label: 'Surf Pressure', min: 0, max: 4.0, step: 0.1 })
    .on('change', (ev) => applyPatch({ surfacePressure: ev.value }));

  dropFolder
    .addBinding(state, 'suminagashiRings', { label: 'Sumi Rings', min: 1, max: 12, step: 1 })
    .on('change', (ev) => applyPatch({ suminagashiRings: ev.value }));

  dropFolder.addButton({ title: 'Refresh drops' }).on('click', () => {
    void engine.refreshDrops().then(() => {
      engine.render();
      syncFromEngine();
    });
  });

  dropFolder.addButton({ title: 'Clear Ink' }).on('click', () => {
    void engine.applyOp({ type: 'clear-ink' }).then(() => {
      engine.render();
      syncFromEngine();
    });
  });

  // --- Pigments & Palette (Live Kubelka-Munk Recoloring) ---
  const paletteFolder = pane.addFolder({ title: 'Pigments & Palette', expanded: false });
  paletteFolder
    .addBinding(state, 'paperColor', { label: 'Paper Color' })
    .on('change', (ev) => applyPatch({ paperColor: ev.value }));

  paletteFolder
    .addBinding(state, 'numColors', { label: 'Num Colors', min: 1, max: 8, step: 1 })
    .on('change', (ev) => applyPatch({ numColors: ev.value }));

  paletteFolder
    .addBinding(state, 'activePigment', {
      label: 'Active Ink',
      options: {
        'Auto Cycle': -1,
        'Pigment 1': 0,
        'Pigment 2': 1,
        'Pigment 3': 2,
        'Pigment 4': 3,
        'Pigment 5': 4,
        'Pigment 6': 5,
        'Pigment 7': 6,
        'Pigment 8': 7,
      },
    })
    .on('change', (ev) => {
      if (syncing) return;
      if (ev.value >= 0) {
        paletteEdit.slot = ev.value;
        syncing = true;
        syncPaletteEditFromState();
        paletteFolder.refresh();
        syncing = false;
      }
      applyPatch({ activePigment: ev.value });
    });

  paletteFolder
    .addBinding(paletteEdit, 'slot', {
      label: 'Edit Slot',
      options: {
        'Pigment 1': 0,
        'Pigment 2': 1,
        'Pigment 3': 2,
        'Pigment 4': 3,
        'Pigment 5': 4,
        'Pigment 6': 5,
        'Pigment 7': 6,
        'Pigment 8': 7,
      },
    })
    .on('change', () => {
      if (syncing) return;
      syncing = true;
      syncPaletteEditFromState();
      paletteFolder.refresh();
      syncing = false;
    });

  paletteFolder
    .addBinding(paletteEdit, 'color', { label: 'Ink Color' })
    .on('change', (ev) => updateSelectedPigment({ color: ev.value }));

  paletteFolder
    .addBinding(paletteEdit, 'opacity', { label: 'Opacity', min: 0, max: 1, step: 0.02 })
    .on('change', (ev) => updateSelectedPigment({ opacity: ev.value }));

  paletteFolder
    .addBinding(paletteEdit, 'density', { label: 'Density', min: -2, max: 2, step: 0.1 })
    .on('change', (ev) => updateSelectedPigment({ density: ev.value }));

  paletteFolder
    .addBinding(paletteEdit, 'viscosity', { label: 'Ink Visc', min: 0, max: 2.0, step: 0.05 })
    .on('change', (ev) => updateSelectedPigment({ viscosity: ev.value }));

  paletteFolder
    .addBinding(paletteEdit, 'surfactant', { label: 'Ink Ox-Gall', min: 0.1, max: 3.0, step: 0.05 })
    .on('change', (ev) => updateSelectedPigment({ surfactant: ev.value }));

  paletteFolder.addButton({ title: 'Refresh colors' }).on('click', () => {
    void engine.refreshColors('marbling').then(() => {
      engine.render();
      syncFromEngine();
    });
  });

  paletteFolder.addButton({ title: 'Suminagashi Ink' }).on('click', () => {
    void engine.refreshColors('suminagashi').then(() => {
      engine.render();
      syncFromEngine();
    });
  });

  // --- Fluid Physics, Flow Maps & Turbulence ---
  const physFolder = pane.addFolder({ title: 'Fluid Solver', expanded: false });
  physFolder
    .addBinding(state, 'advectionMode', {
      label: 'Advection',
      options: {
        'Covector LFM': 'lfm',
        'Semi-Lagrangian': 'semi-lagrangian',
      },
    })
    .on('change', (ev) => applyPatch({ advectionMode: ev.value }));

  physFolder
    .addBinding(state, 'lfmWindow', { label: 'LFM Window', min: 1, max: 16, step: 1 })
    .on('change', (ev) => applyPatch({ lfmWindow: ev.value }));

  physFolder
    .addBinding(state, 'reinitThreshold', { label: 'Reinit Err', min: 0.1, max: 2.0, step: 0.05 })
    .on('change', (ev) => applyPatch({ reinitThreshold: ev.value }));

  physFolder
    .addBinding(state, 'localReinit', { label: 'Local Reinit' })
    .on('change', (ev) => applyPatch({ localReinit: ev.value }));

  physFolder
    .addBinding(state, 'buoyancy', { label: 'Buoyancy', min: 0, max: 5.0, step: 0.1 })
    .on('change', (ev) => applyPatch({ buoyancy: ev.value }));

  physFolder
    .addBinding(state, 'shearJetStrength', { label: 'Shear Jet', min: 0, max: 2.5, step: 0.05 })
    .on('change', (ev) => applyPatch({ shearJetStrength: ev.value }));

  physFolder
    .addBinding(state, 'shearJetBands', { label: 'Jet Bands', min: 1, max: 8, step: 1 })
    .on('change', (ev) => applyPatch({ shearJetBands: ev.value }));

  physFolder
    .addBinding(state, 'dt', { label: 'dt', min: 0.002, max: 0.033, step: 0.001 })
    .on('change', (ev) => applyPatch({ dt: ev.value }));

  physFolder
    .addBinding(state, 'damping', { label: 'Damping', min: 0, max: 3.0, step: 0.01 })
    .on('change', (ev) => applyPatch({ damping: ev.value }));

  const fmtSmallCoeff = (v: number) => (v > 0 && v < 0.001 ? v.toFixed(5) : v.toFixed(4));

  physFolder
    .addBinding(state, 'viscosity', {
      label: 'Viscosity',
      min: 0,
      max: 0.01,
      step: 0.00002,
      format: fmtSmallCoeff,
    })
    .on('change', (ev) => applyPatch({ viscosity: ev.value }));

  physFolder
    .addBinding(state, 'thicknessViscosity', {
      label: 'Ink Viscosity',
      min: 0,
      max: 0.01,
      step: 0.00002,
      format: fmtSmallCoeff,
    })
    .on('change', (ev) => applyPatch({ thicknessViscosity: ev.value }));

  physFolder
    .addBinding(state, 'inkDiffusion', {
      label: 'Ink Diffusion',
      min: 0,
      max: 0.005,
      step: 0.00002,
      format: fmtSmallCoeff,
    })
    .on('change', (ev) => applyPatch({ inkDiffusion: ev.value }));

  physFolder
    .addBinding(state, 'mgpcgIters', { label: 'MGPCG Iters', min: 0, max: 16, step: 1 })
    .on('change', (ev) => applyPatch({ mgpcgIters: ev.value }));

  // --- Tools ---
  const toolFolder = pane.addFolder({ title: 'Brush & Obstacles', expanded: false });
  toolFolder
    .addBinding(state, 'brushRadius', { label: 'Radius', min: 0.01, max: 0.25, step: 0.005 })
    .on('change', (ev) => applyPatch({ brushRadius: ev.value }));

  toolFolder
    .addBinding(state, 'stirStrength', { label: 'Stir Force', min: 0.2, max: 5.0, step: 0.1 })
    .on('change', (ev) => applyPatch({ stirStrength: ev.value }));

  toolFolder
    .addBinding(state, 'obstacleShape', {
      label: 'Obstacle',
      options: {
        Cylinder: 'circle',
        Ellipse: 'ellipse',
        'NACA Airfoil': 'airfoil',
      },
    })
    .on('change', (ev) => {
      if (syncing) return;
      const patch: Partial<SimConfig> = { obstacleShape: ev.value };
      if (ev.value === 'airfoil' && Math.abs(state.obstacleAspect - DEFAULT_ELLIPSE_ASPECT) < 1e-4) {
        patch.obstacleAspect = DEFAULT_AIRFOIL_ASPECT;
      } else if (ev.value === 'ellipse' && Math.abs(state.obstacleAspect - DEFAULT_AIRFOIL_ASPECT) < 1e-4) {
        patch.obstacleAspect = DEFAULT_ELLIPSE_ASPECT;
      }
      applyPatch(patch);
    });

  toolFolder
    .addBinding(state, 'obstacleAspect', { label: 'Aspect', min: 0.1, max: 1.0, step: 0.02 })
    .on('change', (ev) => applyPatch({ obstacleAspect: ev.value }));

  toolFolder
    .addBinding(state, 'obstacleAngle', { label: 'Angle (deg)', min: -180, max: 180, step: 5 })
    .on('change', (ev) => applyPatch({ obstacleAngle: ev.value }));

  toolFolder.addButton({ title: 'Clear Obstacles' }).on('click', () => {
    void engine.applyOp({ type: 'clear-obstacles' }).then(() => engine.render());
  });

  // --- Velocity Field Brush & Image Import ---
  const velFieldUi: { importMode: VelocityImageMode; blend: VelocityFieldBlend } = {
    importMode: 'rg-vector',
    blend: 'add',
  };
  const velFolder = pane.addFolder({ title: 'Velocity Field', expanded: false });
  velFolder
    .addBinding(state, 'velocityBrushMode', {
      label: 'Vel Brush',
      options: {
        'Vortex CW': 'vortex-cw',
        'Vortex CCW': 'vortex-ccw',
        'Radial Out': 'radial-out',
        'Radial In': 'radial-in',
        Directional: 'directional',
      },
    })
    .on('change', (ev) => applyPatch({ velocityBrushMode: ev.value }));

  velFolder
    .addBinding(state, 'velocityFieldStrength', {
      label: 'Field Force',
      min: 0.1,
      max: 5.0,
      step: 0.1,
    })
    .on('change', (ev) => applyPatch({ velocityFieldStrength: ev.value }));

  velFolder.addBinding(velFieldUi, 'importMode', {
    label: 'Import Mode',
    options: {
      'RG Vector Map': 'rg-vector',
      'Luminance Curl': 'luma-curl',
    },
  });

  velFolder.addBinding(velFieldUi, 'blend', {
    label: 'Field Blend',
    options: {
      Add: 'add',
      Replace: 'replace',
    },
  });

  velFolder.addButton({ title: 'Import Vector Image' }).on('click', () => {
    promptImageFile(
      async (rgba, w, h, filename) => {
        const spec = decodeRgbaToVelocityField(rgba, w, h, {
          maxRes: 64,
          mode: velFieldUi.importMode,
          strength: state.velocityFieldStrength,
          blend: velFieldUi.blend,
          label: filename,
        });
        await engine.applyVelocityField(spec);
        engine.render();
        syncFromEngine();
        onNotice?.(
          `Applied velocity field from ${filename} (${spec.width}×${spec.height}, ${velFieldUi.importMode}).`,
        );
      },
      (err) => {
        onNotice?.(`Vector import failed: ${err instanceof Error ? err.message : String(err)}`);
      },
    );
  });

  velFolder.addButton({ title: 'Vortex Lattice' }).on('click', () => {
    const spec = generatePresetVelocityField(
      'vortex-lattice',
      32,
      state.velocityFieldStrength,
      velFieldUi.blend,
    );
    void engine
      .applyVelocityField(spec)
      .then(() => {
        engine.render();
        syncFromEngine();
      })
      .catch((err) => {
        onNotice?.(`Velocity field failed: ${err instanceof Error ? err.message : String(err)}`);
      });
  });

  velFolder.addButton({ title: 'Swirl Ring' }).on('click', () => {
    const spec = generatePresetVelocityField(
      'swirl-ring',
      32,
      state.velocityFieldStrength,
      velFieldUi.blend,
    );
    void engine
      .applyVelocityField(spec)
      .then(() => {
        engine.render();
        syncFromEngine();
      })
      .catch((err) => {
        onNotice?.(`Velocity field failed: ${err instanceof Error ? err.message : String(err)}`);
      });
  });

  // --- Display, Export & History ---
  const viewFolder = pane.addFolder({ title: 'Display & Export', expanded: true });
  viewFolder
    .addBinding(state, 'viewMode', {
      label: 'View',
      options: {
        Dye: 'dye',
        Thickness: 'thickness',
        'Show Disp': 'displacement',
        Velocity: 'velocity',
        Vorticity: 'vorticity',
        Pressure: 'pressure',
        Divergence: 'divergence',
      },
    })
    .on('change', (ev) => applyPatch({ viewMode: ev.value }));

  viewFolder
    .addBinding(state, 'opticalMode', {
      label: 'Optical',
      options: {
        'Marbling (Sharp K–M)': 'marbling',
        'Turbulent (Soft K–M)': 'turbulent',
      },
    })
    .on('change', (ev) => applyPatch({ opticalMode: ev.value }));

  viewFolder
    .addBinding(state, 'viewGain', { label: 'Gain', min: 0.1, max: 5.0, step: 0.1 })
    .on('change', (ev) => applyPatch({ viewGain: ev.value }));

  viewFolder
    .addBinding(state, 'tiledPreview', { label: '2×2 Tiled' })
    .on('change', (ev) => applyPatch({ tiledPreview: ev.value }));

  viewFolder
    .addBinding(state, 'exportDpi', {
      label: 'Export DPI',
      options: {
        '72 DPI': 72,
        '150 DPI': 150,
        '300 DPI (Print)': 300,
        '600 DPI': 600,
      },
    })
    .on('change', (ev) => applyPatch({ exportDpi: ev.value }));

  viewFolder.addButton({ title: 'Export PNG' }).on('click', () => {
    void exportPngFile(engine, { tiled: false }).catch((err) => {
      onNotice?.(`PNG export failed: ${err instanceof Error ? err.message : String(err)}`);
    });
  });

  viewFolder.addButton({ title: 'Export 2×2 PNG' }).on('click', () => {
    void exportPngFile(engine, { tiled: true }).catch((err) => {
      onNotice?.(`2×2 PNG export failed: ${err instanceof Error ? err.message : String(err)}`);
    });
  });

  const printUi: { size: number; replayInkRes: InkRes | 'current' } = {
    size: 4096,
    replayInkRes: 'current',
  };
  viewFolder.addBinding(printUi, 'size', {
    label: 'Print Size',
    options: {
      '2048px (2K)': 2048,
      '4096px (4K)': 4096,
      '8192px (8K)': 8192,
    },
  });
  viewFolder.addBinding(printUi, 'replayInkRes', {
    label: 'Print Ink Res',
    options: {
      Current: 'current',
      '1024×1024': 1024,
      '2048×2048': 2048,
    },
  });
  const printExportBtn = viewFolder.addButton({ title: 'Export 4K–8K Print' });
  let printAbortController: AbortController | null = null;
  printExportBtn.on('click', () => {
    if (printAbortController !== null) {
      printAbortController.abort();
      printExportBtn.disabled = true;
      printExportBtn.title = 'Cancelling…';
      onNotice?.('Cancelling print export…');
      return;
    }
    const controller = new AbortController();
    printAbortController = controller;
    printExportBtn.title = 'Cancel Print Export';
    onNotice?.(`Preparing ${printUi.size}px print export…`);
    void exportPrintPngFile(engine, {
      size: printUi.size,
      dpi: state.exportDpi,
      tiled: state.tiledPreview,
      replayInkRes: printUi.replayInkRes,
      signal: controller.signal,
      onProgress: (phase, done, total) => {
        if (controller.signal.aborted) return;
        const label = phase === 'replay' ? 'Replaying recipe' : 'Rendering tile';
        onNotice?.(`${label} (${done}/${total})…`);
      },
    })
      .then((res) => {
        onNotice?.(
          `Exported ${res.width}×${res.height} PNG at ${res.dpi} DPI (${res.tilesRendered} tiles, ${res.replayInkRes}² ink).`,
        );
      })
      .catch((err) => {
        if (controller.signal.aborted) {
          onNotice?.('Print export cancelled.');
        } else {
          onNotice?.(`Print export failed: ${err instanceof Error ? err.message : String(err)}`);
        }
      })
      .finally(() => {
        printAbortController = null;
        printExportBtn.title = 'Export 4K–8K Print';
        printExportBtn.disabled = false;
      });
  });

  viewFolder.addButton({ title: 'Export Recipe JSON' }).on('click', () => {
    try {
      exportRecipeFile(engine);
    } catch (err) {
      onNotice?.(`Recipe export failed: ${err instanceof Error ? err.message : String(err)}`);
    }
  });

  viewFolder.addButton({ title: 'Import Recipe JSON' }).on('click', () => {
    promptTextFile(
      '.json,application/json',
      async (jsonText, filename) => {
        await engine.importRecipeJson(jsonText);
        engine.render();
        syncFromEngine();
        onNotice?.(`Loaded recipe ${filename}.`);
      },
      (err) => {
        onNotice?.(`Recipe import failed: ${err instanceof Error ? err.message : String(err)}`);
      },
    );
  });

  const undoDepthBinding = viewFolder.addBinding(historyUi, 'undoDepth', {
    label: 'Undo Stack',
    readonly: true,
  });

  const undoPaneBtn = viewFolder.addButton({ title: 'Undo (Ctrl+Z)' });
  undoPaneBtn.disabled = !engine.canUndo();
  undoPaneBtn.on('click', () => {
    void engine
      .undo()
      .then((restored) => {
        if (restored) {
          engine.render();
          syncFromEngine();
        }
      })
      .catch((err) => {
        onNotice?.(`Undo failed: ${err instanceof Error ? err.message : String(err)}`);
      });
  });

  // --- Diagnostics ---
  const diagFolder = pane.addFolder({ title: 'Diagnostics', expanded: true });
  diagFolder.addBinding(diag, 'fps', { label: 'FPS', readonly: true, format: (v) => v.toFixed(0) });
  diagFolder.addBinding(diag, 'step', { label: 'Step', readonly: true, format: (v) => v.toFixed(0) });
  diagFolder.addBinding(diag, 'stepMs', { label: 'Step ms', readonly: true, format: (v) => v.toFixed(2) });
  diagFolder.addBinding(diag, 'maxDiv', { label: 'Max |∇·u|', readonly: true });
  diagFolder.addBinding(diag, 'ke', { label: 'Kinetic E', readonly: true });
  diagFolder.addBinding(diag, 'reynolds', { label: 'Reynolds', readonly: true });
  diagFolder.addBinding(diag, 'inkVol', { label: 'Ink Volume', readonly: true });
  diagFolder.addBinding(diag, 'mapErr', { label: 'Map Err', readonly: true });
  diagFolder.addBinding(diag, 'reinits', { label: 'Reinits', readonly: true, format: (v) => v.toFixed(0) });
  diagFolder.addBinding(diag, 'reinitTiles', { label: 'Reinit Tiles', readonly: true });
  diagFolder.addBinding(diag, 'nans', { label: 'NaN/Inf', readonly: true, format: (v) => v.toFixed(0) });

  const withSyncing = (fn: () => void) => {
    const prev = syncing;
    syncing = true;
    try {
      fn();
    } finally {
      syncing = prev;
    }
  };

  const syncUndoState = () => {
    historyUi.undoDepth = `${engine.getUndoDepth()}/${engine.getUndoCapacity()}`;
    undoPaneBtn.disabled = !engine.canUndo();
    withSyncing(() => {
      undoDepthBinding.refresh();
    });
  };

  const syncFromEngine = () => {
    withSyncing(() => {
      Object.assign(state, engine.getConfig());
      syncPaletteEditFromState();
      historyUi.undoDepth = `${engine.getUndoDepth()}/${engine.getUndoCapacity()}`;
      undoPaneBtn.disabled = !engine.canUndo();
      pane.refresh();
    });
  };

  const updateDiagnostics = (m: SimMetrics) => {
    const cfg = engine.getConfig();
    const tps = Math.max(1, m.inkRes >> 4);
    const totalTiles = tps * tps;
    diag.step = m.step;
    diag.fps = m.fps;
    diag.stepMs = m.lastStepMs;
    diag.maxDiv = m.maxDivergence.toExponential(2);
    diag.ke = m.kineticEnergy.toFixed(4);
    diag.reynolds = formatReynoldsNumber(
      computeReynoldsNumber(m.maxSpeed, cfg.viscosity, cfg.thicknessViscosity, m.totalInkVolume),
    );
    diag.inkVol = m.totalInkVolume.toFixed(4);
    diag.mapErr = m.maxMapDistortion.toFixed(3);
    diag.reinits = m.inkReinitCount;
    diag.reinitTiles = `${m.lastReinitTiles}/${totalTiles}`;
    diag.nans = m.nanCount;
    withSyncing(() => {
      diagFolder.refresh();
    });
  };

  return {
    syncFromEngine,
    syncUndoState,
    updateDiagnostics,
    dispose: () => pane.dispose(),
  };
}
