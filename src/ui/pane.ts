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
import { type InkRes, type SimConfig, type SimMetrics, type ToolMode } from '../sim/types';
import { SCENE_CATALOG, type SceneId } from '../sim/workflows';
import {
  exportPngFile,
  exportPrintPngFile,
  exportRecipeFile,
  promptImageFile,
  promptTextFile,
} from './export';
import type { CanvasViewport, SumiInputMode } from './viewport';

export interface PaneController {
  syncFromEngine(): void;
  syncToolControls(): void;
  syncUndoState(): void;
  updateDiagnostics(metrics: SimMetrics): void;
  dispose(): void;
}

export interface LoadingOverlayController {
  show(title: string, opts?: { detail?: string; onCancel?: () => void }): void;
  update(done: number, total: number, detail?: string): void;
  setCancelling(detail?: string): void;
  hide(): void;
}

export interface PaneOptions {
  onTogglePalette?: () => void;
  loadingOverlay?: LoadingOverlayController;
}

const TOOL_TITLES: Record<ToolMode, string> = {
  stir: 'Tool: Stir',
  dye: 'Tool: Paint',
  obstacle: 'Tool: Obstacle',
  drop: 'Tool: Drop',
  suminagashi: 'Tool: Sumi',
  comb: 'Tool: Comb',
  velocity: 'Tool: Vel',
};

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
  viewport: CanvasViewport,
  onNotice?: (message: string) => void,
  options?: PaneOptions,
): PaneController {
  const pane = new Pane({
    container,
    title: 'Controls',
    expanded: typeof window === 'undefined' ? true : window.innerWidth > 720,
  });

  const state: SimConfig = engine.getConfig();
  const initTps = Math.max(1, state.inkRes >> 4);
  const sceneUi: { scene: SceneId } = {
    scene: engine.getActiveScene(),
  };
  const sumiUi: { mode: SumiInputMode; alternateClear: boolean; nextTouch: string } = {
    mode: viewport.getSumiInputMode(),
    alternateClear: viewport.getSumiAlternateClear(),
    nextTouch: viewport.isSumiNextClear() ? 'Clear (Dashed)' : 'Ink (Solid)',
  };
  const velFieldUi: { importMode: VelocityImageMode; blend: VelocityFieldBlend } = {
    importMode: 'rg-vector',
    blend: 'add',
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

  // --- Unified Scene Picker (Marbling & Fluid/Turbulent Starting Points) ---
  const sceneFolder = pane.addFolder({ title: 'Scene', expanded: true });
  const sceneOptions: Record<string, SceneId> = {};
  for (const entry of SCENE_CATALOG) {
    sceneOptions[entry.label] = entry.id;
  }
  sceneFolder
    .addBinding(sceneUi, 'scene', {
      label: 'Scene',
      options: sceneOptions,
    })
    .on('change', (ev) => {
      if (syncing) return;
      void engine
        .loadScene(ev.value)
        .then(() => {
          viewport.resetSumiAlternation();
          engine.render();
          syncFromEngine();
        })
        .catch((err) => {
          onNotice?.(`Scene failed: ${err instanceof Error ? err.message : String(err)}`);
          syncFromEngine();
        });
    });

  // --- Contextual Active Tool Controls ---
  const toolFolder = pane.addFolder({
    title: TOOL_TITLES[viewport.getTool()],
    expanded: true,
  });

  // Shared Brush Radius (Stir, Paint, Obstacle, Vel)
  const brushRadiusBinding = toolFolder
    .addBinding(state, 'brushRadius', { label: 'Radius', min: 0.01, max: 0.25, step: 0.005 })
    .on('change', (ev) => applyPatch({ brushRadius: ev.value }));

  // Stir
  const stirStrengthBinding = toolFolder
    .addBinding(state, 'stirStrength', { label: 'Stir Force', min: 0.2, max: 5.0, step: 0.1 })
    .on('change', (ev) => applyPatch({ stirStrength: ev.value }));

  // Paint (Dye) palette shortcut
  const openPaletteBtn = options?.onTogglePalette
    ? toolFolder.addButton({ title: 'Palette Dock (C)' }).on('click', () => {
        options.onTogglePalette?.();
      })
    : null;

  // Obstacle
  const obstacleShapeBinding = toolFolder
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

  const obstacleAspectBinding = toolFolder
    .addBinding(state, 'obstacleAspect', { label: 'Aspect', min: 0.1, max: 1.0, step: 0.02 })
    .on('change', (ev) => applyPatch({ obstacleAspect: ev.value }));

  const obstacleAngleBinding = toolFolder
    .addBinding(state, 'obstacleAngle', { label: 'Angle (deg)', min: -180, max: 180, step: 5 })
    .on('change', (ev) => applyPatch({ obstacleAngle: ev.value }));

  const clearObstaclesBtn = toolFolder.addButton({ title: 'Clear Obstacles' }).on('click', () => {
    void engine.applyOp({ type: 'clear-obstacles' }).then(() => engine.render());
  });

  // Suminagashi mode controls
  const sumiModeBinding = toolFolder
    .addBinding(sumiUi, 'mode', {
      label: 'Sumi Mode',
      options: {
        'Contact (Hold)': 'contact',
        'Ring Stack (Click)': 'stack',
      },
    })
    .on('change', (ev) => {
      if (syncing) return;
      viewport.setSumiInputMode(ev.value);
    });

  const sumiAltClearBinding = toolFolder
    .addBinding(sumiUi, 'alternateClear', { label: 'Alt. Clear' })
    .on('change', (ev) => {
      if (syncing) return;
      viewport.setSumiAlternateClear(ev.value);
    });

  const sumiNextTouchBinding = toolFolder.addBinding(sumiUi, 'nextTouch', {
    label: 'Next Touch',
    readonly: true,
  });

  const sumiRingsBinding = toolFolder
    .addBinding(state, 'suminagashiRings', { label: 'Sumi Rings', min: 1, max: 12, step: 1 })
    .on('change', (ev) => applyPatch({ suminagashiRings: ev.value }));

  // Shared Drop & Sumi physics controls
  const dropModeBinding = toolFolder
    .addBinding(state, 'dropMode', {
      label: 'Drop Mode',
      options: {
        'Physics (Poisson)': 'physics',
        'Analytic (Jaffer)': 'analytic',
      },
    })
    .on('change', (ev) => applyPatch({ dropMode: ev.value }));

  const dropRadiusBinding = toolFolder
    .addBinding(state, 'dropRadius', { label: 'Drop Radius', min: 0.01, max: 0.2, step: 0.005 })
    .on('change', (ev) => applyPatch({ dropRadius: ev.value }));

  const dropThicknessBinding = toolFolder
    .addBinding(state, 'dropThickness', { label: 'Thickness', min: 0.1, max: 2.0, step: 0.05 })
    .on('change', (ev) => applyPatch({ dropThickness: ev.value }));

  const dropSurfactantBinding = toolFolder
    .addBinding(state, 'dropSurfactant', { label: 'Surfactant', min: 0.1, max: 3.0, step: 0.05 })
    .on('change', (ev) => applyPatch({ dropSurfactant: ev.value }));

  const surfacePressureBinding = toolFolder
    .addBinding(state, 'surfacePressure', { label: 'Surf Pressure', min: 0, max: 4.0, step: 0.1 })
    .on('change', (ev) => applyPatch({ surfacePressure: ev.value }));

  // Drop-only Stone generator controls
  const numDropsBinding = toolFolder
    .addBinding(state, 'numDrops', { label: 'Stone Drops', min: 1, max: 200, step: 1 })
    .on('change', (ev) => applyPatch({ numDrops: ev.value }));

  const refreshDropsBtn = toolFolder.addButton({ title: 'Refresh drops' }).on('click', () => {
    void engine.refreshDrops().then(() => {
      viewport.resetSumiAlternation();
      engine.render();
      syncFromEngine();
    });
  });

  // Shared Clear Ink button (Paint, Drop, Sumi)
  const clearInkBtn = toolFolder.addButton({ title: 'Clear Ink' }).on('click', () => {
    void engine.applyOp({ type: 'clear-ink' }).then(() => {
      viewport.resetSumiAlternation();
      engine.render();
      syncFromEngine();
    });
  });

  // Comb tool controls
  const combModeBinding = toolFolder
    .addBinding(state, 'combMode', {
      label: 'Comb Mode',
      options: {
        'Analytic (Mixwell RDF)': 'analytic',
        'Hybrid (RDF + Wake)': 'hybrid',
        'Physical (Moving Tines)': 'physical',
      },
    })
    .on('change', (ev) => applyPatch({ combMode: ev.value }));

  const combTinesBinding = toolFolder
    .addBinding(state, 'combTines', { label: 'Tines', min: 1, max: 32, step: 1 })
    .on('change', (ev) => applyPatch({ combTines: ev.value }));

  const combSpacingBinding = toolFolder
    .addBinding(state, 'combSpacing', { label: 'Tine Spacing', min: 0.01, max: 0.2, step: 0.005 })
    .on('change', (ev) => applyPatch({ combSpacing: ev.value }));

  const combTineRadiusBinding = toolFolder
    .addBinding(state, 'combTineRadius', { label: 'Tine Radius', min: 0.002, max: 0.05, step: 0.001 })
    .on('change', (ev) => applyPatch({ combTineRadius: ev.value }));

  const combTineWidthScaleBinding = toolFolder
    .addBinding(state, 'combTineWidthScale', { label: 'Width Scale', min: 0.2, max: 3.0, step: 0.05 })
    .on('change', (ev) => applyPatch({ combTineWidthScale: ev.value }));

  const combWakeStrengthBinding = toolFolder
    .addBinding(state, 'combWakeStrength', { label: 'Wake Force', min: 0, max: 4.0, step: 0.1 })
    .on('change', (ev) => applyPatch({ combWakeStrength: ev.value }));

  const combPatternBinding = toolFolder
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

  const applyPatternBtn = toolFolder.addButton({ title: 'Apply Pattern' }).on('click', () => {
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

  const importSvgBtn = toolFolder.addButton({ title: 'Import SVG file' }).on('click', () => {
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

  const resetMarblingBtn = toolFolder.addButton({ title: 'Reset marbling' }).on('click', () => {
    void engine
      .resetMarbling()
      .then(() => {
        viewport.resetSumiAlternation();
        engine.render();
        syncFromEngine();
      })
      .catch((err) => {
        onNotice?.(`Reset failed: ${err instanceof Error ? err.message : String(err)}`);
      });
  });

  // Velocity Field tool controls
  const velBrushModeBinding = toolFolder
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

  const velFieldStrengthBinding = toolFolder
    .addBinding(state, 'velocityFieldStrength', {
      label: 'Field Force',
      min: 0.1,
      max: 5.0,
      step: 0.1,
    })
    .on('change', (ev) => applyPatch({ velocityFieldStrength: ev.value }));

  const velImportModeBinding = toolFolder.addBinding(velFieldUi, 'importMode', {
    label: 'Import Mode',
    options: {
      'RG Vector Map': 'rg-vector',
      'Luminance Curl': 'luma-curl',
    },
  });

  const velBlendBinding = toolFolder.addBinding(velFieldUi, 'blend', {
    label: 'Field Blend',
    options: {
      Add: 'add',
      Replace: 'replace',
    },
  });

  const importVectorBtn = toolFolder.addButton({ title: 'Import Vector Image' }).on('click', () => {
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

  const vortexLatticeBtn = toolFolder.addButton({ title: 'Vortex Lattice' }).on('click', () => {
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

  const swirlRingBtn = toolFolder.addButton({ title: 'Swirl Ring' }).on('click', () => {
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

  const importRecipeBtn = viewFolder.addButton({ title: 'Import Recipe JSON' });
  let recipeAbortController: AbortController | null = null;
  let disposed = false;
  importRecipeBtn.on('click', () => {
    if (disposed || recipeAbortController !== null || engine.gpu.isLost) return;
    promptTextFile(
      '.json,application/json',
      async (jsonText, filename) => {
        if (disposed || recipeAbortController !== null || engine.gpu.isLost) return;
        const controller = new AbortController();
        recipeAbortController = controller;
        importRecipeBtn.disabled = true;
        importRecipeBtn.title = 'Loading Recipe…';
        options?.loadingOverlay?.show(`Loading ${filename}`, {
          detail: 'Validating recipe…',
          onCancel: () => {
            controller.abort();
            options?.loadingOverlay?.setCancelling('Cancelling & restoring previous state…');
          },
        });
        try {
          await engine.importRecipeJson(jsonText, {
            signal: controller.signal,
            onProgress: (done, total, detail) => {
              if (disposed || controller.signal.aborted) return;
              options?.loadingOverlay?.update(done, total, detail);
            },
          });
          if (disposed) return;
          viewport.resetSumiAlternation();
          if (!engine.isBusy() && !engine.gpu.isLost) {
            engine.render();
          }
          syncFromEngine();
          onNotice?.(`Loaded recipe ${filename}.`);
        } catch (err) {
          if (disposed) return;
          if (!engine.isBusy() && !engine.gpu.isLost) {
            engine.render();
          }
          syncFromEngine();
          if (controller.signal.aborted) {
            onNotice?.('Recipe import cancelled.');
          } else {
            onNotice?.(`Recipe import failed: ${err instanceof Error ? err.message : String(err)}`);
          }
        } finally {
          recipeAbortController = null;
          if (!disposed) {
            importRecipeBtn.title = 'Import Recipe JSON';
            importRecipeBtn.disabled = false;
          }
          options?.loadingOverlay?.hide();
        }
      },
      (err) => {
        if (disposed) return;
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

  // --- Domain, Fluid Solver & Curl Noise (collapsed by default) ---
  const fluidFolder = pane.addFolder({ title: 'Domain & Fluid', expanded: false });
  fluidFolder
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

  fluidFolder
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

  fluidFolder
    .addBinding(state, 'bcX', {
      label: 'BC X',
      options: { Periodic: 'periodic', Walled: 'walled', 'Inflow/Out': 'inflow' },
    })
    .on('change', (ev) => applyPatch({ bcX: ev.value }));

  fluidFolder
    .addBinding(state, 'bcY', {
      label: 'BC Y',
      options: { Periodic: 'periodic', Walled: 'walled', 'Inflow/Out': 'inflow' },
    })
    .on('change', (ev) => applyPatch({ bcY: ev.value }));

  fluidFolder
    .addBinding(state, 'wallSlip', {
      label: 'Wall Slip',
      options: { 'Free-Slip': 'free-slip', 'No-Slip': 'no-slip' },
    })
    .on('change', (ev) => applyPatch({ wallSlip: ev.value }));

  const inflowSpeedBinding = fluidFolder
    .addBinding(state, 'inflowSpeed', { label: 'Inflow U', min: 0, max: 2.0, step: 0.05 })
    .on('change', (ev) => applyPatch({ inflowSpeed: ev.value }));

  fluidFolder.addBlade({ view: 'separator' });

  fluidFolder
    .addBinding(state, 'advectionMode', {
      label: 'Advection',
      options: {
        'Covector LFM': 'lfm',
        'Semi-Lagrangian': 'semi-lagrangian',
      },
    })
    .on('change', (ev) => applyPatch({ advectionMode: ev.value }));

  const lfmWindowBinding = fluidFolder
    .addBinding(state, 'lfmWindow', { label: 'LFM Window', min: 1, max: 16, step: 1 })
    .on('change', (ev) => applyPatch({ lfmWindow: ev.value }));

  fluidFolder
    .addBinding(state, 'reinitThreshold', { label: 'Reinit Err', min: 0.1, max: 2.0, step: 0.05 })
    .on('change', (ev) => applyPatch({ reinitThreshold: ev.value }));

  fluidFolder
    .addBinding(state, 'localReinit', { label: 'Local Reinit' })
    .on('change', (ev) => applyPatch({ localReinit: ev.value }));

  fluidFolder
    .addBinding(state, 'buoyancy', { label: 'Buoyancy', min: 0, max: 5.0, step: 0.1 })
    .on('change', (ev) => applyPatch({ buoyancy: ev.value }));

  fluidFolder
    .addBinding(state, 'shearJetStrength', { label: 'Shear Jet', min: 0, max: 2.5, step: 0.05 })
    .on('change', (ev) => applyPatch({ shearJetStrength: ev.value }));

  const shearJetBandsBinding = fluidFolder
    .addBinding(state, 'shearJetBands', { label: 'Jet Bands', min: 1, max: 8, step: 1 })
    .on('change', (ev) => applyPatch({ shearJetBands: ev.value }));

  fluidFolder
    .addBinding(state, 'dt', { label: 'dt', min: 0.002, max: 0.033, step: 0.001 })
    .on('change', (ev) => applyPatch({ dt: ev.value }));

  fluidFolder
    .addBinding(state, 'damping', { label: 'Damping', min: 0, max: 3.0, step: 0.01 })
    .on('change', (ev) => applyPatch({ damping: ev.value }));

  const fmtSmallCoeff = (v: number) => (v > 0 && v < 0.001 ? v.toFixed(5) : v.toFixed(4));

  fluidFolder
    .addBinding(state, 'viscosity', {
      label: 'Viscosity',
      min: 0,
      max: 0.01,
      step: 0.00002,
      format: fmtSmallCoeff,
    })
    .on('change', (ev) => applyPatch({ viscosity: ev.value }));

  fluidFolder
    .addBinding(state, 'thicknessViscosity', {
      label: 'Ink Viscosity',
      min: 0,
      max: 0.01,
      step: 0.00002,
      format: fmtSmallCoeff,
    })
    .on('change', (ev) => applyPatch({ thicknessViscosity: ev.value }));

  fluidFolder
    .addBinding(state, 'inkDiffusion', {
      label: 'Ink Diffusion',
      min: 0,
      max: 0.005,
      step: 0.00002,
      format: fmtSmallCoeff,
    })
    .on('change', (ev) => applyPatch({ inkDiffusion: ev.value }));

  fluidFolder
    .addBinding(state, 'mgpcgIters', { label: 'MGPCG Iters', min: 0, max: 16, step: 1 })
    .on('change', (ev) => applyPatch({ mgpcgIters: ev.value }));

  fluidFolder.addBlade({ view: 'separator' });

  fluidFolder
    .addBinding(state, 'curlNoiseScale', { label: 'Noise Scale', min: 1, max: 16, step: 1 })
    .on('change', (ev) => applyPatch({ curlNoiseScale: ev.value }));

  fluidFolder
    .addBinding(state, 'curlNoiseStrength', { label: 'Noise Force', min: 0, max: 3.0, step: 0.05 })
    .on('change', (ev) => applyPatch({ curlNoiseStrength: ev.value }));

  fluidFolder.addButton({ title: 'Distort (D)' }).on('click', () => {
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

  // --- Diagnostics (collapsed by default for clean creative workspace; live DOM values stay synced) ---
  const diagFolder = pane.addFolder({ title: 'Diagnostics', expanded: false });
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

  const applyContextualVisibility = () => {
    const tool = viewport.getTool();
    const isStir = tool === 'stir';
    const isPaint = tool === 'dye';
    const isObstacle = tool === 'obstacle';
    const isDrop = tool === 'drop';
    const isSumi = tool === 'suminagashi';
    const isComb = tool === 'comb';
    const isVel = tool === 'velocity';
    const sumiContact = sumiUi.mode === 'contact';

    toolFolder.title = TOOL_TITLES[tool];

    brushRadiusBinding.hidden = !(isStir || isPaint || isObstacle || isVel);
    stirStrengthBinding.hidden = !isStir;
    if (openPaletteBtn) openPaletteBtn.hidden = !isPaint;

    obstacleShapeBinding.hidden = !isObstacle;
    obstacleAspectBinding.hidden = !(isObstacle && state.obstacleShape !== 'circle');
    obstacleAngleBinding.hidden = !(isObstacle && state.obstacleShape !== 'circle');
    clearObstaclesBtn.hidden = !isObstacle;

    sumiModeBinding.hidden = !isSumi;
    sumiAltClearBinding.hidden = !(isSumi && sumiContact);
    sumiNextTouchBinding.hidden = !(isSumi && sumiContact);
    sumiRingsBinding.hidden = !(isSumi && !sumiContact);

    dropModeBinding.hidden = !(isDrop || isSumi);
    dropRadiusBinding.hidden = !(isDrop || isSumi);
    dropThicknessBinding.hidden = !(isDrop || isSumi);
    dropSurfactantBinding.hidden = !(isDrop || isSumi);
    surfacePressureBinding.hidden = !(isDrop || isSumi);
    numDropsBinding.hidden = !isDrop;
    refreshDropsBtn.hidden = !isDrop;
    clearInkBtn.hidden = !(isPaint || isDrop || isSumi);

    combModeBinding.hidden = !isComb;
    combTinesBinding.hidden = !isComb;
    combSpacingBinding.hidden = !isComb;
    combTineRadiusBinding.hidden = !isComb;
    combTineWidthScaleBinding.hidden = !isComb;
    combWakeStrengthBinding.hidden = !(isComb && state.combMode !== 'analytic');
    combPatternBinding.hidden = !isComb;
    applyPatternBtn.hidden = !isComb;
    importSvgBtn.hidden = !isComb;
    resetMarblingBtn.hidden = !isComb;

    velBrushModeBinding.hidden = !isVel;
    velFieldStrengthBinding.hidden = !isVel;
    velImportModeBinding.hidden = !isVel;
    velBlendBinding.hidden = !isVel;
    importVectorBtn.hidden = !isVel;
    vortexLatticeBtn.hidden = !isVel;
    swirlRingBtn.hidden = !isVel;

    // Contextual sub-controls inside Domain & Fluid
    inflowSpeedBinding.hidden = !(state.bcX === 'inflow' || state.bcY === 'inflow');
    lfmWindowBinding.hidden = state.advectionMode !== 'lfm';
    shearJetBandsBinding.hidden = state.shearJetStrength <= 0;
  };

  const syncToolControls = () => {
    withSyncing(() => {
      sumiUi.mode = viewport.getSumiInputMode();
      sumiUi.alternateClear = viewport.getSumiAlternateClear();
      sumiUi.nextTouch = viewport.isSumiNextClear() ? 'Clear (Dashed)' : 'Ink (Solid)';
      applyContextualVisibility();
      toolFolder.refresh();
    });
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
      sceneUi.scene = engine.getActiveScene();
      sumiUi.mode = viewport.getSumiInputMode();
      sumiUi.alternateClear = viewport.getSumiAlternateClear();
      sumiUi.nextTouch = viewport.isSumiNextClear() ? 'Clear (Dashed)' : 'Ink (Solid)';
      historyUi.undoDepth = `${engine.getUndoDepth()}/${engine.getUndoCapacity()}`;
      undoPaneBtn.disabled = !engine.canUndo();
      applyContextualVisibility();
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

  const unsubTool = viewport.onToolChange(() => {
    syncToolControls();
  });
  const unsubSumi = viewport.onSumiStateChange(() => {
    syncToolControls();
  });

  applyContextualVisibility();

  return {
    syncFromEngine,
    syncToolControls,
    syncUndoState,
    updateDiagnostics,
    dispose: () => {
      disposed = true;
      recipeAbortController?.abort();
      printAbortController?.abort();
      options?.loadingOverlay?.hide();
      unsubTool();
      unsubSumi();
      pane.dispose();
    },
  };
}
