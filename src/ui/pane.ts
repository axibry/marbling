import { Pane } from 'tweakpane';
import type { SimulationEngine } from '../sim/engine';
import type { SimConfig, SimMetrics } from '../sim/types';

export interface PaneController {
  syncFromEngine(): void;
  updateDiagnostics(metrics: SimMetrics): void;
  dispose(): void;
}

export function createControlPane(
  container: HTMLElement,
  engine: SimulationEngine,
): PaneController {
  const pane = new Pane({
    container,
    title: 'Controls',
    expanded: typeof window === 'undefined' ? true : window.innerWidth > 768,
  });

  const state: SimConfig = engine.getConfig();
  const diag = {
    step: 0,
    fps: 60,
    stepMs: 0,
    maxDiv: '0.00e+0',
    ke: '0.0000',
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

  // --- Preset & Domain ---
  const domainFolder = pane.addFolder({ title: 'Domain & Preset', expanded: true });
  domainFolder
    .addBinding(state, 'preset', {
      label: 'Preset',
      options: {
        Swirl: 'swirl',
        'Vortex Pair': 'vortex-pair',
        'Shear Jet': 'shear-jet',
        'Channel Obstacle': 'channel-obstacle',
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

  // --- Fluid Physics ---
  const physFolder = pane.addFolder({ title: 'Fluid Solver', expanded: true });
  physFolder
    .addBinding(state, 'dt', { label: 'dt', min: 0.002, max: 0.033, step: 0.001 })
    .on('change', (ev) => applyPatch({ dt: ev.value }));

  physFolder
    .addBinding(state, 'damping', { label: 'Damping', min: 0, max: 3.0, step: 0.01 })
    .on('change', (ev) => applyPatch({ damping: ev.value }));

  physFolder
    .addBinding(state, 'viscosity', { label: 'Viscosity', min: 0, max: 0.01, step: 0.0001 })
    .on('change', (ev) => applyPatch({ viscosity: ev.value }));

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
    .addBinding(state, 'dyeColor', { label: 'Dye Color' })
    .on('change', (ev) => applyPatch({ dyeColor: ev.value }));

  toolFolder.addButton({ title: 'Clear Obstacles' }).on('click', () => {
    void engine.applyOp({ type: 'clear-obstacles' }).then(() => engine.render());
  });

  // --- Display ---
  const viewFolder = pane.addFolder({ title: 'Display & Export', expanded: true });
  viewFolder
    .addBinding(state, 'viewMode', {
      label: 'View',
      options: {
        Dye: 'dye',
        Velocity: 'velocity',
        Vorticity: 'vorticity',
        Pressure: 'pressure',
        Divergence: 'divergence',
      },
    })
    .on('change', (ev) => applyPatch({ viewMode: ev.value }));

  viewFolder
    .addBinding(state, 'viewGain', { label: 'Gain', min: 0.1, max: 5.0, step: 0.1 })
    .on('change', (ev) => applyPatch({ viewGain: ev.value }));

  viewFolder
    .addBinding(state, 'tiledPreview', { label: '2×2 Tiled' })
    .on('change', (ev) => applyPatch({ tiledPreview: ev.value }));

  viewFolder.addButton({ title: 'Save PNG' }).on('click', () => {
    void engine.capturePNG({ size: Math.max(1024, engine.getConfig().simRes) }).then((url) => {
      const a = document.createElement('a');
      a.href = url;
      a.download = `marbling-${engine.getConfig().preset}-${Date.now()}.png`;
      a.click();
    });
  });

  // --- Diagnostics ---
  const diagFolder = pane.addFolder({ title: 'Diagnostics', expanded: true });
  diagFolder.addBinding(diag, 'fps', { label: 'FPS', readonly: true, format: (v) => v.toFixed(0) });
  diagFolder.addBinding(diag, 'step', { label: 'Step', readonly: true, format: (v) => v.toFixed(0) });
  diagFolder.addBinding(diag, 'stepMs', { label: 'Step ms', readonly: true, format: (v) => v.toFixed(2) });
  diagFolder.addBinding(diag, 'maxDiv', { label: 'Max |∇·u|', readonly: true });
  diagFolder.addBinding(diag, 'ke', { label: 'Kinetic E', readonly: true });
  diagFolder.addBinding(diag, 'nans', { label: 'NaN/Inf', readonly: true, format: (v) => v.toFixed(0) });

  const syncFromEngine = () => {
    syncing = true;
    Object.assign(state, engine.getConfig());
    pane.refresh();
    syncing = false;
  };

  const updateDiagnostics = (m: SimMetrics) => {
    diag.step = m.step;
    diag.fps = m.fps;
    diag.stepMs = m.lastStepMs;
    diag.maxDiv = m.maxDivergence.toExponential(2);
    diag.ke = m.kineticEnergy.toFixed(4);
    diag.nans = m.nanCount;
    syncing = true;
    diagFolder.refresh();
    syncing = false;
  };

  return {
    syncFromEngine,
    updateDiagnostics,
    dispose: () => pane.dispose(),
  };
}
