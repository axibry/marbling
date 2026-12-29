import { Pane } from 'tweakpane';
import type { SimulationEngine } from '../sim/engine';
import { clonePigments, type SimConfig, type SimMetrics } from '../sim/types';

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
    expanded: typeof window === 'undefined' ? true : window.innerWidth > 720,
  });

  const state: SimConfig = engine.getConfig();
  const initTps = Math.max(1, state.inkRes >> 4);
  const paletteEdit = {
    slot: 0,
    color: state.pigments[0]?.color ?? '#174b78',
    opacity: state.pigments[0]?.opacity ?? 0.65,
    density: state.pigments[0]?.density ?? 0.0,
    surfactant: state.pigments[0]?.surfactant ?? 1.0,
  };
  const diag = {
    step: 0,
    fps: 60,
    stepMs: 0,
    maxDiv: '0.00e+0',
    ke: '0.0000',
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
    paletteEdit.surfactant = p.surfactant;
  };

  const updateSelectedPigment = (patch: Partial<{ color: string; opacity: number; density: number; surfactant: number }>) => {
    if (syncing) return;
    const next = clonePigments(engine.getConfig().pigments);
    const idx = Math.max(0, Math.min(7, paletteEdit.slot));
    const target = { ...next[idx], ...patch };
    next[idx] = target;
    applyPatch({ pigments: next });
  };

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

  // --- Ink Drops & Suminagashi ---
  const dropFolder = pane.addFolder({ title: 'Ink Drops & Suminagashi', expanded: true });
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

  // --- Fluid Physics & Flow Maps ---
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
    .addBinding(state, 'obstacleShape', {
      label: 'Obstacle',
      options: {
        Cylinder: 'circle',
        Ellipse: 'ellipse',
        'NACA Airfoil': 'airfoil',
      },
    })
    .on('change', (ev) => applyPatch({ obstacleShape: ev.value }));

  toolFolder
    .addBinding(state, 'obstacleAngle', { label: 'Angle (deg)', min: -180, max: 180, step: 5 })
    .on('change', (ev) => applyPatch({ obstacleAngle: ev.value }));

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

  viewFolder.addButton({ title: 'Save PNG' }).on('click', () => {
    void engine.capturePNG({ size: Math.max(1024, engine.getConfig().inkRes) }).then((url) => {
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
  diagFolder.addBinding(diag, 'inkVol', { label: 'Ink Volume', readonly: true });
  diagFolder.addBinding(diag, 'mapErr', { label: 'Map Err', readonly: true });
  diagFolder.addBinding(diag, 'reinits', { label: 'Reinits', readonly: true, format: (v) => v.toFixed(0) });
  diagFolder.addBinding(diag, 'reinitTiles', { label: 'Reinit Tiles', readonly: true });
  diagFolder.addBinding(diag, 'nans', { label: 'NaN/Inf', readonly: true, format: (v) => v.toFixed(0) });

  const syncFromEngine = () => {
    syncing = true;
    Object.assign(state, engine.getConfig());
    syncPaletteEditFromState();
    pane.refresh();
    syncing = false;
  };

  const updateDiagnostics = (m: SimMetrics) => {
    const tps = Math.max(1, m.inkRes >> 4);
    const totalTiles = tps * tps;
    diag.step = m.step;
    diag.fps = m.fps;
    diag.stepMs = m.lastStepMs;
    diag.maxDiv = m.maxDivergence.toExponential(2);
    diag.ke = m.kineticEnergy.toFixed(4);
    diag.inkVol = m.totalInkVolume.toFixed(4);
    diag.mapErr = m.maxMapDistortion.toFixed(3);
    diag.reinits = m.inkReinitCount;
    diag.reinitTiles = `${m.lastReinitTiles}/${totalTiles}`;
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
