import type { SimulationEngine } from '../sim/engine';
import type { ToolMode } from '../sim/types';
import { isTypingTarget, type CanvasViewport } from './viewport';

export interface ToolbarController {
  sync(): void;
}

export interface ToolbarOptions {
  onToggleTimeline?: () => void;
  isTimelineOpen?: () => boolean;
  onTogglePalette?: () => void;
  isPaletteOpen?: () => boolean;
}

export function createToolbar(
  host: HTMLElement,
  engine: SimulationEngine,
  viewport: CanvasViewport,
  onSync: () => void,
  onNotice?: (message: string) => void,
  options?: ToolbarOptions,
): ToolbarController {
  const buttons = new Map<string, HTMLButtonElement>();

  const reportError = (prefix: string, err: unknown) => {
    const msg = err instanceof Error ? err.message : String(err);
    console.error(`${prefix}:`, err);
    onNotice?.(`${prefix}: ${msg}`);
  };

  const addButton = (
    id: string,
    label: string,
    kbd: string,
    onClick: () => void,
    title?: string,
  ): HTMLButtonElement => {
    const btn = document.createElement('button');
    btn.className = 'tool-btn';
    btn.type = 'button';
    btn.dataset.toolId = id;
    if (title) btn.title = title;
    btn.innerHTML = `<span>${label}</span><span class="tool-kbd">${kbd}</span>`;
    btn.addEventListener('click', () => {
      onClick();
      btn.blur();
    });
    host.appendChild(btn);
    buttons.set(id, btn);
    return btn;
  };

  const addSep = () => {
    const sep = document.createElement('div');
    sep.className = 'tool-sep';
    host.appendChild(sep);
  };

  const selectTool = (tool: ToolMode) => {
    viewport.setTool(tool);
    sync();
  };

  const triggerDistort = () => {
    void engine
      .applyCurlNoise({ steps: engine.isPaused() ? 2 : 0 })
      .then(() => {
        engine.render();
        onSync();
      })
      .catch((err) => reportError('Curl noise failed', err));
  };

  const triggerUndo = () => {
    // Always invoke engine.undo() without a synchronous canUndo() short-circuit so queued
    // interactive strokes in pendingInteractiveOps drain first before checking stack depth.
    void engine
      .undo()
      .then((restored) => {
        if (restored) {
          engine.render();
          onSync();
        }
      })
      .catch((err) => reportError('Undo failed', err));
  };

  const triggerStep = () => {
    engine.pause();
    void engine
      .step(1)
      .then(() => {
        engine.render();
        onSync();
      })
      .catch((err) => reportError('Step failed', err));
  };

  const triggerReset = () => {
    void engine
      .reset()
      .then(() => {
        viewport.resetSumiAlternation();
        engine.render();
        onSync();
      })
      .catch((err) => reportError('Reset failed', err));
  };

  const triggerToggleTile = () => {
    const cfg = engine.getConfig();
    void engine
      .setConfig({ tiledPreview: !cfg.tiledPreview })
      .then(() => {
        engine.render();
        onSync();
      })
      .catch((err) => reportError('Tile toggle failed', err));
  };

  addButton(
    'stir',
    'Stir',
    '1',
    () => selectTool('stir'),
    'Push and swirl the fluid along your drag (1)',
  );
  addButton(
    'dye',
    'Paint',
    '2',
    () => selectTool('dye'),
    'Paint ink directly in-place without pushing surrounding ink (2)',
  );
  addButton(
    'obstacle',
    'Obstacle',
    '3',
    () => selectTool('obstacle'),
    'Click to place obstacle, drag existing obstacle to move, Right/Alt-click to remove (3)',
  );
  addButton(
    'drop',
    'Drop',
    '4',
    () => selectTool('drop'),
    'Drop ink that expands & displaces surrounding ink; Right/Alt-click for clear surfactant (4)',
  );
  addButton(
    'suminagashi',
    'Sumi',
    '5',
    () => selectTool('suminagashi'),
    'Hold to grow alternating ink & clear surfactant rings in real time; Right/Alt-click for clear surfactant (5)',
  );
  addButton(
    'comb',
    'Comb',
    '6',
    () => selectTool('comb'),
    'Sweep a multi-tine marbling rake through the tray (6)',
  );
  addButton(
    'velocity',
    'Vel',
    '7',
    () => selectTool('velocity'),
    'Direct velocity-field brush; Right/Alt-click flips vortex/radial sign (7)',
  );
  addSep();

  addButton('distort', 'Distort', 'D', triggerDistort, 'Inject divergence-free 2D Curl Noise (D)');
  const undoBtn = addButton('undo', 'Undo', '⌘Z', triggerUndo, 'Undo last action (Ctrl/Cmd+Z)');
  addSep();

  const pauseBtn = addButton('pause', 'Pause', 'P', () => {
    if (engine.isPaused()) engine.resume();
    else engine.pause();
    onSync();
  });

  addButton('step', 'Step', '.', triggerStep);
  addButton('reset', 'Reset', 'R', triggerReset);

  addSep();

  const tileBtn = addButton('tile', '2×2', 'T', triggerToggleTile);
  addButton('fit', 'Fit', '0', () => viewport.resetCamera());

  let paletteBtn: HTMLButtonElement | null = null;
  let timelineBtn: HTMLButtonElement | null = null;
  if (options?.onTogglePalette || options?.onToggleTimeline) {
    addSep();
    if (options.onTogglePalette) {
      paletteBtn = addButton(
        'palette',
        'Colors',
        'C',
        () => {
          options.onTogglePalette?.();
          sync();
        },
        'Toggle pigment palette dock (C)',
      );
    }
    if (options.onToggleTimeline) {
      timelineBtn = addButton(
        'timeline',
        'History',
        'H',
        () => {
          options.onToggleTimeline?.();
          sync();
        },
        'Toggle operation timeline drawer (H)',
      );
    }
  }

  const sync = () => {
    const activeTool = viewport.getTool();
    for (const tool of ['stir', 'dye', 'obstacle', 'drop', 'suminagashi', 'comb', 'velocity'] as const) {
      buttons.get(tool)?.classList.toggle('active', activeTool === tool);
    }
    undoBtn.disabled = !engine.canUndo();
    const paused = engine.isPaused();
    pauseBtn.innerHTML = `<span>${paused ? 'Run' : 'Pause'}</span><span class="tool-kbd">P</span>`;
    pauseBtn.classList.toggle('active', paused);
    tileBtn.classList.toggle('active', engine.getConfig().tiledPreview);
    paletteBtn?.classList.toggle('active', Boolean(options?.isPaletteOpen?.()));
    timelineBtn?.classList.toggle('active', Boolean(options?.isTimelineOpen?.()));
  };

  window.addEventListener('keydown', (e) => {
    if (isTypingTarget(e.target)) return;
    if (document.getElementById('loading-overlay')?.hidden === false) return;

    if ((e.metaKey || e.ctrlKey) && !e.altKey && !e.shiftKey && e.key.toLowerCase() === 'z') {
      e.preventDefault();
      triggerUndo();
      return;
    }

    if (e.target instanceof HTMLElement && e.target.tagName === 'SELECT') return;
    if (e.metaKey || e.ctrlKey || e.altKey) return;

    const key = e.key.toLowerCase();
    // Ignore auto-repeat on mutating/toggle shortcuts (especially D & R) so holding a key cannot
    // flood snapshots and overwrite undo history, while allowing '.' single-step hold.
    if (e.repeat && key !== '.') return;

    switch (key) {
      case '1':
        selectTool('stir');
        break;
      case '2':
        selectTool('dye');
        break;
      case '3':
        selectTool('obstacle');
        break;
      case '4':
        selectTool('drop');
        break;
      case '5':
        selectTool('suminagashi');
        break;
      case '6':
        selectTool('comb');
        break;
      case '7':
        selectTool('velocity');
        break;
      case 'd':
        triggerDistort();
        break;
      case 'p':
        if (engine.isPaused()) engine.resume();
        else engine.pause();
        onSync();
        break;
      case '.':
        triggerStep();
        break;
      case 'r':
        triggerReset();
        break;
      case 't':
        triggerToggleTile();
        break;
      case '0':
        viewport.resetCamera();
        break;
      case 'c':
        if (options?.onTogglePalette) {
          options.onTogglePalette();
          sync();
        }
        break;
      case 'h':
        if (options?.onToggleTimeline) {
          options.onToggleTimeline();
          sync();
        }
        break;
    }
  });

  sync();
  return { sync };
}
