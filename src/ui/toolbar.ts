import type { SimulationEngine } from '../sim/engine';
import type { ToolMode } from '../sim/types';
import type { CanvasViewport } from './viewport';

export interface ToolbarController {
  sync(): void;
}

export function createToolbar(
  host: HTMLElement,
  engine: SimulationEngine,
  viewport: CanvasViewport,
  onSync: () => void,
): ToolbarController {
  const buttons = new Map<string, HTMLButtonElement>();

  const addButton = (
    id: string,
    label: string,
    kbd: string,
    onClick: () => void,
  ): HTMLButtonElement => {
    const btn = document.createElement('button');
    btn.className = 'tool-btn';
    btn.type = 'button';
    btn.dataset.toolId = id;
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

  addButton('stir', 'Stir', '1', () => selectTool('stir'));
  addButton('dye', 'Dye', '2', () => selectTool('dye'));
  addButton('obstacle', 'Obstacle', '3', () => selectTool('obstacle'));
  addButton('drop', 'Drop', '4', () => selectTool('drop'));
  addButton('suminagashi', 'Sumi', '5', () => selectTool('suminagashi'));
  addSep();

  const pauseBtn = addButton('pause', 'Pause', 'P', () => {
    if (engine.isPaused()) engine.resume();
    else engine.pause();
    onSync();
  });

  addButton('step', 'Step', '.', () => {
    engine.pause();
    void engine.step(1).then(() => {
      engine.render();
      onSync();
    });
  });

  addButton('reset', 'Reset', 'R', () => {
    void engine.reset().then(() => {
      engine.render();
      onSync();
    });
  });

  addSep();

  const tileBtn = addButton('tile', '2×2', 'T', () => {
    const cfg = engine.getConfig();
    void engine.setConfig({ tiledPreview: !cfg.tiledPreview }).then(() => {
      engine.render();
      onSync();
    });
  });

  addButton('fit', 'Fit', '0', () => viewport.resetCamera());

  const sync = () => {
    const activeTool = viewport.getTool();
    for (const tool of ['stir', 'dye', 'obstacle', 'drop', 'suminagashi'] as const) {
      buttons.get(tool)?.classList.toggle('active', activeTool === tool);
    }
    const paused = engine.isPaused();
    pauseBtn.innerHTML = `<span>${paused ? 'Run' : 'Pause'}</span><span class="tool-kbd">P</span>`;
    pauseBtn.classList.toggle('active', paused);
    tileBtn.classList.toggle('active', engine.getConfig().tiledPreview);
  };

  window.addEventListener('keydown', (e) => {
    if (e.target instanceof HTMLElement) {
      const tag = e.target.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;
    }
    if (e.metaKey || e.ctrlKey || e.altKey) return;

    switch (e.key.toLowerCase()) {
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
      case 'p':
        if (engine.isPaused()) engine.resume();
        else engine.pause();
        onSync();
        break;
      case '.':
        engine.pause();
        void engine.step(1).then(() => {
          engine.render();
          onSync();
        });
        break;
      case 'r':
        void engine.reset().then(() => {
          engine.render();
          onSync();
        });
        break;
      case 't': {
        const cfg = engine.getConfig();
        void engine.setConfig({ tiledPreview: !cfg.tiledPreview }).then(() => {
          engine.render();
          onSync();
        });
        break;
      }
      case '0':
        viewport.resetCamera();
        break;
    }
  });

  sync();
  return { sync };
}
