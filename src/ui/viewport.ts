import type { SimulationEngine } from '../sim/engine';
import { hexToRgbNormalized, type ToolMode } from '../sim/types';

export class CanvasViewport {
  private readonly viewportEl: HTMLElement;
  private readonly canvas: HTMLCanvasElement;
  private readonly cursorRing: HTMLElement;
  private readonly engine: SimulationEngine;

  private tool: ToolMode = 'stir';
  private zoom = 1.0;
  private panX = 0;
  private panY = 0;
  private spaceHeld = false;
  private isPanning = false;
  private isDrawing = false;
  private eraseMode = false;
  private lastClientX = 0;
  private lastClientY = 0;
  private lastTrayX = 0;
  private lastTrayY = 0;

  constructor(
    viewportEl: HTMLElement,
    canvas: HTMLCanvasElement,
    cursorRing: HTMLElement,
    engine: SimulationEngine,
  ) {
    this.viewportEl = viewportEl;
    this.canvas = canvas;
    this.cursorRing = cursorRing;
    this.engine = engine;

    this.resize();
    window.addEventListener('resize', () => this.resize());
    this.bindEvents();
  }

  setTool(tool: ToolMode): void {
    this.tool = tool;
  }

  getTool(): ToolMode {
    return this.tool;
  }

  resetCamera(): void {
    this.zoom = 1.0;
    this.panX = 0;
    this.panY = 0;
    this.applyTransform();
  }

  resize(): void {
    const pad = 88;
    const availW = Math.max(240, this.viewportEl.clientWidth - pad * 2);
    const availH = Math.max(240, this.viewportEl.clientHeight - pad * 2);
    const cssSize = Math.floor(Math.min(availW, availH, 920));
    const dpr = Math.min(window.devicePixelRatio || 1, 2);

    this.canvas.style.width = `${cssSize}px`;
    this.canvas.style.height = `${cssSize}px`;
    this.engine.gpu.resizeCanvas(Math.round(cssSize * dpr), Math.round(cssSize * dpr));
    this.applyTransform();
    this.engine.render();
  }

  private applyTransform(): void {
    this.canvas.style.transform = `translate(${this.panX}px, ${this.panY}px) scale(${this.zoom})`;
  }

  private clientToTray(clientX: number, clientY: number): [number, number] {
    const rect = this.canvas.getBoundingClientRect();
    const x = (clientX - rect.left) / Math.max(rect.width, 1);
    const y = 1.0 - (clientY - rect.top) / Math.max(rect.height, 1);
    return [x, y];
  }

  private updateCursorRing(clientX: number, clientY: number, visible: boolean): void {
    if (!visible || this.isPanning || this.spaceHeld) {
      this.cursorRing.style.display = 'none';
      return;
    }
    const rect = this.canvas.getBoundingClientRect();
    const radiusPx = this.engine.getConfig().brushRadius * rect.width;
    this.cursorRing.style.display = 'block';
    this.cursorRing.style.left = `${clientX}px`;
    this.cursorRing.style.top = `${clientY}px`;
    this.cursorRing.style.width = `${Math.max(8, radiusPx * 2)}px`;
    this.cursorRing.style.height = `${Math.max(8, radiusPx * 2)}px`;
  }

  private bindEvents(): void {
    window.addEventListener('keydown', (e) => {
      if (e.code === 'Space' && !isTypingTarget(e.target)) {
        this.spaceHeld = true;
        this.viewportEl.classList.add('panning');
      }
    });
    window.addEventListener('keyup', (e) => {
      if (e.code === 'Space') {
        this.spaceHeld = false;
        if (!this.isPanning) {
          this.viewportEl.classList.remove('panning');
        }
      }
    });

    this.viewportEl.addEventListener(
      'wheel',
      (e) => {
        e.preventDefault();
        const factor = e.deltaY < 0 ? 1.12 : 1 / 1.12;
        this.zoom = Math.max(0.4, Math.min(8.0, this.zoom * factor));
        this.applyTransform();
        this.updateCursorRing(e.clientX, e.clientY, true);
      },
      { passive: false },
    );

    this.canvas.addEventListener('contextmenu', (e) => e.preventDefault());

    this.canvas.addEventListener('pointerdown', (e) => {
      this.canvas.setPointerCapture(e.pointerId);
      this.lastClientX = e.clientX;
      this.lastClientY = e.clientY;

      if (e.button === 1 || this.spaceHeld) {
        this.isPanning = true;
        this.viewportEl.classList.add('panning');
        this.updateCursorRing(e.clientX, e.clientY, false);
        return;
      }

      this.isDrawing = true;
      this.eraseMode = e.button === 2 || e.altKey;
      const [tx, ty] = this.clientToTray(e.clientX, e.clientY);
      this.lastTrayX = tx;
      this.lastTrayY = ty;
      void this.applyPointAction(tx, ty);
    });

    this.canvas.addEventListener('pointermove', (e) => {
      this.updateCursorRing(e.clientX, e.clientY, true);

      if (this.isPanning) {
        this.panX += e.clientX - this.lastClientX;
        this.panY += e.clientY - this.lastClientY;
        this.lastClientX = e.clientX;
        this.lastClientY = e.clientY;
        this.applyTransform();
        return;
      }

      if (!this.isDrawing) return;
      const [tx, ty] = this.clientToTray(e.clientX, e.clientY);
      void this.applyDragAction(this.lastTrayX, this.lastTrayY, tx, ty);
      this.lastTrayX = tx;
      this.lastTrayY = ty;
    });

    const endPointer = (e: PointerEvent) => {
      if (this.canvas.hasPointerCapture(e.pointerId)) {
        this.canvas.releasePointerCapture(e.pointerId);
      }
      this.isPanning = false;
      this.isDrawing = false;
      if (!this.spaceHeld) {
        this.viewportEl.classList.remove('panning');
      }
    };

    this.canvas.addEventListener('pointerup', endPointer);
    this.canvas.addEventListener('pointercancel', endPointer);
    this.canvas.addEventListener('pointerleave', () => {
      this.cursorRing.style.display = 'none';
    });
  }

  private async applyPointAction(x: number, y: number): Promise<void> {
    const cfg = this.engine.getConfig();
    if (this.tool === 'dye') {
      await this.engine.applyOp({
        type: 'splat-dye',
        x,
        y,
        radius: cfg.brushRadius,
        color: hexToRgbNormalized(cfg.dyeColor),
      });
      this.engine.render();
    } else if (this.tool === 'obstacle') {
      await this.engine.applyOp({
        type: 'set-obstacle',
        x,
        y,
        radius: cfg.brushRadius * 0.75,
        solid: !this.eraseMode,
      });
      this.engine.render();
    }
  }

  private async applyDragAction(x0: number, y0: number, x1: number, y1: number): Promise<void> {
    const cfg = this.engine.getConfig();
    if (this.tool === 'stir') {
      if (Math.hypot(x1 - x0, y1 - y0) < 1e-4) return;
      await this.engine.applyOp({
        type: 'stir',
        x0,
        y0,
        x1,
        y1,
        radius: cfg.brushRadius,
        strength: cfg.stirStrength,
      });
      this.engine.render();
    } else if (this.tool === 'dye') {
      await this.engine.applyOp({
        type: 'splat-dye',
        x: x1,
        y: y1,
        radius: cfg.brushRadius,
        color: hexToRgbNormalized(cfg.dyeColor),
      });
      this.engine.render();
    } else if (this.tool === 'obstacle') {
      await this.engine.applyOp({
        type: 'set-obstacle',
        x: x1,
        y: y1,
        radius: cfg.brushRadius * 0.75,
        solid: !this.eraseMode,
      });
      this.engine.render();
    }
  }
}

function isTypingTarget(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  const tag = target.tagName;
  return tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || target.isContentEditable;
}
