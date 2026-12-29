import type { SimulationEngine } from '../sim/engine';
import { computeEffectiveDropParams } from '../sim/dropMath';
import {
  DEFAULT_AIRFOIL_ASPECT,
  DEFAULT_ELLIPSE_ASPECT,
  OBSTACLE_RADIUS_MAX,
  OBSTACLE_RADIUS_MIN,
  buildAirfoilSvgPath,
} from '../sim/obstacles';
import {
  type BoundaryMode,
  type ParametricObstacle,
  type RecipeOp,
  type ToolMode,
} from '../sim/types';

export interface TraySegment {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
}

const MOBILE_BREAKPOINT_PX = 720;
const MAX_STROKE_SEG_LEN = 0.25;

export function wrapUnit(v: number): number {
  return v - Math.floor(v);
}

/**
 * Converts a WheelEvent deltaY + deltaMode into a smooth exponential zoom multiplier
 * so both discrete mouse notches and high-frequency precision trackpads scale naturally.
 */
export function computeWheelZoomFactor(deltaY: number, deltaMode = 0): number {
  if (!Number.isFinite(deltaY) || deltaY === 0) return 1.0;
  const modeScale = deltaMode === 1 ? 16 : deltaMode === 2 ? 400 : 1;
  const deltaPx = Math.max(-120, Math.min(120, deltaY * modeScale));
  return Math.exp(-deltaPx * 0.0015);
}

export function mapCanvasPointToTray(u: number, v: number, tiled: boolean): [number, number] {
  if (!tiled) return [u, v];
  return [wrapUnit(u * 2.0), wrapUnit(v * 2.0)];
}

function splitAtIntegerSeam(seg: TraySegment, axis: 'x' | 'y'): TraySegment[] {
  const a0 = axis === 'x' ? seg.x0 : seg.y0;
  const a1 = axis === 'x' ? seg.x1 : seg.y1;
  if (a0 === a1) return [seg];

  const seam = a1 > a0 ? Math.floor(a0) + 1 : Math.ceil(a0) - 1;
  const crosses = a1 > a0 ? a0 < seam && a1 > seam : a0 > seam && a1 < seam;
  if (!crosses) return [seg];

  const t = (seam - a0) / (a1 - a0);
  const mx = axis === 'x' ? seam : seg.x0 + t * (seg.x1 - seg.x0);
  const my = axis === 'y' ? seam : seg.y0 + t * (seg.y1 - seg.y0);
  return [
    { x0: seg.x0, y0: seg.y0, x1: mx, y1: my },
    { x0: mx, y0: my, x1: seg.x1, y1: seg.y1 },
  ];
}

/**
 * Maps a canvas-space stroke (u0,v0)->(u1,v1) into one or more tray-space segments.
 * - Subdivides strokes longer than 0.25 tray units so periodic shortest_delta never wraps backwards.
 * - In 2x2 tiled preview, splits segments that cross a tile seam along non-periodic axes so both
 *   sides of the seam receive stamps cleanly.
 */
export function mapCanvasStrokeToTraySegments(
  u0: number,
  v0: number,
  u1: number,
  v1: number,
  tiled: boolean,
  bcX: BoundaryMode = 'periodic',
  bcY: BoundaryMode = 'periodic',
): TraySegment[] {
  const scale = tiled ? 2.0 : 1.0;
  const rawX0 = u0 * scale;
  const rawY0 = v0 * scale;
  const rawX1 = u1 * scale;
  const rawY1 = v1 * scale;

  const dx = rawX1 - rawX0;
  const dy = rawY1 - rawY0;
  const steps = Math.max(1, Math.ceil(Math.max(Math.abs(dx), Math.abs(dy)) / MAX_STROKE_SEG_LEN));

  const pieces: TraySegment[] = [];
  for (let s = 0; s < steps; s++) {
    const t0 = s / steps;
    const t1 = (s + 1) / steps;
    let chunk: TraySegment[] = [
      {
        x0: rawX0 + dx * t0,
        y0: rawY0 + dy * t0,
        x1: rawX0 + dx * t1,
        y1: rawY0 + dy * t1,
      },
    ];

    if (tiled && bcX !== 'periodic') {
      chunk = chunk.flatMap((c) => splitAtIntegerSeam(c, 'x'));
    }
    if (tiled && bcY !== 'periodic') {
      chunk = chunk.flatMap((c) => splitAtIntegerSeam(c, 'y'));
    }

    for (const c of chunk) {
      if (!tiled) {
        pieces.push(c);
        continue;
      }
      const tileX = bcX === 'periodic' ? Math.floor(c.x0) : Math.floor(0.5 * (c.x0 + c.x1));
      const tileY = bcY === 'periodic' ? Math.floor(c.y0) : Math.floor(0.5 * (c.y0 + c.y1));
      pieces.push({
        x0: c.x0 - tileX,
        y0: c.y0 - tileY,
        x1: c.x1 - tileX,
        y1: c.y1 - tileY,
      });
    }
  }

  return pieces;
}

export function mapCanvasStrokeToTray(
  u0: number,
  v0: number,
  u1: number,
  v1: number,
  tiled: boolean,
): TraySegment {
  const segs = mapCanvasStrokeToTraySegments(u0, v0, u1, v1, tiled, 'periodic', 'periodic');
  return segs[0];
}

export class CanvasViewport {
  private readonly viewportEl: HTMLElement;
  private readonly canvas: HTMLCanvasElement;
  private readonly cursorRing: HTMLElement;
  private readonly cursorAirfoilSvg: SVGSVGElement;
  private readonly engine: SimulationEngine;
  private readonly resizeObserver: ResizeObserver | null;

  private tool: ToolMode = 'stir';
  private strokeTool: ToolMode = 'stir';
  private strokePigment = 0;
  private zoom = 1.0;
  private panX = 0;
  private panY = 0;
  private baseOffsetY = 0;
  private spaceHeld = false;
  private isPanning = false;
  private isDrawing = false;
  private eraseMode = false;
  private activePointerId: number | null = null;
  private lastClientX = 0;
  private lastClientY = 0;
  private pointerInside = false;
  private lastCanvasU = 0;
  private lastCanvasV = 0;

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
    this.cursorAirfoilSvg = this.createAirfoilPreviewSvg();
    this.cursorRing.replaceChildren(this.cursorAirfoilSvg);

    this.resize();
    window.addEventListener('resize', () => this.resize());
    if (typeof ResizeObserver !== 'undefined') {
      this.resizeObserver = new ResizeObserver(() => this.resize());
      this.resizeObserver.observe(this.viewportEl);
      const hud = document.getElementById('hud-top-left');
      const toolbar = document.getElementById('toolbar');
      if (hud) this.resizeObserver.observe(hud);
      if (toolbar) this.resizeObserver.observe(toolbar);
    } else {
      this.resizeObserver = null;
    }
    this.bindEvents();
  }

  private createAirfoilPreviewSvg(): SVGSVGElement {
    const svgNs = 'http://www.w3.org/2000/svg';
    const svg = document.createElementNS(svgNs, 'svg');
    svg.setAttribute('class', 'cursor-shape-svg');
    svg.setAttribute('viewBox', '-1 -1 2 2');
    svg.setAttribute('aria-hidden', 'true');
    svg.style.display = 'none';

    const d = buildAirfoilSvgPath(DEFAULT_AIRFOIL_ASPECT);
    const shadow = document.createElementNS(svgNs, 'path');
    shadow.setAttribute('d', d);
    shadow.setAttribute('fill', 'none');
    shadow.setAttribute('stroke', 'rgba(0, 0, 0, 0.65)');
    shadow.setAttribute('stroke-width', '3');
    shadow.setAttribute('vector-effect', 'non-scaling-stroke');

    const outline = document.createElementNS(svgNs, 'path');
    outline.setAttribute('d', d);
    outline.setAttribute('fill', 'none');
    outline.setAttribute('stroke', 'rgba(255, 255, 255, 0.8)');
    outline.setAttribute('stroke-width', '1.5');
    outline.setAttribute('vector-effect', 'non-scaling-stroke');

    svg.append(shadow, outline);
    return svg;
  }

  setTool(tool: ToolMode): void {
    this.tool = tool;
    this.syncCursorRing();
  }

  getTool(): ToolMode {
    return this.tool;
  }

  syncCursorRing(): void {
    if (this.pointerInside) {
      this.updateCursorRing(this.lastClientX, this.lastClientY, true);
    }
  }

  resetCamera(): void {
    this.zoom = 1.0;
    this.panX = 0;
    this.panY = 0;
    this.applyTransform();
  }

  resize(): void {
    const vw = this.viewportEl.clientWidth || window.innerWidth;
    const vh = this.viewportEl.clientHeight || window.innerHeight;
    if (vw <= 0 || vh <= 0) return;

    const hudRect = document.getElementById('hud-top-left')?.getBoundingClientRect();
    const tbRect = document.getElementById('toolbar')?.getBoundingClientRect();

    const isMobile = vw <= MOBILE_BREAKPOINT_PX;
    const gap = isMobile ? 10 : 14;
    const topInset = hudRect && hudRect.height > 0 ? Math.ceil(hudRect.bottom) + gap : 56;
    const bottomInset = tbRect && tbRect.height > 0 ? Math.ceil(vh - tbRect.top) + gap : 76;
    const sidePad = isMobile ? 10 : 28;

    const availW = Math.max(80, vw - sidePad * 2);
    const availH = Math.max(80, vh - topInset - bottomInset);
    const cssSize = Math.floor(Math.min(availW, availH, 920));
    const dpr = Math.min(window.devicePixelRatio || 1, 2);

    // Center the square tray inside the open vertical region [topInset, vh - bottomInset]
    this.baseOffsetY = Math.round((topInset - bottomInset) * 0.5);

    this.canvas.style.width = `${cssSize}px`;
    this.canvas.style.height = `${cssSize}px`;
    this.engine.gpu.resizeCanvas(Math.round(cssSize * dpr), Math.round(cssSize * dpr));
    this.applyTransform();
    this.engine.markRenderDirty();
    this.engine.render();
  }

  private applyTransform(): void {
    this.canvas.style.transform = `translate(${this.panX}px, ${this.panY + this.baseOffsetY}px) scale(${this.zoom})`;
  }

  private clientToCanvasUV(clientX: number, clientY: number): [number, number] {
    const rect = this.canvas.getBoundingClientRect();
    const u = (clientX - rect.left) / Math.max(rect.width, 1);
    const v = 1.0 - (clientY - rect.top) / Math.max(rect.height, 1);
    return [u, v];
  }

  private updateCursorRing(clientX: number, clientY: number, visible: boolean): void {
    if (!visible || this.isPanning || this.spaceHeld) {
      this.cursorRing.style.display = 'none';
      return;
    }
    const cfg = this.engine.getConfig();
    const rect = this.canvas.getBoundingClientRect();
    const tileScale = cfg.tiledPreview ? 2.0 : 1.0;

    let trayRadius: number;
    let aspectY = 1.0;
    let rotationDeg = 0;
    let useAirfoilSvg = false;
    let borderColor = 'rgba(255, 255, 255, 0.72)';
    let borderStyle = 'solid';

    if (this.tool === 'drop' || this.tool === 'suminagashi') {
      const slot = this.engine.peekNextDropPigment();
      const pig = cfg.pigments[slot];
      const surf = Math.max(0.15, (pig?.surfactant ?? 1.0) * cfg.dropSurfactant);
      const eff = computeEffectiveDropParams(
        cfg.dropRadius,
        cfg.dropThickness,
        this.engine.getCachedTotalInkVolume(),
        cfg.surfacePressure,
        surf,
      );
      trayRadius = this.tool === 'suminagashi' ? eff.radius * 1.45 : eff.radius;
      borderColor = pig?.color ?? 'rgba(255, 255, 255, 0.85)';
      borderStyle = this.tool === 'suminagashi' ? 'dashed' : 'solid';
    } else if (this.tool === 'dye') {
      const slot =
        this.isDrawing && this.strokeTool === 'dye'
          ? this.strokePigment
          : this.engine.peekNextDropPigment();
      const pig = cfg.pigments[slot];
      trayRadius = cfg.brushRadius;
      borderColor = pig?.color ?? 'rgba(255, 255, 255, 0.72)';
    } else if (this.tool === 'obstacle') {
      trayRadius = Math.max(
        OBSTACLE_RADIUS_MIN,
        Math.min(OBSTACLE_RADIUS_MAX, cfg.brushRadius * 0.75),
      );
      if (cfg.obstacleShape === 'ellipse') {
        aspectY = DEFAULT_ELLIPSE_ASPECT;
        // Negate angle because fluid +Y is upward while CSS rotate() is clockwise (+Y downward)
        rotationDeg = -cfg.obstacleAngle;
      } else if (cfg.obstacleShape === 'airfoil') {
        useAirfoilSvg = true;
        rotationDeg = -cfg.obstacleAngle;
      }
    } else {
      trayRadius = cfg.brushRadius;
    }

    const radiusPx = (trayRadius / tileScale) * rect.width;
    const widthPx = Math.max(8, radiusPx * 2);
    const heightPx = useAirfoilSvg ? widthPx : Math.max(6, radiusPx * 2 * aspectY);

    this.cursorRing.classList.toggle('cursor-ring--svg', useAirfoilSvg);
    this.cursorRing.style.borderColor = useAirfoilSvg ? '' : borderColor;
    this.cursorRing.style.borderStyle = useAirfoilSvg ? '' : borderStyle;
    this.cursorAirfoilSvg.style.display = useAirfoilSvg ? 'block' : 'none';
    this.cursorRing.style.display = 'block';
    this.cursorRing.style.left = `${clientX}px`;
    this.cursorRing.style.top = `${clientY}px`;
    this.cursorRing.style.width = `${widthPx}px`;
    this.cursorRing.style.height = `${heightPx}px`;
    this.cursorRing.style.transform =
      rotationDeg !== 0
        ? `translate(-50%, -50%) rotate(${rotationDeg}deg)`
        : 'translate(-50%, -50%)';
  }

  private resetInputState(): void {
    this.activePointerId = null;
    this.isPanning = false;
    this.isDrawing = false;
    this.spaceHeld = false;
    this.pointerInside = false;
    this.viewportEl.classList.remove('panning');
    this.cursorRing.style.display = 'none';
  }

  private enqueueOps(ops: RecipeOp[]): void {
    this.engine.enqueueInteractiveOps(ops);
  }

  private bindEvents(): void {
    window.addEventListener('keydown', (e) => {
      if (e.code === 'Space' && !isTypingTarget(e.target)) {
        // Prevent Space from activating a focused toolbar button or Tweakpane checkbox
        e.preventDefault();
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
    window.addEventListener('blur', () => this.resetInputState());

    this.viewportEl.addEventListener(
      'wheel',
      (e) => {
        e.preventDefault();
        const factor = computeWheelZoomFactor(e.deltaY, e.deltaMode);
        this.zoom = Math.max(0.4, Math.min(8.0, this.zoom * factor));
        this.applyTransform();
        this.lastClientX = e.clientX;
        this.lastClientY = e.clientY;
        this.updateCursorRing(e.clientX, e.clientY, this.pointerInside);
      },
      { passive: false },
    );

    this.canvas.addEventListener('contextmenu', (e) => e.preventDefault());

    this.canvas.addEventListener('pointerdown', (e) => {
      // Ignore secondary touch/pen pointers while a primary stroke or pan is active
      if (this.activePointerId !== null) return;
      try {
        this.canvas.setPointerCapture(e.pointerId);
      } catch {
        // Synthetic or already-ended pointers may reject capture; continue safely
      }
      this.activePointerId = e.pointerId;
      this.lastClientX = e.clientX;
      this.lastClientY = e.clientY;
      this.pointerInside = e.pointerType !== 'touch';

      if (e.button === 1 || this.spaceHeld) {
        this.isPanning = true;
        this.viewportEl.classList.add('panning');
        this.updateCursorRing(e.clientX, e.clientY, false);
        return;
      }

      this.isDrawing = true;
      this.strokeTool = this.tool;
      this.eraseMode = e.button === 2 || e.altKey;
      if (this.strokeTool === 'dye') {
        this.strokePigment = this.engine.consumeNextDropPigment();
      }
      const [u, v] = this.clientToCanvasUV(e.clientX, e.clientY);
      this.lastCanvasU = u;
      this.lastCanvasV = v;
      const cfg = this.engine.getConfig();
      const [tx, ty] = mapCanvasPointToTray(u, v, cfg.tiledPreview);
      if (this.strokeTool === 'obstacle') {
        if (this.eraseMode) {
          this.engine.enqueueInteractiveRemoveObstacleAt(tx, ty);
        } else {
          const radius = Math.max(
            OBSTACLE_RADIUS_MIN,
            Math.min(OBSTACLE_RADIUS_MAX, cfg.brushRadius * 0.75),
          );
          const obstacle: ParametricObstacle =
            cfg.obstacleShape === 'circle'
              ? { shape: 'circle', x: tx, y: ty, radius }
              : {
                  shape: cfg.obstacleShape,
                  x: tx,
                  y: ty,
                  radius,
                  angle: (cfg.obstacleAngle * Math.PI) / 180,
                };
          this.engine.enqueueInteractiveAddObstacle(obstacle);
        }
      } else {
        this.enqueueOps(this.buildPointOps(tx, ty, this.strokeTool, this.eraseMode, cfg));
      }
      if (e.pointerType !== 'touch') {
        this.updateCursorRing(e.clientX, e.clientY, true);
      }
    });

    this.canvas.addEventListener('pointermove', (e) => {
      if (this.activePointerId !== null && e.pointerId !== this.activePointerId) {
        return;
      }
      if (e.pointerType !== 'touch') {
        this.pointerInside = true;
        this.lastClientX = e.clientX;
        this.lastClientY = e.clientY;
        this.updateCursorRing(e.clientX, e.clientY, true);
      }

      if (this.isPanning) {
        this.panX += e.clientX - this.lastClientX;
        this.panY += e.clientY - this.lastClientY;
        this.lastClientX = e.clientX;
        this.lastClientY = e.clientY;
        this.applyTransform();
        return;
      }

      if (!this.isDrawing) return;
      const cfg = this.engine.getConfig();
      const [u1, v1] = this.clientToCanvasUV(e.clientX, e.clientY);
      const segments = mapCanvasStrokeToTraySegments(
        this.lastCanvasU,
        this.lastCanvasV,
        u1,
        v1,
        cfg.tiledPreview,
        cfg.bcX,
        cfg.bcY,
      );
      this.lastCanvasU = u1;
      this.lastCanvasV = v1;
      this.enqueueOps(this.buildDragOps(segments, this.strokeTool, this.eraseMode, cfg));
    });

    const endPointer = (e: PointerEvent) => {
      if (e.pointerId !== this.activePointerId) return;
      try {
        if (this.canvas.hasPointerCapture(e.pointerId)) {
          this.canvas.releasePointerCapture(e.pointerId);
        }
      } catch {
        // Ignore if capture was already lost
      }
      this.activePointerId = null;
      this.isPanning = false;
      this.isDrawing = false;
      if (!this.spaceHeld) {
        this.viewportEl.classList.remove('panning');
      }
      this.syncCursorRing();
    };

    this.canvas.addEventListener('pointerup', endPointer);
    this.canvas.addEventListener('pointercancel', endPointer);
    this.canvas.addEventListener('lostpointercapture', endPointer);
    this.canvas.addEventListener('pointerleave', () => {
      this.pointerInside = false;
      this.cursorRing.style.display = 'none';
    });
  }

  private buildPointOps(
    x: number,
    y: number,
    tool: ToolMode,
    eraseMode: boolean,
    cfg: ReturnType<SimulationEngine['getConfig']>,
  ): RecipeOp[] {
    if (tool === 'dye') {
      return [
        {
          type: 'splat-dye',
          x,
          y,
          radius: cfg.brushRadius,
          pigment: this.strokePigment,
        },
      ];
    }
    if (tool === 'obstacle') {
      // Handled atomically in pointerdown via engine.enqueueInteractiveAddObstacle/RemoveObstacleAt
      return [];
    }
    if (tool === 'drop') {
      const pigment = eraseMode ? -1 : this.engine.consumeNextDropPigment();
      return [
        {
          type: 'drop',
          x,
          y,
          radius: cfg.dropRadius,
          pigment,
          thickness: pigment < 0 ? 0 : cfg.dropThickness,
          mode: cfg.dropMode,
        },
      ];
    }
    if (tool === 'suminagashi') {
      const pigment = this.engine.consumeNextDropPigment();
      return [
        {
          type: 'suminagashi',
          x,
          y,
          radius: cfg.dropRadius,
          rings: cfg.suminagashiRings,
          pigment,
          thickness: cfg.dropThickness,
          mode: cfg.dropMode,
        },
      ];
    }
    return [];
  }

  private buildDragOps(
    segments: TraySegment[],
    tool: ToolMode,
    _eraseMode: boolean,
    cfg: ReturnType<SimulationEngine['getConfig']>,
  ): RecipeOp[] {
    const ops: RecipeOp[] = [];
    for (const seg of segments) {
      if (tool === 'stir') {
        if (Math.hypot(seg.x1 - seg.x0, seg.y1 - seg.y0) < 1e-4) continue;
        ops.push({
          type: 'stir',
          x0: seg.x0,
          y0: seg.y0,
          x1: seg.x1,
          y1: seg.y1,
          radius: cfg.brushRadius,
          strength: cfg.stirStrength,
        });
      } else if (tool === 'dye') {
        ops.push({
          type: 'splat-dye',
          x: seg.x0,
          y: seg.y0,
          x1: seg.x1,
          y1: seg.y1,
          radius: cfg.brushRadius,
          pigment: this.strokePigment,
        });
      }
    }
    return ops;
  }
}

const NON_TEXT_INPUT_TYPES = new Set([
  'checkbox',
  'radio',
  'button',
  'submit',
  'reset',
  'range',
  'color',
  'file',
]);

function isTypingTarget(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  if (target.isContentEditable) return true;
  if (target.tagName === 'TEXTAREA') return true;
  if (target.tagName === 'INPUT') {
    const type = ((target as HTMLInputElement).type || 'text').toLowerCase();
    return !NON_TEXT_INPUT_TYPES.has(type);
  }
  return false;
}
