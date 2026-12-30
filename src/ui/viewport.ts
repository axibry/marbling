import type { SimulationEngine } from '../sim/engine';
import {
  buildInteractiveCombPolylinePass,
  getCombTineOffsets,
} from '../sim/combMath';
import {
  SUMI_HOLD_INTERVAL_MS,
  computeEffectiveDropParams,
  computeSumiHoldPulse,
} from '../sim/dropMath';
import {
  VELOCITY_STAMP_MIN_INTERVAL_MS,
  computeDirectionalBrushDragStrength,
  computeStampVelocityBrushStrength,
  flipVelocityBrushMode,
  shouldEmitVelocityStamp,
  subdivideDirectionalBrushSegment,
} from '../sim/velocityField';
import {
  DEFAULT_AIRFOIL_ASPECT,
  DEFAULT_ELLIPSE_ASPECT,
  OBSTACLE_RADIUS_MAX,
  OBSTACLE_RADIUS_MIN,
  buildAirfoilSvgPath,
  computeDraggedObstaclePos,
  findObstacleAtPoint,
} from '../sim/obstacles';
import {
  type BoundaryMode,
  type CombPass,
  type CombStroke,
  type ParametricObstacle,
  type RecipeOp,
  type ToolMode,
} from '../sim/types';

export { computeDraggedObstaclePos };

export type SumiInputMode = 'contact' | 'stack';

export interface TraySegment {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
}

export interface CombPreviewTine {
  x: number;
  y: number;
  r: number;
}

const MOBILE_BREAKPOINT_PX = 720;
const MAX_STROKE_SEG_LEN = 0.25;
const COMB_MIN_POINT_STEP = 0.008;
const COMB_MIN_COMMIT_LEN = 0.004;
const MAX_TILED_COMB_STROKES = 512;
const OBSTACLE_DRAG_HIT_MARGIN = 0.015;
const OBSTACLE_DRAG_MIN_MOVE = 0.002;

export function wrapUnit(v: number): number {
  return v - Math.floor(v);
}

function shortestDragOffset(delta: number, periodic: boolean): number {
  if (!periodic) return delta;
  return delta - Math.round(delta);
}

/**
 * Computes symmetric multi-tine preview circle positions (relative to cursor center in CSS px)
 * perpendicular to the comb sweep direction `(dirX, dirY)`.
 */
export function computeCombPreviewTines(
  tineCount: number,
  spacingPx: number,
  radiusPx: number,
  dirX: number,
  dirY: number,
): CombPreviewTine[] {
  const len = Math.hypot(dirX, dirY);
  const nx = len > 1e-6 ? -dirY / len : 0;
  const ny = len > 1e-6 ? dirX / len : 1;
  const r = Math.max(1.5, radiusPx);
  const offsets = getCombTineOffsets(tineCount, spacingPx);
  return offsets.map((off) => ({
    x: nx * off + 0,
    y: ny * off + 0,
    r,
  }));
}

function clipSegmentToUnitBox(
  x0: number,
  y0: number,
  x1: number,
  y1: number,
  clipX: boolean,
  clipY: boolean,
): [number, number, number, number] | null {
  let t0 = 0;
  let t1 = 1;
  const dx = x1 - x0;
  const dy = y1 - y0;
  const clip = (p: number, q: number): boolean => {
    if (Math.abs(p) < 1e-12) return q >= 0;
    const r = q / p;
    if (p < 0) {
      if (r > t1) return false;
      if (r > t0) t0 = r;
    } else {
      if (r < t0) return false;
      if (r < t1) t1 = r;
    }
    return true;
  };
  if (clipX && (!clip(-dx, x0) || !clip(dx, 1 - x0))) return null;
  if (clipY && (!clip(-dy, y0) || !clip(dy, 1 - y0))) return null;
  if (t1 < t0) return null;
  return [x0 + t0 * dx, y0 + t0 * dy, x0 + t1 * dx, y0 + t1 * dy];
}

function clipPolylineToUnitBox(
  pts: readonly [number, number][],
  shiftX: number,
  shiftY: number,
  clipX: boolean,
  clipY: boolean,
): [number, number][][] {
  const polylines: [number, number][][] = [];
  let cur: [number, number][] = [];
  let curLen = 0;

  const flush = () => {
    if (cur.length >= 2 && curLen >= 1e-4) {
      polylines.push(cur);
    }
    cur = [];
    curLen = 0;
  };

  for (let i = 1; i < pts.length; i++) {
    const seg = clipSegmentToUnitBox(
      pts[i - 1][0] - shiftX,
      pts[i - 1][1] - shiftY,
      pts[i][0] - shiftX,
      pts[i][1] - shiftY,
      clipX,
      clipY,
    );
    if (!seg) {
      flush();
      continue;
    }
    const [ax, ay, bx, by] = seg;
    const d = Math.hypot(bx - ax, by - ay);
    if (d < 1e-7) continue;
    if (cur.length === 0) {
      cur.push([ax, ay], [bx, by]);
      curLen = d;
    } else {
      const last = cur[cur.length - 1];
      if (Math.hypot(ax - last[0], ay - last[1]) < 1e-5) {
        cur.push([bx, by]);
        curLen += d;
      } else {
        flush();
        cur.push([ax, ay], [bx, by]);
        curLen = d;
      }
    }
  }
  flush();
  return polylines;
}

/**
 * Maps an interactive `CombPass` onto tray-local `[0, 1]` coordinates along non-periodic axes:
 * - On periodic axes, coordinates wrap seamlessly in `combs.wgsl` and are left untouched.
 * - In `2×2` tiled preview, splits/wraps strokes across integer tile seams on non-periodic
 *   (`walled` / `inflow`) axes so both sides of a seam receive clean tile-local strokes.
 * - In single-tile mode, clips strokes to `[0, 1]` on non-periodic axes so out-of-bounds outer
 *   tines never generate phantom inflow forcing.
 */
export function mapCombPassForDomain(
  pass: CombPass,
  tiled: boolean,
  bcX: BoundaryMode,
  bcY: BoundaryMode,
): CombPass | null {
  const clipX = bcX !== 'periodic';
  const clipY = bcY !== 'periodic';
  if (!clipX && !clipY) return pass;

  const outStrokes: CombStroke[] = [];
  for (const stroke of pass.strokes) {
    let minX = Infinity;
    let maxX = -Infinity;
    let minY = Infinity;
    let maxY = -Infinity;
    for (const [x, y] of stroke.points) {
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;
    }

    const loX = tiled && clipX ? Math.floor(minX) : 0;
    const hiX = tiled && clipX ? Math.min(loX + 3, Math.floor(maxX)) : 0;
    const loY = tiled && clipY ? Math.floor(minY) : 0;
    const hiY = tiled && clipY ? Math.min(loY + 3, Math.floor(maxY)) : 0;

    for (let tx = loX; tx <= hiX; tx++) {
      for (let ty = loY; ty <= hiY; ty++) {
        const clipped = clipPolylineToUnitBox(stroke.points, tx, ty, clipX, clipY);
        for (const poly of clipped) {
          if (outStrokes.length >= MAX_TILED_COMB_STROKES) break;
          outStrokes.push({
            points: poly,
            radius: stroke.radius,
            speed: stroke.speed,
          });
        }
        if (outStrokes.length >= MAX_TILED_COMB_STROKES) break;
      }
      if (outStrokes.length >= MAX_TILED_COMB_STROKES) break;
    }
    if (outStrokes.length >= MAX_TILED_COMB_STROKES) break;
  }

  if (outStrokes.length === 0) return null;
  const mapped: CombPass = { strokes: outStrokes };
  if (pass.speed !== undefined) mapped.speed = pass.speed;
  if (pass.mode !== undefined) mapped.mode = pass.mode;
  if (pass.label !== undefined) mapped.label = pass.label;
  return mapped;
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
  private cursorAirfoilShadowPath!: SVGPathElement;
  private cursorAirfoilOutlinePath!: SVGPathElement;
  private lastAirfoilAspect = DEFAULT_AIRFOIL_ASPECT;
  private readonly cursorCombSvg: SVGSVGElement;
  private readonly engine: SimulationEngine;
  private readonly resizeObserver: ResizeObserver | null;

  private tool: ToolMode = 'stir';
  private strokeTool: ToolMode = 'stir';
  private strokePigment = 0;
  private stirUndoQueued = false;
  private activeStrokeId = 0;
  private combTiled = false;
  private combStartU = 0;
  private combStartV = 0;
  private combStartTray: [number, number] = [0, 0];
  private combPath: [number, number][] = [];
  private combScreenPath: [number, number][] = [];
  private lastCombScreenDir: [number, number] = [1, 0];
  private nextDragSessionId = 1;
  private dragObstacleSessionId = 0;
  private dragObstacleOrigin: [number, number] = [0.5, 0.5];
  private dragObstacleGrabOffset: [number, number] = [0, 0];
  private dragObstacleAccumDx = 0;
  private dragObstacleAccumDy = 0;
  private dragObstacleSpec: ParametricObstacle | null = null;
  private dragObstacleMoved = false;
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
  private velLastStampTime = 0;
  private velDragAccumDist = 0;
  private velHoldTray: [number, number] = [0.5, 0.5];
  private velHoldRafId: number | null = null;
  private sumiInputMode: SumiInputMode = 'contact';
  private sumiAlternateClear = true;
  private sumiHoldTray: [number, number] = [0.5, 0.5];
  private sumiHoldPigment = 0;
  private sumiHoldIsClear = false;
  private sumiHoldPulseIndex = 0;
  private sumiHoldAccumArea = 0;
  private sumiHoldLastPulseTime = 0;
  private sumiHoldRafId: number | null = null;
  private readonly toolChangeListeners = new Set<(tool: ToolMode) => void>();
  private readonly sumiStateListeners = new Set<() => void>();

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
    this.cursorCombSvg = this.createCombPreviewSvg();
    this.cursorRing.replaceChildren(this.cursorAirfoilSvg, this.cursorCombSvg);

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
    this.engine.gpu.onDeviceLost(() => this.resetInputState());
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

    this.cursorAirfoilShadowPath = shadow;
    this.cursorAirfoilOutlinePath = outline;
    this.lastAirfoilAspect = DEFAULT_AIRFOIL_ASPECT;

    svg.append(shadow, outline);
    return svg;
  }

  private updateAirfoilPreviewAspect(aspect: number, highlight = false): void {
    if (Math.abs(aspect - this.lastAirfoilAspect) > 1e-4) {
      const d = buildAirfoilSvgPath(aspect);
      this.cursorAirfoilShadowPath.setAttribute('d', d);
      this.cursorAirfoilOutlinePath.setAttribute('d', d);
      this.lastAirfoilAspect = aspect;
    }
    this.cursorAirfoilOutlinePath.setAttribute(
      'stroke',
      highlight ? 'rgba(86, 182, 194, 0.95)' : 'rgba(255, 255, 255, 0.8)',
    );
    if (highlight) {
      this.cursorAirfoilOutlinePath.setAttribute('stroke-dasharray', '4 3');
    } else {
      this.cursorAirfoilOutlinePath.removeAttribute('stroke-dasharray');
    }
  }

  private createCombPreviewSvg(): SVGSVGElement {
    const svgNs = 'http://www.w3.org/2000/svg';
    const svg = document.createElementNS(svgNs, 'svg');
    svg.setAttribute('class', 'cursor-comb-svg');
    svg.setAttribute('width', '1');
    svg.setAttribute('height', '1');
    svg.setAttribute('aria-hidden', 'true');
    svg.style.display = 'none';
    return svg;
  }

  private renderCombPreviewSvg(
    clientX: number,
    clientY: number,
    tines: CombPreviewTine[],
  ): void {
    const svgNs = 'http://www.w3.org/2000/svg';
    const frag = document.createDocumentFragment();

    // Live drag trail while actively sweeping the comb
    if (this.isDrawing && this.strokeTool === 'comb' && this.combScreenPath.length >= 1) {
      const pts: string[] = this.combScreenPath.map(
        ([sx, sy]) => `${(sx - clientX).toFixed(1)},${(sy - clientY).toFixed(1)}`,
      );
      pts.push('0,0');
      const trail = document.createElementNS(svgNs, 'polyline');
      trail.setAttribute('points', pts.join(' '));
      trail.setAttribute('fill', 'none');
      trail.setAttribute('stroke', 'rgba(86, 182, 194, 0.78)');
      trail.setAttribute('stroke-width', '1.5');
      trail.setAttribute('stroke-dasharray', '4 3');
      frag.appendChild(trail);
    }

    // Rake spine linking first and last tines
    if (tines.length > 1) {
      const first = tines[0];
      const last = tines[tines.length - 1];
      const spineShadow = document.createElementNS(svgNs, 'line');
      spineShadow.setAttribute('x1', first.x.toFixed(1));
      spineShadow.setAttribute('y1', first.y.toFixed(1));
      spineShadow.setAttribute('x2', last.x.toFixed(1));
      spineShadow.setAttribute('y2', last.y.toFixed(1));
      spineShadow.setAttribute('stroke', 'rgba(0, 0, 0, 0.55)');
      spineShadow.setAttribute('stroke-width', '2.5');
      frag.appendChild(spineShadow);

      const spine = document.createElementNS(svgNs, 'line');
      spine.setAttribute('x1', first.x.toFixed(1));
      spine.setAttribute('y1', first.y.toFixed(1));
      spine.setAttribute('x2', last.x.toFixed(1));
      spine.setAttribute('y2', last.y.toFixed(1));
      spine.setAttribute('stroke', 'rgba(255, 255, 255, 0.45)');
      spine.setAttribute('stroke-width', '1');
      frag.appendChild(spine);
    }

    for (const tine of tines) {
      const cx = tine.x.toFixed(1);
      const cy = tine.y.toFixed(1);
      const r = tine.r.toFixed(1);

      const halo = document.createElementNS(svgNs, 'circle');
      halo.setAttribute('cx', cx);
      halo.setAttribute('cy', cy);
      halo.setAttribute('r', r);
      halo.setAttribute('fill', 'none');
      halo.setAttribute('stroke', 'rgba(0, 0, 0, 0.65)');
      halo.setAttribute('stroke-width', '2.6');
      frag.appendChild(halo);

      const ring = document.createElementNS(svgNs, 'circle');
      ring.setAttribute('cx', cx);
      ring.setAttribute('cy', cy);
      ring.setAttribute('r', r);
      ring.setAttribute('fill', 'rgba(86, 182, 194, 0.14)');
      ring.setAttribute('stroke', 'rgba(255, 255, 255, 0.88)');
      ring.setAttribute('stroke-width', '1.3');
      frag.appendChild(ring);
    }

    this.cursorCombSvg.dataset.tineCount = String(tines.length);
    this.cursorCombSvg.replaceChildren(frag);
  }

  setTool(tool: ToolMode): void {
    const changed = this.tool !== tool;
    if (changed && this.isDrawing) {
      this.cancelActiveStroke();
    }
    this.tool = tool;
    this.syncCursorRing();
    if (changed) {
      for (const listener of this.toolChangeListeners) {
        listener(tool);
      }
    }
  }

  getTool(): ToolMode {
    return this.tool;
  }

  onToolChange(listener: (tool: ToolMode) => void): () => void {
    this.toolChangeListeners.add(listener);
    return () => this.toolChangeListeners.delete(listener);
  }

  onSumiStateChange(listener: () => void): () => void {
    this.sumiStateListeners.add(listener);
    return () => this.sumiStateListeners.delete(listener);
  }

  private emitSumiStateChange(): void {
    for (const listener of this.sumiStateListeners) {
      listener();
    }
  }

  getSumiInputMode(): SumiInputMode {
    return this.sumiInputMode;
  }

  setSumiInputMode(mode: SumiInputMode): void {
    this.sumiInputMode = mode;
    this.syncCursorRing();
    this.emitSumiStateChange();
  }

  getSumiAlternateClear(): boolean {
    return this.sumiAlternateClear;
  }

  setSumiAlternateClear(alternate: boolean): void {
    this.sumiAlternateClear = alternate;
    if (!alternate) {
      this.engine.setSumiNextIsClear(false);
    }
    this.syncCursorRing();
    this.emitSumiStateChange();
  }

  isSumiNextClear(): boolean {
    return (
      this.sumiInputMode === 'contact' &&
      this.sumiAlternateClear &&
      this.engine.getSumiNextIsClear()
    );
  }

  resetSumiAlternation(): void {
    this.engine.setSumiNextIsClear(false);
    this.syncCursorRing();
    this.emitSumiStateChange();
  }

  syncCursorRing(): void {
    if (this.dragObstacleSessionId > 0 && !this.engine.isDragObstacleSessionActive(this.dragObstacleSessionId)) {
      this.dragObstacleSpec = null;
      this.dragObstacleSessionId = 0;
      this.dragObstacleMoved = false;
    }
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
    const activeTool = this.isDrawing ? this.strokeTool : this.tool;
    const tileScale =
      this.isDrawing && this.strokeTool === 'comb'
        ? this.combTiled
          ? 2.0
          : 1.0
        : cfg.tiledPreview
          ? 2.0
          : 1.0;

    if (activeTool === 'comb') {
      let [dirX, dirY] = this.lastCombScreenDir;
      if (this.isDrawing && this.strokeTool === 'comb' && this.combScreenPath.length >= 1) {
        const cdx = clientX - this.combScreenPath[0][0];
        const cdy = clientY - this.combScreenPath[0][1];
        if (Math.hypot(cdx, cdy) > 4) {
          dirX = cdx;
          dirY = cdy;
          this.lastCombScreenDir = [dirX, dirY];
        }
      }
      const spacingPx = (cfg.combSpacing / tileScale) * rect.width;
      const radiusPx = (cfg.combTineRadius / tileScale) * rect.width;
      const tines = computeCombPreviewTines(cfg.combTines, spacingPx, radiusPx, dirX, dirY);
      this.renderCombPreviewSvg(clientX, clientY, tines);

      this.cursorRing.classList.add('cursor-ring--svg');
      this.cursorRing.style.borderColor = '';
      this.cursorRing.style.borderStyle = '';
      this.cursorAirfoilSvg.style.display = 'none';
      this.cursorCombSvg.style.display = 'block';
      this.cursorRing.style.display = 'block';
      this.cursorRing.style.left = `${clientX}px`;
      this.cursorRing.style.top = `${clientY}px`;
      this.cursorRing.style.width = '1px';
      this.cursorRing.style.height = '1px';
      this.cursorRing.style.transform = 'translate(-50%, -50%)';
      return;
    }

    this.cursorCombSvg.style.display = 'none';

    let ringClientX = clientX;
    let ringClientY = clientY;
    let trayRadius: number;
    let aspectY = 1.0;
    let rotationDeg = 0;
    let useAirfoilSvg = false;
    let borderColor = 'rgba(255, 255, 255, 0.72)';
    let borderStyle = 'solid';

    if (activeTool === 'drop') {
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
      trayRadius = eff.radius;
      borderColor = pig?.color ?? 'rgba(255, 255, 255, 0.85)';
      borderStyle = 'solid';
    } else if (activeTool === 'suminagashi') {
      if (this.sumiInputMode === 'stack') {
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
        trayRadius = eff.radius * 1.45;
        borderColor = pig?.color ?? 'rgba(255, 255, 255, 0.85)';
        borderStyle = 'dashed';
      } else if (this.isDrawing && this.strokeTool === 'suminagashi') {
        trayRadius = Math.max(0.015, Math.sqrt(Math.max(0, this.sumiHoldAccumArea) / Math.PI));
        const pig = this.sumiHoldPigment >= 0 ? cfg.pigments[this.sumiHoldPigment] : undefined;
        borderColor = this.sumiHoldIsClear
          ? 'rgba(255, 255, 255, 0.9)'
          : (pig?.color ?? 'rgba(255, 255, 255, 0.85)');
        borderStyle = this.sumiHoldIsClear ? 'dashed' : 'solid';
      } else {
        const nextClear = this.sumiAlternateClear && this.engine.getSumiNextIsClear();
        const slot = this.engine.peekNextDropPigment();
        const pig = cfg.pigments[slot];
        const initPulse = computeSumiHoldPulse(cfg.dropRadius, 0, 0);
        trayRadius = initPulse ? initPulse.effectiveRadius : Math.max(0.015, cfg.dropRadius * 0.45);
        borderColor = nextClear
          ? 'rgba(255, 255, 255, 0.88)'
          : (pig?.color ?? 'rgba(255, 255, 255, 0.85)');
        borderStyle = nextClear ? 'dashed' : 'solid';
      }
    } else if (activeTool === 'dye') {
      const slot =
        this.isDrawing && this.strokeTool === 'dye'
          ? this.strokePigment
          : this.engine.peekNextDropPigment();
      const pig = cfg.pigments[slot];
      trayRadius = cfg.brushRadius;
      borderColor = pig?.color ?? 'rgba(255, 255, 255, 0.72)';
    } else if (activeTool === 'obstacle') {
      if (this.isDrawing && this.strokeTool === 'obstacle' && this.dragObstacleSpec) {
        const obs = this.dragObstacleSpec;
        trayRadius = obs.radius;
        borderColor = 'rgba(86, 182, 194, 0.95)';
        borderStyle = 'dashed';
        const [resolvedX, resolvedY] = computeDraggedObstaclePos(
          this.dragObstacleOrigin[0],
          this.dragObstacleOrigin[1],
          this.dragObstacleAccumDx,
          this.dragObstacleAccumDy,
          cfg.bcX,
          cfg.bcY,
        );
        const rawRingX = clientX + (this.dragObstacleGrabOffset[0] / tileScale) * rect.width;
        const rawRingY = clientY - (this.dragObstacleGrabOffset[1] / tileScale) * rect.height;
        ringClientX =
          cfg.bcX === 'periodic' || cfg.tiledPreview
            ? rawRingX
            : rect.left + resolvedX * rect.width;
        ringClientY =
          cfg.bcY === 'periodic' || cfg.tiledPreview
            ? rawRingY
            : rect.top + (1.0 - resolvedY) * rect.height;
        if (obs.shape === 'ellipse') {
          aspectY = obs.aspect ?? DEFAULT_ELLIPSE_ASPECT;
          rotationDeg = -((obs.angle ?? 0) * 180) / Math.PI;
        } else if (obs.shape === 'airfoil') {
          useAirfoilSvg = true;
          rotationDeg = -((obs.angle ?? 0) * 180) / Math.PI;
          this.updateAirfoilPreviewAspect(obs.aspect ?? DEFAULT_AIRFOIL_ASPECT, true);
        }
      } else {
        trayRadius = Math.max(
          OBSTACLE_RADIUS_MIN,
          Math.min(OBSTACLE_RADIUS_MAX, cfg.brushRadius * 0.75),
        );
        if (cfg.obstacleShape === 'ellipse') {
          aspectY = cfg.obstacleAspect;
          // Negate angle because fluid +Y is upward while CSS rotate() is clockwise (+Y downward)
          rotationDeg = -cfg.obstacleAngle;
        } else if (cfg.obstacleShape === 'airfoil') {
          useAirfoilSvg = true;
          rotationDeg = -cfg.obstacleAngle;
          this.updateAirfoilPreviewAspect(cfg.obstacleAspect, false);
        }
      }
    } else if (activeTool === 'velocity') {
      trayRadius = cfg.brushRadius;
      const isDir = cfg.velocityBrushMode === 'directional';
      borderColor = isDir ? 'rgba(240, 180, 90, 0.9)' : 'rgba(86, 182, 194, 0.95)';
      borderStyle = isDir ? 'solid' : 'dashed';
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
    this.cursorRing.style.left = `${ringClientX}px`;
    this.cursorRing.style.top = `${ringClientY}px`;
    this.cursorRing.style.width = `${widthPx}px`;
    this.cursorRing.style.height = `${heightPx}px`;
    this.cursorRing.style.transform =
      rotationDeg !== 0
        ? `translate(-50%, -50%) rotate(${rotationDeg}deg)`
        : 'translate(-50%, -50%)';
  }

  private clearObstacleDragState(): void {
    if (this.dragObstacleSessionId > 0) {
      this.engine.enqueueInteractiveDragObstacleEnd(this.dragObstacleSessionId);
    }
    this.dragObstacleSessionId = 0;
    this.dragObstacleMoved = false;
    this.dragObstacleSpec = null;
    this.dragObstacleAccumDx = 0;
    this.dragObstacleAccumDy = 0;
    this.dragObstacleGrabOffset = [0, 0];
  }

  private stopVelHoldLoop(): void {
    if (this.velHoldRafId !== null) {
      cancelAnimationFrame(this.velHoldRafId);
      this.velHoldRafId = null;
    }
    this.velDragAccumDist = 0;
  }

  private startVelHoldLoop(): void {
    this.stopVelHoldLoop();
    const tick = () => {
      if (!this.isDrawing || this.strokeTool !== 'velocity' || this.engine.gpu.isLost) {
        this.velHoldRafId = null;
        return;
      }
      const cfg = this.engine.getConfig();
      const mode = this.eraseMode ? flipVelocityBrushMode(cfg.velocityBrushMode) : cfg.velocityBrushMode;
      if (mode === 'directional') {
        this.velHoldRafId = null;
        return;
      }
      const now = performance.now();
      if (now - this.velLastStampTime >= VELOCITY_STAMP_MIN_INTERVAL_MS && !this.engine.hasPendingInteractiveOps()) {
        const strength = computeStampVelocityBrushStrength('hold', cfg.velocityFieldStrength);
        if (strength > 0) {
          this.velLastStampTime = now;
          this.velDragAccumDist = 0;
          this.enqueueOps([
            {
              type: 'velocity-brush',
              x0: this.velHoldTray[0],
              y0: this.velHoldTray[1],
              x1: this.velHoldTray[0],
              y1: this.velHoldTray[1],
              radius: cfg.brushRadius,
              strength,
              mode,
              ...(this.activeStrokeId > 0 ? { strokeId: this.activeStrokeId } : {}),
            },
          ]);
        }
      }
      this.velHoldRafId = requestAnimationFrame(tick);
    };
    this.velHoldRafId = requestAnimationFrame(tick);
  }

  private stopSumiHoldLoop(): void {
    if (this.sumiHoldRafId !== null) {
      cancelAnimationFrame(this.sumiHoldRafId);
      this.sumiHoldRafId = null;
    }
    this.sumiHoldPulseIndex = 0;
    this.sumiHoldAccumArea = 0;
  }

  private emitSumiHoldPulse(cfg: ReturnType<SimulationEngine['getConfig']>): boolean {
    const pulse = computeSumiHoldPulse(cfg.dropRadius, this.sumiHoldPulseIndex, this.sumiHoldAccumArea);
    if (!pulse) return false;
    this.sumiHoldPulseIndex++;
    this.sumiHoldAccumArea = pulse.nextArea;
    this.sumiHoldLastPulseTime = performance.now();
    this.enqueueOps([
      {
        type: 'drop',
        x: this.sumiHoldTray[0],
        y: this.sumiHoldTray[1],
        radius: pulse.pulseRadius,
        pigment: this.sumiHoldPigment,
        thickness: this.sumiHoldIsClear ? 0 : cfg.dropThickness,
        ...(this.sumiHoldIsClear ? { surfactant: cfg.dropSurfactant * 1.25 } : {}),
        mode: cfg.dropMode,
        ...(this.activeStrokeId > 0 ? { strokeId: this.activeStrokeId } : {}),
      },
    ]);
    this.syncCursorRing();
    return true;
  }

  private startSumiHoldLoop(): void {
    if (this.sumiHoldRafId !== null) {
      cancelAnimationFrame(this.sumiHoldRafId);
      this.sumiHoldRafId = null;
    }
    const tick = () => {
      if (
        !this.isDrawing ||
        this.strokeTool !== 'suminagashi' ||
        this.sumiInputMode !== 'contact' ||
        this.engine.gpu.isLost
      ) {
        this.sumiHoldRafId = null;
        return;
      }
      const now = performance.now();
      if (now - this.sumiHoldLastPulseTime >= SUMI_HOLD_INTERVAL_MS && !this.engine.hasPendingInteractiveOps()) {
        const emitted = this.emitSumiHoldPulse(this.engine.getConfig());
        if (!emitted) {
          this.sumiHoldRafId = null;
          return;
        }
      }
      this.sumiHoldRafId = requestAnimationFrame(tick);
    };
    this.sumiHoldRafId = requestAnimationFrame(tick);
  }

  private finalizeSumiContactHold(): void {
    if (
      this.isDrawing &&
      this.strokeTool === 'suminagashi' &&
      this.sumiInputMode === 'contact' &&
      this.sumiAlternateClear &&
      this.sumiHoldPulseIndex > 0
    ) {
      this.engine.setSumiNextIsClear(this.eraseMode ? false : !this.sumiHoldIsClear);
      this.emitSumiStateChange();
    }
  }

  private cancelActiveStroke(): void {
    if (this.activePointerId !== null) {
      try {
        if (this.canvas.hasPointerCapture(this.activePointerId)) {
          this.canvas.releasePointerCapture(this.activePointerId);
        }
      } catch {
        // Ignore if capture was already lost
      }
    }
    this.finalizeSumiContactHold();
    this.clearObstacleDragState();
    this.stopVelHoldLoop();
    this.stopSumiHoldLoop();
    this.activePointerId = null;
    this.isDrawing = false;
    this.stirUndoQueued = false;
    this.activeStrokeId = 0;
    this.combPath = [];
    this.combScreenPath = [];
  }

  private resetInputState(): void {
    this.cancelActiveStroke();
    this.isPanning = false;
    this.spaceHeld = false;
    this.pointerInside = false;
    this.viewportEl.classList.remove('panning');
    this.cursorRing.style.display = 'none';
    this.cursorCombSvg.style.display = 'none';
  }

  private enqueueOps(ops: RecipeOp[], autoPigmentCursor?: number): void {
    this.engine.enqueueInteractiveOps(ops, autoPigmentCursor);
  }

  private bindEvents(): void {
    window.addEventListener('keydown', (e) => {
      const inLeftRail = e.target instanceof HTMLElement && e.target.closest('#left-rail') !== null;
      const loadingOpen = document.getElementById('loading-overlay')?.hidden === false;
      if (e.code === 'Space' && !isTypingTarget(e.target) && !inLeftRail && !loadingOpen) {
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

      const isPanAction = e.button === 1 || this.spaceHeld;
      const supportsRightClick =
        this.tool === 'obstacle' ||
        this.tool === 'drop' ||
        this.tool === 'suminagashi' ||
        this.tool === 'velocity';
      if (!isPanAction && e.button !== 0 && !(e.button === 2 && supportsRightClick)) {
        return;
      }

      try {
        this.canvas.setPointerCapture(e.pointerId);
      } catch {
        // Synthetic or already-ended pointers may reject capture; continue safely
      }
      this.activePointerId = e.pointerId;
      this.lastClientX = e.clientX;
      this.lastClientY = e.clientY;
      this.pointerInside = e.pointerType !== 'touch';

      if (isPanAction) {
        this.isPanning = true;
        this.viewportEl.classList.add('panning');
        this.updateCursorRing(e.clientX, e.clientY, false);
        return;
      }

      this.isDrawing = true;
      this.strokeTool = this.tool;
      this.stirUndoQueued = false;
      this.activeStrokeId =
        this.strokeTool === 'stir' ||
        this.strokeTool === 'velocity' ||
        this.strokeTool === 'dye' ||
        (this.strokeTool === 'suminagashi' && this.sumiInputMode === 'contact')
          ? this.engine.allocateStrokeId()
          : 0;
      this.eraseMode = e.button === 2 || e.altKey;
      const prevAutoPigmentCursor = this.engine.getAutoPigmentCursor();
      if (this.strokeTool === 'dye') {
        this.strokePigment = this.engine.consumeNextDropPigment();
      }
      const [u, v] = this.clientToCanvasUV(e.clientX, e.clientY);
      this.lastCanvasU = u;
      this.lastCanvasV = v;
      const cfg = this.engine.getConfig();
      const [tx, ty] = mapCanvasPointToTray(u, v, cfg.tiledPreview);
      if (this.strokeTool === 'comb') {
        this.combTiled = cfg.tiledPreview;
        this.combStartU = u;
        this.combStartV = v;
        this.combStartTray = [tx, ty];
        this.combPath = [[tx, ty]];
        this.combScreenPath = [[e.clientX, e.clientY]];
      } else if (this.strokeTool === 'obstacle') {
        if (this.eraseMode) {
          this.engine.enqueueInteractiveRemoveObstacleAt(tx, ty);
        } else {
          const radius = Math.max(
            OBSTACLE_RADIUS_MIN,
            Math.min(OBSTACLE_RADIUS_MAX, cfg.brushRadius * 0.75),
          );
          const fallbackObstacle: ParametricObstacle =
            cfg.obstacleShape === 'circle'
              ? { shape: 'circle', x: tx, y: ty, radius }
              : {
                  shape: cfg.obstacleShape,
                  x: tx,
                  y: ty,
                  radius,
                  aspect: cfg.obstacleAspect,
                  angle: (cfg.obstacleAngle * Math.PI) / 180,
                };
          const sessionId = this.nextDragSessionId++;
          this.dragObstacleSessionId = sessionId;
          this.dragObstacleAccumDx = 0;
          this.dragObstacleAccumDy = 0;
          this.dragObstacleMoved = false;

          // Best-effort preview metadata from current obstacle snapshot; authoritative hit-test
          // vs placement runs inside engine's exclusive FIFO queue in strict order.
          const existing = this.engine.getObstacles();
          const previewHitIdx = findObstacleAtPoint(
            existing,
            tx,
            ty,
            cfg.bcX,
            cfg.bcY,
            OBSTACLE_DRAG_HIT_MARGIN,
          );
          if (previewHitIdx >= 0) {
            const obs = existing[previewHitIdx];
            this.dragObstacleOrigin = [obs.x, obs.y];
            this.dragObstacleGrabOffset = [
              shortestDragOffset(obs.x - tx, cfg.bcX === 'periodic'),
              shortestDragOffset(obs.y - ty, cfg.bcY === 'periodic'),
            ];
            this.dragObstacleSpec = { ...obs };
          } else {
            this.dragObstacleOrigin = [tx, ty];
            this.dragObstacleGrabOffset = [0, 0];
            this.dragObstacleSpec = null;
          }

          this.engine.enqueueInteractiveObstaclePointerDown(
            sessionId,
            tx,
            ty,
            fallbackObstacle,
            OBSTACLE_DRAG_HIT_MARGIN,
          );
        }
      } else if (this.strokeTool === 'dye') {
        this.engine.enqueueInteractiveUndoCheckpoint(prevAutoPigmentCursor);
        this.enqueueOps(this.buildPointOps(tx, ty, this.strokeTool, this.eraseMode, cfg));
      } else if (this.strokeTool === 'suminagashi' && this.sumiInputMode === 'contact') {
        const prevSumiNextIsClear = this.engine.getSumiNextIsClear();
        const isClear = this.eraseMode || (this.sumiAlternateClear && prevSumiNextIsClear);
        this.sumiHoldIsClear = isClear;
        this.sumiHoldPigment = isClear ? -1 : this.engine.consumeNextDropPigment();
        this.sumiHoldTray = [tx, ty];
        this.sumiHoldPulseIndex = 0;
        this.sumiHoldAccumArea = 0;
        this.sumiHoldLastPulseTime = performance.now();
        this.engine.enqueueInteractiveUndoCheckpoint(prevAutoPigmentCursor, prevSumiNextIsClear);
        this.emitSumiHoldPulse(cfg);
        this.startSumiHoldLoop();
      } else if (this.strokeTool === 'velocity') {
        if (cfg.velocityBrushMode !== 'directional') {
          this.stirUndoQueued = true;
          this.velLastStampTime = performance.now();
          this.velDragAccumDist = 0;
          this.velHoldTray = [tx, ty];
          this.engine.enqueueInteractiveUndoCheckpoint();
          this.enqueueOps(this.buildPointOps(tx, ty, this.strokeTool, this.eraseMode, cfg));
          this.startVelHoldLoop();
        }
      } else {
        const ops = this.buildPointOps(tx, ty, this.strokeTool, this.eraseMode, cfg);
        const passCursor =
          this.strokeTool === 'drop' || this.strokeTool === 'suminagashi'
            ? prevAutoPigmentCursor
            : undefined;
        this.enqueueOps(ops, passCursor);
      }
      if (e.pointerType !== 'touch') {
        this.updateCursorRing(e.clientX, e.clientY, true);
      }
    });

    this.canvas.addEventListener('pointermove', (e) => {
      if (this.activePointerId !== null && e.pointerId !== this.activePointerId) {
        return;
      }

      if (this.isPanning) {
        this.panX += e.clientX - this.lastClientX;
        this.panY += e.clientY - this.lastClientY;
        this.lastClientX = e.clientX;
        this.lastClientY = e.clientY;
        this.applyTransform();
        return;
      }

      if (e.pointerType !== 'touch') {
        this.pointerInside = true;
        this.lastClientX = e.clientX;
        this.lastClientY = e.clientY;
      }

      if (this.isDrawing) {
        const cfg = this.engine.getConfig();
        const [u1, v1] = this.clientToCanvasUV(e.clientX, e.clientY);
        if (this.strokeTool === 'comb') {
          const tileScale = this.combTiled ? 2.0 : 1.0;
          const tx = this.combStartTray[0] + (u1 - this.combStartU) * tileScale;
          const ty = this.combStartTray[1] + (v1 - this.combStartV) * tileScale;
          const prev = this.combPath[this.combPath.length - 1];
          if (!prev || Math.hypot(tx - prev[0], ty - prev[1]) >= COMB_MIN_POINT_STEP) {
            this.combPath.push([tx, ty]);
            this.combScreenPath.push([e.clientX, e.clientY]);
          }
          this.lastCanvasU = u1;
          this.lastCanvasV = v1;
        } else if (this.strokeTool === 'suminagashi' && this.sumiInputMode === 'contact') {
          this.sumiHoldTray = mapCanvasPointToTray(u1, v1, cfg.tiledPreview);
          this.lastCanvasU = u1;
          this.lastCanvasV = v1;
        } else if (this.strokeTool === 'obstacle' && !this.eraseMode && this.dragObstacleSessionId > 0) {
          const tileScale = cfg.tiledPreview ? 2.0 : 1.0;
          this.dragObstacleAccumDx += (u1 - this.lastCanvasU) * tileScale;
          this.dragObstacleAccumDy += (v1 - this.lastCanvasV) * tileScale;
          this.lastCanvasU = u1;
          this.lastCanvasV = v1;
          if (
            this.dragObstacleMoved ||
            Math.hypot(this.dragObstacleAccumDx, this.dragObstacleAccumDy) >= OBSTACLE_DRAG_MIN_MOVE
          ) {
            this.dragObstacleMoved = true;
            this.engine.enqueueInteractiveDragObstacleMove(
              this.dragObstacleSessionId,
              this.dragObstacleAccumDx,
              this.dragObstacleAccumDy,
            );
          }
        } else {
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
          if (this.strokeTool === 'velocity') {
            this.velHoldTray = mapCanvasPointToTray(u1, v1, cfg.tiledPreview);
          }
          const ops = this.buildDragOps(segments, this.strokeTool, this.eraseMode, cfg);
          if (ops.length > 0) {
            if ((this.strokeTool === 'stir' || this.strokeTool === 'velocity') && !this.stirUndoQueued) {
              this.stirUndoQueued = true;
              this.engine.enqueueInteractiveUndoCheckpoint();
            }
            this.enqueueOps(ops);
          }
        }
      }

      if (e.pointerType !== 'touch') {
        this.updateCursorRing(e.clientX, e.clientY, true);
      }
    });

    const endPointer = (e: PointerEvent, commitComb: boolean) => {
      if (e.pointerId !== this.activePointerId) return;
      try {
        if (this.canvas.hasPointerCapture(e.pointerId)) {
          this.canvas.releasePointerCapture(e.pointerId);
        }
      } catch {
        // Ignore if capture was already lost
      }

      if (commitComb && this.isDrawing && this.strokeTool === 'comb' && this.combPath.length > 0) {
        const cfg = this.engine.getConfig();
        const tileScale = this.combTiled ? 2.0 : 1.0;
        const [uEnd, vEnd] = this.clientToCanvasUV(e.clientX, e.clientY);
        const tx = this.combStartTray[0] + (uEnd - this.combStartU) * tileScale;
        const ty = this.combStartTray[1] + (vEnd - this.combStartV) * tileScale;
        const last = this.combPath[this.combPath.length - 1];
        if (!last || Math.hypot(tx - last[0], ty - last[1]) >= 1e-4) {
          this.combPath.push([tx, ty]);
        }

        let totalLen = 0;
        for (let i = 1; i < this.combPath.length; i++) {
          totalLen += Math.hypot(
            this.combPath[i][0] - this.combPath[i - 1][0],
            this.combPath[i][1] - this.combPath[i - 1][1],
          );
        }
        if (totalLen >= COMB_MIN_COMMIT_LEN) {
          const rawPass = buildInteractiveCombPolylinePass(
            this.combPath,
            cfg.combTines,
            cfg.combSpacing,
            cfg.combTineRadius,
            1.0,
            cfg.combMode,
          );
          const mapped = rawPass
            ? mapCombPassForDomain(rawPass, this.combTiled, cfg.bcX, cfg.bcY)
            : null;
          if (mapped) {
            this.enqueueOps([{ type: 'comb-pass', pass: mapped, mode: cfg.combMode }]);
          }
        }
      }

      this.finalizeSumiContactHold();

      this.clearObstacleDragState();
      this.stopVelHoldLoop();
      this.stopSumiHoldLoop();
      this.activePointerId = null;
      this.isPanning = false;
      this.isDrawing = false;
      this.stirUndoQueued = false;
      this.activeStrokeId = 0;
      this.combPath = [];
      this.combScreenPath = [];
      if (!this.spaceHeld) {
        this.viewportEl.classList.remove('panning');
      }
      this.syncCursorRing();
    };

    this.canvas.addEventListener('pointerup', (e) => endPointer(e, true));
    this.canvas.addEventListener('pointercancel', (e) => endPointer(e, false));
    this.canvas.addEventListener('lostpointercapture', (e) => endPointer(e, false));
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
          ...(this.activeStrokeId > 0 ? { strokeId: this.activeStrokeId } : {}),
        },
      ];
    }
    if (tool === 'obstacle' || tool === 'comb') {
      // Obstacle placement/dragging is handled atomically in pointerdown/pointermove; comb submits on pointerup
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
      if (eraseMode) {
        return [
          {
            type: 'drop',
            x,
            y,
            radius: cfg.dropRadius,
            pigment: -1,
            thickness: 0,
            surfactant: cfg.dropSurfactant * 1.25,
            mode: cfg.dropMode,
          },
        ];
      }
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
    if (tool === 'velocity') {
      const mode = eraseMode ? flipVelocityBrushMode(cfg.velocityBrushMode) : cfg.velocityBrushMode;
      const strength = computeStampVelocityBrushStrength('click', cfg.velocityFieldStrength);
      if (strength <= 0) return [];
      return [
        {
          type: 'velocity-brush',
          x0: x,
          y0: y,
          x1: x,
          y1: y,
          radius: cfg.brushRadius,
          strength,
          mode,
          ...(this.activeStrokeId > 0 ? { strokeId: this.activeStrokeId } : {}),
        },
      ];
    }
    return [];
  }

  private buildDragOps(
    segments: TraySegment[],
    tool: ToolMode,
    eraseMode: boolean,
    cfg: ReturnType<SimulationEngine['getConfig']>,
  ): RecipeOp[] {
    const ops: RecipeOp[] = [];
    const strokeMeta = this.activeStrokeId > 0 ? { strokeId: this.activeStrokeId } : {};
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
          ...strokeMeta,
        });
      } else if (tool === 'velocity') {
        const mode = eraseMode ? flipVelocityBrushMode(cfg.velocityBrushMode) : cfg.velocityBrushMode;
        const segLen = Math.hypot(seg.x1 - seg.x0, seg.y1 - seg.y0);
        if (mode === 'directional') {
          const pieces = subdivideDirectionalBrushSegment(
            seg.x0,
            seg.y0,
            seg.x1,
            seg.y1,
            cfg.brushRadius,
          );
          for (const piece of pieces) {
            const strength = computeDirectionalBrushDragStrength(
              cfg.velocityFieldStrength,
              cfg.brushRadius,
              piece.length,
            );
            if (strength <= 0) continue;
            ops.push({
              type: 'velocity-brush',
              x0: piece.x0,
              y0: piece.y0,
              x1: piece.x1,
              y1: piece.y1,
              radius: cfg.brushRadius,
              strength,
              mode,
              ...strokeMeta,
            });
          }
        } else {
          this.velDragAccumDist += segLen;
          const now = performance.now();
          if (shouldEmitVelocityStamp(this.velDragAccumDist, cfg.brushRadius, now - this.velLastStampTime)) {
            const strength = computeStampVelocityBrushStrength('drag', cfg.velocityFieldStrength);
            if (strength > 0) {
              this.velDragAccumDist = 0;
              this.velLastStampTime = now;
              ops.push({
                type: 'velocity-brush',
                x0: seg.x1,
                y0: seg.y1,
                x1: seg.x1,
                y1: seg.y1,
                radius: cfg.brushRadius,
                strength,
                mode,
                ...strokeMeta,
              });
            }
          }
        }
      } else if (tool === 'dye') {
        ops.push({
          type: 'splat-dye',
          x: seg.x0,
          y: seg.y0,
          x1: seg.x1,
          y1: seg.y1,
          radius: cfg.brushRadius,
          pigment: this.strokePigment,
          ...strokeMeta,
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

export function isTypingTarget(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  if (target.isContentEditable) return true;
  if (target.tagName === 'TEXTAREA' || target.tagName === 'SELECT') return true;
  if (target.tagName === 'INPUT') {
    const type = ((target as HTMLInputElement).type || 'text').toLowerCase();
    return !NON_TEXT_INPUT_TYPES.has(type);
  }
  return false;
}
