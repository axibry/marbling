/**
 * Pure TypeScript SVG Combing Pattern Importer (no DOMParser dependency — runs in browser & Node).
 *
 * Conventions adopted from Amanda Ghassaei's Digital Marbling (2022):
 * - `<g>` layers are ordered passes; all strokes within a `<g>` execute simultaneously.
 * - `<line>`, `<polyline>`, `<polygon>`, and `<path>` (M/L/H/V/C/S/Q/T/A/Z) are discretized
 *   preserving start -> end stroke direction.
 * - `stroke-width` (attribute or CSS inline `style`, inherited from `<g>`) maps to tine
 *   diameter in viewBox units, scaled by `tineWidthScale`.
 * - SVG coordinates map via `viewBox` (or `width`/`height` fallback) into `[0, 1]` fluid
 *   coordinates with `+Y` flipped upward.
 * - Optional `data-mode="analytic|hybrid|physical"` and `data-speed="<number>"` on `<g>`
 *   or shape elements configure pass/stroke execution.
 */

import { isValidCombMode, type CombMode, type CombPass, type CombStroke } from './combMath';

const MIN_TINE_RADIUS = 0.001;
const MAX_TINE_RADIUS = 0.2;
const DEFAULT_STROKE_WIDTH_FRACTION = 0.01;
const SVG_NUMBER_RE = /[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?/g;

type Mat2D = [number, number, number, number, number, number]; // [a, b, c, d, e, f]
const IDENTITY_MAT: Mat2D = [1, 0, 0, 1, 0, 0];

function extractSvgNumbers(raw: string): number[] {
  const matches = raw.match(SVG_NUMBER_RE);
  if (!matches) return [];
  const out: number[] = [];
  for (const tok of matches) {
    const v = Number(tok);
    if (Number.isFinite(v)) out.push(v);
  }
  return out;
}

function mulMat(m1: Mat2D, m2: Mat2D): Mat2D {
  return [
    m1[0] * m2[0] + m1[2] * m2[1],
    m1[1] * m2[0] + m1[3] * m2[1],
    m1[0] * m2[2] + m1[2] * m2[3],
    m1[1] * m2[2] + m1[3] * m2[3],
    m1[0] * m2[4] + m1[2] * m2[5] + m1[4],
    m1[1] * m2[4] + m1[3] * m2[5] + m1[5],
  ];
}

function applyMat(m: Mat2D, x: number, y: number): [number, number] {
  return [m[0] * x + m[2] * y + m[4], m[1] * x + m[3] * y + m[5]];
}

function matScaleFactor(m: Mat2D): number {
  const det = Math.abs(m[0] * m[3] - m[1] * m[2]);
  return det > 1e-12 ? Math.sqrt(det) : 1.0;
}

function parseTransformAttr(raw: string | undefined): Mat2D {
  if (!raw || !raw.trim()) return IDENTITY_MAT;
  let m: Mat2D = [...IDENTITY_MAT];
  const fnRe = /([a-zA-Z]+)\s*\(([^)]*)\)/g;
  let match: RegExpExecArray | null;
  while ((match = fnRe.exec(raw)) !== null) {
    const fn = match[1].toLowerCase();
    const nums = extractSvgNumbers(match[2]);
    if (nums.length === 0) continue;
    let next: Mat2D = IDENTITY_MAT;
    if (fn === 'translate') {
      const tx = nums[0] ?? 0;
      const ty = nums[1] ?? 0;
      next = [1, 0, 0, 1, tx, ty];
    } else if (fn === 'scale') {
      const sx = nums[0] ?? 1;
      const sy = nums[1] ?? sx;
      next = [sx, 0, 0, sy, 0, 0];
    } else if (fn === 'rotate') {
      const rad = ((nums[0] ?? 0) * Math.PI) / 180;
      const c = Math.cos(rad);
      const s = Math.sin(rad);
      if (nums.length >= 3) {
        const cx = nums[1];
        const cy = nums[2];
        next = mulMat(mulMat([1, 0, 0, 1, cx, cy], [c, s, -s, c, 0, 0]), [1, 0, 0, 1, -cx, -cy]);
      } else {
        next = [c, s, -s, c, 0, 0];
      }
    } else if (fn === 'skewx') {
      const t = Math.tan(((nums[0] ?? 0) * Math.PI) / 180);
      next = [1, 0, t, 1, 0, 0];
    } else if (fn === 'skewy') {
      const t = Math.tan(((nums[0] ?? 0) * Math.PI) / 180);
      next = [1, t, 0, 1, 0, 0];
    } else if (fn === 'matrix' && nums.length >= 6) {
      next = [nums[0], nums[1], nums[2], nums[3], nums[4], nums[5]];
    }
    m = mulMat(m, next);
  }
  return m;
}

interface XmlNode {
  tag: string;
  attrs: Record<string, string>;
  children: XmlNode[];
}

function parseAttributes(attrText: string): Record<string, string> {
  const attrs: Record<string, string> = {};
  const attrRe = /([a-zA-Z_:][\w:.-]*)\s*=\s*(?:"([^"]*)"|'([^']*)')/g;
  let m: RegExpExecArray | null;
  while ((m = attrRe.exec(attrText)) !== null) {
    attrs[m[1].toLowerCase()] = m[2] ?? m[3] ?? '';
  }
  return attrs;
}

function parseXmlTree(xml: string): XmlNode | null {
  // Strip XML declarations, CDATA sections, DOCTYPE (including optional [...] internal subset),
  // comments, and raw text bodies of non-geometry metadata/style tags so `<` inside them never
  // corrupts tag balancing.
  const cleaned = xml
    .replace(/<\?[\s\S]*?\?>/g, '')
    .replace(/<!\[CDATA\[[\s\S]*?\]\]>/g, '')
    .replace(/<!DOCTYPE\s+[^[>]*?(?:\[[\s\S]*?\])?\s*>/gi, '')
    .replace(/<!--[\s\S]*?-->/g, '')
    .replace(
      /<(?:[a-zA-Z_][\w.-]*:)?(style|desc|title|metadata)\b(?:[^>"'/]|\/(?!>)|"[^"]*"|'[^']*')*(?:\/>|>[\s\S]*?<\/(?:[a-zA-Z_][\w.-]*:)?\1\s*>)/gi,
      '',
    );

  const stack: XmlNode[] = [];
  let root: XmlNode | null = null;
  // Match attribute lists respecting quoted strings so `>` inside attributes never truncates a tag.
  const tagRe = /<\s*(\/?)\s*([a-zA-Z_:][\w:.-]*)((?:[^>"']|"[^"]*"|'[^']*')*?)(\/?)\s*>/g;
  let match: RegExpExecArray | null;

  while ((match = tagRe.exec(cleaned)) !== null) {
    const isClose = match[1] === '/';
    const rawTag = match[2].toLowerCase();
    // Strip namespace prefix (e.g. svg:path -> path)
    const tag = rawTag.includes(':') ? rawTag.slice(rawTag.indexOf(':') + 1) : rawTag;
    const attrText = match[3] ?? '';
    const isSelfClosing = match[4] === '/';

    if (isClose) {
      while (stack.length > 0) {
        const popped = stack.pop()!;
        if (popped.tag === tag) break;
      }
      continue;
    }

    const node: XmlNode = {
      tag,
      attrs: parseAttributes(attrText),
      children: [],
    };
    if (stack.length === 0) {
      if (!root) root = node;
    } else {
      stack[stack.length - 1].children.push(node);
    }
    if (!isSelfClosing) {
      stack.push(node);
    }
  }

  return root;
}

function parseNumericLength(raw: string | undefined): number | null {
  if (!raw) return null;
  const m = raw.trim().match(/^([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)/);
  if (!m) return null;
  const v = Number(m[1]);
  return Number.isFinite(v) ? v : null;
}

function parseStyleMap(styleAttr: string | undefined): Record<string, string> {
  const map: Record<string, string> = {};
  if (!styleAttr) return map;
  for (const part of styleAttr.split(';')) {
    const idx = part.indexOf(':');
    if (idx === -1) continue;
    const k = part.slice(0, idx).trim().toLowerCase();
    const v = part.slice(idx + 1).trim();
    if (k) map[k] = v;
  }
  return map;
}

function isHiddenNode(attrs: Record<string, string>, style: Record<string, string>): boolean {
  const display = (style['display'] ?? attrs['display'] ?? '').toLowerCase();
  const vis = (style['visibility'] ?? attrs['visibility'] ?? '').toLowerCase();
  return display === 'none' || vis === 'hidden';
}

function pushPoint(pts: [number, number][], x: number, y: number): void {
  const prev = pts[pts.length - 1];
  if (!prev || Math.hypot(x - prev[0], y - prev[1]) > 1e-7) {
    pts.push([x, y]);
  }
}

function parsePointsList(raw: string | undefined): [number, number][] {
  if (!raw) return [];
  const nums = extractSvgNumbers(raw);
  if (nums.length < 4) return [];
  const pts: [number, number][] = [];
  for (let i = 0; i + 1 < nums.length; i += 2) {
    pushPoint(pts, nums[i], nums[i + 1]);
  }
  return pts;
}

function sampleCubicBezier(
  pts: [number, number][],
  x0: number,
  y0: number,
  x1: number,
  y1: number,
  x2: number,
  y2: number,
  x3: number,
  y3: number,
  flatness: number,
): void {
  const chord = Math.hypot(x3 - x0, y3 - y0);
  const ctrlLen =
    Math.hypot(x1 - x0, y1 - y0) + Math.hypot(x2 - x1, y2 - y1) + Math.hypot(x3 - x2, y3 - y2);
  const steps = Math.max(4, Math.min(48, Math.ceil((ctrlLen + chord) / Math.max(flatness, 1e-6))));
  for (let i = 1; i <= steps; i++) {
    const t = i / steps;
    const mt = 1 - t;
    const x = mt * mt * mt * x0 + 3 * mt * mt * t * x1 + 3 * mt * t * t * x2 + t * t * t * x3;
    const y = mt * mt * mt * y0 + 3 * mt * mt * t * y1 + 3 * mt * t * t * y2 + t * t * t * y3;
    pushPoint(pts, x, y);
  }
}

function sampleQuadraticBezier(
  pts: [number, number][],
  x0: number,
  y0: number,
  x1: number,
  y1: number,
  x2: number,
  y2: number,
  flatness: number,
): void {
  const ctrlLen = Math.hypot(x1 - x0, y1 - y0) + Math.hypot(x2 - x1, y2 - y1);
  const steps = Math.max(4, Math.min(36, Math.ceil(ctrlLen / Math.max(flatness, 1e-6))));
  for (let i = 1; i <= steps; i++) {
    const t = i / steps;
    const mt = 1 - t;
    const x = mt * mt * x0 + 2 * mt * t * x1 + t * t * x2;
    const y = mt * mt * y0 + 2 * mt * t * y1 + t * t * y2;
    pushPoint(pts, x, y);
  }
}

/** SVG 1.1 Appendix F.6.5 endpoint-to-center elliptical arc discretization. */
function sampleEllipticalArc(
  pts: [number, number][],
  x1: number,
  y1: number,
  rxIn: number,
  ryIn: number,
  phiDeg: number,
  largeArcFlag: number,
  sweepFlag: number,
  x2: number,
  y2: number,
): void {
  let rx = Math.abs(rxIn);
  let ry = Math.abs(ryIn);
  if (Math.hypot(x2 - x1, y2 - y1) < 1e-9) return;
  if (rx < 1e-9 || ry < 1e-9) {
    pushPoint(pts, x2, y2);
    return;
  }

  const phi = (phiDeg * Math.PI) / 180;
  const cosPhi = Math.cos(phi);
  const sinPhi = Math.sin(phi);
  const dx2 = 0.5 * (x1 - x2);
  const dy2 = 0.5 * (y1 - y2);
  const x1p = cosPhi * dx2 + sinPhi * dy2;
  const y1p = -sinPhi * dx2 + cosPhi * dy2;

  const lambda = (x1p * x1p) / (rx * rx) + (y1p * y1p) / (ry * ry);
  if (lambda > 1.0) {
    const scale = Math.sqrt(lambda);
    rx *= scale;
    ry *= scale;
  }

  const rx2 = rx * rx;
  const ry2 = ry * ry;
  const x1p2 = x1p * x1p;
  const y1p2 = y1p * y1p;
  const num = Math.max(0, rx2 * ry2 - rx2 * y1p2 - ry2 * x1p2);
  const den = Math.max(rx2 * y1p2 + ry2 * x1p2, 1e-12);
  const coef = (largeArcFlag === sweepFlag ? -1 : 1) * Math.sqrt(num / den);
  const cxp = (coef * rx * y1p) / ry;
  const cyp = (-coef * ry * x1p) / rx;

  const cx = cosPhi * cxp - sinPhi * cyp + 0.5 * (x1 + x2);
  const cy = sinPhi * cxp + cosPhi * cyp + 0.5 * (y1 + y2);

  const vecAngle = (ux: number, uy: number, vx: number, vy: number): number => {
    const dot = ux * vx + uy * vy;
    const len = Math.max(Math.hypot(ux, uy) * Math.hypot(vx, vy), 1e-12);
    const ratio = Math.max(-1, Math.min(1, dot / len));
    const sign = ux * vy - uy * vx < 0 ? -1 : 1;
    return sign * Math.acos(ratio);
  };

  const ux = (x1p - cxp) / rx;
  const uy = (y1p - cyp) / ry;
  const vx = (-x1p - cxp) / rx;
  const vy = (-y1p - cyp) / ry;
  const theta1 = vecAngle(1, 0, ux, uy);
  let dTheta = vecAngle(ux, uy, vx, vy);
  if (sweepFlag === 0 && dTheta > 0) dTheta -= 2 * Math.PI;
  if (sweepFlag === 1 && dTheta < 0) dTheta += 2 * Math.PI;

  const steps = Math.max(6, Math.min(64, Math.ceil((Math.abs(dTheta) / (Math.PI / 2)) * 8)));
  for (let i = 1; i <= steps; i++) {
    const a = theta1 + (dTheta * i) / steps;
    const ca = Math.cos(a);
    const sa = Math.sin(a);
    const px = cx + cosPhi * rx * ca - sinPhi * ry * sa;
    const py = cy + sinPhi * rx * ca + cosPhi * ry * sa;
    pushPoint(pts, px, py);
  }
}

/**
 * Parses an SVG `<path d="...">` attribute into one or more directed subpaths (in SVG space).
 * Supports M/m, L/l, H/h, V/v, C/c, S/s, Q/q, T/t, A/a, Z/z including implicit command repeats.
 */
function parseSvgPathData(d: string, flatness: number): [number, number][][] {
  const tokenRe = /[a-zA-Z]|[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?/g;
  const tokens = d.match(tokenRe);
  if (!tokens) return [];

  const subpaths: [number, number][][] = [];
  let current: [number, number][] = [];
  let cx = 0;
  let cy = 0;
  let sx = 0;
  let sy = 0;
  let prevCtrlX = 0;
  let prevCtrlY = 0;
  let prevCmd = '';
  let cmd = '';
  let idx = 0;

  const isCmd = (tok: string): boolean => /^[a-zA-Z]$/.test(tok);
  const nextNum = (): number => {
    if (idx >= tokens.length || isCmd(tokens[idx])) {
      throw new Error(`Unexpected end of SVG path parameters for command "${cmd}".`);
    }
    const v = Number(tokens[idx++]);
    if (!Number.isFinite(v)) {
      throw new Error(`Invalid number in SVG path command "${cmd}".`);
    }
    return v;
  };
  const nextFlag = (): number => {
    // SVG arc flags can be compactly concatenated (e.g. "01" -> 0, 1 or "0150" -> 0, 1, 50)
    if (idx >= tokens.length || isCmd(tokens[idx])) {
      throw new Error('Unexpected end of SVG arc flags.');
    }
    const raw = tokens[idx];
    if (raw.length > 1 && (raw[0] === '0' || raw[0] === '1')) {
      tokens[idx] = raw.slice(1);
      return Number(raw[0]);
    }
    idx++;
    return Number(raw) ? 1 : 0;
  };

  const flushSubpath = () => {
    if (current.length >= 2) {
      subpaths.push(current);
    }
    current = [];
  };

  while (idx < tokens.length) {
    if (isCmd(tokens[idx])) {
      cmd = tokens[idx++];
    } else if (!cmd) {
      break;
    }

    const rel = cmd === cmd.toLowerCase();
    const upper = cmd.toUpperCase();

    switch (upper) {
      case 'M': {
        flushSubpath();
        const x = nextNum() + (rel ? cx : 0);
        const y = nextNum() + (rel ? cy : 0);
        cx = x;
        cy = y;
        sx = x;
        sy = y;
        current = [[cx, cy]];
        prevCtrlX = cx;
        prevCtrlY = cy;
        prevCmd = upper;
        cmd = rel ? 'l' : 'L';
        break;
      }
      case 'L': {
        const x = nextNum() + (rel ? cx : 0);
        const y = nextNum() + (rel ? cy : 0);
        if (current.length === 0) current.push([cx, cy]);
        cx = x;
        cy = y;
        pushPoint(current, cx, cy);
        prevCtrlX = cx;
        prevCtrlY = cy;
        prevCmd = upper;
        break;
      }
      case 'H': {
        const x = nextNum() + (rel ? cx : 0);
        if (current.length === 0) current.push([cx, cy]);
        cx = x;
        pushPoint(current, cx, cy);
        prevCtrlX = cx;
        prevCtrlY = cy;
        prevCmd = upper;
        break;
      }
      case 'V': {
        const y = nextNum() + (rel ? cy : 0);
        if (current.length === 0) current.push([cx, cy]);
        cy = y;
        pushPoint(current, cx, cy);
        prevCtrlX = cx;
        prevCtrlY = cy;
        prevCmd = upper;
        break;
      }
      case 'C': {
        const x1 = nextNum() + (rel ? cx : 0);
        const y1 = nextNum() + (rel ? cy : 0);
        const x2 = nextNum() + (rel ? cx : 0);
        const y2 = nextNum() + (rel ? cy : 0);
        const x = nextNum() + (rel ? cx : 0);
        const y = nextNum() + (rel ? cy : 0);
        if (current.length === 0) current.push([cx, cy]);
        sampleCubicBezier(current, cx, cy, x1, y1, x2, y2, x, y, flatness);
        prevCtrlX = x2;
        prevCtrlY = y2;
        cx = x;
        cy = y;
        prevCmd = upper;
        break;
      }
      case 'S': {
        const x1 = prevCmd === 'C' || prevCmd === 'S' ? 2 * cx - prevCtrlX : cx;
        const y1 = prevCmd === 'C' || prevCmd === 'S' ? 2 * cy - prevCtrlY : cy;
        const x2 = nextNum() + (rel ? cx : 0);
        const y2 = nextNum() + (rel ? cy : 0);
        const x = nextNum() + (rel ? cx : 0);
        const y = nextNum() + (rel ? cy : 0);
        if (current.length === 0) current.push([cx, cy]);
        sampleCubicBezier(current, cx, cy, x1, y1, x2, y2, x, y, flatness);
        prevCtrlX = x2;
        prevCtrlY = y2;
        cx = x;
        cy = y;
        prevCmd = upper;
        break;
      }
      case 'Q': {
        const x1 = nextNum() + (rel ? cx : 0);
        const y1 = nextNum() + (rel ? cy : 0);
        const x = nextNum() + (rel ? cx : 0);
        const y = nextNum() + (rel ? cy : 0);
        if (current.length === 0) current.push([cx, cy]);
        sampleQuadraticBezier(current, cx, cy, x1, y1, x, y, flatness);
        prevCtrlX = x1;
        prevCtrlY = y1;
        cx = x;
        cy = y;
        prevCmd = upper;
        break;
      }
      case 'T': {
        const x1 = prevCmd === 'Q' || prevCmd === 'T' ? 2 * cx - prevCtrlX : cx;
        const y1 = prevCmd === 'Q' || prevCmd === 'T' ? 2 * cy - prevCtrlY : cy;
        const x = nextNum() + (rel ? cx : 0);
        const y = nextNum() + (rel ? cy : 0);
        if (current.length === 0) current.push([cx, cy]);
        sampleQuadraticBezier(current, cx, cy, x1, y1, x, y, flatness);
        prevCtrlX = x1;
        prevCtrlY = y1;
        cx = x;
        cy = y;
        prevCmd = upper;
        break;
      }
      case 'A': {
        const rx = nextNum();
        const ry = nextNum();
        const rot = nextNum();
        const largeArc = nextFlag();
        const sweep = nextFlag();
        const x = nextNum() + (rel ? cx : 0);
        const y = nextNum() + (rel ? cy : 0);
        if (current.length === 0) current.push([cx, cy]);
        sampleEllipticalArc(current, cx, cy, rx, ry, rot, largeArc, sweep, x, y);
        cx = x;
        cy = y;
        prevCtrlX = cx;
        prevCtrlY = cy;
        prevCmd = upper;
        break;
      }
      case 'Z': {
        if (current.length > 0) {
          pushPoint(current, sx, sy);
        }
        cx = sx;
        cy = sy;
        prevCtrlX = cx;
        prevCtrlY = cy;
        prevCmd = upper;
        flushSubpath();
        cmd = '';
        break;
      }
      default:
        throw new Error(`Unsupported SVG path command "${cmd}".`);
    }
  }

  flushSubpath();
  return subpaths;
}

interface InheritedStyle {
  transform: Mat2D;
  strokeWidth: number | null;
  mode?: CombMode;
  speed?: number;
}

function parseModeAttr(raw: string | undefined): CombMode | undefined {
  if (raw === undefined || raw.trim() === '') return undefined;
  const v = raw.trim().toLowerCase();
  if (!isValidCombMode(v)) {
    throw new Error(`Invalid SVG data-mode "${raw}". Expected analytic, hybrid, or physical.`);
  }
  return v;
}

function parseSpeedAttr(raw: string | undefined): number | undefined {
  if (raw === undefined || raw.trim() === '') return undefined;
  const v = Number(raw.trim());
  if (!Number.isFinite(v) || v <= 0) {
    throw new Error(`Invalid SVG data-speed "${raw}". Expected a positive finite number.`);
  }
  return v;
}

/**
 * Parses an SVG string into an ordered array of simultaneous `CombPass` layers.
 */
export function parseSvgCombingPattern(svgText: string, tineWidthScale = 1.0): CombPass[] {
  if (typeof svgText !== 'string' || !svgText.trim()) {
    throw new Error('SVG input is empty.');
  }
  if (!Number.isFinite(tineWidthScale) || tineWidthScale <= 0) {
    throw new Error(`Invalid tineWidthScale "${tineWidthScale}". Expected a positive number.`);
  }

  const root = parseXmlTree(svgText);
  if (!root || root.tag !== 'svg') {
    throw new Error('Invalid SVG document: missing root <svg> element.');
  }

  // Resolve viewBox (or width/height fallback)
  let vbX = 0;
  let vbY = 0;
  let vbW = 100;
  let vbH = 100;
  if (root.attrs['viewbox']) {
    const parts = extractSvgNumbers(root.attrs['viewbox']);
    if (parts.length !== 4 || parts[2] <= 0 || parts[3] <= 0) {
      throw new Error(`Invalid SVG viewBox "${root.attrs['viewbox']}".`);
    }
    [vbX, vbY, vbW, vbH] = parts;
  } else {
    const w = parseNumericLength(root.attrs['width']);
    const h = parseNumericLength(root.attrs['height']);
    if (w && w > 0) vbW = w;
    if (h && h > 0) vbH = h;
  }

  const vbScale = Math.max(vbW, vbH);
  const viewBoxFlatness = vbScale * 0.02;

  const toFluidCoords = (x: number, y: number): [number, number] => [
    (x - vbX) / vbW,
    1.0 - (y - vbY) / vbH,
  ];

  const extractShapeStrokes = (
    node: XmlNode,
    inherited: InheritedStyle,
  ): { strokes: CombStroke[]; mode?: CombMode } => {
    const styleMap = parseStyleMap(node.attrs['style']);
    if (isHiddenNode(node.attrs, styleMap)) return { strokes: [] };

    const localMat = mulMat(inherited.transform, parseTransformAttr(node.attrs['transform']));
    const scaleFac = matScaleFactor(localMat);
    const localFlatness = viewBoxFlatness / Math.max(scaleFac, 1e-6);

    const swRaw = parseNumericLength(styleMap['stroke-width'] ?? node.attrs['stroke-width']);
    const effectiveSw = swRaw !== null && swRaw > 0 ? swRaw : inherited.strokeWidth;
    const mode = parseModeAttr(node.attrs['data-mode']) ?? inherited.mode;
    const speed = parseSpeedAttr(node.attrs['data-speed']) ?? inherited.speed;

    const svgSubpaths: [number, number][][] = [];
    if (node.tag === 'line') {
      const x1 = parseNumericLength(node.attrs['x1']) ?? 0;
      const y1 = parseNumericLength(node.attrs['y1']) ?? 0;
      const x2 = parseNumericLength(node.attrs['x2']) ?? 0;
      const y2 = parseNumericLength(node.attrs['y2']) ?? 0;
      if (Math.hypot(x2 - x1, y2 - y1) > 1e-7) {
        svgSubpaths.push([
          [x1, y1],
          [x2, y2],
        ]);
      }
    } else if (node.tag === 'polyline' || node.tag === 'polygon') {
      const pts = parsePointsList(node.attrs['points']);
      if (pts.length >= 2) {
        if (node.tag === 'polygon') {
          pushPoint(pts, pts[0][0], pts[0][1]);
        }
        svgSubpaths.push(pts);
      }
    } else if (node.tag === 'path') {
      const d = node.attrs['d'];
      if (d) {
        svgSubpaths.push(...parseSvgPathData(d, localFlatness));
      }
    } else {
      return { strokes: [] };
    }

    const widthInViewBox =
      effectiveSw !== null ? effectiveSw * scaleFac : DEFAULT_STROKE_WIDTH_FRACTION * vbScale;
    const rawRadius = 0.5 * (widthInViewBox / vbScale) * tineWidthScale;
    const radius = Math.max(MIN_TINE_RADIUS, Math.min(MAX_TINE_RADIUS, rawRadius));

    const strokes: CombStroke[] = [];
    for (const sub of svgSubpaths) {
      const fluidPts: [number, number][] = [];
      for (const [sx, sy] of sub) {
        const [tx, ty] = applyMat(localMat, sx, sy);
        const [fx, fy] = toFluidCoords(tx, ty);
        pushPoint(fluidPts, fx, fy);
      }
      if (fluidPts.length >= 2) {
        const stroke: CombStroke = { points: fluidPts, radius };
        if (speed !== undefined) stroke.speed = speed;
        strokes.push(stroke);
      }
    }
    return { strokes, mode };
  };

  const passes: CombPass[] = [];
  const SKIP_TAGS = new Set(['defs', 'metadata', 'title', 'desc', 'style', 'clippath', 'mask']);

  const walkContainer = (
    container: XmlNode,
    inherited: InheritedStyle,
    passLabel?: string,
  ): void => {
    let pendingStrokes: CombStroke[] = [];
    let pendingMode: CombMode | undefined = inherited.mode;

    const flushPending = () => {
      if (pendingStrokes.length > 0) {
        const pass: CombPass = { strokes: pendingStrokes };
        if (pendingMode !== undefined) pass.mode = pendingMode;
        if (inherited.speed !== undefined) pass.speed = inherited.speed;
        if (passLabel) pass.label = passLabel;
        passes.push(pass);
        pendingStrokes = [];
      }
    };

    for (const child of container.children) {
      if (SKIP_TAGS.has(child.tag)) continue;
      const styleMap = parseStyleMap(child.attrs['style']);
      if (isHiddenNode(child.attrs, styleMap)) continue;

      if (child.tag === 'g') {
        flushPending();
        const childSw = parseNumericLength(styleMap['stroke-width'] ?? child.attrs['stroke-width']);
        const childMode = parseModeAttr(child.attrs['data-mode']);
        const childSpeed = parseSpeedAttr(child.attrs['data-speed']);
        const childInherited: InheritedStyle = {
          transform: mulMat(inherited.transform, parseTransformAttr(child.attrs['transform'])),
          strokeWidth: childSw !== null && childSw > 0 ? childSw : inherited.strokeWidth,
          mode: childMode ?? inherited.mode,
          speed: childSpeed ?? inherited.speed,
        };
        const label = child.attrs['id'] || child.attrs['inkscape:label'] || undefined;
        walkContainer(child, childInherited, label);
      } else {
        const { strokes, mode: shapeMode } = extractShapeStrokes(child, inherited);
        if (strokes.length > 0) {
          if (pendingStrokes.length > 0 && shapeMode !== pendingMode) {
            flushPending();
          }
          pendingMode = shapeMode;
          pendingStrokes.push(...strokes);
        }
      }
    }

    flushPending();
  };

  const rootStyle = parseStyleMap(root.attrs['style']);
  const rootSw = parseNumericLength(rootStyle['stroke-width'] ?? root.attrs['stroke-width']);
  const rootInherited: InheritedStyle = {
    transform: parseTransformAttr(root.attrs['transform']),
    strokeWidth: rootSw !== null && rootSw > 0 ? rootSw : null,
    mode: parseModeAttr(root.attrs['data-mode']),
    speed: parseSpeedAttr(root.attrs['data-speed']),
  };

  walkContainer(root, rootInherited);

  if (passes.length === 0) {
    throw new Error('SVG contains no drawable combing paths (<line>, <polyline>, <polygon>, or <path>).');
  }

  return passes;
}
