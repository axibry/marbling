/**
 * Pure CPU math for Milestone 4 Combing Engine & Curl Noise:
 * - Mixwell cylindrical-tine Reverse-Drift Functions (RDFs):
 *   Adapted from Mixwell (James & James, SIGGRAPH 2026, MIT License,
 *   https://github.com/dougjam/mixwell-2026):
 *   tine insertion/removal maps, 1D infinite-cylinder matched series (rdLine1DS),
 *   exact divergence-free regularized Mixwell brush matrix K(v; eps), and
 *   exact divergence-free compactly-supported windowed streamfunction curl
 *   with periodic wrapping and method-of-images wall reflections.
 * - Divergence-free 2D Curl Noise (Bridson et al., SIGGRAPH 2007):
 *   smooth quintic periodic/walled streamfunction potential and analytical curl.
 */

import type { BoundaryMode } from './types';

export const VALID_COMB_MODES = ['analytic', 'hybrid', 'physical'] as const;
export type CombMode = (typeof VALID_COMB_MODES)[number];

export const VALID_COMB_PATTERNS = [
  'bouquet',
  'bouquet2way',
  'birdwing',
  'birdwing2way',
  'dovetail',
  'chrysanthemum',
  'spiked',
  'brushed',
  'truchet',
  'hexagonal',
  'hyperbolic',
] as const;
export type CombPatternName = (typeof VALID_COMB_PATTERNS)[number];

export function isValidCombMode(value: unknown): value is CombMode {
  return typeof value === 'string' && (VALID_COMB_MODES as readonly string[]).includes(value);
}

export function isValidCombPattern(value: unknown): value is CombPatternName {
  return typeof value === 'string' && (VALID_COMB_PATTERNS as readonly string[]).includes(value);
}

export interface CombStroke {
  /** Ordered polyline vertices in [0, 1] fluid coordinates (+Y up, start -> end). */
  points: [number, number][];
  /** Tine radius in tray units (diameter / 2), strictly > 0. */
  radius: number;
  /** Optional stroke speed multiplier (default 1.0, used for hybrid wake & physical moving tines). */
  speed?: number;
  /**
   * Optional flag for full-span straight periodic line strokes along a periodic axis.
   * When all strokes in a pass share the same infinite line axis along a periodic boundary,
   * exact 1D Maxwell drift (`mixwellRdLine1D`) applies in closed form with det(J) === 1.
   */
  infinite?: boolean;
}

export interface CombPass {
  /** All strokes in a pass execute simultaneously. */
  strokes: CombStroke[];
  /** Optional execution mode override (e.g. from SVG `data-mode`). */
  mode?: CombMode;
  /** Optional speed multiplier override (e.g. from SVG `data-speed`). */
  speed?: number;
  /** Optional human-readable layer label (e.g. SVG `<g id="...">`). */
  label?: string;
}

/** Cutoff multiple of tine radius matching MixwellBrush.glsl `RDSEGMENT_MASK_R_FACTOR`. */
export const MIXWELL_MASK_R_FACTOR = 10.0;
/** Cap on support radius (< 0.5) so at most one periodic image lies inside support. */
export const MIXWELL_MAX_RMAX = 0.48;
/**
 * Smooth divergence-free tine core regularization factor `alpha = delta / r_tine` in
 * `psi = (d x v) * (1 - sqrt(r^2 + delta^2) / sqrt(r^2 + r_tine^2))`.
 * Replaces the C^0 cone cusp (infinite stagnation stretch at r = 0) with a C^infinity smooth
 * core (`u(0) = (1 - alpha) * d`) while keeping `div(u) === 0` and `det(J) === 1` identically.
 */
export const MIXWELL_CORE_REGULARIZATION = 0.20;
/**
 * Regularized core floor `y = sqrt((|h|/r)^2 + eps^2)` for 1D infinite-line Maxwell drift,
 * calibrated to match the finite smooth-core centerline drift (`~3.805 * r` at `alpha = 0.20`).
 */
export const MIXWELL_RD1D_CORE_EPS = 0.0241;
/** Adaptive midpoint step factor (dL = min(distLeft, STEP_FACTOR * max(r, R))). */
export const MIXWELL_ADAPTIVE_STEP_FACTOR = 0.14;
/** Safety iteration cap for adaptive RK2 integration (paired with completion step floor). */
export const MIXWELL_MAX_ADAPTIVE_STEPS = 1024;

const WALL_CURL_TAPER_WIDTH = 0.08;

/** Computes compact-support outer cutoff radius Rmax for a tine of radius r. */
export function mixwellSupportRadius(r: number): number {
  return Math.min(MIXWELL_MASK_R_FACTOR * Math.max(r, 1e-4), MIXWELL_MAX_RMAX);
}

/**
 * Area-preserving 2D cylindrical tine insertion map (James & James, Mixwell 2026):
 * pushes fluid radially outward from the origin to accommodate a tine of radius r.
 * Maps R^2 \ {0} -> {||p'|| > r} with det(J) === 1 everywhere.
 */
export function mixwellTineInsertionMap(x: number, y: number, r: number): [number, number] {
  let px = x;
  let py = y;
  let r2 = px * px + py * py;
  if (r2 < 1e-16) {
    px = 1e-8;
    py = 0;
    r2 = 1e-16;
  }
  const R = Math.sqrt(r2);
  const S = Math.sqrt(r2 + r * r);
  const scale = S / R;
  return [px * scale, py * scale];
}

/**
 * Area-preserving 2D cylindrical tine removal map (James & James, Mixwell 2026):
 * exact inverse of `mixwellTineInsertionMap` for ||p|| >= r, with det(J) === 1.
 */
export function mixwellTineRemovalMap(x: number, y: number, r: number): [number, number] {
  const r2 = x * x + y * y;
  if (r2 <= r * r) {
    return [0, 0];
  }
  const R = Math.sqrt(r2);
  const S = Math.sqrt(Math.max(0, r2 - r * r));
  const scale = S / R;
  return [x * scale, y * scale];
}

/**
 * Matched 3-regime series approximation to Maxwell's 1D infinite-cylinder reverse drift
 * (`rdLine1DS` from MixwellBrush.glsl, James & James 2026, MIT License) with smooth
 * finite-core regularization (`MIXWELL_RD1D_CORE_EPS`) to prevent sub-pixel centerline spikes.
 * Returns negative reverse-drift scalar along the forward stroke direction `dir`.
 */
export function mixwellRdLine1D(height: number, r: number, coreEps = MIXWELL_RD1D_CORE_EPS): number {
  const rr = Math.max(r, 1e-5);
  const yRaw = Math.abs(height) / rr;
  const eps = Math.max(coreEps, 1e-4);
  const y = Math.sqrt(yRaw * yRaw + eps * eps);

  let dx = 0;
  if (y > 6.50416858646776) {
    const h = 1.0 / y;
    const h2 = h * h;
    const h3 = h * h2;
    const poly = (((6615.0 * h2 - 1960.0) * h2 + 600.0) * h2 - 192.0) * h2 + 64.0;
    dx = -(Math.PI / 256.0) * h3 * poly;
  } else if (y > 0.8220844420096408) {
    const dy = y - 2.3;
    const num =
      ((((-1.01973e-7 * dy + 1.77539e-6) * dy - 0.0068946) * dy - 0.043355) * dy - 0.0937878) * dy -
      0.0413839;
    const den =
      (((((0.00875686 * dy + 0.115772) * dy + 0.665761) * dy + 2.08615) * dy + 3.66495) * dy +
        3.26035) *
        dy +
      1.0;
    dx = num / den;
  } else {
    const z = y * y;
    const A =
      (((0.00015811568 * z - 0.00096477622) * z + 0.0076619254) * z - 0.16369764) * z -
      0.039720771;
    const B =
      (((-0.00018775463 * z + 0.0010681152) * z - 0.0073242188) * z + 0.09375) * z + 0.5;
    dx = A + B * Math.log(y);
  }
  return 2.0 * rr * dx;
}

/**
 * Exact regularized Mixwell Brush matrix K(v; eps) (`getMixwellBrushMatrix`, James & James 2026).
 * Returns [Kxx, Kxy, Kyx, Kyy]. For any brush velocity d, u(v) = K(v; eps) d satisfies
 * div(u) === 0 identically everywhere and u(0) = d (canonical unsmoothed core).
 */
export function mixwellBrushMatrix(
  vx: number,
  vy: number,
  eps: number,
): [number, number, number, number] {
  const e = Math.max(eps, 1e-5);
  const r2 = vx * vx + vy * vy;
  const e2 = e * e;
  const s = r2 + e2;
  const invSqrtS = 1.0 / Math.sqrt(s);
  const invD = invSqrtS / s;

  const invR = 1.0 / Math.sqrt(Math.max(r2, 1e-20));
  const R = r2 * invR;

  const Afd = 1.0 - R * (r2 + 2.0 * e2) * invD;
  const Bfd = e2 * invR * invD;

  const xx = Bfd * vx * vx;
  const xy = Bfd * vx * vy;
  const yy = Bfd * vy * vy;
  return [Afd + xx, xy, xy, Afd + yy];
}

/**
 * Exact divergence-free compact-support Mixwell brush velocity:
 *   u = curl(w(R) * psi_alpha(v; d, eps))
 * where
 *   psi_alpha(v; d, eps) = (d x v) * (1 - sqrt(r^2 + (alpha * eps)^2) / sqrt(r^2 + eps^2))
 * is a C^infinity-regularized streamfunction (`alpha = MIXWELL_CORE_REGULARIZATION`, reducing
 * identically to the canonical Mixwell kernel as `alpha -> 0`), and w(R) is a C^3 septic cutoff
 * on [0.5*Rmax, Rmax] so u is C^2 smooth across both cutoff circles.
 *
 * Properties:
 * - C^infinity smooth at v = 0 with finite peak speed u(0) = (1 - alpha) * d (eliminates
 *   unphysical infinite stagnation stretch & sub-pixel centerline aliasing)
 * - Identically 0 for R >= Rmax
 * - Identically divergence-free (div u === 0, det J === 1) everywhere
 */
export function mixwellWindowedBrushVel(
  vx: number,
  vy: number,
  dx: number,
  dy: number,
  eps: number,
  rMax = mixwellSupportRadius(eps),
  coreAlpha = MIXWELL_CORE_REGULARIZATION,
): [number, number] {
  const r2 = vx * vx + vy * vy;
  if (r2 >= rMax * rMax) {
    return [0, 0];
  }
  const e = Math.max(eps, 1e-5);
  const e2 = e * e;
  const alpha = Math.max(0, Math.min(0.95, coreAlpha));
  const delta = alpha * e;
  const d2 = delta * delta;
  const s = r2 + e2;
  const invSqrtS = 1.0 / Math.sqrt(s);

  const cross = -vx * dy + vy * dx;
  let f: number;
  let kx: number;
  let ky: number;
  if (d2 > 0) {
    const sqrtQ = Math.sqrt(r2 + d2);
    f = 1.0 - sqrtQ * invSqrtS;
    const df = (-0.5 * (e2 - d2) * invSqrtS) / (sqrtQ * s);
    const scale = 2.0 * cross * df;
    kx = f * dx + scale * vy;
    ky = f * dy - scale * vx;
  } else {
    const R = Math.sqrt(r2);
    const invD = invSqrtS / s;
    const invR = R > 1e-10 ? 1.0 / R : 0.0;
    const Afd = 1.0 - R * (r2 + 2.0 * e2) * invD;
    const Bfd = R > 1e-10 ? e2 * invR * invD : 0.0;
    const vDotD = vx * dx + vy * dy;
    f = 1.0 - R * invSqrtS;
    kx = Afd * dx + Bfd * vDotD * vx;
    ky = Afd * dy + Bfd * vDotD * vy;
  }

  const rIn = 0.5 * rMax;
  if (r2 <= rIn * rIn) {
    return [kx, ky];
  }

  const R = Math.sqrt(r2);
  const invR = 1.0 / Math.max(R, 1e-10);
  const span = Math.max(rMax - rIn, 1e-6);
  const t = (R - rIn) / span;
  const om = 1.0 - t;
  const t2 = t * t;
  const t3 = t2 * t;
  // C^3 septic taper from 1 -> 0 so u = curl(w * psi) is C^2 smooth across both cutoff circles
  const w = 1.0 - t3 * t * (35.0 - 84.0 * t + 70.0 * t2 - 20.0 * t3);
  const dwdr = (-140.0 * t3 * om * om * om) / span;

  const psi = cross * f;
  const corr = psi * dwdr * invR;
  return [w * kx + corr * vy, w * ky - corr * vx];
}

function wrapDelta(delta: number): number {
  return delta - Math.round(delta);
}

function wrapUnit(x: number): number {
  const r = x - Math.floor(x);
  return r < 0 ? r + 1 : r;
}

function clampUnit(x: number): number {
  return x < 0 ? 0 : x > 1 ? 1 : x;
}

/**
 * Evaluates windowed Mixwell brush velocity at point (px, py) from a tine at (bx, by)
 * moving with velocity/displacement (vx, vy), honoring periodic wrapping and walled
 * method-of-images. A tine outside [0, 1] on a walled axis cannot stir fluid through the wall.
 */
export function evalMixwellBoundaryVel(
  px: number,
  py: number,
  bx: number,
  by: number,
  vx: number,
  vy: number,
  radius: number,
  bcX: BoundaryMode,
  bcY: BoundaryMode,
  coreAlpha = MIXWELL_CORE_REGULARIZATION,
): [number, number] {
  if ((bcX === 'walled' && (bx < 0 || bx > 1)) || (bcY === 'walled' && (by < 0 || by > 1))) {
    return [0, 0];
  }

  const rMax = mixwellSupportRadius(radius);
  const nX = bcX === 'walled' ? 2 : 1;
  const nY = bcY === 'walled' ? 2 : 1;

  // Nearest wall reflection coordinate for walled axes (at most one image can lie within rMax <= 0.48)
  const mirrorBx = bx < 0.5 ? -bx : 2.0 - bx;
  const mirrorBy = by < 0.5 ? -by : 2.0 - by;

  let ux = 0;
  let uy = 0;
  for (let ix = 0; ix < nX; ix++) {
    const imgBx = ix === 0 ? bx : mirrorBx;
    const imgVx = ix === 0 ? vx : -vx;
    const dx = bcX === 'periodic' ? wrapDelta(px - imgBx) : px - imgBx;
    if (Math.abs(dx) >= rMax) continue;

    for (let iy = 0; iy < nY; iy++) {
      const imgBy = iy === 0 ? by : mirrorBy;
      const imgVy = iy === 0 ? vy : -vy;
      const dy = bcY === 'periodic' ? wrapDelta(py - imgBy) : py - imgBy;
      if (dx * dx + dy * dy >= rMax * rMax) continue;

      const [wx, wy] = mixwellWindowedBrushVel(dx, dy, imgVx, imgVy, radius, rMax, coreAlpha);
      ux += wx;
      uy += wy;
    }
  }
  return [ux, uy];
}

/** Minimum wrapped/Euclidean distance between point p and tine b under boundary modes. */
function boundaryDistance(
  px: number,
  py: number,
  bx: number,
  by: number,
  bcX: BoundaryMode,
  bcY: BoundaryMode,
): number {
  const dx = bcX === 'periodic' ? wrapDelta(px - bx) : px - bx;
  const dy = bcY === 'periodic' ? wrapDelta(py - by) : py - by;
  return Math.hypot(dx, dy);
}

/**
 * Reverse drift displacement (p_prev - p0) for a single finite cylindrical tine stroke
 * moving from (ax, ay) -> (bx, by) with radius `r`, using adaptive RK2 midpoint integration.
 * Enforces a completion step floor so integration always reaches the stroke start cleanly.
 */
export function evalMixwellSegmentReverseDrift(
  px0: number,
  py0: number,
  r: number,
  ax: number,
  ay: number,
  bx: number,
  by: number,
  bcX: BoundaryMode = 'periodic',
  bcY: BoundaryMode = 'periodic',
  coreAlpha = MIXWELL_CORE_REGULARIZATION,
): [number, number] {
  const revX = ax - bx;
  const revY = ay - by;
  const L = Math.hypot(revX, revY);
  if (L <= 1e-12) return [0, 0];

  const dirX = revX / L;
  const dirY = revY / L;
  let distLeft = L;
  let cx = bx;
  let cy = by;
  let px = px0;
  let py = py0;
  const radius = Math.max(r, 1e-4);

  for (let iter = 0; iter < MIXWELL_MAX_ADAPTIVE_STEPS && distLeft > 1e-12; iter++) {
    const R = boundaryDistance(px, py, cx, cy, bcX, bcY);
    const minFloor = distLeft / (MIXWELL_MAX_ADAPTIVE_STEPS - iter);
    const dL = Math.min(distLeft, Math.max(minFloor, MIXWELL_ADAPTIVE_STEP_FACTOR * Math.max(radius, R)));
    distLeft -= dL;

    const dbx = dL * dirX;
    const dby = dL * dirY;
    const [u1x, u1y] = evalMixwellBoundaryVel(px, py, cx, cy, dbx, dby, radius, bcX, bcY, coreAlpha);
    const pmidX = px + 0.5 * u1x;
    const pmidY = py + 0.5 * u1y;
    const cmidX = cx + 0.5 * dbx;
    const cmidY = cy + 0.5 * dby;
    const [u2x, u2y] = evalMixwellBoundaryVel(
      pmidX,
      pmidY,
      cmidX,
      cmidY,
      dbx,
      dby,
      radius,
      bcX,
      bcY,
      coreAlpha,
    );

    px += u2x;
    py += u2y;
    cx += dbx;
    cy += dby;
  }

  return [px - px0, py - py0];
}

interface PreparedStroke {
  points: [number, number][];
  cumLen: number[];
  totalLen: number;
  radius: number;
  rMax: number;
  minX: number;
  maxX: number;
  minY: number;
  maxY: number;
}

function prepareStroke(stroke: CombStroke): PreparedStroke | null {
  if (stroke.points.length < 2) return null;
  const cumLen = [0];
  let total = 0;
  let minX = stroke.points[0][0];
  let maxX = minX;
  let minY = stroke.points[0][1];
  let maxY = minY;
  for (let i = 1; i < stroke.points.length; i++) {
    const [x0, y0] = stroke.points[i - 1];
    const [x1, y1] = stroke.points[i];
    total += Math.hypot(x1 - x0, y1 - y0);
    cumLen.push(total);
    if (x1 < minX) minX = x1;
    if (x1 > maxX) maxX = x1;
    if (y1 < minY) minY = y1;
    if (y1 > maxY) maxY = y1;
  }
  if (total <= 1e-8) return null;
  const radius = Math.max(stroke.radius, 1e-4);
  return {
    points: stroke.points,
    cumLen,
    totalLen: total,
    radius,
    rMax: mixwellSupportRadius(radius),
    minX,
    maxX,
    minY,
    maxY,
  };
}

/** Samples continuous arc-length parameterized polyline position b(t) for t in [0, 1]. */
function sampleStrokePos(s: PreparedStroke, t: number): [number, number] {
  const target = Math.max(0, Math.min(1, t)) * s.totalLen;
  let lo = 0;
  let hi = s.points.length - 2;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (target > s.cumLen[mid + 1]) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  const segStart = s.cumLen[lo];
  const segLen = Math.max(s.cumLen[lo + 1] - segStart, 1e-12);
  const alpha = Math.max(0, Math.min(1, (target - segStart) / segLen));
  const [ax, ay] = s.points[lo];
  const [bx, by] = s.points[lo + 1];
  return [ax + (bx - ax) * alpha, ay + (by - ay) * alpha];
}

function pointNearStrokeBounds(
  px: number,
  py: number,
  s: PreparedStroke,
  bcX: BoundaryMode,
  bcY: BoundaryMode,
  extraMargin = 0,
): boolean {
  const pad = s.rMax + extraMargin;
  const checkAxis = (p: number, lo: number, hi: number, bc: BoundaryMode): boolean => {
    if (hi - lo + 2 * pad >= 1.0 && bc === 'periodic') return true;
    if (bc === 'periodic') {
      const mid = 0.5 * (lo + hi);
      const half = 0.5 * (hi - lo) + pad;
      return Math.abs(wrapDelta(p - mid)) <= half;
    }
    return p >= lo - pad && p <= hi + pad;
  };
  return checkAxis(px, s.minX, s.maxX, bcX) && checkAxis(py, s.minY, s.maxY, bcY);
}

/** Must match MAX_NEAR_STROKES and NEAR_REBUILD_MARGIN in src/sim/shaders/combs.wgsl. */
export const MIXWELL_GPU_MAX_NEAR_STROKES = 16;
export const MIXWELL_GPU_NEAR_REBUILD_MARGIN = 0.045;

export interface MixwellCullingMetrics {
  totalStrokes: number;
  meanNearStrokes: number;
  maxNearStrokes: number;
  overflowPixels: number;
  earlyOutPixels: number;
  sampledPixels: number;
}

/**
 * Deterministic CPU reference of the per-pixel AABB near-list culling performed by
 * `apply_comb_chain_pass` in `combs.wgsl`. Guards culling efficiency without machine-speed timing flakes.
 */
export function measureMixwellPassCulling(
  pass: CombPass,
  bcX: BoundaryMode,
  bcY: BoundaryMode,
  sampleRes = 64,
): MixwellCullingMetrics {
  const strokes: PreparedStroke[] = [];
  for (const raw of pass.strokes) {
    const prep = prepareStroke(raw);
    if (prep) strokes.push(prep);
  }
  const res = Math.max(1, Math.floor(sampleRes));
  let sumNear = 0;
  let maxNear = 0;
  let overflowPixels = 0;
  let earlyOutPixels = 0;
  for (let j = 0; j < res; j++) {
    const py = (j + 0.5) / res;
    for (let i = 0; i < res; i++) {
      const px = (i + 0.5) / res;
      let near = 0;
      let exactNear = false;
      for (let k = 0; k < strokes.length; k++) {
        if (pointNearStrokeBounds(px, py, strokes[k], bcX, bcY, MIXWELL_GPU_NEAR_REBUILD_MARGIN)) {
          near++;
          if (!exactNear && pointNearStrokeBounds(px, py, strokes[k], bcX, bcY, 0)) {
            exactNear = true;
          }
        }
      }
      if (!exactNear) {
        earlyOutPixels++;
      } else {
        sumNear += near;
        if (near > maxNear) maxNear = near;
        if (near > MIXWELL_GPU_MAX_NEAR_STROKES) overflowPixels++;
      }
    }
  }
  const sampledPixels = res * res;
  const activePixels = Math.max(1, sampledPixels - earlyOutPixels);
  return {
    totalStrokes: strokes.length,
    meanNearStrokes: sumNear / activePixels,
    maxNearStrokes: maxNear,
    overflowPixels,
    earlyOutPixels,
    sampledPixels,
  };
}

/**
 * Checks if a CombPass qualifies for the exact closed-form infinite-line Maxwell RDF fast path:
 * all strokes marked `infinite: true`, 2-point straight axis-aligned strokes along a periodic axis.
 */
export function isInfinitePeriodicLinePass(
  pass: CombPass,
  bcX: BoundaryMode,
  bcY: BoundaryMode,
): { axis: 'x' | 'y' } | null {
  if (pass.strokes.length === 0) return null;
  let axis: 'x' | 'y' | null = null;
  for (const s of pass.strokes) {
    if (!s.infinite || s.points.length !== 2) return null;
    const dx = s.points[1][0] - s.points[0][0];
    const dy = s.points[1][1] - s.points[0][1];
    const isX = Math.abs(dy) < 1e-6 && Math.abs(dx) > 1e-4;
    const isY = Math.abs(dx) < 1e-6 && Math.abs(dy) > 1e-4;
    if (!isX && !isY) return null;
    const strokeAxis = isX ? 'x' : 'y';
    if (axis === null) axis = strokeAxis;
    else if (axis !== strokeAxis) return null;
  }
  if (axis === 'x' && bcX !== 'periodic') return null;
  if (axis === 'y' && bcY !== 'periodic') return null;
  return axis ? { axis } : null;
}

/**
 * 5-tap center + Rotated Grid Super-Sampling (RGSS) sub-pixel offsets (matching `combs.wgsl`).
 * Zero-mean, 90° rotationally symmetric, and projects onto 5 evenly spaced diagonals (every
 * 0.177 px along both ±45° axes) so sub-pixel diagonal tendrils cannot thread between taps.
 */
export const MIXWELL_RGSS_OFFSETS: readonly [number, number][] = [
  [0.0, 0.0],
  [-0.375, -0.125],
  [0.125, -0.375],
  [-0.125, 0.375],
  [0.375, 0.125],
];

/**
 * 2-tier 9-tap sub-pixel stencil (matching `combs.wgsl`):
 * - Indices 0..4: center + 4 RGSS offsets (Tier 1, 5-tap average)
 * - Indices 5..8: 4 complementary mirrored RGSS offsets (Tier 2, 9-tap average on high-stretch tips)
 * Zero-mean, 90° rotational + mirror symmetric, and strictly inside [-0.375, +0.375]^2 so thin
 * tendrils cannot thread through gaps at any stroke angle (including 15°/30°/55°).
 */
export const MIXWELL_SUPERSAMPLE_TAPS_9: readonly [number, number][] = [
  ...MIXWELL_RGSS_OFFSETS,
  [-0.125, -0.375],
  [0.375, -0.125],
  [-0.375, 0.125],
  [0.125, 0.375],
];

/** Smoothstep stretch thresholds (in pullback-pixels per output-pixel) for Tier-1 (5-tap) & Tier-2 (9-tap). */
export const MIXWELL_STRETCH_BLEND5_LO = 1.5;
export const MIXWELL_STRETCH_BLEND5_HI = 2.2;
export const MIXWELL_STRETCH_BLEND9_LO = 2.5;
export const MIXWELL_STRETCH_BLEND9_HI = 3.5;

function smoothstep01(edge0: number, edge1: number, x: number): number {
  const t = Math.max(0, Math.min(1, (x - edge0) / Math.max(edge1 - edge0, 1e-6)));
  return t * t * (3 - 2 * t);
}

/**
 * Computes smooth 2-tier supersampling blend factors from local pullback Jacobian stretch:
 * - `stretch <= 1.5` (e.g. unstretched flanks or back-and-forth combs that canceled out): `blend5 = 0` (100% crisp 1-tap).
 * - `1.5 < stretch < 2.2`: smooth ramp from 1-tap to 5-tap center+RGSS.
 * - `stretch > 2.5`: smooth ramp from 5-tap to 9-tap on heavily compressed tendril tips.
 */
export function computeCombStretchBlends(stretch: number): { blend5: number; blend9: number } {
  if (!Number.isFinite(stretch) || stretch <= MIXWELL_STRETCH_BLEND5_LO) {
    return { blend5: 0, blend9: 0 };
  }
  return {
    blend5: smoothstep01(MIXWELL_STRETCH_BLEND5_LO, MIXWELL_STRETCH_BLEND5_HI, stretch),
    blend9: smoothstep01(MIXWELL_STRETCH_BLEND9_LO, MIXWELL_STRETCH_BLEND9_HI, stretch),
  };
}

/**
 * Evaluates backward pullback coordinate (p_src_x, p_src_y) for an entire simultaneous CombPass.
 * - Uses exact 1D Maxwell drift (`mixwellRdLine1D`, summed across k = -1, 0, 1 perpendicular
 *   periodic images) for infinite periodic straight passes.
 * - Uses simultaneous adaptive RK2 midpoint integration with continuous secant displacements
 *   `db = b(t - dt) - b(t)` across polyline vertices and an all-or-nothing initial early-out
 *   (never dropping strokes mid-flight) so maps remain smooth and area-preserving.
 */
export function evalMixwellPassPullback(
  px0: number,
  py0: number,
  pass: CombPass,
  bcX: BoundaryMode = 'periodic',
  bcY: BoundaryMode = 'periodic',
  coreAlpha = MIXWELL_CORE_REGULARIZATION,
): [number, number] {
  const inf = isInfinitePeriodicLinePass(pass, bcX, bcY);
  if (inf) {
    let px = px0;
    let py = py0;
    if (inf.axis === 'x') {
      let shiftX = 0;
      for (const s of pass.strokes) {
        const sign = s.points[1][0] >= s.points[0][0] ? 1 : -1;
        const y0 = s.points[0][1];
        if (bcY === 'periodic') {
          const dy = wrapDelta(py0 - y0);
          for (let k = -1; k <= 1; k++) {
            shiftX += mixwellRdLine1D(Math.abs(dy + k), s.radius) * sign;
          }
        } else {
          if (y0 >= 0 && y0 <= 1) {
            shiftX += mixwellRdLine1D(Math.abs(py0 - y0), s.radius) * sign;
          }
        }
      }
      px = wrapUnit(px0 + shiftX);
      py = bcY === 'periodic' ? wrapUnit(py0) : clampUnit(py0);
    } else {
      let shiftY = 0;
      for (const s of pass.strokes) {
        const sign = s.points[1][1] >= s.points[0][1] ? 1 : -1;
        const x0 = s.points[0][0];
        if (bcX === 'periodic') {
          const dx = wrapDelta(px0 - x0);
          for (let k = -1; k <= 1; k++) {
            shiftY += mixwellRdLine1D(Math.abs(dx + k), s.radius) * sign;
          }
        } else {
          if (x0 >= 0 && x0 <= 1) {
            shiftY += mixwellRdLine1D(Math.abs(px0 - x0), s.radius) * sign;
          }
        }
      }
      px = bcX === 'periodic' ? wrapUnit(px0) : clampUnit(px0);
      py = wrapUnit(py0 + shiftY);
    }
    return [px, py];
  }

  const strokes: PreparedStroke[] = [];
  let anyNear = false;
  for (const raw of pass.strokes) {
    const prep = prepareStroke(raw);
    if (!prep) continue;
    strokes.push(prep);
    if (!anyNear && pointNearStrokeBounds(px0, py0, prep, bcX, bcY)) {
      anyNear = true;
    }
  }
  // Exact all-or-nothing early-out: if p0 is outside every stroke's padded AABB, u(p0, t) === 0 for all t.
  if (!anyNear) {
    return [
      bcX === 'periodic' ? wrapUnit(px0) : clampUnit(px0),
      bcY === 'periodic' ? wrapUnit(py0) : clampUnit(py0),
    ];
  }

  let t = 1.0;
  let px = px0;
  let py = py0;
  const n = strokes.length;
  const b0x = new Float64Array(n);
  const b0y = new Float64Array(n);
  const dbx = new Float64Array(n);
  const dby = new Float64Array(n);

  for (let iter = 0; iter < MIXWELL_MAX_ADAPTIVE_STEPS && t > 1e-9; iter++) {
    let dt = t;
    for (let k = 0; k < n; k++) {
      const s = strokes[k];
      const [bx, by] = sampleStrokePos(s, t);
      b0x[k] = bx;
      b0y[k] = by;
      const R = boundaryDistance(px, py, bx, by, bcX, bcY);
      const dtStroke = (MIXWELL_ADAPTIVE_STEP_FACTOR * Math.max(s.radius, R)) / s.totalLen;
      if (dtStroke < dt) dt = dtStroke;
    }
    const minFloor = t / (MIXWELL_MAX_ADAPTIVE_STEPS - iter);
    dt = Math.min(t, Math.max(minFloor, dt));
    const tNext = Math.max(0, t - dt);

    // Stage 1: evaluate with exact continuous secant displacement db = b(t - dt) - b(t)
    let u1x = 0;
    let u1y = 0;
    for (let k = 0; k < n; k++) {
      const s = strokes[k];
      const [b1x, b1y] = sampleStrokePos(s, tNext);
      const sx = b1x - b0x[k];
      const sy = b1y - b0y[k];
      dbx[k] = sx;
      dby[k] = sy;
      const [vx, vy] = evalMixwellBoundaryVel(
        px,
        py,
        b0x[k],
        b0y[k],
        sx,
        sy,
        s.radius,
        bcX,
        bcY,
        coreAlpha,
      );
      u1x += vx;
      u1y += vy;
    }

    // Stage 2 (midpoint): continuous midpoint tine position 0.5 * (b0 + b1)
    const pmidX = px + 0.5 * u1x;
    const pmidY = py + 0.5 * u1y;
    let u2x = 0;
    let u2y = 0;
    for (let k = 0; k < n; k++) {
      const s = strokes[k];
      const bmx = b0x[k] + 0.5 * dbx[k];
      const bmy = b0y[k] + 0.5 * dby[k];
      const [vx, vy] = evalMixwellBoundaryVel(
        pmidX,
        pmidY,
        bmx,
        bmy,
        dbx[k],
        dby[k],
        s.radius,
        bcX,
        bcY,
        coreAlpha,
      );
      u2x += vx;
      u2y += vy;
    }

    px += u2x;
    py += u2y;
    t = tNext;
  }

  return [
    bcX === 'periodic' ? wrapUnit(px) : clampUnit(px),
    bcY === 'periodic' ? wrapUnit(py) : clampUnit(py),
  ];
}

/**
 * Pure CPU reference for a deferred analytic comb chain (`passes[0], ..., passes[k-1]` applied in
 * chronological order): composes exact backward pullbacks in reverse order (`passes[k-1] -> ... -> passes[0]`)
 * so consecutive comb passes sample the pre-chain base ink only once without cumulative blur.
 */
export function evalMixwellChainPullback(
  px0: number,
  py0: number,
  passes: readonly CombPass[],
  bcX: BoundaryMode = 'periodic',
  bcY: BoundaryMode = 'periodic',
  coreAlpha = MIXWELL_CORE_REGULARIZATION,
): [number, number] {
  let px = px0;
  let py = py0;
  for (let i = passes.length - 1; i >= 0; i--) {
    [px, py] = evalMixwellPassPullback(px, py, passes[i], bcX, bcY, coreAlpha);
  }
  return [
    bcX === 'periodic' ? wrapUnit(px) : clampUnit(px),
    bcY === 'periodic' ? wrapUnit(py) : clampUnit(py),
  ];
}

/**
 * Returns symmetric perpendicular offsets for `tineCount` comb tines spaced by `spacing`.
 * Shared between interactive Comb stroke builder and live multi-tine cursor preview.
 */
export function getCombTineOffsets(tineCount: number, spacing: number): number[] {
  const count = Math.max(1, Math.round(tineCount));
  const half = 0.5 * (count - 1);
  const offsets: number[] = [];
  for (let i = 0; i < count; i++) {
    offsets.push((i - half) * spacing);
  }
  return offsets;
}

/**
 * Constructs a simultaneous multi-tine `CombPass` along a drag segment (x0, y0) -> (x1, y1).
 */
export function buildInteractiveCombPass(
  x0: number,
  y0: number,
  x1: number,
  y1: number,
  tineCount: number,
  spacing: number,
  radius: number,
  speed = 1.0,
  mode?: CombMode,
): CombPass {
  const dx = x1 - x0;
  const dy = y1 - y0;
  const len = Math.hypot(dx, dy);
  const nx = len > 1e-8 ? -dy / len : 0;
  const ny = len > 1e-8 ? dx / len : 1;

  const offsets = getCombTineOffsets(tineCount, spacing);
  const strokes: CombStroke[] = offsets.map((off) => ({
    points: [
      [x0 + nx * off, y0 + ny * off],
      [x1 + nx * off, y1 + ny * off],
    ],
    radius: Math.max(radius, 1e-4),
    speed,
  }));

  const pass: CombPass = { strokes, speed };
  if (mode !== undefined) pass.mode = mode;
  return pass;
}

const MAX_INTERACTIVE_COMB_POINTS = 128;

/**
 * Constructs a simultaneous multi-tine `CombPass` along a dragged polyline, offsetting each tine
 * as a rigid rake perpendicular to the stroke chord so curved sweeps never self-intersect.
 * Returns `null` when the polyline is shorter than `1e-4` tray units.
 */
export function buildInteractiveCombPolylinePass(
  rawPoints: readonly [number, number][],
  tineCount: number,
  spacing: number,
  radius: number,
  speed = 1.0,
  mode?: CombMode,
): CombPass | null {
  if (rawPoints.length < 2) return null;

  const filtered: [number, number][] = [];
  let totalLen = 0;
  for (const pt of rawPoints) {
    if (!Number.isFinite(pt[0]) || !Number.isFinite(pt[1])) continue;
    if (filtered.length === 0) {
      filtered.push([pt[0], pt[1]]);
      continue;
    }
    const prev = filtered[filtered.length - 1];
    const d = Math.hypot(pt[0] - prev[0], pt[1] - prev[1]);
    if (d >= 1e-4) {
      filtered.push([pt[0], pt[1]]);
      totalLen += d;
    }
  }
  if (filtered.length < 2 || totalLen < 1e-4) return null;

  // Decimate uniformly if the drag accumulated more than MAX_INTERACTIVE_COMB_POINTS vertices
  let path = filtered;
  if (filtered.length > MAX_INTERACTIVE_COMB_POINTS) {
    path = [];
    const lastIdx = filtered.length - 1;
    for (let i = 0; i < MAX_INTERACTIVE_COMB_POINTS; i++) {
      const idx = Math.round((i / (MAX_INTERACTIVE_COMB_POINTS - 1)) * lastIdx);
      path.push(filtered[idx]);
    }
  }

  // Rigid comb bar orientation: perpendicular to overall chord (fallback to first segment if closed loop)
  const first = path[0];
  const last = path[path.length - 1];
  let dx = last[0] - first[0];
  let dy = last[1] - first[1];
  let chordLen = Math.hypot(dx, dy);
  if (chordLen <= 1e-4) {
    dx = path[1][0] - first[0];
    dy = path[1][1] - first[1];
    chordLen = Math.hypot(dx, dy);
  }
  const nx = chordLen > 1e-8 ? -dy / chordLen : 0;
  const ny = chordLen > 1e-8 ? dx / chordLen : 1;

  const offsets = getCombTineOffsets(tineCount, spacing);
  const clampedRadius = Math.max(radius, 1e-4);
  const strokes: CombStroke[] = offsets.map((off) => ({
    points: path.map(([px, py]): [number, number] => [px + nx * off, py + ny * off]),
    radius: clampedRadius,
    speed,
  }));

  const pass: CombPass = { strokes, speed };
  if (mode !== undefined) pass.mode = mode;
  return pass;
}

// ---------------------------------------------------------------------------
// Divergence-Free 2D Curl Noise (Bridson et al., SIGGRAPH 2007)
// ---------------------------------------------------------------------------

/** Deterministic 32-bit integer hash matching WGSL u32 arithmetic identically. */
function hash2u32(ix: number, iy: number, seed: number): number {
  let h = (Math.imul(ix | 0, 374761393) + Math.imul(iy | 0, 668265263) + Math.imul(seed | 0, 1442695041)) >>> 0;
  h = Math.imul(h ^ (h >>> 13), 1274126177) >>> 0;
  return (h ^ (h >>> 16)) >>> 0;
}

function grad2FromHash(ix: number, iy: number, seed: number): [number, number] {
  const h = hash2u32(ix, iy, seed);
  const angle = (h / 4294967296.0) * (2.0 * Math.PI);
  return [Math.cos(angle), Math.sin(angle)];
}

function fade(t: number): number {
  return t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
}

function fadeDeriv(t: number): number {
  const om = 1.0 - t;
  return 30.0 * t * t * om * om;
}

function modPos(a: number, m: number): number {
  const r = a % m;
  return r < 0 ? r + m : r;
}

function evalGradientNoise2D(
  x: number,
  y: number,
  periodX: number,
  periodY: number,
  seed: number,
): [number, number, number] {
  const ix0 = Math.floor(x);
  const iy0 = Math.floor(y);
  const fx = x - ix0;
  const fy = y - iy0;

  const gx0 = periodX > 0 ? modPos(ix0, periodX) : ix0;
  const gx1 = periodX > 0 ? modPos(ix0 + 1, periodX) : ix0 + 1;
  const gy0 = periodY > 0 ? modPos(iy0, periodY) : iy0;
  const gy1 = periodY > 0 ? modPos(iy0 + 1, periodY) : iy0 + 1;

  const [g00x, g00y] = grad2FromHash(gx0, gy0, seed);
  const [g10x, g10y] = grad2FromHash(gx1, gy0, seed);
  const [g01x, g01y] = grad2FromHash(gx0, gy1, seed);
  const [g11x, g11y] = grad2FromHash(gx1, gy1, seed);

  const n00 = g00x * fx + g00y * fy;
  const n10 = g10x * (fx - 1) + g10y * fy;
  const n01 = g01x * fx + g01y * (fy - 1);
  const n11 = g11x * (fx - 1) + g11y * (fy - 1);

  const u = fade(fx);
  const v = fade(fy);
  const du = fadeDeriv(fx);
  const dv = fadeDeriv(fy);

  const nx0 = n00 + u * (n10 - n00);
  const nx1 = n01 + u * (n11 - n01);
  const val = nx0 + v * (nx1 - nx0);

  const dnx0_dx = g00x + u * (g10x - g00x) + du * (n10 - n00);
  const dnx1_dx = g01x + u * (g11x - g01x) + du * (n11 - n01);
  const dval_dx = dnx0_dx + v * (dnx1_dx - dnx0_dx);

  const dnx0_dy = g00y + u * (g10y - g00y);
  const dnx1_dy = g01y + u * (g11y - g01y);
  const dval_dy = dnx0_dy + v * (dnx1_dy - dnx0_dy) + dv * (nx1 - nx0);

  return [val, dval_dx, dval_dy];
}

function wallRamp(coord: number, bc: BoundaryMode): [number, number] {
  if (bc === 'periodic') return [1.0, 0.0];
  const d = WALL_CURL_TAPER_WIDTH;
  if (bc === 'walled') {
    if (coord <= 0 || coord >= 1) return [0.0, 0.0];
    if (coord < d) {
      const t = coord / d;
      return [fade(t), fadeDeriv(t) / d];
    }
    if (coord > 1.0 - d) {
      const t = (1.0 - coord) / d;
      return [fade(t), -fadeDeriv(t) / d];
    }
    return [1.0, 0.0];
  }
  // Inflow axis: taper smoothly to 0 at Dirichlet inlet coord == 0; open at outflow coord == 1
  if (coord <= 0) return [0.0, 0.0];
  if (coord < d) {
    const t = coord / d;
    return [fade(t), fadeDeriv(t) / d];
  }
  return [1.0, 0.0];
}

function evalCurlNoisePotentialAndGrad(
  x: number,
  y: number,
  scale: number,
  seed: number,
  bcX: BoundaryMode,
  bcY: BoundaryMode,
): [number, number, number] {
  const freq = Math.max(1, Math.round(scale));
  const seedInt = Math.trunc(seed) | 0;
  const pX0 = bcX === 'periodic' ? freq : 0;
  const pY0 = bcY === 'periodic' ? freq : 0;

  const [n0, d0x, d0y] = evalGradientNoise2D(x * freq, y * freq, pX0, pY0, seedInt);
  const [n1, d1x, d1y] = evalGradientNoise2D(
    x * freq * 2,
    y * freq * 2,
    pX0 * 2,
    pY0 * 2,
    (seedInt + 1013904223) | 0,
  );

  // Normalize so velocity magnitude |curl(psi)| stays O(1) independent of scale
  const norm = 1.0 / (2.0 * Math.PI * freq);
  const rawPsi = (n0 + 0.45 * n1) * norm;
  const rawDx = (d0x * freq + 0.45 * d1x * freq * 2) * norm;
  const rawDy = (d0y * freq + 0.45 * d1y * freq * 2) * norm;

  const [wx, dwx] = wallRamp(x, bcX);
  const [wy, dwy] = wallRamp(y, bcY);
  const w = wx * wy;

  const psi = w * rawPsi;
  const dpsiDx = dwx * wy * rawPsi + w * rawDx;
  const dpsiDy = wx * dwy * rawPsi + w * rawDy;
  return [psi, dpsiDx, dpsiDy];
}

/**
 * Evaluates smooth 2D streamfunction potential psi(x, y) for divergence-free Curl Noise.
 * Periodically seamless on periodic axes and vanishes smoothly on walled boundaries.
 */
export function evalCurlNoisePotential(
  x: number,
  y: number,
  scale: number,
  seed: number,
  bcX: BoundaryMode = 'periodic',
  bcY: BoundaryMode = 'periodic',
): number {
  return evalCurlNoisePotentialAndGrad(x, y, scale, seed, bcX, bcY)[0];
}

/**
 * Evaluates analytical divergence-free 2D Curl Noise velocity u = strength * (dpsi/dy, -dpsi/dx).
 */
export function evalCurlNoiseVelocity(
  x: number,
  y: number,
  scale: number,
  strength: number,
  seed: number,
  bcX: BoundaryMode = 'periodic',
  bcY: BoundaryMode = 'periodic',
): [number, number] {
  const [, dpsiDx, dpsiDy] = evalCurlNoisePotentialAndGrad(x, y, scale, seed, bcX, bcY);
  return [strength * dpsiDy, -strength * dpsiDx];
}

export const MIN_PHYSICAL_SUBSTEPS = 4;
export const MAX_PHYSICAL_SUBSTEPS = 64;
export const PHYSICAL_TINE_CHAR_SPEED = 1.6;

/**
 * Computes radius- and grid-aware substep count and kinematic `subDt` for Physical combing mode
 * so moving tines sweep overlapping capsules (`stepDist <= ~1.8 * sigma`) without leaving gaps
 * or puff oscillations, even for narrow tines or strokes longer than one tray width.
 */
export function computePhysicalCombSubsteps(
  maxLen: number,
  minRadius: number,
  simRes: number,
  baseDt: number,
): { substeps: number; subDt: number } {
  const sigma = Math.max(1.4 * Math.max(minRadius, 1e-4), 1.2 / Math.max(simRes, 1));
  const stepDist = Math.max(1.8 * sigma, 0.015);
  const substeps = Math.max(
    MIN_PHYSICAL_SUBSTEPS,
    Math.min(MAX_PHYSICAL_SUBSTEPS, Math.ceil(Math.max(maxLen, 1e-6) / stepDist)),
  );
  const targetDuration = Math.max(maxLen, 0.05) / PHYSICAL_TINE_CHAR_SPEED;
  const subDt = Math.max(0.2 * baseDt, Math.min(baseDt, targetDuration / substeps));
  return { substeps, subDt };
}
