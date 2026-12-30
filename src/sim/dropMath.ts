import { SeededRng } from './prng';
import { MAX_PIGMENTS, type BoundaryMode, type PigmentSpec } from './types';

const TWO_PI = Math.PI * 2;
const C1 = Math.PI / 6;
const C3 = (Math.PI * Math.PI * Math.PI) / 90;
const C5 = (Math.PI * Math.PI * Math.PI * Math.PI * Math.PI) / 945;

export interface EffectiveDropParams {
  /** Effective drop radius after surface-pressure attenuation. */
  radius: number;
  /** Effective deposited thickness (thickens inversely with shrunk area to conserve pipette volume). */
  thickness: number;
  /** Effective drop area pi * radius^2. */
  area: number;
  /** Conserved drop ink volume pi * r0^2 * h0. */
  volume: number;
  /** Computed surface pressure Pi(H). */
  pressure: number;
}

export interface PlannedDrop {
  x: number;
  y: number;
  radius: number;
  thickness: number;
  /** Pigment channel in [0..7], or -1 for clear surfactant drop. */
  pigment: number;
  surfactant: number;
}

/**
 * Surface pressure Pi(H) resisting drop spreading as total tray thickness H = sum(h_k) rises.
 */
export function computeSurfacePressure(thicknessH: number, surfacePressureModulus: number): number {
  const h = Math.max(0, Number.isFinite(thicknessH) ? thicknessH : 0);
  const kPi = Math.max(0, Number.isFinite(surfacePressureModulus) ? surfacePressureModulus : 0);
  return kPi * h;
}

/**
 * Computes effective spreading radius and deposited thickness under surface-pressure resistance Pi(H),
 * counterbalanced by surfactant / ox-gall strength sigma, while strictly conserving pipette volume
 * V = pi * r_0^2 * h_0 = pi * r_eff^2 * h_eff.
 */
export function computeEffectiveDropParams(
  nominalRadius: number,
  nominalThickness: number,
  thicknessH: number,
  surfacePressureModulus: number,
  surfactant: number,
  maxArea = 0.42,
): EffectiveDropParams {
  const r0 = Math.max(1e-4, nominalRadius);
  const h0 = Math.max(0, nominalThickness);
  const pressure = computeSurfacePressure(thicknessH, surfacePressureModulus);
  const sigma = Math.max(0.15, Number.isFinite(surfactant) ? surfactant : 1.0);
  const resistFactor = 1.0 + pressure / sigma;

  const nominalArea = Math.PI * r0 * r0;
  const volume = nominalArea * h0;
  const rawArea = nominalArea / resistFactor;
  const area = Math.min(maxArea, Math.max(1e-7, rawArea));
  const radius = Math.sqrt(area / Math.PI);
  const thickness = h0 > 0 ? volume / area : 0;

  return { radius, thickness, area, volume, pressure };
}

/**
 * Aubrey Jaffer's classic unbounded area-preserving inverse radial drop transform:
 *   P'(x) = c + (x - c) * sqrt(1 - r^2 / ||x - c||^2)  for ||x - c|| > r.
 * Reference: Jaffer, A., "Dropping Paint"; Lu, Jaffer et al. (IEEE CG&A 2012), "Mathematical Marbling".
 */
export function jafferPullbackUnbounded(
  px: number,
  py: number,
  cx: number,
  cy: number,
  radius: number,
): { inside: boolean; x: number; y: number } {
  const dx = px - cx;
  const dy = py - cy;
  const d2 = dx * dx + dy * dy;
  const r2 = radius * radius;
  if (d2 <= r2) {
    return { inside: true, x: cx, y: cy };
  }
  const s = Math.sqrt(Math.max(0, 1 - r2 / d2));
  return { inside: false, x: cx + dx * s, y: cy + dy * s };
}

function shortestDelta(d: number, periodic: boolean): number {
  return periodic ? d - Math.round(d) : d;
}

function wrap01(v: number): number {
  return v - Math.floor(v);
}

/**
 * Exact velocity of an infinite 1D periodic row of unit point sources spaced by 1 along X
 * (90-degree rotation of the Weiss-McWilliams periodic vortex row), cancellation-free in f32.
 */
function periodicRowSourceVel(dx: number, dy: number): [number, number] {
  const t = TWO_PI * dy;
  const s = TWO_PI * dx;
  const at = Math.abs(t);
  const e1 = Math.exp(-at);
  const oneMinusE1 =
    at < 0.05
      ? at * (1 - at * (0.5 - at * (1 / 6 - at / 24)))
      : 1 - e1;
  const sh = Math.sin(0.5 * s);
  const denom = Math.max(oneMinusE1 * oneMinusE1 + 4 * e1 * sh * sh, 1e-12);
  const sgn = t < 0 ? -1 : 1;
  const ux = (e1 * Math.sin(s)) / denom;
  const uy = 0.5 * sgn * (oneMinusE1 * (1 + e1)) / denom;
  return [ux, uy];
}

/**
 * Regular k=0 remainder: periodicRowSourceVel(dx, dy) - (dx, dy) / (2*pi*r^2),
 * using the 3-term Laurent expansion of pi*cot(pi*z) - 1/z for r < 0.1 to avoid f32 cancellation.
 */
function periodicRowSourceRem(dx: number, dy: number): [number, number] {
  const r2 = dx * dx + dy * dy;
  if (r2 < 0.01) {
    const dx2 = dx * dx;
    const dy2 = dy * dy;
    const z2r = dx2 - dy2;
    const z2i = 2 * dx * dy;
    const z3r = dx * z2r - dy * z2i;
    const z3i = dx * z2i + dy * z2r;
    const z5r = z3r * z2r - z3i * z2i;
    const z5i = z3r * z2i + z3i * z2r;
    return [
      -(C1 * dx + C3 * z3r + C5 * z5r),
      C1 * dy + C3 * z3i + C5 * z5i,
    ];
  }
  const [rx, ry] = periodicRowSourceVel(dx, dy);
  const inv = 1 / (TWO_PI * r2);
  return [rx - dx * inv, ry - dy * inv];
}

/**
 * Exact velocity field of a unit point source + uniform compensating sink (-1) on the periodic
 * unit torus [0, 1)^2, vanishing identically at antipodal seams x = +-0.5 and y = +-0.5.
 */
export function periodicSourceVel(dxIn: number, dyIn: number): [number, number] {
  const dx = shortestDelta(dxIn, true);
  const dy = shortestDelta(dyIn, true);
  let [ux, uy] = periodicRowSourceVel(dx, dy);
  for (let k = -3; k <= 3; k++) {
    if (k === 0) continue;
    const [rx, ry] = periodicRowSourceVel(dx, dy - k);
    ux += rx;
    uy += ry;
  }
  return [ux, uy - dy];
}

/**
 * Smooth regular remainder of periodicSourceVel(dx, dy) minus the primary 1/(2*pi*r) point source.
 * Has constant divergence -1 everywhere on [-0.5, 0.5]^2 and is C-infinity at the origin.
 */
export function periodicSourceRem(dxIn: number, dyIn: number): [number, number] {
  const dx = shortestDelta(dxIn, true);
  const dy = shortestDelta(dyIn, true);
  let [ux, uy] = periodicRowSourceRem(dx, dy);
  for (let k = -3; k <= 3; k++) {
    if (k === 0) continue;
    const [rx, ry] = periodicRowSourceVel(dx, dy - k);
    ux += rx;
    uy += ry;
  }
  return [ux, uy - dy];
}

/**
 * Regular remainder of a unit point source + uniform compensating sink (-1) respecting per-axis
 * periodic vs walled boundary conditions (using 4-fold mirror images on [0, 2)^2 for walled axes
 * so normal velocity vanishes identically on all walls).
 */
export function finiteTraySourceRem(
  px: number,
  py: number,
  cx: number,
  cy: number,
  bcX: BoundaryMode,
  bcY: BoundaryMode,
): [number, number] {
  const perX = bcX === 'periodic';
  const perY = bcY === 'periodic';

  if (perX && perY) {
    return periodicSourceRem(px - cx, py - cy);
  }

  if (!perX && !perY) {
    // 4 mirror images on [0, 2)^2 -> zero normal velocity on x=0, x=1, y=0, y=1, divergence = -1
    const [r0x, r0y] = periodicSourceRem(0.5 * (px - cx), 0.5 * (py - cy));
    const [r1x, r1y] = periodicSourceVel(0.5 * (px + cx), 0.5 * (py - cy));
    const [r2x, r2y] = periodicSourceVel(0.5 * (px - cx), 0.5 * (py + cy));
    const [r3x, r3y] = periodicSourceVel(0.5 * (px + cx), 0.5 * (py + cy));
    return [
      0.5 * (r0x + r1x + r2x + r3x),
      0.5 * (r0y + r1y + r2y + r3y),
    ];
  }

  if (perX && !perY) {
    // Periodic X (period 1), walled Y (period 2 with mirror at y = -cy)
    const dx = shortestDelta(px - cx, true);
    const dy1 = shortestDelta(0.5 * (py - cy), true) * 2;
    const dy2 = shortestDelta(0.5 * (py + cy), true) * 2;
    let [ux, uy] = periodicRowSourceRem(dx, dy1);
    for (const k of [-2, -1, 1, 2]) {
      const [rx, ry] = periodicRowSourceVel(dx, dy1 - 2 * k);
      ux += rx;
      uy += ry;
    }
    for (const k of [-2, -1, 0, 1, 2]) {
      const [rx, ry] = periodicRowSourceVel(dx, dy2 - 2 * k);
      ux += rx;
      uy += ry;
    }
    return [ux, uy - 0.5 * (dy1 + dy2)];
  }

  // !perX && perY: exact 90-degree transpose of perX && !perY
  const [ry, rx] = finiteTraySourceRem(py, px, cy, cx, 'periodic', 'walled');
  return [rx, ry];
}

/**
 * Exact Strang-split finite-tray Jaffer backward pullback for a circular drop of radius `radius`
 * at `(cx, cy)` on a periodic or walled unit tray [0, 1]^2.
 *
 * Splits the point-source + uniform-sink ODE into:
 *   1. Half regular drift (exact divergence -1, smooth)
 *   2. Exact Jaffer radial singular pullback (det = 1, handles 1/r singularity analytically)
 *   3. Second half regular drift
 *
 * Guarantees exact area contraction (1 - A) and thickness Jacobian multiplier jacDet = 1 / (1 - A).
 */
export function jafferPullbackFiniteTray(
  px: number,
  py: number,
  cx: number,
  cy: number,
  radius: number,
  bcX: BoundaryMode,
  bcY: BoundaryMode,
  aaWidth = 0,
): { inside: boolean; x: number; y: number; jacDet: number; edgeAlpha: number } {
  const perX = bcX === 'periodic';
  const perY = bcY === 'periodic';
  const area = Math.min(0.45, Math.PI * radius * radius);
  if (area <= 1e-9) {
    return { inside: false, x: px, y: py, jacDet: 1, edgeAlpha: 0 };
  }

  const tau = -Math.log(1 - area);
  const halfTau = 0.5 * tau;
  const jacDet = 1 / (1 - area);
  // Step 1 expands pre-image area by exp(+tau/2) = 1/sqrt(1 - area)
  const rCore2 = area / (Math.PI * Math.sqrt(1 - area));

  // Step 1: midpoint RK2 half-step along -v_reg
  const [r1x, r1y] = finiteTraySourceRem(px, py, cx, cy, bcX, bcY);
  const mx1 = perX ? wrap01(px - 0.5 * halfTau * r1x) : Math.max(0, Math.min(1, px - 0.5 * halfTau * r1x));
  const my1 = perY ? wrap01(py - 0.5 * halfTau * r1y) : Math.max(0, Math.min(1, py - 0.5 * halfTau * r1y));
  const [rm1x, rm1y] = finiteTraySourceRem(mx1, my1, cx, cy, bcX, bcY);
  let x1 = px - halfTau * rm1x;
  let y1 = py - halfTau * rm1y;
  if (perX) x1 = wrap01(x1);
  else x1 = Math.max(0, Math.min(1, x1));
  if (perY) y1 = wrap01(y1);
  else y1 = Math.max(0, Math.min(1, y1));

  // Step 2: exact Jaffer radial pullback around c
  const dx = shortestDelta(x1 - cx, perX);
  const dy = shortestDelta(y1 - cy, perY);
  const d2 = dx * dx + dy * dy;
  const rCore = Math.sqrt(rCore2);

  if (d2 <= rCore2) {
    let edgeAlpha = 1;
    if (aaWidth > 0) {
      const d = Math.sqrt(d2);
      const t = Math.max(0, Math.min(1, (rCore - d) / aaWidth));
      edgeAlpha = t * t * (3 - 2 * t);
    }
    return { inside: true, x: cx, y: cy, jacDet, edgeAlpha };
  }

  const radScale = Math.sqrt(Math.max(0, 1 - rCore2 / d2));
  let x2 = cx + dx * radScale;
  let y2 = cy + dy * radScale;
  if (perX) x2 = wrap01(x2);
  else x2 = Math.max(0, Math.min(1, x2));
  if (perY) y2 = wrap01(y2);
  else y2 = Math.max(0, Math.min(1, y2));

  // Step 3: second midpoint RK2 half-step along -v_reg
  const [r2x, r2y] = finiteTraySourceRem(x2, y2, cx, cy, bcX, bcY);
  const mx2 = perX ? wrap01(x2 - 0.5 * halfTau * r2x) : Math.max(0, Math.min(1, x2 - 0.5 * halfTau * r2x));
  const my2 = perY ? wrap01(y2 - 0.5 * halfTau * r2y) : Math.max(0, Math.min(1, y2 - 0.5 * halfTau * r2y));
  const [rm2x, rm2y] = finiteTraySourceRem(mx2, my2, cx, cy, bcX, bcY);
  let xOut = x2 - halfTau * rm2x;
  let yOut = y2 - halfTau * rm2y;
  if (perX) xOut = wrap01(xOut);
  else xOut = Math.max(0, Math.min(1, xOut));
  if (perY) yOut = wrap01(yOut);
  else yOut = Math.max(0, Math.min(1, yOut));

  return { inside: false, x: xOut, y: yOut, jacDet, edgeAlpha: 0 };
}

/**
 * Generates a deterministic multi-drop "Stone" marbling base sequence with surface-pressure
 * radius attenuation tracking cumulative tray ink volume.
 */
export function generateStoneDrops(
  seed: number,
  numDrops: number,
  numColors: number,
  nominalRadius: number,
  nominalThickness: number,
  surfacePressure: number,
  pigments: readonly PigmentSpec[],
  dropSurfactant: number,
  bcX: BoundaryMode,
  bcY: BoundaryMode,
  initialMeanH = 0,
): PlannedDrop[] {
  const rng = new SeededRng(seed >>> 0);
  const count = Math.max(0, Math.min(512, Math.round(numDrops)));
  const colors = Math.max(1, Math.min(MAX_PIGMENTS, Math.round(numColors)));
  const marginX = bcX === 'periodic' ? 0 : Math.min(0.12, nominalRadius * 0.9);
  const marginY = bcY === 'periodic' ? 0 : Math.min(0.12, nominalRadius * 0.9);

  let runningH = Math.max(0, initialMeanH);
  const drops: PlannedDrop[] = [];
  for (let i = 0; i < count; i++) {
    const pigment = i % colors;
    const spec = pigments[pigment];
    const surf = Math.max(0.05, (spec?.surfactant ?? 1.0) * dropSurfactant);
    // Subtle natural radius jitter (+-18%) characteristic of hand-dropped stone marbling
    const jitter = 0.82 + rng.next() * 0.36;
    const rNom = Math.max(0.008, nominalRadius * jitter);
    const eff = computeEffectiveDropParams(rNom, nominalThickness, runningH, surfacePressure, surf);
    const x = marginX + rng.next() * (1 - 2 * marginX);
    const y = marginY + rng.next() * (1 - 2 * marginY);

    drops.push({
      x,
      y,
      radius: eff.radius,
      thickness: eff.thickness,
      pigment,
      surfactant: surf,
    });
    runningH += eff.volume;
  }
  return drops;
}

/**
 * Generates concentric alternating pigment + clear surfactant drops for Suminagashi rings.
 */
export function generateSuminagashiDrops(
  cx: number,
  cy: number,
  nominalRadius: number,
  rings: number,
  pigment: number,
  nominalThickness: number,
  pigmentSurfactant = 1.0,
  clearSurfactant = 1.25,
): PlannedDrop[] {
  const nRings = Math.max(1, Math.min(32, Math.round(rings)));
  const drops: PlannedDrop[] = [];
  // Scale per-ring drop radius so the outer ring of the concentric set matches ~nominalRadius * 2.2
  const ringDropRadius = Math.max(0.008, nominalRadius / Math.sqrt(Math.max(1, nRings * 0.65)));
  const clearRadius = ringDropRadius * 0.82;

  for (let k = 0; k < nRings; k++) {
    drops.push({
      x: cx,
      y: cy,
      radius: ringDropRadius,
      thickness: Math.max(1e-4, nominalThickness),
      pigment: Math.max(0, Math.min(MAX_PIGMENTS - 1, Math.round(pigment))),
      surfactant: pigmentSurfactant,
    });
    drops.push({
      x: cx,
      y: cy,
      radius: clearRadius,
      thickness: 0,
      pigment: -1,
      surfactant: clearSurfactant,
    });
  }
  return drops;
}

export const SUMI_HOLD_INTERVAL_MS = 85;
export const SUMI_HOLD_MAX_PULSES = 32;

export interface SumiHoldPulse {
  /** Radius of this incremental concentric drop pulse in tray units. */
  pulseRadius: number;
  /** Accumulated disk area pi * R^2 after applying this pulse. */
  nextArea: number;
  /** Equivalent cumulative outer radius sqrt(nextArea / pi) in tray units. */
  effectiveRadius: number;
}

/**
 * Computes the next incremental concentric drop pulse for press-and-hold Suminagashi brush contact.
 * Consecutive same-center drops conserve area (pi * R_new^2 = pi * R_old^2 + pi * r_pulse^2),
 * so constant per-pulse area gives smooth capillary growth while pushing surrounding rings outward.
 * Returns `null` once the maximum pulse count or capped contact radius is reached.
 */
export function computeSumiHoldPulse(
  dropRadius: number,
  pulseIndex: number,
  accumulatedArea: number,
): SumiHoldPulse | null {
  if (
    !Number.isFinite(dropRadius) ||
    dropRadius <= 0 ||
    !Number.isInteger(pulseIndex) ||
    pulseIndex < 0 ||
    pulseIndex >= SUMI_HOLD_MAX_PULSES
  ) {
    return null;
  }
  const prevArea = Math.max(0, Number.isFinite(accumulatedArea) ? accumulatedArea : 0);
  const maxRadius = Math.max(0.08, Math.min(0.24, dropRadius * 2.4));
  const maxArea = Math.PI * maxRadius * maxRadius;
  if (prevArea >= maxArea - 1e-6) return null;

  const nominalPulseR =
    pulseIndex === 0
      ? Math.max(0.015, Math.min(dropRadius * 0.45, 0.026))
      : Math.max(0.014, Math.min(dropRadius * 0.36, 0.022));
  const targetDeltaArea = Math.PI * nominalPulseR * nominalPulseR;
  const nextArea = Math.min(maxArea, prevArea + targetDeltaArea);
  const deltaArea = nextArea - prevArea;
  const pulseRadius = Math.sqrt(Math.max(0, deltaArea) / Math.PI);
  if (pulseRadius < 0.005) return null;

  return {
    pulseRadius,
    nextArea,
    effectiveRadius: Math.sqrt(nextArea / Math.PI),
  };
}

/**
 * CPU reference matching `drops.wgsl` discrete divergent-Poisson drop RHS construction:
 * builds a smooth unit-integral Gaussian source s_1(x, y) over fluid cells and exact
 * compensating contraction c_1 = 1 / fluidFraction on closed (walled/periodic) domains so
 * sum_{fluid} rhs == 0 to machine precision.
 */
export function buildDiscreteDropRhs(
  n: number,
  cx: number,
  cy: number,
  radius: number,
  solid: Float32Array,
  bcX: BoundaryMode,
  bcY: BoundaryMode,
): {
  source: Float32Array;
  rhs: Float32Array;
  cUniform: number;
  fluidCells: number;
  sigma: number;
} {
  const count = n * n;
  const source = new Float32Array(count);
  const rhs = new Float32Array(count);
  const perX = bcX === 'periodic';
  const perY = bcY === 'periodic';
  const isClosed = bcX !== 'inflow' && bcY !== 'inflow';

  const sigma = Math.max(0.75 / n, 0.20 * radius);
  const inv2Sig2 = 1 / (2 * sigma * sigma);

  let sumRaw = 0;
  let fluidCells = 0;

  for (let j = 0; j < n; j++) {
    const y = (j + 0.5) / n;
    const dy = shortestDelta(y - cy, perY);
    for (let i = 0; i < n; i++) {
      const cid = j * n + i;
      if (solid[cid] > 0.5) continue;
      fluidCells++;
      const x = (i + 0.5) / n;
      const dx = shortestDelta(x - cx, perX);
      const d2 = dx * dx + dy * dy;
      const w = Math.exp(-d2 * inv2Sig2);
      source[cid] = w;
      sumRaw += w;
    }
  }

  if (fluidCells === 0 || sumRaw <= 1e-12) {
    return { source, rhs, cUniform: 0, fluidCells, sigma };
  }

  // Normalize so discrete integral (1 / N^2) * sum(s_1) == 1.0
  const scale = count / sumRaw;
  const cUniform = isClosed ? count / fluidCells : 0;

  for (let cid = 0; cid < count; cid++) {
    if (solid[cid] > 0.5) continue;
    const s1 = source[cid] * scale;
    source[cid] = s1;
    // MAC Poisson RHS: A p = (s_1 - c_1) / N so div(u_drop) = (s_1 - c_1)
    rhs[cid] = (s1 - cUniform) / n;
  }

  return { source, rhs, cUniform, fluidCells, sigma };
}

/**
 * Chooses row-band height for `apply_analytic_drops` so every individual `vkQueueSubmit` stays
 * far below OS/driver GPU watchdog (TDR/hangcheck) timeouts across 1024²–2048² trays and weak
 * laptop iGPUs, while keeping small grids or few-drop batches in a single submit.
 */
export function computeAnalyticDropBandRows(
  inkRes: number,
  dropCount: number,
  hasWalledAxis: boolean,
): number {
  const m = Math.max(8, Math.floor(inkRes));
  const count = Math.max(0, Math.floor(dropCount));
  if (m <= 256 || count <= 2) return m;
  if (m <= 512) {
    return hasWalledAxis && count >= 16 ? 256 : m;
  }
  if (m <= 1024) {
    if (hasWalledAxis) {
      if (count >= 8) return 128;
      if (count >= 4) return 256;
      return m;
    }
    return count >= 16 ? 256 : m;
  }
  // 2048²+: keep every submission tight (64–256 rows)
  if (hasWalledAxis) {
    return count >= 4 ? 64 : 128;
  }
  return count >= 8 ? 128 : 256;
}
