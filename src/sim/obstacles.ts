import type { BoundaryMode, ParametricObstacle, PresetName } from './types';

export const OBSTACLE_RADIUS_MIN = 0.02;
export const OBSTACLE_RADIUS_MAX = 0.25;
export const OBSTACLE_ASPECT_MIN = 0.1;
export const OBSTACLE_ASPECT_MAX = 1.0;
export const DEFAULT_ELLIPSE_ASPECT = 0.5;
export const DEFAULT_AIRFOIL_ASPECT = 0.24;

/**
 * Symmetric round-to-even so periodic shortestDelta breaks half-period ties identically
 * under mirror reflection (x -> 1 - x) and transpose (x <-> y).
 */
function roundEven(x: number): number {
  const f = Math.floor(x);
  const frac = x - f;
  if (frac < 0.5) return f;
  if (frac > 0.5) return f + 1;
  return (f & 1) === 0 ? f : f + 1;
}

function shortestDelta(d: number, periodic: boolean): number {
  return periodic ? d - roundEven(d) : d;
}

/**
 * Returns a normalized deep copy of a single parametric obstacle (stripping unused fields for circles).
 */
export function normalizeObstacle(obs: ParametricObstacle): ParametricObstacle {
  if (obs.shape === 'circle') {
    return {
      shape: 'circle',
      x: obs.x,
      y: obs.y,
      radius: obs.radius,
    };
  }
  const defaultAspect = obs.shape === 'airfoil' ? DEFAULT_AIRFOIL_ASPECT : DEFAULT_ELLIPSE_ASPECT;
  return {
    shape: obs.shape,
    x: obs.x,
    y: obs.y,
    radius: obs.radius,
    aspect: obs.aspect ?? defaultAspect,
    angle: obs.angle ?? 0,
  };
}

export function cloneObstacles(obstacles: readonly ParametricObstacle[]): ParametricObstacle[] {
  return obstacles.map(normalizeObstacle);
}

/**
 * Returns the default parametric analytical obstacles for each preset.
 */
export function getPresetObstacles(preset: PresetName): ParametricObstacle[] {
  if (preset === 'channel-obstacle') {
    return [{ shape: 'circle', x: 0.28, y: 0.5, radius: 0.075 }];
  }
  return [];
}

/**
 * Evaluates the closed-trailing-edge symmetric NACA 4-digit airfoil half-thickness at chord
 * coordinate `u in [0, 1]` for a given `chord` length and thickness-to-chord `aspect`.
 */
export function nacaHalfThickness(u: number, chord: number, aspect: number): number {
  if (u <= 0 || u >= 1) return 0;
  const t = Math.max(OBSTACLE_ASPECT_MIN, Math.min(OBSTACLE_ASPECT_MAX, aspect));
  const u2 = u * u;
  const u3 = u2 * u;
  const u4 = u2 * u2;
  const halfThick =
    5 * t * chord * (0.2969 * Math.sqrt(u) - 0.126 * u - 0.3516 * u2 + 0.2843 * u3 - 0.1036 * u4);
  return Math.max(0, halfThick);
}

/**
 * Builds an SVG `<path d="...">` outline for a symmetric NACA 4-digit airfoil in normalized
 * coordinates where chord spans `x in [-1, 1]` (leading edge at `-1`, trailing edge at `+1`).
 */
export function buildAirfoilSvgPath(aspect = DEFAULT_AIRFOIL_ASPECT, samples = 24): string {
  const n = Math.max(8, Math.floor(samples));
  const upper: Array<[number, number]> = [];
  for (let k = 0; k <= n; k++) {
    const u = 0.5 * (1 - Math.cos((Math.PI * k) / n));
    const x = -1 + 2 * u;
    const y = nacaHalfThickness(u, 2, aspect);
    upper.push([x, y]);
  }
  const fmt = (v: number) => Number(v.toFixed(4));
  const parts: string[] = [`M ${fmt(upper[0][0])} ${fmt(-upper[0][1])}`];
  for (let k = 1; k < upper.length; k++) {
    parts.push(`L ${fmt(upper[k][0])} ${fmt(-upper[k][1])}`);
  }
  for (let k = upper.length - 2; k >= 1; k--) {
    parts.push(`L ${fmt(upper[k][0])} ${fmt(upper[k][1])}`);
  }
  parts.push('Z');
  return parts.join(' ');
}

function toObstacleLocal(
  px: number,
  py: number,
  obs: ParametricObstacle,
  periodicX: boolean,
  periodicY: boolean,
): [number, number] {
  const dx = shortestDelta(px - obs.x, periodicX);
  const dy = shortestDelta(py - obs.y, periodicY);
  const angle = obs.angle ?? 0;
  if (angle === 0) return [dx, dy];
  const c = Math.cos(angle);
  const s = Math.sin(angle);
  return [c * dx + s * dy, -s * dx + c * dy];
}

/**
 * Exact analytical point-in-obstacle test for `circle`, rotated `ellipse`, and symmetric
 * closed-trailing-edge NACA 4-digit `airfoil` shapes, respecting per-axis periodicity.
 */
export function isPointInsideObstacle(
  px: number,
  py: number,
  obs: ParametricObstacle,
  periodicX: boolean,
  periodicY: boolean,
): boolean {
  const r = obs.radius;

  if (obs.shape === 'circle') {
    const dx = shortestDelta(px - obs.x, periodicX);
    const dy = shortestDelta(py - obs.y, periodicY);
    return dx * dx + dy * dy <= r * r;
  }

  const [lx, ly] = toObstacleLocal(px, py, obs, periodicX, periodicY);

  if (obs.shape === 'ellipse') {
    const aspect = Math.max(OBSTACLE_ASPECT_MIN, Math.min(OBSTACLE_ASPECT_MAX, obs.aspect ?? DEFAULT_ELLIPSE_ASPECT));
    const a = r;
    const b = r * aspect;
    const nx = lx / a;
    const ny = ly / b;
    return nx * nx + ny * ny <= 1.0;
  }

  // Symmetric closed-trailing-edge NACA 4-digit airfoil centered at (obs.x, obs.y) with chord = 2 * r
  const chord = 2 * r;
  const u = (lx + r) / chord;
  if (u < 0 || u > 1) return false;
  const aspect = obs.aspect ?? DEFAULT_AIRFOIL_ASPECT;
  return Math.abs(ly) <= nacaHalfThickness(u, chord, aspect);
}

/**
 * Computes the exterior Euclidean distance (in normalized `[0, 1]` tray units) from `(px, py)`
 * to the analytical outline of `obs`, returning `0` when the point lies inside or on the boundary.
 * Uses exact radial distance for circles, Eberly's convex exterior Newton projection for rotated
 * ellipses, and a 32-segment cosine-clustered upper-profile distance for rotated NACA airfoils.
 */
export function distanceToObstacle(
  px: number,
  py: number,
  obs: ParametricObstacle,
  periodicX: boolean,
  periodicY: boolean,
): number {
  const r = obs.radius;
  if (obs.shape === 'circle') {
    const dx = shortestDelta(px - obs.x, periodicX);
    const dy = shortestDelta(py - obs.y, periodicY);
    return Math.max(0, Math.hypot(dx, dy) - r);
  }

  const [lx, ly] = toObstacleLocal(px, py, obs, periodicX, periodicY);

  if (obs.shape === 'ellipse') {
    const e = Math.max(OBSTACLE_ASPECT_MIN, Math.min(OBSTACLE_ASPECT_MAX, obs.aspect ?? DEFAULT_ELLIPSE_ASPECT));
    const ux = Math.abs(lx) / r;
    const uy = Math.abs(ly) / r;
    if (ux * ux + (uy / e) * (uy / e) <= 1.0) return 0;

    const e2 = e * e;
    let s = Math.max(ux - 1, e * uy - e2, 0);
    for (let iter = 0; iter < 16; iter++) {
      const t1 = s + 1;
      const t2 = s + e2;
      const r1 = ux / t1;
      const r2 = (e * uy) / t2;
      const f = r1 * r1 + r2 * r2 - 1;
      if (Math.abs(f) < 1e-12) break;
      const df = -2 * ((r1 * r1) / t1 + (r2 * r2) / t2);
      if (df === 0) break;
      s -= f / df;
    }
    const qx = ux / (s + 1);
    const qy = (e2 * uy) / (s + e2);
    return r * Math.hypot(ux - qx, uy - qy);
  }

  // Symmetric NACA airfoil: fold to upper half (py >= 0) and measure distance to upper profile curve
  const chord = 2 * r;
  const aspect = Math.max(OBSTACLE_ASPECT_MIN, Math.min(OBSTACLE_ASPECT_MAX, obs.aspect ?? DEFAULT_AIRFOIL_ASPECT));
  const uIn = (lx + r) / chord;
  const ay = Math.abs(ly);
  if (uIn >= 0 && uIn <= 1 && ay <= nacaHalfThickness(uIn, chord, aspect)) {
    return 0;
  }

  const segs = 32;
  let bestD2 = Infinity;
  let x0 = -r;
  let y0 = 0;
  for (let k = 1; k <= segs; k++) {
    const u1 = 0.5 * (1 - Math.cos((Math.PI * k) / segs));
    const x1 = -r + chord * u1;
    const y1 = nacaHalfThickness(u1, chord, aspect);
    const sx = x1 - x0;
    const sy = y1 - y0;
    const len2 = sx * sx + sy * sy;
    const t = len2 > 0 ? Math.max(0, Math.min(1, ((lx - x0) * sx + (ay - y0) * sy) / len2)) : 0;
    const ex = lx - (x0 + t * sx);
    const ey = ay - (y0 + t * sy);
    const d2 = ex * ex + ey * ey;
    if (d2 < bestD2) bestD2 = d2;
    x0 = x1;
    y0 = y1;
  }
  return Math.sqrt(bestD2);
}

/**
 * Rasterizes parametric analytical obstacles into a CPU-authoritative `solid` mask (`N x N`,
 * values 0 = fluid, 1 = solid) and returns the number of solid cells.
 */
export function rasterizeObstacles(
  obstacles: readonly ParametricObstacle[],
  solid: Float32Array,
  n: number,
  bcX: BoundaryMode,
  bcY: BoundaryMode,
): number {
  solid.fill(0);
  if (obstacles.length === 0) return 0;

  const perX = bcX === 'periodic';
  const perY = bcY === 'periodic';
  const invN = 1 / n;
  let solidCount = 0;

  for (let j = 0; j < n; j++) {
    const py = (j + 0.5) * invN;
    const rowOff = j * n;
    for (let i = 0; i < n; i++) {
      const px = (i + 0.5) * invN;
      for (let k = 0; k < obstacles.length; k++) {
        if (isPointInsideObstacle(px, py, obstacles[k], perX, perY)) {
          solid[rowOff + i] = 1;
          solidCount++;
          break;
        }
      }
    }
  }
  return solidCount;
}

export type DomainTopologyStatus = 'ok' | 'empty' | 'sealed-edge' | 'split-outflow' | 'disconnected';

/**
 * Diagnoses the domain topology invariant for parametric obstacles:
 *  - `'empty'`: zero open fluid cells remain.
 *  - `'sealed-edge'`: an active inflow edge (`i = 0` / `j = 0`) or opposing outflow edge
 *    (`i = n - 1` / `j = n - 1`) has zero open fluid cells.
 *  - `'split-outflow'`: active open outflow cells break into two or more disconnected arcs
 *    (which would introduce a jump across solid cells during 1D Weber-gauge boundary integration).
 *  - `'disconnected'`: fluid cells split into two or more 4-connected components (trapped pocket).
 *  - `'ok'`: single 4-connected fluid component with open inflow/outflow edges and a single connected outflow arc.
 */
export function diagnoseDomainTopology(
  solid: Float32Array,
  n: number,
  bcX: BoundaryMode,
  bcY: BoundaryMode,
): DomainTopologyStatus {
  const cellCount = n * n;
  let fluidCount = 0;
  let firstFluid = -1;
  for (let idx = 0; idx < cellCount; idx++) {
    if (solid[idx] <= 0.5) {
      if (firstFluid < 0) firstFluid = idx;
      fluidCount++;
    }
  }
  if (fluidCount === 0) return 'empty';

  if (bcX === 'inflow') {
    let openIn = 0;
    let openOut = 0;
    for (let j = 0; j < n; j++) {
      if (solid[j * n] <= 0.5) openIn++;
      if (solid[j * n + (n - 1)] <= 0.5) openOut++;
    }
    if (openIn === 0 || openOut === 0) return 'sealed-edge';
  }

  if (bcY === 'inflow') {
    let openIn = 0;
    let openOut = 0;
    const topOff = (n - 1) * n;
    for (let i = 0; i < n; i++) {
      if (solid[i] <= 0.5) openIn++;
      if (solid[topOff + i] <= 0.5) openOut++;
    }
    if (openIn === 0 || openOut === 0) return 'sealed-edge';
  }

  // Verify open cells on active outflow edges form a single connected arc (exact 1D Weber gauge)
  if (bcX === 'inflow' && bcY === 'inflow') {
    const chainLen = 2 * n - 1;
    let arcCount = 0;
    let prevOpen = false;
    for (let k = 0; k < chainLen; k++) {
      const idx = k < n ? k * n + (n - 1) : (n - 1) * n + (2 * n - 2 - k);
      const open = solid[idx] <= 0.5;
      if (open && (k === 0 || !prevOpen)) {
        arcCount++;
        if (arcCount > 1) return 'split-outflow';
      }
      prevOpen = open;
    }
  } else if (bcX === 'inflow') {
    if (bcY === 'periodic') {
      let transitions = 0;
      for (let j = 0; j < n; j++) {
        const jm = (j + n - 1) % n;
        if (solid[j * n + (n - 1)] <= 0.5 && solid[jm * n + (n - 1)] > 0.5) {
          transitions++;
          if (transitions > 1) return 'split-outflow';
        }
      }
    } else {
      let arcCount = 0;
      let prevOpen = false;
      for (let j = 0; j < n; j++) {
        const open = solid[j * n + (n - 1)] <= 0.5;
        if (open && (j === 0 || !prevOpen)) {
          arcCount++;
          if (arcCount > 1) return 'split-outflow';
        }
        prevOpen = open;
      }
    }
  } else if (bcY === 'inflow') {
    const topOff = (n - 1) * n;
    if (bcX === 'periodic') {
      let transitions = 0;
      for (let i = 0; i < n; i++) {
        const im = (i + n - 1) % n;
        if (solid[topOff + i] <= 0.5 && solid[topOff + im] > 0.5) {
          transitions++;
          if (transitions > 1) return 'split-outflow';
        }
      }
    } else {
      let arcCount = 0;
      let prevOpen = false;
      for (let i = 0; i < n; i++) {
        const open = solid[topOff + i] <= 0.5;
        if (open && (i === 0 || !prevOpen)) {
          arcCount++;
          if (arcCount > 1) return 'split-outflow';
        }
        prevOpen = open;
      }
    }
  }

  // Fast path: empty tray is always 1-connected
  if (fluidCount === cellCount) return 'ok';

  const visited = new Uint8Array(cellCount);
  const queue = new Int32Array(cellCount);
  let head = 0;
  let tail = 0;
  visited[firstFluid] = 1;
  queue[tail++] = firstFluid;

  const perX = bcX === 'periodic';
  const perY = bcY === 'periodic';

  const tryVisit = (next: number) => {
    if (visited[next] === 0 && solid[next] <= 0.5) {
      visited[next] = 1;
      queue[tail++] = next;
    }
  };

  while (head < tail) {
    const idx = queue[head++];
    const i = idx % n;
    const j = (idx - i) / n;

    if (i > 0) tryVisit(idx - 1);
    else if (perX) tryVisit(j * n + (n - 1));

    if (i + 1 < n) tryVisit(idx + 1);
    else if (perX) tryVisit(j * n);

    if (j > 0) tryVisit(idx - n);
    else if (perY) tryVisit((n - 1) * n + i);

    if (j + 1 < n) tryVisit(idx + n);
    else if (perY) tryVisit(i);
  }

  return tail === fluidCount ? 'ok' : 'disconnected';
}

/**
 * Verifies the domain topology invariant for parametric obstacles:
 *  1. All fluid cells form a single 4-connected component (respecting periodic seams).
 *  2. Every active inflow edge and its opposing outflow edge remain open.
 *  3. Active open outflow cells form a single connected arc (ensuring exact 1D Weber-gauge integration).
 */
export function isDomainConnectedAndUnsealed(
  solid: Float32Array,
  n: number,
  bcX: BoundaryMode,
  bcY: BoundaryMode,
): boolean {
  return diagnoseDomainTopology(solid, n, bcX, bcY) === 'ok';
}

/**
 * Re-rasterizes `obstacles` under `(bcX, bcY)`, greedily dropping any obstacle that would
 * violate domain connectivity or seal an active inflow/outflow edge after a boundary-mode switch.
 */
export function pruneObstaclesForDomain(
  obstacles: readonly ParametricObstacle[],
  solidOut: Float32Array,
  n: number,
  bcX: BoundaryMode,
  bcY: BoundaryMode,
): { obstacles: ParametricObstacle[]; solidCount: number } {
  const fullCount = rasterizeObstacles(obstacles, solidOut, n, bcX, bcY);
  if (obstacles.length === 0 || isDomainConnectedAndUnsealed(solidOut, n, bcX, bcY)) {
    return { obstacles: cloneObstacles(obstacles), solidCount: fullCount };
  }

  const kept: ParametricObstacle[] = [];
  const scratch = new Float32Array(n * n);
  let keptCount = 0;
  for (const obs of obstacles) {
    const candidate = [...kept, normalizeObstacle(obs)];
    const cnt = rasterizeObstacles(candidate, scratch, n, bcX, bcY);
    if (isDomainConnectedAndUnsealed(scratch, n, bcX, bcY)) {
      kept.push(normalizeObstacle(obs));
      keptCount = cnt;
    }
  }
  rasterizeObstacles(kept, solidOut, n, bcX, bcY);
  return { obstacles: kept, solidCount: keptCount };
}

/**
 * Finds the topmost obstacle containing `(x, y)` (or the closest obstacle whose shape outline
 * lies within `margin` tray units of `(x, y)`), returning its index or `-1` if none matches.
 * Used by Alt/right-click removal in the UI.
 */
export function findObstacleAtPoint(
  obstacles: readonly ParametricObstacle[],
  x: number,
  y: number,
  bcX: BoundaryMode,
  bcY: BoundaryMode,
  margin = 0.03,
): number {
  const perX = bcX === 'periodic';
  const perY = bcY === 'periodic';
  for (let k = obstacles.length - 1; k >= 0; k--) {
    if (isPointInsideObstacle(x, y, obstacles[k], perX, perY)) {
      return k;
    }
  }
  let bestIdx = -1;
  let bestDist = Infinity;
  for (let k = obstacles.length - 1; k >= 0; k--) {
    const dist = distanceToObstacle(x, y, obstacles[k], perX, perY);
    if (dist <= margin && dist < bestDist) {
      bestDist = dist;
      bestIdx = k;
    }
  }
  return bestIdx;
}

/**
 * Checks whether a drop centered at `(cx, cy)` has fluid support within its pipette nozzle footprint
 * (`0.4 * radius`), allowing physics drops placed deep inside a solid obstacle to short-circuit cleanly.
 */
export function hasFluidNearPoint(
  solid: Float32Array,
  n: number,
  cx: number,
  cy: number,
  radius: number,
  bcX: BoundaryMode,
  bcY: BoundaryMode,
): boolean {
  const wrapX = bcX === 'periodic';
  const wrapY = bcY === 'periodic';
  const wrapIdx = (v: number) => {
    const m = v % n;
    return m < 0 ? m + n : m;
  };
  const normCoord = (c: number, wrap: boolean) => (wrap ? c - Math.floor(c) : Math.max(0, Math.min(1 - 1e-6, c)));

  const ci = Math.min(n - 1, Math.floor(normCoord(cx, wrapX) * n));
  const cj = Math.min(n - 1, Math.floor(normCoord(cy, wrapY) * n));
  if (solid[cj * n + ci] <= 0.5) return true;

  const maxSearch = Math.max(1, Math.ceil(Math.max(0.01, radius) * 0.4 * n));
  for (let dj = -maxSearch; dj <= maxSearch; dj++) {
    const jRaw = cj + dj;
    if (!wrapY && (jRaw < 0 || jRaw >= n)) continue;
    const j = wrapY ? wrapIdx(jRaw) : jRaw;
    for (let di = -maxSearch; di <= maxSearch; di++) {
      const iRaw = ci + di;
      if (!wrapX && (iRaw < 0 || iRaw >= n)) continue;
      const i = wrapX ? wrapIdx(iRaw) : iRaw;
      if (solid[j * n + i] <= 0.5) return true;
    }
  }
  return false;
}

/**
 * Resolves a dragged obstacle center `(originX + dx, originY + dy)` into `[0, 1]` tray coordinates,
 * wrapping seamlessly across periodic axes and clamping strictly to `[0, 1]` on walled/inflow axes.
 * Guards against non-finite inputs and floating-point overflow.
 */
export function computeDraggedObstaclePos(
  originX: number,
  originY: number,
  dx: number,
  dy: number,
  bcX: BoundaryMode,
  bcY: BoundaryMode,
): [number, number] {
  if (!Number.isFinite(originX) || !Number.isFinite(originY)) {
    return [0.5, 0.5];
  }
  const wrap = (v: number) => v - Math.floor(v);
  const clamp = (v: number) => Math.max(0, Math.min(1, v));
  const safeOx = bcX === 'periodic' ? wrap(originX) : clamp(originX);
  const safeOy = bcY === 'periodic' ? wrap(originY) : clamp(originY);
  if (!Number.isFinite(dx) || !Number.isFinite(dy)) {
    return [safeOx, safeOy];
  }
  const rawX = originX + dx;
  const rawY = originY + dy;
  if (!Number.isFinite(rawX) || !Number.isFinite(rawY)) {
    return [safeOx, safeOy];
  }
  const nx = bcX === 'periodic' ? wrap(rawX) : clamp(rawX);
  const ny = bcY === 'periodic' ? wrap(rawY) : clamp(rawY);
  return [Number.isFinite(nx) ? nx : safeOx, Number.isFinite(ny) ? ny : safeOy];
}
