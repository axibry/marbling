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
  const dx = shortestDelta(px - obs.x, periodicX);
  const dy = shortestDelta(py - obs.y, periodicY);
  const r = obs.radius;

  if (obs.shape === 'circle') {
    return dx * dx + dy * dy <= r * r;
  }

  const angle = obs.angle ?? 0;
  let lx = dx;
  let ly = dy;
  if (angle !== 0) {
    const c = Math.cos(angle);
    const s = Math.sin(angle);
    lx = c * dx + s * dy;
    ly = -s * dx + c * dy;
  }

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
  const t = Math.max(OBSTACLE_ASPECT_MIN, Math.min(OBSTACLE_ASPECT_MAX, obs.aspect ?? DEFAULT_AIRFOIL_ASPECT));
  const u2 = u * u;
  const u3 = u2 * u;
  const u4 = u2 * u2;
  const halfThick =
    5 * t * chord * (0.2969 * Math.sqrt(u) - 0.126 * u - 0.3516 * u2 + 0.2843 * u3 - 0.1036 * u4);
  return Math.abs(ly) <= Math.max(0, halfThick);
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

/**
 * Verifies the domain topology invariant for parametric obstacles:
 *  1. All fluid cells form a single 4-connected component (respecting periodic seams).
 *  2. Every active inflow edge (`i = 0` when `bcX === 'inflow'`, `j = 0` when `bcY === 'inflow'`)
 *     and its opposing outflow edge (`i = n - 1` / `j = n - 1`) remain open (at least one fluid cell).
 *
 * Together (1) and (2) guarantee every open inflow face has a valid fluid path to outflow and
 * every fluid cell belongs to one global component — eliminating per-face inflow masks and
 * multi-region drop masks across all GPU shaders.
 */
export function isDomainConnectedAndUnsealed(
  solid: Float32Array,
  n: number,
  bcX: BoundaryMode,
  bcY: BoundaryMode,
): boolean {
  const cellCount = n * n;
  let fluidCount = 0;
  let firstFluid = -1;
  for (let idx = 0; idx < cellCount; idx++) {
    if (solid[idx] <= 0.5) {
      if (firstFluid < 0) firstFluid = idx;
      fluidCount++;
    }
  }
  if (fluidCount === 0) return false;

  if (bcX === 'inflow') {
    let openIn = 0;
    let openOut = 0;
    for (let j = 0; j < n; j++) {
      if (solid[j * n] <= 0.5) openIn++;
      if (solid[j * n + (n - 1)] <= 0.5) openOut++;
    }
    if (openIn === 0 || openOut === 0) return false;
  }

  if (bcY === 'inflow') {
    let openIn = 0;
    let openOut = 0;
    const topOff = (n - 1) * n;
    for (let i = 0; i < n; i++) {
      if (solid[i] <= 0.5) openIn++;
      if (solid[topOff + i] <= 0.5) openOut++;
    }
    if (openIn === 0 || openOut === 0) return false;
  }

  // Fast path: empty tray is always 1-connected
  if (fluidCount === cellCount) return true;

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

  return tail === fluidCount;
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
 * Finds the topmost obstacle containing `(x, y)` (or the nearest center within `radius + margin`),
 * returning its index or `-1` if none matches. Used by Alt/right-click removal in the UI.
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
  let bestD2 = Infinity;
  for (let k = 0; k < obstacles.length; k++) {
    const obs = obstacles[k];
    const dx = shortestDelta(x - obs.x, perX);
    const dy = shortestDelta(y - obs.y, perY);
    const d2 = dx * dx + dy * dy;
    const hitR = obs.radius + margin;
    if (d2 <= hitR * hitR && d2 < bestD2) {
      bestD2 = d2;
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
