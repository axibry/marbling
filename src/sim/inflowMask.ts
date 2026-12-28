import type { BoundaryMode } from './types';

export interface InflowMaskResult {
  /** Length 2 * n: [0..n-1] for X-inflow edge (i=0), [n..2n-1] for Y-inflow edge (j=0). */
  mask: Float32Array;
  hasObstacles: boolean;
  activeXInflow: number;
  activeYInflow: number;
}

export interface FluidRegionsResult extends InflowMaskResult {
  /** Length n * n: 0 for solid cells, 1..numRegions for 4-connected fluid components. */
  regionId: Uint32Array;
  /** 1-indexed (index 0 unused): true iff region r reaches an active Dirichlet outflow boundary. */
  regionHasOutflow: boolean[];
  /** 1-indexed (index 0 unused): fluid cell count in region r. */
  regionCellCounts: number[];
  numRegions: number;
}

/**
 * Labels all 4-connected fluid components on an N x N grid (respecting periodic wrapping),
 * tracks whether each component reaches an active Dirichlet outflow boundary, and derives
 * the blocked-inflow compatibility mask.
 *
 * Used for both:
 *   1. Masking inflow faces that belong to sealed pockets so incompressible projection is compatible.
 *   2. Balancing divergent-Poisson physics drops strictly within the drop's own connected fluid
 *      region so walls dividing a tray or forming closed boxes never produce incompatible Neumann solves.
 */
export function computeFluidRegions(
  solid: Float32Array,
  n: number,
  bcX: BoundaryMode,
  bcY: BoundaryMode,
): FluidRegionsResult {
  const cellCount = n * n;
  const regionId = new Uint32Array(cellCount);
  const mask = new Float32Array(2 * n);

  const xInflow = bcX === 'inflow';
  const yInflow = bcY === 'inflow';
  const wrapX = bcX === 'periodic';
  const wrapY = bcY === 'periodic';

  let hasObstacles = false;
  for (let idx = 0; idx < cellCount; idx++) {
    if (solid[idx] > 0.5) {
      hasObstacles = true;
      break;
    }
  }

  // Fast path: open tray with zero solid cells is a single connected fluid region (id = 1)
  if (!hasObstacles) {
    regionId.fill(1);
    mask.fill(1.0);
    const hasOutflow = xInflow || yInflow;
    return {
      mask,
      hasObstacles: false,
      activeXInflow: xInflow ? n : 0,
      activeYInflow: yInflow ? n : 0,
      regionId,
      regionHasOutflow: [false, hasOutflow],
      regionCellCounts: [0, cellCount],
      numRegions: 1,
    };
  }

  const queue = new Int32Array(cellCount);
  const regionHasOutflow: boolean[] = [false];
  const regionCellCounts: number[] = [0];
  let numRegions = 0;

  for (let start = 0; start < cellCount; start++) {
    if (solid[start] > 0.5 || regionId[start] !== 0) continue;

    numRegions++;
    const rid = numRegions;
    let head = 0;
    let tail = 0;
    let touchesOutflow = false;

    regionId[start] = rid;
    queue[tail++] = start;

    while (head < tail) {
      const idx = queue[head++];
      const i = idx % n;
      const j = (idx - i) / n;

      if ((xInflow && i === n - 1) || (yInflow && j === n - 1)) {
        touchesOutflow = true;
      }

      const tryVisit = (next: number) => {
        if (regionId[next] === 0 && solid[next] <= 0.5) {
          regionId[next] = rid;
          queue[tail++] = next;
        }
      };

      if (i > 0) {
        tryVisit(idx - 1);
      } else if (wrapX) {
        tryVisit(j * n + (n - 1));
      }

      if (i + 1 < n) {
        tryVisit(idx + 1);
      } else if (wrapX) {
        tryVisit(j * n);
      }

      if (j > 0) {
        tryVisit(idx - n);
      } else if (wrapY) {
        tryVisit((n - 1) * n + i);
      }

      if (j + 1 < n) {
        tryVisit(idx + n);
      } else if (wrapY) {
        tryVisit(i);
      }
    }

    regionHasOutflow.push(touchesOutflow);
    regionCellCounts.push(tail);
  }

  let activeXInflow = 0;
  for (let j = 0; j < n; j++) {
    if (!xInflow) {
      mask[j] = 1.0;
    } else {
      const rid = regionId[j * n];
      const open = rid !== 0 && regionHasOutflow[rid];
      mask[j] = open ? 1.0 : 0.0;
      if (open) activeXInflow++;
    }
  }

  let activeYInflow = 0;
  for (let i = 0; i < n; i++) {
    if (!yInflow) {
      mask[n + i] = 1.0;
    } else {
      const rid = regionId[i];
      const open = rid !== 0 && regionHasOutflow[rid];
      mask[n + i] = open ? 1.0 : 0.0;
      if (open) activeYInflow++;
    }
  }

  return {
    mask,
    hasObstacles,
    activeXInflow,
    activeYInflow,
    regionId,
    regionHasOutflow,
    regionCellCounts,
    numRegions,
  };
}

/**
 * Finds the connected fluid region containing a drop center `(cx, cy)`.
 * If the exact center cell is solid, falls back to the nearest fluid cell within `0.4 * radius`
 * (matching the pipette nozzle footprint), or returns `{ regionId: 0, isClosed: true }` if none.
 */
export function findDropFluidRegion(
  regions: FluidRegionsResult,
  n: number,
  cx: number,
  cy: number,
  radius: number,
  bcX: BoundaryMode,
  bcY: BoundaryMode,
): { regionId: number; isClosed: boolean } {
  const wrapX = bcX === 'periodic';
  const wrapY = bcY === 'periodic';

  const wrapIdx = (v: number) => {
    const m = v % n;
    return m < 0 ? m + n : m;
  };
  const normCoord = (c: number, wrap: boolean) => (wrap ? c - Math.floor(c) : Math.max(0, Math.min(1 - 1e-6, c)));

  const ux = normCoord(cx, wrapX);
  const uy = normCoord(cy, wrapY);
  const ci = Math.min(n - 1, Math.floor(ux * n));
  const cj = Math.min(n - 1, Math.floor(uy * n));

  const centerRid = regions.regionId[cj * n + ci];
  if (centerRid > 0) {
    return { regionId: centerRid, isClosed: !regions.regionHasOutflow[centerRid] };
  }

  const maxSearch = Math.max(1, Math.ceil(Math.max(0.01, radius) * 0.4 * n));
  let bestRid = 0;
  let bestD2 = Infinity;
  for (let dj = -maxSearch; dj <= maxSearch; dj++) {
    const jRaw = cj + dj;
    if (!wrapY && (jRaw < 0 || jRaw >= n)) continue;
    const j = wrapY ? wrapIdx(jRaw) : jRaw;
    for (let di = -maxSearch; di <= maxSearch; di++) {
      const iRaw = ci + di;
      if (!wrapX && (iRaw < 0 || iRaw >= n)) continue;
      const i = wrapX ? wrapIdx(iRaw) : iRaw;
      const rid = regions.regionId[j * n + i];
      if (rid === 0) continue;
      const d2 = di * di + dj * dj;
      if (d2 < bestD2) {
        bestD2 = d2;
        bestRid = rid;
      }
    }
  }

  if (bestRid === 0) {
    return { regionId: 0, isClosed: true };
  }
  return { regionId: bestRid, isClosed: !regions.regionHasOutflow[bestRid] };
}

/**
 * Computes which inflow edge cells have a fluid path to at least one active Dirichlet
 * outflow boundary (i = n-1 when bcX == 'inflow', or j = n-1 when bcY == 'inflow').
 */
export function computeInflowMask(
  solid: Float32Array,
  n: number,
  bcX: BoundaryMode,
  bcY: BoundaryMode,
): InflowMaskResult {
  const res = computeFluidRegions(solid, n, bcX, bcY);
  return {
    mask: res.mask,
    hasObstacles: res.hasObstacles,
    activeXInflow: res.activeXInflow,
    activeYInflow: res.activeYInflow,
  };
}
