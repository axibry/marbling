import type { BoundaryMode } from './types';

export interface InflowMaskResult {
  /** Length 2 * n: [0..n-1] for X-inflow edge (i=0), [n..2n-1] for Y-inflow edge (j=0). */
  mask: Float32Array;
  hasObstacles: boolean;
  activeXInflow: number;
  activeYInflow: number;
}

/**
 * Computes which inflow edge cells have a fluid path to at least one active Dirichlet
 * outflow boundary (i = n-1 when bcX == 'inflow', or j = n-1 when bcY == 'inflow').
 *
 * Any inflow cell disconnected from all open outlets belongs to an all-Neumann pocket:
 * prescribing nonzero inflow into a sealed pocket makes the discrete Poisson system
 * A*p = b incompatible and causes pressure blowup. Masking disconnected inflow faces
 * to 0 enforces compatibility cleanly.
 */
export function computeInflowMask(
  solid: Float32Array,
  n: number,
  bcX: BoundaryMode,
  bcY: BoundaryMode,
): InflowMaskResult {
  const cellCount = n * n;
  const mask = new Float32Array(2 * n);

  let hasObstacles = false;
  for (let idx = 0; idx < cellCount; idx++) {
    if (solid[idx] > 0.5) {
      hasObstacles = true;
      break;
    }
  }

  const xInflow = bcX === 'inflow';
  const yInflow = bcY === 'inflow';

  if (!xInflow && !yInflow) {
    mask.fill(1.0);
    return { mask, hasObstacles, activeXInflow: 0, activeYInflow: 0 };
  }

  const visited = new Uint8Array(cellCount);
  const queue = new Int32Array(cellCount);
  let head = 0;
  let tail = 0;

  const enqueue = (idx: number) => {
    if (visited[idx] === 0 && solid[idx] < 0.5) {
      visited[idx] = 1;
      queue[tail++] = idx;
    }
  };

  // Seed BFS from every fluid cell touching an active Dirichlet outflow boundary
  if (xInflow) {
    for (let j = 0; j < n; j++) {
      enqueue(j * n + (n - 1));
    }
  }
  if (yInflow) {
    const topRow = (n - 1) * n;
    for (let i = 0; i < n; i++) {
      enqueue(topRow + i);
    }
  }

  const wrapX = bcX === 'periodic';
  const wrapY = bcY === 'periodic';

  while (head < tail) {
    const idx = queue[head++];
    const i = idx % n;
    const j = (idx - i) / n;

    if (i > 0) {
      enqueue(idx - 1);
    } else if (wrapX) {
      enqueue(j * n + (n - 1));
    }

    if (i + 1 < n) {
      enqueue(idx + 1);
    } else if (wrapX) {
      enqueue(j * n);
    }

    if (j > 0) {
      enqueue(idx - n);
    } else if (wrapY) {
      enqueue((n - 1) * n + i);
    }

    if (j + 1 < n) {
      enqueue(idx + n);
    } else if (wrapY) {
      enqueue(i);
    }
  }

  let activeXInflow = 0;
  for (let j = 0; j < n; j++) {
    if (!xInflow) {
      mask[j] = 1.0;
    } else {
      const open = visited[j * n] === 1;
      mask[j] = open ? 1.0 : 0.0;
      if (open) activeXInflow++;
    }
  }

  let activeYInflow = 0;
  for (let i = 0; i < n; i++) {
    if (!yInflow) {
      mask[n + i] = 1.0;
    } else {
      const open = visited[i] === 1;
      mask[n + i] = open ? 1.0 : 0.0;
      if (open) activeYInflow++;
    }
  }

  return { mask, hasObstacles, activeXInflow, activeYInflow };
}
