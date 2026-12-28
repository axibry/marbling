import { describe, expect, it } from 'vitest';
import { SeededRng } from '../sim/prng';
import { boundaryModeToInt, type BoundaryMode } from '../sim/types';

/**
 * Pure-CPU mirror of our WGSL MAC Poisson operator A, Galerkin restriction/prolongation,
 * symmetric RBGS V-cycle, and MGPCG solver to mathematically verify symmetry, adjointness,
 * and convergence rates across all boundary modes and obstacle configurations.
 */

function idx(i: number, j: number, n: number): number {
  return j * n + i;
}

function stencilSumDiag(
  x: Float64Array,
  solid: Uint8Array,
  i: number,
  j: number,
  n: number,
  bcX: number,
  bcY: number,
): [number, number] {
  let sum = 0;
  let diag = 0;

  // Left
  if (i > 0) {
    const nid = idx(i - 1, j, n);
    if (!solid[nid]) {
      diag += 1;
      sum += x[nid];
    }
  } else if (bcX === 0) {
    const nid = idx(n - 1, j, n);
    if (!solid[nid]) {
      diag += 1;
      sum += x[nid];
    }
  }

  // Right
  if (i + 1 < n) {
    const nid = idx(i + 1, j, n);
    if (!solid[nid]) {
      diag += 1;
      sum += x[nid];
    }
  } else if (bcX === 0) {
    const nid = idx(0, j, n);
    if (!solid[nid]) {
      diag += 1;
      sum += x[nid];
    }
  } else if (bcX === 2) {
    diag += 1;
  }

  // Down
  if (j > 0) {
    const nid = idx(i, j - 1, n);
    if (!solid[nid]) {
      diag += 1;
      sum += x[nid];
    }
  } else if (bcY === 0) {
    const nid = idx(i, n - 1, n);
    if (!solid[nid]) {
      diag += 1;
      sum += x[nid];
    }
  }

  // Up
  if (j + 1 < n) {
    const nid = idx(i, j + 1, n);
    if (!solid[nid]) {
      diag += 1;
      sum += x[nid];
    }
  } else if (bcY === 0) {
    const nid = idx(i, 0, n);
    if (!solid[nid]) {
      diag += 1;
      sum += x[nid];
    }
  } else if (bcY === 2) {
    diag += 1;
  }

  return [sum, diag];
}

function applyA(
  x: Float64Array,
  solid: Uint8Array,
  n: number,
  bcX: number,
  bcY: number,
): Float64Array {
  const out = new Float64Array(n * n);
  for (let j = 0; j < n; j++) {
    for (let i = 0; i < n; i++) {
      const cid = idx(i, j, n);
      if (solid[cid]) continue;
      const [sum, diag] = stencilSumDiag(x, solid, i, j, n, bcX, bcY);
      out[cid] = diag * x[cid] - sum;
    }
  }
  return out;
}

function rbgsPass(
  x: Float64Array,
  b: Float64Array,
  solid: Uint8Array,
  n: number,
  bcX: number,
  bcY: number,
  parity: number,
): void {
  for (let j = 0; j < n; j++) {
    for (let i = 0; i < n; i++) {
      if (((i + j) & 1) !== parity) continue;
      const cid = idx(i, j, n);
      if (solid[cid]) {
        x[cid] = 0;
        continue;
      }
      const [sum, diag] = stencilSumDiag(x, solid, i, j, n, bcX, bcY);
      x[cid] = diag > 0 ? (b[cid] + sum) / diag : 0;
    }
  }
}

function restrictSolid(solidFine: Uint8Array, n: number): Uint8Array {
  const cn = n >> 1;
  const out = new Uint8Array(cn * cn);
  for (let cj = 0; cj < cn; cj++) {
    for (let ci = 0; ci < cn; ci++) {
      const fi = ci * 2;
      const fj = cj * 2;
      out[idx(ci, cj, cn)] =
        solidFine[idx(fi, fj, n)] &&
        solidFine[idx(fi + 1, fj, n)] &&
        solidFine[idx(fi, fj + 1, n)] &&
        solidFine[idx(fi + 1, fj + 1, n)]
          ? 1
          : 0;
    }
  }
  return out;
}

/**
 * Cell-centered 1D bilinear interpolation partner & weight for fine index `fi` (0..n-1)
 * on a coarse grid of size `cn = n/2`:
 *   - Primary coarse cell: `c0 = fi >> 1`, weight = 3/4
 *   - Partner coarse cell: `c1 = c0 + ((fi & 1) ? +1 : -1)`, weight = 1/4
 * Boundary rule for out-of-bounds `c1` (matches exact PDE boundary type):
 *   - bc === 0 (periodic): wraps modulo cn
 *   - bc === 1 (walled) or (bc === 2 && c1 < 0, inflow Neumann): clamps to c0 (dP/dn = 0 => weight 1.0 on c0)
 *   - bc === 2 && c1 >= cn (outflow Dirichlet p=0): drops partner contribution (e_out = 0)
 */
function fineToCoarse1D(fi: number, cn: number, bc: number): [number, number, number, number] {
  const c0 = fi >> 1;
  const s = (fi & 1) === 0 ? -1 : 1;
  const raw1 = c0 + s;
  if (raw1 >= 0 && raw1 < cn) {
    return [c0, 0.75, raw1, 0.25];
  }
  if (bc === 0) {
    return [c0, 0.75, (raw1 + cn) % cn, 0.25];
  }
  if (bc === 2 && raw1 >= cn) {
    // Outflow Dirichlet p = 0 outside domain
    return [c0, 0.75, -1, 0.0];
  }
  // Neumann wall / inflow: clamp to c0 so weight becomes 0.75 + 0.25 = 1.0
  return [c0, 1.0, -1, 0.0];
}

function prolongAdd(
  xFine: Float64Array,
  xCoarse: Float64Array,
  solidFine: Uint8Array,
  n: number,
  bcX: number,
  bcY: number,
): void {
  const cn = n >> 1;
  for (let fj = 0; fj < n; fj++) {
    const [cy0, wy0, cy1, wy1] = fineToCoarse1D(fj, cn, bcY);
    for (let fi = 0; fi < n; fi++) {
      const cid = idx(fi, fj, n);
      if (solidFine[cid]) {
        xFine[cid] = 0;
        continue;
      }
      const [cx0, wx0, cx1, wx1] = fineToCoarse1D(fi, cn, bcX);
      let val = wx0 * wy0 * xCoarse[idx(cx0, cy0, cn)];
      if (cx1 >= 0) val += wx1 * wy0 * xCoarse[idx(cx1, cy0, cn)];
      if (cy1 >= 0) val += wx0 * wy1 * xCoarse[idx(cx0, cy1, cn)];
      if (cx1 >= 0 && cy1 >= 0) val += wx1 * wy1 * xCoarse[idx(cx1, cy1, cn)];
      xFine[cid] += val;
    }
  }
}

// Exact algebraic transpose R = P^T (sums weights over fine cells contributing to coarse cell (ci, cj); total weight = 4.0)
function restrictResidual(
  rFine: Float64Array,
  solidFine: Uint8Array,
  n: number,
  bcX: number,
  bcY: number,
): Float64Array {
  const cn = n >> 1;
  const out = new Float64Array(cn * cn);

  const fineWeight1D = (fi: number, ci: number, bc: number): number => {
    const [c0, w0, c1, w1] = fineToCoarse1D(fi, cn, bc);
    let w = 0;
    if (c0 === ci) w += w0;
    if (c1 === ci) w += w1;
    return w;
  };

  for (let cj = 0; cj < cn; cj++) {
    for (let ci = 0; ci < cn; ci++) {
      let sum = 0;
      for (let dj = -1; dj <= 2; dj++) {
        let fj = cj * 2 + dj;
        if (fj < 0 || fj >= n) {
          if (bcY === 0) fj = (fj + n) % n;
          else continue;
        }
        const wy = fineWeight1D(fj, cj, bcY);
        if (wy === 0) continue;

        for (let di = -1; di <= 2; di++) {
          let fi = ci * 2 + di;
          if (fi < 0 || fi >= n) {
            if (bcX === 0) fi = (fi + n) % n;
            else continue;
          }
          const wx = fineWeight1D(fi, ci, bcX);
          if (wx === 0) continue;
          const cid = idx(fi, fj, n);
          if (!solidFine[cid]) {
            sum += wx * wy * rFine[cid];
          }
        }
      }
      out[idx(ci, cj, cn)] = sum;
    }
  }
  return out;
}

function dot(a: Float64Array, b: Float64Array): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

function zeroMeanCoarse(vec: Float64Array, solid: Uint8Array): void {
  let sum = 0;
  let count = 0;
  for (let i = 0; i < vec.length; i++) {
    if (!solid[i]) {
      sum += vec[i];
      count += 1;
    }
  }
  if (count === 0) return;
  const mean = sum / count;
  for (let i = 0; i < vec.length; i++) {
    vec[i] = solid[i] ? 0 : vec[i] - mean;
  }
}

function vCycle(
  b: Float64Array,
  solids: Uint8Array[],
  level: number,
  n: number,
  bcX: number,
  bcY: number,
): Float64Array {
  const x = new Float64Array(n * n);
  const solid = solids[level];
  if (level === solids.length - 1) {
    const hasNullspace = bcX !== 2 && bcY !== 2;
    const rhs = new Float64Array(b);
    if (hasNullspace) zeroMeanCoarse(rhs, solid);
    for (let k = 0; k < 10; k++) {
      rbgsPass(x, rhs, solid, n, bcX, bcY, 0);
      rbgsPass(x, rhs, solid, n, bcX, bcY, 1);
    }
    for (let k = 0; k < 10; k++) {
      rbgsPass(x, rhs, solid, n, bcX, bcY, 1);
      rbgsPass(x, rhs, solid, n, bcX, bcY, 0);
    }
    if (hasNullspace) zeroMeanCoarse(x, solid);
    return x;
  }

  for (let s = 0; s < 2; s++) {
    rbgsPass(x, b, solid, n, bcX, bcY, 0);
    rbgsPass(x, b, solid, n, bcX, bcY, 1);
  }
  const ax = applyA(x, solid, n, bcX, bcY);
  const r = new Float64Array(n * n);
  for (let i = 0; i < r.length; i++) r[i] = solid[i] ? 0 : b[i] - ax[i];

  const bCoarse = restrictResidual(r, solid, n, bcX, bcY);
  const eCoarse = vCycle(bCoarse, solids, level + 1, n >> 1, bcX, bcY);
  prolongAdd(x, eCoarse, solid, n, bcX, bcY);

  for (let s = 0; s < 2; s++) {
    rbgsPass(x, b, solid, n, bcX, bcY, 1);
    rbgsPass(x, b, solid, n, bcX, bcY, 0);
  }
  return x;
}

function solveMgpcg(
  b: Float64Array,
  solid: Uint8Array,
  n: number,
  bcX: number,
  bcY: number,
  iters: number,
): Float64Array {
  const solids: Uint8Array[] = [solid];
  let curN = n;
  while (curN > 4) {
    solids.push(restrictSolid(solids[solids.length - 1], curN));
    curN >>= 1;
  }

  const x = new Float64Array(n * n);
  const r = new Float64Array(b);
  let z = vCycle(r, solids, 0, n, bcX, bcY);
  const p = new Float64Array(z);
  let rho = dot(r, z);

  for (let k = 0; k < iters; k++) {
    const Ap = applyA(p, solid, n, bcX, bcY);
    const sigma = dot(p, Ap);
    if (Math.abs(sigma) < 1e-30) break;
    const alpha = rho / sigma;
    for (let i = 0; i < x.length; i++) {
      x[i] += alpha * p[i];
      r[i] -= alpha * Ap[i];
    }
    if (k + 1 < iters) {
      z = vCycle(r, solids, 0, n, bcX, bcY);
      const rhoNew = dot(r, z);
      const beta = Math.abs(rho) > 1e-30 ? rhoNew / rho : 0;
      rho = rhoNew;
      for (let i = 0; i < p.length; i++) {
        p[i] = z[i] + beta * p[i];
      }
    }
  }
  return x;
}

function makeObstacleSolid(n: number): Uint8Array {
  const solid = new Uint8Array(n * n);
  for (let j = 0; j < n; j++) {
    for (let i = 0; i < n; i++) {
      const dx = (i + 0.5) / n - 0.35;
      const dy = (j + 0.5) / n - 0.52;
      if (dx * dx + dy * dy <= 0.1 * 0.1) {
        solid[idx(i, j, n)] = 1;
      }
    }
  }
  return solid;
}

describe('MAC Multigrid & MGPCG mathematical invariants', () => {
  const cases: Array<[BoundaryMode, BoundaryMode, boolean]> = [
    ['periodic', 'periodic', false],
    ['walled', 'walled', false],
    ['walled', 'walled', true],
    ['inflow', 'walled', true],
    ['periodic', 'walled', false],
  ];

  for (const [bcXMode, bcYMode, withObstacle] of cases) {
    const label = `${bcXMode}/${bcYMode}${withObstacle ? '+obstacle' : ''}`;

    it(`discrete Laplacian A is symmetric positive semi-definite (${label})`, () => {
      const n = 32;
      const bcX = boundaryModeToInt(bcXMode);
      const bcY = boundaryModeToInt(bcYMode);
      const solid = withObstacle ? makeObstacleSolid(n) : new Uint8Array(n * n);
      const rng = new SeededRng(7);
      const x = Float64Array.from({ length: n * n }, (_, k) => (solid[k] ? 0 : rng.range(-1, 1)));
      const y = Float64Array.from({ length: n * n }, (_, k) => (solid[k] ? 0 : rng.range(-1, 1)));

      const Ax = applyA(x, solid, n, bcX, bcY);
      const Ay = applyA(y, solid, n, bcX, bcY);

      expect(dot(Ax, y)).toBeCloseTo(dot(x, Ay), 10);
      expect(dot(Ax, x)).toBeGreaterThanOrEqual(-1e-12);
    });

    it(`restriction R and prolongation P are exact adjoints and V-cycle M^-1 is symmetric (${label})`, () => {
      const n = 32;
      const bcX = boundaryModeToInt(bcXMode);
      const bcY = boundaryModeToInt(bcYMode);
      const solid = withObstacle ? makeObstacleSolid(n) : new Uint8Array(n * n);
      const rng = new SeededRng(11);

      // Verify exact adjointness <P xc, yf> == <xc, R yf>
      const cn = n >> 1;
      const xc = Float64Array.from({ length: cn * cn }, () => rng.range(-1, 1));
      const yf = Float64Array.from({ length: n * n }, (_, k) => (solid[k] ? 0 : rng.range(-1, 1)));
      const Pxc = new Float64Array(n * n);
      prolongAdd(Pxc, xc, solid, n, bcX, bcY);
      const Ryf = restrictResidual(yf, solid, n, bcX, bcY);
      expect(dot(Pxc, yf)).toBeCloseTo(dot(xc, Ryf), 10);

      // Verify symmetric V-cycle preconditioner <M^-1 x, y> == <x, M^-1 y>
      const solids: Uint8Array[] = [solid];
      let curN = n;
      while (curN > 4) {
        solids.push(restrictSolid(solids[solids.length - 1], curN));
        curN >>= 1;
      }
      const x = Float64Array.from({ length: n * n }, (_, k) => (solid[k] ? 0 : rng.range(-1, 1)));
      const y = Float64Array.from({ length: n * n }, (_, k) => (solid[k] ? 0 : rng.range(-1, 1)));
      const Mx = vCycle(x, solids, 0, n, bcX, bcY);
      const My = vCycle(y, solids, 0, n, bcX, bcY);
      expect(dot(Mx, y)).toBeCloseTo(dot(x, My), 8);
    });

    it(`MGPCG converges rapidly on MAC velocity divergence (${label})`, () => {
      const n = 64;
      const bcX = boundaryModeToInt(bcXMode);
      const bcY = boundaryModeToInt(bcYMode);
      const solid = withObstacle ? makeObstacleSolid(n) : new Uint8Array(n * n);
      const rng = new SeededRng(42);

      // Build random MAC velocity field respecting boundary walls/obstacles
      const u = new Float64Array((n + 1) * n);
      const v = new Float64Array(n * (n + 1));
      for (let j = 0; j < n; j++) {
        for (let i = 0; i <= n; i++) {
          let val = rng.range(-0.5, 0.5);
          if (i === 0) {
            if (bcX === 1) val = 0;
            else if (bcX === 2) val = solid[idx(0, j, n)] ? 0 : 0.4;
            else if (solid[idx(n - 1, j, n)] || solid[idx(0, j, n)]) val = 0;
          } else if (i === n) {
            if (bcX === 0) val = u[j * (n + 1)];
            else if (bcX === 1) val = 0;
            else if (solid[idx(n - 1, j, n)]) val = 0;
          } else if (solid[idx(i - 1, j, n)] || solid[idx(i, j, n)]) {
            val = 0;
          }
          u[j * (n + 1) + i] = val;
        }
      }
      for (let j = 0; j <= n; j++) {
        for (let i = 0; i < n; i++) {
          let val = rng.range(-0.5, 0.5);
          if (j === 0) {
            if (bcY === 1) val = 0;
            else if (bcY === 2) val = solid[idx(i, 0, n)] ? 0 : 0.4;
            else if (solid[idx(i, n - 1, n)] || solid[idx(i, 0, n)]) val = 0;
          } else if (j === n) {
            if (bcY === 0) val = v[i];
            else if (bcY === 1) val = 0;
            else if (solid[idx(i, n - 1, n)]) val = 0;
          } else if (solid[idx(i, j - 1, n)] || solid[idx(i, j, n)]) {
            val = 0;
          }
          v[j * n + i] = val;
        }
      }

      // Compute RHS = -div_cell and track initial white-noise divergence (~100+)
      const rhs = new Float64Array(n * n);
      let initMaxPhysDiv = 0;
      for (let j = 0; j < n; j++) {
        for (let i = 0; i < n; i++) {
          const cid = idx(i, j, n);
          if (solid[cid]) continue;
          const d =
            u[j * (n + 1) + i + 1] - u[j * (n + 1) + i] + (v[(j + 1) * n + i] - v[j * n + i]);
          rhs[cid] = -d;
          initMaxPhysDiv = Math.max(initMaxPhysDiv, Math.abs(d) * n);
        }
      }

      const p = solveMgpcg(rhs, solid, n, bcX, bcY, 10);

      // Project velocities and measure physical max divergence
      for (let j = 0; j < n; j++) {
        for (let i = 0; i <= n; i++) {
          const uid = j * (n + 1) + i;
          if (i === 0) {
            if (bcX === 0 && !solid[idx(n - 1, j, n)] && !solid[idx(0, j, n)]) {
              u[uid] -= p[idx(0, j, n)] - p[idx(n - 1, j, n)];
            }
          } else if (i === n) {
            if (bcX === 0 && !solid[idx(n - 1, j, n)] && !solid[idx(0, j, n)]) {
              u[uid] -= p[idx(0, j, n)] - p[idx(n - 1, j, n)];
            } else if (bcX === 2 && !solid[idx(n - 1, j, n)]) {
              u[uid] -= 0 - p[idx(n - 1, j, n)];
            }
          } else if (!solid[idx(i - 1, j, n)] && !solid[idx(i, j, n)]) {
            u[uid] -= p[idx(i, j, n)] - p[idx(i - 1, j, n)];
          }
        }
      }
      for (let j = 0; j <= n; j++) {
        for (let i = 0; i < n; i++) {
          const vid = j * n + i;
          if (j === 0) {
            if (bcY === 0 && !solid[idx(i, n - 1, n)] && !solid[idx(i, 0, n)]) {
              v[vid] -= p[idx(i, 0, n)] - p[idx(i, n - 1, n)];
            }
          } else if (j === n) {
            if (bcY === 0 && !solid[idx(i, n - 1, n)] && !solid[idx(i, 0, n)]) {
              v[vid] -= p[idx(i, 0, n)] - p[idx(i, n - 1, n)];
            } else if (bcY === 2 && !solid[idx(i, n - 1, n)]) {
              v[vid] -= 0 - p[idx(i, n - 1, n)];
            }
          } else if (!solid[idx(i, j - 1, n)] && !solid[idx(i, j, n)]) {
            v[vid] -= p[idx(i, j, n)] - p[idx(i, j - 1, n)];
          }
        }
      }

      let maxPhysDiv = 0;
      for (let j = 0; j < n; j++) {
        for (let i = 0; i < n; i++) {
          const cid = idx(i, j, n);
          if (solid[cid]) continue;
          const d =
            u[j * (n + 1) + i + 1] - u[j * (n + 1) + i] + (v[(j + 1) * n + i] - v[j * n + i]);
          maxPhysDiv = Math.max(maxPhysDiv, Math.abs(d) * n);
        }
      }

      expect(maxPhysDiv / Math.max(initMaxPhysDiv, 1)).toBeLessThan(1e-5);
      expect(maxPhysDiv).toBeLessThan(5e-4);
    });
  }

  it('converges on a mixed sealed-pocket + open-outlet inflow channel when sealed inflow faces are zeroed', () => {
    const n = 32;
    const bcX = 2; // inflow
    const bcY = 1; // walled
    const solid = new Uint8Array(n * n);
    // Solid vertical wall splitting channel into sealed left chamber + Dirichlet-outlet right chamber
    for (let j = 0; j < n; j++) solid[idx(16, j, n)] = 1;

    const rng = new SeededRng(99);
    const u = new Float64Array((n + 1) * n);
    const v = new Float64Array(n * (n + 1));
    for (let j = 0; j < n; j++) {
      for (let i = 1; i < n; i++) {
        if (!solid[idx(i - 1, j, n)] && !solid[idx(i, j, n)]) {
          u[j * (n + 1) + i] = rng.range(-0.4, 0.4);
        }
      }
      // Left inflow face zeroed by inflowMask because wall seals it from outlet
      u[j * (n + 1) + 0] = 0;
      u[j * (n + 1) + n] = rng.range(-0.4, 0.4);
    }
    for (let j = 1; j < n; j++) {
      for (let i = 0; i < n; i++) {
        if (!solid[idx(i, j - 1, n)] && !solid[idx(i, j, n)]) {
          v[j * n + i] = rng.range(-0.4, 0.4);
        }
      }
    }

    const rhs = new Float64Array(n * n);
    let initMaxPhysDiv = 0;
    for (let j = 0; j < n; j++) {
      for (let i = 0; i < n; i++) {
        const cid = idx(i, j, n);
        if (solid[cid]) continue;
        const d =
          u[j * (n + 1) + i + 1] - u[j * (n + 1) + i] + (v[(j + 1) * n + i] - v[j * n + i]);
        rhs[cid] = -d;
        initMaxPhysDiv = Math.max(initMaxPhysDiv, Math.abs(d) * n);
      }
    }

    const p = solveMgpcg(rhs, solid, n, bcX, bcY, 10);
    let maxRes = 0;
    const Ap = applyA(p, solid, n, bcX, bcY);
    for (let k = 0; k < rhs.length; k++) {
      if (!solid[k]) maxRes = Math.max(maxRes, Math.abs(rhs[k] - Ap[k]) * n);
    }
    expect(maxRes / Math.max(initMaxPhysDiv, 1)).toBeLessThan(1e-5);
    expect(maxRes).toBeLessThan(5e-4);
  });
});
