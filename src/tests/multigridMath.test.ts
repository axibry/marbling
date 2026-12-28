import { describe, expect, it } from 'vitest';
import { SeededRng } from '../sim/prng';
import { boundaryModeToInt, type BoundaryMode } from '../sim/types';

/**
 * Pure-CPU mirror of our WGSL MAC Poisson operator A, finite-volume face-aperture
 * coarsening, face-blocked bilinear prolongation/restriction (R = P^T), symmetric
 * RBGS V-cycle, and MGPCG solver to mathematically verify symmetry, adjointness,
 * and convergence rates across all boundary modes, round obstacles, and thin walls.
 */

interface CpuLevel {
  n: number;
  solid: Uint8Array;
  fx: Float64Array;
  fy: Float64Array;
}

function idx(i: number, j: number, n: number): number {
  return j * n + i;
}

function buildFineFaces(
  solid: Uint8Array,
  n: number,
  bcX: number,
  bcY: number,
): { fx: Float64Array; fy: Float64Array } {
  const fx = new Float64Array(n * n);
  const fy = new Float64Array(n * n);
  for (let j = 0; j < n; j++) {
    for (let i = 0; i < n; i++) {
      const cid = idx(i, j, n);
      if (solid[cid]) continue;
      if (i + 1 < n) fx[cid] = solid[idx(i + 1, j, n)] ? 0 : 1;
      else if (bcX === 0) fx[cid] = solid[idx(0, j, n)] ? 0 : 1;
      else if (bcX === 2) fx[cid] = 1;

      if (j + 1 < n) fy[cid] = solid[idx(i, j + 1, n)] ? 0 : 1;
      else if (bcY === 0) fy[cid] = solid[idx(i, 0, n)] ? 0 : 1;
      else if (bcY === 2) fy[cid] = 1;
    }
  }
  return { fx, fy };
}

function restrictSolidAndFaces(fine: CpuLevel): CpuLevel {
  const n = fine.n;
  const cn = n >> 1;
  const solid = new Uint8Array(cn * cn);
  const fx = new Float64Array(cn * cn);
  const fy = new Float64Array(cn * cn);
  for (let cj = 0; cj < cn; cj++) {
    for (let ci = 0; ci < cn; ci++) {
      const fi = ci * 2;
      const fj = cj * 2;
      const cid = idx(ci, cj, cn);
      solid[cid] =
        fine.solid[idx(fi, fj, n)] &&
        fine.solid[idx(fi + 1, fj, n)] &&
        fine.solid[idx(fi, fj + 1, n)] &&
        fine.solid[idx(fi + 1, fj + 1, n)]
          ? 1
          : 0;
      fx[cid] = 0.5 * (fine.fx[idx(fi + 1, fj, n)] + fine.fx[idx(fi + 1, fj + 1, n)]);
      fy[cid] = 0.5 * (fine.fy[idx(fi, fj + 1, n)] + fine.fy[idx(fi + 1, fj + 1, n)]);
    }
  }
  return { n: cn, solid, fx, fy };
}

function buildPyramid(solid: Uint8Array, n: number, bcX: number, bcY: number): CpuLevel[] {
  const { fx, fy } = buildFineFaces(solid, n, bcX, bcY);
  const levels: CpuLevel[] = [{ n, solid, fx, fy }];
  while (levels[levels.length - 1].n > 4) {
    levels.push(restrictSolidAndFaces(levels[levels.length - 1]));
  }
  return levels;
}

function stencilSumDiag(
  x: Float64Array,
  lvl: CpuLevel,
  i: number,
  j: number,
  bcX: number,
  bcY: number,
): [number, number] {
  const { n, fx, fy } = lvl;
  const cid = idx(i, j, n);
  let sum = 0;
  let diag = 0;

  // Left
  if (i > 0) {
    const lid = idx(i - 1, j, n);
    const w = fx[lid];
    if (w > 0) {
      diag += w;
      sum += w * x[lid];
    }
  } else if (bcX === 0) {
    const lid = idx(n - 1, j, n);
    const w = fx[lid];
    if (w > 0) {
      diag += w;
      sum += w * x[lid];
    }
  }

  // Right (bcX === 2 at i === n - 1 => Dirichlet p = 0)
  const wR = fx[cid];
  if (wR > 0) {
    diag += wR;
    if (i + 1 < n) sum += wR * x[idx(i + 1, j, n)];
    else if (bcX === 0) sum += wR * x[idx(0, j, n)];
  }

  // Down
  if (j > 0) {
    const did = idx(i, j - 1, n);
    const w = fy[did];
    if (w > 0) {
      diag += w;
      sum += w * x[did];
    }
  } else if (bcY === 0) {
    const did = idx(i, n - 1, n);
    const w = fy[did];
    if (w > 0) {
      diag += w;
      sum += w * x[did];
    }
  }

  // Up
  const wU = fy[cid];
  if (wU > 0) {
    diag += wU;
    if (j + 1 < n) sum += wU * x[idx(i, j + 1, n)];
    else if (bcY === 0) sum += wU * x[idx(i, 0, n)];
  }

  return [sum, diag];
}

function applyA(x: Float64Array, lvl: CpuLevel, bcX: number, bcY: number): Float64Array {
  const { n, solid } = lvl;
  const out = new Float64Array(n * n);
  for (let j = 0; j < n; j++) {
    for (let i = 0; i < n; i++) {
      const cid = idx(i, j, n);
      if (solid[cid]) continue;
      const [sum, diag] = stencilSumDiag(x, lvl, i, j, bcX, bcY);
      out[cid] = diag * x[cid] - sum;
    }
  }
  return out;
}

function rbgsPass(
  x: Float64Array,
  b: Float64Array,
  lvl: CpuLevel,
  bcX: number,
  bcY: number,
  parity: number,
): void {
  const { n, solid } = lvl;
  for (let j = 0; j < n; j++) {
    for (let i = 0; i < n; i++) {
      if (((i + j) & 1) !== parity) continue;
      const cid = idx(i, j, n);
      if (solid[cid]) {
        x[cid] = 0;
        continue;
      }
      const [sum, diag] = stencilSumDiag(x, lvl, i, j, bcX, bcY);
      x[cid] = diag > 0 ? (b[cid] + sum) / diag : 0;
    }
  }
}

function fineTransferWeights(
  fi: number,
  fj: number,
  fine: CpuLevel,
  coarse: CpuLevel,
  bcX: number,
  bcY: number,
): Array<[number, number]> {
  const n = fine.n;
  const cn = coarse.n;
  const cx0 = fi >> 1;
  const cy0 = fj >> 1;

  const sx = (fi & 1) === 0 ? -1 : 1;
  const rx = cx0 + sx;
  let cx1 = -1;
  let wx0 = 0.75;
  let wx1 = 0.25;
  if (rx >= 0 && rx < cn) cx1 = rx;
  else if (bcX === 0) cx1 = (rx + cn) % cn;
  else if (bcX === 2 && rx >= cn) {
    cx1 = -1;
    wx0 = 0.75;
    wx1 = 0;
  } else {
    cx1 = -1;
    wx0 = 1.0;
    wx1 = 0;
  }

  let fiNbr = fi;
  if (cx1 >= 0) {
    fiNbr = (fi + sx + n) % n;
    const faceColF = sx === 1 ? fi : fiNbr;
    if (fine.fx[idx(faceColF, fj, n)] <= 0 || coarse.solid[idx(cx1, cy0, cn)]) {
      cx1 = -1;
      wx0 = 1.0;
      wx1 = 0;
    }
  }

  const sy = (fj & 1) === 0 ? -1 : 1;
  const ry = cy0 + sy;
  let cy1 = -1;
  let wy0 = 0.75;
  let wy1 = 0.25;
  if (ry >= 0 && ry < cn) cy1 = ry;
  else if (bcY === 0) cy1 = (ry + cn) % cn;
  else if (bcY === 2 && ry >= cn) {
    cy1 = -1;
    wy0 = 0.75;
    wy1 = 0;
  } else {
    cy1 = -1;
    wy0 = 1.0;
    wy1 = 0;
  }

  let fjNbr = fj;
  if (cy1 >= 0) {
    fjNbr = (fj + sy + n) % n;
    const faceRowF = sy === 1 ? fj : fjNbr;
    if (fine.fy[idx(fi, faceRowF, n)] <= 0 || coarse.solid[idx(cx0, cy1, cn)]) {
      cy1 = -1;
      wy0 = 1.0;
      wy1 = 0;
    }
  }

  const out: Array<[number, number]> = [];
  let w00 = wx0 * wy0;
  let c11 = -1;
  let w11 = 0;

  if (cx1 >= 0 && cy1 >= 0) {
    const diagCid = idx(cx1, cy1, cn);
    const faceColF = sx === 1 ? fi : fiNbr;
    const faceRowF = sy === 1 ? fj : fjNbr;
    const pathXY = fine.fy[idx(fiNbr, faceRowF, n)] > 0;
    const pathYX = fine.fx[idx(faceColF, fjNbr, n)] > 0;
    if (!coarse.solid[diagCid] && pathXY && pathYX) {
      c11 = diagCid;
      w11 = wx1 * wy1;
    } else {
      w00 += wx1 * wy1;
    }
  }

  out.push([idx(cx0, cy0, cn), w00]);
  if (cx1 >= 0) out.push([idx(cx1, cy0, cn), wx1 * wy0]);
  if (cy1 >= 0) out.push([idx(cx0, cy1, cn), wx0 * wy1]);
  if (c11 >= 0) out.push([c11, w11]);
  return out;
}

function prolongAdd(
  xFine: Float64Array,
  xCoarse: Float64Array,
  fine: CpuLevel,
  coarse: CpuLevel,
  bcX: number,
  bcY: number,
): void {
  const n = fine.n;
  for (let fj = 0; fj < n; fj++) {
    for (let fi = 0; fi < n; fi++) {
      const cid = idx(fi, fj, n);
      if (fine.solid[cid]) {
        xFine[cid] = 0;
        continue;
      }
      let val = 0;
      for (const [cIdx, w] of fineTransferWeights(fi, fj, fine, coarse, bcX, bcY)) {
        val += w * xCoarse[cIdx];
      }
      xFine[cid] += val;
    }
  }
}

// Exact algebraic transpose R = P^T (mirrors WGSL restrict_residual)
function restrictResidual(
  rFine: Float64Array,
  fine: CpuLevel,
  coarse: CpuLevel,
  bcX: number,
  bcY: number,
): Float64Array {
  const n = fine.n;
  const cn = coarse.n;
  const out = new Float64Array(cn * cn);

  for (let cj = 0; cj < cn; cj++) {
    for (let ci = 0; ci < cn; ci++) {
      const ccid = idx(ci, cj, cn);
      if (coarse.solid[ccid]) continue;
      let sum = 0;
      for (let dj = -1; dj <= 2; dj++) {
        let fj = cj * 2 + dj;
        if (fj < 0 || fj >= n) {
          if (bcY === 0) fj = (fj + n) % n;
          else continue;
        }
        for (let di = -1; di <= 2; di++) {
          let fi = ci * 2 + di;
          if (fi < 0 || fi >= n) {
            if (bcX === 0) fi = (fi + n) % n;
            else continue;
          }
          const fcid = idx(fi, fj, n);
          if (fine.solid[fcid]) continue;
          for (const [cIdx, w] of fineTransferWeights(fi, fj, fine, coarse, bcX, bcY)) {
            if (cIdx === ccid) sum += w * rFine[fcid];
          }
        }
      }
      out[ccid] = sum;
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
  levels: CpuLevel[],
  level: number,
  bcX: number,
  bcY: number,
): Float64Array {
  const lvl = levels[level];
  const x = new Float64Array(lvl.n * lvl.n);
  if (level === levels.length - 1) {
    const hasNullspace = bcX !== 2 && bcY !== 2;
    const rhs = new Float64Array(b);
    if (hasNullspace) zeroMeanCoarse(rhs, lvl.solid);
    for (let k = 0; k < 10; k++) {
      rbgsPass(x, rhs, lvl, bcX, bcY, 0);
      rbgsPass(x, rhs, lvl, bcX, bcY, 1);
    }
    for (let k = 0; k < 10; k++) {
      rbgsPass(x, rhs, lvl, bcX, bcY, 1);
      rbgsPass(x, rhs, lvl, bcX, bcY, 0);
    }
    if (hasNullspace) zeroMeanCoarse(x, lvl.solid);
    return x;
  }

  for (let s = 0; s < 2; s++) {
    rbgsPass(x, b, lvl, bcX, bcY, 0);
    rbgsPass(x, b, lvl, bcX, bcY, 1);
  }
  const ax = applyA(x, lvl, bcX, bcY);
  const r = new Float64Array(b.length);
  for (let i = 0; i < r.length; i++) r[i] = lvl.solid[i] ? 0 : b[i] - ax[i];

  const next = levels[level + 1];
  const bCoarse = restrictResidual(r, lvl, next, bcX, bcY);
  const eCoarse = vCycle(bCoarse, levels, level + 1, bcX, bcY);
  prolongAdd(x, eCoarse, lvl, next, bcX, bcY);

  for (let s = 0; s < 2; s++) {
    rbgsPass(x, b, lvl, bcX, bcY, 1);
    rbgsPass(x, b, lvl, bcX, bcY, 0);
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
  const levels = buildPyramid(solid, n, bcX, bcY);
  const x = new Float64Array(n * n);
  const r = new Float64Array(b);
  let z = vCycle(r, levels, 0, bcX, bcY);
  const p = new Float64Array(z);
  let rho = dot(r, z);

  for (let k = 0; k < iters; k++) {
    const Ap = applyA(p, levels[0], bcX, bcY);
    const sigma = dot(p, Ap);
    if (Math.abs(sigma) < 1e-30) break;
    const alpha = rho / sigma;
    for (let i = 0; i < x.length; i++) {
      x[i] += alpha * p[i];
      r[i] -= alpha * Ap[i];
    }
    if (k + 1 < iters) {
      z = vCycle(r, levels, 0, bcX, bcY);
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

function makeGappedWallSolid(n: number): Uint8Array {
  const solid = new Uint8Array(n * n);
  const col = n >> 1;
  for (let j = 0; j < n; j++) {
    const y = (j + 0.5) / n;
    if (y < 0.45 || y > 0.55) {
      solid[idx(col - 1, j, n)] = 1;
      solid[idx(col, j, n)] = 1;
    }
  }
  return solid;
}

function makeThreeBafflesSolid(n: number): Uint8Array {
  const solid = new Uint8Array(n * n);
  const c1 = n >> 2;
  const c2 = n >> 1;
  const c3 = (n * 3) >> 2;
  for (let j = 0; j < n; j++) {
    const y = (j + 0.5) / n;
    if (y < 0.75) {
      solid[idx(c1, j, n)] = 1;
      solid[idx(c1 + 1, j, n)] = 1;
    }
    if (y > 0.25) {
      solid[idx(c2, j, n)] = 1;
      solid[idx(c2 + 1, j, n)] = 1;
    }
    if (y < 0.75) {
      solid[idx(c3, j, n)] = 1;
      solid[idx(c3 + 1, j, n)] = 1;
    }
  }
  return solid;
}

describe('MAC Multigrid & MGPCG mathematical invariants', () => {
  const cases: Array<[BoundaryMode, BoundaryMode, 'none' | 'circle' | 'gapped-wall']> = [
    ['periodic', 'periodic', 'none'],
    ['walled', 'walled', 'none'],
    ['walled', 'walled', 'circle'],
    ['inflow', 'walled', 'circle'],
    ['inflow', 'walled', 'gapped-wall'],
    ['periodic', 'walled', 'none'],
  ];

  for (const [bcXMode, bcYMode, obsKind] of cases) {
    const label = `${bcXMode}/${bcYMode}${obsKind === 'none' ? '' : `+${obsKind}`}`;
    const makeSolid = (n: number) =>
      obsKind === 'circle'
        ? makeObstacleSolid(n)
        : obsKind === 'gapped-wall'
          ? makeGappedWallSolid(n)
          : new Uint8Array(n * n);

    it(`discrete Laplacian A is symmetric positive semi-definite on every coarse level (${label})`, () => {
      const n = 32;
      const bcX = boundaryModeToInt(bcXMode);
      const bcY = boundaryModeToInt(bcYMode);
      const levels = buildPyramid(makeSolid(n), n, bcX, bcY);
      const rng = new SeededRng(7);

      for (const lvl of levels) {
        const x = Float64Array.from({ length: lvl.n * lvl.n }, (_, k) =>
          lvl.solid[k] ? 0 : rng.range(-1, 1),
        );
        const y = Float64Array.from({ length: lvl.n * lvl.n }, (_, k) =>
          lvl.solid[k] ? 0 : rng.range(-1, 1),
        );
        const Ax = applyA(x, lvl, bcX, bcY);
        const Ay = applyA(y, lvl, bcX, bcY);

        expect(dot(Ax, y)).toBeCloseTo(dot(x, Ay), 10);
        expect(dot(Ax, x)).toBeGreaterThanOrEqual(-1e-12);
      }
    });

    it(`restriction R and prolongation P are exact adjoints and V-cycle M^-1 is symmetric (${label})`, () => {
      const n = 32;
      const bcX = boundaryModeToInt(bcXMode);
      const bcY = boundaryModeToInt(bcYMode);
      const solid = makeSolid(n);
      const levels = buildPyramid(solid, n, bcX, bcY);
      const rng = new SeededRng(11);

      // Verify exact adjointness <P xc, yf> == <xc, R yf> on every transfer level
      for (let l = 0; l < levels.length - 1; l++) {
        const fine = levels[l];
        const coarse = levels[l + 1];
        const xc = Float64Array.from({ length: coarse.n * coarse.n }, (_, k) =>
          coarse.solid[k] ? 0 : rng.range(-1, 1),
        );
        const yf = Float64Array.from({ length: fine.n * fine.n }, (_, k) =>
          fine.solid[k] ? 0 : rng.range(-1, 1),
        );
        const Pxc = new Float64Array(fine.n * fine.n);
        prolongAdd(Pxc, xc, fine, coarse, bcX, bcY);
        const Ryf = restrictResidual(yf, fine, coarse, bcX, bcY);
        expect(dot(Pxc, yf)).toBeCloseTo(dot(xc, Ryf), 10);
      }

      // Verify symmetric V-cycle preconditioner <M^-1 x, y> == <x, M^-1 y>
      const x = Float64Array.from({ length: n * n }, (_, k) => (solid[k] ? 0 : rng.range(-1, 1)));
      const y = Float64Array.from({ length: n * n }, (_, k) => (solid[k] ? 0 : rng.range(-1, 1)));
      const Mx = vCycle(x, levels, 0, bcX, bcY);
      const My = vCycle(y, levels, 0, bcX, bcY);
      expect(dot(Mx, y)).toBeCloseTo(dot(x, My), 8);
    });

    it(`MGPCG converges rapidly on MAC velocity divergence (${label})`, () => {
      const n = 64;
      const bcX = boundaryModeToInt(bcXMode);
      const bcY = boundaryModeToInt(bcYMode);
      const solid = makeSolid(n);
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

  it('conserves channel flux through every column across thin gapped and overlapping baffle walls at 128^2', () => {
    const n = 128;
    const bcX = 2; // inflow
    const bcY = 1; // walled
    const inflowU = 0.45;

    for (const [name, solid] of [
      ['gapped-wall', makeGappedWallSolid(n)],
      ['three-baffles', makeThreeBafflesSolid(n)],
    ] as const) {
      const u = new Float64Array((n + 1) * n);
      for (let j = 0; j < n; j++) {
        u[j * (n + 1) + 0] = inflowU;
      }

      const rhs = new Float64Array(n * n);
      for (let j = 0; j < n; j++) {
        if (!solid[idx(0, j, n)]) {
          rhs[idx(0, j, n)] = inflowU;
        }
      }

      const p = solveMgpcg(rhs, solid, n, bcX, bcY, 10);

      for (let j = 0; j < n; j++) {
        for (let i = 1; i < n; i++) {
          if (!solid[idx(i - 1, j, n)] && !solid[idx(i, j, n)]) {
            u[j * (n + 1) + i] -= p[idx(i, j, n)] - p[idx(i - 1, j, n)];
          }
        }
        if (!solid[idx(n - 1, j, n)]) {
          u[j * (n + 1) + n] -= 0 - p[idx(n - 1, j, n)];
        }
      }

      const expectedFlux = inflowU * n;
      let maxRelFluxErr = 0;
      for (let i = 0; i <= n; i++) {
        let colFlux = 0;
        for (let j = 0; j < n; j++) {
          colFlux += u[j * (n + 1) + i];
        }
        maxRelFluxErr = Math.max(maxRelFluxErr, Math.abs(colFlux - expectedFlux) / expectedFlux);
      }

      const levels = buildPyramid(solid, n, bcX, bcY);
      const Ap = applyA(p, levels[0], bcX, bcY);
      let maxRes = 0;
      for (let k = 0; k < rhs.length; k++) {
        if (!solid[k]) maxRes = Math.max(maxRes, Math.abs(rhs[k] - Ap[k]));
      }

      expect(maxRes, `${name} max cell residual`).toBeLessThan(1e-6);
      expect(maxRelFluxErr, `${name} column flux conservation`).toBeLessThan(1e-5);
    }
  });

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
    const levels = buildPyramid(solid, n, bcX, bcY);
    let maxRes = 0;
    const Ap = applyA(p, levels[0], bcX, bcY);
    for (let k = 0; k < rhs.length; k++) {
      if (!solid[k]) maxRes = Math.max(maxRes, Math.abs(rhs[k] - Ap[k]) * n);
    }
    expect(maxRes / Math.max(initMaxPhysDiv, 1)).toBeLessThan(1e-5);
    expect(maxRes).toBeLessThan(5e-4);
  });
});
