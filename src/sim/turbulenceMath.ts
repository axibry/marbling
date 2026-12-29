import { computeViscositySorParams, type BoundaryMode } from './types';

/** Newtonian relaxation rate (s^-1) for zonal-mean shear-jet forcing. */
export const ZONAL_RELAX_RATE = 1.5;

/** Upper clamp on weighted pigment thickness sum_k(w_k * h_k) for thickness-coupled viscosity. */
export const MAX_INK_VISCOSITY_WEIGHT = 4.0;

/**
 * Threshold on dimensionless ink diffusion alpha = D * dt * M^2 below which we run
 * sub-stepped conservative explicit flux-form passes (exact mass conservation + positivity);
 * above this threshold we switch to implicit Red-Black SOR for unconditional stability at high M.
 */
export const INK_DIFFUSION_EXPLICIT_ALPHA_LIMIT = 1.6;
export const INK_DIFFUSION_EXPLICIT_STEP_ALPHA = 0.18;

/**
 * Evaluates the target zonal horizontal velocity profile U_target(y) = strength * sin(2*pi*bands*y)
 * for Jovian / Kelvin-Helmholtz multi-band shear forcing. Vanishes at y = 0, 1 with zero net momentum.
 */
export function evalZonalJetTarget(y: number, strength: number, bands: number): number {
  if (
    !Number.isFinite(y) ||
    !Number.isFinite(strength) ||
    !Number.isFinite(bands) ||
    Math.abs(strength) <= 1e-12
  ) {
    return 0;
  }
  const b = Math.max(1, Math.round(bands));
  return strength * Math.sin(2 * Math.PI * b * y);
}

/**
 * CPU reference implementation of zonal-mean Newtonian relaxation on a single horizontal row
 * of MAC staggered `u` faces (`length === n + 1`), matching `apply_zonal_shear_u` in `turbulence.wgsl`.
 *
 * Relaxes ONLY the row's fluid zonal mean toward `U_target(y)` so eddy perturbations `u' = u - u_bar`
 * remain 100% undamped and periodic obstacle-free rows add identically zero divergence.
 */
export function relaxZonalRow(
  uRow: Float32Array,
  solidRow: Float32Array | null,
  y: number,
  strength: number,
  bands: number,
  dt: number,
  bcX: BoundaryMode,
  relaxRate = ZONAL_RELAX_RATE,
): void {
  const n = uRow.length - 1;
  if (
    n <= 0 ||
    !Number.isFinite(y) ||
    !Number.isFinite(strength) ||
    !Number.isFinite(bands) ||
    !Number.isFinite(dt) ||
    !Number.isFinite(relaxRate) ||
    Math.abs(strength) <= 1e-12 ||
    dt <= 0 ||
    relaxRate <= 0
  ) {
    return;
  }

  const isFaceOpen = (i: number): boolean => {
    if (bcX === 'periodic') {
      if (i >= n) return false;
      if (!solidRow) return true;
      const left = i === 0 ? n - 1 : i - 1;
      return solidRow[left] <= 0.5 && solidRow[i] <= 0.5;
    }
    if (bcX === 'walled') {
      if (i === 0 || i === n) return false;
      if (!solidRow) return true;
      return solidRow[i - 1] <= 0.5 && solidRow[i] <= 0.5;
    }
    // inflow: i === 0 is Dirichlet inlet (untouched); i in [1..n] are fluid interior + outflow
    if (i === 0) return false;
    if (!solidRow) return true;
    if (i === n) return solidRow[n - 1] <= 0.5;
    return solidRow[i - 1] <= 0.5 && solidRow[i] <= 0.5;
  };

  let sum = 0;
  let count = 0;
  const maxIdx = bcX === 'inflow' ? n : n - 1;
  for (let i = 0; i <= maxIdx; i++) {
    if (isFaceOpen(i)) {
      sum += uRow[i];
      count++;
    }
  }
  if (count === 0) return;

  const meanU = sum / count;
  const targetU = evalZonalJetTarget(y, strength, bands);
  const relaxFactor = 1.0 - Math.exp(-relaxRate * dt);
  const deltaU = relaxFactor * (targetU - meanU);

  for (let i = 0; i <= maxIdx; i++) {
    if (isFaceOpen(i)) {
      uRow[i] += deltaU;
    }
  }
  if (bcX === 'periodic') {
    uRow[n] = uRow[0];
  }
}

/**
 * Computes thickness-coupled effective kinematic viscosity:
 *   nu_eff = nu_base + nu_ink * clamp(sum_k(w_k * h_k), 0, MAX_INK_VISCOSITY_WEIGHT).
 */
export function computeEffectiveViscosity(
  baseViscosity: number,
  thicknessViscosity: number,
  thicknesses: ArrayLike<number>,
  pigmentViscWeights: ArrayLike<number>,
): number {
  const nuBase = Math.max(0, Number.isFinite(baseViscosity) ? baseViscosity : 0);
  const nuInk = Math.max(0, Number.isFinite(thicknessViscosity) ? thicknessViscosity : 0);
  if (nuInk <= 1e-12) return nuBase;

  const count = Math.min(thicknesses.length, pigmentViscWeights.length);
  let weightedH = 0;
  for (let k = 0; k < count; k++) {
    const h = thicknesses[k];
    const w = pigmentViscWeights[k];
    if (Number.isFinite(h) && Number.isFinite(w) && h > 0 && w > 0) {
      weightedH += h * w;
    }
  }
  return nuBase + nuInk * Math.min(MAX_INK_VISCOSITY_WEIGHT, weightedH);
}

/**
 * Computes the effective flow Reynolds number Re = (U * L) / nu_eff.
 * Returns `0` for stationary or non-finite flow and `Infinity` for inviscid active flow.
 */
export function computeReynoldsNumber(
  maxSpeed: number,
  baseViscosity: number,
  thicknessViscosity: number,
  meanInkVolume: number,
  charLength = 1.0,
): number {
  if (!Number.isFinite(maxSpeed) || maxSpeed <= 1e-9) return 0;
  const nuBase = Number.isFinite(baseViscosity) ? Math.max(0, baseViscosity) : 0;
  const nuInk = Number.isFinite(thicknessViscosity) ? Math.max(0, thicknessViscosity) : 0;
  const meanH = Number.isFinite(meanInkVolume) ? Math.max(0, meanInkVolume) : 0;
  const length = Number.isFinite(charLength) ? Math.max(1e-6, charLength) : 1.0;
  const nuEff = nuBase + nuInk * Math.min(MAX_INK_VISCOSITY_WEIGHT, meanH);
  if (nuEff <= 1e-12) return Number.POSITIVE_INFINITY;
  return (maxSpeed * length) / nuEff;
}

export type InkDiffusionPlan =
  | { mode: 'none'; alpha: 0; substeps: 0; subAlpha: 0; omega: 1; iters: 0 }
  | { mode: 'explicit'; alpha: number; substeps: number; subAlpha: number; omega: 1; iters: 0 }
  | { mode: 'implicit'; alpha: number; substeps: 0; subAlpha: 0; omega: number; iters: number };

/**
 * Selects the optimal conservative diffusion schedule for `D * dt * M^2`:
 * - `alpha <= 1e-12` (or non-finite inputs): disabled (`'none'`)
 * - `alpha <= 1.6`: conservative explicit flux-form substeps (`subAlpha <= 0.18 < 0.25` 2D CFL)
 * - `alpha > 1.6`: implicit Red-Black SOR (`1` GS warm-up + `iters` SOR + `1` GS polish)
 *   for unconditional stability and tight mass conservation even on 1-px filaments at high `alpha`.
 */
export function computeInkDiffusionPlan(
  inkDiffusion: number,
  dt: number,
  inkRes: number,
): InkDiffusionPlan {
  const d = Number.isFinite(inkDiffusion) ? Math.max(0, inkDiffusion) : 0;
  if (d <= 1e-12 || !Number.isFinite(dt) || dt <= 0 || !Number.isFinite(inkRes) || inkRes <= 0) {
    return { mode: 'none', alpha: 0, substeps: 0, subAlpha: 0, omega: 1, iters: 0 };
  }
  const alpha = d * dt * inkRes * inkRes;
  if (!Number.isFinite(alpha) || alpha <= 1e-12) {
    return { mode: 'none', alpha: 0, substeps: 0, subAlpha: 0, omega: 1, iters: 0 };
  }
  if (alpha <= INK_DIFFUSION_EXPLICIT_ALPHA_LIMIT) {
    const substeps = Math.max(1, Math.ceil(alpha / INK_DIFFUSION_EXPLICIT_STEP_ALPHA));
    return {
      mode: 'explicit',
      alpha,
      substeps,
      subAlpha: alpha / substeps,
      omega: 1,
      iters: 0,
    };
  }
  const rhoJ = (4 * alpha) / (1 + 4 * alpha);
  const omega = Math.min(1.96, 2.0 / (1.0 + Math.sqrt(Math.max(1e-12, 1.0 - rhoJ * rhoJ))));
  const r = Math.max(omega - 1.0, 1e-4);
  const iters = Math.max(8, Math.min(128, Math.ceil(9.0 / -Math.log(r))));
  return {
    mode: 'implicit',
    alpha,
    substeps: 0,
    subAlpha: 0,
    omega,
    iters,
  };
}

/**
 * CPU reference implementation of symmetric SPD variable-viscosity Red-Black SOR for MAC `u` faces,
 * matching `diffuse_u_var` in `turbulence.wgsl`.
 */
export function stepVariableViscosity2DRef(
  uIn: Float32Array,
  nuAlphaCell: Float32Array,
  solid: Float32Array,
  n: number,
  maxAlpha: number,
  bcX: BoundaryMode,
  bcY: BoundaryMode,
  noSlip: boolean,
  inflowSpeed = 0,
): Float32Array {
  const rhs = new Float32Array(uIn);
  const vel = new Float32Array(uIn);
  const { omega, iters } = computeViscositySorParams(maxAlpha);
  const idxU = (i: number, j: number) => j * (n + 1) + i;
  const idxC = (i: number, j: number) => j * n + i;

  const cellAlpha = (i: number, j: number): number => nuAlphaCell[idxC(i, j)];

  const cornerAlpha = (iFace: number, jVert: number): number => {
    const iLeft = iFace === 0 ? (bcX === 'periodic' ? n - 1 : -1) : iFace - 1;
    const iRight = iFace === n ? (bcX === 'periodic' ? 0 : -1) : iFace;
    const jDown = jVert === 0 ? (bcY === 'periodic' ? n - 1 : -1) : jVert - 1;
    const jUp = jVert === n ? (bcY === 'periodic' ? 0 : -1) : jVert;
    let sum = 0;
    let cnt = 0;
    const add = (ci: number, cj: number) => {
      if (ci >= 0 && ci < n && cj >= 0 && cj < n) {
        sum += cellAlpha(ci, cj);
        cnt++;
      }
    };
    add(iLeft, jDown);
    add(iRight, jDown);
    add(iLeft, jUp);
    add(iRight, jUp);
    return cnt > 0 ? sum / cnt : 0;
  };

  for (let it = 0; it < iters; it++) {
    for (let parity = 0; parity < 2; parity++) {
      for (let j = 0; j < n; j++) {
        for (let i = 0; i <= n; i++) {
          if (((i + j) & 1) !== parity) continue;
          const uid = idxU(i, j);
          if (i === 0) {
            if (bcX === 'walled') {
              vel[uid] = 0;
              continue;
            }
            if (bcX === 'inflow') {
              vel[uid] = solid[idxC(0, j)] < 0.5 ? inflowSpeed : 0;
              continue;
            }
          }
          if (i === n) {
            if (bcX === 'walled') {
              vel[uid] = 0;
              continue;
            }
            if (bcX === 'periodic') {
              continue;
            }
          }

          const leftCell = i === 0 ? n - 1 : i - 1;
          const rightCell = i === n ? 0 : i;
          if (i < n && solid[idxC(rightCell, j)] > 0.5) {
            vel[uid] = 0;
            continue;
          }
          if ((i > 0 || bcX === 'periodic') && solid[idxC(leftCell, j)] > 0.5) {
            vel[uid] = 0;
            continue;
          }

          let sum = 0;
          let diag = 0;

          // X neighbors (exact symmetric cell conductance)
          if (i > 0) {
            const aL = cellAlpha(i - 1, j);
            sum += aL * vel[idxU(i - 1, j)];
            diag += aL;
          } else if (bcX === 'periodic') {
            const aL = cellAlpha(n - 1, j);
            sum += aL * vel[idxU(n - 1, j)];
            diag += aL;
          }

          if (i < n) {
            const ir = bcX === 'periodic' && i + 1 === n ? 0 : i + 1;
            const aR = cellAlpha(i, j);
            sum += aR * vel[idxU(ir, j)];
            diag += aR;
          }

          // Y neighbors (exact symmetric corner vertex conductance)
          if (j > 0) {
            const aD = cornerAlpha(i, j);
            sum += aD * vel[idxU(i, j - 1)];
            diag += aD;
          } else if (bcY === 'periodic') {
            const aD = cornerAlpha(i, 0);
            sum += aD * vel[idxU(i, n - 1)];
            diag += aD;
          } else if (noSlip && bcY === 'walled') {
            const aWall = cornerAlpha(i, 0);
            diag += 2 * aWall;
          }

          if (j + 1 < n) {
            const aU = cornerAlpha(i, j + 1);
            sum += aU * vel[idxU(i, j + 1)];
            diag += aU;
          } else if (bcY === 'periodic') {
            const aU = cornerAlpha(i, n);
            sum += aU * vel[idxU(i, 0)];
            diag += aU;
          } else if (noSlip && bcY === 'walled') {
            const aWall = cornerAlpha(i, n);
            diag += 2 * aWall;
          }

          if (diag <= 1e-12) {
            vel[uid] = rhs[uid];
          } else {
            const gs = (rhs[uid] + sum) / (1.0 + diag);
            vel[uid] += omega * (gs - vel[uid]);
          }
        }
      }
    }
    if (bcX === 'periodic') {
      for (let j = 0; j < n; j++) {
        vel[idxU(n, j)] = vel[idxU(0, j)];
      }
    }
  }
  return vel;
}

/**
 * CPU reference implementation of conservative zero-flux 2D scalar ink diffusion (explicit flux-form
 * for small alpha, implicit Red-Black SOR with GS warm-up/polish and post-solve non-negativity clamp
 * for large alpha), matching `turbulence.wgsl`.
 */
export function stepInkDiffusion2DRef(
  hIn: Float32Array,
  solid: Float32Array,
  m: number,
  inkDiffusion: number,
  dt: number,
  bcX: BoundaryMode,
  bcY: BoundaryMode,
): Float32Array {
  const plan = computeInkDiffusionPlan(inkDiffusion, dt, m);
  if (plan.mode === 'none') return new Float32Array(hIn);

  const perX = bcX === 'periodic';
  const perY = bcY === 'periodic';
  const idx = (i: number, j: number) => j * m + i;

  const getNeighbors = (i: number, j: number): number[] => {
    const out: number[] = [];
    const tryAdd = (ni: number, nj: number) => {
      const id = idx(ni, nj);
      if (solid[id] <= 0.5) out.push(id);
    };
    if (i > 0) tryAdd(i - 1, j);
    else if (perX) tryAdd(m - 1, j);
    if (i + 1 < m) tryAdd(i + 1, j);
    else if (perX) tryAdd(0, j);
    if (j > 0) tryAdd(i, j - 1);
    else if (perY) tryAdd(i, m - 1);
    if (j + 1 < m) tryAdd(i, j + 1);
    else if (perY) tryAdd(i, 0);
    return out;
  };

  if (plan.mode === 'explicit') {
    let cur = new Float32Array(hIn);
    let nxt = new Float32Array(hIn.length);
    for (let s = 0; s < plan.substeps; s++) {
      for (let j = 0; j < m; j++) {
        for (let i = 0; i < m; i++) {
          const cid = idx(i, j);
          const self = cur[cid];
          if (solid[cid] > 0.5) {
            nxt[cid] = self;
            continue;
          }
          let flux = 0;
          for (const nid of getNeighbors(i, j)) {
            flux += cur[nid] - self;
          }
          nxt[cid] = Math.max(0, self + plan.subAlpha * flux);
        }
      }
      const tmp = cur;
      cur = nxt;
      nxt = tmp;
    }
    return cur;
  }

  // Implicit Red-Black SOR: (I - alpha * L_neumann) h = h_rhs
  // Never clamp inside the over-relaxed linear loop (inner clamping breaks mass conservation on sharp filaments).
  // Use 1 Gauss-Seidel warm-up sweep + plan.iters SOR sweeps + 1 Gauss-Seidel polish sweep, then clamp once.
  const rhs = new Float32Array(hIn);
  const cur = new Float32Array(hIn);
  const runSweep = (omega: number) => {
    for (let parity = 0; parity < 2; parity++) {
      for (let j = 0; j < m; j++) {
        for (let i = 0; i < m; i++) {
          if (((i + j) & 1) !== parity) continue;
          const cid = idx(i, j);
          if (solid[cid] > 0.5) continue;
          const nbs = getNeighbors(i, j);
          let nbSum = 0;
          for (const nid of nbs) nbSum += cur[nid];
          const gs = (rhs[cid] + plan.alpha * nbSum) / (1.0 + plan.alpha * nbs.length);
          cur[cid] = cur[cid] + omega * (gs - cur[cid]);
        }
      }
    }
  };

  runSweep(1.0);
  for (let it = 0; it < plan.iters; it++) {
    runSweep(plan.omega);
  }
  runSweep(1.0);

  for (let cid = 0; cid < cur.length; cid++) {
    if (solid[cid] <= 0.5 && cur[cid] < 0) {
      cur[cid] = 0;
    }
  }
  return cur;
}
