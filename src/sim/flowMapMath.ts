/**
 * CPU reference math matching the Milestone 2 WebGPU flow-map shaders:
 * - Clamped Catmull-Rom bicubic interpolation (Qu et al. 2019, BiMocq2)
 * - Coupled RK4 backward flow-map & Jacobian marching (Nabizadeh et al. 2022; Sun et al. 2025)
 * - Covector pullback m = T^T u_0(Psi)
 * - Per-tile local reinitialization dependency closure (Narita & Ando 2022)
 */

export type Mat2Tuple = [number, number, number, number]; // row-major: [m00, m01, m10, m11]

/**
 * 1D Catmull-Rom cubic interpolation weights for fractional offset t in [0, 1]
 * across samples (f[-1], f[0], f[1], f[2]).
 */
export function catmullRomWeights(t: number): [number, number, number, number] {
  const t2 = t * t;
  const t3 = t2 * t;
  const w0 = -0.5 * t + t2 - 0.5 * t3;
  const w1 = 1.0 - 2.5 * t2 + 1.5 * t3;
  const w2 = 0.5 * t + 2.0 * t2 - 1.5 * t3;
  const w3 = -0.5 * t2 + 0.5 * t3;
  return [w0, w1, w2, w3];
}

function resolveIndex(idx: number, n: number, periodic: boolean): number {
  if (periodic) {
    const m = idx % n;
    return m < 0 ? m + n : m;
  }
  return Math.max(0, Math.min(n - 1, idx));
}

/**
 * 2D tensor-product Catmull-Rom bicubic sampler on a cell-centered N x N scalar field
 * (cell (i, j) sits at (i + 0.5, j + 0.5)), clamped to the local 2x2 min/max bounds
 * to enforce the discrete maximum principle and eliminate Gibbs ringing.
 */
export function sampleClampedBicubic2D(
  field: Float32Array,
  n: number,
  px: number,
  py: number,
  periodicX: boolean,
  periodicY: boolean,
): number {
  let fx = px - 0.5;
  let fy = py - 0.5;
  if (periodicX) {
    fx = fx - Math.floor(fx / n) * n;
  } else {
    fx = Math.max(0, Math.min(n - 1, fx));
  }
  if (periodicY) {
    fy = fy - Math.floor(fy / n) * n;
  } else {
    fy = Math.max(0, Math.min(n - 1, fy));
  }

  const i0 = Math.floor(fx);
  const j0 = Math.floor(fy);
  const tx = fx - i0;
  const ty = fy - j0;

  const wx = catmullRomWeights(tx);
  const wy = catmullRomWeights(ty);

  const ix = [
    resolveIndex(i0 - 1, n, periodicX),
    resolveIndex(i0, n, periodicX),
    resolveIndex(i0 + 1, n, periodicX),
    resolveIndex(i0 + 2, n, periodicX),
  ];
  const iy = [
    resolveIndex(j0 - 1, n, periodicY),
    resolveIndex(j0, n, periodicY),
    resolveIndex(j0 + 1, n, periodicY),
    resolveIndex(j0 + 2, n, periodicY),
  ];

  // Monotone clamp bounds from the inner 2x2 neighborhood
  const c00 = field[iy[1] * n + ix[1]];
  const c10 = field[iy[1] * n + ix[2]];
  const c01 = field[iy[2] * n + ix[1]];
  const c11 = field[iy[2] * n + ix[2]];
  const cMin = Math.min(c00, c10, c01, c11);
  const cMax = Math.max(c00, c10, c01, c11);

  let val = 0;
  for (let b = 0; b < 4; b++) {
    const rowBase = iy[b] * n;
    const rowVal =
      wx[0] * field[rowBase + ix[0]] +
      wx[1] * field[rowBase + ix[1]] +
      wx[2] * field[rowBase + ix[2]] +
      wx[3] * field[rowBase + ix[3]];
    val += wy[b] * rowVal;
  }

  return Math.max(cMin, Math.min(cMax, val));
}

function mat2MulNeg(G: Mat2Tuple, J: Mat2Tuple): Mat2Tuple {
  return [
    -(G[0] * J[0] + G[1] * J[2]),
    -(G[0] * J[1] + G[1] * J[3]),
    -(G[2] * J[0] + G[3] * J[2]),
    -(G[2] * J[1] + G[3] * J[3]),
  ];
}

function mat2AddScaled(A: Mat2Tuple, B: Mat2Tuple, s: number): Mat2Tuple {
  return [A[0] + s * B[0], A[1] + s * B[1], A[2] + s * B[2], A[3] + s * B[3]];
}

/**
 * Coupled RK4 backward characteristic & Jacobian integrator:
 *   dp/dtau = -v(p),          p(0) = (x, y)
 *   dJ/dtau = -(grad v(p)) J, J(0) = I
 * Returns final backward position (px, py) = Psi(x, y) and Jacobian J = dPsi/dx.
 */
export function marchBackwardRk4WithJacobian(
  velAt: (x: number, y: number, stepIdx: number) => [number, number],
  gradAt: (x: number, y: number, stepIdx: number) => Mat2Tuple,
  x: number,
  y: number,
  steps: number,
  dt: number,
): { px: number; py: number; J: Mat2Tuple } {
  let px = x;
  let py = y;
  let J: Mat2Tuple = [1, 0, 0, 1];

  for (let s = steps - 1; s >= 0; s--) {
    const [u1, v1] = velAt(px, py, s);
    const k1x = -u1;
    const k1y = -v1;
    const K1 = mat2MulNeg(gradAt(px, py, s), J);

    const p2x = px + 0.5 * dt * k1x;
    const p2y = py + 0.5 * dt * k1y;
    const J2 = mat2AddScaled(J, K1, 0.5 * dt);
    const [u2, v2] = velAt(p2x, p2y, s);
    const k2x = -u2;
    const k2y = -v2;
    const K2 = mat2MulNeg(gradAt(p2x, p2y, s), J2);

    const p3x = px + 0.5 * dt * k2x;
    const p3y = py + 0.5 * dt * k2y;
    const J3 = mat2AddScaled(J, K2, 0.5 * dt);
    const [u3, v3] = velAt(p3x, p3y, s);
    const k3x = -u3;
    const k3y = -v3;
    const K3 = mat2MulNeg(gradAt(p3x, p3y, s), J3);

    const p4x = px + dt * k3x;
    const p4y = py + dt * k3y;
    const J4 = mat2AddScaled(J, K3, dt);
    const [u4, v4] = velAt(p4x, p4y, s);
    const k4x = -u4;
    const k4y = -v4;
    const K4 = mat2MulNeg(gradAt(p4x, p4y, s), J4);

    px += (dt / 6) * (k1x + 2 * k2x + 2 * k3x + k4x);
    py += (dt / 6) * (k1y + 2 * k2y + 2 * k3y + k4y);
    J = [
      J[0] + (dt / 6) * (K1[0] + 2 * K2[0] + 2 * K3[0] + K4[0]),
      J[1] + (dt / 6) * (K1[1] + 2 * K2[1] + 2 * K3[1] + K4[1]),
      J[2] + (dt / 6) * (K1[2] + 2 * K2[2] + 2 * K3[2] + K4[2]),
      J[3] + (dt / 6) * (K1[3] + 2 * K2[3] + 2 * K3[3] + K4[3]),
    ];
  }

  return { px, py, J };
}

/**
 * Covector / impulse pullback m = J^T * u_0(Psi), where J = [[J0, J1], [J2, J3]] = dPsi/dx.
 */
export function covectorPullback(J: Mat2Tuple, u0: number, v0: number): [number, number] {
  return [J[0] * u0 + J[2] * v0, J[1] * u0 + J[3] * v0];
}

/**
 * Computes the transitive dependency closure for per-tile local reinitialization:
 * any tile whose backward map psi references an overwritten (dirty) tile must also
 * be baked so no untouched tile ever reads corrupted dyeInit pixels.
 */
export function propagateLocalReinitTiles(
  initialDirty: Uint8Array,
  psiTargetTile: Int32Array,
): Uint8Array {
  const n = initialDirty.length;
  const dirty = new Uint8Array(initialDirty);
  let changed = true;
  let guard = 0;
  while (changed && guard < n) {
    changed = false;
    guard++;
    for (let t = 0; t < n; t++) {
      if (dirty[t] === 0) {
        const ref = psiTargetTile[t];
        if (ref >= 0 && ref < n && dirty[ref] !== 0) {
          dirty[t] = 1;
          changed = true;
        }
      }
    }
  }
  return dirty;
}

export type OutflowBcMode = 'periodic' | 'walled' | 'inflow';

/**
 * Dong, Karniadakis & Chryssostomidis (JCP 2014, Eq. 16) energy-stable outflow pressure
 * in discrete MAC grid units (`p_grid = N * dt * p_phys`):
 *   p_DK = -0.5 * (N * dt) * |u|^2 * Theta_0(u_n)
 * Vanishes smoothly on normal outflow (`u_n > 0`) and cancels incoming kinetic energy flux
 * `0.5 * |u|^2 * |u_n|` on backflow (`u_n < 0`).
 */
export function dongKarniadakisOutflowPressure(
  un: number,
  vt: number,
  n: number,
  dt: number,
  inflowSpeed: number,
): number {
  const uRef = Math.min(1e4, Math.max(Math.abs(inflowSpeed), 0.25));
  const u0Delta = uRef * 0.15;
  if (un >= u0Delta * 12) return 0;
  const arg = Math.max(-20, Math.min(20, un / u0Delta));
  const theta0 = 0.5 * (1 - Math.tanh(arg));
  const uMax = 3 * Math.max(uRef, 1);
  const unC = Math.max(-uMax, Math.min(uMax, un));
  const vtC = Math.max(-uMax, Math.min(uMax, vt));
  const spd2 = Math.min(unC * unC + vtC * vtC, uMax * uMax);
  return -0.5 * (n * dt) * spd2 * theta0;
}

/**
 * 5-point binomial filter `[1, 4, 6, 4, 1] / 16` along a 1D outflow edge over open fluid cells.
 * Matches `dong_karniadakis_p_right` / `dong_karniadakis_p_top` in `lfm_velocity.wgsl`,
 * annihilating alternating Nyquist modes `(-1)^k` while retaining >92% response at vortex scales (λ >= 16 cells).
 */
export function filterOutflowPressure5Pt(
  raw: Float32Array,
  open: Uint8Array,
  periodic: boolean,
): Float32Array {
  const n = raw.length;
  const out = new Float32Array(n);
  const idxAt = (k: number) => resolveIndex(k, n, periodic);
  for (let k = 0; k < n; k++) {
    const c = raw[k];
    const m2 = idxAt(k - 2);
    const m1 = idxAt(k - 1);
    const p1 = idxAt(k + 1);
    const p2 = idxAt(k + 2);
    const openM1 = open[m1] !== 0;
    const openP1 = open[p1] !== 0;
    const vm1 = openM1 ? raw[m1] : c;
    const vp1 = openP1 ? raw[p1] : c;
    const vm2 = openM1 && open[m2] !== 0 ? raw[m2] : vm1;
    const vp2 = openP1 && open[p2] !== 0 ? raw[p2] : vp1;
    out[k] = (vm2 + 4 * vm1 + 6 * c + 4 * vp1 + vp2) * 0.0625;
  }
  return out;
}

/**
 * CPU reference matching `lfm_build_outflow_gauge` in `lfm_velocity.wgsl`:
 * integrates tangential Weber gauge increments `m_t - v_SL` along open outflow edges to recover
 * `p_out = -varphi + C` up to a single global constant `C` (shared across the `(n-1, n-1)` corner
 * for double outflow, loop-closed on unobstructed periodic circles, and integrated cyclically from
 * a solid cell across the seam when an obstacle touches a periodic outflow edge).
 */
export function buildOutflowWeberGauge(
  n: number,
  bcX: OutflowBcMode,
  bcY: OutflowBcMode,
  mU: Float32Array,
  mV: Float32Array,
  uSlTop: Float32Array,
  vSlRight: Float32Array,
  solid: Float32Array,
): { pOutX: Float32Array; pOutY: Float32Array } {
  const pOutX = new Float32Array(n);
  const pOutY = new Float32Array(n);
  const hasOutX = bcX === 'inflow';
  const hasOutY = bcY === 'inflow';
  const isOpen = (i: number, j: number) => solid[j * n + i] < 0.5;

  if (hasOutX && hasOutY) {
    pOutX[n - 1] = 0;
    let accX = 0;
    let sumP = 0;
    let fluidCount = isOpen(n - 1, n - 1) ? 1 : 0;
    for (let j = n - 1; j > 0; j--) {
      if (isOpen(n - 1, j - 1) && isOpen(n - 1, j)) {
        accX -= mV[j * n + (n - 1)] - vSlRight[j];
      }
      pOutX[j - 1] = accX;
      if (isOpen(n - 1, j - 1)) {
        sumP += accX;
        fluidCount++;
      }
    }
    pOutY[n - 1] = 0;
    let accY = 0;
    for (let i = n - 1; i > 0; i--) {
      if (isOpen(i - 1, n - 1) && isOpen(i, n - 1)) {
        accY -= mU[(n - 1) * (n + 1) + i] - uSlTop[i];
      }
      pOutY[i - 1] = accY;
      if (isOpen(i - 1, n - 1)) {
        sumP += accY;
        fluidCount++;
      }
    }
    const meanP = fluidCount > 0 ? sumP / fluidCount : 0;
    for (let k = 0; k < n; k++) {
      pOutX[k] = isOpen(n - 1, k) ? pOutX[k] - meanP : 0;
      pOutY[k] = isOpen(k, n - 1) ? pOutY[k] - meanP : 0;
    }
    return { pOutX, pOutY };
  }

  if (hasOutX) {
    let meanDv = 0;
    let startJ = 0;
    if (bcY === 'periodic') {
      let sumDv = 0;
      let openFaces = 0;
      let foundSolid = false;
      for (let j = 0; j < n; j++) {
        if (!foundSolid && !isOpen(n - 1, j)) {
          startJ = j;
          foundSolid = true;
        }
        const jm = j === 0 ? n - 1 : j - 1;
        if (isOpen(n - 1, jm) && isOpen(n - 1, j)) {
          sumDv += mV[j * n + (n - 1)] - vSlRight[j];
          openFaces++;
        }
      }
      if (openFaces === n) {
        meanDv = sumDv / n;
      }
    }
    pOutX[startJ] = 0;
    let acc = 0;
    let sumP = 0;
    let fluidCount = isOpen(n - 1, startJ) ? 1 : 0;
    for (let step = 1; step < n; step++) {
      const j = (startJ + step) % n;
      const jm = j === 0 ? n - 1 : j - 1;
      if (isOpen(n - 1, jm) && isOpen(n - 1, j)) {
        acc += mV[j * n + (n - 1)] - vSlRight[j] - meanDv;
      }
      pOutX[j] = acc;
      if (isOpen(n - 1, j)) {
        sumP += acc;
        fluidCount++;
      }
    }
    const meanP = fluidCount > 0 ? sumP / fluidCount : 0;
    for (let j = 0; j < n; j++) {
      pOutX[j] = isOpen(n - 1, j) ? pOutX[j] - meanP : 0;
    }
    return { pOutX, pOutY };
  }

  if (hasOutY) {
    let meanDu = 0;
    let startI = 0;
    if (bcX === 'periodic') {
      let sumDu = 0;
      let openFaces = 0;
      let foundSolid = false;
      for (let i = 0; i < n; i++) {
        if (!foundSolid && !isOpen(i, n - 1)) {
          startI = i;
          foundSolid = true;
        }
        const im = i === 0 ? n - 1 : i - 1;
        if (isOpen(im, n - 1) && isOpen(i, n - 1)) {
          sumDu += mU[(n - 1) * (n + 1) + i] - uSlTop[i];
          openFaces++;
        }
      }
      if (openFaces === n) {
        meanDu = sumDu / n;
      }
    }
    pOutY[startI] = 0;
    let acc = 0;
    let sumP = 0;
    let fluidCount = isOpen(startI, n - 1) ? 1 : 0;
    for (let step = 1; step < n; step++) {
      const i = (startI + step) % n;
      const im = i === 0 ? n - 1 : i - 1;
      if (isOpen(im, n - 1) && isOpen(i, n - 1)) {
        acc += mU[(n - 1) * (n + 1) + i] - uSlTop[i] - meanDu;
      }
      pOutY[i] = acc;
      if (isOpen(i, n - 1)) {
        sumP += acc;
        fluidCount++;
      }
    }
    const meanP = fluidCount > 0 ? sumP / fluidCount : 0;
    for (let i = 0; i < n; i++) {
      pOutY[i] = isOpen(i, n - 1) ? pOutY[i] - meanP : 0;
    }
    return { pOutX, pOutY };
  }

  return { pOutX, pOutY };
}

