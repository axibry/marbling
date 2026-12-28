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
