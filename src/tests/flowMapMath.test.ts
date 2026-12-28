import { describe, expect, it } from 'vitest';
import {
  catmullRomWeights,
  covectorPullback,
  marchBackwardRk4WithJacobian,
  propagateLocalReinitTiles,
  sampleClampedBicubic2D,
} from '../sim/flowMapMath';

describe('Clamped Catmull-Rom bicubic interpolation', () => {
  it('satisfies partition of unity and interpolates exact grid nodes', () => {
    for (const t of [0, 0.15, 0.5, 0.73, 1.0]) {
      const [w0, w1, w2, w3] = catmullRomWeights(t);
      expect(w0 + w1 + w2 + w3).toBeCloseTo(1.0, 12);
    }
    expect(catmullRomWeights(0)).toEqual([0, 1, 0, 0]);
    expect(catmullRomWeights(1)).toEqual([0, 0, 1, 0]);
  });

  it('reproduces quadratic polynomials accurately in the interior', () => {
    const n = 16;
    const field = new Float32Array(n * n);
    const fn = (x: number, y: number) => 1.2 + 0.3 * x - 0.2 * y + 0.05 * x * x - 0.04 * x * y + 0.03 * y * y;
    for (let j = 0; j < n; j++) {
      for (let i = 0; i < n; i++) {
        field[j * n + i] = fn(i + 0.5, j + 0.5);
      }
    }
    for (const [px, py] of [
      [5.25, 7.8],
      [9.7, 4.15],
      [6.5, 6.5],
    ]) {
      const got = sampleClampedBicubic2D(field, n, px, py, false, false);
      expect(got).toBeCloseTo(fn(px, py), 5);
    }
  });

  it('enforces strict monotone clamping (zero Gibbs overshoot/undershoot) on a sharp step edge', () => {
    const n = 16;
    const field = new Float32Array(n * n);
    for (let j = 0; j < n; j++) {
      for (let i = 0; i < n; i++) {
        field[j * n + i] = i >= 8 ? 1.0 : 0.0;
      }
    }
    for (let s = 0; s <= 160; s++) {
      const px = (s / 160) * n;
      const val = sampleClampedBicubic2D(field, n, px, 8.2, false, false);
      expect(val).toBeGreaterThanOrEqual(0.0);
      expect(val).toBeLessThanOrEqual(1.0);
    }
  });

  it('wraps seamlessly across periodic boundaries', () => {
    const n = 16;
    const field = new Float32Array(n * n);
    const fn = (x: number, y: number) => Math.sin((2 * Math.PI * x) / n) * Math.cos((2 * Math.PI * y) / n);
    for (let j = 0; j < n; j++) {
      for (let i = 0; i < n; i++) {
        field[j * n + i] = fn(i + 0.5, j + 0.5);
      }
    }
    const atSeam = sampleClampedBicubic2D(field, n, 0.1, 15.9, true, true);
    expect(Math.abs(atSeam - fn(0.1, -0.1))).toBeLessThan(0.015);
  });
});

describe('RK4 backward flow-map & Jacobian marching (Covector / LFM)', () => {
  it('recovers exact rotation matrix, det(T) = 1, and invariant covector pullback under solid-body rotation', () => {
    const omega = 1.4;
    const velAt = (x: number, y: number): [number, number] => [-omega * (y - 0.5), omega * (x - 0.5)];
    const gradAt = (): [number, number, number, number] => [0, -omega, omega, 0];

    const steps = 8;
    const dt = 0.04;
    const totalT = steps * dt;
    const x0 = 0.72;
    const y0 = 0.31;

    const { px, py, J } = marchBackwardRk4WithJacobian(velAt, gradAt, x0, y0, steps, dt);
    const cosT = Math.cos(omega * totalT);
    const sinT = Math.sin(omega * totalT);
    const dx = x0 - 0.5;
    const dy = y0 - 0.5;
    const exactPx = 0.5 + dx * cosT + dy * sinT;
    const exactPy = 0.5 - dx * sinT + dy * cosT;

    expect(px).toBeCloseTo(exactPx, 7);
    expect(py).toBeCloseTo(exactPy, 7);
    // J = dPsi/dx = R(-omega * T)
    expect(J[0]).toBeCloseTo(cosT, 7);
    expect(J[1]).toBeCloseTo(sinT, 7);
    expect(J[2]).toBeCloseTo(-sinT, 7);
    expect(J[3]).toBeCloseTo(cosT, 7);
    const det = J[0] * J[3] - J[1] * J[2];
    expect(det).toBeCloseTo(1.0, 7);

    // Covector pullback of the steady velocity field itself must equal velAt(x0, y0)
    const [uOrig, vOrig] = velAt(px, py);
    const [mx, my] = covectorPullback(J, uOrig, vOrig);
    const [uNow, vNow] = velAt(x0, y0);
    expect(mx).toBeCloseTo(uNow, 7);
    expect(my).toBeCloseTo(vNow, 7);
  });

  it('recovers exact shear Jacobian [[1, -alpha*T], [0, 1]] under linear shear', () => {
    const alpha = 2.5;
    const velAt = (_x: number, y: number): [number, number] => [alpha * y, 0];
    const gradAt = (): [number, number, number, number] => [0, alpha, 0, 0];

    const steps = 6;
    const dt = 0.05;
    const totalT = steps * dt;
    const { px, py, J } = marchBackwardRk4WithJacobian(velAt, gradAt, 0.6, 0.4, steps, dt);

    expect(px).toBeCloseTo(0.6 - alpha * 0.4 * totalT, 7);
    expect(py).toBeCloseTo(0.4, 7);
    expect(J[0]).toBeCloseTo(1.0, 7);
    expect(J[1]).toBeCloseTo(-alpha * totalT, 7);
    expect(J[2]).toBeCloseTo(0.0, 7);
    expect(J[3]).toBeCloseTo(1.0, 7);
    expect(J[0] * J[3] - J[1] * J[2]).toBeCloseTo(1.0, 7);
  });

  it('preserves det(T) ≈ 1 and round-trip invertibility on Taylor-Green vortex flow over K = 8 steps', () => {
    const A = 0.55;
    const pi2 = 2 * Math.PI;
    const velAt = (x: number, y: number): [number, number] => [
      A * Math.sin(pi2 * x) * Math.cos(pi2 * y),
      -A * Math.cos(pi2 * x) * Math.sin(pi2 * y),
    ];
    const gradAt = (x: number, y: number): [number, number, number, number] => [
      A * pi2 * Math.cos(pi2 * x) * Math.cos(pi2 * y),
      -A * pi2 * Math.sin(pi2 * x) * Math.sin(pi2 * y),
      A * pi2 * Math.sin(pi2 * x) * Math.sin(pi2 * y),
      -A * pi2 * Math.cos(pi2 * x) * Math.cos(pi2 * y),
    ];

    const steps = 8;
    const dt = 1 / 60;
    const x0 = 0.31;
    const y0 = 0.67;

    // Forward march (+dt) then backward march (-dt) must return to (x0, y0)
    const fwd = marchBackwardRk4WithJacobian(
      (x, y) => {
        const [u, v] = velAt(x, y);
        return [-u, -v];
      },
      (x, y) => {
        const [g0, g1, g2, g3] = gradAt(x, y);
        return [-g0, -g1, -g2, -g3];
      },
      x0,
      y0,
      steps,
      dt,
    );
    const back = marchBackwardRk4WithJacobian(velAt, gradAt, fwd.px, fwd.py, steps, dt);
    const det = back.J[0] * back.J[3] - back.J[1] * back.J[2];

    expect(Math.abs(det - 1.0)).toBeLessThan(1e-4);
    expect(Math.hypot(back.px - x0, back.py - y0)).toBeLessThan(1e-6);
  });
});

describe('Per-tile local reinitialization dependency closure', () => {
  it('reinitializes distorted eddy tiles and referencing tiles while leaving calm outer tiles untouched', () => {
    // 4x4 grid of tiles (16 tiles total); center 2x2 eddy tiles = {5, 6, 9, 10}
    const numTiles = 16;
    const initialDirty = new Uint8Array(numTiles);
    initialDirty[5] = 1; // Only tile 5 crosses distortion threshold

    // In the center eddy, tiles {5, 6, 9, 10} cycle into each other; outer 12 tiles map only to themselves
    const psiRefs = new Int32Array(numTiles);
    for (let t = 0; t < numTiles; t++) psiRefs[t] = t;
    psiRefs[6] = 5;
    psiRefs[10] = 6;
    psiRefs[9] = 10;
    psiRefs[5] = 9;

    const result = propagateLocalReinitTiles(initialDirty, psiRefs);

    // Every eddy tile that (transitively) reads from tile 5 must be marked dirty so dyeInit is never corrupted
    expect(result[5]).toBe(1);
    expect(result[6]).toBe(1);
    expect(result[9]).toBe(1);
    expect(result[10]).toBe(1);

    // All 12 calm outer tiles must remain untouched (zero reinit blur)
    const dirtyCount = result.reduce((acc, v) => acc + v, 0);
    expect(dirtyCount).toBe(4);
    for (const calm of [0, 1, 2, 3, 4, 7, 8, 11, 12, 13, 14, 15]) {
      expect(result[calm]).toBe(0);
    }

    // Invariant: NO untouched tile references a dirty tile
    for (let t = 0; t < numTiles; t++) {
      if (result[t] === 0) {
        expect(result[psiRefs[t]]).toBe(0);
      }
    }
  });
});
