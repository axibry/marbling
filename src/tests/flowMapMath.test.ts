import { describe, expect, it } from 'vitest';
import {
  buildOutflowWeberGauge,
  catmullRomWeights,
  covectorPullback,
  dongKarniadakisOutflowPressure,
  filterOutflowPressure5Pt,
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

describe('Open-outflow Weber gauge & Dong-Karniadakis backflow stabilization', () => {
  it('cancels an arbitrary discrete Weber gauge -grad(varphi) identically across all outflow BC combinations', () => {
    const n = 16;
    const solid = new Float32Array(n * n);
    // Arbitrary smooth + non-zero-mean discrete Weber potential varphi[i, j]
    const varphi = new Float32Array(n * n);
    for (let j = 0; j < n; j++) {
      for (let i = 0; i < n; i++) {
        const x = (i + 0.5) / n;
        const y = (j + 0.5) / n;
        varphi[j * n + i] =
          1.7 + 0.9 * Math.sin(2 * Math.PI * y) * (0.4 + x) + 0.45 * Math.cos(2 * Math.PI * x);
      }
    }

    const cases: Array<['periodic' | 'walled' | 'inflow', 'periodic' | 'walled' | 'inflow']> = [
      ['inflow', 'walled'],
      ['inflow', 'periodic'],
      ['walled', 'inflow'],
      ['periodic', 'inflow'],
      ['inflow', 'inflow'],
    ];

    for (const [bcX, bcY] of cases) {
      const uTrue = new Float32Array((n + 1) * n);
      const vTrue = new Float32Array(n * (n + 1));
      uTrue.fill(bcX === 'inflow' ? 1.0 : 0.0);
      vTrue.fill(bcY === 'inflow' ? 1.0 : 0.0);

      // Construct covector field m = u_true - grad_MAC(varphi) on interior/periodic faces, and u_SL = u_true on outflow faces
      const mU = new Float32Array(uTrue);
      const mV = new Float32Array(vTrue);
      for (let j = 0; j < n; j++) {
        for (let i = 0; i < n; i++) {
          if (i === 0) {
            if (bcX === 'periodic') {
              mU[j * (n + 1) + 0] = uTrue[j * (n + 1) + 0] - (varphi[j * n + 0] - varphi[j * n + (n - 1)]);
            }
          } else {
            mU[j * (n + 1) + i] = uTrue[j * (n + 1) + i] - (varphi[j * n + i] - varphi[j * n + (i - 1)]);
          }
        }
        if (bcX === 'periodic') mU[j * (n + 1) + n] = mU[j * (n + 1) + 0];
      }
      for (let j = 0; j < n; j++) {
        for (let i = 0; i < n; i++) {
          if (j === 0) {
            if (bcY === 'periodic') {
              mV[0 * n + i] = vTrue[0 * n + i] - (varphi[0 * n + i] - varphi[(n - 1) * n + i]);
            }
          } else {
            mV[j * n + i] = vTrue[j * n + i] - (varphi[j * n + i] - varphi[(j - 1) * n + i]);
          }
        }
      }
      if (bcY === 'periodic') {
        for (let i = 0; i < n; i++) mV[n * n + i] = mV[i];
      }

      const uSlTop = new Float32Array(n);
      const vSlRight = new Float32Array(n);
      for (let k = 0; k < n; k++) {
        uSlTop[k] = uTrue[(n - 1) * (n + 1) + k];
        vSlRight[k] = vTrue[k * n + (n - 1)];
      }

      const { pOutX, pOutY } = buildOutflowWeberGauge(
        n,
        bcX,
        bcY,
        mU,
        mV,
        uSlTop,
        vSlRight,
        solid,
      );

      // Exact solution must be phi[i, j] = -varphi[i, j] + C
      const C =
        bcX === 'inflow'
          ? pOutX[0] + varphi[0 * n + (n - 1)]
          : pOutY[0] + varphi[(n - 1) * n + 0];
      const phi = new Float32Array(n * n);
      for (let idx = 0; idx < n * n; idx++) phi[idx] = -varphi[idx] + C;

      // Verify (A phi)[i, j] == (-div(m) + pOut)[i, j] at EVERY cell including outflow edges and double corner
      let maxResidual = 0;
      for (let j = 0; j < n; j++) {
        for (let i = 0; i < n; i++) {
          const pc = phi[j * n + i];
          let aPhi = 0;
          if (i > 0) aPhi += pc - phi[j * n + (i - 1)];
          else if (bcX === 'periodic') aPhi += pc - phi[j * n + (n - 1)];
          if (i + 1 < n) aPhi += pc - phi[j * n + (i + 1)];
          else if (bcX === 'periodic') aPhi += pc - phi[j * n + 0];
          else if (bcX === 'inflow') aPhi += pc;
          if (j > 0) aPhi += pc - phi[(j - 1) * n + i];
          else if (bcY === 'periodic') aPhi += pc - phi[(n - 1) * n + i];
          if (j + 1 < n) aPhi += pc - phi[(j + 1) * n + i];
          else if (bcY === 'periodic') aPhi += pc - phi[0 * n + i];
          else if (bcY === 'inflow') aPhi += pc;

          const dCell =
            mU[j * (n + 1) + (i + 1)] -
            mU[j * (n + 1) + i] +
            (mV[(j + 1) * n + i] - mV[j * n + i]);
          let rhs = -dCell;
          if (bcX === 'inflow' && i + 1 === n) rhs += pOutX[j];
          if (bcY === 'inflow' && j + 1 === n) rhs += pOutY[i];

          maxResidual = Math.max(maxResidual, Math.abs(aPhi - rhs));
        }
      }
      expect(maxResidual).toBeLessThan(1e-5);

      // Verify projected velocity m - grad(phi) recovers exact u_true on every face including outflow faces
      let maxVelErr = 0;
      for (let j = 0; j < n; j++) {
        if (bcX === 'inflow') {
          const uOutProj = mU[j * (n + 1) + n] - (pOutX[j] - phi[j * n + (n - 1)]);
          maxVelErr = Math.max(maxVelErr, Math.abs(uOutProj - uTrue[j * (n + 1) + n]));
        }
        for (let i = 1; i < n; i++) {
          const uProj = mU[j * (n + 1) + i] - (phi[j * n + i] - phi[j * n + (i - 1)]);
          maxVelErr = Math.max(maxVelErr, Math.abs(uProj - uTrue[j * (n + 1) + i]));
        }
      }
      for (let i = 0; i < n; i++) {
        if (bcY === 'inflow') {
          const vOutProj = mV[n * n + i] - (pOutY[i] - phi[(n - 1) * n + i]);
          maxVelErr = Math.max(maxVelErr, Math.abs(vOutProj - vTrue[n * n + i]));
        }
        for (let j = 1; j < n; j++) {
          const vProj = mV[j * n + i] - (phi[j * n + i] - phi[(j - 1) * n + i]);
          maxVelErr = Math.max(maxVelErr, Math.abs(vProj - vTrue[j * n + i]));
        }
      }
      expect(maxVelErr).toBeLessThan(1e-5);
    }

    // No-outflow ('walled'/'walled') returns exact zeros
    const noOut = buildOutflowWeberGauge(
      n,
      'walled',
      'walled',
      new Float32Array((n + 1) * n),
      new Float32Array(n * (n + 1)),
      new Float32Array(n),
      new Float32Array(n),
      solid,
    );
    expect(noOut.pOutX.every((v) => v === 0)).toBe(true);
    expect(noOut.pOutY.every((v) => v === 0)).toBe(true);
  });

  it('recovers exact Weber gauge across the periodic seam when an obstacle touches a periodic outflow edge and closes unobstructed periodic drift', () => {
    const n = 16;
    const varphi = new Float32Array(n * n);
    for (let j = 0; j < n; j++) {
      for (let i = 0; i < n; i++) {
        // Non-symmetric periodic potential across y with genuine jump across obstacle cells j = 6..8
        const ang = (2 * Math.PI * (j + 0.5)) / n;
        varphi[j * n + i] = 1.2 * Math.sin(ang) + 0.65 * Math.cos(2 * ang + 0.4);
      }
    }

    // Case 1: Obstacle touching right outflow edge at j = 6..8 under bcX = 'inflow', bcY = 'periodic'
    const solidX = new Float32Array(n * n);
    for (const jObs of [6, 7, 8]) solidX[jObs * n + (n - 1)] = 1;
    const mU = new Float32Array((n + 1) * n);
    const mV = new Float32Array(n * (n + 1));
    const uSlTop = new Float32Array(n);
    const vSlRight = new Float32Array(n);
    for (let j = 0; j < n; j++) {
      const jm = j === 0 ? n - 1 : j - 1;
      if (solidX[jm * n + (n - 1)] < 0.5 && solidX[j * n + (n - 1)] < 0.5) {
        mV[j * n + (n - 1)] = -(varphi[j * n + (n - 1)] - varphi[jm * n + (n - 1)]);
      }
    }
    const { pOutX } = buildOutflowWeberGauge(n, 'inflow', 'periodic', mU, mV, uSlTop, vSlRight, solidX);
    // Every open cell (including across seam j = 15 <-> 0) must match -varphi[n-1, j] + C exactly
    const cX = pOutX[0] + varphi[0 * n + (n - 1)];
    for (let j = 0; j < n; j++) {
      if (solidX[j * n + (n - 1)] < 0.5) {
        expect(pOutX[j]).toBeCloseTo(-varphi[j * n + (n - 1)] + cX, 5);
      } else {
        expect(pOutX[j]).toBe(0);
      }
    }

    // Case 2: Symmetric check for obstacle touching top outflow edge at i = 6..8 under bcX = 'periodic', bcY = 'inflow'
    const solidY = new Float32Array(n * n);
    for (const iObs of [6, 7, 8]) solidY[(n - 1) * n + iObs] = 1;
    const mUY = new Float32Array((n + 1) * n);
    const mVY = new Float32Array(n * (n + 1));
    for (let i = 0; i < n; i++) {
      const im = i === 0 ? n - 1 : i - 1;
      if (solidY[(n - 1) * n + im] < 0.5 && solidY[(n - 1) * n + i] < 0.5) {
        const angI = (2 * Math.PI * (i + 0.5)) / n;
        const angIm = (2 * Math.PI * (im + 0.5)) / n;
        const pI = 1.1 * Math.cos(angI) - 0.5 * Math.sin(2 * angI);
        const pIm = 1.1 * Math.cos(angIm) - 0.5 * Math.sin(2 * angIm);
        mUY[(n - 1) * (n + 1) + i] = -(pI - pIm);
      }
    }
    const { pOutY } = buildOutflowWeberGauge(n, 'periodic', 'inflow', mUY, mVY, uSlTop, vSlRight, solidY);
    const pAt = (i: number) => {
      const ang = (2 * Math.PI * (i + 0.5)) / n;
      return 1.1 * Math.cos(ang) - 0.5 * Math.sin(2 * ang);
    };
    const cY = pOutY[0] + pAt(0);
    for (let i = 0; i < n; i++) {
      if (solidY[(n - 1) * n + i] < 0.5) {
        expect(pOutY[i]).toBeCloseTo(-pAt(i) + cY, 5);
      } else {
        expect(pOutY[i]).toBe(0);
      }
    }

    // Case 3: Unobstructed periodic circle with uniform small discretization drift closes with zero seam jump
    const emptySolid = new Float32Array(n * n);
    const mVDrift = new Float32Array(n * (n + 1));
    const drift = 0.03;
    for (let j = 0; j < n; j++) {
      const jm = j === 0 ? n - 1 : j - 1;
      mVDrift[j * n + (n - 1)] = -(varphi[j * n + (n - 1)] - varphi[jm * n + (n - 1)]) + drift;
    }
    const { pOutX: closed } = buildOutflowWeberGauge(
      n,
      'inflow',
      'periodic',
      mU,
      mVDrift,
      uSlTop,
      vSlRight,
      emptySolid,
    );
    const cClosed = closed[0] + varphi[0 * n + (n - 1)];
    for (let j = 0; j < n; j++) {
      expect(closed[j]).toBeCloseTo(-varphi[j * n + (n - 1)] + cClosed, 5);
    }

    // Case 4: inflow/walled with corner obstacle at j = 0..2 (single open arc j = 3..15)
    const solidWallCorner = new Float32Array(n * n);
    for (const jObs of [0, 1, 2]) solidWallCorner[jObs * n + (n - 1)] = 1;
    const mVWall = new Float32Array(n * (n + 1));
    for (let j = 1; j < n; j++) {
      if (solidWallCorner[(j - 1) * n + (n - 1)] < 0.5 && solidWallCorner[j * n + (n - 1)] < 0.5) {
        mVWall[j * n + (n - 1)] = -(varphi[j * n + (n - 1)] - varphi[(j - 1) * n + (n - 1)]);
      }
    }
    const { pOutX: pWallCorner } = buildOutflowWeberGauge(
      n,
      'inflow',
      'walled',
      mU,
      mVWall,
      uSlTop,
      vSlRight,
      solidWallCorner,
    );
    const cWall = pWallCorner[3] + varphi[3 * n + (n - 1)];
    for (let j = 0; j < n; j++) {
      if (solidWallCorner[j * n + (n - 1)] < 0.5) {
        expect(pWallCorner[j]).toBeCloseTo(-varphi[j * n + (n - 1)] + cWall, 5);
      } else {
        expect(pWallCorner[j]).toBe(0);
      }
    }

    // Case 5: inflow/periodic with seam-wrapping obstacle at j = 0, 1, n-2, n-1
    const solidSeam = new Float32Array(n * n);
    for (const jObs of [0, 1, n - 2, n - 1]) solidSeam[jObs * n + (n - 1)] = 1;
    const mVSeam = new Float32Array(n * (n + 1));
    for (let j = 0; j < n; j++) {
      const jm = j === 0 ? n - 1 : j - 1;
      if (solidSeam[jm * n + (n - 1)] < 0.5 && solidSeam[j * n + (n - 1)] < 0.5) {
        mVSeam[j * n + (n - 1)] = -(varphi[j * n + (n - 1)] - varphi[jm * n + (n - 1)]);
      }
    }
    const { pOutX: pSeam } = buildOutflowWeberGauge(
      n,
      'inflow',
      'periodic',
      mU,
      mVSeam,
      uSlTop,
      vSlRight,
      solidSeam,
    );
    const cSeam = pSeam[2] + varphi[2 * n + (n - 1)];
    for (let j = 0; j < n; j++) {
      if (solidSeam[j * n + (n - 1)] < 0.5) {
        expect(pSeam[j]).toBeCloseTo(-varphi[j * n + (n - 1)] + cSeam, 5);
      } else {
        expect(pSeam[j]).toBe(0);
      }
    }

    // Case 6: inflow/inflow with obstacles touching free ends of the L-chain (n-1, 0) and (0, n-1)
    const solidDbl = new Float32Array(n * n);
    solidDbl[0 * n + (n - 1)] = 1;
    solidDbl[(n - 1) * n + 0] = 1;
    const phi2d = new Float32Array(n * n);
    for (let j = 0; j < n; j++) {
      for (let i = 0; i < n; i++) {
        phi2d[j * n + i] = Math.sin((2 * Math.PI * (i + 0.5)) / n) + 0.8 * Math.cos((2 * Math.PI * (j + 0.5)) / n);
      }
    }
    const mUDbl = new Float32Array((n + 1) * n);
    const mVDbl = new Float32Array(n * (n + 1));
    for (let j = 1; j < n; j++) {
      if (solidDbl[(j - 1) * n + (n - 1)] < 0.5 && solidDbl[j * n + (n - 1)] < 0.5) {
        mVDbl[j * n + (n - 1)] = -(phi2d[j * n + (n - 1)] - phi2d[(j - 1) * n + (n - 1)]);
      }
    }
    for (let i = 1; i < n; i++) {
      if (solidDbl[(n - 1) * n + (i - 1)] < 0.5 && solidDbl[(n - 1) * n + i] < 0.5) {
        mUDbl[(n - 1) * (n + 1) + i] = -(phi2d[(n - 1) * n + i] - phi2d[(n - 1) * n + (i - 1)]);
      }
    }
    const { pOutX: pDblX, pOutY: pDblY } = buildOutflowWeberGauge(
      n,
      'inflow',
      'inflow',
      mUDbl,
      mVDbl,
      uSlTop,
      vSlRight,
      solidDbl,
    );
    const cDbl = pDblX[n - 1] + phi2d[(n - 1) * n + (n - 1)];
    for (let k = 0; k < n; k++) {
      if (solidDbl[k * n + (n - 1)] < 0.5) {
        expect(pDblX[k]).toBeCloseTo(-phi2d[k * n + (n - 1)] + cDbl, 5);
      } else {
        expect(pDblX[k]).toBe(0);
      }
      if (solidDbl[(n - 1) * n + k] < 0.5) {
        expect(pDblY[k]).toBeCloseTo(-phi2d[(n - 1) * n + k] + cDbl, 5);
      } else {
        expect(pDblY[k]).toBe(0);
      }
    }
  });

  it('matches exact Dong-Karniadakis energy cancellation on backflow, handles inflowSpeed <= 0 and overflow, and filters without bridging solids', () => {
    const n = 128;
    const dt = 1 / 60;
    const inflow = 0.95;

    // Normal outflow (u_n >= 0.8): vanishes cleanly so laminar channel flow is unperturbed
    const pNormal = dongKarniadakisOutflowPressure(0.95, 0.2, n, dt, inflow);
    expect(Math.abs(pNormal)).toBeLessThan(1e-5);

    // Zero normal velocity (u_n = 0): exact half-weight transition theta0 = 0.5
    const pZeroN = dongKarniadakisOutflowPressure(0.0, 1.0, n, dt, inflow);
    expect(pZeroN).toBeCloseTo(-0.25 * (n * dt) * 1.0, 6);

    // Strong backflow (u_n = -0.8, v_t = 1.0): approaches exact -0.5 * (N * dt) * |u|^2
    const un = -0.8;
    const vt = 1.0;
    const pBack = dongKarniadakisOutflowPressure(un, vt, n, dt, inflow);
    const exactDk = -0.5 * (n * dt) * (un * un + vt * vt);
    expect(pBack).toBeLessThan(0);
    expect(pBack).toBeCloseTo(exactDk, 3);

    // Safe for zero and negative inflowSpeed (uRef floored at 0.25)
    for (const badInflow of [0, -1.2]) {
      const pZero = dongKarniadakisOutflowPressure(-0.6, 0.4, n, dt, badInflow);
      expect(Number.isFinite(pZero)).toBe(true);
      expect(pZero).toBeLessThan(0);
    }

    // inflowSpeed > 1.0 scales cap as 9 * uRef^2
    const pFastInflow = dongKarniadakisOutflowPressure(-10, 0, n, dt, 2.0);
    expect(pFastInflow).toBeCloseTo(-0.5 * (n * dt) * (9 * 4.0), 3);

    // High-speed safety cap prevents quadratic overflow far above normal speeds (including extreme finite values)
    const pHuge = dongKarniadakisOutflowPressure(-100, 100, n, dt, inflow);
    expect(Number.isFinite(pHuge)).toBe(true);
    expect(Math.abs(pHuge)).toBeLessThanOrEqual(0.5 * (n * dt) * 9.0 + 1e-6);

    const pExtreme = dongKarniadakisOutflowPressure(-1e25, 1e25, n, dt, 1e25);
    expect(Number.isFinite(pExtreme)).toBe(true);
    expect(pExtreme).toBeLessThan(0);

    // 5-point binomial filter annihilates alternating Nyquist checkerboard (-1)^k identically
    const nyquist = new Float32Array(32);
    const open = new Uint8Array(32).fill(1);
    for (let k = 0; k < 32; k++) nyquist[k] = k % 2 === 0 ? 1.0 : -1.0;
    const filtered = filterOutflowPressure5Pt(nyquist, open, true);
    for (let k = 0; k < 32; k++) {
      expect(Math.abs(filtered[k])).toBeLessThan(1e-6);
    }

    // Non-periodic filter clamps endpoints and never bridges across a 1-cell solid barrier
    const rawBarrier = new Float32Array([0, 0, 0, -100, 0, -5, -5, -5]);
    const openBarrier = new Uint8Array([1, 1, 1, 1, 0, 1, 1, 1]);
    const filteredBarrier = filterOutflowPressure5Pt(rawBarrier, openBarrier, false);
    // Cell 5 sits immediately after solid cell 4; cell 3 (-100) must NOT leak across solid cell 4 into cell 5!
    expect(filteredBarrier[5]).toBeCloseTo(-5, 6);
  });
});

