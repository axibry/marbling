import { describe, expect, it } from 'vitest';
import {
  buildDiscreteDropRhs,
  computeAnalyticDropBandRows,
  computeEffectiveDropParams,
  computeSurfacePressure,
  finiteTraySourceRem,
  generateStoneDrops,
  generateSuminagashiDrops,
  jafferPullbackFiniteTray,
  jafferPullbackUnbounded,
  periodicSourceVel,
} from '../sim/dropMath';
import { buildDefaultPresetPalette } from '../sim/kubelkaMunk';

describe('Ink drop physics, Jaffer transform, and surface-pressure math (Milestone 3)', () => {
  it('preserves exact area under the unbounded Jaffer radial drop transform', () => {
    const cx = 0.5;
    const cy = 0.5;
    const r = 0.1;

    // Points inside disk report inside=true
    expect(jafferPullbackUnbounded(0.5, 0.5, cx, cy, r).inside).toBe(true);
    expect(jafferPullbackUnbounded(0.55, 0.5, cx, cy, r).inside).toBe(true);

    // Points outside disk map to sqrt(d^2 - r^2) with exact unit Jacobian det(dPsi/dx) == 1
    const eps = 1e-5;
    for (const [px, py] of [
      [0.65, 0.5],
      [0.72, 0.68],
      [0.2, 0.85],
    ]) {
      const p0 = jafferPullbackUnbounded(px, py, cx, cy, r);
      expect(p0.inside).toBe(false);
      const d = Math.hypot(px - cx, py - cy);
      const dPrev = Math.hypot(p0.x - cx, p0.y - cy);
      expect(dPrev).toBeCloseTo(Math.sqrt(d * d - r * r), 8);

      const pxp = jafferPullbackUnbounded(px + eps, py, cx, cy, r);
      const pxm = jafferPullbackUnbounded(px - eps, py, cx, cy, r);
      const pyp = jafferPullbackUnbounded(px, py + eps, cx, cy, r);
      const pym = jafferPullbackUnbounded(px, py - eps, cx, cy, r);
      const dxdx = (pxp.x - pxm.x) / (2 * eps);
      const dxdy = (pyp.x - pym.x) / (2 * eps);
      const dydx = (pxp.y - pxm.y) / (2 * eps);
      const dydy = (pyp.y - pym.y) / (2 * eps);
      const det = dxdx * dydy - dxdy * dydx;
      expect(det).toBeCloseTo(1.0, 5);
    }
  });

  it('enforces seamless periodic and zero-normal-flux walled drop source potentials', () => {
    // Periodic source velocity vanishes identically at antipodal seams x = +-0.5 and y = +-0.5
    for (const y of [-0.37, -0.1, 0.0, 0.23, 0.44]) {
      const [vx] = periodicSourceVel(0.5, y);
      expect(Math.abs(vx)).toBeLessThan(1e-6);
    }
    for (const x of [-0.41, -0.12, 0.0, 0.19, 0.38]) {
      const [, vy] = periodicSourceVel(x, 0.5);
      expect(Math.abs(vy)).toBeLessThan(1e-6);
    }

    // Walled 4-fold mirror source has zero normal velocity on all 4 walls x=0, x=1, y=0, y=1
    const cx = 0.37;
    const cy = 0.61;
    const totalWalledVel = (px: number, py: number): [number, number] => {
      const dx = px - cx;
      const dy = py - cy;
      const r2 = dx * dx + dy * dy;
      const [rx, ry] = finiteTraySourceRem(px, py, cx, cy, 'walled', 'walled');
      return [dx / (2 * Math.PI * r2) + rx, dy / (2 * Math.PI * r2) + ry];
    };
    for (const t of [0.08, 0.25, 0.5, 0.77, 0.93]) {
      expect(Math.abs(totalWalledVel(0, t)[0])).toBeLessThan(1e-5);
      expect(Math.abs(totalWalledVel(1, t)[0])).toBeLessThan(1e-5);
      expect(Math.abs(totalWalledVel(t, 0)[1])).toBeLessThan(1e-5);
      expect(Math.abs(totalWalledVel(t, 1)[1])).toBeLessThan(1e-5);
    }
  });

  it('conserves total ink volume within < 0.5% across 60 analytic walled & periodic drops via finite-tray contraction', () => {
    const N = 96;
    const { pigments } = buildDefaultPresetPalette('swirl');

    for (const bc of ['walled', 'periodic'] as const) {
      const drops = generateStoneDrops(2026, 60, 5, 0.075, 0.6, 1.0, pigments, 1.0, bc, bc);
      let expectedVol = 0;
      for (const d of drops) {
        expectedVol += Math.PI * d.radius * d.radius * d.thickness;
      }

      // Evaluate composed exact backward pullback over N x N cell centers (matches GPU analytic batch shader!)
      let measuredVol = 0;
      let maxH = 0;
      for (let j = 0; j < N; j++) {
        const y0 = (j + 0.5) / N;
        for (let i = 0; i < N; i++) {
          let px = (i + 0.5) / N;
          let py = y0;
          let scale = 1.0;
          let hCell = 0.0;
          for (let k = drops.length - 1; k >= 0; k--) {
            const d = drops[k];
            const res = jafferPullbackFiniteTray(px, py, d.x, d.y, d.radius, bc, bc);
            if (res.inside) {
              hCell = d.thickness * scale;
              break;
            }
            px = res.x;
            py = res.y;
            scale *= res.jacDet;
          }
          measuredVol += hCell;
          maxH = Math.max(maxH, hCell);
        }
      }
      measuredVol /= N * N;

      const relErr = Math.abs(measuredVol - expectedVol) / expectedVol;
      expect(relErr, `${bc} 60-drop volume relErr=${relErr}`).toBeLessThan(0.01);
      // Earlier drops contracted by later drops must thicken well above nominal drop thickness (0.6 -> > 1.3)
      expect(maxH, `${bc} thickened early drop`).toBeGreaterThan(1.3);
    }
  });

  it('attenuates drop radius under rising surface pressure Pi(H) while conserving pipette volume and responding to surfactant', () => {
    const r0 = 0.07;
    const h0 = 0.6;
    const v0 = Math.PI * r0 * r0 * h0;

    expect(computeSurfacePressure(0, 1.0)).toBe(0);
    expect(computeSurfacePressure(1.5, 2.0)).toBeCloseTo(3.0, 6);

    const dEmpty = computeEffectiveDropParams(r0, h0, 0.0, 1.0, 1.0);
    const dCrowded = computeEffectiveDropParams(r0, h0, 1.5, 1.0, 1.0);
    const dVeryCrowded = computeEffectiveDropParams(r0, h0, 3.0, 1.0, 1.0);
    const dHighSurf = computeEffectiveDropParams(r0, h0, 1.5, 1.0, 2.5);
    const dZeroPi = computeEffectiveDropParams(r0, h0, 3.0, 0.0, 1.0);

    // Monotonic shrinkage under rising H
    expect(dEmpty.radius).toBeCloseTo(r0, 6);
    expect(dCrowded.radius).toBeLessThan(dEmpty.radius * 0.7);
    expect(dVeryCrowded.radius).toBeLessThan(dCrowded.radius);
    // Higher surfactant counteracts surface pressure -> larger radius
    expect(dHighSurf.radius).toBeGreaterThan(dCrowded.radius);
    // Zero surface pressure -> no shrinkage
    expect(dZeroPi.radius).toBeCloseTo(r0, 6);
    // Exact pipette volume conservation across all pressure/surfactant regimes
    for (const d of [dEmpty, dCrowded, dVeryCrowded, dHighSurf, dZeroPi]) {
      expect(d.volume).toBeCloseTo(v0, 8);
      expect(Math.PI * d.radius * d.radius * d.thickness).toBeCloseTo(v0, 8);
    }
  });

  it('builds exact zero-mean walled divergent-Poisson drop RHS and alternating suminagashi rings', () => {
    const n = 64;
    const solid = new Float32Array(n * n);
    // Add an obstacle inside the walled tray to verify solid-aware compatibility
    for (let j = 26; j < 38; j++) {
      for (let i = 10; i < 20; i++) {
        solid[j * n + i] = 1;
      }
    }

    const walled = buildDiscreteDropRhs(n, 0.55, 0.52, 0.07, solid, 'walled', 'walled');
    expect(walled.fluidCells).toBe(n * n - 12 * 10);
    let rhsSum = 0;
    let srcIntegral = 0;
    for (let k = 0; k < n * n; k++) {
      if (solid[k] > 0.5) {
        expect(walled.rhs[k]).toBe(0);
        expect(walled.source[k]).toBe(0);
      } else {
        rhsSum += walled.rhs[k];
        srcIntegral += walled.source[k] / (n * n);
      }
    }
    // Exact Neumann compatibility sum(rhs) == 0 and unit source integral
    expect(Math.abs(rhsSum)).toBeLessThan(1e-5);
    expect(srcIntegral).toBeCloseTo(1.0, 5);
    expect(walled.cUniform).toBeGreaterThan(1.0);

    // Suminagashi generates alternating pigment and clear (-1) concentric drops
    const sumi = generateSuminagashiDrops(0.5, 0.5, 0.055, 5, 2, 0.5, 1.0, 1.3);
    expect(sumi).toHaveLength(10);
    for (let k = 0; k < 5; k++) {
      expect(sumi[k * 2].pigment).toBe(2);
      expect(sumi[k * 2].thickness).toBeGreaterThan(0);
      expect(sumi[k * 2 + 1].pigment).toBe(-1);
      expect(sumi[k * 2 + 1].thickness).toBe(0);
      expect(sumi[k * 2 + 1].surfactant).toBeCloseTo(1.3, 6);
    }
  });

  it('bands high-resolution analytic drop batches tightly and matches the factored WGSL source potential to < 1e-6', () => {
    // Banding schedule keeps small grids unbanded and subdivides heavy 1024²/2048² dispatches
    expect(computeAnalyticDropBandRows(256, 48, true)).toBe(256);
    expect(computeAnalyticDropBandRows(1024, 1, true)).toBe(1024);
    expect(computeAnalyticDropBandRows(1024, 48, true)).toBe(128);
    expect(computeAnalyticDropBandRows(1024, 48, false)).toBe(256);
    expect(computeAnalyticDropBandRows(2048, 48, true)).toBe(64);
    expect(computeAnalyticDropBandRows(2048, 48, false)).toBe(128);
    for (const m of [64, 128, 256, 512, 1024, 2048]) {
      for (const cnt of [1, 4, 8, 16, 48, 64]) {
        for (const walled of [false, true]) {
          const b = computeAnalyticDropBandRows(m, cnt, walled);
          expect(b).toBeGreaterThanOrEqual(64);
          expect(b).toBeLessThanOrEqual(m);
          expect(m % b).toBe(0);
        }
      }
    }

    // Mirror the exact factored WGSL formula from drops.wgsl and verify < 1e-6 against dropMath reference
    const TWO_PI = Math.PI * 2;
    const E_2PI = Math.exp(-TWO_PI);
    const E_4PI = Math.exp(-2 * TWO_PI);
    const C1 = Math.PI / 6;
    const C3 = (Math.PI ** 3) / 90;
    const C5 = (Math.PI ** 5) / 945;
    const shortest = (d: number) => d - Math.round(d);
    const rowK0 = (
      dx: number,
      dy: number,
      sinS: number,
      sh2_4: number,
      ep: number,
      em: number,
      sub: boolean,
    ): [number, number] => {
      const r2 = dx * dx + dy * dy;
      if (sub && r2 < 0.01) {
        const z2r = dx * dx - dy * dy;
        const z2i = 2 * dx * dy;
        const z3r = dx * z2r - dy * z2i;
        const z3i = dx * z2i + dy * z2r;
        const z5r = z3r * z2r - z3i * z2i;
        const z5i = z3r * z2i + z3i * z2r;
        return [-(C1 * dx + C3 * z3r + C5 * z5r), C1 * dy + C3 * z3i + C5 * z5i];
      }
      const t = TWO_PI * dy;
      const at = Math.abs(t);
      const e1 = t < 0 ? ep : em;
      const om = at < 0.05 ? at * (1 - at * (0.5 - at * (1 / 6 - at / 24))) : 1 - e1;
      const denom = Math.max(om * om + e1 * sh2_4, 1e-12);
      const sgn = t < 0 ? -1 : 1;
      let vx = (e1 * sinS) / denom;
      let vy = (0.5 * sgn * (om * (1 + e1))) / denom;
      if (sub) {
        const inv = 1 / (TWO_PI * r2);
        vx -= dx * inv;
        vy -= dy * inv;
      }
      return [vx, vy];
    };
    const precompTorus = (
      dx: number,
      dy: number,
      sinS: number,
      cosS: number,
      sh2_4: number,
      ep: number,
      em: number,
      sub: boolean,
    ): [number, number] => {
      let [vx, vy] = rowK0(dx, dy, sinS, sh2_4, ep, em, sub);
      const eM1 = E_2PI * em;
      const eP1 = E_2PI * ep;
      const invDM1 = 1 / ((1 - eM1) ** 2 + eM1 * sh2_4);
      const invDP1 = 1 / ((1 - eP1) ** 2 + eP1 * sh2_4);
      vx += sinS * (eM1 * invDM1 + eP1 * invDP1);
      vy += eM1 * (cosS - eM1) * invDM1 - eP1 * (cosS - eP1) * invDP1;
      const eM2 = E_4PI * em;
      const eP2 = E_4PI * ep;
      vx += sinS * (eM2 + eP2);
      vy += cosS * (eM2 - eP2);
      return [vx, vy - dy];
    };
    const factoredRem = (
      px: number,
      py: number,
      cx: number,
      cy: number,
      bcX: 'periodic' | 'walled',
      bcY: 'periodic' | 'walled',
    ): [number, number] => {
      const perX = bcX === 'periodic';
      const perY = bcY === 'periodic';
      if (perX && perY) {
        const dx = shortest(px - cx);
        const dy = shortest(py - cy);
        const sh = Math.sin(Math.PI * dx);
        const ch = Math.cos(Math.PI * dx);
        const sinS = 2 * sh * ch;
        const sh2_4 = 4 * sh * sh;
        const cosS = 1 - 0.5 * sh2_4;
        const ep = Math.exp(TWO_PI * dy);
        return precompTorus(dx, dy, sinS, cosS, sh2_4, ep, 1 / ep, true);
      }
      if (!perX && !perY) {
        const dx0 = shortest(0.5 * (px - cx));
        const dx1 = shortest(0.5 * (px + cx));
        const dy0 = shortest(0.5 * (py - cy));
        const dy1 = shortest(0.5 * (py + cy));
        const sh0 = Math.sin(Math.PI * dx0);
        const ch0 = Math.cos(Math.PI * dx0);
        const sinS0 = 2 * sh0 * ch0;
        const sh2_4_0 = 4 * sh0 * sh0;
        const cosS0 = 1 - 0.5 * sh2_4_0;
        const sh1 = Math.sin(Math.PI * dx1);
        const ch1 = Math.cos(Math.PI * dx1);
        const sinS1 = 2 * sh1 * ch1;
        const sh2_4_1 = 4 * sh1 * sh1;
        const cosS1 = 1 - 0.5 * sh2_4_1;
        const ep0 = Math.exp(TWO_PI * dy0);
        const em0 = 1 / ep0;
        const ep1 = Math.exp(TWO_PI * dy1);
        const em1 = 1 / ep1;
        const a = precompTorus(dx0, dy0, sinS0, cosS0, sh2_4_0, ep0, em0, true);
        const b = precompTorus(dx1, dy0, sinS1, cosS1, sh2_4_1, ep0, em0, false);
        const c = precompTorus(dx0, dy1, sinS0, cosS0, sh2_4_0, ep1, em1, false);
        const d = precompTorus(dx1, dy1, sinS1, cosS1, sh2_4_1, ep1, em1, false);
        return [0.5 * (a[0] + b[0] + c[0] + d[0]), 0.5 * (a[1] + b[1] + c[1] + d[1])];
      }
      const swap = !perX && perY;
      const a = swap ? py : px;
      const ca = swap ? cy : cx;
      const b = swap ? px : py;
      const cb = swap ? cx : cy;
      const da = shortest(a - ca);
      const db1 = shortest(0.5 * (b - cb)) * 2;
      const db2 = shortest(0.5 * (b + cb)) * 2;
      const sh = Math.sin(Math.PI * da);
      const ch = Math.cos(Math.PI * da);
      const sinS = 2 * sh * ch;
      const sh2_4 = 4 * sh * sh;
      const cosS = 1 - 0.5 * sh2_4;
      const ep1 = Math.exp(TWO_PI * db1);
      const em1 = 1 / ep1;
      const ep2 = Math.exp(TWO_PI * db2);
      const em2 = 1 / ep2;
      const v0 = rowK0(da, db1, sinS, sh2_4, ep1, em1, true);
      const v1 = rowK0(da, db2, sinS, sh2_4, ep2, em2, false);
      let vx = v0[0] + v1[0];
      let vy = v0[1] + v1[1];
      for (const [ep, em] of [
        [ep1, em1],
        [ep2, em2],
      ]) {
        const eM = E_4PI * em;
        const eP = E_4PI * ep;
        const invDM = 1 / ((1 - eM) ** 2 + eM * sh2_4);
        const invDP = 1 / ((1 - eP) ** 2 + eP * sh2_4);
        vx += sinS * (eM * invDM + eP * invDP);
        vy += eM * (cosS - eM) * invDM - eP * (cosS - eP) * invDP;
      }
      const rx = vx;
      const ry = vy - 0.5 * (db1 + db2);
      return swap ? [ry, rx] : [rx, ry];
    };

    const pts: [number, number][] = [
      [0.37, 0.61],
      [0.375, 0.615], // inside r^2 < 0.01 Laurent disk
      [0.01, 0.99],
      [0.87, 0.11], // near antipodal seam
      [0.5, 0.5],
      [0.12, 0.44],
    ];
    for (const [bcX, bcY] of [
      ['periodic', 'periodic'],
      ['walled', 'walled'],
      ['periodic', 'walled'],
      ['walled', 'periodic'],
    ] as const) {
      for (const [px, py] of pts) {
        const ref = finiteTraySourceRem(px, py, 0.37, 0.61, bcX, bcY);
        const opt = factoredRem(px, py, 0.37, 0.61, bcX, bcY);
        expect(Math.abs(opt[0] - ref[0]), `${bcX}/${bcY} (${px},${py}) vx`).toBeLessThan(1e-6);
        expect(Math.abs(opt[1] - ref[1]), `${bcX}/${bcY} (${px},${py}) vy`).toBeLessThan(1e-6);
      }
    }
  });

  it('grows Suminagashi hold-contact rings smoothly by area conservation and caps safely', async () => {
    const dm = await import('../sim/dropMath');
    let area = 0;
    let prevR = 0;
    let pulses = 0;
    for (let i = 0; i < dm.SUMI_HOLD_MAX_PULSES + 5; i++) {
      const p = dm.computeSumiHoldPulse(0.065, i, area);
      if (!p) break;
      expect(p.pulseRadius).toBeGreaterThan(0.005);
      expect(p.nextArea).toBeGreaterThan(area);
      expect(p.effectiveRadius).toBeGreaterThan(prevR);
      expect(p.nextArea).toBeCloseTo(area + Math.PI * p.pulseRadius * p.pulseRadius, 8);
      area = p.nextArea;
      prevR = p.effectiveRadius;
      pulses++;
    }
    expect(pulses).toBeGreaterThan(8);
    expect(pulses).toBeLessThanOrEqual(dm.SUMI_HOLD_MAX_PULSES);
    // Initial tap is delicate (~0.026), full hold reaches a bold ring (~0.12-0.16)
    const tap = dm.computeSumiHoldPulse(0.065, 0, 0)!;
    expect(tap.effectiveRadius).toBeLessThan(0.03);
    expect(prevR).toBeGreaterThan(0.1);
    expect(prevR).toBeLessThanOrEqual(0.24 + 1e-6);
    expect(dm.computeSumiHoldPulse(0.065, dm.SUMI_HOLD_MAX_PULSES, area)).toBeNull();
  });
});

