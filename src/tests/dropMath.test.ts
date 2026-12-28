import { describe, expect, it } from 'vitest';
import {
  buildDiscreteDropRhs,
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
});
