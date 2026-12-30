import { describe, expect, it } from 'vitest';
import {
  MIXWELL_CORE_REGULARIZATION,
  MIXWELL_GPU_MAX_NEAR_STROKES,
  MIXWELL_RD1D_CORE_EPS,
  MIXWELL_RGSS_OFFSETS,
  MIXWELL_SUPERSAMPLE_TAPS_9,
  VALID_COMB_PATTERNS,
  buildInteractiveCombPass,
  buildInteractiveCombPolylinePass,
  computeCombStretchBlends,
  computePhysicalCombSubsteps,
  evalCurlNoisePotential,
  evalCurlNoiseVelocity,
  evalMixwellBoundaryVel,
  evalMixwellChainPullback,
  evalMixwellPassPullback,
  evalMixwellSegmentReverseDrift,
  getCombTineOffsets,
  measureMixwellPassCulling,
  mixwellBrushMatrix,
  mixwellRdLine1D,
  mixwellTineInsertionMap,
  mixwellTineRemovalMap,
  mixwellWindowedBrushVel,
  type CombPass,
} from '../sim/combMath';
import {
  MAX_FINITE_COMB_CHAIN_PASSES,
  MAX_FINITE_COMB_CHAIN_STROKES,
  cloneCombChain,
  computeCombBandRows,
} from '../sim/combs';
import { generateCombPattern, poincareGeodesicArc } from '../sim/combPatterns';
import { validateCombPass } from '../sim/validation';

describe('Mixwell cylindrical-tine RDF math', () => {
  it('tine insertion and removal are exact inverses outside the cylinder disk and preserve area', () => {
    const r = 0.04;
    const pts: [number, number][] = [
      [0.01, 0.02],
      [-0.08, 0.05],
      [0.15, -0.11],
      [0.001, -0.002],
    ];
    for (const [x, y] of pts) {
      const [ix, iy] = mixwellTineInsertionMap(x, y, r);
      const R_ins = Math.hypot(ix, iy);
      expect(R_ins).toBeGreaterThan(r);
      const [rx, ry] = mixwellTineRemovalMap(ix, iy, r);
      expect(rx).toBeCloseTo(x, 6);
      expect(ry).toBeCloseTo(y, 6);
    }

    const eps = 1e-6;
    const [x0, y0] = [0.06, -0.04];
    const [ixp, iyp] = mixwellTineInsertionMap(x0 + eps, y0, r);
    const [ixm, iym] = mixwellTineInsertionMap(x0 - eps, y0, r);
    const [jxp, jyp] = mixwellTineInsertionMap(x0, y0 + eps, r);
    const [jxm, jym] = mixwellTineInsertionMap(x0, y0 - eps, r);
    const det =
      ((ixp - ixm) / (2 * eps)) * ((jyp - jym) / (2 * eps)) -
      ((jxp - jxm) / (2 * eps)) * ((iyp - iym) / (2 * eps));
    expect(det).toBeCloseTo(1.0, 5);
  });

  it('infinite-line 1D matched series rdLine1DS is negative, monotonic in distance, and continuous across regimes', () => {
    const r = 0.03;
    const dNear = mixwellRdLine1D(0.01 * r, r);
    const dMid = mixwellRdLine1D(1.5 * r, r);
    const dFar = mixwellRdLine1D(8.0 * r, r);
    expect(dNear).toBeLessThan(dMid);
    expect(dMid).toBeLessThan(dFar);
    expect(dFar).toBeLessThan(0);

    const b1 = 0.8220844420096408 * r;
    const b2 = 6.50416858646776 * r;
    expect(Math.abs(mixwellRdLine1D(b1 - 1e-5, r) - mixwellRdLine1D(b1 + 1e-5, r))).toBeLessThan(1e-4);
    expect(Math.abs(mixwellRdLine1D(b2 - 1e-5, r) - mixwellRdLine1D(b2 + 1e-5, r))).toBeLessThan(1e-5);
  });

  it('Mixwell brush velocity and smooth-core windowed kernel are identically divergence-free', () => {
    const eps = 0.03;
    const h = 1e-6;
    const dx = 0.8;
    const dy = 0.6;

    const [k00, k01, k10, k11] = mixwellBrushMatrix(0, 0, eps);
    expect(k00).toBeCloseTo(1.0, 5);
    expect(k11).toBeCloseTo(1.0, 5);
    expect(Math.abs(k01)).toBeLessThan(1e-6);
    expect(Math.abs(k10)).toBeLessThan(1e-6);

    // Smooth core gives finite C^infinity peak u(0) = (1 - alpha) * d with zero cusp singularity
    const [u0x, u0y] = mixwellWindowedBrushVel(0, 0, dx, dy, eps);
    expect(u0x).toBeCloseTo((1 - MIXWELL_CORE_REGULARIZATION) * dx, 6);
    expect(u0y).toBeCloseTo((1 - MIXWELL_CORE_REGULARIZATION) * dy, 6);

    const testPoints: [number, number][] = [
      [0.0, 0.0], // smooth at the exact origin!
      [0.002, -0.003], // deep inside the regularized core
      [0.01, -0.015],
      [0.04, 0.03],
      [0.12, -0.09], // exact R = 0.5*Rmax boundary circle
      [0.18, 0.14],
      [0.24, -0.10],
    ];
    for (const [vx, vy] of testPoints) {
      const [uxp] = mixwellWindowedBrushVel(vx + h, vy, dx, dy, eps);
      const [uxm] = mixwellWindowedBrushVel(vx - h, vy, dx, dy, eps);
      const [, uyp] = mixwellWindowedBrushVel(vx, vy + h, dx, dy, eps);
      const [, uym] = mixwellWindowedBrushVel(vx, vy - h, dx, dy, eps);
      const div = (uxp - uxm) / (2 * h) + (uyp - uym) / (2 * h);
      expect(Math.abs(div)).toBeLessThan(1e-6);
    }

    const [uOutX, uOutY] = mixwellWindowedBrushVel(0.31, 0.0, dx, dy, eps);
    expect(uOutX).toBe(0);
    expect(uOutY).toBe(0);
  });

  it('finite segment Mixwell RDF pulls backward smoothly, completes thin full-span strokes, preserves area, and avoids detached centerline dots', () => {
    const r = 0.025;
    const ax = 0.25;
    const ay = 0.5;
    const bx = 0.75;
    const by = 0.5;

    const [drx, dry] = evalMixwellSegmentReverseDrift(0.7, 0.5, r, ax, ay, bx, by, 'periodic', 'periodic');
    expect(drx).toBeLessThan(-0.08);
    expect(Math.abs(dry)).toBeLessThan(1e-6);

    // Smooth core (alpha=0.20) produces finite bounded centerline drift (no infinite stagnation spike):
    // ~1.8*r at the stroke endpoint (half-pass) and ~3.6*r at an interior point (full pass),
    // while still completing all the way to t = 0 on long thin strokes (points near stroke start deform cleanly)
    const [thinEndDrx] = evalMixwellSegmentReverseDrift(0.9, 0.5, 0.01, 0.1, 0.5, 0.9, 0.5, 'periodic', 'periodic');
    expect(thinEndDrx).toBeLessThan(-0.014);
    expect(thinEndDrx).toBeGreaterThan(-0.028);
    const [thinMidDrx] = evalMixwellSegmentReverseDrift(0.5, 0.5, 0.01, 0.1, 0.5, 0.9, 0.5, 'periodic', 'periodic');
    expect(thinMidDrx).toBeLessThan(-0.03);
    expect(thinMidDrx).toBeGreaterThan(-0.055);
    const [, brushedStartDry] = evalMixwellSegmentReverseDrift(
      0.5,
      0.95, // crossed near t = 0.05 (end of backward integration)
      0.0035,
      0.5,
      1.0,
      0.5,
      0.0,
      'walled',
      'walled',
    );
    expect(brushedStartDry).toBeGreaterThan(0.01);

    // Exact unsmoothed limit (coreAlpha = 0) still integrates full-span without truncating
    const [cuspDrx] = evalMixwellSegmentReverseDrift(
      0.9,
      0.5,
      0.01,
      0.1,
      0.5,
      0.9,
      0.5,
      'periodic',
      'periodic',
      0,
    );
    expect(cuspDrx).toBeCloseTo(-0.8, 2);

    // Mirror symmetry across stroke axis y = 0.5
    const [dxUp, dyUp] = evalMixwellSegmentReverseDrift(0.55, 0.53, r, ax, ay, bx, by, 'periodic', 'periodic');
    const [dxDn, dyDn] = evalMixwellSegmentReverseDrift(0.55, 0.47, r, ax, ay, bx, by, 'periodic', 'periodic');
    expect(dxUp).toBeCloseTo(dxDn, 5);
    expect(dyUp).toBeCloseTo(-dyDn, 5);

    // Area preservation: det(J) ≈ 1 (including directly on the stroke centerline!)
    const h = 1e-4;
    const probes: [number, number][] = [
      [0.5, 0.5], // right on centerline — smooth core keeps det(J) === 1 here too
      [0.5, 0.54],
      [0.62, 0.45],
      [0.35, 0.58],
      [0.72, 0.56],
    ];
    for (const [px, py] of probes) {
      const [rxp, ryp] = evalMixwellSegmentReverseDrift(px + h, py, r, ax, ay, bx, by, 'periodic', 'periodic');
      const [rxm, rym] = evalMixwellSegmentReverseDrift(px - h, py, r, ax, ay, bx, by, 'periodic', 'periodic');
      const [qxp, qyp] = evalMixwellSegmentReverseDrift(px, py + h, r, ax, ay, bx, by, 'periodic', 'periodic');
      const [qxm, qym] = evalMixwellSegmentReverseDrift(px, py - h, r, ax, ay, bx, by, 'periodic', 'periodic');
      const dxdx = 1 + (rxp - rxm) / (2 * h);
      const dydx = (ryp - rym) / (2 * h);
      const dxdy = (qxp - qxm) / (2 * h);
      const dydy = 1 + (qyp - qym) / (2 * h);
      const det = dxdx * dydy - dxdy * dydx;
      expect(Math.abs(det - 1.0)).toBeLessThan(1.5e-2);
    }

    // Diagonal tendril tip rasterized at 1024px with Option A (smooth core + 5-tap center+RGSS) must form
    // one connected tendril with zero detached pixel islands (unlike alpha=0 single-tap aliasing).
    const diagPass: CombPass = {
      strokes: [{ points: [[0.85, 0.15], [0.25, 0.75]], radius: 0.012 }],
    };
    const dropCx = 0.55;
    const dropCy = 0.45;
    const dropR = 0.065;
    const res = 1024;
    const cx = Math.round(0.47 * res);
    const cy = Math.round(0.53 * res);
    const W = 44;
    const H = 44;
    const mask = Array.from({ length: H }, () => new Uint8Array(W));
    let hitCells = 0;
    for (let j = 0; j < H; j++) {
      for (let i = 0; i < W; i++) {
        const px = (cx - 22 + i + 0.5) / res;
        const py = (cy - 22 + j + 0.5) / res;
        let cov = 0;
        for (const [ox, oy] of MIXWELL_RGSS_OFFSETS) {
          const [sx, sy] = evalMixwellPassPullback(px + ox / res, py + oy / res, diagPass, 'walled', 'walled');
          if (Math.hypot(sx - dropCx, sy - dropCy) <= dropR) cov++;
        }
        if (cov > 0) {
          mask[j][i] = 1;
          hitCells++;
        }
      }
    }
    expect(hitCells).toBeGreaterThan(40);
    const visited = Array.from({ length: H }, () => new Uint8Array(W));
    let components = 0;
    for (let j = 0; j < H; j++) {
      for (let i = 0; i < W; i++) {
        if (!mask[j][i] || visited[j][i]) continue;
        components++;
        const stack: [number, number][] = [[i, j]];
        visited[j][i] = 1;
        while (stack.length > 0) {
          const [qx, qy] = stack.pop()!;
          for (let oy = -1; oy <= 1; oy++) {
            for (let ox = -1; ox <= 1; ox++) {
              const nx = qx + ox;
              const ny = qy + oy;
              if (nx >= 0 && nx < W && ny >= 0 && ny < H && mask[ny][nx] && !visited[ny][nx]) {
                visited[ny][nx] = 1;
                stack.push([nx, ny]);
              }
            }
          }
        }
      }
    }
    expect(components).toBe(1);
  });

  it('respects walled zero-normal-flux, ignores out-of-bounds walled tines, and preserves periodic seam continuity', () => {
    const r = 0.025;
    const [rxWall] = evalMixwellSegmentReverseDrift(0.0, 0.5, r, 0.04, 0.25, 0.04, 0.75, 'walled', 'walled');
    expect(Math.abs(rxWall)).toBeLessThan(1e-5);

    // Tines outside [0, 1] on a walled axis must produce zero velocity (no phantom inside-tray reflection)
    expect(evalMixwellBoundaryVel(0.65, 0.5, 1.35, 0.5, 1, 0, 0.015, 'walled', 'walled')).toEqual([0, 0]);
    expect(evalMixwellBoundaryVel(0.30, 0.5, -0.30, 0.5, 0, 1, 0.015, 'walled', 'walled')).toEqual([0, 0]);
    expect(evalMixwellBoundaryVel(0.5, 0.2, 0.5, -0.2, 1, 0, 0.015, 'walled', 'walled')).toEqual([0, 0]);

    // Periodic seam continuity
    const [dxL, dyL] = evalMixwellSegmentReverseDrift(0.001, 0.5, r, 0.02, 0.2, 0.02, 0.8, 'periodic', 'periodic');
    const [dxR, dyR] = evalMixwellSegmentReverseDrift(0.999, 0.5, r, 0.02, 0.2, 0.02, 0.8, 'periodic', 'periodic');
    expect(Math.abs(dxL - dxR)).toBeLessThan(1e-2);
    expect(Math.abs(dyL - dyR)).toBeLessThan(1e-2);
  });

  it('simultaneous multi-stroke passes are symmetric, tear-free across stroke bounds, and smooth across polyline vertices', () => {
    const pass: CombPass = {
      strokes: [
        { points: [[0.2, 0.4], [0.8, 0.4]], radius: 0.02 },
        { points: [[0.8, 0.6], [0.2, 0.6]], radius: 0.02 },
      ],
    };
    const [px1, py1] = evalMixwellPassPullback(0.5, 0.43, pass, 'periodic', 'periodic');
    const [px2, py2] = evalMixwellPassPullback(0.5, 0.57, pass, 'periodic', 'periodic');
    expect((px1 - 0.5) + (px2 - 0.5)).toBeCloseTo(0, 4);
    expect((py1 - 0.43) + (py2 - 0.57)).toBeCloseTo(0, 4);

    // Crossing another stroke's bounding box edge (x = 0.5 for stroke 2 at x = 0.3, rMax = 0.2) must be continuous
    const crossPass: CombPass = {
      strokes: [
        { points: [[0.1, 0.5], [0.9, 0.5]], radius: 0.02 },
        { points: [[0.3, 0.2], [0.3, 0.8]], radius: 0.02 },
      ],
    };
    const [cxL, cyL] = evalMixwellPassPullback(0.499, 0.5, crossPass, 'walled', 'walled');
    const [cxR, cyR] = evalMixwellPassPullback(0.501, 0.5, crossPass, 'walled', 'walled');
    expect(Math.hypot(cxR - cxL, cyR - cyL)).toBeLessThan(0.02);

    // Curved polyline pass (`bouquet2way` arch pass) must maintain det(J) ≈ 1 across polyline vertices
    const bouquet2WayArches = generateCombPattern('bouquet2way', 1.0)[2];
    for (const h of [1e-4, 1e-5]) {
      const px = 0.068;
      const py = 0.95;
      const [axp, ayp] = evalMixwellPassPullback(px + h, py, bouquet2WayArches, 'periodic', 'periodic');
      const [axm, aym] = evalMixwellPassPullback(px - h, py, bouquet2WayArches, 'periodic', 'periodic');
      const [bxp, byp] = evalMixwellPassPullback(px, py + h, bouquet2WayArches, 'periodic', 'periodic');
      const [bxm, bym] = evalMixwellPassPullback(px, py - h, bouquet2WayArches, 'periodic', 'periodic');
      const wrapDiff = (a: number, b: number) => a - b - Math.round(a - b);
      const det =
        (wrapDiff(axp, axm) / (2 * h)) * (wrapDiff(byp, bym) / (2 * h)) -
        (wrapDiff(bxp, bxm) / (2 * h)) * (wrapDiff(ayp, aym) / (2 * h));
      expect(det).toBeGreaterThan(0.95);
      expect(det).toBeLessThan(1.05);
    }

    // Infinite-line simultaneous opposing pass has exact det(J) = 1
    const infPass: CombPass = {
      strokes: [
        { points: [[0.0, 0.25], [1.0, 0.25]], radius: 0.015, infinite: true },
        { points: [[1.0, 0.75], [0.0, 0.75]], radius: 0.015, infinite: true },
      ],
    };
    const h = 1e-4;
    const [axp, ayp] = evalMixwellPassPullback(0.5 + h, 0.32, infPass, 'periodic', 'periodic');
    const [axm, aym] = evalMixwellPassPullback(0.5 - h, 0.32, infPass, 'periodic', 'periodic');
    const [bxp, byp] = evalMixwellPassPullback(0.5, 0.32 + h, infPass, 'periodic', 'periodic');
    const [bxm, bym] = evalMixwellPassPullback(0.5, 0.32 - h, infPass, 'periodic', 'periodic');
    const det =
      ((axp - axm) / (2 * h)) * ((byp - bym) / (2 * h)) -
      ((bxp - bxm) / (2 * h)) * ((ayp - aym) / (2 * h));
    expect(det).toBeCloseTo(1.0, 4);
  });

  it('builds centered multi-tine interactive comb passes matching cursor tine offsets', () => {
    const offsets = getCombTineOffsets(5, 0.05);
    expect(offsets).toEqual([-0.1, -0.05, 0, 0.05, 0.1]);

    const pass = buildInteractiveCombPass(0.2, 0.5, 0.8, 0.5, 5, 0.05, 0.012);
    expect(pass.strokes).toHaveLength(5);
    for (let i = 0; i < 5; i++) {
      expect(pass.strokes[i].radius).toBeCloseTo(0.012, 6);
      expect(pass.strokes[i].points[0][0]).toBeCloseTo(0.2, 6);
      expect(pass.strokes[i].points[1][0]).toBeCloseTo(0.8, 6);
      expect(pass.strokes[i].points[0][1]).toBeCloseTo(0.5 + offsets[i], 6);
    }

    // Curved polyline: rigid rake normal perpendicular to overall chord translates all tines congruently
    const wave: [number, number][] = [
      [0.1, 0.5],
      [0.1, 0.5], // duplicate should be filtered
      [0.3, 0.62],
      [0.5, 0.38],
      [0.7, 0.5],
    ];
    const curved = buildInteractiveCombPolylinePass(wave, 3, 0.06, 0.01, 1.0, 'hybrid');
    expect(curved).not.toBeNull();
    expect(curved!.mode).toBe('hybrid');
    expect(curved!.strokes).toHaveLength(3);
    for (let i = 0; i < 3; i++) {
      expect(curved!.strokes[i].points).toHaveLength(4);
      expect(curved!.strokes[i].points[0][0]).toBeCloseTo(0.1, 6);
      expect(curved!.strokes[i].points[1][1]).toBeCloseTo(0.62 + (i - 1) * 0.06, 6);
      expect(curved!.strokes[i].points[3][0]).toBeCloseTo(0.7, 6);
    }

    // Degenerate / tiny click returns null
    expect(buildInteractiveCombPolylinePass([[0.5, 0.5]], 5, 0.05, 0.01)).toBeNull();
    expect(buildInteractiveCombPolylinePass([[0.5, 0.5], [0.50001, 0.5]], 5, 0.05, 0.01)).toBeNull();

    // Very dense polylines are decimated safely while preserving endpoints
    const dense: [number, number][] = [];
    for (let k = 0; k < 300; k++) {
      dense.push([0.1 + (k / 299) * 0.8, 0.5 + 0.05 * Math.sin((k / 299) * Math.PI * 2)]);
    }
    const decimated = buildInteractiveCombPolylinePass(dense, 4, 0.04, 0.008);
    expect(decimated).not.toBeNull();
    expect(decimated!.strokes[0].points.length).toBeLessThanOrEqual(128);
    expect(decimated!.strokes[0].points[0][0]).toBeCloseTo(0.1, 6);
    expect(decimated!.strokes[0].points.at(-1)![0]).toBeCloseTo(0.9, 6);
  });
});

describe('Divergence-free 2D Curl Noise math', () => {
  it('analytical curl noise velocity is non-zero, divergence-free, and periodic on periodic axes', () => {
    const scale = 4;
    const strength = 1.2;
    const seed = 42;
    const h = 1e-5;

    let maxSpeed = 0;
    const probes: [number, number][] = [
      [0.13, 0.27],
      [0.42, 0.71],
      [0.81, 0.33],
      [0.64, 0.88],
    ];
    for (const [x, y] of probes) {
      const [ux, uy] = evalCurlNoiseVelocity(x, y, scale, strength, seed, 'periodic', 'periodic');
      maxSpeed = Math.max(maxSpeed, Math.hypot(ux, uy));

      const [uxp] = evalCurlNoiseVelocity(x + h, y, scale, strength, seed, 'periodic', 'periodic');
      const [uxm] = evalCurlNoiseVelocity(x - h, y, scale, strength, seed, 'periodic', 'periodic');
      const [, uyp] = evalCurlNoiseVelocity(x, y + h, scale, strength, seed, 'periodic', 'periodic');
      const [, uym] = evalCurlNoiseVelocity(x, y - h, scale, strength, seed, 'periodic', 'periodic');
      const div = (uxp - uxm) / (2 * h) + (uyp - uym) / (2 * h);
      expect(Math.abs(div)).toBeLessThan(1e-4);
    }
    expect(maxSpeed).toBeGreaterThan(0.1);

    const psi0 = evalCurlNoisePotential(0.0, 0.37, scale, seed, 'periodic', 'periodic');
    const psi1 = evalCurlNoisePotential(1.0, 0.37, scale, seed, 'periodic', 'periodic');
    expect(psi0).toBeCloseTo(psi1, 5);
    const [u0x, u0y] = evalCurlNoiseVelocity(0.0, 0.37, scale, strength, seed, 'periodic', 'periodic');
    const [u1x, u1y] = evalCurlNoiseVelocity(1.0, 0.37, scale, strength, seed, 'periodic', 'periodic');
    expect(u0x).toBeCloseTo(u1x, 4);
    expect(u0y).toBeCloseTo(u1y, 4);
  });

  it('vanishes normal component on walled boundaries and stays divergence-free inside the wall taper band', () => {
    const scale = 4;
    const strength = 1.0;
    const seed = 7;
    const h = 1e-5;

    const psiWallX = evalCurlNoisePotential(0.0, 0.45, scale, seed, 'walled', 'walled');
    const psiWallY = evalCurlNoisePotential(0.45, 1.0, scale, seed, 'walled', 'walled');
    expect(Math.abs(psiWallX)).toBeLessThan(1e-7);
    expect(Math.abs(psiWallY)).toBeLessThan(1e-7);

    const [uxLeft] = evalCurlNoiseVelocity(0.0, 0.45, scale, strength, seed, 'walled', 'walled');
    const [, uyTop] = evalCurlNoiseVelocity(0.45, 1.0, scale, strength, seed, 'walled', 'walled');
    expect(Math.abs(uxLeft)).toBeLessThan(1e-5);
    expect(Math.abs(uyTop)).toBeLessThan(1e-5);

    // Check div(u) ≈ 0 inside the wall taper band (0 < x < 0.08, 0 < y < 0.08, and near x = 0.96)
    for (const [x, y] of [
      [0.03, 0.04],
      [0.05, 0.52],
      [0.96, 0.95],
    ] as [number, number][]) {
      const [uxp] = evalCurlNoiseVelocity(x + h, y, scale, strength, seed, 'walled', 'walled');
      const [uxm] = evalCurlNoiseVelocity(x - h, y, scale, strength, seed, 'walled', 'walled');
      const [, uyp] = evalCurlNoiseVelocity(x, y + h, scale, strength, seed, 'walled', 'walled');
      const [, uym] = evalCurlNoiseVelocity(x, y - h, scale, strength, seed, 'walled', 'walled');
      const div = (uxp - uxm) / (2 * h) + (uyp - uym) / (2 * h);
      expect(Math.abs(div)).toBeLessThan(1e-4);
    }

    // Inflow axis: streamfunction vanishes at Dirichlet inlet x = 0 while staying divergence-free in taper band
    expect(Math.abs(evalCurlNoisePotential(0.0, 0.45, scale, seed, 'inflow', 'walled'))).toBeLessThan(1e-7);
    const [uxInlet] = evalCurlNoiseVelocity(0.0, 0.45, scale, strength, seed, 'inflow', 'walled');
    expect(Math.abs(uxInlet)).toBeLessThan(1e-5);
    const [uxIp] = evalCurlNoiseVelocity(0.03 + h, 0.5, scale, strength, seed, 'inflow', 'walled');
    const [uxIm] = evalCurlNoiseVelocity(0.03 - h, 0.5, scale, strength, seed, 'inflow', 'walled');
    const [, uyIp] = evalCurlNoiseVelocity(0.03, 0.5 + h, scale, strength, seed, 'inflow', 'walled');
    const [, uyIm] = evalCurlNoiseVelocity(0.03, 0.5 - h, scale, strength, seed, 'inflow', 'walled');
    expect(Math.abs((uxIp - uxIm) / (2 * h) + (uyIp - uyIm) / (2 * h))).toBeLessThan(1e-4);
  });

  it('scales physical comb substeps from tine radius and stroke length without capping at 10', () => {
    const dt = 1 / 60;
    const defaultStroke = computePhysicalCombSubsteps(0.8, 0.012, 128, dt);
    // At r=0.012, simRes=128 (sigma=0.0168), substep jump 0.8/substeps must stay <= ~2*sigma (~0.034)
    expect(defaultStroke.substeps).toBeGreaterThanOrEqual(24);
    expect(0.8 / defaultStroke.substeps).toBeLessThanOrEqual(0.035);
    expect(defaultStroke.subDt).toBeGreaterThan(0);
    expect(defaultStroke.subDt).toBeLessThanOrEqual(dt);

    // Strokes longer than one tray width get proportionally more substeps up to cap 64
    const longStroke = computePhysicalCombSubsteps(1.6, 0.012, 128, dt);
    expect(longStroke.substeps).toBeGreaterThan(defaultStroke.substeps);
    expect(longStroke.substeps).toBeLessThanOrEqual(64);

    // Very short strokes respect minimum substep floor of 4
    const tinyStroke = computePhysicalCombSubsteps(0.04, 0.02, 64, dt);
    expect(tinyStroke.substeps).toBe(4);
    expect(tinyStroke.subDt).toBeGreaterThanOrEqual(0.2 * dt - 1e-12);
  });

  it('deterministically bounds GPU AABB near-list culling work on dense brushed combs without timing flakes', () => {
    const passes = generateCombPattern('brushed', 1.0, 'analytic');
    expect(passes.length).toBeGreaterThanOrEqual(2);
    for (const pass of passes) {
      const m = measureMixwellPassCulling(pass, 'walled', 'walled', 64);
      expect(m.totalStrokes).toBeGreaterThanOrEqual(24);
      // Every pixel stays strictly inside the GPU near-list fast path (no full-scan overflow)
      expect(m.overflowPixels).toBe(0);
      expect(m.maxNearStrokes).toBeLessThanOrEqual(MIXWELL_GPU_MAX_NEAR_STROKES);
      // Spatial AABB culling reduces active bristles per pixel far below scanning all bristles
      expect(m.meanNearStrokes).toBeLessThan(m.totalStrokes * 0.4);
    }

    // Localized single tine early-outs the vast majority of tray pixels
    const single = measureMixwellPassCulling(
      { strokes: [{ points: [[0.2, 0.5], [0.8, 0.5]], radius: 0.008 }] },
      'walled',
      'walled',
      64,
    );
    expect(single.earlyOutPixels).toBeGreaterThan(single.sampledPixels * 0.7);
    expect(single.maxNearStrokes).toBe(1);
    expect(single.overflowPixels).toBe(0);
  });
});

describe('Alternative combing tilings (truchet, hexagonal, hyperbolic)', () => {
  it('registers truchet, hexagonal, and hyperbolic in VALID_COMB_PATTERNS (11 presets total)', () => {
    expect(VALID_COMB_PATTERNS).toContain('truchet');
    expect(VALID_COMB_PATTERNS).toContain('hexagonal');
    expect(VALID_COMB_PATTERNS).toContain('hyperbolic');
    expect(VALID_COMB_PATTERNS).toHaveLength(11);
  });

  it('poincareGeodesicArc stays strictly inside the disk and satisfies circle orthogonality', () => {
    const center: [number, number] = [0.5, 0.5];
    const diskR = 0.45;
    const theta1 = 0.2;
    const theta2 = 0.2 + (4 * Math.PI) / 7;
    const arc = poincareGeodesicArc(theta1, theta2, center, diskR, 16, 0.04);
    expect(arc.length).toBe(17);

    // Every point stays strictly inside the disk
    for (const [x, y] of arc) {
      const dist = Math.hypot(x - center[0], y - center[1]);
      expect(dist).toBeLessThan(diskR);
    }

    // Fit circle through first, middle, and last points in unit-disk coordinates and check |C|^2 - r^2 == 1
    const toUnit = ([x, y]: [number, number]): [number, number] => [
      (x - center[0]) / diskR,
      (y - center[1]) / diskR,
    ];
    const [x1, y1] = toUnit(arc[0]);
    const [x2, y2] = toUnit(arc[Math.floor(arc.length / 2)]);
    const [x3, y3] = toUnit(arc[arc.length - 1]);
    const d = 2 * (x1 * (y2 - y3) + x2 * (y3 - y1) + x3 * (y1 - y2));
    expect(Math.abs(d)).toBeGreaterThan(1e-4);
    const s1 = x1 * x1 + y1 * y1;
    const s2 = x2 * x2 + y2 * y2;
    const s3 = x3 * x3 + y3 * y3;
    const cx = (s1 * (y2 - y3) + s2 * (y3 - y1) + s3 * (y1 - y2)) / d;
    const cy = (s1 * (x3 - x2) + s2 * (x1 - x3) + s3 * (x2 - x1)) / d;
    const rGeo = Math.hypot(x1 - cx, y1 - cy);
    expect(cx * cx + cy * cy - rGeo * rGeo).toBeCloseTo(1.0, 4);

    // Antipodal diameter case emits a straight line through center
    const diam = poincareGeodesicArc(0, Math.PI, center, diskR, 8, 0.04);
    expect(diam.length).toBe(9);
    for (const [, y] of diam) {
      expect(y).toBeCloseTo(center[1], 6);
    }
    expect(() => poincareGeodesicArc(Number.NaN, 0, center, diskR)).toThrow();
    expect(() => poincareGeodesicArc(0, 1, center, 0)).toThrow();
  });

  it('generates valid, walled-compatible, GPU-cull-safe, area-preserving passes for all 3 tilings', () => {
    const newPatterns = ['truchet', 'hexagonal', 'hyperbolic'] as const;
    for (const name of newPatterns) {
      const passes = generateCombPattern(name, 1.0);
      expect(passes.length).toBeGreaterThanOrEqual(2);
      const scaled = generateCombPattern(name, 1.5);
      expect(scaled.length).toBe(passes.length);

      for (let pIdx = 0; pIdx < passes.length; pIdx++) {
        const pass = passes[pIdx];
        expect(() => validateCombPass(pass, `${name}[${pIdx}]`)).not.toThrow();
        expect(scaled[pIdx].strokes[0].radius).toBeGreaterThan(pass.strokes[0].radius);

        for (const s of pass.strokes) {
          for (const [x, y] of s.points) {
            expect(x, `${name} x in [0,1]`).toBeGreaterThanOrEqual(0);
            expect(x, `${name} x in [0,1]`).toBeLessThanOrEqual(1);
            expect(y, `${name} y in [0,1]`).toBeGreaterThanOrEqual(0);
            expect(y, `${name} y in [0,1]`).toBeLessThanOrEqual(1);
          }
        }

        for (const bc of ['periodic', 'walled'] as const) {
          const cull = measureMixwellPassCulling(pass, bc, bc, 64);
          expect(cull.overflowPixels, `${name}[${pIdx}] ${bc} overflow`).toBe(0);
          expect(cull.maxNearStrokes, `${name}[${pIdx}] ${bc} maxNear`).toBeLessThanOrEqual(
            MIXWELL_GPU_MAX_NEAR_STROKES,
          );
        }
      }

      // Check area preservation (det(J) ≈ 1) on interior probes for the first pass across periodic & walled
      const h = 1e-4;
      const probes: [number, number][] = [
        [0.42, 0.44],
        [0.61, 0.53],
      ];
      for (const bc of ['periodic', 'walled'] as const) {
        for (const [px, py] of probes) {
          const [axp, ayp] = evalMixwellPassPullback(px + h, py, passes[0], bc, bc);
          const [axm, aym] = evalMixwellPassPullback(px - h, py, passes[0], bc, bc);
          const [bxp, byp] = evalMixwellPassPullback(px, py + h, passes[0], bc, bc);
          const [bxm, bym] = evalMixwellPassPullback(px, py - h, passes[0], bc, bc);
          const diff = (a: number, b: number) => (bc === 'periodic' ? a - b - Math.round(a - b) : a - b);
          const det =
            (diff(axp, axm) / (2 * h)) * (diff(byp, bym) / (2 * h)) -
            (diff(bxp, bxm) / (2 * h)) * (diff(ayp, aym) / (2 * h));
          expect(det, `${name} ${bc} det(J) at (${px},${py})`).toBeGreaterThan(0.95);
          expect(det, `${name} ${bc} det(J) at (${px},${py})`).toBeLessThan(1.05);
        }
      }
    }

    // Hexagonal spokes must actually alternate both upward and downward
    const hexSpokes = generateCombPattern('hexagonal', 1.0)[1].strokes;
    const upCount = hexSpokes.filter((s) => s.points[1][1] > s.points[0][1]).length;
    const downCount = hexSpokes.filter((s) => s.points[1][1] < s.points[0][1]).length;
    expect(upCount).toBeGreaterThan(0);
    expect(downCount).toBeGreaterThan(0);
    expect(upCount + downCount).toBe(hexSpokes.length);
  });

  it('hyperbolic tiling exhibits exact 7-fold rotational symmetry around (0.5, 0.5)', () => {
    const passes = generateCombPattern('hyperbolic', 1.0);
    expect(passes).toHaveLength(3);
    const angle = (2 * Math.PI) / 7;
    const cosA = Math.cos(angle);
    const sinA = Math.sin(angle);
    const rot = ([x, y]: [number, number]): [number, number] => {
      const dx = x - 0.5;
      const dy = y - 0.5;
      return [0.5 + dx * cosA - dy * sinA, 0.5 + dx * sinA + dy * cosA];
    };

    for (const pass of passes) {
      for (const stroke of pass.strokes) {
        const match = pass.strokes.some(
          (other) =>
            other.points.length === stroke.points.length &&
            stroke.points.every((pt, idx) => {
              const rpt = rot(pt);
              return Math.hypot(other.points[idx][0] - rpt[0], other.points[idx][1] - rpt[1]) < 1e-6;
            }),
        );
        expect(match, `7-fold rotation match in ${pass.label}`).toBe(true);
      }
    }
  });
});

describe('Deferred analytic comb chain, 1D/finite parity, stretch-gated SS, and TDR row banding', () => {
  it('calibrates 1D infinite-line Maxwell core eps to match finite smooth-core centerline and flank drift', () => {
    expect(MIXWELL_RD1D_CORE_EPS).toBeCloseTo(0.0241, 4);
    for (const r of [0.012, 0.025]) {
      const finiteCenter = evalMixwellSegmentReverseDrift(
        0.5,
        0.5,
        r,
        0.05,
        0.5,
        0.95,
        0.5,
        'walled',
        'walled',
      )[0];
      const infCenter = mixwellRdLine1D(0, r);
      const relErr = Math.abs(infCenter - finiteCenter) / Math.abs(finiteCenter);
      expect(relErr, `centerline parity at r=${r}`).toBeLessThan(0.02);

      // Near-core flanks at 0.1r and 0.25r stay closely aligned with the finite smooth-core drift
      for (const frac of [0.1, 0.25]) {
        const fFlank = evalMixwellSegmentReverseDrift(
          0.5,
          0.5 + frac * r,
          r,
          0.05,
          0.5,
          0.95,
          0.5,
          'walled',
          'walled',
        )[0];
        const iFlank = mixwellRdLine1D(frac * r, r);
        expect(Math.abs(iFlank - fFlank) / Math.abs(fFlank)).toBeLessThan(0.15);
      }
    }
  });

  it('defines a zero-mean symmetric 9-tap stencil and smooth monotonic stretch-gated supersampling blends', () => {
    expect(MIXWELL_SUPERSAMPLE_TAPS_9).toHaveLength(9);
    let sumX = 0;
    let sumY = 0;
    const keys = new Set<string>();
    for (const [ox, oy] of MIXWELL_SUPERSAMPLE_TAPS_9) {
      sumX += ox;
      sumY += oy;
      expect(Math.abs(ox)).toBeLessThanOrEqual(0.375);
      expect(Math.abs(oy)).toBeLessThanOrEqual(0.375);
      keys.add(`${ox},${oy}`);
    }
    expect(keys.size).toBe(9);
    expect(Math.abs(sumX)).toBeLessThan(1e-12);
    expect(Math.abs(sumY)).toBeLessThan(1e-12);

    // 90-degree rotational and mirror symmetry
    for (const [ox, oy] of MIXWELL_SUPERSAMPLE_TAPS_9) {
      expect(keys.has(`${-oy},${ox}`)).toBe(true);
      expect(keys.has(`${-ox},${oy}`)).toBe(true);
    }

    // Stretch-gated blends stay identically 0 for unstretched pixels (<= 1.5), ramp smoothly for 5-tap & 9-tap
    expect(computeCombStretchBlends(Number.NaN)).toEqual({ blend5: 0, blend9: 0 });
    expect(computeCombStretchBlends(1.0)).toEqual({ blend5: 0, blend9: 0 });
    expect(computeCombStretchBlends(1.5)).toEqual({ blend5: 0, blend9: 0 });
    const mid5 = computeCombStretchBlends(1.85);
    expect(mid5.blend5).toBeGreaterThan(0.2);
    expect(mid5.blend5).toBeLessThan(0.8);
    expect(mid5.blend9).toBe(0);
    const plateau5 = computeCombStretchBlends(2.35);
    expect(plateau5.blend5).toBe(1);
    expect(plateau5.blend9).toBe(0);
    const mid9 = computeCombStretchBlends(3.0);
    expect(mid9.blend5).toBe(1);
    expect(mid9.blend9).toBeGreaterThan(0.2);
    expect(mid9.blend9).toBeLessThan(0.8);
    expect(computeCombStretchBlends(4.0)).toEqual({ blend5: 1, blend9: 1 });
  });

  it('composes deferred analytic comb chains in continuous coordinates so forward+reverse cancels to identity', () => {
    const fwdFinite: CombPass = { strokes: [{ points: [[0.15, 0.5], [0.85, 0.5]], radius: 0.02 }] };
    const revFinite: CombPass = { strokes: [{ points: [[0.85, 0.5], [0.15, 0.5]], radius: 0.02 }] };
    const probes: [number, number][] = [
      [0.5, 0.5],
      [0.5, 0.504],
      [0.42, 0.51],
      [0.63, 0.48],
    ];
    for (const [px, py] of probes) {
      const [qx, qy] = evalMixwellChainPullback(px, py, [fwdFinite, revFinite], 'walled', 'walled');
      expect(Math.hypot(qx - px, qy - py), `finite cancel at (${px},${py})`).toBeLessThan(1.5e-3);
    }

    // Infinite periodic forward + reverse cancels to machine precision
    const fwdInf: CombPass = {
      strokes: [{ points: [[0.0, 0.5], [1.0, 0.5]], radius: 0.015, infinite: true }],
    };
    const revInf: CombPass = {
      strokes: [{ points: [[1.0, 0.5], [0.0, 0.5]], radius: 0.015, infinite: true }],
    };
    for (const [px, py] of probes) {
      const [qx, qy] = evalMixwellChainPullback(px, py, [fwdInf, revInf], 'periodic', 'periodic');
      expect(Math.hypot(qx - px, qy - py), `infinite cancel at (${px},${py})`).toBeLessThan(1e-12);
    }

    // Orthogonal 2-pass chain matches explicit sequential pullback composition and preserves area
    const passH: CombPass = { strokes: [{ points: [[0.1, 0.5], [0.9, 0.5]], radius: 0.02 }] };
    const passV: CombPass = { strokes: [{ points: [[0.5, 0.1], [0.5, 0.9]], radius: 0.02 }] };
    const [cx, cy] = evalMixwellChainPullback(0.54, 0.48, [passH, passV], 'walled', 'walled');
    const [m1x, m1y] = evalMixwellPassPullback(0.54, 0.48, passV, 'walled', 'walled');
    const [m0x, m0y] = evalMixwellPassPullback(m1x, m1y, passH, 'walled', 'walled');
    expect(Math.hypot(cx - m0x, cy - m0y)).toBeLessThan(1e-12);
  });

  it('bands all 2048² comb passes, multi-pass 1024² finite chains, and isolates cloned comb chains', () => {
    expect(MAX_FINITE_COMB_CHAIN_PASSES).toBe(4);
    expect(MAX_FINITE_COMB_CHAIN_STROKES).toBe(32);

    // 2048² must ALWAYS band regardless of stroke count or finite/infinite kind
    expect(computeCombBandRows(2048, 1, 0, 1)).toBe(256);
    expect(computeCombBandRows(2048, 3, 0, 1)).toBe(256);
    expect(computeCombBandRows(2048, 2, 0, 2)).toBe(128);
    expect(computeCombBandRows(2048, 4, 0, 1)).toBe(128);
    expect(computeCombBandRows(2048, 0, 1, 0)).toBe(256);
    expect(computeCombBandRows(2048, 0, 16, 0)).toBe(128);

    // 1024² bands multi-pass finite chains (even 2 single-tine passes) and >=3 finite strokes
    expect(computeCombBandRows(1024, 1, 0, 1)).toBe(1024);
    expect(computeCombBandRows(1024, 2, 0, 1)).toBe(1024);
    expect(computeCombBandRows(1024, 2, 0, 2)).toBe(256);
    expect(computeCombBandRows(1024, 3, 0, 1)).toBe(256);
    expect(computeCombBandRows(1024, 6, 0, 3)).toBe(128);
    expect(computeCombBandRows(1024, 16, 0, 1)).toBe(128);
    expect(computeCombBandRows(1024, 0, 24, 0)).toBe(256);

    // Lower resolutions stay fast and unbanded except dense 512² chains
    expect(computeCombBandRows(512, 8, 0, 1)).toBe(512);
    expect(computeCombBandRows(512, 12, 0, 3)).toBe(256);
    expect(computeCombBandRows(512, 24, 0, 1)).toBe(256);
    expect(computeCombBandRows(256, 64, 0, 4)).toBe(256);

    // cloneCombChain deep-clones nested point and cumLen arrays so snapshots stay immutable
    const src = [
      {
        kind: 0 as const,
        axis: 0 as const,
        bcX: 1,
        bcY: 1,
        pointCount: 2,
        strokes: [
          {
            points: [
              [0.1, 0.5] as [number, number],
              [0.9, 0.5] as [number, number],
            ],
            cumLen: [0, 0.8],
            totalLen: 0.8,
            radius: 0.015,
            rMax: 0.15,
            speed: 1.0,
            infinite: false,
            minX: 0.1,
            maxX: 0.9,
            minY: 0.5,
            maxY: 0.5,
          },
        ],
      },
    ];
    const cloned = cloneCombChain(src);
    src[0].strokes[0].points[0][0] = 0.99;
    src[0].strokes[0].cumLen[1] = 99;
    expect(cloned[0].strokes[0].points[0][0]).toBe(0.1);
    expect(cloned[0].strokes[0].cumLen[1]).toBe(0.8);
  });
});
