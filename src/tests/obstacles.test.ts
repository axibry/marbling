import { describe, expect, it } from 'vitest';
import {
  DEFAULT_AIRFOIL_ASPECT,
  DEFAULT_ELLIPSE_ASPECT,
  buildAirfoilSvgPath,
  cloneObstacles,
  diagnoseDomainTopology,
  distanceToObstacle,
  findObstacleAtPoint,
  getPresetObstacles,
  hasFluidNearPoint,
  isDomainConnectedAndUnsealed,
  isPointInsideObstacle,
  nacaHalfThickness,
  normalizeObstacle,
  pruneObstaclesForDomain,
  rasterizeObstacles,
} from '../sim/obstacles';
import type { ParametricObstacle } from '../sim/types';

describe('parametric analytical obstacles & domain topology invariant', () => {
  it('rasterizes circle, ellipse, and NACA 4-digit airfoil SDFs accurately', () => {
    const n = 64;
    const solid = new Float32Array(n * n);

    // 1. Circle area matches pi * r^2
    const r = 0.15;
    const circleCount = rasterizeObstacles(
      [{ shape: 'circle', x: 0.5, y: 0.5, radius: r }],
      solid,
      n,
      'walled',
      'walled',
    );
    const circleArea = circleCount / (n * n);
    expect(Math.abs(circleArea - Math.PI * r * r)).toBeLessThan(0.005);

    // 2. Horizontal ellipse area matches pi * a * b and is wider in X than Y
    const ellipseCount = rasterizeObstacles(
      [{ shape: 'ellipse', x: 0.5, y: 0.5, radius: 0.2, aspect: 0.4, angle: 0 }],
      solid,
      n,
      'walled',
      'walled',
    );
    const ellipseArea = ellipseCount / (n * n);
    expect(Math.abs(ellipseArea - Math.PI * 0.2 * (0.2 * 0.4))).toBeLessThan(0.005);
    expect(isPointInsideObstacle(0.68, 0.5, { shape: 'ellipse', x: 0.5, y: 0.5, radius: 0.2, aspect: 0.4, angle: 0 }, false, false)).toBe(true);
    expect(isPointInsideObstacle(0.5, 0.62, { shape: 'ellipse', x: 0.5, y: 0.5, radius: 0.2, aspect: 0.4, angle: 0 }, false, false)).toBe(false);

    // 3. NACA 4-digit symmetric airfoil has rounded nose near -r, max thickness near 30% chord, tapered tail near +r
    const airfoil: ParametricObstacle = { shape: 'airfoil', x: 0.5, y: 0.5, radius: 0.2, aspect: 0.24, angle: 0 };
    const airfoilCount = rasterizeObstacles([airfoil], solid, n, 'walled', 'walled');
    expect(airfoilCount).toBeGreaterThan(80);
    // Max half-thickness is 0.5 * t * chord = 0.5 * 0.24 * 0.4 = 0.048 at u = 0.30 (x = 0.3 + 0.3*0.4 = 0.42)
    expect(isPointInsideObstacle(0.42, 0.545, airfoil, false, false)).toBe(true);
    expect(isPointInsideObstacle(0.42, 0.555, airfoil, false, false)).toBe(false);
    // Near trailing edge (u = 0.95 => x = 0.68), thickness is much narrower than at u = 0.30
    expect(isPointInsideObstacle(0.68, 0.502, airfoil, false, false)).toBe(true);
    expect(isPointInsideObstacle(0.68, 0.52, airfoil, false, false)).toBe(false);
    // Closed trailing edge outside u > 1
    expect(isPointInsideObstacle(0.705, 0.5, airfoil, false, false)).toBe(false);
  });

  it('preserves exact mirror, transpose, and periodic seam wrapping symmetry', () => {
    const n = 64;
    const solidA = new Float32Array(n * n);
    const solidB = new Float32Array(n * n);

    // Periodic circle straddling x = 0 / 1 seam wraps cleanly on both sides
    const seamCircle: ParametricObstacle = { shape: 'circle', x: 0.02, y: 0.5, radius: 0.08 };
    const seamCount = rasterizeObstacles([seamCircle], solidA, n, 'periodic', 'walled');
    expect(seamCount).toBeGreaterThan(20);
    expect(solidA[32 * n + 0]).toBe(1);
    expect(solidA[32 * n + (n - 1)]).toBe(1);

    // Exact X <-> Y transpose symmetry for off-center circle
    rasterizeObstacles([{ shape: 'circle', x: 0.34, y: 0.42, radius: 0.075 }], solidA, n, 'periodic', 'periodic');
    rasterizeObstacles([{ shape: 'circle', x: 0.42, y: 0.34, radius: 0.075 }], solidB, n, 'periodic', 'periodic');
    for (let j = 0; j < n; j++) {
      for (let i = 0; i < n; i++) {
        expect(solidA[j * n + i]).toBe(solidB[i * n + j]);
      }
    }

    // Exact Y-mirror symmetry for tilted airfoil (angle vs -angle)
    rasterizeObstacles(
      [{ shape: 'airfoil', x: 0.35, y: 0.32, radius: 0.14, aspect: 0.24, angle: 0.25 }],
      solidA,
      n,
      'inflow',
      'walled',
    );
    rasterizeObstacles(
      [{ shape: 'airfoil', x: 0.35, y: 0.68, radius: 0.14, aspect: 0.24, angle: -0.25 }],
      solidB,
      n,
      'inflow',
      'walled',
    );
    for (let j = 0; j < n; j++) {
      for (let i = 0; i < n; i++) {
        expect(solidA[j * n + i]).toBe(solidB[(n - 1 - j) * n + i]);
      }
    }
  });

  it('enforces single 4-connected fluid domain and unsealed inflow/outflow edges', () => {
    const n = 32;
    const solid = new Float32Array(n * n);

    // Empty tray & preset channel-obstacle cylinder are valid under every BC
    expect(isDomainConnectedAndUnsealed(solid, n, 'inflow', 'walled')).toBe(true);
    const chanObs = getPresetObstacles('channel-obstacle');
    expect(chanObs).toHaveLength(1);
    expect(getPresetObstacles('swirl')).toHaveLength(0);
    rasterizeObstacles(chanObs, solid, n, 'inflow', 'walled');
    expect(isDomainConnectedAndUnsealed(solid, n, 'inflow', 'walled')).toBe(true);

    // Narrow central gap left by two vertical baffles touching y=0 and y=1 is 1-connected & unsealed
    rasterizeObstacles(
      [
        { shape: 'ellipse', x: 0.5, y: 0.21, radius: 0.22, aspect: 0.14, angle: Math.PI / 2 },
        { shape: 'ellipse', x: 0.5, y: 0.79, radius: 0.22, aspect: 0.14, angle: Math.PI / 2 },
      ],
      solid,
      n,
      'inflow',
      'walled',
    );
    expect(isDomainConnectedAndUnsealed(solid, n, 'inflow', 'walled')).toBe(true);

    // Full-height dividing wall splitting left/right chambers is REJECTED under walled/walled and inflow/walled
    rasterizeObstacles(
      [
        { shape: 'ellipse', x: 0.5, y: 0.25, radius: 0.25, aspect: 0.2, angle: Math.PI / 2 },
        { shape: 'ellipse', x: 0.5, y: 0.75, radius: 0.25, aspect: 0.2, angle: Math.PI / 2 },
      ],
      solid,
      n,
      'walled',
      'walled',
    );
    expect(isDomainConnectedAndUnsealed(solid, n, 'walled', 'walled')).toBe(false);
    expect(isDomainConnectedAndUnsealed(solid, n, 'inflow', 'walled')).toBe(false);
    // Same vertical wall IS 1-connected under periodic X (fluid wraps around left/right seam!)
    expect(isDomainConnectedAndUnsealed(solid, n, 'periodic', 'walled')).toBe(true);

    // Sealed inflow edge (i = 0 completely blocked) is REJECTED under bcX = 'inflow'
    rasterizeObstacles(
      [
        { shape: 'ellipse', x: 0.0, y: 0.25, radius: 0.25, aspect: 0.3, angle: Math.PI / 2 },
        { shape: 'ellipse', x: 0.0, y: 0.75, radius: 0.25, aspect: 0.3, angle: Math.PI / 2 },
      ],
      solid,
      n,
      'inflow',
      'walled',
    );
    expect(isDomainConnectedAndUnsealed(solid, n, 'inflow', 'walled')).toBe(false);

    // Sealed outflow edge (i = n-1 completely blocked) is REJECTED under bcX = 'inflow'
    rasterizeObstacles(
      [
        { shape: 'ellipse', x: 1.0, y: 0.25, radius: 0.25, aspect: 0.3, angle: Math.PI / 2 },
        { shape: 'ellipse', x: 1.0, y: 0.75, radius: 0.25, aspect: 0.3, angle: Math.PI / 2 },
      ],
      solid,
      n,
      'inflow',
      'walled',
    );
    expect(isDomainConnectedAndUnsealed(solid, n, 'inflow', 'walled')).toBe(false);

    // Closed box pocket trapping interior fluid is REJECTED
    solid.fill(0);
    for (let i = 8; i <= 20; i++) {
      solid[8 * n + i] = 1;
      solid[20 * n + i] = 1;
    }
    for (let j = 8; j <= 20; j++) {
      solid[j * n + 8] = 1;
      solid[j * n + 20] = 1;
    }
    expect(isDomainConnectedAndUnsealed(solid, n, 'walled', 'walled')).toBe(false);

    // bcY === 'inflow': sealed j = 0 inflow or j = n - 1 outflow is REJECTED, and dual inflow rejects either sealed axis
    rasterizeObstacles(
      [
        { shape: 'ellipse', x: 0.25, y: 0.0, radius: 0.25, aspect: 0.3, angle: 0 },
        { shape: 'ellipse', x: 0.75, y: 0.0, radius: 0.25, aspect: 0.3, angle: 0 },
      ],
      solid,
      n,
      'walled',
      'inflow',
    );
    expect(isDomainConnectedAndUnsealed(solid, n, 'walled', 'inflow')).toBe(false);
    expect(isDomainConnectedAndUnsealed(solid, n, 'inflow', 'inflow')).toBe(false);

    rasterizeObstacles(
      [
        { shape: 'ellipse', x: 0.25, y: 1.0, radius: 0.25, aspect: 0.3, angle: 0 },
        { shape: 'ellipse', x: 0.75, y: 1.0, radius: 0.25, aspect: 0.3, angle: 0 },
      ],
      solid,
      n,
      'walled',
      'inflow',
    );
    expect(isDomainConnectedAndUnsealed(solid, n, 'walled', 'inflow')).toBe(false);
    expect(isDomainConnectedAndUnsealed(solid, n, 'inflow', 'inflow')).toBe(false);

    // Horizontal dividing wall rejected under walled/walled but valid under walled/periodic (wraps across Y seam)
    rasterizeObstacles(
      [
        { shape: 'ellipse', x: 0.25, y: 0.5, radius: 0.25, aspect: 0.2, angle: 0 },
        { shape: 'ellipse', x: 0.75, y: 0.5, radius: 0.25, aspect: 0.2, angle: 0 },
      ],
      solid,
      n,
      'walled',
      'walled',
    );
    expect(isDomainConnectedAndUnsealed(solid, n, 'walled', 'walled')).toBe(false);
    expect(isDomainConnectedAndUnsealed(solid, n, 'walled', 'periodic')).toBe(true);

    // Obstacle partially blocking an inflow edge stays valid while fluid edge cells remain open & 1-connected
    rasterizeObstacles([{ shape: 'circle', x: 0.02, y: 0.5, radius: 0.08 }], solid, n, 'inflow', 'walled');
    expect(isDomainConnectedAndUnsealed(solid, n, 'inflow', 'walled')).toBe(true);
    expect(isDomainConnectedAndUnsealed(solid, n, 'inflow', 'inflow')).toBe(true);

    // Fully solid domain (0 fluid cells) is REJECTED
    solid.fill(1);
    expect(isDomainConnectedAndUnsealed(solid, n, 'periodic', 'periodic')).toBe(false);
  });

  it('prunes blocking obstacles on BC switch, normalizes specs, and supports point hit-testing & fluid checks', () => {
    const n = 32;
    const solid = new Float32Array(n * n);
    // Two vertical ellipses that are valid under periodic X but disconnect the tray under inflow X
    const wallPair: ParametricObstacle[] = [
      { shape: 'ellipse', x: 0.5, y: 0.25, radius: 0.25, aspect: 0.2, angle: Math.PI / 2 },
      { shape: 'ellipse', x: 0.5, y: 0.75, radius: 0.25, aspect: 0.2, angle: Math.PI / 2 },
    ];
    const pruned = pruneObstaclesForDomain(wallPair, solid, n, 'inflow', 'walled');
    expect(pruned.obstacles).toHaveLength(1);
    expect(isDomainConnectedAndUnsealed(solid, n, 'inflow', 'walled')).toBe(true);

    // Normalization strips unused circle props and applies canonical defaults
    expect(normalizeObstacle({ shape: 'circle', x: 0.5, y: 0.5, radius: 0.1, aspect: 0.3, angle: 1 })).toEqual({
      shape: 'circle',
      x: 0.5,
      y: 0.5,
      radius: 0.1,
    });
    expect(cloneObstacles([{ shape: 'ellipse', x: 0.4, y: 0.5, radius: 0.1 }])[0]).toEqual({
      shape: 'ellipse',
      x: 0.4,
      y: 0.5,
      radius: 0.1,
      aspect: DEFAULT_ELLIPSE_ASPECT,
      angle: 0,
    });
    expect(cloneObstacles([{ shape: 'airfoil', x: 0.4, y: 0.5, radius: 0.1 }])[0]).toEqual({
      shape: 'airfoil',
      x: 0.4,
      y: 0.5,
      radius: 0.1,
      aspect: DEFAULT_AIRFOIL_ASPECT,
      angle: 0,
    });

    // Hit-testing picks topmost overlapping obstacle, supports periodic seams, and honors center+margin fallback
    const list: ParametricObstacle[] = [
      { shape: 'circle', x: 0.5, y: 0.5, radius: 0.12 },
      { shape: 'circle', x: 0.52, y: 0.5, radius: 0.08 },
      { shape: 'circle', x: 0.01, y: 0.2, radius: 0.06 },
    ];
    expect(findObstacleAtPoint(list, 0.52, 0.5, 'periodic', 'walled')).toBe(1);
    expect(findObstacleAtPoint(list, 0.99, 0.2, 'periodic', 'walled')).toBe(2);
    // Just outside circle 0 (dist 0.135 > r=0.12, within r + default margin 0.03 = 0.15) hits circle 0 via margin fallback
    expect(findObstacleAtPoint(list, 0.365, 0.5, 'periodic', 'walled')).toBe(0);
    expect(findObstacleAtPoint(list, 0.85, 0.85, 'periodic', 'walled')).toBe(-1);

    // hasFluidNearPoint returns false deep inside a big obstacle and true in open fluid
    rasterizeObstacles([{ shape: 'circle', x: 0.5, y: 0.5, radius: 0.2 }], solid, n, 'walled', 'walled');
    expect(hasFluidNearPoint(solid, n, 0.5, 0.5, 0.06, 'walled', 'walled')).toBe(false);
    expect(hasFluidNearPoint(solid, n, 0.15, 0.5, 0.06, 'walled', 'walled')).toBe(true);
  });

  it('measures removal margin from exact shape outlines for thin ellipses and airfoils, and builds valid SVG paths', () => {
    // 1. Flat airfoil (radius = 0.15, aspect = 0.24) at (0.5, 0.5): (0.5, 0.64) is well above foil in open fluid
    const foil: ParametricObstacle = {
      shape: 'airfoil',
      x: 0.5,
      y: 0.5,
      radius: 0.15,
      aspect: 0.24,
      angle: 0,
    };
    const openDist = distanceToObstacle(0.5, 0.64, foil, false, false);
    expect(openDist).toBeGreaterThan(0.1);
    expect(findObstacleAtPoint([foil], 0.5, 0.64, 'walled', 'walled')).toBe(-1);

    // Just outside upper surface (halfThick at u=0.5 is ~0.0318 -> outline at y=0.5318, click at 0.55 is ~0.018 away)
    const nearDist = distanceToObstacle(0.5, 0.55, foil, false, false);
    expect(nearDist).toBeGreaterThan(0.01);
    expect(nearDist).toBeLessThan(0.025);
    expect(findObstacleAtPoint([foil], 0.5, 0.55, 'walled', 'walled')).toBe(0);
    // Just past trailing edge (x = 0.65 -> click at 0.665 is 0.015 away)
    expect(distanceToObstacle(0.665, 0.5, foil, false, false)).toBeCloseTo(0.015, 3);
    expect(findObstacleAtPoint([foil], 0.665, 0.5, 'walled', 'walled')).toBe(0);
    // Inside airfoil returns exact 0
    expect(distanceToObstacle(0.45, 0.5, foil, false, false)).toBe(0);

    // 2. Rotated ellipse exterior distance matches dense brute-force boundary sampling to < 1e-5
    const rotEllipse: ParametricObstacle = {
      shape: 'ellipse',
      x: 0.5,
      y: 0.5,
      radius: 0.16,
      aspect: 0.2,
      angle: Math.PI / 3,
    };
    const testPts: Array<[number, number]> = [
      [0.62, 0.52],
      [0.42, 0.7],
      [0.5, 0.5 + 0.032], // near minor side
      [0.35, 0.35],
    ];
    for (const [tx, ty] of testPts) {
      const analytic = distanceToObstacle(tx, ty, rotEllipse, false, false);
      const inside = isPointInsideObstacle(tx, ty, rotEllipse, false, false);
      if (inside) {
        expect(analytic).toBe(0);
      } else {
        let minSample = Infinity;
        const a = rotEllipse.radius;
        const b = rotEllipse.radius * rotEllipse.aspect!;
        const c = Math.cos(rotEllipse.angle!);
        const s = Math.sin(rotEllipse.angle!);
        for (let k = 0; k < 4096; k++) {
          const theta = (2 * Math.PI * k) / 4096;
          const ex = a * Math.cos(theta);
          const ey = b * Math.sin(theta);
          const wx = rotEllipse.x + c * ex - s * ey;
          const wy = rotEllipse.y + s * ex + c * ey;
          const d = Math.hypot(tx - wx, ty - wy);
          if (d < minSample) minSample = d;
        }
        expect(Math.abs(analytic - minSample)).toBeLessThan(2e-5);
      }
    }

    // Vertical thin ellipse rejects click in open fluid to its side, accepts click right outside its edge
    const vertEllipse: ParametricObstacle = {
      shape: 'ellipse',
      x: 0.5,
      y: 0.5,
      radius: 0.15,
      aspect: 0.2,
      angle: Math.PI / 2,
    };
    expect(distanceToObstacle(0.62, 0.5, vertEllipse, false, false)).toBeCloseTo(0.09, 5);
    expect(findObstacleAtPoint([vertEllipse], 0.62, 0.5, 'walled', 'walled')).toBe(-1);
    expect(distanceToObstacle(0.545, 0.5, vertEllipse, false, false)).toBeCloseTo(0.015, 5);
    expect(findObstacleAtPoint([vertEllipse], 0.545, 0.5, 'walled', 'walled')).toBe(0);

    // 3. Airfoil SVG path starts at leading edge (-1, 0), hits trailing edge (1, 0), and matches nacaHalfThickness
    const svgPath = buildAirfoilSvgPath(DEFAULT_AIRFOIL_ASPECT, 24);
    expect(svgPath.startsWith('M -1 0 ')).toBe(true);
    expect(svgPath).toContain('L 1 0 ');
    expect(svgPath.endsWith(' Z')).toBe(true);
    const coords = [...svgPath.matchAll(/[ML]\s+(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)/g)].map((m) => [
      Number(m[1]),
      Number(m[2]),
    ]);
    const maxAbsY = Math.max(...coords.map(([, y]) => Math.abs(y)));
    const expectedPeak = nacaHalfThickness(0.3, 2, DEFAULT_AIRFOIL_ASPECT);
    expect(Math.abs(maxAbsY - expectedPeak)).toBeLessThan(0.005);

    // 3b. Rotated airfoil outline distance matches dense boundary sampling, periodic seam thin-shape hit, and tie-breaking
    const rotFoil: ParametricObstacle = {
      shape: 'airfoil',
      x: 0.5,
      y: 0.5,
      radius: 0.15,
      aspect: 0.24,
      angle: Math.PI / 4,
    };
    const rotPt: [number, number] = [0.42, 0.62];
    const rotAnalytic = distanceToObstacle(rotPt[0], rotPt[1], rotFoil, false, false);
    let rotMinSample = Infinity;
    const rc = Math.cos(rotFoil.angle!);
    const rs = Math.sin(rotFoil.angle!);
    for (let k = 0; k <= 2048; k++) {
      const u = k / 2048;
      const lx = -rotFoil.radius + 2 * rotFoil.radius * u;
      const hy = nacaHalfThickness(u, 2 * rotFoil.radius, rotFoil.aspect!);
      for (const sgn of [-1, 1]) {
        const wx = rotFoil.x + rc * lx - rs * (sgn * hy);
        const wy = rotFoil.y + rs * lx + rc * (sgn * hy);
        const d = Math.hypot(rotPt[0] - wx, rotPt[1] - wy);
        if (d < rotMinSample) rotMinSample = d;
      }
    }
    expect(Math.abs(rotAnalytic - rotMinSample)).toBeLessThan(1e-3);

    // Thin airfoil straddling periodic X seam: click near wrapped outline hits, open fluid misses
    const seamFoil: ParametricObstacle = {
      shape: 'airfoil',
      x: 0.02,
      y: 0.5,
      radius: 0.12,
      aspect: 0.24,
      angle: 0,
    };
    expect(findObstacleAtPoint([seamFoil], 0.96, 0.535, 'periodic', 'walled')).toBe(0);
    expect(findObstacleAtPoint([seamFoil], 0.96, 0.62, 'periodic', 'walled')).toBe(-1);

    // Equidistant outline tie-breaking prefers topmost (higher index) obstacle
    const tiePair: ParametricObstacle[] = [
      { shape: 'circle', x: 0.4, y: 0.5, radius: 0.08 },
      { shape: 'circle', x: 0.6, y: 0.5, radius: 0.08 },
    ];
    expect(findObstacleAtPoint(tiePair, 0.5, 0.5, 'walled', 'walled', 0.03)).toBe(1);

    // 4. diagnoseDomainTopology distinguishes ok, empty, sealed-edge, split-outflow, and disconnected
    const n = 32;
    const solid = new Float32Array(n * n);
    expect(diagnoseDomainTopology(solid, n, 'inflow', 'walled')).toBe('ok');
    solid.fill(1);
    expect(diagnoseDomainTopology(solid, n, 'periodic', 'periodic')).toBe('empty');
    solid.fill(0);
    for (let j = 0; j < n; j++) solid[j * n] = 1; // seal inflow edge i = 0
    expect(diagnoseDomainTopology(solid, n, 'inflow', 'walled')).toBe('sealed-edge');
    solid.fill(0);
    for (let j = 0; j < n; j++) solid[j * n + 16] = 1; // vertical wall splitting tray into 2 pockets
    expect(diagnoseDomainTopology(solid, n, 'walled', 'walled')).toBe('disconnected');
  });

  it('enforces a single connected open outflow arc across walled, periodic, and double-outflow domains', () => {
    const n = 32;
    const solid = new Float32Array(n * n);

    // inflow/walled: middle obstacle splits right outflow into 2 arcs -> rejected
    rasterizeObstacles([{ shape: 'circle', x: 0.99, y: 0.5, radius: 0.08 }], solid, n, 'inflow', 'walled');
    expect(diagnoseDomainTopology(solid, n, 'inflow', 'walled')).toBe('split-outflow');
    expect(isDomainConnectedAndUnsealed(solid, n, 'inflow', 'walled')).toBe(false);

    // walled/inflow: middle obstacle splits top outflow into 2 arcs -> rejected
    rasterizeObstacles([{ shape: 'circle', x: 0.5, y: 0.99, radius: 0.08 }], solid, n, 'walled', 'inflow');
    expect(diagnoseDomainTopology(solid, n, 'walled', 'inflow')).toBe('split-outflow');
    expect(isDomainConnectedAndUnsealed(solid, n, 'walled', 'inflow')).toBe(false);

    // inflow/walled: corner-touching obstacles leave 1 connected arc -> ok
    rasterizeObstacles([{ shape: 'circle', x: 1.0, y: 0.0, radius: 0.08 }], solid, n, 'inflow', 'walled');
    expect(diagnoseDomainTopology(solid, n, 'inflow', 'walled')).toBe('ok');
    rasterizeObstacles([{ shape: 'circle', x: 1.0, y: 1.0, radius: 0.08 }], solid, n, 'inflow', 'walled');
    expect(diagnoseDomainTopology(solid, n, 'inflow', 'walled')).toBe('ok');

    // inflow/periodic: 1 obstacle (including seam-wrapping at y=0) leaves 1 arc -> ok
    rasterizeObstacles([{ shape: 'circle', x: 0.99, y: 0.5, radius: 0.08 }], solid, n, 'inflow', 'periodic');
    expect(diagnoseDomainTopology(solid, n, 'inflow', 'periodic')).toBe('ok');
    rasterizeObstacles([{ shape: 'circle', x: 1.0, y: 0.0, radius: 0.08 }], solid, n, 'inflow', 'periodic');
    expect(diagnoseDomainTopology(solid, n, 'inflow', 'periodic')).toBe('ok');

    // inflow/periodic & periodic/inflow: 2 separate obstacles split S^1 -> split-outflow
    rasterizeObstacles(
      [
        { shape: 'circle', x: 0.99, y: 0.25, radius: 0.06 },
        { shape: 'circle', x: 0.99, y: 0.75, radius: 0.06 },
      ],
      solid,
      n,
      'inflow',
      'periodic',
    );
    expect(diagnoseDomainTopology(solid, n, 'inflow', 'periodic')).toBe('split-outflow');

    rasterizeObstacles(
      [
        { shape: 'circle', x: 0.25, y: 0.99, radius: 0.06 },
        { shape: 'circle', x: 0.75, y: 0.99, radius: 0.06 },
      ],
      solid,
      n,
      'periodic',
      'inflow',
    );
    expect(diagnoseDomainTopology(solid, n, 'periodic', 'inflow')).toBe('split-outflow');

    // inflow/inflow: blocking shared corner (1,1) or splitting either exit splits L-chain -> split-outflow
    rasterizeObstacles([{ shape: 'circle', x: 1.0, y: 1.0, radius: 0.08 }], solid, n, 'inflow', 'inflow');
    expect(diagnoseDomainTopology(solid, n, 'inflow', 'inflow')).toBe('split-outflow');
    rasterizeObstacles([{ shape: 'circle', x: 0.99, y: 0.5, radius: 0.08 }], solid, n, 'inflow', 'inflow');
    expect(diagnoseDomainTopology(solid, n, 'inflow', 'inflow')).toBe('split-outflow');

    // inflow/inflow: touching either free end of the L-chain (1,0) or (0,1) leaves 1 arc -> ok
    rasterizeObstacles([{ shape: 'circle', x: 1.0, y: 0.0, radius: 0.08 }], solid, n, 'inflow', 'inflow');
    expect(diagnoseDomainTopology(solid, n, 'inflow', 'inflow')).toBe('ok');
    rasterizeObstacles([{ shape: 'circle', x: 0.0, y: 1.0, radius: 0.08 }], solid, n, 'inflow', 'inflow');
    expect(diagnoseDomainTopology(solid, n, 'inflow', 'inflow')).toBe('ok');
  });
});
