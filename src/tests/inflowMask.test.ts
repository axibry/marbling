import { describe, expect, it } from 'vitest';
import {
  computeFluidRegions,
  computeInflowMask,
  findDropFluidRegion,
  initPresetSolidCpu,
  makeOpenFluidRegions,
  paintObstacleCpu,
} from '../sim/inflowMask';

function idx(i: number, j: number, n: number): number {
  return j * n + i;
}

describe('computeInflowMask BFS reachability', () => {
  it('keeps all X inflow faces active when channel is open or only partially obstructed', () => {
    const n = 16;
    const empty = new Float32Array(n * n);
    const r0 = computeInflowMask(empty, n, 'inflow', 'walled');
    expect(r0.hasObstacles).toBe(false);
    expect(r0.activeXInflow).toBe(n);
    for (let j = 0; j < n; j++) expect(r0.mask[j]).toBe(1);

    // Central cylinder blocking middle rows only
    const cyl = new Float32Array(n * n);
    for (let j = 5; j <= 10; j++) {
      for (let i = 6; i <= 9; i++) {
        cyl[idx(i, j, n)] = 1;
      }
    }
    const r1 = computeInflowMask(cyl, n, 'inflow', 'walled');
    expect(r1.hasObstacles).toBe(true);
    expect(r1.activeXInflow).toBe(n);
    for (let j = 0; j < n; j++) expect(r1.mask[j]).toBe(1);
  });

  it('zeros all X inflow faces when a solid wall completely seals a walled channel', () => {
    const n = 16;
    const solid = new Float32Array(n * n);
    for (let j = 0; j < n; j++) {
      solid[idx(8, j, n)] = 1;
    }
    const res = computeInflowMask(solid, n, 'inflow', 'walled');
    expect(res.hasObstacles).toBe(true);
    expect(res.activeXInflow).toBe(0);
    for (let j = 0; j < n; j++) {
      expect(res.mask[j]).toBe(0);
    }
  });

  it('zeros only rows sealed inside a local pocket while keeping open inflow rows active', () => {
    const n = 16;
    const solid = new Float32Array(n * n);
    // Seal a 4-row box on the left edge: i in [0..3], walls at j=3, j=8, and i=3
    for (let i = 0; i <= 3; i++) {
      solid[idx(i, 3, n)] = 1;
      solid[idx(i, 8, n)] = 1;
    }
    for (let j = 3; j <= 8; j++) {
      solid[idx(3, j, n)] = 1;
    }
    const res = computeInflowMask(solid, n, 'inflow', 'walled');
    for (let j = 0; j < n; j++) {
      if (j >= 3 && j <= 8) {
        expect(res.mask[j], `row ${j}`).toBe(0);
      } else {
        expect(res.mask[j], `row ${j}`).toBe(1);
      }
    }
  });

  it('respects periodic wrapping along the transverse axis', () => {
    const n = 16;
    const solid = new Float32Array(n * n);
    // Wall across rows 0..14, leaving only row 15 open; box off rows 2..5 except via wrap
    for (let j = 0; j < n - 1; j++) {
      solid[idx(8, j, n)] = 1;
    }
    const periodicRes = computeInflowMask(solid, n, 'inflow', 'periodic');
    expect(periodicRes.activeXInflow).toBe(n);

    // Close the final row -> completely sealed even with periodic Y
    solid[idx(8, n - 1, n)] = 1;
    const sealedRes = computeInflowMask(solid, n, 'inflow', 'periodic');
    expect(sealedRes.activeXInflow).toBe(0);
  });

  it('masks Y-inflow edge symmetrically when bcY is inflow', () => {
    const n = 16;
    const solid = new Float32Array(n * n);
    for (let i = 0; i < n; i++) {
      solid[idx(i, 7, n)] = 1;
    }
    const sealed = computeInflowMask(solid, n, 'walled', 'inflow');
    expect(sealed.activeYInflow).toBe(0);
    for (let i = 0; i < n; i++) expect(sealed.mask[n + i]).toBe(0);

    // Punch a gap so bottom inflow can reach top outlet
    solid[idx(4, 7, n)] = 0;
    const open = computeInflowMask(solid, n, 'walled', 'inflow');
    expect(open.activeYInflow).toBe(n);
    for (let i = 0; i < n; i++) expect(open.mask[n + i]).toBe(1);
  });

  it('allows X-inflow to exit via Y-outflow when both axes are inflow', () => {
    const n = 16;
    const solid = new Float32Array(n * n);
    // Vertical wall cuts off X-outlet, but top edge (j=n-1) is an open Y-outlet
    for (let j = 0; j < n; j++) {
      solid[idx(8, j, n)] = 1;
    }
    const res = computeInflowMask(solid, n, 'inflow', 'inflow');
    expect(res.activeXInflow).toBe(n);
    // Cell (8, 0) on the bottom edge is solid itself, so n - 1 fluid Y-inflow cells remain active
    expect(res.activeYInflow).toBe(n - 1);
    expect(res.mask[n + 8]).toBe(0);
  });

  it('zeros all X inflow faces when the outflow edge column is completely solid', () => {
    const n = 16;
    const solid = new Float32Array(n * n);
    for (let j = 0; j < n; j++) {
      solid[idx(n - 1, j, n)] = 1;
    }
    const res = computeInflowMask(solid, n, 'inflow', 'walled');
    expect(res.activeXInflow).toBe(0);
    for (let j = 0; j < n; j++) expect(res.mask[j]).toBe(0);
  });

  it('treats a 1-cell diagonal solid wall as sealing under 4-connectivity', () => {
    const n = 16;
    const solid = new Float32Array(n * n);
    for (let k = 0; k < n; k++) {
      solid[idx(k, k, n)] = 1;
    }
    // Cell (0, 0) is solid; fluid cells (0, 1..n-1) lie above the diagonal and cannot cross to (n-1, 0..n-2)
    const res = computeInflowMask(solid, n, 'inflow', 'walled');
    expect(res.activeXInflow).toBe(0);
  });
});

describe('computeFluidRegions and findDropFluidRegion', () => {
  it('labels open trays as a single region with outflow flag matching boundary modes', () => {
    const n = 16;
    const empty = new Float32Array(n * n);
    const closed = computeFluidRegions(empty, n, 'walled', 'walled');
    expect(closed.numRegions).toBe(1);
    expect(closed.regionHasOutflow[1]).toBe(false);
    expect(closed.regionCellCounts[1]).toBe(n * n);
    expect(findDropFluidRegion(closed, n, 0.5, 0.5, 0.06, 'walled', 'walled')).toEqual({
      regionId: 1,
      isClosed: true,
    });

    const open = computeFluidRegions(empty, n, 'inflow', 'walled');
    expect(open.numRegions).toBe(1);
    expect(open.regionHasOutflow[1]).toBe(true);
    expect(findDropFluidRegion(open, n, 0.5, 0.5, 0.06, 'inflow', 'walled')).toEqual({
      regionId: 1,
      isClosed: false,
    });
  });

  it('splits a walled tray across a full-height wall into two distinct closed regions', () => {
    const n = 16;
    const solid = new Float32Array(n * n);
    for (let j = 0; j < n; j++) {
      solid[idx(7, j, n)] = 1;
      solid[idx(8, j, n)] = 1;
    }
    const regions = computeFluidRegions(solid, n, 'walled', 'walled');
    expect(regions.numRegions).toBe(2);
    const left = findDropFluidRegion(regions, n, 0.25, 0.5, 0.06, 'walled', 'walled');
    const right = findDropFluidRegion(regions, n, 0.75, 0.5, 0.06, 'walled', 'walled');
    expect(left.regionId).toBeGreaterThan(0);
    expect(right.regionId).toBeGreaterThan(0);
    expect(left.regionId).not.toBe(right.regionId);
    expect(left.isClosed).toBe(true);
    expect(right.isClosed).toBe(true);
    expect(regions.regionCellCounts[left.regionId]).toBe(7 * n);
    expect(regions.regionCellCounts[right.regionId]).toBe(7 * n);

    // Under periodic X, the two sides wrap around and merge back into a single connected region
    const periodicX = computeFluidRegions(solid, n, 'periodic', 'walled');
    expect(periodicX.numRegions).toBe(1);
  });

  it('distinguishes a sealed interior box (closed) from an open outer channel (with outflow)', () => {
    const n = 16;
    const solid = new Float32Array(n * n);
    for (let k = 4; k <= 11; k++) {
      solid[idx(k, 4, n)] = 1;
      solid[idx(k, 11, n)] = 1;
      solid[idx(4, k, n)] = 1;
      solid[idx(11, k, n)] = 1;
    }
    const regions = computeFluidRegions(solid, n, 'inflow', 'walled');
    expect(regions.numRegions).toBe(2);
    const inside = findDropFluidRegion(regions, n, 0.5, 0.5, 0.05, 'inflow', 'walled');
    const outside = findDropFluidRegion(regions, n, 0.1, 0.5, 0.05, 'inflow', 'walled');
    expect(inside.regionId).not.toBe(outside.regionId);
    expect(inside.isClosed).toBe(true);
    expect(outside.isClosed).toBe(false);
    expect(regions.regionCellCounts[inside.regionId]).toBe(36);
  });

  it('falls back to nearest fluid cell on solid edge and returns regionId 0 deep inside solid', () => {
    const n = 32;
    const solid = new Float32Array(n * n);
    // Solid block spanning i in [10..22], j in [10..22]
    for (let j = 10; j <= 22; j++) {
      for (let i = 10; i <= 22; i++) {
        solid[idx(i, j, n)] = 1;
      }
    }
    const regions = computeFluidRegions(solid, n, 'walled', 'walled');
    expect(regions.numRegions).toBe(1);

    // Dead center of thick solid block -> no fluid within 0.4 * radius
    const deep = findDropFluidRegion(regions, n, 0.5, 0.5, 0.05, 'walled', 'walled');
    expect(deep.regionId).toBe(0);

    // Just inside solid border (i=10, j=16) -> snaps to adjacent fluid region 1
    const edge = findDropFluidRegion(regions, n, 10.5 / n, 16.5 / n, 0.08, 'walled', 'walled');
    expect(edge.regionId).toBe(1);
    expect(edge.isClosed).toBe(true);
  });
});

describe('CPU solid helpers (makeOpenFluidRegions, initPresetSolidCpu, paintObstacleCpu)', () => {
  it('constructs open fluid regions with accurate outflow flags', () => {
    const n = 16;
    const walled = makeOpenFluidRegions(n, 'walled', 'walled');
    expect(walled.numRegions).toBe(1);
    expect(walled.hasObstacles).toBe(false);
    expect(walled.regionHasOutflow[1]).toBe(false);
    expect(walled.regionCellCounts[1]).toBe(n * n);
    expect(walled.activeXInflow).toBe(0);
    expect(walled.activeYInflow).toBe(0);

    const inflowX = makeOpenFluidRegions(n, 'inflow', 'walled');
    expect(inflowX.regionHasOutflow[1]).toBe(true);
    expect(inflowX.activeXInflow).toBe(n);
    expect(inflowX.activeYInflow).toBe(0);
  });

  it('initializes channel-obstacle cylinder symmetrically and leaves other presets empty', () => {
    const n = 32;
    const solid = new Float32Array(n * n);
    expect(initPresetSolidCpu(solid, n, 'swirl')).toBe(0);
    expect(initPresetSolidCpu(solid, n, 'stone')).toBe(0);

    const count = initPresetSolidCpu(solid, n, 'channel-obstacle');
    expect(count).toBeGreaterThan(0);
    let verified = 0;
    for (let j = 0; j < n; j++) {
      for (let i = 0; i < n; i++) {
        const v = solid[idx(i, j, n)];
        if (v > 0.5) verified++;
        // Exact Y-mirror symmetry around y = 0.5
        expect(v).toBe(solid[idx(i, n - 1 - j, n)]);
      }
    }
    expect(verified).toBe(count);
  });

  it('tracks deltaSolid accurately across paint/erase, periodic wrapping, and off-tray no-ops', () => {
    const n = 32;
    const solid = new Float32Array(n * n);

    // Off-canvas segment on walled tray is a no-op
    const noop = paintObstacleCpu(solid, n, -0.5, 0.5, -0.4, 0.5, 0.04, 1.0, 'walled', 'walled');
    expect(noop.deltaSolid).toBe(0);
    expect(noop.minRow).toBeGreaterThan(noop.maxRow);

    // Paint a diagonal capsule, then erase the exact same capsule back to 0
    const painted = paintObstacleCpu(solid, n, 0.25, 0.3, 0.72, 0.68, 0.05, 1.0, 'walled', 'walled');
    expect(painted.deltaSolid).toBeGreaterThan(0);
    expect(painted.minRow).toBeLessThanOrEqual(painted.maxRow);
    const sumAfterPaint = solid.reduce((acc, v) => acc + (v > 0.5 ? 1 : 0), 0);
    expect(sumAfterPaint).toBe(painted.deltaSolid);

    // Re-painting identical capsule produces deltaSolid = 0
    const repainted = paintObstacleCpu(solid, n, 0.25, 0.3, 0.72, 0.68, 0.05, 1.0, 'walled', 'walled');
    expect(repainted.deltaSolid).toBe(0);

    const erased = paintObstacleCpu(solid, n, 0.25, 0.3, 0.72, 0.68, 0.05, 0.0, 'walled', 'walled');
    expect(erased.deltaSolid).toBe(-painted.deltaSolid);
    expect(solid.every((v) => v === 0)).toBe(true);

    // Periodic X wrapping across x = 0 / 1 seam paints both i = 0 and i = n - 1
    const per = new Float32Array(n * n);
    const wrapped = paintObstacleCpu(per, n, 0.98, 0.5, 1.02, 0.5, 0.04, 1.0, 'periodic', 'walled');
    expect(wrapped.deltaSolid).toBeGreaterThan(0);
    expect(per[idx(0, 16, n)]).toBe(1);
    expect(per[idx(n - 1, 16, n)]).toBe(1);
  });

  it('preserves exact X-mirror and X<->Y transpose symmetry under periodic and walled BCs', () => {
    const n = 32;
    for (const bc of ['periodic', 'walled'] as const) {
      const a = new Float32Array(n * n);
      const bMirror = new Float32Array(n * n);
      const cTrans = new Float32Array(n * n);
      paintObstacleCpu(a, n, 0.2, 0.25, 0.45, 0.7, 0.06, 1.0, bc, bc);
      paintObstacleCpu(bMirror, n, 0.8, 0.25, 0.55, 0.7, 1.0 * 0.06, 1.0, bc, bc);
      paintObstacleCpu(cTrans, n, 0.25, 0.2, 0.7, 0.45, 0.06, 1.0, bc, bc);

      for (let j = 0; j < n; j++) {
        for (let i = 0; i < n; i++) {
          expect(a[idx(i, j, n)], `mirror (${bc}) at (${i},${j})`).toBe(bMirror[idx(n - 1 - i, j, n)]);
          expect(a[idx(i, j, n)], `transpose (${bc}) at (${i},${j})`).toBe(cTrans[idx(j, i, n)]);
        }
      }
    }
  });
});

