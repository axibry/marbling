import { describe, expect, it } from 'vitest';
import { computeInflowMask } from '../sim/inflowMask';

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
