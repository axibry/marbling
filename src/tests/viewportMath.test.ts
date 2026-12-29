import { describe, expect, it } from 'vitest';
import {
  computeCombPreviewTines,
  computeDraggedObstaclePos,
  computeWheelZoomFactor,
  mapCanvasPointToTray,
  mapCanvasStrokeToTray,
  mapCanvasStrokeToTraySegments,
  mapCombPassForDomain,
} from '../ui/viewport';

describe('viewport 2x2 tiled coordinate mapping', () => {
  it('passes through coordinates unchanged when tiled preview is disabled', () => {
    expect(mapCanvasPointToTray(0.75, 0.25, false)).toEqual([0.75, 0.25]);
    expect(mapCanvasStrokeToTray(0.2, 0.3, 0.35, 0.45, false)).toEqual({
      x0: 0.2,
      y0: 0.3,
      x1: 0.35,
      y1: 0.45,
    });
  });

  it('maps any tile quadrant center to tray center (0.5, 0.5) in 2x2 mode', () => {
    for (const [u, v] of [
      [0.25, 0.25],
      [0.75, 0.25],
      [0.25, 0.75],
      [0.75, 0.75],
    ]) {
      const [x, y] = mapCanvasPointToTray(u, v, true);
      expect(x).toBeCloseTo(0.5, 6);
      expect(y).toBeCloseTo(0.5, 6);
    }
  });

  it('preserves stroke direction and 2x scale across periodic tile boundaries in 2x2 mode', () => {
    const seg = mapCanvasStrokeToTray(0.49, 0.25, 0.51, 0.27, true);
    expect(seg.x0).toBeCloseTo(0.98, 6);
    expect(seg.y0).toBeCloseTo(0.5, 6);
    expect(seg.x1 - seg.x0).toBeCloseTo(0.04, 6);
    expect(seg.y1 - seg.y0).toBeCloseTo(0.04, 6);
  });

  it('splits 2x2 cross-seam strokes into both sides under non-periodic boundaries', () => {
    const forward = mapCanvasStrokeToTraySegments(0.48, 0.25, 0.54, 0.25, true, 'walled', 'walled');
    expect(forward).toHaveLength(2);
    expect(forward[0].x0).toBeCloseTo(0.96, 6);
    expect(forward[0].x1).toBeCloseTo(1.0, 6);
    expect(forward[1].x0).toBeCloseTo(0.0, 6);
    expect(forward[1].x1).toBeCloseTo(0.08, 6);

    const reverse = mapCanvasStrokeToTraySegments(0.54, 0.25, 0.48, 0.25, true, 'inflow', 'walled');
    expect(reverse).toHaveLength(2);
    expect(reverse[0].x0).toBeCloseTo(0.08, 6);
    expect(reverse[0].x1).toBeCloseTo(0.0, 6);
    expect(reverse[1].x0).toBeCloseTo(1.0, 6);
    expect(reverse[1].x1).toBeCloseTo(0.96, 6);
  });

  it('subdivides long strokes so periodic shortest_delta never wraps backwards', () => {
    // 0.10 -> 0.40 in 2x2 mode is 0.60 tray units (> 0.5 wrap threshold)
    const segsTiled = mapCanvasStrokeToTraySegments(0.1, 0.25, 0.4, 0.25, true, 'periodic', 'periodic');
    expect(segsTiled.length).toBeGreaterThanOrEqual(3);
    let totalDx = 0;
    for (const s of segsTiled) {
      const dx = s.x1 - s.x0;
      expect(dx).toBeGreaterThan(0);
      expect(Math.abs(dx)).toBeLessThanOrEqual(0.25 + 1e-6);
      totalDx += dx;
    }
    expect(totalDx).toBeCloseTo(0.6, 6);

    // Non-tiled fast drag across 70% of tray
    const segsPlain = mapCanvasStrokeToTraySegments(0.1, 0.5, 0.8, 0.5, false, 'periodic', 'periodic');
    expect(segsPlain.length).toBeGreaterThanOrEqual(3);
    for (const s of segsPlain) {
      expect(s.x1 - s.x0).toBeGreaterThan(0);
      expect(s.x1 - s.x0).toBeLessThanOrEqual(0.25 + 1e-6);
    }
  });

  it('scales wheel zoom smoothly for precision trackpads and discrete mouse notches', () => {
    // 20 tiny trackpad scrolls (deltaY = -2px) must produce gentle zoom, not hit 8x ceiling
    let zoom = 1.0;
    for (let k = 0; k < 20; k++) {
      zoom *= computeWheelZoomFactor(-2, 0);
    }
    expect(zoom).toBeGreaterThan(1.04);
    expect(zoom).toBeLessThan(1.15);

    // Discrete mouse wheel notch (-100px) zooms ~16%, and +100px is exact inverse
    const inNotch = computeWheelZoomFactor(-100, 0);
    const outNotch = computeWheelZoomFactor(100, 0);
    expect(inNotch).toBeGreaterThan(1.1);
    expect(inNotch).toBeLessThan(1.22);
    expect(inNotch * outNotch).toBeCloseTo(1.0, 8);

    // Line-mode wheel (deltaMode = 1) and invalid/zero deltas behave safely
    expect(computeWheelZoomFactor(-3, 1)).toBeGreaterThan(1.05);
    expect(computeWheelZoomFactor(0, 0)).toBe(1.0);
    expect(computeWheelZoomFactor(Number.NaN, 0)).toBe(1.0);
  });

  it('computes symmetric multi-tine comb preview positions perpendicular to drag direction', () => {
    // Default horizontal drag (+X): tines array vertically along Y
    const horiz = computeCombPreviewTines(5, 20, 4, 1, 0);
    expect(horiz).toHaveLength(5);
    expect(horiz[0]).toEqual({ x: 0, y: -40, r: 4 });
    expect(horiz[2]).toEqual({ x: 0, y: 0, r: 4 });
    expect(horiz[4]).toEqual({ x: 0, y: 40, r: 4 });

    // Vertical drag in screen coords (+Y downward): perpendicular rake arrays along X
    const vert = computeCombPreviewTines(3, 30, 5, 0, 1);
    expect(vert).toHaveLength(3);
    expect(vert[0].y).toBeCloseTo(0, 6);
    expect(vert[1].x).toBeCloseTo(0, 6);
    expect(Math.abs(vert[0].x)).toBeCloseTo(30, 6);
    expect(vert[2].x).toBeCloseTo(-vert[0].x, 6);

    // Degenerate zero direction falls back cleanly to vertical rake
    const fallback = computeCombPreviewTines(3, 15, 3, 0, 0);
    expect(fallback).toHaveLength(3);
    expect(fallback[0].x).toBeCloseTo(0, 6);
    expect(fallback[0].y).toBeCloseTo(-15, 6);
  });

  it('splits and clips interactive comb passes across 2x2 tile seams on walled/inflow axes and clips out-of-bounds single-tile tines', () => {
    const crossSeam = {
      strokes: [
        {
          points: [
            [0.6, 0.5],
            [1.4, 0.5],
          ] as [number, number][],
          radius: 0.012,
        },
      ],
    };

    // Periodic domain passes through unchanged
    expect(mapCombPassForDomain(crossSeam, true, 'periodic', 'periodic')).toBe(crossSeam);

    // 2x2 walled/inflow splits cleanly into [0.6 -> 1.0] and [0.0 -> 0.4] inside [0, 1]
    for (const bcX of ['walled', 'inflow'] as const) {
      const tiled = mapCombPassForDomain(crossSeam, true, bcX, 'walled');
      expect(tiled).not.toBeNull();
      expect(tiled!.strokes).toHaveLength(2);
      expect(tiled!.strokes[0].points[0][0]).toBeCloseTo(0.6, 6);
      expect(tiled!.strokes[0].points[1][0]).toBeCloseTo(1.0, 6);
      expect(tiled!.strokes[1].points[0][0]).toBeCloseTo(0.0, 6);
      expect(tiled!.strokes[1].points[1][0]).toBeCloseTo(0.4, 6);
    }

    // Single-tile mode clips out-of-bounds segment to [0.6 -> 1.0] without generating a phantom tile-1 copy
    const single = mapCombPassForDomain(crossSeam, false, 'inflow', 'walled');
    expect(single).not.toBeNull();
    expect(single!.strokes).toHaveLength(1);
    expect(single!.strokes[0].points[0][0]).toBeCloseTo(0.6, 6);
    expect(single!.strokes[0].points[1][0]).toBeCloseTo(1.0, 6);

    // Multi-tine rake straddling y = 1.0 in 2x2 walled mode wraps outer tine into [0, 1]
    const straddleY = {
      strokes: [
        { points: [[0.2, 0.94], [0.8, 0.94]] as [number, number][], radius: 0.01 },
        { points: [[0.2, 1.06], [0.8, 1.06]] as [number, number][], radius: 0.01 },
      ],
    };
    const wrappedY = mapCombPassForDomain(straddleY, true, 'walled', 'walled');
    expect(wrappedY).not.toBeNull();
    expect(wrappedY!.strokes).toHaveLength(2);
    expect(wrappedY!.strokes[0].points[0][1]).toBeCloseTo(0.94, 6);
    expect(wrappedY!.strokes[1].points[0][1]).toBeCloseTo(0.06, 6);
  });

  it('resolves dragged obstacle positions with periodic wrapping, walled/inflow clamping, and non-finite guards', () => {
    // Periodic wraps seamlessly across 0 and 1
    const [px, py] = computeDraggedObstaclePos(0.95, 0.05, 0.12, -0.1, 'periodic', 'periodic');
    expect(px).toBeCloseTo(0.07, 6);
    expect(py).toBeCloseTo(0.95, 6);

    // Walled & inflow clamp strictly inside [0, 1]
    const [wx, wy] = computeDraggedObstaclePos(0.95, 0.05, 0.12, -0.1, 'inflow', 'walled');
    expect(wx).toBeCloseTo(1.0, 6);
    expect(wy).toBeCloseTo(0.0, 6);

    // Mixed periodic X / walled Y wraps X and clamps Y
    const [mx, my] = computeDraggedObstaclePos(0.04, 0.96, -0.1, 0.1, 'periodic', 'walled');
    expect(mx).toBeCloseTo(0.94, 6);
    expect(my).toBeCloseTo(1.0, 6);

    // Non-finite deltas or genuine f64 overflow preserve safe finite coordinates; non-finite origin falls back to [0.5, 0.5]
    expect(computeDraggedObstaclePos(0.3, 0.7, Number.NaN, 0.1, 'periodic', 'walled')).toEqual([0.3, 0.7]);
    const [ovX, ovY] = computeDraggedObstaclePos(1e308, 1e308, 1e308, 1e308, 'periodic', 'periodic');
    expect(Number.isFinite(ovX) && ovX >= 0 && ovX < 1).toBe(true);
    expect(Number.isFinite(ovY) && ovY >= 0 && ovY < 1).toBe(true);
    expect(computeDraggedObstaclePos(Number.NaN, Number.POSITIVE_INFINITY, 0.1, 0.1, 'walled', 'walled')).toEqual([
      0.5, 0.5,
    ]);
  });
});

describe('formatReynoldsNumber diagnostic formatter', () => {
  it('formats zero, negative, NaN, infinities, laminar, moderate, and high-Re numbers cleanly', async () => {
    const { formatReynoldsNumber } = await import('../ui/pane');
    expect(formatReynoldsNumber(0)).toBe('0');
    expect(formatReynoldsNumber(-42)).toBe('0');
    expect(formatReynoldsNumber(Number.NaN)).toBe('0');
    expect(formatReynoldsNumber(Number.NEGATIVE_INFINITY)).toBe('0');
    expect(formatReynoldsNumber(Number.POSITIVE_INFINITY)).toBe('∞');
    expect(formatReynoldsNumber(12.34)).toBe('12.3');
    expect(formatReynoldsNumber(1450.7)).toBe('1,451');
    expect(formatReynoldsNumber(250000)).toBe('2.50e+5');
  });
});
