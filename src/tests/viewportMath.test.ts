import { describe, expect, it } from 'vitest';
import {
  computeWheelZoomFactor,
  mapCanvasPointToTray,
  mapCanvasStrokeToTray,
  mapCanvasStrokeToTraySegments,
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
});
