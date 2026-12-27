import { describe, expect, it } from 'vitest';
import { mapCanvasPointToTray, mapCanvasStrokeToTray } from '../ui/viewport';

describe('viewport 2x2 tiled coordinate mapping', () => {
  it('passes through coordinates unchanged when tiled preview is disabled', () => {
    expect(mapCanvasPointToTray(0.75, 0.25, false)).toEqual([0.75, 0.25]);
    expect(mapCanvasStrokeToTray(0.2, 0.3, 0.6, 0.8, false)).toEqual({
      x0: 0.2,
      y0: 0.3,
      x1: 0.6,
      y1: 0.8,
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

  it('preserves stroke direction and 2x scale across tile boundaries in 2x2 mode', () => {
    const seg = mapCanvasStrokeToTray(0.49, 0.25, 0.51, 0.27, true);
    expect(seg.x0).toBeCloseTo(0.98, 6);
    expect(seg.y0).toBeCloseTo(0.5, 6);
    expect(seg.x1 - seg.x0).toBeCloseTo(0.04, 6);
    expect(seg.y1 - seg.y0).toBeCloseTo(0.04, 6);
  });
});
