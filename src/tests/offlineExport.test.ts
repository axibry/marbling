import { describe, expect, it } from 'vitest';
import {
  VALID_PRINT_SIZES,
  chooseMaxSafeInkRes,
  computePrintExportPlan,
  preparePrintReplayRecipe,
} from '../sim/offlineExport';
import type { RecipeOp } from '../sim/types';

describe('Offline / tiled 4K-8K print export planner (Milestone 6)', () => {
  it('defines standard print sizes and chooses the largest safe inkRes within GPU storage limits', () => {
    expect(VALID_PRINT_SIZES).toEqual([1024, 2048, 4096, 8192]);
    // 2048^2 * 32 bytes = 134,217,728 bytes (128 MiB)
    expect(chooseMaxSafeInkRes(2048, 256 * 1024 * 1024)).toBe(2048);
    expect(chooseMaxSafeInkRes(2048, 128 * 1024 * 1024)).toBe(2048);
    expect(chooseMaxSafeInkRes(2048, 100 * 1024 * 1024)).toBe(1024);
    expect(chooseMaxSafeInkRes(1024, 30 * 1024 * 1024)).toBe(512);
    expect(chooseMaxSafeInkRes(256, 4 * 1024 * 1024)).toBe(256);
    expect(chooseMaxSafeInkRes(256, 512 * 1024)).toBe(128);
  });

  it('partitions square export sizes into exact, gap-free top-to-bottom UV tiles including non-divisible edge tiles', () => {
    const plan4k = computePrintExportPlan(
      {
        size: 4096,
        dpi: 300,
        tileSize: 1024,
        currentInkRes: 512,
        replayInkRes: 2048,
      },
      { maxStorageBufferBindingSize: 256 * 1024 * 1024, maxTextureDimension2D: 4096 },
    );
    expect(plan4k.size).toBe(4096);
    expect(plan4k.dpi).toBe(300);
    expect(plan4k.tileSize).toBe(1024);
    expect(plan4k.replayInkRes).toBe(2048);
    expect(plan4k.needsReplay).toBe(true);
    expect(plan4k.tiles).toHaveLength(16);

    // Top-left tile maps to fluid top (uvMinY = 0.75..1.0)
    expect(plan4k.tiles[0]).toEqual({
      px: 0,
      py: 0,
      width: 1024,
      height: 1024,
      uvMinX: 0,
      uvMinY: 0.75,
      uvSpanX: 0.25,
      uvSpanY: 0.25,
    });
    // Bottom-right tile maps to fluid bottom (uvMinY = 0..0.25)
    expect(plan4k.tiles[15]).toEqual({
      px: 3072,
      py: 3072,
      width: 1024,
      height: 1024,
      uvMinX: 0.75,
      uvMinY: 0,
      uvSpanX: 0.25,
      uvSpanY: 0.25,
    });

    // Edge-tile coverage for non-divisible tileSize (512 / 192 -> 3x3 tiles: 192, 192, 128)
    const planOdd = computePrintExportPlan(
      {
        size: 512,
        dpi: 600,
        tileSize: 192,
        currentInkRes: 256,
        replayInkRes: 'current',
      },
      { maxStorageBufferBindingSize: 256 * 1024 * 1024, maxTextureDimension2D: 4096 },
    );
    expect(planOdd.needsReplay).toBe(false);
    expect(planOdd.replayInkRes).toBe(256);
    expect(planOdd.tiles).toHaveLength(9);

    const last = planOdd.tiles[8];
    expect(last.px).toBe(384);
    expect(last.py).toBe(384);
    expect(last.width).toBe(128);
    expect(last.height).toBe(128);
    expect(last.uvMinX + last.uvSpanX).toBeCloseTo(1.0, 9);
    expect(last.uvMinY).toBeCloseTo(0.0, 9);

    // Every pixel area sums exactly to size * size
    const totalArea = planOdd.tiles.reduce((s, t) => s + t.width * t.height, 0);
    expect(totalArea).toBe(512 * 512);

    // Validation errors
    expect(() =>
      computePrintExportPlan(
        { size: 64, dpi: 300, currentInkRes: 256 },
        { maxStorageBufferBindingSize: 256 * 1024 * 1024, maxTextureDimension2D: 4096 },
      ),
    ).toThrow(/size/);
    expect(() =>
      computePrintExportPlan(
        { size: 16384, dpi: 300, currentInkRes: 256 },
        { maxStorageBufferBindingSize: 256 * 1024 * 1024, maxTextureDimension2D: 4096 },
      ),
    ).toThrow(/size/);
    expect(() =>
      computePrintExportPlan(
        { size: 1024.5, dpi: 300, currentInkRes: 256 },
        { maxStorageBufferBindingSize: 256 * 1024 * 1024, maxTextureDimension2D: 4096 },
      ),
    ).toThrow(/size/);
    expect(() =>
      computePrintExportPlan(
        { size: 1000, dpi: 300, currentInkRes: 256 },
        { maxStorageBufferBindingSize: 256 * 1024 * 1024, maxTextureDimension2D: 4096 },
      ),
    ).toThrow(/multiple of 64/);
    expect(() =>
      computePrintExportPlan(
        { size: 512, dpi: 300, tileSize: 32, currentInkRes: 256 },
        { maxStorageBufferBindingSize: 256 * 1024 * 1024, maxTextureDimension2D: 4096 },
      ),
    ).toThrow(/tileSize/);
    expect(() =>
      computePrintExportPlan(
        { size: 512, dpi: 300, tileSize: 8192, currentInkRes: 256 },
        { maxStorageBufferBindingSize: 256 * 1024 * 1024, maxTextureDimension2D: 4096 },
      ),
    ).toThrow(/tileSize/);
    expect(() =>
      computePrintExportPlan(
        { size: 512, dpi: 300, tileSize: 256.5, currentInkRes: 256 },
        { maxStorageBufferBindingSize: 256 * 1024 * 1024, maxTextureDimension2D: 4096 },
      ),
    ).toThrow(/tileSize/);
    expect(() =>
      computePrintExportPlan(
        { size: 512, dpi: 0, currentInkRes: 256 },
        { maxStorageBufferBindingSize: 256 * 1024 * 1024, maxTextureDimension2D: 4096 },
      ),
    ).toThrow(/DPI/);
    expect(() =>
      computePrintExportPlan(
        { size: 512, dpi: 300, currentInkRes: 256, replayInkRes: 300 as 256 },
        { maxStorageBufferBindingSize: 256 * 1024 * 1024, maxTextureDimension2D: 4096 },
      ),
    ).toThrow(/replayInkRes/);
    expect(chooseMaxSafeInkRes(2048, 64 * 1024)).toBe(64);
    expect(chooseMaxSafeInkRes(2048, Number.NaN)).toBe(64);
  });

  it('clamps default tileSize to maxTextureDimension2D and clamps replayInkRes to device binding limit', () => {
    const plan = computePrintExportPlan(
      {
        size: 8192,
        dpi: 300,
        currentInkRes: 512,
        replayInkRes: 2048,
      },
      { maxStorageBufferBindingSize: 64 * 1024 * 1024, maxTextureDimension2D: 512 },
    );
    expect(plan.tileSize).toBe(512);
    expect(plan.replayInkRes).toBe(1024);
    expect(plan.needsReplay).toBe(true);
    expect(plan.tiles).toHaveLength(256);
  });

  it('rewrites inkRes (and optional simRes) immutably for print-resolution recipe replay', () => {
    expect(preparePrintReplayRecipe([], 1024)).toEqual([]);

    const ops: RecipeOp[] = [
      { type: 'config', patch: { simRes: 128, inkRes: 256, dt: 1 / 60 } },
      { type: 'preset', name: 'stone' },
      { type: 'config', patch: { inkRes: 512, damping: 0.05 } },
      { type: 'comb-pattern', name: 'truchet' },
    ];
    const rewritten = preparePrintReplayRecipe(ops, 2048, 256);
    expect(rewritten[0]).toEqual({
      type: 'config',
      patch: { simRes: 256, inkRes: 2048, dt: 1 / 60 },
    });
    expect(rewritten[2]).toEqual({
      type: 'config',
      patch: { inkRes: 2048, damping: 0.05 },
    });
    // Input must remain untouched
    expect((ops[0] as Extract<RecipeOp, { type: 'config' }>).patch.inkRes).toBe(256);
    expect((ops[0] as Extract<RecipeOp, { type: 'config' }>).patch.simRes).toBe(128);

    // Leading config op omitting simRes still receives targetSimRes
    const wfOps: RecipeOp[] = [
      { type: 'config', patch: { dt: 1 / 60 } },
      { type: 'workflow', name: 'jovian-bands', seed: 7 },
    ];
    const wfRewritten = preparePrintReplayRecipe(wfOps, 1024, 128);
    expect(wfRewritten[0]).toEqual({
      type: 'config',
      patch: { dt: 1 / 60, inkRes: 1024, simRes: 128 },
    });
    expect(wfRewritten[1]).toEqual({ type: 'workflow', name: 'jovian-bands', seed: 7 });

    // Recipe without leading config op gets one prepended
    const noConfig: RecipeOp[] = [{ type: 'preset', name: 'swirl' }];
    const prepended = preparePrintReplayRecipe(noConfig, 1024);
    expect(prepended[0]).toEqual({ type: 'config', patch: { inkRes: 1024 } });
    expect(prepended[1]).toEqual({ type: 'preset', name: 'swirl' });
  });
});
