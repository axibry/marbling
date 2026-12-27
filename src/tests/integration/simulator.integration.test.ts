import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { launchHeadlessWebGpu, type HeadlessWebGpuHarness } from '../../../scripts/webgpuBrowser';
import type { BoundaryMode, PresetName, ViewMode } from '../../sim/types';

const ROOT_DIR = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../../..');

describe('WebGPU Digital Marbling integration suite', () => {
  let harness: HeadlessWebGpuHarness;

  beforeAll(async () => {
    harness = await launchHeadlessWebGpu(ROOT_DIR);
  });

  afterAll(async () => {
    await harness.close();
  });

  it('boots cleanly via URL deep-link, steps deterministically, and exposes zero GPU errors', async () => {
    const { page, consoleErrors, pageErrors } = await harness.openPage(
      'preset=vortex-pair&simRes=64&seed=77&steps=12&view=vorticity&paused=1',
    );
    try {
      const cfg = await page.evaluate(() => window.__marbling!.getConfig());
      const metrics = await page.evaluate(() => window.__marbling!.getMetrics());
      const gpuErrors = await page.evaluate(() => window.__marbling!.getErrors());
      const isPaused = await page.evaluate(() => window.__marbling!.isPaused());

      expect(isPaused).toBe(true);
      expect(cfg.preset).toBe('vortex-pair');
      expect(cfg.simRes).toBe(64);
      expect(cfg.viewMode).toBe('vorticity');
      expect(metrics.step).toBe(12);
      expect(metrics.nanCount).toBe(0);
      expect(metrics.maxDivergence).toBeLessThan(1e-4);
      expect(metrics.kineticEnergy).toBeGreaterThan(0);
      expect(gpuErrors).toEqual([]);
      expect(consoleErrors).toEqual([]);
      expect(pageErrors).toEqual([]);
    } finally {
      await page.close();
    }
  });

  it('maintains divergence-free projection across all presets and boundary combinations', async () => {
    const { page, consoleErrors, pageErrors } = await harness.openPage('simRes=64&paused=1');
    try {
      const presets: PresetName[] = ['swirl', 'vortex-pair', 'shear-jet', 'channel-obstacle'];
      for (const preset of presets) {
        const metrics = await page.evaluate(async (p) => {
          await window.__marbling!.loadPreset(p);
          return window.__marbling!.step(15);
        }, preset);

        expect(metrics.nanCount, `${preset} nanCount`).toBe(0);
        expect(metrics.maxDivergence, `${preset} maxDivergence`).toBeLessThan(1e-4);
        expect(metrics.kineticEnergy, `${preset} kineticEnergy`).toBeGreaterThan(0);
      }

      // Explicitly verify walled boundaries enforce zero normal velocity on walls
      const bcCases: Array<[BoundaryMode, BoundaryMode]> = [
        ['periodic', 'periodic'],
        ['walled', 'walled'],
        ['inflow', 'walled'],
      ];
      for (const [bcX, bcY] of bcCases) {
        const metrics = await page.evaluate(
          async ({ x, y }) => {
            await window.__marbling!.loadPreset('swirl');
            await window.__marbling!.setConfig({ bcX: x, bcY: y });
            return window.__marbling!.step(10);
          },
          { x: bcX, y: bcY },
        );
        expect(metrics.nanCount, `${bcX}/${bcY} nanCount`).toBe(0);
        expect(metrics.maxDivergence, `${bcX}/${bcY} maxDivergence`).toBeLessThan(1e-4);

        if (bcX === 'walled') {
          const leftWallU = await page.evaluate(() =>
            window.__marbling!.readField('u', { x: 0, y: 0, width: 1, height: 64 }),
          );
          const rightWallU = await page.evaluate(() =>
            window.__marbling!.readField('u', { x: 64, y: 0, width: 1, height: 64 }),
          );
          expect(Math.max(...leftWallU.map(Math.abs))).toBe(0);
          expect(Math.max(...rightWallU.map(Math.abs))).toBe(0);
        }
      }

      const gpuErrors = await page.evaluate(() => window.__marbling!.getErrors());
      expect(gpuErrors).toEqual([]);
      expect(consoleErrors).toEqual([]);
      expect(pageErrors).toEqual([]);
    } finally {
      await page.close();
    }
  });

  it('reproduces deterministic state for identical seeds and executes recipe ops cleanly', async () => {
    const { page } = await harness.openPage('simRes=64&paused=1');
    try {
      const runOnce = async () =>
        page.evaluate(async () => {
          window.__marbling!.setSeed(2026);
          const m = await window.__marbling!.runRecipe([
            { type: 'preset', name: 'swirl' },
            { type: 'set-obstacle', x: 0.5, y: 0.5, radius: 0.1, solid: true },
            { type: 'stir', x0: 0.2, y0: 0.3, x1: 0.35, y1: 0.7, radius: 0.08, strength: 2.0 },
            { type: 'splat-dye', x: 0.75, y: 0.5, radius: 0.08, color: [1, 0, 0] },
            { type: 'step', count: 10 },
          ]);
          const centerSolid = await window.__marbling!.readField('solid', {
            x: 32,
            y: 32,
            width: 1,
            height: 1,
          });
          const centerU = await window.__marbling!.readField('u', {
            x: 32,
            y: 32,
            width: 1,
            height: 1,
          });
          const dyeSample = await window.__marbling!.readField('dye', {
            x: 48,
            y: 32,
            width: 1,
            height: 1,
          });
          return { m, centerSolid, centerU, dyeSample };
        });

      const a = await runOnce();
      const b = await runOnce();

      expect(a.m.nanCount).toBe(0);
      expect(a.m.maxDivergence).toBeLessThan(1e-4);
      expect(a.centerSolid[0]).toBe(1);
      expect(a.centerU[0]).toBe(0);
      // Confirm deterministic match
      expect(a.m.kineticEnergy).toBeCloseTo(b.m.kineticEnergy, 6);
      expect(a.m.enstrophy).toBeCloseTo(b.m.enstrophy, 5);
      expect(a.dyeSample[0]).toBeCloseTo(b.dyeSample[0], 5);

      // Verify capturePNG returns valid PNG data URLs for every debug view mode
      const views: ViewMode[] = ['dye', 'velocity', 'vorticity', 'pressure', 'divergence'];
      for (const viewMode of views) {
        const pngUrl = await page.evaluate(
          (mode) => window.__marbling!.capturePNG({ viewMode: mode, size: 128 }),
          viewMode,
        );
        expect(pngUrl.startsWith('data:image/png;base64,')).toBe(true);
        const bytes = Buffer.from(pngUrl.replace(/^data:image\/png;base64,/, ''), 'base64');
        // PNG magic header: 89 50 4E 47 0D 0A 1A 0A
        expect(bytes.subarray(0, 8).equals(Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]))).toBe(
          true,
        );
        expect(bytes.length).toBeGreaterThan(200);
      }
    } finally {
      await page.close();
    }
  });
});
