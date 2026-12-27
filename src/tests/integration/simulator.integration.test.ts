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

  it('catches NaN/Inf blowup, survives sealed inflow walls, preserves X/Y inflow symmetry, prevents obstacle dye leak, and propels the dipole', async () => {
    const { page, consoleErrors, pageErrors } = await harness.openPage('simRes=64&paused=1');
    try {
      // 1. IEEE-754 exponent NaN/Inf detection works even under fast-math
      const nanResult = await page.evaluate(async () => {
        await window.__marbling!.loadPreset('swirl');
        await window.__marbling!.applyOp({
          type: 'stir',
          x0: 0.3,
          y0: 0.5,
          x1: 0.6,
          y1: 0.5,
          radius: 0.12,
          strength: 1e39,
        });
        const bad = await window.__marbling!.getMetrics();
        await window.__marbling!.loadPreset('swirl');
        const recovered = await window.__marbling!.getMetrics();
        return { bad, recovered };
      });
      expect(nanResult.bad.nanCount).toBeGreaterThan(0);
      expect(nanResult.recovered.nanCount).toBe(0);

      // 2. Completely sealing an inflow channel with a continuous obstacle wall does not blow up
      const sealedMetrics = await page.evaluate(async () => {
        await window.__marbling!.loadPreset('channel-obstacle');
        await window.__marbling!.applyOp({
          type: 'set-obstacle',
          x: 0.5,
          y: 0.0,
          x1: 0.5,
          y1: 1.0,
          radius: 0.05,
          solid: true,
        });
        const midSolid = await window.__marbling!.readField('solid', {
          x: 32,
          y: 32,
          width: 1,
          height: 1,
        });
        const m = await window.__marbling!.step(25);
        return { m, midSolid: midSolid[0] };
      });
      expect(sealedMetrics.midSolid).toBe(1);
      expect(sealedMetrics.m.nanCount).toBe(0);
      expect(sealedMetrics.m.maxSpeed).toBeLessThan(2.0);
      expect(sealedMetrics.m.maxCellDivergence).toBeLessThan(2e-6);

      // 3. X-inflow vs Y-inflow symmetry on symmetric swirl field
      const sym = await page.evaluate(async () => {
        await window.__marbling!.loadPreset('swirl');
        await window.__marbling!.setConfig({ bcX: 'inflow', bcY: 'walled' });
        await window.__marbling!.reset();
        const mx = await window.__marbling!.step(12);

        await window.__marbling!.loadPreset('swirl');
        await window.__marbling!.setConfig({ bcX: 'walled', bcY: 'inflow' });
        await window.__marbling!.reset();
        const my = await window.__marbling!.step(12);
        return { mx, my };
      });
      expect(sym.mx.nanCount).toBe(0);
      expect(sym.my.nanCount).toBe(0);
      expect(Math.abs(sym.mx.kineticEnergy - sym.my.kineticEnergy) / sym.mx.kineticEnergy).toBeLessThan(0.02);

      // 4. Frozen dye inside an obstacle does not leak into surrounding flow
      const leakDiff = await page.evaluate(async () => {
        const runObstacleChannel = async (splatInside: boolean) => {
          await window.__marbling!.loadPreset('channel-obstacle');
          await window.__marbling!.applyOp({ type: 'clear-obstacles' });
          if (splatInside) {
            await window.__marbling!.applyOp({
              type: 'splat-dye',
              x: 0.45,
              y: 0.5,
              radius: 0.07,
              color: [1, 0, 1],
            });
          }
          await window.__marbling!.applyOp({
            type: 'set-obstacle',
            x: 0.45,
            y: 0.5,
            radius: 0.11,
            solid: true,
          });
          await window.__marbling!.step(24);
          return window.__marbling!.readField('dye', { x: 40, y: 24, width: 16, height: 16 });
        };

        const clean = await runObstacleChannel(false);
        const magentaInside = await runObstacleChannel(true);
        let maxDiff = 0;
        for (let i = 0; i < clean.length; i++) {
          maxDiff = Math.max(maxDiff, Math.abs(clean[i] - magentaInside[i]));
        }
        return maxDiff;
      });
      expect(leakDiff).toBeLessThan(1e-4);

      // 5. Lamb-Oseen vortex-pair dipole has nonzero circulation and propels upward (+y)
      const dipoleShift = await page.evaluate(async () => {
        const centroidY = async () => {
          const vort = await window.__marbling!.readField('vort');
          let wSum = 0;
          let wySum = 0;
          for (let j = 0; j < 64; j++) {
            const y = (j + 0.5) / 64;
            for (let i = 0; i < 64; i++) {
              const w = Math.abs(vort[j * 64 + i]);
              if (w > 2.0) {
                wSum += w;
                wySum += w * y;
              }
            }
          }
          return wSum > 0 ? wySum / wSum : 0;
        };
        await window.__marbling!.loadPreset('vortex-pair');
        const y0 = await centroidY();
        await window.__marbling!.step(40);
        const y1 = await centroidY();
        return { y0, y1 };
      });
      expect(dipoleShift.y1 - dipoleShift.y0).toBeGreaterThan(0.08);

      const gpuErrors = await page.evaluate(() => window.__marbling!.getErrors());
      expect(gpuErrors).toEqual([]);
      expect(consoleErrors).toEqual([]);
      expect(pageErrors).toEqual([]);
    } finally {
      await page.close();
    }
  });

  it('validates config/ops strictly, preserves boundaries on resize, replays exported recipes, keeps URL params unclamped, and runs recipes deterministically while unpaused', async () => {
    const { page, consoleErrors, pageErrors } = await harness.openPage(
      'simRes=64&dt=0.05&inflowSpeed=-0.45&paused=1',
    );
    try {
      // Wait past one 4 Hz diagnostics refresh to ensure Tweakpane never clamps out-of-range URL params
      await page.waitForTimeout(350);
      const urlCfg = await page.evaluate(() => window.__marbling!.getConfig());
      expect(urlCfg.dt).toBeCloseTo(0.05, 6);
      expect(urlCfg.inflowSpeed).toBeCloseTo(-0.45, 6);

      // Invalid simRes and unknown recipe op throw without corrupting config
      const validationRes = await page.evaluate(async () => {
        let badResThrew = false;
        try {
          await window.__marbling!.setConfig({ simRes: 300 as 64 });
        } catch {
          badResThrew = true;
        }
        const resAfter = window.__marbling!.getConfig().simRes;

        let badOpThrew = false;
        try {
          await window.__marbling!.applyOp({ type: 'bogus-op' } as never);
        } catch {
          badOpThrew = true;
        }
        return { badResThrew, resAfter, badOpThrew };
      });
      expect(validationRes.badResThrew).toBe(true);
      expect(validationRes.resAfter).toBe(64);
      expect(validationRes.badOpThrew).toBe(true);

      // Resizing grid preserves custom bcX/bcY; combined { preset, bcX } honors explicit bcX
      const bcPreserve = await page.evaluate(async () => {
        await window.__marbling!.loadPreset('swirl');
        await window.__marbling!.setConfig({ bcX: 'walled', bcY: 'walled' });
        await window.__marbling!.setConfig({ simRes: 128 });
        const afterResize = window.__marbling!.getConfig();

        await window.__marbling!.setConfig({ preset: 'channel-obstacle', bcX: 'periodic', simRes: 64 });
        const afterCombo = window.__marbling!.getConfig();
        return { afterResize, afterCombo };
      });
      expect(bcPreserve.afterResize.simRes).toBe(128);
      expect(bcPreserve.afterResize.bcX).toBe('walled');
      expect(bcPreserve.afterResize.bcY).toBe('walled');
      expect(bcPreserve.afterCombo.preset).toBe('channel-obstacle');
      expect(bcPreserve.afterCombo.bcX).toBe('periodic');
      expect(bcPreserve.afterCombo.bcY).toBe('walled');

      // exportRecipe() faithfully reproduces config changes, resets, ops, and steps
      const replayCheck = await page.evaluate(async () => {
        await window.__marbling!.setConfig({ dt: 1 / 60, inflowSpeed: 0.45 });
        await window.__marbling!.loadPreset('swirl');
        await window.__marbling!.setConfig({ bcX: 'walled' });
        await window.__marbling!.reset();
        await window.__marbling!.step(6);
        await window.__marbling!.applyOp({
          type: 'stir',
          x0: 0.25,
          y0: 0.25,
          x1: 0.55,
          y1: 0.65,
          radius: 0.08,
          strength: 1.5,
        });
        const origMetrics = await window.__marbling!.step(6);
        const origCfg = window.__marbling!.getConfig();
        const recipe = window.__marbling!.exportRecipe();

        // Scramble state to another preset/BC before replaying
        await window.__marbling!.loadPreset('channel-obstacle');
        const replayedMetrics = await window.__marbling!.runRecipe(recipe);
        const replayedCfg = window.__marbling!.getConfig();
        return { origMetrics, origCfg, replayedMetrics, replayedCfg, recipe };
      });
      expect(replayCheck.replayedCfg.preset).toBe('swirl');
      expect(replayCheck.replayedCfg.bcX).toBe('walled');
      expect(replayCheck.replayedCfg.bcY).toBe('periodic');
      expect(replayCheck.replayedMetrics.step).toBe(replayCheck.origMetrics.step);
      expect(replayCheck.replayedMetrics.kineticEnergy).toBeCloseTo(
        replayCheck.origMetrics.kineticEnergy,
        5,
      );

      // Unpaused runRecipe() executes without rAF interleaving extra steps
      const unpausedCheck = await page.evaluate(async () => {
        window.__marbling!.pause();
        const pausedM = await window.__marbling!.runRecipe([
          { type: 'preset', name: 'swirl' },
          { type: 'step', count: 8 },
        ]);
        window.__marbling!.resume();
        const liveM = await window.__marbling!.runRecipe([
          { type: 'preset', name: 'swirl' },
          { type: 'step', count: 8 },
        ]);
        window.__marbling!.pause();
        return { pausedM, liveM };
      });
      expect(unpausedCheck.liveM.step).toBe(8);
      expect(unpausedCheck.liveM.kineticEnergy).toBeCloseTo(unpausedCheck.pausedM.kineticEnergy, 5);

      const gpuErrors = await page.evaluate(() => window.__marbling!.getErrors());
      expect(gpuErrors).toEqual([]);
      expect(consoleErrors).toEqual([]);
      expect(pageErrors).toEqual([]);
    } finally {
      await page.close();
    }
  });

  it('fits mobile and short viewports without overflow and handles 2x2 tiled input, multi-touch, and Space-key safety', async () => {
    const { page, consoleErrors, pageErrors } = await harness.openPage('simRes=64&paused=1');
    try {
      // 1. Mobile portrait layout (390x844): toolbar never overflows, canvas stays between HUD and toolbar
      await page.setViewportSize({ width: 390, height: 844 });
      await page.waitForTimeout(100);
      const mobileLayout = await page.evaluate(() => {
        const vw = window.innerWidth;
        const vh = window.innerHeight;
        const tb = document.getElementById('toolbar')!.getBoundingClientRect();
        const hud = document.getElementById('hud-top-left')!.getBoundingClientRect();
        const canvas = document.getElementById('marbling-canvas')!.getBoundingClientRect();
        return { vw, vh, tb, hud, canvas };
      });
      expect(mobileLayout.tb.left).toBeGreaterThanOrEqual(0);
      expect(mobileLayout.tb.right).toBeLessThanOrEqual(mobileLayout.vw + 0.5);
      expect(mobileLayout.tb.bottom).toBeLessThanOrEqual(mobileLayout.vh + 0.5);
      expect(mobileLayout.canvas.top).toBeGreaterThanOrEqual(mobileLayout.hud.bottom - 1);
      expect(mobileLayout.canvas.bottom).toBeLessThanOrEqual(mobileLayout.tb.top + 1);
      expect(mobileLayout.canvas.bottom).toBeLessThanOrEqual(mobileLayout.vh + 0.5);
      expect(mobileLayout.canvas.width).toBeGreaterThan(200);

      // 2. Short desktop viewport (1024x480): tray shrinks cleanly without clipping below viewport
      await page.setViewportSize({ width: 1024, height: 480 });
      await page.waitForTimeout(100);
      const shortLayout = await page.evaluate(() => {
        const vw = window.innerWidth;
        const vh = window.innerHeight;
        const tb = document.getElementById('toolbar')!.getBoundingClientRect();
        const hud = document.getElementById('hud-top-left')!.getBoundingClientRect();
        const canvas = document.getElementById('marbling-canvas')!.getBoundingClientRect();
        return { vw, vh, tb, hud, canvas };
      });
      expect(shortLayout.tb.left).toBeGreaterThanOrEqual(0);
      expect(shortLayout.tb.right).toBeLessThanOrEqual(shortLayout.vw + 0.5);
      expect(shortLayout.canvas.top).toBeGreaterThanOrEqual(shortLayout.hud.bottom - 1);
      expect(shortLayout.canvas.bottom).toBeLessThanOrEqual(shortLayout.tb.top + 1);
      expect(shortLayout.canvas.bottom).toBeLessThanOrEqual(shortLayout.vh + 0.5);

      // 3. Space key never triggers a clicked/focused Reset button
      await page.setViewportSize({ width: 1280, height: 800 });
      await page.waitForTimeout(80);
      await page.click('[data-tool-id="reset"]');
      await page.evaluate(() => window.__marbling!.step(5));
      await page.keyboard.down('Space');
      await page.keyboard.up('Space');
      await page.waitForTimeout(50);
      const stepAfterSpace = await page.evaluate(async () => (await window.__marbling!.getMetrics()).step);
      expect(stepAfterSpace).toBe(5);

      // 4. 2x2 tiled preview click maps bottom-right quadrant center (u=0.75, v=0.25) to tray center (0.5, 0.5)
      await page.evaluate(async () => {
        await window.__marbling!.loadPreset('swirl');
        await window.__marbling!.setConfig({ tiledPreview: true, brushRadius: 0.06 });
      });
      await page.click('[data-tool-id="obstacle"]');
      const rect = await page.evaluate(() => {
        const r = document.getElementById('marbling-canvas')!.getBoundingClientRect();
        return { left: r.left, top: r.top, width: r.width, height: r.height };
      });
      await page.mouse.click(rect.left + rect.width * 0.75, rect.top + rect.height * 0.75);
      await page.waitForTimeout(80);
      const tiledCheck = await page.evaluate(async () => {
        const center = await window.__marbling!.readField('solid', { x: 32, y: 32, width: 1, height: 1 });
        const wrongSpot = await window.__marbling!.readField('solid', { x: 48, y: 16, width: 1, height: 1 });
        return { center: center[0], wrongSpot: wrongSpot[0] };
      });
      expect(tiledCheck.center).toBe(1);
      expect(tiledCheck.wrongSpot).toBe(0);

      // 5. Secondary touch pointerId is ignored while primary pointer is active
      await page.evaluate(async () => {
        await window.__marbling!.setConfig({ tiledPreview: false, brushRadius: 0.05 });
        await window.__marbling!.applyOp({ type: 'clear-obstacles' });
      });
      await page.evaluate(() => {
        const canvas = document.getElementById('marbling-canvas')!;
        const r = canvas.getBoundingClientRect();
        const fire = (type: string, pointerId: number, u: number, v: number) => {
          canvas.dispatchEvent(
            new PointerEvent(type, {
              bubbles: true,
              cancelable: true,
              pointerId,
              pointerType: 'touch',
              button: 0,
              clientX: r.left + u * r.width,
              clientY: r.top + (1 - v) * r.height,
            }),
          );
        };
        fire('pointerdown', 1, 0.2, 0.5);
        fire('pointerdown', 2, 0.8, 0.5);
        fire('pointermove', 2, 0.85, 0.5);
        fire('pointerup', 2, 0.85, 0.5);
        fire('pointerup', 1, 0.2, 0.5);
      });
      await page.waitForTimeout(80);
      const touchCheck = await page.evaluate(async () => {
        const primary = await window.__marbling!.readField('solid', { x: 13, y: 32, width: 1, height: 1 });
        const secondary = await window.__marbling!.readField('solid', { x: 52, y: 32, width: 1, height: 1 });
        return { primary: primary[0], secondary: secondary[0] };
      });
      expect(touchCheck.primary).toBe(1);
      expect(touchCheck.secondary).toBe(0);

      const gpuErrors = await page.evaluate(() => window.__marbling!.getErrors());
      expect(gpuErrors).toEqual([]);
      expect(consoleErrors).toEqual([]);
      expect(pageErrors).toEqual([]);
    } finally {
      await page.close();
    }
  });
});
