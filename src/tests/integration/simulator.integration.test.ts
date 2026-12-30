import path from 'node:path';
import { fileURLToPath } from 'node:url';
import type { Page } from 'playwright-core';
import { afterAll, beforeAll, beforeEach, describe, expect, it } from 'vitest';
import { launchHeadlessWebGpu, type HeadlessWebGpuHarness } from '../../../scripts/webgpuBrowser';
import type { BoundaryMode, PresetName, ViewMode } from '../../sim/types';

const ROOT_DIR = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../../..');

describe('WebGPU Digital Marbling integration suite', () => {
  let harness: HeadlessWebGpuHarness;
  let sharedPage: Page;
  let sharedConsoleErrors: string[];
  let sharedPageErrors: string[];

  beforeAll(async () => {
    harness = await launchHeadlessWebGpu(ROOT_DIR);
    const opened = await harness.openPage('simRes=64&inkRes=64&paused=1', {
      viewport: { width: 1280, height: 800 },
    });
    sharedPage = opened.page;
    sharedConsoleErrors = opened.consoleErrors;
    sharedPageErrors = opened.pageErrors;
  });

  beforeEach(async () => {
    sharedConsoleErrors.length = 0;
    sharedPageErrors.length = 0;
    await sharedPage.evaluate(async () => {
      window.__marbling!.pause();
      await window.__marbling!.setConfig({
        simRes: 64,
        inkRes: 64,
        advectionMode: 'lfm',
        dt: 1 / 60,
        damping: 0.02,
        viscosity: 0,
        inflowSpeed: 0.45,
        mgpcgIters: 10,
        tiledPreview: false,
      });
    });
  });

  afterAll(async () => {
    await sharedPage.close();
    await harness.close();
  });

  it('boots cleanly via URL deep-link, steps deterministically, and exposes zero GPU errors', async () => {
    const { page, consoleErrors, pageErrors } = await harness.openPage(
      'preset=vortex-pair&simRes=64&inkRes=64&seed=77&steps=12&view=vorticity&paused=1',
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
    const page = sharedPage;
    const presets: PresetName[] = ['swirl', 'vortex-pair', 'shear-jet', 'channel-obstacle'];
    for (const preset of presets) {
      const metrics = await page.evaluate(async (p) => {
        return window.__marbling!.runRecipe([
          { type: 'preset', name: p },
          { type: 'step', count: 10 },
        ]);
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
        async ({ x, y }) =>
          window.__marbling!.runRecipe([
            { type: 'config', patch: { bcX: x, bcY: y } },
            { type: 'preset', name: 'swirl', keepBoundaries: true },
            { type: 'step', count: 8 },
          ]),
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
    expect(sharedConsoleErrors).toEqual([]);
    expect(sharedPageErrors).toEqual([]);
  });

  it('reproduces deterministic state for identical seeds and executes recipe ops cleanly', async () => {
    const page = sharedPage;
    const runOnce = async () =>
      page.evaluate(async () => {
        window.__marbling!.setSeed(2026);
        const m = await window.__marbling!.runRecipe([
          { type: 'preset', name: 'swirl' },
          { type: 'add-obstacle', obstacle: { shape: 'circle', x: 0.5, y: 0.5, radius: 0.1 } },
          { type: 'stir', x0: 0.2, y0: 0.3, x1: 0.35, y1: 0.7, radius: 0.08, strength: 2.0 },
          { type: 'splat-dye', x: 0.75, y: 0.5, radius: 0.08, pigment: 3 },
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
    expect(a.m.maxCellDivergence / Math.max(1, a.m.maxSpeed)).toBeLessThan(2e-6);
    expect(a.m.maxDivergence).toBeLessThan(3e-4);
    expect(a.centerSolid[0]).toBe(1);
    expect(a.centerU[0]).toBe(0);
    // Confirm deterministic match
    expect(a.m.kineticEnergy).toBeCloseTo(b.m.kineticEnergy, 6);
    expect(a.m.enstrophy).toBeCloseTo(b.m.enstrophy, 5);
    expect(a.dyeSample[0]).toBeCloseTo(b.dyeSample[0], 5);

    // Verify capturePNG returns valid, distinct PNGs across all 7 view modes (all 4 fragment pipelines)
    const views: ViewMode[] = [
      'dye',
      'thickness',
      'displacement',
      'velocity',
      'vorticity',
      'pressure',
      'divergence',
    ];
    const captured = new Map<ViewMode, string>();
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
      captured.set(viewMode, pngUrl);
    }
    // Verify shared pipelines (fs_ink and fs_scalar) bind distinct buffers/modes without stale cache hits
    expect(captured.get('dye')).not.toBe(captured.get('thickness'));
    expect(captured.get('vorticity')).not.toBe(captured.get('pressure'));
    expect(captured.get('vorticity')).not.toBe(captured.get('divergence'));
    expect(captured.get('pressure')).not.toBe(captured.get('divergence'));
    // Invalid viewMode passed to capturePNG throws a clear validation error
    const badViewErr = await page.evaluate(async () => {
      try {
        await window.__marbling!.capturePNG({ viewMode: 'bogus' as ViewMode, size: 64 });
        return null;
      } catch (err) {
        return err instanceof Error ? err.message : String(err);
      }
    });
    expect(badViewErr).toMatch(/Invalid viewMode/);
    expect(await page.evaluate(() => window.__marbling!.getErrors())).toEqual([]);
    expect(sharedConsoleErrors).toEqual([]);
    expect(sharedPageErrors).toEqual([]);
  });

  it('catches pure NaN/Inf in velocity and dye, enforces 1-connected unsealed parametric obstacles (including NACA airfoil), preserves exact X/Y inflow symmetry, prevents obstacle dye leak, computes full wall vorticity, and propels the dipole', async () => {
    const page = sharedPage;
    // 1. IEEE-754 exponent check catches pure NaN (not just Inf!) in both velocity and dye
    const nanResult = await page.evaluate(async () => {
      await window.__marbling!.loadPreset('swirl');
      await window.__marbling!.__injectNaNForTest('u');
      const velNan = await window.__marbling!.getMetrics();

        await window.__marbling!.loadPreset('swirl');
        await window.__marbling!.__injectNaNForTest('dye');
        const dyeNan = await window.__marbling!.getMetrics();

        await window.__marbling!.loadPreset('swirl');
        const recovered = await window.__marbling!.getMetrics();
        return { velNan, dyeNan, recovered };
      });
      expect(nanResult.velNan.nanCount).toBeGreaterThan(0);
      expect(nanResult.dyeNan.nanCount).toBeGreaterThan(0);
      expect(nanResult.recovered.nanCount).toBe(0);

      // 2. Parametric obstacles reject domain-sealing walls and solve cleanly around a tilted NACA airfoil
      const airfoilRes = await page.evaluate(async () => {
        await window.__marbling!.loadPreset('channel-obstacle');
        let rejectedSealingWall = false;
        try {
          await window.__marbling!.applyOp({
            type: 'set-obstacles',
            obstacles: [
              { shape: 'ellipse', x: 0.5, y: 0.25, radius: 0.25, aspect: 0.2, angle: Math.PI / 2 },
              { shape: 'ellipse', x: 0.5, y: 0.75, radius: 0.25, aspect: 0.2, angle: Math.PI / 2 },
            ],
          });
        } catch {
          rejectedSealingWall = true;
        }
        // Preset obstacle remains intact after rejected set-obstacles
        const intactCount = window.__marbling!.getObstacles().length;

        await window.__marbling!.applyOp({
          type: 'set-obstacles',
          obstacles: [{ shape: 'airfoil', x: 0.45, y: 0.5, radius: 0.14, aspect: 0.24, angle: 0.2 }],
        });
        const foilSolid = await window.__marbling!.readField('solid', {
          x: 27,
          y: 32,
          width: 1,
          height: 1,
        });
        const m = await window.__marbling!.step(25);
        return { rejectedSealingWall, intactCount, foilSolid: foilSolid[0], m };
      });
      expect(airfoilRes.rejectedSealingWall).toBe(true);
      expect(airfoilRes.intactCount).toBe(1);
      expect(airfoilRes.foilSolid).toBe(1);
      expect(airfoilRes.m.nanCount).toBe(0);
      expect(airfoilRes.m.maxSpeed).toBeLessThan(2.5);
      expect(airfoilRes.m.maxCellDivergence / Math.max(1, airfoilRes.m.maxSpeed)).toBeLessThan(2e-6);

      // 3. Exact X-inflow vs Y-inflow symmetry with mirrored initial velocity & stir
      const sym = await page.evaluate(async () => {
        // Start from quiescent walled box by loading channel-obstacle, clearing obstacles, setting inflowSpeed=0 + step?
        // Even cleaner: use exact transposed stir on an inflowSpeed=0.45 uniform inflow channel (initial u=0, v=0 after clear)
        await window.__marbling!.loadPreset('swirl');
        await window.__marbling!.setConfig({ bcX: 'inflow', bcY: 'walled', inflowSpeed: 0.45, damping: 1000 });
        await window.__marbling!.step(2);
        await window.__marbling!.setConfig({ damping: 0.02 });
        await window.__marbling!.applyOp({
          type: 'stir',
          x0: 0.25,
          y0: 0.35,
          x1: 0.25,
          y1: 0.65,
          radius: 0.1,
          strength: 1.8,
        });
        const mx = await window.__marbling!.step(12);

        await window.__marbling!.loadPreset('swirl');
        await window.__marbling!.setConfig({ bcX: 'walled', bcY: 'inflow', inflowSpeed: 0.45, damping: 1000 });
        await window.__marbling!.step(2);
        await window.__marbling!.setConfig({ damping: 0.02 });
        await window.__marbling!.applyOp({
          type: 'stir',
          x0: 0.35,
          y0: 0.25,
          x1: 0.65,
          y1: 0.25,
          radius: 0.1,
          strength: 1.8,
        });
        const my = await window.__marbling!.step(12);
        return { mx, my };
      });
      expect(sym.mx.nanCount).toBe(0);
      expect(sym.my.nanCount).toBe(0);
      expect(Math.abs(sym.mx.kineticEnergy - sym.my.kineticEnergy) / sym.mx.kineticEnergy).toBeLessThan(0.002);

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
              pigment: 4,
            });
          }
          await window.__marbling!.applyOp({
            type: 'add-obstacle',
            obstacle: { shape: 'circle', x: 0.45, y: 0.5, radius: 0.11 },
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

      // 5. Wall-adjacent vorticity uses 1-cell span (not half-valued) on shear-jet
      const wallVort = await page.evaluate(async () => {
        await window.__marbling!.loadPreset('shear-jet');
        const col = await window.__marbling!.readField('vort', { x: 16, y: 0, width: 1, height: 4 });
        return { j0: Math.abs(col[0]), j1: Math.abs(col[1]) };
      });
      // For u(y) = 0.65 * sin(4*pi*y), |du/dy| peaks near y=0 (~8.17); wall cell j=0 must match j=1 closely (not 0.5x)
      expect(wallVort.j0 / wallVort.j1).toBeGreaterThan(0.85);
      expect(wallVort.j0 / wallVort.j1).toBeLessThan(1.15);

      // 6. Smooth periodic Lamb-Oseen vortex-pair dipole has zero edge vortex sheets and propels upward (+y)
      const dipoleCheck = await page.evaluate(async () => {
        const inspectVort = async () => {
          const vort = await window.__marbling!.readField('vort');
          let wSum = 0;
          let wySum = 0;
          let maxCore = 0;
          let maxEdge = 0;
          for (let j = 0; j < 64; j++) {
            const y = (j + 0.5) / 64;
            for (let i = 0; i < 64; i++) {
              const x = (i + 0.5) / 64;
              const w = Math.abs(vort[j * 64 + i]);
              maxCore = Math.max(maxCore, w);
              if (x < 0.15 || x > 0.85 || y > 0.72) {
                maxEdge = Math.max(maxEdge, w);
              }
              if (w > 2.0) {
                wSum += w;
                wySum += w * y;
              }
            }
          }
          return { centroidY: wSum > 0 ? wySum / wSum : 0, maxCore, maxEdge };
        };
        await window.__marbling!.loadPreset('vortex-pair');
        const v0 = await inspectVort();
        await window.__marbling!.step(40);
        const v1 = await inspectVort();
        return { v0, v1 };
      });
      expect(dipoleCheck.v0.maxEdge / dipoleCheck.v0.maxCore).toBeLessThan(0.01);
      expect(dipoleCheck.v1.centroidY - dipoleCheck.v0.centroidY).toBeGreaterThan(0.08);

      // 7. Channel-obstacle inflow stays irrotational (no artificial vertical vortex sheet at x = U_0 * t)
      const inflowSmooth = await page.evaluate(async () => {
        await window.__marbling!.loadPreset('channel-obstacle');
        await window.__marbling!.step(12);
        const vort = await window.__marbling!.readField('vort');
        const v0 = await window.__marbling!.readField('v', { x: 0, y: 0, width: 1, height: 65 });
        const v1 = await window.__marbling!.readField('v', { x: 1, y: 0, width: 1, height: 65 });
        let maxUpstreamVort = 0;
        let maxCylVort = 0;
        for (let j = 0; j < 64; j++) {
          for (let i = 0; i < 64; i++) {
            const x = (i + 0.5) / 64;
            const w = Math.abs(vort[j * 64 + i]);
            if (x >= 0.02 && x <= 0.14) maxUpstreamVort = Math.max(maxUpstreamVort, w);
            if (x >= 0.18 && x <= 0.40) maxCylVort = Math.max(maxCylVort, w);
          }
        }
        return {
          maxUpstreamVort,
          maxCylVort,
          maxV0: Math.max(...v0.map(Math.abs)),
          maxV1: Math.max(...v1.map(Math.abs)),
        };
      });
      expect(inflowSmooth.maxCylVort).toBeGreaterThan(10);
      expect(inflowSmooth.maxUpstreamVort / inflowSmooth.maxCylVort).toBeLessThan(0.01);
      expect(inflowSmooth.maxV0).toBeGreaterThan(0.02);
      expect(Math.abs(inflowSmooth.maxV0 - inflowSmooth.maxV1) / inflowSmooth.maxV1).toBeLessThan(0.05);

      const gpuErrors = await page.evaluate(() => window.__marbling!.getErrors());
      expect(gpuErrors).toEqual([]);
      expect(sharedConsoleErrors).toEqual([]);
      expect(sharedPageErrors).toEqual([]);
  });

  it('validates config/ops strictly, preserves boundaries on resize, replays recipes across scrambled state, keeps URL params unclamped, and runs safely while unpaused', async () => {
    const { page, consoleErrors, pageErrors } = await harness.openPage(
      'simRes=64&inkRes=64&dt=0.05&inflowSpeed=-0.45&paused=1',
    );
    try {
      // Wait for the initial diagnostics refresh to complete and verify Tweakpane never clamps out-of-range URL params
      await page.waitForFunction(
        () => {
          const rows = Array.from(document.querySelectorAll('.tp-lblv'));
          const keRow = rows.find((el) => el.textContent?.includes('Kinetic E'));
          const val = parseFloat(keRow?.querySelector('input')?.value ?? '0');
          return Number.isFinite(val) && val > 0.01;
        },
        undefined,
        { timeout: 5000 },
      );
      const urlCfg = await page.evaluate(() => window.__marbling!.getConfig());
      expect(urlCfg.dt).toBeCloseTo(0.05, 6);
      expect(urlCfg.inflowSpeed).toBeCloseTo(-0.45, 6);

      // Invalid simRes, unknown/typo config key, undefined value, NaN dt, incomplete/NaN ops all reject cleanly
      const validationRes = await page.evaluate(async () => {
        const rejects = async (fn: () => Promise<unknown>) => {
          try {
            await fn();
            return false;
          } catch {
            return true;
          }
        };
        const badResThrew = await rejects(() => window.__marbling!.setConfig({ simRes: 300 as 64 }));
        const badKeyThrew = await rejects(() =>
          window.__marbling!.setConfig({ bcx: 'walled' } as never),
        );
        const undefinedDtThrew = await rejects(() =>
          window.__marbling!.setConfig({ dt: undefined } as never),
        );
        const badStepThrew = await rejects(() =>
          window.__marbling!.applyOp({ type: 'step', count: -2 }),
        );
        const nanStepDtThrew = await rejects(() => window.__marbling!.step(2, Number.NaN));
        const negStepCountThrew = await rejects(() => window.__marbling!.step(-1));
        const badOpThrew = await rejects(() =>
          window.__marbling!.applyOp({ type: 'bogus-op' } as never),
        );
        const missingStrengthThrew = await rejects(() =>
          window.__marbling!.applyOp({
            type: 'stir',
            x0: 0.2,
            y0: 0.2,
            x1: 0.5,
            y1: 0.5,
            radius: 0.08,
          } as never),
        );
        const nanStrengthThrew = await rejects(() =>
          window.__marbling!.applyOp({
            type: 'stir',
            x0: 0.2,
            y0: 0.2,
            x1: 0.5,
            y1: 0.5,
            radius: 0.08,
            strength: Number.NaN,
          }),
        );
        const badProjectFlagThrew = await rejects(() =>
          window.__marbling!.applyOp({
            type: 'stir',
            x0: 0.2,
            y0: 0.2,
            x1: 0.5,
            y1: 0.5,
            radius: 0.08,
            strength: 1.0,
            project: 'yes' as never,
          }),
        );
        const mAfter = await window.__marbling!.step(1);
        const cfgAfter = window.__marbling!.getConfig() as unknown as Record<string, unknown>;
        return {
          badResThrew,
          badKeyThrew,
          undefinedDtThrew,
          badStepThrew,
          nanStepDtThrew,
          negStepCountThrew,
          badOpThrew,
          missingStrengthThrew,
          nanStrengthThrew,
          badProjectFlagThrew,
          nanCountAfter: mAfter.nanCount,
          resAfter: cfgAfter.simRes,
          dtAfter: cfgAfter.dt,
          hasTypoKey: 'bcx' in cfgAfter,
        };
      });
      expect(validationRes.badResThrew).toBe(true);
      expect(validationRes.badKeyThrew).toBe(true);
      expect(validationRes.undefinedDtThrew).toBe(true);
      expect(validationRes.badStepThrew).toBe(true);
      expect(validationRes.nanStepDtThrew).toBe(true);
      expect(validationRes.negStepCountThrew).toBe(true);
      expect(validationRes.badOpThrew).toBe(true);
      expect(validationRes.missingStrengthThrew).toBe(true);
      expect(validationRes.nanStrengthThrew).toBe(true);
      expect(validationRes.badProjectFlagThrew).toBe(true);
      expect(validationRes.nanCountAfter).toBe(0);
      expect(validationRes.resAfter).toBe(64);
      expect(validationRes.dtAfter).toBeCloseTo(0.05, 6);
      expect(validationRes.hasTypoKey).toBe(false);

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

      // exportRecipe() reproduces exact state even when replayed onto a completely scrambled session
      // and repeated replay + re-export does NOT double recipe length
      const replayCheck = await page.evaluate(async () => {
        await window.__marbling!.setConfig({
          simRes: 64,
          dt: 1 / 60,
          damping: 0.02,
          viscosity: 0.0,
          inflowSpeed: 0.45,
          seed: 42,
        });
        await window.__marbling!.loadPreset('swirl');
        await window.__marbling!.setConfig({ bcX: 'walled' });
        await window.__marbling!.reset();
        await window.__marbling!.applyOp({ type: 'step', count: 6.8 });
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
        const recipe = window.__marbling!.exportRecipe();

        // Scramble simRes, damping, viscosity, seed, boundaries, and preset before replaying
        await window.__marbling!.setConfig({
          simRes: 128,
          damping: 2.0,
          viscosity: 0.005,
          seed: 999,
          preset: 'channel-obstacle',
        });
        const replayedMetrics = await window.__marbling!.runRecipe(recipe);
        const replayedCfg = window.__marbling!.getConfig();
        const replayedRecipe = window.__marbling!.exportRecipe();
        const thirdMetrics = await window.__marbling!.runRecipe(replayedRecipe);
        const thirdRecipe = window.__marbling!.exportRecipe();
        return {
          origMetrics,
          replayedMetrics,
          thirdMetrics,
          replayedCfg,
          recipeLen: recipe.length,
          replayedRecipeLen: replayedRecipe.length,
          thirdRecipeLen: thirdRecipe.length,
        };
      });
      expect(replayCheck.replayedCfg.simRes).toBe(64);
      expect(replayCheck.replayedCfg.preset).toBe('swirl');
      expect(replayCheck.replayedCfg.bcX).toBe('walled');
      expect(replayCheck.replayedCfg.bcY).toBe('periodic');
      expect(replayCheck.replayedCfg.damping).toBeCloseTo(0.02, 6);
      expect(replayCheck.replayedCfg.viscosity).toBeCloseTo(0.0, 6);
      expect(replayCheck.replayedCfg.seed).toBe(42);
      // 6.8 floored to 6 + 6 = 12 steps
      expect(replayCheck.origMetrics.step).toBe(12);
      expect(replayCheck.replayedMetrics.step).toBe(12);
      expect(replayCheck.thirdMetrics.step).toBe(12);
      expect(replayCheck.replayedMetrics.kineticEnergy).toBeCloseTo(
        replayCheck.origMetrics.kineticEnergy,
        5,
      );
      expect(replayCheck.replayedRecipeLen).toBe(replayCheck.recipeLen);
      expect(replayCheck.thirdRecipeLen).toBe(replayCheck.recipeLen);

      // Unpaused determinism & concurrency: let rAF actively step first, then runRecipe + resize + readbacks
      const pausedM = await page.evaluate(async () => {
        window.__marbling!.pause();
        const m = await window.__marbling!.runRecipe([
          { type: 'preset', name: 'swirl' },
          { type: 'step', count: 8 },
        ]);
        window.__marbling!.resume();
        return m;
      });
      // Wait deterministically until the live rAF loop advances at least one step past step 8
      await page.waitForFunction(
        () => {
          const rows = Array.from(document.querySelectorAll('.tp-lblv'));
          const stepRow = rows.find((el) => el.textContent?.includes('Step') && !el.textContent?.includes('Step ms'));
          const stepVal = parseInt(stepRow?.querySelector('input')?.value ?? '0', 10);
          return Number.isFinite(stepVal) && stepVal > 8;
        },
        undefined,
        { timeout: 10000 },
      );
      const unpausedCheck = await page.evaluate(async (expectedPausedM) => {
        const liveM = await window.__marbling!.runRecipe([
          { type: 'preset', name: 'swirl' },
          { type: 'step', count: 8 },
        ]);
        // Concurrent resize + metrics + field readback while unpaused must serialize cleanly
        const [, mResize, pSample] = await Promise.all([
          window.__marbling!.setConfig({ simRes: 128 }),
          window.__marbling!.getMetrics(),
          window.__marbling!.readField('p', { x: 0, y: 0, width: 4, height: 4 }),
        ]);
        window.__marbling!.pause();
        return { pausedM: expectedPausedM, liveM, mResize, pLen: pSample.length };
      }, pausedM);
      expect(unpausedCheck.liveM.step).toBe(8);
      expect(unpausedCheck.liveM.kineticEnergy).toBeCloseTo(unpausedCheck.pausedM.kineticEnergy, 5);
      expect(unpausedCheck.mResize.simRes).toBe(128);
      expect(unpausedCheck.mResize.nanCount).toBe(0);
      expect(unpausedCheck.pLen).toBe(16);

      const gpuErrors = await page.evaluate(() => window.__marbling!.getErrors());
      expect(gpuErrors).toEqual([]);
      expect(consoleErrors).toEqual([]);
      expect(pageErrors).toEqual([]);
    } finally {
      await page.close();
    }
  });

  it('fits fresh mobile portrait/landscape and short viewports without overflow, and handles 2x2 cross-seam strokes, cursor ring, segment dye, multi-touch recovery, and Space-key guards', async () => {
    // 1. Fresh mobile portrait load (390x844) with long HUD label ("divergence"): pane starts collapsed, no HUD/pane overlap or text overflow
    {
      const { page, consoleErrors, pageErrors } = await harness.openPage(
        'simRes=64&inkRes=64&view=divergence&paused=1',
        { viewport: { width: 390, height: 844 } },
      );
      try {
        await page.evaluate(
          () => new Promise<void>((r) => requestAnimationFrame(() => requestAnimationFrame(() => r()))),
        );
        const m = await page.evaluate(() => {
          const vw = window.innerWidth;
          const vh = window.innerHeight;
          const tb = document.getElementById('toolbar')!.getBoundingClientRect();
          const hud = document.getElementById('hud-top-left')!.getBoundingClientRect();
          const hudHelpBtn = document.getElementById('hud-help-btn')!.getBoundingClientRect();
          const pane = document.getElementById('pane-host')!.getBoundingClientRect();
          const canvas = document.getElementById('marbling-canvas')!.getBoundingClientRect();
          const bootEl = document.getElementById('boot-loading');
          const bootDismissed = Boolean(
            bootEl && (bootEl.hidden || bootEl.classList.contains('is-hiding')),
          );
          const hasLegacyStats = document.getElementById('hud-status') !== null;
          return { vw, vh, tb, hud, hudHelpBtn, pane, canvas, bootDismissed, hasLegacyStats };
        });
        expect(m.bootDismissed).toBe(true);
        expect(m.hasLegacyStats).toBe(false);
        expect(m.pane.height).toBeLessThan(40);
        expect(m.pane.width).toBeLessThanOrEqual(125);
        expect(m.hud.right).toBeLessThanOrEqual(m.pane.left + 1);
        expect(m.hudHelpBtn.right).toBeLessThanOrEqual(m.hud.right + 1);
        expect(m.tb.left).toBeGreaterThanOrEqual(0);
        expect(m.tb.right).toBeLessThanOrEqual(m.vw + 0.5);
        expect(m.tb.bottom).toBeLessThanOrEqual(m.vh + 0.5);
        expect(m.canvas.top).toBeGreaterThanOrEqual(m.hud.bottom - 1);
        expect(m.canvas.bottom).toBeLessThanOrEqual(m.tb.top + 1);
        expect(m.canvas.bottom).toBeLessThanOrEqual(m.vh + 0.5);
        expect(m.canvas.width).toBeGreaterThan(200);

        // Verify '?' help popover toggles cleanly, links to GitHub, and closes on Escape
        await page.waitForFunction(() => document.getElementById('boot-loading')?.hidden === true);
        await page.click('#hud-help-btn');
        const helpOpen = await page.evaluate(() => {
          const popover = document.getElementById('hud-help-popover')!;
          const link = popover.querySelector<HTMLAnchorElement>('a.hud-help-link');
          return {
            hidden: popover.hidden,
            expanded: document.getElementById('hud-help-btn')!.getAttribute('aria-expanded'),
            textLen: (popover.querySelector('.hud-help-text')?.textContent ?? '').trim().length,
            href: link?.getAttribute('href') ?? '',
          };
        });
        expect(helpOpen.hidden).toBe(false);
        expect(helpOpen.expanded).toBe('true');
        expect(helpOpen.textLen).toBeGreaterThan(20);
        expect(helpOpen.href).toBe('https://github.com/axibry/marbling');
        await page.keyboard.press('Escape');
        const helpClosed = await page.evaluate(() => ({
          hidden: document.getElementById('hud-help-popover')!.hidden,
          expanded: document.getElementById('hud-help-btn')!.getAttribute('aria-expanded'),
        }));
        expect(helpClosed.hidden).toBe(true);
        expect(helpClosed.expanded).toBe('false');

        // Landscape mobile (844x390)
        await page.setViewportSize({ width: 844, height: 390 });
        await page.waitForFunction(() => window.innerWidth === 844 && window.innerHeight === 390);
        await page.evaluate(
          () => new Promise<void>((r) => requestAnimationFrame(() => requestAnimationFrame(() => r()))),
        );
        const land = await page.evaluate(() => {
          const vw = window.innerWidth;
          const vh = window.innerHeight;
          const tb = document.getElementById('toolbar')!.getBoundingClientRect();
          const hud = document.getElementById('hud-top-left')!.getBoundingClientRect();
          const canvas = document.getElementById('marbling-canvas')!.getBoundingClientRect();
          return { vw, vh, tb, hud, canvas };
        });
        expect(land.tb.right).toBeLessThanOrEqual(land.vw + 0.5);
        expect(land.canvas.top).toBeGreaterThanOrEqual(land.hud.bottom - 1);
        expect(land.canvas.bottom).toBeLessThanOrEqual(land.tb.top + 1);
        expect(land.canvas.bottom).toBeLessThanOrEqual(land.vh + 0.5);

        expect(await page.evaluate(() => window.__marbling!.getErrors())).toEqual([]);
        expect(consoleErrors).toEqual([]);
        expect(pageErrors).toEqual([]);
      } finally {
        await page.close();
      }
    }

    // 2. Desktop short viewport, Space-key focus guards, 2x2 cross-seam & cursor ring, segment dye, and multi-touch + lostpointercapture
    const page = sharedPage;
    try {
      await page.bringToFront();
      await page.setViewportSize({ width: 1024, height: 480 });
      await page.waitForFunction(() => window.innerWidth === 1024 && window.innerHeight === 480);
      await page.evaluate(
        () => new Promise<void>((r) => requestAnimationFrame(() => requestAnimationFrame(() => r()))),
      );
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

      // Keyboard-focused Reset button + Space must NOT trigger Reset
      await page.setViewportSize({ width: 1280, height: 800 });
      await page.waitForFunction(() => window.innerWidth === 1280 && window.innerHeight === 800);
      await page.evaluate(
        () => new Promise<void>((r) => requestAnimationFrame(() => requestAnimationFrame(() => r()))),
      );
      await page.evaluate(async () => {
        await window.__marbling!.reset();
        await window.__marbling!.step(5);
      });
      await page.evaluate(() => {
        (document.querySelector('[data-tool-id="reset"]') as HTMLButtonElement).focus();
      });
      await page.keyboard.down('Space');
      await page.keyboard.up('Space');
      await page.evaluate(
        () => new Promise<void>((r) => requestAnimationFrame(() => requestAnimationFrame(() => r()))),
      );
      expect(await page.evaluate(async () => (await window.__marbling!.getMetrics()).step)).toBe(5);

      // Focused visible Tweakpane checkbox (2x2 Tiled) + Space must NOT toggle tiledPreview
      const checkboxSafe = await page.evaluate(() => {
        const cbs = Array.from(
          document.querySelectorAll<HTMLInputElement>('#pane-host input[type="checkbox"]'),
        );
        const cb = cbs.find((el) => el.offsetParent !== null) ?? null;
        if (!cb) return false;
        cb.focus();
        return document.activeElement === cb;
      });
      expect(checkboxSafe).toBe(true);
      await page.keyboard.down('Space');
      await page.keyboard.up('Space');
      await page.evaluate(
        () => new Promise<void>((r) => requestAnimationFrame(() => requestAnimationFrame(() => r()))),
      );
      expect(await page.evaluate(() => window.__marbling!.getConfig().tiledPreview)).toBe(false);

      // Cursor ring diameter halves when tiledPreview toggles from false to true
      await page.click('[data-tool-id="stir"]');
      const rect = await page.evaluate(() => {
        const r = document.getElementById('marbling-canvas')!.getBoundingClientRect();
        return { left: r.left, top: r.top, width: r.width, height: r.height };
      });
      await page.mouse.move(rect.left + rect.width * 0.5, rect.top + rect.height * 0.5);
      const ringNormal = await page.evaluate(() =>
        parseFloat(document.getElementById('cursor-ring')!.style.width),
      );
      await page.evaluate(() => window.__marbling!.setConfig({ tiledPreview: true, brushRadius: 0.06 }));
      await page.mouse.move(rect.left + rect.width * 0.52, rect.top + rect.height * 0.52);
      const ringTiled = await page.evaluate(() =>
        parseFloat(document.getElementById('cursor-ring')!.style.width),
      );
      expect(ringNormal / ringTiled).toBeCloseTo(2.0, 1);

      // 2x2 tiled point click maps bottom-right tile center (0.75, 0.25) -> tray center (0.5, 0.5)
      await page.evaluate(async () => {
        await window.__marbling!.loadPreset('swirl');
        await window.__marbling!.setConfig({ tiledPreview: true, brushRadius: 0.06 });
      });
      await page.click('[data-tool-id="obstacle"]');
      await page.mouse.click(rect.left + rect.width * 0.75, rect.top + rect.height * 0.75);
      const tiledPoint = await page.evaluate(async () => {
        const center = await window.__marbling!.readField('solid', { x: 32, y: 32, width: 1, height: 1 });
        const wrongSpot = await window.__marbling!.readField('solid', { x: 48, y: 16, width: 1, height: 1 });
        return { center: center[0], wrongSpot: wrongSpot[0] };
      });
      expect(tiledPoint.center).toBe(1);
      expect(tiledPoint.wrongSpot).toBe(0);

      // 2x2 tiled cross-seam drag under WALLED BCs stamps BOTH sides of the seam (x~0.98 and x~0.04)
      await page.evaluate(async () => {
        await window.__marbling!.setConfig({
          bcX: 'walled',
          bcY: 'walled',
          tiledPreview: true,
          brushRadius: 0.06,
          activePigment: 7,
        });
        await window.__marbling!.applyOp({ type: 'clear-obstacles' });
        await window.__marbling!.applyOp({ type: 'clear-ink' });
      });
      await page.click('[data-tool-id="dye"]');
      await page.mouse.move(rect.left + rect.width * 0.48, rect.top + rect.height * 0.75);
      await page.mouse.down();
      await page.mouse.move(rect.left + rect.width * 0.54, rect.top + rect.height * 0.75, { steps: 1 });
      await page.mouse.up();
      const seamSides = await page.evaluate(async () => {
        const rightEdge = await window.__marbling!.readField('thickness', { x: 62, y: 32, width: 1, height: 1 });
        const leftEdge = await window.__marbling!.readField('thickness', { x: 2, y: 32, width: 1, height: 1 });
        return { rightEdge: rightEdge[7], leftEdge: leftEdge[7] };
      });
      expect(seamSides.rightEdge).toBeGreaterThan(0.5);
      expect(seamSides.leftEdge).toBeGreaterThan(0.5);

      // Continuous segment splat-dye paints midpoint along a long stroke
      await page.evaluate(async () => {
        await window.__marbling!.loadPreset('swirl');
        const pigments = window.__marbling!.getConfig().pigments;
        pigments[7] = { color: '#00ff00', opacity: 1.0, density: 0, viscosity: 1, surfactant: 1 };
        await window.__marbling!.applyOp({ type: 'set-palette', pigments });
        await window.__marbling!.applyOp({
          type: 'splat-dye',
          x: 0.2,
          y: 0.5,
          x1: 0.8,
          y1: 0.5,
          radius: 0.05,
          pigment: 7,
        });
      });
      const dyeMid = await page.evaluate(() =>
        window.__marbling!.readField('dye', { x: 32, y: 32, width: 1, height: 1 }),
      );
      expect(dyeMid[1]).toBeGreaterThan(0.95);
      expect(dyeMid[0]).toBeLessThan(0.05);

      // Multi-touch isolation + primary drag continuation + lostpointercapture recovery
      await page.evaluate(async () => {
        await window.__marbling!.setConfig({ tiledPreview: false, brushRadius: 0.05, activePigment: 7 });
        await window.__marbling!.applyOp({ type: 'clear-obstacles' });
        await window.__marbling!.applyOp({ type: 'clear-ink' });
      });
      await page.click('[data-tool-id="dye"]');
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
        // Primary finger continues moving after finger 2 lifts, then loses capture
        fire('pointermove', 1, 0.28, 0.5);
        fire('lostpointercapture', 1, 0.28, 0.5);
        // Subsequent finger 3 must work cleanly (proving capture loss did not wedge input)
        fire('pointerdown', 3, 0.2, 0.8);
        fire('pointerup', 3, 0.2, 0.8);
      });
      const touchCheck = await page.evaluate(async () => {
        const primary = await window.__marbling!.readField('thickness', { x: 18, y: 32, width: 1, height: 1 });
        const midpoint = await window.__marbling!.readField('thickness', { x: 32, y: 32, width: 1, height: 1 });
        const secondary = await window.__marbling!.readField('thickness', { x: 52, y: 32, width: 1, height: 1 });
        const recovered = await window.__marbling!.readField('thickness', { x: 13, y: 51, width: 1, height: 1 });
        return {
          primary: primary[7],
          midpoint: midpoint[7],
          secondary: secondary[7],
          recovered: recovered[7],
        };
      });
      expect(touchCheck.primary).toBeGreaterThan(0.5);
      expect(touchCheck.midpoint).toBeLessThan(1e-4);
      expect(touchCheck.secondary).toBeLessThan(1e-4);
      expect(touchCheck.recovered).toBeGreaterThan(0.5);

      // Placing a parametric obstacle and immediately pressing '1' (Stir) must not turn queued ops into stir
      await page.evaluate(async () => {
        await window.__marbling!.loadPreset('channel-obstacle');
        await window.__marbling!.applyOp({ type: 'clear-obstacles' });
      });
      await page.click('[data-tool-id="obstacle"]');
      await page.evaluate(() => {
        const canvas = document.getElementById('marbling-canvas')!;
        const r = canvas.getBoundingClientRect();
        const fire = (type: string, u: number, v: number) => {
          canvas.dispatchEvent(
            new PointerEvent(type, {
              bubbles: true,
              cancelable: true,
              pointerId: 9,
              pointerType: 'mouse',
              button: 0,
              clientX: r.left + u * r.width,
              clientY: r.top + (1 - v) * r.height,
            }),
          );
        };
        fire('pointerdown', 0.6, 0.25);
        for (let k = 1; k <= 6; k++) {
          fire('pointermove', 0.6, 0.25 + 0.08 * k);
        }
        fire('pointerup', 0.6, 0.73);
        // Switch tool to Stir synchronously while the GPU op batch is still in flight
        window.dispatchEvent(new KeyboardEvent('keydown', { key: '1', code: 'Digit1', bubbles: true }));
      });
      const toolSwitchCheck = await page.evaluate(async () => {
        const placedCell = await window.__marbling!.readField('solid', { x: 38, y: 16, width: 1, height: 1 });
        const recipe = window.__marbling!.exportRecipe();
        const stirCount = recipe.filter((op) => op.type === 'stir').length;
        const obsCount = recipe.filter((op) => op.type === 'add-obstacle').length;
        return { stirCount, obsCount, placedCell: placedCell[0] };
      });
      expect(toolSwitchCheck.stirCount).toBe(0);
      expect(toolSwitchCheck.obsCount).toBe(1);
      expect(toolSwitchCheck.placedCell).toBe(1);

      // Precision trackpad scroll: 20 tiny deltaY=-2 wheel events zoom smoothly (~1.06x), not to 8x
      const zoomCheck = await page.evaluate(() => {
        const viewport = document.getElementById('viewport')!;
        const canvas = document.getElementById('marbling-canvas')!;
        const beforeWidth = canvas.getBoundingClientRect().width;
        const r = viewport.getBoundingClientRect();
        for (let k = 0; k < 20; k++) {
          viewport.dispatchEvent(
            new WheelEvent('wheel', {
              bubbles: true,
              cancelable: true,
              deltaY: -2,
              deltaMode: 0,
              clientX: r.left + r.width * 0.5,
              clientY: r.top + r.height * 0.5,
            }),
          );
        }
        const afterWidth = canvas.getBoundingClientRect().width;
        return { ratio: afterWidth / beforeWidth };
      });
      expect(zoomCheck.ratio).toBeGreaterThan(1.03);
      expect(zoomCheck.ratio).toBeLessThan(1.25);

      const gpuErrors = await page.evaluate(() => window.__marbling!.getErrors());
      expect(gpuErrors).toEqual([]);
      expect(sharedConsoleErrors).toEqual([]);
      expect(sharedPageErrors).toEqual([]);
    } finally {
      await page.setViewportSize({ width: 1280, height: 800 });
    }
  });
});
