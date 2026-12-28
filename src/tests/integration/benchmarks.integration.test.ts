import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { launchHeadlessWebGpu, type HeadlessWebGpuHarness } from '../../../scripts/webgpuBrowser';
import { defaultMaxDivergenceLimit, type PresetName } from '../../sim/types';

const ROOT_DIR = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../../..');

describe('WebGPU ground-truth physics & regression benchmarks', () => {
  let harness: HeadlessWebGpuHarness;

  beforeAll(async () => {
    harness = await launchHeadlessWebGpu(ROOT_DIR);
  });

  afterAll(async () => {
    await harness.close();
  });

  it('matches exact Taylor-Green energy, signed vorticity, damping, and viscosity (at 64x64 and 256x256)', async () => {
    const { page, consoleErrors, pageErrors } = await harness.openPage('simRes=64&paused=1');
    try {
      // 1. Exact Taylor-Green swirl initial kinetic energy, enstrophy, and pointwise vorticity sign/magnitude
      const tg0 = await page.evaluate(async () => {
        await window.__marbling!.setConfig({ simRes: 64, damping: 0, viscosity: 0, dt: 1 / 60 });
        await window.__marbling!.loadPreset('swirl');
        const m0 = await window.__marbling!.getMetrics();
        const vort = await window.__marbling!.readField('vort');
        const n = 64;
        // Sample nearest to (0.25, 0.25) -> sin(pi/2)*sin(pi/2) = +1
        // and (0.75, 0.25) -> sin(3pi/2)*sin(pi/2) = -1
        const wPos = vort[16 * n + 16];
        const wNeg = vort[16 * n + 48];
        return { m0, wPos, wNeg };
      });

      const exactE0 = 0.25 * 0.55 * 0.55; // 0.075625
      const exactEnst0 = 2 * Math.PI * Math.PI * 0.55 * 0.55; // ~5.9711
      const exactWPeak = 4 * Math.PI * 0.55; // ~6.9115

      expect(Math.abs(tg0.m0.kineticEnergy - exactE0) / exactE0).toBeLessThan(0.01);
      expect(Math.abs(tg0.m0.enstrophy - exactEnst0) / exactEnst0).toBeLessThan(0.02);
      // Catches flipped vorticity sign and wrong scaling
      expect(tg0.wPos).toBeGreaterThan(exactWPeak * 0.94);
      expect(tg0.wPos).toBeLessThan(exactWPeak * 1.03);
      expect(tg0.wNeg).toBeLessThan(-exactWPeak * 0.94);
      expect(tg0.wNeg).toBeGreaterThan(-exactWPeak * 1.03);

      // 2. Exact exponential damping decay & viscous decay at 64^2
      const decay64 = await page.evaluate(async () => {
        const run = async (damping: number, viscosity: number) => {
          await window.__marbling!.setConfig({ simRes: 64, damping, viscosity, dt: 1 / 60 });
          await window.__marbling!.loadPreset('swirl');
          return window.__marbling!.step(10);
        };
        const base = await run(0, 0);
        const damped = await run(1.2, 0);
        const viscous = await run(0, 0.01);
        return { base, damped, viscous };
      });

      const t = 10 / 60;
      const expectedDampRatio = Math.exp(-2 * 1.2 * t);
      const actualDampRatio = decay64.damped.kineticEnergy / decay64.base.kineticEnergy;
      expect(Math.abs(actualDampRatio - expectedDampRatio) / expectedDampRatio).toBeLessThan(0.015);

      const nuEff64 =
        -Math.log(decay64.viscous.kineticEnergy / decay64.base.kineticEnergy) /
        (16 * Math.PI * Math.PI * t);
      expect(nuEff64 / 0.01).toBeGreaterThan(0.92);
      expect(nuEff64 / 0.01).toBeLessThan(1.05);

      // 3. Viscous decay accuracy at default 256^2 (adaptive Red-Black SOR; old 6-sweep RBGS gave 23%)
      const decay256 = await page.evaluate(async () => {
        const run = async (viscosity: number) => {
          await window.__marbling!.setConfig({ simRes: 256, damping: 0, viscosity, dt: 1 / 60 });
          await window.__marbling!.loadPreset('swirl');
          return window.__marbling!.step(10);
        };
        const base = await run(0);
        const viscous = await run(0.01);
        return { base, viscous };
      });

      const nuEff256 =
        -Math.log(decay256.viscous.kineticEnergy / decay256.base.kineticEnergy) /
        (16 * Math.PI * Math.PI * t);
      expect(decay256.viscous.nanCount).toBe(0);
      expect(nuEff256 / 0.01).toBeGreaterThan(0.92);
      expect(nuEff256 / 0.01).toBeLessThan(1.05);

      expect(await page.evaluate(() => window.__marbling!.getErrors())).toEqual([]);
      expect(consoleErrors).toEqual([]);
      expect(pageErrors).toEqual([]);
    } finally {
      await page.close();
    }
  });

  it('conserves volumetric column flux across a drawn thin gapped wall at 256x256', async () => {
    const { page, consoleErrors, pageErrors } = await harness.openPage('simRes=256&paused=1');
    try {
      const res = await page.evaluate(async () => {
        await window.__marbling!.loadPreset('channel-obstacle');
        await window.__marbling!.applyOp({ type: 'clear-obstacles' });
        // Vertical wall across x = 0.5 leaving a ~10% central gap (y in (0.45, 0.55))
        await window.__marbling!.applyOp({
          type: 'set-obstacle',
          x: 0.5,
          y: 0.0,
          x1: 0.5,
          y1: 0.43,
          radius: 0.02,
          solid: true,
        });
        await window.__marbling!.applyOp({
          type: 'set-obstacle',
          x: 0.5,
          y: 0.57,
          x1: 0.5,
          y1: 1.0,
          radius: 0.02,
          solid: true,
        });
        const metrics = await window.__marbling!.step(2);
        const u = await window.__marbling!.readField('u');
        const n = 256;
        const inflowFlux = 0.45; // inflowSpeed * 1.0
        let maxRelFluxErr = 0;
        let minColFlux = Infinity;
        let maxColFlux = -Infinity;
        for (let i = 0; i <= n; i++) {
          let sum = 0;
          for (let j = 0; j < n; j++) {
            sum += u[j * (n + 1) + i];
          }
          const colFlux = sum / n;
          minColFlux = Math.min(minColFlux, colFlux);
          maxColFlux = Math.max(maxColFlux, colFlux);
          maxRelFluxErr = Math.max(maxRelFluxErr, Math.abs(colFlux - inflowFlux) / inflowFlux);
        }
        return { metrics, maxRelFluxErr, minColFlux, maxColFlux };
      });

      expect(res.metrics.nanCount).toBe(0);
      // Old binary restrict_solid lost ~8.3% of flow through the gap; face apertures hold < 0.5%
      expect(res.maxRelFluxErr).toBeLessThan(0.005);
      expect(await page.evaluate(() => window.__marbling!.getErrors())).toEqual([]);
      expect(consoleErrors).toEqual([]);
      expect(pageErrors).toEqual([]);
    } finally {
      await page.close();
    }
  });

  it('keeps every preset within defaultMaxDivergenceLimit at default 256x256 resolution', async () => {
    const { page, consoleErrors, pageErrors } = await harness.openPage('simRes=256&paused=1');
    try {
      const cases: Array<[PresetName, number]> = [
        ['swirl', 8],
        ['vortex-pair', 12],
        ['shear-jet', 8],
        ['channel-obstacle', 8],
      ];
      for (const [preset, steps] of cases) {
        const metrics = await page.evaluate(
          async ({ p, s }) => {
            await window.__marbling!.loadPreset(p);
            return window.__marbling!.step(s);
          },
          { p: preset, s: steps },
        );

        const limit = defaultMaxDivergenceLimit(256, metrics.maxSpeed);
        expect(metrics.nanCount, `${preset} nanCount`).toBe(0);
        expect(metrics.kineticEnergy, `${preset} kineticEnergy`).toBeGreaterThan(0);
        expect(metrics.maxDivergence, `${preset} maxDivergence <= ${limit}`).toBeLessThanOrEqual(limit);
      }

      expect(await page.evaluate(() => window.__marbling!.getErrors())).toEqual([]);
      expect(consoleErrors).toEqual([]);
      expect(pageErrors).toEqual([]);
    } finally {
      await page.close();
    }
  });

  it('updates the Diagnostics Tweakpane DOM live while the simulation is running', async () => {
    const { page, consoleErrors, pageErrors } = await harness.openPage(
      'preset=swirl&simRes=64&paused=0',
      { viewport: { width: 1280, height: 800 } },
    );
    try {
      // Wait for at least two 4 Hz diagnostics refresh ticks while unpaused
      await page.waitForTimeout(800);
      const liveDiag = await page.evaluate(() => {
        const isPaused = window.__marbling!.isPaused();
        const rows = Array.from(document.querySelectorAll('#pane-host .tp-lblv'));
        const values: Record<string, string> = {};
        for (const row of rows) {
          const label = row.querySelector('.tp-lblv_l')?.textContent?.trim();
          if (!label) continue;
          const field = row.querySelector('input, textarea') as
            | HTMLInputElement
            | HTMLTextAreaElement
            | null;
          const val = field ? field.value.trim() : (row.querySelector('.tp-lblv_v')?.textContent?.trim() ?? '');
          values[label] = val;
        }
        return { isPaused, values };
      });

      expect(liveDiag.isPaused).toBe(false);
      expect(Number(liveDiag.values['Step'])).toBeGreaterThan(0);
      expect(Number(liveDiag.values['FPS'])).toBeGreaterThan(0);
      expect(Number(liveDiag.values['Step ms'])).toBeGreaterThan(0);
      expect(Number(liveDiag.values['Kinetic E'])).toBeGreaterThan(0);
      expect(Number(liveDiag.values['NaN/Inf'])).toBe(0);

      await page.evaluate(() => window.__marbling!.pause());
      expect(await page.evaluate(() => window.__marbling!.getErrors())).toEqual([]);
      expect(consoleErrors).toEqual([]);
      expect(pageErrors).toEqual([]);
    } finally {
      await page.close();
    }
  });

  it('advects dye at exact flow velocity and pushes fluid in the drawn stir direction', async () => {
    const { page, consoleErrors, pageErrors } = await harness.openPage('simRes=64&paused=1');
    try {
      // 1. Dye advection speed in uniform u = 0.60 inflow channel
      const advectCheck = await page.evaluate(async () => {
        const computeGreenCentroidX = async () => {
          const dye = await window.__marbling!.readField('dye');
          const n = 64;
          let sumW = 0;
          let sumX = 0;
          for (let j = 0; j < n; j++) {
            for (let i = 0; i < n; i++) {
              const base = (j * n + i) * 4;
              const r = dye[base];
              const g = dye[base + 1];
              const b = dye[base + 2];
              // Inflow bands (blue/gold) have g - max(r, b) < 0; pure green tracer has +1.0
              const w = g - Math.max(r, b);
              if (w > 0.1) {
                sumW += w;
                sumX += w * ((i + 0.5) / n);
              }
            }
          }
          return sumW > 0 ? sumX / sumW : -1;
        };

        // Create an exact uniform u = 0.60, v = 0 channel flow via inflow projection of quiescent interior
        await window.__marbling!.loadPreset('swirl');
        await window.__marbling!.setConfig({
          simRes: 64,
          bcX: 'inflow',
          bcY: 'walled',
          inflowSpeed: 0.6,
          damping: 1000,
          viscosity: 0,
          dt: 1 / 60,
        });
        await window.__marbling!.step(2);
        await window.__marbling!.setConfig({ damping: 0 });
        const uniformM = await window.__marbling!.getMetrics();
        await window.__marbling!.applyOp({
          type: 'splat-dye',
          x: 0.5,
          y: 0.5,
          radius: 1.5,
          color: [0, 0, 0],
        });
        await window.__marbling!.applyOp({
          type: 'splat-dye',
          x: 0.25,
          y: 0.5,
          radius: 0.05,
          color: [0, 1, 0],
        });
        const x0 = await computeGreenCentroidX();
        await window.__marbling!.step(20); // t = 1/3 s => exact dx = 0.6 * (1/3) = 0.20
        const x1 = await computeGreenCentroidX();
        return { x0, x1, maxSpeed: uniformM.maxSpeed };
      });

      expect(advectCheck.maxSpeed).toBeCloseTo(0.6, 3);
      expect(advectCheck.x0).toBeCloseTo(0.25, 2);
      expect(advectCheck.x1 - advectCheck.x0).toBeGreaterThan(0.185);
      expect(advectCheck.x1 - advectCheck.x0).toBeLessThan(0.215);

      // 2. Stir pushes velocity in the exact direction drawn (+x, -x, and +y)
      const stirCheck = await page.evaluate(async () => {
        const zeroTray = async () => {
          await window.__marbling!.setConfig({
            simRes: 64,
            bcX: 'periodic',
            bcY: 'periodic',
            damping: 1000,
            viscosity: 0,
          });
          await window.__marbling!.loadPreset('swirl');
          await window.__marbling!.step(2);
          await window.__marbling!.setConfig({ damping: 0 });
        };

        await zeroTray();
        await window.__marbling!.applyOp({
          type: 'stir',
          x0: 0.3,
          y0: 0.5,
          x1: 0.6,
          y1: 0.5,
          radius: 0.08,
          strength: 2.0,
        });
        const uPos = (await window.__marbling!.readField('u', { x: 29, y: 32, width: 1, height: 1 }))[0];

        await zeroTray();
        await window.__marbling!.applyOp({
          type: 'stir',
          x0: 0.6,
          y0: 0.5,
          x1: 0.3,
          y1: 0.5,
          radius: 0.08,
          strength: 2.0,
        });
        const uNeg = (await window.__marbling!.readField('u', { x: 29, y: 32, width: 1, height: 1 }))[0];

        await zeroTray();
        await window.__marbling!.applyOp({
          type: 'stir',
          x0: 0.5,
          y0: 0.3,
          x1: 0.5,
          y1: 0.6,
          radius: 0.08,
          strength: 2.0,
        });
        const vPos = (await window.__marbling!.readField('v', { x: 32, y: 29, width: 1, height: 1 }))[0];

        return { uPos, uNeg, vPos };
      });

      expect(stirCheck.uPos).toBeGreaterThan(0.1);
      expect(stirCheck.uNeg).toBeLessThan(-0.1);
      expect(stirCheck.vPos).toBeGreaterThan(0.1);

      expect(await page.evaluate(() => window.__marbling!.getErrors())).toEqual([]);
      expect(consoleErrors).toEqual([]);
      expect(pageErrors).toEqual([]);
    } finally {
      await page.close();
    }
  });

  it('decodes capturePNG pixels matching exact dye colors and tray orientation', async () => {
    const { page, consoleErrors, pageErrors } = await harness.openPage('simRes=64&paused=1');
    try {
      const pixels = await page.evaluate(async () => {
        await window.__marbling!.loadPreset('swirl');
        await window.__marbling!.setConfig({ bcX: 'walled', bcY: 'walled', tiledPreview: false });
        // Clear tray to black, then splat 3 distinct corners in tray coords (y=0 bottom, y=1 top)
        await window.__marbling!.applyOp({
          type: 'splat-dye',
          x: 0.5,
          y: 0.5,
          radius: 1.5,
          color: [0, 0, 0],
        });
        await window.__marbling!.applyOp({
          type: 'splat-dye',
          x: 0.25,
          y: 0.75,
          radius: 0.1,
          color: [1, 0, 0],
        }); // top-left -> PNG (32, 32)
        await window.__marbling!.applyOp({
          type: 'splat-dye',
          x: 0.75,
          y: 0.25,
          radius: 0.1,
          color: [0, 1, 0],
        }); // bottom-right -> PNG (96, 96)
        await window.__marbling!.applyOp({
          type: 'splat-dye',
          x: 0.25,
          y: 0.25,
          radius: 0.1,
          color: [0, 0, 1],
        }); // bottom-left -> PNG (32, 96)

        const pngUrl = await window.__marbling!.capturePNG({ viewMode: 'dye', tiled: false, size: 128 });
        const img = new Image();
        await new Promise<void>((resolve, reject) => {
          img.onload = () => resolve();
          img.onerror = () => reject(new Error('Failed to decode PNG data URL'));
          img.src = pngUrl;
        });

        const canvas = document.createElement('canvas');
        canvas.width = img.width;
        canvas.height = img.height;
        const ctx = canvas.getContext('2d')!;
        ctx.drawImage(img, 0, 0);
        const data = ctx.getImageData(0, 0, img.width, img.height).data;
        const sample = (px: number, py: number) => {
          const idx = (py * img.width + px) * 4;
          return [data[idx], data[idx + 1], data[idx + 2], data[idx + 3]];
        };
        return {
          width: img.width,
          height: img.height,
          topLeft: sample(32, 32),
          bottomRight: sample(96, 96),
          bottomLeft: sample(32, 96),
          topRight: sample(96, 32),
        };
      });

      expect(pixels.width).toBe(128);
      expect(pixels.height).toBe(128);
      // Top-left red
      expect(pixels.topLeft[0]).toBeGreaterThan(220);
      expect(pixels.topLeft[1]).toBeLessThan(30);
      expect(pixels.topLeft[2]).toBeLessThan(30);
      // Bottom-right green
      expect(pixels.bottomRight[0]).toBeLessThan(30);
      expect(pixels.bottomRight[1]).toBeGreaterThan(220);
      expect(pixels.bottomRight[2]).toBeLessThan(30);
      // Bottom-left blue
      expect(pixels.bottomLeft[0]).toBeLessThan(30);
      expect(pixels.bottomLeft[1]).toBeLessThan(30);
      expect(pixels.bottomLeft[2]).toBeGreaterThan(220);
      // Top-right black
      expect(pixels.topRight[0]).toBeLessThan(20);
      expect(pixels.topRight[1]).toBeLessThan(20);
      expect(pixels.topRight[2]).toBeLessThan(20);

      expect(await page.evaluate(() => window.__marbling!.getErrors())).toEqual([]);
      expect(consoleErrors).toEqual([]);
      expect(pageErrors).toEqual([]);
    } finally {
      await page.close();
    }
  });

  it('replays a live interactive mouse session identically from exportRecipe() without growing recipe length', async () => {
    const { page, consoleErrors, pageErrors } = await harness.openPage('simRes=64&paused=1', {
      viewport: { width: 1280, height: 800 },
    });
    try {
      await page.evaluate(async () => {
        await window.__marbling!.setConfig({
          simRes: 64,
          damping: 0.02,
          viscosity: 0.001,
          dt: 1 / 60,
          seed: 123,
          brushRadius: 0.06,
          stirStrength: 2.0,
          dyeColor: '#e84a5f',
        });
        await window.__marbling!.loadPreset('swirl');
      });

      const rect = await page.evaluate(() => {
        const r = document.getElementById('marbling-canvas')!.getBoundingClientRect();
        return { left: r.left, top: r.top, width: r.width, height: r.height };
      });
      const pt = (u: number, v: number): [number, number] => [
        rect.left + u * rect.width,
        rect.top + (1 - v) * rect.height,
      ];

      // 1. Draw an obstacle bar with the mouse
      await page.click('[data-tool-id="obstacle"]');
      await page.mouse.move(...pt(0.35, 0.35));
      await page.mouse.down();
      await page.mouse.move(...pt(0.45, 0.65), { steps: 4 });
      await page.mouse.up();
      await page.waitForTimeout(150);

      // 2. Paint a dye stripe with the mouse
      await page.click('[data-tool-id="dye"]');
      await page.mouse.move(...pt(0.6, 0.3));
      await page.mouse.down();
      await page.mouse.move(...pt(0.7, 0.7), { steps: 4 });
      await page.mouse.up();
      await page.waitForTimeout(150);

      // 3. Stir across the tray with the mouse
      await page.click('[data-tool-id="stir"]');
      await page.mouse.move(...pt(0.2, 0.5));
      await page.mouse.down();
      await page.mouse.move(...pt(0.8, 0.55), { steps: 6 });
      await page.mouse.up();
      await page.waitForTimeout(150);

      const comparison = await page.evaluate(async () => {
        const m1 = await window.__marbling!.step(8);
        const u1 = await window.__marbling!.readField('u');
        const v1 = await window.__marbling!.readField('v');
        const s1 = await window.__marbling!.readField('solid');
        const d1 = await window.__marbling!.readField('dye');
        const exported = window.__marbling!.exportRecipe();

        // Scramble state before replaying
        await window.__marbling!.setConfig({
          simRes: 128,
          preset: 'channel-obstacle',
          damping: 2.0,
          viscosity: 0.008,
          seed: 999,
        });

        const m2 = await window.__marbling!.runRecipe(exported);
        const u2 = await window.__marbling!.readField('u');
        const v2 = await window.__marbling!.readField('v');
        const s2 = await window.__marbling!.readField('solid');
        const d2 = await window.__marbling!.readField('dye');
        const reExported = window.__marbling!.exportRecipe();

        const maxDiff = (a: number[], b: number[]) => {
          let max = 0;
          for (let i = 0; i < a.length; i++) {
            max = Math.max(max, Math.abs(a[i] - b[i]));
          }
          return max;
        };

        return {
          opTypes: Array.from(new Set(exported.map((op) => op.type))),
          exportedLen: exported.length,
          reExportedLen: reExported.length,
          m1,
          m2,
          uDiff: maxDiff(u1, u2),
          vDiff: maxDiff(v1, v2),
          solidDiff: maxDiff(s1, s2),
          dyeDiff: maxDiff(d1, d2),
        };
      });

      expect(comparison.opTypes).toContain('set-obstacle');
      expect(comparison.opTypes).toContain('splat-dye');
      expect(comparison.opTypes).toContain('stir');
      expect(comparison.opTypes).toContain('step');
      expect(comparison.reExportedLen).toBe(comparison.exportedLen);
      expect(comparison.m2.step).toBe(comparison.m1.step);
      expect(comparison.m2.nanCount).toBe(0);
      expect(comparison.solidDiff).toBe(0);
      expect(comparison.uDiff).toBeLessThan(1e-5);
      expect(comparison.vDiff).toBeLessThan(1e-5);
      expect(comparison.dyeDiff).toBeLessThan(1e-5);
      expect(comparison.m2.kineticEnergy).toBeCloseTo(comparison.m1.kineticEnergy, 5);

      expect(await page.evaluate(() => window.__marbling!.getErrors())).toEqual([]);
      expect(consoleErrors).toEqual([]);
      expect(pageErrors).toEqual([]);
    } finally {
      await page.close();
    }
  });

  it('keeps advancing simulation steps during a sustained live mouse drag', async () => {
    const { page, consoleErrors, pageErrors } = await harness.openPage(
      'preset=swirl&simRes=64&paused=0',
      { viewport: { width: 1280, height: 800 } },
    );
    try {
      await page.evaluate(async () => {
        await window.__marbling!.setConfig({ mgpcgIters: 4, brushRadius: 0.06, stirStrength: 1.8 });
      });
      await page.click('[data-tool-id="stir"]');
      const rect = await page.evaluate(() => {
        const r = document.getElementById('marbling-canvas')!.getBoundingClientRect();
        return { left: r.left, top: r.top, width: r.width, height: r.height };
      });
      const pt = (u: number, v: number): [number, number] => [
        rect.left + u * rect.width,
        rect.top + (1 - v) * rect.height,
      ];

      await page.mouse.move(...pt(0.25, 0.5));
      await page.mouse.down();
      // Give the loop one tick after pointerdown, then measure strictly during sustained dragging
      await page.waitForTimeout(40);
      const stepStart = await page.evaluate(async () => (await window.__marbling!.getMetrics()).step);

      for (let k = 1; k <= 24; k++) {
        const angle = (k / 24) * Math.PI * 2;
        const u = 0.5 + 0.22 * Math.cos(angle);
        const v = 0.5 + 0.22 * Math.sin(angle);
        await page.mouse.move(...pt(u, v));
        await page.waitForTimeout(30);
      }

      const during = await page.evaluate(async () => {
        const m = await window.__marbling!.getMetrics();
        const recipe = window.__marbling!.exportRecipe();
        return {
          step: m.step,
          nanCount: m.nanCount,
          stirCount: recipe.filter((op) => op.type === 'stir').length,
          paused: window.__marbling!.isPaused(),
        };
      });
      await page.mouse.up();
      await page.evaluate(() => window.__marbling!.pause());

      expect(during.paused).toBe(false);
      expect(during.nanCount).toBe(0);
      expect(during.stirCount).toBeGreaterThan(0);
      // Old code held the exclusive lock across GPU completion during drags and ran 0 steps
      expect(during.step - stepStart).toBeGreaterThanOrEqual(4);

      expect(await page.evaluate(() => window.__marbling!.getErrors())).toEqual([]);
      expect(consoleErrors).toEqual([]);
      expect(pageErrors).toEqual([]);
    } finally {
      await page.close();
    }
  });

  it('replays a 128x128 multi-wall multi-stir channel identically for both separate and coalesced solve groups', async () => {
    const { page, consoleErrors, pageErrors } = await harness.openPage('simRes=128&paused=1', {
      viewport: { width: 1280, height: 800 },
    });
    try {
      // 1. Separate applyOp solves: 3 overlapping walls + 8 consecutive stirs + 10 steps
      const separateCheck = await page.evaluate(async () => {
        await window.__marbling!.setConfig({ simRes: 128, damping: 0.02, viscosity: 0, mgpcgIters: 10 });
        await window.__marbling!.loadPreset('channel-obstacle');
        await window.__marbling!.applyOp({ type: 'clear-obstacles' });
        await window.__marbling!.applyOp({
          type: 'set-obstacle',
          x: 0.3,
          y: 0.0,
          x1: 0.3,
          y1: 0.65,
          radius: 0.025,
          solid: true,
        });
        await window.__marbling!.applyOp({
          type: 'set-obstacle',
          x: 0.5,
          y: 0.35,
          x1: 0.5,
          y1: 1.0,
          radius: 0.025,
          solid: true,
        });
        await window.__marbling!.applyOp({
          type: 'set-obstacle',
          x: 0.7,
          y: 0.0,
          x1: 0.7,
          y1: 0.65,
          radius: 0.025,
          solid: true,
        });
        for (let k = 0; k < 8; k++) {
          const x0 = 0.16 + k * 0.085;
          const y0 = k % 2 === 0 ? 0.25 : 0.75;
          const y1 = k % 2 === 0 ? 0.78 : 0.22;
          await window.__marbling!.applyOp({
            type: 'stir',
            x0,
            y0,
            x1: x0 + 0.05,
            y1,
            radius: 0.06,
            strength: 2.2,
          });
        }
        const m1 = await window.__marbling!.step(10);
        const u1 = await window.__marbling!.readField('u');
        const v1 = await window.__marbling!.readField('v');
        const s1 = await window.__marbling!.readField('solid');
        const d1 = await window.__marbling!.readField('dye');
        const exported = window.__marbling!.exportRecipe();

        // Scramble state before replaying
        await window.__marbling!.setConfig({ simRes: 64, preset: 'swirl', damping: 1.5, seed: 777 });
        const m2 = await window.__marbling!.runRecipe(exported);
        const u2 = await window.__marbling!.readField('u');
        const v2 = await window.__marbling!.readField('v');
        const s2 = await window.__marbling!.readField('solid');
        const d2 = await window.__marbling!.readField('dye');
        const reExported = window.__marbling!.exportRecipe();

        const maxDiff = (a: number[], b: number[]) => {
          let max = 0;
          for (let i = 0; i < a.length; i++) {
            max = Math.max(max, Math.abs(a[i] - b[i]));
          }
          return max;
        };

        return {
          m1,
          m2,
          uDiff: maxDiff(u1, u2),
          vDiff: maxDiff(v1, v2),
          solidDiff: maxDiff(s1, s2),
          dyeDiff: maxDiff(d1, d2),
          exported,
          reExported,
        };
      });

      expect(separateCheck.m1.nanCount).toBe(0);
      expect(separateCheck.m2.nanCount).toBe(0);
      expect(separateCheck.solidDiff).toBe(0);
      expect(separateCheck.uDiff).toBeLessThan(1e-5);
      expect(separateCheck.vDiff).toBeLessThan(1e-5);
      expect(separateCheck.dyeDiff).toBeLessThan(1e-5);
      expect(separateCheck.reExported).toEqual(separateCheck.exported);

      // 2. Coalesced interactive bursts (synchronous pointer drags that record project:false markers)
      await page.evaluate(async () => {
        await window.__marbling!.setConfig({
          simRes: 128,
          damping: 0.02,
          viscosity: 0,
          mgpcgIters: 10,
          brushRadius: 0.05,
          stirStrength: 2.0,
        });
        await window.__marbling!.loadPreset('channel-obstacle');
        await window.__marbling!.applyOp({ type: 'clear-obstacles' });
      });

      // Coalesced wall burst (pointerdown + 4 pointermoves in one tick -> single solve with project:false markers)
      await page.click('[data-tool-id="obstacle"]');
      await page.evaluate(() => {
        const canvas = document.getElementById('marbling-canvas')!;
        const r = canvas.getBoundingClientRect();
        const fire = (type: string, u: number, v: number) => {
          canvas.dispatchEvent(
            new PointerEvent(type, {
              bubbles: true,
              cancelable: true,
              pointerId: 11,
              pointerType: 'mouse',
              button: 0,
              clientX: r.left + u * r.width,
              clientY: r.top + (1 - v) * r.height,
            }),
          );
        };
        fire('pointerdown', 0.4, 0.1);
        for (let k = 1; k <= 4; k++) {
          fire('pointermove', 0.4, 0.1 + k * 0.14);
        }
        fire('pointerup', 0.4, 0.66);
      });
      await page.evaluate(() => window.__marbling!.getMetrics());

      // Second separate wall + coalesced stir burst + second separate stir burst
      await page.evaluate(async () => {
        await window.__marbling!.applyOp({
          type: 'set-obstacle',
          x: 0.62,
          y: 0.35,
          x1: 0.62,
          y1: 0.95,
          radius: 0.025,
          solid: true,
        });
      });
      await page.click('[data-tool-id="stir"]');
      await page.evaluate(() => {
        const canvas = document.getElementById('marbling-canvas')!;
        const r = canvas.getBoundingClientRect();
        const fire = (type: string, u: number, v: number) => {
          canvas.dispatchEvent(
            new PointerEvent(type, {
              bubbles: true,
              cancelable: true,
              pointerId: 12,
              pointerType: 'mouse',
              button: 0,
              clientX: r.left + u * r.width,
              clientY: r.top + (1 - v) * r.height,
            }),
          );
        };
        fire('pointerdown', 0.2, 0.3);
        for (let k = 1; k <= 5; k++) {
          fire('pointermove', 0.2 + k * 0.12, 0.3 + (k % 2 === 0 ? 0.35 : 0.05));
        }
        fire('pointerup', 0.8, 0.35);
      });

      const coalescedCheck = await page.evaluate(async () => {
        const m1 = await window.__marbling!.step(8);
        const u1 = await window.__marbling!.readField('u');
        const v1 = await window.__marbling!.readField('v');
        const s1 = await window.__marbling!.readField('solid');
        const exported = window.__marbling!.exportRecipe();
        const unprojectedMarkers = exported.filter(
          (op) => (op.type === 'stir' || op.type === 'set-obstacle') && op.project === false,
        ).length;

        await window.__marbling!.setConfig({ simRes: 64, preset: 'swirl', seed: 555 });
        const m2 = await window.__marbling!.runRecipe(exported);
        const u2 = await window.__marbling!.readField('u');
        const v2 = await window.__marbling!.readField('v');
        const s2 = await window.__marbling!.readField('solid');
        const reExported = window.__marbling!.exportRecipe();

        const maxDiff = (a: number[], b: number[]) => {
          let max = 0;
          for (let i = 0; i < a.length; i++) {
            max = Math.max(max, Math.abs(a[i] - b[i]));
          }
          return max;
        };

        return {
          m1,
          m2,
          unprojectedMarkers,
          uDiff: maxDiff(u1, u2),
          vDiff: maxDiff(v1, v2),
          solidDiff: maxDiff(s1, s2),
          exported,
          reExported,
        };
      });

      expect(coalescedCheck.unprojectedMarkers).toBeGreaterThan(0);
      expect(coalescedCheck.m2.nanCount).toBe(0);
      expect(coalescedCheck.solidDiff).toBe(0);
      expect(coalescedCheck.uDiff).toBeLessThan(1e-5);
      expect(coalescedCheck.vDiff).toBeLessThan(1e-5);
      expect(coalescedCheck.reExported).toEqual(coalescedCheck.exported);

      expect(await page.evaluate(() => window.__marbling!.getErrors())).toEqual([]);
      expect(consoleErrors).toEqual([]);
      expect(pageErrors).toEqual([]);
    } finally {
      await page.close();
    }
  });
});
