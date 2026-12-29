import path from 'node:path';
import { fileURLToPath } from 'node:url';
import type { Page } from 'playwright-core';
import { afterAll, beforeAll, beforeEach, describe, expect, it } from 'vitest';
import { launchHeadlessWebGpu, type HeadlessWebGpuHarness } from '../../../scripts/webgpuBrowser';
import { defaultMaxDivergenceLimit, type PresetName } from '../../sim/types';

const ROOT_DIR = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../../..');

describe('WebGPU ground-truth physics & regression benchmarks', () => {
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

  it('matches exact Taylor-Green energy, signed vorticity, damping, and viscosity (at 64x64 and 256x256)', async () => {
    // 1. Exact Taylor-Green swirl initial kinetic energy, enstrophy, and pointwise vorticity sign/magnitude
    const tg0 = await sharedPage.evaluate(async () => {
      await window.__marbling!.setConfig({ simRes: 64, damping: 0, viscosity: 0, dt: 1 / 60 });
      await window.__marbling!.loadPreset('swirl');
      const m0 = await window.__marbling!.getMetrics();
      const vort = await window.__marbling!.readField('vort');
      const n = 64;
      const wPos = vort[16 * n + 16];
      const wNeg = vort[16 * n + 48];
      return { m0, wPos, wNeg };
    });

    const exactE0 = 0.25 * 0.55 * 0.55; // 0.075625
    const exactEnst0 = 2 * Math.PI * Math.PI * 0.55 * 0.55; // ~5.9711
    const exactWPeak = 4 * Math.PI * 0.55; // ~6.9115

    expect(Math.abs(tg0.m0.kineticEnergy - exactE0) / exactE0).toBeLessThan(0.01);
    expect(Math.abs(tg0.m0.enstrophy - exactEnst0) / exactEnst0).toBeLessThan(0.02);
    expect(tg0.wPos).toBeGreaterThan(exactWPeak * 0.94);
    expect(tg0.wPos).toBeLessThan(exactWPeak * 1.03);
    expect(tg0.wNeg).toBeLessThan(-exactWPeak * 0.94);
    expect(tg0.wNeg).toBeGreaterThan(-exactWPeak * 1.03);

    // 2. Exact exponential damping decay & viscous decay at 64^2
    const decay64 = await sharedPage.evaluate(async () => {
      const run = async (damping: number, viscosity: number) =>
        window.__marbling!.runRecipe([
          { type: 'config', patch: { simRes: 64, damping, viscosity, dt: 1 / 60 } },
          { type: 'preset', name: 'swirl' },
          { type: 'step', count: 10 },
        ]);
      const base = await run(0, 0);
      const damped = await run(1.2, 0);
      const viscous = await run(0, 0.01);
      return { base, damped, viscous };
    });

    const t64 = 10 / 60;
    const expectedDampRatio = Math.exp(-2 * 1.2 * t64);
    const actualDampRatio = decay64.damped.kineticEnergy / decay64.base.kineticEnergy;
    expect(Math.abs(actualDampRatio - expectedDampRatio) / expectedDampRatio).toBeLessThan(0.015);

    const nuEff64 =
      -Math.log(decay64.viscous.kineticEnergy / decay64.base.kineticEnergy) /
      (16 * Math.PI * Math.PI * t64);
    expect(nuEff64 / 0.01).toBeGreaterThan(0.92);
    expect(nuEff64 / 0.01).toBeLessThan(1.05);

    // 3. Viscous decay accuracy at default 256^2 (5 steps -> 12.3% exact decay vs 2.9% with old 6-sweep RBGS)
    const decay256 = await sharedPage.evaluate(async () => {
      const run = async (viscosity: number) =>
        window.__marbling!.runRecipe([
          { type: 'config', patch: { simRes: 256, damping: 0, viscosity, dt: 1 / 60 } },
          { type: 'preset', name: 'swirl' },
          { type: 'step', count: 5 },
        ]);
      const base = await run(0);
      const viscous = await run(0.01);
      return { base, viscous };
    });

    const t256 = 5 / 60;
    const nuEff256 =
      -Math.log(decay256.viscous.kineticEnergy / decay256.base.kineticEnergy) /
      (16 * Math.PI * Math.PI * t256);
    expect(decay256.viscous.nanCount).toBe(0);
    expect(nuEff256 / 0.01).toBeGreaterThan(0.92);
    expect(nuEff256 / 0.01).toBeLessThan(1.05);

    expect(await sharedPage.evaluate(() => window.__marbling!.getErrors())).toEqual([]);
    expect(sharedConsoleErrors).toEqual([]);
    expect(sharedPageErrors).toEqual([]);
  });

  it('conserves volumetric column flux across thin parametric gapped baffles at 256x256', async () => {
    const res = await sharedPage.evaluate(async () => {
      const metrics = await window.__marbling!.runRecipe([
        { type: 'config', patch: { simRes: 256, inflowSpeed: 0.45, damping: 0.02, viscosity: 0 } },
        { type: 'preset', name: 'channel-obstacle' },
        // Vertical thin ellipse baffles across x = 0.5 leaving a ~14% central gap (y in (0.43, 0.57))
        {
          type: 'set-obstacles',
          obstacles: [
            { shape: 'ellipse', x: 0.5, y: 0.21, radius: 0.22, aspect: 0.12, angle: Math.PI / 2 },
            { shape: 'ellipse', x: 0.5, y: 0.79, radius: 0.22, aspect: 0.12, angle: Math.PI / 2 },
          ],
        },
        { type: 'step', count: 1 },
      ]);
      const u = await window.__marbling!.readField('u');
      const n = 256;
      const inflowFlux = 0.45;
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
    expect(await sharedPage.evaluate(() => window.__marbling!.getErrors())).toEqual([]);
    expect(sharedConsoleErrors).toEqual([]);
    expect(sharedPageErrors).toEqual([]);
  });

  it('keeps every preset within defaultMaxDivergenceLimit at default 256x256 resolution', async () => {
    const cases: Array<[PresetName, number]> = [
      ['swirl', 4],
      ['vortex-pair', 8],
      ['shear-jet', 4],
      ['channel-obstacle', 4],
      ['rayleigh-taylor', 4],
    ];
    await sharedPage.evaluate(() => window.__marbling!.setConfig({ simRes: 256 }));
    for (const [preset, steps] of cases) {
      const metrics = await sharedPage.evaluate(
        async ({ p, s }) =>
          window.__marbling!.runRecipe([
            { type: 'preset', name: p },
            { type: 'step', count: s },
          ]),
        { p: preset, s: steps },
      );

      const limit = defaultMaxDivergenceLimit(256, metrics.maxSpeed);
      expect(metrics.nanCount, `${preset} nanCount`).toBe(0);
      expect(metrics.kineticEnergy, `${preset} kineticEnergy`).toBeGreaterThan(0);
      expect(metrics.maxDivergence, `${preset} maxDivergence <= ${limit}`).toBeLessThanOrEqual(limit);
    }

    expect(await sharedPage.evaluate(() => window.__marbling!.getErrors())).toEqual([]);
    expect(sharedConsoleErrors).toEqual([]);
    expect(sharedPageErrors).toEqual([]);
  });

  it('updates the Diagnostics Tweakpane DOM live while the simulation is running', async () => {
    const { page, consoleErrors, pageErrors } = await harness.openPage(
      'preset=swirl&simRes=64&inkRes=64&paused=0',
      { viewport: { width: 1280, height: 800 } },
    );
    try {
      await page.waitForFunction(
        () => {
          const rows = Array.from(document.querySelectorAll('#pane-host .tp-lblv'));
          const vals: Record<string, string> = {};
          for (const row of rows) {
            const label = row.querySelector('.tp-lblv_l')?.textContent?.trim();
            if (!label) continue;
            const field = row.querySelector('input, textarea') as
              | HTMLInputElement
              | HTMLTextAreaElement
              | null;
            vals[label] = field
              ? field.value.trim()
              : (row.querySelector('.tp-lblv_v')?.textContent?.trim() ?? '');
          }
          return (
            Number(vals['Step']) > 0 &&
            Number(vals['FPS']) > 0 &&
            Number(vals['Step ms']) > 0 &&
            Number(vals['Kinetic E']) > 0
          );
        },
        { timeout: 6000 },
      );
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
    // 1. Dye advection speed in uniform u = 0.60 inflow channel
    const advectCheck = await sharedPage.evaluate(async () => {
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
            const w = g - Math.max(r, b);
            if (w > 0.1) {
              sumW += w;
              sumX += w * ((i + 0.5) / n);
            }
          }
        }
        return sumW > 0 ? sumX / sumW : -1;
      };

      const makeSolidPalette = (colors: string[]) =>
        Array.from({ length: 8 }, (_, i) => ({
          color: colors[i] ?? '#000000',
          opacity: 1.0,
          density: 0,
          viscosity: 1,
          surfactant: 1,
        }));
      const uniformM = await window.__marbling!.runRecipe([
        {
          type: 'config',
          patch: {
            simRes: 64,
            bcX: 'inflow',
            bcY: 'walled',
            inflowSpeed: 0.6,
            damping: 1000,
            viscosity: 0,
            dt: 1 / 60,
          },
        },
        { type: 'preset', name: 'swirl', keepBoundaries: true },
        {
          type: 'set-palette',
          pigments: makeSolidPalette(['#174b78', '#eb9c3d', '#000000', '#00ff00', '#000000', '#000000', '#000000', '#00ff00']),
        },
        { type: 'step', count: 2 },
        { type: 'config', patch: { damping: 0 } },
        { type: 'splat-dye', x: 0.5, y: 0.5, radius: 1.5, pigment: 6 },
        { type: 'splat-dye', x: 0.25, y: 0.5, radius: 0.05, pigment: 7 },
      ]);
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
    const stirCheck = await sharedPage.evaluate(async () => {
      const zeroAndStir = async (x0: number, y0: number, x1: number, y1: number) => {
        await window.__marbling!.runRecipe([
          {
            type: 'config',
            patch: { simRes: 64, bcX: 'periodic', bcY: 'periodic', damping: 1000, viscosity: 0 },
          },
          { type: 'preset', name: 'swirl', keepBoundaries: true },
          { type: 'step', count: 2 },
          { type: 'config', patch: { damping: 0 } },
          { type: 'stir', x0, y0, x1, y1, radius: 0.08, strength: 2.0 },
        ]);
      };

      await zeroAndStir(0.3, 0.5, 0.6, 0.5);
      const uPos = (await window.__marbling!.readField('u', { x: 29, y: 32, width: 1, height: 1 }))[0];

      await zeroAndStir(0.6, 0.5, 0.3, 0.5);
      const uNeg = (await window.__marbling!.readField('u', { x: 29, y: 32, width: 1, height: 1 }))[0];

      await zeroAndStir(0.5, 0.3, 0.5, 0.6);
      const vPos = (await window.__marbling!.readField('v', { x: 32, y: 29, width: 1, height: 1 }))[0];

      return { uPos, uNeg, vPos };
    });

    expect(stirCheck.uPos).toBeGreaterThan(0.1);
    expect(stirCheck.uNeg).toBeLessThan(-0.1);
    expect(stirCheck.vPos).toBeGreaterThan(0.1);

    expect(await sharedPage.evaluate(() => window.__marbling!.getErrors())).toEqual([]);
    expect(sharedConsoleErrors).toEqual([]);
    expect(sharedPageErrors).toEqual([]);
  });

  it('decodes capturePNG pixels matching exact dye colors and tray orientation', async () => {
    const pixels = await sharedPage.evaluate(async () => {
      const palColors = ['#000000', '#ff0000', '#00ff00', '#0000ff', '#000000', '#000000', '#000000', '#000000'];
      const pigments = palColors.map((color) => ({
        color,
        opacity: 1.0,
        density: 0,
        viscosity: 1,
        surfactant: 1,
      }));
      await window.__marbling!.runRecipe([
        { type: 'config', patch: { simRes: 64, bcX: 'walled', bcY: 'walled', tiledPreview: false } },
        { type: 'preset', name: 'swirl', keepBoundaries: true },
        { type: 'set-palette', pigments },
        { type: 'splat-dye', x: 0.5, y: 0.5, radius: 1.5, pigment: 0 },
        { type: 'splat-dye', x: 0.25, y: 0.75, radius: 0.1, pigment: 1 }, // top-left -> PNG (32, 32)
        { type: 'splat-dye', x: 0.75, y: 0.25, radius: 0.1, pigment: 2 }, // bottom-right -> PNG (96, 96)
        { type: 'splat-dye', x: 0.25, y: 0.25, radius: 0.1, pigment: 3 }, // bottom-left -> PNG (32, 96)
      ]);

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
    expect(pixels.topLeft[0]).toBeGreaterThan(220);
    expect(pixels.topLeft[1]).toBeLessThan(30);
    expect(pixels.topLeft[2]).toBeLessThan(30);
    expect(pixels.bottomRight[0]).toBeLessThan(30);
    expect(pixels.bottomRight[1]).toBeGreaterThan(220);
    expect(pixels.bottomRight[2]).toBeLessThan(30);
    expect(pixels.bottomLeft[0]).toBeLessThan(30);
    expect(pixels.bottomLeft[1]).toBeLessThan(30);
    expect(pixels.bottomLeft[2]).toBeGreaterThan(220);
    expect(pixels.topRight[0]).toBeLessThan(20);
    expect(pixels.topRight[1]).toBeLessThan(20);
    expect(pixels.topRight[2]).toBeLessThan(20);

    expect(await sharedPage.evaluate(() => window.__marbling!.getErrors())).toEqual([]);
    expect(sharedConsoleErrors).toEqual([]);
    expect(sharedPageErrors).toEqual([]);
  });

  it('replays a live interactive mouse session identically from exportRecipe() without growing recipe length', async () => {
    await sharedPage.evaluate(async () => {
      await window.__marbling!.setConfig({
        simRes: 64,
        damping: 0.02,
        viscosity: 0.001,
        dt: 1 / 60,
        seed: 123,
        brushRadius: 0.06,
        stirStrength: 2.0,
        activePigment: 3,
      });
      await window.__marbling!.loadPreset('swirl');
    });

    const rect = await sharedPage.evaluate(() => {
      const r = document.getElementById('marbling-canvas')!.getBoundingClientRect();
      return { left: r.left, top: r.top, width: r.width, height: r.height };
    });
    const pt = (u: number, v: number): [number, number] => [
      rect.left + u * rect.width,
      rect.top + (1 - v) * rect.height,
    ];

    await sharedPage.click('[data-tool-id="obstacle"]');
    await sharedPage.mouse.move(...pt(0.35, 0.35));
    await sharedPage.mouse.down();
    await sharedPage.mouse.move(...pt(0.45, 0.65), { steps: 4 });
    await sharedPage.mouse.up();

    await sharedPage.click('[data-tool-id="dye"]');
    await sharedPage.mouse.move(...pt(0.6, 0.3));
    await sharedPage.mouse.down();
    await sharedPage.mouse.move(...pt(0.7, 0.7), { steps: 4 });
    await sharedPage.mouse.up();

    await sharedPage.click('[data-tool-id="stir"]');
    await sharedPage.mouse.move(...pt(0.2, 0.5));
    await sharedPage.mouse.down();
    await sharedPage.mouse.move(...pt(0.8, 0.55), { steps: 6 });
    await sharedPage.mouse.up();

    const comparison = await sharedPage.evaluate(async () => {
      const m1 = await window.__marbling!.step(6);
      const u1 = await window.__marbling!.readField('u');
      const v1 = await window.__marbling!.readField('v');
      const s1 = await window.__marbling!.readField('solid');
      const d1 = await window.__marbling!.readField('dye');
      const exported = window.__marbling!.exportRecipe();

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

    expect(comparison.opTypes).toContain('add-obstacle');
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

    expect(await sharedPage.evaluate(() => window.__marbling!.getErrors())).toEqual([]);
    expect(sharedConsoleErrors).toEqual([]);
    expect(sharedPageErrors).toEqual([]);
  });

  it('keeps advancing simulation steps during a sustained live mouse drag', async () => {
    const waitStepDomZero = () =>
      sharedPage.waitForFunction(
        () => {
          const rows = Array.from(document.querySelectorAll('#pane-host .tp-lblv'));
          for (const row of rows) {
            if (row.querySelector('.tp-lblv_l')?.textContent?.trim() !== 'Step') continue;
            const field = row.querySelector('input, textarea') as HTMLInputElement | HTMLTextAreaElement | null;
            return Number(field ? field.value.trim() : '') === 0;
          }
          return false;
        },
        { timeout: 5000 },
      );

    const waitTwoRafsAndReadDomStep = () =>
      sharedPage.evaluate(
        () =>
          new Promise<number>((resolve) =>
            requestAnimationFrame(() =>
              requestAnimationFrame(() => {
                const rows = Array.from(document.querySelectorAll('#pane-host .tp-lblv'));
                for (const row of rows) {
                  if (row.querySelector('.tp-lblv_l')?.textContent?.trim() !== 'Step') continue;
                  const field = row.querySelector('input, textarea') as HTMLInputElement | HTMLTextAreaElement | null;
                  resolve(
                    Number(field ? field.value.trim() : (row.querySelector('.tp-lblv_v')?.textContent?.trim() ?? 'NaN')),
                  );
                  return;
                }
                resolve(Number.NaN);
              }),
            ),
          ),
      );

    try {
      await sharedPage.evaluate(async () => {
        window.__marbling!.pause();
        await window.__marbling!.setConfig({
          simRes: 64,
          inkRes: 64,
          mgpcgIters: 4,
          brushRadius: 0.06,
          stirStrength: 1.8,
        });
        await window.__marbling!.loadPreset('swirl');
      });
      await waitStepDomZero();
      await sharedPage.evaluate(() => window.__marbling!.resume());
      await sharedPage.click('[data-tool-id="stir"]');
      const rect = await sharedPage.evaluate(() => {
        const r = document.getElementById('marbling-canvas')!.getBoundingClientRect();
        return { left: r.left, top: r.top, width: r.width, height: r.height };
      });
      const pt = (u: number, v: number): [number, number] => [
        rect.left + u * rect.width,
        rect.top + (1 - v) * rect.height,
      ];

      await sharedPage.mouse.move(...pt(0.25, 0.5));
      await sharedPage.mouse.down();
      await sharedPage.evaluate(() => new Promise<void>((r) => requestAnimationFrame(() => r())));
      const stepStart = await sharedPage.evaluate(async () => (await window.__marbling!.getMetrics()).step);

      // Keep dragging on real animation frames until >= 4 steps advance (capped at 160 moves)
      // so fast and slow SwiftShader hosts both test sustained drags deterministically with zero timers.
      for (let k = 1; k <= 160; k++) {
        const angle = (k / 40) * Math.PI * 2;
        const u = 0.5 + 0.22 * Math.cos(angle);
        const v = 0.5 + 0.22 * Math.sin(angle);
        await sharedPage.mouse.move(...pt(u, v));
        const domStep = await waitTwoRafsAndReadDomStep();
        if (k >= 12 && Number.isFinite(domStep) && domStep - stepStart >= 4) {
          break;
        }
      }

      const during = await sharedPage.evaluate(async () => {
        const m = await window.__marbling!.getMetrics();
        const recipe = window.__marbling!.exportRecipe();
        return {
          step: m.step,
          nanCount: m.nanCount,
          stirCount: recipe.filter((op) => op.type === 'stir').length,
          paused: window.__marbling!.isPaused(),
        };
      });
      await sharedPage.mouse.up();

      expect(during.paused).toBe(false);
      expect(during.nanCount).toBe(0);
      expect(during.stirCount).toBeGreaterThan(0);
      // Old code held the exclusive lock across GPU completion during drags and ran 0 steps
      expect(during.step - stepStart).toBeGreaterThanOrEqual(4);

      // 2. Placing a parametric obstacle on a running scene keeps stepping smoothly and supports Alt-click removal
      await sharedPage.evaluate(async () => {
        window.__marbling!.pause();
        await window.__marbling!.setConfig({
          simRes: 64,
          inkRes: 64,
          mgpcgIters: 4,
          brushRadius: 0.08,
          obstacleShape: 'airfoil',
          obstacleAngle: 15,
        });
        await window.__marbling!.loadPreset('swirl');
      });
      await waitStepDomZero();
      await sharedPage.evaluate(() => window.__marbling!.resume());
      await sharedPage.click('[data-tool-id="obstacle"]');
      await sharedPage.mouse.click(...pt(0.45, 0.5));
      await sharedPage.evaluate(() => new Promise<void>((r) => requestAnimationFrame(() => r())));
      const obsStepStart = await sharedPage.evaluate(async () => (await window.__marbling!.getMetrics()).step);

      for (let k = 1; k <= 60; k++) {
        const domStep = await waitTwoRafsAndReadDomStep();
        if (k >= 6 && Number.isFinite(domStep) && domStep - obsStepStart >= 4) {
          break;
        }
      }

      const obsDuring = await sharedPage.evaluate(async () => {
        const m = await window.__marbling!.getMetrics();
        const solid = await window.__marbling!.readField('solid');
        const solidCells = solid.reduce((acc, v) => acc + (v > 0.5 ? 1 : 0), 0);
        const recipe = window.__marbling!.exportRecipe();
        const obstacles = window.__marbling!.getObstacles();
        return {
          step: m.step,
          nanCount: m.nanCount,
          obstacleCount: recipe.filter((op) => op.type === 'add-obstacle').length,
          obstacleShape: obstacles[0]?.shape ?? null,
          solidCells,
          paused: window.__marbling!.isPaused(),
        };
      });

      expect(obsDuring.paused).toBe(false);
      expect(obsDuring.nanCount).toBe(0);
      expect(obsDuring.obstacleCount).toBe(1);
      expect(obsDuring.obstacleShape).toBe('airfoil');
      expect(obsDuring.solidCells).toBeGreaterThan(0);
      expect(obsDuring.step - obsStepStart).toBeGreaterThanOrEqual(4);

      // Alt-click on the placed airfoil removes it cleanly and logs canonical set-obstacles
      await sharedPage.keyboard.down('Alt');
      await sharedPage.mouse.click(...pt(0.45, 0.5));
      await sharedPage.keyboard.up('Alt');
      const afterRemove = await sharedPage.evaluate(async () => {
        const m = await window.__marbling!.getMetrics();
        const solid = await window.__marbling!.readField('solid');
        const solidCells = solid.reduce((acc, v) => acc + (v > 0.5 ? 1 : 0), 0);
        return {
          nanCount: m.nanCount,
          remainingObstacles: window.__marbling!.getObstacles().length,
          solidCells,
          hasSetObstacles: window.__marbling!.exportRecipe().some((op) => op.type === 'set-obstacles'),
        };
      });
      expect(afterRemove.nanCount).toBe(0);
      expect(afterRemove.remainingObstacles).toBe(0);
      expect(afterRemove.solidCells).toBe(0);
      expect(afterRemove.hasSetObstacles).toBe(true);

      // Pause for deterministic cursor preview, outline-margin removal, and refusal feedback checks
      await sharedPage.evaluate(() => window.__marbling!.pause());

      // 1. Obstacle cursor preview matches shape aspect & fluid-CCW angle (circle, ellipse, airfoil) and resets for Stir
      const readCursorState = () =>
        sharedPage.evaluate(() => {
          const ring = document.getElementById('cursor-ring')!;
          const svg = ring.querySelector<SVGSVGElement>('svg.cursor-shape-svg');
          const path = svg?.querySelector('path');
          const cs = getComputedStyle(ring);
          return {
            display: ring.style.display,
            width: parseFloat(ring.style.width),
            height: parseFloat(ring.style.height),
            transform: ring.style.transform,
            borderTopStyle: cs.borderTopStyle,
            borderTopWidth: cs.borderTopWidth,
            isSvgMode: ring.classList.contains('cursor-ring--svg'),
            svgDisplay: svg ? svg.style.display : null,
            pathD: path?.getAttribute('d') ?? '',
          };
        });

      const center = pt(0.5, 0.5);
      await sharedPage.evaluate(() =>
        window.__marbling!.setConfig({ brushRadius: 0.12, obstacleShape: 'circle', obstacleAngle: 0 }),
      );
      await sharedPage.mouse.move(center[0], center[1]);
      const circleCur = await readCursorState();
      expect(circleCur.display).toBe('block');
      expect(circleCur.isSvgMode).toBe(false);
      expect(circleCur.svgDisplay).toBe('none');
      expect(circleCur.borderTopStyle).toBe('solid');
      expect(Math.abs(circleCur.height / circleCur.width - 1.0)).toBeLessThan(0.05);
      expect(circleCur.transform).not.toContain('rotate(');

      await sharedPage.evaluate(() =>
        window.__marbling!.setConfig({ obstacleShape: 'ellipse', obstacleAngle: 30 }),
      );
      const ellipseCur = await readCursorState();
      expect(ellipseCur.isSvgMode).toBe(false);
      expect(ellipseCur.svgDisplay).toBe('none');
      expect(ellipseCur.borderTopStyle).toBe('solid');
      expect(Math.abs(ellipseCur.height / ellipseCur.width - 0.5)).toBeLessThan(0.05);
      expect(ellipseCur.transform).toContain('rotate(-30deg)');

      await sharedPage.evaluate(() =>
        window.__marbling!.setConfig({ obstacleShape: 'airfoil', obstacleAngle: 25 }),
      );
      const airfoilCur = await readCursorState();
      expect(airfoilCur.isSvgMode).toBe(true);
      expect(airfoilCur.svgDisplay).toBe('block');
      expect(airfoilCur.borderTopStyle).toBe('none');
      expect(airfoilCur.borderTopWidth).toBe('0px');
      expect(airfoilCur.pathD.startsWith('M ')).toBe(true);
      expect(airfoilCur.pathD.endsWith('Z')).toBe(true);
      expect(airfoilCur.transform).toContain('rotate(-25deg)');

      await sharedPage.click('[data-tool-id="stir"]');
      await sharedPage.mouse.move(center[0], center[1]);
      const stirCur = await readCursorState();
      expect(stirCur.display).toBe('block');
      expect(stirCur.isSvgMode).toBe(false);
      expect(stirCur.svgDisplay).toBe('none');
      expect(stirCur.borderTopStyle).toBe('solid');
      expect(Math.abs(stirCur.height / stirCur.width - 1.0)).toBeLessThan(0.05);
      expect(stirCur.transform).not.toContain('rotate(');

      // 2. Right-click removal on a thin airfoil measures margin from the airfoil outline, not bounding circle
      await sharedPage.click('[data-tool-id="obstacle"]');
      await sharedPage.evaluate(async () => {
        await window.__marbling!.setConfig({ simRes: 64, obstacleShape: 'airfoil', obstacleAngle: 0 });
        await window.__marbling!.applyOp({
          type: 'set-obstacles',
          obstacles: [{ shape: 'airfoil', x: 0.5, y: 0.5, radius: 0.15, aspect: 0.24, angle: 0 }],
        });
      });
      // Click well above the thin airfoil in open fluid (inside bounding circle r=0.15, but > 0.10 from outline)
      await sharedPage.mouse.click(...pt(0.5, 0.64), { button: 'right' });
      const afterMissClick = await sharedPage.evaluate(async () => {
        await window.__marbling!.getMetrics();
        return window.__marbling!.getObstacles().length;
      });
      expect(afterMissClick).toBe(1);

      // Click just outside the upper airfoil surface (within 0.03 outline margin) -> removes it cleanly
      await sharedPage.mouse.click(...pt(0.5, 0.545), { button: 'right' });
      const afterEdgeClick = await sharedPage.evaluate(async () => {
        await window.__marbling!.getMetrics();
        return window.__marbling!.getObstacles().length;
      });
      expect(afterEdgeClick).toBe(0);

      // 3. Refused interactive obstacle clicks report a clear on-screen notice (#status-toast) for all 3 cases
      const readToast = () =>
        sharedPage.evaluate(async () => {
          await window.__marbling!.getMetrics();
          const el = document.getElementById('status-toast')!;
          return { hidden: el.hidden, text: el.textContent ?? '' };
        });

      // 3a. Trapped fluid pocket on add (3 mutually touching circles enclosing an 8-cell pocket)
      await sharedPage.evaluate(async () => {
        await window.__marbling!.setConfig({ simRes: 128, brushRadius: 0.12, obstacleShape: 'circle' });
        await window.__marbling!.loadPreset('swirl');
      });
      // brushRadius 0.12 -> obstacle radius 0.09; equilateral triangle side 0.170 traps an interior pocket
      await sharedPage.mouse.click(...pt(0.415, 0.44));
      await sharedPage.mouse.click(...pt(0.585, 0.44));
      await sharedPage.mouse.click(...pt(0.5, 0.588));
      const trappedToast = await readToast();
      const trappedCount = await sharedPage.evaluate(() => window.__marbling!.getObstacles().length);
      expect(trappedCount).toBe(2);
      expect(trappedToast.hidden).toBe(false);
      expect(trappedToast.text).toMatch(/trap.*pocket/i);

      // Valid placement in open fluid clears the stale refusal toast
      await sharedPage.mouse.click(...pt(0.18, 0.8));
      const clearedToast = await readToast();
      expect(clearedToast.hidden).toBe(true);

      // 3b. 9th obstacle refused due to MAX_OBSTACLES = 8
      await sharedPage.evaluate(async () => {
        await window.__marbling!.setConfig({ simRes: 64, brushRadius: 0.04, obstacleShape: 'circle' });
        await window.__marbling!.applyOp({
          type: 'set-obstacles',
          obstacles: Array.from({ length: 8 }, (_, idx) => ({
            shape: 'circle' as const,
            x: 0.12 + (idx % 4) * 0.24,
            y: idx < 4 ? 0.3 : 0.7,
            radius: 0.04,
          })),
        });
      });
      await sharedPage.mouse.click(...pt(0.5, 0.5));
      const maxToast = await readToast();
      const maxCount = await sharedPage.evaluate(() => window.__marbling!.getObstacles().length);
      expect(maxCount).toBe(8);
      expect(maxToast.hidden).toBe(false);
      expect(maxToast.text).toMatch(/limit reached.*8/i);

      // 3c. Refused removal that would expose a trapped interior pocket
      await sharedPage.evaluate(async () => {
        await window.__marbling!.setConfig({ simRes: 64 });
        await window.__marbling!.applyOp({
          type: 'set-obstacles',
          obstacles: [
            { shape: 'ellipse', x: 0.5, y: 0.36, radius: 0.17, aspect: 0.28, angle: 0 },
            { shape: 'ellipse', x: 0.5, y: 0.64, radius: 0.17, aspect: 0.28, angle: 0 },
            { shape: 'ellipse', x: 0.36, y: 0.5, radius: 0.17, aspect: 0.28, angle: Math.PI / 2 },
            { shape: 'ellipse', x: 0.64, y: 0.5, radius: 0.17, aspect: 0.28, angle: Math.PI / 2 },
            { shape: 'circle', x: 0.5, y: 0.5, radius: 0.16 },
          ],
        });
      });
      await sharedPage.mouse.click(...pt(0.5, 0.5), { button: 'right' });
      const removeToast = await readToast();
      const removeCount = await sharedPage.evaluate(() => window.__marbling!.getObstacles().length);
      expect(removeCount).toBe(5);
      expect(removeToast.hidden).toBe(false);
      expect(removeToast.text).toMatch(/cannot remove.*trapped pocket/i);

      // Preset reload clears the refusal toast cleanly
      await sharedPage.evaluate(() => window.__marbling!.loadPreset('swirl'));
      const postReloadToast = await readToast();
      expect(postReloadToast.hidden).toBe(true);

      expect(await sharedPage.evaluate(() => window.__marbling!.getErrors())).toEqual([]);
      expect(sharedConsoleErrors).toEqual([]);
      expect(sharedPageErrors).toEqual([]);
    } finally {
      await sharedPage.evaluate(() => window.__marbling!.pause());
    }
  });

  it('replays a 128x128 multi-obstacle multi-stir channel identically for both separate and coalesced solve groups', async () => {
    // 1. Separate applyOp solves: 3 parametric obstacles (ellipse, airfoil, circle) + 5 consecutive stirs + 6 steps
    const separateCheck = await sharedPage.evaluate(async () => {
      await window.__marbling!.setConfig({ simRes: 128, damping: 0.02, viscosity: 0, mgpcgIters: 10 });
      await window.__marbling!.loadPreset('channel-obstacle');
      await window.__marbling!.applyOp({ type: 'clear-obstacles' });
      await window.__marbling!.applyOp({
        type: 'add-obstacle',
        obstacle: { shape: 'ellipse', x: 0.3, y: 0.3, radius: 0.16, aspect: 0.25, angle: Math.PI / 2 },
      });
      await window.__marbling!.applyOp({
        type: 'add-obstacle',
        obstacle: { shape: 'airfoil', x: 0.52, y: 0.65, radius: 0.14, aspect: 0.24, angle: -0.2 },
      });
      await window.__marbling!.applyOp({
        type: 'add-obstacle',
        obstacle: { shape: 'circle', x: 0.72, y: 0.35, radius: 0.08 },
      });
      for (let k = 0; k < 5; k++) {
        const x0 = 0.18 + k * 0.13;
        const y0 = k % 2 === 0 ? 0.25 : 0.75;
        const y1 = k % 2 === 0 ? 0.78 : 0.22;
        await window.__marbling!.applyOp({
          type: 'stir',
          x0,
          y0,
          x1: x0 + 0.06,
          y1,
          radius: 0.06,
          strength: 2.2,
        });
      }
      const m1 = await window.__marbling!.step(6);
      const u1 = await window.__marbling!.readField('u');
      const v1 = await window.__marbling!.readField('v');
      const s1 = await window.__marbling!.readField('solid');
      const d1 = await window.__marbling!.readField('dye');
      const exported = window.__marbling!.exportRecipe();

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
    await sharedPage.evaluate(async () => {
      await window.__marbling!.setConfig({
        simRes: 128,
        damping: 0.02,
        viscosity: 0,
        mgpcgIters: 10,
        brushRadius: 0.08,
        stirStrength: 2.0,
        obstacleShape: 'ellipse',
        obstacleAngle: 90,
      });
      await window.__marbling!.loadPreset('channel-obstacle');
      await window.__marbling!.applyOp({ type: 'clear-obstacles' });
    });

    await sharedPage.click('[data-tool-id="obstacle"]');
    await sharedPage.evaluate(() => {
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
      fire('pointerdown', 0.4, 0.35);
      fire('pointerup', 0.4, 0.35);
    });
    await sharedPage.evaluate(() => window.__marbling!.getMetrics());

    await sharedPage.evaluate(async () => {
      await window.__marbling!.applyOp({
        type: 'add-obstacle',
        obstacle: { shape: 'airfoil', x: 0.62, y: 0.65, radius: 0.11, aspect: 0.24, angle: 0.15 },
      });
    });
    await sharedPage.click('[data-tool-id="stir"]');
    await sharedPage.evaluate(() => {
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

    const coalescedCheck = await sharedPage.evaluate(async () => {
      const m1 = await window.__marbling!.step(4);
      const u1 = await window.__marbling!.readField('u');
      const v1 = await window.__marbling!.readField('v');
      const s1 = await window.__marbling!.readField('solid');
      const exported = window.__marbling!.exportRecipe();
      const unprojectedMarkers = exported.filter(
        (op) => op.type === 'stir' && op.project === false,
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

    expect(await sharedPage.evaluate(() => window.__marbling!.getErrors())).toEqual([]);
    expect(sharedConsoleErrors).toEqual([]);
    expect(sharedPageErrors).toEqual([]);
  });
});
