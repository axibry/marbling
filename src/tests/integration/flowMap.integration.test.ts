import path from 'node:path';
import { fileURLToPath } from 'node:url';
import type { Page } from 'playwright-core';
import { afterAll, beforeAll, beforeEach, describe, expect, it } from 'vitest';
import { launchHeadlessWebGpu, type HeadlessWebGpuHarness } from '../../../scripts/webgpuBrowser';
import { defaultMaxDivergenceLimit } from '../../sim/types';

const ROOT_DIR = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../../..');

describe('WebGPU Milestone 2 Covector/LFM, decoupled inkRes flow maps, local reinit & Rayleigh-Taylor suite', () => {
  let harness: HeadlessWebGpuHarness;
  let page: Page;
  let consoleErrors: string[];
  let pageErrors: string[];

  beforeAll(async () => {
    harness = await launchHeadlessWebGpu(ROOT_DIR);
    const opened = await harness.openPage('simRes=64&inkRes=64&paused=1', {
      viewport: { width: 1280, height: 800 },
    });
    page = opened.page;
    consoleErrors = opened.consoleErrors;
    pageErrors = opened.pageErrors;
  });

  beforeEach(async () => {
    consoleErrors.length = 0;
    pageErrors.length = 0;
    await page.evaluate(async () => {
      window.__marbling!.pause();
      await window.__marbling!.setConfig({
        simRes: 64,
        inkRes: 64,
        advectionMode: 'lfm',
        lfmWindow: 8,
        reinitThreshold: 0.5,
        localReinit: true,
        buoyancy: 0,
        dt: 1 / 60,
        damping: 0,
        viscosity: 0,
        mgpcgIters: 10,
      });
    });
  });

  afterAll(async () => {
    await page.close();
    await harness.close();
  });

  it('preserves substantially more vorticity and kinetic energy under Covector LFM than Semi-Lagrangian on vortex-pair', async () => {
    const res = await page.evaluate(async () => {
      const runMode = async (advectionMode: 'lfm' | 'semi-lagrangian') => {
        const m0 = await window.__marbling!.runRecipe([
          {
            type: 'config',
            patch: {
              simRes: 64,
              inkRes: 64,
              advectionMode,
              lfmWindow: 8,
              damping: 0,
              viscosity: 0,
              buoyancy: 0,
              dt: 1 / 60,
            },
          },
          { type: 'preset', name: 'vortex-pair' },
        ]);
        const mEnd = await window.__marbling!.step(40);
        const vort = await window.__marbling!.readField('vort');
        const peakVort = Math.max(...vort.map(Math.abs));
        return { m0, mEnd, peakVort };
      };

      const lfm = await runMode('lfm');
      const sl = await runMode('semi-lagrangian');
      return { lfm, sl };
    });

    const lfmLimit = defaultMaxDivergenceLimit(64, res.lfm.mEnd.maxSpeed);
    const slLimit = defaultMaxDivergenceLimit(64, res.sl.mEnd.maxSpeed);

    expect(res.lfm.mEnd.nanCount).toBe(0);
    expect(res.sl.mEnd.nanCount).toBe(0);
    expect(res.lfm.mEnd.maxDivergence).toBeLessThanOrEqual(lfmLimit);
    expect(res.sl.mEnd.maxDivergence).toBeLessThanOrEqual(slLimit);

    // Covector/LFM retains dramatically more enstrophy, peak vorticity, and energy than RK2 Semi-Lagrangian
    expect(res.lfm.mEnd.enstrophy).toBeGreaterThan(res.sl.mEnd.enstrophy * 1.15);
    expect(res.lfm.peakVort).toBeGreaterThan(res.sl.peakVort * 1.12);
    expect(res.lfm.mEnd.kineticEnergy).toBeGreaterThan(res.sl.mEnd.kineticEnergy * 1.03);
    // Still energy-bounded (no blowup)
    expect(res.lfm.mEnd.kineticEnergy).toBeLessThan(res.lfm.m0.kineticEnergy * 1.05);

    expect(await page.evaluate(() => window.__marbling!.getErrors())).toEqual([]);
    expect(consoleErrors).toEqual([]);
    expect(pageErrors).toEqual([]);
  });

  it('decouples high-res inkRes flow maps from simRes, reads psi/phi fields, and renders Show Disp view', async () => {
    const res = await page.evaluate(async () => {
      await window.__marbling!.runRecipe([
        {
          type: 'config',
          patch: {
            simRes: 64,
            inkRes: 256,
            advectionMode: 'lfm',
            lfmWindow: 8,
            reinitThreshold: 0.6,
            localReinit: true,
            damping: 0.02,
            viscosity: 0,
            buoyancy: 0,
          },
        },
        { type: 'preset', name: 'swirl' },
      ]);
      const m = await window.__marbling!.step(24);
      const dye = await window.__marbling!.readField('dye');
      const psi = await window.__marbling!.readField('psi');
      const phi = await window.__marbling!.readField('phi');

      let maxPsi = 0;
      let maxPhi = 0;
      for (let i = 0; i < psi.length; i += 2) {
        maxPsi = Math.max(maxPsi, Math.hypot(psi[i], psi[i + 1]));
        maxPhi = Math.max(maxPhi, Math.hypot(phi[i], phi[i + 1]));
      }

      // Render Show Disp view and decode RGBA pixels to verify non-trivial displacement rendering
      const dispPng = await window.__marbling!.capturePNG({
        viewMode: 'displacement',
        tiled: false,
        size: 128,
      });
      const img = new Image();
      await new Promise<void>((resolve, reject) => {
        img.onload = () => resolve();
        img.onerror = () => reject(new Error('Failed to decode displacement PNG'));
        img.src = dispPng;
      });
      const canvas = document.createElement('canvas');
      canvas.width = img.width;
      canvas.height = img.height;
      const ctx = canvas.getContext('2d')!;
      ctx.drawImage(img, 0, 0);
      const rgba = ctx.getImageData(0, 0, img.width, img.height).data;
      let minLum = 255;
      let maxLum = 0;
      let chromaSum = 0;
      for (let k = 0; k < rgba.length; k += 4) {
        const r = rgba[k];
        const g = rgba[k + 1];
        const b = rgba[k + 2];
        const lum = 0.299 * r + 0.587 * g + 0.114 * b;
        minLum = Math.min(minLum, lum);
        maxLum = Math.max(maxLum, lum);
        chromaSum += Math.max(r, g, b) - Math.min(r, g, b);
      }

      // Verify M2 config validation rejects invalid inkRes, lfmWindow, reinitThreshold, and advectionMode
      const rejects = async (fn: () => Promise<unknown>) => {
        try {
          await fn();
          return false;
        } catch {
          return true;
        }
      };
      const badInkRes = await rejects(() => window.__marbling!.setConfig({ inkRes: 300 as 256 }));
      const badAdvection = await rejects(() =>
        window.__marbling!.setConfig({ advectionMode: 'euler' as 'lfm' }),
      );
      const badWindow = await rejects(() => window.__marbling!.setConfig({ lfmWindow: 0 }));
      const badThresh = await rejects(() => window.__marbling!.setConfig({ reinitThreshold: -0.5 }));

      return {
        m,
        dyeLen: dye.length,
        psiLen: psi.length,
        phiLen: phi.length,
        maxPsi,
        maxPhi,
        minLum,
        maxLum,
        meanChroma: chromaSum / (img.width * img.height),
        badInkRes,
        badAdvection,
        badWindow,
        badThresh,
      };
    });

    expect(res.m.simRes).toBe(64);
    expect(res.m.inkRes).toBe(256);
    expect(res.m.nanCount).toBe(0);
    expect(res.m.maxMapDistortion).toBeGreaterThan(0);
    expect(res.dyeLen).toBe(256 * 256 * 4);
    expect(res.psiLen).toBe(256 * 256 * 2);
    expect(res.phiLen).toBe(256 * 256 * 2);
    expect(res.maxPsi).toBeGreaterThan(0.05);
    expect(res.maxPhi).toBeGreaterThan(0.05);
    expect(res.maxLum - res.minLum).toBeGreaterThan(40);
    expect(res.meanChroma).toBeGreaterThan(10);

    expect(res.badInkRes).toBe(true);
    expect(res.badAdvection).toBe(true);
    expect(res.badWindow).toBe(true);
    expect(res.badThresh).toBe(true);

    expect(await page.evaluate(() => window.__marbling!.getErrors())).toEqual([]);
    expect(consoleErrors).toEqual([]);
    expect(pageErrors).toEqual([]);
  });

  it('triggers adaptive distortion reinitialization and preserves calm regions under per-tile localReinit', async () => {
    const res = await page.evaluate(async () => {
      const runLocalizedStir = async (localReinit: boolean) => {
        await window.__marbling!.runRecipe([
          {
            type: 'config',
            patch: {
              simRes: 64,
              inkRes: 128,
              advectionMode: 'lfm',
              lfmWindow: 8,
              reinitThreshold: 0.08,
              localReinit,
              bcX: 'walled',
              bcY: 'walled',
              damping: 1e6,
              viscosity: 0,
              buoyancy: 0,
            },
          },
          { type: 'preset', name: 'swirl', keepBoundaries: true },
          { type: 'step', count: 1 }, // quiesce velocity
          { type: 'config', patch: { damping: 0.02 } },
          // Crisp stripe across the calm top-right quadrant + localized eddy in bottom-left quadrant
          { type: 'splat-dye', x: 0.5, y: 0.5, radius: 2.0, color: [0.1, 0.2, 0.3] },
          { type: 'splat-dye', x: 0.78, y: 0.78, radius: 0.08, color: [0.95, 0.2, 0.2] },
          // Two opposite stirs in bottom-left quadrant create a tight high-shear eddy there while top-right stays calm
          { type: 'stir', x0: 0.14, y0: 0.18, x1: 0.34, y1: 0.24, radius: 0.055, strength: 3.5 },
          { type: 'stir', x0: 0.34, y0: 0.30, x1: 0.14, y1: 0.24, radius: 0.055, strength: 3.5 },
        ]);

        // Advance until the first adaptive reinitialization fires (up to 30 steps)
        let m = await window.__marbling!.getMetrics();
        let reinitStep = -1;
        for (let s = 1; s <= 30; s++) {
          m = await window.__marbling!.step(1);
          if (m.inkReinitCount > 0) {
            reinitStep = s;
            break;
          }
        }
        const psi = await window.__marbling!.readField('psi');
        const n = 128;
        // Measure average |psi| in the calm top-right tile [96..112)^2 immediately after the reinit event.
        // Global reinit resets all 64 tiles (so calm tile |psi| == 0); localReinit resets only the active
        // eddy closure tiles and leaves the calm tile's smooth displacement completely untouched (> 0).
        let calmDisp = 0;
        let calmCount = 0;
        for (let j = 96; j < 112; j++) {
          for (let i = 96; i < 112; i++) {
            const idx = (j * n + i) * 2;
            calmDisp += Math.hypot(psi[idx], psi[idx + 1]);
            calmCount++;
          }
        }
        return {
          m,
          reinitStep,
          meanCalmDisp: calmDisp / calmCount,
        };
      };

      const local = await runLocalizedStir(true);
      const global = await runLocalizedStir(false);
      return { local, global };
    });

    const totalTiles = (128 / 16) * (128 / 16); // 64 tiles
    expect(res.local.m.nanCount).toBe(0);
    expect(res.global.m.nanCount).toBe(0);
    // Low threshold (0.08 sim cells) must trigger adaptive reinitialization on the high-shear eddy
    expect(res.local.reinitStep).toBeGreaterThan(0);
    expect(res.global.reinitStep).toBeGreaterThan(0);
    expect(res.local.m.inkReinitCount).toBeGreaterThan(0);
    expect(res.global.m.inkReinitCount).toBeGreaterThan(0);
    // Global reinit resets every tile (64/64) including calm regions; local reinit resets strictly a subset
    expect(res.global.m.lastReinitTiles).toBe(totalTiles);
    expect(res.local.m.lastReinitTiles).toBeGreaterThan(0);
    expect(res.local.m.lastReinitTiles).toBeLessThan(totalTiles);
    // Immediately on the reinit step, global reinit wiped calm tile psi to 0, while local preserved it untouched
    expect(res.global.meanCalmDisp).toBeLessThan(1e-7);
    expect(res.local.meanCalmDisp).toBeGreaterThan(1e-5);

    expect(await page.evaluate(() => window.__marbling!.getErrors())).toEqual([]);
    expect(consoleErrors).toEqual([]);
    expect(pageErrors).toEqual([]);
  });

  it('runs the Rayleigh-Taylor benchmark with dramatically sharper interfaces and stronger roll-up under LFM than Semi-Lagrangian', async () => {
    const res = await page.evaluate(async () => {
      const runRT = async (advectionMode: 'lfm' | 'semi-lagrangian', steps: number) => {
        await window.__marbling!.runRecipe([
          {
            type: 'config',
            patch: {
              simRes: 64,
              inkRes: 256,
              advectionMode,
              lfmWindow: 8,
              reinitThreshold: 0.5,
              localReinit: true,
              damping: 0.02,
              viscosity: 0,
              dt: 1 / 60,
            },
          },
          { type: 'preset', name: 'rayleigh-taylor' },
        ]);
        const m = await window.__marbling!.step(steps);
        const dye = await window.__marbling!.readField('dye');
        const vort = await window.__marbling!.readField('vort');

        // Measure interface sharpness:
        // 1. blurredFraction: fraction of ink cells smeared into intermediate density (0.15 < rho < 0.85)
        // 2. Coarea perimeter L = integral |grad rho| dA (exact interface arc length, higher = richer roll-up)
        // 3. Effective interface width w_px = (integral |grad rho| / integral |grad rho|^2) * M (lower = sharper)
        const M = 256;
        let blurredCount = 0;
        let gradL1 = 0;
        let gradL2 = 0;
        const total = M * M;
        let minAlpha = Infinity;
        let maxAlpha = -Infinity;
        const rhoAt = (ii: number, jj: number) => dye[(jj * M + ii) * 4 + 3];
        for (let j = 0; j < M; j++) {
          const jp = Math.min(M - 1, j + 1);
          const jm = Math.max(0, j - 1);
          for (let i = 0; i < M; i++) {
            const rho = rhoAt(i, j);
            minAlpha = Math.min(minAlpha, rho);
            maxAlpha = Math.max(maxAlpha, rho);
            if (rho > 0.15 && rho < 0.85) blurredCount++;
            const ip = (i + 1) % M;
            const im = (i + M - 1) % M;
            const gx = 0.5 * (rhoAt(ip, j) - rhoAt(im, j)) * M;
            const gy = 0.5 * (rhoAt(i, jp) - rhoAt(i, jm)) * M;
            const g = Math.hypot(gx, gy);
            gradL1 += g / total;
            gradL2 += (g * g) / total;
          }
        }
        const effWidthPx = gradL2 > 0 ? (gradL1 / gradL2) * M : Infinity;
        const peakVort = Math.max(...vort.map(Math.abs));
        return {
          m,
          blurredFraction: blurredCount / total,
          ifaceLen: gradL1,
          effWidthPx,
          minAlpha,
          maxAlpha,
          peakVort,
        };
      };

      const lfm = await runRT('lfm', 120);
      const sl = await runRT('semi-lagrangian', 120);
      return { lfm, sl };
    });

    const lfmLimit = defaultMaxDivergenceLimit(64, res.lfm.m.maxSpeed);
    const slLimit = defaultMaxDivergenceLimit(64, res.sl.m.maxSpeed);

    expect(res.lfm.m.nanCount).toBe(0);
    expect(res.sl.m.nanCount).toBe(0);
    expect(res.lfm.m.maxDivergence).toBeLessThanOrEqual(lfmLimit);
    expect(res.sl.m.maxDivergence).toBeLessThanOrEqual(slLimit);

    // Clamped Catmull-Rom + flow maps preserve exact [0, 1] density bounds (zero Gibbs overshoot)
    expect(res.lfm.minAlpha).toBeGreaterThanOrEqual(-1e-4);
    expect(res.lfm.maxAlpha).toBeLessThanOrEqual(1 + 1e-4);

    // Buoyancy generates substantial kinetic energy & vorticity from rest
    expect(res.lfm.m.kineticEnergy).toBeGreaterThan(0.01);
    expect(res.lfm.m.enstrophy).toBeGreaterThan(3.0);

    // LFM + bidirectional ink flow maps produce dramatically sharper interfaces & stronger roll-up than SL
    expect(res.lfm.blurredFraction).toBeLessThan(res.sl.blurredFraction * 0.55);
    expect(res.lfm.effWidthPx).toBeLessThan(res.sl.effWidthPx * 0.5);
    expect(res.lfm.ifaceLen).toBeGreaterThan(res.sl.ifaceLen * 1.5);
    expect(res.lfm.m.enstrophy).toBeGreaterThan(res.sl.m.enstrophy * 1.2);
    expect(res.lfm.peakVort).toBeGreaterThan(res.sl.peakVort * 1.15);

    expect(await page.evaluate(() => window.__marbling!.getErrors())).toEqual([]);
    expect(consoleErrors).toEqual([]);
    expect(pageErrors).toEqual([]);
  });
});
