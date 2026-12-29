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
          {
            type: 'set-palette',
            pigments: Array.from({ length: 8 }, (_, i) => ({
              color: i === 7 ? '#f23333' : '#1a334d',
              opacity: 1.0,
              density: 0,
              viscosity: 1,
              surfactant: 1,
            })),
          },
          { type: 'splat-dye', x: 0.5, y: 0.5, radius: 2.0, pigment: 6 },
          { type: 'splat-dye', x: 0.78, y: 0.78, radius: 0.08, pigment: 7 },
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

  it('retains high energy & vorticity across lfmWindow = 1, 8, and 16 without clipping or blowup (C1)', async () => {
    const res = await page.evaluate(async () => {
      const runWindow = async (lfmWindow: number) => {
        const m0 = await window.__marbling!.runRecipe([
          {
            type: 'config',
            patch: {
              simRes: 64,
              inkRes: 64,
              advectionMode: 'lfm',
              lfmWindow,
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
        return {
          keRatio: mEnd.kineticEnergy / m0.kineticEnergy,
          enstRatio: mEnd.enstrophy / m0.enstrophy,
          peakVort,
          maxDiv: mEnd.maxDivergence,
          maxSpeed: mEnd.maxSpeed,
          nanCount: mEnd.nanCount,
        };
      };

      const w1 = await runWindow(1);
      const w8 = await runWindow(8);
      const w16 = await runWindow(16);
      return { w1, w8, w16 };
    });

    for (const [label, r] of Object.entries(res)) {
      const limit = defaultMaxDivergenceLimit(64, r.maxSpeed);
      expect(r.nanCount, `${label} nanCount`).toBe(0);
      expect(r.maxDiv, `${label} maxDivergence`).toBeLessThanOrEqual(limit);
      expect(r.keRatio, `${label} keRatio`).toBeGreaterThan(0.91);
      expect(r.keRatio, `${label} keRatio upper bound`).toBeLessThan(1.05);
      expect(r.enstRatio, `${label} enstRatio`).toBeGreaterThan(0.79);
      expect(r.peakVort, `${label} peakVort`).toBeGreaterThan(40);
    }
    // K=8 and K=16 must stay tightly competitive with K=1 (never degrade due to premature rotation clipping)
    expect(res.w8.keRatio).toBeGreaterThanOrEqual(res.w1.keRatio - 0.04);
    expect(res.w16.keRatio).toBeGreaterThanOrEqual(res.w1.keRatio - 0.04);

    expect(await page.evaluate(() => window.__marbling!.getErrors())).toEqual([]);
    expect(consoleErrors).toEqual([]);
    expect(pageErrors).toEqual([]);
  });

  it('handles sub-half-cell inflow, periodic tangential seams, physical psi, and suction clamping (C2/C3/C4/M2)', async () => {
    const res = await page.evaluate(async () => {
      const measureInflow = async (advectionMode: 'lfm' | 'semi-lagrangian') => {
        await window.__marbling!.runRecipe([
          {
            type: 'config',
            patch: {
              simRes: 64,
              inkRes: 64,
              advectionMode,
              lfmWindow: 8,
              bcX: 'walled',
              bcY: 'periodic',
              damping: 1e6,
              viscosity: 0,
              buoyancy: 0,
              dt: 1 / 60,
            },
          },
          { type: 'preset', name: 'swirl', keepBoundaries: true },
          { type: 'step', count: 1 }, // quiesce swirl cleanly so inflow channel starts strictly uniform
          {
            type: 'config',
            patch: {
              bcX: 'inflow',
              bcY: 'periodic',
              inflowSpeed: 0.45, // u*dt = 0.0075 < 0.5/64 = 0.0078125 (sub-half-cell!)
              damping: 0,
            },
          },
          // Uniform dark dye in spare slot 7 so injected blue/amber inflow bands (slots 0 & 1) are unmistakable
          {
            type: 'set-palette',
            pigments: [
              { color: '#174b78', opacity: 0.78, density: 0, viscosity: 1, surfactant: 1 },
              { color: '#eb9c3d', opacity: 0.78, density: 0, viscosity: 1, surfactant: 1 },
              { color: '#2e9e99', opacity: 0.65, density: 0, viscosity: 1, surfactant: 1 },
              { color: '#e05b52', opacity: 0.68, density: 0, viscosity: 1, surfactant: 1 },
              { color: '#75479e', opacity: 0.68, density: 0, viscosity: 1, surfactant: 1 },
              { color: '#f0d99e', opacity: 0.65, density: 0, viscosity: 1, surfactant: 1 },
              { color: '#3b7a57', opacity: 0.65, density: 0, viscosity: 1, surfactant: 1 },
              { color: '#0d0d0d', opacity: 1.0, density: 0, viscosity: 1, surfactant: 1 },
            ],
          },
          { type: 'splat-dye', x: 0.5, y: 0.5, radius: 2.0, pigment: 7 },
        ]);
        const m = await window.__marbling!.step(40);
        const dye = await window.__marbling!.readField('dye');
        const psi = await window.__marbling!.readField('psi');
        const M = 64;
        // Sample column i = 4 (x ~ 0.07, well behind inflow front at x = 0.45 * 40/60 = 0.30)
        // Band A (fract(8y) < 0.5): blue (0.11, 0.30, 0.48) at y ~ 0.031 (j = 2)
        // Band B (fract(8y) >= 0.5): amber (0.93, 0.67, 0.28) at y ~ 0.094 (j = 6)
        const col = 4;
        const idxBlue = (2 * M + col) * 4;
        const idxAmber = (6 * M + col) * 4;
        const blueR = dye[idxBlue];
        const blueB = dye[idxBlue + 2];
        const amberR = dye[idxAmber];
        const amberB = dye[idxAmber + 2];

        // Check physical psi on inflow region (i = 4, pos.x = 4.5/64)
        let maxPsiXErr = 0;
        let maxSeamJumpY = 0;
        if (advectionMode === 'lfm') {
          const posX = (col + 0.5) / M;
          for (let j = 0; j < M; j++) {
            const pIdx = (j * M + col) * 2;
            maxPsiXErr = Math.max(maxPsiXErr, Math.abs(psi[pIdx] + posX));
          }
          // Check continuity across periodic Y seam (j = 0 vs j = M - 1) in inflow columns
          for (let i = 0; i < 12; i++) {
            const topDy = psi[((M - 1) * M + i) * 2 + 1];
            const botDy = psi[(0 * M + i) * 2 + 1];
            maxSeamJumpY = Math.max(maxSeamJumpY, Math.abs(topDy - botDy));
          }
        }
        return { m, blueR, blueB, amberR, amberB, maxPsiXErr, maxSeamJumpY };
      };

      const lfmInflow = await measureInflow('lfm');
      const slInflow = await measureInflow('semi-lagrangian');

      // Also verify cross-seam vertical drift stays smooth across j=0 / j=M-1 under inflow + periodic Y
      await window.__marbling!.runRecipe([
        {
          type: 'config',
          patch: {
            simRes: 64,
            inkRes: 64,
            advectionMode: 'lfm',
            bcX: 'inflow',
            bcY: 'periodic',
            inflowSpeed: 0.9,
            damping: 0,
            viscosity: 0,
            buoyancy: 0,
            dt: 1 / 60,
          },
        },
        { type: 'preset', name: 'channel-obstacle', keepBoundaries: true },
        { type: 'clear-obstacles' },
        // Stir upward across the periodic Y seam near the inflow edge
        { type: 'stir', x0: 0.15, y0: 0.9, x1: 0.15, y1: 1.1, radius: 0.12, strength: 1.8 },
      ]);
      const mSeam = await window.__marbling!.step(25);
      const psiSeam = await window.__marbling!.readField('psi');
      const M = 64;
      let maxCrossSeamJump = 0;
      for (let i = 1; i < 14; i++) {
        const dyTop = psiSeam[((M - 1) * M + i) * 2 + 1];
        const dyBot = psiSeam[(0 * M + i) * 2 + 1];
        maxCrossSeamJump = Math.max(maxCrossSeamJump, Math.abs(dyTop - dyBot));
      }

      // M2: Verify outflow suction (inflowSpeed < 0) clamps x + psi.x <= 1.0
      await window.__marbling!.runRecipe([
        {
          type: 'config',
          patch: {
            simRes: 64,
            inkRes: 64,
            advectionMode: 'lfm',
            bcX: 'inflow',
            bcY: 'walled',
            inflowSpeed: -0.6,
            damping: 0,
            viscosity: 0,
            buoyancy: 0,
            dt: 1 / 60,
          },
        },
        { type: 'preset', name: 'channel-obstacle', keepBoundaries: true },
        { type: 'clear-obstacles' },
      ]);
      const mSuction = await window.__marbling!.step(20);
      const psiSuction = await window.__marbling!.readField('psi');
      let maxSrcX = -Infinity;
      let minSrcX = Infinity;
      for (let j = 0; j < M; j++) {
        for (let i = 0; i < M; i++) {
          const x = (i + 0.5) / M;
          const srcX = x + psiSuction[(j * M + i) * 2];
          maxSrcX = Math.max(maxSrcX, srcX);
          minSrcX = Math.min(minSrcX, srcX);
        }
      }

      return { lfmInflow, slInflow, mSeam, maxCrossSeamJump, mSuction, maxSrcX, minSrcX };
    });

    // Both LFM and SL must inject crisp blue/amber bands even at sub-half-cell speed u*dt < 0.5/inkRes
    expect(res.lfmInflow.m.nanCount).toBe(0);
    expect(res.slInflow.m.nanCount).toBe(0);
    expect(res.lfmInflow.amberR - res.lfmInflow.blueR).toBeGreaterThan(0.5);
    expect(res.lfmInflow.blueB - res.lfmInflow.amberB).toBeGreaterThan(0.1);
    expect(res.slInflow.amberR - res.slInflow.blueR).toBeGreaterThan(0.35);
    expect(res.slInflow.blueB - res.slInflow.amberB).toBeGreaterThan(0.08);

    // Unified displacement d_psi.x == -pos.x on inflow region (not overloaded [y, 0]) and seam-continuous
    expect(res.lfmInflow.maxPsiXErr).toBeLessThan(1e-4);
    expect(res.lfmInflow.maxSeamJumpY).toBeLessThan(0.02);
    expect(res.mSeam.nanCount).toBe(0);
    expect(res.maxCrossSeamJump).toBeLessThan(0.12);

    // Outflow suction clamps source coordinates cleanly inside [0, 1]
    expect(res.mSuction.nanCount).toBe(0);
    expect(res.maxSrcX).toBeLessThanOrEqual(1.0 + 1e-4);
    expect(res.minSrcX).toBeGreaterThanOrEqual(-1e-4);

    expect(await page.evaluate(() => window.__marbling!.getErrors())).toEqual([]);
    expect(consoleErrors).toEqual([]);
    expect(pageErrors).toEqual([]);
  });

  it('keeps ink maps consistent across obstacle edits, splats, advection toggles, and window shrinks (C5/M4/M5)', async () => {
    const res = await page.evaluate(async () => {
      await window.__marbling!.runRecipe([
        {
          type: 'config',
          patch: {
            simRes: 64,
            inkRes: 64,
            advectionMode: 'lfm',
            lfmWindow: 8,
            reinitThreshold: 5.0,
            damping: 0.01,
            viscosity: 0,
            buoyancy: 0,
          },
        },
        { type: 'preset', name: 'swirl' },
      ]);

      await window.__marbling!.step(15);
      // Place parametric obstacle mid-flow -> should bake ink maps cleanly (distortion == 0)
      await window.__marbling!.applyOp({
        type: 'add-obstacle',
        obstacle: { shape: 'circle', x: 0.5, y: 0.5, radius: 0.14 },
      });
      const mAfterPaint = await window.__marbling!.getMetrics();
      await window.__marbling!.step(12);

      // Clear obstacle mid-flow -> must bake ink maps so distortion does not spike
      await window.__marbling!.applyOp({ type: 'clear-obstacles' });
      const mAfterClear = await window.__marbling!.getMetrics();
      const mAfterClearStep = await window.__marbling!.step(5);

      // Splat dye after stepping -> immediately zeroes maxMapDistortion
      await window.__marbling!.applyOp({
        type: 'splat-dye',
        x: 0.3,
        y: 0.3,
        radius: 0.08,
        pigment: 3,
      });
      const mAfterSplat = await window.__marbling!.getMetrics();

      // Advance so psi becomes non-zero, then switch to semi-lagrangian -> psi & distortion immediately zeroed
      await window.__marbling!.step(8);
      await window.__marbling!.setConfig({ advectionMode: 'semi-lagrangian' });
      const mAfterSlSwitch = await window.__marbling!.getMetrics();
      const psiAfterSlSwitch = await window.__marbling!.readField('psi');
      let maxPsiAfterSl = 0;
      for (let k = 0; k < psiAfterSlSwitch.length; k++) {
        maxPsiAfterSl = Math.max(maxPsiAfterSl, Math.abs(psiAfterSlSwitch[k]));
      }

      // Switch back to lfm, step 4 frames with lfmWindow = 8, shrink lfmWindow to 4, step 4 more
      await window.__marbling!.setConfig({ advectionMode: 'lfm', lfmWindow: 8 });
      await window.__marbling!.step(4);
      await window.__marbling!.setConfig({ lfmWindow: 4 });
      const mAfterShrink = await window.__marbling!.step(4);

      return {
        mAfterPaint,
        mAfterClear,
        mAfterClearStep,
        mAfterSplat,
        mAfterSlSwitch,
        maxPsiAfterSl,
        mAfterShrink,
      };
    });

    expect(res.mAfterPaint.maxMapDistortion).toBe(0);
    expect(res.mAfterClear.maxMapDistortion).toBe(0);
    expect(res.mAfterClearStep.nanCount).toBe(0);
    expect(res.mAfterClearStep.maxMapDistortion).toBeLessThan(0.5);
    expect(res.mAfterSplat.maxMapDistortion).toBe(0);
    expect(res.mAfterSlSwitch.maxMapDistortion).toBe(0);
    expect(res.maxPsiAfterSl).toBe(0);
    expect(res.mAfterShrink.nanCount).toBe(0);
    expect(res.mAfterShrink.maxDivergence).toBeLessThanOrEqual(
      defaultMaxDivergenceLimit(64, res.mAfterShrink.maxSpeed),
    );

    expect(await page.evaluate(() => window.__marbling!.getErrors())).toEqual([]);
    expect(consoleErrors).toEqual([]);
    expect(pageErrors).toEqual([]);
  });

  it('matches walled no-slip viscous boundary layer closely between lfmWindow=1 and lfmWindow=8 (C6)', async () => {
    const res = await page.evaluate(async () => {
      const runVisc = async (lfmWindow: number) => {
        await window.__marbling!.runRecipe([
          {
            type: 'config',
            patch: {
              simRes: 64,
              inkRes: 64,
              advectionMode: 'lfm',
              lfmWindow,
              bcX: 'walled',
              bcY: 'walled',
              wallSlip: 'no-slip',
              viscosity: 0.01,
              damping: 0,
              buoyancy: 0,
              dt: 1 / 60,
            },
          },
          { type: 'preset', name: 'vortex-pair', keepBoundaries: true },
        ]);
        const m = await window.__marbling!.step(35);
        const u = await window.__marbling!.readField('u');
        const vort = await window.__marbling!.readField('vort');
        const N = 64;
        // Measure wall-adjacent row j = 0 speed & vorticity L2 norm
        let wallUSq = 0;
        let wallVortSq = 0;
        for (let i = 0; i < N; i++) {
          const ux = 0.5 * (u[0 * (N + 1) + i] + u[0 * (N + 1) + i + 1]);
          wallUSq += ux * ux;
          wallVortSq += vort[i] * vort[i];
        }
        return {
          m,
          wallURms: Math.sqrt(wallUSq / N),
          wallVortRms: Math.sqrt(wallVortSq / N),
        };
      };

      const w1 = await runVisc(1);
      const w8 = await runVisc(8);
      return { w1, w8 };
    });

    expect(res.w1.m.nanCount).toBe(0);
    expect(res.w8.m.nanCount).toBe(0);
    expect(res.w8.m.maxDivergence).toBeLessThanOrEqual(defaultMaxDivergenceLimit(64, res.w8.m.maxSpeed));

    // Pre-viscosity projection prevents grad(q) boundary contamination; wall velocity & vorticity agree tightly
    const uRelErr = Math.abs(res.w8.wallURms - res.w1.wallURms) / Math.max(res.w1.wallURms, 1e-6);
    const vortRelErr = Math.abs(res.w8.wallVortRms - res.w1.wallVortRms) / Math.max(res.w1.wallVortRms, 1e-6);
    const keRelErr =
      Math.abs(res.w8.m.kineticEnergy - res.w1.m.kineticEnergy) / Math.max(res.w1.m.kineticEnergy, 1e-6);
    expect(uRelErr).toBeLessThan(0.08);
    expect(vortRelErr).toBeLessThan(0.08);
    expect(keRelErr).toBeLessThan(0.08);

    expect(await page.evaluate(() => window.__marbling!.getErrors())).toEqual([]);
    expect(consoleErrors).toEqual([]);
    expect(pageErrors).toEqual([]);
  });

  it('decouples preset keepBoundaries from default buoyancy while preserving explicit/exported custom buoyancy', async () => {
    const res = await page.evaluate(async () => {
      // 1. Starting from swirl (buoyancy=0), handwritten keepBoundaries: true on rayleigh-taylor
      // must keep custom walled/walled BCs AND apply default buoyancy=1.8 so the plume moves.
      await window.__marbling!.loadPreset('swirl');
      const mRt = await window.__marbling!.runRecipe([
        { type: 'config', patch: { simRes: 64, inkRes: 64, bcX: 'walled', bcY: 'walled' } },
        { type: 'preset', name: 'rayleigh-taylor', keepBoundaries: true },
        { type: 'step', count: 20 },
      ]);
      const cfgRt = window.__marbling!.getConfig();

      // 2. Starting from rayleigh-taylor (buoyancy=1.8), handwritten keepBoundaries: true on swirl
      // must keep walled/walled BCs AND reset buoyancy back to 0 (no buoyancy leak).
      await window.__marbling!.runRecipe([
        { type: 'config', patch: { bcX: 'walled', bcY: 'walled' } },
        { type: 'preset', name: 'swirl', keepBoundaries: true },
      ]);
      const cfgSwirl = window.__marbling!.getConfig();

      // 3. Exported recipe built via buildInitialRecipe (op 0 config has buoyancy=3.2, op 1 preset
      // has keepBoundaries: true & keepBuoyancy: true) replays identically via BOTH runRecipe and individual applyOp.
      await window.__marbling!.loadPreset('swirl');
      await window.__marbling!.setConfig({
        preset: 'rayleigh-taylor',
        bcX: 'walled',
        bcY: 'walled',
        buoyancy: 3.2,
      });
      const exported = window.__marbling!.exportRecipe();
      await window.__marbling!.loadPreset('swirl');
      for (const op of exported) {
        await window.__marbling!.applyOp(op);
      }
      const cfgExportReplayApplyOp = window.__marbling!.getConfig();

      // 4. Legacy exported recipe (config with explicit buoyancy + preset with only keepBoundaries: true)
      // AND config patch carrying both preset & buoyancy must preserve explicit buoyancy.
      await window.__marbling!.loadPreset('rayleigh-taylor');
      const mLegacyZero = await window.__marbling!.runRecipe([
        { type: 'config', patch: { simRes: 64, inkRes: 64, bcX: 'walled', bcY: 'walled', buoyancy: 0 } },
        { type: 'preset', name: 'rayleigh-taylor', keepBoundaries: true },
        { type: 'step', count: 10 },
      ]);
      const cfgLegacyZero = window.__marbling!.getConfig();

      await window.__marbling!.runRecipe([
        {
          type: 'config',
          patch: { preset: 'rayleigh-taylor', bcX: 'walled', bcY: 'walled', buoyancy: 3.4 },
        },
        { type: 'preset', name: 'rayleigh-taylor', keepBoundaries: true },
      ]);
      const cfgBothPresetAndBuoy = window.__marbling!.getConfig();

      // 5. Orthogonality: explicit buoyancy before preset WITHOUT keepBoundaries keeps explicit buoyancy
      // while applying preset default boundaries (periodic/walled for rayleigh-taylor).
      await window.__marbling!.setConfig({ bcX: 'walled', bcY: 'walled' });
      await window.__marbling!.runRecipe([
        { type: 'config', patch: { buoyancy: 2.7 } },
        { type: 'preset', name: 'rayleigh-taylor' },
      ]);
      const cfgDefaultBcExplicitBuoy = window.__marbling!.getConfig();

      // 6. Multi-phase recipe: explicit buoyancy before a step does NOT leak past step() into a later preset.
      await window.__marbling!.runRecipe([
        { type: 'preset', name: 'swirl' },
        { type: 'config', patch: { buoyancy: 0 } },
        { type: 'step', count: 2 },
        { type: 'config', patch: { bcX: 'walled', bcY: 'walled' } },
        { type: 'preset', name: 'rayleigh-taylor', keepBoundaries: true },
      ]);
      const cfgMultiPhaseRt = window.__marbling!.getConfig();

      await window.__marbling!.runRecipe([
        { type: 'preset', name: 'rayleigh-taylor' },
        { type: 'config', patch: { buoyancy: 3.0 } },
        { type: 'step', count: 2 },
        { type: 'preset', name: 'swirl', keepBoundaries: true },
      ]);
      const cfgMultiPhaseSwirl = window.__marbling!.getConfig();

      // 7. Validation rejects non-boolean preset.keepBuoyancy
      let rejectedBadKeepBuoyancy = false;
      try {
        await window.__marbling!.applyOp({
          type: 'preset',
          name: 'rayleigh-taylor',
          keepBuoyancy: 'yes' as unknown as boolean,
        });
      } catch {
        rejectedBadKeepBuoyancy = true;
      }

      return {
        mRt,
        cfgRt,
        cfgSwirl,
        exportedPresetOp: exported[1],
        cfgExportReplayApplyOp,
        mLegacyZero,
        cfgLegacyZero,
        cfgBothPresetAndBuoy,
        cfgDefaultBcExplicitBuoy,
        cfgMultiPhaseRt,
        cfgMultiPhaseSwirl,
        rejectedBadKeepBuoyancy,
      };
    });

    expect(res.cfgRt.bcX).toBe('walled');
    expect(res.cfgRt.bcY).toBe('walled');
    expect(res.cfgRt.buoyancy).toBeCloseTo(1.8, 5);
    expect(res.mRt.nanCount).toBe(0);
    expect(res.mRt.kineticEnergy).toBeGreaterThan(1e-4);

    expect(res.cfgSwirl.bcX).toBe('walled');
    expect(res.cfgSwirl.bcY).toBe('walled');
    expect(res.cfgSwirl.buoyancy).toBe(0);

    expect(res.exportedPresetOp).toEqual({
      type: 'preset',
      name: 'rayleigh-taylor',
      keepBoundaries: true,
      keepBuoyancy: true,
      keepPalette: true,
      keepTurbulence: true,
    });
    expect(res.cfgExportReplayApplyOp.preset).toBe('rayleigh-taylor');
    expect(res.cfgExportReplayApplyOp.bcX).toBe('walled');
    expect(res.cfgExportReplayApplyOp.bcY).toBe('walled');
    expect(res.cfgExportReplayApplyOp.buoyancy).toBeCloseTo(3.2, 5);

    expect(res.cfgLegacyZero.buoyancy).toBe(0);
    expect(res.mLegacyZero.kineticEnergy).toBe(0);
    expect(res.cfgBothPresetAndBuoy.buoyancy).toBeCloseTo(3.4, 5);

    expect(res.cfgDefaultBcExplicitBuoy.bcX).toBe('periodic');
    expect(res.cfgDefaultBcExplicitBuoy.bcY).toBe('walled');
    expect(res.cfgDefaultBcExplicitBuoy.buoyancy).toBeCloseTo(2.7, 5);

    expect(res.cfgMultiPhaseRt.bcX).toBe('walled');
    expect(res.cfgMultiPhaseRt.bcY).toBe('walled');
    expect(res.cfgMultiPhaseRt.buoyancy).toBeCloseTo(1.8, 5);
    expect(res.cfgMultiPhaseSwirl.buoyancy).toBe(0);

    expect(res.rejectedBadKeepBuoyancy).toBe(true);

    expect(await page.evaluate(() => window.__marbling!.getErrors())).toEqual([]);
    expect(consoleErrors).toEqual([]);
    expect(pageErrors).toEqual([]);
  });

  it('keeps multi-reinit localReinit strictly local on decoupled high-res vortex-pair and rayleigh-taylor without seam artifacts', async () => {
    const res = await page.evaluate(async () => {
      // 1. Decoupled 64^2 / 256^2 (256 tiles) vortex-pair: localReinit vs global reinit
      const runVortex = async (localReinit: boolean) => {
        await window.__marbling!.runRecipe([
          {
            type: 'config',
            patch: {
              simRes: 64,
              inkRes: 256,
              advectionMode: 'lfm',
              lfmWindow: 8,
              reinitThreshold: 0.35,
              localReinit,
              damping: 0.02,
              viscosity: 0,
              buoyancy: 0,
              dt: 1 / 60,
            },
          },
          { type: 'preset', name: 'vortex-pair' },
        ]);
        const events: Array<{ step: number; tiles: number; dist: number }> = [];
        let prevCount = 0;
        let calmDispAfterFirst = 0;
        let lastM = await window.__marbling!.getMetrics();
        for (let s = 1; s <= 45; s++) {
          const m = await window.__marbling!.step(1);
          if (m.inkReinitCount > prevCount) {
            prevCount = m.inkReinitCount;
            events.push({ step: s, tiles: m.lastReinitTiles, dist: m.maxMapDistortion });
            if (events.length === 1) {
              // Measure calm outer top-left tile [0..16)^2 displacement immediately after first reinit
              const psiTile = await window.__marbling!.readField('psi', {
                x: 0,
                y: 0,
                width: 16,
                height: 16,
              });
              let sum = 0;
              for (let k = 0; k < psiTile.length; k += 2) {
                sum += Math.hypot(psiTile[k], psiTile[k + 1]);
              }
              calmDispAfterFirst = sum / (psiTile.length / 2);
            }
          }
          lastM = m;
        }
        const dye = await window.__marbling!.readField('dye');
        // Check left-right mirror symmetry of dye (vortex-pair is symmetric around x = 0.5)
        const M = 256;
        let symSum = 0;
        for (let j = 0; j < M; j++) {
          for (let i = 0; i < M / 2; i++) {
            const a = (j * M + i) * 4;
            const b = (j * M + (M - 1 - i)) * 4;
            symSum +=
              Math.abs(dye[a] - dye[b]) +
              Math.abs(dye[a + 1] - dye[b + 1]) +
              Math.abs(dye[a + 2] - dye[b + 2]);
          }
        }
        const meanSymErr = symSum / ((M * M) / 2 * 3);
        return { events, calmDispAfterFirst, lastM, dye, meanSymErr };
      };

      const vpLocal = await runVortex(true);
      const vpGlobal = await runVortex(false);

      let vpDiffSum = 0;
      for (let k = 0; k < vpLocal.dye.length; k++) {
        vpDiffSum += Math.abs(vpLocal.dye[k] - vpGlobal.dye[k]);
      }
      const vpDyeL1Diff = vpDiffSum / vpLocal.dye.length;

      // 2. Decoupled 64^2 / 256^2 (256 tiles) rayleigh-taylor: verify multi-reinit locality & zero stale-dyeInit flecks
      await window.__marbling!.runRecipe([
        {
          type: 'config',
          patch: {
            simRes: 64,
            inkRes: 256,
            advectionMode: 'lfm',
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
      const rtEvents: Array<{ step: number; tiles: number; distAtEvent: number; distNext: number }> = [];
      let rtPrevCount = 0;
      let rtLastM = await window.__marbling!.getMetrics();
      for (let s = 1; s <= 64; s++) {
        const m = await window.__marbling!.step(1);
        if (rtEvents.length > 0 && rtEvents[rtEvents.length - 1].distNext < 0) {
          rtEvents[rtEvents.length - 1].distNext = m.maxMapDistortion;
        }
        if (m.inkReinitCount > rtPrevCount) {
          rtPrevCount = m.inkReinitCount;
          rtEvents.push({
            step: s,
            tiles: m.lastReinitTiles,
            distAtEvent: m.maxMapDistortion,
            distNext: -1,
          });
        }
        rtLastM = m;
      }

      const rtDye = await window.__marbling!.readField('dye');
      const rtM = 256;
      let rtMinA = Infinity;
      let rtMaxA = -Infinity;
      let rtSymSum = 0;
      let rtTopBandMinA = Infinity;
      let rtBotBandMaxA = -Infinity;
      for (let j = 0; j < rtM; j++) {
        for (let i = 0; i < rtM; i++) {
          const a = rtDye[(j * rtM + i) * 4 + 3];
          if (a < rtMinA) rtMinA = a;
          if (a > rtMaxA) rtMaxA = a;
          if (j >= Math.floor(rtM * 0.94)) {
            if (a < rtTopBandMinA) rtTopBandMinA = a;
          }
          if (j < Math.floor(rtM * 0.06)) {
            if (a > rtBotBandMaxA) rtBotBandMaxA = a;
          }
        }
        for (let i = 0; i < rtM / 2; i++) {
          const aIdx = (j * rtM + i) * 4;
          const bIdx = (j * rtM + (rtM - 1 - i)) * 4;
          rtSymSum +=
            Math.abs(rtDye[aIdx] - rtDye[bIdx]) +
            Math.abs(rtDye[aIdx + 1] - rtDye[bIdx + 1]) +
            Math.abs(rtDye[aIdx + 2] - rtDye[bIdx + 2]);
        }
      }
      const rtMeanSymErr = rtSymSum / ((rtM * rtM) / 2 * 3);

      const expectedDom = `${rtLastM.lastReinitTiles}/256`;

      return {
        vpLocalEvents: vpLocal.events,
        vpGlobalEvents: vpGlobal.events,
        vpLocalCalmDisp: vpLocal.calmDispAfterFirst,
        vpGlobalCalmDisp: vpGlobal.calmDispAfterFirst,
        vpLocalSymErr: vpLocal.meanSymErr,
        vpLocalNan: vpLocal.lastM.nanCount,
        vpGlobalNan: vpGlobal.lastM.nanCount,
        vpDyeL1Diff,
        rtEvents,
        rtNan: rtLastM.nanCount,
        rtMaxDiv: rtLastM.maxDivergence,
        rtMaxSpeed: rtLastM.maxSpeed,
        rtLastReinitTiles: rtLastM.lastReinitTiles,
        rtMinA,
        rtMaxA,
        rtMeanSymErr,
        rtTopBandMinA,
        rtBotBandMaxA,
        expectedDom,
      };
    });

    const totalTiles = (256 / 16) * (256 / 16); // 256 tiles

    // Vortex-pair: localReinit fires locally on < 30% of tiles (instead of falling back to 256/256),
    // preserves calm outer displacement, keeps mirror symmetry, and closely matches global dye.
    expect(res.vpLocalNan).toBe(0);
    expect(res.vpGlobalNan).toBe(0);
    expect(res.vpLocalEvents.length).toBeGreaterThanOrEqual(2);
    expect(res.vpGlobalEvents.length).toBeGreaterThanOrEqual(1);
    expect(res.vpGlobalEvents[0].tiles).toBe(totalTiles);
    expect(res.vpLocalEvents[0].tiles).toBeGreaterThan(0);
    expect(res.vpLocalEvents[0].tiles).toBeLessThan(totalTiles * 0.3);
    expect(res.vpLocalEvents[1].tiles).toBeLessThan(totalTiles * 0.45);
    expect(res.vpGlobalCalmDisp).toBeLessThan(1e-7);
    expect(res.vpLocalCalmDisp).toBeGreaterThan(1e-4);
    expect(res.vpLocalSymErr).toBeLessThan(5e-4);
    expect(res.vpDyeL1Diff).toBeLessThan(0.015);

    // Rayleigh-Taylor: multiple consecutive local reinits (first 4 all < 35% of 256 tiles) with clean dye & symmetry
    expect(res.rtNan).toBe(0);
    expect(res.rtMaxDiv).toBeLessThanOrEqual(defaultMaxDivergenceLimit(64, res.rtMaxSpeed));
    expect(res.rtEvents.length).toBeGreaterThanOrEqual(4);
    expect(res.rtEvents[0].distNext).toBeLessThan(0.35);
    for (let i = 0; i < 4; i++) {
      expect(res.rtEvents[i].tiles, `RT local reinit #${i + 1} tiles`).toBeGreaterThan(0);
      expect(res.rtEvents[i].tiles, `RT local reinit #${i + 1} tiles`).toBeLessThan(totalTiles * 0.35);
      if (res.rtEvents[i].distNext >= 0) {
        expect(res.rtEvents[i].distNext, `RT local reinit #${i + 1} distNext`).toBeLessThan(0.85);
      }
    }
    expect(res.rtMinA).toBeGreaterThanOrEqual(-1e-4);
    expect(res.rtMaxA).toBeLessThanOrEqual(1 + 1e-4);
    expect(res.rtMeanSymErr).toBeLessThan(5e-4);
    expect(res.rtTopBandMinA).toBeGreaterThan(0.95);
    expect(res.rtBotBandMaxA).toBeLessThan(0.05);

    // Diagnostics panel exposes live "Reinit Tiles" readout matching the exact latest non-zero reinit count
    expect(res.rtLastReinitTiles).toBeGreaterThan(0);
    await page.waitForFunction(
      (expected) => {
        const labels = Array.from(document.querySelectorAll('.tp-lblv_l'));
        for (const lbl of labels) {
          if (lbl.textContent?.trim() === 'Reinit Tiles') {
            const input = lbl.parentElement?.querySelector('input');
            const val = input?.value ?? lbl.parentElement?.textContent ?? '';
            return val === expected;
          }
        }
        return false;
      },
      res.expectedDom,
      { timeout: 5000 },
    );

    expect(await page.evaluate(() => window.__marbling!.getErrors())).toEqual([]);
    expect(consoleErrors).toEqual([]);
    expect(pageErrors).toEqual([]);
  });

  it('advects sub-half-cell inflow through local-epoch tiles, avoids solid-border distortion spikes, and clears lastReinitTiles in SL mode', async () => {
    const res = await page.evaluate(async () => {
      // 1. Sub-half-cell inflow (u*dt*M = 0.48 < 0.5) passing through locally-reinitialized ep > 0 tiles
      await window.__marbling!.runRecipe([
        {
          type: 'config',
          patch: {
            simRes: 64,
            inkRes: 64,
            advectionMode: 'lfm',
            localReinit: true,
            reinitThreshold: 0.05,
            bcX: 'walled',
            bcY: 'periodic',
            damping: 1e6,
            viscosity: 0,
            buoyancy: 0,
            dt: 1 / 60,
          },
        },
        { type: 'preset', name: 'swirl', keepBoundaries: true },
        { type: 'step', count: 1 },
        { type: 'config', patch: { bcX: 'inflow', bcY: 'periodic', inflowSpeed: 0.45, damping: 0 } },
        {
          type: 'set-palette',
          pigments: [
            { color: '#174b78', opacity: 0.78, density: 0, viscosity: 1, surfactant: 1 },
            { color: '#eb9c3d', opacity: 0.78, density: 0, viscosity: 1, surfactant: 1 },
            { color: '#2e9e99', opacity: 0.65, density: 0, viscosity: 1, surfactant: 1 },
            { color: '#e05b52', opacity: 0.68, density: 0, viscosity: 1, surfactant: 1 },
            { color: '#75479e', opacity: 0.68, density: 0, viscosity: 1, surfactant: 1 },
            { color: '#f0d99e', opacity: 0.65, density: 0, viscosity: 1, surfactant: 1 },
            { color: '#3b7a57', opacity: 0.65, density: 0, viscosity: 1, surfactant: 1 },
            { color: '#0d0d0d', opacity: 1.0, density: 0, viscosity: 1, surfactant: 1 },
          ],
        },
        { type: 'splat-dye', x: 0.5, y: 0.5, radius: 2.0, pigment: 7 },
        { type: 'stir', x0: 0.08, y0: 0.35, x1: 0.22, y1: 0.45, radius: 0.06, strength: 2.5 },
        { type: 'stir', x0: 0.22, y0: 0.50, x1: 0.08, y1: 0.40, radius: 0.06, strength: 2.5 },
      ]);
      let firstLocalTiles = 0;
      for (let s = 1; s <= 15; s++) {
        const m = await window.__marbling!.step(1);
        if (m.inkReinitCount > 0 && firstLocalTiles === 0) {
          firstLocalTiles = m.lastReinitTiles;
        }
      }
      // Quiesce the stir and advance uniform sub-half-cell inflow for 60 steps
      await window.__marbling!.setConfig({ damping: 1e6, reinitThreshold: 5.0 });
      await window.__marbling!.step(1);
      await window.__marbling!.setConfig({ damping: 0 });
      const mInflow = await window.__marbling!.step(60);
      const dyeIn = await window.__marbling!.readField('dye');
      // Column i = 10 sits well behind the front (x ~ 0.16 vs 0.45): check amber band inside reinitialized tile (j=22)
      // and blue band inside reinitialized tile (j=26), plus calm amber row (j=6)
      const col10CalmAmberR = dyeIn[(6 * 64 + 10) * 4];
      const col10LocalAmberR = dyeIn[(22 * 64 + 10) * 4];
      const col10LocalBlueR = dyeIn[(26 * 64 + 10) * 4];

      // 2. channel-obstacle at 64^2/256^2: solid-cell tagging prevents spurious step-2 solid-(0,0) distortion spike
      await window.__marbling!.runRecipe([
        {
          type: 'config',
          patch: {
            simRes: 64,
            inkRes: 256,
            advectionMode: 'lfm',
            localReinit: true,
            reinitThreshold: 0.5,
            damping: 0.02,
            viscosity: 0,
            buoyancy: 0,
            dt: 1 / 60,
          },
        },
        { type: 'preset', name: 'channel-obstacle' },
      ]);
      const mChan2 = await window.__marbling!.step(2);
      const mChan25 = await window.__marbling!.step(23);

      // 3. Switching from LFM (after reinit) to Semi-Lagrangian clears lastReinitTiles immediately and after stepping
      await window.__marbling!.setConfig({ advectionMode: 'semi-lagrangian' });
      const mSl0 = await window.__marbling!.getMetrics();
      const mSl3 = await window.__marbling!.step(3);

      return {
        firstLocalTiles,
        mInflowNan: mInflow.nanCount,
        col10CalmAmberR,
        col10LocalAmberR,
        col10LocalBlueR,
        mChan2,
        mChan25,
        mSl0Tiles: mSl0.lastReinitTiles,
        mSl3Tiles: mSl3.lastReinitTiles,
      };
    });

    // 1. Local reinit fired on < 16 tiles, and sub-half-cell inflow bands passed cleanly through local-epoch tiles
    expect(res.firstLocalTiles).toBeGreaterThan(0);
    expect(res.firstLocalTiles).toBeLessThan(16);
    expect(res.mInflowNan).toBe(0);
    expect(res.col10CalmAmberR).toBeGreaterThan(0.8);
    expect(res.col10LocalAmberR).toBeGreaterThan(0.8);
    expect(res.col10LocalBlueR).toBeLessThan(0.25);

    // 2. channel-obstacle avoids step-2 solid-border spike and remains strictly local through step 25
    expect(res.mChan2.nanCount).toBe(0);
    expect(res.mChan2.maxMapDistortion).toBeLessThan(0.45);
    expect(res.mChan2.inkReinitCount).toBe(0);
    expect(res.mChan25.nanCount).toBe(0);
    expect(res.mChan25.inkReinitCount).toBeGreaterThan(0);
    expect(res.mChan25.lastReinitTiles).toBeGreaterThan(0);
    expect(res.mChan25.lastReinitTiles).toBeLessThan(256 * 0.35);

    // 3. Switching to Semi-Lagrangian clears lastReinitTiles
    expect(res.mSl0Tiles).toBe(0);
    expect(res.mSl3Tiles).toBe(0);

    expect(await page.evaluate(() => window.__marbling!.getErrors())).toEqual([]);
    expect(consoleErrors).toEqual([]);
    expect(pageErrors).toEqual([]);
  });
});
