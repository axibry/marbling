import path from 'node:path';
import { fileURLToPath } from 'node:url';
import type { Page } from 'playwright-core';
import { afterAll, beforeAll, beforeEach, describe, expect, it } from 'vitest';
import { launchHeadlessWebGpu, type HeadlessWebGpuHarness } from '../../../scripts/webgpuBrowser';
import {
  VALID_WORKFLOWS,
  defaultMaxDivergenceLimit,
  type WorkflowName,
} from '../../sim/types';

const ROOT_DIR = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../../..');

describe('WebGPU Milestone 5: Turbulent & Jovian workflows, rheology, diffusion, and draggable obstacles', () => {
  let harness: HeadlessWebGpuHarness;
  let page: Page;
  let consoleErrors: string[];
  let pageErrors: string[];

  beforeAll(async () => {
    harness = await launchHeadlessWebGpu(ROOT_DIR);
    const opened = await harness.openPage('preset=swirl&simRes=64&inkRes=128&paused=1', {
      viewport: { width: 1280, height: 800 },
    });
    page = opened.page;
    consoleErrors = opened.consoleErrors;
    pageErrors = opened.pageErrors;
  });

  beforeEach(async () => {
    consoleErrors.length = 0;
    pageErrors.length = 0;
    await page.setViewportSize({ width: 1280, height: 800 });
    await page.evaluate(async () => {
      const m = window.__marbling!;
      m.pause();
      m.clearErrors();
      await m.runRecipe([
        {
          type: 'config',
          patch: {
            simRes: 64,
            inkRes: 128,
            advectionMode: 'lfm',
            lfmWindow: 8,
            bcX: 'periodic',
            bcY: 'periodic',
            wallSlip: 'free-slip',
            buoyancy: 0,
            shearJetStrength: 0,
            shearJetBands: 2,
            damping: 0.05,
            viscosity: 0,
            thicknessViscosity: 0,
            inkDiffusion: 0,
            tiledPreview: false,
            mgpcgIters: 10,
          },
        },
        { type: 'preset', name: 'swirl' },
      ]);
    });
  });

  afterAll(async () => {
    await harness?.close();
  });

  it('sustains sinusoidal zonal shear-jet bands without blowup, triggers Kelvin-Helmholtz eddies, and handles obstacles/SL', async () => {
    const res = await page.evaluate(async () => {
      const m = window.__marbling!;

      // 1. Sustained sinusoidal forcing under LFM on periodic-X / walled-Y
      await m.loadPreset('shear-jet');
      await m.setConfig({
        bcX: 'periodic',
        bcY: 'walled',
        wallSlip: 'free-slip',
        advectionMode: 'lfm',
        shearJetStrength: 0.9,
        shearJetBands: 2,
        damping: 0.05,
        viscosity: 0.0001,
        buoyancy: 0,
      });
      const computeEddyEnergy = (uArr: number[], vArr: number[], gridN: number) => {
        let acc = 0;
        for (let j = 0; j < gridN; j++) {
          let sum = 0;
          for (let i = 0; i < gridN; i++) sum += uArr[j * (gridN + 1) + i];
          const meanU = sum / gridN;
          for (let i = 0; i < gridN; i++) {
            const du = uArr[j * (gridN + 1) + i] - meanU;
            const vc = 0.5 * (vArr[j * gridN + i] + vArr[(j + 1) * gridN + i]);
            acc += 0.5 * (du * du + vc * vc);
          }
        }
        return acc / (gridN * gridN);
      };

      const mJet = await m.step(36);
      const uField = await m.readField('u');
      const vField = await m.readField('v');
      const n = mJet.simRes;
      const rowMeans: number[] = [];
      const targets: number[] = [];
      for (let j = 0; j < n; j++) {
        let sum = 0;
        for (let i = 0; i < n; i++) {
          sum += uField[j * (n + 1) + i];
        }
        rowMeans.push(sum / n);
        targets.push(Math.sin(2 * Math.PI * 2 * ((j + 0.5) / n)));
      }
      const eddyEnergy = computeEddyEnergy(uField, vField, n);
      let dot = 0;
      let normA = 0;
      let normB = 0;
      for (let j = 0; j < n; j++) {
        dot += rowMeans[j] * targets[j];
        normA += rowMeans[j] * rowMeans[j];
        normB += targets[j] * targets[j];
      }
      const corr = dot / Math.max(1e-9, Math.sqrt(normA * normB));

      // 2. Compare sustained energy vs decaying unforced control under strong damping (1.6/s)
      await m.loadPreset('shear-jet');
      await m.setConfig({ shearJetStrength: 1.2, shearJetBands: 2, damping: 1.6, viscosity: 0 });
      const mSustained = await m.step(30);

      await m.loadPreset('shear-jet');
      await m.setConfig({ shearJetStrength: 0.0, shearJetBands: 2, damping: 1.6, viscosity: 0 });
      const mDecayed = await m.step(30);

      // 3. Semi-Lagrangian + interior cylinder obstacle stays divergence-free with zero solid leakage
      await m.loadPreset('shear-jet');
      await m.setConfig({
        advectionMode: 'semi-lagrangian',
        shearJetStrength: 0.8,
        shearJetBands: 2,
        damping: 0.05,
        viscosity: 0.0001,
      });
      await m.applyOp({
        type: 'add-obstacle',
        obstacle: { shape: 'circle', x: 0.5, y: 0.5, radius: 0.09 },
      });
      const mSlObs = await m.step(15);
      const uObs = await m.readField('u');
      const vObs = await m.readField('v');
      const solidObs = await m.readField('solid');
      let maxSolidFaceSpeed = 0;
      for (let j = 0; j < n; j++) {
        for (let i = 0; i < n; i++) {
          if (solidObs[j * n + i] > 0.5) {
            maxSolidFaceSpeed = Math.max(
              maxSolidFaceSpeed,
              Math.abs(uObs[j * (n + 1) + i]),
              Math.abs(uObs[j * (n + 1) + i + 1]),
              Math.abs(vObs[j * n + i]),
              Math.abs(vObs[(j + 1) * n + i]),
            );
          }
        }
      }

      return {
        mJet,
        corr,
        eddyEnergy,
        mSustained,
        mDecayed,
        mSlObs,
        maxSolidFaceSpeed,
        errors: m.getErrors(),
      };
    });

    expect(res.errors).toEqual([]);
    expect(consoleErrors).toEqual([]);
    expect(pageErrors).toEqual([]);

    expect(res.mJet.nanCount).toBe(0);
    expect(res.mJet.maxDivergence).toBeLessThanOrEqual(
      defaultMaxDivergenceLimit(res.mJet.simRes, res.mJet.maxSpeed),
    );
    expect(res.mJet.maxSpeed).toBeGreaterThan(0.35);
    expect(res.mJet.maxSpeed).toBeLessThan(3.0);
    expect(res.mJet.enstrophy).toBeGreaterThan(5);
    expect(res.eddyEnergy).toBeGreaterThan(3e-5);
    expect(res.corr).toBeGreaterThan(0.85);

    expect(res.mSustained.nanCount).toBe(0);
    expect(res.mDecayed.nanCount).toBe(0);
    expect(res.mSustained.kineticEnergy).toBeGreaterThan(res.mDecayed.kineticEnergy * 3.0);

    expect(res.mSlObs.nanCount).toBe(0);
    expect(res.mSlObs.maxDivergence).toBeLessThanOrEqual(
      defaultMaxDivergenceLimit(res.mSlObs.simRes, res.mSlObs.maxSpeed),
    );
    expect(res.maxSolidFaceSpeed).toBeLessThan(1e-6);
  });

  it('selectively damps thick high-viscosity pigment regions via thickness-coupled variable viscosity nu(H)', async () => {
    const res = await page.evaluate(async () => {
      const m = window.__marbling!;

      const runHalfSplit = async (thicknessViscosity: number) => {
        const pigments = m.getConfig().pigments.map((p, idx) => ({
          ...p,
          density: 0,
          viscosity: idx === 0 ? 2.0 : 0.0,
        }));
        await m.runRecipe([
          {
            type: 'config',
            patch: {
              simRes: 64,
              inkRes: 128,
              bcX: 'periodic',
              bcY: 'periodic',
              advectionMode: 'lfm',
              viscosity: 0,
              damping: 0,
              buoyancy: 0,
              shearJetStrength: 0,
              thicknessViscosity,
              inkDiffusion: 0,
              pigments,
            },
          },
          { type: 'preset', name: 'stone', keepBoundaries: true, keepBuoyancy: true, keepPalette: true },
          { type: 'clear-ink' },
          // Thick high-viscosity paint patch in left half only (x = 0.25); right half (x = 0.75) stays bare bath
          { type: 'splat-dye', x: 0.25, y: 0.5, radius: 0.22, pigment: 0, thickness: 2.0 },
          // Identical symmetric stirs in left and right halves
          { type: 'stir', x0: 0.25, y0: 0.36, x1: 0.25, y1: 0.64, radius: 0.065, strength: 1.8, project: false },
          { type: 'stir', x0: 0.75, y0: 0.36, x1: 0.75, y1: 0.64, radius: 0.065, strength: 1.8 },
          { type: 'step', count: 25 },
        ]);

        const metrics = await m.getMetrics();
        const u = await m.readField('u');
        const v = await m.readField('v');
        const n = metrics.simRes;
        let keLeft = 0;
        let keRight = 0;
        for (let j = 0; j < n; j++) {
          for (let i = 0; i < n; i++) {
            const uc = 0.5 * (u[j * (n + 1) + i] + u[j * (n + 1) + i + 1]);
            const vc = 0.5 * (v[j * n + i] + v[(j + 1) * n + i]);
            const e = 0.5 * (uc * uc + vc * vc);
            if (i < n / 2) keLeft += e;
            else keRight += e;
          }
        }
        return { metrics, keLeft, keRight };
      };

      const coupled = await runHalfSplit(0.006);
      const control = await runHalfSplit(0.0);
      return { coupled, control, errors: m.getErrors() };
    });

    expect(res.errors).toEqual([]);
    expect(consoleErrors).toEqual([]);
    expect(pageErrors).toEqual([]);

    expect(res.coupled.metrics.nanCount).toBe(0);
    expect(res.coupled.metrics.maxDivergence).toBeLessThanOrEqual(
      defaultMaxDivergenceLimit(res.coupled.metrics.simRes, res.coupled.metrics.maxSpeed),
    );
    expect(res.control.metrics.nanCount).toBe(0);

    // Control (thicknessViscosity = 0) stays mirror-symmetric between left & right halves
    const ctrlAsym =
      Math.abs(res.control.keLeft - res.control.keRight) /
      Math.max(1e-9, res.control.keLeft, res.control.keRight);
    expect(ctrlAsym).toBeLessThan(0.06);

    // Thickness-coupled run selectively damps the thick paint half well below the bare bath half
    expect(res.coupled.keLeft).toBeLessThan(res.coupled.keRight * 0.65);
    expect(res.coupled.keRight).toBeGreaterThan(res.control.keRight * 0.6);
  });

  it('softens sharp interfaces and conserves pigment mass < 1% in both explicit and implicit ink diffusion regimes, and rebases LFM cleanly', async () => {
    const res = await page.evaluate(async () => {
      const m = window.__marbling!;

      const measureInkStats = async () => {
        const thick = await m.readField('thickness');
        let minVal = Infinity;
        let sum0 = 0;
        let sum0Sq = 0;
        const cells = thick.length / 8;
        for (let c = 0; c < cells; c++) {
          const base = c * 8;
          for (let ch = 0; ch < 8; ch++) {
            const v = thick[base + ch];
            if (v < minVal) minVal = v;
          }
          const h0 = thick[base];
          sum0 += h0;
          sum0Sq += h0 * h0;
        }
        const mean = sum0 / cells;
        const variance = Math.max(0, sum0Sq / cells - mean * mean);
        return { minVal, totalH0: sum0 / cells, variance };
      };

      const setupSharpBlob = async (inkRes: 128 | 256, inkDiffusion: number) => {
        await m.runRecipe([
          {
            type: 'config',
            patch: {
              simRes: 64,
              inkRes,
              bcX: 'walled',
              bcY: 'walled',
              advectionMode: 'lfm',
              buoyancy: 0,
              damping: 0.5,
              viscosity: 0,
              thicknessViscosity: 0,
              shearJetStrength: 0,
              inkDiffusion,
            },
          },
          { type: 'preset', name: 'stone', keepBoundaries: true, keepBuoyancy: true, keepPalette: true },
          { type: 'clear-ink' },
          { type: 'add-obstacle', obstacle: { shape: 'circle', x: 0.5, y: 0.5, radius: 0.09 } },
          { type: 'splat-dye', x: 0.34, y: 0.5, radius: 0.14, pigment: 0, thickness: 1.4 },
        ]);
      };

      // 1. Explicit regime (inkRes = 128, inkDiffusion = 0.0002 -> alpha ~ 0.055 <= 1.6)
      await setupSharpBlob(128, 0.0002);
      const expInit = await measureInkStats();
      const expMetrics = await m.step(20);
      const expAfter = await measureInkStats();

      // 2. Implicit Red-Black SOR regime (inkRes = 256, inkDiffusion = 0.004 -> alpha ~ 4.37 > 1.6)
      await setupSharpBlob(256, 0.004);
      const impInit = await measureInkStats();
      const impMetrics = await m.step(12);
      const impAfter = await measureInkStats();

      // 3. Toggle inkDiffusion 0 -> 0.0002 -> 0 mid-run in LFM swirl: psi/phi reset & rebase cleanly
      await m.setConfig({
        simRes: 64,
        inkRes: 128,
        bcX: 'periodic',
        bcY: 'periodic',
        advectionMode: 'lfm',
        inkDiffusion: 0,
        damping: 0.05,
        viscosity: 0,
      });
      const maxAbs = (arr: number[]) => {
        let best = 0;
        for (let i = 0; i < arr.length; i++) {
          const a = Math.abs(arr[i]);
          if (a > best) best = a;
        }
        return best;
      };
      await m.loadPreset('swirl');
      await m.step(8);
      const maxPsiBeforeEnable = maxAbs(await m.readField('psi'));
      await m.setConfig({ inkDiffusion: 0.0002 });
      const maxPsiAfterEnable = maxAbs(await m.readField('psi'));
      const maxPhiAfterEnable = maxAbs(await m.readField('phi'));
      const midDiffMetrics = await m.step(8);
      await m.setConfig({ inkDiffusion: 0 });
      const afterDisableMetrics = await m.step(8);
      const maxPsiAfterDisable = maxAbs(await m.readField('psi'));

      return {
        expInit,
        expMetrics,
        expAfter,
        impInit,
        impMetrics,
        impAfter,
        maxPsiBeforeEnable,
        maxPsiAfterEnable,
        maxPhiAfterEnable,
        midDiffMetrics,
        afterDisableMetrics,
        maxPsiAfterDisable,
        errors: m.getErrors(),
      };
    });

    expect(res.errors).toEqual([]);
    expect(consoleErrors).toEqual([]);
    expect(pageErrors).toEqual([]);

    // Explicit diffusion assertions
    expect(res.expMetrics.nanCount).toBe(0);
    expect(res.expAfter.minVal).toBeGreaterThanOrEqual(0);
    expect(Math.abs(res.expAfter.totalH0 - res.expInit.totalH0) / res.expInit.totalH0).toBeLessThan(0.01);
    expect(res.expAfter.variance).toBeLessThan(res.expInit.variance * 0.97);

    // Implicit Red-Black SOR diffusion assertions
    expect(res.impMetrics.nanCount).toBe(0);
    expect(res.impAfter.minVal).toBeGreaterThanOrEqual(0);
    expect(Math.abs(res.impAfter.totalH0 - res.impInit.totalH0) / res.impInit.totalH0).toBeLessThan(0.01);
    expect(res.impAfter.variance).toBeLessThan(res.impInit.variance * 0.88);

    // Toggle 0 -> >0 -> 0 clears stale psi/phi and resumes LFM flow maps cleanly
    expect(res.maxPsiBeforeEnable).toBeGreaterThan(0.01);
    expect(res.maxPsiAfterEnable).toBe(0);
    expect(res.maxPhiAfterEnable).toBe(0);
    expect(res.midDiffMetrics.nanCount).toBe(0);
    expect(res.afterDisableMetrics.nanCount).toBe(0);
    expect(res.maxPsiAfterDisable).toBeGreaterThan(0.01);
    expect(res.afterDisableMetrics.maxMapDistortion).toBeLessThan(0.5);
    expect(res.afterDisableMetrics.maxDivergence).toBeLessThanOrEqual(
      defaultMaxDivergenceLimit(
        res.afterDisableMetrics.simRes,
        res.afterDisableMetrics.maxSpeed,
      ),
    );
  });

  it('runs all 5 one-click workflows with physics acceptance checks, atomic validation, single-step undo, recipe replay, and URL deep-linking', async () => {
    const res = await page.evaluate(async (workflows: WorkflowName[]) => {
      const m = window.__marbling!;

      // 1. Validation & atomic non-mutation on bad workflow/seed
      await m.setConfig({ damping: 0.22, bcX: 'periodic', bcY: 'periodic' });
      const undoBeforeBad = m.getUndoDepth();
      let bogusErr = '';
      try {
        await m.applyWorkflow('not-a-workflow' as WorkflowName);
      } catch (err) {
        bogusErr = err instanceof Error ? err.message : String(err);
      }
      let nanSeedErr = '';
      try {
        await m.applyWorkflow('jovian-bands', { seed: Number.NaN });
      } catch (err) {
        nanSeedErr = err instanceof Error ? err.message : String(err);
      }
      const undoAfterBad = m.getUndoDepth();
      const cfgAfterBad = m.getConfig();

      // 2. Run all 5 workflows once (single pass, preserving simRes=64, inkRes=128)
      const summary: Record<
        string,
        {
          simRes: number;
          inkRes: number;
          nanCount: number;
          maxDivergence: number;
          maxSpeed: number;
          kineticEnergy: number;
          enstrophy: number;
          totalInkVolume: number;
          volDrift: number;
          obstacles: number;
        }
      > = {};

      let wakeMinVort = 0;
      let wakeMaxVort = 0;
      let maxSolidSpeed = 0;
      let jovianOrig: Awaited<ReturnType<typeof m.getMetrics>> | null = null;
      let replayedMetrics: Awaited<ReturnType<typeof m.getMetrics>> | null = null;
      let lumStd = 0;
      let meanChroma = 0;

      const stepPlan: Record<WorkflowName, number> = {
        'traditional-marbling': 12,
        'suminagashi-pond': 15,
        'blank-bath': 4,
        'rayleigh-taylor-plumes': 28,
        'jovian-bands': 24,
        'von-karman-vortex-street': 40,
      };

      for (const wf of workflows) {
        await m.applyWorkflow(wf, { seed: 42 });
        const m0 = await m.getMetrics();
        const m1 = await m.step(stepPlan[wf]);
        const cfg = m.getConfig();
        summary[wf] = {
          simRes: cfg.simRes,
          inkRes: cfg.inkRes,
          nanCount: m1.nanCount,
          maxDivergence: m1.maxDivergence,
          maxSpeed: m1.maxSpeed,
          kineticEnergy: m1.kineticEnergy,
          enstrophy: m1.enstrophy,
          totalInkVolume: m1.totalInkVolume,
          volDrift:
            m0.totalInkVolume > 1e-6
              ? Math.abs(m1.totalInkVolume - m0.totalInkVolume) / m0.totalInkVolume
              : 0,
          obstacles: m.getObstacles().length,
        };

        if (wf === 'von-karman-vortex-street') {
          const vort = await m.readField('vort');
          const uK = await m.readField('u');
          const vK = await m.readField('v');
          const solidK = await m.readField('solid');
          const n = m1.simRes;
          for (let j = 0; j < n; j++) {
            for (let i = 0; i < n; i++) {
              if (solidK[j * n + i] > 0.5) {
                maxSolidSpeed = Math.max(
                  maxSolidSpeed,
                  Math.abs(uK[j * (n + 1) + i]),
                  Math.abs(uK[j * (n + 1) + i + 1]),
                  Math.abs(vK[j * n + i]),
                  Math.abs(vK[(j + 1) * n + i]),
                );
              } else if (i > Math.floor(n * 0.36) && i < Math.floor(n * 0.85)) {
                const w = vort[j * n + i];
                if (w < wakeMinVort) wakeMinVort = w;
                if (w > wakeMaxVort) wakeMaxVort = w;
              }
            }
          }
        } else if (wf === 'jovian-bands') {
          jovianOrig = m1;
          const jovianDye = await m.readField('dye');
          let sumLum = 0;
          let sumLumSq = 0;
          let sumChroma = 0;
          const pix = jovianDye.length / 4;
          for (let p = 0; p < pix; p++) {
            const r = jovianDye[p * 4];
            const g = jovianDye[p * 4 + 1];
            const b = jovianDye[p * 4 + 2];
            const lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
            sumLum += lum;
            sumLumSq += lum * lum;
            sumChroma += Math.max(r, g, b) - Math.min(r, g, b);
          }
          const meanLum = sumLum / pix;
          lumStd = Math.sqrt(Math.max(0, sumLumSq / pix - meanLum * meanLum));
          meanChroma = sumChroma / pix;

          const exportedRecipe = m.exportRecipe();
          replayedMetrics = await m.importRecipeJson(JSON.stringify(exportedRecipe));
        }
      }

      // 3. Single-step 'workflow' undo restores prior preset, BCs, physics, and obstacles atomically
      await m.setConfig({
        bcX: 'periodic',
        bcY: 'periodic',
        damping: 0.22,
        shearJetStrength: 0,
        inkDiffusion: 0,
      });
      await m.loadPreset('swirl');
      await m.setConfig({ damping: 0.22 });
      await m.applyWorkflow('von-karman-vortex-street', { seed: 42 });
      const cfgInWf = m.getConfig();
      const obsInWf = m.getObstacles().length;
      const undone = await m.undo();
      const cfgAfterUndo = m.getConfig();
      const obsAfterUndo = m.getObstacles().length;
      const metricsAfterUndo = await m.getMetrics();

      // 4. PR #6 #2: Switching from jovian-bands to stone via loadPreset or setConfig resets turbulence
      await m.applyWorkflow('jovian-bands', { seed: 42 });
      await m.loadPreset('stone');
      const stoneCfgAfterLoad = m.getConfig();
      const stoneThickBefore = await m.readField('thickness');
      const stoneAfter10 = await m.step(10);
      const stoneThickAfter = await m.readField('thickness');
      let maxStoneThickDrift = 0;
      for (let i = 0; i < stoneThickBefore.length; i++) {
        const d = Math.abs(stoneThickAfter[i] - stoneThickBefore[i]);
        if (d > maxStoneThickDrift) maxStoneThickDrift = d;
      }
      const presetUndoOk = await m.undo();
      const cfgAfterPresetUndo = m.getConfig();
      await m.setConfig({ preset: 'stone' });
      const stoneCfgAfterSet = m.getConfig();

      return {
        bogusErr,
        nanSeedErr,
        undoBeforeBad,
        undoAfterBad,
        dampingAfterBad: cfgAfterBad.damping,
        summary,
        wakeMinVort,
        wakeMaxVort,
        maxSolidSpeed,
        jovianOrig: jovianOrig!,
        lumStd,
        meanChroma,
        replayedMetrics: replayedMetrics!,
        cfgInWf,
        obsInWf,
        undone,
        cfgAfterUndo,
        obsAfterUndo,
        metricsAfterUndo,
        stoneCfgAfterLoad,
        stoneAfter10,
        maxStoneThickDrift,
        presetUndoOk,
        cfgAfterPresetUndo,
        stoneCfgAfterSet,
        errors: m.getErrors(),
      };
    }, [...VALID_WORKFLOWS]);

    expect(res.errors).toEqual([]);
    expect(consoleErrors).toEqual([]);
    expect(pageErrors).toEqual([]);

    expect(res.bogusErr).toMatch(/Invalid workflow/);
    expect(res.nanSeedErr).toMatch(/finite number/);
    expect(res.undoAfterBad).toBe(res.undoBeforeBad);
    expect(res.dampingAfterBad).toBeCloseTo(0.22, 6);

    for (const wf of VALID_WORKFLOWS) {
      const s = res.summary[wf];
      expect(s.simRes).toBe(64);
      expect(s.inkRes).toBe(128);
      expect(s.nanCount).toBe(0);
      expect(s.maxDivergence).toBeLessThanOrEqual(defaultMaxDivergenceLimit(s.simRes, s.maxSpeed));
      if (wf === 'blank-bath') {
        expect(s.totalInkVolume).toBeLessThan(1e-5);
      } else {
        expect(s.totalInkVolume).toBeGreaterThan(0.02);
      }
    }

    // Marbling & Suminagashi conserve ink volume tightly
    expect(res.summary['traditional-marbling'].volDrift).toBeLessThan(0.015);
    expect(res.summary['suminagashi-pond'].volDrift).toBeLessThan(0.015);
    // Rayleigh-Taylor plumes accelerate from rest (KE=0) under gravity-driven buoyancy
    expect(res.summary['rayleigh-taylor-plumes'].kineticEnergy).toBeGreaterThan(0.0008);
    expect(res.summary['rayleigh-taylor-plumes'].enstrophy).toBeGreaterThan(0.2);

    // von Karman vortex shedding: both signed wake vortices & zero solid leakage
    expect(res.summary['von-karman-vortex-street'].obstacles).toBe(1);
    expect(res.maxSolidSpeed).toBeLessThan(1e-6);
    expect(res.wakeMaxVort).toBeGreaterThan(3.0);
    expect(res.wakeMinVort).toBeLessThan(-3.0);

    // Jovian Bands: sustained zonal eddies, vibrant non-muddy K-M colors, exact recipe replay
    expect(res.jovianOrig.nanCount).toBe(0);
    expect(res.jovianOrig.kineticEnergy).toBeGreaterThan(0.05);
    expect(res.jovianOrig.enstrophy).toBeGreaterThan(8.0);
    expect(res.lumStd).toBeGreaterThan(0.08);
    expect(res.meanChroma).toBeGreaterThan(0.12);
    expect(res.replayedMetrics.nanCount).toBe(0);
    expect(res.replayedMetrics.kineticEnergy).toBeCloseTo(res.jovianOrig.kineticEnergy, 4);
    expect(res.replayedMetrics.enstrophy).toBeCloseTo(res.jovianOrig.enstrophy, 3);
    expect(res.replayedMetrics.totalInkVolume).toBeCloseTo(res.jovianOrig.totalInkVolume, 4);

    // Single-step workflow undo restores prior preset, BCs, physics & obstacles
    expect(res.cfgInWf.bcX).toBe('inflow');
    expect(res.cfgInWf.wallSlip).toBe('no-slip');
    expect(res.obsInWf).toBe(1);
    expect(res.undone).toBe(true);
    expect(res.cfgAfterUndo.preset).toBe('swirl');
    expect(res.cfgAfterUndo.bcX).toBe('periodic');
    expect(res.cfgAfterUndo.damping).toBeCloseTo(0.22, 6);
    expect(res.obsAfterUndo).toBe(0);
    expect(res.metricsAfterUndo.nanCount).toBe(0);

    // PR #6 #2: Switching from jovian-bands to stone resets turbulence cleanly and stays quiescent
    expect(res.stoneCfgAfterLoad.shearJetStrength).toBe(0);
    expect(res.stoneCfgAfterLoad.thicknessViscosity).toBe(0);
    expect(res.stoneCfgAfterLoad.inkDiffusion).toBe(0);
    expect(res.stoneAfter10.maxSpeed).toBeLessThan(1e-6);
    expect(res.maxStoneThickDrift).toBeLessThan(1e-6);
    expect(res.presetUndoOk).toBe(true);
    expect(res.cfgAfterPresetUndo.shearJetStrength).toBeCloseTo(0.75, 5);
    expect(res.cfgAfterPresetUndo.thicknessViscosity).toBeCloseTo(0.00012, 7);
    expect(res.cfgAfterPresetUndo.inkDiffusion).toBeCloseTo(0.00003, 7);
    expect(res.stoneCfgAfterSet.shearJetStrength).toBe(0);
    expect(res.stoneCfgAfterSet.thicknessViscosity).toBe(0);
    expect(res.stoneCfgAfterSet.inkDiffusion).toBe(0);

    // URL deep-link ?workflow=jovian-bands with pre-workflow dt override
    const wfPage = await harness.openPage(
      'workflow=jovian-bands&simRes=64&inkRes=128&dt=0.01&steps=8&paused=1',
      { viewport: { width: 1280, height: 800 } },
    );
    try {
      const urlCheck = await wfPage.page.evaluate(async () => {
        const m = window.__marbling!;
        return {
          cfg: m.getConfig(),
          metrics: await m.getMetrics(),
          errors: m.getErrors(),
        };
      });
      expect(wfPage.consoleErrors).toEqual([]);
      expect(wfPage.pageErrors).toEqual([]);
      expect(urlCheck.errors).toEqual([]);
      expect(urlCheck.cfg.dt).toBeCloseTo(0.01, 6);
      expect(urlCheck.cfg.shearJetStrength).toBeCloseTo(0.75, 5);
      expect(urlCheck.cfg.bcX).toBe('periodic');
      expect(urlCheck.cfg.bcY).toBe('walled');
      expect(urlCheck.metrics.step).toBe(8);
      expect(urlCheck.metrics.nanCount).toBe(0);
      expect(urlCheck.metrics.maxDivergence).toBeLessThanOrEqual(
        defaultMaxDivergenceLimit(urlCheck.metrics.simRes, urlCheck.metrics.maxSpeed),
      );
    } finally {
      await wfPage.page.close();
    }

    // PR #6 #4: URL setup overrides (?workflow=traditional-marbling&numDrops=5&dropRadius=0.04&view=thickness&obstacleAspect=0.3)
    // must take effect BEFORE the workflow generates its drops, exclude UI-only keys, and undo cleanly
    const tradOverridePage = await harness.openPage(
      'workflow=traditional-marbling&simRes=64&inkRes=128&numDrops=5&dropRadius=0.04&view=thickness&obstacleAspect=0.3&paused=1',
      { viewport: { width: 1280, height: 800 } },
    );
    try {
      const ovCheck = await tradOverridePage.page.evaluate(async () => {
        const m = window.__marbling!;
        const cfg = m.getConfig();
        const metrics = await m.getMetrics();
        const thickOrig = await m.readField('thickness');
        const recipe = m.exportRecipe();
        const wfOp = recipe.find((op) => op.type === 'workflow');
        const replayedMetrics = await m.importRecipeJson(JSON.stringify(recipe));
        const thickReplay = await m.readField('thickness');
        let maxReplayDiff = 0;
        for (let i = 0; i < thickOrig.length; i++) {
          const d = Math.abs(thickReplay[i] - thickOrig[i]);
          if (d > maxReplayDiff) maxReplayDiff = d;
        }

        // Verify undo() after applyWorkflow(..., { overrides }) restores overridden keys outside WORKFLOW_UNDO_KEYS
        const preCurl = m.getConfig().curlNoiseStrength;
        const preDt = m.getConfig().dt;
        const preRecipeLen = m.exportRecipe().length;
        await m.applyWorkflow('suminagashi-pond', {
          seed: 42,
          overrides: { curlNoiseStrength: 0, curlNoiseScale: 8, dt: 0.008 },
        });
        const inSumiCfg = m.getConfig();
        const undoOvOk = await m.undo();
        const afterUndoOvCfg = m.getConfig();
        const afterUndoRecipeLen = m.exportRecipe().length;

        await m.applyWorkflow('traditional-marbling', { seed: 42 });
        const defaultMetrics = await m.getMetrics();
        return {
          cfg,
          metrics,
          wfOp,
          replayedMetrics,
          maxReplayDiff,
          preCurl,
          preDt,
          preRecipeLen,
          inSumiCfg,
          undoOvOk,
          afterUndoOvCfg,
          afterUndoRecipeLen,
          defaultVol: defaultMetrics.totalInkVolume,
          errors: m.getErrors(),
        };
      });
      expect(tradOverridePage.consoleErrors).toEqual([]);
      expect(tradOverridePage.pageErrors).toEqual([]);
      expect(ovCheck.errors).toEqual([]);
      expect(ovCheck.cfg.numDrops).toBe(5);
      expect(ovCheck.cfg.dropRadius).toBeCloseTo(0.04, 6);
      expect(ovCheck.cfg.viewMode).toBe('thickness');
      expect(ovCheck.cfg.obstacleAspect).toBeCloseTo(0.3, 6);
      expect(ovCheck.metrics.nanCount).toBe(0);
      expect(ovCheck.metrics.totalInkVolume).toBeGreaterThan(0.005);
      // 5 small drops (r=0.04) must deposit far less ink than default 48 drops (r=0.065)
      expect(ovCheck.metrics.totalInkVolume).toBeLessThan(ovCheck.defaultVol * 0.25);
      expect(ovCheck.maxReplayDiff).toBeLessThan(1e-6);
      expect(ovCheck.replayedMetrics.totalInkVolume).toBeCloseTo(ovCheck.metrics.totalInkVolume, 5);
      // UI/display-only keys are excluded from recorded workflow.overrides
      const wfOverrides = (ovCheck.wfOp as { overrides?: Record<string, unknown> } | undefined)
        ?.overrides;
      expect(wfOverrides?.numDrops).toBe(5);
      expect(wfOverrides?.viewMode).toBeUndefined();
      expect(wfOverrides?.obstacleAspect).toBeUndefined();
      // Workflow override undo restores curlNoiseStrength & dt without appending spurious recipe ops
      expect(ovCheck.inSumiCfg.curlNoiseStrength).toBe(0);
      expect(ovCheck.inSumiCfg.dt).toBeCloseTo(0.008, 6);
      expect(ovCheck.undoOvOk).toBe(true);
      expect(ovCheck.afterUndoOvCfg.curlNoiseStrength).toBeCloseTo(ovCheck.preCurl, 6);
      expect(ovCheck.afterUndoOvCfg.dt).toBeCloseTo(ovCheck.preDt, 6);
      expect(ovCheck.afterUndoRecipeLen).toBe(ovCheck.preRecipeLen);
    } finally {
      await tradOverridePage.page.close();
    }
  });

  it('supports interactive obstacle dragging, topology-blocked drag notices, one-click Workflow buttons, and live Reynolds diagnostics', async () => {
    await page.evaluate(async () => {
      await window.__marbling!.applyWorkflow('von-karman-vortex-street', { seed: 42 });
      await window.__marbling!.step(10);
    });

    const rect = await page.evaluate(() => {
      const r = document.getElementById('marbling-canvas')!.getBoundingClientRect();
      return { left: r.left, top: r.top, width: r.width, height: r.height };
    });
    const pt = (tx: number, ty: number): [number, number] => [
      rect.left + tx * rect.width,
      rect.top + (1 - ty) * rect.height,
    ];

    // 1. Grab existing cylinder at (0.28, 0.5) and drag across 3 flushed waypoints while paused
    //    (PR #6 #3: multiple GPU drag-projections must replay bit-for-bit from single coalesced set-obstacles op)
    await page.click('[data-tool-id="obstacle"]');
    await page.mouse.move(...pt(0.28, 0.5));
    await page.mouse.down();
    await page.mouse.move(...pt(0.38, 0.54), { steps: 2 });
    await page.evaluate(() => window.__marbling!.getMetrics());
    await page.mouse.move(...pt(0.48, 0.58), { steps: 2 });
    await page.evaluate(() => window.__marbling!.getMetrics());
    await page.mouse.move(...pt(0.56, 0.62), { steps: 2 });
    await page.mouse.up();

    const dragCheck = await page.evaluate(async () => {
      const m = window.__marbling!;
      const metrics = await m.getMetrics();
      const obstacles = m.getObstacles();
      const recipe = m.exportRecipe();
      const setObsCount = recipe.filter((op) => op.type === 'set-obstacles').length;
      const uDrag = await m.readField('u');
      const vDrag = await m.readField('v');

      // Single undo restores the cylinder back to (0.28, 0.5)
      const undone = await m.undo();
      const obstaclesAfterUndo = m.getObstacles();
      const metricsAfterUndo = await m.getMetrics();

      // Replaying exported recipe reproduces (u, v) bit-for-bit (zero ghost wake from intermediate positions)
      await m.importRecipeJson(JSON.stringify(recipe));
      const uReplay = await m.readField('u');
      const vReplay = await m.readField('v');
      const relRms = (a: number[], b: number[]) => {
        let diffSq = 0;
        let refSq = 0;
        for (let i = 0; i < a.length; i++) {
          const d = a[i] - b[i];
          diffSq += d * d;
          refSq += a[i] * a[i];
        }
        return Math.sqrt(diffSq) / Math.max(Math.sqrt(refSq), 1e-9);
      };

      return {
        metrics,
        obstacles,
        setObsCount,
        undone,
        obstaclesAfterUndo,
        metricsAfterUndo,
        uRelRms: relRms(uDrag, uReplay),
        vRelRms: relRms(vDrag, vReplay),
        errors: m.getErrors(),
      };
    });

    expect(dragCheck.errors).toEqual([]);
    expect(dragCheck.obstacles).toHaveLength(1);
    expect(dragCheck.obstacles[0].x).toBeCloseTo(0.56, 2);
    expect(dragCheck.obstacles[0].y).toBeCloseTo(0.62, 2);
    expect(dragCheck.setObsCount).toBe(1);
    expect(dragCheck.metrics.nanCount).toBe(0);
    expect(dragCheck.metrics.maxDivergence).toBeLessThanOrEqual(
      defaultMaxDivergenceLimit(dragCheck.metrics.simRes, dragCheck.metrics.maxSpeed),
    );
    expect(dragCheck.uRelRms).toBeLessThan(1e-5);
    expect(dragCheck.vRelRms).toBeLessThan(1e-5);

    expect(dragCheck.undone).toBe(true);
    expect(dragCheck.obstaclesAfterUndo).toHaveLength(1);
    expect(dragCheck.obstaclesAfterUndo[0].x).toBeCloseTo(0.28, 2);
    expect(dragCheck.obstaclesAfterUndo[0].y).toBeCloseTo(0.5, 2);
    expect(dragCheck.metricsAfterUndo.nanCount).toBe(0);

    // 2. Dragging an obstacle into a channel-sealing position blocks cleanly with status toast
    await page.evaluate(async () => {
      const m = window.__marbling!;
      await m.applyOp({
        type: 'set-obstacles',
        obstacles: [
          { shape: 'circle', x: 0.5, y: 0.25, radius: 0.25 },
          { shape: 'circle', x: 0.74, y: 0.75, radius: 0.25 },
        ],
      });
    });
    await page.mouse.move(...pt(0.74, 0.75));
    await page.mouse.down();
    await page.mouse.move(...pt(0.5, 0.75), { steps: 3 });
    await page.mouse.up();
    const blockedCheck = await page.evaluate(async () => {
      const m = window.__marbling!;
      const metrics = await m.getMetrics();
      const obstacles = m.getObstacles();
      const toast = document.getElementById('status-toast')?.textContent ?? '';
      return { metrics, obstacles, toast, errors: m.getErrors() };
    });
    expect(blockedCheck.errors).toEqual([]);
    expect(blockedCheck.metrics.nanCount).toBe(0);
    expect(blockedCheck.toast).toContain('Obstacle blocked:');
    // Second obstacle was NOT allowed to settle on x=0.5 sealing the channel
    expect(Math.abs(blockedCheck.obstacles[1].x - 0.5)).toBeGreaterThan(0.05);

    // 3. Verify unified Scene dropdown lists all 8 scenes (Marbling + Fluid) and switch to Jovian Bands
    const sceneOptions = await page.evaluate(() => {
      const rows = Array.from(document.querySelectorAll('#pane-host .tp-lblv'));
      const sceneRow = rows.find((r) => r.querySelector('.tp-lblv_l')?.textContent?.trim() === 'Scene');
      const sel = sceneRow?.querySelector('select') as HTMLSelectElement | null;
      return sel ? Array.from(sel.options).map((o) => o.textContent?.trim() ?? '') : [];
    });
    expect(sceneOptions).toContain('Traditional Stone');
    expect(sceneOptions).toContain('Suminagashi Pond');
    expect(sceneOptions).toContain('Blank Bath');
    expect(sceneOptions).toContain('Swirl');
    expect(sceneOptions).toContain('Vortex Pair');
    expect(sceneOptions).toContain('Rayleigh–Taylor');
    expect(sceneOptions).toContain('Jovian Bands');
    expect(sceneOptions).toContain('von Kármán Street');

    // Switch first to Blank Bath (quiescent empty walled tray), then to Jovian Bands
    await page
      .locator('#pane-host .tp-lblv', { hasText: /^Scene/ })
      .locator('select')
      .selectOption({ label: 'Blank Bath' });
    await page.waitForFunction(
      async () => {
        const m = window.__marbling;
        if (!m) return false;
        const cfg = m.getConfig();
        return cfg.bcX === 'walled' && cfg.bcY === 'walled' && (await m.getMetrics()).totalInkVolume < 1e-5;
      },
      { timeout: 10000 },
    );

    await page
      .locator('#pane-host .tp-lblv', { hasText: /^Scene/ })
      .locator('select')
      .selectOption({ label: 'Jovian Bands' });
    await page.waitForFunction(
      () => Math.abs((window.__marbling?.getConfig().shearJetStrength ?? 0) - 0.75) < 1e-4,
      { timeout: 10000 },
    );

    await page.evaluate(async () => {
      await window.__marbling!.step(6);
    });
    await page.waitForFunction(() => {
      const rows = Array.from(document.querySelectorAll('#pane-host .tp-lblv'));
      let stepVal = '';
      let reVal = '';
      for (const row of rows) {
        const lbl = row.querySelector('.tp-lblv_l')?.textContent?.trim();
        const val = (row.querySelector('input') as HTMLInputElement | null)?.value.trim() ?? '';
        if (lbl === 'Step') stepVal = val;
        if (lbl === 'Reynolds') reVal = val;
      }
      return stepVal === '6' && reVal !== '' && reVal !== '0';
    }, { timeout: 10000 });

    const reFinite = await page.evaluate(() => {
      const rows = Array.from(document.querySelectorAll('#pane-host .tp-lblv'));
      for (const row of rows) {
        if (row.querySelector('.tp-lblv_l')?.textContent?.trim() !== 'Reynolds') continue;
        return (row.querySelector('input') as HTMLInputElement | null)?.value.trim() ?? '';
      }
      return '';
    });
    expect(reFinite).not.toBe('');
    expect(reFinite).not.toBe('0');
    expect(reFinite).not.toBe('∞');

    // Inviscid flow (viscosity = 0, thicknessViscosity = 0) formats Reynolds as '∞'
    await page.evaluate(async () => {
      await window.__marbling!.setConfig({ viscosity: 0, thicknessViscosity: 0 });
      await window.__marbling!.step(2);
    });
    await page.waitForFunction(() => {
      const rows = Array.from(document.querySelectorAll('#pane-host .tp-lblv'));
      for (const row of rows) {
        if (row.querySelector('.tp-lblv_l')?.textContent?.trim() !== 'Reynolds') continue;
        return (row.querySelector('input') as HTMLInputElement | null)?.value.trim() === '∞';
      }
      return false;
    }, { timeout: 10000 });

    // Switching Scene from Jovian Bands (turbulent, shearJet=0.75) to Swirl resets workflow physics & optics cleanly
    await page
      .locator('#pane-host .tp-lblv', { hasText: /^Scene/ })
      .locator('select')
      .selectOption({ label: 'Swirl' });
    await page.waitForFunction(
      () => {
        const cfg = window.__marbling?.getConfig();
        return Boolean(
          cfg &&
            cfg.preset === 'swirl' &&
            cfg.opticalMode === 'marbling' &&
            Math.abs(cfg.damping - 0.02) < 1e-6 &&
            cfg.viscosity === 0 &&
            cfg.shearJetStrength === 0,
        );
      },
      { timeout: 10000 },
    );
    const sceneUndoCheck = await page.evaluate(async () => {
      const undone = await window.__marbling!.undo();
      const cfg = window.__marbling!.getConfig();
      return { undone, opticalMode: cfg.opticalMode, shearJetStrength: cfg.shearJetStrength };
    });
    expect(sceneUndoCheck.undone).toBe(true);
    expect(sceneUndoCheck.opticalMode).toBe('turbulent');
    expect(sceneUndoCheck.shearJetStrength).toBeCloseTo(0.75, 4);

    expect(consoleErrors).toEqual([]);
    expect(pageErrors).toEqual([]);
  });

  it('holds divergence bounds with zero NaNs at 256x256 resolution on Jovian Bands and von Karman Vortex Street', async () => {
    const res = await page.evaluate(async () => {
      const m = window.__marbling!;
      await m.setConfig({ simRes: 256, inkRes: 256 });

      await m.applyWorkflow('jovian-bands', { seed: 42 });
      const jovian256 = await m.step(6);

      await m.applyWorkflow('von-karman-vortex-street', { seed: 42 });
      const karman256 = await m.step(6);

      return { jovian256, karman256, errors: m.getErrors() };
    });

    expect(res.errors).toEqual([]);
    expect(consoleErrors).toEqual([]);
    expect(pageErrors).toEqual([]);

    expect(res.jovian256.simRes).toBe(256);
    expect(res.jovian256.nanCount).toBe(0);
    expect(res.jovian256.maxDivergence).toBeLessThanOrEqual(
      defaultMaxDivergenceLimit(res.jovian256.simRes, res.jovian256.maxSpeed),
    );

    expect(res.karman256.simRes).toBe(256);
    expect(res.karman256.nanCount).toBe(0);
    expect(res.karman256.maxDivergence).toBeLessThanOrEqual(
      defaultMaxDivergenceLimit(res.karman256.simRes, res.karman256.maxSpeed),
    );
  });

  it('keeps von-karman-vortex-street bounded and unscrambled past vortex exits via Weber-gauge + Dong-Karniadakis outflow BC', async () => {
    const res = await page.evaluate(async () => {
      const m = window.__marbling!;
      // Exact 128^2 velocity/outflow solver with inkRes=64 for fast SwiftShader throughput;
      // dt = 1/30 -> 84 steps = T = 2.8s (equivalent to 168 steps at 60Hz, well past the T ~ 2.15s vortex exit).
      await m.setConfig({ simRes: 128, inkRes: 64 });
      await m.applyWorkflow('von-karman-vortex-street', { seed: 42, overrides: { dt: 1 / 30 } });

      // Check laminar no-slip exit profile before shedding arrives (t = 0.8s):
      // without exact Weber gauge, wall exit u[n, 0] jumps anomalously from ~0.3 to >0.8.
      await m.step(24);
      const uEarly = await m.readField('u');
      const wallExitU = uEarly[0 * 129 + 128];

      // Advance past vortex exits to T = 2.8s
      const mLate = await m.step(60);
      const thick = await m.readField('thickness');
      const vort = await m.readField('vort');
      const solid = await m.readField('solid');
      const n = mLate.simRes;
      const inkM = mLate.inkRes;

      let mixed = 0;
      const totalInk = inkM * inkM;
      for (let c = 0; c < totalInk; c++) {
        if (thick[c * 8] > 0.15 && thick[c * 8 + 1] > 0.15) mixed++;
      }

      let wakeMinVort = 0;
      let wakeMaxVort = 0;
      for (let j = 0; j < n; j++) {
        for (let i = Math.floor(n * 0.36); i < Math.floor(n * 0.9); i++) {
          if (solid[j * n + i] > 0.5) continue;
          const w = vort[j * n + i];
          if (w < wakeMinVort) wakeMinVort = w;
          if (w > wakeMaxVort) wakeMaxVort = w;
        }
      }

      return {
        wallExitU,
        mLate,
        mixedFraction: mixed / totalInk,
        wakeMinVort,
        wakeMaxVort,
        errors: m.getErrors(),
      };
    });

    expect(res.errors).toEqual([]);
    expect(consoleErrors).toEqual([]);
    expect(pageErrors).toEqual([]);

    // No spurious Weber-gauge wall acceleration at the laminar exit
    expect(res.wallExitU).toBeLessThan(0.55);

    // Bounded, divergence-free, unscrambled vortex street at T = 2.8s
    expect(res.mLate.nanCount).toBe(0);
    expect(res.mLate.maxDivergence).toBeLessThanOrEqual(
      defaultMaxDivergenceLimit(res.mLate.simRes, res.mLate.maxSpeed),
    );
    expect(res.mLate.maxSpeed).toBeLessThan(4.5);
    expect(res.mLate.kineticEnergy).toBeLessThan(1.5);
    expect(res.mLate.enstrophy).toBeLessThan(400);
    expect(res.mixedFraction).toBeLessThan(0.55);
    // Healthy alternating vortex shedding preserved (not over-damped)
    expect(res.wakeMaxVort).toBeGreaterThan(5.0);
    expect(res.wakeMinVort).toBeLessThan(-5.0);
  });

  it('preserves divergence bounds and stability across inviscid, inflow/periodic, walled/inflow, and double-outflow LFM boundaries', async () => {
    const res = await page.evaluate(async () => {
      const m = window.__marbling!;
      await m.setConfig({ simRes: 64, inkRes: 64 });

      // Inviscid (viscosity=0): exercises Step 4 useOutflowGauge + 2-iter polish past vortex exit (T = 2.5s)
      await m.applyWorkflow('von-karman-vortex-street', {
        seed: 42,
        overrides: { viscosity: 0, dt: 1 / 30 },
      });
      const mInviscid = await m.step(75);

      // Split-outflow rejection on inflow/walled
      let splitOutflowErr = '';
      try {
        await m.applyOp({
          type: 'set-obstacles',
          obstacles: [{ shape: 'circle', x: 0.99, y: 0.5, radius: 0.08 }],
        });
      } catch (err) {
        splitOutflowErr = err instanceof Error ? err.message : String(err);
      }

      // Inflow/periodic with obstacle touching the periodic outflow edge (cyclic arc integration, T = 2.17s)
      await m.applyWorkflow('von-karman-vortex-street', {
        seed: 42,
        overrides: { bcX: 'inflow', bcY: 'periodic', dt: 1 / 30 },
      });
      await m.applyOp({
        type: 'set-obstacles',
        obstacles: [
          { shape: 'circle', x: 0.25, y: 0.5, radius: 0.08 },
          { shape: 'circle', x: 0.99, y: 0.5, radius: 0.05 },
        ],
      });
      const mPer = await m.step(65);

      // Walled/inflow covers hasOutY shader path
      await m.applyWorkflow('von-karman-vortex-street', {
        seed: 42,
        overrides: { bcX: 'walled', bcY: 'inflow', inflowSpeed: 0.95, dt: 1 / 30 },
      });
      const mTopOut = await m.step(30);

      // Double-outflow (inflow/inflow) with moderate diagonal inflow speed (diagonal U ~ 0.78, T = 2.0s)
      await m.applyWorkflow('von-karman-vortex-street', {
        seed: 42,
        overrides: { bcX: 'inflow', bcY: 'inflow', inflowSpeed: 0.55, dt: 1 / 30 },
      });
      const mDouble = await m.step(60);

      return { mInviscid, splitOutflowErr, mPer, mTopOut, mDouble, errors: m.getErrors() };
    });

    expect(res.errors).toEqual([]);
    expect(consoleErrors).toEqual([]);
    expect(pageErrors).toEqual([]);

    expect(res.splitOutflowErr).toMatch(/split an open outflow edge/i);

    expect(res.mInviscid.nanCount).toBe(0);
    expect(res.mInviscid.maxDivergence).toBeLessThanOrEqual(
      defaultMaxDivergenceLimit(res.mInviscid.simRes, res.mInviscid.maxSpeed),
    );
    expect(res.mInviscid.maxSpeed).toBeLessThan(4.5);
    expect(res.mInviscid.kineticEnergy).toBeLessThan(1.5);
    expect(res.mInviscid.enstrophy).toBeLessThan(400);

    expect(res.mPer.nanCount).toBe(0);
    expect(res.mPer.maxDivergence).toBeLessThanOrEqual(
      defaultMaxDivergenceLimit(res.mPer.simRes, res.mPer.maxSpeed),
    );
    expect(res.mPer.maxSpeed).toBeLessThan(4.5);
    expect(res.mPer.kineticEnergy).toBeLessThan(1.5);

    expect(res.mTopOut.nanCount).toBe(0);
    expect(res.mTopOut.maxDivergence).toBeLessThanOrEqual(
      defaultMaxDivergenceLimit(res.mTopOut.simRes, res.mTopOut.maxSpeed),
    );
    expect(res.mTopOut.maxSpeed).toBeLessThan(4.5);

    expect(res.mDouble.nanCount).toBe(0);
    expect(res.mDouble.maxDivergence).toBeLessThanOrEqual(
      defaultMaxDivergenceLimit(res.mDouble.simRes, res.mDouble.maxSpeed),
    );
    expect(res.mDouble.maxSpeed).toBeLessThan(4.5);
    expect(res.mDouble.kineticEnergy).toBeLessThan(1.5);
  });
});
