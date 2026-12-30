import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { inflateSync } from 'node:zlib';
import type { Page } from 'playwright-core';
import { afterAll, beforeAll, beforeEach, describe, expect, it } from 'vitest';
import { launchHeadlessWebGpu, type HeadlessWebGpuHarness } from '../../../scripts/webgpuBrowser';
import { dataUrlToBytes, readPngDpi } from '../../sim/pngMetadata';
import {
  defaultMaxDivergenceLimit,
  type CombPass,
  type CombPatternName,
} from '../../sim/types';

const ROOT_DIR = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../../..');

function decodePngRgba(dataUrl: string): { width: number; height: number; rgba: Uint8Array } {
  const bytes = dataUrlToBytes(dataUrl);
  const buf = Buffer.from(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let offset = 8;
  let width = 0;
  let height = 0;
  const idatChunks: Buffer[] = [];
  while (offset + 8 <= buf.length) {
    const len = buf.readUInt32BE(offset);
    const type = buf.toString('ascii', offset + 4, offset + 8);
    const data = buf.subarray(offset + 8, offset + 8 + len);
    if (type === 'IHDR') {
      width = data.readUInt32BE(0);
      height = data.readUInt32BE(4);
    } else if (type === 'IDAT') {
      idatChunks.push(data);
    } else if (type === 'IEND') {
      break;
    }
    offset += 12 + len;
  }
  const raw = inflateSync(Buffer.concat(idatChunks));
  const stride = width * 4;
  const rgba = new Uint8Array(width * height * 4);
  for (let y = 0; y < height; y++) {
    const filter = raw[y * (stride + 1)];
    const rowStart = y * (stride + 1) + 1;
    const dstStart = y * stride;
    for (let x = 0; x < stride; x++) {
      const cur = raw[rowStart + x];
      const a = x >= 4 ? rgba[dstStart + x - 4] : 0;
      const b = y > 0 ? rgba[dstStart - stride + x] : 0;
      const c = x >= 4 && y > 0 ? rgba[dstStart - stride + x - 4] : 0;
      let val = cur;
      if (filter === 1) val = (cur + a) & 0xff;
      else if (filter === 2) val = (cur + b) & 0xff;
      else if (filter === 3) val = (cur + ((a + b) >> 1)) & 0xff;
      else if (filter === 4) {
        const p = a + b - c;
        const pa = Math.abs(p - a);
        const pb = Math.abs(p - b);
        const pc = Math.abs(p - c);
        const pr = pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
        val = (cur + pr) & 0xff;
      }
      rgba[dstStart + x] = val;
    }
  }
  return { width, height, rgba };
}

describe('WebGPU Milestone 4: Mixwell combing, Curl Noise, SVG importer, undo & High-DPI export suite', () => {
  let harness: HeadlessWebGpuHarness;
  let page: Page;
  let consoleErrors: string[];
  let pageErrors: string[];

  beforeAll(async () => {
    harness = await launchHeadlessWebGpu(ROOT_DIR);
    const opened = await harness.openPage('preset=stone&simRes=64&inkRes=128&paused=1', {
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
            numDrops: 30,
            dropRadius: 0.075,
            dropThickness: 0.65,
            combMode: 'analytic',
            combTines: 8,
            combSpacing: 0.08,
            combTineRadius: 0.012,
            combTineWidthScale: 1.0,
            combWakeStrength: 1.5,
            curlNoiseStrength: 1.0,
            curlNoiseScale: 4,
            tiledPreview: false,
            damping: 0.05,
            viscosity: 0,
            buoyancy: 0,
            mgpcgIters: 10,
          },
        },
        { type: 'preset', name: 'stone' },
      ]);
    });
  });

  afterAll(async () => {
    await page?.close();
    await harness?.close();
  });

  async function runPeriodicPatternChecks(patternList: CombPatternName[]) {
    return page.evaluate(async (patterns) => {
      const m = window.__marbling!;
      const out: Array<{
        name: string;
        relVolErr: number;
        l2Retention: number;
        maxSpeed: number;
        nanCount: number;
        meanPixelDiff: number;
        minThickness: number;
        gpuErrors: number;
      }> = [];

      // Keep periodic boundaries across loadPreset('stone') so infinite-line passes hit apply_comb_infinite_chain_pass
      await m.runRecipe([
        { type: 'config', patch: { bcX: 'periodic', bcY: 'periodic', seed: 42 } },
        { type: 'preset', name: 'stone', keepBoundaries: true },
      ]);
      const periodicCfg = m.getConfig();
      const baseMetrics = await m.getMetrics();
      const baseThick = await m.readField('thickness');
      const baseVol = baseMetrics.totalInkVolume;
      let baseL2 = 0;
      for (let i = 0; i < baseThick.length; i++) baseL2 += baseThick[i] * baseThick[i];

      for (const name of patterns) {
        await m.applyCombPattern(name, { mode: 'analytic' });
        const afterMetrics = await m.getMetrics();
        const afterThick = await m.readField('thickness');

        let absDiffSum = 0;
        let afterL2 = 0;
        let minThick = Infinity;
        for (let i = 0; i < afterThick.length; i++) {
          const v = afterThick[i];
          absDiffSum += Math.abs(v - baseThick[i]);
          afterL2 += v * v;
          if (v < minThick) minThick = v;
        }

        out.push({
          name,
          relVolErr: Math.abs(afterMetrics.totalInkVolume - baseVol) / Math.max(baseVol, 1e-6),
          l2Retention: afterL2 / Math.max(baseL2, 1e-9),
          maxSpeed: afterMetrics.maxSpeed,
          nanCount: afterMetrics.nanCount,
          meanPixelDiff: absDiffSum / (128 * 128),
          minThickness: minThick,
          gpuErrors: m.getErrors().length,
        });

        const undone = await m.undo();
        if (!undone) throw new Error(`Expected undo after pattern ${name}`);
      }

      return {
        periodicBc: `${periodicCfg.bcX}/${periodicCfg.bcY}`,
        results: out,
      };
    }, patternList);
  }

  it('conserves ink volume < 1.5%, retains L2 sharpness, and leaves fluid velocity zero across periodic bouquet and birdwing analytic Mixwell patterns', async () => {
    const patterns: CombPatternName[] = ['bouquet', 'bouquet2way', 'birdwing', 'birdwing2way'];
    const res = await runPeriodicPatternChecks(patterns);

    expect(consoleErrors).toEqual([]);
    expect(pageErrors).toEqual([]);
    expect(res.periodicBc).toBe('periodic/periodic');
    expect(res.results).toHaveLength(4);
    for (const r of res.results) {
      expect(r.gpuErrors, `${r.name} GPU errors`).toBe(0);
      expect(r.nanCount, `${r.name} NaNs`).toBe(0);
      expect(r.maxSpeed, `${r.name} analytic velocity`).toBe(0);
      expect(r.minThickness, `${r.name} non-negative thickness`).toBeGreaterThanOrEqual(-1e-6);
      expect(r.relVolErr, `${r.name} volume drift`).toBeLessThan(0.015);
      expect(r.meanPixelDiff, `${r.name} ink deformation`).toBeGreaterThan(0.015);
      expect(r.l2Retention, `${r.name} L2 sharpness retention`).toBeGreaterThan(0.8);
    }
  });

  it('conserves ink volume < 1.5%, retains L2 sharpness, and leaves fluid velocity zero across dovetail, chrysanthemum, spiked, brushed (periodic) and bouquet2way (walled)', async () => {
    const patterns: CombPatternName[] = ['dovetail', 'chrysanthemum', 'spiked', 'brushed'];
    const res = await runPeriodicPatternChecks(patterns);

    const walled = await page.evaluate(async () => {
      const m = window.__marbling!;
      // Also verify walled domain Mixwell combing (method-of-images finite pullback)
      await m.runRecipe([
        { type: 'config', patch: { bcX: 'walled', bcY: 'walled', seed: 42 } },
        { type: 'preset', name: 'stone', keepBoundaries: true },
      ]);
      const walledBaseVol = (await m.getMetrics()).totalInkVolume;
      await m.applyCombPattern('bouquet2way', { mode: 'analytic' });
      const walledMetrics = await m.getMetrics();
      const walledRelVolErr =
        Math.abs(walledMetrics.totalInkVolume - walledBaseVol) / Math.max(walledBaseVol, 1e-6);
      return {
        walledRelVolErr,
        walledNanCount: walledMetrics.nanCount,
        walledMaxSpeed: walledMetrics.maxSpeed,
        walledGpuErrors: m.getErrors().length,
      };
    });

    expect(consoleErrors).toEqual([]);
    expect(pageErrors).toEqual([]);
    expect(res.periodicBc).toBe('periodic/periodic');
    expect(res.results).toHaveLength(4);
    for (const r of res.results) {
      expect(r.gpuErrors, `${r.name} GPU errors`).toBe(0);
      expect(r.nanCount, `${r.name} NaNs`).toBe(0);
      expect(r.maxSpeed, `${r.name} analytic velocity`).toBe(0);
      expect(r.minThickness, `${r.name} non-negative thickness`).toBeGreaterThanOrEqual(-1e-6);
      expect(r.relVolErr, `${r.name} volume drift`).toBeLessThan(0.015);
      expect(r.meanPixelDiff, `${r.name} ink deformation`).toBeGreaterThan(0.015);
      // Area-preserving pullback retains L2 ink energy (dense multi-pass brushed has slight 128² sub-pixel filtering)
      const minL2 = r.name === 'brushed' ? 0.65 : 0.8;
      expect(r.l2Retention, `${r.name} L2 sharpness retention`).toBeGreaterThan(minL2);
    }
    expect(walled.walledGpuErrors).toBe(0);
    expect(walled.walledNanCount).toBe(0);
    expect(walled.walledMaxSpeed).toBe(0);
    expect(walled.walledRelVolErr).toBeLessThan(0.015);
  });

  it('executes analytic, hybrid (with full-span periodic wake), and physical moving-tine modes cleanly on the same periodic CombPass', async () => {
    const pass: CombPass = {
      strokes: [
        { points: [[0.05, 0.3], [0.95, 0.3]], radius: 0.018 },
        { points: [[0.05, 0.7], [0.95, 0.7]], radius: 0.018 },
      ],
      speed: 1.0,
    };

    const res = await page.evaluate(async (combPass) => {
      const m = window.__marbling!;
      await m.runRecipe([
        {
          type: 'config',
          patch: { bcX: 'periodic', bcY: 'periodic', combWakeStrength: 1.6, damping: 0.02 },
        },
        { type: 'preset', name: 'stone', keepBoundaries: true },
      ]);
      const cfg = m.getConfig();
      const baseVol = (await m.getMetrics()).totalInkVolume;
      const baseThick = await m.readField('thickness');

      const diffFromBase = (thick: number[]) => {
        let sum = 0;
        for (let i = 0; i < thick.length; i++) sum += Math.abs(thick[i] - baseThick[i]);
        return sum / (128 * 128);
      };

      // 1. Analytic mode
      await m.applyCombPass(combPass, 'analytic');
      const mAnalytic = await m.getMetrics();
      const diffAnalytic = diffFromBase(await m.readField('thickness'));
      await m.undo();

      // 2. Hybrid mode (Mixwell RDF + periodic midpoint-wrapped MAC wake across full span)
      await m.applyCombPass(combPass, 'hybrid');
      const mHybrid0 = await m.getMetrics();
      const uField = await m.readField('u');
      const n = 64;
      const rowY = Math.round(0.3 * n);
      // Sample leading half (x = 0.25) and trailing half (x = 0.75) along stroke y = 0.3
      const uLead = uField[rowY * (n + 1) + Math.round(0.25 * n)];
      const uTrail = uField[rowY * (n + 1) + Math.round(0.75 * n)];
      const mHybridStep = await m.step(8);
      const diffHybrid = diffFromBase(await m.readField('thickness'));
      await m.undo();

      // 3. Physical mode (immersed-boundary moving tines stepping through the periodic fluid solver)
      await m.applyCombPass(combPass, 'physical');
      const mPhys = await m.getMetrics();
      const diffPhys = diffFromBase(await m.readField('thickness'));

      return {
        bc: `${cfg.bcX}/${cfg.bcY}`,
        baseVol,
        mAnalytic,
        diffAnalytic,
        mHybrid0,
        uLead,
        uTrail,
        mHybridStep,
        diffHybrid,
        mPhys,
        diffPhys,
        gpuErrors: m.getErrors().length,
      };
    }, pass);

    expect(consoleErrors).toEqual([]);
    expect(pageErrors).toEqual([]);
    expect(res.gpuErrors).toBe(0);
    expect(res.bc).toBe('periodic/periodic');

    // Analytic
    expect(res.mAnalytic.maxSpeed).toBe(0);
    expect(res.mAnalytic.nanCount).toBe(0);
    expect(res.diffAnalytic).toBeGreaterThan(0.015);
    expect(Math.abs(res.mAnalytic.totalInkVolume - res.baseVol) / res.baseVol).toBeLessThan(0.015);

    // Hybrid: positive forward wake in BOTH leading and trailing halves of full-span periodic stroke
    expect(res.mHybrid0.maxSpeed).toBeGreaterThan(0.05);
    expect(res.uLead).toBeGreaterThan(0.05);
    expect(res.uTrail).toBeGreaterThan(0.05);
    expect(res.mHybrid0.maxDivergence).toBeLessThanOrEqual(
      defaultMaxDivergenceLimit(64, res.mHybrid0.maxSpeed),
    );
    expect(res.mHybridStep.nanCount).toBe(0);
    expect(res.mHybridStep.maxDivergence).toBeLessThanOrEqual(
      defaultMaxDivergenceLimit(64, res.mHybridStep.maxSpeed),
    );
    expect(res.diffHybrid).toBeGreaterThan(0.015);

    // Physical: runs solver substeps, generates vorticity/enstrophy, stays divergence-free
    expect(res.mPhys.step).toBeGreaterThan(0);
    expect(res.mPhys.enstrophy).toBeGreaterThan(0.01);
    expect(res.mPhys.nanCount).toBe(0);
    expect(res.mPhys.maxDivergence).toBeLessThanOrEqual(
      defaultMaxDivergenceLimit(64, res.mPhys.maxSpeed),
    );
    expect(res.diffPhys).toBeGreaterThan(0.015);
  });

  it('injects divergence-free 2D Curl Noise across periodic, walled, and inflow BCs (preserving inlet & obstacle faces) and via the D hotkey', async () => {
    const bcResults = await page.evaluate(async () => {
      const m = window.__marbling!;
      const cases: Array<{ bcX: 'periodic' | 'walled' | 'inflow'; bcY: 'periodic' | 'walled' }> = [
        { bcX: 'periodic', bcY: 'periodic' },
        { bcX: 'walled', bcY: 'walled' },
        { bcX: 'inflow', bcY: 'walled' },
      ];
      const out: Array<{
        label: string;
        ke: number;
        maxVelDelta: number;
        maxSpeed: number;
        maxDiv: number;
        nanCount: number;
        maxBoundaryErr: number;
        gpuErrors: number;
      }> = [];

      for (const c of cases) {
        if (c.bcX === 'inflow') {
          await m.runRecipe([{ type: 'preset', name: 'channel-obstacle' }]);
        } else {
          await m.runRecipe([
            { type: 'config', patch: { bcX: c.bcX, bcY: c.bcY } },
            { type: 'preset', name: 'stone', keepBoundaries: true },
          ]);
        }

        const n = 64;
        const uBefore = await m.readField('u');
        const vBefore = await m.readField('v');
        const inflowSpeed = m.getConfig().inflowSpeed;

        await m.applyCurlNoise({ strength: 1.0, scale: 4, seed: 123, steps: 2 });
        const metrics = await m.getMetrics();
        const u = await m.readField('u');
        const v = await m.readField('v');
        const solid = await m.readField('solid');

        let maxVelDelta = 0;
        for (let i = 0; i < u.length; i++) {
          maxVelDelta = Math.max(maxVelDelta, Math.abs(u[i] - uBefore[i]));
        }
        for (let i = 0; i < v.length; i++) {
          maxVelDelta = Math.max(maxVelDelta, Math.abs(v[i] - vBefore[i]));
        }

        let maxBoundaryErr = 0;
        if (c.bcX === 'walled' && c.bcY === 'walled') {
          for (let j = 0; j < n; j++) {
            maxBoundaryErr = Math.max(
              maxBoundaryErr,
              Math.abs(u[j * (n + 1)]),
              Math.abs(u[j * (n + 1) + n]),
            );
          }
          for (let i = 0; i < n; i++) {
            maxBoundaryErr = Math.max(maxBoundaryErr, Math.abs(v[i]), Math.abs(v[n * n + i]));
          }
        } else if (c.bcX === 'inflow') {
          // Dirichlet inlet faces must match inflowSpeed (or 0 if solid) and obstacle faces must stay 0
          for (let j = 0; j < n; j++) {
            const expectedInlet = solid[j * n] > 0.5 ? 0 : inflowSpeed;
            maxBoundaryErr = Math.max(maxBoundaryErr, Math.abs(u[j * (n + 1)] - expectedInlet));
          }
          for (let j = 0; j < n; j++) {
            for (let i = 1; i < n; i++) {
              if (solid[j * n + (i - 1)] > 0.5 || solid[j * n + i] > 0.5) {
                maxBoundaryErr = Math.max(maxBoundaryErr, Math.abs(u[j * (n + 1) + i]));
              }
            }
          }
          for (let j = 1; j < n; j++) {
            for (let i = 0; i < n; i++) {
              if (solid[(j - 1) * n + i] > 0.5 || solid[j * n + i] > 0.5) {
                maxBoundaryErr = Math.max(maxBoundaryErr, Math.abs(v[j * n + i]));
              }
            }
          }
        }

        out.push({
          label: `${c.bcX}/${c.bcY}`,
          ke: metrics.kineticEnergy,
          maxVelDelta,
          maxSpeed: metrics.maxSpeed,
          maxDiv: metrics.maxDivergence,
          nanCount: metrics.nanCount,
          maxBoundaryErr,
          gpuErrors: m.getErrors().length,
        });
      }
      return out;
    });

    for (const r of bcResults) {
      expect(r.gpuErrors, r.label).toBe(0);
      expect(r.nanCount, r.label).toBe(0);
      expect(r.ke, r.label).toBeGreaterThan(1e-4);
      expect(r.maxVelDelta, `${r.label} curl-noise perturbation`).toBeGreaterThan(0.05);
      expect(r.maxDiv, r.label).toBeLessThanOrEqual(defaultMaxDivergenceLimit(64, r.maxSpeed));
      expect(r.maxBoundaryErr, `${r.label} boundary & obstacle face constraints`).toBeLessThan(1e-5);
    }

    // Verify D hotkey triggers Curl Noise distortion from a clean undo stack while paused
    const beforeRecipeLen = await page.evaluate(async () => {
      const m = window.__marbling!;
      await m.runRecipe([{ type: 'preset', name: 'stone' }]);
      m.pause();
      return m.exportRecipe().length;
    });
    await page.keyboard.press('d');
    await page.waitForFunction(
      (prevLen) => window.__marbling!.exportRecipe().length > prevLen,
      beforeRecipeLen,
    );
    const afterHotkey = await page.evaluate(async () => {
      const m = window.__marbling!;
      const metrics = await m.getMetrics();
      return {
        ke: metrics.kineticEnergy,
        maxDiv: metrics.maxDivergence,
        maxSpeed: metrics.maxSpeed,
        nanCount: metrics.nanCount,
        step: metrics.step,
        undoDepth: m.getUndoDepth(),
        gpuErrors: m.getErrors().length,
      };
    });
    expect(afterHotkey.gpuErrors).toBe(0);
    expect(afterHotkey.nanCount).toBe(0);
    expect(afterHotkey.ke).toBeGreaterThan(1e-4);
    expect(afterHotkey.step).toBe(2);
    expect(afterHotkey.undoDepth).toBe(1);
    expect(afterHotkey.maxDiv).toBeLessThanOrEqual(
      defaultMaxDivergenceLimit(64, afterHotkey.maxSpeed),
    );
    expect(consoleErrors).toEqual([]);
    expect(pageErrors).toEqual([]);
  });

  it('imports multi-layer SVGs (<g>, <line>, <polyline>, Bézier <path>, stroke-width, transform, data-mode) and replays identically via JSON recipe', async () => {
    const sampleSvg = `
      <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 200">
        <g id="pass1" stroke-width="6">
          <line x1="15" y1="60" x2="185" y2="60" />
          <line x1="185" y1="140" x2="15" y2="140" />
        </g>
        <g id="pass2" data-mode="hybrid" data-speed="1.2" transform="translate(0, 10)" stroke-width="4">
          <path d="M 30 20 C 80 80, 120 100, 170 160" />
          <polyline points="170,20 120,90 30,160" />
        </g>
      </svg>
    `;

    const res = await page.evaluate(async (svgText) => {
      const m = window.__marbling!;
      await m.runRecipe([
        { type: 'config', patch: { simRes: 64, inkRes: 128, numDrops: 30, combWakeStrength: 1.5 } },
        { type: 'preset', name: 'stone' },
      ]);
      const thickBefore = await m.readField('thickness');
      const depthBefore = m.getUndoDepth();

      const passes = await m.importSvgPattern(svgText);
      const metricsAfter = await m.getMetrics();
      const thickAfter = await m.readField('thickness');
      const uAfter = await m.readField('u');
      const depthAfter = m.getUndoDepth();
      const recipe = m.exportRecipe();
      const recipeJson = JSON.stringify(recipe);

      let diffBeforeAfter = 0;
      for (let i = 0; i < thickAfter.length; i++) {
        diffBeforeAfter += Math.abs(thickAfter[i] - thickBefore[i]);
      }

      // Single undo must revert BOTH SVG passes (ink AND hybrid wake velocity) atomically
      const undone = await m.undo();
      const metricsUndone = await m.getMetrics();
      const thickUndone = await m.readField('thickness');
      let maxUndoDiff = 0;
      for (let i = 0; i < thickBefore.length; i++) {
        maxUndoDiff = Math.max(maxUndoDiff, Math.abs(thickUndone[i] - thickBefore[i]));
      }

      // Replay exported JSON recipe and verify bit-consistent reproduction
      await m.importRecipeJson(recipeJson);
      const thickReplayed = await m.readField('thickness');
      const uReplayed = await m.readField('u');
      let maxReplayThickDiff = 0;
      let maxReplayUDiff = 0;
      for (let i = 0; i < thickAfter.length; i++) {
        maxReplayThickDiff = Math.max(maxReplayThickDiff, Math.abs(thickReplayed[i] - thickAfter[i]));
      }
      for (let i = 0; i < uAfter.length; i++) {
        maxReplayUDiff = Math.max(maxReplayUDiff, Math.abs(uReplayed[i] - uAfter[i]));
      }

      return {
        passCount: passes.length,
        pass0Strokes: passes[0].strokes.length,
        pass0Radius: passes[0].strokes[0].radius,
        pass1Strokes: passes[1].strokes.length,
        pass1Radius: passes[1].strokes[0].radius,
        pass1Mode: passes[1].mode,
        pass1Speed: passes[1].speed,
        pass1StartY: passes[1].strokes[0].points[0][1],
        depthDelta: depthAfter - depthBefore,
        undone,
        undoneMaxSpeed: metricsUndone.maxSpeed,
        maxUndoDiff,
        meanPixelDiff: diffBeforeAfter / (128 * 128),
        maxSpeed: metricsAfter.maxSpeed,
        maxDiv: metricsAfter.maxDivergence,
        nanCount: metricsAfter.nanCount,
        combPassOps: recipe.filter((o) => o.type === 'comb-pass').length,
        maxReplayThickDiff,
        maxReplayUDiff,
        gpuErrors: m.getErrors().length,
      };
    }, sampleSvg);

    expect(consoleErrors).toEqual([]);
    expect(pageErrors).toEqual([]);
    expect(res.gpuErrors).toBe(0);
    expect(res.nanCount).toBe(0);
    expect(res.passCount).toBe(2);
    expect(res.pass0Strokes).toBe(2);
    expect(res.pass0Radius).toBeCloseTo(0.015, 5); // stroke-width 6 / viewBox 200 / 2
    expect(res.pass1Strokes).toBe(2);
    expect(res.pass1Radius).toBeCloseTo(0.01, 5); // stroke-width 4 / viewBox 200 / 2
    expect(res.pass1Mode).toBe('hybrid');
    expect(res.pass1Speed).toBeCloseTo(1.2, 5);
    expect(res.pass1StartY).toBeCloseTo(1 - (20 + 10) / 200, 5); // translate(0, 10) + Y-flip
    expect(res.combPassOps).toBe(2);
    expect(res.depthDelta).toBe(1);
    expect(res.undone).toBe(true);
    expect(res.undoneMaxSpeed).toBe(0);
    expect(res.maxUndoDiff).toBe(0);
    expect(res.meanPixelDiff).toBeGreaterThan(0.015);
    expect(res.maxSpeed).toBeGreaterThan(0.02);
    expect(res.maxDiv).toBeLessThanOrEqual(defaultMaxDivergenceLimit(64, res.maxSpeed));
    expect(res.maxReplayThickDiff).toBeLessThan(1e-5);
    expect(res.maxReplayUDiff).toBeLessThan(1e-5);
  });

  it('restores ink, velocity, BCs, preset, and recipe bit-for-bit across multi-step undo (>= 10 levels) and clears cleanly on resize', async () => {
    const res = await page.evaluate(async () => {
      const m = window.__marbling!;
      await m.runRecipe([
        { type: 'config', patch: { simRes: 64, inkRes: 128, numDrops: 25, bcX: 'walled', bcY: 'walled' } },
        { type: 'preset', name: 'stone' },
      ]);

      const undoBtn = document.querySelector<HTMLButtonElement>('[data-tool-id="undo"]');
      const initialDisabled = undoBtn?.disabled ?? false;
      const initialDepth = m.getUndoDepth();
      const initialCanUndo = m.canUndo();

      const thick0 = await m.readField('thickness');
      const u0 = await m.readField('u');
      const cfg0 = m.getConfig();
      const recipeLen0 = m.exportRecipe().length;

      // 4 heterogeneous mutations: comb-pattern, curl-noise, preset switch, resetMarbling
      await m.applyCombPattern('bouquet', { mode: 'analytic' });
      const depth1 = m.getUndoDepth();
      const enabledAfterPush = !(undoBtn?.disabled ?? true);

      await m.applyCurlNoise({ strength: 0.9, scale: 4, seed: 7, steps: 2 });
      const depth2 = m.getUndoDepth();

      await m.setConfig({ preset: 'vortex-pair' });
      const depth3 = m.getUndoDepth();
      const presetDuring = m.getConfig().preset;

      await m.resetMarbling();
      const depth4 = m.getUndoDepth();

      // Undo all 4 steps back to exact baseline
      const uOk = [await m.undo(), await m.undo(), await m.undo(), await m.undo()];
      const thickRestored = await m.readField('thickness');
      const uRestored = await m.readField('u');
      const cfgRestored = m.getConfig();
      const recipeLenRestored = m.exportRecipe().length;

      let maxThickDiff = 0;
      for (let i = 0; i < thick0.length; i++) {
        maxThickDiff = Math.max(maxThickDiff, Math.abs(thickRestored[i] - thick0[i]));
      }
      let maxUDiff = 0;
      for (let i = 0; i < u0.length; i++) {
        maxUDiff = Math.max(maxUDiff, Math.abs(uRestored[i] - u0[i]));
      }

      // Multi-step undo depth (>= 10 levels)
      for (let k = 0; k < 12; k++) {
        await m.applyOp({
          type: 'drop',
          x: 0.2 + 0.05 * k,
          y: 0.5,
          radius: 0.04,
          pigment: k % 5,
          mode: 'analytic',
        });
      }
      const deepDepth = m.getUndoDepth();
      let poppedCount = 0;
      while (await m.undo()) poppedCount++;

      // Resize clears undo stack cleanly
      await m.applyOp({
        type: 'drop',
        x: 0.5,
        y: 0.5,
        radius: 0.05,
        pigment: 0,
        mode: 'analytic',
      });
      const depthBeforeResize = m.getUndoDepth();
      await m.setConfig({ inkRes: 64 });
      const depthAfterResize = m.getUndoDepth();

      return {
        initialDisabled,
        initialDepth,
        initialCanUndo,
        depths: [depth1, depth2, depth3, depth4],
        enabledAfterPush,
        presetDuring,
        uOk,
        maxThickDiff,
        maxUDiff,
        presetRestored: cfgRestored.preset,
        presetExpected: cfg0.preset,
        bcRestored: `${cfgRestored.bcX}/${cfgRestored.bcY}`,
        bcExpected: `${cfg0.bcX}/${cfg0.bcY}`,
        recipeLenRestored,
        recipeLen0,
        finalDisabled: undoBtn?.disabled ?? false,
        deepDepth,
        poppedCount,
        depthBeforeResize,
        depthAfterResize,
        gpuErrors: m.getErrors().length,
      };
    });

    expect(consoleErrors).toEqual([]);
    expect(pageErrors).toEqual([]);
    expect(res.gpuErrors).toBe(0);
    expect(res.initialDisabled).toBe(true);
    expect(res.initialDepth).toBe(0);
    expect(res.initialCanUndo).toBe(false);
    expect(res.depths).toEqual([1, 2, 3, 4]);
    expect(res.enabledAfterPush).toBe(true);
    expect(res.presetDuring).toBe('vortex-pair');
    expect(res.uOk).toEqual([true, true, true, true]);
    expect(res.maxThickDiff).toBe(0);
    expect(res.maxUDiff).toBe(0);
    expect(res.presetRestored).toBe(res.presetExpected);
    expect(res.bcRestored).toBe(res.bcExpected);
    expect(res.recipeLenRestored).toBe(res.recipeLen0);
    expect(res.finalDisabled).toBe(true);
    expect(res.deepDepth).toBe(12);
    expect(res.poppedCount).toBe(12);
    expect(res.depthBeforeResize).toBe(1);
    expect(res.depthAfterResize).toBe(0);
  });

  it('embeds exact pHYs DPI metadata in 2x2 tiled periodic High-DPI PNG exports and round-trips JSON recipes safely', async () => {
    const res = await page.evaluate(async () => {
      const m = window.__marbling!;
      await m.runRecipe([
        { type: 'config', patch: { bcX: 'periodic', bcY: 'periodic', seed: 99 } },
        { type: 'preset', name: 'stone', keepBoundaries: true },
      ]);
      const bc = `${m.getConfig().bcX}/${m.getConfig().bcY}`;
      await m.applyCombPattern('dovetail', { mode: 'analytic' });
      await m.applyCurlNoise({ strength: 0.6, scale: 3, seed: 55, steps: 2 });

      const png300 = await m.capturePNG({ size: 128, dpi: 300, tiled: true });
      const thickOrig = await m.readField('thickness');
      const recipeJson = JSON.stringify(m.exportRecipe());

      // Corrupt active state then restore from JSON recipe
      await m.applyOp({ type: 'clear-ink' });
      await m.importRecipeJson(recipeJson);
      const thickRestored = await m.readField('thickness');
      const depthAfterImport = m.getUndoDepth();

      let maxDiff = 0;
      for (let i = 0; i < thickOrig.length; i++) {
        maxDiff = Math.max(maxDiff, Math.abs(thickRestored[i] - thickOrig[i]));
      }

      // Invalid recipe JSON must throw without mutating live ink
      let invalidThrew = false;
      try {
        await m.importRecipeJson('[{"type":"not-a-real-op"}]');
      } catch {
        invalidThrew = true;
      }
      const thickAfterInvalid = await m.readField('thickness');
      let invalidMutationDiff = 0;
      for (let i = 0; i < thickRestored.length; i++) {
        invalidMutationDiff = Math.max(
          invalidMutationDiff,
          Math.abs(thickAfterInvalid[i] - thickRestored[i]),
        );
      }

      return {
        bc,
        png300,
        maxDiff,
        depthAfterImport,
        invalidThrew,
        invalidMutationDiff,
        gpuErrors: m.getErrors().length,
      };
    });

    expect(consoleErrors).toEqual([]);
    expect(pageErrors).toEqual([]);
    expect(res.gpuErrors).toBe(0);
    expect(res.bc).toBe('periodic/periodic');
    expect(res.maxDiff).toBeLessThan(1e-5);
    expect(res.depthAfterImport).toBe(0);
    expect(res.invalidThrew).toBe(true);
    expect(res.invalidMutationDiff).toBe(0);

    // Verify pHYs 300 DPI metadata and full 4-quadrant 2x2 tiled pixel symmetry + non-blank contrast
    const pngBytes = dataUrlToBytes(res.png300);
    const dpi = readPngDpi(pngBytes);
    expect(dpi).not.toBeNull();
    expect(dpi!.unit).toBe(1);
    expect(dpi!.dpiX).toBeCloseTo(300, 1);
    expect(dpi!.dpiY).toBeCloseTo(300, 1);

    const decoded = decodePngRgba(res.png300);
    expect(decoded.width).toBe(128);
    expect(decoded.height).toBe(128);
    let maxTileDiff = 0;
    let minRgb = 255;
    let maxRgb = 0;
    for (let y = 0; y < 64; y++) {
      for (let x = 0; x < 64; x++) {
        const i00 = (y * 128 + x) * 4;
        const i10 = (y * 128 + (x + 64)) * 4;
        const i01 = ((y + 64) * 128 + x) * 4;
        const i11 = ((y + 64) * 128 + (x + 64)) * 4;
        for (let c = 0; c < 3; c++) {
          const v00 = decoded.rgba[i00 + c];
          minRgb = Math.min(minRgb, v00);
          maxRgb = Math.max(maxRgb, v00);
          maxTileDiff = Math.max(
            maxTileDiff,
            Math.abs(v00 - decoded.rgba[i10 + c]),
            Math.abs(v00 - decoded.rgba[i01 + c]),
            Math.abs(v00 - decoded.rgba[i11 + c]),
          );
        }
      }
    }
    expect(maxRgb - minRgb).toBeGreaterThan(30);
    expect(maxTileDiff).toBeLessThanOrEqual(2);
  });

  it('supports interactive Comb tool preview & dragging (including 2x2 walled cross-seam), Ctrl+Z undo, checkbox-safe hotkeys, and mobile toolbar layout', async () => {
    await page.evaluate(async () => {
      const m = window.__marbling!;
      await m.runRecipe([
        {
          type: 'config',
          patch: {
            simRes: 64,
            inkRes: 128,
            numDrops: 25,
            bcX: 'walled',
            bcY: 'walled',
            combTines: 6,
            combSpacing: 0.08,
            combTineRadius: 0.014,
            combMode: 'analytic',
            tiledPreview: false,
          },
        },
        { type: 'preset', name: 'stone' },
      ]);
      m.pause();
    });

    // Focus a visible Tweakpane checkbox (2×2 Tiled) and verify pressing '6' still selects Comb!
    const checkboxFocused = await page.evaluate(() => {
      const cbs = Array.from(
        document.querySelectorAll<HTMLInputElement>('#pane-host input[type="checkbox"]'),
      );
      const cb = cbs.find((el) => el.offsetParent !== null) ?? cbs.at(-1);
      if (!cb) return false;
      cb.focus();
      return document.activeElement === cb;
    });
    expect(checkboxFocused).toBe(true);
    await page.keyboard.press('6');

    const combBtnActive = await page.evaluate(() =>
      document.querySelector('[data-tool-id="comb"]')?.classList.contains('active') ?? false,
    );
    expect(combBtnActive).toBe(true);

    const canvasBox = await page.locator('#marbling-canvas').boundingBox();
    expect(canvasBox).not.toBeNull();
    const bx = canvasBox!.x;
    const by = canvasBox!.y;
    const bw = canvasBox!.width;
    const bh = canvasBox!.height;

    // Hover over canvas to verify live 6-tine SVG comb preview
    await page.mouse.move(bx + bw * 0.25, by + bh * 0.5);
    const previewInfo = await page.evaluate(() => {
      const svg = document.querySelector<SVGSVGElement>('#cursor-ring .cursor-comb-svg');
      const ring = document.getElementById('cursor-ring');
      return {
        ringDisplay: ring ? getComputedStyle(ring).display : 'none',
        svgDisplay: svg ? getComputedStyle(svg).display : 'none',
        tineCount: svg?.dataset.tineCount ?? '',
      };
    });
    expect(previewInfo.ringDisplay).toBe('block');
    expect(previewInfo.svgDisplay).toBe('block');
    expect(previewInfo.tineCount).toBe('6');

    // Drag a curved interactive comb pass across the single-tile walled Stone base
    const thickBefore = await page.evaluate(() => window.__marbling!.readField('thickness'));
    await page.mouse.down();
    await page.mouse.move(bx + bw * 0.5, by + bh * 0.42, { steps: 6 });
    await page.mouse.move(bx + bw * 0.78, by + bh * 0.58, { steps: 6 });
    await page.mouse.up();

    // Wait deterministically for the queued interactive comb pass to commit
    await page.waitForFunction(() => window.__marbling!.getUndoDepth() >= 1);
    const afterDrag = await page.evaluate(async (prevThick) => {
      const m = window.__marbling!;
      const metrics = await m.getMetrics();
      const curThick = await m.readField('thickness');
      let sum = 0;
      for (let i = 0; i < curThick.length; i++) sum += Math.abs(curThick[i] - prevThick[i]);
      return {
        meanPixelDiff: sum / (128 * 128),
        nanCount: metrics.nanCount,
        depth: m.getUndoDepth(),
        gpuErrors: m.getErrors().length,
      };
    }, thickBefore);
    expect(afterDrag.gpuErrors).toBe(0);
    expect(afterDrag.nanCount).toBe(0);
    expect(afterDrag.meanPixelDiff).toBeGreaterThan(0.01);

    // Ctrl+Z undoes the interactive comb drag cleanly back to exact baseline
    await page.keyboard.press('Control+z');
    await page.waitForFunction(() => window.__marbling!.getUndoDepth() === 0);
    const maxUndoDiff = await page.evaluate(async (prevThick) => {
      const cur = await window.__marbling!.readField('thickness');
      let maxD = 0;
      for (let i = 0; i < cur.length; i++) maxD = Math.max(maxD, Math.abs(cur[i] - prevThick[i]));
      return maxD;
    }, thickBefore);
    expect(maxUndoDiff).toBe(0);

    // 2×2 tiled walled cross-seam Comb drag: dragging u = 0.35 -> 0.65 must deform BOTH right (x > 0.75) and left (x < 0.25) edges
    await page.evaluate(async () => {
      await window.__marbling!.setConfig({ tiledPreview: true, combTines: 3, combSpacing: 0.08 });
    });
    const thickBeforeTiled = await page.evaluate(() => window.__marbling!.readField('thickness'));
    await page.mouse.move(bx + bw * 0.35, by + bh * 0.25);
    await page.mouse.down();
    await page.mouse.move(bx + bw * 0.65, by + bh * 0.25, { steps: 8 });
    await page.mouse.up();
    await page.waitForFunction(() => window.__marbling!.getUndoDepth() >= 1);

    const tiledSeam = await page.evaluate(async (prevThick) => {
      const m = window.__marbling!;
      const cur = await m.readField('thickness');
      const res = 128;
      let leftDiff = 0;
      let rightDiff = 0;
      for (let j = 0; j < res; j++) {
        for (let i = 0; i < res; i++) {
          const base = (j * res + i) * 8;
          let cellDiff = 0;
          for (let c = 0; c < 8; c++) {
            cellDiff += Math.abs(cur[base + c] - prevThick[base + c]);
          }
          if (i < Math.floor(res * 0.25)) leftDiff += cellDiff;
          if (i >= Math.floor(res * 0.75)) rightDiff += cellDiff;
        }
      }
      return {
        leftDiff,
        rightDiff,
        nanCount: (await m.getMetrics()).nanCount,
        gpuErrors: m.getErrors().length,
      };
    }, thickBeforeTiled);
    expect(tiledSeam.gpuErrors).toBe(0);
    expect(tiledSeam.nanCount).toBe(0);
    expect(tiledSeam.leftDiff).toBeGreaterThan(1.0);
    expect(tiledSeam.rightDiff).toBeGreaterThan(1.0);

    // Mobile layout check (390×844): 13-button toolbar must wrap cleanly without overflowing viewport or collapsing canvas
    try {
      await page.setViewportSize({ width: 390, height: 844 });
      await page.evaluate(
        () =>
          new Promise<void>((resolve) =>
            requestAnimationFrame(() => requestAnimationFrame(() => resolve())),
          ),
      );
      const mobileLayout = await page.evaluate(() => {
        const vw = window.innerWidth;
        const vh = window.innerHeight;
        const tb = document.getElementById('toolbar')!.getBoundingClientRect();
        const tbEl = document.getElementById('toolbar')!;
        const hud = document.getElementById('hud-top-left')!.getBoundingClientRect();
        const canvas = document.getElementById('marbling-canvas')!.getBoundingClientRect();
        return {
          vw,
          vh,
          tbLeft: tb.left,
          tbRight: tb.right,
          tbTop: tb.top,
          tbBottom: tb.bottom,
          tbScrollW: tbEl.scrollWidth,
          tbClientW: tbEl.clientWidth,
          hudBottom: hud.bottom,
          canvasTop: canvas.top,
          canvasBottom: canvas.bottom,
          canvasLeft: canvas.left,
          canvasRight: canvas.right,
        };
      });
      expect(mobileLayout.tbLeft).toBeGreaterThanOrEqual(-1);
      expect(mobileLayout.tbRight).toBeLessThanOrEqual(mobileLayout.vw + 1);
      expect(mobileLayout.tbBottom).toBeLessThanOrEqual(mobileLayout.vh + 1);
      expect(mobileLayout.tbScrollW).toBeLessThanOrEqual(mobileLayout.tbClientW + 1);
      expect(mobileLayout.canvasTop).toBeGreaterThanOrEqual(mobileLayout.hudBottom - 1);
      expect(mobileLayout.canvasBottom).toBeLessThanOrEqual(mobileLayout.tbTop + 1);
      expect(mobileLayout.canvasBottom - mobileLayout.canvasTop).toBeGreaterThanOrEqual(80);
      expect(mobileLayout.canvasLeft).toBeGreaterThanOrEqual(-1);
      expect(mobileLayout.canvasRight).toBeLessThanOrEqual(mobileLayout.vw + 1);
    } finally {
      await page.setViewportSize({ width: 1280, height: 800 });
    }

    expect(consoleErrors).toEqual([]);
    expect(pageErrors).toEqual([]);
  });

  it('PR #5 regressions: seamless 2x2 PNG export, continuous physical strokes, uniform infinite hybrid wakes, and fast walled brushed', async () => {
    const res = await page.evaluate(async () => {
      const m = window.__marbling!;

      // 1. Blank tray 2x2 PNG export must have zero preview seam lines
      await m.runRecipe([
        { type: 'config', patch: { simRes: 64, inkRes: 128, bcX: 'walled', bcY: 'walled' } },
        { type: 'preset', name: 'stone', keepBoundaries: true },
        { type: 'clear-ink' },
      ]);
      const blankTiledPng = await m.capturePNG({ size: 256, tiled: true });

      // 6. Hybrid wake on an infinite full-width periodic stroke must be seamless across x = 0 / 1
      await m.runRecipe([
        {
          type: 'config',
          patch: {
            simRes: 64,
            inkRes: 128,
            bcX: 'periodic',
            bcY: 'periodic',
            combWakeStrength: 1.5,
          },
        },
        { type: 'preset', name: 'stone', keepBoundaries: true },
      ]);
      await m.applyCombPass(
        {
          strokes: [{ points: [[0, 0.5], [1, 0.5]], radius: 0.016, infinite: true }],
          speed: 1.0,
        },
        'hybrid',
      );
      const uInf = await m.readField('u');
      const nInf = 64;
      const rowInf = Math.floor(0.5 * nInf);
      let infMinU = Infinity;
      let infMaxU = -Infinity;
      for (let i = 0; i <= nInf; i++) {
        const val = uInf[rowInf * (nInf + 1) + i];
        if (val < infMinU) infMinU = val;
        if (val > infMaxU) infMaxU = val;
      }
      const infSeamJump = Math.abs(uInf[rowInf * (nInf + 1)] - uInf[rowInf * (nInf + 1) + nInf / 2]);

      // 2. Physical mode stroke (0.1 -> 0.9, r = 0.012, simRes = 128) must be continuous with no puff valleys
      await m.runRecipe([
        {
          type: 'config',
          patch: {
            simRes: 128,
            inkRes: 128,
            bcX: 'periodic',
            bcY: 'periodic',
            damping: 0.02,
            viscosity: 0,
          },
        },
        { type: 'preset', name: 'stone', keepBoundaries: true },
      ]);
      await m.applyCombPass(
        {
          strokes: [{ points: [[0.1, 0.5], [0.9, 0.5]], radius: 0.012 }],
          speed: 1.0,
        },
        'physical',
      );
      const physMetrics = await m.getMetrics();
      const uPhys = await m.readField('u');
      const nPhys = 128;
      const rowPhys = Math.floor(0.5 * nPhys);
      const iStart = Math.round(0.2 * nPhys);
      const iEnd = Math.round(0.8 * nPhys);
      const physProf: number[] = [];
      for (let i = iStart; i <= iEnd; i++) {
        physProf.push(uPhys[rowPhys * (nPhys + 1) + i]);
      }
      let physMinU = Infinity;
      let physMaxU = -Infinity;
      let physMaxLocalDip = 0;
      let physMaxAdjDiff = 0;
      for (let k = 0; k < physProf.length; k++) {
        const val = physProf[k];
        if (val < physMinU) physMinU = val;
        if (val > physMaxU) physMaxU = val;
        if (k > 0) {
          physMaxAdjDiff = Math.max(physMaxAdjDiff, Math.abs(val - physProf[k - 1]));
        }
        if (k > 0 && k < physProf.length - 1 && val < physProf[k - 1] && val < physProf[k + 1]) {
          physMaxLocalDip = Math.max(physMaxLocalDip, 0.5 * (physProf[k - 1] + physProf[k + 1]) - val);
        }
      }

      // 8. Dense "brushed" pattern on a walled tray at 128² must conserve ink volume & stay quiescent
      await m.runRecipe([
        { type: 'config', patch: { simRes: 64, inkRes: 128, bcX: 'walled', bcY: 'walled', numDrops: 30 } },
        { type: 'preset', name: 'stone', keepBoundaries: true },
      ]);
      const baseVol = (await m.getMetrics()).totalInkVolume;
      const baseThick = await m.readField('thickness');
      await m.applyCombPattern('brushed', { mode: 'analytic' });
      const brushedMetrics = await m.getMetrics();
      const brushedThick = await m.readField('thickness');
      let diffSum = 0;
      for (let i = 0; i < brushedThick.length; i++) {
        diffSum += Math.abs(brushedThick[i] - baseThick[i]);
      }

      return {
        blankTiledPng,
        infMinU,
        infMaxU,
        infSeamJump,
        physMetrics,
        physMinU,
        physMaxU,
        physMaxLocalDip,
        physMaxAdjDiff,
        brushedRelVolErr: Math.abs(brushedMetrics.totalInkVolume - baseVol) / Math.max(baseVol, 1e-6),
        brushedMeanDiff: diffSum / (128 * 128),
        brushedNanCount: brushedMetrics.nanCount,
        brushedMaxSpeed: brushedMetrics.maxSpeed,
        gpuErrors: m.getErrors().length,
      };
    });

    expect(consoleErrors).toEqual([]);
    expect(pageErrors).toEqual([]);
    expect(res.gpuErrors).toBe(0);

    // #1: Zero tile seam lines anywhere in exported 2x2 PNG on blank paper
    const decoded = decodePngRgba(res.blankTiledPng);
    expect(decoded.width).toBe(256);
    expect(decoded.height).toBe(256);
    const refIdx = (64 * 256 + 64) * 4;
    const refR = decoded.rgba[refIdx];
    const refG = decoded.rgba[refIdx + 1];
    const refB = decoded.rgba[refIdx + 2];
    let maxBlankDiff = 0;
    for (let i = 0; i < decoded.rgba.length; i += 4) {
      maxBlankDiff = Math.max(
        maxBlankDiff,
        Math.abs(decoded.rgba[i] - refR),
        Math.abs(decoded.rgba[i + 1] - refG),
        Math.abs(decoded.rgba[i + 2] - refB),
      );
    }
    expect(maxBlankDiff).toBeLessThanOrEqual(1);

    // #6: Uniform hybrid wake across periodic seam for infinite stroke
    expect(res.infMaxU).toBeGreaterThan(0.3);
    expect(res.infSeamJump / res.infMaxU).toBeLessThan(0.05);
    expect((res.infMaxU - res.infMinU) / res.infMaxU).toBeLessThan(0.05);

    // #2: Continuous physical stroke along (0.1 -> 0.9) with no puff valleys or oscillation
    expect(res.physMetrics.nanCount).toBe(0);
    expect(res.physMetrics.maxDivergence).toBeLessThanOrEqual(
      defaultMaxDivergenceLimit(128, res.physMetrics.maxSpeed),
    );
    expect(res.physMinU).toBeGreaterThan(0.12);
    expect(res.physMaxU).toBeGreaterThan(0.8);
    expect(res.physMaxLocalDip / Math.max(res.physMaxU, 1e-6)).toBeLessThan(0.03);
    expect(res.physMaxAdjDiff / Math.max(res.physMaxU, 1e-6)).toBeLessThan(0.1);

    // #8: Walled brushed pass conserves volume & keeps fluid quiescent (AABB culling bounded deterministically in combMath.test.ts)
    expect(res.brushedNanCount).toBe(0);
    expect(res.brushedMaxSpeed).toBe(0);
    expect(res.brushedRelVolErr).toBeLessThan(0.015);
    expect(res.brushedMeanDiff).toBeGreaterThan(0.015);
  });

  it('PR #5 regressions: key repeat guard, SVG pre-validation, scoped undo, and atomic rollback on failed recipe import', async () => {
    const res = await page.evaluate(async () => {
      const m = window.__marbling!;
      await m.runRecipe([
        {
          type: 'config',
          patch: {
            simRes: 64,
            inkRes: 128,
            numDrops: 25,
            bcX: 'walled',
            bcY: 'walled',
            combTines: 8,
            viscosity: 0,
            paperColor: '#f4efe6',
          },
        },
        { type: 'preset', name: 'stone', keepBoundaries: true },
      ]);
      m.pause();

      // #7: Rejected SVG (> 512 strokes in one group) must NOT push an empty undo snapshot
      const lines = Array.from(
        { length: 600 },
        (_, i) => `<line x1="5" y1="${(i % 90) + 5}" x2="95" y2="${(i % 90) + 5}" />`,
      ).join('');
      const oversizedSvg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"><g>${lines}</g></svg>`;
      let svgRejected = false;
      try {
        await m.importSvgPattern(oversizedSvg);
      } catch {
        svgRejected = true;
      }
      const depthAfterRejectedSvg = m.getUndoDepth();

      // Baseline Stone before comb
      const thickBaseline = await m.readField('thickness');

      // Apply bouquet (pushes 1 'canvas' undo snapshot)
      await m.applyCombPattern('bouquet', { mode: 'analytic' });
      const thickAfterBouquet = await m.readField('thickness');
      const recipeAfterBouquet = JSON.stringify(m.exportRecipe());

      // #3: Holding D or R (repeat: true) must NOT fire actions or overwrite undo history
      for (let i = 0; i < 20; i++) {
        window.dispatchEvent(new KeyboardEvent('keydown', { key: 'd', repeat: true, bubbles: true }));
      }
      for (let i = 0; i < 5; i++) {
        window.dispatchEvent(new KeyboardEvent('keydown', { key: 'r', repeat: true, bubbles: true }));
      }
      await new Promise<void>((resolve) => requestAnimationFrame(() => resolve()));
      const metricsAfterRepeats = await m.getMetrics();
      const thickAfterRepeats = await m.readField('thickness');
      const depthAfterRepeats = m.getUndoDepth();
      const recipeAfterRepeats = JSON.stringify(m.exportRecipe());
      let repeatDiff = 0;
      for (let i = 0; i < thickAfterBouquet.length; i++) {
        repeatDiff = Math.max(repeatDiff, Math.abs(thickAfterRepeats[i] - thickAfterBouquet[i]));
      }

      // #5: Change unrelated settings after bouquet, then undo -> ink reverts, settings stay intact!
      await m.setConfig({ combTines: 14, viscosity: 0.0025, paperColor: '#1a2b3c' });
      const undoneCanvas = await m.undo();
      const cfgAfterCanvasUndo = m.getConfig();
      const thickAfterCanvasUndo = await m.readField('thickness');
      let canvasUndoDiff = 0;
      for (let i = 0; i < thickBaseline.length; i++) {
        canvasUndoDiff = Math.max(canvasUndoDiff, Math.abs(thickAfterCanvasUndo[i] - thickBaseline[i]));
      }
      const keptRecipeJson = JSON.stringify(m.exportRecipe());

      // Replaying keptRecipeJson must retain those post-undo settings
      await m.importRecipeJson(keptRecipeJson);
      const cfgAfterKeptReplay = m.getConfig();

      // Palette undo DOES revert paperColor/pigments while keeping combTines
      const colorBeforeRefresh = m.getConfig().pigments[0].color;
      await m.refreshColors('marbling');
      const undonePalette = await m.undo();
      const cfgAfterPaletteUndo = m.getConfig();

      // Preset undo DOES revert preset/BCs/paperColor while keeping combTines
      await m.setConfig({ preset: 'vortex-pair' });
      await m.setConfig({ combTines: 16 });
      const undonePreset = await m.undo();
      const cfgAfterPresetUndo = m.getConfig();

      // #4: Failed recipe import (clear-ink + 9 obstacles, AND mid-recipe simRes resize + 9 obstacles)
      // must roll back artwork, obstacles, resolution, recipe log, and undo history atomically!
      await m.runRecipe([
        { type: 'config', patch: { simRes: 64, inkRes: 128, bcX: 'walled', bcY: 'walled', numDrops: 25 } },
        { type: 'preset', name: 'stone', keepBoundaries: true },
        { type: 'add-obstacle', obstacle: { shape: 'circle', x: 0.5, y: 0.5, radius: 0.08 } },
      ]);
      const thickBeforeComb = await m.readField('thickness');
      await m.applyCombPattern('dovetail', { mode: 'analytic' });
      const thickBeforeBadImport = await m.readField('thickness');
      const obstaclesBeforeBadImport = m.getObstacles();
      const recipeBeforeBadImport = JSON.stringify(m.exportRecipe());
      const depthBeforeBadImport = m.getUndoDepth();

      const nineObstacles = Array.from({ length: 9 }, (_, i) => ({
        type: 'add-obstacle' as const,
        obstacle: {
          shape: 'circle' as const,
          x: 0.15 + (i % 3) * 0.3,
          y: 0.2 + Math.floor(i / 3) * 0.3,
          radius: 0.04,
        },
      }));

      let errSameRes = '';
      try {
        await m.importRecipeJson(JSON.stringify([{ type: 'clear-ink' }, ...nineObstacles]));
      } catch (e) {
        errSameRes = e instanceof Error ? e.message : String(e);
      }
      const thickAfterBadSameRes = await m.readField('thickness');
      const depthAfterBadSameRes = m.getUndoDepth();
      const obstaclesAfterBadSameRes = m.getObstacles();
      const recipeAfterBadSameRes = JSON.stringify(m.exportRecipe());
      let sameResDiff = 0;
      for (let i = 0; i < thickBeforeBadImport.length; i++) {
        sameResDiff = Math.max(sameResDiff, Math.abs(thickAfterBadSameRes[i] - thickBeforeBadImport[i]));
      }

      let errResize = '';
      try {
        await m.importRecipeJson(
          JSON.stringify([
            { type: 'config', patch: { simRes: 128 } },
            { type: 'clear-ink' },
            ...nineObstacles,
          ]),
        );
      } catch (e) {
        errResize = e instanceof Error ? e.message : String(e);
      }
      const cfgAfterBadResize = m.getConfig();
      const thickAfterBadResize = await m.readField('thickness');
      const depthAfterBadResize = m.getUndoDepth();
      let resizeDiff = 0;
      for (let i = 0; i < thickBeforeBadImport.length; i++) {
        resizeDiff = Math.max(resizeDiff, Math.abs(thickAfterBadResize[i] - thickBeforeBadImport[i]));
      }

      // Prior undo stack must still work cleanly after both failed imports!
      const undoStillWorks = await m.undo();
      const thickAfterSurvivingUndo = await m.readField('thickness');
      let survivingUndoDiff = 0;
      for (let i = 0; i < thickBeforeComb.length; i++) {
        survivingUndoDiff = Math.max(
          survivingUndoDiff,
          Math.abs(thickAfterSurvivingUndo[i] - thickBeforeComb[i]),
        );
      }

      // Scoped undo with kept inflowSpeed change on inflow domain must reproject cleanly (no inlet divergence spike)
      await m.runRecipe([
        { type: 'config', patch: { simRes: 64, inkRes: 128 } },
        { type: 'preset', name: 'channel-obstacle' },
      ]);
      await m.applyOp({ type: 'splat-dye', x: 0.3, y: 0.5, radius: 0.05, pigment: 0, thickness: 1.0 });
      const viscPigments = m.getConfig().pigments;
      viscPigments[0].viscosity = 1.75;
      await m.setConfig({ inflowSpeed: 2.0, pigments: viscPigments });
      await m.undo();
      const inflowUndoMetrics = await m.getMetrics();
      const uAfterInflowUndo = await m.readField('u');
      const inflowUndoRecipe = JSON.stringify(m.exportRecipe());
      await m.importRecipeJson(inflowUndoRecipe);
      const cfgAfterInflowReplay = m.getConfig();
      const uAfterInflowReplay = await m.readField('u');
      let maxInflowReplayUDiff = 0;
      for (let i = 0; i < uAfterInflowUndo.length; i++) {
        maxInflowReplayUDiff = Math.max(
          maxInflowReplayUDiff,
          Math.abs(uAfterInflowReplay[i] - uAfterInflowUndo[i]),
        );
      }

      // Large-radius overlapping strokes (> RK_EVAL_MARGIN Stage-1 half-step) must stay accurate & conserve volume
      await m.runRecipe([
        { type: 'config', patch: { simRes: 64, inkRes: 128, bcX: 'walled', bcY: 'walled', numDrops: 25 } },
        { type: 'preset', name: 'stone', keepBoundaries: true },
      ]);
      const overlapBaseVol = (await m.getMetrics()).totalInkVolume;
      const overlapPass: CombPass = {
        strokes: [
          ...Array.from({ length: 14 }, (_, k) => ({
            points: [
              [0.1, 0.35 + k * 0.02],
              [0.9, 0.35 + k * 0.02],
            ] as [number, number][],
            radius: 0.2,
          })),
          {
            points: [
              [0.32, 0.1],
              [0.32, 0.9],
            ],
            radius: 0.015,
          },
        ],
      };
      await m.applyCombPass(overlapPass, 'analytic');
      const overlapMetrics = await m.getMetrics();

      return {
        svgRejected,
        depthAfterRejectedSvg,
        depthAfterRepeats,
        repeatMaxSpeed: metricsAfterRepeats.maxSpeed,
        repeatDiff,
        recipeUnchangedOnRepeat: recipeAfterRepeats === recipeAfterBouquet,
        undoneCanvas,
        canvasUndoDiff,
        cfgAfterCanvasUndo: {
          combTines: cfgAfterCanvasUndo.combTines,
          viscosity: cfgAfterCanvasUndo.viscosity,
          paperColor: cfgAfterCanvasUndo.paperColor,
        },
        cfgAfterKeptReplay: {
          combTines: cfgAfterKeptReplay.combTines,
          viscosity: cfgAfterKeptReplay.viscosity,
          paperColor: cfgAfterKeptReplay.paperColor,
        },
        undonePalette,
        paletteRestoredColor: cfgAfterPaletteUndo.pigments[0].color === colorBeforeRefresh,
        paletteKeptTines: cfgAfterPaletteUndo.combTines,
        undonePreset,
        presetAfterUndo: cfgAfterPresetUndo.preset,
        bcAfterPresetUndo: `${cfgAfterPresetUndo.bcX}/${cfgAfterPresetUndo.bcY}`,
        presetKeptTines: cfgAfterPresetUndo.combTines,
        errSameRes,
        sameResDiff,
        depthBeforeBadImport,
        depthAfterBadSameRes,
        obstaclesSameCount: obstaclesAfterBadSameRes.length === obstaclesBeforeBadImport.length,
        recipeSameAfterBadImport: recipeAfterBadSameRes === recipeBeforeBadImport,
        errResize,
        simResAfterBadResize: cfgAfterBadResize.simRes,
        inkResAfterBadResize: cfgAfterBadResize.inkRes,
        resizeDiff,
        depthAfterBadResize,
        undoStillWorks,
        survivingUndoDiff,
        inflowUndoMaxDiv: inflowUndoMetrics.maxDivergence,
        inflowUndoMaxSpeed: inflowUndoMetrics.maxSpeed,
        inflowUndoNanCount: inflowUndoMetrics.nanCount,
        maxInflowReplayUDiff,
        replayedPigmentViscosity: cfgAfterInflowReplay.pigments[0].viscosity,
        replayedInflowSpeed: cfgAfterInflowReplay.inflowSpeed,
        overlapRelVolErr:
          Math.abs(overlapMetrics.totalInkVolume - overlapBaseVol) / Math.max(overlapBaseVol, 1e-6),
        overlapNanCount: overlapMetrics.nanCount,
        gpuErrors: m.getErrors().length,
      };
    });

    expect(consoleErrors).toEqual([]);
    expect(pageErrors).toEqual([]);
    expect(res.gpuErrors).toBe(0);

    // #7: Rejected SVG leaves undo depth untouched
    expect(res.svgRejected).toBe(true);
    expect(res.depthAfterRejectedSvg).toBe(0);

    // #3: Key repeat on D/R ignored completely
    expect(res.depthAfterRepeats).toBe(1);
    expect(res.repeatMaxSpeed).toBe(0);
    expect(res.repeatDiff).toBe(0);
    expect(res.recipeUnchangedOnRepeat).toBe(true);

    // #5: Scoped undo preserves unrelated settings across canvas/palette/preset undos
    expect(res.undoneCanvas).toBe(true);
    expect(res.canvasUndoDiff).toBe(0);
    expect(res.cfgAfterCanvasUndo).toEqual({
      combTines: 14,
      viscosity: 0.0025,
      paperColor: '#1a2b3c',
    });
    expect(res.cfgAfterKeptReplay).toEqual({
      combTines: 14,
      viscosity: 0.0025,
      paperColor: '#1a2b3c',
    });
    expect(res.undonePalette).toBe(true);
    expect(res.paletteRestoredColor).toBe(true);
    expect(res.paletteKeptTines).toBe(14);
    expect(res.undonePreset).toBe(true);
    expect(res.presetAfterUndo).toBe('stone');
    expect(res.bcAfterPresetUndo).toBe('walled/walled');
    expect(res.presetKeptTines).toBe(16);

    // #4: Atomic rollback on failed recipe import (same-res & mid-recipe resize) preserves artwork & undo
    expect(res.errSameRes).toMatch(/Too many obstacles/i);
    expect(res.sameResDiff).toBe(0);
    expect(res.depthBeforeBadImport).toBe(1);
    expect(res.depthAfterBadSameRes).toBe(1);
    expect(res.obstaclesSameCount).toBe(true);
    expect(res.recipeSameAfterBadImport).toBe(true);
    expect(res.errResize).toMatch(/Too many obstacles/i);
    expect(res.simResAfterBadResize).toBe(64);
    expect(res.inkResAfterBadResize).toBe(128);
    expect(res.resizeDiff).toBe(0);
    expect(res.depthAfterBadResize).toBe(1);
    expect(res.undoStillWorks).toBe(true);
    expect(res.survivingUndoDiff).toBe(0);

    // Subagent-found regressions: inflowSpeed scoped undo reprojection, pigment viscosity diff, & Stage-1 exactness
    expect(res.inflowUndoNanCount).toBe(0);
    expect(res.inflowUndoMaxDiv).toBeLessThanOrEqual(
      defaultMaxDivergenceLimit(64, res.inflowUndoMaxSpeed),
    );
    expect(res.maxInflowReplayUDiff).toBeLessThan(1e-5);
    expect(res.replayedInflowSpeed).toBe(2.0);
    expect(res.replayedPigmentViscosity).toBe(1.75);
    expect(res.overlapNanCount).toBe(0);
    expect(res.overlapRelVolErr).toBeLessThan(0.015);
  });

  it('produces continuous anti-aliased tendrils with zero detached pigment dots on diagonal finite and periodic infinite analytic comb strokes', async () => {
    const res = await page.evaluate(async () => {
      const m = window.__marbling!;
      const countComponentsAndReach = (
        thick: number[],
        inkRes: number,
        dropX: number,
        dropY: number,
        threshold: number,
      ) => {
        const mask = new Uint8Array(inkRes * inkRes);
        let maxDist = 0;
        let activePixels = 0;
        for (let j = 0; j < inkRes; j++) {
          for (let i = 0; i < inkRes; i++) {
            const h = thick[(j * inkRes + i) * 8];
            if (h > threshold) {
              mask[j * inkRes + i] = 1;
              activePixels++;
              const d = Math.hypot((i + 0.5) / inkRes - dropX, (j + 0.5) / inkRes - dropY);
              if (d > maxDist) maxDist = d;
            }
          }
        }
        const vis = new Uint8Array(inkRes * inkRes);
        let components = 0;
        let smallIslands = 0;
        const stack: number[] = [];
        for (let idx = 0; idx < mask.length; idx++) {
          if (!mask[idx] || vis[idx]) continue;
          components++;
          let size = 0;
          vis[idx] = 1;
          stack.push(idx);
          while (stack.length > 0) {
            const cur = stack.pop()!;
            size++;
            const x = cur % inkRes;
            const y = (cur - x) / inkRes;
            for (let oy = -1; oy <= 1; oy++) {
              const ny = y + oy;
              if (ny < 0 || ny >= inkRes) continue;
              for (let ox = -1; ox <= 1; ox++) {
                const nx = x + ox;
                if (nx < 0 || nx >= inkRes) continue;
                const nIdx = ny * inkRes + nx;
                if (mask[nIdx] && !vis[nIdx]) {
                  vis[nIdx] = 1;
                  stack.push(nIdx);
                }
              }
            }
          }
          if (size <= 8) smallIslands++;
        }
        return { components, smallIslands, maxDist, activePixels };
      };

      // 1. Diagonal multi-tine finite comb stroke across a single walled drop at 256² inkRes
      await m.runRecipe([
        {
          type: 'config',
          patch: {
            simRes: 64,
            inkRes: 256,
            bcX: 'walled',
            bcY: 'walled',
            surfacePressure: 0,
            dropMode: 'analytic',
            combMode: 'analytic',
          },
        },
        { type: 'preset', name: 'stone', keepBoundaries: true },
        { type: 'clear-ink' },
        { type: 'drop', x: 0.55, y: 0.45, radius: 0.065, pigment: 0, thickness: 0.7, mode: 'analytic' },
      ]);
      const baseVolDiag = (await m.getMetrics()).totalInkVolume;
      await m.applyCombPass(
        {
          strokes: [
            { points: [[0.85, 0.15], [0.22, 0.78]], radius: 0.012 },
            { points: [[0.91, 0.21], [0.28, 0.84]], radius: 0.012 },
          ],
        },
        'analytic',
      );
      const diagMetrics = await m.getMetrics();
      const diagThick = await m.readField('thickness');
      const diagConn = countComponentsAndReach(diagThick, 256, 0.55, 0.45, 0.02);

      // 2. Infinite periodic 1D stroke across a centered drop at 256² inkRes
      await m.runRecipe([
        {
          type: 'config',
          patch: {
            simRes: 64,
            inkRes: 256,
            bcX: 'periodic',
            bcY: 'periodic',
            surfacePressure: 0,
            dropMode: 'analytic',
            combMode: 'analytic',
          },
        },
        { type: 'preset', name: 'stone', keepBoundaries: true },
        { type: 'clear-ink' },
        { type: 'drop', x: 0.4, y: 0.5, radius: 0.065, pigment: 0, thickness: 0.7, mode: 'analytic' },
      ]);
      const baseVolInf = (await m.getMetrics()).totalInkVolume;
      await m.applyCombPass(
        {
          strokes: [{ points: [[0.0, 0.5], [1.0, 0.5]], radius: 0.014, infinite: true }],
        },
        'analytic',
      );
      const infMetrics = await m.getMetrics();
      const infThick = await m.readField('thickness');
      const infConn = countComponentsAndReach(infThick, 256, 0.4, 0.5, 0.02);

      return {
        diagConn,
        diagRelVolErr: Math.abs(diagMetrics.totalInkVolume - baseVolDiag) / Math.max(baseVolDiag, 1e-6),
        diagMaxSpeed: diagMetrics.maxSpeed,
        diagNanCount: diagMetrics.nanCount,
        infConn,
        infRelVolErr: Math.abs(infMetrics.totalInkVolume - baseVolInf) / Math.max(baseVolInf, 1e-6),
        infMaxSpeed: infMetrics.maxSpeed,
        infNanCount: infMetrics.nanCount,
        gpuErrors: m.getErrors().length,
      };
    });

    expect(consoleErrors).toEqual([]);
    expect(pageErrors).toEqual([]);
    expect(res.gpuErrors).toBe(0);

    // Diagonal finite comb stroke: stretched tendril with 1 connected component and 0 detached islands
    expect(res.diagNanCount).toBe(0);
    expect(res.diagMaxSpeed).toBe(0);
    expect(res.diagRelVolErr).toBeLessThan(0.015);
    expect(res.diagConn.maxDist).toBeGreaterThan(0.095);
    expect(res.diagConn.components).toBe(1);
    expect(res.diagConn.smallIslands).toBe(0);

    // Periodic infinite-line comb stroke: stretched tendril with 1 connected component and 0 detached islands
    expect(res.infNanCount).toBe(0);
    expect(res.infMaxSpeed).toBe(0);
    expect(res.infRelVolErr).toBeLessThan(0.015);
    expect(res.infConn.maxDist).toBeGreaterThan(0.095);
    expect(res.infConn.components).toBe(1);
    expect(res.infConn.smallIslands).toBe(0);
  });

  it('prevents cumulative blur in still/quiesced baths and bounds moving-bath softening across 10 back-and-forth analytic comb passes', async () => {
    const res = await page.evaluate(async () => {
      const m = window.__marbling!;
      const measureDrop = (thick: number[], inkRes: number, dropX: number, dropY: number) => {
        let partlyInked = 0;
        let reach = 0;
        for (let j = 0; j < inkRes; j++) {
          for (let i = 0; i < inkRes; i++) {
            const h = thick[(j * inkRes + i) * 8];
            if (h > 0.05 && h < 0.65) partlyInked++;
            if (h > 0.02) {
              const d = Math.hypot((i + 0.5) / inkRes - dropX, (j + 0.5) / inkRes - dropY);
              if (d > reach) reach = d;
            }
          }
        }
        return { partlyInked, reach };
      };
      const maxAbsDiff = (a: number[], b: number[]) => {
        let d = 0;
        for (let i = 0; i < a.length; i++) d = Math.max(d, Math.abs(a[i] - b[i]));
        return d;
      };

      const fwd: CombPass = { strokes: [{ points: [[0.1, 0.5], [0.9, 0.5]], radius: 0.03 }] };
      const rev: CombPass = { strokes: [{ points: [[0.9, 0.5], [0.1, 0.5]], radius: 0.03 }] };

      // 1. Still bath (10 alternating passes, exercising 4-pass finite chain rebasing cleanly)
      await m.runRecipe([
        {
          type: 'config',
          patch: {
            simRes: 64,
            inkRes: 256,
            bcX: 'walled',
            bcY: 'walled',
            surfacePressure: 0,
            dropMode: 'analytic',
            combMode: 'analytic',
            advectionMode: 'lfm',
          },
        },
        { type: 'preset', name: 'stone', keepBoundaries: true },
        { type: 'clear-ink' },
        { type: 'drop', x: 0.35, y: 0.5, radius: 0.065, pigment: 0, thickness: 0.7, mode: 'analytic' },
      ]);
      const baseVol = (await m.getMetrics()).totalInkVolume;
      const baseThick = await m.readField('thickness');
      const before = measureDrop(baseThick, 256, 0.35, 0.5);

      for (let pair = 0; pair < 5; pair++) {
        await m.applyCombPass(fwd, 'analytic');
        await m.applyCombPass(rev, 'analytic');
      }

      const afterMetrics = await m.getMetrics();
      const afterThick = await m.readField('thickness');
      const after = measureDrop(afterThick, 256, 0.35, 0.5);
      let absDiffSum = 0;
      for (let i = 0; i < afterThick.length; i++) {
        absDiffSum += Math.abs(afterThick[i] - baseThick[i]);
      }

      // 2. Actively moving bath (tiny corner stir + 1 fluid step after each of 10 combs)
      await m.runRecipe([
        { type: 'preset', name: 'stone', keepBoundaries: true },
        { type: 'clear-ink' },
        { type: 'drop', x: 0.35, y: 0.5, radius: 0.065, pigment: 0, thickness: 0.7, mode: 'analytic' },
      ]);
      await m.applyOp({ type: 'stir', x0: 0.9, y0: 0.9, x1: 0.93, y1: 0.9, radius: 0.04, strength: 0.05 });
      for (let pair = 0; pair < 5; pair++) {
        await m.applyCombPass(fwd, 'analytic');
        await m.step(1);
        await m.applyCombPass(rev, 'analytic');
        await m.step(1);
      }
      const movingMetrics = await m.getMetrics();
      const movingAfter = measureDrop(await m.readField('thickness'), 256, 0.35, 0.5);

      // 3. Damping quiescence recovery: after a stir damps out (< 1e-5 bound), still-bath chaining resumes
      await m.runRecipe([
        {
          type: 'config',
          patch: {
            simRes: 64,
            inkRes: 128,
            bcX: 'walled',
            bcY: 'walled',
            damping: 60.0,
            buoyancy: 0,
            shearJetStrength: 0,
            inkDiffusion: 0,
          },
        },
        { type: 'preset', name: 'stone', keepBoundaries: true },
        { type: 'clear-ink' },
        { type: 'drop', x: 0.35, y: 0.5, radius: 0.065, pigment: 0, thickness: 0.7, mode: 'analytic' },
      ]);
      const quiescedBefore = measureDrop(await m.readField('thickness'), 128, 0.35, 0.5);
      await m.applyOp({ type: 'stir', x0: 0.9, y0: 0.9, x1: 0.93, y1: 0.9, radius: 0.04, strength: 0.05 });
      await m.step(12); // 0.2 sim-s * damping 60.0 => 0.4 * exp(-12) ≈ 2.4e-6 < 1e-5 -> snaps to exact zero
      const quiescedSpeed = (await m.getMetrics()).maxSpeed;
      const quiescedBase = await m.readField('thickness');
      await m.applyCombPass(fwd, 'analytic');
      await m.step(3);
      await m.applyCombPass(rev, 'analytic');
      const quiescedAfterThick = await m.readField('thickness');
      const quiescedAfter = measureDrop(quiescedAfterThick, 128, 0.35, 0.5);
      let quiescedDiffSum = 0;
      for (let i = 0; i < quiescedAfterThick.length; i++) {
        quiescedDiffSum += Math.abs(quiescedAfterThick[i] - quiescedBase[i]);
      }
      const quiescedRecipe = JSON.stringify(m.exportRecipe());
      await m.importRecipeJson(quiescedRecipe);
      const quiescedReplayDiff = maxAbsDiff(quiescedAfterThick, await m.readField('thickness'));

      return {
        before,
        after,
        meanAbsDiff: absDiffSum / (256 * 256),
        relVolErr: Math.abs(afterMetrics.totalInkVolume - baseVol) / Math.max(baseVol, 1e-6),
        nanCount: afterMetrics.nanCount,
        movingAfter,
        movingRelVolErr: Math.abs(movingMetrics.totalInkVolume - baseVol) / Math.max(baseVol, 1e-6),
        movingNanCount: movingMetrics.nanCount,
        quiescedBefore,
        quiescedSpeed,
        quiescedAfter,
        quiescedMeanDiff: quiescedDiffSum / (128 * 128),
        quiescedReplayDiff,
        gpuErrors: m.getErrors().length,
      };
    });

    expect(consoleErrors).toEqual([]);
    expect(pageErrors).toEqual([]);
    expect(res.gpuErrors).toBe(0);
    expect(res.nanCount).toBe(0);
    expect(res.relVolErr).toBeLessThan(0.01);
    // Deferred comb chain cancels forward+reverse in float32: zero cumulative softening or reach inflation
    expect(res.after.partlyInked).toBeLessThanOrEqual(res.before.partlyInked + 15);
    expect(Math.abs(res.after.reach - res.before.reach)).toBeLessThan(0.008);
    expect(res.meanAbsDiff).toBeLessThan(0.005);
    // Moving-bath softening is substantially bounded by the 0.20r core pre-filter (down from +230 to ~+160)
    expect(res.movingNanCount).toBe(0);
    expect(res.movingRelVolErr).toBeLessThan(0.015);
    expect(res.movingAfter.partlyInked).toBeLessThanOrEqual(res.before.partlyInked + 185);
    // Once damping extinguishes residual velocity, still-bath chaining recovers deterministically
    expect(res.quiescedSpeed).toBe(0);
    expect(res.quiescedAfter.partlyInked).toBeLessThanOrEqual(res.quiescedBefore.partlyInked + 15);
    expect(res.quiescedMeanDiff).toBeLessThan(0.005);
    expect(res.quiescedReplayDiff).toBeLessThan(1e-5);
  });

  it('maintains continuous tendrils across thin angled strokes and matches periodic 1D vs walled finite reach', async () => {
    const res = await page.evaluate(async () => {
      const m = window.__marbling!;
      const analyze = (thick: number[], inkRes: number, dropX: number, dropY: number) => {
        const countAt = (threshold: number) => {
          const mask = new Uint8Array(inkRes * inkRes);
          let maxDist = 0;
          for (let j = 0; j < inkRes; j++) {
            for (let i = 0; i < inkRes; i++) {
              if (thick[(j * inkRes + i) * 8] > threshold) {
                mask[j * inkRes + i] = 1;
                const d = Math.hypot((i + 0.5) / inkRes - dropX, (j + 0.5) / inkRes - dropY);
                if (d > maxDist) maxDist = d;
              }
            }
          }
          const vis = new Uint8Array(inkRes * inkRes);
          const compSizes: number[] = [];
          const compMaxH: number[] = [];
          const stack: number[] = [];
          for (let idx = 0; idx < mask.length; idx++) {
            if (!mask[idx] || vis[idx]) continue;
            let size = 0;
            let peakH = 0;
            vis[idx] = 1;
            stack.push(idx);
            while (stack.length > 0) {
              const cur = stack.pop()!;
              size++;
              const h = thick[cur * 8];
              if (h > peakH) peakH = h;
              const x = cur % inkRes;
              const y = (cur - x) / inkRes;
              for (let oy = -1; oy <= 1; oy++) {
                const ny = y + oy;
                if (ny < 0 || ny >= inkRes) continue;
                for (let ox = -1; ox <= 1; ox++) {
                  const nx = x + ox;
                  if (nx < 0 || nx >= inkRes) continue;
                  const nIdx = ny * inkRes + nx;
                  if (mask[nIdx] && !vis[nIdx]) {
                    vis[nIdx] = 1;
                    stack.push(nIdx);
                  }
                }
              }
            }
            compSizes.push(size);
            compMaxH.push(peakH);
          }
          let maxDetachedH = 0;
          let mainIdx = 0;
          for (let k = 1; k < compSizes.length; k++) {
            if (compSizes[k] > compSizes[mainIdx]) mainIdx = k;
          }
          for (let k = 0; k < compMaxH.length; k++) {
            if (k !== mainIdx && compMaxH[k] > maxDetachedH) maxDetachedH = compMaxH[k];
          }
          return { components: compSizes.length, maxDist, maxDetachedH };
        };
        return { at04: countAt(0.04), at01: countAt(0.01) };
      };

      const cases: Array<{ angleDeg: number; radius: number; checkMoving?: boolean }> = [
        { angleDeg: 15, radius: 0.008 },
        { angleDeg: 25, radius: 0.012 },
        { angleDeg: 30, radius: 0.008, checkMoving: true },
        { angleDeg: 30, radius: 0.012, checkMoving: true },
        { angleDeg: 45, radius: 0.008 },
        { angleDeg: 55, radius: 0.012 },
        { angleDeg: 15, radius: 0.03, checkMoving: true },
      ];
      const sweepResults: Array<{
        label: string;
        componentsAt04: number;
        maxDetachedH: number;
        maxDist: number;
      }> = [];

      await m.runRecipe([
        {
          type: 'config',
          patch: {
            simRes: 64,
            inkRes: 256,
            bcX: 'walled',
            bcY: 'walled',
            surfacePressure: 0,
            dropMode: 'analytic',
            combMode: 'analytic',
          },
        },
        { type: 'preset', name: 'stone', keepBoundaries: true },
      ]);

      for (const c of cases) {
        const rad = (c.angleDeg * Math.PI) / 180;
        const dx = Math.cos(rad) * 0.36;
        const dy = Math.sin(rad) * 0.36;
        await m.runRecipe([
          { type: 'clear-ink' },
          { type: 'drop', x: 0.5, y: 0.5, radius: 0.065, pigment: 0, thickness: 0.7, mode: 'analytic' },
          {
            type: 'comb-pass',
            mode: 'analytic',
            pass: {
              strokes: [{ points: [[0.5 - dx, 0.5 - dy], [0.5 + dx, 0.5 + dy]], radius: c.radius }],
            },
          },
        ]);
        const thick = await m.readField('thickness');
        const stats = analyze(thick, 256, 0.5, 0.5);
        sweepResults.push({
          label: `${c.angleDeg}deg/r=${c.radius}`,
          componentsAt04: stats.at04.components,
          maxDetachedH: stats.at01.maxDetachedH,
          maxDist: stats.at04.maxDist,
        });
        if (c.checkMoving) {
          await m.applyOp({ type: 'stir', x0: 0.9, y0: 0.9, x1: 0.93, y1: 0.9, radius: 0.04, strength: 0.05 });
          await m.step(1);
          const mStats = analyze(await m.readField('thickness'), 256, 0.5, 0.5);
          sweepResults.push({
            label: `${c.angleDeg}deg/r=${c.radius} (moving)`,
            componentsAt04: mStats.at04.components,
            maxDetachedH: mStats.at01.maxDetachedH,
            maxDist: mStats.at04.maxDist,
          });
        }
      }

      // Compare periodic 1D infinite stroke vs walled finite stroke at identical radius r = 0.014
      await m.runRecipe([
        { type: 'config', patch: { bcX: 'walled', bcY: 'walled' } },
        { type: 'clear-ink' },
        { type: 'drop', x: 0.4, y: 0.5, radius: 0.065, pigment: 0, thickness: 0.7, mode: 'analytic' },
        {
          type: 'comb-pass',
          mode: 'analytic',
          pass: { strokes: [{ points: [[0.05, 0.5], [0.95, 0.5]], radius: 0.014 }] },
        },
      ]);
      const finiteReach = analyze(await m.readField('thickness'), 256, 0.4, 0.5).at04.maxDist;

      await m.runRecipe([
        { type: 'config', patch: { bcX: 'periodic', bcY: 'periodic' } },
        { type: 'clear-ink' },
        { type: 'drop', x: 0.4, y: 0.5, radius: 0.065, pigment: 0, thickness: 0.7, mode: 'analytic' },
        {
          type: 'comb-pass',
          mode: 'analytic',
          pass: { strokes: [{ points: [[0.0, 0.5], [1.0, 0.5]], radius: 0.014, infinite: true }] },
        },
      ]);
      const infReach = analyze(await m.readField('thickness'), 256, 0.4, 0.5).at04.maxDist;

      return {
        sweepResults,
        finiteReach,
        infReach,
        gpuErrors: m.getErrors().length,
      };
    });

    expect(consoleErrors).toEqual([]);
    expect(pageErrors).toEqual([]);
    expect(res.gpuErrors).toBe(0);
    for (const s of res.sweepResults) {
      expect(s.componentsAt04, `${s.label} connected component at h>0.04`).toBe(1);
      expect(s.maxDetachedH, `${s.label} max detached tip speck thickness`).toBeLessThan(0.04);
      expect(s.maxDist, `${s.label} tendril stretched beyond drop radius`).toBeGreaterThan(0.085);
    }
    const reachDiffRel = Math.abs(res.infReach - res.finiteReach) / Math.max(res.finiteReach, 1e-6);
    expect(reachDiffRel).toBeLessThan(0.1);
  });

  it('commits and invalidates the deferred comb chain cleanly across drops, splats, fluid steps, undo, BC switches, and >12-pass auto-bakes', async () => {
    const res = await page.evaluate(async () => {
      const m = window.__marbling!;
      const maxAbsDiff = (a: number[], b: number[]) => {
        let d = 0;
        for (let i = 0; i < a.length; i++) d = Math.max(d, Math.abs(a[i] - b[i]));
        return d;
      };

      const passH: CombPass = { strokes: [{ points: [[0.1, 0.5], [0.9, 0.5]], radius: 0.018 }] };
      const passV: CombPass = { strokes: [{ points: [[0.5, 0.1], [0.5, 0.9]], radius: 0.018 }] };

      // 1. comb1 -> undo -> comb2 must NOT ghost comb1 back from a stale chain
      await m.runRecipe([
        {
          type: 'config',
          patch: { simRes: 64, inkRes: 128, bcX: 'walled', bcY: 'walled', surfacePressure: 0, dropMode: 'analytic' },
        },
        { type: 'preset', name: 'stone', keepBoundaries: true },
        { type: 'clear-ink' },
        { type: 'drop', x: 0.5, y: 0.5, radius: 0.08, pigment: 0, thickness: 0.7, mode: 'analytic' },
      ]);
      await m.applyCombPass(passH, 'analytic');
      await m.undo();
      await m.applyCombPass(passV, 'analytic');
      const afterUndoThenV = await m.readField('thickness');

      // Fresh reference with ONLY passV
      await m.runRecipe([
        { type: 'clear-ink' },
        { type: 'drop', x: 0.5, y: 0.5, radius: 0.08, pigment: 0, thickness: 0.7, mode: 'analytic' },
        { type: 'comb-pass', mode: 'analytic', pass: passV },
      ]);
      const refOnlyV = await m.readField('thickness');
      const undoGhostDiff = maxAbsDiff(afterUndoThenV, refOnlyV);

      // 2. comb1 -> drop -> comb2 must preserve comb1 + drop before applying comb2
      await m.runRecipe([
        { type: 'clear-ink' },
        { type: 'drop', x: 0.35, y: 0.5, radius: 0.07, pigment: 0, thickness: 0.7, mode: 'analytic' },
      ]);
      await m.applyCombPass(passH, 'analytic');
      const afterComb1 = await m.readField('thickness');
      await m.applyOp({
        type: 'drop',
        x: 0.65,
        y: 0.5,
        radius: 0.06,
        pigment: 1,
        thickness: 0.7,
        mode: 'analytic',
      });
      await m.applyCombPass(passV, 'analytic');
      const afterCombDropComb = await m.readField('thickness');
      let p0Sum = 0;
      let p1Sum = 0;
      for (let idx = 0; idx < 128 * 128; idx++) {
        p0Sum += afterCombDropComb[idx * 8];
        p1Sum += afterCombDropComb[idx * 8 + 1];
      }

      // 3. comb1 -> splat-dye -> comb2 commits comb1 before splatting pigment 2
      await m.applyOp({ type: 'splat-dye', x: 0.5, y: 0.5, radius: 0.06, pigment: 2, thickness: 0.6 });
      await m.applyCombPass(passH, 'analytic');
      const afterSplatComb = await m.readField('thickness');
      let p2Sum = 0;
      for (let idx = 0; idx < 128 * 128; idx++) {
        p2Sum += afterSplatComb[idx * 8 + 2];
      }

      // 4a. Still bath (unpaused Traditional Marbling): idle step(5) preserves the deferred comb chain
      // so forward + idle steps + reverse STILL cancels to identity with zero cumulative blur!
      await m.runRecipe([
        { type: 'config', patch: { advectionMode: 'lfm', bcX: 'walled', bcY: 'walled', buoyancy: 0, shearJetStrength: 0, inkDiffusion: 0 } },
        { type: 'clear-ink' },
        { type: 'drop', x: 0.35, y: 0.5, radius: 0.07, pigment: 0, thickness: 0.7, mode: 'analytic' },
      ]);
      const stillBase = await m.readField('thickness');
      const passHRev: CombPass = { strokes: [{ points: [[0.9, 0.5], [0.1, 0.5]], radius: 0.018 }] };
      await m.applyCombPass(passH, 'analytic');
      await m.step(5);
      await m.applyCombPass(passHRev, 'analytic');
      const afterStillIdleCancel = await m.readField('thickness');
      let stillIdleMeanDiff = 0;
      for (let i = 0; i < stillBase.length; i++) {
        stillIdleMeanDiff += Math.abs(afterStillIdleCancel[i] - stillBase[i]);
      }
      stillIdleMeanDiff /= 128 * 128;

      // 4b. Active fluid velocity (stir + LFM/SL step): commits comb1 before advecting (never snaps back!)
      await m.runRecipe([
        { type: 'config', patch: { advectionMode: 'lfm', bcX: 'walled', bcY: 'walled' } },
        { type: 'clear-ink' },
        { type: 'drop', x: 0.35, y: 0.5, radius: 0.07, pigment: 0, thickness: 0.7, mode: 'analytic' },
      ]);
      const preCombDrop = await m.readField('thickness');
      await m.applyCombPass(passH, 'analytic');
      const postCombDrop = await m.readField('thickness');
      // Gentle stir far away in corner makes velocity non-zero without disturbing the drop center much,
      // forcing full LFM/SL advection so any missing commitDeferredInk would immediately snap back to preCombDrop!
      await m.applyOp({ type: 'stir', x0: 0.85, y0: 0.85, x1: 0.88, y1: 0.85, radius: 0.04, strength: 0.15 });
      await m.step(3);
      const afterLfmActiveStep = await m.readField('thickness');
      const lfmDiffFromPost = maxAbsDiff(afterLfmActiveStep, postCombDrop);
      const lfmDiffFromPre = maxAbsDiff(afterLfmActiveStep, preCombDrop);
      const preVsPostComb = maxAbsDiff(preCombDrop, postCombDrop);

      // Same active-velocity check for Semi-Lagrangian step
      await m.setConfig({ advectionMode: 'semi-lagrangian' });
      await m.applyCombPass(passV, 'analytic');
      const postCombSl = await m.readField('thickness');
      await m.step(2);
      const afterSlActiveStep = await m.readField('thickness');
      const slDiffFromPost = maxAbsDiff(afterSlActiveStep, postCombSl);

      // 5. comb1 -> BC change -> comb2 + 14 consecutive passes (exceeding MAX_COMB_CHAIN_PASSES = 12) + recipe replay
      await m.runRecipe([
        { type: 'config', patch: { advectionMode: 'lfm', bcX: 'walled', bcY: 'walled', combMode: 'analytic' } },
        { type: 'clear-ink' },
        { type: 'drop', x: 0.5, y: 0.5, radius: 0.08, pigment: 0, thickness: 0.7, mode: 'analytic' },
      ]);
      await m.applyCombPass(passH, 'analytic');
      await m.setConfig({ bcX: 'periodic', bcY: 'periodic' });
      const baseChainVol = (await m.getMetrics()).totalInkVolume;
      for (let i = 0; i < 14; i++) {
        const y = 0.25 + (i % 7) * 0.08;
        const p: CombPass =
          i % 2 === 0
            ? { strokes: [{ points: [[0.15, y], [0.85, y]], radius: 0.014 }] }
            : { strokes: [{ points: [[0.85, y], [0.15, y]], radius: 0.014 }] };
        await m.applyCombPass(p, 'analytic');
      }
      const afterAutoBakeMetrics = await m.getMetrics();
      const afterAutoBakeThick = await m.readField('thickness');
      const recipeJson = JSON.stringify(m.exportRecipe());
      await m.importRecipeJson(recipeJson);
      const replayedAutoBakeThick = await m.readField('thickness');
      const autoBakeReplayDiff = maxAbsDiff(afterAutoBakeThick, replayedAutoBakeThick);

      // 6. Workflow switch (applyWorkflowUnlocked pushSnapshot) and timeline undo must preserve still-bath chaining
      await m.runRecipe([
        { type: 'config', patch: { simRes: 64, inkRes: 128, bcX: 'walled', bcY: 'walled', buoyancy: 0, shearJetStrength: 0, inkDiffusion: 0 } },
        { type: 'preset', name: 'stone', keepBoundaries: true },
        { type: 'clear-ink' },
        { type: 'drop', x: 0.35, y: 0.5, radius: 0.07, pigment: 0, thickness: 0.7, mode: 'analytic' },
      ]);
      const baseForUndoStill = await m.readField('thickness');
      await m.applyWorkflow('blank-bath');
      await m.undo();
      await m.applyCombPass(passH, 'analytic');
      await m.step(5);
      await m.applyCombPass(passHRev, 'analytic');
      const afterWorkflowUndoStill = await m.readField('thickness');
      let workflowUndoStillDiff = 0;
      for (let i = 0; i < baseForUndoStill.length; i++) {
        workflowUndoStillDiff += Math.abs(afterWorkflowUndoStill[i] - baseForUndoStill[i]);
      }
      workflowUndoStillDiff /= 128 * 128;

      // Timeline scrub + undo must also preserve still-bath velocityIdenticallyZero
      await m.runRecipe([
        { type: 'config', patch: { simRes: 64, inkRes: 128, bcX: 'walled', bcY: 'walled', buoyancy: 0, shearJetStrength: 0, inkDiffusion: 0 } },
        { type: 'preset', name: 'stone', keepBoundaries: true },
        { type: 'clear-ink' },
        { type: 'drop', x: 0.35, y: 0.5, radius: 0.07, pigment: 0, thickness: 0.7, mode: 'analytic' },
      ]);
      const baseForTimelineStill = await m.readField('thickness');
      await m.scrubTimeline(0);
      await m.undo();
      await m.applyCombPass(passH, 'analytic');
      await m.step(5);
      await m.applyCombPass(passHRev, 'analytic');
      const afterTimelineUndoStill = await m.readField('thickness');
      let timelineUndoStillDiff = 0;
      for (let i = 0; i < baseForTimelineStill.length; i++) {
        timelineUndoStillDiff += Math.abs(afterTimelineUndoStill[i] - baseForTimelineStill[i]);
      }
      timelineUndoStillDiff /= 128 * 128;

      // 7. Stroke-buffer capacity resize (> 128 strokes) during 8-band 1024² dispatch must bind new buffers
      //    (never stale/destroyed buffers after band 2 awaits onSubmittedWorkDone).
      //    Place 128 tiny localized strokes in the corner (fast AABB early-out) and put the 4 drop-crossing
      //    strokes at indices 128..131 past the prior 128-slot capacity so reading the old buffer fails!
      await m.runRecipe([
        { type: 'config', patch: { simRes: 64, inkRes: 1024, bcX: 'walled', bcY: 'walled', surfacePressure: 0, dropMode: 'analytic' } },
        { type: 'preset', name: 'stone', keepBoundaries: true },
        { type: 'clear-ink' },
        { type: 'drop', x: 0.5, y: 0.5, radius: 0.07, pigment: 0, thickness: 0.7, mode: 'analytic' },
      ]);
      const resizeBaseVol = (await m.getMetrics()).totalInkVolume;
      const resizeBefore = await m.readField('thickness', { x: 410, y: 460, width: 204, height: 104 });
      const denseStrokes: CombPass['strokes'] = [];
      for (let k = 0; k < 128; k++) {
        const x = 0.92 + (k % 16) * 0.004;
        const y = 0.92 + Math.floor(k / 16) * 0.008;
        denseStrokes.push({
          points: [[x, y], [x + 0.003, y]],
          radius: 0.0004,
        });
      }
      for (let k = 0; k < 4; k++) {
        const y = 0.47 + k * 0.02;
        denseStrokes.push({
          points: k % 2 === 0 ? [[0.4, y], [0.6, y]] : [[0.6, y], [0.4, y]],
          radius: 0.008,
        });
      }
      await m.applyCombPass({ strokes: denseStrokes }, 'analytic');
      const resizeMetrics = await m.getMetrics();
      const resizeAfter = await m.readField('thickness', { x: 410, y: 460, width: 204, height: 104 });
      let resizeCenterDiff = 0;
      for (let i = 0; i < resizeBefore.length; i++) {
        resizeCenterDiff += Math.abs(resizeAfter[i] - resizeBefore[i]);
      }
      resizeCenterDiff /= 204 * 104;

      return {
        undoGhostDiff,
        comb1Deformed: maxAbsDiff(afterComb1, afterCombDropComb),
        p0Sum,
        p1Sum,
        p2Sum,
        stillIdleMeanDiff,
        workflowUndoStillDiff,
        timelineUndoStillDiff,
        preVsPostComb,
        lfmDiffFromPost,
        lfmDiffFromPre,
        slDiffFromPost,
        autoBakeRelVolErr:
          Math.abs(afterAutoBakeMetrics.totalInkVolume - baseChainVol) / Math.max(baseChainVol, 1e-6),
        autoBakeNanCount: afterAutoBakeMetrics.nanCount,
        autoBakeReplayDiff,
        resizeCenterDiff,
        resizeRelVolErr:
          Math.abs(resizeMetrics.totalInkVolume - resizeBaseVol) / Math.max(resizeBaseVol, 1e-6),
        resizeNanCount: resizeMetrics.nanCount,
        gpuErrors: m.getErrors().length,
      };
    });

    expect(consoleErrors).toEqual([]);
    expect(pageErrors).toEqual([]);
    expect(res.gpuErrors).toBe(0);
    expect(res.undoGhostDiff).toBeLessThan(1e-5);
    expect(res.comb1Deformed).toBeGreaterThan(0.1);
    expect(res.p0Sum).toBeGreaterThan(50);
    expect(res.p1Sum).toBeGreaterThan(30);
    expect(res.p2Sum).toBeGreaterThan(15);
    expect(res.stillIdleMeanDiff).toBeLessThan(0.005);
    expect(res.workflowUndoStillDiff).toBeLessThan(0.005);
    expect(res.timelineUndoStillDiff).toBeLessThan(0.005);
    expect(res.preVsPostComb).toBeGreaterThan(0.5);
    expect(res.lfmDiffFromPost).toBeLessThan(0.15);
    expect(res.lfmDiffFromPre).toBeGreaterThan(0.5);
    expect(res.slDiffFromPost).toBeLessThan(0.15);
    expect(res.autoBakeNanCount).toBe(0);
    expect(res.autoBakeRelVolErr).toBeLessThan(0.015);
    expect(res.autoBakeReplayDiff).toBeLessThan(1e-5);
    expect(res.resizeNanCount).toBe(0);
    expect(res.resizeRelVolErr).toBeLessThan(0.015);
    expect(res.resizeCenterDiff).toBeGreaterThan(0.01);
  });

  it('preserves exact live-vs-recipe-replay parity (maxAbsDiff < 1e-5) across undo, kept-BC undo, and print export mid-comb-chain', async () => {
    const res = await page.evaluate(async () => {
      const m = window.__marbling!;
      const maxAbsDiff = (a: number[], b: number[]) => {
        let d = 0;
        for (let i = 0; i < a.length; i++) d = Math.max(d, Math.abs(a[i] - b[i]));
        return d;
      };

      const combA: CombPass = { strokes: [{ points: [[0.1, 0.5], [0.9, 0.5]], radius: 0.02 }] };
      const combB: CombPass = { strokes: [{ points: [[0.5, 0.1], [0.5, 0.9]], radius: 0.02 }] };
      const combC: CombPass = { strokes: [{ points: [[0.15, 0.35], [0.85, 0.65]], radius: 0.02 }] };

      // 1. drop -> comb A -> comb B -> undo -> comb C -> exportRecipe -> importRecipeJson (256² still bath)
      await m.runRecipe([
        {
          type: 'config',
          patch: {
            simRes: 64,
            inkRes: 256,
            bcX: 'walled',
            bcY: 'walled',
            surfacePressure: 0,
            dropMode: 'analytic',
            combMode: 'analytic',
          },
        },
        { type: 'preset', name: 'stone', keepBoundaries: true },
        { type: 'clear-ink' },
        { type: 'drop', x: 0.45, y: 0.5, radius: 0.075, pigment: 0, thickness: 0.7, mode: 'analytic' },
      ]);
      await m.applyCombPass(combA, 'analytic');
      await m.applyCombPass(combB, 'analytic');
      const undone1 = await m.undo();
      await m.applyCombPass(combC, 'analytic');
      const liveAfterUndoC = await m.readField('thickness');
      const recipe1 = JSON.stringify(m.exportRecipe());
      await m.importRecipeJson(recipe1);
      const replayAfterUndoC = await m.readField('thickness');
      const undoReplayMaxDiff = maxAbsDiff(liveAfterUndoC, replayAfterUndoC);

      // 2. Undo with kept post-snapshot BC change (canvas scope keeps bcX='periodic' & commits restored chain)
      await m.runRecipe([
        { type: 'config', patch: { simRes: 64, inkRes: 128, bcX: 'walled', bcY: 'walled' } },
        { type: 'preset', name: 'stone', keepBoundaries: true },
        { type: 'clear-ink' },
        { type: 'drop', x: 0.45, y: 0.5, radius: 0.075, pigment: 0, thickness: 0.7, mode: 'analytic' },
      ]);
      await m.applyCombPass(combA, 'analytic');
      await m.applyCombPass(combB, 'analytic');
      await m.setConfig({ bcX: 'periodic' });
      const undone2 = await m.undo();
      await m.applyCombPass(combC, 'analytic');
      const liveKeptBc = await m.readField('thickness');
      const recipe2 = JSON.stringify(m.exportRecipe());
      await m.importRecipeJson(recipe2);
      const replayKeptBc = await m.readField('thickness');
      const keptBcUndoMaxDiff = maxAbsDiff(liveKeptBc, replayKeptBc);

      // 3. Offline print export mid-deferred-comb-chain with replayInkRes !== live inkRes
      //    must execute the full backup/reallocate/replay/restore path and preserve the live chain losslessly
      await m.runRecipe([
        { type: 'config', patch: { simRes: 64, inkRes: 128, bcX: 'walled', bcY: 'walled' } },
        { type: 'preset', name: 'stone', keepBoundaries: true },
        { type: 'clear-ink' },
        { type: 'drop', x: 0.45, y: 0.5, radius: 0.075, pigment: 0, thickness: 0.7, mode: 'analytic' },
      ]);
      await m.applyCombPass(combA, 'analytic');
      const printRes = await m.exportPrintPNG({ size: 256, dpi: 150, replayInkRes: 256 });
      await m.applyCombPass(combC, 'analytic');
      const liveAfterPrint = await m.readField('thickness');
      const recipe3 = JSON.stringify(m.exportRecipe());
      await m.importRecipeJson(recipe3);
      const replayAfterPrint = await m.readField('thickness');
      const printRestoreMaxDiff = maxAbsDiff(liveAfterPrint, replayAfterPrint);

      // 4. Kept-BC undo with a seam-straddling obstacle must evaluate the restored comb chain against
      //    the snapshot's original BC solid mask before rasterizing the kept periodic solid mask
      await m.runRecipe([
        { type: 'config', patch: { simRes: 64, inkRes: 128, bcX: 'walled', bcY: 'walled' } },
        { type: 'preset', name: 'stone', keepBoundaries: true },
        { type: 'clear-ink' },
        { type: 'add-obstacle', obstacle: { shape: 'circle', x: 0.03, y: 0.5, radius: 0.06 } },
        { type: 'drop', x: 0.92, y: 0.5, radius: 0.09, pigment: 0, thickness: 0.7, mode: 'analytic' },
      ]);
      const seamComb: CombPass = { strokes: [{ points: [[0.82, 0.5], [0.99, 0.5]], radius: 0.02 }] };
      await m.applyCombPass(seamComb, 'analytic');
      await m.applyCombPass(combB, 'analytic');
      await m.setConfig({ bcX: 'periodic' });
      const undoneSeam = await m.undo();
      await m.applyCombPass(combC, 'analytic');
      const liveSeam = await m.readField('thickness');
      const recipe4 = JSON.stringify(m.exportRecipe());
      await m.importRecipeJson(recipe4);
      const replaySeam = await m.readField('thickness');
      const seamObstacleUndoMaxDiff = maxAbsDiff(liveSeam, replaySeam);

      // 5. Physical-mode comb under strong damping (damping = 25) must refresh velDecayUpperBound
      //    every substep and never stall or zero velocity mid-sweep
      await m.runRecipe([
        { type: 'config', patch: { simRes: 64, inkRes: 128, bcX: 'walled', bcY: 'walled', damping: 25.0 } },
        { type: 'preset', name: 'stone', keepBoundaries: true },
        { type: 'clear-ink' },
        { type: 'drop', x: 0.5, y: 0.5, radius: 0.08, pigment: 0, thickness: 0.7, mode: 'analytic' },
      ]);
      const beforePhys = await m.readField('thickness');
      await m.applyCombPass({ strokes: [{ points: [[0.15, 0.5], [0.85, 0.5]], radius: 0.025 }] }, 'physical');
      const physMetrics = await m.getMetrics();
      const afterPhys = await m.readField('thickness');
      const physInkChange = maxAbsDiff(beforePhys, afterPhys);

      return {
        undone1,
        undone2,
        undoneSeam,
        printReplayInkRes: printRes.replayInkRes,
        undoReplayMaxDiff,
        keptBcUndoMaxDiff,
        printRestoreMaxDiff,
        seamObstacleUndoMaxDiff,
        physMaxSpeed: physMetrics.maxSpeed,
        physInkChange,
        physNanCount: physMetrics.nanCount,
        gpuErrors: m.getErrors().length,
      };
    });

    expect(consoleErrors).toEqual([]);
    expect(pageErrors).toEqual([]);
    expect(res.gpuErrors).toBe(0);
    expect(res.undone1).toBe(true);
    expect(res.undone2).toBe(true);
    expect(res.undoneSeam).toBe(true);
    expect(res.printReplayInkRes).toBe(256);
    expect(res.undoReplayMaxDiff).toBeLessThan(1e-5);
    expect(res.keptBcUndoMaxDiff).toBeLessThan(1e-5);
    expect(res.printRestoreMaxDiff).toBeLessThan(1e-5);
    expect(res.seamObstacleUndoMaxDiff).toBeLessThan(1e-5);
    expect(res.physNanCount).toBe(0);
    expect(res.physMaxSpeed).toBeGreaterThan(0.01);
    expect(res.physInkChange).toBeGreaterThan(0.2);
  });
});

