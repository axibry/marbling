import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { inflateSync } from 'node:zlib';
import type { Page } from 'playwright-core';
import { afterAll, beforeAll, beforeEach, describe, expect, it } from 'vitest';
import { launchHeadlessWebGpu, type HeadlessWebGpuHarness } from '../../../scripts/webgpuBrowser';
import { defaultMaxDivergenceLimit, type PigmentSpec, type RecipeOp } from '../../sim/types';

const ROOT_DIR = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../../..');

/**
 * Minimal PNG RGBA decoder for verifying rendered Kubelka-Munk and thickness heatmap pixels.
 */
function decodePngRgba(dataUrl: string): { width: number; height: number; rgba: Uint8Array } {
  const b64 = dataUrl.replace(/^data:image\/png;base64,/, '');
  const buf = Buffer.from(b64, 'base64');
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

describe('WebGPU Milestone 3: 8-channel ink thickness, drops, surface pressure & Kubelka-Munk suite', () => {
  let harness: HeadlessWebGpuHarness;
  let page: Page;
  let consoleErrors: string[];
  let pageErrors: string[];

  beforeAll(async () => {
    harness = await launchHeadlessWebGpu(ROOT_DIR);
    const opened = await harness.openPage('simRes=64&inkRes=128&paused=1', {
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
        inkRes: 128,
        advectionMode: 'lfm',
        opticalMode: 'marbling',
        dropMode: 'physics',
        surfacePressure: 1.5,
        dropSurfactant: 1.0,
        buoyancy: 0,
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

  it('contracts existing rings, deepens saturation, slows new drops via surface pressure, and conserves volume < 1% across 50+ physics drops in a walled tray', async () => {
    const res = await page.evaluate(async () => {
      const m = 128;
      const pigments: PigmentSpec[] = [
        { color: '#c83232', opacity: 0.58, density: 0, viscosity: 1, surfactant: 1.0 },
        { color: '#1b4f82', opacity: 0.62, density: 0, viscosity: 1, surfactant: 1.0 },
        { color: '#248f85', opacity: 0.62, density: 0, viscosity: 1, surfactant: 1.0 },
        { color: '#e3a83b', opacity: 0.62, density: 0, viscosity: 1, surfactant: 1.0 },
        { color: '#613c85', opacity: 0.62, density: 0, viscosity: 1, surfactant: 1.0 },
        { color: '#2c7a4b', opacity: 0.62, density: 0, viscosity: 1, surfactant: 1.0 },
        { color: '#d45a78', opacity: 0.62, density: 0, viscosity: 1, surfactant: 1.0 },
        { color: '#2b2d42', opacity: 0.62, density: 0, viscosity: 1, surfactant: 1.0 },
      ];

      await window.__marbling!.runRecipe([
        {
          type: 'config',
          patch: {
            simRes: 64,
            inkRes: m,
            bcX: 'walled',
            bcY: 'walled',
            paperColor: '#f5f0e6',
            opticalMode: 'marbling',
            dropMode: 'physics',
            surfacePressure: 1.6,
            dropSurfactant: 1.0,
            pigments,
          },
        },
        { type: 'preset', name: 'swirl', keepBoundaries: true, keepPalette: true },
        { type: 'clear-ink' },
      ]);

      const measureChannelStats = (thick: number[], dye: number[], ch: number) => {
        let maxH = 0;
        let vol = 0;
        for (let idx = 0; idx < m * m; idx++) {
          const h = thick[idx * 8 + ch];
          vol += h;
          if (h > maxH) maxH = h;
        }
        const thresh = Math.max(0.08, maxH * 0.35);
        let areaCells = 0;
        let sumLuma = 0;
        let sumPaperDist = 0;
        // Paper #f5f0e6 normalized
        const pr = 0xf5 / 255;
        const pg = 0xf0 / 255;
        const pb = 0xe6 / 255;
        for (let idx = 0; idx < m * m; idx++) {
          const h = thick[idx * 8 + ch];
          if (h > thresh) {
            areaCells++;
            const r = dye[idx * 4];
            const g = dye[idx * 4 + 1];
            const b = dye[idx * 4 + 2];
            sumLuma += 0.2126 * r + 0.7152 * g + 0.0722 * b;
            sumPaperDist += Math.hypot(r - pr, g - pg, b - pb);
          }
        }
        return {
          area: areaCells / (m * m),
          maxH,
          vol: vol / (m * m),
          meanLuma: areaCells > 0 ? sumLuma / areaCells : 1,
          meanPaperDist: areaCells > 0 ? sumPaperDist / areaCells : 0,
        };
      };

      // Anchor drop #1 at center (pigment 0): thin pastel drop that contracts & deepens under 52+ surrounding drops
      const r1 = 0.095;
      const h1 = 0.3;
      await window.__marbling!.applyOp({
        type: 'drop',
        x: 0.5,
        y: 0.5,
        radius: r1,
        thickness: h1,
        pigment: 0,
        surfactant: 1.0,
        mode: 'physics',
      });
      const thick1 = await window.__marbling!.readField('thickness');
      const dye1 = await window.__marbling!.readField('dye');
      const anchorBefore = measureChannelStats(thick1, dye1, 0);

      // Baseline isolated probe drop radius check (same params as late probe drop #54)
      let expectedVol = Math.PI * r1 * r1 * h1;

      // 52 surrounding physics drops cycling pigments 1..4 on a ring outside the center
      const batchOps: RecipeOp[] = [];
      const rSur = 0.085;
      const hSur = 0.55;
      for (let k = 0; k < 52; k++) {
        const ang = k * 2.399963229728653; // golden angle
        const radRing = 0.22 + (k % 5) * 0.045;
        const x = Math.max(0.12, Math.min(0.88, 0.5 + radRing * Math.cos(ang)));
        const y = Math.max(0.12, Math.min(0.88, 0.5 + radRing * Math.sin(ang)));
        batchOps.push({
          type: 'drop',
          x,
          y,
          radius: rSur,
          thickness: hSur,
          pigment: 1 + (k % 4),
          surfactant: 1.0,
          mode: 'physics',
        });
        expectedVol += Math.PI * rSur * rSur * hSur;
      }

      // Drop #54: normal surfactant probe (pigment 5)
      const rProbe = 0.085;
      const hProbe = 0.5;
      batchOps.push({
        type: 'drop',
        x: 0.18,
        y: 0.18,
        radius: rProbe,
        thickness: hProbe,
        pigment: 5,
        surfactant: 1.0,
        mode: 'physics',
      });
      expectedVol += Math.PI * rProbe * rProbe * hProbe;

      // Drop #55: high-surfactant (ox-gall) probe (pigment 6)
      batchOps.push({
        type: 'drop',
        x: 0.82,
        y: 0.82,
        radius: rProbe,
        thickness: hProbe,
        pigment: 6,
        surfactant: 2.8,
        mode: 'physics',
      });
      expectedVol += Math.PI * rProbe * rProbe * hProbe;

      const metricsAfter = await window.__marbling!.runRecipe(batchOps);
      const thickAfter = await window.__marbling!.readField('thickness');
      const dyeAfter = await window.__marbling!.readField('dye');
      const anchorAfter = measureChannelStats(thickAfter, dyeAfter, 0);
      const lateNormal = measureChannelStats(thickAfter, dyeAfter, 5);
      const lateHighSurf = measureChannelStats(thickAfter, dyeAfter, 6);
      const errors = window.__marbling!.getErrors();

      return {
        expectedVol,
        metricsAfter,
        anchorBefore,
        anchorAfter,
        lateNormal,
        lateHighSurf,
        errors,
      };
    });

    expect(res.errors).toEqual([]);
    expect(consoleErrors).toEqual([]);
    expect(pageErrors).toEqual([]);
    expect(res.metricsAfter.nanCount).toBe(0);
    expect(res.metricsAfter.maxDivergence).toBeLessThanOrEqual(
      defaultMaxDivergenceLimit(64, res.metricsAfter.maxSpeed),
    );

    // 1. Strict total ink volume conservation within < 1% across 55 physics drops
    const relVolErr = Math.abs(res.metricsAfter.totalInkVolume - res.expectedVol) / res.expectedVol;
    expect(relVolErr).toBeLessThan(0.01);

    // 2. Anchor drop #1 visibly contracted in area AND thickened substantially
    expect(res.anchorAfter.area).toBeLessThan(res.anchorBefore.area * 0.55);
    expect(res.anchorAfter.maxH).toBeGreaterThan(res.anchorBefore.maxH * 1.6);

    // 3. Contracted anchor drop visibly deepened in Kubelka-Munk color saturation
    expect(res.anchorAfter.meanPaperDist).toBeGreaterThan(res.anchorBefore.meanPaperDist + 0.05);
    expect(res.anchorAfter.meanLuma).toBeLessThan(res.anchorBefore.meanLuma - 0.04);

    // 4. Surface pressure shrinks late normal drop relative to nominal pi*r^2; ox-gall surfactant counteracts it
    const nomProbeArea = Math.PI * 0.085 * 0.085;
    expect(res.lateNormal.area).toBeLessThan(nomProbeArea * 0.65);
    expect(res.lateHighSurf.area).toBeGreaterThan(res.lateNormal.area * 1.25);
  });

  it('generates analytic Stone bases with < 1% volume conservation and crisp concentric Suminagashi rings', async () => {
    const res = await page.evaluate(async () => {
      // 1. Stone preset (walled)
      await window.__marbling!.runRecipe([
        {
          type: 'config',
          patch: {
            simRes: 64,
            inkRes: 128,
            bcX: 'walled',
            bcY: 'walled',
            numDrops: 45,
            dropRadius: 0.065,
            dropThickness: 0.6,
            surfacePressure: 1.0,
            numColors: 5,
            seed: 42,
          },
        },
        { type: 'preset', name: 'stone', keepBoundaries: true },
      ]);
      const walledMetrics = await window.__marbling!.getMetrics();
      const walledThick = await window.__marbling!.readField('thickness');
      const occupiedChannels = new Set<number>();
      for (let i = 0; i < 128 * 128; i++) {
        for (let k = 0; k < 5; k++) {
          if (walledThick[i * 8 + k] > 0.25) occupiedChannels.add(k);
        }
      }

      // 2. Periodic Stone base via refreshDrops()
      await window.__marbling!.setConfig({ bcX: 'periodic', bcY: 'periodic' });
      await window.__marbling!.refreshDrops();
      const periodicMetrics = await window.__marbling!.getMetrics();

      // 3. Concentric Suminagashi rings (analytic & physics modes)
      const measureSuminagashiRings = async (mode: 'analytic' | 'physics') => {
        await window.__marbling!.runRecipe([
          {
            type: 'config',
            patch: {
              bcX: 'walled',
              bcY: 'walled',
              surfacePressure: 0.5,
              dropMode: mode,
            },
          },
          { type: 'clear-ink' },
          {
            type: 'suminagashi',
            x: 0.5,
            y: 0.5,
            radius: 0.14,
            rings: 5,
            pigment: 0,
            thickness: 0.7,
            mode,
          },
        ]);
        const m = 128;
        const thick = await window.__marbling!.readField('thickness');
        const profile: number[] = [];
        const j = Math.floor(m / 2);
        for (let i = Math.floor(m / 2); i < m; i++) {
          profile.push(thick[(j * m + i) * 8 + 0]);
        }
        // Count alternating pigment peaks and clear valleys along the radial ray
        let transitions = 0;
        let high = profile[0] > 0.25;
        for (let idx = 1; idx < profile.length; idx++) {
          if (!high && profile[idx] > 0.35) {
            high = true;
            transitions++;
          } else if (high && profile[idx] < 0.12) {
            high = false;
            transitions++;
          }
        }
        const metrics = await window.__marbling!.getMetrics();
        return { transitions, totalVol: metrics.totalInkVolume, nanCount: metrics.nanCount };
      };

      const sumiAnalytic = await measureSuminagashiRings('analytic');
      const sumiPhysics = await measureSuminagashiRings('physics');

      return {
        walledVol: walledMetrics.totalInkVolume,
        walledNans: walledMetrics.nanCount,
        occupiedChannelCount: occupiedChannels.size,
        periodicVol: periodicMetrics.totalInkVolume,
        periodicNans: periodicMetrics.nanCount,
        sumiAnalytic,
        sumiPhysics,
        errors: window.__marbling!.getErrors(),
      };
    });

    expect(res.errors).toEqual([]);
    expect(consoleErrors).toEqual([]);
    expect(pageErrors).toEqual([]);
    expect(res.walledNans).toBe(0);
    expect(res.periodicNans).toBe(0);
    expect(res.walledVol).toBeGreaterThan(0.15);
    expect(res.periodicVol).toBeGreaterThan(0.15);
    expect(res.occupiedChannelCount).toBe(5);
    expect(res.sumiAnalytic.nanCount).toBe(0);
    expect(res.sumiPhysics.nanCount).toBe(0);
    // 5 alternating pigment+clear rings produce >= 6 high/low radial transitions
    expect(res.sumiAnalytic.transitions).toBeGreaterThanOrEqual(6);
    expect(res.sumiPhysics.transitions).toBeGreaterThanOrEqual(4);
    expect(res.sumiAnalytic.totalVol).toBeGreaterThan(0.01);
    expect(res.sumiPhysics.totalVol).toBeGreaterThan(0.01);
  });

  it('live-recolors pigments without re-simulating (thickness buffer bit-for-bit identical while rendered PNG changes)', async () => {
    const res = await page.evaluate(async () => {
      await window.__marbling!.runRecipe([
        { type: 'config', patch: { simRes: 64, inkRes: 128, numDrops: 25, seed: 77 } },
        { type: 'preset', name: 'stone' },
      ]);
      const mBefore = await window.__marbling!.getMetrics();
      const thickBefore = await window.__marbling!.readField('thickness');
      const pngBefore = await window.__marbling!.capturePNG({ viewMode: 'dye', size: 128 });

      const newPigments: PigmentSpec[] = [
        { color: '#00ff66', opacity: 0.8, density: 0, viscosity: 1, surfactant: 1 },
        { color: '#ff00cc', opacity: 0.8, density: 0, viscosity: 1, surfactant: 1 },
        { color: '#ffee00', opacity: 0.8, density: 0, viscosity: 1, surfactant: 1 },
        { color: '#00e5ff', opacity: 0.8, density: 0, viscosity: 1, surfactant: 1 },
        { color: '#ff5500', opacity: 0.8, density: 0, viscosity: 1, surfactant: 1 },
        { color: '#7700ff', opacity: 0.8, density: 0, viscosity: 1, surfactant: 1 },
        { color: '#ffffff', opacity: 0.8, density: 0, viscosity: 1, surfactant: 1 },
        { color: '#111111', opacity: 0.8, density: 0, viscosity: 1, surfactant: 1 },
      ];
      await window.__marbling!.applyOp({
        type: 'set-palette',
        pigments: newPigments,
        paperColor: '#181c24',
      });

      const mAfter = await window.__marbling!.getMetrics();
      const thickAfter = await window.__marbling!.readField('thickness');
      const pngAfter = await window.__marbling!.capturePNG({ viewMode: 'dye', size: 128 });

      let maxThickDiff = 0;
      for (let i = 0; i < thickBefore.length; i++) {
        maxThickDiff = Math.max(maxThickDiff, Math.abs(thickBefore[i] - thickAfter[i]));
      }

      // Also exercise refreshColors helper
      await window.__marbling!.refreshColors('suminagashi');
      const mRefresh = await window.__marbling!.getMetrics();
      const errors = window.__marbling!.getErrors();

      return {
        stepBefore: mBefore.step,
        stepAfter: mAfter.step,
        maxThickDiff,
        pngBefore,
        pngAfter,
        refreshNans: mRefresh.nanCount,
        errors,
      };
    });

    expect(res.errors).toEqual([]);
    expect(res.stepAfter).toBe(res.stepBefore);
    expect(res.maxThickDiff).toBe(0);
    expect(res.refreshNans).toBe(0);

    const imgA = decodePngRgba(res.pngBefore);
    const imgB = decodePngRgba(res.pngAfter);
    let diffSum = 0;
    for (let i = 0; i < imgA.rgba.length; i += 4) {
      diffSum +=
        Math.abs(imgA.rgba[i] - imgB.rgba[i]) +
        Math.abs(imgA.rgba[i + 1] - imgB.rgba[i + 1]) +
        Math.abs(imgA.rgba[i + 2] - imgB.rgba[i + 2]);
    }
    const meanRgbDiff = diffSum / (imgA.width * imgA.height * 3);
    expect(meanRgbDiff).toBeGreaterThan(25);
  });

  it('renders transparent Beer-Lambert vs opaque Kubelka-Munk, non-muddy yellow+cyan->green mixing, marbling vs turbulent optical modes, and thickness heatmap', async () => {
    const res = await page.evaluate(async () => {
      // 1. Transparent Beer-Lambert (opacity = 0) vs Opaque K-M (opacity = 0.78) over dark paper
      const makePigments = (opacity: number): PigmentSpec[] => [
        { color: '#f5e214', opacity, density: 0, viscosity: 1, surfactant: 1 }, // yellow
        { color: '#009fe3', opacity, density: 0, viscosity: 1, surfactant: 1 }, // cyan
        { color: '#e85d4a', opacity, density: 0, viscosity: 1, surfactant: 1 },
        { color: '#248f85', opacity, density: 0, viscosity: 1, surfactant: 1 },
        { color: '#613c85', opacity, density: 0, viscosity: 1, surfactant: 1 },
        { color: '#2c7a4b', opacity, density: 0, viscosity: 1, surfactant: 1 },
        { color: '#d45a78', opacity, density: 0, viscosity: 1, surfactant: 1 },
        { color: '#2b2d42', opacity, density: 0, viscosity: 1, surfactant: 1 },
      ];

      await window.__marbling!.runRecipe([
        {
          type: 'config',
          patch: {
            simRes: 64,
            inkRes: 128,
            bcX: 'walled',
            bcY: 'walled',
            paperColor: '#12151c',
            pigments: makePigments(0.0),
            surfacePressure: 0,
            dropMode: 'analytic',
          },
        },
        { type: 'clear-ink' },
        { type: 'drop', x: 0.5, y: 0.5, radius: 0.2, thickness: 0.9, pigment: 0, mode: 'analytic' },
      ]);
      const pngTransparent = await window.__marbling!.capturePNG({ viewMode: 'dye', size: 128 });

      await window.__marbling!.applyOp({
        type: 'set-palette',
        pigments: makePigments(0.8),
        paperColor: '#12151c',
      });
      const pngOpaque = await window.__marbling!.capturePNG({ viewMode: 'dye', size: 128 });

      // 2. Thickness heatmap view on single drop vs bare bath corner
      const pngHeatmap = await window.__marbling!.capturePNG({ viewMode: 'thickness', size: 128 });

      // 3. Subtractive mixing + Marbling vs Turbulent optical mode on swirled yellow+cyan
      await window.__marbling!.runRecipe([
        {
          type: 'config',
          patch: {
            simRes: 64,
            inkRes: 128,
            bcX: 'walled',
            bcY: 'walled',
            paperColor: '#f8f6f0',
            pigments: makePigments(0.55),
            opticalMode: 'marbling',
            surfacePressure: 0,
            dropMode: 'physics',
          },
        },
        { type: 'clear-ink' },
        { type: 'drop', x: 0.42, y: 0.5, radius: 0.22, thickness: 0.8, pigment: 0, mode: 'physics' },
        { type: 'drop', x: 0.58, y: 0.5, radius: 0.22, thickness: 0.8, pigment: 1, mode: 'physics' },
        { type: 'stir', x0: 0.3, y0: 0.5, x1: 0.7, y1: 0.5, radius: 0.14, strength: 3.0 },
        { type: 'step', count: 16 },
      ]);
      const pngMarbling = await window.__marbling!.capturePNG({ viewMode: 'dye', size: 128 });

      await window.__marbling!.setConfig({ opticalMode: 'turbulent' });
      const pngTurbulent = await window.__marbling!.capturePNG({ viewMode: 'dye', size: 128 });

      const errors = window.__marbling!.getErrors();
      return { pngTransparent, pngOpaque, pngHeatmap, pngMarbling, pngTurbulent, errors };
    });

    expect(res.errors).toEqual([]);
    expect(consoleErrors).toEqual([]);
    expect(pageErrors).toEqual([]);

    const sampleCenter = (img: { width: number; height: number; rgba: Uint8Array }, u = 0.5, v = 0.5) => {
      const x = Math.min(img.width - 1, Math.floor(u * img.width));
      const y = Math.min(img.height - 1, Math.floor((1 - v) * img.height));
      const off = (y * img.width + x) * 4;
      return [img.rgba[off], img.rgba[off + 1], img.rgba[off + 2]] as const;
    };

    // Transparent Beer-Lambert over dark paper stays dark; opaque yellow K-M reflects bright yellow
    const transC = sampleCenter(decodePngRgba(res.pngTransparent));
    const opaqC = sampleCenter(decodePngRgba(res.pngOpaque));
    const transLuma = 0.2126 * transC[0] + 0.7152 * transC[1] + 0.0722 * transC[2];
    const opaqLuma = 0.2126 * opaqC[0] + 0.7152 * opaqC[1] + 0.0722 * opaqC[2];
    expect(opaqLuma).toBeGreaterThan(transLuma + 80);

    // Thickness heatmap: center drop much brighter than bare corner
    const heat = decodePngRgba(res.pngHeatmap);
    const heatCenter = sampleCenter(heat, 0.5, 0.5);
    const heatCorner = sampleCenter(heat, 0.05, 0.05);
    const lumaCenter = 0.2126 * heatCenter[0] + 0.7152 * heatCenter[1] + 0.0722 * heatCenter[2];
    const lumaCorner = 0.2126 * heatCorner[0] + 0.7152 * heatCorner[1] + 0.0722 * heatCorner[2];
    expect(lumaCenter).toBeGreaterThan(lumaCorner + 40);

    // Marbling vs Turbulent optical modes differ visibly, and yellow+cyan fold produces vivid green pixels
    const imgMarb = decodePngRgba(res.pngMarbling);
    const imgTurb = decodePngRgba(res.pngTurbulent);
    let modeDiffSum = 0;
    let greenPixels = 0;
    for (let i = 0; i < imgMarb.rgba.length; i += 4) {
      const r = imgTurb.rgba[i];
      const g = imgTurb.rgba[i + 1];
      const b = imgTurb.rgba[i + 2];
      if (g > r + 15 && g > b + 15 && g > 70) {
        greenPixels++;
      }
      modeDiffSum +=
        Math.abs(imgMarb.rgba[i] - r) +
        Math.abs(imgMarb.rgba[i + 1] - g) +
        Math.abs(imgMarb.rgba[i + 2] - b);
    }
    expect(greenPixels).toBeGreaterThan(20);
    expect(modeDiffSum / (imgMarb.width * imgMarb.height * 3)).toBeGreaterThan(0.4);
  });

  it('conserves ink volume during incompressible LFM advection, updates live Ink Volume DOM diagnostics, and drives Drop/Suminagashi interactive toolbar tools', async () => {
    // 1. Incompressible volume conservation under LFM advection + vigorous stirring (fully explicit standalone config)
    const advRes = await page.evaluate(async () => {
      await window.__marbling!.runRecipe([
        {
          type: 'config',
          patch: {
            simRes: 64,
            inkRes: 256,
            bcX: 'walled',
            bcY: 'walled',
            advectionMode: 'lfm',
            localReinit: true,
            reinitThreshold: 0.5,
            mgpcgIters: 10,
            dropMode: 'analytic',
            numDrops: 60,
            dropRadius: 0.065,
            dropThickness: 0.6,
            dropSurfactant: 1.0,
            surfacePressure: 0.8,
            seed: 42,
            damping: 0,
            viscosity: 0,
          },
        },
        { type: 'preset', name: 'stone', keepBoundaries: true },
      ]);
      const m0 = await window.__marbling!.getMetrics();
      await window.__marbling!.applyOp({
        type: 'stir',
        x0: 0.15,
        y0: 0.35,
        x1: 0.85,
        y1: 0.65,
        radius: 0.12,
        strength: 2.8,
      });
      const mEnd = await window.__marbling!.step(24);
      return { vol0: m0.totalInkVolume, volEnd: mEnd.totalInkVolume, nanCount: mEnd.nanCount };
    });

    expect(advRes.nanCount).toBe(0);
    expect(Math.abs(advRes.volEnd - advRes.vol0) / advRes.vol0).toBeLessThan(0.015);

    // 2. Interactive Drop & Suminagashi toolbar tools + live cursor preview + Ink Volume DOM readout
    await page.evaluate(async () => {
      await window.__marbling!.runRecipe([
        {
          type: 'config',
          patch: {
            simRes: 64,
            inkRes: 128,
            bcX: 'walled',
            bcY: 'walled',
            dropMode: 'physics',
            dropRadius: 0.08,
            dropThickness: 0.65,
            suminagashiRings: 3,
          },
        },
        { type: 'clear-ink' },
      ]);
    });

    const volBefore = await page.evaluate(async () => (await window.__marbling!.getMetrics()).totalInkVolume);
    expect(volBefore).toBeLessThan(1e-5);

    // Select Drop tool via toolbar
    await page.click('[data-tool-id="drop"]');
    const canvasBox = await page.locator('#marbling-canvas').boundingBox();
    expect(canvasBox).not.toBeNull();
    const cx = canvasBox!.x + canvasBox!.width * 0.4;
    const cy = canvasBox!.y + canvasBox!.height * 0.5;
    await page.mouse.move(cx, cy);
    const dropCursor = await page.evaluate(() => {
      const ring = document.getElementById('cursor-ring')!;
      return {
        display: ring.style.display,
        borderStyle: ring.style.borderStyle,
        width: parseFloat(ring.style.width),
      };
    });
    expect(dropCursor.display).toBe('block');
    expect(dropCursor.borderStyle).toBe('solid');
    expect(dropCursor.width).toBeGreaterThan(10);

    // Click to place a physics drop
    await page.mouse.click(cx, cy);

    // Select Suminagashi tool (defaults to Contact Hold with automatic ink <-> clear surfactant alternation)
    await page.click('[data-tool-id="suminagashi"]');
    const sx = canvasBox!.x + canvasBox!.width * 0.65;
    const sy = canvasBox!.y + canvasBox!.height * 0.5;
    await page.mouse.move(sx, sy);
    const sumiInkCursor = await page.evaluate(() => {
      const ring = document.getElementById('cursor-ring')!;
      return { display: ring.style.display, borderStyle: ring.style.borderStyle };
    });
    expect(sumiInkCursor.display).toBe('block');
    expect(sumiInkCursor.borderStyle).toBe('solid');

    // Hold down to grow live concentric ink drop pulses sharing one strokeId (deterministic wait, no clock sleep)
    const dropCountBeforeHold = await page.evaluate(async () => {
      await window.__marbling!.getMetrics();
      return window.__marbling!.exportRecipe().filter((o) => o.type === 'drop').length;
    });
    await page.mouse.down({ button: 'left' });
    await page.waitForFunction(
      (before) => {
        const drops = window.__marbling!.exportRecipe().filter((o) => o.type === 'drop');
        return drops.length >= before + 3;
      },
      dropCountBeforeHold,
      { timeout: 10000 },
    );
    await page.mouse.up({ button: 'left' });

    // Releasing automatically alternates next touch to clear surfactant (dashed cursor ring)
    await page.mouse.move(sx, sy);
    const sumiClearCursor = await page.evaluate(() => {
      const ring = document.getElementById('cursor-ring')!;
      return { display: ring.style.display, borderStyle: ring.style.borderStyle };
    });
    expect(sumiClearCursor.display).toBe('block');
    expect(sumiClearCursor.borderStyle).toBe('dashed');

    // Second touch deposits clear surfactant (pigment = -1) at same spot, pushing the ink into a ring
    await page.mouse.click(sx, sy);
    const holdCheck = await page.evaluate(async () => {
      const m = window.__marbling!;
      await m.getMetrics();
      const recipe = m.exportRecipe();
      const heldDrops = recipe.filter(
        (op): op is Extract<typeof op, { type: 'drop' }> =>
          op.type === 'drop' && op.strokeId !== undefined,
      );
      const inkHeld = heldDrops.filter((d) => d.pigment >= 0);
      const clearHeld = heldDrops.filter((d) => d.pigment === -1);
      const timelineSumiRows = m
        .getTimeline()
        .rows.filter(
          (r) =>
            r.type === 'drop' &&
            r.opCount > 1 &&
            r.representativeOp.type === 'drop' &&
            r.representativeOp.pigment >= 0,
        );
      // 1-step undo reverts clear touch; next 1-step undo reverts entire multi-pulse ink touch atomically
      const undoClear = await m.undo();
      const undoInk = await m.undo();
      const remainingHeld = m
        .exportRecipe()
        .filter((op) => op.type === 'drop' && op.strokeId !== undefined).length;
      return {
        inkPulseCount: inkHeld.length,
        inkStrokeIds: new Set(inkHeld.map((d) => d.strokeId)).size,
        clearPulseCount: clearHeld.length,
        timelineSumiRows: timelineSumiRows.length,
        undoClear,
        undoInk,
        remainingHeld,
      };
    });
    expect(holdCheck.inkPulseCount).toBeGreaterThanOrEqual(3);
    expect(holdCheck.inkStrokeIds).toBe(1);
    expect(holdCheck.clearPulseCount).toBeGreaterThanOrEqual(1);
    expect(holdCheck.timelineSumiRows).toBe(1);
    expect(holdCheck.undoClear).toBe(true);
    expect(holdCheck.undoInk).toBe(true);
    expect(holdCheck.remainingHeld).toBe(0);

    // Switch Sumi Mode to Ring Stack (Click): Right-click deposits clear surfactant, Left-click stamps multi-ring burst
    await page
      .locator('#pane-host .tp-lblv', { hasText: /^Sumi Mode/ })
      .locator('select')
      .selectOption({ label: 'Ring Stack (Click)' });
    await page.mouse.click(sx, sy, { button: 'right' });
    const stackRightClickClear = await page.evaluate(async () => {
      await window.__marbling!.getMetrics();
      const last = window.__marbling!.exportRecipe().at(-1);
      return last?.type === 'drop' && last.pigment === -1;
    });
    expect(stackRightClickClear).toBe(true);
    await page.mouse.click(sx, sy);

    // Drain interactive op queue deterministically via getMetrics(), then wait for Diagnostics DOM refresh
    const uiMetrics = await page.evaluate(async () => {
      const metrics = await window.__marbling!.getMetrics();
      const recipe = window.__marbling!.exportRecipe();
      return {
        totalInkVolume: metrics.totalInkVolume,
        nanCount: metrics.nanCount,
        hasDropOp: recipe.some((op) => op.type === 'drop'),
        hasSumiOp: recipe.some((op) => op.type === 'suminagashi'),
        errors: window.__marbling!.getErrors(),
      };
    });

    await page.waitForFunction(
      (expectedVol) => {
        const labels = Array.from(document.querySelectorAll('.tp-lblv'));
        const inkVolRow = labels.find((el) => el.textContent?.includes('Ink Volume'));
        const val = parseFloat(inkVolRow?.querySelector('input')?.value ?? 'NaN');
        return Number.isFinite(val) && Math.abs(val - expectedVol) < 0.005;
      },
      uiMetrics.totalInkVolume,
      { timeout: 5000 },
    );

    expect(uiMetrics.errors).toEqual([]);
    expect(uiMetrics.nanCount).toBe(0);
    expect(uiMetrics.totalInkVolume).toBeGreaterThan(0.01);
    expect(uiMetrics.hasDropOp).toBe(true);
    expect(uiMetrics.hasSumiOp).toBe(true);
  });

  it('honors suminagashi clearSurfactant, decouples paperColor/numColors from preset densities, preserves grid.p, rejects invalid hex, and keeps splat->analytic replay exact', async () => {
    const res = await page.evaluate(async () => {
      // 1. Suminagashi clearSurfactant changes clear ring spacing & exports cleanly
      const runSumiClear = async (clearSurfactant: number) => {
        await window.__marbling!.runRecipe([
          {
            type: 'config',
            patch: {
              simRes: 64,
              inkRes: 128,
              bcX: 'walled',
              bcY: 'walled',
              surfacePressure: 2.0,
              dropMode: 'analytic',
            },
          },
          { type: 'preset', name: 'swirl', keepBoundaries: true },
          { type: 'clear-ink' },
          { type: 'drop', x: 0.2, y: 0.2, radius: 0.2, thickness: 1.5, pigment: 1, mode: 'analytic' },
          {
            type: 'suminagashi',
            x: 0.55,
            y: 0.55,
            radius: 0.12,
            rings: 2,
            pigment: 0,
            thickness: 0.7,
            surfactant: 1.0,
            clearSurfactant,
            mode: 'analytic',
          },
        ]);
        const recipe = window.__marbling!.exportRecipe();
        const sumiOp = [...recipe].reverse().find((op) => op.type === 'suminagashi');
        const thick = await window.__marbling!.readField('thickness');
        // Measure radius of pigment 0 outer boundary around (0.55, 0.55)
        const m = 128;
        let maxDist = 0;
        for (let j = 0; j < m; j++) {
          for (let i = 0; i < m; i++) {
            if (thick[(j * m + i) * 8 + 0] > 0.2) {
              const d = Math.hypot((i + 0.5) / m - 0.55, (j + 0.5) / m - 0.55);
              if (d > maxDist) maxDist = d;
            }
          }
        }
        return { maxDist, exportedClearSurf: sumiOp && sumiOp.type === 'suminagashi' ? sumiOp.clearSurfactant : undefined };
      };
      const lowClear = await runSumiClear(0.35);
      const highClear = await runSumiClear(3.0);

      // 2. Granular palette flags: paperColor-only config before rayleigh-taylor keeps buoyancy densities (-1/+1);
      //    numColors-only config before stone preserves numColors.
      await window.__marbling!.loadPreset('swirl');
      const rtMetrics = await window.__marbling!.runRecipe([
        { type: 'config', patch: { simRes: 64, inkRes: 128, paperColor: '#ffffff' } },
        { type: 'preset', name: 'rayleigh-taylor' },
        { type: 'step', count: 15 },
      ]);
      const rtCfg = window.__marbling!.getConfig();

      await window.__marbling!.runRecipe([
        { type: 'config', patch: { simRes: 64, inkRes: 128, numColors: 3 } },
        { type: 'preset', name: 'stone' },
      ]);
      const stoneNumColors = window.__marbling!.getConfig().numColors;

      // 3. Invalid 3-char hex strings are rejected
      let rejectedBadPaper = false;
      try {
        await window.__marbling!.setConfig({ paperColor: '#xyz' });
      } catch {
        rejectedBadPaper = true;
      }
      let rejectedBadPigment = false;
      try {
        const badPigments = window.__marbling!.getConfig().pigments;
        badPigments[0].color = '#ggg';
        await window.__marbling!.applyOp({ type: 'set-palette', pigments: badPigments });
      } catch {
        rejectedBadPigment = true;
      }

      // 4. Physics drop preserves grid.p bit-for-bit & dropping dead-center on a solid obstacle is a safe no-op
      await window.__marbling!.runRecipe([
        { type: 'config', patch: { simRes: 64, inkRes: 128, bcX: 'walled', bcY: 'walled', dropMode: 'physics' } },
        { type: 'preset', name: 'swirl', keepBoundaries: true },
        { type: 'step', count: 3 },
      ]);
      const pBefore = await window.__marbling!.readField('p');
      await window.__marbling!.applyOp({
        type: 'drop',
        x: 0.5,
        y: 0.5,
        radius: 0.08,
        thickness: 0.6,
        pigment: 0,
        mode: 'physics',
      });
      const pAfter = await window.__marbling!.readField('p');
      let maxPDiff = 0;
      for (let i = 0; i < pBefore.length; i++) {
        maxPDiff = Math.max(maxPDiff, Math.abs(pBefore[i] - pAfter[i]));
      }

      await window.__marbling!.applyOp({
        type: 'add-obstacle',
        obstacle: { shape: 'circle', x: 0.5, y: 0.5, radius: 0.2 },
      });
      const volPreObsDrop = (await window.__marbling!.getMetrics()).totalInkVolume;
      await window.__marbling!.applyOp({
        type: 'drop',
        x: 0.5,
        y: 0.5,
        radius: 0.04,
        thickness: 0.6,
        pigment: 2,
        mode: 'physics',
      });
      const obsDropMetrics = await window.__marbling!.getMetrics();

      // 5. Analytic drop after splat-dye matches identically between getMetrics-interleaved run and runRecipe replay
      await window.__marbling!.runRecipe([
        {
          type: 'config',
          patch: { simRes: 64, inkRes: 128, bcX: 'walled', bcY: 'walled', surfacePressure: 1.5, dropMode: 'analytic' },
        },
        { type: 'preset', name: 'swirl', keepBoundaries: true },
        { type: 'clear-ink' },
      ]);
      await window.__marbling!.applyOp({ type: 'splat-dye', x: 0.3, y: 0.3, radius: 0.25, pigment: 3 });
      await window.__marbling!.getMetrics(); // simulates interactive 4 Hz diagnostics poll
      await window.__marbling!.applyOp({
        type: 'drop',
        x: 0.7,
        y: 0.7,
        radius: 0.09,
        thickness: 0.6,
        pigment: 0,
        mode: 'analytic',
      });
      const liveThick = await window.__marbling!.readField('thickness');
      const exported = window.__marbling!.exportRecipe();
      await window.__marbling!.runRecipe(exported);
      const replayThick = await window.__marbling!.readField('thickness');
      let maxReplayDiff = 0;
      for (let i = 0; i < liveThick.length; i++) {
        maxReplayDiff = Math.max(maxReplayDiff, Math.abs(liveThick[i] - replayThick[i]));
      }

      return {
        lowClear,
        highClear,
        rtPaper: rtCfg.paperColor,
        rtDens0: rtCfg.pigments[0].density,
        rtDens1: rtCfg.pigments[1].density,
        rtKe: rtMetrics.kineticEnergy,
        stoneNumColors,
        rejectedBadPaper,
        rejectedBadPigment,
        maxPDiff,
        obsDropNans: obsDropMetrics.nanCount,
        obsDropVolDelta: Math.abs(obsDropMetrics.totalInkVolume - volPreObsDrop),
        maxReplayDiff,
        errors: window.__marbling!.getErrors(),
      };
    });

    expect(res.errors).toEqual([]);
    expect(consoleErrors).toEqual([]);
    expect(pageErrors).toEqual([]);
    expect(res.lowClear.exportedClearSurf).toBeCloseTo(0.35, 5);
    expect(res.highClear.exportedClearSurf).toBeCloseTo(3.0, 5);
    expect(res.highClear.maxDist).toBeGreaterThan(res.lowClear.maxDist + 0.005);
    expect(res.rtPaper).toBe('#ffffff');
    expect(res.rtDens0).toBe(-1);
    expect(res.rtDens1).toBe(1);
    expect(res.rtKe).toBeGreaterThan(1e-4);
    expect(res.stoneNumColors).toBe(3);
    expect(res.rejectedBadPaper).toBe(true);
    expect(res.rejectedBadPigment).toBe(true);
    expect(res.maxPDiff).toBe(0);
    expect(res.obsDropNans).toBe(0);
    expect(res.obsDropVolDelta).toBeLessThan(1e-5);
    expect(res.maxReplayDiff).toBeLessThan(1e-5);
  });

  it('enforces parametric obstacle topology & BC pruning, conserves volume for physics & analytic drops around obstacles, preserves physics in refreshColors, protects live palette in splat-dye, and keeps getMetrics pure for analytic replay', async () => {
    const res = await page.evaluate(async () => {
      const expectedDropVol = (r: number, h: number) => Math.PI * r * r * h;

      // 1a. Rejects dividing walls under walled/walled and prunes periodic-only walls when switching to inflow
      await window.__marbling!.runRecipe([
        {
          type: 'config',
          patch: {
            simRes: 64,
            inkRes: 128,
            bcX: 'walled',
            bcY: 'walled',
            dropMode: 'physics',
            surfacePressure: 0,
          },
        },
        { type: 'preset', name: 'stone', keepBoundaries: true },
        { type: 'clear-ink' },
      ]);
      let rejectedDividingWall = false;
      try {
        await window.__marbling!.applyOp({
          type: 'set-obstacles',
          obstacles: [
            { shape: 'ellipse', x: 0.5, y: 0.25, radius: 0.25, aspect: 0.2, angle: Math.PI / 2 },
            { shape: 'ellipse', x: 0.5, y: 0.75, radius: 0.25, aspect: 0.2, angle: Math.PI / 2 },
          ],
        });
      } catch {
        rejectedDividingWall = true;
      }

      // Valid under periodic X, pruned to 1 obstacle when switching bcX to inflow
      await window.__marbling!.setConfig({ bcX: 'periodic', bcY: 'walled' });
      await window.__marbling!.applyOp({
        type: 'set-obstacles',
        obstacles: [
          { shape: 'ellipse', x: 0.5, y: 0.25, radius: 0.25, aspect: 0.2, angle: Math.PI / 2 },
          { shape: 'ellipse', x: 0.5, y: 0.75, radius: 0.25, aspect: 0.2, angle: Math.PI / 2 },
        ],
      });
      const prePruneCount = window.__marbling!.getObstacles().length;
      await window.__marbling!.setConfig({ bcX: 'inflow' });
      const postPruneCount = window.__marbling!.getObstacles().length;

      // 1b. Physics drops in a walled tray with ellipse + tilted airfoil conserve volume < 2% with zero NaNs
      await window.__marbling!.runRecipe([
        { type: 'config', patch: { bcX: 'walled', bcY: 'walled', dropMode: 'physics', surfacePressure: 0 } },
        { type: 'clear-ink' },
        {
          type: 'set-obstacles',
          obstacles: [
            { shape: 'ellipse', x: 0.65, y: 0.35, radius: 0.12, aspect: 0.4, angle: 0.4 },
            { shape: 'airfoil', x: 0.6, y: 0.72, radius: 0.14, aspect: 0.24, angle: -0.25 },
          ],
        },
        { type: 'drop', x: 0.25, y: 0.5, radius: 0.08, thickness: 0.7, pigment: 0, mode: 'physics' },
        { type: 'drop', x: 0.32, y: 0.42, radius: 0.065, thickness: 0.6, pigment: 1, mode: 'physics' },
      ]);
      const paraDropMetrics = await window.__marbling!.getMetrics();
      const paraDropVolExpected = expectedDropVol(0.08, 0.7) + expectedDropVol(0.065, 0.6);
      const foilCenterThick = await window.__marbling!.readField('thickness', {
        x: Math.floor(0.6 * 128),
        y: Math.floor(0.72 * 128),
        width: 1,
        height: 1,
      });
      const maxFoilCenterInk = Math.max(...foilCenterThick);

      // 2. refreshColors() preserves Rayleigh-Taylor densities & custom surfactant
      await window.__marbling!.loadPreset('rayleigh-taylor');
      await window.__marbling!.setConfig({ simRes: 64, inkRes: 128 });
      const rtPrePigments = window.__marbling!.getConfig().pigments;
      rtPrePigments[0].surfactant = 2.25;
      await window.__marbling!.setConfig({ pigments: rtPrePigments });
      const rtPreColors = rtPrePigments.map((p) => p.color);
      await window.__marbling!.refreshColors('marbling');
      const rtPostCfg = window.__marbling!.getConfig();
      const rtPostMetrics = await window.__marbling!.step(60);

      // 3. splat-dye paints directly into 8-pigment slots without mutating the palette
      await window.__marbling!.loadPreset('swirl');
      await window.__marbling!.setConfig({ simRes: 64, inkRes: 128 });
      const swirlOrigPigments = window.__marbling!.getConfig().pigments;
      const topStripBefore = await window.__marbling!.readField('dye', { x: 0, y: 96, width: 128, height: 32 });
      for (let k = 0; k < 6; k++) {
        await window.__marbling!.applyOp({
          type: 'splat-dye',
          x: 0.12 + k * 0.15,
          y: 0.15,
          radius: 0.04,
          pigment: k,
        });
      }
      const swirlAfterSplatPigments = window.__marbling!.getConfig().pigments;
      const topStripAfter = await window.__marbling!.readField('dye', { x: 0, y: 96, width: 128, height: 32 });
      let maxTopRecolorDiff = 0;
      for (let i = 0; i < topStripBefore.length; i += 4) {
        maxTopRecolorDiff = Math.max(
          maxTopRecolorDiff,
          Math.abs(topStripBefore[i] - topStripAfter[i]),
          Math.abs(topStripBefore[i + 1] - topStripAfter[i + 1]),
          Math.abs(topStripBefore[i + 2] - topStripAfter[i + 2]),
        );
      }
      const activeSlotsUnchanged = swirlOrigPigments.every(
        (orig, idx) => orig.color === swirlAfterSplatPigments[idx].color && orig.opacity === swirlAfterSplatPigments[idx].opacity,
      );
      const editedPigments = window.__marbling!.getConfig().pigments;
      editedPigments[0].color = '#123456';
      await window.__marbling!.setConfig({ pigments: editedPigments });
      await window.__marbling!.reset();
      const swirlResetPigments = window.__marbling!.getConfig().pigments;
      const allSlotsPreservedOnReset =
        swirlResetPigments[0].color === '#123456' &&
        swirlOrigPigments.slice(1).every(
          (orig, idx) =>
            orig.color === swirlResetPigments[idx + 1].color &&
            Math.abs(orig.opacity - swirlResetPigments[idx + 1].opacity) < 1e-6,
        );
      await window.__marbling!.applyOp({ type: 'splat-dye', x: 0.2, y: 0.2, radius: 0.04, pigment: 7 });
      await window.__marbling!.applyOp({ type: 'clear-ink' });
      const swirlClearInkPigments = window.__marbling!.getConfig().pigments;
      const slot7PreservedOnClearInk = swirlClearInkPigments[7].color === swirlOrigPigments[7].color;

      // 4. Interleaved getMetrics() polls do NOT alter subsequent analytic drop sizes (live vs runRecipe bit-exact)
      await window.__marbling!.runRecipe([
        {
          type: 'config',
          patch: {
            simRes: 64,
            inkRes: 128,
            bcX: 'walled',
            bcY: 'walled',
            dropMode: 'analytic',
            surfacePressure: 1.5,
            numDrops: 12,
            dropRadius: 0.07,
            dropThickness: 0.65,
            seed: 42,
          },
        },
        { type: 'preset', name: 'stone', keepBoundaries: true },
      ]);
      await window.__marbling!.getMetrics();
      await window.__marbling!.applyOp({ type: 'drop', x: 0.3, y: 0.35, radius: 0.08, thickness: 0.7, pigment: 0, mode: 'analytic' });
      await window.__marbling!.getMetrics();
      await window.__marbling!.applyOp({ type: 'drop', x: 0.65, y: 0.45, radius: 0.085, thickness: 0.65, pigment: 1, mode: 'analytic' });
      await window.__marbling!.getMetrics();
      await window.__marbling!.applyOp({ type: 'suminagashi', x: 0.48, y: 0.68, radius: 0.055, rings: 3, pigment: 2, mode: 'analytic' });
      await window.__marbling!.getMetrics();
      await window.__marbling!.applyOp({ type: 'stir', x0: 0.2, y0: 0.2, x1: 0.8, y1: 0.8, radius: 0.1, strength: 2.0 });
      await window.__marbling!.step(12);
      const liveMultiThick = await window.__marbling!.readField('thickness');
      const exportedMulti = window.__marbling!.exportRecipe();
      await window.__marbling!.loadPreset('swirl');
      await window.__marbling!.runRecipe(exportedMulti);
      const replayMultiThick = await window.__marbling!.readField('thickness');
      let maxMultiReplayDiff = 0;
      for (let i = 0; i < liveMultiThick.length; i++) {
        maxMultiReplayDiff = Math.max(maxMultiReplayDiff, Math.abs(liveMultiThick[i] - replayMultiThick[i]));
      }

      // 5. Analytic drops & generate-stone automatically route around obstacles and conserve ink volume (< 2%)
      await window.__marbling!.runRecipe([
        {
          type: 'config',
          patch: {
            simRes: 64,
            inkRes: 128,
            bcX: 'walled',
            bcY: 'walled',
            dropMode: 'analytic',
            surfacePressure: 0,
          },
        },
        { type: 'preset', name: 'stone', keepBoundaries: true },
        { type: 'clear-ink' },
        { type: 'add-obstacle', obstacle: { shape: 'circle', x: 0.5, y: 0.5, radius: 0.12 } },
      ]);
      for (let k = 0; k < 8; k++) {
        await window.__marbling!.applyOp({
          type: 'drop',
          x: 0.3,
          y: 0.5,
          radius: 0.09,
          thickness: 1.0,
          pigment: k % 4,
          mode: 'analytic',
        });
      }
      const obsAnalyticMetrics = await window.__marbling!.getMetrics();
      const obsAnalyticExpected = 8 * expectedDropVol(0.09, 1.0);

      // generate-stone with obstacle present stays finite and leaves solid obstacle interior ink-free
      await window.__marbling!.applyOp({
        type: 'generate-stone',
        numDrops: 8,
        dropRadius: 0.065,
        dropThickness: 0.6,
        seed: 123,
        clearFirst: true,
      });
      const obsStoneMetrics = await window.__marbling!.getMetrics();
      const obsCenterThick = await window.__marbling!.readField('thickness', { x: 62, y: 62, width: 4, height: 4 });
      let maxObsCenterInk = 0;
      for (let i = 0; i < obsCenterThick.length; i++) {
        maxObsCenterInk = Math.max(maxObsCenterInk, Math.abs(obsCenterThick[i]));
      }

      return {
        rejectedDividingWall,
        prePruneCount,
        postPruneCount,
        paraDropNans: paraDropMetrics.nanCount,
        paraDropRelErr: Math.abs(paraDropMetrics.totalInkVolume - paraDropVolExpected) / paraDropVolExpected,
        maxFoilCenterInk,
        rtColorChanged: rtPostCfg.pigments[0].color !== rtPreColors[0] || rtPostCfg.pigments[1].color !== rtPreColors[1],
        rtDens0: rtPostCfg.pigments[0].density,
        rtDens1: rtPostCfg.pigments[1].density,
        rtSurf0: rtPostCfg.pigments[0].surfactant,
        rtKe: rtPostMetrics.kineticEnergy,
        rtNans: rtPostMetrics.nanCount,
        activeSlotsUnchanged,
        maxTopRecolorDiff,
        allSlotsPreservedOnReset,
        slot7PreservedOnClearInk,
        maxMultiReplayDiff,
        obsAnalyticNans: obsAnalyticMetrics.nanCount,
        obsAnalyticRelErr: Math.abs(obsAnalyticMetrics.totalInkVolume - obsAnalyticExpected) / obsAnalyticExpected,
        obsStoneNans: obsStoneMetrics.nanCount,
        obsStoneVol: obsStoneMetrics.totalInkVolume,
        maxObsCenterInk,
        errors: window.__marbling!.getErrors(),
      };
    });

    expect(res.errors).toEqual([]);
    expect(consoleErrors).toEqual([]);
    expect(pageErrors).toEqual([]);
    // 1a. Rejects dividing wall & prunes periodic-only wall on inflow switch
    expect(res.rejectedDividingWall).toBe(true);
    expect(res.prePruneCount).toBe(2);
    expect(res.postPruneCount).toBe(1);
    // 1b. Physics drops around ellipse + airfoil conserve volume & keep obstacle interior clear
    expect(res.paraDropNans).toBe(0);
    expect(res.paraDropRelErr).toBeLessThan(0.02);
    expect(res.maxFoilCenterInk).toBeLessThan(1e-6);
    // 2. refreshColors preserves RT physics & surfactant
    expect(res.rtColorChanged).toBe(true);
    expect(res.rtDens0).toBe(-1);
    expect(res.rtDens1).toBe(1);
    expect(res.rtSurf0).toBeCloseTo(2.25, 6);
    expect(res.rtNans).toBe(0);
    expect(res.rtKe).toBeGreaterThan(0.005);
    // 3. splat-dye palette preservation across single-slot edits, reset & clear-ink
    expect(res.activeSlotsUnchanged).toBe(true);
    expect(res.maxTopRecolorDiff).toBeLessThan(1e-5);
    expect(res.allSlotsPreservedOnReset).toBe(true);
    expect(res.slot7PreservedOnClearInk).toBe(true);
    // 4. getMetrics purity for analytic drop replay
    expect(res.maxMultiReplayDiff).toBeLessThan(1e-5);
    // 5. Analytic drops & stone near obstacle conserve volume
    expect(res.obsAnalyticNans).toBe(0);
    expect(res.obsAnalyticRelErr).toBeLessThan(0.02);
    expect(res.obsStoneNans).toBe(0);
    expect(res.obsStoneVol).toBeGreaterThan(0.02);
    expect(res.maxObsCenterInk).toBeLessThan(1e-6);
  });

  it('paints directly into 8-pigment palette slots with the Dye tool, preserves palette & inflow channels, supports live recoloring, validates ops, and previews active palette color on cursor ring', async () => {
    // 1. Direct pigment-slot Dye painting writes to all 8 channels and never mutates palette
    const paletteRes = await page.evaluate(async () => {
      await window.__marbling!.setConfig({ simRes: 64, inkRes: 128, activePigment: -1 });
      await window.__marbling!.loadPreset('channel-obstacle');
      const before = window.__marbling!.getConfig().pigments.map((p) => ({
        color: p.color,
        opacity: p.opacity,
      }));
      await window.__marbling!.applyOp({ type: 'clear-ink' });
      await window.__marbling!.setConfig({ inflowSpeed: 1.5 });
      await window.__marbling!.step(30);

      const coords: Array<[number, number]> = [];
      for (let slot = 0; slot < 8; slot++) {
        const sx = 0.42 + (slot % 4) * 0.14;
        const sy = 0.25 + Math.floor(slot / 4) * 0.5;
        coords.push([sx, sy]);
        await window.__marbling!.applyOp({
          type: 'splat-dye',
          x: sx,
          y: sy,
          radius: 0.035,
          pigment: slot,
        });
      }

      const slotValues: number[] = [];
      for (let slot = 0; slot < 8; slot++) {
        const px = Math.floor(coords[slot][0] * 128);
        const py = Math.floor(coords[slot][1] * 128);
        const sample = await window.__marbling!.readField('thickness', { x: px, y: py, width: 1, height: 1 });
        slotValues.push(sample[slot]);
      }

      const after = window.__marbling!.getConfig().pigments.map((p) => ({
        color: p.color,
        opacity: p.opacity,
      }));

      // Validate rejected splat-dye inputs and removed dyeColor config key
      const rejected: string[] = [];
      const badCalls: Array<[string, () => Promise<unknown>]> = [
        ['pigment=-1', () => window.__marbling!.applyOp({ type: 'splat-dye', x: 0.5, y: 0.5, radius: 0.05, pigment: -1 })],
        ['pigment=8', () => window.__marbling!.applyOp({ type: 'splat-dye', x: 0.5, y: 0.5, radius: 0.05, pigment: 8 })],
        ['pigment=1.5', () => window.__marbling!.applyOp({ type: 'splat-dye', x: 0.5, y: 0.5, radius: 0.05, pigment: 1.5 })],
        ['pigment=NaN', () => window.__marbling!.applyOp({ type: 'splat-dye', x: 0.5, y: 0.5, radius: 0.05, pigment: Number.NaN })],
        ['thickness=0', () => window.__marbling!.applyOp({ type: 'splat-dye', x: 0.5, y: 0.5, radius: 0.05, thickness: 0 })],
        ['thickness=-1', () => window.__marbling!.applyOp({ type: 'splat-dye', x: 0.5, y: 0.5, radius: 0.05, thickness: -1 })],
        ['thickness=NaN', () => window.__marbling!.applyOp({ type: 'splat-dye', x: 0.5, y: 0.5, radius: 0.05, thickness: Number.NaN })],
        ['thickness=Inf', () => window.__marbling!.applyOp({ type: 'splat-dye', x: 0.5, y: 0.5, radius: 0.05, thickness: Number.POSITIVE_INFINITY })],
        [
          'legacy-color',
          () =>
            window.__marbling!.applyOp({
              type: 'splat-dye',
              x: 0.5,
              y: 0.5,
              radius: 0.05,
              color: [1, 0, 0],
            } as unknown as RecipeOp),
        ],
        [
          'removed-dyeColor',
          () => window.__marbling!.setConfig({ dyeColor: '#ff0000' } as Record<string, unknown>),
        ],
      ];
      for (const [label, fn] of badCalls) {
        try {
          await fn();
        } catch {
          rejected.push(label);
        }
      }

      return { before, after, slotValues, rejected, expectedRejected: badCalls.map(([l]) => l), errors: window.__marbling!.getErrors() };
    });

    expect(paletteRes.errors).toEqual([]);
    expect(paletteRes.after).toEqual(paletteRes.before);
    expect(paletteRes.rejected).toEqual(paletteRes.expectedRejected);
    for (let slot = 0; slot < 8; slot++) {
      expect(paletteRes.slotValues[slot], `slot ${slot} thickness`).toBeGreaterThan(0.8);
    }

    // 2. Omitting pigment auto-cycles and wraps through 0..numColors-1, honors custom thickness,
    //    exports resolved slots for bit-exact replay, and updates painted regions live when palette colors change
    const cycleRes = await page.evaluate(async () => {
      await window.__marbling!.setConfig({ simRes: 64, inkRes: 128 });
      await window.__marbling!.loadPreset('swirl');
      await window.__marbling!.setConfig({ activePigment: -1, numColors: 3 });
      await window.__marbling!.applyOp({ type: 'clear-ink' });
      await window.__marbling!.applyOp({ type: 'splat-dye', x: 0.2, y: 0.5, radius: 0.06 });
      await window.__marbling!.applyOp({ type: 'splat-dye', x: 0.4, y: 0.5, radius: 0.06 });
      await window.__marbling!.applyOp({ type: 'splat-dye', x: 0.6, y: 0.5, radius: 0.06 });
      await window.__marbling!.applyOp({ type: 'splat-dye', x: 0.8, y: 0.5, radius: 0.06, thickness: 2.5 });

      const exported = window.__marbling!.exportRecipe();
      const splatOps = exported.filter((op) => op.type === 'splat-dye');
      const thickBefore = await window.__marbling!.readField('thickness');
      const customSpot = await window.__marbling!.readField('thickness', {
        x: Math.floor(0.8 * 128),
        y: 64,
        width: 1,
        height: 1,
      });

      // Live recoloring updates rendered dye while keeping thickness identical
      const recolored = window.__marbling!.getConfig().pigments;
      recolored[0].color = '#00ff88';
      recolored[0].opacity = 1.0;
      await window.__marbling!.applyOp({ type: 'set-palette', pigments: recolored });
      const dyeSpot0 = await window.__marbling!.readField('dye', {
        x: Math.floor(0.2 * 128),
        y: 64,
        width: 1,
        height: 1,
      });
      const thickAfterRecolor = await window.__marbling!.readField('thickness');

      await window.__marbling!.loadPreset('stone');
      await window.__marbling!.runRecipe(exported);
      const thickReplay = await window.__marbling!.readField('thickness');

      let maxRecolorThickDiff = 0;
      let maxReplayThickDiff = 0;
      for (let i = 0; i < thickBefore.length; i++) {
        maxRecolorThickDiff = Math.max(maxRecolorThickDiff, Math.abs(thickBefore[i] - thickAfterRecolor[i]));
        maxReplayThickDiff = Math.max(maxReplayThickDiff, Math.abs(thickBefore[i] - thickReplay[i]));
      }

      return {
        loggedPigments: splatOps.map((op) => op.pigment),
        loggedThicknesses: splatOps.map((op) => op.thickness),
        customSpotThick0: customSpot[0],
        dyeSpot0: Array.from(dyeSpot0),
        maxRecolorThickDiff,
        maxReplayThickDiff,
        errors: window.__marbling!.getErrors(),
      };
    });

    expect(cycleRes.errors).toEqual([]);
    expect(cycleRes.loggedPigments).toEqual([0, 1, 2, 0]);
    expect(cycleRes.loggedThicknesses).toEqual([1, 1, 1, 2.5]);
    expect(cycleRes.customSpotThick0).toBeGreaterThan(2.2);
    expect(cycleRes.customSpotThick0).toBeLessThanOrEqual(2.51);
    expect(cycleRes.maxRecolorThickDiff).toBe(0);
    expect(cycleRes.maxReplayThickDiff).toBeLessThan(1e-5);
    expect(cycleRes.dyeSpot0[1]).toBeGreaterThan(0.95);
    expect(cycleRes.dyeSpot0[0]).toBeLessThan(0.05);

    // 3. Interactive Dye tool previews active palette pigment color, locks cursor ring during Auto Cycle drag,
    //    and advances to the next cycled pigment on pointerup
    await page.evaluate(async () => {
      const pigments = window.__marbling!.getConfig().pigments;
      pigments[0].color = '#ff2244';
      pigments[1].color = '#2266ff';
      pigments[2].color = '#00ffaa';
      await window.__marbling!.setConfig({ activePigment: 2, pigments });
      await window.__marbling!.applyOp({ type: 'clear-ink' });
    });
    await page.click('[data-tool-id="dye"]');

    const rect = await page.evaluate(() => {
      const r = document.getElementById('marbling-canvas')!.getBoundingClientRect();
      return { left: r.left, top: r.top, width: r.width, height: r.height };
    });
    const cx = rect.left + 0.5 * rect.width;
    const cy = rect.top + 0.5 * rect.height;

    await page.mouse.move(cx, cy);
    await page.waitForFunction(() => {
      const ring = document.getElementById('cursor-ring');
      return Boolean(ring && ring.style.display === 'block');
    });
    const pinnedCursor = await page.evaluate(() => {
      const ring = document.getElementById('cursor-ring')!;
      return {
        borderStyle: ring.style.borderStyle,
        borderColor: getComputedStyle(ring).borderTopColor,
      };
    });
    expect(pinnedCursor.borderStyle).toBe('solid');
    expect(pinnedCursor.borderColor).toBe('rgb(0, 255, 170)');

    await page.mouse.click(cx, cy);
    const centerThick = await page.evaluate(async () => {
      await window.__marbling!.getMetrics();
      return window.__marbling!.readField('thickness', { x: 64, y: 64, width: 1, height: 1 });
    });
    expect(centerThick[2]).toBeGreaterThan(0.8);

    // Switch to Auto Cycle (-1) starting at slot 0: ring shows slot 0 before & during drag, advances to slot 1 on pointerup
    await page.evaluate(async () => {
      await window.__marbling!.applyOp({ type: 'preset', name: 'swirl', keepPalette: true });
      await window.__marbling!.setConfig({ activePigment: -1, numColors: 3 });
      await window.__marbling!.applyOp({ type: 'clear-ink' });
    });
    await page.mouse.move(rect.left + 0.3 * rect.width, cy);
    const preDragColor = await page.evaluate(() => getComputedStyle(document.getElementById('cursor-ring')!).borderTopColor);
    await page.mouse.down();
    await page.mouse.move(rect.left + 0.45 * rect.width, cy, { steps: 3 });
    const midDragColor = await page.evaluate(() => getComputedStyle(document.getElementById('cursor-ring')!).borderTopColor);
    await page.mouse.up();
    const postDragColor = await page.evaluate(() => getComputedStyle(document.getElementById('cursor-ring')!).borderTopColor);

    const dragCheck = await page.evaluate(async () => {
      await window.__marbling!.getMetrics();
      const s = await window.__marbling!.readField('thickness', {
        x: Math.floor(0.45 * 128),
        y: 64,
        width: 1,
        height: 1,
      });
      return { slot0: s[0], slot1: s[1] };
    });

    expect(preDragColor).toBe('rgb(255, 34, 68)');
    expect(midDragColor).toBe('rgb(255, 34, 68)');
    expect(postDragColor).toBe('rgb(34, 102, 255)');
    expect(dragCheck.slot0).toBeGreaterThan(0.8);
    expect(dragCheck.slot1).toBeLessThan(1e-4);

    expect(await page.evaluate(() => window.__marbling!.getErrors())).toEqual([]);
    expect(consoleErrors).toEqual([]);
    expect(pageErrors).toEqual([]);
  });
});

