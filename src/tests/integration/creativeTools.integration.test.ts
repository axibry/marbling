import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { inflateSync } from 'node:zlib';
import type { Page } from 'playwright-core';
import { afterAll, beforeAll, beforeEach, describe, expect, it } from 'vitest';
import { launchHeadlessWebGpu, type HeadlessWebGpuHarness } from '../../../scripts/webgpuBrowser';
import { dataUrlToBytes, readPngDpi } from '../../sim/pngMetadata';
import {
  decodeRgbaToVelocityField,
  generatePresetVelocityField,
} from '../../sim/velocityField';
import {
  defaultMaxDivergenceLimit,
  type CombPatternName,
  type VelocityBrushMode,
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

function imageEdgeEnergy(rgba: Uint8Array, w: number, h: number): number {
  let sum = 0;
  for (let y = 0; y < h - 1; y++) {
    for (let x = 0; x < w - 1; x++) {
      const i = (y * w + x) * 4;
      const r = (y * w + x + 1) * 4;
      const d = ((y + 1) * w + x) * 4;
      sum +=
        Math.abs(rgba[i] - rgba[r]) +
        Math.abs(rgba[i + 1] - rgba[r + 1]) +
        Math.abs(rgba[i + 2] - rgba[r + 2]) +
        Math.abs(rgba[i] - rgba[d]) +
        Math.abs(rgba[i + 1] - rgba[d + 1]) +
        Math.abs(rgba[i + 2] - rgba[d + 2]);
    }
  }
  return sum / Math.max(1, (w - 1) * (h - 1));
}

describe('WebGPU Milestone 6: Creative tooling extensions suite', () => {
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
            numDrops: 32,
            dropRadius: 0.075,
            dropThickness: 0.65,
            combMode: 'analytic',
            tiledPreview: false,
            damping: 0.04,
            viscosity: 0,
            buoyancy: 0,
            shearJetStrength: 0,
            thicknessViscosity: 0,
            inkDiffusion: 0,
            mgpcgIters: 10,
            seed: 42,
            bcX: 'periodic',
            bcY: 'periodic',
          },
        },
        { type: 'preset', name: 'stone', keepBoundaries: true },
      ]);
    });
  });

  afterAll(async () => {
    await page?.close();
    await harness?.close();
  });

  it('conserves ink volume < 1.5%, retains L2 sharpness, and keeps velocity zero across truchet, hexagonal, and hyperbolic combing tilings on periodic and walled domains', async () => {
    const patterns: CombPatternName[] = ['truchet', 'hexagonal', 'hyperbolic'];
    const res = await page.evaluate(async (patternList) => {
      const m = window.__marbling!;
      const runDomain = async (bc: 'periodic' | 'walled') => {
        await m.runRecipe([
          { type: 'config', patch: { bcX: bc, bcY: bc, seed: 42 } },
          { type: 'preset', name: 'stone', keepBoundaries: true },
        ]);
        const baseMetrics = await m.getMetrics();
        const baseThick = await m.readField('thickness');
        let baseL2 = 0;
        for (let i = 0; i < baseThick.length; i++) baseL2 += baseThick[i] * baseThick[i];

        const out = [];
        for (const name of patternList) {
          await m.applyCombPattern(name, { mode: 'analytic' });
          const after = await m.getMetrics();
          const thick = await m.readField('thickness');
          let absDiff = 0;
          let afterL2 = 0;
          for (let i = 0; i < thick.length; i++) {
            absDiff += Math.abs(thick[i] - baseThick[i]);
            afterL2 += thick[i] * thick[i];
          }
          out.push({
            bc,
            name,
            relVolErr:
              Math.abs(after.totalInkVolume - baseMetrics.totalInkVolume) /
              Math.max(baseMetrics.totalInkVolume, 1e-6),
            l2Retention: afterL2 / Math.max(baseL2, 1e-9),
            maxSpeed: after.maxSpeed,
            nanCount: after.nanCount,
            meanPixelDiff: absDiff / (128 * 128),
            gpuErrors: m.getErrors().length,
          });
          await m.undo();
        }
        return out;
      };
      return [...(await runDomain('periodic')), ...(await runDomain('walled'))];
    }, patterns);

    expect(consoleErrors).toEqual([]);
    expect(pageErrors).toEqual([]);
    for (const r of res) {
      expect(r.gpuErrors, `${r.bc}/${r.name} gpuErrors`).toBe(0);
      expect(r.nanCount, `${r.bc}/${r.name} nanCount`).toBe(0);
      expect(r.maxSpeed, `${r.bc}/${r.name} maxSpeed`).toBe(0);
      expect(r.relVolErr, `${r.bc}/${r.name} relVolErr`).toBeLessThan(0.015);
      expect(r.meanPixelDiff, `${r.bc}/${r.name} meanPixelDiff`).toBeGreaterThan(0.015);
      expect(r.l2Retention, `${r.bc}/${r.name} l2Retention`).toBeGreaterThan(0.78);
    }
  });

  it('supports all direct velocity-field brushes, vector-field imports (preset/rg-vector/luma-curl), interactive Vel tool sign flip, and exact recipe replay', async () => {
    const lattice = generatePresetVelocityField('vortex-lattice', 32, 1.4);
    const burst = generatePresetVelocityField('radial-burst', 32, 1.4);
    // Synthetic RG flow-map (rightward jet top, leftward jet bottom)
    const rgW = 8;
    const rgH = 8;
    const rgBytes = new Uint8ClampedArray(rgW * rgH * 4);
    for (let y = 0; y < rgH; y++) {
      for (let x = 0; x < rgW; x++) {
        const i = (y * rgW + x) * 4;
        rgBytes[i] = y < rgH / 2 ? 220 : 35;
        rgBytes[i + 1] = 128;
        rgBytes[i + 2] = 0;
        rgBytes[i + 3] = 255;
      }
    }
    const rgField = decodeRgbaToVelocityField(rgBytes, rgW, rgH, {
      mode: 'rg-vector',
      maxRes: 16,
      strength: 1.2,
      blend: 'add',
      label: 'rg',
    });

    // Synthetic radial luminance bump for luma-curl
    const lumBytes = new Uint8ClampedArray(rgW * rgH * 4);
    for (let y = 0; y < rgH; y++) {
      for (let x = 0; x < rgW; x++) {
        const d = Math.hypot((x + 0.5) / rgW - 0.5, (y + 0.5) / rgH - 0.5);
        const l = Math.round(255 * Math.exp(-d * d * 12));
        const i = (y * rgW + x) * 4;
        lumBytes[i] = l;
        lumBytes[i + 1] = l;
        lumBytes[i + 2] = l;
        lumBytes[i + 3] = 255;
      }
    }
    const curlField = decodeRgbaToVelocityField(lumBytes, rgW, rgH, {
      mode: 'luma-curl',
      maxRes: 16,
      strength: 1.2,
      blend: 'add',
      label: 'curl',
    });

    const brushModes: VelocityBrushMode[] = [
      'vortex-cw',
      'vortex-ccw',
      'radial-out',
      'radial-in',
      'directional',
    ];

    const res = await page.evaluate(
      async ({ modes, lat, brst, rg, curl }) => {
        const m = window.__marbling!;
        const results = [];
        for (const mode of modes) {
          await m.runRecipe([
            { type: 'config', patch: { simRes: 64, inkRes: 128, bcX: 'periodic', bcY: 'periodic' } },
            { type: 'preset', name: 'stone', keepBoundaries: true },
            {
              type: 'velocity-brush',
              x0: 0.45,
              y0: 0.5,
              x1: 0.55,
              y1: 0.52,
              radius: 0.12,
              strength: 1.5,
              mode,
            },
          ]);
          const met = await m.getMetrics();
          results.push({ label: mode, maxDiv: met.maxDivergence, maxSpeed: met.maxSpeed, nanCount: met.nanCount });
        }

        for (const [label, field] of [
          ['vortex-lattice', lat],
          ['radial-burst', brst],
          ['rg-vector', rg],
          ['luma-curl', curl],
        ] as const) {
          await m.runRecipe([
            { type: 'config', patch: { simRes: 64, inkRes: 128, bcX: 'periodic', bcY: 'periodic' } },
            { type: 'preset', name: 'stone', keepBoundaries: true },
          ]);
          await m.applyVelocityField(field);
          const met = await m.getMetrics();
          results.push({ label, maxDiv: met.maxDivergence, maxSpeed: met.maxSpeed, nanCount: met.nanCount });
        }

        // Exact replay parity test
        await m.runRecipe([
          { type: 'config', patch: { simRes: 64, inkRes: 128, bcX: 'periodic', bcY: 'periodic' } },
          { type: 'preset', name: 'stone', keepBoundaries: true },
        ]);
        await m.applyVelocityField(lat);
        await m.step(4);
        const uBefore = await m.readField('u');
        const recipe = m.exportRecipe();
        await m.importRecipeJson(JSON.stringify(recipe));
        const uAfter = await m.readField('u');
        let maxUDiff = 0;
        for (let i = 0; i < uBefore.length; i++) {
          maxUDiff = Math.max(maxUDiff, Math.abs(uBefore[i] - uAfter[i]));
        }

        return { results, maxUDiff, gpuErrors: m.getErrors().length };
      },
      { modes: brushModes, lat: lattice, brst: burst, rg: rgField, curl: curlField },
    );

    expect(consoleErrors).toEqual([]);
    expect(pageErrors).toEqual([]);
    expect(res.gpuErrors).toBe(0);
    for (const r of res.results) {
      expect(r.nanCount, `${r.label} nanCount`).toBe(0);
      expect(r.maxSpeed, `${r.label} maxSpeed`).toBeGreaterThan(0.05);
      expect(r.maxDiv, `${r.label} maxDivergence`).toBeLessThanOrEqual(
        defaultMaxDivergenceLimit(64, r.maxSpeed),
      );
    }
    expect(res.maxUDiff).toBeLessThan(1e-5);

    // Interactive Vel tool via '7' hotkey: normal vortex-cw vs right-click sign flip (vortex-ccw)
    await page.evaluate(async () => {
      const m = window.__marbling!;
      await m.setConfig({ velocityBrushMode: 'vortex-cw', brushRadius: 0.12, velocityFieldStrength: 1.8 });
      await m.runRecipe([
        { type: 'config', patch: { simRes: 64, inkRes: 128, bcX: 'periodic', bcY: 'periodic' } },
        { type: 'preset', name: 'stone', keepBoundaries: true },
      ]);
    });
    await page.keyboard.press('7');
    const box = await page.locator('#marbling-canvas').boundingBox();
    expect(box).not.toBeNull();
    const cx = box!.x + box!.width * 0.5;
    const cy = box!.y + box!.height * 0.5;

    // Left-click stamp (vortex-cw)
    await page.mouse.move(cx, cy);
    await page.mouse.down({ button: 'left' });
    await page.mouse.up({ button: 'left' });
    const cwVort = await page.evaluate(async () => {
      const v = await window.__marbling!.readField('vort', { x: 30, y: 30, width: 4, height: 4 });
      return v.reduce((a, b) => a + b, 0) / v.length;
    });

    // Right-click stamp (sign-flipped vortex-ccw) on fresh stone
    await page.evaluate(async () => {
      await window.__marbling!.runRecipe([
        { type: 'config', patch: { simRes: 64, inkRes: 128, bcX: 'periodic', bcY: 'periodic' } },
        { type: 'preset', name: 'stone', keepBoundaries: true },
      ]);
    });
    await page.mouse.move(cx, cy);
    await page.mouse.down({ button: 'right' });
    await page.mouse.up({ button: 'right' });
    const ccwVort = await page.evaluate(async () => {
      const v = await window.__marbling!.readField('vort', { x: 30, y: 30, width: 4, height: 4 });
      return v.reduce((a, b) => a + b, 0) / v.length;
    });

    expect(Math.abs(cwVort)).toBeGreaterThan(0.1);
    expect(cwVort * ccwVort).toBeLessThan(0);
  });

  it('produces pixel-identical tiled vs single-pass PNG exports (incl. edge tiles & 2x2), embeds 300 DPI pHYs, sharpens on replay, and preserves exact live session & muted/future timeline ops', async () => {
    const res = await page.evaluate(async () => {
      const m = window.__marbling!;
      await m.runRecipe([
        { type: 'config', patch: { simRes: 64, inkRes: 64, numDrops: 28, seed: 77, bcX: 'walled', bcY: 'walled' } },
        { type: 'preset', name: 'stone', keepBoundaries: true },
        { type: 'comb-pattern', name: 'truchet', mode: 'analytic' },
      ]);
      // Push a second op (mutable) and undo-anchor op so we verify undo stack & timeline preservation
      await m.applyOp({ type: 'drop', x: 0.5, y: 0.5, radius: 0.08, pigment: 2, thickness: 0.8, mode: 'analytic' });
      const mutedDrop = m.getTimeline().ops.length - 1;
      await m.toggleTimelineOp(mutedDrop, mutedDrop, false);

      // Verify tiled parity (both tiled: false and tiled: true, and odd tileSize: 192)
      const singlePlain = await m.capturePNG({ viewMode: 'dye', tiled: false, size: 512 });
      const tiledPlain256 = await m.exportPrintPNG({ size: 512, dpi: 300, tiled: false, tileSize: 256, replayInkRes: 'current', viewMode: 'dye' });
      const tiledPlain192 = await m.exportPrintPNG({ size: 512, dpi: 300, tiled: false, tileSize: 192, replayInkRes: 'current', viewMode: 'dye' });
      const single2x2 = await m.capturePNG({ viewMode: 'dye', tiled: true, size: 512 });
      const tiled2x2 = await m.exportPrintPNG({ size: 512, dpi: 300, tiled: true, tileSize: 256, replayInkRes: 'current', viewMode: 'dye' });

      // Now replay at higher inkRes (64 -> 256) and confirm live state + muted timeline op + inkReinitCount + undo survive
      const metricsBefore = await m.getMetrics();
      const thickBefore = await m.readField('thickness');
      const timelineBefore = JSON.stringify(m.getTimeline().ops);
      const disabledBefore = m.getTimeline().disabledIndices;
      const undoBefore = m.getUndoDepth();

      const lowExport = await m.exportPrintPNG({ size: 256, dpi: 300, tiled: false, tileSize: 128, replayInkRes: 'current', viewMode: 'dye' });
      const hiExport = await m.exportPrintPNG({ size: 256, dpi: 300, tiled: false, tileSize: 128, replayInkRes: 256, viewMode: 'dye' });

      const metricsAfter = await m.getMetrics();
      const thickAfter = await m.readField('thickness');
      const timelineAfter = JSON.stringify(m.getTimeline().ops);
      const disabledAfter = m.getTimeline().disabledIndices;
      const undoAfter = m.getUndoDepth();

      let maxThickDiff = 0;
      for (let i = 0; i < thickBefore.length; i++) {
        maxThickDiff = Math.max(maxThickDiff, Math.abs(thickAfter[i] - thickBefore[i]));
      }

      const undoWorked = await m.undo();

      return {
        singlePlain,
        tiledPlain256: tiledPlain256.dataUrl,
        tiledPlain192: tiledPlain192.dataUrl,
        single2x2,
        tiled2x2: tiled2x2.dataUrl,
        lowExportUrl: lowExport.dataUrl,
        hiExportUrl: hiExport.dataUrl,
        hiReplayInkRes: hiExport.replayInkRes,
        hiTiles: hiExport.tilesRendered,
        inkResAfter: metricsAfter.inkRes,
        inkReinitSame: metricsAfter.inkReinitCount === metricsBefore.inkReinitCount,
        maxThickDiff,
        timelinePreserved: timelineAfter === timelineBefore,
        disabledPreserved: JSON.stringify(disabledAfter) === JSON.stringify(disabledBefore),
        undoPreserved: undoAfter === undoBefore,
        undoWorked,
        gpuErrors: m.getErrors().length,
      };
    });

    expect(consoleErrors).toEqual([]);
    expect(pageErrors).toEqual([]);
    expect(res.gpuErrors).toBe(0);

    // Check 300 DPI pHYs round-trip
    const dpiPlain = readPngDpi(dataUrlToBytes(res.tiledPlain256));
    expect(dpiPlain).not.toBeNull();
    expect(dpiPlain!.ppmX).toBe(11811);
    expect(dpiPlain!.dpiX).toBeCloseTo(300, 2);
    expect(dpiPlain!.dpiY).toBeCloseTo(300, 2);
    const dpiHi = readPngDpi(dataUrlToBytes(res.hiExportUrl));
    expect(dpiHi).not.toBeNull();
    expect(dpiHi!.ppmX).toBe(11811);
    expect(dpiHi!.dpiX).toBeCloseTo(300, 2);

    // Single-pass vs tiled pixel parity (<= 1 LSB across all pixels)
    const maxDiff = (aUrl: string, bUrl: string) => {
      const a = decodePngRgba(aUrl);
      const b = decodePngRgba(bUrl);
      expect(a.width).toBe(b.width);
      expect(a.height).toBe(b.height);
      let d = 0;
      for (let i = 0; i < a.rgba.length; i++) {
        d = Math.max(d, Math.abs(a.rgba[i] - b.rgba[i]));
      }
      return d;
    };
    expect(maxDiff(res.singlePlain, res.tiledPlain256)).toBeLessThanOrEqual(1);
    expect(maxDiff(res.singlePlain, res.tiledPlain192)).toBeLessThanOrEqual(1);
    expect(maxDiff(res.single2x2, res.tiled2x2)).toBeLessThanOrEqual(1);

    // Higher inkRes replay sharpens edges while preserving live session identically
    const lowDec = decodePngRgba(res.lowExportUrl);
    const hiDec = decodePngRgba(res.hiExportUrl);
    expect(res.hiReplayInkRes).toBe(256);
    expect(res.hiTiles).toBe(4);
    expect(imageEdgeEnergy(hiDec.rgba, hiDec.width, hiDec.height)).toBeGreaterThan(
      imageEdgeEnergy(lowDec.rgba, lowDec.width, lowDec.height) * 1.08,
    );
    expect(res.inkResAfter).toBe(64);
    expect(res.inkReinitSame).toBe(true);
    expect(res.maxThickDiff).toBe(0);
    expect(res.timelinePreserved).toBe(true);
    expect(res.disabledPreserved).toBe(true);
    expect(res.undoPreserved).toBe(true);
    expect(res.undoWorked).toBe(true);
  });

  it('operates the non-destructive operation timeline drawer: inline edit, mute/unmute round-trip, scrub auto-pause, reorder, delete, export filtering, and 1-step undo', async () => {
    await page.evaluate(async () => {
      const m = window.__marbling!;
      await m.runRecipe([
        { type: 'config', patch: { simRes: 64, inkRes: 128, numDrops: 24, bcX: 'walled', bcY: 'walled', seed: 11 } },
        { type: 'preset', name: 'stone', keepBoundaries: true },
        { type: 'comb-pattern', name: 'bouquet', mode: 'analytic' },
        { type: 'drop', x: 0.5, y: 0.5, radius: 0.08, pigment: 1, thickness: 0.7, mode: 'analytic' },
        { type: 'step', count: 2 },
      ]);
    });

    // Starts hidden on load; toggle via History button
    expect(await page.locator('#timeline-dock').isHidden()).toBe(true);
    await page.click('[data-tool-id="timeline"]');
    await page.waitForFunction(() => !document.getElementById('timeline-dock')?.hidden);

    const rowCount = await page.locator('#timeline-dock [data-timeline-row]').count();
    expect(rowCount).toBe(5);

    // Edit comb-pattern row (index 2) inline from bouquet -> truchet
    const combRow = page.locator('#timeline-dock [data-timeline-type="comb-pattern"]');
    const thickBeforeEdit = await page.evaluate(() => window.__marbling!.readField('thickness'));
    await combRow.locator('[data-timeline-action="expand"]').click();
    await combRow.locator('[data-timeline-field="name"]').selectOption('truchet');
    await page.waitForFunction(() => {
      const tl = window.__marbling!.getTimeline();
      const op = tl.ops[2];
      return op && op.type === 'comb-pattern' && op.name === 'truchet';
    });
    const thickAfterEdit = await page.evaluate(() => window.__marbling!.readField('thickness'));
    let editDiff = 0;
    for (let i = 0; i < thickBeforeEdit.length; i++) {
      editDiff = Math.max(editDiff, Math.abs(thickAfterEdit[i] - thickBeforeEdit[i]));
    }
    expect(editDiff).toBeGreaterThan(0.05);

    // Mute and unmute comb-pattern -> muted recipe omits op, unmute restores bit-identically
    await combRow.locator('[data-timeline-action="toggle"]').click();
    await page.waitForFunction(() => window.__marbling!.getTimeline().disabledIndices.includes(2));
    const mutedExportTypes = await page.evaluate(() =>
      window.__marbling!.exportRecipe().map((o) => o.type),
    );
    expect(mutedExportTypes).not.toContain('comb-pattern');

    await combRow.locator('[data-timeline-action="toggle"]').click();
    await page.waitForFunction(() => window.__marbling!.getTimeline().disabledIndices.length === 0);
    const thickAfterUnmute = await page.evaluate(() => window.__marbling!.readField('thickness'));
    let unmuteDiff = 0;
    for (let i = 0; i < thickAfterEdit.length; i++) {
      unmuteDiff = Math.max(unmuteDiff, Math.abs(thickAfterUnmute[i] - thickAfterEdit[i]));
    }
    expect(unmuteDiff).toBeLessThan(1e-5);

    // Scrubbing while running auto-pauses and marks future rows
    await page.evaluate(() => window.__marbling!.resume());
    await combRow.locator('[data-timeline-action="scrub"]').click();
    await page.waitForFunction(() => window.__marbling!.getTimeline().headIndex === 2);
    expect(await page.evaluate(() => window.__marbling!.isPaused())).toBe(true);
    expect(await page.locator('#timeline-dock .is-future').count()).toBe(2);
    expect(await page.evaluate(() => window.__marbling!.exportRecipe().length)).toBe(3);

    // Jump back to Live
    await page.locator('#timeline-dock .dock-mini-btn--accent').click();
    await page.waitForFunction(() => window.__marbling!.getTimeline().headIndex === null);
    expect(await page.locator('#timeline-dock .is-future').count()).toBe(0);

    // Reorder drop row (3) up above comb-pattern (2), then delete it, then Ctrl+Z restores it in 1 step
    const dropRow = page.locator('#timeline-dock [data-timeline-type="drop"]');
    await dropRow.locator('[data-timeline-action="up"]').click();
    await page.waitForFunction(() => window.__marbling!.getTimeline().ops[2].type === 'drop');

    const movedDropRow = page.locator('#timeline-dock [data-timeline-type="drop"]');
    await movedDropRow.locator('[data-timeline-action="delete"]').click();
    await page.waitForFunction(() => window.__marbling!.getTimeline().ops.length === 4);

    // Ctrl+Z undoes the deletion atomically
    await page.keyboard.press('Control+z');
    await page.waitForFunction(() => window.__marbling!.getTimeline().ops.length === 5);
    expect(await page.evaluate(() => window.__marbling!.getTimeline().ops[2].type)).toBe('drop');
    expect(await page.evaluate(() => window.__marbling!.getErrors().length)).toBe(0);
    expect(consoleErrors).toEqual([]);
    expect(pageErrors).toEqual([]);
  });

  it('displays 8 Kubelka-Munk swatch wells on desktop, live-recolors with bit-identical thickness & 1-step undo, and collapses cleanly on mobile/compact viewports', async () => {
    // Desktop 1280x800: palette dock starts visible with 8 gradient wells
    await page.setViewportSize({ width: 1280, height: 800 });
    await page.evaluate(() => window.dispatchEvent(new Event('resize')));
    await page.waitForFunction(() => !document.getElementById('palette-dock')?.hidden);

    expect(await page.locator('#palette-dock [data-pigment-slot]').count()).toBe(9); // 8 slots + Auto (-1)
    const wellBg = await page
      .locator('#palette-dock [data-pigment-slot="0"]')
      .evaluate((el) => (el as HTMLElement).style.background);
    expect(wellBg).toContain('linear-gradient');

    // Click slot 2, then Auto (-1)
    await page.click('#palette-dock [data-pigment-slot="2"]');
    await page.waitForFunction(() => window.__marbling!.getConfig().activePigment === 2);
    await page.click('#palette-dock [data-pigment-slot="-1"]');
    await page.waitForFunction(() => window.__marbling!.getConfig().activePigment === -1);

    // Capture raw thickness & dye before curated preset edit
    const thickBefore = await page.evaluate(() => window.__marbling!.readField('thickness'));
    const dyeBefore = await page.evaluate(() =>
      window.__marbling!.readField('dye', { x: 16, y: 16, width: 96, height: 96 }),
    );
    const prevPaper = await page.evaluate(() => window.__marbling!.getConfig().paperColor);

    // Apply curated indigo-gold preset
    await page.click('#palette-dock [data-curated-palette="indigo-gold"]');
    await page.waitForFunction(() => window.__marbling!.getConfig().paperColor === '#f5f1e8');
    const thickAfter = await page.evaluate(() => window.__marbling!.readField('thickness'));
    const dyeAfter = await page.evaluate(() =>
      window.__marbling!.readField('dye', { x: 16, y: 16, width: 96, height: 96 }),
    );

    let maxThickDiff = 0;
    for (let i = 0; i < thickBefore.length; i++) {
      maxThickDiff = Math.max(maxThickDiff, Math.abs(thickAfter[i] - thickBefore[i]));
    }
    let maxDyeDiff = 0;
    for (let i = 0; i < dyeBefore.length; i++) {
      maxDyeDiff = Math.max(maxDyeDiff, Math.abs(dyeAfter[i] - dyeBefore[i]));
    }
    expect(maxThickDiff).toBe(0);
    expect(maxDyeDiff).toBeGreaterThan(0.1);

    // 1-step undo restores prior palette
    expect(await page.evaluate(() => window.__marbling!.undo())).toBe(true);
    expect(await page.evaluate(() => window.__marbling!.getConfig().paperColor)).toBe(prevPaper);

    // Explicitly select slot 0 before testing live color-picker preview & commit
    await page.click('#palette-dock [data-pigment-slot="0"]');
    await page.waitForFunction(() => window.__marbling!.getConfig().activePigment === 0);

    // Live color input preview does NOT push undo/recipe until change commits
    const undoBeforePreview = await page.evaluate(() => window.__marbling!.getUndoDepth());
    const opsBeforePreview = await page.evaluate(() => window.__marbling!.getTimeline().ops.length);
    await page.evaluate(() => {
      const inp = document.querySelector('#palette-dock [data-palette-field="color"]') as HTMLInputElement;
      inp.value = '#12aa88';
      inp.dispatchEvent(new Event('input', { bubbles: true }));
    });
    expect(await page.evaluate(() => window.__marbling!.getUndoDepth())).toBe(undoBeforePreview);
    expect(await page.evaluate(() => window.__marbling!.getTimeline().ops.length)).toBe(opsBeforePreview);
    await page.evaluate(() => {
      const inp = document.querySelector('#palette-dock [data-palette-field="color"]') as HTMLInputElement;
      inp.dispatchEvent(new Event('change', { bubbles: true }));
    });
    await page.waitForFunction(
      (prev) => window.__marbling!.getUndoDepth() === prev + 1,
      undoBeforePreview,
    );
    expect(await page.evaluate(() => window.__marbling!.getConfig().pigments[0].color.toLowerCase())).toBe(
      '#12aa88',
    );

    // Mobile & compact layout safety checks (fresh pages)
    for (const vp of [
      { width: 390, height: 844 },
      { width: 844, height: 390 },
      { width: 1024, height: 480 },
    ]) {
      const mob = await harness.openPage('preset=stone&simRes=64&inkRes=64&paused=1', { viewport: vp });
      try {
        const layout = await mob.page.evaluate(() => {
          const pal = document.getElementById('palette-dock')!;
          const tl = document.getElementById('timeline-dock')!;
          const tb = document.getElementById('toolbar')!;
          const hud = document.getElementById('hud-top-left')!;
          const canvas = document.getElementById('marbling-canvas')!;
          const cRect = canvas.getBoundingClientRect();
          const tbRect = tb.getBoundingClientRect();
          const hudRect = hud.getBoundingClientRect();
          return {
            paletteHidden: pal.hidden,
            timelineHidden: tl.hidden,
            tbScrollW: tb.scrollWidth,
            tbClientW: tb.clientWidth,
            canvasHeight: cRect.height,
            canvasTop: cRect.top,
            canvasBottom: cRect.bottom,
            hudBottom: hudRect.bottom,
            tbTop: tbRect.top,
          };
        });
        expect(layout.paletteHidden, `${vp.width}x${vp.height} palette hidden`).toBe(true);
        expect(layout.timelineHidden, `${vp.width}x${vp.height} timeline hidden`).toBe(true);
        expect(layout.tbScrollW, `${vp.width}x${vp.height} toolbar overflow`).toBeLessThanOrEqual(
          layout.tbClientW + 1,
        );
        expect(layout.canvasHeight, `${vp.width}x${vp.height} canvas height`).toBeGreaterThanOrEqual(80);
        expect(layout.canvasTop, `${vp.width}x${vp.height} canvas below HUD`).toBeGreaterThanOrEqual(
          layout.hudBottom - 2,
        );
        expect(layout.canvasBottom, `${vp.width}x${vp.height} canvas above toolbar`).toBeLessThanOrEqual(
          layout.tbTop + 2,
        );
        expect(mob.consoleErrors).toEqual([]);
        expect(mob.pageErrors).toEqual([]);
      } finally {
        await mob.page.close();
      }
    }

    expect(await page.evaluate(() => window.__marbling!.getErrors().length)).toBe(0);
    expect(consoleErrors).toEqual([]);
    expect(pageErrors).toEqual([]);
  });
});
