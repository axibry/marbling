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

    // Apply curated prussian-blue preset
    await page.click('#palette-dock [data-curated-palette="prussian-blue"]');
    await page.waitForFunction(() => window.__marbling!.getConfig().paperColor === '#f4f1ea');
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

  it('fixes PR #7 regressions: muted trailing step coalescing, runRecipe mutes, timeline undo config preservation, coalesced scrubs, cancellation, strokeId grouping, scrub notices, and timeline O(1) tick', async () => {
    // C1: Muted trailing step(4) + step(6) -> 2 distinct step rows; exportRecipe keeps step(6) only
    const c1 = await page.evaluate(async () => {
      const m = window.__marbling!;
      await m.runRecipe([
        { type: 'config', patch: { simRes: 64, inkRes: 64, numDrops: 12, bcX: 'walled', bcY: 'walled', seed: 19 } },
        { type: 'preset', name: 'stone', keepBoundaries: true },
        { type: 'step', count: 4 },
      ]);
      await m.toggleTimelineOp(2, 2, false);
      await m.step(6);
      const tl = m.getTimeline();
      const exp = m.exportRecipe();
      return {
        stepOps: tl.ops.filter((o) => o.type === 'step').map((o) => o.count),
        disabled: tl.disabledIndices,
        exportedSteps: exp.filter((o) => o.type === 'step').map((o) => o.count),
      };
    });
    expect(c1.stepOps).toEqual([4, 6]);
    expect(c1.disabled).toContain(2);
    expect(c1.exportedSteps).toEqual([6]);

    // C2: runRecipe without preset/workflow preserves existing muted rows
    const c2 = await page.evaluate(async () => {
      const m = window.__marbling!;
      await m.runRecipe([
        { type: 'config', patch: { simRes: 64, inkRes: 64, numDrops: 12, bcX: 'walled', bcY: 'walled', seed: 23 } },
        { type: 'preset', name: 'stone', keepBoundaries: true },
        { type: 'drop', x: 0.65, y: 0.65, radius: 0.08, pigment: 1, thickness: 0.7, mode: 'analytic' },
      ]);
      await m.toggleTimelineOp(2, 2, false);
      await m.runRecipe([
        { type: 'drop', x: 0.3, y: 0.3, radius: 0.06, pigment: 2, thickness: 0.7, mode: 'analytic' },
      ]);
      const tl = m.getTimeline();
      const exportedDrops = m.exportRecipe().filter((o) => o.type === 'drop');
      return {
        disabled: tl.disabledIndices,
        exportedDrops: exportedDrops.map((o) => ({ x: o.x, y: o.y })),
      };
    });
    expect(c2.disabled).toContain(2);
    expect(c2.exportedDrops).toEqual([{ x: 0.3, y: 0.3 }]);

    // C3: 'timeline' undo preserves settings changed after the timeline action and re-logs them
    const c3 = await page.evaluate(async () => {
      const m = window.__marbling!;
      await m.runRecipe([
        {
          type: 'config',
          patch: {
            simRes: 64,
            inkRes: 64,
            numDrops: 12,
            bcX: 'walled',
            bcY: 'walled',
            seed: 29,
            viscosity: 0.0005,
            combTines: 8,
          },
        },
        { type: 'preset', name: 'stone', keepBoundaries: true },
        { type: 'drop', x: 0.5, y: 0.5, radius: 0.07, pigment: 1, thickness: 0.7, mode: 'analytic' },
      ]);
      await m.toggleTimelineOp(2, 2, false);
      await m.setConfig({ viscosity: 0.003, combTines: 21 });
      const undone = await m.undo();
      const cfg = m.getConfig();
      const tl = m.getTimeline();
      const exp = m.exportRecipe();
      const keptConfig = exp.find(
        (o) =>
          o.type === 'config' &&
          o.patch.viscosity === 0.003 &&
          o.patch.combTines === 21,
      );
      return {
        undone,
        viscosity: cfg.viscosity,
        combTines: cfg.combTines,
        disabled: tl.disabledIndices,
        hasKeptConfig: Boolean(keptConfig),
      };
    });
    expect(c3.undone).toBe(true);
    expect(c3.viscosity).toBeCloseTo(0.003, 9);
    expect(c3.combTines).toBe(21);
    expect(c3.disabled).toEqual([]);
    expect(c3.hasKeptConfig).toBe(true);

    // C4: Consecutive scrubTimeline calls coalesce into 1 undo entry and discard when returning to Live
    const c4 = await page.evaluate(async () => {
      const m = window.__marbling!;
      await m.runRecipe([
        { type: 'config', patch: { simRes: 64, inkRes: 64, numDrops: 8, bcX: 'walled', bcY: 'walled', seed: 31 } },
        { type: 'preset', name: 'stone', keepBoundaries: true },
      ]);
      await m.applyOp({ type: 'drop', x: 0.25, y: 0.25, radius: 0.05, pigment: 0, thickness: 0.6, mode: 'analytic' });
      await m.applyOp({ type: 'drop', x: 0.75, y: 0.25, radius: 0.05, pigment: 1, thickness: 0.6, mode: 'analytic' });
      await m.applyOp({ type: 'drop', x: 0.25, y: 0.75, radius: 0.05, pigment: 2, thickness: 0.6, mode: 'analytic' });
      await m.applyOp({ type: 'drop', x: 0.75, y: 0.75, radius: 0.05, pigment: 3, thickness: 0.6, mode: 'analytic' });
      const depthBefore = m.getUndoDepth();
      let maxDepthDuringScrubs = depthBefore;
      for (let i = 0; i < 20; i++) {
        await m.scrubTimeline(i % 2 === 0 ? 2 : 3);
        maxDepthDuringScrubs = Math.max(maxDepthDuringScrubs, m.getUndoDepth());
      }
      await m.scrubTimeline(null);
      const depthAfterReturn = m.getUndoDepth();
      const undoResults: boolean[] = [];
      for (let i = 0; i < 4; i++) {
        undoResults.push(await m.undo());
      }
      const remainingDrops = m.getTimeline().ops.filter((o) => o.type === 'drop').length;
      return {
        depthBefore,
        maxDepthDuringScrubs,
        depthAfterReturn,
        undoResults,
        remainingDrops,
      };
    });
    expect(c4.depthBefore).toBe(4);
    expect(c4.maxDepthDuringScrubs).toBeLessThanOrEqual(c4.depthBefore + 1);
    expect(c4.depthAfterReturn).toBe(c4.depthBefore);
    expect(c4.undoResults).toEqual([true, true, true, true]);
    expect(c4.remainingDrops).toBe(0);

    // C5 & C9: step.count bound enforcement + chunked AbortController cancellation for scrub & print export
    const c5 = await page.evaluate(async () => {
      const m = window.__marbling!;
      await m.runRecipe([
        { type: 'config', patch: { simRes: 64, inkRes: 64, numDrops: 12, bcX: 'walled', bcY: 'walled', seed: 37 } },
        { type: 'preset', name: 'stone', keepBoundaries: true },
        { type: 'step', count: 24 },
      ]);

      let editErr = '';
      try {
        await m.editTimelineOp(2, 2, 'count', 1000);
      } catch (err) {
        editErr = err instanceof Error ? err.message : String(err);
      }
      const countAfterRejected = (m.getTimeline().ops[2] as { count: number }).count;

      const liveThick = await m.readField('thickness');
      const tlBefore = m.getTimeline();

      const scrubCtrl = new AbortController();
      let scrubProgressCalls = 0;
      let scrubErr = '';
      try {
        await m.scrubTimeline(1, {
          signal: scrubCtrl.signal,
          onProgress: (done) => {
            scrubProgressCalls++;
            if (done >= 1) scrubCtrl.abort();
          },
        });
      } catch (err) {
        scrubErr = err instanceof Error ? err.message : String(err);
      }
      const thickAfterScrubAbort = await m.readField('thickness');
      let maxScrubAbortDiff = 0;
      for (let i = 0; i < liveThick.length; i++) {
        maxScrubAbortDiff = Math.max(maxScrubAbortDiff, Math.abs(thickAfterScrubAbort[i] - liveThick[i]));
      }
      const headAfterScrubAbort = m.getTimeline().headIndex;

      const printCtrl = new AbortController();
      let printReplayCalls = 0;
      let printErr = '';
      try {
        await m.exportPrintPNG({
          size: 256,
          replayInkRes: 128,
          tileSize: 128,
          signal: printCtrl.signal,
          onProgress: (phase, done) => {
            if (phase === 'replay') {
              printReplayCalls++;
              if (done >= 1) printCtrl.abort();
            }
          },
        });
      } catch (err) {
        printErr = err instanceof Error ? err.message : String(err);
      }
      const thickAfterPrintAbort = await m.readField('thickness');
      let maxPrintAbortDiff = 0;
      for (let i = 0; i < liveThick.length; i++) {
        maxPrintAbortDiff = Math.max(maxPrintAbortDiff, Math.abs(thickAfterPrintAbort[i] - liveThick[i]));
      }
      const tlAfterPrint = m.getTimeline();
      return {
        editErr,
        countAfterRejected,
        scrubProgressCalls,
        scrubErr,
        maxScrubAbortDiff,
        headAfterScrubAbort,
        printReplayCalls,
        printErr,
        maxPrintAbortDiff,
        inkResAfterPrint: m.getConfig().inkRes,
        timelinePreserved: JSON.stringify(tlAfterPrint.ops) === JSON.stringify(tlBefore.ops),
      };
    });
    expect(c5.editErr).toMatch(/at most 500/i);
    expect(c5.countAfterRejected).toBe(24);
    expect(c5.scrubProgressCalls).toBeGreaterThanOrEqual(1);
    expect(c5.scrubErr).toMatch(/cancelled/i);
    expect(c5.maxScrubAbortDiff).toBe(0);
    expect(c5.headAfterScrubAbort).toBeNull();
    expect(c5.printReplayCalls).toBeGreaterThanOrEqual(1);
    expect(c5.printErr).toMatch(/cancelled/i);
    expect(c5.maxPrintAbortDiff).toBe(0);
    expect(c5.inkResAfterPrint).toBe(64);
    expect(c5.timelinePreserved).toBe(true);

    // C9 UI: Export 4K–8K Print button toggles to Cancel Print Export and aborts cleanly
    const printSizeSelect = page
      .locator('#pane-host .tp-lblv', { hasText: 'Print Size' })
      .locator('select');
    const printInkSelect = page
      .locator('#pane-host .tp-lblv', { hasText: 'Print Ink Res' })
      .locator('select');
    await printSizeSelect.scrollIntoViewIfNeeded();
    await printSizeSelect.selectOption({ label: '2048px (2K)' });
    await printInkSelect.selectOption({ label: '1024×1024' });
    const exportBtn = page.locator('#pane-host button', { hasText: 'Export 4K–8K Print' });
    await exportBtn.scrollIntoViewIfNeeded();
    const thickBeforeUiExport = await page.evaluate(() => window.__marbling!.readField('thickness'));
    await exportBtn.click();
    const cancelBtn = page.locator('#pane-host button', { hasText: 'Cancel Print Export' });
    await cancelBtn.waitFor({ state: 'visible' });
    await cancelBtn.click();
    await page.waitForFunction(() => {
      const toast = document.getElementById('status-toast')?.textContent ?? '';
      return toast.includes('Print export cancelled.');
    });
    await page.locator('#pane-host button', { hasText: 'Export 4K–8K Print' }).waitFor({ state: 'visible' });
    const afterUiAbort = await page.evaluate(async () => ({
      inkRes: window.__marbling!.getConfig().inkRes,
      thick: await window.__marbling!.readField('thickness'),
    }));
    expect(afterUiAbort.inkRes).toBe(64);
    let maxUiAbortDiff = 0;
    for (let i = 0; i < thickBeforeUiExport.length; i++) {
      maxUiAbortDiff = Math.max(maxUiAbortDiff, Math.abs(afterUiAbort.thick[i] - thickBeforeUiExport[i]));
    }
    expect(maxUiAbortDiff).toBe(0);

    // C6: Single-row strokeId grouping across pointer drag (paused Stir + running Velocity)
    await page.evaluate(async () => {
      const m = window.__marbling!;
      m.pause();
      await m.runRecipe([
        {
          type: 'config',
          patch: {
            simRes: 64,
            inkRes: 64,
            numDrops: 12,
            bcX: 'periodic',
            bcY: 'periodic',
            seed: 41,
            velocityBrushMode: 'directional',
            brushRadius: 0.1,
            velocityFieldStrength: 1.5,
          },
        },
        { type: 'preset', name: 'stone', keepBoundaries: true },
      ]);
    });
    const canvasBox = await page.locator('#marbling-canvas').boundingBox();
    expect(canvasBox).not.toBeNull();
    const bx = canvasBox!.x;
    const by = canvasBox!.y;
    const bw = canvasBox!.width;
    const bh = canvasBox!.height;

    await page.click('[data-tool-id="stir"]');
    await page.mouse.move(bx + bw * 0.25, by + bh * 0.4);
    await page.mouse.down({ button: 'left' });
    for (let s = 1; s <= 6; s++) {
      await page.mouse.move(bx + bw * (0.25 + s * 0.08), by + bh * 0.4);
    }
    await page.mouse.up({ button: 'left' });
    const stirRows = await page.evaluate(async () => {
      await window.__marbling!.getMetrics();
      return window.__marbling!.getTimeline().rows.filter((r) => r.type === 'stir');
    });
    expect(stirRows).toHaveLength(1);
    expect(stirRows[0].opCount).toBeGreaterThan(1);

    await page.click('[data-tool-id="velocity"]');
    await page.evaluate(() => window.__marbling!.resume());
    await page.mouse.move(bx + bw * 0.25, by + bh * 0.65);
    await page.mouse.down({ button: 'left' });
    for (let s = 1; s <= 6; s++) {
      await page.evaluate(
        () => new Promise<void>((resolve) => requestAnimationFrame(() => requestAnimationFrame(() => resolve()))),
      );
      await page.mouse.move(bx + bw * (0.25 + s * 0.08), by + bh * 0.65);
    }
    await page.mouse.up({ button: 'left' });
    const velRowCheck = await page.evaluate(async () => {
      const m = window.__marbling!;
      m.pause();
      await m.getMetrics();
      const velRows = m.getTimeline().rows.filter((r) => r.type === 'velocity-brush');
      if (velRows.length === 1) {
        const row = velRows[0];
        await m.toggleTimelineOp(row.startIndex, row.endIndex, false);
        await m.toggleTimelineOp(row.startIndex, row.endIndex, true);
      }
      return {
        velRowCount: velRows.length,
        velOpCount: velRows[0]?.opCount ?? 0,
        disabledLen: m.getTimeline().disabledIndices.length,
      };
    });
    expect(velRowCheck.velRowCount).toBe(1);
    expect(velRowCheck.velOpCount).toBeGreaterThan(1);
    expect(velRowCheck.disabledLen).toBe(0);

    // C7: Tool-only config while scrubbed preserves future rows; physics config truncates with toast notice
    const c7 = await page.evaluate(async () => {
      const m = window.__marbling!;
      await m.runRecipe([
        { type: 'config', patch: { simRes: 64, inkRes: 64, numDrops: 12, bcX: 'walled', bcY: 'walled', seed: 43 } },
        { type: 'preset', name: 'stone', keepBoundaries: true },
        { type: 'drop', x: 0.5, y: 0.5, radius: 0.07, pigment: 1, thickness: 0.7, mode: 'analytic' },
        { type: 'comb-pattern', name: 'bouquet', mode: 'analytic' },
      ]);
      await m.scrubTimeline(2);
      const lenBeforeTool = m.getTimeline().ops.length;
      await m.setConfig({ combPattern: 'truchet', combTines: 14 });
      const headAfterTool = m.getTimeline().headIndex;
      const lenAfterTool = m.getTimeline().ops.length;
      await m.setConfig({ viscosity: 0.002 });
      const headAfterPhys = m.getTimeline().headIndex;
      const lenAfterPhys = m.getTimeline().ops.length;
      const toast = document.getElementById('status-toast')?.textContent ?? '';
      return { lenBeforeTool, headAfterTool, lenAfterTool, headAfterPhys, lenAfterPhys, toast };
    });
    expect(c7.headAfterTool).toBe(2);
    expect(c7.lenAfterTool).toBe(c7.lenBeforeTool);
    expect(c7.headAfterPhys).toBeNull();
    expect(c7.lenAfterPhys).toBe(4); // config, preset, drop, config(viscosity) — comb-pattern discarded
    expect(c7.toast).toMatch(/discarded .* future timeline/i);

    // C8: Open timeline drawer with imported 32x32 velocity field updates trailing step count accurately on run + pause
    if (await page.locator('#timeline-dock').isHidden()) {
      await page.click('[data-tool-id="timeline"]');
    }
    await page.waitForFunction(() => !document.getElementById('timeline-dock')?.hidden);
    const c8 = await page.evaluate(async () => {
      const m = window.__marbling!;
      await m.runRecipe([
        { type: 'config', patch: { simRes: 64, inkRes: 64, numDrops: 12, bcX: 'periodic', bcY: 'periodic', seed: 47 } },
        { type: 'preset', name: 'stone', keepBoundaries: true },
      ]);
      const vectors: number[] = [];
      for (let j = 0; j < 32; j++) {
        for (let i = 0; i < 32; i++) {
          vectors.push(Math.sin((j / 32) * Math.PI * 2) * 0.4, Math.cos((i / 32) * Math.PI * 2) * 0.4);
        }
      }
      await m.applyVelocityField({ width: 32, height: 32, vectors, strength: 1.0, blend: 'add' });
      m.resume();
      return true;
    });
    expect(c8).toBe(true);
    await page.waitForFunction(() => {
      const last = window.__marbling!.getTimeline().ops.at(-1);
      return last?.type === 'step' && last.count >= 4;
    });
    const finalStepCount = await page.evaluate(() => {
      window.__marbling!.pause();
      const last = window.__marbling!.getTimeline().ops.at(-1);
      return last?.type === 'step' ? last.count : 0;
    });
    await page.waitForFunction(
      (expected) => {
        const rows = document.querySelectorAll('#timeline-dock [data-timeline-row][data-timeline-type="step"]');
        const last = rows[rows.length - 1];
        return Boolean(last?.textContent?.includes(`${expected} steps`));
      },
      finalStepCount,
    );

    // C9: Paint rename, contextual right panel swaps tool controls dynamically, and high-density Vel drag stays calm
    const paintBtnLabel = await page.evaluate(
      () => document.querySelector('[data-tool-id="dye"] span')?.textContent?.trim() ?? '',
    );
    expect(paintBtnLabel).toBe('Paint');

    const visibleToolLabels = async () =>
      page.evaluate(() => {
        const rows = Array.from(document.querySelectorAll('#pane-host .tp-lblv'));
        return rows
          .filter((r) => (r as HTMLElement).offsetParent !== null)
          .map((r) => r.querySelector('.tp-lblv_l')?.textContent?.trim() ?? '');
      });

    // No duplicate Pigments & Palette folder in right pane
    const paneFolderTitles = await page.evaluate(() =>
      Array.from(document.querySelectorAll('#pane-host .tp-fldv_t')).map((el) => el.textContent?.trim() ?? ''),
    );
    expect(paneFolderTitles).not.toContain('Pigments & Palette');
    expect(paneFolderTitles).toContain('Scene');

    // Stir active -> Stir Force visible, Comb Mode / Vel Brush / Obstacle hidden
    await page.click('[data-tool-id="stir"]');
    const stirLabels = await visibleToolLabels();
    expect(stirLabels).toContain('Stir Force');
    expect(stirLabels).not.toContain('Comb Mode');
    expect(stirLabels).not.toContain('Vel Brush');

    // Obstacle active with Cylinder -> Aspect & Angle hidden; switching to Ellipse reveals them
    await page.evaluate(() => window.__marbling!.setConfig({ obstacleShape: 'circle' }));
    await page.click('[data-tool-id="obstacle"]');
    const cylLabels = await visibleToolLabels();
    expect(cylLabels).toContain('Obstacle');
    expect(cylLabels).not.toContain('Aspect');
    expect(cylLabels).not.toContain('Angle (deg)');
    await page.evaluate(() => window.__marbling!.setConfig({ obstacleShape: 'ellipse' }));
    const ellLabels = await visibleToolLabels();
    expect(ellLabels).toContain('Aspect');
    expect(ellLabels).toContain('Angle (deg)');

    // Comb active with Analytic -> Wake Force hidden; switching to Hybrid reveals it
    await page.evaluate(() => window.__marbling!.setConfig({ combMode: 'analytic' }));
    await page.click('[data-tool-id="comb"]');
    const combAnalyticLabels = await visibleToolLabels();
    expect(combAnalyticLabels).toContain('Comb Mode');
    expect(combAnalyticLabels).not.toContain('Wake Force');
    await page.evaluate(() => window.__marbling!.setConfig({ combMode: 'hybrid' }));
    const combHybridLabels = await visibleToolLabels();
    expect(combHybridLabels).toContain('Wake Force');

    // High-density 30-event velocity drag in both directional and vortex-cw modes stays calm (no turbulent explosion)
    await page.evaluate(async () => {
      const m = window.__marbling!;
      m.pause();
      await m.runRecipe([
        {
          type: 'config',
          patch: {
            simRes: 64,
            inkRes: 64,
            bcX: 'walled',
            bcY: 'walled',
            brushRadius: 0.06,
            velocityFieldStrength: 1.0,
            velocityBrushMode: 'directional',
          },
        },
        { type: 'preset', name: 'stone', keepBoundaries: true },
      ]);
    });
    await page.click('[data-tool-id="velocity"]');
    const velLabels = await visibleToolLabels();
    expect(velLabels).toContain('Vel Brush');
    expect(velLabels).toContain('Field Force');
    expect(velLabels).not.toContain('Stir Force');

    await page.mouse.move(bx + bw * 0.25, by + bh * 0.5);
    await page.mouse.down({ button: 'left' });
    for (let s = 1; s <= 30; s++) {
      await page.mouse.move(bx + bw * (0.25 + (s / 30) * 0.45), by + bh * 0.5);
    }
    await page.mouse.up({ button: 'left' });
    const dirDragMetrics = await page.evaluate(() => window.__marbling!.getMetrics());
    expect(dirDragMetrics.nanCount).toBe(0);
    expect(dirDragMetrics.maxSpeed).toBeGreaterThan(0.15);
    expect(dirDragMetrics.maxSpeed).toBeLessThan(2.5);

    await page.evaluate(async () => {
      const m = window.__marbling!;
      await m.setConfig({ velocityBrushMode: 'vortex-cw' });
      await m.loadPreset('stone');
    });
    await page.mouse.move(bx + bw * 0.35, by + bh * 0.5);
    await page.mouse.down({ button: 'left' });
    for (let s = 1; s <= 30; s++) {
      await page.mouse.move(bx + bw * (0.35 + (s / 30) * 0.25), by + bh * 0.5);
    }
    await page.mouse.up({ button: 'left' });
    const vorDragMetrics = await page.evaluate(() => window.__marbling!.getMetrics());
    expect(vorDragMetrics.nanCount).toBe(0);
    expect(vorDragMetrics.maxSpeed).toBeGreaterThan(0.05);
    expect(vorDragMetrics.maxSpeed).toBeLessThan(2.0);

    expect(await page.evaluate(() => window.__marbling!.getErrors().length)).toBe(0);
    expect(consoleErrors).toEqual([]);
    expect(pageErrors).toEqual([]);
  });

  it('shows a cancellable progress overlay and rolls back cleanly during JSON recipe import', async () => {
    const { page, consoleErrors, pageErrors } = await harness.openPage(
      '?simRes=64&inkRes=64&paused=1&seed=19',
    );

    // 1. Direct API: chunked onProgress + bit-exact coalesced step log
    const apiProgress = await page.evaluate(async () => {
      const m = window.__marbling!;
      const recipe = [
        { type: 'config', patch: { simRes: 64, inkRes: 64, numDrops: 6, bcX: 'walled', bcY: 'walled', seed: 19 } },
        { type: 'preset', name: 'stone', keepBoundaries: true },
        { type: 'step', count: 20, dt: 1 / 60 },
      ];
      const events: Array<{ done: number; total: number; detail?: string }> = [];
      const metrics = await m.importRecipeJson(JSON.stringify(recipe), {
        onProgress: (done, total, detail) => {
          events.push({ done, total, detail });
        },
      });
      const exported = m.exportRecipe();
      const stepOps = exported.filter((o) => o.type === 'step');
      return {
        events,
        step: metrics.step,
        nanCount: metrics.nanCount,
        stepCounts: stepOps.map((o) => o.count),
      };
    });

    expect(apiProgress.step).toBe(20);
    expect(apiProgress.nanCount).toBe(0);
    expect(apiProgress.stepCounts).toEqual([20]);
    expect(apiProgress.events.length).toBeGreaterThanOrEqual(5);
    expect(apiProgress.events[0].done).toBe(0);
    const lastEv = apiProgress.events[apiProgress.events.length - 1];
    expect(lastEv.done).toBe(lastEv.total);
    for (let i = 1; i < apiProgress.events.length; i++) {
      expect(apiProgress.events[i].done).toBeGreaterThanOrEqual(apiProgress.events[i - 1].done);
    }

    // 2. AbortSignal mid-replay rolls back dye, step count, and recipe log atomically
    const rollback = await page.evaluate(async () => {
      const m = window.__marbling!;
      const beforeMetrics = await m.getMetrics();
      const beforeDye = await m.readField('thickness', { x: 0, y: 0, width: 16, height: 16 });
      const beforeRecipeLen = m.exportRecipe().length;

      const controller = new AbortController();
      const longRecipe = [
        { type: 'config', patch: { simRes: 64, inkRes: 64, numDrops: 12, bcX: 'periodic', bcY: 'periodic', seed: 99 } },
        { type: 'preset', name: 'swirl' },
        { type: 'step', count: 40, dt: 1 / 60 },
      ];
      let caught = '';
      try {
        await m.importRecipeJson(JSON.stringify(longRecipe), {
          signal: controller.signal,
          onProgress: (done) => {
            if (done >= 3) controller.abort();
          },
        });
      } catch (err) {
        caught = err instanceof Error ? err.message : String(err);
      }
      const afterMetrics = await m.getMetrics();
      const afterDye = await m.readField('thickness', { x: 0, y: 0, width: 16, height: 16 });
      let maxDiff = 0;
      for (let i = 0; i < beforeDye.length; i++) {
        maxDiff = Math.max(maxDiff, Math.abs(beforeDye[i] - afterDye[i]));
      }
      return {
        caught,
        stepBefore: beforeMetrics.step,
        stepAfter: afterMetrics.step,
        bcXAfter: m.getConfig().bcX,
        recipeLenBefore: beforeRecipeLen,
        recipeLenAfter: m.exportRecipe().length,
        maxDiff,
      };
    });

    expect(rollback.caught).toMatch(/cancelled/i);
    expect(rollback.stepAfter).toBe(rollback.stepBefore);
    expect(rollback.bcXAfter).toBe('walled');
    expect(rollback.recipeLenAfter).toBe(rollback.recipeLenBefore);
    expect(rollback.maxDiff).toBeLessThan(1e-6);

    // 3. UI Import Recipe JSON button displays #loading-overlay during load and hides on completion
    const uiRecipe = JSON.stringify([
      { type: 'config', patch: { simRes: 64, inkRes: 64, numDrops: 8, bcX: 'walled', bcY: 'walled', seed: 77 } },
      { type: 'preset', name: 'stone', keepBoundaries: true },
      { type: 'step', count: 24, dt: 1 / 60 },
    ]);
    await page.evaluate(() => {
      const w = window as unknown as { __sawLoadingOverlay?: boolean; __sawNonEmptyDetail?: boolean };
      w.__sawLoadingOverlay = false;
      w.__sawNonEmptyDetail = false;
      const el = document.getElementById('loading-overlay');
      const detail = document.getElementById('loading-detail');
      if (el) {
        const obs = new MutationObserver(() => {
          if (!el.hidden) {
            w.__sawLoadingOverlay = true;
            if ((detail?.textContent ?? '').trim().length > 0) {
              w.__sawNonEmptyDetail = true;
            }
          }
        });
        obs.observe(el, { attributes: true, attributeFilter: ['hidden'] });
      }
    });

    const importBtn = page.locator('#pane-host button', { hasText: 'Import Recipe JSON' });
    const [chooser] = await Promise.all([page.waitForEvent('filechooser'), importBtn.click()]);
    await chooser.setFiles({
      name: 'test_marbling_recipe.json',
      mimeType: 'application/json',
      buffer: Buffer.from(uiRecipe, 'utf8'),
    });

    await page.waitForFunction(
      () => {
        const overlay = document.getElementById('loading-overlay');
        const toast = document.getElementById('status-toast');
        return Boolean(overlay?.hidden) && (toast?.textContent ?? '').includes('Loaded recipe test_marbling_recipe.json');
      },
      { timeout: 15000 },
    );

    const uiResult = await page.evaluate(async () => {
      const w = window as unknown as { __sawLoadingOverlay?: boolean; __sawNonEmptyDetail?: boolean };
      const metrics = await window.__marbling!.getMetrics();
      return {
        sawOverlay: Boolean(w.__sawLoadingOverlay),
        sawDetail: Boolean(w.__sawNonEmptyDetail),
        step: metrics.step,
        seed: window.__marbling!.getConfig().seed,
      };
    });

    expect(uiResult.sawOverlay).toBe(true);
    expect(uiResult.sawDetail).toBe(true);
    expect(uiResult.step).toBe(24);
    expect(uiResult.seed).toBe(77);

    expect(await page.evaluate(() => window.__marbling!.getErrors().length)).toBe(0);
    expect(consoleErrors).toEqual([]);
    expect(pageErrors).toEqual([]);
  });

  it('preserves workflow scenes on reset, scales grouped Sumi timeline radius without multiplying ink, restores Sumi alternation on undo, and resets drop settings on Swirl/Vortex Pair scene switch', async () => {
    const { page, consoleErrors, pageErrors } = await harness.openPage(
      '?simRes=64&inkRes=128&paused=1&seed=23',
    );

    // 1. Blank Bath reset() and resetMarbling() must stay empty (0 ink volume), remain 'blank-bath',
    //    and preserve user-customized palette & dropRadius (never refilling with stone drops).
    const blankReset = await page.evaluate(async () => {
      const m = window.__marbling!;
      await m.loadScene('blank-bath');
      const m0 = await m.getMetrics();
      await m.applyOp({ type: 'drop', x: 0.5, y: 0.5, radius: 0.08, pigment: 0, thickness: 0.7, mode: 'analytic' });
      const mAfterDrop = await m.getMetrics();

      await m.reset();
      const mAfterReset = await m.getMetrics();
      const sceneAfterReset = m.getActiveScene();
      const logAfterReset = m.exportRecipe().map((o) => (o.type === 'workflow' ? `${o.type}:${o.name}` : o.type));

      // Customize palette & dropRadius, add ink, then resetMarbling() -> must preserve custom settings & stay empty
      await m.setConfig({ paperColor: '#efe7d8', dropRadius: 0.095 });
      await m.applyOp({ type: 'drop', x: 0.5, y: 0.5, radius: 0.08, pigment: 1, thickness: 0.7, mode: 'analytic' });
      await m.resetMarbling();
      const mAfterMarbReset = await m.getMetrics();
      const cfgAfterMarbReset = m.getConfig();
      const sceneAfterMarbReset = m.getActiveScene();

      // Undo restores the pre-reset drop cleanly
      const undone = await m.undo();
      const mAfterUndo = await m.getMetrics();

      // Suminagashi Pond reset() also stays 'suminagashi-pond' and preserves custom paperColor
      await m.loadScene('suminagashi-pond');
      await m.setConfig({ paperColor: '#f8f4ec' });
      await m.reset();
      const sumiScene = m.getActiveScene();
      const sumiPaper = m.getConfig().paperColor;
      const sumiVol = (await m.getMetrics()).totalInkVolume;

      return {
        vol0: m0.totalInkVolume,
        volDrop: mAfterDrop.totalInkVolume,
        volReset: mAfterReset.totalInkVolume,
        sceneAfterReset,
        logAfterReset,
        volMarbReset: mAfterMarbReset.totalInkVolume,
        paperAfterMarbReset: cfgAfterMarbReset.paperColor,
        dropRadiusAfterMarbReset: cfgAfterMarbReset.dropRadius,
        sceneAfterMarbReset,
        undone,
        volAfterUndo: mAfterUndo.totalInkVolume,
        sumiScene,
        sumiPaper,
        sumiVol,
      };
    });

    expect(blankReset.vol0).toBeLessThan(1e-5);
    expect(blankReset.volDrop).toBeGreaterThan(0.008);
    expect(blankReset.volReset).toBeLessThan(1e-5);
    expect(blankReset.sceneAfterReset).toBe('blank-bath');
    expect(blankReset.logAfterReset).toEqual(['config', 'workflow:blank-bath']);
    expect(blankReset.volMarbReset).toBeLessThan(1e-5);
    expect(blankReset.paperAfterMarbReset).toBe('#efe7d8');
    expect(blankReset.dropRadiusAfterMarbReset).toBeCloseTo(0.095, 5);
    expect(blankReset.sceneAfterMarbReset).toBe('blank-bath');
    expect(blankReset.undone).toBe(true);
    expect(blankReset.volAfterUndo).toBeGreaterThan(0.008);
    expect(blankReset.sumiScene).toBe('suminagashi-pond');
    expect(blankReset.sumiPaper).toBe('#f8f4ec');
    expect(blankReset.sumiVol).toBeGreaterThan(0.005);

    // 2. Switching from Suminagashi Pond to Swirl / Vortex Pair via loadScene resets drop & comb settings
    //    to defaults (keeping seed) and undoes cleanly back to Suminagashi Pond settings.
    const sceneSwitch = await page.evaluate(async () => {
      const m = window.__marbling!;
      await m.loadScene('suminagashi-pond');
      const before = m.getConfig();
      await m.loadScene('swirl');
      const swirlCfg = m.getConfig();
      await m.undo();
      const restored = m.getConfig();
      await m.loadScene('vortex-pair');
      const vpCfg = m.getConfig();
      return { before, swirlCfg, restored, vpCfg };
    });

    expect(sceneSwitch.before.surfacePressure).toBeCloseTo(0.35, 4);
    expect(sceneSwitch.swirlCfg.surfacePressure).toBeCloseTo(1.0, 4);
    expect(sceneSwitch.swirlCfg.dropRadius).toBeCloseTo(0.065, 4);
    expect(sceneSwitch.swirlCfg.dropThickness).toBeCloseTo(0.6, 4);
    expect(sceneSwitch.swirlCfg.dropSurfactant).toBeCloseTo(1.0, 4);
    expect(sceneSwitch.swirlCfg.suminagashiRings).toBe(5);
    expect(sceneSwitch.swirlCfg.dropMode).toBe('physics');
    expect(sceneSwitch.swirlCfg.combMode).toBe('analytic');
    expect(sceneSwitch.swirlCfg.seed).toBe(sceneSwitch.before.seed);
    expect(sceneSwitch.restored.surfacePressure).toBeCloseTo(0.35, 4);
    expect(sceneSwitch.restored.dropSurfactant).toBeCloseTo(1.35, 4);
    expect(sceneSwitch.vpCfg.surfacePressure).toBeCloseTo(1.0, 4);
    expect(sceneSwitch.vpCfg.dropRadius).toBeCloseTo(0.065, 4);

    // 3. Editing Radius on a grouped held Sumi row shows combined sqrt(sum(r^2)) and scales pulses
    //    proportionally instead of multiplying ink volume by pulse count.
    const sumiEdit = await page.evaluate(async () => {
      const m = window.__marbling!;
      await m.loadScene('blank-bath');
      await m.setConfig({ dropMode: 'analytic', dropThickness: 0.65, surfacePressure: 0 });
      const pulses = [0.026, 0.022, 0.022, 0.022, 0.022];
      for (const r of pulses) {
        await m.applyOp({
          type: 'drop',
          x: 0.5,
          y: 0.5,
          radius: r,
          pigment: 0,
          thickness: 0.65,
          mode: 'analytic',
          strokeId: 77,
        });
      }
      const volBefore = (await m.getMetrics()).totalInkVolume;
      const tlBefore = m.getTimeline();
      const rowBefore = tlBefore.rows.find((r) => r.type === 'drop')!;
      const shownRadiusBefore = Number(rowBefore.fields.find((f) => f.key === 'radius')?.value);

      await m.editTimelineOp(rowBefore.startIndex, rowBefore.endIndex, 'radius', 0.065);
      const volAfter = (await m.getMetrics()).totalInkVolume;
      const tlAfter = m.getTimeline();
      const rowAfter = tlAfter.rows.find((r) => r.type === 'drop')!;
      const shownRadiusAfter = Number(rowAfter.fields.find((f) => f.key === 'radius')?.value);
      return { volBefore, volAfter, shownRadiusBefore, shownRadiusAfter };
    });

    const expectedBeforeR = Math.hypot(0.026, 0.022, 0.022, 0.022, 0.022);
    const expectedVolAfter = Math.PI * 0.065 * 0.065 * 0.65; // ~0.00863 (NOT 5x = 0.0432!)
    expect(sumiEdit.shownRadiusBefore).toBeCloseTo(expectedBeforeR, 3);
    expect(sumiEdit.shownRadiusAfter).toBeCloseTo(0.065, 3);
    expect(sumiEdit.volAfter).toBeGreaterThan(expectedVolAfter * 0.8);
    expect(sumiEdit.volAfter).toBeLessThan(expectedVolAfter * 1.25);

    // 4. Undo restores Suminagashi contact ink/clear alternation so redoing an undone ink ring
    //    deposits ink again instead of clear surfactant.
    await page.evaluate(async () => {
      const m = window.__marbling!;
      await m.loadScene('blank-bath');
      await m.setConfig({ dropMode: 'analytic' });
    });
    await page.click('[data-tool-id="suminagashi"]');
    const readNextTouch = () =>
      page.evaluate(() => {
        const rows = Array.from(document.querySelectorAll('#pane-host .tp-lblv'));
        const row = rows.find((r) => r.querySelector('.tp-lblv_l')?.textContent?.trim() === 'Next Touch');
        const input = row?.querySelector('input, textarea') as HTMLInputElement | HTMLTextAreaElement | null;
        return (input?.value ?? row?.querySelector('.tp-lblv_v')?.textContent ?? '').trim();
      });

    expect(await readNextTouch()).toBe('Ink (Solid)');
    const box = await page.locator('#marbling-canvas').boundingBox();
    expect(box).not.toBeNull();
    const cx = box!.x + box!.width * 0.5;
    const cy = box!.y + box!.height * 0.5;

    // First touch deposits Ink and flips Next Touch -> Clear (Dashed)
    await page.mouse.move(cx, cy);
    await page.mouse.down({ button: 'left' });
    await page.waitForFunction(() => window.__marbling!.getTimeline().ops.some((o) => o.type === 'drop'));
    await page.mouse.up({ button: 'left' });
    await page.waitForFunction(() => {
      const rows = Array.from(document.querySelectorAll('#pane-host .tp-lblv'));
      const row = rows.find((r) => r.querySelector('.tp-lblv_l')?.textContent?.trim() === 'Next Touch');
      const input = row?.querySelector('input, textarea') as HTMLInputElement | HTMLTextAreaElement | null;
      return (input?.value ?? row?.querySelector('.tp-lblv_v')?.textContent ?? '').trim() === 'Clear (Dashed)';
    });
    const volAfterFirstTouch = (await page.evaluate(() => window.__marbling!.getMetrics())).totalInkVolume;
    expect(volAfterFirstTouch).toBeGreaterThan(0.0005);

    // Undo removes the ring AND restores Next Touch -> Ink (Solid)
    await page.keyboard.press('Control+z');
    await page.waitForFunction(() => !window.__marbling!.getTimeline().ops.some((o) => o.type === 'drop'));
    await page.waitForFunction(() => {
      const rows = Array.from(document.querySelectorAll('#pane-host .tp-lblv'));
      const row = rows.find((r) => r.querySelector('.tp-lblv_l')?.textContent?.trim() === 'Next Touch');
      const input = row?.querySelector('input, textarea') as HTMLInputElement | HTMLTextAreaElement | null;
      return (input?.value ?? row?.querySelector('.tp-lblv_v')?.textContent ?? '').trim() === 'Ink (Solid)';
    });

    // Redoing the touch deposits an INK ring (pigment >= 0), not clear surfactant (pigment -1)
    await page.mouse.move(cx, cy);
    await page.mouse.down({ button: 'left' });
    await page.waitForFunction(() => window.__marbling!.getTimeline().ops.some((o) => o.type === 'drop'));
    await page.mouse.up({ button: 'left' });
    const redoCheck = await page.evaluate(async () => {
      const m = window.__marbling!;
      const dropOps = m.getTimeline().ops.filter((o) => o.type === 'drop');
      const metrics = await m.getMetrics();
      return {
        pigments: dropOps.map((o) => o.pigment),
        totalInkVolume: metrics.totalInkVolume,
      };
    });
    expect(redoCheck.pigments.length).toBeGreaterThan(0);
    expect(redoCheck.pigments.every((p) => p === 0)).toBe(true);
    expect(redoCheck.totalInkVolume).toBeGreaterThan(0.0005);

    // Explicit snapshot verification (not just log fallback): after Ink touch 1 (Next Touch = Clear),
    // toggle Alternate Clear off and back on (resets Next Touch -> Ink), deposit Ink touch 2, then
    // Undo -> must restore Ink (Solid) from the snapshot, NOT Clear (Dashed) from touch 1 in the log.
    const altCheckbox = page
      .locator('#pane-host .tp-lblv', { hasText: 'Alt. Clear' })
      .locator('label.tp-ckbv_l');
    await altCheckbox.click(); // off -> resets Next Touch to Ink
    await altCheckbox.click(); // back on -> stays Ink (Solid)
    expect(await readNextTouch()).toBe('Ink (Solid)');

    await page.mouse.move(cx + 12, cy);
    await page.mouse.down({ button: 'left' });
    await page.waitForFunction(
      () => window.__marbling!.getTimeline().rows.filter((r) => r.type === 'drop').length >= 2,
    );
    await page.mouse.up({ button: 'left' });
    await page.waitForFunction(() => {
      const rows = Array.from(document.querySelectorAll('#pane-host .tp-lblv'));
      const row = rows.find((r) => r.querySelector('.tp-lblv_l')?.textContent?.trim() === 'Next Touch');
      const input = row?.querySelector('input, textarea') as HTMLInputElement | HTMLTextAreaElement | null;
      return (input?.value ?? row?.querySelector('.tp-lblv_v')?.textContent ?? '').trim() === 'Clear (Dashed)';
    });

    await page.keyboard.press('Control+z');
    await page.waitForFunction(
      () => window.__marbling!.getTimeline().rows.filter((r) => r.type === 'drop').length === 1,
    );
    expect(await readNextTouch()).toBe('Ink (Solid)');

    expect(await page.evaluate(() => window.__marbling!.getErrors().length)).toBe(0);
    expect(consoleErrors).toEqual([]);
    expect(pageErrors).toEqual([]);
  });
});


