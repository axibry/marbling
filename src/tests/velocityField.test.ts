import { describe, expect, it } from 'vitest';
import {
  VALID_VELOCITY_BRUSH_MODES,
  VALID_VELOCITY_FIELD_BLENDS,
  VALID_VELOCITY_IMAGE_MODES,
  decodeByteToSignedUnit,
  decodeRgbaToVelocityField,
  evalVelocityBrushKernel,
  generatePresetVelocityField,
  type VelocityFieldSpec,
} from '../sim/velocityField';
import { validateConfigPatch, validateRecipeOp } from '../sim/validation';
import { parseUrlState } from '../sim/urlParams';
import { RECIPE_STATE_KEYS } from '../sim/recipeLog';
import velocityFieldWgsl from '../sim/shaders/velocity_field.wgsl?raw';

describe('Velocity-field brush & vector-field image import math (Milestone 6)', () => {
  it('defines canonical enum tuples and registers recipe/URL/config validation', () => {
    expect(VALID_VELOCITY_BRUSH_MODES).toEqual([
      'directional',
      'vortex-cw',
      'vortex-ccw',
      'radial-out',
      'radial-in',
    ]);
    expect(VALID_VELOCITY_FIELD_BLENDS).toEqual(['add', 'replace']);
    expect(VALID_VELOCITY_IMAGE_MODES).toEqual(['rg-vector', 'luma-curl']);
    expect(RECIPE_STATE_KEYS).toContain('velocityBrushMode');
    expect(RECIPE_STATE_KEYS).toContain('velocityFieldStrength');

    expect(() =>
      validateConfigPatch({
        velocityBrushMode: 'vortex-ccw',
        velocityFieldStrength: 1.75,
      }),
    ).not.toThrow();
    expect(() =>
      validateConfigPatch({ velocityBrushMode: 'bogus' as 'vortex-cw' }),
    ).toThrow(/Invalid velocityBrushMode/);
    expect(() => validateConfigPatch({ velocityFieldStrength: 0 })).toThrow(
      /Invalid velocityFieldStrength/,
    );
    expect(() => validateConfigPatch({ velocityFieldStrength: 25 })).toThrow(
      /Invalid velocityFieldStrength/,
    );

    const parsed = parseUrlState('?velocityBrushMode=radial-out&velocityFieldStrength=2.5');
    expect(parsed.configPatch).toEqual({
      velocityBrushMode: 'radial-out',
      velocityFieldStrength: 2.5,
    });
  });

  it('decodes 8-bit signed unit channels exactly with 0 -> -1, 128 -> 0, 255 -> +1', () => {
    expect(decodeByteToSignedUnit(0)).toBeCloseTo(-1.0, 6);
    expect(decodeByteToSignedUnit(128)).toBe(0);
    expect(decodeByteToSignedUnit(255)).toBeCloseTo(1.0, 6);
    expect(decodeByteToSignedUnit(64)).toBeCloseTo(-0.5, 6);
    expect(decodeByteToSignedUnit(191.5)).toBeCloseTo(0.5, 6);
  });

  it('decodes RGBA images in rg-vector mode with box downsampling, alpha weighting, and Y-flip', () => {
    // 4x2 image: top row (y_img=0 -> fluid y=1) is (+1, 0), bottom row (y_img=1 -> fluid y=0) is (0, -1) with alpha 0.5
    const w = 4;
    const h = 2;
    const rgba = new Uint8ClampedArray(w * h * 4);
    for (let x = 0; x < w; x++) {
      const top = x * 4;
      rgba[top] = 255; // +1
      rgba[top + 1] = 128; // 0
      rgba[top + 2] = 0;
      rgba[top + 3] = 255;

      const bot = (w + x) * 4;
      rgba[bot] = 128; // 0
      rgba[bot + 1] = 0; // -1
      rgba[bot + 2] = 0;
      rgba[bot + 3] = 128; // ~0.502
    }
    const spec = decodeRgbaToVelocityField(rgba, w, h, {
      maxRes: 2,
      mode: 'rg-vector',
      strength: 1.5,
      blend: 'replace',
      flipY: true,
      label: 'test-rg',
    });
    expect(spec.width).toBe(2);
    expect(spec.height).toBe(2);
    expect(spec.strength).toBe(1.5);
    expect(spec.blend).toBe('replace');
    expect(spec.label).toBe('test-rg');
    expect(spec.vectors).toHaveLength(2 * 2 * 2);

    // Fluid row 0 (bottom, y_img=1): u ≈ 0, v ≈ -128/255
    expect(spec.vectors[0]).toBeCloseTo(0, 3);
    expect(spec.vectors[1]).toBeCloseTo(-128 / 255, 3);
    // Fluid row 1 (top, y_img=0): u ≈ +1, v ≈ 0
    expect(spec.vectors[4]).toBeCloseTo(1, 3);
    expect(spec.vectors[5]).toBeCloseTo(0, 3);

    expect(() => decodeRgbaToVelocityField(new Uint8Array(8), 1, 2)).toThrow();
    expect(() => decodeRgbaToVelocityField(new Uint8Array(8), 2, 2)).toThrow();
    expect(() =>
      decodeRgbaToVelocityField(rgba, w, h, { mode: 'bogus' as 'rg-vector' }),
    ).toThrow(/Invalid velocity image mode/);

    // Premultiplied transparent edge: averaging opaque (255, 128, 0, 255) with transparent (0, 0, 0, 0)
    // must yield u ≈ +0.5, NOT biased to 0 by un-weighted R averaging.
    const edgeRgba = new Uint8ClampedArray([
      255, 128, 0, 255,   0, 0, 0, 0,
      255, 128, 0, 255,   0, 0, 0, 0,
      255, 128, 0, 255,   0, 0, 0, 0,
      255, 128, 0, 255,   0, 0, 0, 0,
    ]);
    const edgeSpec = decodeRgbaToVelocityField(edgeRgba, 2, 4, { maxRes: 2, mode: 'rg-vector' });
    // Even if downsampled 4x2 -> 2x2:
    const edgeDown = new Uint8ClampedArray(4 * 2 * 4);
    for (let y = 0; y < 2; y++) {
      for (let x = 0; x < 4; x++) {
        const idx = (y * 4 + x) * 4;
        if (x % 2 === 0) {
          edgeDown[idx] = 255;
          edgeDown[idx + 1] = 128;
          edgeDown[idx + 3] = 255;
        }
      }
    }
    const downSpec = decodeRgbaToVelocityField(edgeDown, 4, 2, { maxRes: 2, mode: 'rg-vector' });
    expect(downSpec.vectors[0]).toBeCloseTo(0.5, 3);
    expect(downSpec.vectors[1]).toBeCloseTo(0, 3);
    expect(edgeSpec.vectors[0]).toBeCloseTo(1.0, 3);
    expect(edgeSpec.vectors[2]).toBeCloseTo(0.0, 3);
  });

  it('decodes grayscale images in luma-curl mode into a normalized divergence-free swirling field', () => {
    const res = 16;
    const rgba = new Uint8ClampedArray(res * res * 4);
    for (let y = 0; y < res; y++) {
      for (let x = 0; x < res; x++) {
        const fx = (x + 0.5) / res - 0.5;
        const fy = (y + 0.5) / res - 0.5;
        const luma = Math.round(255 * Math.exp(-(fx * fx + fy * fy) / (2 * 0.18 * 0.18)));
        const idx = (y * res + x) * 4;
        rgba[idx] = luma;
        rgba[idx + 1] = luma;
        rgba[idx + 2] = luma;
        rgba[idx + 3] = 255;
      }
    }
    const spec = decodeRgbaToVelocityField(rgba, res, res, { mode: 'luma-curl', maxRes: 16 });
    let maxMag = 0;
    for (let i = 0; i < spec.vectors.length; i += 2) {
      maxMag = Math.max(maxMag, Math.hypot(spec.vectors[i], spec.vectors[i + 1]));
    }
    expect(maxMag).toBeCloseTo(1.0, 3);

    // At (+x, 0) right of Gaussian peak, dL/dx < 0 and dL/dy = 0 => (u, v) = (dL/dy, -dL/dx) = (0, +)
    const sample = (i: number, j: number): [number, number] => [
      spec.vectors[(j * res + i) * 2],
      spec.vectors[(j * res + i) * 2 + 1],
    ];
    const [ur, vr] = sample(11, 8);
    expect(Math.abs(ur)).toBeLessThan(0.25);
    expect(vr).toBeGreaterThan(0.4);

    // Interior divergence via centered differences must be near zero
    let maxDiv = 0;
    for (let j = 2; j < res - 2; j++) {
      for (let i = 2; i < res - 2; i++) {
        const duDx = (sample(i + 1, j)[0] - sample(i - 1, j)[0]) * 0.5;
        const dvDy = (sample(i, j + 1)[1] - sample(i, j - 1)[1]) * 0.5;
        maxDiv = Math.max(maxDiv, Math.abs(duDx + dvDy));
      }
    }
    expect(maxDiv).toBeLessThan(1e-2);
  });

  it('generates preset velocity fields (vortex-lattice, swirl-ring, radial-burst)', () => {
    const lattice = generatePresetVelocityField('vortex-lattice', 16, 1.2, 'replace');
    expect(lattice.width).toBe(16);
    expect(lattice.height).toBe(16);
    expect(lattice.strength).toBe(1.2);
    expect(lattice.blend).toBe('replace');
    expect(lattice.vectors).toHaveLength(16 * 16 * 2);

    const ring = generatePresetVelocityField('swirl-ring', 16);
    expect(ring.vectors).toHaveLength(16 * 16 * 2);
    // Right of center (x=0.75, y=0.5) should swirl upward/downward (|v| > |u|)
    const rIdx = (8 * 16 + 12) * 2;
    expect(Math.abs(ring.vectors[rIdx + 1])).toBeGreaterThan(Math.abs(ring.vectors[rIdx]));

    const burst = generatePresetVelocityField('radial-burst', 16);
    expect(burst.vectors[rIdx]).toBeGreaterThan(0.1);
  });

  it('evaluates smooth C-infinity velocity brush kernels without singularity at center', () => {
    const r = 0.1;
    // Vortex CW vs CCW are exact opposites and vanish cleanly at exact center
    const [cx, cy] = evalVelocityBrushKernel(0.5, 0.5, 0.5, 0.5, 0.5, 0.5, r, 1.0, 'vortex-cw', 'periodic', 'periodic');
    expect(Math.hypot(cx, cy)).toBe(0);

    const [cwx, cwy] = evalVelocityBrushKernel(0.55, 0.5, 0.5, 0.5, 0.5, 0.5, r, 1.0, 'vortex-cw', 'periodic', 'periodic');
    const [ccwx, ccwy] = evalVelocityBrushKernel(0.55, 0.5, 0.5, 0.5, 0.5, 0.5, r, 1.0, 'vortex-ccw', 'periodic', 'periodic');
    expect(Math.abs(cwx)).toBeLessThan(1e-6);
    expect(cwy).toBeLessThan(-0.1); // clockwise at (+x, 0) points downward (-y)
    expect(ccwx).toBeCloseTo(-cwx, 6);
    expect(ccwy).toBeCloseTo(-cwy, 6);

    // Radial out vs in are exact opposites
    const [ox, oy] = evalVelocityBrushKernel(0.55, 0.5, 0.5, 0.5, 0.5, 0.5, r, 1.0, 'radial-out', 'periodic', 'periodic');
    const [ix, iy] = evalVelocityBrushKernel(0.55, 0.5, 0.5, 0.5, 0.5, 0.5, r, 1.0, 'radial-in', 'periodic', 'periodic');
    expect(ox).toBeGreaterThan(0.1);
    expect(Math.abs(oy)).toBeLessThan(1e-6);
    expect(ix).toBeCloseTo(-ox, 6);
    expect(iy).toBeCloseTo(-oy, 6);

    // Directional pushes along segment direction and defaults to +X on point click
    const [dx, dy] = evalVelocityBrushKernel(0.5, 0.5, 0.4, 0.5, 0.6, 0.5, r, 2.0, 'directional', 'walled', 'walled');
    expect(dx).toBeGreaterThan(1.0);
    expect(Math.abs(dy)).toBeLessThan(1e-6);
  });

  it('produces analytically divergence-free flow with strong curl for radial-out, radial-in, and radial-burst', () => {
    const measureDivAndCurl = (
      res: number,
      sample: (i: number, j: number) => [number, number],
      periodic = false,
    ) => {
      let maxSpeed = 0;
      let maxDiv = 0;
      let maxCurl = 0;
      const jStart = periodic ? 0 : 1;
      const jEnd = periodic ? res : res - 1;
      const iStart = periodic ? 0 : 1;
      const iEnd = periodic ? res : res - 1;
      const get = (i: number, j: number) =>
        periodic ? sample((i + res) % res, (j + res) % res) : sample(i, j);
      for (let j = 0; j < res; j++) {
        for (let i = 0; i < res; i++) {
          const [u, v] = sample(i, j);
          maxSpeed = Math.max(maxSpeed, Math.hypot(u, v));
        }
      }
      for (let j = jStart; j < jEnd; j++) {
        for (let i = iStart; i < iEnd; i++) {
          const duDx = (get(i + 1, j)[0] - get(i - 1, j)[0]) * (0.5 * res);
          const dvDy = (get(i, j + 1)[1] - get(i, j - 1)[1]) * (0.5 * res);
          const dvDx = (get(i + 1, j)[1] - get(i - 1, j)[1]) * (0.5 * res);
          const duDy = (get(i, j + 1)[0] - get(i, j - 1)[0]) * (0.5 * res);
          maxDiv = Math.max(maxDiv, Math.abs(duDx + dvDy));
          maxCurl = Math.max(maxCurl, Math.abs(dvDx - duDy));
        }
      }
      return { maxSpeed, maxDiv, maxCurl };
    };

    // Test both radial-out and radial-in across point and diagonal drag segments (res-scaled O(h^2) convergence)
    for (const mode of ['radial-out', 'radial-in'] as const) {
      for (const [x0, y0, x1, y1] of [
        [0.5, 0.5, 0.5, 0.5],
        [0.35, 0.37, 0.65, 0.63],
      ]) {
        const s32 = measureDivAndCurl(32, (i, j) =>
          evalVelocityBrushKernel(
            (i + 0.5) / 32,
            (j + 0.5) / 32,
            x0,
            y0,
            x1,
            y1,
            0.18,
            1.0,
            mode,
            'periodic',
            'periodic',
          ),
        );
        const s64 = measureDivAndCurl(64, (i, j) =>
          evalVelocityBrushKernel(
            (i + 0.5) / 64,
            (j + 0.5) / 64,
            x0,
            y0,
            x1,
            y1,
            0.18,
            1.0,
            mode,
            'periodic',
            'periodic',
          ),
        );
        const s128 = measureDivAndCurl(128, (i, j) =>
          evalVelocityBrushKernel(
            (i + 0.5) / 128,
            (j + 0.5) / 128,
            x0,
            y0,
            x1,
            y1,
            0.18,
            1.0,
            mode,
            'periodic',
            'periodic',
          ),
        );
        expect(s64.maxSpeed).toBeGreaterThan(0.5);
        expect(s64.maxCurl).toBeGreaterThan(5.0);
        // O(h^2) convergence: doubling resolution reduces centered-difference divergence ~4x
        expect(s64.maxDiv).toBeLessThan(s32.maxDiv * 0.3);
        expect(s128.maxDiv).toBeLessThan(s64.maxDiv * 0.3);
      }
    }

    // Periodic radial-burst preset: verify full periodic wrap divergence and tiny seam jump
    const burst = generatePresetVelocityField('radial-burst', 32, 1.0);
    const burstStats = measureDivAndCurl(
      32,
      (i, j) => [burst.vectors[(j * 32 + i) * 2], burst.vectors[(j * 32 + i) * 2 + 1]],
      true,
    );
    expect(burstStats.maxSpeed).toBeGreaterThan(0.5);
    expect(burstStats.maxCurl).toBeGreaterThan(5.0);
    expect(burstStats.maxDiv).toBeLessThan(1.5);

    let maxSeamJump = 0;
    for (let j = 0; j < 32; j++) {
      const l = (j * 32 + 0) * 2;
      const r = (j * 32 + 31) * 2;
      maxSeamJump = Math.max(
        maxSeamJump,
        Math.hypot(burst.vectors[l] - burst.vectors[r], burst.vectors[l + 1] - burst.vectors[r + 1]),
      );
    }
    expect(maxSeamJump).toBeLessThan(0.01);
  });

  it('validates velocity-brush and apply-velocity-field recipe ops and keeps WGSL <= 8 storage buffers', () => {
    expect(() =>
      validateRecipeOp({
        type: 'velocity-brush',
        x0: 0.4,
        y0: 0.5,
        x1: 0.5,
        y1: 0.5,
        radius: 0.08,
        strength: 1.5,
        mode: 'vortex-cw',
        project: false,
      }),
    ).not.toThrow();
    expect(() =>
      validateRecipeOp({
        type: 'velocity-brush',
        x0: 0.4,
        y0: 0.5,
        x1: 0.5,
        y1: 0.5,
        radius: 0,
        strength: 1.5,
        mode: 'vortex-cw',
      }),
    ).toThrow(/radius/);
    expect(() =>
      validateRecipeOp({
        type: 'velocity-brush',
        x0: 0.4,
        y0: 0.5,
        x1: 0.5,
        y1: 0.5,
        radius: 0.08,
        strength: 1.5,
        mode: 'invalid' as 'vortex-cw',
      }),
    ).toThrow(/mode/);

    const validField: VelocityFieldSpec = {
      width: 2,
      height: 2,
      vectors: [1, 0, 0, 1, -1, 0, 0, -1],
      strength: 1.0,
      blend: 'add',
    };
    expect(() =>
      validateRecipeOp({ type: 'apply-velocity-field', field: validField }),
    ).not.toThrow();
    expect(() =>
      validateRecipeOp({
        type: 'apply-velocity-field',
        field: { ...validField, width: 1 },
      }),
    ).toThrow(/width/);
    expect(() =>
      validateRecipeOp({
        type: 'apply-velocity-field',
        field: { ...validField, vectors: [0, 1, 2] },
      }),
    ).toThrow(/vectors/);
    expect(() =>
      validateRecipeOp({
        type: 'apply-velocity-field',
        field: { ...validField, strength: 0 },
      }),
    ).toThrow(/strength/);
    expect(() =>
      validateRecipeOp({
        type: 'apply-velocity-field',
        field: { ...validField, vectors: [1e30, 0, 0, 0, 0, 0, 0, 0] },
      }),
    ).toThrow(/vectors\[0\]/);

    // WGSL storage buffer budget check
    const storageMatches = velocityFieldWgsl.match(/var<storage/g) ?? [];
    expect(storageMatches.length).toBeLessThanOrEqual(8);
  });

  it('scales directional velocity brush drags invariant to pointer polling rate and rate-limits vortex/radial stamps', async () => {
    const vf = await import('../sim/velocityField');
    const radius = 0.06;
    const baseStrength = 1.0;

    // 1. Same 0.24-long drag split into 1, 2, 4, 8, 16, or 48 pointer segments must inject the
    //    same 2D integrated momentum and peak velocity (via <=0.25*r subdivision + exact capsule-area scaling).
    const dragLen = 0.24;
    const xStart = 0.38;
    const gridN = 64;
    const measureSplit = (segments: number) => {
      const seg = dragLen / segments;
      const pieces: Array<{ x0: number; y0: number; x1: number; y1: number; strength: number }> = [];
      for (let i = 0; i < segments; i++) {
        const sx0 = xStart + i * seg;
        const sx1 = sx0 + seg;
        for (const piece of vf.subdivideDirectionalBrushSegment(sx0, 0.5, sx1, 0.5, radius)) {
          pieces.push({
            x0: piece.x0,
            y0: piece.y0,
            x1: piece.x1,
            y1: piece.y1,
            strength: vf.computeDirectionalBrushDragStrength(baseStrength, radius, piece.length),
          });
        }
      }
      let momentumX = 0;
      let peakVx = 0;
      const cellArea = 1 / (gridN * gridN);
      for (let j = 0; j < gridN; j++) {
        const py = (j + 0.5) / gridN;
        for (let i = 0; i < gridN; i++) {
          const px = (i + 0.5) / gridN;
          let vx = 0;
          for (const p of pieces) {
            const [dvx] = evalVelocityBrushKernel(
              px,
              py,
              p.x0,
              p.y0,
              p.x1,
              p.y1,
              radius,
              p.strength,
              'directional',
              'walled',
              'walled',
            );
            vx += dvx;
          }
          momentumX += vx * cellArea;
          if (vx > peakVx) peakVx = vx;
        }
      }
      return { momentumX, peakVx, pieceCount: pieces.length };
    };

    const ref48 = measureSplit(48);
    expect(ref48.momentumX).toBeGreaterThan(0.012);
    expect(ref48.momentumX).toBeLessThan(0.02);
    expect(ref48.peakVx).toBeGreaterThan(0.3);
    expect(ref48.peakVx).toBeLessThan(1.0);

    for (const segs of [1, 2, 4, 8, 16]) {
      const m = measureSplit(segs);
      expect(Math.abs(m.momentumX - ref48.momentumX) / ref48.momentumX).toBeLessThan(0.01);
      expect(Math.abs(m.peakVx - ref48.peakVx) / ref48.peakVx).toBeLessThan(0.03);
    }

    // Smallest UI slider brushRadius (0.01) must also maintain momentum & peak invariance across splits
    const smallR = 0.01;
    const measureSmallSplit = (segments: number) => {
      const len = 0.08;
      const seg = len / segments;
      const pieces: Array<{ x0: number; y0: number; x1: number; y1: number; strength: number }> = [];
      for (let i = 0; i < segments; i++) {
        const sx0 = 0.46 + i * seg;
        const sx1 = sx0 + seg;
        for (const piece of vf.subdivideDirectionalBrushSegment(sx0, 0.5, sx1, 0.5, smallR)) {
          pieces.push({
            x0: piece.x0,
            y0: piece.y0,
            x1: piece.x1,
            y1: piece.y1,
            strength: vf.computeDirectionalBrushDragStrength(baseStrength, smallR, piece.length),
          });
        }
      }
      const nFine = 128;
      let momentumX = 0;
      let peakVx = 0;
      const cellArea = 1 / (nFine * nFine);
      for (let j = 54; j <= 74; j++) {
        const py = (j + 0.5) / nFine;
        for (let i = 50; i <= 78; i++) {
          const px = (i + 0.5) / nFine;
          let vx = 0;
          for (const p of pieces) {
            const [dvx] = evalVelocityBrushKernel(
              px,
              py,
              p.x0,
              p.y0,
              p.x1,
              p.y1,
              smallR,
              p.strength,
              'directional',
              'walled',
              'walled',
            );
            vx += dvx;
          }
          momentumX += vx * cellArea;
          if (vx > peakVx) peakVx = vx;
        }
      }
      return { momentumX, peakVx };
    };
    const smallRef96 = measureSmallSplit(96);
    expect(smallRef96.peakVx).toBeGreaterThan(0.5);
    for (const segs of [1, 8, 32]) {
      const m = measureSmallSplit(segs);
      expect(Math.abs(m.momentumX - smallRef96.momentumX) / smallRef96.momentumX).toBeLessThan(0.01);
      expect(Math.abs(m.peakVx - smallRef96.peakVx) / smallRef96.peakVx).toBeLessThan(0.03);
    }

    // Huge single-step jump is capped cleanly; negligible jitter yields 0
    expect(vf.computeDirectionalBrushDragStrength(baseStrength, radius, 1e-6)).toBe(0);
    expect(vf.computeDirectionalBrushDragStrength(baseStrength, radius, 0.25)).toBeLessThanOrEqual(
      baseStrength * 0.6 + 1e-9,
    );
    expect(vf.subdivideDirectionalBrushSegment(0.2, 0.5, 0.2 + 1e-6, 0.5, radius)).toEqual([]);

    // 2. Vortex / radial stamps: calm click, gentler drag/hold, and gated by spacing or interval
    const clickStr = vf.computeStampVelocityBrushStrength('click', baseStrength);
    const dragStr = vf.computeStampVelocityBrushStrength('drag', baseStrength);
    const holdStr = vf.computeStampVelocityBrushStrength('hold', baseStrength);
    expect(clickStr).toBeGreaterThan(dragStr);
    expect(dragStr).toBeGreaterThan(holdStr);
    expect(clickStr).toBeLessThan(baseStrength * 0.6);
    expect(holdStr).toBeGreaterThan(0);

    // High-frequency tiny jitter (1px moves every 8ms) must NOT trigger a stamp until spacing or interval is met
    expect(vf.shouldEmitVelocityStamp(0.002, radius, 8)).toBe(false);
    expect(vf.shouldEmitVelocityStamp(0.015, radius, 40)).toBe(false);
    expect(vf.shouldEmitVelocityStamp(radius * 0.5, radius, 10)).toBe(true);
    expect(vf.shouldEmitVelocityStamp(0.001, radius, vf.VELOCITY_STAMP_MIN_INTERVAL_MS)).toBe(true);
  });
});

