import { describe, expect, it } from 'vitest';
import {
  MAX_PIGMENTS,
  buildDefaultPresetPalette,
  evalKubelkaMunkChannel,
  evalKubelkaMunkRgb,
  generateMarblingPalette,
  hexToLinearRgb,
  linearToSrgb,
  pigmentToKubelkaMunk,
  srgbToLinear,
} from '../sim/kubelkaMunk';
import { clonePigments, hexToRgbNormalized, isValidHexColor, type PigmentSpec } from '../sim/types';

function makePigment(color: string, opacity: number): PigmentSpec {
  return { color, opacity, density: 0, viscosity: 1, surfactant: 1 };
}

describe('Thin-film Kubelka-Munk optical model (Milestone 3)', () => {
  it('round-trips sRGB <-> linear RGB accurately across [0, 1]', () => {
    for (const v of [0, 0.01, 0.04045, 0.1, 0.25, 0.5, 0.8, 1]) {
      expect(linearToSrgb(srgbToLinear(v))).toBeCloseTo(v, 5);
    }
  });

  it('reduces identically to paper reflectance at zero thickness and converges to masstone at large thickness', () => {
    const paper = hexToLinearRgb('#f4efe6');
    const pigments = [
      makePigment('#174061', 0.7),
      makePigment('#e06b57', 0.7),
      makePigment('#f0d99e', 0.7),
      makePigment('#000000', 1.0),
      makePigment('#ffffff', 1.0),
    ].map(pigmentToKubelkaMunk);

    // Zero thickness -> exact paper sRGB
    const bare = evalKubelkaMunkRgb([0, 0, 0, 0, 0], pigments, paper);
    expect(bare[0]).toBeCloseTo(linearToSrgb(paper[0]), 5);
    expect(bare[1]).toBeCloseTo(linearToSrgb(paper[1]), 5);
    expect(bare[2]).toBeCloseTo(linearToSrgb(paper[2]), 5);

    // Large thickness -> converges tightly to true pigment color for dark, mid, light, black, white
    const targets = [
      [0x17 / 255, 0x40 / 255, 0x61 / 255],
      [0xe0 / 255, 0x6b / 255, 0x57 / 255],
      [0xf0 / 255, 0xd9 / 255, 0x9e / 255],
      [0, 0, 0],
      [1, 1, 1],
    ];
    for (let k = 0; k < targets.length; k++) {
      const h = [0, 0, 0, 0, 0];
      h[k] = 8.0;
      const out = evalKubelkaMunkRgb(h, pigments, paper);
      for (let c = 0; c < 3; c++) {
        expect(Number.isFinite(out[c])).toBe(true);
        expect(out[c]).toBeGreaterThanOrEqual(0);
        expect(out[c]).toBeLessThanOrEqual(1);
        expect(Math.abs(out[c] - targets[k][c])).toBeLessThan(0.03);
      }
    }
  });

  it('reproduces exact Beer-Lambert two-pass absorption in the transparent suminagashi limit (opacity = 0)', () => {
    const paper: [number, number, number] = [0.92, 0.88, 0.80];
    const spec = makePigment('#2060c0', 0.0);
    const km = pigmentToKubelkaMunk(spec);
    expect(km.sr).toBe(0);
    expect(km.sg).toBe(0);
    expect(km.sb).toBe(0);

    // For S = 0, exact analytical reflectance is R_g * exp(-2 * K * h)
    for (const h of [0, 0.25, 0.5, 1.0, 2.5]) {
      const rPred = evalKubelkaMunkChannel(km.kr * h, 0, paper[0]);
      const gPred = evalKubelkaMunkChannel(km.kg * h, 0, paper[1]);
      const bPred = evalKubelkaMunkChannel(km.kb * h, 0, paper[2]);
      expect(rPred).toBeCloseTo(paper[0] * Math.exp(-2 * km.kr * h), 6);
      expect(gPred).toBeCloseTo(paper[1] * Math.exp(-2 * km.kg * h), 6);
      expect(bPred).toBeCloseTo(paper[2] * Math.exp(-2 * km.kb * h), 6);
    }

    // At h = 1 over white paper (R_g = 1), linear reflectance matches pigment linear RGB
    const targetLin = hexToLinearRgb('#2060c0');
    const outOverWhite = evalKubelkaMunkRgb([1.0], [km], [1, 1, 1]);
    expect(srgbToLinear(outOverWhite[0])).toBeCloseTo(targetLin[0], 4);
    expect(srgbToLinear(outOverWhite[1])).toBeCloseTo(targetLin[1], 4);
    expect(srgbToLinear(outOverWhite[2])).toBeCloseTo(targetLin[2], 4);
  });

  it('deepens opaque marbling paint monotonically from pastel (thin) to deep true color (thick)', () => {
    const paper = hexToLinearRgb('#f5f0e6');
    const crimson = pigmentToKubelkaMunk(makePigment('#c82838', 0.65));

    const thin = evalKubelkaMunkRgb([0.08], [crimson], paper);
    const mid = evalKubelkaMunkRgb([0.55], [crimson], paper);
    const thick = evalKubelkaMunkRgb([1.8], [crimson], paper);

    const paperSrgb: [number, number, number] = [
      linearToSrgb(paper[0]),
      linearToSrgb(paper[1]),
      linearToSrgb(paper[2]),
    ];
    const distFromPaper = (rgb: [number, number, number]) =>
      Math.hypot(rgb[0] - paperSrgb[0], rgb[1] - paperSrgb[1], rgb[2] - paperSrgb[2]);
    const chroma = (rgb: [number, number, number]) => Math.max(...rgb) - Math.min(...rgb);
    const luma = (rgb: [number, number, number]) => 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2];

    // Thin layer is pastel (higher luminance, closer to paper) over light paper; thicker deepens monotonically
    expect(luma(thin)).toBeGreaterThan(luma(mid));
    expect(luma(mid)).toBeGreaterThan(luma(thick));
    expect(distFromPaper(thick)).toBeGreaterThan(distFromPaper(mid));
    expect(distFromPaper(mid)).toBeGreaterThan(distFromPaper(thin));
    expect(chroma(thick)).toBeGreaterThan(chroma(thin) * 1.15);
  });

  it('mixes yellow and cyan pigments subtractively into vibrant green rather than muddy gray', () => {
    const paper = hexToLinearRgb('#f8f6f0');
    const yellow = pigmentToKubelkaMunk(makePigment('#f5e027', 0.6));
    const cyan = pigmentToKubelkaMunk(makePigment('#1295d8', 0.6));

    // Equal mix of yellow + cyan
    const mixed = evalKubelkaMunkRgb([0.7, 0.7], [yellow, cyan], paper);
    // Green channel must dominate both red and blue significantly (vibrant green, NOT gray!)
    expect(mixed[1]).toBeGreaterThan(mixed[0] + 0.18);
    expect(mixed[1]).toBeGreaterThan(mixed[2] + 0.15);
    expect(mixed[1]).toBeGreaterThan(0.45);
  });

  it('satisfies exact discrete maximum principle for opaque palette pigments (opacity = 1)', () => {
    const paper = hexToLinearRgb('#f4efe6');
    const pA = pigmentToKubelkaMunk({ color: '#334d66', opacity: 1.0 }); // (51, 77, 102) / 255
    const pB = pigmentToKubelkaMunk({ color: '#ccb399', opacity: 1.0 }); // (204, 179, 153) / 255

    const colA = evalKubelkaMunkRgb([4.0, 0.0], [pA, pB], paper);
    const colB = evalKubelkaMunkRgb([0.0, 4.0], [pA, pB], paper);

    const aR = 51 / 255;
    const aG = 77 / 255;
    const aB = 102 / 255;
    const bR = 204 / 255;
    const bG = 179 / 255;
    const bB = 153 / 255;

    expect(colA[0]).toBeCloseTo(aR, 4);
    expect(colA[1]).toBeCloseTo(aG, 4);
    expect(colA[2]).toBeCloseTo(aB, 4);
    expect(colB[0]).toBeCloseTo(bR, 4);
    expect(colB[1]).toBeCloseTo(bG, 4);
    expect(colB[2]).toBeCloseTo(bB, 4);

    for (const t of [0.1, 0.25, 0.5, 0.75, 0.9]) {
      const m = evalKubelkaMunkRgb([4.0 * (1 - t), 4.0 * t], [pA, pB], paper);
      expect(m[0]).toBeGreaterThanOrEqual(aR - 1e-4);
      expect(m[0]).toBeLessThanOrEqual(bR + 1e-4);
      expect(m[1]).toBeGreaterThanOrEqual(aG - 1e-4);
      expect(m[1]).toBeLessThanOrEqual(bG + 1e-4);
      expect(m[2]).toBeGreaterThanOrEqual(aB - 1e-4);
      expect(m[2]).toBeLessThanOrEqual(bB + 1e-4);
    }
  });

  it('stays strictly finite and within [0, 1] across extreme K, S, and R_g inputs', () => {
    const cases: Array<[number, number, number]> = [
      [0, 0, 0],
      [0, 0, 1],
      [0, 1e4, 0],
      [0, 1e4, 1],
      [1e4, 0, 1],
      [1e4, 1e4, 0.5],
      [1e-8, 1e-8, 0.5],
      [1e-6, 0, 0.9],
      [0, 1e-6, 0.2],
    ];
    for (const [kh, sh, rg] of cases) {
      const r = evalKubelkaMunkChannel(kh, sh, rg);
      expect(Number.isFinite(r), `kh=${kh} sh=${sh} rg=${rg}`).toBe(true);
      expect(r).toBeGreaterThanOrEqual(0);
      expect(r).toBeLessThanOrEqual(1);
    }
  });

  it('generates deterministic 8-pigment palettes and preset palettes', () => {
    const p1 = generateMarblingPalette(42, 5);
    const p2 = generateMarblingPalette(42, 5);
    const p3 = generateMarblingPalette(99, 5);

    expect(p1.pigments).toHaveLength(MAX_PIGMENTS);
    expect(p1).toEqual(p2);
    expect(p1.pigments[0].color).not.toBe(p3.pigments[0].color);

    const rt = buildDefaultPresetPalette('rayleigh-taylor');
    expect(rt.pigments).toHaveLength(MAX_PIGMENTS);
    expect(rt.pigments[0].density).toBe(-1);
    expect(rt.pigments[1].density).toBe(1);
  });

  it('rejects malformed 3/6-char hex strings without producing NaN, clones pigment objects, and avoids absorption dips near opacity=0.25', () => {
    expect(isValidHexColor('#f0a')).toBe(true);
    expect(isValidHexColor('#1a2b3c')).toBe(true);
    expect(isValidHexColor('#xyz')).toBe(false);
    expect(isValidHexColor('#ggg')).toBe(false);
    expect(isValidHexColor('#12345z')).toBe(false);
    expect(isValidHexColor('#12345')).toBe(false);

    for (const bad of ['#xyz', '#ggg', '#12345z', 'not-a-hex']) {
      const rgb = hexToRgbNormalized(bad);
      expect(rgb.every((c) => Number.isFinite(c) && c >= 0 && c <= 1)).toBe(true);
    }

    const src: PigmentSpec[] = [
      { color: '#334d66', opacity: 1, density: 0, viscosity: 1, surfactant: 1 },
    ];
    const cloned = clonePigments(src);
    cloned[0].color = '#ffffff';
    expect(src[0].color).toBe('#334d66');

    // Mid-tone absorption should stay smooth near opacity = 0.25 (no 7x cliff relative to opacity = 0)
    const k0 = pigmentToKubelkaMunk(makePigment('#80a0c0', 0.0));
    const k25 = pigmentToKubelkaMunk(makePigment('#80a0c0', 0.25));
    expect(k25.kr).toBeGreaterThan(k0.kr * 0.45);
    expect(k25.kg).toBeGreaterThan(k0.kg * 0.4);
  });

  it('defines 5 curated 8-pigment palettes and computes thin-film Kubelka-Munk swatch previews', async () => {
    const km = await import('../sim/kubelkaMunk');
    const curated = (km as unknown as {
      CURATED_PALETTES: Array<{
        id: string;
        name: string;
        paperColor: string;
        numColors: number;
        pigments: PigmentSpec[];
      }>;
    }).CURATED_PALETTES;
    const previewFn = (km as unknown as {
      computePigmentSwatchPreview: (
        spec: Pick<PigmentSpec, 'color' | 'opacity'>,
        paperColor: string,
      ) => { thinHex: string; midHex: string; thickHex: string };
    }).computePigmentSwatchPreview;

    expect(curated.map((p) => p.id)).toEqual([
      'prussian-blue',
      'traditional-ebru',
      'coral-teal',
      'suminagashi-ink',
      'jovian-ochre',
    ]);
    for (const preset of curated) {
      expect(preset.name.length).toBeGreaterThan(0);
      expect(isValidHexColor(preset.paperColor)).toBe(true);
      expect(preset.numColors).toBeGreaterThanOrEqual(2);
      expect(preset.numColors).toBeLessThanOrEqual(MAX_PIGMENTS);
      expect(preset.pigments).toHaveLength(MAX_PIGMENTS);
      for (const spec of preset.pigments) {
        expect(isValidHexColor(spec.color)).toBe(true);
        expect(spec.opacity).toBeGreaterThanOrEqual(0);
        expect(spec.opacity).toBeLessThanOrEqual(1);
        expect(spec.density).toBeGreaterThanOrEqual(-1);
        expect(spec.density).toBeLessThanOrEqual(1);
        expect(spec.viscosity).toBeGreaterThanOrEqual(0);
        expect(spec.viscosity).toBeLessThanOrEqual(2);
        expect(spec.surfactant).toBeGreaterThanOrEqual(0);
        expect(spec.surfactant).toBeLessThanOrEqual(3);
      }
    }

    const preview = previewFn({ color: '#162c46', opacity: 0.78 }, '#f4f1ea');
    expect(preview.thinHex).toMatch(/^#[0-9a-f]{6}$/);
    expect(preview.midHex).toMatch(/^#[0-9a-f]{6}$/);
    expect(preview.thickHex).toMatch(/^#[0-9a-f]{6}$/);

    const paperRgb = hexToRgbNormalized('#f4f1ea');
    const dist = (hex: string) => {
      const rgb = hexToRgbNormalized(hex);
      return Math.hypot(rgb[0] - paperRgb[0], rgb[1] - paperRgb[1], rgb[2] - paperRgb[2]);
    };
    expect(dist(preview.thinHex)).toBeLessThan(dist(preview.midHex));
    expect(dist(preview.midHex)).toBeLessThan(dist(preview.thickHex));
  });

  it('generates harmonious marbling palettes with dark anchor, light separator, and bounded mineral saturation', () => {
    const rgbToHsl = (hex: string): [number, number, number] => {
      const [r, g, b] = hexToRgbNormalized(hex);
      const max = Math.max(r, g, b);
      const min = Math.min(r, g, b);
      const l = 0.5 * (max + min);
      const d = max - min;
      if (d < 1e-6) return [0, 0, l];
      const s = l > 0.5 ? d / (2 - max - min) : d / (max + min);
      let h = 0;
      if (max === r) h = ((g - b) / d + (g < b ? 6 : 0)) * 60;
      else if (max === g) h = ((b - r) / d + 2) * 60;
      else h = ((r - g) / d + 4) * 60;
      return [h, s, l];
    };

    for (let seed = 1; seed <= 30; seed++) {
      const pal = generateMarblingPalette(seed * 97, 5, 'marbling');
      expect(isValidHexColor(pal.paperColor)).toBe(true);
      const active = pal.pigments.slice(0, 5).map((p) => rgbToHsl(p.color));
      const minL = Math.min(...active.map(([, , l]) => l));
      const maxL = Math.max(...active.map(([, , l]) => l));
      const maxS = Math.max(...active.map(([, s]) => s));
      // Every generated marbling palette has a deep tonal anchor, a light cream separator, and restrained saturation
      expect(minL, `seed=${seed} dark anchor`).toBeLessThanOrEqual(0.32);
      expect(maxL, `seed=${seed} light separator`).toBeGreaterThanOrEqual(0.78);
      expect(maxS, `seed=${seed} mineral saturation`).toBeLessThanOrEqual(0.72);
    }

    // Suminagashi generator keeps a deep charcoal/ink anchor and subdued ink-wash saturation
    for (let seed = 1; seed <= 10; seed++) {
      const sumi = generateMarblingPalette(seed * 53, 4, 'suminagashi');
      const [, anchorS, anchorL] = rgbToHsl(sumi.pigments[0].color);
      expect(anchorL).toBeLessThanOrEqual(0.24);
      expect(anchorS).toBeLessThanOrEqual(0.36);
      for (const p of sumi.pigments.slice(0, 4)) {
        expect(rgbToHsl(p.color)[1]).toBeLessThanOrEqual(0.46);
      }
    }
  });
});

