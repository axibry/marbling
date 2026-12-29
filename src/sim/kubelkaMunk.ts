import { SeededRng } from './prng';
import {
  DEFAULT_PIGMENTS,
  MAX_PIGMENTS,
  clonePigments,
  hexToRgbNormalized,
  opticalModeToInt,
  type OpticalMode,
  type PigmentSpec,
  type PresetName,
} from './types';

export { MAX_PIGMENTS };

export interface PigmentOpticalConstants {
  kr: number;
  kg: number;
  kb: number;
  sr: number;
  sg: number;
  sb: number;
}

export function srgbToLinear(c: number): number {
  const x = Math.max(0, Math.min(1, c));
  return x <= 0.04045 ? x / 12.92 : Math.pow((x + 0.055) / 1.055, 2.4);
}

export function linearToSrgb(c: number): number {
  const x = Math.max(0, Math.min(1, c));
  return x <= 0.0031308 ? x * 12.92 : 1.055 * Math.pow(x, 1 / 2.4) - 0.055;
}

export function hexToLinearRgb(hex: string): [number, number, number] {
  const [r, g, b] = hexToRgbNormalized(hex);
  return [srgbToLinear(r), srgbToLinear(g), srgbToLinear(b)];
}

function rgbToHex(r: number, g: number, b: number): string {
  const toByte = (v: number) =>
    Math.max(0, Math.min(255, Math.round(v * 255)))
      .toString(16)
      .padStart(2, '0');
  return `#${toByte(r)}${toByte(g)}${toByte(b)}`;
}

/**
 * Maps a PigmentSpec (sRGB hex color + opacity in [0, 1]) to analytical thin-film
 * Kubelka-Munk absorption (K) and scattering (S) coefficients per RGB channel.
 *
 * - opacity = 0: S = 0, K = -0.5 * ln(R_target) -> exact two-pass Beer-Lambert glazing (suminagashi ink)
 * - opacity in (0, 1): smooth transition into high-scattering Kubelka-Munk marbling paint where
 *   thin layers appear pastel over light paper and thickened/contracted layers deepen to masstone R_inf.
 * - opacity = 1: high hiding power (S = 24), saturating tightly to true color at thick coverage.
 */
export function pigmentToKubelkaMunk(
  spec: Pick<PigmentSpec, 'color' | 'opacity'>,
): PigmentOpticalConstants {
  const alpha = Math.max(0, Math.min(1, Number.isFinite(spec.opacity) ? spec.opacity : 0.65));
  const [rr, gg, bb] = hexToLinearRgb(spec.color);

  // Calibrated scattering curve:
  // - alpha = 0: S = 0 (exact Beer-Lambert suminagashi glazing)
  // - alpha in (0.3..0.85): realistic marbling paint where thin layers (h ~ 0.1..0.2) stay pastel
  //   over light paper and contracted/thickened layers (h ~ 1..2) deepen richly toward masstone R_inf
  // - alpha -> 1.0: ramps smoothly to high-hiding opaque paint (S ~ 20+) for solid coverage
  const meanRef = Math.max(0.05, Math.min(0.95, (rr + gg + bb) / 3));
  const lumScale = 0.22 + 1.5 * meanRef;
  const sLow = 1.8 * Math.pow(alpha, 1.35);
  const highT = Math.max(0, (alpha - 0.8) / 0.2);
  const sHigh = 24.0 * highT * highT * highT;
  const s = alpha <= 0 ? 0 : sLow * lumScale + sHigh;
  const blT = Math.max(0, 1 - alpha / 0.45);
  const blWeight = blT * blT;

  const calcK = (rLin: number): number => {
    const rSafe = Math.max(1e-4, Math.min(1.0, rLin));
    const kKm = (s * (1 - rSafe) * (1 - rSafe)) / (2 * rSafe);
    const kBl = -0.5 * Math.log(rSafe);
    return kKm + blWeight * kBl;
  };

  return {
    kr: calcK(rr),
    kg: calcK(gg),
    kb: calcK(bb),
    sr: s,
    sg: s,
    sb: s,
  };
}

/**
 * Overflow-free exact thin-film Kubelka-Munk reflectance for a single spectral channel.
 * Uses only exp(-2B) and exp(-B) (no sinh/cosh overflow) and handles S = 0 (Beer-Lambert),
 * K = 0 (pure scattering white), h = 0 (bare paper), and h -> inf (masstone R_inf) smoothly.
 *
 * Reference: Kubelka & Munk (1931), "Ein Beitrag zur Optik der Farbanstriche";
 * Kubelka (1948), J. Opt. Soc. Am. 38(5), 448-457.
 */
export function evalKubelkaMunkChannel(kh: number, sh: number, rg: number): number {
  const k = Math.max(0, kh);
  const s = Math.max(0, sh);
  const g = Math.max(0, Math.min(1, rg));
  const a = k + s;
  if (a <= 1e-7) return g;

  const b = Math.sqrt(Math.max(0, k * (k + 2 * s)));
  if (b < 1e-4) {
    // Pure scattering limit (K -> 0): R_0 = S / (1 + S), T_0 = 1 / (1 + S)
    const r0 = s / (1 + s);
    const t0 = 1 / (1 + s);
    const denom = Math.max(1e-7, 1 - r0 * g);
    return Math.max(0, Math.min(1, r0 + (t0 * t0 * g) / denom));
  }

  const e1 = Math.exp(-b);
  const e2 = e1 * e1;
  const oneMinusE2 = 1 - e2;
  const denom = Math.max(1e-12, a * oneMinusE2 + b * (1 + e2));
  const r0 = (s * oneMinusE2) / denom;
  const t0 = (2 * b * e1) / denom;
  const bounce = Math.max(1e-7, 1 - r0 * g);
  return Math.max(0, Math.min(1, r0 + (t0 * t0 * g) / bounce));
}

/**
 * Evaluates thin-film Kubelka-Munk sRGB color for up to 8 pigment thicknesses over paper reflectance.
 * Total K*h = sum(h_k * K_k) and S*h = sum(h_k * S_k) yield physically authentic subtractive mixing.
 */
export function evalKubelkaMunkRgb(
  thicknesses: ArrayLike<number>,
  pigments: readonly PigmentOpticalConstants[],
  paperLinearRgb: readonly [number, number, number],
  depthScale = 1.0,
): [number, number, number] {
  const count = Math.min(thicknesses.length, pigments.length);
  let khR = 0;
  let khG = 0;
  let khB = 0;
  let shR = 0;
  let shG = 0;
  let shB = 0;

  for (let k = 0; k < count; k++) {
    const h = thicknesses[k];
    if (h <= 0) continue;
    const hs = h * depthScale;
    const p = pigments[k];
    khR += hs * p.kr;
    khG += hs * p.kg;
    khB += hs * p.kb;
    shR += hs * p.sr;
    shG += hs * p.sg;
    shB += hs * p.sb;
  }

  const linR = evalKubelkaMunkChannel(khR, shR, paperLinearRgb[0]);
  const linG = evalKubelkaMunkChannel(khG, shG, paperLinearRgb[1]);
  const linB = evalKubelkaMunkChannel(khB, shB, paperLinearRgb[2]);
  return [linearToSrgb(linR), linearToSrgb(linG), linearToSrgb(linB)];
}

/**
 * Returns curated default 8-channel pigment palette and paper color for each built-in preset.
 * Preserves Milestone 1/2 visual aesthetics while activating physical Kubelka-Munk & density specs.
 */
export function buildDefaultPresetPalette(preset: PresetName): {
  paperColor: string;
  pigments: PigmentSpec[];
  numColors: number;
} {
  if (preset === 'shear-jet') {
    const base = clonePigments(DEFAULT_PIGMENTS);
    const jovianColors = ['#dbc7a8', '#c27347', '#855c47', '#ede3cc', '#a66b46', '#6b4d3e', '#d6b68a', '#4a5568'];
    for (let i = 0; i < MAX_PIGMENTS; i++) {
      base[i].color = jovianColors[i];
      base[i].opacity = 0.72;
    }
    return { paperColor: '#e8dcc8', pigments: base, numColors: 4 };
  }

  if (preset === 'channel-obstacle') {
    const base = clonePigments(DEFAULT_PIGMENTS);
    base[0] = { color: '#1c4d7a', opacity: 0.78, density: 0.0, viscosity: 1.0, surfactant: 1.0 };
    base[1] = { color: '#edab47', opacity: 0.78, density: 0.0, viscosity: 1.0, surfactant: 1.0 };
    return { paperColor: '#f4efe6', pigments: base, numColors: 2 };
  }

  if (preset === 'rayleigh-taylor') {
    const base = clonePigments(DEFAULT_PIGMENTS);
    // Light saffron-amber lower layer (density = -1), heavy marine-cobalt upper layer (density = +1)
    base[0] = { color: '#f2a838', opacity: 0.85, density: -1.0, viscosity: 1.0, surfactant: 1.0 };
    base[1] = { color: '#173875', opacity: 0.85, density: 1.0, viscosity: 1.0, surfactant: 1.0 };
    return { paperColor: '#f4efe6', pigments: base, numColors: 2 };
  }

  if (preset === 'stone') {
    const base = clonePigments(DEFAULT_PIGMENTS);
    const stoneColors = ['#183a5c', '#d85c4a', '#268a86', '#e8b954', '#5c3c7e', '#3a7a5c', '#c93f5d', '#2b2d42'];
    for (let i = 0; i < MAX_PIGMENTS; i++) {
      base[i].color = stoneColors[i];
      base[i].opacity = 0.62;
    }
    return { paperColor: '#f5f0e6', pigments: base, numColors: 5 };
  }

  // swirl & vortex-pair: slot 0 deep marine-indigo, slot 1 terracotta-coral (ensures strong blue/warm contrast for inflow bands too)
  const base = clonePigments(DEFAULT_PIGMENTS);
  return { paperColor: '#f4efe6', pigments: base, numColors: 5 };
}

function hslToHex(hDeg: number, s: number, l: number): string {
  const h = (((hDeg % 360) + 360) % 360) / 360;
  const sat = Math.max(0, Math.min(1, s));
  const lig = Math.max(0, Math.min(1, l));
  const q = lig < 0.5 ? lig * (1 + sat) : lig + sat - lig * sat;
  const p = 2 * lig - q;
  const hue2rgb = (tIn: number) => {
    let t = tIn;
    if (t < 0) t += 1;
    if (t > 1) t -= 1;
    if (t < 1 / 6) return p + (q - p) * 6 * t;
    if (t < 1 / 2) return q;
    if (t < 2 / 3) return p + (q - p) * (2 / 3 - t) * 6;
    return p;
  };
  return rgbToHex(hue2rgb(h + 1 / 3), hue2rgb(h), hue2rgb(h - 1 / 3));
}

/**
 * Generates a deterministic, artistically balanced 8-pigment marbling palette from a PRNG seed.
 * Uses split-complementary / Ebru tonal anchors so random refreshes stay rich and harmonious.
 */
export function generateMarblingPalette(
  seed: number,
  numColors = 5,
  style: 'marbling' | 'suminagashi' | 'jovian' = 'marbling',
): { paperColor: string; pigments: PigmentSpec[] } {
  const rng = new SeededRng(seed >>> 0);
  const baseHue = rng.next() * 360;
  const goldenAngle = 137.508;
  const count = Math.max(2, Math.min(MAX_PIGMENTS, Math.round(numColors)));

  const pigments: PigmentSpec[] = [];
  for (let i = 0; i < MAX_PIGMENTS; i++) {
    const hue = (baseHue + i * goldenAngle + (rng.next() - 0.5) * 18) % 360;
    let sat: number;
    let lig: number;
    let opacity: number;

    if (style === 'suminagashi') {
      sat = i === 0 ? 0.15 + rng.next() * 0.2 : 0.48 + rng.next() * 0.28;
      lig = i === 0 ? 0.14 + rng.next() * 0.1 : 0.34 + rng.next() * 0.24;
      opacity = 0.08 + rng.next() * 0.12;
    } else if (style === 'jovian') {
      const warmHue = 18 + ((i * 23 + rng.next() * 14) % 48);
      sat = 0.32 + rng.next() * 0.32;
      lig = 0.28 + ((i % 4) * 0.18) + rng.next() * 0.08;
      opacity = 0.65 + rng.next() * 0.18;
      pigments.push({
        color: hslToHex(warmHue, sat, Math.min(0.86, lig)),
        opacity,
        density: 0,
        viscosity: 1.0,
        surfactant: 1.0,
      });
      continue;
    } else {
      // Traditional Ebru / Stone marbling: alternating deep anchors and luminous accents
      const isDeep = i % 3 === 0;
      const isLight = i % 3 === 2 && i < count;
      sat = isDeep ? 0.52 + rng.next() * 0.25 : 0.62 + rng.next() * 0.26;
      lig = isDeep
        ? 0.22 + rng.next() * 0.12
        : isLight
          ? 0.64 + rng.next() * 0.14
          : 0.42 + rng.next() * 0.14;
      opacity = 0.58 + rng.next() * 0.16;
    }

    pigments.push({
      color: hslToHex(hue, sat, lig),
      opacity,
      density: 0.0,
      viscosity: 1.0,
      surfactant: 0.9 + rng.next() * 0.25,
    });
  }

  const paperColor =
    style === 'suminagashi'
      ? '#f7f4ec'
      : style === 'jovian'
        ? '#e8dcc8'
        : hslToHex(36 + rng.next() * 14, 0.26, 0.93);

  return { paperColor, pigments };
}

/**
 * Packs 8 pigments' Kubelka-Munk (K, S) constants, paper linear RGB, and optical mode into
 * a 16-byte-aligned 288-byte Float32Array matching `PaletteUniform` in `render.wgsl`:
 *   - K[0..7]: 8 * vec4<f32>(kr, kg, kb, 0)  (32 floats, 128 bytes)
 *   - S[0..7]: 8 * vec4<f32>(sr, sg, sb, 0)  (32 floats, 128 bytes)
 *   - paperAndMode: vec4<f32>(paperLinR, paperLinG, paperLinB, opticalModeFloat) (4 floats, 16 bytes)
 *   - opticalParams: vec4<f32>(depthScale, softBlend, 0, 0) (4 floats, 16 bytes)
 * Total: 72 floats = 288 bytes.
 */
export const PALETTE_UNIFORM_BYTES = 288;

export function packPaletteUniform(
  pigments: readonly PigmentSpec[],
  paperColor: string,
  opticalMode: OpticalMode,
): Float32Array {
  const out = new Float32Array(PALETTE_UNIFORM_BYTES / 4);
  for (let i = 0; i < MAX_PIGMENTS; i++) {
    const spec = pigments[i] ?? DEFAULT_PIGMENTS[i];
    const km = pigmentToKubelkaMunk(spec);
    const kBase = i * 4;
    out[kBase] = km.kr;
    out[kBase + 1] = km.kg;
    out[kBase + 2] = km.kb;
    out[kBase + 3] = spec.density;

    const sBase = 32 + i * 4;
    out[sBase] = km.sr;
    out[sBase + 1] = km.sg;
    out[sBase + 2] = km.sb;
    out[sBase + 3] = spec.opacity;
  }

  const [pr, pg, pb] = hexToLinearRgb(paperColor);
  out[64] = pr;
  out[65] = pg;
  out[66] = pb;
  out[67] = opticalModeToInt(opticalMode);

  // Marbling: crisp sharp K-M (depthScale = 1.0); Turbulent: soft atmospheric K-M (depthScale = 0.78)
  out[68] = opticalMode === 'turbulent' ? 0.78 : 1.0;
  out[69] = opticalMode === 'turbulent' ? 1.0 : 0.0;
  out[70] = 0;
  out[71] = 0;

  return out;
}

export interface CuratedPalettePreset {
  id: 'traditional-ebru' | 'suminagashi-ink' | 'jovian-ochre' | 'indigo-gold' | 'botanical';
  name: string;
  paperColor: string;
  numColors: number;
  pigments: readonly PigmentSpec[];
}

function makePaletteSpecs(
  entries: ReadonlyArray<readonly [string, number, number?, number?, number?]>,
): readonly PigmentSpec[] {
  return entries.map(([color, opacity, density = 0, viscosity = 1.0, surfactant = 1.0]) => ({
    color,
    opacity,
    density,
    viscosity,
    surfactant,
  }));
}

/** Five curated 8-pigment palettes tuned for thin-film Kubelka-Munk marbling and turbulent scenes. */
export const CURATED_PALETTES: readonly CuratedPalettePreset[] = [
  {
    id: 'traditional-ebru',
    name: 'Ebru',
    paperColor: '#f4efe6',
    numColors: 5,
    pigments: makePaletteSpecs([
      ['#183a5c', 0.68],
      ['#d85c4a', 0.68],
      ['#268a86', 0.65],
      ['#e8b954', 0.66],
      ['#5c3c7e', 0.68],
      ['#3a7a5c', 0.65],
      ['#c93f5d', 0.68],
      ['#2b2d42', 0.72],
    ]),
  },
  {
    id: 'suminagashi-ink',
    name: 'Sumi',
    paperColor: '#f7f4ec',
    numColors: 4,
    pigments: makePaletteSpecs([
      ['#1f242d', 0.08, 0, 1.0, 1.05],
      ['#35536b', 0.14, 0, 1.0, 1.0],
      ['#5e6e78', 0.1, 0, 1.0, 1.05],
      ['#8a5a44', 0.12, 0, 1.0, 1.0],
      ['#2d4a47', 0.12, 0, 1.0, 1.0],
      ['#738594', 0.08, 0, 1.0, 1.1],
      ['#4e4259', 0.14, 0, 1.0, 1.0],
      ['#a69076', 0.1, 0, 1.0, 1.05],
    ]),
  },
  {
    id: 'jovian-ochre',
    name: 'Jovian',
    paperColor: '#e8dcc8',
    numColors: 5,
    pigments: makePaletteSpecs([
      ['#c27347', 0.74],
      ['#dbc7a8', 0.7],
      ['#855c47', 0.76],
      ['#ede3cc', 0.68],
      ['#a66b46', 0.74],
      ['#6b4d3e', 0.78],
      ['#d6b68a', 0.7],
      ['#4a5568', 0.74],
    ]),
  },
  {
    id: 'indigo-gold',
    name: 'Indigo',
    paperColor: '#f5f1e8',
    numColors: 4,
    pigments: makePaletteSpecs([
      ['#13294b', 0.76],
      ['#d9a441', 0.72],
      ['#2d5d8c', 0.68],
      ['#f0d99e', 0.64],
      ['#0f1c33', 0.82],
      ['#b8822c', 0.74],
      ['#5682a3', 0.62],
      ['#7a542e', 0.72],
    ]),
  },
  {
    id: 'botanical',
    name: 'Flora',
    paperColor: '#f3f1e7',
    numColors: 5,
    pigments: makePaletteSpecs([
      ['#2c5e42', 0.7],
      ['#d97a66', 0.66],
      ['#769e7d', 0.62],
      ['#e5c168', 0.64],
      ['#4b3b52', 0.72],
      ['#a64b56', 0.68],
      ['#9ab596', 0.58],
      ['#233b33', 0.78],
    ]),
  },
];

/**
 * Evaluates thin-film Kubelka-Munk sRGB preview colors for a single pigment over `paperColor`
 * at thin (`h = 0.25`), mid (`h = 0.75`), and thick (`h = 1.8`) coverage so UI wells display
 * authentic paper-to-masstone pigment depth gradients.
 */
export function computePigmentSwatchPreview(
  spec: Pick<PigmentSpec, 'color' | 'opacity'>,
  paperColor: string,
): { thinHex: string; midHex: string; thickHex: string } {
  const paper = hexToLinearRgb(paperColor);
  const km = pigmentToKubelkaMunk(spec);
  const thin = evalKubelkaMunkRgb([0.25], [km], paper, 1.0);
  const mid = evalKubelkaMunkRgb([0.75], [km], paper, 1.0);
  const thick = evalKubelkaMunkRgb([1.8], [km], paper, 1.0);
  return {
    thinHex: rgbToHex(thin[0], thin[1], thin[2]),
    midHex: rgbToHex(mid[0], mid[1], mid[2]),
    thickHex: rgbToHex(thick[0], thick[1], thick[2]),
  };
}
