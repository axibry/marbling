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
 * Tuned for mineral marbling harmony and clear dark-to-light Kubelka-Munk value contrast.
 */
export function buildDefaultPresetPalette(preset: PresetName): {
  paperColor: string;
  pigments: PigmentSpec[];
  numColors: number;
} {
  if (preset === 'shear-jet') {
    const jovian = CURATED_PALETTES.find((p) => p.id === 'jovian-ochre')!;
    return {
      paperColor: jovian.paperColor,
      pigments: clonePigments(jovian.pigments),
      numColors: 4,
    };
  }

  if (preset === 'channel-obstacle') {
    const base = clonePigments(DEFAULT_PIGMENTS);
    base[0] = { color: '#1d3550', opacity: 0.78, density: 0.0, viscosity: 1.0, surfactant: 1.0 };
    base[1] = { color: '#d8a856', opacity: 0.76, density: 0.0, viscosity: 1.0, surfactant: 1.0 };
    return { paperColor: '#f5f0e6', pigments: base, numColors: 2 };
  }

  if (preset === 'rayleigh-taylor') {
    const base = clonePigments(DEFAULT_PIGMENTS);
    // Light warm ochre lower layer (density = -1), heavy deep indigo-cobalt upper layer (density = +1)
    base[0] = { color: '#e5a246', opacity: 0.84, density: -1.0, viscosity: 1.0, surfactant: 1.0 };
    base[1] = { color: '#1a365d', opacity: 0.86, density: 1.0, viscosity: 1.0, surfactant: 1.0 };
    return { paperColor: '#f5f0e6', pigments: base, numColors: 2 };
  }

  if (preset === 'stone') {
    const ebru = CURATED_PALETTES.find((p) => p.id === 'traditional-ebru')!;
    return {
      paperColor: ebru.paperColor,
      pigments: clonePigments(ebru.pigments),
      numColors: ebru.numColors,
    };
  }

  // swirl & vortex-pair: deep indigo slate & warm ochre lead slots with mineral Ebru companions
  return {
    paperColor: '#f5f0e6',
    pigments: clonePigments(DEFAULT_PIGMENTS),
    numColors: 5,
  };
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

function wrapHue(h: number): number {
  return ((h % 360) + 360) % 360;
}

/**
 * Generates a deterministic, artistically harmonious 8-pigment marbling palette from a PRNG seed.
 * Uses constrained mineral color-harmony grammars (monochrome tonal ramp + cream, analogous triad,
 * two-pole complementary marbling, or jewel anchor + earth tones) with clear dark-to-light value
 * hierarchy and bounded pigment saturation instead of clashing rainbow hue hops.
 */
export function generateMarblingPalette(
  seed: number,
  numColors = 5,
  style: 'marbling' | 'suminagashi' | 'jovian' = 'marbling',
): { paperColor: string; pigments: PigmentSpec[] } {
  const rng = new SeededRng(seed >>> 0);
  const count = Math.max(2, Math.min(MAX_PIGMENTS, Math.round(numColors)));

  if (style === 'suminagashi') {
    // Pine-soot dark anchor + cohesive cool/warm muted ink wash tints on warm washi
    const tintHue = [205, 192, 222, 168, 28, 252][Math.floor(rng.next() * 6)] + (rng.next() - 0.5) * 18;
    const accentHue = wrapHue(tintHue + (rng.next() < 0.5 ? 28 : -28));
    const slots: Array<[number, number, number, number]> = [
      [tintHue, 0.14 + rng.next() * 0.12, 0.13 + rng.next() * 0.06, 0.1 + rng.next() * 0.06],
      [tintHue, 0.24 + rng.next() * 0.18, 0.30 + rng.next() * 0.10, 0.12 + rng.next() * 0.06],
      [wrapHue(tintHue + 10), 0.14 + rng.next() * 0.14, 0.52 + rng.next() * 0.10, 0.08 + rng.next() * 0.06],
      [accentHue, 0.24 + rng.next() * 0.18, 0.42 + rng.next() * 0.10, 0.12 + rng.next() * 0.06],
      [wrapHue(tintHue - 12), 0.26 + rng.next() * 0.16, 0.23 + rng.next() * 0.08, 0.14 + rng.next() * 0.05],
      [tintHue, 0.10 + rng.next() * 0.10, 0.66 + rng.next() * 0.08, 0.08 + rng.next() * 0.05],
      [wrapHue(accentHue + 14), 0.18 + rng.next() * 0.14, 0.34 + rng.next() * 0.10, 0.12 + rng.next() * 0.06],
      [36 + rng.next() * 10, 0.20 + rng.next() * 0.12, 0.60 + rng.next() * 0.10, 0.10 + rng.next() * 0.05],
    ];
    return {
      paperColor: '#f7f4ec',
      pigments: slots.map(([h, s, l, op]) => ({
        color: hslToHex(h, s, l),
        opacity: op,
        density: 0,
        viscosity: 1.0,
        surfactant: 0.96 + rng.next() * 0.16,
      })),
    };
  }

  if (style === 'jovian') {
    const baseWarm = 20 + rng.next() * 20; // ochre / sienna / terracotta band
    const slateHue = 205 + rng.next() * 20;
    const specs: Array<[number, number, number, number]> = [
      [baseWarm, 0.44 + rng.next() * 0.14, 0.46 + rng.next() * 0.08, 0.74],
      [baseWarm + 14, 0.32 + rng.next() * 0.12, 0.77 + rng.next() * 0.06, 0.7],
      [baseWarm - 6, 0.34 + rng.next() * 0.14, 0.32 + rng.next() * 0.07, 0.76],
      [baseWarm + 18, 0.28 + rng.next() * 0.10, 0.87 + rng.next() * 0.05, 0.68],
      [baseWarm + 5, 0.40 + rng.next() * 0.14, 0.56 + rng.next() * 0.08, 0.74],
      [baseWarm - 8, 0.28 + rng.next() * 0.12, 0.22 + rng.next() * 0.06, 0.78],
      [baseWarm + 12, 0.42 + rng.next() * 0.12, 0.67 + rng.next() * 0.07, 0.7],
      [slateHue, 0.16 + rng.next() * 0.10, 0.38 + rng.next() * 0.08, 0.74],
    ];
    return {
      paperColor: hslToHex(baseWarm + 14, 0.28, 0.89),
      pigments: specs.map(([h, s, l, op]) => ({
        color: hslToHex(h, s, l),
        opacity: op,
        density: 0,
        viscosity: 1.0,
        surfactant: 1.0,
      })),
    };
  }

  // Traditional & creative marbling: sample one of 4 restrained color-harmony grammars
  const scheme = Math.floor(rng.next() * 4);
  const baseHue = rng.next() * 360;
  const creamHue = 36 + rng.next() * 12;
  const slots: Array<[number, number, number, number]> = [];

  if (scheme === 0) {
    // 0: Monochrome tonal ramp + warm cream + subtle complementary glint (Amanda's blue bouquet style)
    const drift = rng.next() < 0.5 ? 1 : -1;
    const glintHue = wrapHue(baseHue + 165 + (rng.next() - 0.5) * 30);
    slots.push(
      [wrapHue(baseHue - 8 * drift), 0.44 + rng.next() * 0.14, 0.19 + rng.next() * 0.06, 0.78],
      [wrapHue(baseHue), 0.42 + rng.next() * 0.14, 0.35 + rng.next() * 0.07, 0.7],
      [wrapHue(baseHue + 8 * drift), 0.34 + rng.next() * 0.14, 0.54 + rng.next() * 0.07, 0.66],
      [wrapHue(baseHue + 14 * drift), 0.28 + rng.next() * 0.12, 0.75 + rng.next() * 0.06, 0.64],
      [creamHue, 0.24 + rng.next() * 0.10, 0.88 + rng.next() * 0.04, 0.72],
      [wrapHue(baseHue - 16 * drift), 0.38 + rng.next() * 0.14, 0.27 + rng.next() * 0.06, 0.74],
      [wrapHue(baseHue + 18 * drift), 0.26 + rng.next() * 0.12, 0.65 + rng.next() * 0.06, 0.64],
      [glintHue, 0.38 + rng.next() * 0.14, 0.56 + rng.next() * 0.08, 0.68],
    );
  } else if (scheme === 1) {
    // 1: Analogous triad + parchment cream + deep ink anchor
    const span = 24 + rng.next() * 14;
    const hA = wrapHue(baseHue);
    const hB = wrapHue(baseHue + span);
    const hC = wrapHue(baseHue - span);
    slots.push(
      [hA, 0.44 + rng.next() * 0.14, 0.21 + rng.next() * 0.06, 0.76],
      [hB, 0.46 + rng.next() * 0.14, 0.50 + rng.next() * 0.08, 0.68],
      [hC, 0.36 + rng.next() * 0.14, 0.42 + rng.next() * 0.08, 0.66],
      [hB, 0.30 + rng.next() * 0.12, 0.74 + rng.next() * 0.06, 0.64],
      [creamHue, 0.24 + rng.next() * 0.10, 0.88 + rng.next() * 0.04, 0.72],
      [hC, 0.40 + rng.next() * 0.14, 0.28 + rng.next() * 0.06, 0.72],
      [hA, 0.30 + rng.next() * 0.12, 0.63 + rng.next() * 0.06, 0.64],
      [hA, 0.16 + rng.next() * 0.10, 0.16 + rng.next() * 0.05, 0.8],
    );
  } else if (scheme === 2) {
    // 2: Two-pole complementary marbling (e.g., deep teal + warm coral + sand/ivory)
    const compHue = wrapHue(baseHue + 168 + (rng.next() - 0.5) * 24);
    slots.push(
      [baseHue, 0.46 + rng.next() * 0.14, 0.21 + rng.next() * 0.06, 0.76],
      [compHue, 0.50 + rng.next() * 0.14, 0.54 + rng.next() * 0.08, 0.68],
      [wrapHue(baseHue + 12), 0.36 + rng.next() * 0.14, 0.42 + rng.next() * 0.07, 0.66],
      [wrapHue(compHue + 14), 0.38 + rng.next() * 0.14, 0.74 + rng.next() * 0.06, 0.66],
      [creamHue, 0.24 + rng.next() * 0.10, 0.89 + rng.next() * 0.04, 0.72],
      [wrapHue(compHue - 10), 0.42 + rng.next() * 0.14, 0.38 + rng.next() * 0.07, 0.72],
      [wrapHue(baseHue - 10), 0.26 + rng.next() * 0.12, 0.66 + rng.next() * 0.06, 0.62],
      [baseHue, 0.22 + rng.next() * 0.10, 0.16 + rng.next() * 0.04, 0.8],
    );
  } else {
    // 3: Classic mineral earth & jewel anchor (indigo/spruce/plum + ochre/terracotta/sage/cream)
    const jewelHues = [210, 190, 152, 265, 345];
    const jewelHue = wrapHue(jewelHues[Math.floor(rng.next() * jewelHues.length)] + (rng.next() - 0.5) * 16);
    const earthWarm = 16 + rng.next() * 24;
    const ochreHue = 36 + rng.next() * 14;
    const sageHue = 148 + rng.next() * 24;
    slots.push(
      [jewelHue, 0.44 + rng.next() * 0.14, 0.21 + rng.next() * 0.06, 0.76],
      [ochreHue, 0.48 + rng.next() * 0.14, 0.57 + rng.next() * 0.07, 0.66],
      [earthWarm, 0.46 + rng.next() * 0.14, 0.48 + rng.next() * 0.07, 0.68],
      [sageHue, 0.24 + rng.next() * 0.12, 0.46 + rng.next() * 0.08, 0.66],
      [creamHue, 0.24 + rng.next() * 0.10, 0.88 + rng.next() * 0.04, 0.72],
      [wrapHue(jewelHue + 10), 0.34 + rng.next() * 0.12, 0.38 + rng.next() * 0.07, 0.68],
      [wrapHue(earthWarm - 6), 0.40 + rng.next() * 0.12, 0.34 + rng.next() * 0.06, 0.72],
      [jewelHue, 0.14 + rng.next() * 0.10, 0.18 + rng.next() * 0.05, 0.78],
    );
  }

  // Ensure the active `count` slice always retains a light separator if count is 3 or 4
  if (count === 3 || count === 4) {
    const lightSlot = slots[4];
    slots[4] = slots[count - 1];
    slots[count - 1] = lightSlot;
  }

  const pigments: PigmentSpec[] = slots.map(([h, s, l, op]) => ({
    color: hslToHex(h, Math.min(0.68, s), Math.max(0.14, Math.min(0.92, l))),
    opacity: op,
    density: 0.0,
    viscosity: 1.0,
    surfactant: 0.92 + rng.next() * 0.18,
  }));

  const paperColor = hslToHex(creamHue, 0.22 + rng.next() * 0.08, 0.935);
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
  id: 'prussian-blue' | 'traditional-ebru' | 'coral-teal' | 'suminagashi-ink' | 'jovian-ochre';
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

/** Five harmonious, craft-inspired 8-pigment palettes tuned for thin-film Kubelka-Munk marbling and turbulent scenes. */
export const CURATED_PALETTES: readonly CuratedPalettePreset[] = [
  {
    id: 'prussian-blue',
    name: 'Prussian',
    paperColor: '#f4f1ea',
    numColors: 5,
    pigments: makePaletteSpecs([
      ['#162c46', 0.78],
      ['#2b557a', 0.7],
      ['#6089a8', 0.65],
      ['#b8cedc', 0.62],
      ['#ece5d5', 0.74],
      ['#1c4259', 0.72],
      ['#8eaec2', 0.64],
      ['#c89b62', 0.68],
    ]),
  },
  {
    id: 'traditional-ebru',
    name: 'Ebru',
    paperColor: '#f5f0e6',
    numColors: 5,
    pigments: makePaletteSpecs([
      ['#1d3550', 0.74],
      ['#d8a856', 0.66],
      ['#5a8178', 0.66],
      ['#c45c44', 0.68],
      ['#ede4d2', 0.72],
      ['#3d5f73', 0.68],
      ['#8f463b', 0.72],
      ['#2a2c34', 0.78],
    ]),
  },
  {
    id: 'coral-teal',
    name: 'Coral',
    paperColor: '#f6f1e9',
    numColors: 5,
    pigments: makePaletteSpecs([
      ['#153e4d', 0.76],
      ['#d9715c', 0.68],
      ['#3b7d85', 0.66],
      ['#efc39d', 0.66],
      ['#f2eadc', 0.72],
      ['#a84a45', 0.72],
      ['#83b0b0', 0.62],
      ['#1e2b36', 0.8],
    ]),
  },
  {
    id: 'suminagashi-ink',
    name: 'Sumi',
    paperColor: '#f7f4ec',
    numColors: 4,
    pigments: makePaletteSpecs([
      ['#1e2329', 0.12, 0, 1.0, 1.05],
      ['#3c5266', 0.14, 0, 1.0, 1.0],
      ['#768692', 0.1, 0, 1.0, 1.05],
      ['#8c6d56', 0.12, 0, 1.0, 1.0],
      ['#2c4244', 0.14, 0, 1.0, 1.0],
      ['#9ea8ad', 0.08, 0, 1.0, 1.1],
      ['#4f4c5c', 0.14, 0, 1.0, 1.0],
      ['#b39e84', 0.1, 0, 1.0, 1.05],
    ]),
  },
  {
    id: 'jovian-ochre',
    name: 'Jovian',
    paperColor: '#ece1cf',
    numColors: 5,
    pigments: makePaletteSpecs([
      ['#be6d42', 0.74],
      ['#decab0', 0.7],
      ['#7c513d', 0.76],
      ['#f1e7d4', 0.68],
      ['#a96c48', 0.74],
      ['#563d33', 0.78],
      ['#d2ae7e', 0.7],
      ['#566573', 0.74],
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
