/**
 * Milestone 6: Direct velocity-field brush & arbitrary 2D vector-field image import.
 *
 * Supports:
 * - Smooth C^infinity direct velocity brushes (`directional`, `vortex-cw`, `vortex-ccw`,
 *   `radial-out`, `radial-in`) with zero center singularity.
 * - Image-to-vector-field decoding (`rg-vector`: 8-bit RG flow-map encoding; `luma-curl`:
 *   normalized centered-difference streamfunction curl from grayscale/photo luminance).
 * - Preset analytical vector fields (`vortex-lattice`, `swirl-ring`, `radial-burst`).
 */

import type { GpuContext } from '../gpu/context';
import { StorageBuffer, UniformBuffer } from '../gpu/bufferPool';
import { ComputeKernel } from '../gpu/compute';
import type { MacGrid } from './grid';
import type { BoundaryMode } from './types';
import velocityFieldWgsl from './shaders/velocity_field.wgsl?raw';

export const VALID_VELOCITY_BRUSH_MODES = [
  'directional',
  'vortex-cw',
  'vortex-ccw',
  'radial-out',
  'radial-in',
] as const;
export type VelocityBrushMode = (typeof VALID_VELOCITY_BRUSH_MODES)[number];

export const VALID_VELOCITY_FIELD_BLENDS = ['add', 'replace'] as const;
export type VelocityFieldBlend = (typeof VALID_VELOCITY_FIELD_BLENDS)[number];

export const VALID_VELOCITY_IMAGE_MODES = ['rg-vector', 'luma-curl'] as const;
export type VelocityImageMode = (typeof VALID_VELOCITY_IMAGE_MODES)[number];

export const VELOCITY_FIELD_MIN_RES = 2;
export const VELOCITY_FIELD_MAX_RES = 256;
export const VELOCITY_FIELD_MAX_STRENGTH = 20;

export interface VelocityFieldSpec {
  width: number;
  height: number;
  /** Row-major [u0, v0, u1, v1, ...] in fluid coordinates (+Y up). */
  vectors: number[];
  /** Multiplicative scale applied on injection (default 1.0, range (0, 20]). */
  strength?: number;
  /** Whether to add onto or replace the existing velocity field (default 'add'). */
  blend?: VelocityFieldBlend;
  /** Optional human-readable label (e.g. filename or preset name). */
  label?: string;
}

export function isValidVelocityBrushMode(value: unknown): value is VelocityBrushMode {
  return (
    typeof value === 'string' &&
    (VALID_VELOCITY_BRUSH_MODES as readonly string[]).includes(value)
  );
}

export function isValidVelocityFieldBlend(value: unknown): value is VelocityFieldBlend {
  return (
    typeof value === 'string' &&
    (VALID_VELOCITY_FIELD_BLENDS as readonly string[]).includes(value)
  );
}

export function isValidVelocityImageMode(value: unknown): value is VelocityImageMode {
  return (
    typeof value === 'string' &&
    (VALID_VELOCITY_IMAGE_MODES as readonly string[]).includes(value)
  );
}

export function velocityBrushModeToInt(mode: VelocityBrushMode): number {
  switch (mode) {
    case 'directional':
      return 0;
    case 'vortex-cw':
      return 1;
    case 'vortex-ccw':
      return 2;
    case 'radial-out':
      return 3;
    case 'radial-in':
      return 4;
  }
}

export function flipVelocityBrushMode(mode: VelocityBrushMode): VelocityBrushMode {
  if (mode === 'vortex-cw') return 'vortex-ccw';
  if (mode === 'vortex-ccw') return 'vortex-cw';
  if (mode === 'radial-out') return 'radial-in';
  if (mode === 'radial-in') return 'radial-out';
  return mode;
}

export const VELOCITY_STAMP_MIN_INTERVAL_MS = 90;
export const VELOCITY_STAMP_SPACING_FRAC = 0.45;
/** Maximum sub-segment length (as a fraction of brush radius) for interactive directional drags. */
export const VELOCITY_DIRECTIONAL_MAX_SUBSEG_FRAC = 0.25;
const VELOCITY_DIRECTIONAL_MAX_SUBSEGS = 32;
const INV_SQRT_PI = 1 / Math.sqrt(Math.PI);

/**
 * Splits a long interactive `directional` velocity-brush drag segment into uniform pieces of
 * length at most `0.25 * radius` (capped at 32 pieces) so low-rate pointer jumps never hit the
 * per-segment strength cap or produce uneven velocity peaks compared to high-rate polling.
 */
export function subdivideDirectionalBrushSegment(
  x0: number,
  y0: number,
  x1: number,
  y1: number,
  radius: number,
): Array<{ x0: number; y0: number; x1: number; y1: number; length: number }> {
  const dx = x1 - x0;
  const dy = y1 - y0;
  const segLen = Math.hypot(dx, dy);
  if (!Number.isFinite(segLen) || segLen < 1e-4) {
    return [];
  }
  const r = Math.max(0.005, Number.isFinite(radius) ? radius : 0.06);
  const maxPieceLen = r * VELOCITY_DIRECTIONAL_MAX_SUBSEG_FRAC;
  const count = Math.max(1, Math.min(VELOCITY_DIRECTIONAL_MAX_SUBSEGS, Math.ceil(segLen / maxPieceLen)));
  const pieceLen = segLen / count;
  const out: Array<{ x0: number; y0: number; x1: number; y1: number; length: number }> = [];
  for (let i = 0; i < count; i++) {
    const t0 = i / count;
    const t1 = (i + 1) / count;
    out.push({
      x0: x0 + dx * t0,
      y0: y0 + dy * t0,
      x1: x0 + dx * t1,
      y1: y0 + dy * t1,
      length: pieceLen,
    });
  }
  return out;
}

/**
 * Scales an interactive `directional` velocity-brush drag segment by travel length relative to
 * brush radius and normalizes by the exact 2D capsule footprint area ratio
 * `A_capsule(L) / (pi * r^2) = 1 + L / (sqrt(pi) * r)` of the `exp(-d^2 / r^2)` kernel.
 * Paired with `subdivideDirectionalBrushSegment`, both total injected momentum and peak velocity
 * stay invariant to mouse/trackpad polling rate and never spike into turbulent noise.
 */
export function computeDirectionalBrushDragStrength(
  baseStrength: number,
  radius: number,
  segLen: number,
): number {
  if (!Number.isFinite(baseStrength) || baseStrength <= 0 || !Number.isFinite(segLen) || segLen < 1e-4) {
    return 0;
  }
  const r = Math.max(0.005, Number.isFinite(radius) ? radius : 0.06);
  const u = segLen / r;
  const scale = Math.min(0.6, (u * 0.35) / (1 + u * INV_SQRT_PI));
  return baseStrength * scale;
}

/**
 * Returns calm, calibrated per-stamp strength for interactive `vortex-*` and `radial-*` brushes:
 * initial click gives a crisp impulse, while drag/hold ticks stay gentle so overlapping stamps
 * never blow up velocity.
 */
export function computeStampVelocityBrushStrength(
  kind: 'click' | 'drag' | 'hold',
  baseStrength: number,
): number {
  if (!Number.isFinite(baseStrength) || baseStrength <= 0) return 0;
  if (kind === 'click') return baseStrength * 0.45;
  if (kind === 'drag') return baseStrength * 0.22;
  return baseStrength * 0.16;
}

/**
 * Gates non-directional (`vortex-*` / `radial-*`) drag stamps so high-frequency pointer jitter
 * cannot stack full-strength stamps on every pixel move.
 */
export function shouldEmitVelocityStamp(
  accumDist: number,
  radius: number,
  elapsedMs: number,
): boolean {
  const r = Math.max(0.005, Number.isFinite(radius) ? radius : 0.06);
  return accumDist >= r * VELOCITY_STAMP_SPACING_FRAC || elapsedMs >= VELOCITY_STAMP_MIN_INTERVAL_MS;
}

/**
 * Exact piecewise linear byte mapping: `0 -> -1`, `128 -> 0`, `255 -> +1`.
 */
export function decodeByteToSignedUnit(b: number): number {
  const c = Math.max(0, Math.min(255, b));
  return c <= 128 ? (c - 128) / 128 : (c - 128) / 127;
}

function quantize4(v: number): number {
  return Math.round(v * 1e4) / 1e4;
}

/**
 * Decodes an RGBA image buffer into a compact, deterministic `VelocityFieldSpec`.
 * - `'rg-vector'`: treats R/G as signed flow-map vector components weighted by alpha.
 * - `'luma-curl'`: computes alpha-weighted Rec.709 luminance and takes its normalized
 *   centered-difference curl `(dL/dy, -dL/dx)` to turn any image into a swirling flow field.
 */
export function decodeRgbaToVelocityField(
  rgba: Uint8Array | Uint8ClampedArray,
  imgW: number,
  imgH: number,
  opts: {
    maxRes?: number;
    mode?: VelocityImageMode;
    strength?: number;
    blend?: VelocityFieldBlend;
    flipY?: boolean;
    label?: string;
  } = {},
): VelocityFieldSpec {
  const w = Math.floor(imgW);
  const h = Math.floor(imgH);
  if (!Number.isFinite(imgW) || !Number.isFinite(imgH) || w < VELOCITY_FIELD_MIN_RES || h < VELOCITY_FIELD_MIN_RES) {
    throw new Error(`Image dimensions (${imgW}×${imgH}) must be at least ${VELOCITY_FIELD_MIN_RES}×${VELOCITY_FIELD_MIN_RES}.`);
  }
  if (rgba.length < w * h * 4) {
    throw new Error(`RGBA buffer too short (${rgba.length} bytes for ${w}×${h} image).`);
  }

  const maxRes = Math.max(
    VELOCITY_FIELD_MIN_RES,
    Math.min(VELOCITY_FIELD_MAX_RES, Math.floor(opts.maxRes ?? 64)),
  );
  const outW = Math.max(VELOCITY_FIELD_MIN_RES, Math.min(maxRes, w));
  const outH = Math.max(VELOCITY_FIELD_MIN_RES, Math.min(maxRes, h));
  const mode = opts.mode ?? 'rg-vector';
  if (!isValidVelocityImageMode(mode)) {
    throw new Error(`Invalid velocity image mode "${String(mode)}".`);
  }
  const flipY = opts.flipY !== false;
  const strength = opts.strength ?? 1.0;
  const blend = opts.blend ?? 'add';

  if (!Number.isFinite(strength) || strength <= 0 || strength > VELOCITY_FIELD_MAX_STRENGTH) {
    throw new Error(`Invalid velocity field strength "${strength}".`);
  }

  const boxU = mode === 'rg-vector' ? new Float32Array(outW * outH) : null;
  const boxV = mode === 'rg-vector' ? new Float32Array(outW * outH) : null;
  const boxLuma = mode === 'luma-curl' ? new Float32Array(outW * outH) : null;

  for (let oj = 0; oj < outH; oj++) {
    const imgRow = flipY ? outH - 1 - oj : oj;
    const y0 = Math.floor((imgRow * h) / outH);
    const y1 = Math.max(y0 + 1, Math.floor(((imgRow + 1) * h) / outH));
    for (let oi = 0; oi < outW; oi++) {
      const x0 = Math.floor((oi * w) / outW);
      const x1 = Math.max(x0 + 1, Math.floor(((oi + 1) * w) / outW));
      let su = 0;
      let sv = 0;
      let sl = 0;
      let count = 0;
      for (let y = y0; y < y1 && y < h; y++) {
        for (let x = x0; x < x1 && x < w; x++) {
          const p = (y * w + x) * 4;
          const a = rgba[p + 3] / 255;
          if (boxU && boxV) {
            su += decodeByteToSignedUnit(rgba[p]) * a;
            sv += decodeByteToSignedUnit(rgba[p + 1]) * a;
          } else {
            sl += ((0.2126 * rgba[p] + 0.7152 * rgba[p + 1] + 0.0722 * rgba[p + 2]) / 255) * a;
          }
          count++;
        }
      }
      const inv = count > 0 ? 1 / count : 1;
      const idx = oj * outW + oi;
      if (boxU && boxV) {
        boxU[idx] = su * inv;
        boxV[idx] = sv * inv;
      } else if (boxLuma) {
        boxLuma[idx] = sl * inv;
      }
    }
  }

  const vectors = new Array<number>(outW * outH * 2);
  if (boxU && boxV) {
    for (let i = 0; i < outW * outH; i++) {
      vectors[i * 2] = quantize4(boxU[i]);
      vectors[i * 2 + 1] = quantize4(boxV[i]);
    }
  } else if (boxLuma) {
    // Rec.709 alpha-weighted luminance streamfunction -> centered finite-difference curl (dL/dy, -dL/dx)
    const rawU = new Float32Array(outW * outH);
    const rawV = new Float32Array(outW * outH);
    let maxMag = 0;
    for (let j = 0; j < outH; j++) {
      const jm = Math.max(0, j - 1);
      const jp = Math.min(outH - 1, j + 1);
      const dyDen = Math.max(1, jp - jm);
      for (let i = 0; i < outW; i++) {
        const im = Math.max(0, i - 1);
        const ip = Math.min(outW - 1, i + 1);
        const dxDen = Math.max(1, ip - im);
        const dLdy = (boxLuma[jp * outW + i] - boxLuma[jm * outW + i]) / dyDen;
        const dLdx = (boxLuma[j * outW + ip] - boxLuma[j * outW + im]) / dxDen;
        const idx = j * outW + i;
        rawU[idx] = dLdy;
        rawV[idx] = -dLdx;
        const mag = Math.hypot(dLdy, dLdx);
        if (mag > maxMag) maxMag = mag;
      }
    }
    const invMax = maxMag > 1e-8 ? 1 / maxMag : 0;
    for (let i = 0; i < outW * outH; i++) {
      vectors[i * 2] = quantize4(rawU[i] * invMax);
      vectors[i * 2 + 1] = quantize4(rawV[i] * invMax);
    }
  }

  const spec: VelocityFieldSpec = {
    width: outW,
    height: outH,
    vectors,
    strength,
    blend,
  };
  if (opts.label) {
    spec.label = opts.label;
  }
  return spec;
}

/**
 * Generates an analytical preset 2D vector field for quick experimentation and testing.
 */
export function generatePresetVelocityField(
  kind: 'vortex-lattice' | 'swirl-ring' | 'radial-burst',
  res = 32,
  strength = 1.0,
  blend: VelocityFieldBlend = 'add',
): VelocityFieldSpec {
  if (!Number.isFinite(strength) || strength <= 0 || strength > VELOCITY_FIELD_MAX_STRENGTH) {
    throw new Error(`Invalid velocity field strength "${strength}".`);
  }
  const n = Math.max(VELOCITY_FIELD_MIN_RES, Math.min(VELOCITY_FIELD_MAX_RES, Math.floor(res)));
  const vectors = new Array<number>(n * n * 2);

  for (let j = 0; j < n; j++) {
    const y = (j + 0.5) / n;
    for (let i = 0; i < n; i++) {
      const x = (i + 0.5) / n;
      let u = 0;
      let v = 0;
      if (kind === 'vortex-lattice') {
        u = Math.sin(2 * Math.PI * x) * Math.cos(2 * Math.PI * y);
        v = -Math.cos(2 * Math.PI * x) * Math.sin(2 * Math.PI * y);
      } else if (kind === 'swirl-ring') {
        const dx = x - 0.5;
        const dy = y - 0.5;
        const r = Math.hypot(dx, dy);
        if (r > 1e-6) {
          const ring = Math.exp(-Math.pow((r - 0.25) / 0.09, 2));
          u = (-dy / r) * ring;
          v = (dx / r) * ring;
        }
      } else {
        const sigma = 0.15;
        const dx = (x - 0.5) / sigma;
        const dy = (y - 0.5) / sigma;
        const dx2 = dx * dx;
        const dy2 = dy * dy;
        const diff = dx2 - dy2;
        const w = Math.exp(-(dx2 + dy2));
        u = 1.5 * dx * (dx2 - 3 * dy2 - 2 * dy2 * diff) * w;
        v = 1.5 * dy * (dy2 - 3 * dx2 + 2 * dx2 * diff) * w;
      }
      const idx = (j * n + i) * 2;
      vectors[idx] = quantize4(u);
      vectors[idx + 1] = quantize4(v);
    }
  }

  return {
    width: n,
    height: n,
    vectors,
    strength,
    blend,
    label: kind,
  };
}

/**
 * Pure CPU reference for the smooth C^infinity velocity brush kernel in `velocity_field.wgsl`.
 */
export function evalVelocityBrushKernel(
  px: number,
  py: number,
  x0: number,
  y0: number,
  x1: number,
  y1: number,
  radius: number,
  strength: number,
  mode: VelocityBrushMode,
  bcX: BoundaryMode,
  bcY: BoundaryMode,
): [number, number] {
  const shortest = (d: number, per: boolean) => (per ? d - Math.round(d) : d);
  const segX = x1 - x0;
  const segY = y1 - y0;
  const midX = 0.5 * (x0 + x1);
  const midY = 0.5 * (y0 + y1);
  const pNearX = midX + shortest(px - midX, bcX === 'periodic');
  const pNearY = midY + shortest(py - midY, bcY === 'periodic');
  const rel0X = pNearX - x0;
  const rel0Y = pNearY - y0;
  const len2 = segX * segX + segY * segY;
  const t = len2 > 1e-10 ? Math.max(0, Math.min(1, (rel0X * segX + rel0Y * segY) / len2)) : 0;
  const isRadial = mode === 'radial-out' || mode === 'radial-in';
  const relX = isRadial ? pNearX - midX : rel0X - segX * t;
  const relY = isRadial ? pNearY - midY : rel0Y - segY * t;
  const r = Math.max(radius, 1e-4);
  const d2 = relX * relX + relY * relY;
  const invR = 1 / r;
  const w = Math.exp(-d2 * invR * invR);
  if (w <= 1e-7) return [0, 0];

  const s = strength * w;
  const dx = relX * invR;
  const dy = relY * invR;
  switch (mode) {
    case 'vortex-cw':
      return [dy * s, -dx * s];
    case 'vortex-ccw':
      return [-dy * s, dx * s];
    case 'radial-out': {
      const dx2 = dx * dx;
      const dy2 = dy * dy;
      const diff = dx2 - dy2;
      const rx = 1.5 * dx * (dx2 - 3 * dy2 - 2 * dy2 * diff);
      const ry = 1.5 * dy * (dy2 - 3 * dx2 + 2 * dx2 * diff);
      return [rx * s, ry * s];
    }
    case 'radial-in': {
      const dx2 = dx * dx;
      const dy2 = dy * dy;
      const diff = dx2 - dy2;
      const rx = 1.5 * dx * (dx2 - 3 * dy2 - 2 * dy2 * diff);
      const ry = 1.5 * dy * (dy2 - 3 * dx2 + 2 * dx2 * diff);
      return [-rx * s, -ry * s];
    }
    case 'directional': {
      const segLen = Math.sqrt(len2);
      const ux = segLen > 1e-6 ? segX / segLen : 1;
      const uy = segLen > 1e-6 ? segY / segLen : 0;
      return [ux * s, uy * s];
    }
  }
}

const BRUSH_UNIFORM_BYTES = 64;
const FIELD_UNIFORM_BYTES = 32;

/**
 * Manages GPU pipelines for Milestone 6 direct velocity-field brushes and imported 2D vector fields.
 */
export class VelocityFieldSystem {
  private readonly gpu: GpuContext;
  private readonly kernels: Record<
    'vel_brush_u' | 'vel_brush_v' | 'inject_vel_field_u' | 'inject_vel_field_v',
    ComputeKernel
  >;
  private readonly brushUniform: UniformBuffer;
  private readonly brushData = new ArrayBuffer(BRUSH_UNIFORM_BYTES);
  private readonly brushU32 = new Uint32Array(this.brushData);
  private readonly brushF32 = new Float32Array(this.brushData);

  private readonly fieldUniform: UniformBuffer;
  private readonly fieldData = new ArrayBuffer(FIELD_UNIFORM_BYTES);
  private readonly fieldU32 = new Uint32Array(this.fieldData);
  private readonly fieldF32 = new Float32Array(this.fieldData);

  private vecCap = 1024;
  private fieldVecBuf: StorageBuffer;

  private constructor(gpu: GpuContext, kernels: VelocityFieldSystem['kernels']) {
    this.gpu = gpu;
    this.kernels = kernels;
    this.brushUniform = new UniformBuffer(gpu, 'velfield:brushParams', BRUSH_UNIFORM_BYTES);
    this.fieldUniform = new UniformBuffer(gpu, 'velfield:fieldParams', FIELD_UNIFORM_BYTES);
    this.fieldVecBuf = new StorageBuffer(gpu, 'velfield:vecs', this.vecCap, 8);
  }

  static async create(gpu: GpuContext): Promise<VelocityFieldSystem> {
    const kernels = await ComputeKernel.createMany(gpu, 'velocity_field.wgsl', velocityFieldWgsl, [
      'vel_brush_u',
      'vel_brush_v',
      'inject_vel_field_u',
      'inject_vel_field_v',
    ] as const);
    return new VelocityFieldSystem(gpu, kernels);
  }

  clearBindCaches(): void {
    for (const k of Object.values(this.kernels)) {
      k.clearBindGroupCache();
    }
  }

  private ensureVecCapacity(count: number): void {
    if (count <= this.vecCap) return;
    const old = this.fieldVecBuf;
    this.vecCap = Math.max(count, this.vecCap * 2);
    this.fieldVecBuf = new StorageBuffer(this.gpu, `velfield:vecs:${this.vecCap}`, this.vecCap, 8);
    this.clearBindCaches();
    void this.gpu.device.queue.onSubmittedWorkDone().then(
      () => old.destroy(),
      () => old.destroy(),
    );
  }

  submitVelocityBrush(
    grid: MacGrid,
    bcXInt: number,
    bcYInt: number,
    params: {
      x0: number;
      y0: number;
      x1: number;
      y1: number;
      radius: number;
      strength: number;
      mode: VelocityBrushMode;
    },
  ): void {
    const n = grid.n;
    const segX = params.x1 - params.x0;
    const segY = params.y1 - params.y0;
    const segLen = Math.hypot(segX, segY);
    const dirX = segLen > 1e-6 ? segX / segLen : 1;
    const dirY = segLen > 1e-6 ? segY / segLen : 0;

    this.brushU32[0] = n;
    this.brushU32[1] = bcXInt;
    this.brushU32[2] = bcYInt;
    this.brushU32[3] = velocityBrushModeToInt(params.mode);
    this.brushF32[4] = params.x0;
    this.brushF32[5] = params.y0;
    this.brushF32[6] = params.x1;
    this.brushF32[7] = params.y1;
    this.brushF32[8] = params.radius;
    this.brushF32[9] = params.strength;
    this.brushF32[10] = dirX;
    this.brushF32[11] = dirY;
    this.brushF32[12] = 0;
    this.brushF32[13] = 0;
    this.brushF32[14] = 0;
    this.brushF32[15] = 0;
    this.brushUniform.write(new Uint8Array(this.brushData));

    const encoder = this.gpu.device.createCommandEncoder({ label: 'op:velocity-brush' });
    const pass = encoder.beginComputePass({ label: 'op:velocity-brush' });
    this.kernels.vel_brush_u.dispatch2D(
      pass,
      [this.brushUniform, grid.u.read, null, null, grid.solid],
      n + 1,
      n,
    );
    this.kernels.vel_brush_v.dispatch2D(
      pass,
      [this.brushUniform, null, grid.v.read, null, grid.solid],
      n,
      n + 1,
    );
    pass.end();
    this.gpu.device.queue.submit([encoder.finish()]);
  }

  submitInjectVelocityField(
    grid: MacGrid,
    bcXInt: number,
    bcYInt: number,
    field: VelocityFieldSpec,
    afterInjectEncode?: (encoder: GPUCommandEncoder) => void,
  ): void {
    const n = grid.n;
    const cellCount = field.width * field.height;
    this.ensureVecCapacity(cellCount);
    this.fieldVecBuf.write(new Float32Array(field.vectors));

    this.fieldU32[0] = n;
    this.fieldU32[1] = bcXInt;
    this.fieldU32[2] = bcYInt;
    this.fieldU32[3] = field.blend === 'replace' ? 1 : 0;
    this.fieldU32[4] = field.width;
    this.fieldU32[5] = field.height;
    this.fieldF32[6] = field.strength ?? 1.0;
    this.fieldF32[7] = 0;
    this.fieldUniform.write(new Uint8Array(this.fieldData));

    const encoder = this.gpu.device.createCommandEncoder({ label: 'op:apply-velocity-field' });
    const pass = encoder.beginComputePass({ label: 'op:apply-velocity-field' });
    this.kernels.inject_vel_field_u.dispatch2D(
      pass,
      [null, grid.u.read, null, this.fieldVecBuf, grid.solid, this.fieldUniform],
      n + 1,
      n,
    );
    this.kernels.inject_vel_field_v.dispatch2D(
      pass,
      [null, null, grid.v.read, this.fieldVecBuf, grid.solid, this.fieldUniform],
      n,
      n + 1,
    );
    pass.end();
    afterInjectEncode?.(encoder);
    this.gpu.device.queue.submit([encoder.finish()]);
  }

  destroy(): void {
    this.clearBindCaches();
    this.brushUniform.destroy();
    this.fieldUniform.destroy();
    this.fieldVecBuf.destroy();
  }
}
