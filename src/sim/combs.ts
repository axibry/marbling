import type { GpuContext } from '../gpu/context';
import { StorageBuffer, UniformBuffer } from '../gpu/bufferPool';
import { ComputeKernel } from '../gpu/compute';
import {
  computePhysicalCombSubsteps,
  isInfinitePeriodicLinePass,
  mixwellSupportRadius,
  type CombPass,
} from './combMath';
import type { MacGrid } from './grid';
import type { FlowMapSystem } from './flowMap';
import { boundaryModeToInt, type SimConfig } from './types';
import combsWgsl from './shaders/combs.wgsl?raw';

const COMB_PARAMS_BYTES = 32;
const CURL_PARAMS_BYTES = 32;
const STROKE_META_FLOATS = 12; // 48 bytes = 3 × vec4
const STROKE_META_BYTES = STROKE_META_FLOATS * 4;

interface PreparedGpuStroke {
  points: [number, number][];
  cumLen: number[];
  totalLen: number;
  radius: number;
  rMax: number;
  speed: number;
  infinite: boolean;
  minX: number;
  maxX: number;
  minY: number;
  maxY: number;
}

function prepareGpuStrokes(pass: CombPass, maxSegLen = Infinity): PreparedGpuStroke[] {
  const passSpeed = pass.speed ?? 1.0;
  const out: PreparedGpuStroke[] = [];
  for (const s of pass.strokes) {
    if (s.points.length < 2) continue;
    let pts: [number, number][] = s.points;
    if (Number.isFinite(maxSegLen) && maxSegLen > 0) {
      const subdivided: [number, number][] = [s.points[0]];
      for (let i = 1; i < s.points.length; i++) {
        const [x0, y0] = s.points[i - 1];
        const [x1, y1] = s.points[i];
        const segLen = Math.hypot(x1 - x0, y1 - y0);
        const pieces = Math.max(1, Math.ceil(segLen / maxSegLen));
        for (let p = 1; p <= pieces; p++) {
          const a = p / pieces;
          subdivided.push([x0 + (x1 - x0) * a, y0 + (y1 - y0) * a]);
        }
      }
      pts = subdivided;
    }

    const cumLen = [0];
    let total = 0;
    let minX = pts[0][0];
    let maxX = minX;
    let minY = pts[0][1];
    let maxY = minY;
    for (let i = 1; i < pts.length; i++) {
      const [x0, y0] = pts[i - 1];
      const [x1, y1] = pts[i];
      total += Math.hypot(x1 - x0, y1 - y0);
      cumLen.push(total);
      if (x1 < minX) minX = x1;
      if (x1 > maxX) maxX = x1;
      if (y1 < minY) minY = y1;
      if (y1 > maxY) maxY = y1;
    }
    if (total <= 1e-8) continue;
    const radius = Math.max(s.radius, 1e-4);
    out.push({
      points: pts,
      cumLen,
      totalLen: total,
      radius,
      rMax: mixwellSupportRadius(radius),
      speed: s.speed ?? passSpeed,
      infinite: Boolean(s.infinite),
      minX,
      maxX,
      minY,
      maxY,
    });
  }
  return out;
}

function samplePreparedPos(s: PreparedGpuStroke, t: number): [number, number] {
  const target = Math.max(0, Math.min(1, t)) * s.totalLen;
  let lo = 0;
  let hi = s.points.length - 2;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (target > s.cumLen[mid + 1]) lo = mid + 1;
    else hi = mid;
  }
  const segStart = s.cumLen[lo];
  const segLen = Math.max(s.cumLen[lo + 1] - segStart, 1e-12);
  const alpha = Math.max(0, Math.min(1, (target - segStart) / segLen));
  const [ax, ay] = s.points[lo];
  const [bx, by] = s.points[lo + 1];
  return [ax + (bx - ax) * alpha, ay + (by - ay) * alpha];
}

/**
 * Manages Milestone 4 GPU combing pipelines (Analytic Mixwell RDF, Hybrid RDF + Wake,
 * Physical Moving Tines) and discrete exact divergence-free 2D Curl Noise.
 */
export class CombSystem {
  private readonly gpu: GpuContext;
  private readonly kernels: Record<
    | 'apply_comb_infinite_pass'
    | 'apply_comb_mixwell_pass'
    | 'inject_comb_wake_u'
    | 'inject_comb_wake_v'
    | 'inject_comb_tines_u'
    | 'inject_comb_tines_v'
    | 'apply_curl_noise_u'
    | 'apply_curl_noise_v',
    ComputeKernel
  >;

  private readonly combUniform: UniformBuffer;
  private readonly combData = new ArrayBuffer(COMB_PARAMS_BYTES);
  private readonly combU32 = new Uint32Array(this.combData);
  private readonly combF32 = new Float32Array(this.combData);

  private readonly curlUniform: UniformBuffer;
  private readonly curlData = new ArrayBuffer(CURL_PARAMS_BYTES);
  private readonly curlU32 = new Uint32Array(this.curlData);
  private readonly curlI32 = new Int32Array(this.curlData);
  private readonly curlF32 = new Float32Array(this.curlData);

  private metaCap = 64;
  private ptsCap = 1024;
  private strokeMetaBuf: StorageBuffer;
  private strokePtsBuf: StorageBuffer;

  private constructor(gpu: GpuContext, kernels: CombSystem['kernels']) {
    this.gpu = gpu;
    this.kernels = kernels;
    this.combUniform = new UniformBuffer(gpu, 'combs:params', COMB_PARAMS_BYTES);
    this.curlUniform = new UniformBuffer(gpu, 'combs:curlParams', CURL_PARAMS_BYTES);
    this.strokeMetaBuf = new StorageBuffer(gpu, 'combs:strokeMeta', this.metaCap, STROKE_META_BYTES);
    this.strokePtsBuf = new StorageBuffer(gpu, 'combs:strokePts', this.ptsCap, 16);
  }

  static async create(gpu: GpuContext): Promise<CombSystem> {
    const kernels = await ComputeKernel.createMany(gpu, 'combs.wgsl', combsWgsl, [
      'apply_comb_infinite_pass',
      'apply_comb_mixwell_pass',
      'inject_comb_wake_u',
      'inject_comb_wake_v',
      'inject_comb_tines_u',
      'inject_comb_tines_v',
      'apply_curl_noise_u',
      'apply_curl_noise_v',
    ] as const);
    return new CombSystem(gpu, kernels);
  }

  clearBindCaches(): void {
    for (const k of Object.values(this.kernels)) {
      k.clearBindGroupCache();
    }
  }

  private deferDestroy(buf: StorageBuffer): void {
    void this.gpu.device.queue.onSubmittedWorkDone().then(
      () => buf.destroy(),
      () => buf.destroy(),
    );
  }

  private ensureStrokeCapacity(metaCount: number, ptsCount: number): void {
    let resized = false;
    if (metaCount > this.metaCap) {
      const old = this.strokeMetaBuf;
      this.metaCap = Math.max(metaCount, this.metaCap * 2);
      this.strokeMetaBuf = new StorageBuffer(this.gpu, `combs:strokeMeta:${this.metaCap}`, this.metaCap, STROKE_META_BYTES);
      this.deferDestroy(old);
      resized = true;
    }
    if (ptsCount > this.ptsCap) {
      const old = this.strokePtsBuf;
      this.ptsCap = Math.max(ptsCount, this.ptsCap * 2);
      this.strokePtsBuf = new StorageBuffer(this.gpu, `combs:strokePts:${this.ptsCap}`, this.ptsCap, 16);
      this.deferDestroy(old);
      resized = true;
    }
    if (resized) {
      this.clearBindCaches();
    }
  }

  private uploadPreparedStrokes(strokes: readonly PreparedGpuStroke[], infiniteAxis?: 'x' | 'y'): void {
    let totalPts = 0;
    for (const s of strokes) totalPts += s.points.length;
    this.ensureStrokeCapacity(Math.max(1, strokes.length), Math.max(1, totalPts));

    const metaBuf = new ArrayBuffer(strokes.length * STROKE_META_BYTES);
    const metaU32 = new Uint32Array(metaBuf);
    const metaF32 = new Float32Array(metaBuf);
    const ptsF32 = new Float32Array(Math.max(1, totalPts) * 4);

    let ptCursor = 0;
    for (let i = 0; i < strokes.length; i++) {
      const s = strokes[i];
      const base = i * STROKE_META_FLOATS;
      metaU32[base] = ptCursor;
      metaU32[base + 1] = s.points.length;
      metaU32[base + 2] = s.infinite ? 1 : 0;
      metaU32[base + 3] = 0;
      metaF32[base + 4] = s.radius;
      metaF32[base + 5] = s.rMax;
      metaF32[base + 6] = s.totalLen;
      metaF32[base + 7] = s.speed;

      if (infiniteAxis === 'x') {
        metaF32[base + 8] = s.points[0][1]; // y0 line coord
        metaF32[base + 9] = s.points[1][0] >= s.points[0][0] ? 1.0 : -1.0; // dir sign
        metaF32[base + 10] = s.minY;
        metaF32[base + 11] = s.maxY;
      } else if (infiniteAxis === 'y') {
        metaF32[base + 8] = s.points[0][0]; // x0 line coord
        metaF32[base + 9] = s.points[1][1] >= s.points[0][1] ? 1.0 : -1.0; // dir sign
        metaF32[base + 10] = s.minX;
        metaF32[base + 11] = s.maxX;
      } else {
        metaF32[base + 8] = s.minX;
        metaF32[base + 9] = s.maxX;
        metaF32[base + 10] = s.minY;
        metaF32[base + 11] = s.maxY;
      }

      for (let j = 0; j < s.points.length; j++) {
        const po = (ptCursor + j) * 4;
        ptsF32[po] = s.points[j][0];
        ptsF32[po + 1] = s.points[j][1];
        ptsF32[po + 2] = s.cumLen[j];
        ptsF32[po + 3] = 0;
      }
      ptCursor += s.points.length;
    }

    this.strokeMetaBuf.write(new Uint8Array(metaBuf));
    this.strokePtsBuf.write(ptsF32);
  }

  /**
   * Executes a zero-blur Analytic Mixwell cylindrical-tine RDF pass directly on `flowMap.dye`.
   * Automatically routes full-span periodic straight passes to the closed-form 1D Maxwell kernel
   * and general/curved/finite passes to the simultaneous multi-tine adaptive RK2 kernel.
   */
  async submitAnalyticCombPass(
    pass: CombPass,
    grid: MacGrid,
    flowMap: FlowMapSystem,
    cfg: SimConfig,
  ): Promise<void> {
    const strokes = prepareGpuStrokes(pass);
    if (strokes.length === 0) return;

    const inf = isInfinitePeriodicLinePass(pass, cfg.bcX, cfg.bcY);
    this.uploadPreparedStrokes(strokes, inf?.axis);

    const m = flowMap.inkRes;
    this.combU32[0] = m;
    this.combU32[1] = grid.n;
    this.combU32[2] = boundaryModeToInt(cfg.bcX);
    this.combU32[3] = boundaryModeToInt(cfg.bcY);
    this.combU32[4] = strokes.length;
    this.combU32[5] = inf?.axis === 'y' ? 1 : 0;
    this.combF32[6] = 0;
    this.combU32[7] = 0;

    if (inf) {
      this.combUniform.write(new Uint8Array(this.combData));
      const encoder = this.gpu.device.createCommandEncoder({ label: 'combs:analytic-infinite' });
      flowMap.bakeInkBeforeSplat(encoder);
      const cp = encoder.beginComputePass({ label: 'combs:analytic' });
      this.kernels.apply_comb_infinite_pass.dispatch2D(
        cp,
        [this.combUniform, flowMap.dye.read, flowMap.dye.write, grid.solid, this.strokeMetaBuf],
        m,
        m,
      );
      cp.end();
      flowMap.dye.swap();
      flowMap.syncDyeInitFromRead(encoder);
      flowMap.encodeRefreshInkStats(encoder, cfg);
      this.gpu.device.queue.submit([encoder.finish()]);
      return;
    }

    // Band dense high-res general Mixwell passes into 128/256-row submissions and drain periodically
    // so 1024²/2048² dispatches (including adaptive RGSS near centerlines) never trigger a GPU TDR timeout.
    const bandRows = m >= 2048 && strokes.length >= 4 ? 128 : m >= 1024 && strokes.length >= 6 ? 256 : m;
    if (bandRows >= m) {
      this.combUniform.write(new Uint8Array(this.combData));
      const encoder = this.gpu.device.createCommandEncoder({ label: 'combs:analytic-mixwell' });
      flowMap.bakeInkBeforeSplat(encoder);
      const cp = encoder.beginComputePass({ label: 'combs:analytic' });
      this.kernels.apply_comb_mixwell_pass.dispatch2D(
        cp,
        [
          this.combUniform,
          flowMap.dye.read,
          flowMap.dye.write,
          grid.solid,
          this.strokeMetaBuf,
          this.strokePtsBuf,
        ],
        m,
        m,
      );
      cp.end();
      flowMap.dye.swap();
      flowMap.syncDyeInitFromRead(encoder);
      flowMap.encodeRefreshInkStats(encoder, cfg);
      this.gpu.device.queue.submit([encoder.finish()]);
      return;
    }

    {
      const bakeEnc = this.gpu.device.createCommandEncoder({ label: 'combs:analytic-mixwell-bake' });
      flowMap.bakeInkBeforeSplat(bakeEnc);
      this.gpu.device.queue.submit([bakeEnc.finish()]);
    }
    let bandIndex = 0;
    for (let rowOffset = 0; rowOffset < m; rowOffset += bandRows) {
      const rows = Math.min(bandRows, m - rowOffset);
      this.combU32[7] = rowOffset;
      this.combUniform.write(new Uint8Array(this.combData));
      const encoder = this.gpu.device.createCommandEncoder({
        label: `combs:analytic-mixwell:band:${rowOffset}`,
      });
      const cp = encoder.beginComputePass({ label: 'combs:analytic-band' });
      this.kernels.apply_comb_mixwell_pass.dispatch2D(
        cp,
        [
          this.combUniform,
          flowMap.dye.read,
          flowMap.dye.write,
          grid.solid,
          this.strokeMetaBuf,
          this.strokePtsBuf,
        ],
        m,
        rows,
      );
      cp.end();
      this.gpu.device.queue.submit([encoder.finish()]);
      bandIndex++;
      if (bandIndex % 2 === 0 || rowOffset + rows >= m) {
        await this.gpu.device.queue.onSubmittedWorkDone();
      }
    }
    flowMap.dye.swap();
    const postEnc = this.gpu.device.createCommandEncoder({ label: 'combs:analytic-mixwell-post' });
    flowMap.syncDyeInitFromRead(postEnc);
    flowMap.encodeRefreshInkStats(postEnc, cfg);
    this.gpu.device.queue.submit([postEnc.finish()]);
  }

  /**
   * Injects localized fluid wake velocity along the strokes of a CombPass for Hybrid mode.
   * Subdivides segments > 0.45 so midpoint periodic wrapping is exact even for multi-wrap strokes.
   */
  submitHybridWakeImpulse(
    pass: CombPass,
    grid: MacGrid,
    cfg: SimConfig,
    encodeProjectAndReset: (encoder: GPUCommandEncoder) => void,
  ): void {
    const strokes = prepareGpuStrokes(pass, 0.45);
    if (strokes.length === 0 || cfg.combWakeStrength <= 0) return;

    this.uploadPreparedStrokes(strokes);

    const n = grid.n;
    this.combU32[0] = cfg.inkRes;
    this.combU32[1] = n;
    this.combU32[2] = boundaryModeToInt(cfg.bcX);
    this.combU32[3] = boundaryModeToInt(cfg.bcY);
    this.combU32[4] = strokes.length;
    this.combU32[5] = 0;
    this.combF32[6] = cfg.combWakeStrength;
    this.combU32[7] = 0;
    this.combUniform.write(new Uint8Array(this.combData));

    const encoder = this.gpu.device.createCommandEncoder({ label: 'combs:hybrid-wake' });
    const cp = encoder.beginComputePass({ label: 'combs:hybrid-wake' });
    this.kernels.inject_comb_wake_u.dispatch2D(
      cp,
      [this.combUniform, null, null, grid.solid, this.strokeMetaBuf, this.strokePtsBuf, grid.u.read],
      n + 1,
      n,
    );
    this.kernels.inject_comb_wake_v.dispatch2D(
      cp,
      [this.combUniform, null, null, grid.solid, this.strokeMetaBuf, this.strokePtsBuf, null, grid.v.read],
      n,
      n + 1,
    );
    cp.end();
    encodeProjectAndReset(encoder);
    this.gpu.device.queue.submit([encoder.finish()]);
  }

  /**
   * Executes a Physical mode comb pass by sweeping cylindrical tine capsules incrementally through
   * the fluid solver across radius-aware substeps, shedding real vortices continuously without gaps.
   */
  async runPhysicalCombPass(
    pass: CombPass,
    grid: MacGrid,
    cfg: SimConfig,
    stepFluidSubstep: (dt: number) => void,
    resetVelocityWindow: () => void,
  ): Promise<void> {
    const strokes = prepareGpuStrokes(pass);
    if (strokes.length === 0) return;

    let maxLen = 0;
    let minRadius = Infinity;
    for (const s of strokes) {
      if (s.totalLen > maxLen) maxLen = s.totalLen;
      if (s.radius < minRadius) minRadius = s.radius;
    }
    const { substeps, subDt } = computePhysicalCombSubsteps(maxLen, minRadius, grid.n, cfg.dt);
    const maxSpeed = 3.5;

    // Upload static tine metadata once (radius per stroke) and reserve 2 vec4s per tine for swept capsules
    this.ensureStrokeCapacity(strokes.length, strokes.length * 2);
    const metaBuf = new ArrayBuffer(strokes.length * STROKE_META_BYTES);
    const metaF32 = new Float32Array(metaBuf);
    for (let i = 0; i < strokes.length; i++) {
      metaF32[i * STROKE_META_FLOATS + 4] = strokes[i].radius;
    }
    this.strokeMetaBuf.write(new Uint8Array(metaBuf));

    const n = grid.n;
    this.combU32[0] = cfg.inkRes;
    this.combU32[1] = n;
    this.combU32[2] = boundaryModeToInt(cfg.bcX);
    this.combU32[3] = boundaryModeToInt(cfg.bcY);
    this.combU32[4] = strokes.length;
    this.combU32[5] = 0;
    this.combF32[6] = 0.85; // immersed-boundary coupling weight
    this.combU32[7] = 0;
    this.combUniform.write(new Uint8Array(this.combData));

    // Layout per tine k: [x0, y0, x1, y1, vx, vy, 0, 0]
    const tineData = new Float32Array(strokes.length * 8);

    for (let sIdx = 0; sIdx < substeps; sIdx++) {
      const t0 = sIdx / substeps;
      const t1 = (sIdx + 1) / substeps;

      for (let i = 0; i < strokes.length; i++) {
        const st = strokes[i];
        const [x0, y0] = samplePreparedPos(st, t0);
        const [x1, y1] = samplePreparedPos(st, t1);
        const rawVx = ((x1 - x0) / Math.max(subDt, 1e-4)) * st.speed;
        const rawVy = ((y1 - y0) / Math.max(subDt, 1e-4)) * st.speed;
        const spd = Math.hypot(rawVx, rawVy);
        const clampScale = spd > maxSpeed ? maxSpeed / spd : 1.0;
        const off = i * 8;
        tineData[off] = x0;
        tineData[off + 1] = y0;
        tineData[off + 2] = x1;
        tineData[off + 3] = y1;
        tineData[off + 4] = rawVx * clampScale;
        tineData[off + 5] = rawVy * clampScale;
        tineData[off + 6] = 0;
        tineData[off + 7] = 0;
      }
      this.strokePtsBuf.write(tineData);

      const encoder = this.gpu.device.createCommandEncoder({
        label: `combs:physical-tines:${sIdx}`,
      });
      const cp = encoder.beginComputePass({ label: 'combs:physical-tines' });
      this.kernels.inject_comb_tines_u.dispatch2D(
        cp,
        [this.combUniform, null, null, grid.solid, this.strokeMetaBuf, this.strokePtsBuf, grid.u.read],
        n + 1,
        n,
      );
      this.kernels.inject_comb_tines_v.dispatch2D(
        cp,
        [this.combUniform, null, null, grid.solid, this.strokeMetaBuf, this.strokePtsBuf, null, grid.v.read],
        n,
        n + 1,
      );
      cp.end();
      this.gpu.device.queue.submit([encoder.finish()]);

      resetVelocityWindow();
      stepFluidSubstep(subDt);
    }
  }

  /**
   * Injects discrete exact divergence-free 2D Curl Noise velocity forcing on the MAC grid.
   */
  submitCurlNoise(
    grid: MacGrid,
    cfg: SimConfig,
    strength: number,
    scale: number,
    seed: number,
    encodeProjectAndReset: (encoder: GPUCommandEncoder) => void,
  ): void {
    if (strength <= 0) return;
    const n = grid.n;
    this.curlU32[0] = n;
    this.curlU32[1] = boundaryModeToInt(cfg.bcX);
    this.curlU32[2] = boundaryModeToInt(cfg.bcY);
    this.curlI32[3] = Math.trunc(seed) | 0;
    this.curlF32[4] = Math.max(1, Math.round(scale));
    this.curlF32[5] = strength;
    this.curlU32[6] = 0;
    this.curlU32[7] = 0;
    this.curlUniform.write(new Uint8Array(this.curlData));

    const encoder = this.gpu.device.createCommandEncoder({ label: 'combs:curl-noise' });
    const cp = encoder.beginComputePass({ label: 'combs:curl-noise' });
    this.kernels.apply_curl_noise_u.dispatch2D(
      cp,
      [null, null, null, grid.solid, null, null, grid.u.read, null, this.curlUniform],
      n + 1,
      n,
    );
    this.kernels.apply_curl_noise_v.dispatch2D(
      cp,
      [null, null, null, grid.solid, null, null, null, grid.v.read, this.curlUniform],
      n,
      n + 1,
    );
    cp.end();
    encodeProjectAndReset(encoder);
    this.gpu.device.queue.submit([encoder.finish()]);
  }

  destroy(): void {
    this.combUniform.destroy();
    this.curlUniform.destroy();
    this.strokeMetaBuf.destroy();
    this.strokePtsBuf.destroy();
  }
}
