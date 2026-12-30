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
const PASS_META_U32S = 8; // 32 bytes = 2 × vec4
const PASS_META_BYTES = PASS_META_U32S * 4;
const STROKE_META_FLOATS = 12; // 48 bytes = 3 × vec4
const STROKE_META_BYTES = STROKE_META_FLOATS * 4;

/** Maximum consecutive analytic comb passes composed in continuous float32 before baking into dyeInit. */
export const MAX_COMB_CHAIN_PASSES = 12;
/** Maximum consecutive finite RK2 comb passes in one chain (bounds interactive O(k) per-stroke trace cost). */
export const MAX_FINITE_COMB_CHAIN_PASSES = 4;
/** Maximum total finite RK2 strokes accumulated across multiple passes in one chain. */
export const MAX_FINITE_COMB_CHAIN_STROKES = 32;
/** Maximum total simultaneous strokes accumulated across one deferred analytic comb chain. */
export const MAX_COMB_CHAIN_STROKES = 96;
/** Maximum total polyline vertices accumulated across one deferred analytic comb chain. */
export const MAX_COMB_CHAIN_POINTS = 1024;

/**
 * Chooses vertical row-band height for `apply_comb_chain_pass` so high-resolution (1024²/2048²)
 * dispatches (including multi-pass finite RK2 chains and infinite periodic passes) never trigger
 * a GPU TDR timeout.
 */
export function computeCombBandRows(
  inkRes: number,
  totalFiniteStrokes: number,
  totalInfStrokes: number,
  finitePassCount = totalFiniteStrokes > 0 ? 1 : 0,
): number {
  if (inkRes >= 2048) {
    return totalFiniteStrokes >= 4 || finitePassCount >= 2 || totalInfStrokes >= 16 ? 128 : 256;
  }
  if (inkRes >= 1024) {
    if (totalFiniteStrokes >= 16 || (finitePassCount >= 3 && totalFiniteStrokes >= 6)) return 128;
    if (totalFiniteStrokes >= 3 || finitePassCount >= 2 || totalInfStrokes >= 24) return 256;
    return inkRes;
  }
  if (inkRes >= 512 && (totalFiniteStrokes >= 24 || (finitePassCount >= 3 && totalFiniteStrokes >= 12))) {
    return 256;
  }
  return inkRes;
}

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

interface PendingCombPass {
  strokes: PreparedGpuStroke[];
  kind: 0 | 1; // 0 = general simultaneous Mixwell RK2, 1 = infinite periodic 1D Maxwell
  axis: 0 | 1; // for kind === 1: 0 = X-axis, 1 = Y-axis
  bcX: number;
  bcY: number;
  pointCount: number;
}

/** Opaque deep-cloned snapshot of a deferred analytic comb chain for lossless undo/rollback restoration. */
export type CombChainSnapshot = readonly PendingCombPass[];

export function cloneCombChain(chain: readonly PendingCombPass[]): PendingCombPass[] {
  return chain.map((entry) => ({
    kind: entry.kind,
    axis: entry.axis,
    bcX: entry.bcX,
    bcY: entry.bcY,
    pointCount: entry.pointCount,
    strokes: entry.strokes.map((s) => ({
      points: s.points.map(([x, y]) => [x, y] as [number, number]),
      cumLen: [...s.cumLen],
      totalLen: s.totalLen,
      radius: s.radius,
      rMax: s.rMax,
      speed: s.speed,
      infinite: s.infinite,
      minX: s.minX,
      maxX: s.maxX,
      minY: s.minY,
      maxY: s.maxY,
    })),
  }));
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
 * Manages Milestone 4 GPU combing pipelines (Deferred Analytic Mixwell RDF Chain, Hybrid RDF + Wake,
 * Physical Moving Tines) and discrete exact divergence-free 2D Curl Noise.
 */
export class CombSystem {
  private readonly gpu: GpuContext;
  private readonly kernels: Record<
    | 'apply_comb_infinite_chain_pass'
    | 'apply_comb_chain_pass'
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

  private passCap = 16;
  private metaCap = 64;
  private ptsCap = 1024;
  private passMetaBuf: StorageBuffer;
  private strokeMetaBuf: StorageBuffer;
  private strokePtsBuf: StorageBuffer;

  private pendingChain: PendingCombPass[] = [];

  private constructor(gpu: GpuContext, kernels: CombSystem['kernels']) {
    this.gpu = gpu;
    this.kernels = kernels;
    this.combUniform = new UniformBuffer(gpu, 'combs:params', COMB_PARAMS_BYTES);
    this.curlUniform = new UniformBuffer(gpu, 'combs:curlParams', CURL_PARAMS_BYTES);
    this.passMetaBuf = new StorageBuffer(gpu, 'combs:passMeta', this.passCap, PASS_META_BYTES);
    this.strokeMetaBuf = new StorageBuffer(gpu, 'combs:strokeMeta', this.metaCap, STROKE_META_BYTES);
    this.strokePtsBuf = new StorageBuffer(gpu, 'combs:strokePts', this.ptsCap, 16);
  }

  static async create(gpu: GpuContext): Promise<CombSystem> {
    const kernels = await ComputeKernel.createMany(gpu, 'combs.wgsl', combsWgsl, [
      'apply_comb_infinite_chain_pass',
      'apply_comb_chain_pass',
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

  clearChain(): void {
    this.pendingChain.length = 0;
  }

  getChainDepth(): number {
    return this.pendingChain.length;
  }

  /** Returns a deep-cloned snapshot of the active deferred comb chain, or `null` when empty. */
  snapshotChain(): CombChainSnapshot | null {
    return this.pendingChain.length > 0 ? cloneCombChain(this.pendingChain) : null;
  }

  /**
   * Restores a previously snapshotted deferred comb chain over an already-restored `flowMap.dyeInit`
   * and re-dispatches it into `flowMap.dye.read` using the chain's original boundary modes.
   */
  async restoreAndDispatchChain(
    chain: CombChainSnapshot,
    grid: MacGrid,
    flowMap: FlowMapSystem,
    cfg: SimConfig,
  ): Promise<void> {
    if (chain.length === 0) return;
    this.pendingChain = cloneCombChain(chain);
    flowMap.resumeDeferredInk(() => this.clearChain());
    await this.dispatchPendingChain(grid, flowMap, cfg, chain[0].bcX, chain[0].bcY);
  }

  private deferDestroy(buf: StorageBuffer): void {
    void this.gpu.device.queue.onSubmittedWorkDone().then(
      () => buf.destroy(),
      () => buf.destroy(),
    );
  }

  private ensurePassCapacity(passCount: number): void {
    if (passCount > this.passCap) {
      const old = this.passMetaBuf;
      this.passCap = Math.max(passCount, this.passCap * 2);
      this.passMetaBuf = new StorageBuffer(
        this.gpu,
        `combs:passMeta:${this.passCap}`,
        this.passCap,
        PASS_META_BYTES,
      );
      this.deferDestroy(old);
      this.clearBindCaches();
    }
  }

  private ensureStrokeCapacity(metaCount: number, ptsCount: number): void {
    let resized = false;
    if (metaCount > this.metaCap) {
      const old = this.strokeMetaBuf;
      this.metaCap = Math.max(metaCount, this.metaCap * 2);
      this.strokeMetaBuf = new StorageBuffer(
        this.gpu,
        `combs:strokeMeta:${this.metaCap}`,
        this.metaCap,
        STROKE_META_BYTES,
      );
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

  private uploadPreparedStrokes(strokes: readonly PreparedGpuStroke[]): void {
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
      metaF32[base + 8] = s.minX;
      metaF32[base + 9] = s.maxX;
      metaF32[base + 10] = s.minY;
      metaF32[base + 11] = s.maxY;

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

  private uploadCombChain(): void {
    let totalStrokes = 0;
    let totalPts = 0;
    for (const entry of this.pendingChain) {
      totalStrokes += entry.strokes.length;
      totalPts += entry.pointCount;
    }
    this.ensurePassCapacity(Math.max(1, this.pendingChain.length));
    this.ensureStrokeCapacity(Math.max(1, totalStrokes), Math.max(1, totalPts));

    const passBuf = new Uint32Array(this.pendingChain.length * PASS_META_U32S);
    const metaBuf = new ArrayBuffer(Math.max(1, totalStrokes) * STROKE_META_BYTES);
    const metaU32 = new Uint32Array(metaBuf);
    const metaF32 = new Float32Array(metaBuf);
    const ptsF32 = new Float32Array(Math.max(1, totalPts) * 4);

    let strokeCursor = 0;
    let ptCursor = 0;
    for (let pIdx = 0; pIdx < this.pendingChain.length; pIdx++) {
      const entry = this.pendingChain[pIdx];
      const pBase = pIdx * PASS_META_U32S;
      passBuf[pBase] = entry.kind;
      passBuf[pBase + 1] = strokeCursor;
      passBuf[pBase + 2] = entry.strokes.length;
      passBuf[pBase + 3] = entry.axis;
      passBuf[pBase + 4] = entry.bcX;
      passBuf[pBase + 5] = entry.bcY;
      passBuf[pBase + 6] = 0;
      passBuf[pBase + 7] = 0;

      for (let i = 0; i < entry.strokes.length; i++) {
        const s = entry.strokes[i];
        const base = (strokeCursor + i) * STROKE_META_FLOATS;
        metaU32[base] = ptCursor;
        metaU32[base + 1] = s.points.length;
        metaU32[base + 2] = s.infinite ? 1 : 0;
        metaU32[base + 3] = 0;
        metaF32[base + 4] = s.radius;
        metaF32[base + 5] = s.rMax;
        metaF32[base + 6] = s.totalLen;
        metaF32[base + 7] = s.speed;

        if (entry.kind === 1 && entry.axis === 0) {
          metaF32[base + 8] = s.points[0][1]; // y0 line coord
          metaF32[base + 9] = s.points[1][0] >= s.points[0][0] ? 1.0 : -1.0; // dir sign
          metaF32[base + 10] = s.minY;
          metaF32[base + 11] = s.maxY;
        } else if (entry.kind === 1 && entry.axis === 1) {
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
      strokeCursor += entry.strokes.length;
    }

    this.passMetaBuf.write(passBuf);
    this.strokeMetaBuf.write(new Uint8Array(metaBuf));
    this.strokePtsBuf.write(ptsF32);
  }

  private async dispatchPendingChain(
    grid: MacGrid,
    flowMap: FlowMapSystem,
    cfg: SimConfig,
    bcXInt: number,
    bcYInt: number,
    prepEncoder?: GPUCommandEncoder,
  ): Promise<void> {
    if (this.pendingChain.length === 0) {
      if (prepEncoder) {
        this.gpu.device.queue.submit([prepEncoder.finish()]);
      }
      return;
    }

    let finiteStrokes = 0;
    let finitePasses = 0;
    let infStrokes = 0;
    for (const e of this.pendingChain) {
      if (e.kind === 1) {
        infStrokes += e.strokes.length;
      } else {
        finiteStrokes += e.strokes.length;
        finitePasses++;
      }
    }
    // Upload chain buffers BEFORE building bindings so any capacity resize binds the newly allocated buffers.
    this.uploadCombChain();

    const allInfinite = finiteStrokes === 0;
    const kernel = allInfinite
      ? this.kernels.apply_comb_infinite_chain_pass
      : this.kernels.apply_comb_chain_pass;
    const bindings: (UniformBuffer | StorageBuffer | null)[] = allInfinite
      ? [
          this.combUniform,
          flowMap.dyeInit,
          flowMap.dye.read,
          grid.solid,
          this.strokeMetaBuf,
          null,
          null,
          null,
          null,
          this.passMetaBuf,
        ]
      : [
          this.combUniform,
          flowMap.dyeInit,
          flowMap.dye.read,
          grid.solid,
          this.strokeMetaBuf,
          this.strokePtsBuf,
          null,
          null,
          null,
          this.passMetaBuf,
        ];

    const m = flowMap.inkRes;
    const bandRows = computeCombBandRows(m, finiteStrokes, infStrokes, finitePasses);

    this.combU32[0] = m;
    this.combU32[1] = grid.n;
    this.combU32[2] = bcXInt;
    this.combU32[3] = bcYInt;
    this.combU32[4] = 0;
    this.combU32[5] = this.pendingChain.length;
    this.combF32[6] = 0;
    this.combU32[7] = 0;

    if (bandRows >= m) {
      this.combUniform.write(new Uint8Array(this.combData));
      const encoder =
        prepEncoder ?? this.gpu.device.createCommandEncoder({ label: 'combs:analytic-chain' });
      const cp = encoder.beginComputePass({ label: 'combs:analytic-chain' });
      kernel.dispatch2D(cp, bindings, m, m);
      cp.end();
      flowMap.encodeRefreshInkStats(encoder, cfg);
      this.gpu.device.queue.submit([encoder.finish()]);
      return;
    }

    if (prepEncoder) {
      this.gpu.device.queue.submit([prepEncoder.finish()]);
    }
    let bandIndex = 0;
    for (let rowOffset = 0; rowOffset < m; rowOffset += bandRows) {
      const rows = Math.min(bandRows, m - rowOffset);
      this.combU32[7] = rowOffset;
      this.combUniform.write(new Uint8Array(this.combData));
      const encoder = this.gpu.device.createCommandEncoder({
        label: `combs:analytic-chain:band:${rowOffset}`,
      });
      const cp = encoder.beginComputePass({ label: 'combs:analytic-chain-band' });
      kernel.dispatch2D(cp, bindings, m, rows);
      cp.end();
      this.gpu.device.queue.submit([encoder.finish()]);
      bandIndex++;
      if (bandIndex % 2 === 0 || rowOffset + rows >= m) {
        await this.gpu.device.queue.onSubmittedWorkDone();
      }
    }
    const postEnc = this.gpu.device.createCommandEncoder({ label: 'combs:analytic-chain-post' });
    flowMap.encodeRefreshInkStats(postEnc, cfg);
    this.gpu.device.queue.submit([postEnc.finish()]);
  }

  /**
   * Executes one or more consecutive Analytic Mixwell cylindrical-tine RDF passes by composing them
   * in continuous float32 over untouched `flowMap.dyeInit` and writing directly to `flowMap.dye.read`
   * with stretch-gated 2-tier adaptive supersampling (5-tap RGSS / 9-tap symmetric).
   * Pure infinite-line chains route to the lightweight `apply_comb_infinite_chain_pass` fast path;
   * general or mixed chains use `apply_comb_chain_pass`. Multi-pass analytic patterns evaluate once
   * per chain segment rather than re-rasterizing intermediate passes. Automatically rebases
   * `dye.read -> dyeInit` when chain cost caps or boundary modes change, and commits transparently
   * whenever any non-comb ink mutation or fluid step runs.
   */
  async submitAnalyticCombPasses(
    passes: readonly CombPass[],
    grid: MacGrid,
    flowMap: FlowMapSystem,
    cfg: SimConfig,
  ): Promise<void> {
    const bcXInt = boundaryModeToInt(cfg.bcX);
    const bcYInt = boundaryModeToInt(cfg.bcY);
    let dirty = false;
    let prepEnc: GPUCommandEncoder | undefined;

    for (const pass of passes) {
      const strokes = prepareGpuStrokes(pass);
      if (strokes.length === 0) continue;

      if (!flowMap.isDeferredInkActive) {
        this.pendingChain.length = 0;
      }

      const inf = isInfinitePeriodicLinePass(pass, cfg.bcX, cfg.bcY);
      let newPoints = 0;
      for (const s of strokes) newPoints += s.points.length;

      const entry: PendingCombPass = {
        strokes,
        kind: inf ? 1 : 0,
        axis: inf?.axis === 'y' ? 1 : 0,
        bcX: bcXInt,
        bcY: bcYInt,
        pointCount: newPoints,
      };

      let curStrokes = 0;
      let curFinitePasses = 0;
      let curFiniteStrokes = 0;
      let curPoints = 0;
      for (const e of this.pendingChain) {
        curStrokes += e.strokes.length;
        curPoints += e.pointCount;
        if (e.kind === 0) {
          curFinitePasses++;
          curFiniteStrokes += e.strokes.length;
        }
      }
      const prev = this.pendingChain.length > 0 ? this.pendingChain[this.pendingChain.length - 1] : null;
      const bcMismatch = prev !== null && (prev.bcX !== bcXInt || prev.bcY !== bcYInt);
      const finiteCapExceeded =
        entry.kind === 0 &&
        (curFinitePasses + 1 > MAX_FINITE_COMB_CHAIN_PASSES ||
          curFiniteStrokes + strokes.length > MAX_FINITE_COMB_CHAIN_STROKES);
      const capExceeded =
        this.pendingChain.length > 0 &&
        (this.pendingChain.length + 1 > MAX_COMB_CHAIN_PASSES ||
          curStrokes + strokes.length > MAX_COMB_CHAIN_STROKES ||
          curPoints + newPoints > MAX_COMB_CHAIN_POINTS ||
          finiteCapExceeded);
      const forceRebase = bcMismatch || capExceeded;

      if (forceRebase) {
        if (dirty) {
          await this.dispatchPendingChain(grid, flowMap, cfg, bcXInt, bcYInt, prepEnc);
          prepEnc = undefined;
          dirty = false;
        }
        prepEnc = this.gpu.device.createCommandEncoder({ label: 'combs:analytic-chain-rebase' });
        flowMap.beginDeferredInk(prepEnc, () => this.clearChain(), true);
      } else if (!flowMap.isDeferredInkActive) {
        prepEnc = this.gpu.device.createCommandEncoder({ label: 'combs:analytic-chain-prep' });
        flowMap.beginDeferredInk(prepEnc, () => this.clearChain(), false);
      }

      this.pendingChain.push(entry);
      dirty = true;
    }

    if (dirty) {
      await this.dispatchPendingChain(grid, flowMap, cfg, bcXInt, bcYInt, prepEnc);
    }
  }

  /** Convenience single-pass entry point for deferred Analytic Mixwell combing. */
  async submitAnalyticCombPass(
    pass: CombPass,
    grid: MacGrid,
    flowMap: FlowMapSystem,
    cfg: SimConfig,
  ): Promise<void> {
    await this.submitAnalyticCombPasses([pass], grid, flowMap, cfg);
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
    this.clearChain();
    this.combUniform.destroy();
    this.curlUniform.destroy();
    this.passMetaBuf.destroy();
    this.strokeMetaBuf.destroy();
    this.strokePtsBuf.destroy();
  }
}
