import type { GpuContext } from '../gpu/context';
import { PingPongBuffer, StorageBuffer, UniformBuffer } from '../gpu/bufferPool';
import { ComputeKernel } from '../gpu/compute';
import type { MacGrid } from './grid';
import {
  MAX_LFM_WINDOW,
  boundaryModeToInt,
  type InkRes,
  type SimConfig,
  type SimRes,
} from './types';

import lfmVelocityWgsl from './shaders/lfm_velocity.wgsl?raw';
import inkFlowMapWgsl from './shaders/ink_flow_map.wgsl?raw';
import inkReinitWgsl from './shaders/ink_reinit.wgsl?raw';

export { MAX_LFM_WINDOW };
export const VEL_STRETCH_THRESHOLD = 3.8;

export interface InkMapStats {
  maxMapDistortion: number;
  inkReinitCount: number;
  lastReinitTiles: number;
  inkNanCount: number;
  totalInkVolume: number;
}

/**
 * Manages Milestone 2 & 3 GPU resources and compute passes:
 * - Covector / Leapfrog Flow-Map (LFM) velocity ring buffer with GPU-resident adaptive stretch reset
 *   (Nabizadeh et al. 2022; Sun et al. 2025)
 * - Decoupled high-resolution (`inkRes`) 8-channel pigment thickness buffers (`2 * M * M` vec4f)
 *   and bidirectional ink flow maps (Qu et al. 2019 BiMocq2)
 * - Per-tile local reinitialization with race-free dependency closure (Narita & Ando 2022)
 * - Per-pigment Boussinesq vertical buoyancy coupling and tray-integrated ink volume reduction
 */
export class FlowMapSystem {
  private readonly gpu: GpuContext;

  private simRes: SimRes;
  private _inkRes: InkRes;

  // Velocity ring buffers at simRes: uRing/vRing hold MAX_LFM_WINDOW + 1 slots (slot 16 = uBase/vBase)
  private uRing: StorageBuffer;
  private vRing: StorageBuffer;
  private duRing: StorageBuffer;
  private dvRing: StorageBuffer;
  private uPreDelta: StorageBuffer;
  private vPreDelta: StorageBuffer;
  private outflowSl: StorageBuffer;
  private _pOut: StorageBuffer;
  private _zeroPOut: StorageBuffer;
  private readonly ringMeta: StorageBuffer;

  // Decoupled 8-channel ink (2 * M * M vec4f) & flow-map buffers at inkRes
  private _dye: PingPongBuffer;
  private _dyeInit: StorageBuffer;
  private _dyeBase: StorageBuffer;
  private _psi: PingPongBuffer;
  private _phi: StorageBuffer;
  private _phiBase: StorageBuffer;
  private cellEpoch: PingPongBuffer;
  private tileEpoch: StorageBuffer;
  private tileDist: StorageBuffer;
  private tileReinit: StorageBuffer;
  private mapStats: StorageBuffer;

  // Ink flow-map state
  private nextEpoch = 1;
  private inkMapsIdentity = true;
  private inkMapsStale = false;
  private inkNanDirty = true;
  private deferredInkActive = false;
  private onDeferredInkClear: (() => void) | null = null;

  // Pre-allocated uniform buffers (never overwritten twice in one command encoder)
  private readonly lfmMidBuoyUniform: UniformBuffer;
  private readonly lfmFullBuoyUniform: UniformBuffer;
  private readonly lfmAdvectUniform: UniformBuffer;
  private readonly inkMapUniform: UniformBuffer;
  private readonly inkReinitUniform: UniformBuffer;
  private readonly inkReinitOddUniform: UniformBuffer;
  private readonly inkReinitVerifyUniform: UniformBuffer;
  private readonly inkReinitSlUniform: UniformBuffer;

  private readonly lfmData = new ArrayBuffer(96);
  private readonly lfmU32 = new Uint32Array(this.lfmData);
  private readonly lfmF32 = new Float32Array(this.lfmData);

  private readonly inkData = new ArrayBuffer(48);
  private readonly inkU32 = new Uint32Array(this.inkData);
  private readonly inkF32 = new Float32Array(this.inkData);

  private readonly lfmKernels: Record<
    | 'lfm_store_midpoint_u'
    | 'lfm_store_midpoint_v'
    | 'lfm_advance_slot'
    | 'lfm_advect_u'
    | 'lfm_advect_v'
    | 'lfm_compute_outflow_sl'
    | 'lfm_build_outflow_gauge'
    | 'apply_buoyancy_v'
    | 'record_delta_u'
    | 'record_delta_v'
    | 'lfm_check_vel_reset'
    | 'lfm_maybe_copy_base_u'
    | 'lfm_maybe_copy_base_v',
    ComputeKernel
  >;
  private readonly inkKernels: Record<
    'ink_advect_psi' | 'ink_advect_phi' | 'ink_reconstruct_dye' | 'ink_advect_sl' | 'ink_advect_catmull',
    ComputeKernel
  >;
  private readonly reinitKernels: Record<
    | 'measure_tile_distortion'
    | 'seed_hysteresis_tiles'
    | 'propagate_tile_reinit'
    | 'finalize_tile_reinit'
    | 'apply_tile_reinit'
    | 'sync_global_dye_base'
    | 'measure_ink_nan_sl',
    ComputeKernel
  >;

  private constructor(
    gpu: GpuContext,
    simRes: SimRes,
    inkRes: InkRes,
    lfmKernels: FlowMapSystem['lfmKernels'],
    inkKernels: FlowMapSystem['inkKernels'],
    reinitKernels: FlowMapSystem['reinitKernels'],
  ) {
    this.gpu = gpu;
    this.simRes = simRes;
    this._inkRes = inkRes;
    this.lfmKernels = lfmKernels;
    this.inkKernels = inkKernels;
    this.reinitKernels = reinitKernels;

    const simBufs = this.allocateSimBuffers(simRes);
    this.uRing = simBufs.uRing;
    this.vRing = simBufs.vRing;
    this.duRing = simBufs.duRing;
    this.dvRing = simBufs.dvRing;
    this.uPreDelta = simBufs.uPreDelta;
    this.vPreDelta = simBufs.vPreDelta;
    this.outflowSl = simBufs.outflowSl;
    this._pOut = simBufs.pOut;
    this._zeroPOut = simBufs.zeroPOut;
    this.ringMeta = new StorageBuffer(gpu, 'lfm:ringMeta', 40, 4);

    const inkBufs = this.allocateInkBuffers(inkRes);
    this._dye = inkBufs.dye;
    this._dyeInit = inkBufs.dyeInit;
    this._dyeBase = inkBufs.dyeBase;
    this._psi = inkBufs.psi;
    this._phi = inkBufs.phi;
    this._phiBase = inkBufs.phiBase;
    this.cellEpoch = inkBufs.cellEpoch;
    this.tileEpoch = inkBufs.tileEpoch;
    this.tileDist = inkBufs.tileDist;
    this.tileReinit = inkBufs.tileReinit;
    this.mapStats = new StorageBuffer(gpu, 'flowmap:mapStats', 8, 4);

    this.lfmMidBuoyUniform = new UniformBuffer(gpu, 'lfm:midBuoy', 96);
    this.lfmFullBuoyUniform = new UniformBuffer(gpu, 'lfm:fullBuoy', 96);
    this.lfmAdvectUniform = new UniformBuffer(gpu, 'lfm:advect', 96);
    this.inkMapUniform = new UniformBuffer(gpu, 'ink:mapParams', 48);
    this.inkReinitUniform = new UniformBuffer(gpu, 'ink:reinitParams', 48);
    this.inkReinitOddUniform = new UniformBuffer(gpu, 'ink:reinitOddParams', 48);
    this.inkReinitVerifyUniform = new UniformBuffer(gpu, 'ink:reinitVerifyParams', 48);
    this.inkReinitSlUniform = new UniformBuffer(gpu, 'ink:reinitSlParams', 48);
  }

  static async create(gpu: GpuContext, simRes: SimRes, inkRes: InkRes): Promise<FlowMapSystem> {
    const [lfmKernels, inkKernels, reinitKernels] = await Promise.all([
      ComputeKernel.createMany(gpu, 'lfm_velocity.wgsl', lfmVelocityWgsl, [
        'lfm_store_midpoint_u',
        'lfm_store_midpoint_v',
        'lfm_advance_slot',
        'lfm_advect_u',
        'lfm_advect_v',
        'lfm_compute_outflow_sl',
        'lfm_build_outflow_gauge',
        'apply_buoyancy_v',
        'record_delta_u',
        'record_delta_v',
        'lfm_check_vel_reset',
        'lfm_maybe_copy_base_u',
        'lfm_maybe_copy_base_v',
      ] as const),
      ComputeKernel.createMany(gpu, 'ink_flow_map.wgsl', inkFlowMapWgsl, [
        'ink_advect_psi',
        'ink_advect_phi',
        'ink_reconstruct_dye',
        'ink_advect_sl',
        'ink_advect_catmull',
      ] as const),
      ComputeKernel.createMany(gpu, 'ink_reinit.wgsl', inkReinitWgsl, [
        'measure_tile_distortion',
        'seed_hysteresis_tiles',
        'propagate_tile_reinit',
        'finalize_tile_reinit',
        'apply_tile_reinit',
        'sync_global_dye_base',
        'measure_ink_nan_sl',
      ] as const),
    ]);
    return new FlowMapSystem(gpu, simRes, inkRes, lfmKernels, inkKernels, reinitKernels);
  }

  get inkRes(): InkRes {
    return this._inkRes;
  }

  get dye(): PingPongBuffer {
    return this._dye;
  }

  get dyeInit(): StorageBuffer {
    return this._dyeInit;
  }

  get psi(): PingPongBuffer {
    return this._psi;
  }

  get phi(): StorageBuffer {
    return this._phi;
  }

  get mapStatsBuffer(): StorageBuffer {
    return this.mapStats;
  }

  get outflowPressureBuffer(): StorageBuffer {
    return this._pOut;
  }

  get zeroOutflowPressureBuffer(): StorageBuffer {
    return this._zeroPOut;
  }

  get tilesPerSide(): number {
    return Math.max(1, this._inkRes >> 4);
  }

  markInkNanDirty(): void {
    this.inkNanDirty = true;
  }

  private allocateSimBuffers(n: SimRes) {
    const uStride = (n + 1) * n;
    const vStride = n * (n + 1);
    const totalSlots = MAX_LFM_WINDOW + 1; // slots 0..15 midpoints, slot 16 = uBase/vBase
    return {
      uRing: new StorageBuffer(this.gpu, `lfm:uRing:${n}`, uStride * totalSlots, 4),
      vRing: new StorageBuffer(this.gpu, `lfm:vRing:${n}`, vStride * totalSlots, 4),
      duRing: new StorageBuffer(this.gpu, `lfm:duRing:${n}`, uStride * MAX_LFM_WINDOW, 4),
      dvRing: new StorageBuffer(this.gpu, `lfm:dvRing:${n}`, vStride * MAX_LFM_WINDOW, 4),
      uPreDelta: new StorageBuffer(this.gpu, `lfm:uPreDelta:${n}`, uStride, 4),
      vPreDelta: new StorageBuffer(this.gpu, `lfm:vPreDelta:${n}`, vStride, 4),
      outflowSl: new StorageBuffer(this.gpu, `lfm:outflowSl:${n}`, 4 * n, 4),
      pOut: new StorageBuffer(this.gpu, `lfm:pOut:${n}`, 2 * n, 4),
      zeroPOut: new StorageBuffer(this.gpu, `lfm:zeroPOut:${n}`, 2 * n, 4),
    };
  }

  private allocateInkBuffers(m: InkRes) {
    const cells = m * m;
    const tps = Math.max(1, m >> 4);
    const numTiles = tps * tps;
    return {
      // Packed 8-channel pigment thickness: 2 consecutive vec4f per cell (h0..h3, h4..h7)
      dye: new PingPongBuffer(this.gpu, `ink:thick:${m}`, cells * 2, 16),
      dyeInit: new StorageBuffer(this.gpu, `ink:init:${m}`, cells * 2, 16),
      dyeBase: new StorageBuffer(this.gpu, `ink:base:${m}`, cells * 2, 16),
      psi: new PingPongBuffer(this.gpu, `ink:psi:${m}`, cells, 8),
      phi: new StorageBuffer(this.gpu, `ink:phi:${m}`, cells, 8),
      phiBase: new StorageBuffer(this.gpu, `ink:phiBase:${m}`, cells, 8),
      cellEpoch: new PingPongBuffer(this.gpu, `ink:epoch:${m}`, cells, 4),
      tileEpoch: new StorageBuffer(this.gpu, `ink:tileEpoch:${m}`, numTiles, 4),
      // vec2<f32> per tile: .x = max distortion, .y = tile ink thickness sum
      tileDist: new StorageBuffer(this.gpu, `ink:tileDist:${m}`, numTiles, 8),
      tileReinit: new StorageBuffer(this.gpu, `ink:tileReinit:${m}`, numTiles, 4),
    };
  }

  reallocateSim(newSimRes: SimRes): void {
    const old = [
      this.uRing,
      this.vRing,
      this.duRing,
      this.dvRing,
      this.uPreDelta,
      this.vPreDelta,
      this.outflowSl,
      this._pOut,
      this._zeroPOut,
    ];
    this.simRes = newSimRes;
    const next = this.allocateSimBuffers(newSimRes);
    this.uRing = next.uRing;
    this.vRing = next.vRing;
    this.duRing = next.duRing;
    this.dvRing = next.dvRing;
    this.uPreDelta = next.uPreDelta;
    this.vPreDelta = next.vPreDelta;
    this.outflowSl = next.outflowSl;
    this._pOut = next.pOut;
    this._zeroPOut = next.zeroPOut;
    this.ringMeta.clear();
    this.clearBindCaches();
    for (const buf of old) buf.destroy();
  }

  reallocateInk(newInkRes: InkRes): void {
    const oldDye = this._dye;
    const oldInit = this._dyeInit;
    const oldBase = this._dyeBase;
    const oldPsi = this._psi;
    const oldPhi = this._phi;
    const oldPhiBase = this._phiBase;
    const oldEpoch = this.cellEpoch;
    const oldTileEpoch = this.tileEpoch;
    const oldTileDist = this.tileDist;
    const oldTileReinit = this.tileReinit;

    this._inkRes = newInkRes;
    const next = this.allocateInkBuffers(newInkRes);
    this._dye = next.dye;
    this._dyeInit = next.dyeInit;
    this._dyeBase = next.dyeBase;
    this._psi = next.psi;
    this._phi = next.phi;
    this._phiBase = next.phiBase;
    this.cellEpoch = next.cellEpoch;
    this.tileEpoch = next.tileEpoch;
    this.tileDist = next.tileDist;
    this.tileReinit = next.tileReinit;
    this.nextEpoch = 1;
    this.inkMapsIdentity = true;
    this.inkMapsStale = false;
    this.inkNanDirty = true;
    this.invalidateDeferredInk();
    this.clearBindCaches();

    oldDye.destroy();
    oldInit.destroy();
    oldBase.destroy();
    oldPsi.destroy();
    oldPhi.destroy();
    oldPhiBase.destroy();
    oldEpoch.destroy();
    oldTileEpoch.destroy();
    oldTileDist.destroy();
    oldTileReinit.destroy();
  }

  clearBindCaches(): void {
    for (const k of Object.values(this.lfmKernels)) k.clearBindGroupCache();
    for (const k of Object.values(this.inkKernels)) k.clearBindGroupCache();
    for (const k of Object.values(this.reinitKernels)) k.clearBindGroupCache();
  }

  private writeLfmUniform(
    target: UniformBuffer,
    cfg: SimConfig,
    stepDt: number,
  ): void {
    const n = this.simRes;
    this.lfmU32[0] = n;
    this.lfmU32[1] = boundaryModeToInt(cfg.bcX);
    this.lfmU32[2] = boundaryModeToInt(cfg.bcY);
    this.lfmU32[3] = cfg.wallSlip === 'no-slip' ? 1 : 0;
    this.lfmU32[4] = Math.max(1, Math.min(MAX_LFM_WINDOW, Math.round(cfg.lfmWindow)));
    this.lfmU32[5] = (n + 1) * n;
    this.lfmU32[6] = n * (n + 1);
    this.lfmU32[7] = this._inkRes;
    this.lfmF32[8] = cfg.damping;
    this.lfmF32[9] = cfg.inflowSpeed;
    this.lfmF32[10] = cfg.buoyancy;
    this.lfmF32[11] = stepDt;
    this.lfmF32[12] = VEL_STRETCH_THRESHOLD;
    this.lfmU32[13] = 0;
    this.lfmU32[14] = 0;
    this.lfmU32[15] = 0;
    for (let k = 0; k < 8; k++) {
      this.lfmF32[16 + k] = cfg.pigments[k]?.density ?? 0;
    }
    target.write(new Uint8Array(this.lfmData));
  }

  private writeInkMapUniform(cfg: SimConfig, dt: number): void {
    this.inkU32[0] = this.simRes;
    this.inkU32[1] = this._inkRes;
    this.inkU32[2] = boundaryModeToInt(cfg.bcX);
    this.inkU32[3] = boundaryModeToInt(cfg.bcY);
    this.inkU32[4] = this.tilesPerSide;
    this.inkU32[5] = cfg.localReinit ? 1 : 0;
    this.inkU32[6] = this.nextEpoch;
    this.inkU32[7] = 0;
    this.inkF32[8] = dt;
    this.inkF32[9] = cfg.inflowSpeed;
    this.inkF32[10] = cfg.reinitThreshold;
    this.inkF32[11] = 0;
    this.inkMapUniform.write(new Uint8Array(this.inkData));
  }

  private writeInkReinitUniform(target: UniformBuffer, cfg: SimConfig, flags: number): void {
    const tps = this.tilesPerSide;
    this.inkU32[0] = this.simRes;
    this.inkU32[1] = this._inkRes;
    this.inkU32[2] = boundaryModeToInt(cfg.bcX);
    this.inkU32[3] = boundaryModeToInt(cfg.bcY);
    this.inkU32[4] = tps;
    this.inkU32[5] = cfg.localReinit ? 1 : 0;
    this.inkU32[6] = this.nextEpoch;
    this.inkU32[7] = tps * tps;
    this.inkF32[8] = cfg.reinitThreshold;
    this.inkU32[9] = flags;
    this.inkU32[10] = 0;
    this.inkU32[11] = 0;
    target.write(new Uint8Array(this.inkData));
  }

  /**
   * Snapshots the current divergence-free grid velocity into slot 16 (`BASE_SLOT`) of `uRing/vRing`
   * and resets GPU-resident `ringMeta` to empty (`activeLen = 0`).
   */
  resetVelocityWindow(encoder: GPUCommandEncoder, grid: MacGrid): void {
    const n = grid.n;
    const uBytes = (n + 1) * n * 4;
    const vBytes = n * (n + 1) * 4;
    encoder.copyBufferToBuffer(grid.u.read.buffer, 0, this.uRing.buffer, MAX_LFM_WINDOW * uBytes, uBytes);
    encoder.copyBufferToBuffer(grid.v.read.buffer, 0, this.vRing.buffer, MAX_LFM_WINDOW * vBytes, vBytes);
    this.ringMeta.clear(encoder);
  }

  /**
   * Resets ink flow maps (`psi = 0, phi = 0, cellEpoch = 0, tileEpoch = 0`) and distortion stat.
   * When `copyDyeToInit` is true, copies `dye.read` into both `dyeInit` and immutable epoch-0 `dyeBase`.
   * When `clearStats` is false, zeroes `maxDistBits` while preserving cumulative `inkReinitCount`.
   */
  resetInkMaps(encoder: GPUCommandEncoder, copyDyeToInit: boolean, clearStats = true): void {
    this.invalidateDeferredInk();
    if (copyDyeToInit) {
      this._dyeInit.copyFrom(encoder, this._dye.read);
      this._dyeBase.copyFrom(encoder, this._dye.read);
    }
    this._psi.clearBoth(encoder);
    this._phi.clear(encoder);
    this._phiBase.clear(encoder);
    this.cellEpoch.clearBoth(encoder);
    this.tileEpoch.clear(encoder);
    this.tileDist.clear(encoder);
    this.tileReinit.clear(encoder);
    if (clearStats) {
      this.mapStats.clear(encoder);
    } else {
      // Maps are now identity: clear maxDistBits (word 0) and lastReinitTiles (word 2)
      // while preserving cumulative reinitCount (word 1).
      encoder.clearBuffer(this.mapStats.buffer, 0, 4);
      encoder.clearBuffer(this.mapStats.buffer, 8, 4);
    }
    this.nextEpoch = 1;
    this.inkMapsIdentity = true;
    this.inkMapsStale = false;
    this.inkNanDirty = true;
  }

  /** Copies the 32-byte `mapStats` storage buffer into `dst` (e.g. before an offline print replay). */
  copyMapStatsTo(encoder: GPUCommandEncoder, dst: StorageBuffer): void {
    dst.copyFrom(encoder, this.mapStats);
  }

  /** Restores only `mapStats[1]` (`inkReinitCount`) from `src` while leaving reset distortion fields intact. */
  restoreMapStatsReinitCount(encoder: GPUCommandEncoder, src: StorageBuffer): void {
    encoder.copyBufferToBuffer(src.buffer, 4, this.mapStats.buffer, 4, 4);
  }

  /** True when `dye.read` holds a deferred analytic comb chain evaluated over untouched `dyeInit`. */
  get isDeferredInkActive(): boolean {
    return this.deferredInkActive;
  }

  /**
   * Begins or continues a deferred analytic comb chain over untouched `dyeInit`.
   * On the first pass of a chain (`!deferredInkActive`) or when `forceRebase` is true
   * (e.g. chain cap reached or boundary mode changed), rebases `dye.read -> dyeInit/dyeBase`,
   * invokes any prior clear callback, and resets fluid flow maps to identity so `dyeInit`
   * is guaranteed to match live ink.
   */
  beginDeferredInk(encoder: GPUCommandEncoder, onClear: () => void, forceRebase = false): void {
    if (!this.deferredInkActive || forceRebase) {
      this.resetInkMaps(encoder, true, false);
      this.deferredInkActive = true;
    }
    this.onDeferredInkClear = onClear;
  }

  /** Mirrors `dyeInit -> dyeBase` after restoring a deferred comb chain's pre-chain base ink. */
  syncDyeBaseFromInit(encoder: GPUCommandEncoder): void {
    this._dyeBase.copyFrom(encoder, this._dyeInit);
  }

  /**
   * Marks deferred comb ownership active over an already-restored `dyeInit` without overwriting
   * `dyeInit` from `dye.read` (used when restoring a snapshotted comb chain on undo or rollback).
   */
  resumeDeferredInk(onClear: () => void): void {
    this.deferredInkActive = true;
    this.onDeferredInkClear = onClear;
  }

  /**
   * Commits the live deferred comb output (`dye.read`) into `dyeInit`/`dyeBase` and clears the
   * deferred comb chain before any non-comb ink write or fluid advection step runs.
   */
  commitDeferredInk(encoder: GPUCommandEncoder): void {
    if (!this.deferredInkActive) return;
    this._dyeInit.copyFrom(encoder, this._dye.read);
    this._dyeBase.copyFrom(encoder, this._dye.read);
    this.deferredInkActive = false;
    const cb = this.onDeferredInkClear;
    this.onDeferredInkClear = null;
    cb?.();
  }

  /**
   * Clears deferred comb chain ownership without copying `dye.read -> dyeInit` (used when
   * `dyeInit` is being overwritten, ink buffers are reallocated, or the system is destroyed).
   */
  invalidateDeferredInk(): void {
    if (!this.deferredInkActive && this.onDeferredInkClear === null) return;
    this.deferredInkActive = false;
    const cb = this.onDeferredInkClear;
    this.onDeferredInkClear = null;
    cb?.();
  }

  /**
   * Bakes current warped `dye.read` into `dyeInit`/`dyeBase` and resets maps to identity before
   * stamping new dye so interactive splats compose cleanly on top of advected marbling.
   */
  bakeInkBeforeSplat(encoder: GPUCommandEncoder): void {
    if (this.deferredInkActive) {
      this.commitDeferredInk(encoder);
    }
    if (!this.inkMapsIdentity) {
      this.resetInkMaps(encoder, true, false);
    }
  }

  /**
   * Mirrors `dye.read -> dyeInit` and `dyeBase` after a dye splat batch while maps are identity.
   */
  syncDyeInitFromRead(encoder: GPUCommandEncoder): void {
    this.invalidateDeferredInk();
    this._dyeInit.copyFrom(encoder, this._dye.read);
    this._dyeBase.copyFrom(encoder, this._dye.read);
    this.inkNanDirty = true;
  }

  /**
   * Writes the shared full-step `lfmAdvectUniform` once at the start of an LFM step.
   */
  prepareLfmStepUniform(cfg: SimConfig, dt: number): void {
    this.writeLfmUniform(this.lfmAdvectUniform, cfg, dt);
  }

  /**
   * Applies vertical Boussinesq buoyancy from `dye.a` to `grid.v.read`.
   * Uses `lfmMidBuoyUniform` when `isMidpoint === true` and `lfmFullBuoyUniform` otherwise.
   */
  encodeBuoyancy(
    encoder: GPUCommandEncoder,
    grid: MacGrid,
    cfg: SimConfig,
    stepDt: number,
    isMidpoint: boolean,
  ): void {
    if (Math.abs(cfg.buoyancy) <= 1e-9) return;
    const n = grid.n;
    const uniform = isMidpoint ? this.lfmMidBuoyUniform : this.lfmFullBuoyUniform;
    this.writeLfmUniform(uniform, cfg, stepDt);
    const pass = encoder.beginComputePass({ label: isMidpoint ? 'lfm:buoy-mid' : 'lfm:buoy-full' });
    this.lfmKernels.apply_buoyancy_v.dispatch2D(
      pass,
      [uniform, null, null, null, null, null, null, grid.solid, grid.v.read, this._dye.read],
      n,
      n + 1,
    );
    pass.end();
  }

  /**
   * Stores the divergence-free midpoint velocity `u^{k+1/2}, v^{k+1/2}` into `uRing/vRing[ringMeta.activeLen]`
   * and advances `ringMeta.activeLen` on the GPU.
   */
  storeMidpointVelocity(encoder: GPUCommandEncoder, grid: MacGrid): void {
    const n = grid.n;
    const uStride = (n + 1) * n;
    const vStride = n * (n + 1);
    const pass = encoder.beginComputePass({ label: 'lfm:store-mid' });
    this.lfmKernels.lfm_store_midpoint_u.dispatch1D(
      pass,
      [this.lfmAdvectUniform, null, null, this.ringMeta, grid.u.read, null, null, null, this.uRing],
      uStride,
      256,
    );
    this.lfmKernels.lfm_store_midpoint_v.dispatch1D(
      pass,
      [this.lfmAdvectUniform, null, null, this.ringMeta, grid.v.read, null, null, null, this.vRing],
      vStride,
      256,
    );
    this.lfmKernels.lfm_advance_slot.dispatch1D(
      pass,
      [this.lfmAdvectUniform, null, null, this.ringMeta],
      1,
      1,
    );
    pass.end();
  }

  /**
   * Computes 1-step midpoint-RK2 SL advected velocities along open outflow strips only (`O(N)`).
   * Must be invoked after `storeMidpointVelocity` (when `grid.u/v.write` still holds `u^k, v^k`)
   * and before `encodeLfmVelocityPullback` overwrites `grid.u/v.write`.
   */
  encodeOutflowSl(encoder: GPUCommandEncoder, grid: MacGrid): void {
    const n = grid.n;
    const pass = encoder.beginComputePass({ label: 'lfm:outflow-sl' });
    this.lfmKernels.lfm_compute_outflow_sl.dispatch1D(
      pass,
      [
        this.lfmAdvectUniform,
        this.uRing,
        this.vRing,
        this.ringMeta,
        grid.u.write,
        grid.v.write,
        null,
        grid.solid,
        this.outflowSl,
      ],
      n,
      64,
    );
    pass.end();
  }

  /**
   * Performs coupled RK4 backward flow-map + pure SL(2) Jacobian covector pullback through
   * `uRing/vRing[0..ringMeta.activeLen-1]`, writing into `grid.u.write/v.write`, swapping `grid.u/v`,
   * and reducing peak `||J||_F^2` into `ringMeta.maxFrob2Bits`.
   */
  encodeLfmVelocityPullback(encoder: GPUCommandEncoder, grid: MacGrid): void {
    const n = grid.n;
    const pass = encoder.beginComputePass({ label: 'lfm:pullback-vel' });
    this.lfmKernels.lfm_advect_u.dispatch2D(
      pass,
      [
        this.lfmAdvectUniform,
        this.uRing,
        this.vRing,
        this.ringMeta,
        null,
        this.duRing,
        this.dvRing,
        grid.solid,
        grid.u.write,
      ],
      n + 1,
      n,
    );
    this.lfmKernels.lfm_advect_v.dispatch2D(
      pass,
      [
        this.lfmAdvectUniform,
        this.uRing,
        this.vRing,
        this.ringMeta,
        null,
        this.duRing,
        this.dvRing,
        grid.solid,
        grid.v.write,
      ],
      n,
      n + 1,
    );
    pass.end();
    grid.u.swap();
    grid.v.swap();
  }

  /**
   * Integrates tangential Weber gauge differences `(m_t - v_SL)` along open outflow boundaries
   * into `outflowPressureBuffer` (`p_out = -varphi + C + p_DK`) and writes gauge-free normal velocities
   * (`u_SL`, `v_SL`) onto outflow faces so MGPCG matches physical `p_phys = 0` exactly.
   */
  encodeBuildOutflowGauge(encoder: GPUCommandEncoder, grid: MacGrid): void {
    const pass = encoder.beginComputePass({ label: 'lfm:outflow-gauge' });
    this.lfmKernels.lfm_build_outflow_gauge.dispatch1D(
      pass,
      [
        this.lfmAdvectUniform,
        null,
        null,
        null,
        this.outflowSl,
        null,
        null,
        grid.solid,
        this._pOut,
        null,
        grid.u.read,
        grid.v.read,
      ],
      1,
      1,
    );
    pass.end();
  }

  /**
   * Snapshots velocity before applying non-gradient external/viscous forces (buoyancy, viscosity)
   * so the Duhamel impulse delta `after - before` can be recorded into `duRing/dvRing[slot]`.
   */
  encodeSnapshotPreDelta(encoder: GPUCommandEncoder, grid: MacGrid): void {
    this.uPreDelta.copyFrom(encoder, grid.u.read);
    this.vPreDelta.copyFrom(encoder, grid.v.read);
  }

  /**
   * Records `duRing[slot] = grid.u.read - uPreDelta` and `dvRing[slot] = grid.v.read - vPreDelta`
   * using the GPU-resident slot index `ringMeta.activeLen - 1`.
   */
  encodeRecordDelta(encoder: GPUCommandEncoder, grid: MacGrid): void {
    const n = grid.n;
    const uStride = (n + 1) * n;
    const vStride = n * (n + 1);
    const pass = encoder.beginComputePass({ label: 'lfm:record-delta' });
    this.lfmKernels.record_delta_u.dispatch1D(
      pass,
      [
        this.lfmAdvectUniform,
        null,
        null,
        this.ringMeta,
        grid.u.read,
        this.uPreDelta,
        null,
        null,
        this.duRing,
      ],
      uStride,
      256,
    );
    this.lfmKernels.record_delta_v.dispatch1D(
      pass,
      [
        this.lfmAdvectUniform,
        null,
        null,
        this.ringMeta,
        grid.v.read,
        this.vPreDelta,
        null,
        null,
        this.dvRing,
      ],
      vStride,
      256,
    );
    pass.end();
  }

  /**
   * Adaptively resets the LFM velocity window on the GPU when `ringMeta.activeLen >= lfmWindow`
   * OR peak Jacobian stretch `||J||_F^2 > VEL_STRETCH_THRESHOLD`, copying projected velocity into `BASE_SLOT`.
   */
  maybeResetWindowAfterStep(encoder: GPUCommandEncoder, grid: MacGrid): void {
    const n = grid.n;
    const uStride = (n + 1) * n;
    const vStride = n * (n + 1);
    const pass = encoder.beginComputePass({ label: 'lfm:adaptive-vel-reset' });
    this.lfmKernels.lfm_check_vel_reset.dispatch1D(
      pass,
      [this.lfmAdvectUniform, null, null, this.ringMeta],
      1,
      1,
    );
    this.lfmKernels.lfm_maybe_copy_base_u.dispatch1D(
      pass,
      [this.lfmAdvectUniform, null, null, this.ringMeta, grid.u.read, null, null, null, this.uRing],
      uStride,
      256,
    );
    this.lfmKernels.lfm_maybe_copy_base_v.dispatch1D(
      pass,
      [this.lfmAdvectUniform, null, null, this.ringMeta, grid.v.read, null, null, null, this.vRing],
      vStride,
      256,
    );
    pass.end();
  }

  /**
   * Direct single-step 8-channel ink advection at `inkRes` (RK4 + clamped Catmull-Rom in `'lfm'`
   * mode, or RK2 bilinear in `'semi-lagrangian'` mode), used before controlled physical pigment
   * diffusion `D * laplacian(h_k)`. Marks bidirectional flow maps stale so turning diffusion back
   * to 0 resumes crisp flow maps seamlessly from the current diffused state.
   */
  encodeInkDirectAdvect(encoder: GPUCommandEncoder, grid: MacGrid, cfg: SimConfig, dt: number): void {
    this.commitDeferredInk(encoder);
    const m = this._inkRes;
    this.writeInkMapUniform(cfg, dt);
    const kernel =
      cfg.advectionMode === 'lfm' ? this.inkKernels.ink_advect_catmull : this.inkKernels.ink_advect_sl;
    const pass = encoder.beginComputePass({ label: 'ink:direct-advect' });
    kernel.dispatch2D(
      pass,
      [
        this.inkMapUniform,
        grid.u.read,
        grid.v.read,
        grid.solid,
        null,
        null,
        null,
        null,
        this._dye.read,
        this._dye.write,
      ],
      m,
      m,
    );
    pass.end();
    this._dye.swap();
    this.inkMapsIdentity = false;
    this.inkMapsStale = true;
  }

  /**
   * Updates `mapStats.inkNanCount` and `mapStats.totalVolBits` while zeroing distortion/reinit
   * fields (used after Semi-Lagrangian or diffused direct-advect steps).
   */
  encodeInkSlStats(encoder: GPUCommandEncoder, cfg: SimConfig): void {
    const m = this._inkRes;
    this.writeInkReinitUniform(this.inkReinitSlUniform, cfg, 2);
    const nanPass = encoder.beginComputePass({ label: 'ink:sl-nan' });
    this.reinitKernels.measure_ink_nan_sl.dispatch2D(
      nanPass,
      [this.inkReinitSlUniform, null, null, null, null, this.tileDist, this.tileReinit, null, this._dye.read],
      m,
      m,
      16,
      16,
    );
    this.reinitKernels.finalize_tile_reinit.dispatch1D(
      nanPass,
      [this.inkReinitSlUniform, null, null, null, null, this.tileDist, this.tileReinit, this.mapStats],
      256,
      256,
    );
    nanPass.end();
    this.inkNanDirty = false;
  }

  /**
   * Advances ink at `inkRes` using either bidirectional flow maps + clamped Catmull-Rom + adaptive
   * per-tile/global reinitialization (`advectionMode === 'lfm'`) or decoupled RK2 Semi-Lagrangian
   * (`advectionMode === 'semi-lagrangian'`).
   */
  encodeInkStep(encoder: GPUCommandEncoder, grid: MacGrid, cfg: SimConfig, dt: number): void {
    this.commitDeferredInk(encoder);
    const m = this._inkRes;

    if (cfg.advectionMode === 'semi-lagrangian') {
      this.writeInkMapUniform(cfg, dt);
      const pass = encoder.beginComputePass({ label: 'ink:sl-step' });
      this.inkKernels.ink_advect_sl.dispatch2D(
        pass,
        [
          this.inkMapUniform,
          grid.u.read,
          grid.v.read,
          grid.solid,
          null,
          null,
          null,
          null,
          this._dye.read,
          this._dye.write,
        ],
        m,
        m,
      );
      pass.end();
      this._dye.swap();
      this.inkMapsIdentity = false;
      this.inkMapsStale = true;
      this.encodeInkSlStats(encoder, cfg);
      return;
    }

    // If previous steps bypassed bidirectional flow maps (e.g. inkDiffusion > 0 or SL), rebase maps cleanly
    if (this.inkMapsStale) {
      this.resetInkMaps(encoder, true, false);
    }
    this.writeInkMapUniform(cfg, dt);

    // Bidirectional flow-map mode (LFM)
    this.writeInkReinitUniform(this.inkReinitUniform, cfg, 0);
    if (cfg.localReinit) {
      this.writeInkReinitUniform(this.inkReinitOddUniform, cfg, 1);
      this.writeInkReinitUniform(this.inkReinitVerifyUniform, cfg, 3);
    }

    const pass = encoder.beginComputePass({ label: 'ink:flowmap-step' });
    this.inkKernels.ink_advect_psi.dispatch2D(
      pass,
      [
        this.inkMapUniform,
        grid.u.read,
        grid.v.read,
        grid.solid,
        this._psi.read,
        this._psi.write,
        this.cellEpoch.read,
        this.cellEpoch.write,
      ],
      m,
      m,
    );
    this.inkKernels.ink_advect_phi.dispatch2D(
      pass,
      [
        this.inkMapUniform,
        grid.u.read,
        grid.v.read,
        grid.solid,
        null,
        this._phi,
        null,
        null,
        null,
        null,
        this.tileEpoch,
        null,
        this._phiBase,
      ],
      m,
      m,
    );
    this._psi.swap();
    this.cellEpoch.swap();

    this.inkKernels.ink_reconstruct_dye.dispatch2D(
      pass,
      [
        this.inkMapUniform,
        null,
        null,
        grid.solid,
        this._psi.read,
        null,
        this.cellEpoch.read,
        null,
        this._dyeInit,
        this._dye.read,
        this.tileEpoch,
        this._dyeBase,
      ],
      m,
      m,
    );

    // Measure Eulerian round-trip distortion ||d_psi(x) + d_phi(x + d_psi(x))|| per 16x16 tile + ink NaN count
    this.reinitKernels.measure_tile_distortion.dispatch2D(
      pass,
      [
        this.inkReinitUniform,
        this._phiBase,
        this._psi.read,
        this._phi,
        this.cellEpoch.read,
        this.tileDist,
        this.tileReinit,
        null,
        this._dye.read,
        null,
        this.tileEpoch,
      ],
      m,
      m,
      16,
      16,
    );

    if (cfg.localReinit) {
      // Check if any tile exceeded reinitThreshold; if so, promote active hysteresis tiles (> 0.5 * threshold)
      // and set mapStats.hasDirty so quiet frames early-out across all propagation dispatches.
      this.reinitKernels.seed_hysteresis_tiles.dispatch1D(
        pass,
        [this.inkReinitUniform, null, null, null, null, null, this.tileReinit, this.mapStats],
        256,
        256,
      );

      // 9 race-free alternating propagation passes (A->B, B->A, ...) + 1 verification pass (B->A)
      const propUniforms = [
        this.inkReinitUniform,
        this.inkReinitOddUniform,
        this.inkReinitUniform,
        this.inkReinitOddUniform,
        this.inkReinitUniform,
        this.inkReinitOddUniform,
        this.inkReinitUniform,
        this.inkReinitOddUniform,
        this.inkReinitUniform,
        this.inkReinitVerifyUniform,
      ];
      for (const propUniform of propUniforms) {
        this.reinitKernels.propagate_tile_reinit.dispatch2D(
          pass,
          [
            propUniform,
            null,
            this._psi.read,
            this._phi,
            this.cellEpoch.read,
            null,
            this.tileReinit,
            this.mapStats,
            null,
            null,
            this.tileEpoch,
          ],
          m,
          m,
          16,
          16,
        );
      }
    }

    this.reinitKernels.finalize_tile_reinit.dispatch1D(
      pass,
      [this.inkReinitUniform, null, null, null, null, this.tileDist, this.tileReinit, this.mapStats],
      256,
      256,
    );

    this.reinitKernels.apply_tile_reinit.dispatch2D(
      pass,
      [
        this.inkReinitUniform,
        null,
        this._psi.read,
        this._phi,
        this.cellEpoch.read,
        null,
        this.tileReinit,
        this.mapStats,
        this._dye.read,
        this._dyeInit,
        this.tileEpoch,
      ],
      m,
      m,
      16,
      16,
    );

    this.reinitKernels.sync_global_dye_base.dispatch2D(
      pass,
      [
        this.inkReinitUniform,
        this._phiBase,
        null,
        null,
        null,
        null,
        null,
        this.mapStats,
        this._dye.read,
        this._dyeBase,
      ],
      m,
      m,
      16,
      16,
    );
    pass.end();

    this.nextEpoch = this.nextEpoch >= 0x30000000 ? 1 : this.nextEpoch + 1;
    this.inkMapsIdentity = false;
    this.inkNanDirty = false;
  }

  /**
   * Encodes an in-command-encoder scan of `dye.read` updating `mapStats.inkNanCount` and
   * `mapStats.totalVolBits` (without altering distortion or reinit counters).
   * Used after drops, splats, and preset loads so downstream physics drops see live tray volume on GPU.
   */
  encodeRefreshInkStats(encoder: GPUCommandEncoder, cfg: SimConfig): void {
    const m = this._inkRes;
    this.writeInkReinitUniform(this.inkReinitVerifyUniform, cfg, 1);
    const pass = encoder.beginComputePass({ label: 'ink:stats-refresh' });
    this.reinitKernels.measure_ink_nan_sl.dispatch2D(
      pass,
      [this.inkReinitVerifyUniform, null, null, null, null, this.tileDist, this.tileReinit, null, this._dye.read],
      m,
      m,
      16,
      16,
    );
    this.reinitKernels.finalize_tile_reinit.dispatch1D(
      pass,
      [this.inkReinitVerifyUniform, null, null, null, null, this.tileDist, this.tileReinit, this.mapStats],
      256,
      256,
    );
    pass.end();
    this.inkNanDirty = false;
  }

  /**
   * Reads `mapStats` from the GPU, refreshing `inkNanCount` & `totalInkVolume` first if ink was
   * mutated out-of-step (e.g., after `splat-dye`, `drop`, or `injectNaNForTest('dye')`).
   */
  async readMapStats(cfg: SimConfig): Promise<InkMapStats> {
    if (this.inkNanDirty) {
      const encoder = this.gpu.device.createCommandEncoder({ label: 'ink:stats-refresh' });
      this.encodeRefreshInkStats(encoder, cfg);
      this.gpu.device.queue.submit([encoder.finish()]);
    }

    const raw = await this.mapStats.readUint32(0, 8);
    const distView = new Float32Array(raw.buffer, raw.byteOffset, 1);
    const volView = new Float32Array(raw.buffer, raw.byteOffset + 6 * 4, 1);
    return {
      maxMapDistortion: distView[0],
      inkReinitCount: raw[1],
      lastReinitTiles: raw[2],
      inkNanCount: raw[4],
      totalInkVolume: volView[0],
    };
  }

  destroy(): void {
    this.invalidateDeferredInk();
    this.uRing.destroy();
    this.vRing.destroy();
    this.duRing.destroy();
    this.dvRing.destroy();
    this.uPreDelta.destroy();
    this.vPreDelta.destroy();
    this.outflowSl.destroy();
    this._pOut.destroy();
    this._zeroPOut.destroy();
    this.ringMeta.destroy();

    this._dye.destroy();
    this._dyeInit.destroy();
    this._dyeBase.destroy();
    this._psi.destroy();
    this._phi.destroy();
    this._phiBase.destroy();
    this.cellEpoch.destroy();
    this.tileEpoch.destroy();
    this.tileDist.destroy();
    this.tileReinit.destroy();
    this.mapStats.destroy();

    this.lfmMidBuoyUniform.destroy();
    this.lfmFullBuoyUniform.destroy();
    this.lfmAdvectUniform.destroy();
    this.inkMapUniform.destroy();
    this.inkReinitUniform.destroy();
    this.inkReinitOddUniform.destroy();
    this.inkReinitVerifyUniform.destroy();
    this.inkReinitSlUniform.destroy();
  }
}
