import { describe, expect, it, vi } from 'vitest';
import {
  UndoHistory,
  applyScopedUndoConfig,
  computeUndoCapacity,
  diffUndoKeptRecipeConfig,
  extractUndoConfigSnapshot,
  type UndoMetadata,
  type UndoRestoreScope,
} from '../sim/history';
import { DEFAULT_SIM_CONFIG, clonePigments } from '../sim/types';
import { parseRecipeJson } from '../sim/validation';

interface FakeBuffer {
  id: number;
  byteLength: number;
  destroyed: boolean;
  data: Uint8Array;
  copyFrom: (encoder: unknown, src: FakeBuffer) => void;
  destroy: () => void;
}

function createFakeGpuAndState(simRes: number, inkRes: number) {
  let nextId = 1;
  const createdBuffers: FakeBuffer[] = [];

  const makeBuffer = (byteLength: number): FakeBuffer => {
    const buf: FakeBuffer = {
      id: nextId++,
      byteLength,
      destroyed: false,
      data: new Uint8Array(byteLength),
      copyFrom(_enc, src) {
        if (this.destroyed || src.destroyed) {
          throw new Error('Cannot copy from/to a destroyed GPU buffer');
        }
        this.data.set(src.data);
      },
      destroy() {
        this.destroyed = true;
      },
    };
    createdBuffers.push(buf);
    return buf;
  };

  let pendingWorkResolvers: Array<() => void> = [];
  const onSubmittedWorkDone = vi.fn(
    () =>
      new Promise<void>((resolve) => {
        pendingWorkResolvers.push(resolve);
      }),
  );
  const gpu = {
    device: {
      queue: {
        onSubmittedWorkDone,
      },
    },
  };

  const flushGpuQueue = async () => {
    const resolvers = pendingWorkResolvers;
    pendingWorkResolvers = [];
    for (const r of resolvers) r();
    await Promise.resolve();
  };

  const dyeBytes = inkRes * inkRes * 8 * 4;
  const uBytes = (simRes + 1) * simRes * 4;
  const vBytes = simRes * (simRes + 1) * 4;

  const liveDye = makeBuffer(dyeBytes);
  const liveU = makeBuffer(uBytes);
  const liveV = makeBuffer(vBytes);

  return {
    gpu,
    onSubmittedWorkDone,
    createdBuffers,
    liveDye,
    liveU,
    liveV,
    flushGpuQueue,
    bufferFactory: (label: string, count: number, elementBytes: number) => {
      void label;
      return makeBuffer(count * elementBytes);
    },
  };
}

function makeMeta(
  stepCount: number,
  color0: string,
  bcX: 'periodic' | 'walled' = 'periodic',
  scope: UndoRestoreScope = 'canvas',
): UndoMetadata {
  const cfg = {
    ...DEFAULT_SIM_CONFIG,
    bcX,
    pigments: clonePigments(DEFAULT_SIM_CONFIG.pigments),
  };
  cfg.pigments[0].color = color0;
  return {
    scope,
    config: extractUndoConfigSnapshot(cfg),
    obstacles: [{ shape: 'circle', x: 0.3, y: 0.5, radius: 0.08 }],
    stepCount,
    simTime: stepCount / 60,
    recipeOps: [
      { type: 'step', count: stepCount },
      { type: 'config', patch: { buoyancy: stepCount * 0.5 } },
    ],
    autoPigmentCursor: stepCount % 5,
    paletteSeedCounter: 1,
    stoneSeedCounter: 1,
    curlNoiseSeedCounter: 0,
    uiPreviewInkVolume: 0.25,
  };
}

describe('UndoHistory GPU snapshot stack (Milestone 4)', () => {
  it('computes adaptive undo capacities in the 10–15 range for <=1024² and caps 2048² cleanly', () => {
    expect(computeUndoCapacity(64, 256)).toBe(15);
    expect(computeUndoCapacity(256, 512)).toBe(15);
    expect(computeUndoCapacity(256, 1024)).toBe(12);
    expect(computeUndoCapacity(1024, 1024)).toBe(10);
    expect(computeUndoCapacity(256, 2048)).toBe(3);
    expect(computeUndoCapacity(1024, 2048)).toBe(3);
  });

  it('extracts all non-resolution config fields and isolates cloned pigments', () => {
    const cfg = {
      ...DEFAULT_SIM_CONFIG,
      preset: 'channel-obstacle' as const,
      bcX: 'inflow' as const,
      bcY: 'walled' as const,
      buoyancy: 2.25,
      pigments: clonePigments(DEFAULT_SIM_CONFIG.pigments),
    };
    const snap = extractUndoConfigSnapshot(cfg);
    expect(snap.preset).toBe('channel-obstacle');
    expect(snap.bcX).toBe('inflow');
    expect(snap.bcY).toBe('walled');
    expect(snap.buoyancy).toBe(2.25);
    expect('simRes' in snap).toBe(false);
    expect('inkRes' in snap).toBe(false);

    cfg.pigments[0].color = '#000000';
    expect(snap.pigments![0].color).not.toBe('#000000');
  });

  it('scopes undo config restoration to canvas, palette, or preset fields and diffs kept settings accurately', () => {
    const snapBase = {
      ...DEFAULT_SIM_CONFIG,
      preset: 'stone' as const,
      bcX: 'walled' as const,
      bcY: 'walled' as const,
      combTines: 8,
      viscosity: 0,
      paperColor: '#f4efe6',
      pigments: clonePigments(DEFAULT_SIM_CONFIG.pigments),
    };
    const snap = extractUndoConfigSnapshot(snapBase);

    // 1. Canvas scope preserves post-snapshot user edits (combTines, viscosity, paperColor)
    const liveCanvas = {
      ...snapBase,
      combTines: 14,
      viscosity: 0.002,
      paperColor: '#123456',
      pigments: clonePigments(snapBase.pigments),
    };
    applyScopedUndoConfig(liveCanvas, snap, 'canvas', false);
    expect(liveCanvas.combTines).toBe(14);
    expect(liveCanvas.viscosity).toBe(0.002);
    expect(liveCanvas.paperColor).toBe('#123456');
    const keptCanvas = diffUndoKeptRecipeConfig(snap, liveCanvas);
    expect(keptCanvas).toEqual({
      combTines: 14,
      viscosity: 0.002,
      paperColor: '#123456',
    });

    // 2. Canvas scope with forceRestoreBcs=true restores bcX/bcY for obstacle safety while keeping other settings
    const liveTopology = {
      ...liveCanvas,
      bcX: 'inflow' as const,
      pigments: clonePigments(snapBase.pigments),
    };
    applyScopedUndoConfig(liveTopology, snap, 'canvas', true);
    expect(liveTopology.bcX).toBe('walled');
    expect(liveTopology.combTines).toBe(14);

    // 3. Palette scope reverts pigments/paperColor/numColors only, leaving combTines and viscosity untouched
    const livePalette = {
      ...snapBase,
      combTines: 16,
      viscosity: 0.003,
      paperColor: '#000000',
      numColors: 3,
      pigments: clonePigments(snapBase.pigments),
    };
    livePalette.pigments[0].color = '#ffffff';
    applyScopedUndoConfig(livePalette, snap, 'palette', false);
    expect(livePalette.paperColor).toBe('#f4efe6');
    expect(livePalette.numColors).toBe(snapBase.numColors);
    expect(livePalette.pigments[0].color).toBe(snapBase.pigments[0].color);
    expect(livePalette.combTines).toBe(16);
    expect(livePalette.viscosity).toBe(0.003);
    expect(diffUndoKeptRecipeConfig(snap, livePalette)).toEqual({
      combTines: 16,
      viscosity: 0.003,
    });

    // 4. Preset scope reverts preset/BCs/buoyancy/turbulence/palette while preserving unrelated combTines/viscosity
    const snapJovian = extractUndoConfigSnapshot({
      ...snapBase,
      shearJetStrength: 0.75,
      thicknessViscosity: 0.00012,
      inkDiffusion: 0.00003,
    });
    const livePreset = {
      ...snapBase,
      preset: 'vortex-pair' as const,
      bcX: 'periodic' as const,
      bcY: 'periodic' as const,
      buoyancy: 2.0,
      shearJetStrength: 0,
      thicknessViscosity: 0,
      inkDiffusion: 0,
      paperColor: '#0c1018',
      combTines: 12,
      viscosity: 0.001,
      pigments: clonePigments(snapBase.pigments),
    };
    applyScopedUndoConfig(livePreset, snapJovian, 'preset', false);
    expect(livePreset.preset).toBe('stone');
    expect(livePreset.bcX).toBe('walled');
    expect(livePreset.bcY).toBe('walled');
    expect(livePreset.buoyancy).toBe(snapBase.buoyancy);
    expect(livePreset.shearJetStrength).toBeCloseTo(0.75, 6);
    expect(livePreset.thicknessViscosity).toBeCloseTo(0.00012, 7);
    expect(livePreset.inkDiffusion).toBeCloseTo(0.00003, 7);
    expect(livePreset.paperColor).toBe('#f4efe6');
    expect(livePreset.combTines).toBe(12);
    expect(livePreset.viscosity).toBe(0.001);
    expect(diffUndoKeptRecipeConfig(snapJovian, livePreset)).toEqual({
      combTines: 12,
      viscosity: 0.001,
    });

    // 5. Unchanged config produces empty diff; editing only pigments[i].viscosity IS detected
    const unchanged = { ...snapBase, pigments: clonePigments(snapBase.pigments) };
    expect(diffUndoKeptRecipeConfig(snap, unchanged)).toEqual({});

    const viscEdited = { ...snapBase, pigments: clonePigments(snapBase.pigments) };
    viscEdited.pigments[0].viscosity = 1.75;
    const viscDiff = diffUndoKeptRecipeConfig(snap, viscEdited);
    expect(viscDiff.pigments).toBeDefined();
    expect(viscDiff.pigments![0].viscosity).toBe(1.75);

    // 6. Workflow scope reverts all workflow-owned turbulence, rheology, optical, boundary, and override params
    const liveWorkflow = {
      ...snapBase,
      preset: 'shear-jet' as const,
      bcX: 'periodic' as const,
      bcY: 'walled' as const,
      shearJetStrength: 0.85,
      shearJetBands: 3,
      thicknessViscosity: 0.002,
      inkDiffusion: 0.0002,
      opticalMode: 'turbulent' as const,
      damping: 0.01,
      viscosity: 0.00004,
      curlNoiseStrength: 0.0,
      curlNoiseScale: 9,
      dt: 0.008,
      combTines: 14, // user comb setting not overwritten by workflow undo
      pigments: clonePigments(snapBase.pigments),
    };
    applyScopedUndoConfig(liveWorkflow, snap, 'workflow', false, [
      'curlNoiseStrength',
      'curlNoiseScale',
      'dt',
    ]);
    expect(liveWorkflow.preset).toBe('stone');
    expect(liveWorkflow.bcX).toBe('walled');
    expect(liveWorkflow.shearJetStrength).toBe(0);
    expect(liveWorkflow.thicknessViscosity).toBe(0);
    expect(liveWorkflow.inkDiffusion).toBe(0);
    expect(liveWorkflow.opticalMode).toBe('marbling');
    expect(liveWorkflow.curlNoiseStrength).toBe(snapBase.curlNoiseStrength);
    expect(liveWorkflow.curlNoiseScale).toBe(snapBase.curlNoiseScale);
    expect(liveWorkflow.dt).toBe(snapBase.dt);
    expect(liveWorkflow.combTines).toBe(14);
    expect(diffUndoKeptRecipeConfig(snap, liveWorkflow)).toEqual({
      combTines: 14,
    });

    // 7. Timeline scope restores all non-resolution config fields while keeping simRes/inkRes
    const liveTimeline = {
      ...snapBase,
      simRes: 128 as const,
      inkRes: 256 as const,
      preset: 'shear-jet' as const,
      bcX: 'periodic' as const,
      bcY: 'inflow' as const,
      combTines: 20,
      viscosity: 0.004,
      velocityBrushMode: 'radial-out' as const,
      paperColor: '#111111',
      pigments: clonePigments(snapBase.pigments),
    };
    applyScopedUndoConfig(liveTimeline, snap, 'timeline', false);
    expect(liveTimeline.simRes).toBe(128);
    expect(liveTimeline.inkRes).toBe(256);
    expect(liveTimeline.preset).toBe('stone');
    expect(liveTimeline.bcX).toBe('walled');
    expect(liveTimeline.bcY).toBe('walled');
    expect(liveTimeline.combTines).toBe(snapBase.combTines);
    expect(liveTimeline.viscosity).toBe(snapBase.viscosity);
    expect(liveTimeline.velocityBrushMode).toBe(snapBase.velocityBrushMode);
    expect(liveTimeline.paperColor).toBe('#f4efe6');
  });

  it('clones timelineDisabledIndices and timelineHeadIndex metadata cleanly across push/pop', () => {
    const env = createFakeGpuAndState(8, 16);
    const history = new UndoHistory(
      env.gpu as unknown as ConstructorParameters<typeof UndoHistory>[0],
      8,
      16,
      env.bufferFactory as unknown as ConstructorParameters<typeof UndoHistory>[3],
    );
    const meta = makeMeta(3, '#336699', 'walled', 'timeline');
    meta.timelineDisabledIndices = [2, 5];
    meta.timelineHeadIndex = 6;
    history.pushSnapshot(
      {} as GPUCommandEncoder,
      env.liveDye as never,
      env.liveU as never,
      env.liveV as never,
      meta,
    );
    // Mutating caller array must not affect snapshot
    meta.timelineDisabledIndices.push(9);
    const popped = history.popAndRestore(
      {} as GPUCommandEncoder,
      env.liveDye as never,
      env.liveU as never,
      env.liveV as never,
    );
    expect(popped!.meta.scope).toBe('timeline');
    expect(popped!.meta.timelineDisabledIndices).toEqual([2, 5]);
    expect(popped!.meta.timelineHeadIndex).toBe(6);
    popped!.release(true);
  });

  it('preserves settings modified after a timeline action when postActionConfig is supplied and supports scrub top-entry helpers', async () => {
    const baseCfg = {
      ...DEFAULT_SIM_CONFIG,
      viscosity: 0,
      combTines: 8,
      buoyancy: 0.5,
      pigments: clonePigments(DEFAULT_SIM_CONFIG.pigments),
    };
    const preSnap = extractUndoConfigSnapshot(baseCfg);
    const postAction = extractUndoConfigSnapshot({
      ...baseCfg,
      buoyancy: 1.5, // changed by the timeline action itself
    });
    const liveAfterUserEdits = {
      ...baseCfg,
      buoyancy: 1.5, // still matches postAction -> revert to preSnap (0.5)
      viscosity: 0.003, // edited by user AFTER timeline action -> KEEP!
      combTines: 21, // edited by user AFTER timeline action -> KEEP!
      pigments: clonePigments(baseCfg.pigments),
    };
    applyScopedUndoConfig(liveAfterUserEdits, preSnap, 'timeline', false, undefined, postAction);
    expect(liveAfterUserEdits.buoyancy).toBe(0.5);
    expect(liveAfterUserEdits.viscosity).toBe(0.003);
    expect(liveAfterUserEdits.combTines).toBe(21);
    expect(diffUndoKeptRecipeConfig(preSnap, liveAfterUserEdits)).toEqual({
      viscosity: 0.003,
      combTines: 21,
    });

    const env = createFakeGpuAndState(8, 16);
    const history = new UndoHistory(
      env.gpu as unknown as ConstructorParameters<typeof UndoHistory>[0],
      8,
      16,
      env.bufferFactory as unknown as ConstructorParameters<typeof UndoHistory>[3],
    );
    expect(history.peekTopMeta()).toBeNull();
    expect(history.discardTop()).toBe(false);

    const meta = makeMeta(2, '#224466', 'walled', 'timeline');
    meta.isScrub = true;
    meta.scrubBatchId = 7;
    meta.postActionConfig = postAction;
    history.pushSnapshot(
      {} as GPUCommandEncoder,
      env.liveDye as never,
      env.liveU as never,
      env.liveV as never,
      meta,
    );
    expect(history.peekTopMeta()?.isScrub).toBe(true);
    expect(history.peekTopMeta()?.scrubBatchId).toBe(7);

    const updatedPost = extractUndoConfigSnapshot({ ...baseCfg, combTines: 14 });
    history.updateTopPostActionConfig(updatedPost);
    expect(history.peekTopMeta()?.postActionConfig?.combTines).toBe(14);

    expect(history.discardTop()).toBe(true);
    expect(history.depth).toBe(0);
    await env.flushGpuQueue();
    expect(env.createdBuffers.slice(3, 6).every((b) => b.destroyed)).toBe(true);
  });

  it('pushes, restores bit-identical GPU buffers & deep-cloned metadata, and never schedules GPU destroy before release()', async () => {
    const env = createFakeGpuAndState(8, 16);
    const history = new UndoHistory(
      env.gpu as unknown as ConstructorParameters<typeof UndoHistory>[0],
      8,
      16,
      env.bufferFactory as unknown as ConstructorParameters<typeof UndoHistory>[3],
    );

    expect(history.depth).toBe(0);
    expect(history.canUndo).toBe(false);

    // State A
    env.liveDye.data.fill(11);
    env.liveU.data.fill(22);
    env.liveV.data.fill(33);
    const metaA = makeMeta(1, '#112233', 'walled');
    history.pushSnapshot(
      {} as GPUCommandEncoder,
      env.liveDye as never,
      env.liveU as never,
      env.liveV as never,
      metaA,
    );
    // Mutating caller metadata after push must NOT mutate stored snapshot
    metaA.config.pigments![0].color = '#ffffff';
    metaA.obstacles[0].x = 0.99;
    (metaA.recipeOps[1] as { type: 'config'; patch: { buoyancy: number } }).patch.buoyancy = 999;

    // State B
    env.liveDye.data.fill(44);
    env.liveU.data.fill(55);
    env.liveV.data.fill(66);
    history.pushSnapshot(
      {} as GPUCommandEncoder,
      env.liveDye as never,
      env.liveU as never,
      env.liveV as never,
      makeMeta(2, '#445566', 'periodic'),
    );

    // Mutate to State C
    env.liveDye.data.fill(99);
    env.liveU.data.fill(99);
    env.liveV.data.fill(99);
    expect(history.depth).toBe(2);

    // Undo -> State B (popAndRestore MUST NOT call onSubmittedWorkDone before caller submits & calls release)
    const poppedB = history.popAndRestore(
      {} as GPUCommandEncoder,
      env.liveDye as never,
      env.liveU as never,
      env.liveV as never,
    );
    expect(poppedB).not.toBeNull();
    expect(env.onSubmittedWorkDone).not.toHaveBeenCalled();
    expect(poppedB!.meta.stepCount).toBe(2);
    expect(poppedB!.meta.config.bcX).toBe('periodic');
    expect(poppedB!.meta.config.pigments![0].color).toBe('#445566');
    expect(env.liveDye.data[0]).toBe(44);
    expect(env.liveU.data[0]).toBe(55);
    expect(env.liveV.data[0]).toBe(66);
    expect(history.depth).toBe(1);

    // Deferred release(false) waits for queue completion
    const snapBBufs = env.createdBuffers.slice(6, 9);
    expect(snapBBufs.every((b) => !b.destroyed)).toBe(true);
    poppedB!.release(false);
    expect(env.onSubmittedWorkDone).toHaveBeenCalledTimes(1);
    expect(snapBBufs.every((b) => !b.destroyed)).toBe(true);
    await env.flushGpuQueue();
    expect(snapBBufs.every((b) => b.destroyed)).toBe(true);

    // Undo -> State A
    const poppedA = history.popAndRestore(
      {} as GPUCommandEncoder,
      env.liveDye as never,
      env.liveU as never,
      env.liveV as never,
    );
    expect(poppedA).not.toBeNull();
    expect(poppedA!.meta.stepCount).toBe(1);
    expect(poppedA!.meta.config.bcX).toBe('walled');
    expect(poppedA!.meta.config.pigments![0].color).toBe('#112233');
    expect(poppedA!.meta.obstacles[0].x).toBe(0.3);
    expect(
      (poppedA!.meta.recipeOps[1] as { type: 'config'; patch: { buoyancy: number } }).patch.buoyancy,
    ).toBe(0.5);
    expect(env.liveDye.data[0]).toBe(11);
    expect(env.liveU.data[0]).toBe(22);
    expect(env.liveV.data[0]).toBe(33);
    expect(history.depth).toBe(0);

    // Synchronous release(true) after awaiting queue destroys immediately & is idempotent
    const snapABufs = env.createdBuffers.slice(3, 6);
    expect(snapABufs.every((b) => !b.destroyed)).toBe(true);
    poppedA!.release(true);
    poppedA!.release(true);
    expect(env.onSubmittedWorkDone).toHaveBeenCalledTimes(1);
    expect(snapABufs.every((b) => b.destroyed)).toBe(true);

    // Popping empty stack returns null
    expect(
      history.popAndRestore({} as GPUCommandEncoder, env.liveDye as never, env.liveU as never, env.liveV as never),
    ).toBeNull();
  });

  it('supports synchronous clear(true) and deferred clear(false)', async () => {
    const env = createFakeGpuAndState(8, 16);
    const history = new UndoHistory(
      env.gpu as unknown as ConstructorParameters<typeof UndoHistory>[0],
      8,
      16,
      env.bufferFactory as unknown as ConstructorParameters<typeof UndoHistory>[3],
    );

    history.pushSnapshot(
      {} as GPUCommandEncoder,
      env.liveDye as never,
      env.liveU as never,
      env.liveV as never,
      makeMeta(1, '#111111'),
    );
    const syncBufs = env.createdBuffers.slice(3, 6);
    history.clear(true);
    expect(history.depth).toBe(0);
    expect(env.onSubmittedWorkDone).not.toHaveBeenCalled();
    expect(syncBufs.every((b) => b.destroyed)).toBe(true);

    history.pushSnapshot(
      {} as GPUCommandEncoder,
      env.liveDye as never,
      env.liveU as never,
      env.liveV as never,
      makeMeta(2, '#222222'),
    );
    const asyncBufs = env.createdBuffers.slice(6, 9);
    history.clear(false);
    expect(history.depth).toBe(0);
    expect(env.onSubmittedWorkDone).toHaveBeenCalledTimes(1);
    expect(asyncBufs.every((b) => !b.destroyed)).toBe(true);
    await env.flushGpuQueue();
    expect(asyncBufs.every((b) => b.destroyed)).toBe(true);
  });

  it('caps depth at capacity by recycling evicted GPU buffers with zero extra allocations and clears on resize', async () => {
    const env = createFakeGpuAndState(8, 16);
    const history = new UndoHistory(
      env.gpu as unknown as ConstructorParameters<typeof UndoHistory>[0],
      8,
      16,
      env.bufferFactory as unknown as ConstructorParameters<typeof UndoHistory>[3],
    );

    const cap = history.capacity;
    expect(cap).toBe(15);

    for (let i = 0; i < cap + 5; i++) {
      env.liveDye.data.fill(i);
      history.pushSnapshot(
        {} as GPUCommandEncoder,
        env.liveDye as never,
        env.liveU as never,
        env.liveV as never,
        makeMeta(i, '#123456'),
      );
    }

    expect(history.depth).toBe(cap);
    // Only 3 live buffers + cap * 3 snapshot buffers allocated (evicted slots recycled!)
    expect(env.createdBuffers.length).toBe(3 + cap * 3);

    // Most recent snapshot is cap + 4, oldest kept is 5
    const top = history.popAndRestore(
      {} as GPUCommandEncoder,
      env.liveDye as never,
      env.liveU as never,
      env.liveV as never,
    );
    expect(top!.meta.stepCount).toBe(cap + 4);
    expect(env.liveDye.data[0]).toBe(cap + 4);
    top!.release(false);

    // Resizing clears stack and defers destroying all remaining snapshot buffers
    history.resetDimensions(16, 32);
    expect(history.depth).toBe(0);
    await env.flushGpuQueue();
    const allSnapBufs = env.createdBuffers.slice(3);
    expect(allSnapBufs.every((b) => b.destroyed)).toBe(true);
  });

  it('preserves explicit sumiNextIsClear (true and false) across pushSnapshot and popAndRestore', () => {
    const env = createFakeGpuAndState(8, 16);
    const history = new UndoHistory(
      env.gpu as unknown as ConstructorParameters<typeof UndoHistory>[0],
      8,
      16,
      env.bufferFactory as unknown as ConstructorParameters<typeof UndoHistory>[3],
    );

    history.pushSnapshot(
      {} as GPUCommandEncoder,
      env.liveDye as never,
      env.liveU as never,
      env.liveV as never,
      { ...makeMeta(1, '#111111'), sumiNextIsClear: false },
    );
    history.pushSnapshot(
      {} as GPUCommandEncoder,
      env.liveDye as never,
      env.liveU as never,
      env.liveV as never,
      { ...makeMeta(2, '#222222'), sumiNextIsClear: true },
    );

    const p2 = history.popAndRestore(
      {} as GPUCommandEncoder,
      env.liveDye as never,
      env.liveU as never,
      env.liveV as never,
    );
    expect(p2?.meta.sumiNextIsClear).toBe(true);
    p2?.release(true);

    const p1 = history.popAndRestore(
      {} as GPUCommandEncoder,
      env.liveDye as never,
      env.liveU as never,
      env.liveV as never,
    );
    expect(p1?.meta.sumiNextIsClear).toBe(false);
    p1?.release(true);
  });

  it('deep-clones deferred combChain and preserves velDecayUpperBound across pushSnapshot and popAndRestore', () => {
    const env = createFakeGpuAndState(8, 16);
    const history = new UndoHistory(
      env.gpu as unknown as ConstructorParameters<typeof UndoHistory>[0],
      8,
      16,
      env.bufferFactory as unknown as ConstructorParameters<typeof UndoHistory>[3],
    );
    const chain = [
      {
        kind: 0 as const,
        axis: 0 as const,
        bcX: 1,
        bcY: 1,
        pointCount: 2,
        strokes: [
          {
            points: [
              [0.15, 0.5] as [number, number],
              [0.85, 0.5] as [number, number],
            ],
            cumLen: [0, 0.7],
            totalLen: 0.7,
            radius: 0.014,
            rMax: 0.14,
            speed: 1.0,
            infinite: false,
            minX: 0.15,
            maxX: 0.85,
            minY: 0.5,
            maxY: 0.5,
          },
        ],
      },
    ];
    history.pushSnapshot(
      {} as GPUCommandEncoder,
      env.liveDye as never,
      env.liveU as never,
      env.liveV as never,
      {
        ...makeMeta(4, '#225588', 'walled'),
        velocityIdenticallyZero: false,
        velDecayUpperBound: 1.25,
        combChain: chain,
      },
    );
    // Mutate caller chain after push to verify snapshot isolation
    chain[0].strokes[0].points[0][0] = 0.99;

    const peeked = history.peekTopMeta();
    expect(peeked?.combChain).toHaveLength(1);
    expect(peeked?.combChain?.[0].strokes[0].points[0][0]).toBe(0.15);

    const popped = history.popAndRestore(
      {} as GPUCommandEncoder,
      env.liveDye as never,
      env.liveU as never,
      env.liveV as never,
    );
    expect(popped?.meta.velDecayUpperBound).toBe(1.25);
    expect(popped?.meta.combChain).toHaveLength(1);
    expect(popped?.meta.combChain?.[0].strokes[0].points[0][0]).toBe(0.15);
    popped?.release(true);
  });
});

describe('parseRecipeJson — JSON recipe import validation', () => {
  it('parses valid recipe JSON arrays and rejects malformed, empty, non-object, out-of-bounds, and unknown config ops', () => {
    const valid = JSON.stringify([
      { type: 'config', patch: { simRes: 64, combMode: 'analytic' } },
      { type: 'preset', name: 'stone' },
      { type: 'comb-pattern', name: 'bouquet' },
      { type: 'curl-noise', strength: 0.8, scale: 4, seed: 42 },
    ]);
    const ops = parseRecipeJson(valid);
    expect(ops).toHaveLength(4);
    expect(ops[2].type).toBe('comb-pattern');

    expect(() => parseRecipeJson('   ')).toThrow(/Invalid recipe JSON/);
    expect(() => parseRecipeJson('{not json')).toThrow(/Invalid recipe JSON/);
    expect(() => parseRecipeJson('{"type":"clear-ink"}')).toThrow(/array/);
    expect(() => parseRecipeJson('[]')).toThrow(/empty/i);
    expect(() => parseRecipeJson('[null]')).toThrow(/object/i);
    expect(() => parseRecipeJson('[{"type":"bogus"}]')).toThrow(/Unknown recipe op type/);
    expect(() => parseRecipeJson('[{"type":"drop","x":0.5,"y":0.5,"radius":-0.1}]')).toThrow();
    expect(() => parseRecipeJson('[{"type":"config","patch":{"unknownKey":123}}]')).toThrow();
  });
});
