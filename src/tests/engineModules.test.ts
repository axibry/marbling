import { describe, expect, it } from 'vitest';
import {
  PRESET_TO_INT,
  applyPresetConfigDefaults,
  applyPresetSwitchDefaults,
  resolveInitialConfig,
} from '../sim/presets';
import {
  NO_EXPLICIT_PALETTE,
  NO_EXPLICIT_TURBULENCE,
  RECIPE_REPLAY_STEP_CHUNK,
  RECIPE_STATE_KEYS,
  RecipeLog,
  TOOL_ONLY_CONFIG_KEYS,
  buildInitialRecipe,
  buildWorkflowInitialRecipe,
  countRecipeProgressUnits,
  describeRecipeOpProgress,
  nextExplicitBuoyancy,
  nextExplicitPalette,
  nextExplicitTurbulence,
} from '../sim/recipeLog';
import {
  DEFAULT_SIM_CONFIG,
  MAX_LFM_WINDOW,
  MAX_OBSTACLES,
  MAX_PIGMENTS,
  VALID_PRESETS,
  clonePigments,
  type RecipeOp,
} from '../sim/types';
import {
  MAX_RECIPE_STEP_COUNT,
  assertFiniteNumber,
  validateConfigPatch,
  validateObstacle,
  validatePigmentsArray,
  validateRecipeOp,
} from '../sim/validation';

describe('validation.ts — config, pigment, obstacle, and recipe op validation', () => {
  it('validates finite numbers and rejects NaN, Infinity, and non-numbers', () => {
    expect(assertFiniteNumber(0.5, 'test')).toBe(0.5);
    expect(() => assertFiniteNumber(Number.NaN, 'x')).toThrow(/Invalid x/);
    expect(() => assertFiniteNumber(Number.POSITIVE_INFINITY, 'y')).toThrow(/Invalid y/);
    expect(() => assertFiniteNumber('1', 'z')).toThrow(/Invalid z/);
  });

  it('rejects unknown config keys, undefined values, and out-of-range parameters', () => {
    expect(() => validateConfigPatch({ simRes: 128, inkRes: 512, lfmWindow: MAX_LFM_WINDOW })).not.toThrow();
    expect(() => validateConfigPatch({ obstacleShape: 'airfoil', obstacleAngle: -15 })).not.toThrow();
    expect(() => validateConfigPatch({ bogus: 1 } as unknown as Partial<typeof DEFAULT_SIM_CONFIG>)).toThrow(
      /Unknown config key/,
    );
    expect(() => validateConfigPatch({ dt: undefined })).toThrow(/Invalid dt "undefined"/);
    expect(() => validateConfigPatch({ dt: 0 })).toThrow(/Invalid dt/);
    expect(() => validateConfigPatch({ lfmWindow: MAX_LFM_WINDOW + 1 })).toThrow(/Invalid lfmWindow/);
    expect(() => validateConfigPatch({ obstacleShape: 'square' as 'circle' })).toThrow(/Invalid obstacleShape/);
    expect(() => validateConfigPatch({ obstacleAngle: Number.NaN })).toThrow(/Invalid obstacleAngle/);
    expect(() => validateConfigPatch({ dropRadius: 0.5 })).toThrow(/Invalid dropRadius/);
    expect(() => validateConfigPatch({ paperColor: 'not-hex' })).toThrow(/Invalid paperColor/);
    expect(() => validateConfigPatch({ activePigment: MAX_PIGMENTS })).toThrow(/Invalid activePigment/);
  });

  it('validates 8-element pigment arrays strictly', () => {
    const valid = clonePigments(DEFAULT_SIM_CONFIG.pigments);
    expect(() => validatePigmentsArray(valid)).not.toThrow();
    expect(() => validatePigmentsArray(valid.slice(0, 7))).toThrow(/Expected an array of 8/);

    const badOpacity = clonePigments(DEFAULT_SIM_CONFIG.pigments);
    badOpacity[2].opacity = 1.5;
    expect(() => validatePigmentsArray(badOpacity)).toThrow(/opacity/);

    const badColor = clonePigments(DEFAULT_SIM_CONFIG.pigments);
    badColor[0].color = '#zzzzzz';
    expect(() => validatePigmentsArray(badColor)).toThrow(/color/);
  });

  it('validates parametric obstacles and rejects invalid shapes/bounds', () => {
    expect(() =>
      validateObstacle({ shape: 'airfoil', x: 0.3, y: 0.5, radius: 0.1, aspect: 0.25, angle: 0.2 }, 'obs'),
    ).not.toThrow();
    expect(() => validateObstacle({ shape: 'triangle', x: 0.5, y: 0.5, radius: 0.08 }, 'obs')).toThrow(
      /obs\.shape/,
    );
    expect(() => validateObstacle({ shape: 'circle', x: 0.5, y: 0.5, radius: 0.001 }, 'obs')).toThrow(
      /obs\.radius/,
    );
    expect(() => validateObstacle({ shape: 'ellipse', x: 0.5, y: 0.5, radius: 0.1, aspect: 2.0 }, 'obs')).toThrow(
      /obs\.aspect/,
    );
  });

  it('validates recipe ops and rejects legacy splat-dye RGB arrays and excess obstacles', () => {
    expect(() =>
      validateRecipeOp({ type: 'splat-dye', x: 0.5, y: 0.5, radius: 0.05, pigment: 3, thickness: 1.0 }),
    ).not.toThrow();
    expect(() =>
      validateRecipeOp({
        type: 'splat-dye',
        x: 0.5,
        y: 0.5,
        radius: 0.05,
        color: [1, 0, 0],
      } as unknown as RecipeOp),
    ).toThrow(/8-pigment slot indices/);
    expect(() =>
      validateRecipeOp({ type: 'splat-dye', x: 0.5, y: 0.5, radius: 0.05, pigment: MAX_PIGMENTS }),
    ).toThrow(/splat-dye\.pigment/);
    expect(() =>
      validateRecipeOp({
        type: 'set-obstacles',
        obstacles: Array.from({ length: MAX_OBSTACLES + 1 }, () => ({
          shape: 'circle' as const,
          x: 0.5,
          y: 0.5,
          radius: 0.05,
        })),
      }),
    ).toThrow(/Maximum allowed is 8/);
    expect(() => validateRecipeOp({ type: 'step', count: -1 })).toThrow(/Invalid step count/);
    expect(() => validateRecipeOp({ type: 'unknown' } as unknown as RecipeOp)).toThrow(/Unknown recipe op type/);
  });

  it('validates Milestone 4 comb and curl-noise config fields and recipe ops', () => {
    expect(() =>
      validateConfigPatch({
        combMode: 'hybrid',
        combTines: 12,
        combSpacing: 0.04,
        combTineRadius: 0.015,
        combTineWidthScale: 1.5,
        combWakeStrength: 1.8,
        combPattern: 'bouquet2way',
        curlNoiseStrength: 1.2,
        curlNoiseScale: 6,
        exportDpi: 300,
      }),
    ).not.toThrow();

    expect(() => validateConfigPatch({ combMode: 'bogus' as 'analytic' })).toThrow(/Invalid combMode/);
    expect(() => validateConfigPatch({ combPattern: 'bogus' as 'bouquet' })).toThrow(/Invalid combPattern/);
    expect(() => validateConfigPatch({ combTines: 0 })).toThrow(/Invalid combTines/);
    expect(() => validateConfigPatch({ combSpacing: 0 })).toThrow(/Invalid combSpacing/);
    expect(() => validateConfigPatch({ combTineRadius: 0.5 })).toThrow(/Invalid combTineRadius/);
    expect(() => validateConfigPatch({ combTineWidthScale: 0 })).toThrow(/Invalid combTineWidthScale/);
    expect(() => validateConfigPatch({ combWakeStrength: -1 })).toThrow(/Invalid combWakeStrength/);
    expect(() => validateConfigPatch({ curlNoiseStrength: -0.5 })).toThrow(/Invalid curlNoiseStrength/);
    expect(() => validateConfigPatch({ curlNoiseScale: 0 })).toThrow(/Invalid curlNoiseScale/);
    expect(() => validateConfigPatch({ exportDpi: 10 })).toThrow(/Invalid exportDpi/);

    expect(() =>
      validateRecipeOp({
        type: 'comb-pass',
        mode: 'analytic',
        pass: {
          strokes: [{ points: [[0.1, 0.5], [0.9, 0.5]], radius: 0.012 }],
        },
      }),
    ).not.toThrow();
    expect(() =>
      validateRecipeOp({
        type: 'comb-pass',
        pass: { strokes: [] },
      }),
    ).toThrow(/strokes/);
    expect(() =>
      validateRecipeOp({
        type: 'comb-pass',
        pass: { strokes: [{ points: [[0.1, 0.5]], radius: 0.01 }] },
      }),
    ).toThrow(/points/);
    expect(() =>
      validateRecipeOp({
        type: 'comb-pass',
        pass: {
          label: 123 as unknown as string,
          strokes: [{ points: [[0.1, 0.5], [0.9, 0.5]], radius: 0.01 }],
        },
      }),
    ).toThrow(/label/);
    expect(() =>
      validateRecipeOp({
        type: 'comb-pass',
        pass: {
          strokes: [
            {
              points: Array.from({ length: 8193 }, (_, idx) => [idx / 8193, 0.5] as [number, number]),
              radius: 0.01,
            },
          ],
        },
      }),
    ).toThrow(/8192/);
    expect(() =>
      validateRecipeOp({
        type: 'comb-pattern',
        name: 'brushed',
        mode: 'hybrid',
        tineWidthScale: 1.2,
      }),
    ).not.toThrow();
    expect(() =>
      validateRecipeOp({
        type: 'comb-pattern',
        name: 'invalid' as 'bouquet',
      }),
    ).toThrow(/comb-pattern\.name/);
    expect(() =>
      validateRecipeOp({
        type: 'curl-noise',
        strength: 1.0,
        scale: 4,
        seed: 7,
        steps: 2,
      }),
    ).not.toThrow();
    expect(() =>
      validateRecipeOp({
        type: 'curl-noise',
        strength: -1,
      }),
    ).toThrow(/curl-noise\.strength/);
  });

  it('validates Milestone 5 turbulence, rheology, obstacleAspect, and workflow fields/ops', () => {
    expect(() =>
      validateConfigPatch({
        shearJetStrength: 0.85,
        shearJetBands: 3,
        thicknessViscosity: 0.002,
        inkDiffusion: 0.0005,
        obstacleAspect: 0.35,
      }),
    ).not.toThrow();

    expect(() => validateConfigPatch({ shearJetStrength: -0.1 })).toThrow(/Invalid shearJetStrength/);
    expect(() => validateConfigPatch({ shearJetStrength: 99 })).toThrow(/Invalid shearJetStrength/);
    expect(() => validateConfigPatch({ shearJetBands: 0 })).toThrow(/Invalid shearJetBands/);
    expect(() => validateConfigPatch({ shearJetBands: 9 })).toThrow(/Invalid shearJetBands/);
    expect(() => validateConfigPatch({ shearJetBands: 2.5 })).toThrow(/Invalid shearJetBands/);
    expect(() => validateConfigPatch({ thicknessViscosity: -0.001 })).toThrow(/Invalid thicknessViscosity/);
    expect(() => validateConfigPatch({ inkDiffusion: -0.0001 })).toThrow(/Invalid inkDiffusion/);
    expect(() => validateConfigPatch({ obstacleAspect: 0.05 })).toThrow(/Invalid obstacleAspect/);
    expect(() => validateConfigPatch({ obstacleAspect: 1.5 })).toThrow(/Invalid obstacleAspect/);

    expect(() => validateRecipeOp({ type: 'workflow', name: 'jovian-bands', seed: 99 })).not.toThrow();
    expect(() =>
      validateRecipeOp({
        type: 'workflow',
        name: 'traditional-marbling',
        seed: 42,
        overrides: { numDrops: 5, dropRadius: 0.04, bcX: 'periodic' },
      }),
    ).not.toThrow();
    expect(() => validateRecipeOp({ type: 'workflow', name: 'bogus' as 'jovian-bands' })).toThrow(/workflow\.name/);
    expect(() => validateRecipeOp({ type: 'workflow', name: 'jovian-bands', seed: Number.NaN })).toThrow(
      /workflow\.seed/,
    );
    expect(() =>
      validateRecipeOp({
        type: 'workflow',
        name: 'traditional-marbling',
        overrides: { simRes: 128 },
      }),
    ).toThrow(/workflow\.overrides/);
    expect(() =>
      validateRecipeOp({
        type: 'workflow',
        name: 'traditional-marbling',
        overrides: { numDrops: 0 },
      }),
    ).toThrow(/Invalid numDrops/);
    expect(() =>
      validateRecipeOp({
        type: 'preset',
        name: 'stone',
        keepTurbulence: 'yes' as unknown as boolean,
      }),
    ).toThrow(/keepTurbulence/);
  });
});

describe('recipeLog.ts — canonical history, step coalescing, and explicit flag tracking', () => {
  it('builds initial snapshots with deep-cloned pigments and coalesces matching-dt steps', () => {
    const cfg = resolveInitialConfig({ preset: 'swirl', simRes: 128, inkRes: 256 });
    const origColor0 = cfg.pigments[0].color;
    const initial = buildInitialRecipe(cfg, 'swirl');
    expect(initial).toHaveLength(2);
    expect(initial[0].type).toBe('config');
    expect(initial[1]).toEqual({
      type: 'preset',
      name: 'swirl',
      keepBoundaries: true,
      keepBuoyancy: true,
      keepPalette: true,
      keepTurbulence: true,
    });
    // Mutating source config pigments does not mutate the initial snapshot
    cfg.pigments[0].color = '#000000';
    const initialPigments = (initial[0] as Extract<RecipeOp, { type: 'config' }>).patch.pigments!;
    expect(initialPigments[0].color).toBe(origColor0);
    cfg.pigments[0].color = origColor0;

    const log = new RecipeLog();
    log.resetFromPreset(cfg, 'swirl');
    log.recordStep(0, 1 / 60, 1 / 60);
    log.recordStep(-2, 1 / 60, 1 / 60);
    log.recordStep(3, 1 / 60, 1 / 60);
    log.recordStep(4, 1 / 60, 1 / 60);
    log.recordStep(2, 1 / 120, 1 / 60);
    log.recordAppliedOp(
      { type: 'stir', x0: 0.1, y0: 0.1, x1: 0.2, y1: 0.2, radius: 0.05, strength: 1, project: true },
      null,
      1 / 60,
    );
    log.recordAppliedOp(
      { type: 'stir', x0: 0.2, y0: 0.2, x1: 0.3, y1: 0.3, radius: 0.05, strength: 1, project: false },
      null,
      1 / 60,
    );

    // Caller mutation after push() does not affect stored history
    const callerStep: Extract<RecipeOp, { type: 'step' }> = { type: 'step', count: 5 };
    log.push(callerStep);
    callerStep.count = 999;
    // recordAppliedOp coalesces a default-dt step into a pushed step whose dt was undefined
    log.recordAppliedOp({ type: 'step', count: 2.9 }, null, 1 / 60);
    // recordAppliedOp records loggedOverride (deep-cloned) when supplied
    const overrideOp: Extract<RecipeOp, { type: 'splat-dye' }> = {
      type: 'splat-dye',
      x: 0.5,
      y: 0.5,
      radius: 0.05,
      pigment: 2,
      thickness: 1,
    };
    log.recordAppliedOp({ type: 'splat-dye', x: 0.5, y: 0.5, radius: 0.05 }, overrideOp, 1 / 60);
    overrideOp.pigment = 7;

    const exported = log.export();
    expect(exported[2]).toEqual({ type: 'step', count: 7, dt: 1 / 60 });
    expect(exported[3]).toEqual({ type: 'step', count: 2, dt: 1 / 120 });
    // Default project: true is stripped while explicit project: false is preserved
    expect(exported[4]).toEqual({ type: 'stir', x0: 0.1, y0: 0.1, x1: 0.2, y1: 0.2, radius: 0.05, strength: 1 });
    expect(exported[5]).toEqual({
      type: 'stir',
      x0: 0.2,
      y0: 0.2,
      x1: 0.3,
      y1: 0.3,
      radius: 0.05,
      strength: 1,
      project: false,
    });
    expect(exported[6]).toEqual({ type: 'step', count: 7 });
    expect(exported[7]).toEqual({
      type: 'splat-dye',
      x: 0.5,
      y: 0.5,
      radius: 0.05,
      pigment: 2,
      thickness: 1,
    });

    // Mutating exported ops never mutates internal history
    (exported[2] as Extract<RecipeOp, { type: 'step' }>).count = 999;
    expect((log.export()[2] as Extract<RecipeOp, { type: 'step' }>).count).toBe(7);
  });

  it('tracks explicit buoyancy, palette, and turbulence flags across multi-phase recipe ops without leaking', () => {
    let buoy = false;
    let pal = { ...NO_EXPLICIT_PALETTE };
    let turb = { ...NO_EXPLICIT_TURBULENCE };

    buoy = nextExplicitBuoyancy(buoy, { type: 'config', patch: { buoyancy: 2.5 } });
    pal = nextExplicitPalette(pal, { type: 'config', patch: { paperColor: '#112233' } });
    turb = nextExplicitTurbulence(turb, { type: 'config', patch: { shearJetStrength: 0.75 } });
    expect(buoy).toBe(true);
    expect(pal).toEqual({ pigments: false, paperColor: true, numColors: false });
    expect(turb).toEqual({ shearJetStrength: true, thicknessViscosity: false, inkDiffusion: false });

    // Non-preset config preserves flags
    buoy = nextExplicitBuoyancy(buoy, { type: 'config', patch: { dt: 1 / 120 } });
    pal = nextExplicitPalette(pal, { type: 'config', patch: { numColors: 4 } });
    turb = nextExplicitTurbulence(turb, { type: 'config', patch: { inkDiffusion: 0.0001 } });
    expect(buoy).toBe(true);
    expect(pal).toEqual({ pigments: false, paperColor: true, numColors: true });
    expect(turb).toEqual({ shearJetStrength: true, thicknessViscosity: false, inkDiffusion: true });

    // A config op switching preset without buoyancy/palette/turbulence clears previous explicit flags
    buoy = nextExplicitBuoyancy(buoy, { type: 'config', patch: { preset: 'swirl' } });
    pal = nextExplicitPalette(pal, { type: 'config', patch: { preset: 'swirl' } });
    turb = nextExplicitTurbulence(turb, { type: 'config', patch: { preset: 'swirl' } });
    expect(buoy).toBe(false);
    expect(pal).toEqual(NO_EXPLICIT_PALETTE);
    expect(turb).toEqual(NO_EXPLICIT_TURBULENCE);

    // set-palette marks pigments explicit, and any non-config/non-palette op resets all three
    pal = nextExplicitPalette(pal, {
      type: 'set-palette',
      pigments: clonePigments(DEFAULT_SIM_CONFIG.pigments),
    });
    expect(pal.pigments).toBe(true);
    expect(nextExplicitPalette(pal, { type: 'step', count: 1 })).toEqual(NO_EXPLICIT_PALETTE);
    expect(nextExplicitBuoyancy(true, { type: 'step', count: 1 })).toBe(false);
    expect(
      nextExplicitTurbulence(
        { shearJetStrength: true, thicknessViscosity: true, inkDiffusion: true },
        { type: 'step', count: 1 },
      ),
    ).toEqual(NO_EXPLICIT_TURBULENCE);
  });

  it('captures all RECIPE_STATE_KEYS in buildWorkflowInitialRecipe and excludes UI-only obstacleAspect', () => {
    expect((RECIPE_STATE_KEYS as readonly string[]).includes('obstacleAspect')).toBe(false);
    const cfg = resolveInitialConfig({ preset: 'stone', simRes: 128, inkRes: 512 });
    cfg.surfacePressure = 0.35;
    cfg.combWakeStrength = 2.4;
    const wf = buildWorkflowInitialRecipe(cfg, 'jovian-bands', 77);
    expect(wf).toHaveLength(2);
    expect(wf[0].type).toBe('config');
    expect(wf[1]).toEqual({ type: 'workflow', name: 'jovian-bands', seed: 77 });
    const patch = (wf[0] as Extract<RecipeOp, { type: 'config' }>).patch;
    for (const key of RECIPE_STATE_KEYS) {
      expect(key in patch, `missing key ${key}`).toBe(true);
    }
    expect(patch.surfacePressure).toBe(0.35);
    expect(patch.combWakeStrength).toBe(2.4);
    expect(patch.seed).toBe(77);

    const wfWithOv = buildWorkflowInitialRecipe(cfg, 'traditional-marbling', 42, {
      numDrops: 5,
      dropRadius: 0.04,
      simRes: 512,
    });
    expect(wfWithOv[1]).toEqual({
      type: 'workflow',
      name: 'traditional-marbling',
      seed: 42,
      overrides: { numDrops: 5, dropRadius: 0.04 },
    });
  });
});

describe('presets.ts — initial config and preset default resolution', () => {
  it('assigns unique shader IDs to every preset in VALID_PRESETS', () => {
    const ids = VALID_PRESETS.map((p) => PRESET_TO_INT[p]);
    expect(ids).toEqual([0, 1, 2, 3, 4, 5]);
  });

  it('layers preset defaults under explicit user overrides in resolveInitialConfig', () => {
    const rt = resolveInitialConfig({ preset: 'rayleigh-taylor' });
    expect(rt.bcX).toBe('periodic');
    expect(rt.bcY).toBe('walled');
    expect(rt.buoyancy).toBeGreaterThan(0);

    const rtCustom = resolveInitialConfig({ preset: 'rayleigh-taylor', bcY: 'periodic', buoyancy: 0 });
    expect(rtCustom.bcY).toBe('periodic');
    expect(rtCustom.buoyancy).toBe(0);
  });

  it('respects partial palette/turbulence preservation and resets workflow turbulence on preset switches', () => {
    const cfg = resolveInitialConfig({ preset: 'swirl' });
    const swirlColor0 = cfg.pigments[0].color;
    cfg.paperColor = '#123456';
    cfg.numColors = 3;
    cfg.shearJetStrength = 0.75;
    cfg.thicknessViscosity = 0.00012;
    cfg.inkDiffusion = 0.00003;

    // Same-preset patch is a strict no-op (never clobbers custom fields)
    applyPresetSwitchDefaults(cfg, { preset: 'swirl' });
    expect(cfg.paperColor).toBe('#123456');
    expect(cfg.numColors).toBe(3);
    expect(cfg.shearJetStrength).toBe(0.75);

    applyPresetConfigDefaults(
      cfg,
      'rayleigh-taylor',
      true,
      true,
      {
        pigments: true,
        paperColor: false,
        numColors: false,
      },
      {
        shearJetStrength: true,
        thicknessViscosity: false,
        inkDiffusion: true,
      },
    );
    expect(cfg.bcY).toBe('walled');
    expect(cfg.buoyancy).toBe(1.8);
    expect(cfg.pigments[0].color).not.toBe(swirlColor0);
    expect(cfg.paperColor).toBe('#123456');
    expect(cfg.numColors).toBe(3);
    expect(cfg.shearJetStrength).toBe(0);
    expect(cfg.thicknessViscosity).toBeCloseTo(0.00012, 7);
    expect(cfg.inkDiffusion).toBe(0);

    // Reset bcY to periodic and restore turbulence before switching to channel-obstacle
    const rtColor0 = cfg.pigments[0].color;
    cfg.preset = 'rayleigh-taylor';
    cfg.bcY = 'periodic';
    cfg.shearJetStrength = 0.8;
    cfg.thicknessViscosity = 0.0005;
    cfg.inkDiffusion = 0.0001;
    applyPresetSwitchDefaults(cfg, {
      preset: 'channel-obstacle',
      bcX: 'periodic',
      paperColor: '#abcdef',
      inkDiffusion: 0.0002,
    });
    expect(cfg.bcX).toBe('periodic'); // untouched because patch supplied bcX
    expect(cfg.bcY).toBe('walled'); // updated from periodic -> channel-obstacle default
    expect(cfg.buoyancy).toBe(0); // updated from 1.8 -> channel-obstacle default
    expect(cfg.numColors).toBe(2); // updated from 3 -> channel-obstacle default
    expect(cfg.pigments[0].color).not.toBe(rtColor0); // updated to channel-obstacle palette
    expect(cfg.paperColor).toBe('#123456'); // untouched because patch supplied paperColor (awaiting Object.assign)
    expect(cfg.shearJetStrength).toBe(0); // reset on preset switch
    expect(cfg.thicknessViscosity).toBe(0); // reset on preset switch
    expect(cfg.inkDiffusion).toBe(0.0001); // untouched because patch supplied inkDiffusion (awaiting Object.assign)
  });

  it('guards muted trailing ops in RecipeLog, exposes zero-clone peek helpers, classifies TOOL_ONLY_CONFIG_KEYS, and validates strokeId & MAX_RECIPE_STEP_COUNT', () => {
    const log = new RecipeLog();
    expect(log.length).toBe(0);
    expect(log.peekTrailingStepInfo()).toBeNull();

    // Coalesces step ops when allowed, skips coalescing when allowCoalesce=false (muted trailing op)
    expect(log.recordStep(4, 1 / 60, 1 / 60, true)).toBe(false);
    expect(log.recordStep(2, 1 / 60, 1 / 60, true)).toBe(true);
    expect(log.peekTrailingStepInfo()).toEqual({ index: 0, count: 6, dt: 1 / 60 });
    expect(log.recordStep(3, 1 / 60, 1 / 60, false)).toBe(false);
    expect(log.length).toBe(2);
    expect(log.peekTrailingStepInfo()).toEqual({ index: 1, count: 3, dt: 1 / 60 });
    expect(log.peekOps()).toHaveLength(2);

    // Obstacle drag replace guard
    log.push({ type: 'set-obstacles', obstacles: [] });
    log.replaceOrPushDragObstacles(
      { type: 'set-obstacles', obstacles: [{ shape: 'circle', x: 0.4, y: 0.5, radius: 0.08 }] },
      false,
    );
    expect(log.length).toBe(4);
    log.replaceOrPushDragObstacles(
      { type: 'set-obstacles', obstacles: [{ shape: 'circle', x: 0.6, y: 0.5, radius: 0.08 }] },
      true,
    );
    expect(log.length).toBe(4);

    // Tool-only keys must all be valid RECIPE_STATE_KEYS and exclude physics keys
    for (const k of TOOL_ONLY_CONFIG_KEYS) {
      expect((RECIPE_STATE_KEYS as readonly string[]).includes(k), k).toBe(true);
    }
    expect(TOOL_ONLY_CONFIG_KEYS.has('viscosity')).toBe(false);
    expect(TOOL_ONLY_CONFIG_KEYS.has('buoyancy')).toBe(false);
    expect(TOOL_ONLY_CONFIG_KEYS.has('combPattern')).toBe(true);

    // Validation bounds for strokeId and step.count
    expect(() =>
      validateRecipeOp({
        type: 'stir',
        x0: 0.1,
        y0: 0.1,
        x1: 0.2,
        y1: 0.2,
        radius: 0.05,
        strength: 1,
        strokeId: 1,
      }),
    ).not.toThrow();
    expect(() =>
      validateRecipeOp({
        type: 'stir',
        x0: 0.1,
        y0: 0.1,
        x1: 0.2,
        y1: 0.2,
        radius: 0.05,
        strength: 1,
        strokeId: 0,
      }),
    ).toThrow(/strokeId/);
    expect(() =>
      validateRecipeOp({
        type: 'splat-dye',
        x: 0.5,
        y: 0.5,
        radius: 0.04,
        strokeId: 1.5,
      }),
    ).toThrow(/strokeId/);
    expect(() =>
      validateRecipeOp({
        type: 'velocity-brush',
        x0: 0.1,
        y0: 0.1,
        x1: 0.2,
        y1: 0.2,
        radius: 0.05,
        strength: 1,
        mode: 'vortex-cw',
        strokeId: -2,
      }),
    ).toThrow(/strokeId/);
    expect(() => validateRecipeOp({ type: 'step', count: MAX_RECIPE_STEP_COUNT + 1 })).toThrow(
      /Maximum allowed/,
    );
  });

  it('counts chunked recipe progress units and describes all recipe op types', () => {
    expect(RECIPE_REPLAY_STEP_CHUNK).toBe(8);
    expect(countRecipeProgressUnits([])).toBe(0);

    const sampleOps: RecipeOp[] = [
      { type: 'config', patch: { simRes: 128 } },
      { type: 'preset', name: 'stone' },
      { type: 'step', count: 29, dt: 1 / 60 }, // ceil(29/8) = 4
      {
        type: 'comb-pass',
        mode: 'analytic',
        pass: {
          strokes: [
            { points: [[0.1, 0.2], [0.8, 0.2]], radius: 0.012 },
            { points: [[0.1, 0.5], [0.8, 0.5]], radius: 0.012 },
          ],
        },
      },
      { type: 'step', count: 0, dt: 1 / 60 }, // 1 unit minimum
      { type: 'workflow', name: 'jovian-bands', seed: 7 },
    ];
    // 1 + 1 + 4 + 1 + 1 + 1 = 9
    expect(countRecipeProgressUnits(sampleOps)).toBe(9);
    expect(countRecipeProgressUnits(sampleOps, 10)).toBe(8); // ceil(29/10) = 3

    expect(describeRecipeOpProgress(sampleOps[0])).toBe('Applying settings');
    expect(describeRecipeOpProgress(sampleOps[1])).toBe('Initializing stone scene');
    expect(describeRecipeOpProgress(sampleOps[2])).toBe('Replaying 29 simulation steps');
    expect(describeRecipeOpProgress(sampleOps[3])).toBe('Applying comb pass (2 tines)');
    expect(describeRecipeOpProgress(sampleOps[5])).toBe('Loading jovian-bands workflow');
    expect(describeRecipeOpProgress({ type: 'step', count: 1 })).toBe('Replaying 1 simulation step');
    expect(describeRecipeOpProgress({ type: 'comb-pattern', name: 'bouquet' })).toBe(
      'Applying bouquet comb pattern',
    );
    expect(describeRecipeOpProgress({ type: 'generate-stone', numDrops: 48 })).toBe(
      'Generating stone drops (48)',
    );
  });
});

