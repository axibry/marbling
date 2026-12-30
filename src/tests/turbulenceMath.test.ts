import { describe, expect, it } from 'vitest';
import {
  MAX_INK_VISCOSITY_WEIGHT,
  ZONAL_RELAX_RATE,
  computeEffectiveViscosity,
  computeInkDiffusionPlan,
  computeReynoldsNumber,
  evalZonalJetTarget,
  relaxZonalRow,
  stepInkDiffusion2DRef,
  stepVariableViscosity2DRef,
} from '../sim/turbulenceMath';
import {
  VALID_WORKFLOWS,
  WORKFLOW_PRESETS,
  buildWorkflowRecipe,
  buildWorkflowResetOverrides,
  isValidWorkflow,
} from '../sim/workflows';
import { DEFAULT_SIM_CONFIG, clonePigments } from '../sim/types';
import { validateRecipeOp } from '../sim/validation';

describe('turbulenceMath.ts — zonal shear jets, variable viscosity, ink diffusion & Reynolds', () => {
  it('evaluates zero-mean sinusoidal zonal shear jet profiles vanishing at top/bottom walls and handles non-finite inputs', () => {
    for (const bands of [1, 2, 3, 4]) {
      expect(evalZonalJetTarget(0, 1.0, bands)).toBeCloseTo(0, 10);
      expect(evalZonalJetTarget(1, 1.0, bands)).toBeCloseTo(0, 10);
      const n = 64;
      let sum = 0;
      for (let j = 0; j < n; j++) {
        sum += evalZonalJetTarget((j + 0.5) / n, 0.85, bands);
      }
      expect(Math.abs(sum / n)).toBeLessThan(1e-12);
    }
    expect(evalZonalJetTarget(0.125, 1.2, 2)).toBeCloseTo(1.2, 10);
    expect(evalZonalJetTarget(0.375, 1.2, 2)).toBeCloseTo(-1.2, 10);
    expect(evalZonalJetTarget(Number.NaN, 1.0, 2)).toBe(0);
    expect(evalZonalJetTarget(0.25, Number.NaN, 2)).toBe(0);
    expect(evalZonalJetTarget(0.25, 1.0, Number.POSITIVE_INFINITY)).toBe(0);
  });

  it('relaxes zonal row mean across periodic, walled, inflow, solid, and non-finite edge cases without damping eddies', () => {
    const n = 32;
    const uRow = new Float32Array(n + 1);
    for (let i = 0; i < n; i++) {
      uRow[i] = 0.4 * Math.sin((2 * Math.PI * 3 * i) / n);
    }
    uRow[n] = uRow[0];
    const origEddy = Array.from(uRow.slice(0, n));

    const y = 0.125;
    const strength = 0.8;
    const bands = 2;
    const dt = 1 / 60;
    const target = evalZonalJetTarget(y, strength, bands);

    relaxZonalRow(uRow, null, y, strength, bands, dt, 'periodic', ZONAL_RELAX_RATE);

    const expectedMean = (1 - Math.exp(-ZONAL_RELAX_RATE * dt)) * target;
    let mean = 0;
    for (let i = 0; i < n; i++) mean += uRow[i];
    mean /= n;
    expect(mean).toBeCloseTo(expectedMean, 6);
    for (let i = 0; i < n; i++) {
      expect(uRow[i] - mean).toBeCloseTo(origEddy[i], 6);
    }
    expect(uRow[n]).toBeCloseTo(uRow[0], 6);

    // Walled X + solid mask
    const uWall = new Float32Array(n + 1);
    const solid = new Float32Array(n);
    solid[10] = 1;
    solid[11] = 1;
    relaxZonalRow(uWall, solid, y, strength, bands, dt, 'walled', ZONAL_RELAX_RATE);
    expect(uWall[0]).toBe(0);
    expect(uWall[n]).toBe(0);
    expect(uWall[10]).toBe(0);
    expect(uWall[11]).toBe(0);
    expect(uWall[12]).toBe(0);
    expect(uWall[5]).toBeCloseTo(expectedMean, 6);

    // Inflow X: inlet face i=0 stays pinned at inflowSpeed while interior + outflow i=1..n relax uniformly
    const uInflow = new Float32Array(n + 1).fill(0.5);
    relaxZonalRow(uInflow, null, y, strength, bands, dt, 'inflow', ZONAL_RELAX_RATE);
    expect(uInflow[0]).toBeCloseTo(0.5, 6);
    const expectedInflow = 0.5 + (1 - Math.exp(-ZONAL_RELAX_RATE * dt)) * (target - 0.5);
    expect(uInflow[1]).toBeCloseTo(expectedInflow, 6);
    expect(uInflow[n]).toBeCloseTo(expectedInflow, 6);

    // All-solid row, zero strength, non-positive dt, and non-finite args are strict no-ops
    const allSolid = new Float32Array(n).fill(1);
    const uUnchanged = new Float32Array(n + 1).fill(0.35);
    relaxZonalRow(uUnchanged, allSolid, y, strength, bands, dt, 'periodic');
    relaxZonalRow(uUnchanged, null, y, 0, bands, dt, 'periodic');
    relaxZonalRow(uUnchanged, null, y, strength, bands, 0, 'periodic');
    relaxZonalRow(uUnchanged, null, y, Number.NaN, bands, dt, 'periodic');
    relaxZonalRow(uUnchanged, null, y, strength, bands, Number.POSITIVE_INFINITY, 'periodic', 0);
    relaxZonalRow(uUnchanged, null, Number.NaN, strength, bands, dt, 'periodic');
    expect(Array.from(uUnchanged).every((v) => Math.abs(v - 0.35) < 1e-6)).toBe(true);
  });

  it('computes thickness-coupled effective viscosity with weight clamping and sanitized Reynolds scaling', () => {
    expect(computeEffectiveViscosity(0.0005, 0, [1.5, 0, 0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1])).toBeCloseTo(
      0.0005,
      10,
    );
    expect(
      computeEffectiveViscosity(0.0002, 0.001, [1.0, 0.5, 0, 0, 0, 0, 0, 0], [1.5, 0.5, 1, 1, 1, 1, 1, 1]),
    ).toBeCloseTo(0.0002 + 0.001 * (1.0 * 1.5 + 0.5 * 0.5), 10);
    expect(
      computeEffectiveViscosity(0.0, 0.002, [10, 0, 0, 0, 0, 0, 0, 0], [2, 1, 1, 1, 1, 1, 1, 1]),
    ).toBeCloseTo(0.002 * MAX_INK_VISCOSITY_WEIGHT, 10);

    expect(computeReynoldsNumber(0.5, 0.0005, 0, 0)).toBeCloseTo(1000, 6);
    expect(computeReynoldsNumber(0.5, 0.0005, 0.0005, 1.0)).toBeCloseTo(500, 6);
    expect(computeReynoldsNumber(0.5, 0, 0, 0)).toBe(Number.POSITIVE_INFINITY);
    expect(computeReynoldsNumber(0, 0, 0, 0)).toBe(0);
    // Non-finite inputs never return NaN
    expect(computeReynoldsNumber(1.0, Number.NaN, 0, 0)).toBe(Number.POSITIVE_INFINITY);
    expect(computeReynoldsNumber(1.0, 0, Number.POSITIVE_INFINITY, 0)).toBe(Number.POSITIVE_INFINITY);
    expect(computeReynoldsNumber(1.0, 0.001, 0, 0, Number.NaN)).toBeCloseTo(1000, 6);
    expect(computeReynoldsNumber(Number.NaN, 0.001, 0, 0)).toBe(0);
  });

  it('solves variable-viscosity SPD diffusion selectively damping thick-paint shear, no-slip walls, inflow, and solid obstacles', () => {
    const n = 32;
    const dt = 1 / 60;
    const u = new Float32Array((n + 1) * n);
    const nuAlpha = new Float32Array(n * n);
    const solid = new Float32Array(n * n);

    const nuThick = 0.004;
    const alphaThick = nuThick * dt * n * n;
    for (let j = 0; j < n; j++) {
      const isThick = j >= n / 2;
      for (let i = 0; i < n; i++) {
        nuAlpha[j * n + i] = isThick ? alphaThick : 0;
      }
      for (let i = 0; i <= n; i++) {
        u[j * (n + 1) + i] = Math.sin((2 * Math.PI * 4 * i) / n);
      }
    }

    const singleStep = stepVariableViscosity2DRef(u, nuAlpha, solid, n, alphaThick, 'periodic', 'walled', false);
    const exactSingle = 1 / (1 + 2 * alphaThick * (1 - Math.cos((2 * Math.PI * 4) / n)));
    let ampBare1 = 0;
    let ampThick1 = 0;
    for (let i = 0; i < n; i++) {
      ampBare1 = Math.max(ampBare1, Math.abs(singleStep[6 * (n + 1) + i]));
      ampThick1 = Math.max(ampThick1, Math.abs(singleStep[26 * (n + 1) + i]));
    }
    expect(ampBare1).toBeCloseTo(1.0, 5);
    expect(ampThick1).toBeCloseTo(exactSingle, 4);

    let cur = singleStep;
    for (let s = 1; s < 15; s++) {
      cur = stepVariableViscosity2DRef(cur, nuAlpha, solid, n, alphaThick, 'periodic', 'walled', false);
    }
    let ampBare = 0;
    let ampThick = 0;
    for (let i = 0; i < n; i++) {
      ampBare = Math.max(ampBare, Math.abs(cur[6 * (n + 1) + i]));
      ampThick = Math.max(ampThick, Math.abs(cur[26 * (n + 1) + i]));
    }
    expect(ampBare).toBeGreaterThan(0.99);
    expect(ampThick).toBeLessThan(0.6);
    expect(ampBare / ampThick).toBeGreaterThan(1.65);

    // No-slip walls damp boundary row j=0 strictly more than free-slip walls; inflow pins i=0 and solid faces stay 0
    const uChannel = new Float32Array((n + 1) * n).fill(1.0);
    const nuUniform = new Float32Array(n * n).fill(alphaThick);
    const solidBlock = new Float32Array(n * n);
    solidBlock[16 * n + 16] = 1;
    const freeRes = stepVariableViscosity2DRef(uChannel, nuUniform, solidBlock, n, alphaThick, 'inflow', 'walled', false, 1.0);
    const noSlipRes = stepVariableViscosity2DRef(uChannel, nuUniform, solidBlock, n, alphaThick, 'inflow', 'walled', true, 1.0);
    expect(noSlipRes[0 * (n + 1) + 8]).toBeLessThan(freeRes[0 * (n + 1) + 8] - 0.05);
    expect(noSlipRes[16 * (n + 1) + 0]).toBeCloseTo(1.0, 6);
    expect(noSlipRes[16 * (n + 1) + 16]).toBe(0);
    expect(noSlipRes[16 * (n + 1) + 17]).toBe(0);

    // Doubly-periodic constant field is an exact fixed point
    const uPer = new Float32Array((n + 1) * n).fill(0.75);
    const perRes = stepVariableViscosity2DRef(uPer, nuAlpha, solid, n, alphaThick, 'periodic', 'periodic', false);
    for (let idx = 0; idx < perRes.length; idx++) {
      expect(perRes[idx]).toBeCloseTo(0.75, 5);
    }
  });

  it('plans explicit vs implicit ink diffusion regimes and strictly conserves volume & positivity on boxes, filaments, and impulses', () => {
    expect(computeInkDiffusionPlan(0, 1 / 60, 256).mode).toBe('none');
    expect(computeInkDiffusionPlan(0.001, 1 / 60, Number.NaN).mode).toBe('none');
    expect(computeInkDiffusionPlan(0.001, 1 / 60, Number.POSITIVE_INFINITY).mode).toBe('none');

    const low = computeInkDiffusionPlan(0.00003, 1 / 60, 256);
    expect(low.mode).toBe('explicit');
    expect(low.substeps).toBeGreaterThanOrEqual(1);
    expect(low.subAlpha).toBeLessThanOrEqual(0.18 + 1e-9);

    const high = computeInkDiffusionPlan(0.004, 1 / 60, 1024);
    expect(high.mode).toBe('implicit');
    expect(high.iters).toBeGreaterThanOrEqual(8);
    expect(high.omega).toBeGreaterThanOrEqual(1.0);
    expect(high.omega).toBeLessThan(2.0);

    const m = 32;
    const solid = new Float32Array(m * m);
    for (let j = 14; j <= 17; j++) {
      for (let i = 14; i <= 17; i++) solid[j * m + i] = 1;
    }

    const box = new Float32Array(m * m);
    for (let j = 8; j <= 22; j++) {
      for (let i = 6; i <= 12; i++) box[j * m + i] = 1.5;
    }
    const filament = new Float32Array(m * m);
    for (let j = 4; j <= 27; j++) filament[j * m + 10] = 2.0;

    const impulse = new Float32Array(m * m);
    impulse[8 * m + 8] = 4.0;

    // Exercise explicit (alpha ~ 0.17), moderate implicit (alpha ~ 17), and extreme implicit (alpha ~ 350)
    const cases: Array<{ label: string; diff: number; dt: number; expectedMode: 'explicit' | 'implicit' }> = [
      { label: 'explicit-low', diff: 0.01, dt: 1 / 60, expectedMode: 'explicit' },
      { label: 'implicit-mid', diff: 0.05, dt: 1 / 3, expectedMode: 'implicit' },
      { label: 'implicit-high', diff: 0.05, dt: 6.8, expectedMode: 'implicit' },
    ];

    for (const tc of cases) {
      const plan = computeInkDiffusionPlan(tc.diff, tc.dt, m);
      expect(plan.mode, tc.label).toBe(tc.expectedMode);

      for (const [shapeName, field] of [
        ['box', box],
        ['filament', filament],
        ['impulse', impulse],
      ] as const) {
        const sumBefore = field.reduce((acc, v) => acc + v, 0);
        const varBefore = field.reduce((acc, v) => acc + v * v, 0);
        const next = stepInkDiffusion2DRef(field, solid, m, tc.diff, tc.dt, 'walled', 'walled');

        let sumAfter = 0;
        let varAfter = 0;
        let minVal = Infinity;
        let solidLeak = 0;
        for (let idx = 0; idx < m * m; idx++) {
          sumAfter += next[idx];
          varAfter += next[idx] * next[idx];
          if (next[idx] < minVal) minVal = next[idx];
          if (solid[idx] > 0.5) solidLeak = Math.max(solidLeak, Math.abs(next[idx]));
        }

        const relMassErr = Math.abs(sumAfter - sumBefore) / sumBefore;
        expect(relMassErr, `${tc.label}/${shapeName}`).toBeLessThan(0.005);
        expect(minVal, `${tc.label}/${shapeName}`).toBeGreaterThanOrEqual(0);
        expect(solidLeak, `${tc.label}/${shapeName}`).toBe(0);
        expect(varAfter, `${tc.label}/${shapeName}`).toBeLessThan(varBefore);
      }
    }
  });
});

describe('workflows.ts — curated workflows and unified Scene catalog', () => {
  it('defines all 6 workflows (incl. blank-bath) and unified Scene catalog preserving caller resolutions', async () => {
    const wf = await import('../sim/workflows');
    expect(VALID_WORKFLOWS).toEqual([
      'traditional-marbling',
      'suminagashi-pond',
      'blank-bath',
      'rayleigh-taylor-plumes',
      'jovian-bands',
      'von-karman-vortex-street',
    ]);
    expect(isValidWorkflow('jovian-bands')).toBe(true);
    expect(isValidWorkflow('blank-bath')).toBe(true);
    expect(isValidWorkflow('bogus')).toBe(false);
    expect(wf.SCENE_CATALOG.map((s) => s.id)).toEqual([
      'traditional-marbling',
      'suminagashi-pond',
      'blank-bath',
      'swirl',
      'vortex-pair',
      'rayleigh-taylor-plumes',
      'jovian-bands',
      'von-karman-vortex-street',
    ]);
    expect(wf.inferSceneFromPreset('stone')).toBe('traditional-marbling');
    expect(wf.inferSceneFromPreset('swirl')).toBe('swirl');
    expect(wf.inferSceneFromPreset('shear-jet')).toBe('jovian-bands');

    for (const id of VALID_WORKFLOWS) {
      expect(WORKFLOW_PRESETS[id].id).toBe(id);
      expect(WORKFLOW_PRESETS[id].label.length).toBeGreaterThan(3);
      const ops = buildWorkflowRecipe(id, 42);
      expect(ops.length).toBeGreaterThanOrEqual(2);
      for (const op of ops) {
        expect(() => validateRecipeOp(op)).not.toThrow();
        if (op.type === 'config') {
          expect(op.patch.simRes, `${id} must not overwrite simRes`).toBeUndefined();
          expect(op.patch.inkRes, `${id} must not overwrite inkRes`).toBeUndefined();
        }
      }
    }
  });

  it('configures distinct domain physics for each workflow preset', () => {
    const getMergedPatch = (id: (typeof VALID_WORKFLOWS)[number]) => {
      const ops = buildWorkflowRecipe(id, 42);
      return Object.assign(
        {},
        ...ops
          .filter((o): o is Extract<typeof o, { type: 'config' }> => o.type === 'config')
          .map((o) => o.patch),
      );
    };

    const trad = getMergedPatch('traditional-marbling');
    expect(trad.bcX).toBe('walled');
    expect(trad.damping).toBeGreaterThan(0.2);
    expect(trad.opticalMode).toBe('marbling');
    expect(trad.thicknessViscosity).toBeGreaterThan(0);

    const sumi = buildWorkflowRecipe('suminagashi-pond', 42);
    expect(sumi.some((o) => o.type === 'suminagashi')).toBe(true);
    expect(sumi.some((o) => o.type === 'curl-noise')).toBe(true);

    const blank = buildWorkflowRecipe('blank-bath', 42);
    expect(blank.some((o) => o.type === 'clear-ink')).toBe(true);
    expect(getMergedPatch('blank-bath').bcX).toBe('walled');
    expect(getMergedPatch('blank-bath').bcY).toBe('walled');

    const rt = getMergedPatch('rayleigh-taylor-plumes');
    expect(rt.bcX).toBe('periodic');
    expect(rt.bcY).toBe('walled');
    expect(rt.buoyancy).toBeGreaterThan(1.5);

    const jov = getMergedPatch('jovian-bands');
    expect(jov.bcX).toBe('periodic');
    expect(jov.bcY).toBe('walled');
    expect(jov.shearJetStrength).toBeGreaterThan(0.4);
    expect(jov.opticalMode).toBe('turbulent');
    expect(jov.inkDiffusion).toBeGreaterThan(0);

    const vk = getMergedPatch('von-karman-vortex-street');
    expect(vk.bcX).toBe('inflow');
    expect(vk.bcY).toBe('walled');
    expect(vk.wallSlip).toBe('no-slip');
    expect(vk.inflowSpeed).toBeGreaterThan(0.7);
  });

  it('merges setup-time overrides before workflow preset/drop/curl generation while preserving resolution', () => {
    // Traditional Marbling: numDrops, dropRadius, and bcX apply before preset:'stone'
    const tradOps = buildWorkflowRecipe('traditional-marbling', 42, {
      numDrops: 5,
      dropRadius: 0.04,
      bcX: 'periodic',
      simRes: 512, // stripped defensively
      inkRes: 2048,
    });
    expect(tradOps[0].type).toBe('config');
    const tradPatch = (tradOps[0] as Extract<(typeof tradOps)[number], { type: 'config' }>).patch;
    expect(tradPatch.numDrops).toBe(5);
    expect(tradPatch.dropRadius).toBeCloseTo(0.04, 6);
    expect(tradPatch.bcX).toBe('periodic');
    expect(tradPatch.simRes).toBeUndefined();
    expect(tradPatch.inkRes).toBeUndefined();
    expect(tradOps[1]).toEqual({
      type: 'preset',
      name: 'stone',
      keepBoundaries: true,
      keepBuoyancy: true,
      keepPalette: true,
      keepTurbulence: true,
    });

    // Suminagashi Pond: dropRadius, suminagashiRings, dropThickness, curlNoiseStrength/Scale propagate into ops
    const sumiOps = buildWorkflowRecipe('suminagashi-pond', 42, {
      dropRadius: 0.045,
      suminagashiRings: 3,
      dropThickness: 0.9,
      curlNoiseStrength: 0.1,
      curlNoiseScale: 6,
      numColors: 2,
    });
    const sumiDrops = sumiOps.filter(
      (o): o is Extract<(typeof sumiOps)[number], { type: 'suminagashi' }> => o.type === 'suminagashi',
    );
    expect(sumiDrops).toHaveLength(3);
    expect(sumiDrops[0].radius).toBeCloseTo(0.045, 6);
    expect(sumiDrops[0].rings).toBe(3);
    expect(sumiDrops[1].rings).toBe(2);
    expect(sumiDrops[0].thickness).toBeCloseTo(0.9, 6);
    expect(sumiDrops[2].pigment).toBe(0); // wrapped modulo numColors=2
    const curlOp = sumiOps.find(
      (o): o is Extract<(typeof sumiOps)[number], { type: 'curl-noise' }> => o.type === 'curl-noise',
    );
    expect(curlOp?.strength).toBeCloseTo(0.1, 6);
    expect(curlOp?.scale).toBe(6);
    for (const op of sumiOps) {
      expect(() => validateRecipeOp(op)).not.toThrow();
    }
  });

  it('builds minimal reset overrides for active workflows without clobbering unmodified defaults', () => {
    const blankBase = buildWorkflowRecipe('blank-bath', 42)[0] as Extract<
      ReturnType<typeof buildWorkflowRecipe>[number],
      { type: 'config' }
    >;
    const unchangedCfg = {
      ...DEFAULT_SIM_CONFIG,
      ...blankBase.patch,
      pigments: clonePigments(blankBase.patch.pigments!),
    };
    expect(buildWorkflowResetOverrides('blank-bath', 42, unchangedCfg)).toBeUndefined();

    // Modified palette, paperColor, and dropRadius are captured in reset overrides while resolution/seed stay excluded
    const customPigments = clonePigments(unchangedCfg.pigments);
    customPigments[0].color = '#123456';
    const customizedCfg = {
      ...unchangedCfg,
      simRes: 512 as const,
      inkRes: 2048 as const,
      paperColor: '#efe7d8',
      dropRadius: 0.095,
      pigments: customPigments,
    };
    const overrides = buildWorkflowResetOverrides('blank-bath', 42, customizedCfg);
    expect(overrides).toBeDefined();
    expect(overrides?.paperColor).toBe('#efe7d8');
    expect(overrides?.dropRadius).toBeCloseTo(0.095, 6);
    expect(overrides?.pigments?.[0].color).toBe('#123456');
    expect(overrides?.simRes).toBeUndefined();
    expect(overrides?.inkRes).toBeUndefined();
    expect(overrides?.preset).toBeUndefined();
    expect(overrides?.seed).toBeUndefined();

    // Suminagashi Pond with default config emits undefined overrides so seed rings keep fast analytic mode
    const sumiBase = buildWorkflowRecipe('suminagashi-pond', 42)[0] as Extract<
      ReturnType<typeof buildWorkflowRecipe>[number],
      { type: 'config' }
    >;
    const sumiDefaultCfg = {
      ...DEFAULT_SIM_CONFIG,
      ...sumiBase.patch,
      pigments: clonePigments(sumiBase.patch.pigments!),
    };
    expect(buildWorkflowResetOverrides('suminagashi-pond', 42, sumiDefaultCfg)).toBeUndefined();
  });
});
