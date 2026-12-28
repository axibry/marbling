import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { launchHeadlessWebGpu, type HeadlessWebGpuHarness } from '../../../scripts/webgpuBrowser';
import { SeededRng } from '../../sim/prng';
import type { BoundaryMode, PresetName, RecipeOp, WallSlipMode } from '../../sim/types';

const ROOT_DIR = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../../..');

describe('WebGPU fluid physics invariants and seeded property fuzzing', () => {
  let harness: HeadlessWebGpuHarness;

  beforeAll(async () => {
    harness = await launchHeadlessWebGpu(ROOT_DIR);
  });

  afterAll(async () => {
    await harness.close();
  });

  it('enforces grid-refinement smoothness (64^2 vs 128^2) with no hidden C0 jump cuts across presets and periodic axis modes', async () => {
    const { page, consoleErrors, pageErrors } = await harness.openPage('simRes=64&paused=1');
    try {
      type SmoothCase = { tag: string; preset: PresetName; bc?: { bcX: BoundaryMode; bcY: BoundaryMode } };
      const smoothCases: SmoothCase[] = [
        { tag: 'swirl', preset: 'swirl' },
        { tag: 'vortex-pair', preset: 'vortex-pair' },
        { tag: 'vortex-pair(walled/periodic)', preset: 'vortex-pair', bc: { bcX: 'walled', bcY: 'periodic' } },
        { tag: 'vortex-pair(periodic/walled)', preset: 'vortex-pair', bc: { bcX: 'periodic', bcY: 'walled' } },
        { tag: 'vortex-pair(walled/walled)', preset: 'vortex-pair', bc: { bcX: 'walled', bcY: 'walled' } },
        { tag: 'shear-jet', preset: 'shear-jet' },
      ];
      const allCases: SmoothCase[] = [...smoothCases, { tag: 'channel-obstacle', preset: 'channel-obstacle' }];

      const runResolutionPass = async (simRes: 64 | 128) =>
        page.evaluate(
          async ({ n, cases }) => {
            await window.__marbling!.setConfig({ simRes: n, dt: 1 / 60, damping: 0.02, viscosity: 0 });
            const sample = async (p: PresetName) => {
              const cfg = window.__marbling!.getConfig();
              const metrics = await window.__marbling!.getMetrics();
              const u = await window.__marbling!.readField('u');
              const v = await window.__marbling!.readField('v');
              const vort = await window.__marbling!.readField('vort');
              const solid = await window.__marbling!.readField('solid');

              const inSmoothRegion = (i: number, j: number) => {
                if (solid[j * n + i] > 0.5) return false;
                if (p === 'channel-obstacle') {
                  const x = (i + 0.5) / n;
                  const y = (j + 0.5) / n;
                  if (x >= 0.16 && x <= 0.55 && Math.abs(y - 0.5) <= 0.22) return false;
                }
                return true;
              };

              let maxVort = 0;
              let maxVelJump = 0;
              for (let j = 0; j < n; j++) {
                for (let i = 0; i < n; i++) {
                  if (!inSmoothRegion(i, j)) continue;
                  maxVort = Math.max(maxVort, Math.abs(vort[j * n + i]));

                  const iNext = i + 1 < n ? i + 1 : cfg.bcX === 'periodic' ? 0 : -1;
                  const jNext = j + 1 < n ? j + 1 : cfg.bcY === 'periodic' ? 0 : -1;
                  if (iNext >= 0 && inSmoothRegion(iNext, j)) {
                    const u0 = 0.5 * (u[j * (n + 1) + i] + u[j * (n + 1) + i + 1]);
                    const u1 = 0.5 * (u[j * (n + 1) + iNext] + u[j * (n + 1) + iNext + 1]);
                    const v0 = 0.5 * (v[j * n + i] + v[(j + 1) * n + i]);
                    const v1 = 0.5 * (v[j * n + iNext] + v[(j + 1) * n + iNext]);
                    maxVelJump = Math.max(maxVelJump, Math.abs(u1 - u0), Math.abs(v1 - v0));
                  }
                  if (jNext >= 0 && inSmoothRegion(i, jNext)) {
                    const u0 = 0.5 * (u[j * (n + 1) + i] + u[j * (n + 1) + i + 1]);
                    const u1 = 0.5 * (u[jNext * (n + 1) + i] + u[jNext * (n + 1) + i + 1]);
                    const v0 = 0.5 * (v[j * n + i] + v[(j + 1) * n + i]);
                    const v1 = 0.5 * (v[jNext * n + i] + v[(jNext + 1) * n + i]);
                    maxVelJump = Math.max(maxVelJump, Math.abs(u1 - u0), Math.abs(v1 - v0));
                  }
                }
              }
              return { maxVort, maxVelJump, enstrophy: metrics.enstrophy, nanCount: metrics.nanCount };
            };

            const out: Record<
              string,
              {
                s0: { maxVort: number; maxVelJump: number; enstrophy: number; nanCount: number };
                s12: { maxVort: number; maxVelJump: number; enstrophy: number; nanCount: number };
              }
            > = {};
            for (const c of cases) {
              if (c.bc) {
                await window.__marbling!.setConfig({ bcX: c.bc.bcX, bcY: c.bc.bcY });
                await window.__marbling!.applyOp({ type: 'preset', name: c.preset, keepBoundaries: true });
              } else {
                await window.__marbling!.loadPreset(c.preset);
              }
              const s0 = await sample(c.preset);
              await window.__marbling!.step(12);
              const s12 = await sample(c.preset);
              out[c.tag] = { s0, s12 };
            }
            return out;
          },
          { n: simRes, cases: allCases },
        );

      const res64 = await runResolutionPass(64);
      const res128 = await runResolutionPass(128);

      for (const sc of smoothCases) {
        for (const key of ['s0', 's12'] as const) {
          const r64 = res64[sc.tag][key];
          const r128 = res128[sc.tag][key];
          expect(r64.nanCount).toBe(0);
          expect(r128.nanCount).toBe(0);
          // Smooth fields: vorticity converges (~1.0-1.2, NOT ~2.0 jump cut) and cell-to-cell vel jump halves (~0.5, NOT ~1.0)
          expect(r128.maxVort / r64.maxVort, `${sc.tag}@${key} vort ratio`).toBeLessThan(1.25);
          expect(r128.maxVelJump / r64.maxVelJump, `${sc.tag}@${key} velJump ratio`).toBeLessThan(0.60);
          expect(r128.enstrophy / r64.enstrophy, `${sc.tag}@${key} enstrophy ratio`).toBeLessThan(1.3);
        }
      }

      // Channel-obstacle outer/upstream region must remain irrotational and jump-free at both 64 and 128
      for (const key of ['s0', 's12'] as const) {
        const c64 = res64['channel-obstacle'][key];
        const c128 = res128['channel-obstacle'][key];
        expect(c64.nanCount).toBe(0);
        expect(c128.nanCount).toBe(0);
        expect(c64.maxVort, `channel-obstacle@64 ${key}`).toBeLessThan(0.25);
        expect(c128.maxVort, `channel-obstacle@128 ${key}`).toBeLessThan(0.25);
        expect(
          c128.maxVelJump / Math.max(c64.maxVelJump, 1e-6),
          `channel-obstacle@${key} velJump ratio`,
        ).toBeLessThan(0.65);
      }

      expect(await page.evaluate(() => window.__marbling!.getErrors())).toEqual([]);
      expect(consoleErrors).toEqual([]);
      expect(pageErrors).toEqual([]);
    } finally {
      await page.close();
    }
  });

  it('preserves periodic translation equivariance under random integer-cell shifts across seams', async () => {
    const { page, consoleErrors, pageErrors } = await harness.openPage('simRes=64&paused=1');
    try {
      const rng = new SeededRng(20260401);
      const rand = () => rng.next();
      const n = 64;

      const cases: Array<{ bcX: BoundaryMode; bcY: BoundaryMode; wallSlip: WallSlipMode; viscosity: number }> = [
        { bcX: 'periodic', bcY: 'periodic', wallSlip: 'free-slip', viscosity: 0 },
        { bcX: 'periodic', bcY: 'periodic', wallSlip: 'free-slip', viscosity: 0.0015 },
        { bcX: 'periodic', bcY: 'walled', wallSlip: 'no-slip', viscosity: 0.001 },
        { bcX: 'inflow', bcY: 'periodic', wallSlip: 'free-slip', viscosity: 0.0008 },
      ];

      for (const tc of cases) {
        // Use even cell shifts so Red-Black Gauss-Seidel parity aligns identically as well as checking odd shifts on inviscid
        const shiftX = tc.bcX === 'periodic' ? Math.floor(rand() * 30 + 1) * 2 : 0;
        const shiftY =
          tc.bcY === 'periodic'
            ? tc.bcX === 'inflow'
              ? Math.floor(rand() * 7 + 1) * 8 // align with 8-band inflow dye period
              : Math.floor(rand() * 30 + 1) * 2
            : 0;
        const dx = shiftX / n;
        const dy = shiftY / n;

        const baseOps: RecipeOp[] = [
          // Obstacle safely away from non-periodic walls/inflow
          {
            type: 'set-obstacle',
            x: tc.bcX === 'periodic' ? 0.15 + rand() * 0.7 : 0.35 + rand() * 0.35,
            y: tc.bcY === 'periodic' ? 0.15 + rand() * 0.7 : 0.3 + rand() * 0.4,
            radius: 0.065,
            solid: true,
          },
          {
            type: 'stir',
            x0: tc.bcX === 'periodic' ? 0.1 + rand() * 0.8 : 0.25 + rand() * 0.5,
            y0: tc.bcY === 'periodic' ? 0.1 + rand() * 0.8 : 0.25 + rand() * 0.5,
            x1: 0,
            y1: 0,
            radius: 0.09,
            strength: 1.5,
          },
          {
            type: 'splat-dye',
            x: tc.bcX === 'periodic' ? 0.1 + rand() * 0.8 : 0.25 + rand() * 0.5,
            y: tc.bcY === 'periodic' ? 0.1 + rand() * 0.8 : 0.25 + rand() * 0.5,
            radius: 0.08,
            color: [0.85, 0.25, 0.45],
          },
        ];
        // Set stir endpoint near start so it can cross periodic seams cleanly when shifted
        const sOp = baseOps[1] as Extract<RecipeOp, { type: 'stir' }>;
        sOp.x1 = sOp.x0 + (rand() - 0.5) * 0.22;
        sOp.y1 = sOp.y0 + (rand() - 0.5) * 0.22;

        const wrap01 = (v: number) => ((v % 1) + 1) % 1;
        const shiftedOps: RecipeOp[] = baseOps.map((op) => {
          if (op.type === 'set-obstacle') {
            return {
              ...op,
              x: tc.bcX === 'periodic' ? wrap01(op.x + dx) : op.x,
              y: tc.bcY === 'periodic' ? wrap01(op.y + dy) : op.y,
            };
          }
          if (op.type === 'stir') {
            const nx0 = tc.bcX === 'periodic' ? wrap01(op.x0 + dx) : op.x0;
            const ny0 = tc.bcY === 'periodic' ? wrap01(op.y0 + dy) : op.y0;
            return {
              ...op,
              x0: nx0,
              y0: ny0,
              x1: nx0 + (op.x1 - op.x0),
              y1: ny0 + (op.y1 - op.y0),
            };
          }
          if (op.type === 'splat-dye') {
            return {
              ...op,
              x: tc.bcX === 'periodic' ? wrap01(op.x + dx) : op.x,
              y: tc.bcY === 'periodic' ? wrap01(op.y + dy) : op.y,
            };
          }
          return op;
        });

        const runQuiescent = async (ops: RecipeOp[]) =>
          page.evaluate(
            async ({ cfgPatch, runOps }) => {
              await window.__marbling!.loadPreset('swirl');
              await window.__marbling!.setConfig({
                simRes: 64,
                bcX: cfgPatch.bcX,
                bcY: cfgPatch.bcY,
                wallSlip: cfgPatch.wallSlip,
                viscosity: 0,
                damping: 1e6,
                inflowSpeed: 0,
              });
              await window.__marbling!.applyOp({ type: 'clear-obstacles' });
              await window.__marbling!.step(1);
              // Uniform background dye so dye equivariance can also be verified
              await window.__marbling!.applyOp({
                type: 'splat-dye',
                x: 0.5,
                y: 0.5,
                radius: 2.0,
                color: [0.15, 0.25, 0.35],
              });
              await window.__marbling!.setConfig({
                damping: 0.02,
                viscosity: cfgPatch.viscosity,
                inflowSpeed: cfgPatch.bcX === 'inflow' ? 0.35 : 0,
              });
              for (const op of runOps) {
                await window.__marbling!.applyOp(op);
              }
              await window.__marbling!.step(10);
              return {
                u: await window.__marbling!.readField('u'),
                v: await window.__marbling!.readField('v'),
                vort: await window.__marbling!.readField('vort'),
                dye: await window.__marbling!.readField('dye'),
              };
            },
            { cfgPatch: tc, runOps: ops },
          );

        const base = await runQuiescent(baseOps);
        const shifted = await runQuiescent(shiftedOps);

        let maxUDiff = 0;
        let maxVDiff = 0;
        let maxVortDiff = 0;
        let maxDyeDiff = 0;
        for (let j = 0; j < n; j++) {
          const js = (j + shiftY) % n;
          for (let i = 0; i < n; i++) {
            const is = (i + shiftX) % n;
            maxUDiff = Math.max(maxUDiff, Math.abs(base.u[j * (n + 1) + i] - shifted.u[js * (n + 1) + is]));
            maxVDiff = Math.max(maxVDiff, Math.abs(base.v[j * n + i] - shifted.v[js * n + is]));
            maxVortDiff = Math.max(maxVortDiff, Math.abs(base.vort[j * n + i] - shifted.vort[js * n + is]));
            for (let c = 0; c < 3; c++) {
              maxDyeDiff = Math.max(
                maxDyeDiff,
                Math.abs(base.dye[(j * n + i) * 4 + c] - shifted.dye[(js * n + is) * 4 + c]),
              );
            }
          }
        }
        const label = `${tc.bcX}/${tc.bcY}/visc=${tc.viscosity}/shift=(${shiftX},${shiftY})`;
        expect(maxUDiff, `${label} maxUDiff`).toBeLessThan(1e-3);
        expect(maxVDiff, `${label} maxVDiff`).toBeLessThan(1e-3);
        expect(maxVortDiff, `${label} maxVortDiff`).toBeLessThan(5e-2);
        expect(maxDyeDiff, `${label} maxDyeDiff`).toBeLessThan(2e-3);
      }

      expect(await page.evaluate(() => window.__marbling!.getErrors())).toEqual([]);
      expect(consoleErrors).toEqual([]);
      expect(pageErrors).toEqual([]);
    } finally {
      await page.close();
    }
  });

  it('preserves 90-degree transpose (X<->Y) and wall-mirror equivariance across BCs, slip modes, viscosity, and obstacles', async () => {
    const { page, consoleErrors, pageErrors } = await harness.openPage('simRes=64&paused=1');
    try {
      const n = 64;
      const runScene = async (cfg: {
        bcX: BoundaryMode;
        bcY: BoundaryMode;
        wallSlip: WallSlipMode;
        viscosity: number;
        inflowSpeed: number;
        ops: RecipeOp[];
      }) =>
        page.evaluate(async (c) => {
          await window.__marbling!.loadPreset('swirl');
          await window.__marbling!.setConfig({
            simRes: 64,
            bcX: c.bcX,
            bcY: c.bcY,
            wallSlip: c.wallSlip,
            viscosity: 0,
            damping: 1e6,
            inflowSpeed: 0,
          });
          await window.__marbling!.applyOp({ type: 'clear-obstacles' });
          await window.__marbling!.step(1);
          await window.__marbling!.applyOp({
            type: 'splat-dye',
            x: 0.5,
            y: 0.5,
            radius: 2.0,
            color: [0.2, 0.25, 0.3],
          });
          await window.__marbling!.setConfig({
            damping: 0.02,
            viscosity: c.viscosity,
            inflowSpeed: c.inflowSpeed,
          });
          for (const op of c.ops) {
            await window.__marbling!.applyOp(op);
          }
          await window.__marbling!.step(10);
          return {
            u: await window.__marbling!.readField('u'),
            v: await window.__marbling!.readField('v'),
            vort: await window.__marbling!.readField('vort'),
            dye: await window.__marbling!.readField('dye'),
          };
        }, cfg);

      // 1. 90-degree transpose equivariance across diverse BC/slip/viscosity/inflow combos
      const transposeCases: Array<{
        bcX: BoundaryMode;
        bcY: BoundaryMode;
        wallSlip: WallSlipMode;
        viscosity: number;
        inflowSpeed: number;
      }> = [
        { bcX: 'walled', bcY: 'periodic', wallSlip: 'no-slip', viscosity: 0.0015, inflowSpeed: 0 },
        { bcX: 'inflow', bcY: 'walled', wallSlip: 'no-slip', viscosity: 0.001, inflowSpeed: 0.4 },
        { bcX: 'inflow', bcY: 'periodic', wallSlip: 'free-slip', viscosity: 0.0005, inflowSpeed: 0.35 },
        { bcX: 'inflow', bcY: 'walled', wallSlip: 'free-slip', viscosity: 0, inflowSpeed: -0.3 },
      ];

      const baseOps: RecipeOp[] = [
        { type: 'set-obstacle', x: 0.34, y: 0.42, radius: 0.075, solid: true },
        { type: 'stir', x0: 0.22, y0: 0.68, x1: 0.44, y1: 0.58, radius: 0.08, strength: 1.6 },
        { type: 'splat-dye', x: 0.62, y: 0.31, x1: 0.74, y1: 0.48, radius: 0.06, color: [0.9, 0.4, 0.2] },
      ];
      const transposedOps: RecipeOp[] = [
        { type: 'set-obstacle', x: 0.42, y: 0.34, radius: 0.075, solid: true },
        { type: 'stir', x0: 0.68, y0: 0.22, x1: 0.58, y1: 0.44, radius: 0.08, strength: 1.6 },
        { type: 'splat-dye', x: 0.31, y: 0.62, x1: 0.48, y1: 0.74, radius: 0.06, color: [0.9, 0.4, 0.2] },
      ];

      for (const tc of transposeCases) {
        const a = await runScene({ ...tc, ops: baseOps });
        const b = await runScene({
          bcX: tc.bcY,
          bcY: tc.bcX,
          wallSlip: tc.wallSlip,
          viscosity: tc.viscosity,
          inflowSpeed: tc.inflowSpeed,
          ops: transposedOps,
        });

        let maxVelDiff = 0;
        let maxVortDiff = 0;
        let maxDyeDiff = 0;
        for (let j = 0; j < n; j++) {
          for (let i = 0; i <= n; i++) {
            maxVelDiff = Math.max(maxVelDiff, Math.abs(a.u[j * (n + 1) + i] - b.v[i * n + j]));
          }
        }
        for (let j = 0; j <= n; j++) {
          for (let i = 0; i < n; i++) {
            maxVelDiff = Math.max(maxVelDiff, Math.abs(a.v[j * n + i] - b.u[i * (n + 1) + j]));
          }
        }
        for (let j = 0; j < n; j++) {
          for (let i = 0; i < n; i++) {
            maxVortDiff = Math.max(maxVortDiff, Math.abs(a.vort[j * n + i] + b.vort[i * n + j]));
            for (let c = 0; c < 3; c++) {
              maxDyeDiff = Math.max(
                maxDyeDiff,
                Math.abs(a.dye[(j * n + i) * 4 + c] - b.dye[(i * n + j) * 4 + c]),
              );
            }
          }
        }
        const label = `transpose ${tc.bcX}/${tc.bcY}/${tc.wallSlip}/visc=${tc.viscosity}/inflow=${tc.inflowSpeed}`;
        expect(maxVelDiff, `${label} vel`).toBeLessThan(1e-3);
        expect(maxVortDiff, `${label} vort`).toBeLessThan(5e-2);
        expect(maxDyeDiff, `${label} dye`).toBeLessThan(2e-3);
      }

      // 2. Top-bottom wall mirror equivariance (y -> 1 - y) on inflow + no-slip walled channel
      const mA = await runScene({
        bcX: 'inflow',
        bcY: 'walled',
        wallSlip: 'no-slip',
        viscosity: 0.0012,
        inflowSpeed: 0.4,
        ops: [
          { type: 'set-obstacle', x: 0.35, y: 0.32, radius: 0.07, solid: true },
          { type: 'stir', x0: 0.25, y0: 0.14, x1: 0.5, y1: 0.24, radius: 0.08, strength: 1.4 },
        ],
      });
      const mB = await runScene({
        bcX: 'inflow',
        bcY: 'walled',
        wallSlip: 'no-slip',
        viscosity: 0.0012,
        inflowSpeed: 0.4,
        ops: [
          { type: 'set-obstacle', x: 0.35, y: 0.68, radius: 0.07, solid: true },
          { type: 'stir', x0: 0.25, y0: 0.86, x1: 0.5, y1: 0.76, radius: 0.08, strength: 1.4 },
        ],
      });
      let maxMirrorU = 0;
      let maxMirrorV = 0;
      let maxMirrorVort = 0;
      for (let j = 0; j < n; j++) {
        const jm = n - 1 - j;
        for (let i = 0; i <= n; i++) {
          maxMirrorU = Math.max(maxMirrorU, Math.abs(mA.u[j * (n + 1) + i] - mB.u[jm * (n + 1) + i]));
        }
        for (let i = 0; i < n; i++) {
          maxMirrorVort = Math.max(maxMirrorVort, Math.abs(mA.vort[j * n + i] + mB.vort[jm * n + i]));
        }
      }
      for (let j = 0; j <= n; j++) {
        const jm = n - j;
        for (let i = 0; i < n; i++) {
          maxMirrorV = Math.max(maxMirrorV, Math.abs(mA.v[j * n + i] + mB.v[jm * n + i]));
        }
      }
      expect(maxMirrorU, 'mirror U').toBeLessThan(1e-3);
      expect(maxMirrorV, 'mirror V').toBeLessThan(1e-3);
      expect(maxMirrorVort, 'mirror vort').toBeLessThan(5e-2);

      expect(await page.evaluate(() => window.__marbling!.getErrors())).toEqual([]);
      expect(consoleErrors).toEqual([]);
      expect(pageErrors).toEqual([]);
    } finally {
      await page.close();
    }
  });

  it('satisfies free-decay energy monotonicity, steady uniform inflow, viscosity dissipation, and dye maximum principle', async () => {
    const { page, consoleErrors, pageErrors } = await harness.openPage('simRes=64&paused=1');
    try {
      // 1. Free-decay kinetic energy monotonicity across closed/periodic BCs, slip modes, viscosity & obstacles
      const decayCases: Array<{
        bcX: BoundaryMode;
        bcY: BoundaryMode;
        wallSlip: WallSlipMode;
        viscosity: number;
        damping: number;
        withObstacle: boolean;
      }> = [
        { bcX: 'periodic', bcY: 'periodic', wallSlip: 'free-slip', viscosity: 0, damping: 0, withObstacle: false },
        { bcX: 'walled', bcY: 'walled', wallSlip: 'free-slip', viscosity: 0, damping: 0, withObstacle: true },
        { bcX: 'walled', bcY: 'walled', wallSlip: 'no-slip', viscosity: 0.002, damping: 0, withObstacle: true },
        { bcX: 'periodic', bcY: 'walled', wallSlip: 'no-slip', viscosity: 0.001, damping: 0.02, withObstacle: false },
      ];

      for (const dc of decayCases) {
        const energies = await page.evaluate(async (c) => {
          await window.__marbling!.loadPreset('swirl');
          await window.__marbling!.setConfig({
            simRes: 64,
            bcX: c.bcX,
            bcY: c.bcY,
            wallSlip: c.wallSlip,
            viscosity: c.viscosity,
            damping: c.damping,
          });
          if (c.withObstacle) {
            await window.__marbling!.applyOp({
              type: 'set-obstacle',
              x: 0.5,
              y: 0.5,
              radius: 0.12,
              solid: true,
            });
          }
          const es: number[] = [(await window.__marbling!.getMetrics()).kineticEnergy];
          for (let k = 0; k < 12; k++) {
            const m = await window.__marbling!.step(1);
            es.push(m.kineticEnergy);
          }
          return es;
        }, dc);

        for (let k = 1; k < energies.length; k++) {
          expect(
            energies[k],
            `${dc.bcX}/${dc.bcY}/${dc.wallSlip}/visc=${dc.viscosity} step ${k} E=${energies[k]} > prev ${energies[k - 1]}`,
          ).toBeLessThanOrEqual(energies[k - 1] + 1e-5);
        }
      }

      // 2. Viscosity and no-slip walls dissipate strictly more energy than inviscid free-slip
      const dissCheck = await page.evaluate(async () => {
        const run = async (wallSlip: WallSlipMode, viscosity: number) => {
          await window.__marbling!.loadPreset('shear-jet');
          await window.__marbling!.setConfig({
            simRes: 64,
            bcX: 'periodic',
            bcY: 'walled',
            wallSlip,
            viscosity,
            damping: 0,
          });
          return (await window.__marbling!.step(20)).kineticEnergy;
        };
        const inviscidFree = await run('free-slip', 0);
        const viscousFree = await run('free-slip', 0.002);
        const viscousNoSlip = await run('no-slip', 0.002);
        return { inviscidFree, viscousFree, viscousNoSlip };
      });
      expect(dissCheck.viscousFree).toBeLessThan(dissCheck.inviscidFree * 0.92);
      expect(dissCheck.viscousNoSlip).toBeLessThan(dissCheck.viscousFree);

      // 3. Steady uniform empty-channel inflow stays strictly uniform and irrotational for + and - speeds
      for (const inflowSpeed of [0.45, -0.35]) {
        const steady = await page.evaluate(async (spd) => {
          await window.__marbling!.loadPreset('channel-obstacle');
          await window.__marbling!.setConfig({
            simRes: 64,
            bcX: 'inflow',
            bcY: 'walled',
            wallSlip: 'free-slip',
            viscosity: 0,
            damping: 0,
            inflowSpeed: spd,
          });
          await window.__marbling!.applyOp({ type: 'clear-obstacles' });
          // Re-initialize uniform velocity without obstacle via loadPreset keeping inflowSpeed then clear?
          // Clearing obstacle leaves the tiny initial wake seed; damp it first, then set uniform inflow by running 40 steps or check after convergence:
          await window.__marbling!.setConfig({ damping: 1e6, inflowSpeed: 0 });
          await window.__marbling!.step(1);
          await window.__marbling!.setConfig({ damping: 0, inflowSpeed: spd });
          // Projection of uniform u_inflow=spd into empty channel immediately creates exact uniform (spd, 0)
          const m = await window.__marbling!.step(15);
          const u = await window.__marbling!.readField('u');
          const v = await window.__marbling!.readField('v');
          const vort = await window.__marbling!.readField('vort');
          return {
            m,
            maxUErr: Math.max(...u.map((val) => Math.abs(val - spd))),
            maxV: Math.max(...v.map(Math.abs)),
            maxVort: Math.max(...vort.map(Math.abs)),
          };
        }, inflowSpeed);

        expect(steady.m.nanCount, `steady inflow ${inflowSpeed}`).toBe(0);
        expect(steady.maxUErr, `steady inflow ${inflowSpeed} u err`).toBeLessThan(1e-4);
        expect(steady.maxV, `steady inflow ${inflowSpeed} maxV`).toBeLessThan(1e-4);
        expect(steady.maxVort, `steady inflow ${inflowSpeed} maxVort`).toBeLessThan(1e-3);
      }

      // 4. Discrete maximum principle for dye advection (no overshoots/undershoots outside initial color range)
      const dyeBounds = await page.evaluate(async () => {
        await window.__marbling!.loadPreset('swirl');
        await window.__marbling!.setConfig({ simRes: 64, bcX: 'walled', bcY: 'walled', viscosity: 0.0005 });
        await window.__marbling!.applyOp({
          type: 'splat-dye',
          x: 0.5,
          y: 0.5,
          radius: 2.0,
          color: [0.2, 0.3, 0.4],
        });
        await window.__marbling!.applyOp({
          type: 'set-obstacle',
          x: 0.5,
          y: 0.5,
          radius: 0.1,
          solid: true,
        });
        await window.__marbling!.applyOp({
          type: 'splat-dye',
          x: 0.25,
          y: 0.5,
          radius: 0.12,
          color: [0.8, 0.7, 0.6],
        });
        await window.__marbling!.applyOp({
          type: 'stir',
          x0: 0.15,
          y0: 0.4,
          x1: 0.85,
          y1: 0.6,
          radius: 0.1,
          strength: 2.2,
        });
        await window.__marbling!.step(20);
        const dye = await window.__marbling!.readField('dye');
        const solid = await window.__marbling!.readField('solid');
        let minR = Infinity,
          maxR = -Infinity;
        let minG = Infinity,
          maxG = -Infinity;
        let minB = Infinity,
          maxB = -Infinity;
        for (let idx = 0; idx < 64 * 64; idx++) {
          if (solid[idx] > 0.5) continue;
          minR = Math.min(minR, dye[idx * 4]);
          maxR = Math.max(maxR, dye[idx * 4]);
          minG = Math.min(minG, dye[idx * 4 + 1]);
          maxG = Math.max(maxG, dye[idx * 4 + 1]);
          minB = Math.min(minB, dye[idx * 4 + 2]);
          maxB = Math.max(maxB, dye[idx * 4 + 2]);
        }
        return { minR, maxR, minG, maxG, minB, maxB };
      });
      expect(dyeBounds.minR).toBeGreaterThanOrEqual(0.2 - 1e-4);
      expect(dyeBounds.maxR).toBeLessThanOrEqual(0.8 + 1e-4);
      expect(dyeBounds.minG).toBeGreaterThanOrEqual(0.3 - 1e-4);
      expect(dyeBounds.maxG).toBeLessThanOrEqual(0.7 + 1e-4);
      expect(dyeBounds.minB).toBeGreaterThanOrEqual(0.4 - 1e-4);
      expect(dyeBounds.maxB).toBeLessThanOrEqual(0.6 + 1e-4);

      expect(await page.evaluate(() => window.__marbling!.getErrors())).toEqual([]);
      expect(consoleErrors).toEqual([]);
      expect(pageErrors).toEqual([]);
    } finally {
      await page.close();
    }
  });

  it('survives seeded randomized config/BC/obstacle/stroke fuzzing with exact face constraints and divergence bounds', async () => {
    const { page, consoleErrors, pageErrors } = await harness.openPage('simRes=64&paused=1');
    try {
      const rng = new SeededRng(987654321);
      const rand = () => rng.next();
      const bcs: BoundaryMode[] = ['periodic', 'walled', 'inflow'];
      const slips: WallSlipMode[] = ['free-slip', 'no-slip'];
      const viscs = [0, 0.0003, 0.002, 0.008];
      const damps = [0, 0.02, 0.15];
      const inflows = [-0.4, 0, 0.35, 0.7];
      const dts = [1 / 120, 1 / 60, 1 / 30];
      const presets: PresetName[] = ['swirl', 'vortex-pair', 'shear-jet', 'channel-obstacle'];
      const pick = <T>(arr: readonly T[]): T => arr[Math.floor(rand() * arr.length)];

      for (let trial = 0; trial < 14; trial++) {
        const bcX = pick(bcs);
        const bcY = pick(bcs);
        const wallSlip = pick(slips);
        const viscosity = pick(viscs);
        const damping = pick(damps);
        const inflowSpeed = pick(inflows);
        const dt = pick(dts);
        const preset = pick(presets);

        const ops: RecipeOp[] = [];
        // Adversarial obstacles: edge-touching, corner-touching, interior, and carving back out
        const obsCount = 1 + Math.floor(rand() * 3);
        for (let o = 0; o < obsCount; o++) {
          const edgePick = rand();
          const x = edgePick < 0.2 ? 0.01 : edgePick < 0.4 ? 0.99 : rand();
          const y = edgePick < 0.1 ? 0.01 : edgePick < 0.3 ? 0.99 : rand();
          ops.push({
            type: 'set-obstacle',
            x,
            y,
            x1: rand() < 0.4 ? Math.min(1, Math.max(0, x + (rand() - 0.5) * 0.4)) : undefined,
            y1: rand() < 0.4 ? Math.min(1, Math.max(0, y + (rand() - 0.5) * 0.4)) : undefined,
            radius: 0.03 + rand() * 0.09,
            solid: o === obsCount - 1 && rand() < 0.25 ? false : true,
          });
        }
        // Random stirs (including zero-length and cross-seam segments)
        const stirCount = 1 + Math.floor(rand() * 3);
        for (let s = 0; s < stirCount; s++) {
          const x0 = rand();
          const y0 = rand();
          const zeroLen = rand() < 0.15;
          ops.push({
            type: 'stir',
            x0,
            y0,
            x1: zeroLen ? x0 : x0 + (rand() - 0.5) * 0.6,
            y1: zeroLen ? y0 : y0 + (rand() - 0.5) * 0.6,
            radius: 0.03 + rand() * 0.1,
            strength: 0.5 + rand() * 2.5,
          });
        }
        ops.push({
          type: 'splat-dye',
          x: rand(),
          y: rand(),
          radius: 0.04 + rand() * 0.08,
          color: [rand(), rand(), rand()],
        });

        const res = await page.evaluate(
          async ({ p, cfgPatch, runOps }) => {
            await window.__marbling!.loadPreset(p);
            await window.__marbling!.setConfig(cfgPatch);
            for (const op of runOps) {
              await window.__marbling!.applyOp(op);
            }
            const m = await window.__marbling!.step(10);
            const n = m.simRes;
            const u = await window.__marbling!.readField('u');
            const v = await window.__marbling!.readField('v');
            const solid = await window.__marbling!.readField('solid');

            let maxSolidFaceVel = 0;
            let maxWallVel = 0;
            let maxPeriodicSeamDiff = 0;

            for (let j = 0; j < n; j++) {
              // Check u faces
              if (cfgPatch.bcX === 'walled') {
                maxWallVel = Math.max(maxWallVel, Math.abs(u[j * (n + 1)]), Math.abs(u[j * (n + 1) + n]));
              } else if (cfgPatch.bcX === 'periodic') {
                maxPeriodicSeamDiff = Math.max(
                  maxPeriodicSeamDiff,
                  Math.abs(u[j * (n + 1)] - u[j * (n + 1) + n]),
                );
              }
              for (let i = 0; i <= n; i++) {
                const leftSolid =
                  i > 0
                    ? solid[j * n + (i - 1)] > 0.5
                    : cfgPatch.bcX === 'periodic' && solid[j * n + (n - 1)] > 0.5;
                const rightSolid =
                  i < n
                    ? solid[j * n + i] > 0.5
                    : cfgPatch.bcX === 'periodic' && solid[j * n] > 0.5;
                if (leftSolid || rightSolid) {
                  maxSolidFaceVel = Math.max(maxSolidFaceVel, Math.abs(u[j * (n + 1) + i]));
                }
              }
            }

            for (let i = 0; i < n; i++) {
              // Check v faces
              if (cfgPatch.bcY === 'walled') {
                maxWallVel = Math.max(maxWallVel, Math.abs(v[i]), Math.abs(v[n * n + i]));
              } else if (cfgPatch.bcY === 'periodic') {
                maxPeriodicSeamDiff = Math.max(maxPeriodicSeamDiff, Math.abs(v[i] - v[n * n + i]));
              }
              for (let j = 0; j <= n; j++) {
                const downSolid =
                  j > 0
                    ? solid[(j - 1) * n + i] > 0.5
                    : cfgPatch.bcY === 'periodic' && solid[(n - 1) * n + i] > 0.5;
                const upSolid =
                  j < n
                    ? solid[j * n + i] > 0.5
                    : cfgPatch.bcY === 'periodic' && solid[i] > 0.5;
                if (downSolid || upSolid) {
                  maxSolidFaceVel = Math.max(maxSolidFaceVel, Math.abs(v[j * n + i]));
                }
              }
            }

            return { m, maxSolidFaceVel, maxWallVel, maxPeriodicSeamDiff };
          },
          {
            p: preset,
            cfgPatch: { simRes: 64 as const, bcX, bcY, wallSlip, viscosity, damping, inflowSpeed, dt },
            runOps: ops,
          },
        );

        const tag = `trial#${trial} ${preset} ${bcX}/${bcY} ${wallSlip} visc=${viscosity} damp=${damping} inflow=${inflowSpeed} dt=${dt.toFixed(4)}`;
        expect(res.m.nanCount, `${tag} nanCount`).toBe(0);
        expect(res.m.maxSpeed, `${tag} maxSpeed`).toBeLessThan(25);
        expect(
          res.m.maxCellDivergence / Math.max(1, res.m.maxSpeed),
          `${tag} normalized cell div`,
        ).toBeLessThan(5e-6);
        expect(res.maxSolidFaceVel, `${tag} solid face vel`).toBe(0);
        expect(res.maxWallVel, `${tag} wall normal vel`).toBe(0);
        expect(res.maxPeriodicSeamDiff, `${tag} periodic seam diff`).toBeLessThan(1e-6);
      }

      expect(await page.evaluate(() => window.__marbling!.getErrors())).toEqual([]);
      expect(consoleErrors).toEqual([]);
      expect(pageErrors).toEqual([]);
    } finally {
      await page.close();
    }
  });
});
