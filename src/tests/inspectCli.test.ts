import { describe, expect, it } from 'vitest';
import { parseCli } from '../../scripts/inspect';
import { computeViscositySorParams, defaultMaxDivergenceLimit } from '../sim/types';

describe('inspect CLI argument validation & solver helper scaling', () => {
  it('parses valid flags cleanly', () => {
    const cli = parseCli([
      '--preset',
      'channel-obstacle',
      '--simRes',
      '128',
      '--bcX',
      'inflow',
      '--bcY',
      'walled',
      '--steps',
      '40',
      '--seed',
      '7',
      '--views',
      'dye,vorticity,divergence',
      '--tiled',
      '--maxDiv',
      '0.001',
      '--size',
      '256',
    ]);
    expect(cli.preset).toBe('channel-obstacle');
    expect(cli.simRes).toBe(128);
    expect(cli.bcX).toBe('inflow');
    expect(cli.bcY).toBe('walled');
    expect(cli.steps).toBe(40);
    expect(cli.seed).toBe(7);
    expect(cli.views).toEqual(['dye', 'vorticity', 'divergence']);
    expect(cli.tiled).toBe(true);
    expect(cli.maxDiv).toBe(0.001);
    expect(cli.size).toBe(256);
  });

  it('parses Milestone 2 flow-map, inkRes, buoyancy, and displacement view flags', () => {
    const cli = parseCli([
      '--preset',
      'rayleigh-taylor',
      '--simRes',
      '128',
      '--inkRes',
      '1024',
      '--advection',
      'lfm',
      '--lfmWindow',
      '12',
      '--reinitThreshold',
      '0.4',
      '--localReinit',
      '0',
      '--buoyancy',
      '2.5',
      '--views',
      'dye,displacement,vorticity',
    ]);
    expect(cli.preset).toBe('rayleigh-taylor');
    expect(cli.simRes).toBe(128);
    expect(cli.inkRes).toBe(1024);
    expect(cli.advection).toBe('lfm');
    expect(cli.lfmWindow).toBe(12);
    expect(cli.reinitThreshold).toBe(0.4);
    expect(cli.localReinit).toBe(false);
    expect(cli.buoyancy).toBe(2.5);
    expect(cli.views).toEqual(['dye', 'displacement', 'vorticity']);
  });

  it('parses Milestone 3 stone preset, optical mode, drop flags, and thickness view', () => {
    const cli = parseCli([
      '--preset',
      'stone',
      '--optical',
      'turbulent',
      '--dropMode',
      'analytic',
      '--numDrops',
      '64',
      '--dropRadius',
      '0.07',
      '--surfacePressure',
      '1.2',
      '--views',
      'dye,thickness',
    ]);
    expect(cli.preset).toBe('stone');
    expect(cli.optical).toBe('turbulent');
    expect(cli.dropMode).toBe('analytic');
    expect(cli.numDrops).toBe(64);
    expect(cli.dropRadius).toBe(0.07);
    expect(cli.surfacePressure).toBe(1.2);
    expect(cli.views).toEqual(['dye', 'thickness']);
  });

  it('parses Milestone 4 combing and curl-noise flags', () => {
    const cli = parseCli([
      '--preset',
      'stone',
      '--combMode',
      'hybrid',
      '--combPattern',
      'bouquet2way',
      '--curlNoise',
      '1.2',
    ]);
    expect(cli.combMode).toBe('hybrid');
    expect(cli.combPattern).toBe('bouquet2way');
    expect(cli.curlNoise).toBe(1.2);
  });

  it('parses Milestone 5 workflow and turbulence flags', () => {
    const cli = parseCli([
      '--workflow',
      'von-karman-vortex-street',
      '--shearJetStrength',
      '0.8',
      '--shearJetBands',
      '3',
      '--thicknessViscosity',
      '0.001',
      '--inkDiffusion',
      '0.0001',
    ]);
    expect(cli.workflow).toBe('von-karman-vortex-street');
    expect(cli.presetExplicit).toBe(false);
    expect(cli.shearJetStrength).toBe(0.8);
    expect(cli.shearJetBands).toBe(3);
    expect(cli.thicknessViscosity).toBe(0.001);
    expect(cli.inkDiffusion).toBe(0.0001);

    const cliWithPreset = parseCli(['--preset', 'swirl']);
    expect(cliWithPreset.presetExplicit).toBe(true);
  });

  it('parses Milestone 6 alternative combing tiling CLI flags', () => {
    expect(parseCli(['--combPattern', 'truchet']).combPattern).toBe('truchet');
    expect(parseCli(['--combPattern', 'hexagonal']).combPattern).toBe('hexagonal');
    expect(parseCli(['--combPattern', 'hyperbolic']).combPattern).toBe('hyperbolic');
  });

  it('rejects invalid presets, resolutions, boundaries, views, M2/M3/M4/M5 flags, and unknown flags', () => {
    expect(() => parseCli(['--preset', 'bogus'])).toThrow(/Invalid --preset/);
    expect(() => parseCli(['--workflow', 'bogus'])).toThrow(/Invalid --workflow/);
    expect(() => parseCli(['--shearJetStrength', '-1'])).toThrow(/Invalid --shearJetStrength/);
    expect(() => parseCli(['--shearJetBands', '0'])).toThrow(/Invalid --shearJetBands/);
    expect(() => parseCli(['--thicknessViscosity', '-0.1'])).toThrow(/Invalid --thicknessViscosity/);
    expect(() => parseCli(['--inkDiffusion', '-0.1'])).toThrow(/Invalid --inkDiffusion/);
    expect(() => parseCli(['--simRes', '300'])).toThrow(/Invalid --simRes/);
    expect(() => parseCli(['--inkRes', '300'])).toThrow(/Invalid --inkRes/);
    expect(() => parseCli(['--advection', 'bogus'])).toThrow(/Invalid --advection/);
    expect(() => parseCli(['--lfmWindow', '0'])).toThrow(/Invalid --lfmWindow/);
    expect(() => parseCli(['--reinitThreshold', '0'])).toThrow(/Invalid --reinitThreshold/);
    expect(() => parseCli(['--localReinit', 'maybe'])).toThrow(/Invalid --localReinit/);
    expect(() => parseCli(['--buoyancy', 'abc'])).toThrow(/Invalid --buoyancy/);
    expect(() => parseCli(['--optical', 'bogus'])).toThrow(/Invalid --optical/);
    expect(() => parseCli(['--dropMode', 'bogus'])).toThrow(/Invalid --dropMode/);
    expect(() => parseCli(['--numDrops', '0'])).toThrow(/Invalid --numDrops/);
    expect(() => parseCli(['--dropRadius', '0'])).toThrow(/Invalid --dropRadius/);
    expect(() => parseCli(['--surfacePressure', '-1'])).toThrow(/Invalid --surfacePressure/);
    expect(() => parseCli(['--combMode', 'bogus'])).toThrow(/Invalid --combMode/);
    expect(() => parseCli(['--combPattern', 'bogus'])).toThrow(/Invalid --combPattern/);
    expect(() => parseCli(['--curlNoise', '-1'])).toThrow(/Invalid --curlNoise/);
    expect(() => parseCli(['--bcX', 'open'])).toThrow(/Invalid --bcX/);
    expect(() => parseCli(['--bcY', 'open'])).toThrow(/Invalid --bcY/);
    expect(() => parseCli(['--views', 'dye,bogus'])).toThrow(/Invalid view/);
    expect(() => parseCli(['--steps', '-5'])).toThrow(/Invalid --steps/);
    expect(() => parseCli(['--maxDiv', '0'])).toThrow(/Invalid --maxDiv/);
    expect(() => parseCli(['--unknownFlag'])).toThrow(/Unknown CLI flag/);
    expect(() => parseCli(['--preset'])).toThrow(/Missing value/);
  });

  it('scales defaultMaxDivergenceLimit quadratically with resolution and linearly with speed above 1', () => {
    expect(defaultMaxDivergenceLimit(64, 0.5)).toBe(1e-4);
    expect(defaultMaxDivergenceLimit(128, 1.0)).toBeCloseTo(128 * 128 * 1.5e-8, 9);
    expect(defaultMaxDivergenceLimit(256, 1.0)).toBeCloseTo(256 * 256 * 1.5e-8, 9);
    expect(defaultMaxDivergenceLimit(256, 2.5)).toBeCloseTo(256 * 256 * 1.5e-8 * 2.5, 9);
    expect(defaultMaxDivergenceLimit(256, 1.0)).toBeGreaterThan(6e-4);
  });

  it('computes adaptive Red-Black SOR viscosity params delivering >95% effective viscosity across 64..512', () => {
    const nu = 0.01;
    const dt = 1 / 60;
    for (const n of [64, 128, 256, 512]) {
      const alpha = nu * dt * n * n;
      const { omega, iters } = computeViscositySorParams(alpha);
      expect(omega).toBeGreaterThanOrEqual(1.0);
      expect(omega).toBeLessThan(2.0);
      const c = Math.cos((2 * Math.PI) / n);
      const exactFactor = 1 / (1 + 4 * alpha * (1 - c));
      let uR = 1.0;
      let uB = 1.0;
      for (let it = 0; it < iters; it++) {
        uR += omega * ((1.0 + 4 * alpha * c * uB) / (1 + 4 * alpha) - uR);
        uB += omega * ((1.0 + 4 * alpha * c * uR) / (1 + 4 * alpha) - uB);
      }
      const actualFactor = 0.5 * (uR + uB);
      const effNuRatio = Math.log(actualFactor) / Math.log(exactFactor);
      expect(effNuRatio, `n=${n}`).toBeGreaterThan(0.95);
      expect(effNuRatio, `n=${n}`).toBeLessThan(1.02);
    }
  });
});
