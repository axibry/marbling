import { describe, expect, it } from 'vitest';
import { parseUrlState } from '../sim/urlParams';
import { boundaryModeToInt, hexToRgbNormalized, viewModeToInt } from '../sim/types';

describe('parseUrlState', () => {
  it('parses valid query parameters for agent deep-linking', () => {
    const parsed = parseUrlState(
      '?preset=channel-obstacle&simRes=512&bcX=inflow&bcY=walled&seed=123&steps=80&view=vorticity&paused=1&tiled=true&damping=0.05&viscosity=0.001&mgpcgIters=6',
    );
    expect(parsed.configPatch).toEqual({
      preset: 'channel-obstacle',
      simRes: 512,
      seed: 123,
      viewMode: 'vorticity',
      tiledPreview: true,
      damping: 0.05,
      viscosity: 0.001,
      mgpcgIters: 6,
    });
    expect(parsed.bcOverride).toEqual({ bcX: 'inflow', bcY: 'walled' });
    expect(parsed.steps).toBe(80);
    expect(parsed.paused).toBe(true);
  });

  it('parses Milestone 2 flow-map, inkRes, buoyancy, displacement view, and Rayleigh-Taylor params', () => {
    const parsed = parseUrlState(
      '?preset=rayleigh-taylor&simRes=128&inkRes=1024&advection=lfm&lfmWindow=12&reinitThreshold=0.75&localReinit=0&buoyancy=2.4&view=displacement',
    );
    expect(parsed.configPatch).toEqual({
      preset: 'rayleigh-taylor',
      simRes: 128,
      inkRes: 1024,
      advectionMode: 'lfm',
      lfmWindow: 12,
      reinitThreshold: 0.75,
      localReinit: false,
      buoyancy: 2.4,
      viewMode: 'displacement',
    });
  });

  it('accepts high reinitThreshold and negative buoyancy consistently with validateConfigPatch', () => {
    const parsed = parseUrlState('?reinitThreshold=100&buoyancy=-1.5');
    expect(parsed.configPatch).toEqual({
      reinitThreshold: 100,
      buoyancy: -1.5,
    });
  });

  it('parses Milestone 3 stone preset, optical mode, thickness view, drop physics, and palette params', () => {
    const parsed = parseUrlState(
      '?preset=stone&optical=turbulent&view=thickness&dropMode=analytic&numDrops=64&dropRadius=0.07&dropThickness=0.8&dropSurfactant=1.4&surfacePressure=1.5&numColors=6&paperColor=f8f4ec',
    );
    expect(parsed.configPatch).toEqual({
      preset: 'stone',
      opticalMode: 'turbulent',
      viewMode: 'thickness',
      dropMode: 'analytic',
      numDrops: 64,
      dropRadius: 0.07,
      dropThickness: 0.8,
      dropSurfactant: 1.4,
      surfacePressure: 1.5,
      numColors: 6,
      paperColor: '#f8f4ec',
    });
  });

  it('parses Milestone 4 combing, curl-noise, and export DPI params', () => {
    const parsed = parseUrlState(
      '?combMode=hybrid&combPattern=birdwing2way&combTines=10&combSpacing=0.05&combTineRadius=0.015&combTineWidthScale=1.25&combWakeStrength=1.5&curlNoiseScale=6&curlNoiseStrength=1.1&exportDpi=600',
    );
    expect(parsed.configPatch).toEqual({
      combMode: 'hybrid',
      combPattern: 'birdwing2way',
      combTines: 10,
      combSpacing: 0.05,
      combTineRadius: 0.015,
      combTineWidthScale: 1.25,
      combWakeStrength: 1.5,
      curlNoiseScale: 6,
      curlNoiseStrength: 1.1,
      exportDpi: 600,
    });
  });

  it('parses Milestone 5 workflow, zonal shear jet, variable viscosity, ink diffusion, and obstacleAspect params', () => {
    const parsed = parseUrlState(
      '?workflow=jovian-bands&shearJetStrength=0.9&shearJetBands=3&thicknessViscosity=0.0015&inkDiffusion=0.0002&obstacleAspect=0.35',
    );
    expect(parsed.workflow).toBe('jovian-bands');
    expect(parsed.configPatch).toEqual({
      shearJetStrength: 0.9,
      shearJetBands: 3,
      thicknessViscosity: 0.0015,
      inkDiffusion: 0.0002,
      obstacleAspect: 0.35,
    });
  });

  it('parses Milestone 6 alternative combing tiling params', () => {
    expect(parseUrlState('?combPattern=hyperbolic').configPatch).toEqual({
      combPattern: 'hyperbolic',
    });
    expect(parseUrlState('?combPattern=truchet').configPatch).toEqual({
      combPattern: 'truchet',
    });
    expect(parseUrlState('?combPattern=hexagonal').configPatch).toEqual({
      combPattern: 'hexagonal',
    });
  });

  it('ignores invalid or out-of-range parameters safely', () => {
    const parsed = parseUrlState(
      '?preset=bogus&workflow=bogus&simRes=300&inkRes=999&advection=bogus&lfmWindow=99&reinitThreshold=-1&buoyancy=NaN&optical=bogus&dropMode=bogus&numDrops=0&paperColor=xyz&combMode=bogus&combPattern=bogus&combTines=0&curlNoiseScale=0&exportDpi=5&shearJetStrength=-1&shearJetBands=0&thicknessViscosity=-1&inkDiffusion=-1&obstacleAspect=0.01&bcX=nope&steps=-5&dt=99&view=nope',
    );
    expect(parsed.workflow).toBeUndefined();
    expect(parsed.configPatch).toEqual({});
    expect(parsed.bcOverride).toEqual({});
    expect(parsed.steps).toBe(0);
    expect(parsed.paused).toBe(false);
  });
});

describe('types helpers', () => {
  it('maps boundary and view enums consistently with WGSL constants', () => {
    expect(boundaryModeToInt('periodic')).toBe(0);
    expect(boundaryModeToInt('walled')).toBe(1);
    expect(boundaryModeToInt('inflow')).toBe(2);

    expect(viewModeToInt('dye')).toBe(0);
    expect(viewModeToInt('velocity')).toBe(1);
    expect(viewModeToInt('vorticity')).toBe(2);
    expect(viewModeToInt('pressure')).toBe(3);
    expect(viewModeToInt('divergence')).toBe(4);
    expect(viewModeToInt('displacement')).toBe(5);
    expect(viewModeToInt('thickness')).toBe(6);
  });

  it('converts 3-digit and 6-digit hex colors', () => {
    expect(hexToRgbNormalized('#ff0080')[0]).toBeCloseTo(1, 5);
    expect(hexToRgbNormalized('#ff0080')[1]).toBeCloseTo(0, 5);
    expect(hexToRgbNormalized('#ff0080')[2]).toBeCloseTo(128 / 255, 5);
    expect(hexToRgbNormalized('#0f0')).toEqual([0, 1, 0]);
  });
});
