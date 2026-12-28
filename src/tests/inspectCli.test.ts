import { describe, expect, it } from 'vitest';
import { parseCli } from '../../scripts/inspect';

describe('inspect CLI argument validation', () => {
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

  it('rejects invalid presets, resolutions, boundaries, views, and unknown flags', () => {
    expect(() => parseCli(['--preset', 'bogus'])).toThrow(/Invalid --preset/);
    expect(() => parseCli(['--simRes', '300'])).toThrow(/Invalid --simRes/);
    expect(() => parseCli(['--bcX', 'open'])).toThrow(/Invalid --bcX/);
    expect(() => parseCli(['--bcY', 'open'])).toThrow(/Invalid --bcY/);
    expect(() => parseCli(['--views', 'dye,bogus'])).toThrow(/Invalid view/);
    expect(() => parseCli(['--steps', '-5'])).toThrow(/Invalid --steps/);
    expect(() => parseCli(['--maxDiv', '0'])).toThrow(/Invalid --maxDiv/);
    expect(() => parseCli(['--unknownFlag'])).toThrow(/Unknown CLI flag/);
    expect(() => parseCli(['--preset'])).toThrow(/Missing value/);
  });
});
