import { describe, expect, it } from 'vitest';
import { SeededRng } from '../sim/prng';

describe('SeededRng', () => {
  it('produces identical sequences for the same seed', () => {
    const a = new SeededRng(1337);
    const b = new SeededRng(1337);
    const seqA = Array.from({ length: 20 }, () => a.next());
    const seqB = Array.from({ length: 20 }, () => b.next());
    expect(seqA).toEqual(seqB);
  });

  it('produces distinct sequences for different seeds', () => {
    const a = new SeededRng(1);
    const b = new SeededRng(2);
    expect(a.next()).not.toBe(b.next());
  });

  it('stays within [0, 1) and respects range/int bounds', () => {
    const rng = new SeededRng(42);
    for (let i = 0; i < 500; i++) {
      const v = rng.next();
      expect(v).toBeGreaterThanOrEqual(0);
      expect(v).toBeLessThan(1);

      const r = rng.range(-3, 5);
      expect(r).toBeGreaterThanOrEqual(-3);
      expect(r).toBeLessThan(5);

      const k = rng.int(2, 7);
      expect(Number.isInteger(k)).toBe(true);
      expect(k).toBeGreaterThanOrEqual(2);
      expect(k).toBeLessThanOrEqual(7);
    }
  });

  it('resets deterministically on reseed', () => {
    const rng = new SeededRng(99);
    const first = [rng.next(), rng.next(), rng.next()];
    rng.reseed(99);
    const second = [rng.next(), rng.next(), rng.next()];
    expect(second).toEqual(first);
  });
});
