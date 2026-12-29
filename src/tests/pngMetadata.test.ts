import { describe, expect, it } from 'vitest';
import {
  bytesToDataUrl,
  crc32,
  dataUrlToBytes,
  dpiToPixelsPerMeter,
  injectPngDpi,
  readPngDpi,
} from '../sim/pngMetadata';

/** Minimal valid 1×1 transparent RGBA PNG (67 bytes). */
const MINIMAL_PNG_BASE64 =
  'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==';
const MINIMAL_PNG_DATA_URL = `data:image/png;base64,${MINIMAL_PNG_BASE64}`;

describe('PNG High-DPI pHYs metadata encoder', () => {
  it('computes standard IEEE 802.3 CRC32 accurately', () => {
    const testBytes = new TextEncoder().encode('123456789');
    expect(crc32(testBytes)).toBe(0xcbf43926);
  });

  it('injects and reads back pHYs DPI metadata across standard print DPIs', () => {
    const raw = dataUrlToBytes(MINIMAL_PNG_DATA_URL);
    expect(readPngDpi(raw)).toBeNull();

    for (const dpi of [72, 150, 300, 600]) {
      const withDpi = injectPngDpi(raw, dpi);
      expect(Array.from(withDpi.slice(0, 8))).toEqual([137, 80, 78, 71, 13, 10, 26, 10]);
      expect(withDpi.length).toBe(raw.length + 21);

      const decoded = readPngDpi(withDpi);
      expect(decoded).not.toBeNull();
      expect(decoded!.unit).toBe(1);
      expect(decoded!.ppmX).toBe(dpiToPixelsPerMeter(dpi));
      expect(decoded!.ppmY).toBe(dpiToPixelsPerMeter(dpi));
      expect(Math.abs(decoded!.dpiX - dpi)).toBeLessThan(0.05);
      expect(Math.abs(decoded!.dpiY - dpi)).toBeLessThan(0.05);

      const replaced = injectPngDpi(withDpi, 150);
      expect(replaced.length).toBe(raw.length + 21);
      expect(Math.abs(readPngDpi(replaced)!.dpiX - 150)).toBeLessThan(0.05);
    }
  });

  it('round-trips data URLs and rejects corrupt CRC, truncated/oversized chunks, missing IEND, and DPI overflow', () => {
    const bytes = dataUrlToBytes(MINIMAL_PNG_DATA_URL);
    const reencoded = bytesToDataUrl(bytes, 'image/png');
    expect(reencoded).toBe(MINIMAL_PNG_DATA_URL);

    // Corrupt pHYs CRC must throw on read
    const withDpi = injectPngDpi(bytes, 300);
    const corrupt = new Uint8Array(withDpi);
    // IHDR is 25 bytes (8..33), pHYs is 21 bytes (33..54), last byte of pHYs CRC is index 53
    corrupt[53] ^= 0xff;
    expect(() => readPngDpi(corrupt)).toThrow(/CRC/i);

    // Truncated trailing IEND chunk must throw
    const truncatedIend = bytes.slice(0, bytes.length - 7);
    expect(() => injectPngDpi(truncatedIend, 300)).toThrow();

    // Missing IEND completely must throw
    const noIend = bytes.slice(0, bytes.length - 12);
    expect(() => injectPngDpi(noIend, 300)).toThrow(/IEND/i);

    // Oversized 0xffffffff chunk length must throw (not overflow)
    const hugeChunk = new Uint8Array(bytes);
    hugeChunk[33] = 0xff;
    hugeChunk[34] = 0xff;
    hugeChunk[35] = 0xff;
    hugeChunk[36] = 0xff;
    expect(() => injectPngDpi(hugeChunk, 300)).toThrow();

    // DPI overflow beyond 31-bit PNG pixels-per-meter limit
    expect(() => injectPngDpi(bytes, 1e9)).toThrow();
    expect(() => injectPngDpi(new Uint8Array([1, 2, 3, 4]), 300)).toThrow();
    expect(() => injectPngDpi(bytes, 0)).toThrow();
    expect(() => injectPngDpi(bytes, NaN)).toThrow();

    // Non-base64 data URL rejected
    expect(() => dataUrlToBytes('data:text/plain,hello')).toThrow(/base64/i);
  });
});
