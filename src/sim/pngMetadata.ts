/**
 * Pure PNG binary metadata utilities for High-DPI print export (`pHYs` chunk injection).
 * Zero DOM or Node-only dependencies — operates directly on `Uint8Array`.
 */

const PNG_SIGNATURE = new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]);
const METERS_PER_INCH = 0.0254;
/** PNG specification limits 4-byte unsigned integers to 2^31 - 1. */
const MAX_PNG_UINT31 = 0x7fffffff;

const CRC32_TABLE = (() => {
  const table = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) {
      c = (c & 1) !== 0 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    }
    table[n] = c >>> 0;
  }
  return table;
})();

/** Standard IEEE 802.3 CRC32 (matches PNG chunk CRC specification). */
export function crc32(bytes: Uint8Array, start = 0, end = bytes.length): number {
  let c = 0xffffffff;
  for (let i = start; i < end; i++) {
    c = CRC32_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  }
  return (c ^ 0xffffffff) >>> 0;
}

export function dpiToPixelsPerMeter(dpi: number): number {
  if (!Number.isFinite(dpi) || dpi <= 0) {
    throw new Error(`Invalid DPI "${dpi}". Expected a positive finite number.`);
  }
  const ppm = Math.round(dpi / METERS_PER_INCH);
  if (!Number.isFinite(ppm) || ppm < 1 || ppm > MAX_PNG_UINT31) {
    throw new Error(`DPI "${dpi}" exceeds PNG pHYs 31-bit pixels-per-meter range.`);
  }
  return ppm;
}

function hasPngSignature(bytes: Uint8Array): boolean {
  if (bytes.length < 33) return false;
  for (let i = 0; i < 8; i++) {
    if (bytes[i] !== PNG_SIGNATURE[i]) return false;
  }
  return true;
}

function readUint32BE(bytes: Uint8Array, offset: number): number {
  return (
    ((bytes[offset] << 24) |
      (bytes[offset + 1] << 16) |
      (bytes[offset + 2] << 8) |
      bytes[offset + 3]) >>>
    0
  );
}

function writeUint32BE(bytes: Uint8Array, offset: number, value: number): void {
  bytes[offset] = (value >>> 24) & 0xff;
  bytes[offset + 1] = (value >>> 16) & 0xff;
  bytes[offset + 2] = (value >>> 8) & 0xff;
  bytes[offset + 3] = value & 0xff;
}

function chunkTypeString(bytes: Uint8Array, offset: number): string {
  return String.fromCharCode(
    bytes[offset],
    bytes[offset + 1],
    bytes[offset + 2],
    bytes[offset + 3],
  );
}

/** Builds a complete 21-byte PNG `pHYs` chunk for the given DPI (unit = 1, meters). */
function buildPhysChunk(dpi: number): Uint8Array {
  const ppm = dpiToPixelsPerMeter(dpi);
  const chunk = new Uint8Array(21);
  writeUint32BE(chunk, 0, 9);
  chunk[4] = 0x70; // 'p'
  chunk[5] = 0x48; // 'H'
  chunk[6] = 0x59; // 'Y'
  chunk[7] = 0x73; // 's'
  writeUint32BE(chunk, 8, ppm);
  writeUint32BE(chunk, 12, ppm);
  chunk[16] = 1; // unit = meters
  const crc = crc32(chunk, 4, 17);
  writeUint32BE(chunk, 17, crc);
  return chunk;
}

/**
 * Injects (or replaces) a PNG `pHYs` chunk immediately after `IHDR` with the requested DPI.
 */
export function injectPngDpi(pngBytes: Uint8Array, dpi: number): Uint8Array {
  if (!hasPngSignature(pngBytes)) {
    throw new Error('Invalid PNG bytes: missing PNG signature.');
  }
  const physChunk = buildPhysChunk(dpi);

  const chunks: Uint8Array[] = [];
  let offset = 8;
  let sawIhdr = false;
  let sawIend = false;

  while (offset < pngBytes.length) {
    if (pngBytes.length - offset < 12) {
      throw new Error('Truncated PNG chunk header encountered while injecting pHYs metadata.');
    }
    const dataLen = readUint32BE(pngBytes, offset);
    if (dataLen > MAX_PNG_UINT31 || dataLen > pngBytes.length - offset - 12) {
      throw new Error('Truncated or oversized PNG chunk encountered while injecting pHYs metadata.');
    }
    const totalLen = 12 + dataLen;
    const type = chunkTypeString(pngBytes, offset + 4);

    if (type === 'IHDR') {
      if (sawIhdr) {
        throw new Error('Invalid PNG bytes: duplicate IHDR chunk.');
      }
      sawIhdr = true;
      chunks.push(pngBytes.subarray(offset, offset + totalLen));
      chunks.push(physChunk);
    } else if (type !== 'pHYs') {
      chunks.push(pngBytes.subarray(offset, offset + totalLen));
    }

    offset += totalLen;
    if (type === 'IEND') {
      sawIend = true;
      break;
    }
  }

  if (!sawIhdr) {
    throw new Error('Invalid PNG bytes: missing IHDR chunk.');
  }
  if (!sawIend) {
    throw new Error('Invalid PNG bytes: missing IEND chunk.');
  }

  let outLen = 8;
  for (const c of chunks) outLen += c.length;
  const out = new Uint8Array(outLen);
  out.set(PNG_SIGNATURE, 0);
  let cursor = 8;
  for (const c of chunks) {
    out.set(c, cursor);
    cursor += c.length;
  }
  return out;
}

export interface DecodedPngDpi {
  dpiX: number;
  dpiY: number;
  ppmX: number;
  ppmY: number;
  unit: number;
}

/** Reads and CRC-verifies the `pHYs` chunk from a PNG byte buffer, returning null if absent. */
export function readPngDpi(pngBytes: Uint8Array): DecodedPngDpi | null {
  if (!hasPngSignature(pngBytes)) return null;
  let offset = 8;
  while (offset + 12 <= pngBytes.length) {
    const dataLen = readUint32BE(pngBytes, offset);
    if (dataLen > MAX_PNG_UINT31 || dataLen > pngBytes.length - offset - 12) return null;
    const totalLen = 12 + dataLen;
    const type = chunkTypeString(pngBytes, offset + 4);
    if (type === 'pHYs' && dataLen === 9) {
      const expectedCrc = crc32(pngBytes, offset + 4, offset + 17);
      const actualCrc = readUint32BE(pngBytes, offset + 17);
      if (expectedCrc !== actualCrc) {
        throw new Error('Corrupt PNG pHYs chunk CRC.');
      }
      const ppmX = readUint32BE(pngBytes, offset + 8);
      const ppmY = readUint32BE(pngBytes, offset + 12);
      const unit = pngBytes[offset + 16];
      return {
        dpiX: unit === 1 ? ppmX * METERS_PER_INCH : ppmX,
        dpiY: unit === 1 ? ppmY * METERS_PER_INCH : ppmY,
        ppmX,
        ppmY,
        unit,
      };
    }
    offset += totalLen;
    if (type === 'IEND') break;
  }
  return null;
}

/** Decodes a base64 `data:...;base64,...` URL into raw bytes (works in browser & Node). */
export function dataUrlToBytes(dataUrl: string): Uint8Array {
  const comma = dataUrl.indexOf(',');
  if (comma === -1 || !dataUrl.slice(0, comma).toLowerCase().includes(';base64')) {
    throw new Error('Invalid base64 data URL: expected ";base64," header.');
  }
  const b64 = dataUrl.slice(comma + 1);
  if (typeof atob === 'function') {
    const bin = atob(b64);
    const out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
    return out;
  }
  return new Uint8Array(Buffer.from(b64, 'base64'));
}

/** Encodes raw bytes to a base64 data URL (works in browser & Node). */
export function bytesToDataUrl(bytes: Uint8Array, mime = 'image/png'): string {
  if (typeof btoa === 'function') {
    let bin = '';
    const chunkSize = 0x8000;
    for (let i = 0; i < bytes.length; i += chunkSize) {
      bin += String.fromCharCode(...bytes.subarray(i, Math.min(bytes.length, i + chunkSize)));
    }
    return `data:${mime};base64,${btoa(bin)}`;
  }
  return `data:${mime};base64,${Buffer.from(bytes).toString('base64')}`;
}
