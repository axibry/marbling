/**
 * Milestone 6: Pure offline / tiled 4K–8K print PNG export planner & recipe rewriter.
 * Zero DOM or WebGPU dependencies — computes exact top-to-bottom UV tiles matching
 * single-pass WebGPU fragment pixel centers bit-for-bit.
 */

import { dpiToPixelsPerMeter } from './pngMetadata';
import {
  VALID_INK_RES,
  isValidInkRes,
  type InkRes,
  type RecipeOp,
  type SimRes,
} from './types';

export const VALID_PRINT_SIZES = [1024, 2048, 4096, 8192] as const;
export type PrintSize = (typeof VALID_PRINT_SIZES)[number];

/** 8-channel float32 ink buffer size per cell: 2 × vec4f = 32 bytes. */
const INK_BYTES_PER_CELL = 32;

export interface PrintExportLimits {
  maxStorageBufferBindingSize: number;
  maxTextureDimension2D: number;
}

export interface PrintExportPlanRequest {
  size: number;
  dpi: number;
  tileSize?: number;
  currentInkRes: InkRes;
  replayInkRes?: InkRes | 'current';
}

export interface PrintTileRect {
  px: number;
  py: number;
  width: number;
  height: number;
  uvMinX: number;
  uvMinY: number;
  uvSpanX: number;
  uvSpanY: number;
}

export interface PrintExportPlan {
  size: number;
  dpi: number;
  tileSize: number;
  replayInkRes: InkRes;
  needsReplay: boolean;
  tiles: PrintTileRect[];
}

/**
 * Returns the largest valid power-of-two `InkRes <= requested` whose packed 8-channel float32
 * storage buffer fits within `maxStorageBufferBindingSize`.
 */
export function chooseMaxSafeInkRes(
  requested: InkRes,
  maxStorageBufferBindingSize: number,
): InkRes {
  const limit = Number.isFinite(maxStorageBufferBindingSize)
    ? Math.max(0, maxStorageBufferBindingSize)
    : 0;
  let chosen: InkRes = VALID_INK_RES[0];
  for (const res of VALID_INK_RES) {
    if (res > requested) break;
    if (res * res * INK_BYTES_PER_CELL <= limit) {
      chosen = res;
    }
  }
  return chosen;
}

/**
 * Plans a gap-free row-major (top-to-bottom) tiled render covering `[0, size) × [0, size)`.
 */
export function computePrintExportPlan(
  req: PrintExportPlanRequest,
  limits: PrintExportLimits,
): PrintExportPlan {
  if (!Number.isInteger(req.size) || req.size < 128 || req.size > 8192) {
    throw new Error(`Invalid print export size "${req.size}". Expected an integer in [128, 8192].`);
  }
  if (req.size % 64 !== 0) {
    throw new Error(`Invalid print export size "${req.size}". Expected a multiple of 64.`);
  }
  dpiToPixelsPerMeter(req.dpi);

  const maxTexDim = Math.max(64, Math.min(4096, Math.floor(limits.maxTextureDimension2D) || 4096));
  const defaultTile = Math.min(req.size, 1024, maxTexDim);
  const requestedTile = req.tileSize ?? defaultTile;
  if (!Number.isInteger(requestedTile) || requestedTile < 64 || requestedTile > 4096) {
    throw new Error(`Invalid print tileSize "${requestedTile}". Expected an integer in [64, 4096].`);
  }
  const tileSize = Math.min(requestedTile, maxTexDim, req.size);

  let targetInk: InkRes;
  if (req.replayInkRes === undefined || req.replayInkRes === 'current') {
    targetInk = req.currentInkRes;
  } else {
    if (!isValidInkRes(req.replayInkRes)) {
      throw new Error(
        `Invalid replayInkRes "${String(req.replayInkRes)}". Expected one of: ${VALID_INK_RES.join(', ')}`,
      );
    }
    targetInk = req.replayInkRes;
  }
  const replayInkRes = chooseMaxSafeInkRes(targetInk, limits.maxStorageBufferBindingSize);
  const needsReplay = replayInkRes !== req.currentInkRes;

  const tiles: PrintTileRect[] = [];
  for (let py = 0; py < req.size; py += tileSize) {
    const height = Math.min(tileSize, req.size - py);
    const uvMinY = 1.0 - (py + height) / req.size;
    const uvSpanY = height / req.size;
    for (let px = 0; px < req.size; px += tileSize) {
      const width = Math.min(tileSize, req.size - px);
      const uvMinX = px / req.size;
      const uvSpanX = width / req.size;
      tiles.push({ px, py, width, height, uvMinX, uvMinY, uvSpanX, uvSpanY });
    }
  }

  return {
    size: req.size,
    dpi: req.dpi,
    tileSize,
    replayInkRes,
    needsReplay,
    tiles,
  };
}

/**
 * Deep-clones a recipe and rewrites `inkRes` (and optional `simRes`) on config ops for
 * high-resolution offline print replay without mutating the source recipe array.
 */
export function preparePrintReplayRecipe(
  ops: readonly RecipeOp[],
  targetInkRes: InkRes,
  targetSimRes?: SimRes,
): RecipeOp[] {
  const cloned = ops.map((op) => structuredClone(op));
  if (cloned.length === 0) {
    return cloned;
  }

  for (const op of cloned) {
    if (op.type === 'config') {
      if (op.patch.inkRes !== undefined) {
        op.patch.inkRes = targetInkRes;
      }
      if (targetSimRes !== undefined && op.patch.simRes !== undefined) {
        op.patch.simRes = targetSimRes;
      }
    }
  }

  if (cloned[0].type === 'config') {
    cloned[0].patch.inkRes = targetInkRes;
    if (targetSimRes !== undefined) {
      cloned[0].patch.simRes = targetSimRes;
    }
  } else {
    const patch: { inkRes: InkRes; simRes?: SimRes } = { inkRes: targetInkRes };
    if (targetSimRes !== undefined) {
      patch.simRes = targetSimRes;
    }
    cloned.unshift({ type: 'config', patch });
  }

  return cloned;
}
