import type { SimulationEngine } from '../sim/engine';
import { dataUrlToBytes } from '../sim/pngMetadata';
import type { ViewMode } from '../sim/types';

function downloadBlob(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  a.style.display = 'none';
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  // Delay revocation until after the click download handler starts reading the blob URL
  requestAnimationFrame(() => URL.revokeObjectURL(url));
}

/**
 * Computes default PNG export pixel dimension: preserves full `inkRes` per tile (doubling
 * when `tiled` is true so 2×2 exports keep full per-tile detail), clamped safely to GPU limits.
 */
export function computeExportPngSize(
  inkRes: number,
  tiled: boolean,
  maxTextureDimension2D = 4096,
): number {
  const base = Math.max(1024, Math.floor(inkRes));
  const target = tiled ? base * 2 : base;
  const maxDim = Math.max(1024, Math.min(Math.floor(maxTextureDimension2D) || 4096, 4096));
  return Math.min(maxDim, target);
}

/**
 * Exports the current marbling canvas (single or 2×2 tiled) as a High-DPI PNG with embedded
 * `pHYs` DPI metadata.
 */
export async function exportPngFile(
  engine: SimulationEngine,
  opts: { tiled?: boolean; dpi?: number; size?: number; viewMode?: ViewMode } = {},
): Promise<void> {
  const cfg = engine.getConfig();
  const dpi = opts.dpi ?? cfg.exportDpi;
  const tiled = opts.tiled ?? false;
  const maxTexDim = engine.gpu.device.limits.maxTextureDimension2D || 4096;
  const size = opts.size ?? computeExportPngSize(cfg.inkRes, tiled, maxTexDim);
  const dataUrl = await engine.capturePNG({
    viewMode: opts.viewMode ?? cfg.viewMode,
    tiled,
    size,
    dpi,
  });
  const bytes = dataUrlToBytes(dataUrl);
  const blob = new Blob([bytes.slice()], { type: 'image/png' });
  const suffix = tiled ? '_2x2' : '';
  downloadBlob(blob, `marbling_${cfg.preset}_${dpi}dpi${suffix}.png`);
}

/**
 * Exports the current canonical replayable JSON recipe action log.
 */
export function exportRecipeFile(engine: SimulationEngine): void {
  const cfg = engine.getConfig();
  const recipe = engine.exportRecipe();
  const json = JSON.stringify(recipe, null, 2);
  const blob = new Blob([json], { type: 'application/json' });
  downloadBlob(blob, `marbling_${cfg.preset}_recipe.json`);
}

/**
 * Opens a hidden browser file picker for SVG or JSON files and invokes `onText` with file contents.
 * Catches file-read and callback errors cleanly so invalid imports never surface as unhandled rejections.
 */
export function promptTextFile(
  accept: string,
  onText: (text: string, filename: string) => void | Promise<void>,
  onError?: (err: unknown) => void,
): void {
  const input = document.createElement('input');
  input.type = 'file';
  input.accept = accept;
  input.style.display = 'none';
  document.body.appendChild(input);

  const cleanup = () => {
    if (input.parentNode) input.parentNode.removeChild(input);
  };

  input.addEventListener('change', async () => {
    const file = input.files?.[0];
    cleanup();
    if (!file) return;
    try {
      const text = await file.text();
      await onText(text, file.name);
    } catch (err) {
      if (onError) onError(err);
      else console.error(err);
    }
  });
  input.addEventListener('cancel', cleanup);
  input.click();
}

/**
 * Opens a hidden browser file picker for PNG/JPG/WebP/SVG images, decodes RGBA pixels via an
 * offscreen 2D canvas, and invokes `onImageData`.
 */
export function promptImageFile(
  onImageData: (
    rgba: Uint8ClampedArray,
    width: number,
    height: number,
    filename: string,
  ) => void | Promise<void>,
  onError?: (err: unknown) => void,
): void {
  const input = document.createElement('input');
  input.type = 'file';
  input.accept = 'image/png,image/jpeg,image/webp,image/svg+xml,.png,.jpg,.jpeg,.webp,.svg';
  input.style.display = 'none';
  document.body.appendChild(input);

  const cleanup = () => {
    if (input.parentNode) input.parentNode.removeChild(input);
  };

  input.addEventListener('change', async () => {
    const file = input.files?.[0];
    cleanup();
    if (!file) return;
    const objUrl = URL.createObjectURL(file);
    try {
      const img = new Image();
      img.decoding = 'async';
      await new Promise<void>((resolve, reject) => {
        img.onload = () => resolve();
        img.onerror = () => reject(new Error(`Failed to decode image "${file.name}".`));
        img.src = objUrl;
      });
      const w = img.naturalWidth || img.width;
      const h = img.naturalHeight || img.height;
      if (w < 2 || h < 2) {
        throw new Error(`Image "${file.name}" is too small (${w}×${h}).`);
      }
      const canvas = document.createElement('canvas');
      canvas.width = w;
      canvas.height = h;
      const ctx = canvas.getContext('2d');
      if (!ctx) {
        throw new Error('Failed to create 2D canvas for image decoding.');
      }
      ctx.drawImage(img, 0, 0, w, h);
      const data = ctx.getImageData(0, 0, w, h).data;
      await onImageData(data, w, h, file.name);
    } catch (err) {
      if (onError) onError(err);
      else console.error(err);
    } finally {
      URL.revokeObjectURL(objUrl);
    }
  });
  input.addEventListener('cancel', cleanup);
  input.click();
}
