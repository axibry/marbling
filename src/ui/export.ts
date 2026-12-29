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
  const size = opts.size ?? Math.max(1024, cfg.inkRes);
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
