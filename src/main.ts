import './style.css';
import { GpuContext, type GpuDiagnosticError } from './gpu/context';
import { SimulationEngine } from './sim/engine';
import { attachDebugApi } from './sim/debugApi';
import { parseUrlState } from './sim/urlParams';
import { CanvasViewport } from './ui/viewport';
import { createToolbar } from './ui/toolbar';
import { createControlPane } from './ui/pane';

function showFallback(message: string): void {
  const overlay = document.getElementById('fallback-overlay');
  if (!overlay) return;
  overlay.hidden = false;
  overlay.innerHTML = `
    <div class="fallback-card">
      <h2>WebGPU Unavailable</h2>
      <p>${escapeHtml(message)}</p>
      <p>Try a WebGPU-enabled browser (Chrome/Edge 113+, Safari 26+, or Firefox on Windows/Apple Silicon), or launch headless Chromium with <code>--enable-unsafe-webgpu</code>.</p>
    </div>
  `;
}

function showErrorBanner(errors: GpuDiagnosticError[]): void {
  const banner = document.getElementById('error-banner');
  if (!banner) return;
  if (errors.length === 0) {
    banner.hidden = true;
    return;
  }
  banner.hidden = false;
  banner.textContent = errors
    .slice(-5)
    .map((e) => `[${e.kind}${e.label ? `:${e.label}` : ''}] ${e.message}`)
    .join('\n');
}

function escapeHtml(s: string): string {
  return s
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;');
}

async function bootstrap(): Promise<void> {
  const canvas = document.getElementById('marbling-canvas') as HTMLCanvasElement | null;
  const viewportEl = document.getElementById('viewport');
  const cursorRing = document.getElementById('cursor-ring');
  const toolbarHost = document.getElementById('toolbar');
  const paneHost = document.getElementById('pane-host');
  const hudStatus = document.getElementById('hud-status');

  if (!canvas || !viewportEl || !cursorRing || !toolbarHost || !paneHost) {
    throw new Error('Missing required DOM elements.');
  }

  const qs = new URLSearchParams(window.location.search);
  const forceOffscreenPresent = qs.get('present') === 'offscreen' || qs.get('headless') === '1';

  let gpu: GpuContext;
  try {
    gpu = await GpuContext.init(canvas, { forceOffscreenPresent });
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    showFallback(msg);
    if (hudStatus) hudStatus.textContent = 'WebGPU unavailable';
    return;
  }

  gpu.onError(() => showErrorBanner(gpu.getErrors()));

  const urlState = parseUrlState(window.location.search);
  const initialConfig = {
    ...urlState.configPatch,
    ...(urlState.bcOverride.bcX ? { bcX: urlState.bcOverride.bcX } : {}),
    ...(urlState.bcOverride.bcY ? { bcY: urlState.bcOverride.bcY } : {}),
  };
  const engine = await SimulationEngine.create(gpu, initialConfig);

  if (urlState.paused) {
    engine.pause();
  }

  if (urlState.steps > 0) {
    await engine.step(urlState.steps);
  }

  const viewport = new CanvasViewport(viewportEl, canvas, cursorRing, engine);
  const pane = createControlPane(paneHost, engine);

  const syncAllUi = () => {
    pane.syncFromEngine();
    toolbar.sync();
    updateHud();
  };

  const toolbar = createToolbar(toolbarHost, engine, viewport, syncAllUi);

  const updateHud = () => {
    if (!hudStatus) return;
    const cfg = engine.getConfig();
    const adapterTag = gpu.adapterInfo.isFallbackAdapter ? 'SW' : 'GPU';
    hudStatus.textContent = `${cfg.simRes}² · ${cfg.bcX}/${cfg.bcY} · ${cfg.viewMode} · ${adapterTag}`;
  };

  engine.onConfigChange(() => {
    pane.syncFromEngine();
    toolbar.sync();
    updateHud();
  });

  attachDebugApi(engine, syncAllUi);
  updateHud();
  viewport.resize();
  engine.render();

  // Interactive loop with in-flight step pacing and throttled GPU metrics readback (~4 Hz)
  let lastFrameTime = performance.now();
  let smoothFps = 60;
  let lastMetricsTime = 0;
  let metricsPending = false;
  let stepInFlight = false;

  const frame = (now: number) => {
    const elapsed = Math.max(1, now - lastFrameTime);
    lastFrameTime = now;
    smoothFps = smoothFps * 0.9 + (1000 / elapsed) * 0.1;
    engine.setFps(smoothFps);

    if (!engine.isPaused() && !engine.isBusy() && !stepInFlight) {
      stepInFlight = true;
      engine.submitInteractiveStep();
      void gpu.device.queue.onSubmittedWorkDone().finally(() => {
        stepInFlight = false;
      });
    }
    if (!engine.isBusy()) {
      engine.render();
    }

    if (!metricsPending && !engine.isBusy() && !stepInFlight && now - lastMetricsTime > 250) {
      metricsPending = true;
      lastMetricsTime = now;
      void engine
        .getMetrics()
        .then((m) => pane.updateDiagnostics(m))
        .catch(() => {})
        .finally(() => {
          metricsPending = false;
        });
    }

    requestAnimationFrame(frame);
  };

  requestAnimationFrame(frame);
}

void bootstrap().catch((err) => {
  console.error('Bootstrap failed:', err);
  showFallback(err instanceof Error ? err.message : String(err));
});
