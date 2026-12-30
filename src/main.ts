import './style.css';
import { GpuContext, type GpuDiagnosticError } from './gpu/context';
import { SimulationEngine } from './sim/engine';
import { attachDebugApi } from './sim/debugApi';
import { RECIPE_STATE_KEYS } from './sim/recipeLog';
import { parseUrlState } from './sim/urlParams';
import type { SimConfig } from './sim/types';
import { CanvasViewport } from './ui/viewport';
import { createToolbar } from './ui/toolbar';
import { createControlPane } from './ui/pane';
import { createTimelineDrawer } from './ui/timeline';
import { createPaletteDock } from './ui/paletteDock';

const WORKFLOW_RECIPE_OVERRIDE_KEYS = new Set<string>([...RECIPE_STATE_KEYS, 'bcX', 'bcY']);

function setBootStatus(message: string): void {
  const statusEl = document.getElementById('boot-loading-status');
  if (statusEl) statusEl.textContent = message;
}

function dismissBootLoading(immediate = false): void {
  const el = document.getElementById('boot-loading');
  if (!el || el.hidden) return;
  el.setAttribute('aria-hidden', 'true');
  const reducedMotion =
    typeof window !== 'undefined' &&
    window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
  if (immediate || reducedMotion) {
    el.hidden = true;
    el.classList.remove('is-hiding');
    return;
  }
  if (el.classList.contains('is-hiding')) return;
  el.classList.add('is-hiding');
  let done = false;
  const finish = () => {
    if (done) return;
    done = true;
    el.hidden = true;
  };
  el.addEventListener('transitionend', finish, { once: true });
  window.setTimeout(finish, 320);
}

function initHelpPopover(): void {
  const btn = document.getElementById('hud-help-btn') as HTMLButtonElement | null;
  const popover = document.getElementById('hud-help-popover');
  if (!btn || !popover) return;

  const setOpen = (open: boolean, restoreFocus = false) => {
    popover.hidden = !open;
    btn.setAttribute('aria-expanded', open ? 'true' : 'false');
    if (!open && restoreFocus) {
      btn.focus();
    }
  };

  btn.addEventListener('click', (e) => {
    e.stopPropagation();
    setOpen(popover.hidden);
  });

  document.addEventListener('pointerdown', (e) => {
    if (popover.hidden) return;
    const target = e.target as Node | null;
    if (target && (popover.contains(target) || btn.contains(target))) return;
    setOpen(false);
  });

  window.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && !popover.hidden) {
      e.preventDefault();
      setOpen(false, true);
    }
  });
}

function showFallback(message: string): void {
  dismissBootLoading(true);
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
  initHelpPopover();

  const canvas = document.getElementById('marbling-canvas') as HTMLCanvasElement | null;
  const viewportEl = document.getElementById('viewport');
  const cursorRing = document.getElementById('cursor-ring');
  const toolbarHost = document.getElementById('toolbar');
  const paneHost = document.getElementById('pane-host');
  const leftRailHost = document.getElementById('left-rail');

  if (!canvas || !viewportEl || !cursorRing || !toolbarHost || !paneHost || !leftRailHost) {
    throw new Error('Missing required DOM elements.');
  }

  const qs = new URLSearchParams(window.location.search);
  const forceOffscreenPresent = qs.get('present') === 'offscreen' || qs.get('headless') === '1';

  setBootStatus('Initializing WebGPU…');
  let gpu: GpuContext;
  try {
    gpu = await GpuContext.init(canvas, { forceOffscreenPresent });
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    showFallback(msg);
    return;
  }

  gpu.onError(() => showErrorBanner(gpu.getErrors()));

  setBootStatus('Compiling shaders & preparing simulation…');
  const urlState = parseUrlState(window.location.search);
  let engine: SimulationEngine;
  if (urlState.workflow) {
    const bootPatch: Partial<SimConfig> = {
      ...(urlState.configPatch.simRes !== undefined ? { simRes: urlState.configPatch.simRes } : {}),
      ...(urlState.configPatch.inkRes !== undefined ? { inkRes: urlState.configPatch.inkRes } : {}),
      ...(urlState.configPatch.seed !== undefined ? { seed: urlState.configPatch.seed } : {}),
    };
    engine = await SimulationEngine.create(gpu, bootPatch);

    const wfOverrides: Partial<SimConfig> = {
      ...urlState.configPatch,
      ...(urlState.bcOverride.bcX ? { bcX: urlState.bcOverride.bcX } : {}),
      ...(urlState.bcOverride.bcY ? { bcY: urlState.bcOverride.bcY } : {}),
    };
    delete wfOverrides.simRes;
    delete wfOverrides.inkRes;
    delete wfOverrides.seed;
    delete wfOverrides.preset;

    // Keep UI/display-only URL parameters (e.g. viewMode, viewGain, tiledPreview, exportDpi,
    // obstacleAspect) out of workflow.overrides so exported recipes stay purely physical.
    const uiOnlyPatch: Partial<SimConfig> = {};
    for (const key of Object.keys(wfOverrides)) {
      if (!WORKFLOW_RECIPE_OVERRIDE_KEYS.has(key)) {
        (uiOnlyPatch as Record<string, unknown>)[key] = (wfOverrides as Record<string, unknown>)[key];
        delete (wfOverrides as Record<string, unknown>)[key];
      }
    }

    setBootStatus('Loading workflow…');
    await engine.applyWorkflow(urlState.workflow, {
      seed: urlState.configPatch.seed,
      overrides: Object.keys(wfOverrides).length > 0 ? wfOverrides : undefined,
      recordUndo: false,
    });
    if (Object.keys(uiOnlyPatch).length > 0) {
      await engine.setConfig(uiOnlyPatch, false);
    }
  } else {
    const initialConfig = {
      ...urlState.configPatch,
      ...(urlState.bcOverride.bcX ? { bcX: urlState.bcOverride.bcX } : {}),
      ...(urlState.bcOverride.bcY ? { bcY: urlState.bcOverride.bcY } : {}),
    };
    engine = await SimulationEngine.create(gpu, initialConfig);
  }

  if (urlState.paused) {
    engine.pause();
  }

  if (urlState.steps > 0) {
    setBootStatus(`Running ${urlState.steps} initial steps…`);
    await engine.step(urlState.steps);
  }

  const statusToast = document.getElementById('status-toast');
  let toastTimer: number | null = null;
  const showNotice = (message: string) => {
    if (!statusToast || gpu.isLost) return;
    if (toastTimer !== null) {
      window.clearTimeout(toastTimer);
      toastTimer = null;
    }
    if (!message) {
      statusToast.hidden = true;
      statusToast.textContent = '';
      return;
    }
    statusToast.textContent = message;
    statusToast.hidden = false;
    toastTimer = window.setTimeout(() => {
      statusToast.hidden = true;
      toastTimer = null;
    }, 3500);
  };

  const loadingOverlayEl = document.getElementById('loading-overlay');
  const loadingTitleEl = document.getElementById('loading-title');
  const loadingDetailEl = document.getElementById('loading-detail');
  const loadingBarTrackEl = document.getElementById('loading-bar-track');
  const loadingBarFillEl = document.getElementById('loading-bar-fill');
  const loadingPercentEl = document.getElementById('loading-percent');
  const loadingCancelBtn = document.getElementById('loading-cancel-btn') as HTMLButtonElement | null;
  let activeLoadingCancel: (() => void) | null = null;
  let previousFocusEl: HTMLElement | null = null;
  const onLoadingKeyDown = (ev: KeyboardEvent) => {
    if (!loadingOverlayEl || loadingOverlayEl.hidden) return;
    if (ev.key === 'Escape' && activeLoadingCancel) {
      ev.preventDefault();
      loadingCancelBtn?.click();
      return;
    }
    if (ev.key === 'Tab') {
      ev.preventDefault();
      if (loadingCancelBtn && !loadingCancelBtn.hidden && !loadingCancelBtn.disabled) {
        loadingCancelBtn.focus();
      } else {
        loadingOverlayEl.focus();
      }
    }
  };
  loadingCancelBtn?.addEventListener('click', () => {
    const cancel = activeLoadingCancel;
    if (!cancel) return;
    activeLoadingCancel = null;
    cancel();
  });
  const loadingOverlay = {
    show(title: string, opts?: { detail?: string; onCancel?: () => void }) {
      if (!loadingOverlayEl || gpu.isLost) return;
      previousFocusEl =
        document.activeElement instanceof HTMLElement ? document.activeElement : null;
      activeLoadingCancel = opts?.onCancel ?? null;
      if (loadingTitleEl) loadingTitleEl.textContent = title;
      if (loadingDetailEl) loadingDetailEl.textContent = opts?.detail ?? 'Preparing…';
      if (loadingBarFillEl) loadingBarFillEl.style.width = '0%';
      loadingBarTrackEl?.setAttribute('aria-valuenow', '0');
      if (loadingPercentEl) loadingPercentEl.textContent = '0%';
      if (loadingCancelBtn) {
        loadingCancelBtn.hidden = !opts?.onCancel;
        loadingCancelBtn.disabled = false;
        loadingCancelBtn.textContent = 'Cancel';
      }
      loadingOverlayEl.hidden = false;
      window.addEventListener('keydown', onLoadingKeyDown);
      if (loadingCancelBtn && !loadingCancelBtn.hidden) {
        loadingCancelBtn.focus();
      } else {
        loadingOverlayEl.focus();
      }
    },
    update(done: number, total: number, detail?: string) {
      if (!loadingOverlayEl || loadingOverlayEl.hidden) return;
      const pct = total > 0 ? Math.max(0, Math.min(100, Math.round((done / total) * 100))) : 0;
      if (loadingBarFillEl) loadingBarFillEl.style.width = `${pct}%`;
      loadingBarTrackEl?.setAttribute('aria-valuenow', String(pct));
      if (loadingPercentEl) {
        loadingPercentEl.textContent = total > 0 ? `${pct}% (${done}/${total})` : `${pct}%`;
      }
      if (detail && loadingDetailEl) {
        loadingDetailEl.textContent = detail.endsWith('…') ? detail : `${detail}…`;
      }
    },
    setCancelling(detail?: string) {
      activeLoadingCancel = null;
      loadingOverlayEl?.focus();
      if (loadingCancelBtn) {
        loadingCancelBtn.disabled = true;
        loadingCancelBtn.textContent = 'Cancelling…';
      }
      if (loadingDetailEl) {
        loadingDetailEl.textContent = detail ?? 'Cancelling…';
      }
    },
    abortAndHide() {
      const cancel = activeLoadingCancel;
      activeLoadingCancel = null;
      cancel?.();
      this.hide();
    },
    hide() {
      activeLoadingCancel = null;
      window.removeEventListener('keydown', onLoadingKeyDown);
      if (loadingOverlayEl) loadingOverlayEl.hidden = true;
      const prev = previousFocusEl;
      previousFocusEl = null;
      if (prev && prev.isConnected) {
        prev.focus();
      }
    },
  };

  const viewport = new CanvasViewport(viewportEl, canvas, cursorRing, engine);

  let toolbar: ReturnType<typeof createToolbar>;
  const timeline = createTimelineDrawer(leftRailHost, engine, showNotice, () => {
    toolbar?.sync();
  });
  const paletteDock = createPaletteDock(leftRailHost, engine, showNotice, () => {
    toolbar?.sync();
  });
  const pane = createControlPane(paneHost, engine, viewport, showNotice, {
    onTogglePalette: () => paletteDock.toggle(),
    loadingOverlay,
  });

  const syncAllUi = () => {
    pane.syncFromEngine();
    paletteDock.sync();
    timeline.sync();
    toolbar.sync();
    viewport.syncCursorRing();
  };

  toolbar = createToolbar(toolbarHost, engine, viewport, syncAllUi, showNotice, {
    onTogglePalette: () => paletteDock.toggle(),
    isPaletteOpen: () => paletteDock.isOpen(),
    onToggleTimeline: () => timeline.toggle(),
    isTimelineOpen: () => timeline.isOpen(),
  });

  engine.onNotice(showNotice);

  engine.onConfigChange(() => {
    pane.syncFromEngine();
    paletteDock.sync();
    toolbar.sync();
    viewport.syncCursorRing();
  });

  engine.onUndoChange(() => {
    toolbar.sync();
    pane.syncUndoState();
  });

  engine.onTimelineChange((hint) => {
    timeline.sync(hint);
    if (hint !== 'step-tick') {
      pane.syncToolControls();
      viewport.syncCursorRing();
    }
  });

  viewport.resize();
  engine.render();
  dismissBootLoading();
  attachDebugApi(engine, syncAllUi);

  // Interactive loop with refresh-rate-independent fixed-dt accumulator, real GPU step timing,
  // and throttled diagnostics readback (~4 Hz) that stays live while running.
  let lastFrameTime = performance.now();
  let lastStepDoneTime = lastFrameTime;
  let smoothSimFps = 0;
  let simAccumSec = engine.getConfig().dt;
  let lastMetricsTime = 0;
  let lastDiagVersion = -1;
  let metricsPending = false;
  let stepInFlight = false;

  const refreshDiagnostics = () => {
    if (metricsPending || engine.isBusy()) return;
    metricsPending = true;
    lastMetricsTime = performance.now();
    const versionSnap = engine.getDiagnosticsVersion();
    void engine
      .getMetrics()
      .then((m) => {
        lastDiagVersion = versionSnap;
        pane.updateDiagnostics(m);
        viewport.syncCursorRing();
      })
      .catch(() => {})
      .finally(() => {
        metricsPending = false;
      });
  };

  if (engine.isPaused()) {
    engine.setFps(0);
  }
  refreshDiagnostics();

  let deviceLost = false;
  const handleDeviceLost = () => {
    deviceLost = true;
    loadingOverlay.abortAndHide();
    engine.pause();
    if (statusToast) {
      if (toastTimer !== null) {
        window.clearTimeout(toastTimer);
        toastTimer = null;
      }
      statusToast.textContent = 'WebGPU device lost (GPU reset). Reload the page to recover.';
      statusToast.hidden = false;
    }
    toolbar.sync();
  };
  gpu.onDeviceLost(handleDeviceLost);
  if (gpu.isLost) {
    handleDeviceLost();
  }

  const frame = (now: number) => {
    if (deviceLost || gpu.isLost) return;
    const elapsedSec = Math.min(0.05, Math.max(0, (now - lastFrameTime) / 1000));
    lastFrameTime = now;

    if (engine.isPaused()) {
      simAccumSec = 0;
      smoothSimFps = 0;
      engine.setFps(0);
    } else if (!engine.isBusy()) {
      const dt = engine.getConfig().dt;
      simAccumSec = Math.min(simAccumSec + elapsedSec, dt * 1.5);
      if (!stepInFlight && simAccumSec >= dt) {
        simAccumSec -= dt;
        stepInFlight = true;
        const stepStart = performance.now();
        engine.submitInteractiveStep();
        void gpu.device.queue.onSubmittedWorkDone().finally(() => {
          const doneTime = performance.now();
          const stepMs = doneTime - stepStart;
          engine.recordInteractiveStepDuration(stepMs);
          const interStepMs = Math.max(1, smoothSimFps > 0 ? doneTime - lastStepDoneTime : stepMs);
          lastStepDoneTime = doneTime;
          const instFps = 1000 / interStepMs;
          smoothSimFps = smoothSimFps > 0 ? smoothSimFps * 0.85 + instFps * 0.15 : instFps;
          engine.setFps(smoothSimFps);
          stepInFlight = false;
        });
      }
    }

    if (!engine.isBusy() && engine.needsRender()) {
      engine.render();
    }

    if (
      !metricsPending &&
      !engine.isBusy() &&
      now - lastMetricsTime > 250 &&
      (!engine.isPaused() || engine.getDiagnosticsVersion() !== lastDiagVersion)
    ) {
      refreshDiagnostics();
    }

    requestAnimationFrame(frame);
  };

  requestAnimationFrame(frame);
}

void bootstrap().catch((err) => {
  console.error('Bootstrap failed:', err);
  showFallback(err instanceof Error ? err.message : String(err));
});
