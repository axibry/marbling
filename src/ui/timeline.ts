/**
 * Milestone 6: Collapsible non-destructive operation timeline drawer.
 * Reads lightweight state from `SimulationEngine.getTimelineUiSnapshot()` and dispatches
 * cancellable timeline mutations cleanly.
 */

import type { SimulationEngine } from '../sim/engine';
import {
  formatStepSummary,
  type TimelineFieldSchema,
  type TimelineRow,
  type TimelineUiSnapshot,
} from '../sim/timeline';

export interface TimelineDrawerController {
  sync(hint?: 'step-tick' | 'full'): void;
  isOpen(): boolean;
  setOpen(open: boolean): void;
  toggle(): void;
}

function buildStructureKey(snap: TimelineUiSnapshot, expandedId: string | null): string {
  const parts = snap.rows.map((r) => {
    const isExp = expandedId === r.id;
    const fieldsKey = isExp
      ? r.fields.map((f) => `${f.key}=${String(f.value)}`).join(',')
      : '';
    return `${r.id}:${r.locked ? 1 : 0}:${r.disabled ? 1 : 0}:${r.active ? 1 : 0}:${r.summary}:${isExp ? 1 : 0}:${fieldsKey}`;
  });
  return `${snap.headIndex ?? 'live'}|${snap.lockedPrefixLength}|${parts.join(';')}`;
}

/** Checks if only the trailing `step` row's summary changed so rAF stepping updates in-place with zero DOM rebuild. */
function isTrailingStepCountOnlyChange(
  prev: TimelineUiSnapshot | null,
  next: TimelineUiSnapshot,
  prevExpanded: string | null,
  nextExpanded: string | null,
): boolean {
  if (!prev || prevExpanded !== nextExpanded) return false;
  if (prev.headIndex !== next.headIndex || prev.lockedPrefixLength !== next.lockedPrefixLength) {
    return false;
  }
  if (prev.rows.length !== next.rows.length || next.rows.length === 0) return false;
  const lastIdx = next.rows.length - 1;
  if (next.rows[lastIdx].type !== 'step' || prev.rows[lastIdx].type !== 'step') return false;
  for (let i = 0; i < lastIdx; i++) {
    const a = prev.rows[i];
    const b = next.rows[i];
    if (
      a.id !== b.id ||
      a.disabled !== b.disabled ||
      a.active !== b.active ||
      a.summary !== b.summary
    ) {
      return false;
    }
  }
  const prevLast = prev.rows[lastIdx];
  const nextLast = next.rows[lastIdx];
  return (
    prevLast.startIndex === nextLast.startIndex &&
    prevLast.endIndex === nextLast.endIndex &&
    prevLast.disabled === nextLast.disabled &&
    prevLast.active === nextLast.active &&
    (prevLast.representativeOp as { dt?: number }).dt ===
      (nextLast.representativeOp as { dt?: number }).dt
  );
}

type ReplayOpts = {
  signal: AbortSignal;
  onProgress: (done: number, total: number) => void;
};

function createBoundFieldControl(
  field: TimelineFieldSchema,
  row: TimelineRow,
  engine: SimulationEngine,
  runAction: (label: string, fn: (opts: ReplayOpts) => Promise<void>) => void,
  onResync: () => void,
  onNotice?: (message: string) => void,
): HTMLElement {
  const wrap = document.createElement('label');
  wrap.className = 'timeline-field';

  const lbl = document.createElement('span');
  lbl.className = 'timeline-field-label';
  lbl.textContent = field.label;
  wrap.appendChild(lbl);

  const commit = (val: string | number | boolean) => {
    runAction('Timeline edit', (opts) =>
      engine.editTimelineOp(row.startIndex, row.endIndex, field.key, val, opts),
    );
  };

  if (field.type === 'select') {
    const sel = document.createElement('select');
    sel.className = 'timeline-input';
    sel.dataset.timelineField = field.key;
    for (const opt of field.options ?? []) {
      const o = document.createElement('option');
      o.value = String(opt.value);
      o.textContent = opt.label;
      if (String(opt.value) === String(field.value)) o.selected = true;
      sel.appendChild(o);
    }
    sel.addEventListener('change', () => {
      const firstVal = field.options?.[0]?.value;
      const parsed = typeof firstVal === 'number' ? Number(sel.value) : sel.value;
      commit(parsed);
    });
    wrap.appendChild(sel);
  } else if (field.type === 'boolean') {
    const chk = document.createElement('input');
    chk.type = 'checkbox';
    chk.className = 'timeline-checkbox';
    chk.dataset.timelineField = field.key;
    chk.checked = Boolean(field.value);
    chk.addEventListener('change', () => commit(chk.checked));
    wrap.appendChild(chk);
  } else {
    const inp = document.createElement('input');
    inp.type = 'number';
    inp.className = 'timeline-input';
    inp.dataset.timelineField = field.key;
    if (field.min !== undefined) inp.min = String(field.min);
    if (field.max !== undefined) inp.max = String(field.max);
    if (field.step !== undefined) inp.step = String(field.step);
    inp.value = String(field.value);
    inp.addEventListener('change', () => {
      const trimmed = inp.value.trim();
      const num = trimmed === '' ? Number.NaN : Number(trimmed);
      if (!Number.isFinite(num)) {
        onNotice?.(`Invalid number for ${field.label}.`);
        onResync();
        return;
      }
      if (field.min !== undefined && num < field.min) {
        onNotice?.(`${field.label} must be at least ${field.min}.`);
        onResync();
        return;
      }
      if (field.max !== undefined && num > field.max) {
        onNotice?.(`${field.label} must be at most ${field.max}.`);
        onResync();
        return;
      }
      commit(num);
    });
    wrap.appendChild(inp);
  }

  return wrap;
}

export function createTimelineDrawer(
  host: HTMLElement,
  engine: SimulationEngine,
  onNotice?: (message: string) => void,
  onVisibilityChange?: () => void,
): TimelineDrawerController {
  const panel = document.createElement('section');
  panel.id = 'timeline-dock';
  panel.className = 'dock-panel';
  panel.setAttribute('aria-label', 'Operation timeline');
  panel.hidden = true;

  const header = document.createElement('div');
  header.className = 'dock-header';

  const titleWrap = document.createElement('div');
  titleWrap.className = 'dock-title-wrap';
  const title = document.createElement('span');
  title.className = 'dock-title';
  title.textContent = 'TIMELINE';
  const countBadge = document.createElement('span');
  countBadge.className = 'dock-badge';
  countBadge.textContent = '0';
  titleWrap.append(title, countBadge);

  const headerActions = document.createElement('div');
  headerActions.className = 'dock-header-actions';

  const liveBtn = document.createElement('button');
  liveBtn.type = 'button';
  liveBtn.className = 'dock-mini-btn dock-mini-btn--accent';
  liveBtn.textContent = 'Live';
  liveBtn.title = 'Jump back to the end of the timeline';
  liveBtn.hidden = true;
  liveBtn.addEventListener('click', () => {
    runAction('Scrub', (opts) => engine.scrubTimeline(null, opts));
  });

  const closeBtn = document.createElement('button');
  closeBtn.type = 'button';
  closeBtn.className = 'dock-close-btn';
  closeBtn.textContent = '×';
  closeBtn.title = 'Close timeline (H)';
  closeBtn.setAttribute('aria-label', 'Close timeline');
  closeBtn.addEventListener('click', () => setOpen(false));

  headerActions.append(liveBtn, closeBtn);
  header.append(titleWrap, headerActions);

  const progressBar = document.createElement('div');
  progressBar.className = 'timeline-progress';
  progressBar.hidden = true;
  const progressLabel = document.createElement('span');
  progressLabel.className = 'timeline-progress-label';
  progressLabel.textContent = 'Replaying…';
  const cancelBtn = document.createElement('button');
  cancelBtn.type = 'button';
  cancelBtn.className = 'dock-mini-btn dock-mini-btn--danger';
  cancelBtn.dataset.timelineAction = 'cancel';
  cancelBtn.textContent = 'Cancel';
  cancelBtn.title = 'Cancel in-progress timeline replay';
  progressBar.append(progressLabel, cancelBtn);

  const listEl = document.createElement('div');
  listEl.className = 'timeline-list';

  panel.append(header, progressBar, listEl);
  host.appendChild(panel);

  let expandedRowId: string | null = null;
  let lastSnap: TimelineUiSnapshot | null = null;
  let lastKey = '';
  let lastExpandedRendered: string | null = null;
  let trailingSummaryEl: HTMLElement | null = null;
  let trailingStepInputEl: HTMLInputElement | null = null;
  let lastTrailingStepDt: number | undefined = undefined;
  let lastStepTickMs = 0;
  let activeAbort: AbortController | null = null;

  cancelBtn.addEventListener('click', () => {
    if (!activeAbort) return;
    activeAbort.abort();
    cancelBtn.disabled = true;
    progressLabel.textContent = 'Cancelling…';
  });

  const isOpen = () => !panel.hidden;

  const setOpen = (open: boolean) => {
    if (panel.hidden === !open) return;
    panel.hidden = !open;
    if (open) sync('full');
    onVisibilityChange?.();
  };

  const toggle = () => setOpen(!isOpen());

  const runAction = (label: string, fn: (opts: ReplayOpts) => Promise<void>) => {
    if (activeAbort !== null) return;
    const controller = new AbortController();
    activeAbort = controller;
    progressLabel.textContent = 'Replaying…';
    cancelBtn.disabled = false;
    progressBar.hidden = false;
    void fn({
      signal: controller.signal,
      onProgress: (done, total) => {
        if (controller.signal.aborted) return;
        progressLabel.textContent = `Replaying ${done}/${total}…`;
      },
    })
      .then(() => engine.render())
      .catch((err) => {
        if (controller.signal.aborted) {
          onNotice?.('Timeline replay cancelled.');
        } else {
          onNotice?.(`${label} failed: ${err instanceof Error ? err.message : String(err)}`);
        }
      })
      .finally(() => {
        activeAbort = null;
        progressBar.hidden = true;
        cancelBtn.disabled = false;
        sync('full');
      });
  };

  const sync = (hint: 'step-tick' | 'full' = 'full') => {
    if (!isOpen()) return;

    // O(1) zero-clone fast path for running frames (throttled ~8 Hz)
    if (hint === 'step-tick' && lastSnap !== null && trailingSummaryEl !== null) {
      const now = performance.now();
      if (now - lastStepTickMs < 120) return;
      const tick = engine.getTrailingStepTick();
      const lastRow = lastSnap.rows[lastSnap.rows.length - 1];
      if (
        tick !== null &&
        lastRow &&
        lastRow.type === 'step' &&
        lastRow.endIndex === tick.index &&
        lastTrailingStepDt === tick.dt
      ) {
        lastStepTickMs = now;
        trailingSummaryEl.textContent = formatStepSummary(tick.count, tick.dt);
        if (trailingStepInputEl && document.activeElement !== trailingStepInputEl) {
          trailingStepInputEl.value = String(tick.count);
        }
        return;
      }
    }

    lastStepTickMs = 0;
    const snap = engine.getTimelineUiSnapshot();
    const activeCount = snap.rows.filter((r) => r.active && !r.disabled).length;
    countBadge.textContent = `${activeCount}/${snap.rows.length}`;
    liveBtn.hidden = snap.headIndex === null;

    if (isTrailingStepCountOnlyChange(lastSnap, snap, lastExpandedRendered, expandedRowId)) {
      const lastRow = snap.rows[snap.rows.length - 1];
      if (trailingSummaryEl) {
        trailingSummaryEl.textContent = lastRow.summary;
      }
      if (trailingStepInputEl && document.activeElement !== trailingStepInputEl) {
        const countField = lastRow.fields.find((f) => f.key === 'count');
        if (countField) {
          trailingStepInputEl.value = String(countField.value);
        }
      }
      lastTrailingStepDt = (lastRow.representativeOp as { dt?: number }).dt;
      lastSnap = snap;
      lastKey = buildStructureKey(snap, expandedRowId);
      return;
    }

    const nextKey = buildStructureKey(snap, expandedRowId);
    if (nextKey === lastKey) return;

    trailingSummaryEl = null;
    trailingStepInputEl = null;
    lastTrailingStepDt = undefined;

    const frag = document.createDocumentFragment();
    snap.rows.forEach((row, idx) => {
      const rowEl = document.createElement('div');
      rowEl.className = 'timeline-row';
      if (row.locked) rowEl.classList.add('is-locked');
      if (row.disabled) rowEl.classList.add('is-disabled');
      if (!row.active) rowEl.classList.add('is-future');
      if (snap.headIndex !== null && row.endIndex === snap.headIndex) {
        rowEl.classList.add('is-head');
      }
      rowEl.dataset.timelineRow = row.id;
      rowEl.dataset.timelineStart = String(row.startIndex);
      rowEl.dataset.timelineEnd = String(row.endIndex);
      rowEl.dataset.timelineType = row.type;

      const main = document.createElement('div');
      main.className = 'timeline-row-main';

      const scrubBtn = document.createElement('button');
      scrubBtn.type = 'button';
      scrubBtn.className = 'timeline-scrub-btn';
      scrubBtn.dataset.timelineAction = 'scrub';
      scrubBtn.title = 'Scrub playback to this step';
      const labelEl = document.createElement('span');
      labelEl.className = 'timeline-row-label';
      labelEl.textContent = row.label;
      const summaryEl = document.createElement('span');
      summaryEl.className = 'timeline-row-summary';
      summaryEl.textContent = row.summary;
      scrubBtn.append(labelEl, summaryEl);
      scrubBtn.addEventListener('click', () => {
        const target =
          idx === snap.rows.length - 1 ? null : Math.max(row.endIndex, snap.lockedPrefixLength - 1);
        runAction('Scrub', (opts) => engine.scrubTimeline(target, opts));
      });
      main.appendChild(scrubBtn);

      if (idx === snap.rows.length - 1 && row.type === 'step') {
        trailingSummaryEl = summaryEl;
        lastTrailingStepDt = (row.representativeOp as { dt?: number }).dt;
      }

      const actions = document.createElement('div');
      actions.className = 'timeline-row-actions';

      if (row.editable) {
        const expandBtn = document.createElement('button');
        expandBtn.type = 'button';
        expandBtn.className = 'timeline-icon-btn';
        expandBtn.dataset.timelineAction = 'expand';
        const isExpanded = expandedRowId === row.id;
        expandBtn.classList.toggle('active', isExpanded);
        expandBtn.textContent = isExpanded ? '▾' : '▸';
        expandBtn.title = isExpanded ? 'Hide parameters' : 'Edit parameters';
        expandBtn.addEventListener('click', () => {
          expandedRowId = expandedRowId === row.id ? null : row.id;
          sync('full');
        });
        actions.appendChild(expandBtn);
      }

      if (!row.locked) {
        const toggleBtn = document.createElement('button');
        toggleBtn.type = 'button';
        toggleBtn.className = 'timeline-icon-btn';
        toggleBtn.dataset.timelineAction = 'toggle';
        toggleBtn.textContent = row.disabled ? '○' : '●';
        toggleBtn.title = row.disabled ? 'Unmute operation' : 'Mute operation';
        toggleBtn.addEventListener('click', () => {
          runAction('Toggle', (opts) =>
            engine.toggleTimelineOp(row.startIndex, row.endIndex, undefined, opts),
          );
        });
        actions.appendChild(toggleBtn);

        const prevRow = idx > 0 ? snap.rows[idx - 1] : null;
        const canUp = prevRow !== null && !prevRow.locked;
        const upBtn = document.createElement('button');
        upBtn.type = 'button';
        upBtn.className = 'timeline-icon-btn';
        upBtn.dataset.timelineAction = 'up';
        upBtn.textContent = '↑';
        upBtn.title = 'Move up';
        upBtn.disabled = !canUp;
        if (prevRow && canUp) {
          upBtn.addEventListener('click', () => {
            runAction('Move up', (opts) =>
              engine.moveTimelineRow(row.startIndex, row.endIndex, prevRow.startIndex, opts),
            );
          });
        }
        actions.appendChild(upBtn);

        const nextRow = idx + 1 < snap.rows.length ? snap.rows[idx + 1] : null;
        const downBtn = document.createElement('button');
        downBtn.type = 'button';
        downBtn.className = 'timeline-icon-btn';
        downBtn.dataset.timelineAction = 'down';
        downBtn.textContent = '↓';
        downBtn.title = 'Move down';
        downBtn.disabled = nextRow === null;
        if (nextRow) {
          downBtn.addEventListener('click', () => {
            runAction('Move down', (opts) =>
              engine.moveTimelineRow(row.startIndex, row.endIndex, nextRow.endIndex + 1, opts),
            );
          });
        }
        actions.appendChild(downBtn);

        const delBtn = document.createElement('button');
        delBtn.type = 'button';
        delBtn.className = 'timeline-icon-btn timeline-icon-btn--danger';
        delBtn.dataset.timelineAction = 'delete';
        delBtn.textContent = '×';
        delBtn.title = 'Delete operation';
        delBtn.addEventListener('click', () => {
          if (expandedRowId === row.id) expandedRowId = null;
          runAction('Delete', (opts) => engine.deleteTimelineOp(row.startIndex, row.endIndex, opts));
        });
        actions.appendChild(delBtn);
      } else {
        const lockTag = document.createElement('span');
        lockTag.className = 'timeline-lock-tag';
        lockTag.title = 'Locked setup operation';
        lockTag.textContent = 'lock';
        actions.appendChild(lockTag);
      }

      main.appendChild(actions);
      rowEl.appendChild(main);

      if (expandedRowId === row.id && row.editable) {
        const inspector = document.createElement('div');
        inspector.className = 'timeline-inspector';
        for (const field of row.fields) {
          const ctrl = createBoundFieldControl(
            field,
            row,
            engine,
            runAction,
            () => {
              lastKey = '';
              lastSnap = null;
              sync('full');
            },
            onNotice,
          );
          if (idx === snap.rows.length - 1 && row.type === 'step' && field.key === 'count') {
            trailingStepInputEl = ctrl.querySelector('input');
          }
          inspector.appendChild(ctrl);
        }
        rowEl.appendChild(inspector);
      }

      frag.appendChild(rowEl);
    });

    listEl.replaceChildren(frag);
    lastSnap = snap;
    lastKey = nextKey;
    lastExpandedRendered = expandedRowId;
  };

  return { sync, isOpen, setOpen, toggle };
}
