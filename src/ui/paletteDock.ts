/**
 * Milestone 6: Visual Kubelka-Munk pigment palette dock.
 * Displays 8 paper-to-masstone gradient wells, Auto cycle chip, Paper color chip,
 * Num Colors stepper, Shuffle button, curated preset pills, and a live-preview inline inspector.
 */

import type { SimulationEngine } from '../sim/engine';
import { CURATED_PALETTES, computePigmentSwatchPreview } from '../sim/kubelkaMunk';
import { MAX_PIGMENTS, clonePigments, type PigmentSpec } from '../sim/types';

export interface PaletteDockController {
  sync(): void;
  isOpen(): boolean;
  setOpen(open: boolean): void;
  toggle(): void;
}

const DESKTOP_OPEN_MIN_W = 1180;
const DESKTOP_OPEN_MIN_H = 640;

export function createPaletteDock(
  host: HTMLElement,
  engine: SimulationEngine,
  onNotice?: (message: string) => void,
  onVisibilityChange?: () => void,
): PaletteDockController {
  const panel = document.createElement('section');
  panel.id = 'palette-dock';
  panel.className = 'dock-panel';
  panel.setAttribute('aria-label', 'Pigment palette');
  panel.hidden = !(window.innerWidth >= DESKTOP_OPEN_MIN_W && window.innerHeight >= DESKTOP_OPEN_MIN_H);

  let previewActive = false;
  let draftPigments: PigmentSpec[] | null = null;
  let draftPaperColor: string | null = null;
  const resetDraft = (cancelRenderer = false) => {
    draftPigments = null;
    draftPaperColor = null;
    previewActive = false;
    if (cancelRenderer) engine.cancelPalettePreview();
  };

  // Header
  const header = document.createElement('div');
  header.className = 'dock-header';

  const titleWrap = document.createElement('div');
  titleWrap.className = 'dock-title-wrap';
  const title = document.createElement('span');
  title.className = 'dock-title';
  title.textContent = 'PALETTE';
  const countBadge = document.createElement('span');
  countBadge.className = 'dock-badge';
  titleWrap.append(title, countBadge);

  const headerActions = document.createElement('div');
  headerActions.className = 'dock-header-actions';

  const shuffleBtn = document.createElement('button');
  shuffleBtn.type = 'button';
  shuffleBtn.className = 'dock-mini-btn';
  shuffleBtn.textContent = 'Shuffle';
  shuffleBtn.title = 'Generate deterministic harmonious marbling palette';
  shuffleBtn.addEventListener('click', () => {
    resetDraft(previewActive);
    const opt = engine.getConfig().opticalMode;
    const style = opt === 'turbulent' ? 'jovian' : 'marbling';
    void engine
      .refreshColors(style)
      .then(() => engine.render())
      .catch((err) => {
        onNotice?.(`Shuffle failed: ${err instanceof Error ? err.message : String(err)}`);
      });
  });

  const closeBtn = document.createElement('button');
  closeBtn.type = 'button';
  closeBtn.className = 'dock-close-btn';
  closeBtn.textContent = '×';
  closeBtn.title = 'Close palette dock (C)';
  closeBtn.setAttribute('aria-label', 'Close palette dock');
  closeBtn.addEventListener('click', () => setOpen(false));

  headerActions.append(shuffleBtn, closeBtn);
  header.append(titleWrap, headerActions);

  // Curated preset pills
  const pillsEl = document.createElement('div');
  pillsEl.className = 'palette-pills';
  const pillButtons = new Map<string, HTMLButtonElement>();
  for (const preset of CURATED_PALETTES) {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'palette-pill';
    btn.dataset.curatedPalette = preset.id;
    btn.textContent = preset.name;
    btn.title = `Apply ${preset.name} palette`;
    btn.addEventListener('click', () => {
      resetDraft(previewActive);
      const nextPigments = clonePigments(preset.pigments);
      void engine
        .applyOp({
          type: 'set-palette',
          pigments: nextPigments,
          paperColor: preset.paperColor,
          numColors: preset.numColors,
        })
        .then(() => engine.render())
        .catch((err) => {
          onNotice?.(`Palette failed: ${err instanceof Error ? err.message : String(err)}`);
        });
    });
    pillsEl.appendChild(btn);
    pillButtons.set(preset.id, btn);
  }

  // 8 visual Kubelka-Munk swatch wells
  const wellsGrid = document.createElement('div');
  wellsGrid.className = 'palette-wells';
  const wellButtons: HTMLButtonElement[] = [];
  let selectedSlot = 0;

  for (let i = 0; i < MAX_PIGMENTS; i++) {
    const well = document.createElement('button');
    well.type = 'button';
    well.className = 'palette-well';
    well.dataset.pigmentSlot = String(i);
    well.title = `Pigment ${i + 1}`;
    const idxTag = document.createElement('span');
    idxTag.className = 'palette-well-idx';
    idxTag.textContent = String(i + 1);
    well.appendChild(idxTag);
    well.addEventListener('click', () => {
      resetDraft(previewActive);
      selectedSlot = i;
      void engine
        .setConfig({ activePigment: i }, false)
        .then(() => {
          sync();
        })
        .catch((err) => {
          onNotice?.(`Select pigment failed: ${err instanceof Error ? err.message : String(err)}`);
        });
    });
    wellsGrid.appendChild(well);
    wellButtons.push(well);
  }

  // Utility row: Auto chip, Paper chip, Num Colors stepper
  const metaRow = document.createElement('div');
  metaRow.className = 'palette-meta-row';

  const autoChip = document.createElement('button');
  autoChip.type = 'button';
  autoChip.className = 'dock-mini-btn palette-auto-btn';
  autoChip.dataset.pigmentSlot = '-1';
  autoChip.textContent = 'Auto';
  autoChip.title = 'Cycle automatically through active colors';
  autoChip.addEventListener('click', () => {
    resetDraft(previewActive);
    void engine
      .setConfig({ activePigment: -1 }, false)
      .then(() => sync())
      .catch((err) => {
        onNotice?.(`Auto cycle failed: ${err instanceof Error ? err.message : String(err)}`);
      });
  });

  const paperWrap = document.createElement('label');
  paperWrap.className = 'palette-paper-chip';
  paperWrap.title = 'Tray paper reflectance color';
  const paperInput = document.createElement('input');
  paperInput.type = 'color';
  paperInput.className = 'palette-color-input';
  paperInput.dataset.paletteField = 'paperColor';
  const paperLabel = document.createElement('span');
  paperLabel.textContent = 'Paper';
  paperWrap.append(paperInput, paperLabel);

  const stepper = document.createElement('div');
  stepper.className = 'palette-stepper';
  stepper.title = 'Number of pigments in auto-cycle';
  const decBtn = document.createElement('button');
  decBtn.type = 'button';
  decBtn.className = 'dock-mini-btn palette-step-btn';
  decBtn.textContent = '−';
  decBtn.setAttribute('aria-label', 'Decrease number of colors');
  const numVal = document.createElement('span');
  numVal.className = 'palette-step-val';
  const incBtn = document.createElement('button');
  incBtn.type = 'button';
  incBtn.className = 'dock-mini-btn palette-step-btn';
  incBtn.textContent = '+';
  incBtn.setAttribute('aria-label', 'Increase number of colors');
  stepper.append(decBtn, numVal, incBtn);

  const setNumColors = (delta: number) => {
    resetDraft(previewActive);
    const cfg = engine.getConfig();
    const next = Math.max(1, Math.min(MAX_PIGMENTS, cfg.numColors + delta));
    if (next === cfg.numColors) return;
    void engine
      .applyOp({
        type: 'set-palette',
        pigments: clonePigments(cfg.pigments),
        paperColor: cfg.paperColor,
        numColors: next,
      })
      .then(() => engine.render())
      .catch((err) => {
        onNotice?.(`Color count failed: ${err instanceof Error ? err.message : String(err)}`);
      });
  };
  decBtn.addEventListener('click', () => setNumColors(-1));
  incBtn.addEventListener('click', () => setNumColors(1));

  metaRow.append(autoChip, paperWrap, stepper);

  // Inline inspector for selected slot
  const inspector = document.createElement('div');
  inspector.className = 'palette-inspector';

  const colorRow = document.createElement('div');
  colorRow.className = 'palette-insp-head';
  const slotTitle = document.createElement('span');
  slotTitle.className = 'palette-insp-title';
  const colorPicker = document.createElement('input');
  colorPicker.type = 'color';
  colorPicker.className = 'palette-color-input palette-color-input--lg';
  colorPicker.dataset.paletteField = 'color';
  const hexReadout = document.createElement('span');
  hexReadout.className = 'palette-hex';
  colorRow.append(slotTitle, colorPicker, hexReadout);

  const makeSlider = (
    key: 'opacity' | 'density' | 'viscosity' | 'surfactant',
    labelText: string,
    min: number,
    max: number,
    step: number,
  ) => {
    const row = document.createElement('label');
    row.className = 'palette-slider-row';
    const lbl = document.createElement('span');
    lbl.className = 'palette-slider-label';
    lbl.textContent = labelText;
    const inp = document.createElement('input');
    inp.type = 'range';
    inp.className = 'palette-slider';
    inp.dataset.paletteField = key;
    inp.min = String(min);
    inp.max = String(max);
    inp.step = String(step);
    const valEl = document.createElement('span');
    valEl.className = 'palette-slider-val';
    row.append(lbl, inp, valEl);
    return { row, inp, valEl };
  };

  const opacityCtrl = makeSlider('opacity', 'Opacity', 0, 1, 0.02);
  const densityCtrl = makeSlider('density', 'Density', -1, 1, 0.05);
  const viscCtrl = makeSlider('viscosity', 'Visc', 0, 2, 0.05);
  const surfCtrl = makeSlider('surfactant', 'Ox-gall', 0, 3, 0.05);

  inspector.append(
    colorRow,
    opacityCtrl.row,
    densityCtrl.row,
    viscCtrl.row,
    surfCtrl.row,
  );

  // Preview/commit helpers
  const ensureDraft = () => {
    const cfg = engine.getConfig();
    if (!draftPigments) draftPigments = clonePigments(cfg.pigments);
    if (draftPaperColor === null) draftPaperColor = cfg.paperColor;
    return { pigments: draftPigments, paperColor: draftPaperColor };
  };

  const applyWellVisual = (slot: number, spec: PigmentSpec, paperColor: string) => {
    const well = wellButtons[slot];
    if (!well) return;
    const preview = computePigmentSwatchPreview(spec, paperColor);
    well.style.background = `linear-gradient(135deg, ${preview.thinHex} 0%, ${preview.midHex} 55%, ${preview.thickHex} 100%)`;
    well.title = `Pigment ${slot + 1} (${spec.color}, op=${spec.opacity.toFixed(2)})`;
  };

  const emitPreview = () => {
    if (!draftPigments || draftPaperColor === null) return;
    previewActive = true;
    applyWellVisual(selectedSlot, draftPigments[selectedSlot], draftPaperColor);
    engine.previewPalette(draftPigments, draftPaperColor);
  };

  const commitDraft = () => {
    if (!draftPigments || draftPaperColor === null) return;
    const pigmentsToCommit = clonePigments(draftPigments);
    const paperToCommit = draftPaperColor;
    resetDraft(false);
    void engine
      .applyOp({
        type: 'set-palette',
        pigments: pigmentsToCommit,
        paperColor: paperToCommit,
        numColors: engine.getConfig().numColors,
      })
      .then(() => engine.render())
      .catch((err) => {
        engine.cancelPalettePreview();
        onNotice?.(`Palette update failed: ${err instanceof Error ? err.message : String(err)}`);
        sync();
      });
  };

  const draftMatchesCommitted = (): boolean => {
    if (!draftPigments || draftPaperColor === null) return true;
    const cfg = engine.getConfig();
    if (normalizeHex6(draftPaperColor) !== normalizeHex6(cfg.paperColor)) return false;
    for (let i = 0; i < MAX_PIGMENTS; i++) {
      const a = draftPigments[i];
      const b = cfg.pigments[i];
      if (!a || !b) return false;
      if (normalizeHex6(a.color) !== normalizeHex6(b.color)) return false;
      if (
        Math.abs(a.opacity - b.opacity) > 1e-6 ||
        Math.abs(a.density - b.density) > 1e-6 ||
        Math.abs(a.viscosity - b.viscosity) > 1e-6 ||
        Math.abs(a.surfactant - b.surfactant) > 1e-6
      ) {
        return false;
      }
    }
    return true;
  };

  const resetIfDraftUnchanged = () => {
    if (previewActive && draftMatchesCommitted()) {
      resetDraft(true);
      sync();
    }
  };

  paperInput.addEventListener('input', () => {
    const draft = ensureDraft();
    draft.paperColor = paperInput.value;
    for (let i = 0; i < MAX_PIGMENTS; i++) {
      applyWellVisual(i, draft.pigments[i], draft.paperColor);
    }
    engine.previewPalette(draft.pigments, draft.paperColor);
    previewActive = true;
  });
  paperInput.addEventListener('change', () => {
    const draft = ensureDraft();
    draft.paperColor = paperInput.value;
    commitDraft();
  });
  paperInput.addEventListener('cancel', () => {
    resetDraft(true);
    sync();
  });
  paperInput.addEventListener('blur', resetIfDraftUnchanged);

  colorPicker.addEventListener('input', () => {
    const draft = ensureDraft();
    draft.pigments[selectedSlot].color = colorPicker.value;
    hexReadout.textContent = colorPicker.value.toLowerCase();
    emitPreview();
  });
  colorPicker.addEventListener('change', () => {
    const draft = ensureDraft();
    draft.pigments[selectedSlot].color = colorPicker.value;
    commitDraft();
  });
  colorPicker.addEventListener('cancel', () => {
    resetDraft(true);
    sync();
  });
  colorPicker.addEventListener('blur', resetIfDraftUnchanged);

  const wireSlider = (
    ctrl: ReturnType<typeof makeSlider>,
    key: 'opacity' | 'density' | 'viscosity' | 'surfactant',
  ) => {
    ctrl.inp.addEventListener('input', () => {
      const draft = ensureDraft();
      const v = Number(ctrl.inp.value);
      draft.pigments[selectedSlot][key] = v;
      ctrl.valEl.textContent = v.toFixed(2);
      previewActive = true;
      if (key === 'opacity') emitPreview();
    });
    ctrl.inp.addEventListener('change', () => {
      const draft = ensureDraft();
      draft.pigments[selectedSlot][key] = Number(ctrl.inp.value);
      commitDraft();
    });
    ctrl.inp.addEventListener('pointerup', resetIfDraftUnchanged);
    ctrl.inp.addEventListener('keyup', resetIfDraftUnchanged);
    ctrl.inp.addEventListener('blur', resetIfDraftUnchanged);
  };
  wireSlider(opacityCtrl, 'opacity');
  wireSlider(densityCtrl, 'density');
  wireSlider(viscCtrl, 'viscosity');
  wireSlider(surfCtrl, 'surfactant');

  // Insert as first child of #left-rail so Palette sits neatly above Timeline
  panel.append(header, pillsEl, wellsGrid, metaRow, inspector);
  if (host.firstChild) {
    host.insertBefore(panel, host.firstChild);
  } else {
    host.appendChild(panel);
  }

  let userToggled = false;
  const isOpen = () => !panel.hidden;

  const setOpen = (open: boolean, fromUser = true) => {
    if (fromUser) userToggled = true;
    if (panel.hidden === !open) return;
    panel.hidden = !open;
    if (!open && previewActive) {
      resetDraft(true);
    }
    if (open) sync();
    onVisibilityChange?.();
  };

  const toggle = () => setOpen(!isOpen(), true);

  window.addEventListener('resize', () => {
    if (userToggled) return;
    const shouldShow = window.innerWidth >= DESKTOP_OPEN_MIN_W && window.innerHeight >= DESKTOP_OPEN_MIN_H;
    setOpen(shouldShow, false);
  });

  const sync = () => {
    if (previewActive) return;
    const cfg = engine.getConfig();
    if (cfg.activePigment >= 0 && cfg.activePigment < MAX_PIGMENTS) {
      selectedSlot = cfg.activePigment;
    }

    countBadge.textContent = `${cfg.numColors}c`;
    numVal.textContent = String(cfg.numColors);
    autoChip.classList.toggle('active', cfg.activePigment < 0);
    paperInput.value = normalizeHex6(cfg.paperColor);

    for (let i = 0; i < MAX_PIGMENTS; i++) {
      const well = wellButtons[i];
      applyWellVisual(i, cfg.pigments[i], cfg.paperColor);
      well.classList.toggle('is-active', cfg.activePigment === i);
      well.classList.toggle('is-selected', selectedSlot === i);
      well.classList.toggle('is-in-cycle', i < cfg.numColors);
    }

    for (const preset of CURATED_PALETTES) {
      const match =
        preset.paperColor.toLowerCase() === cfg.paperColor.toLowerCase() &&
        preset.numColors === cfg.numColors &&
        preset.pigments.every(
          (p, idx) =>
            p.color.toLowerCase() === cfg.pigments[idx]?.color.toLowerCase() &&
            Math.abs(p.opacity - (cfg.pigments[idx]?.opacity ?? -1)) < 0.015,
        );
      pillButtons.get(preset.id)?.classList.toggle('active', match);
    }

    const activeSpec = cfg.pigments[selectedSlot] ?? cfg.pigments[0];
    slotTitle.textContent = `Slot ${selectedSlot + 1}`;
    colorPicker.value = normalizeHex6(activeSpec.color);
    hexReadout.textContent = normalizeHex6(activeSpec.color);

    opacityCtrl.inp.value = String(activeSpec.opacity);
    opacityCtrl.valEl.textContent = activeSpec.opacity.toFixed(2);
    densityCtrl.inp.value = String(activeSpec.density);
    densityCtrl.valEl.textContent = activeSpec.density.toFixed(2);
    viscCtrl.inp.value = String(activeSpec.viscosity);
    viscCtrl.valEl.textContent = activeSpec.viscosity.toFixed(2);
    surfCtrl.inp.value = String(activeSpec.surfactant);
    surfCtrl.valEl.textContent = activeSpec.surfactant.toFixed(2);
  };

  sync();
  return { sync, isOpen, setOpen, toggle };
}

function normalizeHex6(hex: string): string {
  const clean = hex.trim().replace(/^#/, '');
  if (/^[0-9a-fA-F]{3}$/.test(clean)) {
    return `#${clean[0]}${clean[0]}${clean[1]}${clean[1]}${clean[2]}${clean[2]}`.toLowerCase();
  }
  if (/^[0-9a-fA-F]{6}$/.test(clean)) {
    return `#${clean}`.toLowerCase();
  }
  return '#888888';
}
