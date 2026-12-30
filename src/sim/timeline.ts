/**
 * Milestone 6: Pure non-destructive operation timeline model, row collapsing, editable field
 * schemas, and immutable edit/toggle/delete/reorder/scrub helpers.
 * Zero DOM or WebGPU dependencies.
 */

import { validateRecipeOp } from './validation';
import {
  VALID_COMB_MODES,
  VALID_COMB_PATTERNS,
  VALID_DROP_MODES,
  VALID_PRESETS,
  VALID_VELOCITY_BRUSH_MODES,
  VALID_VELOCITY_FIELD_BLENDS,
  VALID_WORKFLOWS,
  type RecipeOp,
} from './types';

export type TimelineFieldType = 'number' | 'select' | 'boolean';

export interface TimelineFieldOption {
  label: string;
  value: string | number;
}

export interface TimelineFieldSchema {
  key: string;
  label: string;
  type: TimelineFieldType;
  min?: number;
  max?: number;
  step?: number;
  options?: readonly TimelineFieldOption[];
  value: string | number | boolean;
}

export interface TimelineRow {
  id: string;
  startIndex: number;
  endIndex: number;
  opCount: number;
  type: RecipeOp['type'];
  label: string;
  summary: string;
  locked: boolean;
  disabled: boolean;
  active: boolean;
  editable: boolean;
  fields: TimelineFieldSchema[];
  representativeOp: RecipeOp;
}

export interface TimelineSnapshot {
  ops: RecipeOp[];
  rows: TimelineRow[];
  disabledIndices: number[];
  headIndex: number | null;
  lockedPrefixLength: number;
}

/** Lightweight UI projection omitting raw `ops` and heavy `apply-velocity-field` vectors. */
export interface TimelineUiSnapshot {
  rows: TimelineRow[];
  disabledIndices: number[];
  headIndex: number | null;
  lockedPrefixLength: number;
  opCount: number;
}

const PIGMENT_OPTIONS: readonly TimelineFieldOption[] = [
  { label: 'Clear (Ox-gall)', value: -1 },
  ...Array.from({ length: 8 }, (_, i) => ({ label: `Pigment ${i + 1}`, value: i })),
];

const PIGMENT_ONLY_OPTIONS: readonly TimelineFieldOption[] = Array.from({ length: 8 }, (_, i) => ({
  label: `Pigment ${i + 1}`,
  value: i,
}));

const COMB_PATTERN_OPTIONS: readonly TimelineFieldOption[] = VALID_COMB_PATTERNS.map((p) => ({
  label: p,
  value: p,
}));

const COMB_MODE_OPTIONS: readonly TimelineFieldOption[] = VALID_COMB_MODES.map((m) => ({
  label: m,
  value: m,
}));

const DROP_MODE_OPTIONS: readonly TimelineFieldOption[] = VALID_DROP_MODES.map((m) => ({
  label: m,
  value: m,
}));

const PRESET_OPTIONS: readonly TimelineFieldOption[] = VALID_PRESETS.map((p) => ({
  label: p,
  value: p,
}));

const WORKFLOW_OPTIONS: readonly TimelineFieldOption[] = VALID_WORKFLOWS.map((w) => ({
  label: w,
  value: w,
}));

const VEL_BRUSH_MODE_OPTIONS: readonly TimelineFieldOption[] = VALID_VELOCITY_BRUSH_MODES.map((m) => ({
  label: m,
  value: m,
}));

const VEL_BLEND_OPTIONS: readonly TimelineFieldOption[] = VALID_VELOCITY_FIELD_BLENDS.map((b) => ({
  label: b,
  value: b,
}));

/**
 * Returns the length of the leading immutable setup prefix (`config + preset/workflow` or bare
 * `preset/workflow`) that cannot be deleted, muted, or reordered without breaking replay base state.
 */
export function computeLockedPrefixLength(ops: readonly RecipeOp[]): number {
  if (ops.length === 0) return 0;
  const first = ops[0];
  const second = ops[1];
  if (first.type === 'config' && second && (second.type === 'preset' || second.type === 'workflow')) {
    return 2;
  }
  if (first.type === 'preset' || first.type === 'workflow') {
    return 1;
  }
  return 0;
}

function fmt(n: number | undefined, digits = 2): string {
  if (n === undefined || !Number.isFinite(n)) return 'auto';
  return Number(n.toFixed(digits)).toString();
}

/**
 * Computes the area-equivalent combined radius `sqrt(sum(r_i^2))` for a grouped concentric `drop`
 * stroke (e.g. a press-and-hold Suminagashi ring) across `[startIndex, endIndex]`.
 */
export function computeGroupedDropEffectiveRadius(
  ops: readonly RecipeOp[],
  startIndex: number,
  endIndex: number,
): number {
  let r2Sum = 0;
  for (let i = startIndex; i <= endIndex; i++) {
    const op = ops[i];
    if (op && op.type === 'drop' && Number.isFinite(op.radius) && op.radius > 0) {
      r2Sum += op.radius * op.radius;
    }
  }
  return Math.sqrt(r2Sum);
}

/**
 * Derives whether the next contact Suminagashi touch should deposit clear surfactant (`true`)
 * or ink (`false`) from the most recent active contact-hold drop stroke in the recipe log.
 */
export function inferSumiNextIsClearFromOps(
  ops: readonly RecipeOp[],
  disabledIndices: ReadonlySet<number> = new Set(),
  headIndex: number | null = null,
): boolean {
  if (ops.length === 0) return false;
  const limit =
    headIndex !== null ? Math.min(ops.length - 1, Math.floor(headIndex)) : ops.length - 1;
  for (let i = limit; i >= 0; i--) {
    if (disabledIndices.has(i)) continue;
    const op = ops[i];
    if (
      op.type === 'clear-ink' ||
      op.type === 'preset' ||
      op.type === 'workflow' ||
      (op.type === 'generate-stone' && op.clearFirst !== false)
    ) {
      return false;
    }
    if (op.type === 'drop' && op.strokeId !== undefined) {
      return op.pigment >= 0;
    }
  }
  return false;
}

function describeOp(
  op: RecipeOp,
  opCount: number,
  groupedDropRadius?: number,
): { label: string; summary: string } {
  const segTag = opCount > 1 ? ` ×${opCount}` : '';
  switch (op.type) {
    case 'config': {
      const keys = Object.keys(op.patch);
      return {
        label: 'Setup',
        summary: keys.length > 0 ? keys.slice(0, 3).join(', ') + (keys.length > 3 ? ` +${keys.length - 3}` : '') : 'config',
      };
    }
    case 'preset':
      return { label: 'Preset', summary: op.name };
    case 'workflow':
      return { label: 'Workflow', summary: `${op.name}${op.seed !== undefined ? ` #${op.seed}` : ''}` };
    case 'drop': {
      const rDisplay = groupedDropRadius !== undefined ? groupedDropRadius : op.radius;
      return {
        label:
          op.pigment < 0
            ? `${opCount > 1 ? 'Sumi Clear' : 'Clear Drop'}${segTag}`
            : `${opCount > 1 ? `Sumi P${op.pigment + 1}` : `Drop P${op.pigment + 1}`}${segTag}`,
        summary: `(${fmt(op.x)}, ${fmt(op.y)}) r=${fmt(rDisplay, 3)}`,
      };
    }
    case 'suminagashi':
      return {
        label: 'Suminagashi',
        summary: `${op.rings} rings r=${fmt(op.radius, 3)}`,
      };
    case 'generate-stone':
      return {
        label: 'Stone Base',
        summary: `${op.numDrops ?? 'auto'} drops`,
      };
    case 'comb-pattern':
      return {
        label: 'Comb Pattern',
        summary: `${op.name} (${op.mode ?? 'auto'})`,
      };
    case 'comb-pass':
      return {
        label: 'Comb Pass',
        summary: `${op.pass.label ?? `${op.pass.strokes.length} strokes`} (${op.mode ?? op.pass.mode ?? 'auto'})`,
      };
    case 'curl-noise':
      return {
        label: 'Curl Noise',
        summary: `str=${fmt(op.strength)} s=${fmt(op.scale, 1)}`,
      };
    case 'stir':
      return {
        label: `Stir${segTag}`,
        summary: `str=${fmt(op.strength)} r=${fmt(op.radius, 3)}`,
      };
    case 'velocity-brush':
      return {
        label: `Vel Brush${segTag}`,
        summary: `${op.mode} str=${fmt(op.strength)}`,
      };
    case 'apply-velocity-field':
      return {
        label: 'Velocity Field',
        summary: `${op.field.width}×${op.field.height} ${op.field.blend ?? 'add'} ×${fmt(op.field.strength ?? 1.0)}`,
      };
    case 'splat-dye':
      return {
        label: `Paint${op.pigment !== undefined ? ` P${op.pigment + 1}` : ''}${segTag}`,
        summary: opCount > 1 ? `r=${fmt(op.radius, 3)}` : `(${fmt(op.x)}, ${fmt(op.y)}) r=${fmt(op.radius, 3)}`,
      };
    case 'set-palette':
      return {
        label: 'Palette',
        summary: `${op.numColors ?? op.pigments.length} colors${op.paperColor ? ` ${op.paperColor}` : ''}`,
      };
    case 'clear-ink':
      return { label: 'Clear Ink', summary: 'tray emptied' };
    case 'add-obstacle':
      return {
        label: 'Add Obstacle',
        summary: `${op.obstacle.shape} (${fmt(op.obstacle.x)}, ${fmt(op.obstacle.y)})`,
      };
    case 'set-obstacles':
      return {
        label: 'Obstacles',
        summary: `${op.obstacles.length} active`,
      };
    case 'clear-obstacles':
      return { label: 'Clear Obstacles', summary: 'all removed' };
    case 'step':
      return {
        label: 'Simulate',
        summary: formatStepSummary(op.count, op.dt),
      };
  }
}

/** Shared summary formatter so the timeline drawer's O(1) trailing step fast path matches full renders. */
export function formatStepSummary(count: number, _dt?: number): string {
  return `${count} step${count === 1 ? '' : 's'}`;
}

function isStrokeOp(
  op: RecipeOp,
): op is Extract<RecipeOp, { type: 'stir' | 'velocity-brush' | 'splat-dye' | 'drop' }> {
  return (
    op.type === 'stir' ||
    op.type === 'velocity-brush' ||
    op.type === 'splat-dye' ||
    op.type === 'drop'
  );
}

function cloneRepresentativeOp(op: RecipeOp, stripVectors: boolean): RecipeOp {
  if (stripVectors && op.type === 'apply-velocity-field') {
    return {
      type: 'apply-velocity-field',
      field: {
        ...op.field,
        vectors: [],
      },
    };
  }
  return structuredClone(op);
}

function buildFieldSchemas(
  op: RecipeOp,
  opCount = 1,
  groupedDropRadius?: number,
): TimelineFieldSchema[] {
  switch (op.type) {
    case 'drop': {
      const displayRadius =
        groupedDropRadius !== undefined ? Number(groupedDropRadius.toFixed(4)) : op.radius;
      const maxRadius =
        groupedDropRadius !== undefined ? Math.max(0.4, displayRadius) : 0.4;
      return [
        { key: 'x', label: 'X', type: 'number', min: 0, max: 1, step: 0.01, value: op.x },
        { key: 'y', label: 'Y', type: 'number', min: 0, max: 1, step: 0.01, value: op.y },
        { key: 'radius', label: 'Radius', type: 'number', min: 0.005, max: maxRadius, step: 0.005, value: displayRadius },
        { key: 'pigment', label: 'Pigment', type: 'select', options: PIGMENT_OPTIONS, value: op.pigment },
        { key: 'thickness', label: 'Thickness', type: 'number', min: 0, max: 4, step: 0.05, value: op.thickness ?? 0.6 },
        { key: 'surfactant', label: 'Ox-gall', type: 'number', min: 0, max: 3, step: 0.05, value: op.surfactant ?? 1.0 },
        { key: 'mode', label: 'Mode', type: 'select', options: DROP_MODE_OPTIONS, value: op.mode ?? 'physics' },
      ];
    }
    case 'suminagashi':
      return [
        { key: 'x', label: 'X', type: 'number', min: 0, max: 1, step: 0.01, value: op.x },
        { key: 'y', label: 'Y', type: 'number', min: 0, max: 1, step: 0.01, value: op.y },
        { key: 'radius', label: 'Radius', type: 'number', min: 0.005, max: 0.4, step: 0.005, value: op.radius },
        { key: 'rings', label: 'Rings', type: 'number', min: 1, max: 20, step: 1, value: op.rings },
        { key: 'pigment', label: 'Pigment', type: 'select', options: PIGMENT_ONLY_OPTIONS, value: op.pigment ?? 0 },
        { key: 'thickness', label: 'Thickness', type: 'number', min: 0.05, max: 4, step: 0.05, value: op.thickness ?? 0.6 },
        { key: 'surfactant', label: 'Ink Surf', type: 'number', min: 0, max: 3, step: 0.05, value: op.surfactant ?? 1.0 },
        { key: 'clearSurfactant', label: 'Clear Surf', type: 'number', min: 0, max: 3, step: 0.05, value: op.clearSurfactant ?? 1.25 },
        { key: 'mode', label: 'Mode', type: 'select', options: DROP_MODE_OPTIONS, value: op.mode ?? 'physics' },
      ];
    case 'generate-stone':
      return [
        { key: 'numDrops', label: 'Drops', type: 'number', min: 1, max: 250, step: 1, value: op.numDrops ?? 48 },
        { key: 'dropRadius', label: 'Radius', type: 'number', min: 0.01, max: 0.3, step: 0.005, value: op.dropRadius ?? 0.065 },
        { key: 'dropThickness', label: 'Thickness', type: 'number', min: 0.05, max: 3, step: 0.05, value: op.dropThickness ?? 0.6 },
        { key: 'seed', label: 'Seed', type: 'number', min: 0, max: 4294967295, step: 1, value: op.seed ?? 42 },
        { key: 'clearFirst', label: 'Clear First', type: 'boolean', value: op.clearFirst !== false },
      ];
    case 'comb-pattern':
      return [
        { key: 'name', label: 'Pattern', type: 'select', options: COMB_PATTERN_OPTIONS, value: op.name },
        { key: 'mode', label: 'Mode', type: 'select', options: COMB_MODE_OPTIONS, value: op.mode ?? 'analytic' },
        { key: 'tineWidthScale', label: 'Width Scale', type: 'number', min: 0.2, max: 3.0, step: 0.05, value: op.tineWidthScale ?? 1.0 },
      ];
    case 'comb-pass':
      return [
        { key: 'mode', label: 'Mode', type: 'select', options: COMB_MODE_OPTIONS, value: op.mode ?? op.pass.mode ?? 'analytic' },
        { key: 'speed', label: 'Speed', type: 'number', min: 0.1, max: 4.0, step: 0.1, value: op.pass.speed ?? 1.0 },
      ];
    case 'curl-noise':
      return [
        { key: 'strength', label: 'Strength', type: 'number', min: 0, max: 4, step: 0.05, value: op.strength ?? 0.9 },
        { key: 'scale', label: 'Scale', type: 'number', min: 1, max: 16, step: 0.5, value: op.scale ?? 4 },
        { key: 'seed', label: 'Seed', type: 'number', min: -2147483648, max: 2147483647, step: 1, value: op.seed ?? 0 },
        { key: 'steps', label: 'Steps', type: 'number', min: 0, max: 60, step: 1, value: op.steps ?? 0 },
      ];
    case 'stir':
      return [
        { key: 'radius', label: 'Radius', type: 'number', min: 0.01, max: 0.3, step: 0.005, value: op.radius },
        { key: 'strength', label: 'Strength', type: 'number', min: 0, max: 8, step: 0.1, value: op.strength },
      ];
    case 'velocity-brush':
      return [
        { key: 'radius', label: 'Radius', type: 'number', min: 0.01, max: 0.3, step: 0.005, value: op.radius },
        { key: 'strength', label: 'Strength', type: 'number', min: 0, max: 8, step: 0.1, value: op.strength },
        { key: 'mode', label: 'Brush', type: 'select', options: VEL_BRUSH_MODE_OPTIONS, value: op.mode },
      ];
    case 'apply-velocity-field':
      return [
        { key: 'strength', label: 'Strength', type: 'number', min: 0.05, max: 6, step: 0.05, value: op.field.strength ?? 1.0 },
        { key: 'blend', label: 'Blend', type: 'select', options: VEL_BLEND_OPTIONS, value: op.field.blend ?? 'add' },
      ];
    case 'splat-dye': {
      const coords: TimelineFieldSchema[] =
        opCount > 1
          ? []
          : [
              { key: 'x', label: 'X', type: 'number', min: 0, max: 1, step: 0.01, value: op.x },
              { key: 'y', label: 'Y', type: 'number', min: 0, max: 1, step: 0.01, value: op.y },
            ];
      return [
        ...coords,
        { key: 'radius', label: 'Radius', type: 'number', min: 0.005, max: 0.3, step: 0.005, value: op.radius },
        { key: 'pigment', label: 'Pigment', type: 'select', options: PIGMENT_ONLY_OPTIONS, value: op.pigment ?? 0 },
        { key: 'thickness', label: 'Thickness', type: 'number', min: 0.05, max: 4, step: 0.05, value: op.thickness ?? 1.0 },
      ];
    }
    case 'step':
      return [
        { key: 'count', label: 'Steps', type: 'number', min: 1, max: 500, step: 1, value: op.count },
        { key: 'dt', label: 'dt (s)', type: 'number', min: 0.001, max: 0.05, step: 0.001, value: op.dt ?? 1 / 60 },
      ];
    case 'preset':
      return [{ key: 'name', label: 'Preset', type: 'select', options: PRESET_OPTIONS, value: op.name }];
    case 'workflow':
      return [
        { key: 'name', label: 'Workflow', type: 'select', options: WORKFLOW_OPTIONS, value: op.name },
        { key: 'seed', label: 'Seed', type: 'number', min: 0, max: 4294967295, step: 1, value: op.seed ?? 42 },
      ];
    default:
      return [];
  }
}

/**
 * Projects a raw `RecipeOp[]` log into display rows, grouping pointer strokes sharing a `strokeId`
 * (even across interleaved `step` ops) and falling back to legacy `project: false` batch collapsing.
 */
export function buildTimelineRows(
  ops: readonly RecipeOp[],
  disabledIndices: ReadonlySet<number> = new Set(),
  headIndex: number | null = null,
  opts?: { stripVectors?: boolean },
): TimelineRow[] {
  const lockedLen = computeLockedPrefixLength(ops);
  const stripVectors = Boolean(opts?.stripVectors);
  const rows: TimelineRow[] = [];
  let i = 0;
  while (i < ops.length) {
    const startIndex = i;
    const op = ops[i];
    let endIndex = i;

    if (isStrokeOp(op) && op.strokeId !== undefined) {
      const targetId = op.strokeId;
      let j = i + 1;
      let lastMatch = i;
      while (j < ops.length) {
        const cand = ops[j];
        if (cand.type === op.type && (cand as { strokeId?: number }).strokeId === targetId) {
          lastMatch = j;
          j++;
        } else if (cand.type === 'step') {
          j++;
        } else {
          break;
        }
      }
      endIndex = lastMatch;
    } else if ((op.type === 'stir' || op.type === 'velocity-brush') && op.project === false) {
      while (
        endIndex + 1 < ops.length &&
        ops[endIndex].type === op.type &&
        (ops[endIndex] as { project?: boolean }).project === false &&
        ops[endIndex + 1].type === op.type
      ) {
        endIndex++;
      }
    }

    let opCount = 0;
    const isGroupedStroke = isStrokeOp(op) && op.strokeId !== undefined;
    for (let k = startIndex; k <= endIndex; k++) {
      if (!isGroupedStroke || ops[k].type === op.type) {
        opCount++;
      }
    }

    const representative = cloneRepresentativeOp(ops[endIndex], stripVectors);
    const locked = startIndex < lockedLen;
    let allDisabled = !locked;
    if (!locked) {
      for (let k = startIndex; k <= endIndex; k++) {
        if (isGroupedStroke && ops[k].type !== op.type) continue;
        if (!disabledIndices.has(k)) {
          allDisabled = false;
          break;
        }
      }
    }
    const active = headIndex === null || endIndex <= headIndex;
    const groupedDropRadius =
      op.type === 'drop' && opCount > 1
        ? computeGroupedDropEffectiveRadius(ops, startIndex, endIndex)
        : undefined;
    const fields = buildFieldSchemas(representative, opCount, groupedDropRadius);
    const { label, summary } = describeOp(representative, opCount, groupedDropRadius);

    rows.push({
      id: `row-${startIndex}-${endIndex}-${op.type}`,
      startIndex,
      endIndex,
      opCount,
      type: op.type,
      label,
      summary,
      locked,
      disabled: allDisabled,
      active,
      editable: fields.length > 0,
      fields,
      representativeOp: representative,
    });
    i = endIndex + 1;
  }
  return rows;
}

function asFiniteNumber(val: string | number | boolean, key: string): number {
  const num = typeof val === 'number' ? val : Number(val);
  if (!Number.isFinite(num)) {
    throw new Error(`Invalid numeric value "${String(val)}" for field "${key}".`);
  }
  return num;
}

/**
 * Returns a deep-cloned `RecipeOp[]` with `fieldKey` updated across `[startIndex..endIndex]`
 * and validated through `validateRecipeOp`.
 */
export function applyTimelineRowEdit(
  ops: readonly RecipeOp[],
  startIndex: number,
  endIndex: number,
  fieldKey: string,
  value: string | number | boolean,
): RecipeOp[] {
  if (
    !Number.isInteger(startIndex) ||
    !Number.isInteger(endIndex) ||
    startIndex < 0 ||
    endIndex < startIndex ||
    endIndex >= ops.length
  ) {
    throw new Error(`Invalid timeline edit range [${startIndex}, ${endIndex}].`);
  }

  const next = ops.map((op) => structuredClone(op));
  const anchorOp = next[startIndex];
  const isGroupedStroke = isStrokeOp(anchorOp) && anchorOp.strokeId !== undefined;
  let opCount = 0;
  for (let i = startIndex; i <= endIndex; i++) {
    if (!isGroupedStroke || next[i].type === anchorOp.type) {
      opCount++;
    }
  }
  const groupedDropRadius =
    anchorOp.type === 'drop' && opCount > 1
      ? computeGroupedDropEffectiveRadius(next, startIndex, endIndex)
      : undefined;
  const schema = buildFieldSchemas(next[endIndex], opCount, groupedDropRadius).find(
    (f) => f.key === fieldKey,
  );
  if (schema?.type === 'number') {
    const num = asFiniteNumber(value, fieldKey);
    if (schema.min !== undefined && num < schema.min) {
      throw new Error(`${fieldKey} must be at least ${schema.min} (got ${num}).`);
    }
    if (schema.max !== undefined && num > schema.max) {
      throw new Error(`${fieldKey} must be at most ${schema.max} (got ${num}).`);
    }
  }
  const groupedDropRadiusScale =
    groupedDropRadius !== undefined && fieldKey === 'radius'
      ? groupedDropRadius > 1e-8
        ? asFiniteNumber(value, fieldKey) / groupedDropRadius
        : 0
      : undefined;

  for (let i = startIndex; i <= endIndex; i++) {
    const op = next[i];
    if (isGroupedStroke && op.type === 'step') continue;
    switch (op.type) {
      case 'drop': {
        if (fieldKey === 'mode') op.mode = String(value) as typeof op.mode;
        else if (fieldKey === 'pigment') op.pigment = Math.round(asFiniteNumber(value, fieldKey));
        else if (fieldKey === 'x') op.x = asFiniteNumber(value, fieldKey);
        else if (fieldKey === 'y') op.y = asFiniteNumber(value, fieldKey);
        else if (fieldKey === 'radius') {
          if (groupedDropRadiusScale !== undefined) {
            const targetR = asFiniteNumber(value, fieldKey);
            const scaled =
              groupedDropRadiusScale > 0
                ? op.radius * groupedDropRadiusScale
                : targetR / Math.sqrt(Math.max(1, opCount));
            op.radius = Math.max(1e-4, Math.min(0.45, scaled));
          } else {
            op.radius = asFiniteNumber(value, fieldKey);
          }
        }
        else if (fieldKey === 'thickness') op.thickness = asFiniteNumber(value, fieldKey);
        else if (fieldKey === 'surfactant') op.surfactant = asFiniteNumber(value, fieldKey);
        else throw new Error(`Unknown drop timeline field "${fieldKey}".`);
        break;
      }
      case 'suminagashi': {
        if (fieldKey === 'mode') op.mode = String(value) as typeof op.mode;
        else if (fieldKey === 'rings') op.rings = Math.round(asFiniteNumber(value, fieldKey));
        else if (fieldKey === 'pigment') op.pigment = Math.round(asFiniteNumber(value, fieldKey));
        else if (fieldKey === 'x') op.x = asFiniteNumber(value, fieldKey);
        else if (fieldKey === 'y') op.y = asFiniteNumber(value, fieldKey);
        else if (fieldKey === 'radius') op.radius = asFiniteNumber(value, fieldKey);
        else if (fieldKey === 'thickness') op.thickness = asFiniteNumber(value, fieldKey);
        else if (fieldKey === 'surfactant') op.surfactant = asFiniteNumber(value, fieldKey);
        else if (fieldKey === 'clearSurfactant') op.clearSurfactant = asFiniteNumber(value, fieldKey);
        else throw new Error(`Unknown suminagashi timeline field "${fieldKey}".`);
        break;
      }
      case 'generate-stone': {
        if (fieldKey === 'clearFirst') op.clearFirst = Boolean(value);
        else if (fieldKey === 'numDrops') op.numDrops = Math.round(asFiniteNumber(value, fieldKey));
        else if (fieldKey === 'dropRadius') op.dropRadius = asFiniteNumber(value, fieldKey);
        else if (fieldKey === 'dropThickness') op.dropThickness = asFiniteNumber(value, fieldKey);
        else if (fieldKey === 'seed') op.seed = asFiniteNumber(value, fieldKey) >>> 0;
        else throw new Error(`Unknown generate-stone timeline field "${fieldKey}".`);
        break;
      }
      case 'comb-pattern': {
        if (fieldKey === 'name') op.name = String(value) as typeof op.name;
        else if (fieldKey === 'mode') op.mode = String(value) as typeof op.mode;
        else if (fieldKey === 'tineWidthScale') op.tineWidthScale = asFiniteNumber(value, fieldKey);
        else throw new Error(`Unknown comb-pattern timeline field "${fieldKey}".`);
        break;
      }
      case 'comb-pass': {
        if (fieldKey === 'mode') op.mode = String(value) as typeof op.mode;
        else if (fieldKey === 'speed') op.pass.speed = asFiniteNumber(value, fieldKey);
        else throw new Error(`Unknown comb-pass timeline field "${fieldKey}".`);
        break;
      }
      case 'curl-noise': {
        if (fieldKey === 'strength') op.strength = asFiniteNumber(value, fieldKey);
        else if (fieldKey === 'scale') op.scale = asFiniteNumber(value, fieldKey);
        else if (fieldKey === 'seed') op.seed = Math.trunc(asFiniteNumber(value, fieldKey)) | 0;
        else if (fieldKey === 'steps') op.steps = Math.round(asFiniteNumber(value, fieldKey));
        else throw new Error(`Unknown curl-noise timeline field "${fieldKey}".`);
        break;
      }
      case 'stir': {
        if (fieldKey === 'radius') op.radius = asFiniteNumber(value, fieldKey);
        else if (fieldKey === 'strength') op.strength = asFiniteNumber(value, fieldKey);
        else throw new Error(`Unknown stir timeline field "${fieldKey}".`);
        break;
      }
      case 'velocity-brush': {
        if (fieldKey === 'radius') op.radius = asFiniteNumber(value, fieldKey);
        else if (fieldKey === 'strength') op.strength = asFiniteNumber(value, fieldKey);
        else if (fieldKey === 'mode') op.mode = String(value) as typeof op.mode;
        else throw new Error(`Unknown velocity-brush timeline field "${fieldKey}".`);
        break;
      }
      case 'apply-velocity-field': {
        if (fieldKey === 'strength') op.field.strength = asFiniteNumber(value, fieldKey);
        else if (fieldKey === 'blend') op.field.blend = String(value) as typeof op.field.blend;
        else throw new Error(`Unknown apply-velocity-field timeline field "${fieldKey}".`);
        break;
      }
      case 'splat-dye': {
        if (fieldKey === 'x') op.x = asFiniteNumber(value, fieldKey);
        else if (fieldKey === 'y') op.y = asFiniteNumber(value, fieldKey);
        else if (fieldKey === 'radius') op.radius = asFiniteNumber(value, fieldKey);
        else if (fieldKey === 'pigment') op.pigment = Math.round(asFiniteNumber(value, fieldKey));
        else if (fieldKey === 'thickness') op.thickness = asFiniteNumber(value, fieldKey);
        else throw new Error(`Unknown splat-dye timeline field "${fieldKey}".`);
        break;
      }
      case 'step': {
        if (fieldKey === 'count') {
          const nextCount = Math.round(asFiniteNumber(value, fieldKey));
          if (nextCount < 1) {
            throw new Error('step.count must be at least 1.');
          }
          op.count = nextCount;
        } else if (fieldKey === 'dt') op.dt = asFiniteNumber(value, fieldKey);
        else throw new Error(`Unknown step timeline field "${fieldKey}".`);
        break;
      }
      case 'preset': {
        if (fieldKey === 'name') op.name = String(value) as typeof op.name;
        else throw new Error(`Unknown preset timeline field "${fieldKey}".`);
        break;
      }
      case 'workflow': {
        if (fieldKey === 'name') op.name = String(value) as typeof op.name;
        else if (fieldKey === 'seed') op.seed = asFiniteNumber(value, fieldKey) >>> 0;
        else throw new Error(`Unknown workflow timeline field "${fieldKey}".`);
        break;
      }
      default:
        throw new Error(`Timeline op type "${op.type}" is not inline-editable.`);
    }
    validateRecipeOp(op);
  }
  return next;
}

/**
 * Normalizes a requested scrub `headIndex` onto a row boundary (`endIndex`), clamping to
 * `[Math.max(0, lockedLen - 1), ops.length - 1]` and returning `null` at the live tip.
 */
export function normalizeScrubHeadIndex(
  ops: readonly RecipeOp[],
  requestedHeadIndex: number | null,
): number | null {
  if (requestedHeadIndex === null || ops.length === 0) return null;
  if (!Number.isFinite(requestedHeadIndex)) {
    throw new Error(`Invalid timeline headIndex "${String(requestedHeadIndex)}".`);
  }
  const lockedLen = computeLockedPrefixLength(ops);
  const minHead = Math.max(0, Math.min(lockedLen - 1, ops.length - 1));
  const clamped = Math.max(minHead, Math.min(Math.floor(requestedHeadIndex), ops.length - 1));
  const rows = buildTimelineRows(ops);
  let snapped = clamped;
  for (const row of rows) {
    if (clamped >= row.startIndex && clamped <= row.endIndex) {
      snapped = row.endIndex;
      break;
    }
  }
  return snapped >= ops.length - 1 ? null : snapped;
}

/**
 * Returns deep-cloned active ops up to `headIndex` (inclusive, or all ops when `headIndex === null`),
 * omitting disabled non-locked ops so muted layers never affect replay or exported recipes.
 */
export function buildActivePlaybackRecipe(
  ops: readonly RecipeOp[],
  disabledIndices: ReadonlySet<number> = new Set(),
  headIndex: number | null = null,
): RecipeOp[] {
  if (ops.length === 0) return [];
  const lockedLen = computeLockedPrefixLength(ops);
  const limit =
    headIndex === null
      ? ops.length - 1
      : Math.max(-1, Math.min(Math.floor(headIndex), ops.length - 1));
  const out: RecipeOp[] = [];
  for (let i = 0; i <= limit; i++) {
    if (i >= lockedLen && disabledIndices.has(i)) continue;
    out.push(structuredClone(ops[i]));
  }
  return out;
}

/**
 * Atomically toggles mute state for `[startIndex..endIndex]` while forbidding locked prefix edits.
 */
export function toggleTimelineRange(
  ops: readonly RecipeOp[],
  disabledIndices: ReadonlySet<number>,
  startIndex: number,
  endIndex: number,
  enabled?: boolean,
): Set<number> {
  const lockedLen = computeLockedPrefixLength(ops);
  if (
    !Number.isInteger(startIndex) ||
    !Number.isInteger(endIndex) ||
    startIndex < 0 ||
    endIndex < startIndex ||
    endIndex >= ops.length
  ) {
    throw new Error(`Invalid timeline toggle range [${startIndex}, ${endIndex}].`);
  }
  if (startIndex < lockedLen) {
    throw new Error('Cannot mute locked setup operation.');
  }

  const anchorOp = ops[startIndex];
  const isGroupedStroke = isStrokeOp(anchorOp) && anchorOp.strokeId !== undefined;
  let allDisabled = true;
  for (let i = startIndex; i <= endIndex; i++) {
    if (isGroupedStroke && ops[i].type !== anchorOp.type) continue;
    if (!disabledIndices.has(i)) {
      allDisabled = false;
      break;
    }
  }
  const shouldEnable = enabled !== undefined ? enabled : allDisabled;
  const next = new Set(disabledIndices);
  for (let i = startIndex; i <= endIndex; i++) {
    if (isGroupedStroke && ops[i].type !== anchorOp.type) continue;
    if (shouldEnable) next.delete(i);
    else next.add(i);
  }
  return next;
}

/**
 * Removes `[startIndex..endIndex]` from `ops` and remaps `disabledIndices` and `headIndex`.
 */
export function deleteTimelineRange(
  ops: readonly RecipeOp[],
  disabledIndices: ReadonlySet<number>,
  headIndex: number | null,
  startIndex: number,
  endIndex: number,
): { ops: RecipeOp[]; disabledIndices: Set<number>; headIndex: number | null } {
  const lockedLen = computeLockedPrefixLength(ops);
  if (
    !Number.isInteger(startIndex) ||
    !Number.isInteger(endIndex) ||
    startIndex < 0 ||
    endIndex < startIndex ||
    endIndex >= ops.length
  ) {
    throw new Error(`Invalid timeline delete range [${startIndex}, ${endIndex}].`);
  }
  if (startIndex < lockedLen) {
    throw new Error('Cannot delete locked setup operation.');
  }

  const anchorOp = ops[startIndex];
  const isGroupedStroke = isStrokeOp(anchorOp) && anchorOp.strokeId !== undefined;
  const nextOps: RecipeOp[] = [];
  const nextDisabled = new Set<number>();
  let keptUpToHead = 0;
  for (let i = 0; i < ops.length; i++) {
    const inRange = i >= startIndex && i <= endIndex;
    const shouldDelete = inRange && (!isGroupedStroke || ops[i].type === anchorOp.type);
    if (shouldDelete) continue;
    const dst = nextOps.length;
    nextOps.push(structuredClone(ops[i]));
    if (disabledIndices.has(i)) {
      nextDisabled.add(dst);
    }
    if (headIndex !== null && i <= headIndex) {
      keptUpToHead++;
    }
  }

  let nextHead: number | null = headIndex;
  if (nextHead !== null) {
    nextHead = normalizeScrubHeadIndex(nextOps, keptUpToHead - 1);
  }

  return { ops: nextOps, disabledIndices: nextDisabled, headIndex: nextHead };
}

/**
 * Moves `[fromStart..fromEnd]` so it sits immediately before `insertBeforeIndex` (in original
 * array coordinates) while forbidding moves involving the locked prefix and remapping disabled indices.
 */
export function moveTimelineRow(
  ops: readonly RecipeOp[],
  disabledIndices: ReadonlySet<number>,
  headIndex: number | null,
  fromStart: number,
  fromEnd: number,
  insertBeforeIndex: number,
): { ops: RecipeOp[]; disabledIndices: Set<number>; headIndex: number | null } {
  const lockedLen = computeLockedPrefixLength(ops);
  if (
    !Number.isInteger(fromStart) ||
    !Number.isInteger(fromEnd) ||
    fromStart < 0 ||
    fromEnd < fromStart ||
    fromEnd >= ops.length
  ) {
    throw new Error(`Invalid timeline move range [${fromStart}, ${fromEnd}].`);
  }
  if (!Number.isInteger(insertBeforeIndex) || insertBeforeIndex < 0 || insertBeforeIndex > ops.length) {
    throw new Error(`Invalid timeline insertBeforeIndex ${insertBeforeIndex}.`);
  }
  if (fromStart < lockedLen || insertBeforeIndex < lockedLen) {
    throw new Error('Cannot reorder locked setup operation.');
  }

  if (insertBeforeIndex >= fromStart && insertBeforeIndex <= fromEnd + 1) {
    return {
      ops: ops.map((op) => structuredClone(op)),
      disabledIndices: new Set(disabledIndices),
      headIndex,
    };
  }

  const order = Array.from({ length: ops.length }, (_, i) => i);
  const block = order.splice(fromStart, fromEnd - fromStart + 1);
  const insertAt = insertBeforeIndex > fromEnd ? insertBeforeIndex - block.length : insertBeforeIndex;
  order.splice(insertAt, 0, ...block);

  const nextOps = order.map((origIdx) => structuredClone(ops[origIdx]));
  const nextDisabled = new Set<number>();
  for (let dst = 0; dst < order.length; dst++) {
    if (disabledIndices.has(order[dst])) {
      nextDisabled.add(dst);
    }
  }

  const nextHead = normalizeScrubHeadIndex(nextOps, headIndex);
  return { ops: nextOps, disabledIndices: nextDisabled, headIndex: nextHead };
}
