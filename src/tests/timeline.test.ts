import { describe, expect, it } from 'vitest';
import {
  applyTimelineRowEdit,
  buildActivePlaybackRecipe,
  buildTimelineRows,
  computeGroupedDropEffectiveRadius,
  computeLockedPrefixLength,
  deleteTimelineRange,
  inferSumiNextIsClearFromOps,
  moveTimelineRow,
  normalizeScrubHeadIndex,
  toggleTimelineRange,
} from '../sim/timeline';
import { VALID_COMB_PATTERNS, type RecipeOp } from '../sim/types';

function sampleRecipe(): RecipeOp[] {
  return [
    { type: 'config', patch: { simRes: 64, inkRes: 128, bcX: 'walled', bcY: 'walled', seed: 42 } },
    { type: 'preset', name: 'stone' },
    { type: 'drop', x: 0.4, y: 0.5, radius: 0.08, pigment: 1, thickness: 0.6, surfactant: 1.0, mode: 'analytic' },
    { type: 'stir', x0: 0.1, y0: 0.2, x1: 0.2, y1: 0.3, radius: 0.05, strength: 1.2, project: false },
    { type: 'stir', x0: 0.2, y0: 0.3, x1: 0.3, y1: 0.4, radius: 0.05, strength: 1.2, project: false },
    { type: 'stir', x0: 0.3, y0: 0.4, x1: 0.4, y1: 0.5, radius: 0.05, strength: 1.2 },
    { type: 'comb-pattern', name: 'bouquet', mode: 'analytic', tineWidthScale: 1.0 },
    { type: 'velocity-brush', x0: 0.5, y0: 0.5, x1: 0.55, y1: 0.55, radius: 0.08, strength: 1.5, mode: 'vortex-cw', project: false },
    { type: 'velocity-brush', x0: 0.55, y0: 0.55, x1: 0.6, y1: 0.6, radius: 0.08, strength: 1.5, mode: 'vortex-cw' },
    { type: 'curl-noise', strength: 0.8, scale: 4, seed: 99, steps: 2 },
    { type: 'step', count: 12, dt: 1 / 60 },
  ];
}

describe('Non-destructive operation timeline engine (Milestone 6)', () => {
  it('computes locked setup prefix across config+preset, config+workflow, bare preset, and empty recipes', () => {
    expect(computeLockedPrefixLength([])).toBe(0);
    expect(computeLockedPrefixLength(sampleRecipe())).toBe(2);
    expect(
      computeLockedPrefixLength([
        { type: 'config', patch: { simRes: 128 } },
        { type: 'workflow', name: 'jovian-bands', seed: 7 },
        { type: 'step', count: 10 },
      ]),
    ).toBe(2);
    expect(computeLockedPrefixLength([{ type: 'preset', name: 'swirl' }])).toBe(1);
    expect(computeLockedPrefixLength([{ type: 'workflow', name: 'suminagashi-pond' }])).toBe(1);
    expect(computeLockedPrefixLength([{ type: 'clear-ink' }])).toBe(0);
  });

  it('collapses coalesced stir and velocity-brush batches and exposes rich editable field schemas incl. all 11 comb patterns', () => {
    const ops = sampleRecipe();
    const rows = buildTimelineRows(ops);

    // 11 ops collapse to 8 rows: config(0), preset(1), drop(2), stir(3..5), comb-pattern(6), velocity-brush(7..8), curl-noise(9), step(10)
    expect(rows).toHaveLength(8);
    expect(rows[0].locked).toBe(true);
    expect(rows[1].locked).toBe(true);
    expect(rows[2].locked).toBe(false);

    const stirRow = rows[3];
    expect(stirRow.type).toBe('stir');
    expect(stirRow.startIndex).toBe(3);
    expect(stirRow.endIndex).toBe(5);
    expect(stirRow.opCount).toBe(3);
    expect(stirRow.fields.map((f) => f.key)).toEqual(['radius', 'strength']);

    const combRow = rows[4];
    expect(combRow.type).toBe('comb-pattern');
    const patField = combRow.fields.find((f) => f.key === 'name');
    expect(patField?.options?.map((o) => o.value)).toEqual([...VALID_COMB_PATTERNS]);

    const velRow = rows[5];
    expect(velRow.type).toBe('velocity-brush');
    expect(velRow.startIndex).toBe(7);
    expect(velRow.endIndex).toBe(8);
    expect(velRow.opCount).toBe(2);
    expect(velRow.fields.map((f) => f.key)).toEqual(['radius', 'strength', 'mode']);

    // Verify schemas exist for additional op types
    const extraOps: RecipeOp[] = [
      { type: 'suminagashi', x: 0.5, y: 0.5, radius: 0.06, rings: 5, pigment: 0, thickness: 0.6 },
      { type: 'generate-stone', numDrops: 30, dropRadius: 0.07, dropThickness: 0.5, seed: 12, clearFirst: true },
      { type: 'comb-pass', pass: { strokes: [{ points: [[0.1, 0.5], [0.9, 0.5]], radius: 0.015 }], speed: 1.2 }, mode: 'analytic' },
      { type: 'apply-velocity-field', field: { width: 2, height: 2, vectors: [0, 0, 0, 0, 0, 0, 0, 0], strength: 1.0, blend: 'add' } },
      { type: 'splat-dye', x: 0.2, y: 0.3, radius: 0.05, pigment: 2, thickness: 1.0 },
      { type: 'workflow', name: 'traditional-marbling', seed: 5 },
    ];
    const extraRows = buildTimelineRows(extraOps);
    for (const r of extraRows) {
      expect(r.editable, `${r.type} editable`).toBe(true);
      expect(r.fields.length, `${r.type} fields`).toBeGreaterThan(0);
    }
  });

  it('edits single and coalesced rows immutably and rejects invalid values', () => {
    const ops = sampleRecipe();

    // Edit drop pigment & radius
    const editedDrop = applyTimelineRowEdit(ops, 2, 2, 'pigment', 4);
    expect((editedDrop[2] as Extract<RecipeOp, { type: 'drop' }>).pigment).toBe(4);
    expect((ops[2] as Extract<RecipeOp, { type: 'drop' }>).pigment).toBe(1); // immutable

    // Edit coalesced stir batch applies across indices 3..5
    const editedStir = applyTimelineRowEdit(ops, 3, 5, 'strength', 2.5);
    for (let idx = 3; idx <= 5; idx++) {
      expect((editedStir[idx] as Extract<RecipeOp, { type: 'stir' }>).strength).toBe(2.5);
      expect((ops[idx] as Extract<RecipeOp, { type: 'stir' }>).strength).toBe(1.2);
    }

    // Edit comb-pattern to Milestone 6 truchet tiling
    const editedComb = applyTimelineRowEdit(ops, 6, 6, 'name', 'truchet');
    expect((editedComb[6] as Extract<RecipeOp, { type: 'comb-pattern' }>).name).toBe('truchet');

    // Edit step count
    const editedStep = applyTimelineRowEdit(ops, 10, 10, 'count', 24);
    expect((editedStep[10] as Extract<RecipeOp, { type: 'step' }>).count).toBe(24);

    // Edit comb-pass nested speed and apply-velocity-field strength/blend
    const cpOps: RecipeOp[] = [
      { type: 'comb-pass', pass: { strokes: [{ points: [[0.1, 0.2], [0.9, 0.2]], radius: 0.015 }], speed: 1.0 }, mode: 'analytic' },
      { type: 'apply-velocity-field', field: { width: 2, height: 2, vectors: [0, 0, 0, 0, 0, 0, 0, 0], strength: 1.0, blend: 'add' } },
    ];
    const cpEdited = applyTimelineRowEdit(cpOps, 0, 0, 'speed', 2.2);
    expect((cpEdited[0] as Extract<RecipeOp, { type: 'comb-pass' }>).pass.speed).toBe(2.2);
    const vfEdited = applyTimelineRowEdit(cpOps, 1, 1, 'blend', 'replace');
    expect((vfEdited[1] as Extract<RecipeOp, { type: 'apply-velocity-field' }>).field.blend).toBe('replace');

    // Reject invalid edits via validateRecipeOp and step.count < 1
    expect(() => applyTimelineRowEdit(ops, 2, 2, 'radius', -0.5)).toThrow();
    expect(() => applyTimelineRowEdit(ops, 6, 6, 'name', 'not-a-pattern')).toThrow();
    expect(() => applyTimelineRowEdit(ops, 10, 10, 'count', 0)).toThrow(/at least 1/i);
  });

  it('builds active playback recipe respecting disabled indices, scrub headIndex, snapping, and locked prefix', () => {
    const ops = sampleRecipe();
    const disabled = new Set([0, 3, 4, 5, 9]); // 0 is locked so it must still be kept!
    const fullActive = buildActivePlaybackRecipe(ops, disabled, null);
    expect(fullActive.map((o) => o.type)).toEqual([
      'config',
      'preset',
      'drop',
      'comb-pattern',
      'velocity-brush',
      'velocity-brush',
      'step',
    ]);

    // Scrubbed to index 6 (comb-pattern) excludes velocity-brush & step
    const scrubbed = buildActivePlaybackRecipe(ops, new Set([3, 4, 5]), 6);
    expect(scrubbed.map((o) => o.type)).toEqual(['config', 'preset', 'drop', 'comb-pattern']);

    // Scrub index snapping: inside coalesced stir (3..5) snaps to 5; < locked prefix clamps to 1; live tip -> null
    expect(normalizeScrubHeadIndex(ops, 4)).toBe(5);
    expect(normalizeScrubHeadIndex(ops, 0)).toBe(1);
    expect(normalizeScrubHeadIndex(ops, 10)).toBeNull();
    expect(normalizeScrubHeadIndex(ops, 99)).toBeNull();
    expect(normalizeScrubHeadIndex(ops, null)).toBeNull();

    // Mutating returned array does not mutate source
    scrubbed[0].type = 'clear-ink' as never;
    expect(ops[0].type).toBe('config');

    // Row active flag marks endIndex <= headIndex consistently
    const scrubbedRows = buildTimelineRows(ops, new Set(), 4);
    expect(scrubbedRows[3].active).toBe(false);
    const snappedRows = buildTimelineRows(ops, new Set(), normalizeScrubHeadIndex(ops, 4));
    expect(snappedRows[3].active).toBe(true);
    expect(snappedRows[4].active).toBe(false);

    // Toggle helper atomically toggles collapsed row and rejects locked rows
    const toggled = toggleTimelineRange(ops, new Set(), 3, 5);
    expect(toggled.has(3) && toggled.has(4) && toggled.has(5)).toBe(true);
    const untoggled = toggleTimelineRange(ops, toggled, 3, 5);
    expect(untoggled.size).toBe(0);
    expect(() => toggleTimelineRange(ops, new Set(), 0, 0)).toThrow(/locked/i);
  });

  it('deletes and reorders unlocked rows while remapping disabledIndices and headIndex accurately', () => {
    const ops = sampleRecipe();
    const disabled = new Set([9]); // curl-noise is muted

    // Refuse deleting locked prefix
    expect(() => deleteTimelineRange(ops, disabled, null, 1, 1)).toThrow(/locked/i);

    // Delete coalesced stir row (3..5) -> 3 ops removed, curl-noise shifts from 9 -> 6, headIndex at tip normalizes to null
    const afterDel = deleteTimelineRange(ops, disabled, 10, 3, 5);
    expect(afterDel.ops).toHaveLength(8);
    expect(afterDel.disabledIndices).toEqual(new Set([6]));
    expect(afterDel.headIndex).toBeNull();
    expect(afterDel.ops[6].type).toBe('curl-noise');

    // Deleting trailing op past a scrubbed headIndex normalizes headIndex to null
    const afterDelTail = deleteTimelineRange(ops, new Set(), 9, 10, 10);
    expect(afterDelTail.ops).toHaveLength(10);
    expect(afterDelTail.headIndex).toBeNull();

    // Refuse moving locked row or moving before locked prefix
    expect(() => moveTimelineRow(ops, disabled, null, 0, 0, 4)).toThrow(/locked/i);
    expect(() => moveTimelineRow(ops, disabled, null, 6, 6, 1)).toThrow(/locked/i);

    // Move curl-noise (9..9, muted) up right before drop (2)
    const movedUp = moveTimelineRow(ops, disabled, null, 9, 9, 2);
    expect(movedUp.ops[2].type).toBe('curl-noise');
    expect(movedUp.ops[3].type).toBe('drop');
    expect(movedUp.disabledIndices).toEqual(new Set([2]));

    // Move coalesced stir (3..5) down past comb-pattern (6) -> insertBefore 7
    const movedDown = moveTimelineRow(ops, new Set([3, 4, 5]), null, 3, 5, 7);
    expect(movedDown.ops[3].type).toBe('comb-pattern');
    expect(movedDown.ops[4].type).toBe('stir');
    expect(movedDown.ops[5].type).toBe('stir');
    expect(movedDown.ops[6].type).toBe('stir');
    expect(movedDown.disabledIndices).toEqual(new Set([4, 5, 6]));

    // Moving a row across a coalesced batch while scrubbed snaps headIndex onto a valid row boundary
    const batchScrub: RecipeOp[] = [
      { type: 'config', patch: { simRes: 64 } },
      { type: 'preset', name: 'swirl' },
      { type: 'stir', x0: 0.1, y0: 0.1, x1: 0.2, y1: 0.2, radius: 0.05, strength: 1.0, project: false },
      { type: 'stir', x0: 0.2, y0: 0.2, x1: 0.3, y1: 0.3, radius: 0.05, strength: 1.0 },
      { type: 'comb-pattern', name: 'bouquet' },
      { type: 'step', count: 2 },
    ];
    const movedAcrossBatch = moveTimelineRow(batchScrub, new Set(), 3, 4, 4, 2);
    expect(movedAcrossBatch.headIndex).toBe(4);

    // Moving when lockedLen === 0 with headIndex = 0 never produces -1
    const noLock: RecipeOp[] = [{ type: 'clear-ink' }, { type: 'step', count: 1 }];
    const movedNoLock = moveTimelineRow(noLock, new Set(), 0, 1, 1, 0);
    expect(movedNoLock.headIndex).toBe(0);

    // Editable schema min values must satisfy validateRecipeOp via applyTimelineRowEdit
    const minCheckOps: RecipeOp[] = [
      { type: 'generate-stone', numDrops: 30, dropRadius: 0.07, dropThickness: 0.5, seed: 12, clearFirst: true },
      { type: 'apply-velocity-field', field: { width: 2, height: 2, vectors: [0, 0, 0, 0, 0, 0, 0, 0], strength: 1.0, blend: 'add' } },
    ];
    const minCheckRows = buildTimelineRows(minCheckOps);
    for (const row of minCheckRows) {
      for (const field of row.fields) {
        if (field.type === 'number' && field.min !== undefined) {
          expect(() =>
            applyTimelineRowEdit(minCheckOps, row.startIndex, row.endIndex, field.key, field.min!),
          ).not.toThrow();
        }
      }
    }
  });

  it('groups multi-batch pointer strokes by strokeId across interleaved steps, omits coords on multi-segment splat-dye, enforces schema max bounds, and strips vectors', () => {
    const ops: RecipeOp[] = [
      { type: 'config', patch: { simRes: 64, inkRes: 128 } },
      { type: 'preset', name: 'stone' },
      { type: 'stir', x0: 0.1, y0: 0.2, x1: 0.2, y1: 0.2, radius: 0.05, strength: 1.0, project: false, strokeId: 3 },
      { type: 'stir', x0: 0.2, y0: 0.2, x1: 0.3, y1: 0.2, radius: 0.05, strength: 1.0, strokeId: 3 },
      { type: 'step', count: 2, dt: 1 / 60 },
      { type: 'stir', x0: 0.3, y0: 0.2, x1: 0.4, y1: 0.2, radius: 0.05, strength: 1.0, strokeId: 3 },
      { type: 'splat-dye', x: 0.5, y: 0.5, radius: 0.04, pigment: 1, thickness: 1.0, strokeId: 4 },
      { type: 'splat-dye', x: 0.5, y: 0.5, x1: 0.55, y1: 0.52, radius: 0.04, pigment: 1, thickness: 1.0, strokeId: 4 },
      {
        type: 'apply-velocity-field',
        field: { width: 4, height: 4, vectors: Array(32).fill(0.25), strength: 1.0, blend: 'add' },
      },
      { type: 'step', count: 10, dt: 1 / 60 },
    ];

    const rows = buildTimelineRows(ops, new Set(), null, { stripVectors: true });
    // config(0), preset(1), stir(2..5), splat-dye(6..7), apply-velocity-field(8), step(9)
    expect(rows).toHaveLength(6);
    const stirRow = rows[2];
    expect(stirRow.startIndex).toBe(2);
    expect(stirRow.endIndex).toBe(5);
    expect(stirRow.opCount).toBe(3);

    // Muting grouped stir row mutes only stir indices (2, 3, 5), keeping interleaved step (4) active
    const muted = toggleTimelineRange(ops, new Set(), stirRow.startIndex, stirRow.endIndex);
    expect(muted).toEqual(new Set([2, 3, 5]));
    const activeAfterMute = buildActivePlaybackRecipe(ops, muted, null);
    expect(activeAfterMute.some((o) => o.type === 'step' && o.count === 2)).toBe(true);
    expect(activeAfterMute.some((o) => o.type === 'stir')).toBe(false);

    // Editing grouped stir row updates only stir ops and skips interleaved step
    const edited = applyTimelineRowEdit(ops, stirRow.startIndex, stirRow.endIndex, 'strength', 2.4);
    expect((edited[2] as Extract<RecipeOp, { type: 'stir' }>).strength).toBe(2.4);
    expect((edited[3] as Extract<RecipeOp, { type: 'stir' }>).strength).toBe(2.4);
    expect((edited[4] as Extract<RecipeOp, { type: 'step' }>).count).toBe(2);
    expect((edited[5] as Extract<RecipeOp, { type: 'stir' }>).strength).toBe(2.4);

    // Multi-segment splat-dye omits x/y fields so edits never collapse all segments to one dot
    const dyeRow = rows[3];
    expect(dyeRow.opCount).toBe(2);
    expect(dyeRow.fields.map((f) => f.key)).toEqual(['radius', 'pigment', 'thickness']);

    // stripVectors empties heavy vector array on UI representativeOp without mutating source ops
    const vfRow = rows[4];
    expect((vfRow.representativeOp as Extract<RecipeOp, { type: 'apply-velocity-field' }>).field.vectors).toEqual([]);
    expect((ops[8] as Extract<RecipeOp, { type: 'apply-velocity-field' }>).field.vectors).toHaveLength(32);

    // Deleting grouped stir row (2..5) removes only stir ops (2, 3, 5) and preserves interleaved step (4)
    const afterDelStroke = deleteTimelineRange(ops, new Set([6, 9]), 6, stirRow.startIndex, stirRow.endIndex);
    expect(afterDelStroke.ops).toHaveLength(7);
    expect(afterDelStroke.ops[2]).toEqual({ type: 'step', count: 2, dt: 1 / 60 });
    expect(afterDelStroke.ops.some((o) => o.type === 'stir')).toBe(false);
    expect(afterDelStroke.disabledIndices).toEqual(new Set([3, 6]));
    // Index 3 sits inside the 2-segment splat-dye row [3..4], so normalizeScrubHeadIndex snaps to 4
    expect(afterDelStroke.headIndex).toBe(4);

    // Schema max bounds are enforced on commit (step.count max is 500)
    expect(() => applyTimelineRowEdit(ops, 9, 9, 'count', 501)).toThrow(/at most 500/i);
    expect(() => applyTimelineRowEdit(ops, 9, 9, 'count', 500)).not.toThrow();

    // Held Suminagashi drop pulses sharing a strokeId collapse into one timeline row across interleaved steps
    const sumiOps: RecipeOp[] = [
      { type: 'config', patch: { simRes: 64, inkRes: 128 } },
      { type: 'preset', name: 'stone' },
      { type: 'drop', x: 0.5, y: 0.5, radius: 0.024, pigment: 0, thickness: 0.6, mode: 'analytic', strokeId: 9 },
      { type: 'step', count: 1, dt: 1 / 60 },
      { type: 'drop', x: 0.5, y: 0.5, radius: 0.02, pigment: 0, thickness: 0.6, mode: 'analytic', strokeId: 9 },
      { type: 'drop', x: 0.5, y: 0.5, radius: 0.02, pigment: -1, thickness: 0, mode: 'analytic', strokeId: 10 },
      { type: 'drop', x: 0.5, y: 0.5, radius: 0.02, pigment: -1, thickness: 0, mode: 'analytic', strokeId: 10 },
    ];
    const sumiRows = buildTimelineRows(sumiOps);
    expect(sumiRows).toHaveLength(4); // config, preset, Sumi P1 ×2, Sumi Clear ×2
    expect(sumiRows[2].label).toBe('Sumi P1 ×2');
    expect(sumiRows[2].opCount).toBe(2);
    expect(sumiRows[2].startIndex).toBe(2);
    expect(sumiRows[2].endIndex).toBe(4);
    expect(sumiRows[3].label).toBe('Sumi Clear ×2');
    expect(sumiRows[3].opCount).toBe(2);
    const mutedSumi = toggleTimelineRange(sumiOps, new Set(), sumiRows[2].startIndex, sumiRows[2].endIndex);
    expect(mutedSumi).toEqual(new Set([2, 4]));

    // Grouped Sumi drop row displays combined area-equivalent radius sqrt(sum(r^2)) and scales pulses proportionally
    const expectedCombinedR = Math.hypot(0.024, 0.02);
    expect(computeGroupedDropEffectiveRadius(sumiOps, 2, 4)).toBeCloseTo(expectedCombinedR, 6);
    const radiusField = sumiRows[2].fields.find((f) => f.key === 'radius');
    expect(Number(radiusField?.value)).toBeCloseTo(expectedCombinedR, 4);
    expect(sumiRows[2].summary).toContain(`r=${Number(expectedCombinedR.toFixed(3))}`);

    const editedSumi = applyTimelineRowEdit(sumiOps, 2, 4, 'radius', 0.065);
    const d0 = editedSumi[2] as Extract<RecipeOp, { type: 'drop' }>;
    const d1 = editedSumi[4] as Extract<RecipeOp, { type: 'drop' }>;
    expect(d0.radius / d1.radius).toBeCloseTo(0.024 / 0.02, 5);
    expect(computeGroupedDropEffectiveRadius(editedSumi, 2, 4)).toBeCloseTo(0.065, 5);
    // Interleaved step op is untouched
    expect(editedSumi[3]).toEqual({ type: 'step', count: 1, dt: 1 / 60 });

    // inferSumiNextIsClearFromOps tracks the last active contact Sumi stroke across mutes, scrubs, and clear-ink
    expect(inferSumiNextIsClearFromOps(sumiOps)).toBe(false); // last stroke (id 10) is clear -> next is ink
    expect(inferSumiNextIsClearFromOps(sumiOps, new Set(), 4)).toBe(true); // scrubbed to ink stroke -> next is clear
    expect(inferSumiNextIsClearFromOps(sumiOps, new Set([5, 6]))).toBe(true); // clear stroke muted -> next is clear
    expect(inferSumiNextIsClearFromOps([...sumiOps.slice(0, 5), { type: 'clear-ink' }])).toBe(false);
    expect(inferSumiNextIsClearFromOps([...sumiOps.slice(0, 5), { type: 'generate-stone', clearFirst: true }])).toBe(false);
    expect(inferSumiNextIsClearFromOps([...sumiOps.slice(0, 5), { type: 'generate-stone' }])).toBe(false);
    expect(inferSumiNextIsClearFromOps([...sumiOps.slice(0, 5), { type: 'generate-stone', clearFirst: false }])).toBe(true);
  });
});

