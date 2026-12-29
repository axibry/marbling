import { describe, expect, it } from 'vitest';
import { parseSvgCombingPattern } from '../sim/svgCombing';
import { generateCombPattern } from '../sim/combPatterns';
import { evalMixwellPassPullback, VALID_COMB_PATTERNS } from '../sim/combMath';

describe('SVG combing pattern importer', () => {
  it('parses <g> layers as ordered simultaneous passes with viewBox normalization and Y-flip', () => {
    const svg = `<?xml version="1.0" encoding="UTF-8"?>
      <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">
        <!-- Pass 1: two simultaneous horizontal lines -->
        <g id="layer-1" stroke-width="4" data-mode="hybrid" data-speed="1.5">
          <line x1="10" y1="20" x2="90" y2="20" />
          <line x1="90" y1="80" x2="10" y2="80" stroke-width="2" />
        </g>
        <!-- Pass 2: polyline -->
        <g id="layer-2" data-mode="analytic">
          <polyline points="0,50 50,25 100,50" style="stroke-width: 6px; fill: none;" />
        </g>
      </svg>`;

    const passes = parseSvgCombingPattern(svg, 1.0);
    expect(passes).toHaveLength(2);

    expect(passes[0].label).toBe('layer-1');
    expect(passes[0].mode).toBe('hybrid');
    expect(passes[0].speed).toBeCloseTo(1.5, 6);
    expect(passes[0].strokes).toHaveLength(2);

    expect(passes[0].strokes[0].points[0][0]).toBeCloseTo(0.1, 5);
    expect(passes[0].strokes[0].points[0][1]).toBeCloseTo(0.8, 5);
    expect(passes[0].strokes[0].points[1][0]).toBeCloseTo(0.9, 5);
    expect(passes[0].strokes[0].points[1][1]).toBeCloseTo(0.8, 5);
    expect(passes[0].strokes[0].radius).toBeCloseTo(0.02, 5);

    expect(passes[0].strokes[1].points[0][0]).toBeCloseTo(0.9, 5);
    expect(passes[0].strokes[1].points[0][1]).toBeCloseTo(0.2, 5);
    expect(passes[0].strokes[1].points[1][0]).toBeCloseTo(0.1, 5);
    expect(passes[0].strokes[1].points[1][1]).toBeCloseTo(0.2, 5);
    expect(passes[0].strokes[1].radius).toBeCloseTo(0.01, 5);

    expect(passes[1].label).toBe('layer-2');
    expect(passes[1].mode).toBe('analytic');
    expect(passes[1].strokes).toHaveLength(1);
    expect(passes[1].strokes[0].points).toHaveLength(3);
    expect(passes[1].strokes[0].points[1][0]).toBeCloseTo(0.5, 5);
    expect(passes[1].strokes[0].points[1][1]).toBeCloseTo(0.75, 5);
    expect(passes[1].strokes[0].radius).toBeCloseTo(0.03, 5);
  });

  it('discretizes SVG <path> cubic/quadratic Beziers, relative commands, H/V, compact arcs, and multi-subpaths', () => {
    const svg = `<svg viewBox="0 0 200 200">
      <g id="curves" stroke-width="8">
        <path d="M 20 100 C 60 20 140 180 180 100" />
        <path d="m 20 180 q 80 -80 160 0 t 0 -40" />
        <path d="M 40 40 H 160 V 80 Z" />
        <path d="M 50 100 a50,50 0 01100,0" />
        <path d="M 10 10 L 50 10 M 10 30 L 50 30" />
      </g>
    </svg>`;

    const passes = parseSvgCombingPattern(svg, 0.5);
    expect(passes).toHaveLength(1);
    expect(passes[0].strokes).toHaveLength(6);

    const cubic = passes[0].strokes[0];
    expect(cubic.points.length).toBeGreaterThan(4);
    expect(cubic.points[0][0]).toBeCloseTo(0.1, 4);
    expect(cubic.points[0][1]).toBeCloseTo(0.5, 4);
    expect(cubic.points[cubic.points.length - 1][0]).toBeCloseTo(0.9, 4);
    expect(cubic.points[cubic.points.length - 1][1]).toBeCloseTo(0.5, 4);
    expect(cubic.radius).toBeCloseTo(0.01, 5);

    const box = passes[0].strokes[2];
    expect(box.points[0][0]).toBeCloseTo(0.2, 4);
    expect(box.points[0][1]).toBeCloseTo(0.8, 4);
    expect(box.points[box.points.length - 1][0]).toBeCloseTo(0.2, 4);
    expect(box.points[box.points.length - 1][1]).toBeCloseTo(0.8, 4);

    // Compact relative arc `a50,50 0 01100,0` starts at (0.25, 0.5), ends at (0.75, 0.5)
    const arc = passes[0].strokes[3];
    expect(arc.points.length).toBeGreaterThan(4);
    expect(arc.points[0][0]).toBeCloseTo(0.25, 4);
    expect(arc.points[arc.points.length - 1][0]).toBeCloseTo(0.75, 4);
    const maxY = Math.max(...arc.points.map((p) => p[1]));
    expect(maxY).toBeGreaterThan(0.7);
  });

  it('handles quoted >, < in <desc>, CDATA, compact transforms, local-space Bezier flatness, and shape data-mode', () => {
    const svg = `<!DOCTYPE svg PUBLIC "-//W3C//DTD SVG 1.1//EN" [<!ENTITY foo "bar">]>
      <svg viewBox="0 0 1000 1000">
        <metadata id="m1" />
        <g id="a > b" data-mode="hybrid" stroke-width="20" transform="translate(500-200)">
          <desc/>
          <line x1="0" y1="500" x2="200" y2="500" />
          <line x1="0" y1="600" x2="200" y2="600" data-mode="physical" />
          <polyline points="10,10 10,10" />
        </g>
        <desc>a < b &amp; c > d</desc>
        <metadata id="m2"></metadata>
        <style><![CDATA[.cls { stroke: red; } /* <line x1="0" y1="0" x2="999" y2="999"/> */]]></style>
        <g transform="scale(100)">
          <path d="M 0 5 C 3 0 7 10 10 5" stroke-width="0.2" />
        </g>
      </svg>`;

    const passes = parseSvgCombingPattern(svg, 1.0);
    // Group 1 splits into 2 passes due to shape-level data-mode override; Group 2 is pass 3; degenerate polyline skipped
    expect(passes).toHaveLength(3);
    expect(passes[0].label).toBe('a > b');
    expect(passes[0].mode).toBe('hybrid');
    expect(passes[0].strokes).toHaveLength(1);
    expect(passes[0].strokes[0].radius).toBeCloseTo(0.01, 5);
    // translate(500, -200): (0,500) -> (500,300) -> fluid (0.5, 0.7)
    expect(passes[0].strokes[0].points[0][0]).toBeCloseTo(0.5, 4);
    expect(passes[0].strokes[0].points[0][1]).toBeCloseTo(0.7, 4);

    // Shape-level data-mode override
    expect(passes[1].mode).toBe('physical');
    expect(passes[1].strokes).toHaveLength(1);

    // Local-space Bezier flatness under scale(100) produces dense curve (> 20 vertices)
    expect(passes[2].strokes).toHaveLength(1);
    expect(passes[2].strokes[0].points.length).toBeGreaterThan(20);
  });

  it('applies nested <g> SVG transforms and rejects empty or invalid SVG inputs', () => {
    const svg = `<svg viewBox="0 0 100 100">
      <g transform="translate(20, 10) scale(2)">
        <line x1="5" y1="10" x2="25" y2="10" stroke-width="2" />
      </g>
    </svg>`;
    const passes = parseSvgCombingPattern(svg, 1.0);
    expect(passes).toHaveLength(1);
    const s = passes[0].strokes[0];
    expect(s.points[0][0]).toBeCloseTo(0.3, 4);
    expect(s.points[0][1]).toBeCloseTo(0.7, 4);
    expect(s.points[1][0]).toBeCloseTo(0.7, 4);
    expect(s.points[1][1]).toBeCloseTo(0.7, 4);
    expect(s.radius).toBeCloseTo(0.02, 4);

    expect(() => parseSvgCombingPattern('<not-svg/>')).toThrow();
    expect(() => parseSvgCombingPattern('<svg viewBox="0 0 100 100"></svg>')).toThrow();
    expect(() =>
      parseSvgCombingPattern('<svg viewBox="0 0 100 100"><g data-mode="bogus"><line x1="0" y1="0" x2="10" y2="0"/></g></svg>'),
    ).toThrow();
    expect(() =>
      parseSvgCombingPattern('<svg viewBox="0 0 100 100"><line x1="0" y1="0" x2="10" y2="0" data-mode="bogus"/></svg>'),
    ).toThrow();
  });
});

describe('Built-in marbling combing pattern presets', () => {
  it('generates valid in-bounds multi-pass CombPass arrays for all 11 named patterns and evaluates cleanly on periodic & walled trays', () => {
    expect(VALID_COMB_PATTERNS).toEqual([
      'bouquet',
      'bouquet2way',
      'birdwing',
      'birdwing2way',
      'dovetail',
      'chrysanthemum',
      'spiked',
      'brushed',
      'truchet',
      'hexagonal',
      'hyperbolic',
    ]);

    expect(() => generateCombPattern('bouquet', NaN)).toThrow();
    expect(() => generateCombPattern('bouquet', 0)).toThrow();

    for (const name of VALID_COMB_PATTERNS) {
      const passes = generateCombPattern(name, 1.0);
      expect(passes.length).toBeGreaterThanOrEqual(1);
      for (const pass of passes) {
        expect(pass.strokes.length).toBeGreaterThanOrEqual(2);
        for (const stroke of pass.strokes) {
          expect(stroke.points.length).toBeGreaterThanOrEqual(2);
          expect(stroke.radius).toBeGreaterThan(0);
          expect(stroke.radius).toBeLessThan(0.2);
          for (const [x, y] of stroke.points) {
            expect(Number.isFinite(x)).toBe(true);
            expect(Number.isFinite(y)).toBe(true);
            expect(x).toBeGreaterThanOrEqual(0);
            expect(x).toBeLessThanOrEqual(1);
            expect(y).toBeGreaterThanOrEqual(0);
            expect(y).toBeLessThanOrEqual(1);
          }
        }
        // Smoke-check Mixwell pullback on both periodic and walled trays
        const [pxP, pyP] = evalMixwellPassPullback(0.37, 0.61, pass, 'periodic', 'periodic');
        const [pxW, pyW] = evalMixwellPassPullback(0.37, 0.61, pass, 'walled', 'walled');
        for (const v of [pxP, pyP, pxW, pyW]) {
          expect(Number.isFinite(v)).toBe(true);
          expect(v).toBeGreaterThanOrEqual(0);
          expect(v).toBeLessThanOrEqual(1);
        }
      }
    }
  });

  it('bouquet2way and birdwing2way contain simultaneous opposing strokes and brushed uses dense fine bristles', () => {
    for (const name of ['bouquet2way', 'birdwing2way'] as const) {
      const passes = generateCombPattern(name, 1.0);
      const hasOpposingPass = passes.some((p) => {
        let posDir = 0;
        let negDir = 0;
        for (const s of p.strokes) {
          const dx = s.points[s.points.length - 1][0] - s.points[0][0];
          const dy = s.points[s.points.length - 1][1] - s.points[0][1];
          const dominant = Math.abs(dx) >= Math.abs(dy) ? dx : dy;
          if (dominant > 0.05) posDir++;
          else if (dominant < -0.05) negDir++;
        }
        return posDir >= 2 && negDir >= 2;
      });
      expect(hasOpposingPass).toBe(true);
    }

    const brushed = generateCombPattern('brushed', 1.0);
    const maxStrokeCount = Math.max(...brushed.map((p) => p.strokes.length));
    expect(maxStrokeCount).toBeGreaterThanOrEqual(32);
    const minRadius = Math.min(...brushed.flatMap((p) => p.strokes.map((s) => s.radius)));
    expect(minRadius).toBeLessThanOrEqual(0.006);

    const scaled = generateCombPattern('bouquet', 2.0);
    const base = generateCombPattern('bouquet', 1.0);
    expect(scaled[0].strokes[0].radius).toBeCloseTo(base[0].strokes[0].radius * 2.0, 5);
  });
});
