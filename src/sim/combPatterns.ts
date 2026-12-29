/**
 * Built-in traditional & modern digital marbling combing pattern presets.
 * Inspired by Amanda Ghassaei's Digital Marbling (2022) pattern library and
 * Mixwell cylindrical-tine RDF composition (James & James, SIGGRAPH 2026).
 *
 * All 8 patterns return canonical `CombPass[]` arrays compatible with Analytic (Mixwell RDF),
 * Hybrid (RDF + Wake), and Physical (Moving Tines) execution modes, with all vertices strictly
 * inside `[0, 1]^2` so they tile cleanly on periodic domains AND comb uniformly on walled trays.
 */

import type { CombMode, CombPass, CombPatternName, CombStroke } from './combMath';

const clampRadius = (r: number) => Math.max(0.001, Math.min(0.2, r));

function makeStraightInfinitePass(
  axis: 'x' | 'y',
  count: number,
  offsetFrac: number,
  direction: 1 | -1,
  radius: number,
  label: string,
  mode?: CombMode,
): CombPass {
  const strokes: CombStroke[] = [];
  for (let i = 0; i < count; i++) {
    const c = (i + offsetFrac) / count;
    const p0: [number, number] =
      axis === 'x' ? [direction > 0 ? 0 : 1, c] : [c, direction > 0 ? 0 : 1];
    const p1: [number, number] =
      axis === 'x' ? [direction > 0 ? 1 : 0, c] : [c, direction > 0 ? 1 : 0];
    strokes.push({ points: [p0, p1], radius: clampRadius(radius), infinite: true });
  }
  const pass: CombPass = { strokes, label };
  if (mode !== undefined) pass.mode = mode;
  return pass;
}

function makeOpposingInfinitePass(
  axis: 'x' | 'y',
  pairs: number,
  radius: number,
  label: string,
  mode?: CombMode,
): CombPass {
  const total = pairs * 2;
  const strokes: CombStroke[] = [];
  for (let i = 0; i < total; i++) {
    const c = (i + 0.5) / total;
    const dir = i % 2 === 0 ? 1 : -1;
    const p0: [number, number] = axis === 'x' ? [dir > 0 ? 0 : 1, c] : [c, dir > 0 ? 0 : 1];
    const p1: [number, number] = axis === 'x' ? [dir > 0 ? 1 : 0, c] : [c, dir > 0 ? 1 : 0];
    strokes.push({ points: [p0, p1], radius: clampRadius(radius), infinite: true });
  }
  const pass: CombPass = { strokes, label };
  if (mode !== undefined) pass.mode = mode;
  return pass;
}

function makeWavePolyline(
  axis: 'x' | 'y',
  center: number,
  direction: 1 | -1,
  amplitude: number,
  cycles: number,
  phase: number,
  segments: number,
  triangleWave = false,
): [number, number][] {
  const pts: [number, number][] = [];
  for (let i = 0; i <= segments; i++) {
    const u = direction > 0 ? i / segments : 1 - i / segments;
    const theta = cycles * u + phase;
    let wave: number;
    if (triangleWave) {
      const f = theta - Math.floor(theta);
      wave = f < 0.25 ? 4 * f : f < 0.75 ? 2 - 4 * f : 4 * f - 4;
    } else {
      wave = Math.sin(2 * Math.PI * theta);
    }
    const v = center + amplitude * wave;
    pts.push(axis === 'x' ? [u, v] : [v, u]);
  }
  return pts;
}

/**
 * Generates one of the 8 built-in marbling combing pattern presets.
 */
export function generateCombPattern(
  name: CombPatternName,
  tineWidthScale = 1.0,
  mode?: CombMode,
): CombPass[] {
  if (!Number.isFinite(tineWidthScale) || tineWidthScale <= 0) {
    throw new Error(`Invalid tineWidthScale "${tineWidthScale}". Expected a positive finite number.`);
  }
  const s = Math.max(0.1, tineWidthScale);
  const withMode = (pass: CombPass): CombPass => (mode !== undefined ? { ...pass, mode } : pass);

  switch (name) {
    case 'bouquet': {
      // Classic Peacock / Bouquet: Gel-Git base -> Nonpareil fine rake -> scalloped vertical arches
      const gel = makeStraightInfinitePass('x', 8, 0.25, 1, 0.015 * s, 'gel-git-fwd', mode);
      const git = makeStraightInfinitePass('x', 8, 0.75, -1, 0.015 * s, 'gel-git-rev', mode);
      const nonpareil = makeStraightInfinitePass('y', 16, 0.5, -1, 0.008 * s, 'nonpareil', mode);
      const archStrokes: CombStroke[] = [];
      const cols = 6;
      for (let i = 0; i < cols; i++) {
        const cx = (i + 0.5) / cols;
        archStrokes.push({
          points: makeWavePolyline('y', cx, 1, 0.048, 2, (i % 2) * 0.5, 24, false),
          radius: clampRadius(0.013 * s),
        });
      }
      return [gel, git, nonpareil, withMode({ strokes: archStrokes, label: 'bouquet-arches' })];
    }

    case 'bouquet2way': {
      // Two-way Bouquet (Amanda Ghassaei): simultaneous opposing wavy bouquet passes
      const gelGit = makeOpposingInfinitePass('x', 6, 0.014 * s, 'gel-git-2way', mode);
      const nonpareil = makeStraightInfinitePass('y', 16, 0.5, -1, 0.008 * s, 'nonpareil', mode);
      const opposingArches: CombStroke[] = [];
      const cols = 8;
      for (let i = 0; i < cols; i++) {
        const cx = (i + 0.5) / cols;
        const dir: 1 | -1 = i % 2 === 0 ? 1 : -1;
        opposingArches.push({
          points: makeWavePolyline('y', cx, dir, 0.042, 2, (i % 2) * 0.5, 24, false),
          radius: clampRadius(0.012 * s),
        });
      }
      return [gelGit, nonpareil, withMode({ strokes: opposingArches, label: 'bouquet-2way-arches' })];
    }

    case 'birdwing': {
      // Classic Birdwing (Chevron): Gel-Git -> Nonpareil -> zig-zag triangle-wave chevron pass
      const gel = makeStraightInfinitePass('x', 8, 0.25, 1, 0.014 * s, 'gel-git-fwd', mode);
      const git = makeStraightInfinitePass('x', 8, 0.75, -1, 0.014 * s, 'gel-git-rev', mode);
      const nonpareil = makeStraightInfinitePass('y', 16, 0.5, -1, 0.008 * s, 'nonpareil', mode);
      const wings: CombStroke[] = [];
      const rows = 6;
      for (let i = 0; i < rows; i++) {
        const cy = (i + 0.5) / rows;
        wings.push({
          points: makeWavePolyline('x', cy, 1, 0.055, 2, 0.25, 16, true),
          radius: clampRadius(0.013 * s),
        });
      }
      return [gel, git, nonpareil, withMode({ strokes: wings, label: 'birdwing-chevrons' })];
    }

    case 'birdwing2way': {
      // Two-way Birdwing: simultaneous opposing chevron rows in one pass
      const gelGit = makeOpposingInfinitePass('x', 6, 0.014 * s, 'gel-git-2way', mode);
      const nonpareil = makeStraightInfinitePass('y', 16, 0.5, -1, 0.008 * s, 'nonpareil', mode);
      const wings2Way: CombStroke[] = [];
      const rows = 8;
      for (let i = 0; i < rows; i++) {
        const cy = (i + 0.5) / rows;
        const dir: 1 | -1 = i % 2 === 0 ? 1 : -1;
        wings2Way.push({
          points: makeWavePolyline('x', cy, dir, 0.048, 2, (i % 2) * 0.5, 16, true),
          radius: clampRadius(0.012 * s),
        });
      }
      return [gelGit, nonpareil, withMode({ strokes: wings2Way, label: 'birdwing-2way-chevrons' })];
    }

    case 'dovetail': {
      // Dovetail: interlocking broad opposing S-waves followed by fine opposing cross-comb
      const pass1Strokes: CombStroke[] = [];
      const pass2Strokes: CombStroke[] = [];
      const count = 6;
      for (let i = 0; i < count; i++) {
        const c = (i + 0.5) / count;
        const dir: 1 | -1 = i % 2 === 0 ? 1 : -1;
        pass1Strokes.push({
          points: makeWavePolyline('x', c, dir, 0.06, 1, 0, 24, false),
          radius: clampRadius(0.018 * s),
        });
        pass2Strokes.push({
          points: makeWavePolyline('y', c, dir, 0.05, 2, 0.25, 24, false),
          radius: clampRadius(0.012 * s),
        });
      }
      return [
        withMode({ strokes: pass1Strokes, label: 'dovetail-horizontal' }),
        withMode({ strokes: pass2Strokes, label: 'dovetail-vertical' }),
      ];
    }

    case 'chrysanthemum': {
      // Chrysanthemum: radiating spiral petal strokes across a 2x2 periodic floral lattice
      const centers: [number, number][] = [
        [0.25, 0.25],
        [0.75, 0.25],
        [0.25, 0.75],
        [0.75, 0.75],
      ];
      const outerPetals: CombStroke[] = [];
      const innerPetals: CombStroke[] = [];
      const petalsPerFlower = 8;

      for (const [cx, cy] of centers) {
        for (let k = 0; k < petalsPerFlower; k++) {
          const baseAngle = (k / petalsPerFlower) * Math.PI * 2;
          const ptsOut: [number, number][] = [];
          const ptsIn: [number, number][] = [];
          const steps = 10;
          for (let j = 0; j <= steps; j++) {
            const t = j / steps;
            const rOut = 0.03 + 0.18 * t;
            const aOut = baseAngle + 0.35 * t;
            ptsOut.push([cx + rOut * Math.cos(aOut), cy + rOut * Math.sin(aOut)]);

            const rIn = 0.19 - 0.15 * t;
            const aIn = baseAngle + Math.PI / petalsPerFlower - 0.3 * t;
            ptsIn.push([cx + rIn * Math.cos(aIn), cy + rIn * Math.sin(aIn)]);
          }
          outerPetals.push({ points: ptsOut, radius: clampRadius(0.011 * s) });
          innerPetals.push({ points: ptsIn, radius: clampRadius(0.009 * s) });
        }
      }

      return [
        withMode({ strokes: outerPetals, label: 'chrysanthemum-outward' }),
        withMode({ strokes: innerPetals, label: 'chrysanthemum-inward' }),
      ];
    }

    case 'spiked': {
      // Spiked: sharp opposing crossed V-sawtooth passes strictly inside [0, 1]^2 + fine opposing rake
      const spikeVert: CombStroke[] = [];
      const spikeHoriz: CombStroke[] = [];
      const lines = 8;
      for (let i = 0; i < lines; i++) {
        const c = (i + 0.5) / lines; // [0.0625 .. 0.9375], amp 0.056 => strictly in [0.0065, 0.9935]
        const dir: 1 | -1 = i % 2 === 0 ? 1 : -1;
        spikeVert.push({
          points: makeWavePolyline('y', c, dir, 0.056, 3, (i % 2) * 0.5, 12, true),
          radius: clampRadius(0.010 * s),
        });
        spikeHoriz.push({
          points: makeWavePolyline('x', c, dir, 0.056, 3, (i % 2) * 0.5, 12, true),
          radius: clampRadius(0.010 * s),
        });
      }
      const finePull = makeOpposingInfinitePass('x', 10, 0.007 * s, 'spiked-opposing', mode);
      return [
        withMode({ strokes: spikeVert, label: 'spiked-vertical-zigzag' }),
        withMode({ strokes: spikeHoriz, label: 'spiked-horizontal-zigzag' }),
        finePull,
      ];
    }

    case 'brushed': {
      // Brushed: ultra-fine dense bristle arrays (48 fine tines) creating silky combed texture
      const pass1 = makeOpposingInfinitePass('x', 24, 0.004 * s, 'brushed-fine-horizontal', mode);
      const pass2 = makeStraightInfinitePass('y', 48, 0.5, -1, 0.0035 * s, 'brushed-fine-vertical', mode);
      return [pass1, pass2];
    }
  }
}
