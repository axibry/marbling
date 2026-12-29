import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  VALID_ADVECTION_MODES,
  VALID_BOUNDARY_MODES,
  VALID_COMB_MODES,
  VALID_COMB_PATTERNS,
  VALID_DROP_MODES,
  VALID_INK_RES,
  VALID_OPTICAL_MODES,
  VALID_PRESETS,
  VALID_SIM_RES,
  VALID_VIEW_MODES,
  VALID_WORKFLOWS,
  defaultMaxDivergenceLimit,
  isValidAdvectionMode,
  isValidBoundaryMode,
  isValidCombMode,
  isValidCombPattern,
  isValidDropMode,
  isValidInkRes,
  isValidOpticalMode,
  isValidPreset,
  isValidSimRes,
  isValidViewMode,
  isValidWorkflow,
  type AdvectionMode,
  type BoundaryMode,
  type CombMode,
  type CombPatternName,
  type DropMode,
  type InkRes,
  type OpticalMode,
  type PresetName,
  type RecipeOp,
  type SimRes,
  type ViewMode,
  type WorkflowName,
} from '../src/sim/types';
import { launchHeadlessWebGpu } from './webgpuBrowser';

interface CliArgs {
  preset: PresetName;
  presetExplicit: boolean;
  workflow?: WorkflowName;
  simRes: SimRes;
  inkRes?: InkRes;
  advection?: AdvectionMode;
  lfmWindow?: number;
  reinitThreshold?: number;
  localReinit?: boolean;
  buoyancy?: number;
  shearJetStrength?: number;
  shearJetBands?: number;
  thicknessViscosity?: number;
  inkDiffusion?: number;
  optical?: OpticalMode;
  dropMode?: DropMode;
  numDrops?: number;
  dropRadius?: number;
  surfacePressure?: number;
  combMode?: CombMode;
  combPattern?: CombPatternName;
  curlNoise?: number;
  bcX?: BoundaryMode;
  bcY?: BoundaryMode;
  steps: number;
  seed: number;
  views: ViewMode[];
  tiled: boolean;
  recipePath?: string;
  outDir?: string;
  maxDiv?: number;
  size: number;
}

export function parseCli(argv: string[]): CliArgs {
  const args: CliArgs = {
    preset: 'swirl',
    presetExplicit: false,
    simRes: 256,
    steps: 60,
    seed: 42,
    views: ['dye', 'vorticity', 'divergence'],
    tiled: false,
    size: 512,
  };

  const requireValue = (flag: string, idx: number): string => {
    const val = argv[idx];
    if (val === undefined || val.startsWith('--')) {
      throw new Error(`Missing value for ${flag}`);
    }
    return val;
  };

  for (let i = 0; i < argv.length; i++) {
    const flag = argv[i];
    switch (flag) {
      case '--preset': {
        const val = requireValue(flag, ++i);
        if (!isValidPreset(val)) {
          throw new Error(`Invalid --preset "${val}". Expected one of: ${VALID_PRESETS.join(', ')}`);
        }
        args.preset = val;
        args.presetExplicit = true;
        break;
      }
      case '--simRes': {
        const val = Number(requireValue(flag, ++i));
        if (!isValidSimRes(val)) {
          throw new Error(`Invalid --simRes "${val}". Expected one of: ${VALID_SIM_RES.join(', ')}`);
        }
        args.simRes = val;
        break;
      }
      case '--inkRes': {
        const val = Number(requireValue(flag, ++i));
        if (!isValidInkRes(val)) {
          throw new Error(`Invalid --inkRes "${val}". Expected one of: ${VALID_INK_RES.join(', ')}`);
        }
        args.inkRes = val;
        break;
      }
      case '--advection': {
        const val = requireValue(flag, ++i);
        if (!isValidAdvectionMode(val)) {
          throw new Error(`Invalid --advection "${val}". Expected one of: ${VALID_ADVECTION_MODES.join(', ')}`);
        }
        args.advection = val;
        break;
      }
      case '--lfmWindow': {
        const val = Number(requireValue(flag, ++i));
        if (!Number.isInteger(val) || val < 1 || val > 16) {
          throw new Error(`Invalid --lfmWindow "${val}". Expected an integer in [1, 16].`);
        }
        args.lfmWindow = val;
        break;
      }
      case '--reinitThreshold': {
        const val = Number(requireValue(flag, ++i));
        if (!Number.isFinite(val) || val <= 0) {
          throw new Error(`Invalid --reinitThreshold "${val}". Expected a positive finite number.`);
        }
        args.reinitThreshold = val;
        break;
      }
      case '--localReinit': {
        const val = requireValue(flag, ++i);
        if (val !== '0' && val !== '1' && val !== 'true' && val !== 'false') {
          throw new Error(`Invalid --localReinit "${val}". Expected 0, 1, true, or false.`);
        }
        args.localReinit = val === '1' || val === 'true';
        break;
      }
      case '--buoyancy': {
        const val = Number(requireValue(flag, ++i));
        if (!Number.isFinite(val)) {
          throw new Error(`Invalid --buoyancy "${val}". Expected a finite number.`);
        }
        args.buoyancy = val;
        break;
      }
      case '--optical': {
        const val = requireValue(flag, ++i);
        if (!isValidOpticalMode(val)) {
          throw new Error(`Invalid --optical "${val}". Expected one of: ${VALID_OPTICAL_MODES.join(', ')}`);
        }
        args.optical = val;
        break;
      }
      case '--dropMode': {
        const val = requireValue(flag, ++i);
        if (!isValidDropMode(val)) {
          throw new Error(`Invalid --dropMode "${val}". Expected one of: ${VALID_DROP_MODES.join(', ')}`);
        }
        args.dropMode = val;
        break;
      }
      case '--numDrops': {
        const val = Number(requireValue(flag, ++i));
        if (!Number.isInteger(val) || val < 1 || val > 512) {
          throw new Error(`Invalid --numDrops "${val}". Expected an integer in [1, 512].`);
        }
        args.numDrops = val;
        break;
      }
      case '--dropRadius': {
        const val = Number(requireValue(flag, ++i));
        if (!Number.isFinite(val) || val <= 0 || val > 0.45) {
          throw new Error(`Invalid --dropRadius "${val}". Expected a number in (0, 0.45].`);
        }
        args.dropRadius = val;
        break;
      }
      case '--surfacePressure': {
        const val = Number(requireValue(flag, ++i));
        if (!Number.isFinite(val) || val < 0 || val > 20) {
          throw new Error(`Invalid --surfacePressure "${val}". Expected a number in [0, 20].`);
        }
        args.surfacePressure = val;
        break;
      }
      case '--bcX': {
        const val = requireValue(flag, ++i);
        if (!isValidBoundaryMode(val)) {
          throw new Error(`Invalid --bcX "${val}". Expected one of: ${VALID_BOUNDARY_MODES.join(', ')}`);
        }
        args.bcX = val;
        break;
      }
      case '--bcY': {
        const val = requireValue(flag, ++i);
        if (!isValidBoundaryMode(val)) {
          throw new Error(`Invalid --bcY "${val}". Expected one of: ${VALID_BOUNDARY_MODES.join(', ')}`);
        }
        args.bcY = val;
        break;
      }
      case '--steps': {
        const val = Number(requireValue(flag, ++i));
        if (!Number.isInteger(val) || val < 0) {
          throw new Error(`Invalid --steps "${val}". Expected a non-negative integer.`);
        }
        args.steps = val;
        break;
      }
      case '--seed': {
        const val = Number(requireValue(flag, ++i));
        if (!Number.isFinite(val)) {
          throw new Error(`Invalid --seed "${val}". Expected a finite number.`);
        }
        args.seed = Math.floor(val);
        break;
      }
      case '--views': {
        const raw = requireValue(flag, ++i)
          .split(',')
          .map((s) => s.trim())
          .filter(Boolean);
        for (const v of raw) {
          if (!isValidViewMode(v)) {
            throw new Error(`Invalid view "${v}" in --views. Expected one of: ${VALID_VIEW_MODES.join(', ')}`);
          }
        }
        args.views = raw as ViewMode[];
        break;
      }
      case '--tiled':
        args.tiled = true;
        break;
      case '--recipe':
        args.recipePath = requireValue(flag, ++i);
        break;
      case '--out':
        args.outDir = requireValue(flag, ++i);
        break;
      case '--maxDiv': {
        const val = Number(requireValue(flag, ++i));
        if (!Number.isFinite(val) || val <= 0) {
          throw new Error(`Invalid --maxDiv "${val}". Expected a positive number.`);
        }
        args.maxDiv = val;
        break;
      }
      case '--size': {
        const val = Number(requireValue(flag, ++i));
        if (!Number.isInteger(val) || val < 16 || val > 4096) {
          throw new Error(`Invalid --size "${val}". Expected an integer in [16, 4096].`);
        }
        args.size = val;
        break;
      }
      case '--combMode': {
        const val = requireValue(flag, ++i);
        if (!isValidCombMode(val)) {
          throw new Error(`Invalid --combMode "${val}". Expected one of: ${VALID_COMB_MODES.join(', ')}`);
        }
        args.combMode = val;
        break;
      }
      case '--combPattern': {
        const val = requireValue(flag, ++i);
        if (!isValidCombPattern(val)) {
          throw new Error(
            `Invalid --combPattern "${val}". Expected one of: ${VALID_COMB_PATTERNS.join(', ')}`,
          );
        }
        args.combPattern = val;
        break;
      }
      case '--curlNoise': {
        const val = Number(requireValue(flag, ++i));
        if (!Number.isFinite(val) || val < 0 || val > 10) {
          throw new Error(`Invalid --curlNoise "${val}". Expected a number in [0, 10].`);
        }
        args.curlNoise = val;
        break;
      }
      case '--workflow': {
        const val = requireValue(flag, ++i);
        if (!isValidWorkflow(val)) {
          throw new Error(`Invalid --workflow "${val}". Expected one of: ${VALID_WORKFLOWS.join(', ')}`);
        }
        args.workflow = val;
        break;
      }
      case '--shearJetStrength': {
        const val = Number(requireValue(flag, ++i));
        if (!Number.isFinite(val) || val < 0 || val > 5) {
          throw new Error(`Invalid --shearJetStrength "${val}". Expected a number in [0, 5].`);
        }
        args.shearJetStrength = val;
        break;
      }
      case '--shearJetBands': {
        const val = Number(requireValue(flag, ++i));
        if (!Number.isInteger(val) || val < 1 || val > 8) {
          throw new Error(`Invalid --shearJetBands "${val}". Expected an integer in [1, 8].`);
        }
        args.shearJetBands = val;
        break;
      }
      case '--thicknessViscosity': {
        const val = Number(requireValue(flag, ++i));
        if (!Number.isFinite(val) || val < 0 || val > 0.1) {
          throw new Error(`Invalid --thicknessViscosity "${val}". Expected a number in [0, 0.1].`);
        }
        args.thicknessViscosity = val;
        break;
      }
      case '--inkDiffusion': {
        const val = Number(requireValue(flag, ++i));
        if (!Number.isFinite(val) || val < 0 || val > 0.05) {
          throw new Error(`Invalid --inkDiffusion "${val}". Expected a number in [0, 0.05].`);
        }
        args.inkDiffusion = val;
        break;
      }
      default:
        throw new Error(`Unknown CLI flag: "${flag}"`);
    }
  }
  return args;
}

async function main(): Promise<void> {
  const cli = parseCli(process.argv.slice(2));
  const rootDir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
  const harness = await launchHeadlessWebGpu(rootDir);

  try {
    const query = new URLSearchParams({
      ...(!cli.workflow || cli.presetExplicit ? { preset: cli.preset } : {}),
      simRes: String(cli.simRes),
      seed: String(cli.seed),
      paused: '1',
      ...(cli.workflow ? { workflow: cli.workflow } : {}),
      ...(cli.inkRes ? { inkRes: String(cli.inkRes) } : {}),
      ...(cli.advection ? { advection: cli.advection } : {}),
      ...(cli.lfmWindow !== undefined ? { lfmWindow: String(cli.lfmWindow) } : {}),
      ...(cli.reinitThreshold !== undefined ? { reinitThreshold: String(cli.reinitThreshold) } : {}),
      ...(cli.localReinit !== undefined ? { localReinit: cli.localReinit ? '1' : '0' } : {}),
      ...(cli.buoyancy !== undefined ? { buoyancy: String(cli.buoyancy) } : {}),
      ...(cli.shearJetStrength !== undefined ? { shearJetStrength: String(cli.shearJetStrength) } : {}),
      ...(cli.shearJetBands !== undefined ? { shearJetBands: String(cli.shearJetBands) } : {}),
      ...(cli.thicknessViscosity !== undefined ? { thicknessViscosity: String(cli.thicknessViscosity) } : {}),
      ...(cli.inkDiffusion !== undefined ? { inkDiffusion: String(cli.inkDiffusion) } : {}),
      ...(cli.optical ? { optical: cli.optical } : {}),
      ...(cli.dropMode ? { dropMode: cli.dropMode } : {}),
      ...(cli.numDrops !== undefined ? { numDrops: String(cli.numDrops) } : {}),
      ...(cli.dropRadius !== undefined ? { dropRadius: String(cli.dropRadius) } : {}),
      ...(cli.surfacePressure !== undefined ? { surfacePressure: String(cli.surfacePressure) } : {}),
      ...(cli.combMode ? { combMode: cli.combMode } : {}),
      ...(cli.bcX ? { bcX: cli.bcX } : {}),
      ...(cli.bcY ? { bcY: cli.bcY } : {}),
      ...(cli.tiled ? { tiled: '1' } : {}),
    });

    const { page, consoleErrors, pageErrors } = await harness.openPage(query.toString());

    let metrics;
    if (cli.recipePath) {
      const raw = fs.readFileSync(path.resolve(cli.recipePath), 'utf8');
      const ops = JSON.parse(raw) as RecipeOp[];
      metrics = await page.evaluate(async (recipe) => window.__marbling!.runRecipe(recipe), ops);
    } else {
      if (cli.combPattern) {
        await page.evaluate(
          async ({ pattern, mode }) => {
            await window.__marbling!.applyCombPattern(pattern, { mode });
          },
          { pattern: cli.combPattern, mode: cli.combMode },
        );
      }
      if (cli.curlNoise !== undefined && cli.curlNoise > 0) {
        await page.evaluate(
          async (strength) => {
            await window.__marbling!.applyCurlNoise({ strength });
          },
          cli.curlNoise,
        );
      }
      metrics = await page.evaluate(async (n) => window.__marbling!.step(n), cli.steps);
    }

    const gpuErrors = await page.evaluate(() => window.__marbling!.getErrors());
    const adapterInfo = await page.evaluate(() => window.__marbling!.getAdapterInfo());
    const savedFiles: string[] = [];

    if (cli.outDir) {
      const outPath = path.resolve(cli.outDir);
      fs.mkdirSync(outPath, { recursive: true });
      const filePrefix = cli.workflow ?? cli.preset;

      for (const viewMode of cli.views) {
        const dataUrl = await page.evaluate(
          async ({ mode, tiled, size }) =>
            window.__marbling!.capturePNG({ viewMode: mode, tiled, size }),
          { mode: viewMode, tiled: cli.tiled, size: cli.size },
        );
        const base64 = dataUrl.replace(/^data:image\/png;base64,/, '');
        const filePath = path.join(outPath, `${filePrefix}_${viewMode}.png`);
        fs.writeFileSync(filePath, Buffer.from(base64, 'base64'));
        savedFiles.push(filePath);
      }

      const metricsFile = path.join(outPath, `${filePrefix}_metrics.json`);
      fs.writeFileSync(
        metricsFile,
        JSON.stringify({ cli, adapterInfo, metrics, gpuErrors, consoleErrors, pageErrors }, null, 2),
      );
      savedFiles.push(metricsFile);
    }

    const maxDivLimit = cli.maxDiv ?? defaultMaxDivergenceLimit(metrics.simRes, metrics.maxSpeed);
    const failures: string[] = [];
    if (gpuErrors.length > 0) failures.push(`GPU errors: ${gpuErrors.length}`);
    if (pageErrors.length > 0) failures.push(`Page errors: ${pageErrors.length}`);
    if (consoleErrors.length > 0) failures.push(`Console errors: ${consoleErrors.length}`);
    if (metrics.nanCount > 0) failures.push(`NaN/Inf cells detected: ${metrics.nanCount}`);
    if (metrics.maxDivergence > maxDivLimit) {
      failures.push(
        `maxDivergence ${metrics.maxDivergence.toExponential(3)} > ${maxDivLimit.toExponential(3)} (maxCellDivergence=${metrics.maxCellDivergence.toExponential(3)})`,
      );
    }

    const report = {
      ok: failures.length === 0,
      maxDivLimit,
      failures,
      adapter: adapterInfo.description,
      isFallbackAdapter: adapterInfo.isFallbackAdapter,
      metrics,
      gpuErrors,
      consoleErrors,
      pageErrors,
      savedFiles,
    };

    console.log(JSON.stringify(report, null, 2));

    await page.close();
    if (failures.length > 0) {
      process.exitCode = 1;
    }
  } finally {
    await harness.close();
  }
}

const isDirectRun =
  typeof process.argv[1] === 'string' &&
  path.resolve(process.argv[1]) === fileURLToPath(import.meta.url);

if (isDirectRun) {
  main().catch((err) => {
    console.error(err);
    process.exit(1);
  });
}
