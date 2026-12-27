import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import type { BoundaryMode, PresetName, RecipeOp, ViewMode } from '../src/sim/types';
import { launchHeadlessWebGpu } from './webgpuBrowser';

interface CliArgs {
  preset: PresetName;
  simRes: number;
  bcX?: BoundaryMode;
  bcY?: BoundaryMode;
  steps: number;
  seed: number;
  views: ViewMode[];
  tiled: boolean;
  recipePath?: string;
  outDir?: string;
  maxDiv: number;
  size: number;
}

function parseCli(argv: string[]): CliArgs {
  const args: CliArgs = {
    preset: 'swirl',
    simRes: 256,
    steps: 60,
    seed: 42,
    views: ['dye', 'vorticity', 'divergence'],
    tiled: false,
    maxDiv: 1e-4,
    size: 512,
  };

  for (let i = 0; i < argv.length; i++) {
    const flag = argv[i];
    const next = () => argv[++i];
    switch (flag) {
      case '--preset':
        args.preset = next() as PresetName;
        break;
      case '--simRes':
        args.simRes = Number(next());
        break;
      case '--bcX':
        args.bcX = next() as BoundaryMode;
        break;
      case '--bcY':
        args.bcY = next() as BoundaryMode;
        break;
      case '--steps':
        args.steps = Number(next());
        break;
      case '--seed':
        args.seed = Number(next());
        break;
      case '--views':
        args.views = next()
          .split(',')
          .map((s) => s.trim())
          .filter(Boolean) as ViewMode[];
        break;
      case '--tiled':
        args.tiled = true;
        break;
      case '--recipe':
        args.recipePath = next();
        break;
      case '--out':
        args.outDir = next();
        break;
      case '--maxDiv':
        args.maxDiv = Number(next());
        break;
      case '--size':
        args.size = Number(next());
        break;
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
      preset: cli.preset,
      simRes: String(cli.simRes),
      seed: String(cli.seed),
      paused: '1',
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
      metrics = await page.evaluate(async (n) => window.__marbling!.step(n), cli.steps);
    }

    const gpuErrors = await page.evaluate(() => window.__marbling!.getErrors());
    const adapterInfo = await page.evaluate(() => window.__marbling!.getAdapterInfo());
    const savedFiles: string[] = [];

    if (cli.outDir) {
      const outPath = path.resolve(cli.outDir);
      fs.mkdirSync(outPath, { recursive: true });

      for (const viewMode of cli.views) {
        const dataUrl = await page.evaluate(
          async ({ mode, tiled, size }) =>
            window.__marbling!.capturePNG({ viewMode: mode, tiled, size }),
          { mode: viewMode, tiled: cli.tiled, size: cli.size },
        );
        const base64 = dataUrl.replace(/^data:image\/png;base64,/, '');
        const filePath = path.join(outPath, `${cli.preset}_${viewMode}.png`);
        fs.writeFileSync(filePath, Buffer.from(base64, 'base64'));
        savedFiles.push(filePath);
      }

      const metricsFile = path.join(outPath, `${cli.preset}_metrics.json`);
      fs.writeFileSync(
        metricsFile,
        JSON.stringify({ cli, adapterInfo, metrics, gpuErrors, consoleErrors, pageErrors }, null, 2),
      );
      savedFiles.push(metricsFile);
    }

    const failures: string[] = [];
    if (gpuErrors.length > 0) failures.push(`GPU errors: ${gpuErrors.length}`);
    if (pageErrors.length > 0) failures.push(`Page errors: ${pageErrors.length}`);
    if (consoleErrors.length > 0) failures.push(`Console errors: ${consoleErrors.length}`);
    if (metrics.nanCount > 0) failures.push(`NaN/Inf cells detected: ${metrics.nanCount}`);
    if (metrics.maxDivergence > cli.maxDiv) {
      failures.push(`maxDivergence ${metrics.maxDivergence.toExponential(3)} > ${cli.maxDiv}`);
    }

    const report = {
      ok: failures.length === 0,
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

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
