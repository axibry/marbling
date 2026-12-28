import fs from 'node:fs';
import { chromium, type Browser, type Page } from 'playwright-core';
import { createServer, type ViteDevServer } from 'vite';

export interface OpenPageOptions {
  viewport?: { width: number; height: number };
}

export interface HeadlessWebGpuHarness {
  server: ViteDevServer;
  browser: Browser;
  baseUrl: string;
  openPage(
    query?: string,
    opts?: OpenPageOptions,
  ): Promise<{ page: Page; consoleErrors: string[]; pageErrors: string[] }>;
  close(): Promise<void>;
}

const CHROME_CANDIDATES = [
  process.env.PLAYWRIGHT_CHROME_PATH,
  '/usr/bin/google-chrome',
  '/usr/bin/google-chrome-stable',
  '/usr/bin/chromium',
  '/usr/bin/chromium-browser',
  '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
].filter((p): p is string => Boolean(p));

export function findChromeExecutable(): string {
  for (const candidate of CHROME_CANDIDATES) {
    if (fs.existsSync(candidate)) {
      return candidate;
    }
  }
  const bundled = chromium.executablePath();
  if (bundled && fs.existsSync(bundled)) {
    return bundled;
  }
  throw new Error(
    `Could not find Chrome/Chromium executable. Set PLAYWRIGHT_CHROME_PATH, install Google Chrome, or run "npx playwright-core install chromium". Checked: ${CHROME_CANDIDATES.join(', ')}`,
  );
}

/**
 * Launches an ephemeral Vite dev server + headless Chromium configured for WebGPU
 * (works on desktop GPUs and Linux headless machines via SwiftShader Vulkan fallback).
 */
export async function launchHeadlessWebGpu(rootDir: string): Promise<HeadlessWebGpuHarness> {
  const server = await createServer({
    root: rootDir,
    logLevel: 'error',
    server: {
      host: '127.0.0.1',
      port: 0,
    },
  });
  await server.listen();
  const addr = server.httpServer?.address();
  if (!addr || typeof addr === 'string') {
    await server.close();
    throw new Error('Failed to resolve ephemeral Vite port.');
  }
  const baseUrl = `http://127.0.0.1:${addr.port}`;

  const executablePath = findChromeExecutable();
  const isLinux = process.platform === 'linux';
  const args = [
    '--enable-unsafe-webgpu',
    '--ignore-gpu-blocklist',
    '--no-sandbox',
    '--disable-setuid-sandbox',
    '--disable-dev-shm-usage',
  ];
  if (isLinux) {
    args.push('--enable-unsafe-swiftshader');
  }

  const browser = await chromium.launch({
    executablePath,
    headless: true,
    args,
  });

  return {
    server,
    browser,
    baseUrl,
    async openPage(query = '', opts: OpenPageOptions = {}) {
      const page = await browser.newPage({
        viewport: opts.viewport ?? { width: 1280, height: 840 },
      });
      const consoleErrors: string[] = [];
      const pageErrors: string[] = [];

      page.on('console', (msg) => {
        if (msg.type() === 'error') {
          consoleErrors.push(msg.text());
        }
      });
      page.on('pageerror', (err) => {
        pageErrors.push(err.message);
      });

      const params = new URLSearchParams(query.replace(/^\?/, ''));
      if (isLinux && !params.has('present')) {
        params.set('present', 'offscreen');
      }
      const qs = params.toString();
      const url = qs ? `${baseUrl}/?${qs}` : `${baseUrl}/`;
      await page.goto(url, { waitUntil: 'domcontentloaded' });

      // Wait until either window.__marbling is ready or fallback overlay appears
      await page.waitForFunction(
        () => {
          const fallback = document.getElementById('fallback-overlay');
          const fallbackVisible = fallback && !fallback.hidden;
          return Boolean(window.__marbling?.ready) || Boolean(fallbackVisible);
        },
        { timeout: 25000 },
      );

      const hasApi = await page.evaluate(() => Boolean(window.__marbling?.ready));
      if (!hasApi) {
        const fallbackText = await page.evaluate(
          () => document.getElementById('fallback-overlay')?.textContent?.trim() ?? 'Unknown error',
        );
        throw new Error(`WebGPU simulator failed to initialize:\n${fallbackText}`);
      }

      return { page, consoleErrors, pageErrors };
    },
    async close() {
      await browser.close();
      await server.close();
    },
  };
}
