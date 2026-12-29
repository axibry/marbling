import { describe, expect, it, vi } from 'vitest';
import type { GpuContext } from '../gpu/context';
import type { FlowMapSystem } from '../sim/flowMap';
import type { MacGrid } from '../sim/grid';
import { FluidRenderer, viewModeToRenderKind } from '../sim/renderer';
import { VALID_VIEW_MODES, type ViewMode } from '../sim/types';
import renderWgsl from '../sim/shaders/render.wgsl?raw';

/**
 * Extracts top-level WGSL function bodies and transitively computes which module-scope
 * variable names are statically reachable from a given entry point.
 */
function parseWgslFunctions(src: string): Map<string, string> {
  const cleaned = src.replace(/\/\/[^\n]*/g, '');
  const fns = new Map<string, string>();
  const re = /fn\s+(\w+)\s*\([^)]*\)(?:\s*->[^{]+)?\{/g;
  let match: RegExpExecArray | null;
  while ((match = re.exec(cleaned)) !== null) {
    const name = match[1];
    let depth = 1;
    let i = match.index + match[0].length;
    const bodyStart = i;
    while (i < cleaned.length && depth > 0) {
      if (cleaned[i] === '{') depth++;
      else if (cleaned[i] === '}') depth--;
      i++;
    }
    fns.set(name, cleaned.slice(bodyStart, i - 1));
  }
  return fns;
}

function reachableVars(entryPoint: string, fns: Map<string, string>, varNames: string[]): string[] {
  const visited = new Set<string>();
  const used = new Set<string>();
  const visit = (fnName: string) => {
    if (visited.has(fnName)) return;
    visited.add(fnName);
    const body = fns.get(fnName);
    if (!body) return;
    for (const v of varNames) {
      if (new RegExp(`\\b${v}\\b`).test(body)) used.add(v);
    }
    for (const callee of fns.keys()) {
      if (callee !== fnName && new RegExp(`\\b${callee}\\s*\\(`).test(body)) {
        visit(callee);
      }
    }
  };
  visit(entryPoint);
  return [...used].sort();
}

describe('FluidRenderer per-view shader split', () => {
  it('maps every VALID_VIEW_MODES entry to its dedicated fragment pipeline kind', () => {
    const expected: Record<ViewMode, string> = {
      dye: 'ink',
      thickness: 'ink',
      velocity: 'velocity',
      vorticity: 'scalar',
      pressure: 'scalar',
      divergence: 'scalar',
      displacement: 'displacement',
    };
    for (const mode of VALID_VIEW_MODES) {
      expect(viewModeToRenderKind(mode)).toBe(expected[mode]);
    }
  });

  it('defines four specialized fragment entry points with unique bindings and <= 3 storage buffers per pipeline', () => {
    expect(renderWgsl).not.toMatch(/fn\s+fs_main\b/);

    const bindingMatches = [...renderWgsl.matchAll(/@group\(0\)\s+@binding\((\d+)\)\s+var<([^>]+)>\s+(\w+)/g)];
    const slots = bindingMatches.map((m) => Number(m[1]));
    expect(new Set(slots).size).toBe(slots.length);

    const storageVars = bindingMatches.filter((m) => m[2].startsWith('storage')).map((m) => m[3]);
    expect(storageVars).toEqual(['solid', 'ink', 'u_field', 'v_field', 'scalar_field', 'psi_field']);

    const fns = parseWgslFunctions(renderWgsl);
    const allVars = bindingMatches.map((m) => m[3]);

    const expectedAll: Record<string, string[]> = {
      fs_ink: ['ink', 'palette', 'params', 'solid'],
      fs_velocity: ['params', 'solid', 'u_field', 'v_field'],
      fs_scalar: ['params', 'scalar_field', 'solid'],
      fs_displacement: ['params', 'psi_field', 'solid'],
    };

    for (const [ep, expectedBindings] of Object.entries(expectedAll)) {
      expect(renderWgsl).toMatch(new RegExp(`@fragment\\s+fn\\s+${ep}\\b`));
      const usedAll = reachableVars(ep, fns, allVars);
      expect(usedAll).toEqual(expectedBindings);
      const usedStorage = usedAll.filter((v) => storageVars.includes(v));
      expect(usedStorage.length).toBeLessThanOrEqual(3);
    }
  });

  it('separates canvas vs capture pipeline layouts on bgra8unorm and caches bind groups per view/buffer ID', async () => {
    vi.stubGlobal('GPUBufferUsage', { UNIFORM: 0x40, COPY_DST: 0x08 });
    try {
      const createdPipelines: Array<{ label: string; entryPoint: string; format: string; layout: object }> = [];
      const createdBindGroups: Array<{ label: string; layout: object; entries: Array<{ binding: number; resource: { buffer: unknown } }> }> = [];
      const drawLog: Array<{ pipeline: unknown; bindGroup: unknown }> = [];

      const mockDevice = {
        createBuffer: vi.fn((desc: { label?: string }) => ({
          label: desc.label,
          destroy: vi.fn(),
        })),
        queue: {
          writeBuffer: vi.fn(),
          submit: vi.fn(),
        },
        createRenderPipelineAsync: vi.fn(
          async (desc: { label: string; fragment: { entryPoint: string; targets: Array<{ format: string }> } }) => {
            const layout = { tag: `${desc.label}:layout` };
            const rec = {
              label: desc.label,
              entryPoint: desc.fragment.entryPoint,
              format: desc.fragment.targets[0].format,
              layout,
            };
            createdPipelines.push(rec);
            return {
              label: desc.label,
              getBindGroupLayout: () => layout,
            };
          },
        ),
        createBindGroup: vi.fn((desc: { label: string; layout: object; entries: Array<{ binding: number; resource: { buffer: unknown } }> }) => {
          createdBindGroups.push(desc);
          return { label: desc.label, layout: desc.layout };
        }),
        createCommandEncoder: vi.fn(() => ({
          beginRenderPass: () => {
            let curPipe: unknown;
            let curBg: unknown;
            return {
              setPipeline: (p: unknown) => {
                curPipe = p;
              },
              setBindGroup: (_i: number, bg: unknown) => {
                curBg = bg;
              },
              draw: () => {
                drawLog.push({ pipeline: curPipe, bindGroup: curBg });
              },
              end: vi.fn(),
            };
          },
          finish: () => ({}),
        })),
      };

      const mockGpu = {
        device: mockDevice,
        presentationFormat: 'bgra8unorm' as GPUTextureFormat,
        presentMode: 'webgpu' as const,
        context: {
          getCurrentTexture: () => ({ createView: () => ({}) }),
        },
        createShaderModule: vi.fn(async () => ({})),
        runChecked: vi.fn((_label: string, fn: () => Promise<unknown>) => fn()),
      } as unknown as GpuContext;

      const renderer = await FluidRenderer.create(mockGpu);

      // 4 canvas (bgra8unorm) + 4 capture (rgba8unorm) pipelines compiled
      expect(createdPipelines.length).toBe(8);
      expect(createdPipelines.filter((p) => p.format === 'bgra8unorm').map((p) => p.entryPoint)).toEqual([
        'fs_ink',
        'fs_velocity',
        'fs_scalar',
        'fs_displacement',
      ]);
      expect(createdPipelines.filter((p) => p.format === 'rgba8unorm').map((p) => p.entryPoint)).toEqual([
        'fs_ink',
        'fs_velocity',
        'fs_scalar',
        'fs_displacement',
      ]);

      const makeBuf = (id: number, name: string) => ({ id, buffer: { name } });
      let dyeRead = makeBuf(10, 'dyeA');
      const grid = {
        n: 64,
        solid: makeBuf(1, 'solid'),
        u: { read: makeBuf(2, 'u') },
        v: { read: makeBuf(3, 'v') },
        vort: makeBuf(4, 'vort'),
        p: makeBuf(5, 'p'),
        div: makeBuf(6, 'div'),
      } as unknown as MacGrid;
      const flowMap = {
        inkRes: 128,
        dye: {
          get read() {
            return dyeRead;
          },
        },
        psi: { read: makeBuf(7, 'psi') },
      } as unknown as FlowMapSystem;

      // Render all 7 modes on the hardware swapchain path in deterministic order
      const orderedModes: ViewMode[] = [
        'dye',
        'thickness',
        'velocity',
        'vorticity',
        'pressure',
        'divergence',
        'displacement',
      ];
      expect(new Set(orderedModes)).toEqual(new Set(VALID_VIEW_MODES));
      for (const mode of orderedModes) {
        expect(renderer.renderToCanvas(grid, flowMap, mode, false, 'periodic', 'periodic', 1.0)).toBe(true);
      }
      // dye & thickness share the exact same fs_ink bind group; vort/p/div create 3 distinct scalar bind groups
      expect(createdBindGroups.length).toBe(6);
      expect(createdBindGroups.map((bg) => bg.entries.map((e) => e.binding))).toEqual([
        [0, 1, 2, 3], // dye (fs_ink) -> reused for thickness
        [0, 1, 4, 5], // velocity (fs_velocity)
        [0, 1, 6], // vorticity (fs_scalar -> vort)
        [0, 1, 6], // pressure (fs_scalar -> p)
        [0, 1, 6], // divergence (fs_scalar -> div)
        [0, 1, 7], // displacement (fs_displacement)
      ]);

      // Verify scalar buffer bindings are actually distinct (vort, p, div) and use canvas layouts
      expect(createdBindGroups[2].entries[2].resource.buffer).toBe(grid.vort.buffer);
      expect(createdBindGroups[3].entries[2].resource.buffer).toBe(grid.p.buffer);
      expect(createdBindGroups[4].entries[2].resource.buffer).toBe(grid.div.buffer);
      for (const bg of createdBindGroups) {
        expect((bg.layout as { tag: string }).tag).toContain('render:canvas:');
      }

      // Ping-pong swap on dye triggers a fresh bind group
      dyeRead = makeBuf(11, 'dyeB');
      renderer.renderToCanvas(grid, flowMap, 'dye', false, 'periodic', 'periodic', 1.0);
      expect(createdBindGroups.length).toBe(7);

      // Verify renderToCanvas enables showTileLines (paramsU32[7] === 1)
      const writeCalls = mockDevice.queue.writeBuffer.mock.calls;
      const lastArg = writeCalls[writeCalls.length - 1][2];
      const lastBuf =
        lastArg instanceof ArrayBuffer ? lastArg : (lastArg as ArrayBufferView).buffer;
      const lastU32 = new Uint32Array(lastBuf);
      expect(lastU32[7]).toBe(1);

      // clearCache forces recreation on next draw
      renderer.clearCache();
      renderer.renderToCanvas(grid, flowMap, 'dye', false, 'periodic', 'periodic', 1.0);
      expect(createdBindGroups.length).toBe(8);

      renderer.destroy();
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it('gates 2x2 tile guide lines on showTileLines in render.wgsl and doubles default 2x2 PNG export size up to GPU limits', async () => {
    expect(renderWgsl).toMatch(/\bshowTileLines:\s*u32/);
    expect(renderWgsl).toMatch(/if\s*\(\s*params\.showTileLines\s*!=\s*0u\s*\)/);

    const { computeExportPngSize } = await import('../ui/export');
    expect(computeExportPngSize(1024, false, 8192)).toBe(1024);
    expect(computeExportPngSize(1024, true, 8192)).toBe(2048);
    expect(computeExportPngSize(512, false, 8192)).toBe(1024);
    expect(computeExportPngSize(512, true, 8192)).toBe(2048);
    expect(computeExportPngSize(2048, true, 8192)).toBe(4096);
    expect(computeExportPngSize(2048, true, 2048)).toBe(2048);
  });
});
