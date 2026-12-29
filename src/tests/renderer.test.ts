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

      // Verify renderToCanvas enables showTileLines (paramsU32[7] === 1) and writes 48-byte RenderParams with default full-quad uvRect
      const writeCalls = mockDevice.queue.writeBuffer.mock.calls;
      const lastArg = writeCalls[writeCalls.length - 1][2];
      const lastBuf =
        lastArg instanceof ArrayBuffer ? lastArg : (lastArg as ArrayBufferView).buffer;
      expect(lastBuf.byteLength).toBe(48);
      const lastU32 = new Uint32Array(lastBuf);
      const lastF32 = new Float32Array(lastBuf);
      expect(lastU32[7]).toBe(1);
      expect([lastF32[8], lastF32[9], lastF32[10], lastF32[11]]).toEqual([0, 0, 1, 1]);

      // clearCache forces recreation on next draw
      renderer.clearCache();
      renderer.renderToCanvas(grid, flowMap, 'dye', false, 'periodic', 'periodic', 1.0);
      expect(createdBindGroups.length).toBe(8);

      renderer.destroy();
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it('gates 2x2 tile guide lines on showTileLines, supports tile uvRect sub-regions, and doubles default 2x2 PNG export size up to GPU limits', async () => {
    expect(renderWgsl).toMatch(/\bshowTileLines:\s*u32/);
    expect(renderWgsl).toMatch(/if\s*\(\s*params\.showTileLines\s*!=\s*0u\s*\)/);
    expect(renderWgsl).toMatch(/\buvMinX:\s*f32/);
    expect(renderWgsl).toMatch(/\buvMinY:\s*f32/);
    expect(renderWgsl).toMatch(/\buvSpanX:\s*f32/);
    expect(renderWgsl).toMatch(/\buvSpanY:\s*f32/);

    const { computeExportPngSize } = await import('../ui/export');
    expect(computeExportPngSize(1024, false, 8192)).toBe(1024);
    expect(computeExportPngSize(1024, true, 8192)).toBe(2048);
    expect(computeExportPngSize(512, false, 8192)).toBe(1024);
    expect(computeExportPngSize(512, true, 8192)).toBe(2048);
    expect(computeExportPngSize(2048, true, 8192)).toBe(4096);
    expect(computeExportPngSize(2048, true, 2048)).toBe(2048);
  });

  it('reuses cached tile GPU buffers across edge-tile rows, unpads 256-byte rows, handles AbortSignal and toBlob failures, and cleans up canvas2d', async () => {
    vi.stubGlobal('GPUBufferUsage', {
      UNIFORM: 0x40,
      COPY_DST: 0x08,
      MAP_READ: 0x01,
    });
    vi.stubGlobal('GPUTextureUsage', {
      RENDER_ATTACHMENT: 0x10,
      COPY_SRC: 0x01,
    });
    vi.stubGlobal('GPUMapMode', { READ: 0x01 });

    const createdCanvases: Array<{ width: number; height: number }> = [];
    let toBlobShouldFail = false;
    let placedPixels: Array<{ px: number; py: number; w: number; h: number; data: Uint8ClampedArray }> = [];

    vi.stubGlobal(
      'ImageData',
      class FakeImageData {
        data: Uint8ClampedArray;
        width: number;
        height: number;
        constructor(data: Uint8ClampedArray, width: number, height: number) {
          this.data = data;
          this.width = width;
          this.height = height;
        }
      },
    );
    vi.stubGlobal('document', {
      createElement: () => {
        const canvas = {
          width: 0,
          height: 0,
          getContext: () => ({
            putImageData: (img: { data: Uint8ClampedArray; width: number; height: number }, px: number, py: number) => {
              placedPixels.push({ px, py, w: img.width, h: img.height, data: img.data });
            },
          }),
          toBlob: (cb: (b: Blob | null) => void) => {
            if (toBlobShouldFail) cb(null);
            else cb(new Blob([new Uint8Array([0x89, 0x50, 0x4e, 0x47])], { type: 'image/png' }));
          },
        };
        createdCanvases.push(canvas);
        return canvas;
      },
    });

    try {
      const textures: Array<{ size: number[]; destroy: ReturnType<typeof vi.fn> }> = [];
      const readBuffers: Array<{ size: number; destroy: ReturnType<typeof vi.fn> }> = [];
      const writeLog: Array<Uint32Array> = [];

      const mockDevice = {
        createBuffer: vi.fn((desc: { label?: string; size: number; usage: number }) => {
          const buf = {
            label: desc.label,
            size: desc.size,
            destroy: vi.fn(),
            mapAsync: vi.fn(async () => {}),
            getMappedRange: vi.fn(() => {
              const out = new Uint8Array(desc.size);
              const bytesPerRow = 256;
              const rows = desc.size / bytesPerRow;
              for (let r = 0; r < rows; r++) {
                // Fill row start with deterministic marker and trailing padding with 0xee
                out.fill(0xee, r * bytesPerRow, (r + 1) * bytesPerRow);
                out[r * bytesPerRow] = r & 0xff;
                out[r * bytesPerRow + 1] = 0xaa;
                out[r * bytesPerRow + 2] = 0x55;
                out[r * bytesPerRow + 3] = 0xff;
              }
              return out.buffer;
            }),
            unmap: vi.fn(),
          };
          if (desc.usage & 0x01) {
            readBuffers.push(buf);
          }
          return buf;
        }),
        createTexture: vi.fn((desc: { size: number[] }) => {
          const tex = {
            size: desc.size,
            createView: () => ({}),
            destroy: vi.fn(),
          };
          textures.push(tex);
          return tex;
        }),
        queue: {
          writeBuffer: vi.fn((_dst: unknown, _off: number, data: ArrayBuffer | ArrayBufferView) => {
            const raw = data instanceof ArrayBuffer ? data : (data as ArrayBufferView).buffer;
            if (raw.byteLength === 48) {
              writeLog.push(new Uint32Array(raw.slice(0)));
            }
          }),
          submit: vi.fn(),
        },
        createRenderPipelineAsync: vi.fn(async (desc: { label: string }) => {
          const layout = { tag: `${desc.label}:layout` };
          return { label: desc.label, getBindGroupLayout: () => layout };
        }),
        createBindGroup: vi.fn((desc: { label: string; layout: object }) => ({
          label: desc.label,
          layout: desc.layout,
        })),
        createCommandEncoder: vi.fn(() => ({
          beginRenderPass: () => ({
            setPipeline: vi.fn(),
            setBindGroup: vi.fn(),
            draw: vi.fn(),
            end: vi.fn(),
          }),
          copyTextureToBuffer: vi.fn(),
          finish: () => ({}),
        })),
      };

      const mockGpu = {
        device: mockDevice,
        presentationFormat: 'bgra8unorm' as GPUTextureFormat,
        presentMode: 'webgpu' as const,
        context: { getCurrentTexture: () => ({ createView: () => ({}) }) },
        createShaderModule: vi.fn(async () => ({})),
        runChecked: vi.fn((_label: string, fn: () => Promise<unknown>) => fn()),
      } as unknown as GpuContext;

      const renderer = await FluidRenderer.create(mockGpu);
      const makeBuf = (id: number) => ({ id, buffer: {} });
      const grid = {
        n: 64,
        solid: makeBuf(1),
        u: { read: makeBuf(2) },
        v: { read: makeBuf(3) },
        vort: makeBuf(4),
        p: makeBuf(5),
        div: makeBuf(6),
      } as unknown as MacGrid;
      const flowMap = {
        inkRes: 64,
        dye: { read: makeBuf(7) },
        psi: { read: makeBuf(8) },
      } as unknown as FlowMapSystem;

      // 3x3 plan with 192, 192, 128 tiles (4 unique dimensions: 192x192, 128x192, 192x128, 128x128 -> wait: 192x192 uses 256*3=768 bytesPerRow)
      // Use a small 2x2 non-divisible plan (width 20 & 12, height 20 & 12) so bytesPerRow = 256 > width*4
      const plan = {
        size: 32,
        dpi: 300,
        tileSize: 20,
        replayInkRes: 64 as const,
        needsReplay: false,
        tiles: [
          { px: 0, py: 0, width: 20, height: 20, uvMinX: 0, uvMinY: 0.375, uvSpanX: 0.625, uvSpanY: 0.625 },
          { px: 20, py: 0, width: 12, height: 20, uvMinX: 0.625, uvMinY: 0.375, uvSpanX: 0.375, uvSpanY: 0.625 },
          { px: 0, py: 20, width: 20, height: 12, uvMinX: 0, uvMinY: 0, uvSpanX: 0.625, uvSpanY: 0.375 },
          { px: 20, py: 20, width: 12, height: 12, uvMinX: 0.625, uvMinY: 0, uvSpanX: 0.375, uvSpanY: 0.375 },
        ],
      };

      const pngBytes = await renderer.captureTiledPngBytes(
        grid,
        flowMap,
        'dye',
        false,
        'periodic',
        'periodic',
        1,
        plan,
      );
      expect(Array.from(pngBytes)).toEqual([0x89, 0x50, 0x4e, 0x47]);
      expect(textures).toHaveLength(4);
      expect(readBuffers).toHaveLength(4);
      expect(textures.every((t) => t.destroy.mock.calls.length === 1)).toBe(true);
      expect(readBuffers.every((b) => b.destroy.mock.calls.length === 1)).toBe(true);
      // showTileLines must stay disabled (0) on print tiles
      expect(writeLog.every((w) => w[7] === 0)).toBe(true);
      // Check row unpadding stripped 256-byte stride cleanly
      expect(placedPixels[0].data[0]).toBe(0);
      expect(placedPixels[0].data[1]).toBe(0xaa);
      expect(placedPixels[0].data[20 * 4]).toBe(1);
      expect(placedPixels[0].data[20 * 4 + 1]).toBe(0xaa);
      // Canvas backing store released in finally
      expect(createdCanvases[0].width).toBe(0);
      expect(createdCanvases[0].height).toBe(0);

      // Reused dimensions across rows stay cached (only 2 unique sizes: 20x20 and 12x20)
      textures.length = 0;
      readBuffers.length = 0;
      const repeatedPlan = {
        size: 32,
        dpi: 300,
        tileSize: 20,
        replayInkRes: 64 as const,
        needsReplay: false,
        tiles: [
          { px: 0, py: 0, width: 20, height: 20, uvMinX: 0, uvMinY: 0, uvSpanX: 0.5, uvSpanY: 0.5 },
          { px: 20, py: 0, width: 12, height: 20, uvMinX: 0.5, uvMinY: 0, uvSpanX: 0.5, uvSpanY: 0.5 },
          { px: 0, py: 12, width: 20, height: 20, uvMinX: 0, uvMinY: 0.5, uvSpanX: 0.5, uvSpanY: 0.5 },
          { px: 20, py: 12, width: 12, height: 20, uvMinX: 0.5, uvMinY: 0.5, uvSpanX: 0.5, uvSpanY: 0.5 },
        ],
      };
      await renderer.captureTiledPngBytes(grid, flowMap, 'dye', false, 'periodic', 'periodic', 1, repeatedPlan);
      expect(textures).toHaveLength(2);
      expect(readBuffers).toHaveLength(2);

      // Pre-aborted signal fails without allocating canvas or textures
      textures.length = 0;
      const canvasCountBefore = createdCanvases.length;
      const preAborted = new AbortController();
      preAborted.abort();
      await expect(
        renderer.captureTiledPngBytes(grid, flowMap, 'dye', false, 'periodic', 'periodic', 1, repeatedPlan, undefined, preAborted.signal),
      ).rejects.toThrow(/cancelled/i);
      expect(createdCanvases.length).toBe(canvasCountBefore);
      expect(textures).toHaveLength(0);

      // Mid-loop abort on last tile rejects before toBlob and frees resources
      const midAbort = new AbortController();
      await expect(
        renderer.captureTiledPngBytes(
          grid,
          flowMap,
          'dye',
          false,
          'periodic',
          'periodic',
          1,
          repeatedPlan,
          (done, total) => {
            if (done === total) midAbort.abort();
          },
          midAbort.signal,
        ),
      ).rejects.toThrow(/cancelled/i);
      expect(textures.every((t) => t.destroy.mock.calls.length === 1)).toBe(true);
      expect(createdCanvases[createdCanvases.length - 1].width).toBe(0);

      // toBlob returning null rejects and frees canvas2d
      toBlobShouldFail = true;
      await expect(
        renderer.captureTiledPngBytes(grid, flowMap, 'dye', false, 'periodic', 'periodic', 1, repeatedPlan),
      ).rejects.toThrow(/toBlob returned null/);
      expect(createdCanvases[createdCanvases.length - 1].width).toBe(0);

      renderer.destroy();
    } finally {
      vi.unstubAllGlobals();
    }
  });
});
