import type { GpuContext } from '../gpu/context';
import { UniformBuffer } from '../gpu/bufferPool';
import type { MacGrid } from './grid';
import type { FlowMapSystem } from './flowMap';
import { PALETTE_UNIFORM_BYTES, packPaletteUniform } from './kubelkaMunk';
import type { BoundaryMode, OpticalMode, PigmentSpec, ViewMode } from './types';
import { boundaryModeToInt, viewModeToInt } from './types';
import type { PrintExportPlan } from './offlineExport';
import renderWgsl from './shaders/render.wgsl?raw';

export interface UvRect {
  minX: number;
  minY: number;
  spanX: number;
  spanY: number;
}

const FULL_UV_RECT: UvRect = { minX: 0, minY: 0, spanX: 1, spanY: 1 };

export type RenderKind = 'ink' | 'velocity' | 'scalar' | 'displacement';

const RENDER_KINDS: readonly RenderKind[] = ['ink', 'velocity', 'scalar', 'displacement'];

const RENDER_ENTRY_POINTS: Record<RenderKind, string> = {
  ink: 'fs_ink',
  velocity: 'fs_velocity',
  scalar: 'fs_scalar',
  displacement: 'fs_displacement',
};

export function viewModeToRenderKind(viewMode: ViewMode): RenderKind {
  switch (viewMode) {
    case 'dye':
    case 'thickness':
      return 'ink';
    case 'velocity':
      return 'velocity';
    case 'vorticity':
    case 'pressure':
    case 'divergence':
      return 'scalar';
    case 'displacement':
      return 'displacement';
  }
}

interface PipelineSet {
  pipelines: Record<RenderKind, GPURenderPipeline>;
  layouts: Record<RenderKind, GPUBindGroupLayout>;
}

export class FluidRenderer {
  private readonly gpu: GpuContext;
  private readonly canvasSet: PipelineSet;
  private readonly captureSet: PipelineSet;
  private readonly paramsBuf: UniformBuffer;
  private readonly paletteBuf: UniformBuffer;
  private readonly paramsData = new ArrayBuffer(48);
  private readonly paramsU32 = new Uint32Array(this.paramsData);
  private readonly paramsF32 = new Float32Array(this.paramsData);
  private readonly bindGroupCache = new Map<string, GPUBindGroup>();

  private constructor(gpu: GpuContext, canvasSet: PipelineSet, captureSet: PipelineSet) {
    this.gpu = gpu;
    this.canvasSet = canvasSet;
    this.captureSet = captureSet;
    this.paramsBuf = new UniformBuffer(gpu, 'render:params', 48);
    this.paletteBuf = new UniformBuffer(gpu, 'render:palette', PALETTE_UNIFORM_BYTES);
  }

  static async create(gpu: GpuContext): Promise<FluidRenderer> {
    const module = await gpu.createShaderModule('render.wgsl', renderWgsl);
    const makePipelineSet = async (format: GPUTextureFormat, prefix: string): Promise<PipelineSet> => {
      const created = await Promise.all(
        RENDER_KINDS.map((kind) => {
          const entryPoint = RENDER_ENTRY_POINTS[kind];
          const label = `render:${prefix}:${kind}`;
          return gpu.runChecked(`renderPipeline:${label}`, () =>
            gpu.device.createRenderPipelineAsync({
              label,
              layout: 'auto',
              vertex: { module, entryPoint: 'vs_main' },
              fragment: {
                module,
                entryPoint,
                targets: [{ format }],
              },
              primitive: { topology: 'triangle-list' },
            }),
          );
        }),
      );
      const pipelines = {} as Record<RenderKind, GPURenderPipeline>;
      const layouts = {} as Record<RenderKind, GPUBindGroupLayout>;
      RENDER_KINDS.forEach((kind, i) => {
        pipelines[kind] = created[i];
        layouts[kind] = created[i].getBindGroupLayout(0);
      });
      return { pipelines, layouts };
    };

    const canvasSet = await makePipelineSet(gpu.presentationFormat, 'canvas');
    const captureSet =
      gpu.presentationFormat === 'rgba8unorm'
        ? canvasSet
        : await makePipelineSet('rgba8unorm', 'capture');

    return new FluidRenderer(gpu, canvasSet, captureSet);
  }

  clearCache(): void {
    this.bindGroupCache.clear();
  }

  /**
   * Uploads Kubelka-Munk optical constants for all 8 pigments + paper reflectance + optical mode.
   * Enables instant live recoloring without re-simulating any fluid or ink fields.
   */
  updatePalette(pigments: readonly PigmentSpec[], paperColor: string, opticalMode: OpticalMode): void {
    const packed = packPaletteUniform(pigments, paperColor, opticalMode);
    this.paletteBuf.write(packed);
  }

  private getBindGroup(
    grid: MacGrid,
    flowMap: FlowMapSystem,
    viewMode: ViewMode,
    target: 'canvas' | 'capture',
  ): { pipeline: GPURenderPipeline; bindGroup: GPUBindGroup } {
    const kind = viewModeToRenderKind(viewMode);
    const set = target === 'canvas' ? this.canvasSet : this.captureSet;
    const tag = set === this.canvasSet ? 'c' : 'o';

    let key: string;
    let entries: GPUBindGroupEntry[];
    switch (kind) {
      case 'ink':
        key = `${tag}:ink:${flowMap.dye.read.id}:${grid.solid.id}`;
        entries = [
          { binding: 0, resource: { buffer: this.paramsBuf.buffer } },
          { binding: 1, resource: { buffer: grid.solid.buffer } },
          { binding: 2, resource: { buffer: this.paletteBuf.buffer } },
          { binding: 3, resource: { buffer: flowMap.dye.read.buffer } },
        ];
        break;
      case 'velocity':
        key = `${tag}:vel:${grid.u.read.id}:${grid.v.read.id}:${grid.solid.id}`;
        entries = [
          { binding: 0, resource: { buffer: this.paramsBuf.buffer } },
          { binding: 1, resource: { buffer: grid.solid.buffer } },
          { binding: 4, resource: { buffer: grid.u.read.buffer } },
          { binding: 5, resource: { buffer: grid.v.read.buffer } },
        ];
        break;
      case 'scalar': {
        const scalarBuf =
          viewMode === 'vorticity'
            ? grid.vort
            : viewMode === 'pressure'
              ? grid.p
              : grid.div;
        key = `${tag}:scalar:${scalarBuf.id}:${grid.solid.id}`;
        entries = [
          { binding: 0, resource: { buffer: this.paramsBuf.buffer } },
          { binding: 1, resource: { buffer: grid.solid.buffer } },
          { binding: 6, resource: { buffer: scalarBuf.buffer } },
        ];
        break;
      }
      case 'displacement':
        key = `${tag}:disp:${flowMap.psi.read.id}:${grid.solid.id}`;
        entries = [
          { binding: 0, resource: { buffer: this.paramsBuf.buffer } },
          { binding: 1, resource: { buffer: grid.solid.buffer } },
          { binding: 7, resource: { buffer: flowMap.psi.read.buffer } },
        ];
        break;
    }

    let bg = this.bindGroupCache.get(key);
    if (!bg) {
      bg = this.gpu.device.createBindGroup({
        label: `render:bg:${key}`,
        layout: set.layouts[kind],
        entries,
      });
      this.bindGroupCache.set(key, bg);
    }
    return { pipeline: set.pipelines[kind], bindGroup: bg };
  }

  private writeParams(
    grid: MacGrid,
    flowMap: FlowMapSystem,
    viewMode: ViewMode,
    tiled: boolean,
    bcX: BoundaryMode,
    bcY: BoundaryMode,
    gain: number,
    showTileLines: boolean,
    uvRect: UvRect = FULL_UV_RECT,
  ): void {
    this.paramsU32[0] = grid.n;
    this.paramsU32[1] = viewModeToInt(viewMode);
    this.paramsU32[2] = tiled ? 1 : 0;
    this.paramsU32[3] = boundaryModeToInt(bcX);
    this.paramsU32[4] = boundaryModeToInt(bcY);
    this.paramsF32[5] = gain;
    this.paramsU32[6] = flowMap.inkRes;
    this.paramsU32[7] = showTileLines ? 1 : 0;
    this.paramsF32[8] = uvRect.minX;
    this.paramsF32[9] = uvRect.minY;
    this.paramsF32[10] = uvRect.spanX;
    this.paramsF32[11] = uvRect.spanY;
    this.paramsBuf.write(new Uint8Array(this.paramsData));
  }

  private offscreenBlitInFlight = false;

  renderToCanvas(
    grid: MacGrid,
    flowMap: FlowMapSystem,
    viewMode: ViewMode,
    tiled: boolean,
    bcX: BoundaryMode,
    bcY: BoundaryMode,
    gain: number,
  ): boolean {
    if (this.gpu.isLost) return false;
    if (this.gpu.presentMode === 'offscreen' || !this.gpu.context) {
      if (this.offscreenBlitInFlight || !this.gpu.context2d) return false;
      const w = Math.max(64, Math.min(this.gpu.canvas.width || 512, 1024));
      const h = Math.max(64, Math.min(this.gpu.canvas.height || 512, 1024));
      this.offscreenBlitInFlight = true;
      void this.renderOffscreenPixels(grid, flowMap, viewMode, tiled, bcX, bcY, gain, w, h, true)
        .then((rgba) => {
          const ctx2d = this.gpu.context2d;
          if (!ctx2d) return;
          if (this.gpu.canvas.width !== w || this.gpu.canvas.height !== h) {
            this.gpu.canvas.width = w;
            this.gpu.canvas.height = h;
          }
          ctx2d.putImageData(new ImageData(rgba, w, h), 0, 0);
        })
        .catch(() => {})
        .finally(() => {
          this.offscreenBlitInFlight = false;
        });
      return true;
    }

    this.writeParams(grid, flowMap, viewMode, tiled, bcX, bcY, gain, true);
    const { pipeline, bindGroup } = this.getBindGroup(grid, flowMap, viewMode, 'canvas');
    const textureView = this.gpu.context.getCurrentTexture().createView();
    const encoder = this.gpu.device.createCommandEncoder({ label: 'render:canvas' });
    const pass = encoder.beginRenderPass({
      colorAttachments: [
        {
          view: textureView,
          clearValue: { r: 0.06, g: 0.07, b: 0.09, a: 1 },
          loadOp: 'clear',
          storeOp: 'store',
        },
      ],
    });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.draw(3);
    pass.end();
    this.gpu.device.queue.submit([encoder.finish()]);
    return true;
  }

  private async renderRegionWithResources(
    grid: MacGrid,
    flowMap: FlowMapSystem,
    viewMode: ViewMode,
    tiled: boolean,
    bcX: BoundaryMode,
    bcY: BoundaryMode,
    gain: number,
    width: number,
    height: number,
    showTileLines: boolean,
    uvRect: UvRect,
    tex: GPUTexture,
    readBuf: GPUBuffer,
    bytesPerRow: number,
  ): Promise<Uint8ClampedArray<ArrayBuffer>> {
    this.writeParams(grid, flowMap, viewMode, tiled, bcX, bcY, gain, showTileLines, uvRect);
    const { pipeline, bindGroup } = this.getBindGroup(grid, flowMap, viewMode, 'capture');

    const encoder = this.gpu.device.createCommandEncoder({ label: 'offscreen:encode' });
    const pass = encoder.beginRenderPass({
      colorAttachments: [
        {
          view: tex.createView(),
          clearValue: { r: 0.06, g: 0.07, b: 0.09, a: 1 },
          loadOp: 'clear',
          storeOp: 'store',
        },
      ],
    });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.draw(3);
    pass.end();

    encoder.copyTextureToBuffer(
      { texture: tex },
      { buffer: readBuf, bytesPerRow, rowsPerImage: height },
      [width, height, 1],
    );
    this.gpu.device.queue.submit([encoder.finish()]);

    await readBuf.mapAsync(GPUMapMode.READ);
    const mapped = new Uint8Array(readBuf.getMappedRange());
    const rgba = new Uint8ClampedArray(new ArrayBuffer(width * height * 4));
    for (let row = 0; row < height; row++) {
      const srcStart = row * bytesPerRow;
      rgba.set(mapped.subarray(srcStart, srcStart + width * 4), row * width * 4);
    }
    readBuf.unmap();
    return rgba;
  }

  async renderRegionPixels(
    grid: MacGrid,
    flowMap: FlowMapSystem,
    viewMode: ViewMode,
    tiled: boolean,
    bcX: BoundaryMode,
    bcY: BoundaryMode,
    gain: number,
    width: number,
    height: number,
    showTileLines: boolean,
    uvRect: UvRect = FULL_UV_RECT,
  ): Promise<Uint8ClampedArray<ArrayBuffer>> {
    const tex = this.gpu.device.createTexture({
      label: 'offscreen:rgba8',
      size: [width, height, 1],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });
    const bytesPerRow = Math.ceil((width * 4) / 256) * 256;
    const readBuf = this.gpu.device.createBuffer({
      label: 'offscreen:readback',
      size: bytesPerRow * height,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    try {
      return await this.renderRegionWithResources(
        grid,
        flowMap,
        viewMode,
        tiled,
        bcX,
        bcY,
        gain,
        width,
        height,
        showTileLines,
        uvRect,
        tex,
        readBuf,
        bytesPerRow,
      );
    } finally {
      readBuf.destroy();
      tex.destroy();
    }
  }

  private renderOffscreenPixels(
    grid: MacGrid,
    flowMap: FlowMapSystem,
    viewMode: ViewMode,
    tiled: boolean,
    bcX: BoundaryMode,
    bcY: BoundaryMode,
    gain: number,
    width: number,
    height: number,
    showTileLines: boolean,
  ): Promise<Uint8ClampedArray<ArrayBuffer>> {
    return this.renderRegionPixels(
      grid,
      flowMap,
      viewMode,
      tiled,
      bcX,
      bcY,
      gain,
      width,
      height,
      showTileLines,
      FULL_UV_RECT,
    );
  }

  /**
   * Renders a full print-resolution image tile-by-tile onto an offscreen 2D canvas, reusing GPU
   * tile resources across matching tile dimensions and encoding via `canvas.toBlob('image/png')`.
   */
  async captureTiledPngBytes(
    grid: MacGrid,
    flowMap: FlowMapSystem,
    viewMode: ViewMode,
    tiled: boolean,
    bcX: BoundaryMode,
    bcY: BoundaryMode,
    gain: number,
    plan: PrintExportPlan,
    onTileDone?: (completed: number, total: number) => void,
    signal?: AbortSignal,
  ): Promise<Uint8Array> {
    if (signal?.aborted) {
      throw new Error('Print export cancelled.');
    }

    const canvas2d = document.createElement('canvas');
    canvas2d.width = plan.size;
    canvas2d.height = plan.size;
    const ctx2d = canvas2d.getContext('2d');
    if (!ctx2d) {
      canvas2d.width = 0;
      canvas2d.height = 0;
      throw new Error('Failed to create 2D canvas for tiled PNG export.');
    }

    const tileCache = new Map<
      string,
      { tex: GPUTexture; readBuf: GPUBuffer; bytesPerRow: number }
    >();

    const releaseTileResources = () => {
      for (const entry of tileCache.values()) {
        entry.readBuf.destroy();
        entry.tex.destroy();
      }
      tileCache.clear();
    };

    try {
      await this.gpu.runChecked('renderer:print-export', async () => {
        for (let i = 0; i < plan.tiles.length; i++) {
          if (signal?.aborted) {
            throw new Error('Print export cancelled.');
          }
          const tile = plan.tiles[i];
          const key = `${tile.width}x${tile.height}`;
          let res = tileCache.get(key);
          if (!res) {
            const bytesPerRow = Math.ceil((tile.width * 4) / 256) * 256;
            const tex = this.gpu.device.createTexture({
              label: `print:tile:${key}`,
              size: [tile.width, tile.height, 1],
              format: 'rgba8unorm',
              usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
            });
            const readBuf = this.gpu.device.createBuffer({
              label: `print:readback:${key}`,
              size: bytesPerRow * tile.height,
              usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
            });
            res = { tex, readBuf, bytesPerRow };
            tileCache.set(key, res);
          }

          const rgba = await this.renderRegionWithResources(
            grid,
            flowMap,
            viewMode,
            tiled,
            bcX,
            bcY,
            gain,
            tile.width,
            tile.height,
            false,
            {
              minX: tile.uvMinX,
              minY: tile.uvMinY,
              spanX: tile.uvSpanX,
              spanY: tile.uvSpanY,
            },
            res.tex,
            res.readBuf,
            res.bytesPerRow,
          );
          ctx2d.putImageData(new ImageData(rgba, tile.width, tile.height), tile.px, tile.py);
          onTileDone?.(i + 1, plan.tiles.length);
        }
      });

      if (signal?.aborted) {
        throw new Error('Print export cancelled.');
      }

      const blob = await new Promise<Blob>((resolve, reject) => {
        canvas2d.toBlob((out) => {
          if (out) resolve(out);
          else reject(new Error('canvas.toBlob returned null while encoding PNG.'));
        }, 'image/png');
      });
      return new Uint8Array(await blob.arrayBuffer());
    } finally {
      releaseTileResources();
      canvas2d.width = 0;
      canvas2d.height = 0;
    }
  }

  async capturePNG(
    grid: MacGrid,
    flowMap: FlowMapSystem,
    viewMode: ViewMode,
    tiled: boolean,
    bcX: BoundaryMode,
    bcY: BoundaryMode,
    gain: number,
    size = 512,
  ): Promise<string> {
    const width = Math.max(64, Math.floor(size));
    const height = width;
    const rgba = await this.renderOffscreenPixels(
      grid,
      flowMap,
      viewMode,
      tiled,
      bcX,
      bcY,
      gain,
      width,
      height,
      false,
    );

    const canvas2d = document.createElement('canvas');
    canvas2d.width = width;
    canvas2d.height = height;
    const ctx2d = canvas2d.getContext('2d');
    if (!ctx2d) {
      throw new Error('Failed to create 2D canvas for PNG encoding.');
    }
    ctx2d.putImageData(new ImageData(rgba, width, height), 0, 0);
    return canvas2d.toDataURL('image/png');
  }

  destroy(): void {
    this.bindGroupCache.clear();
    this.paramsBuf.destroy();
    this.paletteBuf.destroy();
  }
}
