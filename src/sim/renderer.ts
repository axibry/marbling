import type { GpuContext } from '../gpu/context';
import { UniformBuffer } from '../gpu/bufferPool';
import type { MacGrid } from './grid';
import type { FlowMapSystem } from './flowMap';
import { PALETTE_UNIFORM_BYTES, packPaletteUniform } from './kubelkaMunk';
import type { BoundaryMode, OpticalMode, PigmentSpec, ViewMode } from './types';
import { boundaryModeToInt, viewModeToInt } from './types';
import renderWgsl from './shaders/render.wgsl?raw';

export class FluidRenderer {
  private readonly gpu: GpuContext;
  private readonly canvasPipeline: GPURenderPipeline;
  private readonly capturePipeline: GPURenderPipeline;
  private readonly bindGroupLayout: GPUBindGroupLayout;
  private readonly paramsBuf: UniformBuffer;
  private readonly paletteBuf: UniformBuffer;
  private readonly paramsData = new ArrayBuffer(32);
  private readonly paramsU32 = new Uint32Array(this.paramsData);
  private readonly paramsF32 = new Float32Array(this.paramsData);
  private readonly bindGroupCache = new Map<string, GPUBindGroup>();

  private constructor(
    gpu: GpuContext,
    canvasPipeline: GPURenderPipeline,
    capturePipeline: GPURenderPipeline,
  ) {
    this.gpu = gpu;
    this.canvasPipeline = canvasPipeline;
    this.capturePipeline = capturePipeline;
    this.bindGroupLayout = canvasPipeline.getBindGroupLayout(0);
    this.paramsBuf = new UniformBuffer(gpu, 'render:params', 32);
    this.paletteBuf = new UniformBuffer(gpu, 'render:palette', PALETTE_UNIFORM_BYTES);
  }

  static async create(gpu: GpuContext): Promise<FluidRenderer> {
    const module = await gpu.createShaderModule('render.wgsl', renderWgsl);
    const makePipeline = (format: GPUTextureFormat, label: string) =>
      gpu.runChecked(`renderPipeline:${label}`, () =>
        gpu.device.createRenderPipelineAsync({
          label,
          layout: 'auto',
          vertex: { module, entryPoint: 'vs_main' },
          fragment: {
            module,
            entryPoint: 'fs_main',
            targets: [{ format }],
          },
          primitive: { topology: 'triangle-list' },
        }),
      );

    const canvasPipeline = await makePipeline(gpu.presentationFormat, 'render:canvas');
    const capturePipeline =
      gpu.presentationFormat === 'rgba8unorm'
        ? canvasPipeline
        : await makePipeline('rgba8unorm', 'render:capture');

    return new FluidRenderer(gpu, canvasPipeline, capturePipeline);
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

  private getBindGroup(grid: MacGrid, flowMap: FlowMapSystem, pipeline: GPURenderPipeline): GPUBindGroup {
    const key = `${pipeline === this.canvasPipeline ? 'c' : 'o'}:${flowMap.dye.read.id}:${grid.u.read.id}:${grid.v.read.id}:${grid.p.id}:${grid.div.id}:${grid.vort.id}:${grid.solid.id}:${flowMap.psi.read.id}`;
    const cached = this.bindGroupCache.get(key);
    if (cached) return cached;

    const bg = this.gpu.device.createBindGroup({
      label: `render:bg:${key}`,
      layout: pipeline === this.canvasPipeline ? this.bindGroupLayout : pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.paramsBuf.buffer } },
        { binding: 1, resource: { buffer: flowMap.dye.read.buffer } },
        { binding: 2, resource: { buffer: grid.u.read.buffer } },
        { binding: 3, resource: { buffer: grid.v.read.buffer } },
        { binding: 4, resource: { buffer: grid.p.buffer } },
        { binding: 5, resource: { buffer: grid.div.buffer } },
        { binding: 6, resource: { buffer: grid.vort.buffer } },
        { binding: 7, resource: { buffer: grid.solid.buffer } },
        { binding: 8, resource: { buffer: flowMap.psi.read.buffer } },
        { binding: 9, resource: { buffer: this.paletteBuf.buffer } },
      ],
    });
    this.bindGroupCache.set(key, bg);
    return bg;
  }

  private writeParams(
    grid: MacGrid,
    flowMap: FlowMapSystem,
    viewMode: ViewMode,
    tiled: boolean,
    bcX: BoundaryMode,
    bcY: BoundaryMode,
    gain: number,
  ): void {
    this.paramsU32[0] = grid.n;
    this.paramsU32[1] = viewModeToInt(viewMode);
    this.paramsU32[2] = tiled ? 1 : 0;
    this.paramsU32[3] = boundaryModeToInt(bcX);
    this.paramsU32[4] = boundaryModeToInt(bcY);
    this.paramsF32[5] = gain;
    this.paramsU32[6] = flowMap.inkRes;
    this.paramsU32[7] = 0;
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
    if (this.gpu.presentMode === 'offscreen' || !this.gpu.context) {
      if (this.offscreenBlitInFlight || !this.gpu.context2d) return false;
      const w = Math.max(64, Math.min(this.gpu.canvas.width || 512, 1024));
      const h = Math.max(64, Math.min(this.gpu.canvas.height || 512, 1024));
      this.offscreenBlitInFlight = true;
      void this.renderOffscreenPixels(grid, flowMap, viewMode, tiled, bcX, bcY, gain, w, h)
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

    this.writeParams(grid, flowMap, viewMode, tiled, bcX, bcY, gain);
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
    pass.setPipeline(this.canvasPipeline);
    pass.setBindGroup(0, this.getBindGroup(grid, flowMap, this.canvasPipeline));
    pass.draw(3);
    pass.end();
    this.gpu.device.queue.submit([encoder.finish()]);
    return true;
  }

  private async renderOffscreenPixels(
    grid: MacGrid,
    flowMap: FlowMapSystem,
    viewMode: ViewMode,
    tiled: boolean,
    bcX: BoundaryMode,
    bcY: BoundaryMode,
    gain: number,
    width: number,
    height: number,
  ): Promise<Uint8ClampedArray<ArrayBuffer>> {
    this.writeParams(grid, flowMap, viewMode, tiled, bcX, bcY, gain);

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
    pass.setPipeline(this.capturePipeline);
    pass.setBindGroup(0, this.getBindGroup(grid, flowMap, this.capturePipeline));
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
    readBuf.destroy();
    tex.destroy();
    return rgba;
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
    this.paramsBuf.destroy();
    this.paletteBuf.destroy();
  }
}
