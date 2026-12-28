import type { GpuContext } from '../gpu/context';
import { StorageBuffer, UniformBuffer } from '../gpu/bufferPool';
import { ComputeKernel } from '../gpu/compute';
import type { MacGrid } from './grid';
import metricsWgsl from './shaders/metrics.wgsl?raw';

export interface RawGpuMetrics {
  maxDivergence: number;
  meanDivergence: number;
  maxSpeed: number;
  kineticEnergy: number;
  enstrophy: number;
  fluidCells: number;
  nanCount: number;
}

export class MetricsCollector {
  private readonly gpu: GpuContext;
  private readonly grid: MacGrid;
  private readonly kernels: Record<'reduce_cells' | 'finalize_metrics', ComputeKernel>;
  private readonly paramsBuf: UniformBuffer;
  private readonly partialsBuf: StorageBuffer;

  private constructor(
    gpu: GpuContext,
    grid: MacGrid,
    kernels: MetricsCollector['kernels'],
  ) {
    this.gpu = gpu;
    this.grid = grid;
    this.kernels = kernels;

    const groupsX = Math.ceil(grid.n / 8);
    const groupsY = Math.ceil(grid.n / 8);
    const numGroups = groupsX * groupsY;

    this.paramsBuf = new UniformBuffer(gpu, `metrics:u:${grid.n}`, 16);
    this.paramsBuf.write(new Uint32Array([grid.n, numGroups, 0, 0]));

    // 8 f32 per MetricBlock (32 bytes)
    this.partialsBuf = new StorageBuffer(gpu, `metrics:partials:${grid.n}`, numGroups * 8, 4);
  }

  static async create(gpu: GpuContext, grid: MacGrid): Promise<MetricsCollector> {
    const kernels = await ComputeKernel.createMany(gpu, 'metrics.wgsl', metricsWgsl, [
      'reduce_cells',
      'finalize_metrics',
    ] as const);
    return new MetricsCollector(gpu, grid, kernels);
  }

  async measure(): Promise<RawGpuMetrics> {
    const encoder = this.gpu.device.createCommandEncoder({ label: 'metrics:measure' });
    const pass = encoder.beginComputePass({ label: 'metrics:reduce' });
    this.kernels.reduce_cells.dispatch2D(
      pass,
      [
        this.paramsBuf,
        this.grid.u.read,
        this.grid.v.read,
        this.grid.p,
        this.grid.div,
        this.grid.vort,
        this.grid.solid,
        this.partialsBuf,
        this.grid.dye.read,
      ],
      this.grid.n,
      this.grid.n,
      8,
      8,
    );
    this.kernels.finalize_metrics.dispatch1D(
      pass,
      [this.paramsBuf, null, null, null, null, null, null, this.partialsBuf],
      64,
      64,
    );
    pass.end();
    this.gpu.device.queue.submit([encoder.finish()]);

    const data = await this.partialsBuf.readFloat32(0, 8);
    const fluidCells = Math.max(0, Math.round(data[5]));
    return {
      maxDivergence: data[0],
      meanDivergence: fluidCells > 0 ? data[1] / fluidCells : 0,
      maxSpeed: data[2],
      kineticEnergy: data[3],
      enstrophy: data[4],
      fluidCells,
      nanCount: Math.round(data[6]),
    };
  }

  destroy(): void {
    this.paramsBuf.destroy();
    this.partialsBuf.destroy();
  }
}
