import type { GpuContext } from './context';
import type { StorageBuffer, UniformBuffer } from './bufferPool';

export type BindableBuffer = StorageBuffer | UniformBuffer;

export class ComputeKernel {
  readonly label: string;
  readonly pipeline: GPUComputePipeline;
  private readonly device: GPUDevice;
  private readonly bindGroupLayout: GPUBindGroupLayout;
  private readonly bindGroupCache = new Map<string, GPUBindGroup>();

  private constructor(gpu: GpuContext, label: string, pipeline: GPUComputePipeline) {
    this.label = label;
    this.pipeline = pipeline;
    this.device = gpu.device;
    this.bindGroupLayout = pipeline.getBindGroupLayout(0);
  }

  static async create(
    gpu: GpuContext,
    label: string,
    wgslCode: string,
    entryPoint = 'main',
  ): Promise<ComputeKernel> {
    const module = await gpu.createShaderModule(label, wgslCode);
    const pipeline = await gpu.runChecked(`pipeline:${label}`, () =>
      gpu.device.createComputePipelineAsync({
        label: `compute:${label}:${entryPoint}`,
        layout: 'auto',
        compute: {
          module,
          entryPoint,
        },
      }),
    );
    return new ComputeKernel(gpu, `${label}:${entryPoint}`, pipeline);
  }

  static async createMany<T extends string>(
    gpu: GpuContext,
    label: string,
    wgslCode: string,
    entryPoints: readonly T[],
  ): Promise<Record<T, ComputeKernel>> {
    const module = await gpu.createShaderModule(label, wgslCode);
    const entries = await Promise.all(
      entryPoints.map(async (ep) => {
        const pipeline = await gpu.runChecked(`pipeline:${label}:${ep}`, () =>
          gpu.device.createComputePipelineAsync({
            label: `compute:${label}:${ep}`,
            layout: 'auto',
            compute: {
              module,
              entryPoint: ep,
            },
          }),
        );
        return [ep, new ComputeKernel(gpu, `${label}:${ep}`, pipeline)] as const;
      }),
    );
    return Object.fromEntries(entries) as Record<T, ComputeKernel>;
  }

  /**
   * Builds/caches a bind group. Array index = `@binding(i)`; pass `null` to skip
   * bindings unused by an entry point under `layout: 'auto'`.
   */
  getBindGroup(resources: (BindableBuffer | null)[]): GPUBindGroup {
    const key = resources.map((r) => (r ? String(r.id) : '_')).join(':');
    const cached = this.bindGroupCache.get(key);
    if (cached) return cached;

    const entries: GPUBindGroupEntry[] = [];
    for (let binding = 0; binding < resources.length; binding++) {
      const res = resources[binding];
      if (!res) continue;
      entries.push({
        binding,
        resource: { buffer: res.buffer },
      });
    }
    const bindGroup = this.device.createBindGroup({
      label: `bg:${this.label}:${key}`,
      layout: this.bindGroupLayout,
      entries,
    });
    this.bindGroupCache.set(key, bindGroup);
    return bindGroup;
  }

  clearBindGroupCache(): void {
    this.bindGroupCache.clear();
  }

  dispatch2D(
    pass: GPUComputePassEncoder,
    resources: (BindableBuffer | null)[],
    width: number,
    height: number,
    wgX = 8,
    wgY = 8,
  ): void {
    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, this.getBindGroup(resources));
    pass.dispatchWorkgroups(Math.ceil(width / wgX), Math.ceil(height / wgY), 1);
  }

  dispatch1D(
    pass: GPUComputePassEncoder,
    resources: (BindableBuffer | null)[],
    count: number,
    wgX = 64,
  ): void {
    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, this.getBindGroup(resources));
    pass.dispatchWorkgroups(Math.ceil(count / wgX), 1, 1);
  }
}
