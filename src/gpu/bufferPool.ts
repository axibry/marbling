import type { GpuContext } from './context';

let nextBufferId = 1;

export class StorageBuffer {
  readonly id: number;
  readonly label: string;
  readonly buffer: GPUBuffer;
  readonly byteLength: number;
  readonly count: number;
  private readonly device: GPUDevice;

  constructor(
    gpu: GpuContext,
    label: string,
    count: number,
    bytesPerElement = 4,
    extraUsage: GPUBufferUsageFlags = 0,
  ) {
    this.id = nextBufferId++;
    this.label = label;
    this.device = gpu.device;
    this.count = count;
    // Align to 16 bytes for uniform/storage safety
    const rawBytes = Math.max(16, count * bytesPerElement);
    this.byteLength = Math.ceil(rawBytes / 16) * 16;

    this.buffer = gpu.device.createBuffer({
      label,
      size: this.byteLength,
      usage:
        GPUBufferUsage.STORAGE |
        GPUBufferUsage.COPY_DST |
        GPUBufferUsage.COPY_SRC |
        extraUsage,
    });
  }

  write(data: ArrayBufferView, byteOffset = 0): void {
    this.device.queue.writeBuffer(
      this.buffer,
      byteOffset,
      data.buffer,
      data.byteOffset,
      data.byteLength,
    );
  }

  clear(encoder?: GPUCommandEncoder): void {
    if (encoder) {
      encoder.clearBuffer(this.buffer, 0, this.byteLength);
      return;
    }
    const enc = this.device.createCommandEncoder({ label: `clear:${this.label}` });
    enc.clearBuffer(this.buffer, 0, this.byteLength);
    this.device.queue.submit([enc.finish()]);
  }

  copyFrom(encoder: GPUCommandEncoder, source: StorageBuffer): void {
    const size = Math.min(this.byteLength, source.byteLength);
    encoder.copyBufferToBuffer(source.buffer, 0, this.buffer, 0, size);
  }

  async readFloat32(byteOffset = 0, floatCount = this.count): Promise<Float32Array> {
    const readBytes = Math.ceil((floatCount * 4) / 4) * 4;
    const staging = this.device.createBuffer({
      label: `staging:${this.label}`,
      size: readBytes,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    const encoder = this.device.createCommandEncoder({ label: `readback:${this.label}` });
    encoder.copyBufferToBuffer(this.buffer, byteOffset, staging, 0, readBytes);
    this.device.queue.submit([encoder.finish()]);

    await staging.mapAsync(GPUMapMode.READ);
    const copy = new Float32Array(staging.getMappedRange(0, readBytes).slice(0));
    staging.unmap();
    staging.destroy();
    return copy;
  }

  async readUint32(byteOffset = 0, uintCount = this.count): Promise<Uint32Array> {
    const readBytes = Math.ceil((uintCount * 4) / 4) * 4;
    const staging = this.device.createBuffer({
      label: `staging-u32:${this.label}`,
      size: readBytes,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    const encoder = this.device.createCommandEncoder({ label: `readback-u32:${this.label}` });
    encoder.copyBufferToBuffer(this.buffer, byteOffset, staging, 0, readBytes);
    this.device.queue.submit([encoder.finish()]);

    await staging.mapAsync(GPUMapMode.READ);
    const copy = new Uint32Array(staging.getMappedRange(0, readBytes).slice(0));
    staging.unmap();
    staging.destroy();
    return copy;
  }

  destroy(): void {
    this.buffer.destroy();
  }
}

export class PingPongBuffer {
  private buffers: [StorageBuffer, StorageBuffer];
  private readIdx = 0;

  constructor(
    gpu: GpuContext,
    label: string,
    count: number,
    bytesPerElement = 4,
  ) {
    this.buffers = [
      new StorageBuffer(gpu, `${label}:A`, count, bytesPerElement),
      new StorageBuffer(gpu, `${label}:B`, count, bytesPerElement),
    ];
  }

  get read(): StorageBuffer {
    return this.buffers[this.readIdx];
  }

  get write(): StorageBuffer {
    return this.buffers[1 - this.readIdx];
  }

  swap(): void {
    this.readIdx = 1 - this.readIdx;
  }

  clearBoth(encoder?: GPUCommandEncoder): void {
    this.buffers[0].clear(encoder);
    this.buffers[1].clear(encoder);
  }

  destroy(): void {
    this.buffers[0].destroy();
    this.buffers[1].destroy();
  }
}

export class UniformBuffer {
  readonly id: number;
  readonly label: string;
  readonly buffer: GPUBuffer;
  readonly byteLength: number;
  private readonly device: GPUDevice;

  constructor(gpu: GpuContext, label: string, byteLength: number) {
    this.id = nextBufferId++;
    this.label = label;
    this.device = gpu.device;
    this.byteLength = Math.ceil(Math.max(16, byteLength) / 16) * 16;
    this.buffer = gpu.device.createBuffer({
      label,
      size: this.byteLength,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
  }

  write(data: ArrayBufferView): void {
    this.device.queue.writeBuffer(
      this.buffer,
      0,
      data.buffer,
      data.byteOffset,
      data.byteLength,
    );
  }

  destroy(): void {
    this.buffer.destroy();
  }
}
