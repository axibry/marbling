export interface GpuDiagnosticError {
  kind: 'wgsl' | 'validation' | 'out-of-memory' | 'internal' | 'uncaptured' | 'init';
  label?: string;
  message: string;
  lineNum?: number;
  linePos?: number;
  timestamp: number;
}

export interface GpuAdapterSummary {
  vendor: string;
  architecture: string;
  device: string;
  description: string;
  isFallbackAdapter: boolean;
  presentMode: 'swapchain' | 'offscreen';
  maxStorageBufferBindingSize: number;
  maxBufferSize: number;
  maxComputeWorkgroupStorageSize: number;
}

export interface GpuInitOptions {
  /** Force offscreen RGBA8 texture + 2D canvas presentation (avoids headless SwiftShader swapchain crashes). */
  forceOffscreenPresent?: boolean;
}

export class GpuContext {
  readonly adapter: GPUAdapter;
  readonly device: GPUDevice;
  readonly canvas: HTMLCanvasElement;
  readonly context: GPUCanvasContext | null;
  readonly context2d: CanvasRenderingContext2D | null;
  readonly presentationFormat: GPUTextureFormat;
  readonly presentMode: 'swapchain' | 'offscreen';
  readonly adapterInfo: GpuAdapterSummary;
  readonly errors: GpuDiagnosticError[] = [];

  private _isLost = false;
  private errorListeners = new Set<(err: GpuDiagnosticError) => void>();
  private deviceLostListeners = new Set<(info: GPUDeviceLostInfo) => void>();

  private constructor(
    adapter: GPUAdapter,
    device: GPUDevice,
    canvas: HTMLCanvasElement,
    context: GPUCanvasContext | null,
    context2d: CanvasRenderingContext2D | null,
    presentationFormat: GPUTextureFormat,
    presentMode: 'swapchain' | 'offscreen',
    adapterInfo: GpuAdapterSummary,
  ) {
    this.adapter = adapter;
    this.device = device;
    this.canvas = canvas;
    this.context = context;
    this.context2d = context2d;
    this.presentationFormat = presentationFormat;
    this.presentMode = presentMode;
    this.adapterInfo = adapterInfo;

    this.device.addEventListener('uncapturederror', (event) => {
      const gpuErr = (event as GPUUncapturedErrorEvent).error;
      this.recordError({
        kind: 'uncaptured',
        message: gpuErr?.message ?? String(gpuErr),
        timestamp: Date.now(),
      });
    });

    this.device.lost.then((info) => {
      this._isLost = true;
      if (info.reason !== 'destroyed') {
        this.recordError({
          kind: 'internal',
          label: 'device.lost',
          message: `WebGPU device lost (${info.reason}): ${info.message}`,
          timestamp: Date.now(),
        });
        for (const listener of this.deviceLostListeners) {
          listener(info);
        }
      }
    });
  }

  get isLost(): boolean {
    return this._isLost;
  }

  onDeviceLost(listener: (info: GPUDeviceLostInfo) => void): () => void {
    this.deviceLostListeners.add(listener);
    return () => this.deviceLostListeners.delete(listener);
  }

  static async init(canvas: HTMLCanvasElement, opts: GpuInitOptions = {}): Promise<GpuContext> {
    if (typeof navigator === 'undefined' || !('gpu' in navigator) || !navigator.gpu) {
      throw new Error(
        'WebGPU is not exposed in this browser (navigator.gpu is unavailable). Use Chrome/Edge, Safari 26+, or Firefox with WebGPU enabled.',
      );
    }

    let forcedFallback = false;
    let adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) {
      adapter = await navigator.gpu.requestAdapter({ forceFallbackAdapter: true });
      forcedFallback = Boolean(adapter);
    }
    if (!adapter) {
      throw new Error(
        'WebGPU adapter request returned null. On headless Linux, ensure --enable-unsafe-webgpu and --enable-unsafe-swiftshader are enabled.',
      );
    }

    const rawInfo = (adapter as GPUAdapter & { info?: GPUAdapterInfo }).info;
    const vendor = rawInfo?.vendor ?? 'unknown';
    const architecture = rawInfo?.architecture ?? 'unknown';
    const deviceName = rawInfo?.device ?? 'unknown';
    const description =
      rawInfo?.description || (forcedFallback ? 'Software Fallback Adapter' : 'WebGPU Adapter');
    const isSwiftShader =
      description.toLowerCase().includes('swiftshader') ||
      deviceName.toLowerCase().includes('swiftshader') ||
      (vendor.toLowerCase() === 'google' && architecture.toLowerCase().includes('swiftshader'));
    const isFallbackAdapter =
      forcedFallback ||
      isSwiftShader ||
      Boolean((adapter as GPUAdapter & { isFallbackAdapter?: boolean }).isFallbackAdapter) ||
      Boolean((rawInfo as { isFallbackAdapter?: boolean } | undefined)?.isFallbackAdapter);

    const requiredLimits: Record<string, number> = {
      maxStorageBufferBindingSize: Math.min(
        adapter.limits.maxStorageBufferBindingSize,
        256 * 1024 * 1024,
      ),
      maxBufferSize: Math.min(adapter.limits.maxBufferSize, 512 * 1024 * 1024),
    };

    const device = await adapter.requestDevice({
      label: 'digital-marbling-device',
      requiredLimits,
    });

    const useOffscreen = Boolean(opts.forceOffscreenPresent) || isFallbackAdapter;
    let context: GPUCanvasContext | null = null;
    let context2d: CanvasRenderingContext2D | null = null;
    let presentationFormat: GPUTextureFormat = 'rgba8unorm';
    let presentMode: 'swapchain' | 'offscreen' = 'offscreen';

    if (!useOffscreen) {
      context = canvas.getContext('webgpu');
      if (context) {
        presentationFormat = navigator.gpu.getPreferredCanvasFormat();
        context.configure({
          device,
          format: presentationFormat,
          alphaMode: 'opaque',
          usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
        });
        presentMode = 'swapchain';
      }
    }

    if (presentMode === 'offscreen') {
      context2d = canvas.getContext('2d');
      presentationFormat = 'rgba8unorm';
    }

    const adapterInfo: GpuAdapterSummary = {
      vendor,
      architecture,
      device: deviceName,
      description,
      isFallbackAdapter,
      presentMode,
      maxStorageBufferBindingSize: device.limits.maxStorageBufferBindingSize,
      maxBufferSize: device.limits.maxBufferSize,
      maxComputeWorkgroupStorageSize: device.limits.maxComputeWorkgroupStorageSize,
    };

    return new GpuContext(
      adapter,
      device,
      canvas,
      context,
      context2d,
      presentationFormat,
      presentMode,
      adapterInfo,
    );
  }

  onError(listener: (err: GpuDiagnosticError) => void): () => void {
    this.errorListeners.add(listener);
    return () => this.errorListeners.delete(listener);
  }

  recordError(err: GpuDiagnosticError): void {
    this.errors.push(err);
    console.error(`[WebGPU ${err.kind}${err.label ? `:${err.label}` : ''}]`, err.message);
    for (const listener of this.errorListeners) {
      listener(err);
    }
  }

  clearErrors(): void {
    this.errors.length = 0;
  }

  getErrors(): GpuDiagnosticError[] {
    return this.errors.slice();
  }

  async createShaderModule(label: string, code: string): Promise<GPUShaderModule> {
    const module = this.device.createShaderModule({ label, code });
    const info = await module.getCompilationInfo();
    let hasError = false;
    const errorLines: string[] = [];

    for (const msg of info.messages) {
      if (msg.type === 'error') {
        hasError = true;
        const formatted = `${label}:${msg.lineNum}:${msg.linePos} ${msg.message}`;
        errorLines.push(formatted);
        this.recordError({
          kind: 'wgsl',
          label,
          message: formatted,
          lineNum: msg.lineNum,
          linePos: msg.linePos,
          timestamp: Date.now(),
        });
      } else if (msg.type === 'warning') {
        console.warn(`[WGSL warning ${label}:${msg.lineNum}:${msg.linePos}] ${msg.message}`);
      }
    }

    if (hasError) {
      throw new Error(`WGSL compilation failed for "${label}":\n${errorLines.join('\n')}`);
    }

    return module;
  }

  async runChecked<T>(label: string, fn: () => T | Promise<T>): Promise<T> {
    this.device.pushErrorScope('validation');
    this.device.pushErrorScope('out-of-memory');
    try {
      return await fn();
    } finally {
      const [oomErr, valErr] = await Promise.all([
        this.device.popErrorScope(),
        this.device.popErrorScope(),
      ]);
      if (oomErr) {
        this.recordError({
          kind: 'out-of-memory',
          label,
          message: oomErr.message,
          timestamp: Date.now(),
        });
      }
      if (valErr) {
        this.recordError({
          kind: 'validation',
          label,
          message: valErr.message,
          timestamp: Date.now(),
        });
      }
    }
  }

  resizeCanvas(pixelWidth: number, pixelHeight: number): void {
    const w = Math.max(1, Math.floor(pixelWidth));
    const h = Math.max(1, Math.floor(pixelHeight));
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
    }
  }

  destroy(): void {
    this.device.destroy();
  }
}
