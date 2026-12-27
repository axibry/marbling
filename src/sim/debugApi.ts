import type { GpuAdapterSummary, GpuDiagnosticError } from '../gpu/context';
import type { SimulationEngine } from './engine';
import type {
  FieldRect,
  InspectableField,
  PresetName,
  RecipeOp,
  SimConfig,
  SimMetrics,
  ViewMode,
} from './types';

export interface MarblingDebugApi {
  readonly ready: boolean;
  pause(): void;
  resume(): void;
  isPaused(): boolean;
  reset(): Promise<void>;
  setSeed(seed: number): void;
  step(count?: number, dt?: number): Promise<SimMetrics>;
  getConfig(): SimConfig;
  setConfig(patch: Partial<SimConfig>): Promise<void>;
  loadPreset(name: PresetName): Promise<void>;
  applyOp(op: RecipeOp): Promise<void>;
  runRecipe(ops: RecipeOp[]): Promise<SimMetrics>;
  exportRecipe(): RecipeOp[];
  getMetrics(): Promise<SimMetrics>;
  readField(field: InspectableField, rect?: FieldRect): Promise<number[]>;
  setViewMode(mode: ViewMode): void;
  capturePNG(opts?: { viewMode?: ViewMode; tiled?: boolean; size?: number }): Promise<string>;
  getErrors(): GpuDiagnosticError[];
  clearErrors(): void;
  getAdapterInfo(): GpuAdapterSummary;
}

declare global {
  interface Window {
    __marbling?: MarblingDebugApi;
  }
}

export function attachDebugApi(
  engine: SimulationEngine,
  onUiSync: () => void,
): MarblingDebugApi {
  const api: MarblingDebugApi = {
    ready: true,
    pause() {
      engine.pause();
      onUiSync();
    },
    resume() {
      engine.resume();
      onUiSync();
    },
    isPaused() {
      return engine.isPaused();
    },
    async reset() {
      await engine.reset();
      engine.render();
      onUiSync();
    },
    setSeed(seed: number) {
      engine.setSeed(seed);
      onUiSync();
    },
    async step(count = 1, dt?: number) {
      const m = await engine.step(count, dt, false);
      engine.render();
      onUiSync();
      return m;
    },
    getConfig() {
      return engine.getConfig();
    },
    async setConfig(patch: Partial<SimConfig>) {
      await engine.setConfig(patch, false);
      engine.render();
      onUiSync();
    },
    async loadPreset(name: PresetName) {
      await engine.loadPreset(name, true);
      engine.render();
      onUiSync();
    },
    async applyOp(op: RecipeOp) {
      await engine.applyOp(op, true);
      await engine.gpu.device.queue.onSubmittedWorkDone();
      engine.render();
      onUiSync();
    },
    async runRecipe(ops: RecipeOp[]) {
      const m = await engine.runRecipe(ops);
      engine.render();
      onUiSync();
      return m;
    },
    exportRecipe() {
      return engine.exportRecipe();
    },
    async getMetrics() {
      return engine.getMetrics();
    },
    async readField(field: InspectableField, rect?: FieldRect) {
      // Return plain number[] so Playwright page.evaluate serializes cleanly without TypedArray caveats
      const arr = await engine.readField(field, rect);
      return Array.from(arr);
    },
    setViewMode(mode: ViewMode) {
      engine.setViewMode(mode);
      engine.render();
      onUiSync();
    },
    async capturePNG(opts) {
      return engine.capturePNG(opts);
    },
    getErrors() {
      return engine.gpu.getErrors();
    },
    clearErrors() {
      engine.gpu.clearErrors();
    },
    getAdapterInfo() {
      return engine.gpu.adapterInfo;
    },
  };

  window.__marbling = api;
  return api;
}
