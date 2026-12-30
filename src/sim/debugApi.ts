import type { GpuAdapterSummary, GpuDiagnosticError } from '../gpu/context';
import type { SimulationEngine } from './engine';
import { bytesToDataUrl } from './pngMetadata';
import type { TimelineSnapshot } from './timeline';
import type { SceneId } from './workflows';
import type {
  CombMode,
  CombPass,
  CombPatternName,
  FieldRect,
  InkRes,
  InspectableField,
  ParametricObstacle,
  PresetName,
  RecipeOp,
  SimConfig,
  SimMetrics,
  VelocityFieldSpec,
  ViewMode,
  WorkflowName,
} from './types';

export interface MarblingDebugApi {
  readonly ready: boolean;
  pause(): void;
  resume(): void;
  isPaused(): boolean;
  reset(): Promise<void>;
  resetMarbling(): Promise<void>;
  setSeed(seed: number): void;
  step(count?: number, dt?: number): Promise<SimMetrics>;
  getConfig(): SimConfig;
  setConfig(patch: Partial<SimConfig>): Promise<void>;
  getObstacles(): ParametricObstacle[];
  loadPreset(name: PresetName): Promise<void>;
  applyWorkflow(
    name: WorkflowName,
    opts?: { seed?: number; overrides?: Partial<SimConfig> },
  ): Promise<void>;
  loadScene(id: SceneId): Promise<void>;
  getActiveScene(): SceneId;
  applyOp(op: RecipeOp): Promise<void>;
  runRecipe(
    ops: RecipeOp[],
    opts?: {
      signal?: AbortSignal;
      onProgress?: (done: number, total: number, detail?: string) => void;
    },
  ): Promise<SimMetrics>;
  importRecipeJson(
    jsonText: string,
    opts?: {
      signal?: AbortSignal;
      onProgress?: (done: number, total: number, detail?: string) => void;
    },
  ): Promise<SimMetrics>;
  exportRecipe(): RecipeOp[];
  getTimeline(): TimelineSnapshot;
  editTimelineOp(
    startIndex: number,
    endIndex: number,
    fieldKey: string,
    value: string | number | boolean,
    opts?: { signal?: AbortSignal; onProgress?: (done: number, total: number) => void },
  ): Promise<void>;
  toggleTimelineOp(
    startIndex: number,
    endIndex: number,
    enabled?: boolean,
    opts?: { signal?: AbortSignal; onProgress?: (done: number, total: number) => void },
  ): Promise<void>;
  deleteTimelineOp(
    startIndex: number,
    endIndex: number,
    opts?: { signal?: AbortSignal; onProgress?: (done: number, total: number) => void },
  ): Promise<void>;
  moveTimelineRow(
    fromStart: number,
    fromEnd: number,
    insertBeforeIndex: number,
    opts?: { signal?: AbortSignal; onProgress?: (done: number, total: number) => void },
  ): Promise<void>;
  scrubTimeline(
    headIndex: number | null,
    opts?: { signal?: AbortSignal; onProgress?: (done: number, total: number) => void },
  ): Promise<void>;
  undo(): Promise<boolean>;
  getUndoDepth(): number;
  getUndoCapacity(): number;
  canUndo(): boolean;
  getMetrics(): Promise<SimMetrics>;
  readField(field: InspectableField, rect?: FieldRect): Promise<number[]>;
  setViewMode(mode: ViewMode): void;
  refreshColors(style?: 'marbling' | 'suminagashi' | 'jovian'): Promise<void>;
  refreshDrops(): Promise<void>;
  applyCombPass(pass: CombPass, mode?: CombMode): Promise<void>;
  applyCombPattern(
    name?: CombPatternName,
    opts?: { mode?: CombMode; tineWidthScale?: number },
  ): Promise<void>;
  importSvgPattern(
    svgText: string,
    opts?: { tineWidthScale?: number; mode?: CombMode },
  ): Promise<CombPass[]>;
  applyCurlNoise(opts?: {
    strength?: number;
    scale?: number;
    seed?: number;
    steps?: number;
  }): Promise<void>;
  applyVelocityField(field: VelocityFieldSpec): Promise<void>;
  capturePNG(opts?: { viewMode?: ViewMode; tiled?: boolean; size?: number; dpi?: number }): Promise<string>;
  exportPrintPNG(opts: {
    size: number;
    dpi?: number;
    tiled?: boolean;
    replayInkRes?: InkRes | 'current';
    tileSize?: number;
    viewMode?: ViewMode;
    signal?: AbortSignal;
    onProgress?: (phase: 'replay' | 'render', done: number, total: number) => void;
  }): Promise<{
    dataUrl: string;
    width: number;
    height: number;
    dpi: number;
    replayInkRes: InkRes;
    tilesRendered: number;
  }>;
  getErrors(): GpuDiagnosticError[];
  clearErrors(): void;
  getAdapterInfo(): GpuAdapterSummary;
  /** Internal test hook to verify GPU IEEE-754 NaN detection while keeping applyOp strictly validated. */
  __injectNaNForTest(field: 'u' | 'dye'): Promise<void>;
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
    async resetMarbling() {
      await engine.resetMarbling();
      engine.render();
      onUiSync();
    },
    setSeed(seed: number) {
      engine.setSeed(seed);
      onUiSync();
    },
    async step(count = 1, dt?: number) {
      const m = await engine.step(count, dt, true);
      engine.render();
      onUiSync();
      return m;
    },
    getConfig() {
      return engine.getConfig();
    },
    async setConfig(patch: Partial<SimConfig>) {
      await engine.setConfig(patch, true);
      engine.render();
      onUiSync();
    },
    getObstacles() {
      return engine.getObstacles();
    },
    async loadPreset(name: PresetName) {
      await engine.loadPreset(name, true);
      engine.render();
      onUiSync();
    },
    async applyWorkflow(
      name: WorkflowName,
      opts?: { seed?: number; overrides?: Partial<SimConfig> },
    ) {
      await engine.applyWorkflow(name, opts);
      engine.render();
      onUiSync();
    },
    async loadScene(id: SceneId) {
      await engine.loadScene(id);
      engine.render();
      onUiSync();
    },
    getActiveScene() {
      return engine.getActiveScene();
    },
    async applyOp(op: RecipeOp) {
      await engine.applyOp(op, true);
      await engine.gpu.device.queue.onSubmittedWorkDone();
      engine.render();
      onUiSync();
    },
    async runRecipe(ops: RecipeOp[], opts) {
      const m = await engine.runRecipe(ops, opts);
      engine.render();
      onUiSync();
      return m;
    },
    async importRecipeJson(jsonText: string, opts) {
      const m = await engine.importRecipeJson(jsonText, opts);
      engine.render();
      onUiSync();
      return m;
    },
    exportRecipe() {
      return engine.exportRecipe();
    },
    getTimeline() {
      return engine.getTimeline();
    },
    async editTimelineOp(startIndex, endIndex, fieldKey, value, opts) {
      await engine.editTimelineOp(startIndex, endIndex, fieldKey, value, opts);
      engine.render();
      onUiSync();
    },
    async toggleTimelineOp(startIndex, endIndex, enabled, opts) {
      await engine.toggleTimelineOp(startIndex, endIndex, enabled, opts);
      engine.render();
      onUiSync();
    },
    async deleteTimelineOp(startIndex, endIndex, opts) {
      await engine.deleteTimelineOp(startIndex, endIndex, opts);
      engine.render();
      onUiSync();
    },
    async moveTimelineRow(fromStart, fromEnd, insertBeforeIndex, opts) {
      await engine.moveTimelineRow(fromStart, fromEnd, insertBeforeIndex, opts);
      engine.render();
      onUiSync();
    },
    async scrubTimeline(headIndex, opts) {
      await engine.scrubTimeline(headIndex, opts);
      engine.render();
      onUiSync();
    },
    async undo() {
      const restored = await engine.undo();
      if (restored) {
        engine.render();
        onUiSync();
      }
      return restored;
    },
    getUndoDepth() {
      return engine.getUndoDepth();
    },
    getUndoCapacity() {
      return engine.getUndoCapacity();
    },
    canUndo() {
      return engine.canUndo();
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
    async refreshColors(style?: 'marbling' | 'suminagashi' | 'jovian') {
      await engine.refreshColors(style);
      await engine.gpu.device.queue.onSubmittedWorkDone();
      engine.render();
      onUiSync();
    },
    async refreshDrops() {
      await engine.refreshDrops();
      await engine.gpu.device.queue.onSubmittedWorkDone();
      engine.render();
      onUiSync();
    },
    async applyCombPass(pass: CombPass, mode?: CombMode) {
      await engine.applyCombPass(pass, mode);
      await engine.gpu.device.queue.onSubmittedWorkDone();
      engine.render();
      onUiSync();
    },
    async applyCombPattern(
      name?: CombPatternName,
      opts?: { mode?: CombMode; tineWidthScale?: number },
    ) {
      await engine.applyCombPattern(name, opts);
      await engine.gpu.device.queue.onSubmittedWorkDone();
      engine.render();
      onUiSync();
    },
    async importSvgPattern(
      svgText: string,
      opts?: { tineWidthScale?: number; mode?: CombMode },
    ) {
      const passes = await engine.importSvgPattern(svgText, opts);
      await engine.gpu.device.queue.onSubmittedWorkDone();
      engine.render();
      onUiSync();
      return passes;
    },
    async applyCurlNoise(opts?: {
      strength?: number;
      scale?: number;
      seed?: number;
      steps?: number;
    }) {
      await engine.applyCurlNoise(opts);
      await engine.gpu.device.queue.onSubmittedWorkDone();
      engine.render();
      onUiSync();
    },
    async applyVelocityField(field: VelocityFieldSpec) {
      await engine.applyVelocityField(field);
      await engine.gpu.device.queue.onSubmittedWorkDone();
      engine.render();
      onUiSync();
    },
    async capturePNG(opts) {
      return engine.capturePNG(opts);
    },
    async exportPrintPNG(opts) {
      const res = await engine.exportPrintPNG(opts);
      return {
        dataUrl: bytesToDataUrl(res.bytes, 'image/png'),
        width: res.width,
        height: res.height,
        dpi: res.dpi,
        replayInkRes: res.replayInkRes,
        tilesRendered: res.tilesRendered,
      };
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
    async __injectNaNForTest(field: 'u' | 'dye') {
      await engine.injectNaNForTest(field);
    },
  };

  window.__marbling = api;
  return api;
}
