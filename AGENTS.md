# AGENTS.md — Digital Marbling Simulator

Guidance for AI coding agents working in this repository. Keep this file up to date as new milestones, shaders, tools, and environment notes are added.

---

## Project Overview

A WebGPU-based creative 2D digital marbling and turbulent fluid simulator built in TypeScript + Vite + WGSL, replicating Amanda Ghassaei's *Digital Marbling* simulator and extending it with:

- **2D MAC staggered grid** + **Geometric Multigrid V-cycle / MGPCG** Poisson projection (per-axis `Periodic`, `Walled`, `Inflow/Outflow` boundaries + obstacle masks).
- **Covector / Leapfrog Flow Maps (LFM)** for vortex-preserving velocity dynamics and decoupled high-resolution (`inkRes`) bidirectional flow maps for sharp ink boundaries.
- **8-channel per-pigment ink layer thickness physics** (`2 × vec4f`) with finite-tray contraction, surface-pressure spreading resistance, and thin-film **Kubelka–Munk** optical shading.
- **Mixwell cylindrical-tine Reverse-Drift Functions (RDFs)** + hybrid fluid combing + SVG layer importer.
- **Turbulent & Jovian workflows** (Rayleigh–Taylor buoyancy, Kelvin–Helmholtz zonal shear jets, von Kármán vortex streets behind SDF obstacles).

---

## Repository Structure

```text
marbling/
├── AGENTS.md                 # This file
├── index.html
├── package.json
├── tsconfig.json
├── vite.config.ts
├── scripts/
│   ├── inspect.ts            # Headless Playwright CLI runner (metrics JSON + PNG dumps)
│   └── webgpuBrowser.ts      # Shared Chromium WebGPU/SwiftShader launcher & Vite server helper
└── src/
    ├── main.ts               # WebGPU bootstrap, URL deep-linking, render loop
    ├── gpu/
    │   ├── context.ts        # Adapter/device init, error & WGSL compilation diagnostics
    │   ├── bufferPool.ts     # Typed storage buffer & ping-pong helpers
    │   └── compute.ts        # Compute pipeline cache, bind groups, dispatch helpers
    ├── sim/
    │   ├── types.ts          # Config, PigmentSpec, ParametricObstacle, CombPass/CombStroke/CombMode/CombPatternName, BoundaryMode, AdvectionMode, OpticalMode, DropMode, ViewMode, RecipeOp, SimMetrics
    │   ├── urlParams.ts      # URL deep-link query parser
    │   ├── prng.ts           # Deterministic Mulberry32 PRNG
    │   ├── obstacles.ts      # Parametric analytical obstacle SDFs (circle, ellipse, NACA 4-digit airfoil), rasterization, 1-connected & unsealed domain checks
    │   ├── validation.ts     # Pure runtime validation for config patches, pigments, parametric obstacles, comb passes, recipe ops & JSON recipes
    │   ├── recipeLog.ts      # Canonical RecipeLog history, step coalescing, and explicit-flag tracking
    │   ├── presets.ts        # Preset shader IDs and initial/switch default config resolution
    │   ├── flowMapMath.ts    # Pure CPU reference math for Catmull-Rom, SL(2) Jacobian, round-trip distortion, tile closure
    │   ├── kubelkaMunk.ts    # Overflow-free thin-film Kubelka-Munk optics, preset/marbling palette generators & 288-byte uniform packer
    │   ├── dropMath.ts       # Surface-pressure Pi(H), finite-tray Strang-split Jaffer pullback, Stone & Suminagashi generators, discrete Poisson RHS
    │   ├── combMath.ts       # Mixwell cylindrical-tine RDF math, septic-windowed brush kernel, interactive rigid-rake polyline comb builder & 2D Curl Noise
    │   ├── svgCombing.ts     # Pure SVG combing pattern parser (<g> simultaneous passes, transforms, Béziers/arcs, stroke-width, viewBox, data-mode/speed)
    │   ├── combPatterns.ts   # 11 built-in combing pattern presets (bouquet, bouquet2way, birdwing, birdwing2way, dovetail, chrysanthemum, spiked, brushed, truchet, hexagonal, hyperbolic)
    │   ├── turbulenceMath.ts # Pure CPU reference math for zonal shear jets, thickness-coupled variable viscosity, Reynolds estimate & sub-grid ink diffusion
    │   ├── workflows.ts      # 6 curated workflows (traditional-marbling, suminagashi-pond, blank-bath, rayleigh-taylor-plumes, jovian-bands, von-karman-vortex-street) + unified Scene catalog
    │   ├── velocityField.ts  # Calibrated direct velocity-field brushes (travel-scaled directional & rate-limited vortex/radial), analytic vector-field presets & RG/luminance-curl image decoder
    │   ├── offlineExport.ts  # Pure planning & stitching helpers for offline recipe-replayed tiled 2K–8K print PNG export
    │   ├── timeline.ts       # Pure non-destructive operation timeline model over canonical RecipeOp[] logs
    │   ├── pngMetadata.ts    # Pure IEEE 802.3 CRC-32 & PNG pHYs DPI metadata injector/reader
    │   ├── grid.ts           # MAC staggered grid + Multigrid level buffers (at simRes)
    │   ├── flowMap.ts        # LFM velocity ring buffer + decoupled inkRes 8-channel bidirectional flow maps & local tile reinit
    │   ├── drops.ts          # Analytic batched Jaffer drops & GPU-resident divergent-Poisson physics drop pipeline
    │   ├── combs.ts          # GPU Mixwell RDF (analytic/hybrid/physical) & discrete MAC Curl Noise orchestrator
    │   ├── turbulence.ts     # GPU zonal shear-jet forcing, thickness-coupled variable viscosity & conservative 8-channel ink diffusion
    │   ├── history.ts        # Lazy GPU snapshot undo stack (adaptive 10–15 capacity, buffer recycling, explicit post-submit release, timeline scrub/mute restoration)
    │   ├── multigrid.ts      # Geometric Multigrid V-cycle & 256-thread MGPCG Poisson solver
    │   ├── metrics.ts        # GPU parallel reductions (divergence, energy, enstrophy, velocity/pressure NaNs)
    │   ├── engine.ts         # Top-level SimulationEngine stepping, locking, interactive FIFO queue & GPU orchestration
    │   ├── renderer.ts       # Canvas & offscreen/tiled COPY_SRC PNG renderer with 4 specialized per-view pipelines (fs_ink, fs_velocity, fs_scalar, fs_displacement)
    │   ├── debugApi.ts       # window.__marbling automation & inspection interface
    │   └── shaders/          # Modular .wgsl compute & render shaders (imported via ?raw, incl. combs.wgsl, turbulence.wgsl, velocity_field.wgsl)
    ├── ui/
    │   ├── pane.ts           # Contextual Tweakpane control panel (unified Scene picker, dynamic Active Tool section, Display/Print Export/Undo, collapsed Domain & Fluid + Curl Noise, collapsed Diagnostics/Reynolds)
    │   ├── paletteDock.ts    # Visual Kubelka–Munk pigment palette dock (8 gradient wells, 5 harmonious curated presets, color-harmony Shuffle, live zero-history preview)
    │   ├── timeline.ts       # Collapsible non-destructive operation timeline drawer (inline edit, mute/unmute, reorder, delete, scrub)
    │   ├── toolbar.ts        # Floating canvas tool pill & keyboard shortcuts (Stir, Paint, Obstacle, Drop, Sumi, Comb, Vel, Distort, Undo, Pause, Step, Reset, 2×2, Fit, Colors, History)
    │   ├── viewport.ts       # Responsive safe-area 1:1 tray camera (zoom/pan), pointer input, press-and-hold alternating Suminagashi, draggable obstacles & live drop/obstacle/multi-tine comb preview
    │   └── export.ts         # Browser High-DPI / tiled print PNG & JSON recipe download + safe file-picker importer (incl. SVG & vector-field images)
    └── tests/                # Vitest unit tests + Playwright WebGPU integration suite
```

---

## Core Engineering Invariants

1. **Strict `src/sim/` vs. `src/ui/` decoupling:** All simulation state, stepping, recipes, presets, and metrics live in `src/sim/`. The UI (`src/ui/`) only reads state and calls engine methods so headless scripts and `window.__marbling` drive the exact same codepath.
2. **Storage buffers everywhere for simulation grids:** Do **not** rely on `float32-filterable` textures or `rgba32float` read-write storage textures. Use `storage` buffers (`array<f32>`, `array<vec2f>`, `array<vec4f>`) with explicit indexing and manual bilinear/bicubic interpolation in WGSL (staying strictly within the default 8-storage-buffer-per-stage WebGPU limit). `render.wgsl` splits rendering across 4 fragment entry points (`fs_ink`, `fs_velocity`, `fs_scalar`, `fs_displacement`) sharing `vs_main` so every render pipeline binds only `2–3 / 8` storage buffers. Only use `GPUTexture` for final canvas/PNG presentation.
3. **MAC staggered grid dimensions & 1-connected parametric obstacles** (for a cell-centered grid of size `N × N`, power-of-two `N`):
   - Cell centers (`p`, `div`, `rhs`, `solid`, `vort`): `N × N`, cell `(i, j)` center is at `(i + 0.5, j + 0.5)` in grid units. Obstacles are CPU-authoritative parametric analytical SDFs (`circle`, `ellipse`, closed-trailing-edge NACA 4-digit `airfoil`, up to `MAX_OBSTACLES = 8`) validated via `isDomainConnectedAndUnsealed` so the fluid domain is guaranteed 1-connected with open inflow/outflow edges and a single connected open outflow arc (eliminating any need for runtime `inflowMask` or `cellRegion` buffers and keeping 1D Weber-gauge boundary integration exact on every admissible domain).
   - Decoupled 8-channel ink thicknesses & bidirectional flow maps (`dye`, `dyeInit`, `dyeBase`, `psi`, `phi`, `phiBase`, `cellEpoch`): `M × M` at `inkRes` (default `1024`, selectable `64..2048`), owned by `FlowMapSystem` (`src/sim/flowMap.ts`). Each ink buffer packs 8 pigment thickness channels $(h_0,\dots,h_7)$ as `2 × vec4f` (`cells * 2` elements) inside one `StorageBuffer` to stay strictly `<= 8` storage buffers per shader stage. `psi` and `phi` store continuous normalized displacements `psi(x) - x` and `phi(x) - x` in `[0, 1]` tray units.
   - Horizontal velocity `u` (vertical faces): `(N + 1) × N`, face `(i, j)` sits at `(i, j + 0.5)`.
     - Under `Periodic` X: `u[N, j] == u[0, j]` (wrap index `i % N` for interior logic, keep `(N+1)` layout uniform across boundary modes so shaders stay unified).
     - Under `Walled` X: `u[0, j] = 0`, `u[N, j] = 0`.
   - Vertical velocity `v` (horizontal faces): `N × (N + 1)`, face `(i, j)` sits at `(i + 0.5, j)`.
     - Under `Periodic` Y: `v[i, N] == v[i, 0]`.
     - Under `Walled` Y: `v[i, 0] = 0`, `v[i, N] = 0`.
4. **Power-of-two `simRes` and `inkRes`:** Geometric Multigrid halves `N → N/2 → ... → 4`. Keep `simRes` in `{64, 128, 256, 512, 1024}` and decoupled `inkRes` in `{64, 128, 256, 512, 1024, 2048}` (tiled in `16 × 16` blocks for per-tile distortion reduction & local reinit).
5. **WGSL uniform alignment:** Always pad uniform structs to 16-byte boundaries (`vec4` / explicit `u32`/`f32` padding) and verify byte offsets match `ArrayBuffer` views in TypeScript.
6. **Zero silent GPU failures:** Every shader module is compiled through `gpu/context.ts` which logs `getCompilationInfo()` diagnostics, and pipelines/dispatches capture `pushErrorScope` + `uncapturederror` into `window.__marbling.getErrors()`.
7. **Zero wall-clock timers in tests:** Never use `waitForTimeout`, `setTimeout`, or `setInterval` in `src/tests/`. Wait deterministically via `page.waitForFunction(...)`, `requestAnimationFrame` layout/drag pacing, or `window.__marbling` calls (`getMetrics()` / `readField()`, which automatically drain queued interactive ops).

---

## Commands

```bash
npm install                # Install dependencies (includes @tweakpane/core for TS types)
npm run dev                # Start Vite dev server (default http://localhost:5173)
npm run build              # TypeScript check + production Vite bundle
npm run typecheck          # tsc --noEmit
npm test                   # Fast Vitest unit tests (math, PRNG, Multigrid CPU ref, flow-map math, Kubelka-Munk, drop math, comb/curl math, turbulence/workflow math, SVG parser, PNG metadata, undo history, parametric obstacles, renderer split, validation/recipeLog/presets, URL/CLI/viewport)
npm run test:integration   # End-to-end headless WebGPU tests in Chrome via Playwright
npm run inspect -- ...     # Headless Playwright inspection CLI (metrics JSON + PNG captures)
```

### Headless Inspection CLI Examples

```bash
# Run a preset for 120 deterministic steps, assert invariants, and save PNG views
npm run inspect -- --preset swirl --simRes 256 --inkRes 1024 --steps 120 --views dye,displacement,vorticity,divergence --out ./debug-out

# Generate a Stone multi-drop base and inspect Kubelka-Munk dye + thickness heatmap
npm run inspect -- --preset stone --simRes 64 --inkRes 256 --numDrops 60 --dropRadius 0.065 --surfacePressure 1.2 --views dye,thickness --out ./debug-out/stone

# Comb a Stone base with Two-Way Bouquet in hybrid mode + Curl Noise distortion
npm run inspect -- --preset stone --simRes 64 --inkRes 256 --combMode hybrid --combPattern bouquet2way --curlNoise 0.8 --steps 20 --views dye,vorticity --out ./debug-out/bouquet

# Run a curated Milestone 5 workflow (Jovian Bands or von Karman Vortex Street)
npm run inspect -- --workflow jovian-bands --simRes 128 --inkRes 256 --steps 80 --views dye,vorticity --out ./debug-out/jovian
npm run inspect -- --workflow von-karman-vortex-street --simRes 128 --inkRes 256 --steps 120 --views dye,vorticity --out ./debug-out/karman

# Compare Rayleigh-Taylor sharpness under Covector/LFM vs Semi-Lagrangian and Marbling vs Turbulent K-M
npm run inspect -- --preset rayleigh-taylor --simRes 64 --inkRes 256 --advection lfm --optical turbulent --steps 120 --views dye,displacement,vorticity --out ./debug-out/lfm
npm run inspect -- --preset rayleigh-taylor --simRes 64 --inkRes 256 --advection semi-lagrangian --steps 120 --views dye,vorticity --out ./debug-out/sl

# Test walled vs periodic boundary divergence
npm run inspect -- --preset vortex-pair --bcX walled --bcY walled --simRes 256 --steps 60 --out ./debug-out

# Run a custom JSON recipe file (exported via window.__marbling.exportRecipe())
npm run inspect -- --recipe ./path/to/recipe.json --views dye,thickness,vorticity --out ./debug-out
```

---

## Browser Automation & Debug API (`window.__marbling`)

When the app is running in any browser (interactive or Playwright), `window.__marbling` exposes:

- **Lifecycle & determinism:**
  - `pause()`, `resume()`, `isPaused()`, `reset()`, `resetMarbling()`, `setSeed(seed: number)`
  - `await step(count?: number, dt?: number): Promise<SimMetrics>` — deterministic fixed-step advance, serialized against interactive rAF stepping, awaits GPU queue completion.
  - `await undo(): Promise<boolean>`, `getUndoDepth(): number`, `canUndo(): boolean` — GPU snapshot undo stack (adaptive `10–15` depth at `<= 1024²`, `3` at `2048²`) restoring ink thickness, MAC velocity, non-resolution physics/palette/BC config (with `'canvas' | 'palette' | 'preset' | 'workflow'` restore scopes), obstacles, recipe log, and deterministic seed counters atomically.
- **Configuration & actions:**
  - `getConfig()`, `setConfig(patch)` — validated before mutation, syncs with Tweakpane and Palette Dock. Supports M2 fields (`inkRes`, `advectionMode`, `lfmWindow`, `reinitThreshold`, `localReinit`, `buoyancy`), M3 fields (`opticalMode`: `'marbling' | 'turbulent'`, `paperColor`, `numColors`, `activePigment`, `pigments` [8× `PigmentSpec`], `dropMode`: `'physics' | 'analytic'`, `numDrops`, `dropRadius`, `dropThickness`, `dropSurfactant`, `surfacePressure`, `suminagashiRings`), M4 fields (`combMode`: `'analytic' | 'hybrid' | 'physical'`, `combTines`, `combSpacing`, `combTineRadius`, `combTineWidthScale`, `combWakeStrength`, `combPattern`, `curlNoiseStrength`, `curlNoiseScale`, `exportDpi`), M5 turbulence/rheology fields (`shearJetStrength`, `shearJetBands`, `thicknessViscosity`, `inkDiffusion`), M6 velocity-field fields (`velocityBrushMode`: `'directional' | 'vortex-cw' | 'vortex-ccw' | 'radial-out' | 'radial-in'`, `velocityFieldStrength`), and parametric obstacle tool fields (`obstacleShape`: `'circle' | 'ellipse' | 'airfoil'`, `obstacleAspect`, `obstacleAngle` in degrees). Updating pigment colors/opacities/paperColor/opticalMode live-recolors via Kubelka–Munk with zero re-simulation; changing physics parameters (`damping`, `viscosity`, `thicknessViscosity`, `buoyancy`, `shearJetStrength`, `shearJetBands`, pigment densities when `buoyancy != 0`, pigment viscosities when `thicknessViscosity > 0`, `wallSlip`, `advectionMode`, BCs, or shrinking `lfmWindow`) resets the LFM velocity window cleanly, and toggling `inkDiffusion` between `0` and `> 0` rebases ink flow maps cleanly.
  - `getObstacles(): ParametricObstacle[]` — returns a cloned list of active parametric obstacles.
  - `loadPreset(name)` — `'swirl' | 'vortex-pair' | 'shear-jet' | 'channel-obstacle' | 'rayleigh-taylor' | 'stone'`.
  - `applyWorkflow(name, opts?)` — atomic curated workflow loader (`'traditional-marbling' | 'suminagashi-pond' | 'blank-bath' | 'rayleigh-taylor-plumes' | 'jovian-bands' | 'von-karman-vortex-street'`), preserving caller `simRes`/`inkRes` with full rollback on error and single-step `'workflow'` undo.
  - `refreshColors(style?)` / `refreshDrops()` — deterministic live palette refresh (`'marbling' | 'suminagashi' | 'jovian'`) using restrained mineral color-harmony grammars and analytic Stone drop regeneration.
  - `applyCombPass(pass, mode?)` / `applyCombPattern(name?, opts?)` / `importSvgPattern(svgText, opts?)` / `applyCurlNoise(opts?)` / `applyVelocityField(field)` — direct combing, built-in pattern preset, SVG combing import, Curl Noise, and 2D vector-field injection APIs.
  - `getTimeline()` / `editTimelineOp(start, end, fieldKey, value, opts?)` / `toggleTimelineOp(start, end, enabled?, opts?)` / `deleteTimelineOp(start, end, opts?)` / `moveTimelineRow(fromStart, fromEnd, insertBeforeIndex, opts?)` / `scrubTimeline(headIndex | null, opts?)` — non-destructive operation timeline APIs backed by atomic post-GPU-sync JS commits, chunked `AbortSignal`/progress replay (with drawer progress+Cancel bar), `strokeId` grouping across interleaved `step` ops (for `stir`, `velocity-brush`, `splat-dye`, and held Suminagashi `drop` touches), `TOOL_ONLY_CONFIG_KEYS` scrub preservation, `MAX_RECIPE_STEP_COUNT` validation, and single-step coalesced scrub/`'timeline'` undo (preserving post-action config edits).
  - `applyOp(op)` / `runRecipe(ops, opts?)` / `exportRecipe()` / `importRecipeJson(jsonText, opts?)`:
    - Supports fluid/interaction ops (`stir`, `splat-dye` using 8-pigment slot `pigment: 0..7` + `thickness`, `add-obstacle`, `set-obstacles`, `clear-obstacles`, `step`, `config`, `preset`), M3 ink/drop ops (`drop`, `suminagashi`, `generate-stone`, `set-palette`, `clear-ink`, plus `preset.keepPalette`), M4 combing/distortion ops (`comb-pass`, `comb-pattern`, `curl-noise`), M5 `workflow` ops, and M6 `velocity-brush` / `apply-velocity-field` ops.
    - `runRecipe` / `importRecipeJson` chunk long `step` ops (`RECIPE_REPLAY_STEP_CHUNK = 8`), report progress (`onProgress(done, total, detail)`), support `AbortSignal` cancellation with atomic lossless GPU rollback (including pressure + `mapStats`), and drive `#loading-overlay` with a live progress bar and Cancel button during UI recipe imports.
    - `stir` and `velocity-brush` accept an optional `project?: boolean` (defaults to `true`). When `false`, the op stamps velocity without running MGPCG pressure projection.
    - Coalesced interactive `stir` / `velocity-brush` bursts record non-final ops in a batch with `project: false` and the final op with default projection (`project` omitted), while `runRecipe(ops)` replays ops sequentially honoring each op's `project` flag so replayed state matches bit-for-bit.
- **Inspection & capture:**
  - `await getMetrics(): Promise<SimMetrics>` — returns `{ step, simTime, simRes, inkRes, maxDivergence, maxCellDivergence, meanDivergence, maxSpeed, kineticEnergy, enstrophy, maxMapDistortion, inkReinitCount, lastReinitTiles, totalInkVolume, nanCount, fluidCells, lastStepMs, fps }`.
  - `await readField(field, rect?): Promise<number[]>` — raw values from `'u' | 'v' | 'p' | 'div' | 'vort' | 'solid'` (at `simRes`), `'thickness'` (`M × M × 8` raw pigment thicknesses), `'dye'` (`M × M × 4` CPU-evaluated Kubelka–Munk sRGB + buoyancy density alpha), or `'psi' | 'phi'` (at `inkRes`, plain `number[]` for clean Playwright serialization).
  - `setViewMode(mode)` — `'dye' | 'thickness' | 'displacement' | 'velocity' | 'vorticity' | 'pressure' | 'divergence'`.
  - `await capturePNG(opts?: { viewMode?: ViewMode; tiled?: boolean; size?: number; dpi?: number }): Promise<string>` — deterministic offscreen `COPY_SRC` render-target readback as PNG data URL (with optional injected `pHYs` DPI metadata).
  - `await exportPrintPNG(opts: { size, dpi?, tiled?, replayInkRes?, tileSize?, viewMode?, signal?, onProgress? })` — offline recipe-replayed tiled `2K–8K` print PNG export with chunked `AbortSignal` cancellation (`Cancel Print Export` UI button), embedded `pHYs` DPI metadata, per-dimension GPU readback cache, and lossless live session restore (preserving raw muted/future timeline ops, `inkReinitCount`, and undo stack).
  - `getErrors(): GpuDiagnosticError[]` — all captured WGSL compilation & WebGPU validation errors.
  - `getAdapterInfo(): GpuAdapterSummary` — adapter description, fallback flag, present mode, limits.
- **Toolbar hotkeys:** `1` Stir, `2` Paint, `3` Obstacle, `4` Drop, `5` Sumi (hold to grow alternating ink/surfactant rings; Right/Alt-click for clear surfactant), `6` Comb, `7` Vel (Right/Alt-click flips vortex/radial sign), `D` Distort (Curl Noise), `Ctrl/Cmd+Z` Undo, `P` Pause/Run, `.` Step, `R` Reset, `T` 2×2 tiled preview, `0` Fit camera, `C` Colors (Palette Dock), `H` History (Timeline Drawer).

### URL Deep-Link Query Parameters

Open the app with query params to jump straight to a reproducible state:

- `?preset=swirl|vortex-pair|shear-jet|channel-obstacle|rayleigh-taylor|stone`
- `?workflow=traditional-marbling|suminagashi-pond|blank-bath|rayleigh-taylor-plumes|jovian-bands|von-karman-vortex-street`
- `&simRes=256` / `&inkRes=1024`
- `&advection=lfm|semi-lagrangian`
- `&lfmWindow=8` / `&reinitThreshold=0.5` / `&localReinit=1|0` / `&buoyancy=1.8`
- `&shearJetStrength=0.75` / `&shearJetBands=2` / `&thicknessViscosity=0.0006` / `&inkDiffusion=0.0001` / `&obstacleAspect=0.5`
- `&velocityBrushMode=directional|vortex-cw|vortex-ccw|radial-out|radial-in` / `&velocityFieldStrength=1.5`
- `&optical=marbling|turbulent` / `&dropMode=physics|analytic` / `&numDrops=60` / `&dropRadius=0.065` / `&dropThickness=0.6` / `&dropSurfactant=1.0` / `&surfacePressure=1.0` / `&numColors=5` / `&paperColor=%23f4efe6`
- `&combMode=analytic|hybrid|physical` / `&combPattern=bouquet|bouquet2way|birdwing|birdwing2way|dovetail|chrysanthemum|spiked|brushed|truchet|hexagonal|hyperbolic` / `&combTines=8` / `&combSpacing=0.08` / `&combTineRadius=0.012` / `&combTineWidthScale=1.0` / `&combWakeStrength=1.2` / `&curlNoiseStrength=0.8` / `&curlNoiseScale=4` / `&exportDpi=300`
- `&bcX=periodic|walled|inflow` / `&bcY=periodic|walled|inflow`
- `&seed=42`
- `&steps=100` (auto-runs `N` deterministic steps on load)
- `&view=dye|thickness|displacement|velocity|vorticity|pressure|divergence`
- `&paused=1`
- `&tiled=1`
- `&present=offscreen` (forces offscreen RGBA8 + 2D blit instead of WebGPU swapchain)

---

## Numerical Acceptance Targets (Milestones 1–6 — Verified)

- `errors.length === 0` (zero WGSL or WebGPU validation errors)
- `metrics.nanCount === 0` (detected via IEEE-754 exponent bitcast `>= 190u` across velocity, pressure, divergence, vorticity, and full `inkRes` 8-channel thickness/psi/phi so WGSL fast-math cannot elide `val != val`)
- `metrics.maxDivergence <= max(1e-4, simRes^2 * 1.5e-8 * max(1, maxSpeed))` — verified across all 6 presets (including `rayleigh-taylor` under Covector/LFM and `stone`), all 5 Milestone 5 workflows, hybrid/physical combs, velocity brushes/fields, and curl noise across `periodic`, `walled`, and `inflow` BCs at `64²` and `256²`.
- Smooth kinetic energy decay under viscosity (adaptive Red-Black SOR) / damping with no checkerboard pressure blowup, including thin parametric gapped baffles (preserved via finite-volume coarse face apertures) and 1-connected unsealed analytical obstacles (cylinder, ellipse, NACA 4-digit airfoil).
- Covector/LFM retains `> 2.5×` enstrophy and `> 3×` peak vorticity over Semi-Lagrangian on `vortex-pair`, and delivers `> 3×` sharper effective interface width (`2.19 px` vs `6.74 px`) and `> 2.4×` longer rolled-up interface perimeter on 120-step `rayleigh-taylor` while remaining stable through 300+ frames with `nanCount === 0`.
- Per-tile `localReinit` uses a two-layer reference (`dyeBase`/`phiBase` immutable for epoch `0`, `dyeInit`/`phi` mutable for local epochs `>= 1`), Eulerian `psi -> phi` distortion measurement (excluding `SOLID_EPOCH_BIT` obstacle corners so solid `(0, 0)` never bleeds into free-slip fluid), dual-threshold hysteresis seeding (`0.5×` threshold when triggered), and 9+1 race-free propagation passes (early-outing on quiet frames via `mapStats.hasDirty`). Calm epoch-0 tiles never join local reinits, reinitializing only active shear/eddy tiles (`1%–35%` of `256..4096` tiles on `rayleigh-taylor`, `vortex-pair`, `channel-obstacle`, and localized stirs at up to `256²/1024²`) while preserving calm displacement (`|psi| > 0`) and matching global-reinit sharpness with zero seam artifacts; the Diagnostics panel also reports live `Reinit Tiles` (`<count>/<total>`) and `Ink Volume`.
- **Milestone 3 Ink Thickness, Drops & Kubelka–Munk Optics (Verified):**
  - 55 divergent-Poisson physics drops into a walled tray conserve total injected pigment volume within **`< 1%`**, visibly contract early rings (`< 0.55×` area), thicken them (`> 1.6×` peak thickness), deepen their Kubelka–Munk saturation (`meanPaperDist` & luminance), shrink late drops under surface pressure $\Pi(H)$, and widen ox-gall high-surfactant drops.
  - Analytic finite-tray Strang-split Jaffer drops (`stone`, `generate-stone`, `suminagashi`) conserve volume within **`< 1%`** across both walled and periodic trays and render crisp concentric alternating pigment + clear rings.
  - Live pigment recoloring (`set-palette`, `setConfig({ pigments })`, `refreshColors`) leaves raw 8-channel `thickness` bit-for-bit identical while updating Kubelka–Munk output immediately, spanning transparent Beer–Lambert (`opacity = 0`), opaque marbling paint (`opacity ~ 0.65`), non-muddy subtractive yellow+cyan→green mixing, `Marbling (Sharp K–M)` vs `Turbulent (Soft K–M)`, and `Thickness Heatmap`.
- **Milestone 4 Combing (Mixwell RDFs + Hybrid + Physical), Curl Noise, SVG & History (Verified):**
  - Mixwell cylindrical-tine RDF (`analytic`) preserves `det(J) = 1`, conserves total ink volume within `< 1.5%` across all 8 built-in patterns (including simultaneous opposing `bouquet2way` / `birdwing2way` and dense-bristle `brushed`), and leaves fluid velocity untouched (`maxSpeed === 0`).
  - `hybrid` combing adds divergence-free MAC wake impulse (midpoint periodic wrapping + segment subdivision `<= 0.45`) and `physical` combing moves immersed-boundary tines through the fluid solver with zero divergence violations.
  - Discrete MAC Curl Noise telescopes to exact zero divergence on `periodic`, `walled`, and `inflow` BCs (with inlet taper on `bc == inflow` and solid-corner masking).
  - GPU snapshot undo stack restores ink thickness, velocity, full non-resolution physics/palette/BC config, obstacles, and recipe history bit-for-bit without destroying buffers prior to command-buffer submission; High-DPI PNG `pHYs` metadata round-trips exact DPI and JSON recipes replay identically.
- **Milestone 5 Turbulent & Jovian Workflows (Verified):**
  - Zonal-mean Newtonian shear-jet forcing (`apply_zonal_shear_u`) relaxes each row's mean $\bar{u}_j$ toward $U_{\text{jet}} \sin(2\pi k y_j)$ without damping resolved eddies $u' = u - \bar{u}_j$, keeping periodic divergence identically zero and projecting covector momentum $\mathbf{m} = \mathbf{u} + \nabla q$ before shear/viscosity in LFM mode.
  - Thickness-coupled variable viscosity $\nu(\mathbf{x}) = \nu_0 + \nu_H \operatorname{clamp}(\sum_k w_k h_k, 0, 4)$ uses a symmetric SPD MAC face-conductance Red-Black SOR solver (`build_nu_field`, `diffuse_u_var`, `diffuse_v_var`) preserving exact bare-bath identity when $\nu = 0$ and selectively damping thick pigment regions (`< 0.65×` KE vs bare bath).
  - Controlled sub-grid pigment diffusion ($D \nabla^2 h_k$ on 8 channels at `inkRes`) uses conservative zero-flux explicit substeps for small $\alpha \le 1.6$ and unclamped GS-warmed/polished implicit Red-Black SOR + single post-solve `ink_clamp_nonneg` pass for large $\alpha > 1.6$, conserving mass within `< 1%` across walled, periodic, and obstacle domains while rebasing LFM maps seamlessly on toggle.
  - Interactive obstacle dragging (`Obstacle` tool) resolves hit-test vs placement atomically via session-scoped FIFO entries inside the exclusive engine lock, applies a 2-iteration MGPCG polish pass on move/placement, validates 1-connected/unsealed domain topology live, records one canonical `set-obstacles` op + one undo checkpoint per drag, and supports all 5 curated one-click workflows (`applyWorkflow`).
- **Milestone 6 Creative Tooling Extensions (Verified):**
  - Alternative combing tilings (`truchet`, `hexagonal`, `hyperbolic`) conserve ink volume within `< 1.5%`, retain L2 sharpness (`> 0.78`), and keep fluid velocity zero on both periodic and walled trays.
  - Direct velocity-field brushes (`directional`, `vortex-cw`, `vortex-ccw`, plus midpoint-centered divergence-free 4-lobe starburst `radial-out`/`radial-in` with $O(h^2)$ divergence convergence and `w <= 1e-7` cutoff), preset vector fields (`vortex-lattice`, `swirl-ring`, `radial-burst` with `sigma = 0.15` seam jump `< 0.01`), and `rg-vector` / `luma-curl` image imports all preserve `maxSpeed > 0.05`, exact `defaultMaxDivergenceLimit`, sign-flipping via Right-click, and exact JSON recipe replay.
  - Offline tiled print export matches single-pass rendering within `<= 1 LSB` (including non-divisor edge tiles and `2×2` tiling), embeds exact `300 DPI` `pHYs` metadata (`ppmX = 11811`), sharpens edges on higher-`inkRes` replay (`64² -> 256²`), and losslessly restores live thickness, `inkReinitCount`, muted/future timeline ops, and the undo stack.
  - Non-destructive operation timeline drawer supports inline parameter editing, mute/unmute round-trips, auto-pausing scrub playback, reorder, delete, export filtering, atomic post-GPU-sync JS commits, and 1-step `Ctrl/Cmd+Z` undo.
  - Visual Kubelka–Munk pigment palette dock displays 8 paper-to-masstone gradient wells and 5 curated presets on desktop (`>= 1180×640`), previews edits live without pushing history until `change` commits, preserves bit-identical `thickness`, and collapses cleanly on compact/mobile viewports (`390×844`, `844×390`, `1024×480`) with zero toolbar overflow.

---

## Attribution & Paper Tracking

- Keep [`REFERENCES.md`](./REFERENCES.md) updated whenever adopting an algorithm or idea from Amanda Ghassaei's blog post or research papers, alongside inline comments in key solver modules.

---

## Environment & WebGPU Gotchas (Verified on Linux VM)

- **Headless Linux Chrome + SwiftShader swapchain quirk:** On headless Linux (Chrome 158) without a hardware Vulkan display, WebGPU compute shaders and offscreen `rgba8unorm` render passes work cleanly under `--enable-unsafe-webgpu --enable-unsafe-swiftshader --ignore-gpu-blocklist --no-sandbox`, **but** calling `canvas.getContext('webgpu').getCurrentTexture()` crashes the headless SwiftShader GPU process (`A valid external Instance reference no longer exists`). `GpuContext.init` therefore automatically switches to `presentMode: 'offscreen'` (offscreen `rgba8unorm` render target + 2D canvas blit) on software fallback adapters or when `?present=offscreen` is passed, while keeping zero-copy WebGPU swapchain on hardware GPUs.
- **SwiftShader SPIR-V inlining hang on unrolled loops / repeated source-kernel call sites:** Unrolling 4 RK4 stages × separate value + finite-difference gradient calls inside a `while` loop (or unrolling 4 Strang-split calls × 4 Neumann images × 7 periodic-row calls in `drops.wgsl`) generates 40–200 inlined call sites that stall SwiftShader's LLVM backend (>60–180s compile). Always factor repeated evaluations into compact `for` loops with a single call site (as in `lfm_velocity.wgsl`, `drops.wgsl` `step_reg_rk2` / `periodic_source_eval`, `combs.wgsl` 2-stage RK2 `eval_mixwell_boundary_vel` loop, and `render.wgsl` 5-tap turbulent blend, all compiling in <200ms).
- **SwiftShader `workgroupBarrier()` overhead in heavy RK4 kernels:** Adding `var<workgroup>` + `workgroupBarrier()` inside a heavy 8×8 RK4 kernel forces SwiftShader to split lanes into coroutines and spill all RK4 locals, slowing execution ~2×. For threshold checks like LFM adaptive stretch reset (`||J||_F^2 > VEL_STRETCH_THRESHOLD`), issue a threshold-guarded `atomicMax(&ringMeta.maxFrob2Bits, bitcast<u32>(peakFrob2))` only when exceeded instead of a per-workgroup barrier reduction.
- **LFM velocity stretch reset, pre-viscosity/shear projection & open-outflow backflow:**
  - Keep `project_sl2` (exact `det(J) = 1`) inside the RK4 loop without premature Frobenius clipping, guard per-stage RK4 ODE stability (`length(G) * h <= 2.0`), and reset the GPU-resident velocity ring (`ringMeta`) automatically whenever `activeLen >= lfmWindow` OR peak `||J||_F^2 > VEL_STRETCH_THRESHOLD` (`3.8`) so tight vortex cores stay accurate across `lfmWindow = 1..16` with zero CPU-GPU readback.
  - When `viscosity > 0`, `thicknessViscosity > 0`, or `shearJetStrength > 0` under LFM, project `m = u - grad(varphi)` to divergence-free `u*` *before* zonal shear-jet relaxation, implicit viscous diffusion, and Duhamel delta recording so wall/obstacle Laplacian stencils and zonal row-means never see the multi-step Weber potential `grad(varphi)`.
  - On `inflow` axes, Covector/LFM strips the accumulated Weber gauge potential $-\nabla \varphi$ at Dirichlet outflow faces via `lfm_compute_outflow_sl` + `lfm_build_outflow_gauge` (feeding `p_out = -varphi + C + p_DK` into `compute_div_rhs` / `project_u` / `project_v` while overwriting outflow normal faces with `u_SL` / `v_SL`; `diagnoseDomainTopology` enforces a single connected open outflow arc so 1D boundary integration is exact on every admissible domain), combined with overflow-guarded 5-point binomial-filtered Dong–Karniadakis backflow pressure $p_{\text{DK}} = -\frac{1}{2}(N \Delta t)|\mathbf{u}|^2 \Theta_0(u_n)$ and resolution-independent full-window exterior ambient decay ($L_{\text{amb}} = 0.02$) when backward traces cross `pRaw >= N`. This prevents both laminar exit wall-jet distortion and reverse backflow mushroom-jet instabilities when strong von Kármán vortices cross the open outflow boundary.
- **Unified continuous inflow displacement & local-epoch safety in `ink_flow_map.wgsl`:** Inflow-origin cells (`INFLOW_EPOCH_BIT = 0x80000000u`) always store physical backward displacement `d_psi = entry - pos` (never overloaded `(coord, 0)`), and `ink_advect_psi` also detects accumulated `pos + dNew <= 0` crossings (while `ink_advect_sl` blends across `[0, 0.5/inkRes)`), keeping periodic tangential seams, `Show Disp`, `readField('psi')`, and sub-half-cell inflow speeds (`u*dt < 0.5/inkRes`) exact and continuous even across locally-reinitialized `ep > 0` tiles. Solid ink cells are tagged with `SOLID_EPOCH_BIT = 0x40000000u` (`nextEpoch` wraps at `0x30000000`), and `ink_reconstruct_dye` preserves previous `dye_out[cid]` whenever a local-epoch (`ep > 0`) cell has zero matching corners so it can never pull stale `t = 0` `dyeInit` pixels.
- **LFM `f32` pressure-cancellation floor & split-projection polish:** Multi-step covector pullback `m = T^T u_0 = u - grad(varphi)` accumulates a $K$-step Weber potential `|p| = O(K * N * U)` that creates a `~2e-4` `f32` cancellation floor on `u - grad(p)` regardless of CG iteration count. Using a 6-iter midpoint predictor + 2-iter residual polish pass on the final LFM projection (stashing primary `p` in `grid.vort` before recomputing `div`/`vort`) is faster than two full 10-iter solves and cuts `maxDivergence` ~30× (`~7e-6`).
- **Symmetry of MAC velocity gradients & inflow crossings in LFM:** Piecewise-bilinear derivatives are one-sided at exact MAC face coordinates (`tx = 0, ty = 0`), breaking mirror symmetry by `~0.17` near obstacles. Linearly interpolating centered node slopes (with mirror-symmetric wall ghost cells) makes gradients $C^0$-continuous and exact to `< 1e-5`. Likewise, inflow crossings must use exact fractional ray-plane crossing time and preserve the accumulated Jacobian `J` (without resetting `J = I`) to avoid a `C0` vorticity ridge along the inflow front $x = u t$.
- **Two-layer local tile reinit & race-free propagation:** Never read and `atomicOr` the same bit of `tileReinit` in-place across parallel workgroups, and never force calm epoch-0 tiles into transitive closure over a single mutable `dyeInit` (incompressible dipolar flow spans the entire tray and turns single-layer closure into a whole-tray flood fill). Keep immutable epoch-0 `dyeBase` + in-place `phiBase` separate from mutable local `dyeInit` + `phi`, measure Eulerian `psi -> phi` distortion (against `phiBase` for `ep == 0` and `phi` for `ep > 0`, masking `SOLID_EPOCH_BIT` corners so solid `(0, 0)` never bleeds into obstacle-adjacent fluid), seed hysteresis tiles (`> 0.5 * threshold`) in `seed_hysteresis_tiles` with `mapStats.hasDirty` early-out on quiet steps, and alternate bit 0 / bit 1 across `propagate_tile_reinit` dispatches so local reinit closure is 100% deterministic and mirror-symmetric across GPU schedules.
- **Post-submit GPU buffer destruction:** Never call `queue.onSubmittedWorkDone().then(() => buf.destroy())` *before* submitting the `GPUCommandEncoder` that reads `buf` (`onSubmittedWorkDone()` only tracks work already submitted). Always return a `release()` hook (as in `UndoHistory.popAndRestore`) and invoke it strictly after `queue.submit(...)` or after awaiting `onSubmittedWorkDone()`.
- **WGSL reserved words:** Avoid WGSL reserved identifiers such as `active`, `meta`, `unorm`, `snorm`, `target`, `ref`, `filter`, `null` in shaders.
- **WGSL NaN checks:** Never rely on `val != val` in WGSL (compilers may assume finite floats and fold it to `false`); inspect IEEE-754 exponent bits via `((bitcast<u32>(val) >> 23u) & 0xffu) >= 190u`.
- **1D workgroup dispatch limit (65,535):** Use `@workgroup_size(256)` on 1D kernels (such as `cg_ops.wgsl` and `record_delta_u/v`) so even `2048 × 2048` grids dispatch at most 16,384 workgroups per dimension.
- **Uniform writes inside a single command encoder:** Never overwrite the same `UniformBuffer` multiple times within one `GPUCommandEncoder`; pre-allocate static per-level/per-parity/per-pass uniform buffers (as in `src/sim/multigrid.ts`, `viscosity`, `src/sim/flowMap.ts`, `src/sim/drops.ts`, and `src/sim/combs.ts`).
- **`layout: 'auto'` sparse bindings:** Entry points that omit unused `@binding(i)` drop those slots from `getBindGroupLayout(0)`. Pass `null` in unused array positions to `ComputeKernel.dispatch*` so binding indices match exactly.
- **`f32` MGPCG numerical stability & coarse fusion:** On singular all-Neumann/Periodic solves, the fused single-workgroup `@workgroup_size(4, 4)` `coarse_solve` kernel performs symmetric zero-mean projection + forward/reverse RBGS sweeps in shared memory (1 dispatch per V-cycle, eliminating constant pressure gauge drift), and CG guards `alpha`/`beta` against `sigma <= 0` and post-convergence roundoff (`rho <= rho0 * 1e-12`).
- **Tweakpane v4 TypeScript types:** `@tweakpane/core` must be installed in `devDependencies` so `Pane` resolves `addFolder` and `refresh` under `moduleResolution: "bundler"`. Also refresh only the diagnostics/undo bindings inside `syncing = true` so periodic diagnostic updates never clamp out-of-range URL/API parameters back onto the engine.
- **WGSL fast-trig / `f32` catastrophic cancellation:** WGSL only guarantees `cos`/`sin` within `2^-11` (`~5e-4`). Never write `1.0 - 2.0 * e1 * cos(s) + e1 * e1` or subtract singular `O(1/r) - O(1/r)` terms near `r = 0` — use the half-angle form `(1 - e1)^2 + 4 * e1 * sin^2(s/2)` and analytic Taylor/Laurent series near `r = 0` (as in `interact.wgsl` `periodic_row_vel` / `periodic_row_rem` and `drops.wgsl` `periodic_row_source_vel` / `periodic_row_source_rem`).
- **WebGPU integration test parallelism:** `vitest.integration.config.ts` keeps `fileParallelism: false` locally because SwiftShader already saturates CPU cores via its internal threadpool (running 2 local Chromes slows both down ~2× and causes timing contention), while the reusable `.github/workflows/tests.yml` (called by `.github/workflows/ci.yml` on owner pull requests to `main` and `.github/workflows/deploy.yml` on pushes to `main`) runs integration suites in parallel across the CI matrix.
