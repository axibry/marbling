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
│   └── inspect.ts            # Headless Playwright CLI runner (metrics JSON + PNG dumps)
└── src/
    ├── main.ts               # WebGPU bootstrap, URL deep-linking, render loop
    ├── gpu/
    │   ├── context.ts        # Adapter/device init, error & WGSL compilation diagnostics
    │   ├── bufferPool.ts     # Typed storage buffer & ping-pong helpers
    │   └── compute.ts        # Compute pipeline cache, bind groups, dispatch helpers
    ├── sim/
    │   ├── types.ts          # Config, BoundaryMode, AdvectionMode, ViewMode, RecipeOp, SimMetrics, validators
    │   ├── prng.ts           # Deterministic Mulberry32 PRNG
    │   ├── inflowMask.ts     # BFS outlet reachability mask for blocked-inflow compatibility
    │   ├── flowMapMath.ts    # Pure CPU reference math for Catmull-Rom, SL(2) Jacobian, round-trip distortion, tile closure
    │   ├── grid.ts           # MAC staggered grid + Multigrid level buffers + inflowMask (at simRes)
    │   ├── flowMap.ts        # LFM velocity ring buffer + decoupled inkRes bidirectional flow maps & local tile reinit
    │   ├── multigrid.ts      # Geometric Multigrid V-cycle & 256-thread MGPCG Poisson solver
    │   ├── metrics.ts        # GPU parallel reductions (divergence, energy, enstrophy, velocity/pressure NaNs)
    │   ├── engine.ts         # Top-level SimulationEngine stepping, locking & recipe controller
    │   ├── renderer.ts       # Canvas & offscreen COPY_SRC PNG renderer + debug colormaps (incl. Show Disp)
    │   ├── debugApi.ts       # window.__marbling automation & inspection interface
    │   └── shaders/          # Modular .wgsl compute & render shaders (imported via ?raw)
    ├── ui/
    │   ├── pane.ts           # Tweakpane control panel synced with engine state
    │   ├── toolbar.ts        # Floating canvas tool pill & keyboard shortcuts
    │   └── viewport.ts       # Responsive safe-area 1:1 tray camera (zoom/pan) & pointer input
    └── tests/                # Vitest unit tests + Playwright WebGPU integration suite
```

---

## Core Engineering Invariants

1. **Strict `src/sim/` vs. `src/ui/` decoupling:** All simulation state, stepping, recipes, presets, and metrics live in `src/sim/`. The UI (`src/ui/`) only reads state and calls engine methods so headless scripts and `window.__marbling` drive the exact same codepath.
2. **Storage buffers everywhere for simulation grids:** Do **not** rely on `float32-filterable` textures or `rgba32float` read-write storage textures. Use `storage` buffers (`array<f32>`, `array<vec2f>`, `array<vec4f>`) with explicit indexing and manual bilinear/bicubic interpolation in WGSL (staying within the default 8-storage-buffer-per-stage WebGPU limit). Only use `GPUTexture` for final canvas/PNG presentation.
3. **MAC staggered grid dimensions** (for a cell-centered grid of size `N × N`, power-of-two `N`):
   - Cell centers (`p`, `div`, `rhs`, `solid`, `vort`): `N × N`, cell `(i, j)` center is at `(i + 0.5, j + 0.5)` in grid units.
   - Decoupled ink & bidirectional flow maps (`dye`, `dyeInit`, `psi`, `phi`, `cellEpoch`): `M × M` at `inkRes` (default `1024`, selectable `64..2048`), owned by `FlowMapSystem` (`src/sim/flowMap.ts`). `psi` and `phi` store continuous normalized displacements `psi(x) - x` and `phi(x) - x` in `[0, 1]` tray units.
   - Horizontal velocity `u` (vertical faces): `(N + 1) × N`, face `(i, j)` sits at `(i, j + 0.5)`.
     - Under `Periodic` X: `u[N, j] == u[0, j]` (wrap index `i % N` for interior logic, keep `(N+1)` layout uniform across boundary modes so shaders stay unified).
     - Under `Walled` X: `u[0, j] = 0`, `u[N, j] = 0`.
   - Vertical velocity `v` (horizontal faces): `N × (N + 1)`, face `(i, j)` sits at `(i + 0.5, j)`.
     - Under `Periodic` Y: `v[i, N] == v[i, 0]`.
     - Under `Walled` Y: `v[i, 0] = 0`, `v[i, N] = 0`.
4. **Power-of-two `simRes` and `inkRes`:** Geometric Multigrid halves `N → N/2 → ... → 4`. Keep `simRes` in `{64, 128, 256, 512, 1024}` and decoupled `inkRes` in `{64, 128, 256, 512, 1024, 2048}` (tiled in `16 × 16` blocks for per-tile distortion reduction & local reinit).
5. **WGSL uniform alignment:** Always pad uniform structs to 16-byte boundaries (`vec4` / explicit `u32`/`f32` padding) and verify byte offsets match `ArrayBuffer` views in TypeScript.
6. **Zero silent GPU failures:** Every shader module is compiled through `gpu/context.ts` which logs `getCompilationInfo()` diagnostics, and pipelines/dispatches capture `pushErrorScope` + `uncapturederror` into `window.__marbling.getErrors()`.

---

## Commands

```bash
npm install                # Install dependencies (includes @tweakpane/core for TS types)
npm run dev                # Start Vite dev server (default http://localhost:5173)
npm run build              # TypeScript check + production Vite bundle
npm run typecheck          # tsc --noEmit
npm test                   # Fast Vitest unit tests (math, PRNG, Multigrid CPU ref, flow-map math, inflow mask, URL/CLI parsers)
npm run test:integration   # End-to-end headless WebGPU tests in Chrome via Playwright
npm run inspect -- ...     # Headless Playwright inspection CLI (metrics JSON + PNG captures)
```

### Headless Inspection CLI Examples

```bash
# Run a preset for 120 deterministic steps, assert invariants, and save PNG views
npm run inspect -- --preset swirl --simRes 256 --inkRes 1024 --steps 120 --views dye,displacement,vorticity,divergence --out ./debug-out

# Compare Rayleigh-Taylor sharpness under Covector/LFM vs Semi-Lagrangian
npm run inspect -- --preset rayleigh-taylor --simRes 64 --inkRes 256 --advection lfm --steps 120 --views dye,displacement,vorticity --out ./debug-out/lfm
npm run inspect -- --preset rayleigh-taylor --simRes 64 --inkRes 256 --advection semi-lagrangian --steps 120 --views dye,vorticity --out ./debug-out/sl

# Test walled vs periodic boundary divergence
npm run inspect -- --preset vortex-pair --bcX walled --bcY walled --simRes 256 --steps 60 --out ./debug-out

# Run a custom JSON recipe file (exported via window.__marbling.exportRecipe())
npm run inspect -- --recipe ./path/to/recipe.json --views dye,vorticity --out ./debug-out
```

---

## Browser Automation & Debug API (`window.__marbling`)

When the app is running in any browser (interactive or Playwright), `window.__marbling` exposes:

- **Lifecycle & determinism:**
  - `pause()`, `resume()`, `isPaused()`, `reset()`, `setSeed(seed: number)`
  - `await step(count?: number, dt?: number): Promise<SimMetrics>` — deterministic fixed-step advance, serialized against interactive rAF stepping, awaits GPU queue completion.
- **Configuration & actions:**
  - `getConfig()`, `setConfig(patch)` — validated before mutation, syncs with Tweakpane. Supports M2 fields: `inkRes`, `advectionMode` (`'lfm' | 'semi-lagrangian'`), `lfmWindow` (`1..16`), `reinitThreshold` (`> 0`), `localReinit` (`boolean`), `buoyancy`. Changing physics parameters (`damping`, `viscosity`, `buoyancy`, `wallSlip`, `advectionMode`, BCs, or shrinking `lfmWindow`) resets the LFM velocity window cleanly.
  - `loadPreset(name)` — `'swirl' | 'vortex-pair' | 'shear-jet' | 'channel-obstacle' | 'rayleigh-taylor'`.
  - `applyOp(op)` / `runRecipe(ops)` / `exportRecipe()`:
    - `stir` and `set-obstacle` accept an optional `project?: boolean` (defaults to `true`). When `false`, the op stamps velocity/solid cells without running `refreshInflowMask` or MGPCG pressure projection.
    - Coalesced interactive pointer bursts record non-final ops in a batch with `project: false` and the final op with default projection (`project` omitted), while `runRecipe(ops)` replays ops sequentially honoring each op's `project` flag so replayed state matches bit-for-bit (and automatically finalizes any dangling unprojected obstacle before stepping/exiting).
- **Inspection & capture:**
  - `await getMetrics(): Promise<SimMetrics>` — returns `{ step, simTime, simRes, inkRes, maxDivergence, maxCellDivergence, meanDivergence, maxSpeed, kineticEnergy, enstrophy, maxMapDistortion, inkReinitCount, lastReinitTiles, nanCount, fluidCells, lastStepMs, fps }`.
  - `await readField(field, rect?): Promise<number[]>` — raw values from `'u' | 'v' | 'p' | 'div' | 'vort' | 'solid'` (at `simRes`) or `'dye' | 'psi' | 'phi'` (at `inkRes`, plain `number[]` for clean Playwright serialization).
  - `setViewMode(mode)` — `'dye' | 'displacement' | 'velocity' | 'vorticity' | 'pressure' | 'divergence'`.
  - `await capturePNG(opts?: { viewMode?: ViewMode; tiled?: boolean; size?: number }): Promise<string>` — deterministic offscreen `COPY_SRC` render-target readback as PNG data URL.
  - `getErrors(): GpuDiagnosticError[]` — all captured WGSL compilation & WebGPU validation errors.
  - `getAdapterInfo(): GpuAdapterSummary` — adapter description, fallback flag, present mode, limits.

### URL Deep-Link Query Parameters

Open the app with query params to jump straight to a reproducible state:

- `?preset=swirl|vortex-pair|shear-jet|channel-obstacle|rayleigh-taylor`
- `&simRes=256` / `&inkRes=1024`
- `&advection=lfm|semi-lagrangian`
- `&lfmWindow=8` / `&reinitThreshold=0.5` / `&localReinit=1|0` / `&buoyancy=1.8`
- `&bcX=periodic|walled|inflow` / `&bcY=periodic|walled|inflow`
- `&seed=42`
- `&steps=100` (auto-runs `N` deterministic steps on load)
- `&view=dye|displacement|velocity|vorticity|pressure|divergence`
- `&paused=1`
- `&tiled=1`
- `&present=offscreen` (forces offscreen RGBA8 + 2D blit instead of WebGPU swapchain)

---

## Numerical Acceptance Targets (Milestones 1 & 2 — Verified)

- `errors.length === 0` (zero WGSL or WebGPU validation errors)
- `metrics.nanCount === 0` (detected via IEEE-754 exponent bitcast `>= 190u` across velocity, pressure, divergence, vorticity, and full `inkRes` dye/psi/phi so WGSL fast-math cannot elide `val != val`)
- `metrics.maxDivergence <= max(1e-4, simRes^2 * 1.5e-8 * max(1, maxSpeed))` — verified across all 5 presets (including `rayleigh-taylor` under Covector/LFM) at `64²` (`~7e-6` with LFM 2-iter polish) and `256²`.
- Smooth kinetic energy decay under viscosity (adaptive Red-Black SOR) / damping with no checkerboard pressure blowup, including thin gapped walls (preserved via finite-volume coarse face apertures) and completely sealed inflow channels (handled by `inflowMask` BFS reachability).
- Covector/LFM retains `> 2.5×` enstrophy and `> 3×` peak vorticity over Semi-Lagrangian on `vortex-pair`, and delivers `> 3×` sharper effective interface width (`2.19 px` vs `6.74 px`) and `> 2.4×` longer rolled-up interface perimeter on 120-step `rayleigh-taylor` while remaining stable through 300+ frames with `nanCount === 0`.
- Per-tile `localReinit` uses a two-layer reference (`dyeBase`/`phiBase` immutable for epoch `0`, `dyeInit`/`phi` mutable for local epochs `>= 1`), Eulerian `psi -> phi` distortion measurement (excluding `SOLID_EPOCH_BIT` obstacle corners so solid `(0, 0)` never bleeds into free-slip fluid), dual-threshold hysteresis seeding (`0.5×` threshold when triggered), and 9+1 race-free propagation passes (early-outing on quiet frames via `mapStats.hasDirty`). Calm epoch-0 tiles never join local reinits, reinitializing only active shear/eddy tiles (`1%–35%` of `256..4096` tiles on `rayleigh-taylor`, `vortex-pair`, `channel-obstacle`, and localized stirs at up to `256²/1024²`) while preserving calm displacement (`|psi| > 0`) and matching global-reinit sharpness with zero seam artifacts; the Diagnostics panel also reports live `Reinit Tiles` (`<count>/<total>`).

---

## Attribution & Paper Tracking

- Keep [`REFERENCES.md`](./REFERENCES.md) updated whenever adopting an algorithm or idea from Amanda Ghassaei's blog post or research papers, alongside inline comments in key solver modules.

---

## Environment & WebGPU Gotchas (Verified on Linux VM)

- **Headless Linux Chrome + SwiftShader swapchain quirk:** On headless Linux (Chrome 158) without a hardware Vulkan display, WebGPU compute shaders and offscreen `rgba8unorm` render passes work cleanly under `--enable-unsafe-webgpu --enable-unsafe-swiftshader --ignore-gpu-blocklist --no-sandbox`, **but** calling `canvas.getContext('webgpu').getCurrentTexture()` crashes the headless SwiftShader GPU process (`A valid external Instance reference no longer exists`). `GpuContext.init` therefore automatically switches to `presentMode: 'offscreen'` (offscreen `rgba8unorm` render target + 2D canvas blit) on software fallback adapters or when `?present=offscreen` is passed, while keeping zero-copy WebGPU swapchain on hardware GPUs.
- **SwiftShader SPIR-V inlining hang on unrolled RK4:** Unrolling 4 RK4 stages × separate value + finite-difference gradient calls inside a `while` loop generates ~40 inlined sampler call sites that stall SwiftShader's LLVM backend (>60s compile). Always use a `for (var st = 0u; st < 4u; st++)` loop + combined value-and-gradient helpers (`sample_u_and_grad` / `sample_v_and_grad` in `lfm_velocity.wgsl`, compiling in <200ms).
- **SwiftShader `workgroupBarrier()` overhead in heavy RK4 kernels:** Adding `var<workgroup>` + `workgroupBarrier()` inside a heavy 8×8 RK4 kernel forces SwiftShader to split lanes into coroutines and spill all RK4 locals, slowing execution ~2×. For threshold checks like LFM adaptive stretch reset (`||J||_F^2 > VEL_STRETCH_THRESHOLD`), issue a threshold-guarded `atomicMax(&ringMeta.maxFrob2Bits, bitcast<u32>(peakFrob2))` only when exceeded instead of a per-workgroup barrier reduction.
- **LFM velocity stretch reset, pre-viscosity projection & open-outflow backflow:**
  - Keep `project_sl2` (exact `det(J) = 1`) inside the RK4 loop without premature Frobenius clipping, guard per-stage RK4 ODE stability (`length(G) * h <= 2.0`), and reset the GPU-resident velocity ring (`ringMeta`) automatically whenever `activeLen >= lfmWindow` OR peak `||J||_F^2 > VEL_STRETCH_THRESHOLD` (`3.8`) so tight vortex cores stay accurate across `lfmWindow = 1..16` with zero CPU-GPU readback.
  - When `viscosity > 0` under LFM, project `m = u + grad(q)` to divergence-free `u*` *before* implicit viscous diffusion + Duhamel delta recording so wall/obstacle Laplacian stencils never diffuse the multi-step Bernoulli potential `grad(q)`.
  - On `inflow` axes, stop backward traces cleanly on both Dirichlet inflow (`pRaw <= 0`, exact fractional arrival time) and ambient outflow backflow (`pRaw >= N`, full-window damping so quiescent damping still zeroes boundary faces while preventing corner Jacobian runaway).
- **Unified continuous inflow displacement & local-epoch safety in `ink_flow_map.wgsl`:** Inflow-origin cells (`INFLOW_EPOCH_BIT = 0x80000000u`) always store physical backward displacement `d_psi = entry - pos` (never overloaded `(coord, 0)`), and `ink_advect_psi` also detects accumulated `pos + dNew <= 0` crossings (while `ink_advect_sl` blends across `[0, 0.5/inkRes)`), keeping periodic tangential seams, `Show Disp`, `readField('psi')`, and sub-half-cell inflow speeds (`u*dt < 0.5/inkRes`) exact and continuous even across locally-reinitialized `ep > 0` tiles. Solid ink cells are tagged with `SOLID_EPOCH_BIT = 0x40000000u` (`nextEpoch` wraps at `0x30000000`), and `ink_reconstruct_dye` preserves previous `dye_out[cid]` whenever a local-epoch (`ep > 0`) cell has zero matching corners so it can never pull stale `t = 0` `dyeInit` pixels.
- **LFM `f32` pressure-cancellation floor & split-projection polish:** Multi-step covector pullback `m = T^T u_0 = u + grad(q)` accumulates a $K$-step Bernoulli potential `|p| = O(K * N * U)` that creates a `~2e-4` `f32` cancellation floor on `u - grad(p)` regardless of CG iteration count. Using a 6-iter midpoint predictor + 2-iter residual polish pass on the final LFM projection (stashing primary `p` in `grid.vort` before recomputing `div`/`vort`) is faster than two full 10-iter solves and cuts `maxDivergence` ~30× (`~7e-6`).
- **Symmetry of MAC velocity gradients & inflow crossings in LFM:** Piecewise-bilinear derivatives are one-sided at exact MAC face coordinates (`tx = 0, ty = 0`), breaking mirror symmetry by `~0.17` near obstacles. Linearly interpolating centered node slopes (with mirror-symmetric wall ghost cells) makes gradients $C^0$-continuous and exact to `< 1e-5`. Likewise, inflow crossings must use exact fractional ray-plane crossing time and preserve the accumulated Jacobian `J` (without resetting `J = I`) to avoid a `C0` vorticity ridge along the inflow front $x = u t$.
- **Two-layer local tile reinit & race-free propagation:** Never read and `atomicOr` the same bit of `tileReinit` in-place across parallel workgroups, and never force calm epoch-0 tiles into transitive closure over a single mutable `dyeInit` (incompressible dipolar flow spans the entire tray and turns single-layer closure into a whole-tray flood fill). Keep immutable epoch-0 `dyeBase` + in-place `phiBase` separate from mutable local `dyeInit` + `phi`, measure Eulerian `psi -> phi` distortion (against `phiBase` for `ep == 0` and `phi` for `ep > 0`, masking `SOLID_EPOCH_BIT` corners so solid `(0, 0)` never bleeds into obstacle-adjacent fluid), seed hysteresis tiles (`> 0.5 * threshold`) in `seed_hysteresis_tiles` with `mapStats.hasDirty` early-out on quiet steps, and alternate bit 0 / bit 1 across `propagate_tile_reinit` dispatches so local reinit closure is 100% deterministic and mirror-symmetric across GPU schedules.
- **WGSL reserved words:** Avoid WGSL reserved identifiers such as `active`, `unorm`, `snorm`, `target`, `ref`, `filter`, `null` in shaders.
- **WGSL NaN checks:** Never rely on `val != val` in WGSL (compilers may assume finite floats and fold it to `false`); inspect IEEE-754 exponent bits via `((bitcast<u32>(val) >> 23u) & 0xffu) >= 190u`.
- **1D workgroup dispatch limit (65,535):** Use `@workgroup_size(256)` on 1D kernels (such as `cg_ops.wgsl` and `record_delta_u/v`) so even `2048 × 2048` grids dispatch at most 16,384 workgroups per dimension.
- **Uniform writes inside a single command encoder:** Never overwrite the same `UniformBuffer` multiple times within one `GPUCommandEncoder`; pre-allocate static per-level/per-parity/per-pass uniform buffers (as in `src/sim/multigrid.ts`, `viscosity`, and `src/sim/flowMap.ts`).
- **`layout: 'auto'` sparse bindings:** Entry points that omit unused `@binding(i)` drop those slots from `getBindGroupLayout(0)`. Pass `null` in unused array positions to `ComputeKernel.dispatch*` so binding indices match exactly.
- **`f32` MGPCG numerical stability & coarse fusion:** On singular all-Neumann/Periodic solves, the fused single-workgroup `@workgroup_size(4, 4)` `coarse_solve` kernel performs symmetric zero-mean projection + forward/reverse RBGS sweeps in shared memory (1 dispatch per V-cycle, eliminating constant pressure gauge drift), and CG guards `alpha`/`beta` against `sigma <= 0` and post-convergence roundoff (`rho <= rho0 * 1e-12`).
- **Tweakpane v4 TypeScript types:** `@tweakpane/core` must be installed in `devDependencies` so `Pane` resolves `addFolder` and `refresh` under `moduleResolution: "bundler"`. Also refresh only the diagnostics folder inside `syncing = true` so periodic diagnostic updates never clamp out-of-range URL/API parameters back onto the engine.
- **WGSL fast-trig / `f32` catastrophic cancellation:** WGSL only guarantees `cos`/`sin` within `2^-11` (`~5e-4`). Never write `1.0 - 2.0 * e1 * cos(s) + e1 * e1` or subtract singular `O(1/r) - O(1/r)` terms near `r = 0` — use the half-angle form `(1 - e1)^2 + 4 * e1 * sin^2(s/2)` and analytic Taylor/Laurent series near `r = 0` (as in `interact.wgsl` `periodic_row_vel` / `periodic_row_rem`).
- **WebGPU integration test parallelism:** `vitest.integration.config.ts` keeps `fileParallelism: false` locally because SwiftShader already saturates CPU cores via its internal threadpool (running 2 local Chromes slows both down ~2× and causes timing contention), while the reusable `.github/workflows/tests.yml` (called by `.github/workflows/ci.yml` on owner pull requests to `main` and `.github/workflows/deploy.yml` on pushes to `main`) runs `simulator`, `invariants`, `benchmarks`, and `flowMap` in parallel across a 4-job CI matrix.
