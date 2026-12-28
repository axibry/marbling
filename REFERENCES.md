# References & Attribution

A running log of papers, blog posts, and algorithms informing this digital marbling simulator, mapped to the modules that implement them.

---

## Implemented in Milestone 1

### Amanda Ghassaei — *Digital Marbling* (2022) & `gpu-io`
- **Source:** [Digital Marbling blog post](https://blog.amandaghassaei.com/2022/10/25/digital-marbling/) (Oct 25, 2022); [`amandaghassaei/gpu-io`](https://github.com/amandaghassaei/gpu-io)
- **Ideas adopted:**
  - Overall simulator structure: real-time GPU 2D fluid solver with interactive stirring, tunable `Damping Factor`, seamless periodic tiling + $2\times2$ tiled preview (`src/sim/shaders/render.wgsl`, `src/sim/engine.ts`).
  - Solver debug visualization toggles (`Show Velocity`, plus expanded `Vorticity`, `Pressure`, `Divergence` views in `src/sim/shaders/render.wgsl`).
  - Ping-pong GPU buffer ergonomics inspired by `gpu-io`'s `GPULayer`/`GPUProgram` pattern, reimplemented natively over WebGPU storage buffers (`src/gpu/bufferPool.ts`, `src/gpu/compute.ts`).

### Jos Stam — *Stable Fluids* (SIGGRAPH 1999)
- **Source:** Stam, J. (1999). *Stable Fluids*. Proceedings of SIGGRAPH 99, 121–128.
- **Ideas adopted:**
  - Unconditionally stable semi-Lagrangian advection + implicit diffusion + pressure projection baseline (`src/sim/shaders/advect.wgsl`, `src/sim/shaders/advect_dye.wgsl`, `src/sim/shaders/viscosity.wgsl`). Kept as an A/B comparison baseline when Milestone 2 introduces Covector / Leapfrog Flow Maps.

### Robert Bridson — *Fluid Simulation for Computer Graphics* (2008 / 2015) & Geometric Multigrid-Preconditioned CG
- **Source:** Bridson, R. *Fluid Simulation for Computer Graphics* (2nd ed., 2015); McAdams, Sifakis & Teran (2010), *A Parallel Multigrid Poisson Solver for Fluids Simulation on Large Grids* (SCA 2010).
- **Ideas adopted:**
  - 2D **MAC staggered grid** layout (`u` on vertical faces, `v` on horizontal faces, `p`/`div`/`solid` at cell centers) in `src/sim/grid.ts`, `src/sim/shaders/mac_bc.wgsl`, and `src/sim/shaders/divergence_project.wgsl` to avoid collocated pressure checkerboarding and cleanly enforce solid obstacle boundaries.
  - Symmetric **Geometric Multigrid V-cycle** (Red-Black / Black-Red Gauss-Seidel smoothing + cell-centered bilinear prolongation $P$ + exact algebraic transpose restriction $R = P^T$) used as a preconditioner inside **GPU-resident MGPCG** (`src/sim/multigrid.ts`, `src/sim/shaders/multigrid.wgsl`, `src/sim/shaders/cg_ops.wgsl`).

### Jeffrey B. Weiss & James C. McWilliams — Periodic 2D Point-Vortex Lattice (1991)
- **Source:** Weiss, J. B., & McWilliams, J. C. (1991). *Nonergodicity of point vortices*. Physics of Fluids A, 3(5), 835–844.
- **Ideas adopted:**
  - Closed-form periodic 1D vortex-row summation (exponential form) with Lamb–Oseen core regularization (`periodic_row_vel` / `vortex_vel` in `src/sim/shaders/interact.wgsl`) for the `vortex-pair` dipole preset, avoiding antipodal velocity discontinuities on periodic domains.

---

## Implemented in Milestone 2

### Ziyin Qu, Xinxin Zhang, Ming Gao, Chenfanfu Jiang & Baoquan Chen — *BiMocq2* (SIGGRAPH 2019)
- **Source:** Qu, Z., Zhang, X., Gao, M., Jiang, C., & Chen, B. (2019). *Efficient and Conservative Fluids Using Bidirectional Mapping*. ACM Trans. Graph. 38(4) (SIGGRAPH 2019). *(Also the bidirectional flow-map approach Amanda Ghassaei used in her 2022 Digital Marbling post.)*
- **Ideas adopted:**
  - Decoupled high-resolution (`inkRes`, default `1024×1024`, selectable `64–2048`) bidirectional ink displacement maps `d_psi(x) = psi(x) - x` and `d_phi(x) = phi(x) - x` stored in normalized `[0, 1]` tray coordinates so periodic seams stay continuous (`src/sim/shaders/ink_flow_map.wgsl`, `src/sim/flowMap.ts`).
  - Clamped Catmull-Rom bicubic interpolation (`catmull_weights`, guarded by solid masks and tile epochs so obstacles and seams never bleed or overshoot) + GPU parallel distortion reduction measuring $\max \|\psi(\phi(\mathbf{x})) - \mathbf{x}\|$ in sim-grid cells (`src/sim/shaders/ink_reinit.wgsl`).
  - `Show Disp` (`viewMode: 'displacement'`) cyclic directional + Lagrangian pullback grid visualization (`src/sim/shaders/render.wgsl`).

### Mohammad Sina Nabizadeh, Stephanie Wang, Ravi Ramamoorthi & Albert Chern — *Covector Fluids* (SIGGRAPH 2022)
- **Source:** Nabizadeh, M. S., Wang, S., Ramamoorthi, R., & Chern, A. (2022). *Covector Fluids*. ACM Trans. Graph. 41(4) (SIGGRAPH 2022).
- **Ideas adopted:**
  - Impulse / covector pullback $\mathbf{m} = \mathcal{T}^T \mathbf{u}_0(\Psi)$ preserving Kelvin's circulation theorem, coupled with Duhamel impulse accumulation (`duRing`/`dvRing`) for Boussinesq buoyancy and implicit viscosity (`src/sim/shaders/lfm_velocity.wgsl`, `src/sim/flowMap.ts`).
  - Trace-free velocity gradient projection + smooth $SL(2)$ polar-rotation Jacobian regularization (`safe_jacobian`) and continuous fractional ray-plane inflow pullback so inviscid Rayleigh–Taylor shear layers and inflow fronts remain stable and smooth.

### Yuchen Sun, Junwei Li, Ruoyao Wang, Shiying Wang, Ziyin Li, Bart G. van Bloemen Waanders & Bo Zhu — *Leapfrog Flow Maps (LFM)* (SIGGRAPH 2025)
- **Source:** Sun, Y., Li, J., Wang, R., Wang, S., Li, Z., van Bloemen Waanders, B. G., & Zhu, B. (2025). *Leapfrog Flow Maps for Real-Time Fluid Simulation*. ACM Trans. Graph. 44(4) (SIGGRAPH 2025).
- **Ideas adopted:**
  - GPU velocity ring buffer (`uRing`/`vRing`, configurable `lfmWindow` in `1..16`, default `8`) storing divergence-free leapfrog midpoint velocities $\mathbf{u}^{k+1/2}$, with direct backward RK4 characteristic + Jacobian marching through the ring buffer (`src/sim/flowMap.ts`, `src/sim/shaders/lfm_velocity.wgsl`, `src/sim/engine.ts`).
  - Split-projection 2-iteration MGPCG polish pass on the final LFM projection to eliminate `f32` pressure-gradient cancellation from multi-step covector potentials (`src/sim/engine.ts`).

### Fumiya Narita & Ryoichi Ando — *Tiled Characteristic Maps* (SCA 2022)
- **Source:** Narita, F., & Ando, R. (2022). *Tiled Characteristic Maps for Tracking Detailed Liquid Surfaces*. Computer Graphics Forum 41(8) (SCA 2022).
- **Ideas adopted:**
  - Per-`16×16`-tile local reinitialization (`localReinit`) with race-free alternating-bit transitive dependency closure (`propagate_tile_reinit`) + epoch tracking (`cellEpoch`/`tileEpoch`) and automatic global promotion fallback when closure exceeds half the domain (`src/sim/shaders/ink_reinit.wgsl`, `src/sim/flowMap.ts`).

---

## Implemented in Milestone 3

### Aubrey Jaffer & Shufang Lu et al. — *Dropping Paint* & *Mathematical Marbling* (2012)
- **Source:** Jaffer, A. ([Dropping Paint](https://people.csail.mit.edu/jaffer/Marbling/Dropping-Paint)); Lu, S., Jaffer, A., Jin, X., Zhao, H., & Mao, X. (2012). *Mathematical Marbling*. IEEE Computer Graphics and Applications 32(6), 26–35.
- **Ideas adopted:**
  - Exact area-preserving radial pullback $\mathbf{p}' = \mathbf{c} + (\mathbf{p} - \mathbf{c})\sqrt{1 - r^2 / \|\mathbf{p} - \mathbf{c}\|^2}$, extended via symmetric Strang splitting with closed-form periodic / walled Neumann image-source remainders (`src/sim/dropMath.ts`, `apply_analytic_drops` in `src/sim/shaders/drops.wgsl`) for zero-blur multi-drop "Stone" base generation (`preset: 'stone'`, `generate-stone`) and concentric alternating pigment + clear surfactant **Suminagashi** rings (`suminagashi`).

### Duowen Chen, Ziyin Li, Tianyu Zhang, Junwei He, Jingyu Zhou, Bart G. van Bloemen Waanders & Bo Zhu — *Fluid Simulation on Compressible Flow Maps* (SIGGRAPH 2025)
- **Source:** Chen, D., Li, Z., Zhang, T., He, J., Zhou, J., van Bloemen Waanders, B. G., & Zhu, B. (2025). *Fluid Simulation on Compressible Flow Maps*. ACM Trans. Graph. 44(4) (SIGGRAPH 2025).
- **Ideas adopted:**
  - Conservative scalar/thickness transport along compressible characteristics $h(\mathbf{x}, \tau) = h_0(\Psi(\mathbf{x})) \exp(-\int_0^\tau \nabla \cdot \mathbf{u}\,dt) + \int_0^\tau \exp(-\int_t^\tau \nabla \cdot \mathbf{u}\,ds)\,s_1(\mathbf{x}(t)) h_{\text{src}}\,dt$, coupled with GPU-resident divergent-Poisson drop projection $\nabla \cdot \mathbf{u}_{\text{drop}} = s_1 - c_1$ solved via MGPCG (`src/sim/drops.ts`, `src/sim/shaders/drops.wgsl`), yielding visible finite-tray contraction, thickness deepening, and `< 1%` total pigment volume conservation across 50+ drops.
  - Surface-pressure spreading resistance $\Pi(H) = k_{\Pi} H_{\text{eff}}$ counterbalanced by per-pigment and per-drop surfactant (ox-gall) strength, evaluated directly on GPU from `mapStats` total volume and local radial thickness sampling (`measure_local_thickness` in `src/sim/shaders/drops.wgsl`).

### Paul Kubelka & Franz Munk — *Analytical Thin-Film Kubelka–Munk Optics* (1931 / 1948)
- **Source:** Kubelka, P., & Munk, F. (1931). *Ein Beitrag zur Optik der Farbanstriche*. Zeitschrift für Technische Physik 12, 593–601; Kubelka, P. (1948). *New Contributions to the Optics of Intensely Light-Scattering Materials. Part I*. J. Opt. Soc. Am. 38(5), 448–457.
- **Ideas adopted:**
  - Overflow-free exact thin-film reflectance $R(K h, S h, R_g)$ formulated purely in terms of $e^{-b}$ and $e^{-2b}$ over an 8-channel pigment thickness buffer (`2 × vec4f` at `inkRes`), seamlessly spanning transparent Beer–Lambert glazing (`opacity = 0` suminagashi ink), opaque high-scattering marbling paint (thin pastel over paper -> rich deep masstone when contracted), non-muddy subtractive pigment mixing, live recoloring without re-simulating, and live switching between `Marbling (Sharp K–M)`, `Turbulent (Soft Optical K–M)` (5-tap subpixel optical-depth integration), and `Thickness Heatmap` (`src/sim/kubelkaMunk.ts`, `src/sim/shaders/render.wgsl`, `src/sim/renderer.ts`).

---

## Planned for Upcoming Milestones

### Milestone 4 — Combing, Curl Noise & SVG Patterns
- **Mixwell:** James, D. L., & James, E. (2026). *Mixwell: Sharp 2D Fluid Brushes for Progressive Physics-Based Mixing*. ACM Trans. Graph. 45(4) (SIGGRAPH 2026 Best Paper). *(Potential-flow cylindrical tine brushes and composable Reverse-Drift Functions for zero-blur combing.)*
- **Curl Noise:** Bridson, R., Hourihan, J., & Nordenstam, M. (2007). *Curl-Noise for Procedural Fluid Flow*. ACM Trans. Graph. (SIGGRAPH 2007). *(Divergence-free procedural air distortion, as used in Amanda's marbling prototype.)*
- **Amanda Ghassaei — Vector Combing & Novel Patterns (2022):** SVG layer-per-pass + `stroke-width`-to-tine-diameter format; two-way bouquet, two-way birdwing, dovetail, spiked, and dense-tine brushed styles.
