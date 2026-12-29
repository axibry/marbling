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

## Implemented in Milestone 4

### Doug L. James & Ethan James — *Mixwell: Sharp 2D Fluid Brushes for Progressive Physics-Based Mixing* (SIGGRAPH 2026)
- **Source:** James, D. L., & James, E. (2026). *Mixwell: Sharp 2D Fluid Brushes for Progressive Physics-Based Mixing*. ACM Trans. Graph. 45(4) (SIGGRAPH 2026 Best Paper); reference GLSL implementation [`dougjam/mixwell-2026`](https://github.com/dougjam/mixwell-2026) (MIT License).
- **Ideas adopted:**
  - Exact divergence-free 2D Stokes/potential-flow cylindrical-tine brush matrix $\mathbf{K}(\mathbf{v}; \varepsilon)$ with closed-form streamfunction $\psi(\mathbf{v}) = (\mathbf{v} \cdot \mathbf{d}^\perp)(1 - R/\sqrt{R^2 + \varepsilon^2})$ and $C^3$ septic-windowed compact-support cutoff for $C^2$-smooth zero-divergence pullback across periodic & walled (method-of-images) domains (`src/sim/combMath.ts`, `src/sim/shaders/combs.wgsl`).
  - Closed-form infinite-stroke matched 1D series (`mixwellRdLine1D` in `src/sim/combMath.ts`, `rd_line_1d` / `apply_comb_infinite_pass` in `src/sim/shaders/combs.wgsl`), CPU reference tine insertion/removal maps (`mixwellTineInsertionMap`/`mixwellTineRemovalMap` in `src/sim/combMath.ts`), adaptive RK2 finite-stroke & simultaneous multi-stroke polyline Reverse-Drift Functions (`apply_comb_mixwell_pass`), and composable progressive warping of the decoupled `inkRes` 8-channel ink buffer (`src/sim/combs.ts`, `src/sim/shaders/combs.wgsl`).
  - Three unified comb modes sharing one `CombPass`/`CombStroke` schema: `Analytic (Mixwell RDF)`, `Hybrid (RDF + Wake)` (divergence-free MAC wake impulse injection), and `Physical (Moving Tines)` (immersed-boundary cylindrical tines moving through the fluid solver).

### Robert Bridson, Jim Hourihan & Marcus Nordenstam — *Curl-Noise for Procedural Fluid Flow* (SIGGRAPH 2007)
- **Source:** Bridson, R., Hourihan, J., & Nordenstam, M. (2007). *Curl-Noise for Procedural Fluid Flow*. ACM Trans. Graph. 26(3) (SIGGRAPH 2007). *(Also used for the `Distortion (d)` air-puff mode in Amanda Ghassaei's Digital Marbling simulator.)*
- **Ideas adopted:**
  - Multi-octave gradient-noise corner streamfunction $\psi(x, y)$ with discrete MAC finite-difference curl $(u_{i,j}, v_{i,j}) = (\partial_y \psi, -\partial_x \psi)$ that telescopes identically to zero divergence across every fluid cell, periodic corner wrapping on periodic axes, smooth quintic wall/inlet taper on walled and Dirichlet-inflow edges, and solid-corner masking (`evalCurlNoisePotential`/`evalCurlNoiseVelocity` in `src/sim/combMath.ts`, `apply_curl_noise_u`/`apply_curl_noise_v` in `src/sim/shaders/combs.wgsl`).

### Amanda Ghassaei — *Vector Combing, Novel Patterns & Print Export* (2022)
- **Source:** [Digital Marbling blog post](https://blog.amandaghassaei.com/2022/10/25/digital-marbling/) (Oct 25, 2022).
- **Ideas adopted:**
  - SVG vector combing pattern importer (`src/sim/svgCombing.ts`): `<g>` layers as ordered simultaneous passes, `<line>`/`<polyline>`/`<polygon>`/`<path>` (discretized Béziers & elliptical arcs) preserving start→end stroke direction, `stroke-width` → tine diameter scaling (`Tine Width Scale`), `viewBox` + Y-flip mapping, nested SVG transforms, and per-pass/per-shape `data-mode`/`data-speed` attributes.
  - Eight traditional & modern built-in marbling pattern presets (`bouquet`, `bouquet2way`, `birdwing`, `birdwing2way`, `dovetail`, `chrysanthemum`, `spiked`, `brushed`) in `src/sim/combPatterns.ts`.
  - $2\times2$ seamless tiled preview, `Reset marbling`, GPU snapshot undo stack (`src/sim/history.ts`), replayable JSON recipe export/import, and High-DPI PNG export with injected `pHYs` DPI metadata (`src/sim/pngMetadata.ts`, `src/ui/export.ts`).

---

## Implemented in Milestone 5

### Geoffrey K. Vallis — *Atmospheric and Oceanic Fluid Dynamics* (2017) & Zonal-Mean Newtonian Jet Forcing
- **Source:** Vallis, G. K. (2017). *Atmospheric and Oceanic Fluid Dynamics* (2nd ed., Cambridge University Press); Kelvin–Helmholtz shear-band instability and planetary zonal-band forcing.
- **Ideas adopted:**
  - Zonal-mean Newtonian relaxation $\bar{u}_j \leftarrow \bar{u}_j + (1 - e^{-\gamma \Delta t})(U_{\text{jet}} \sin(2\pi k y_j) - \bar{u}_j)$ (`relaxZonalRow` in `src/sim/turbulenceMath.ts`, `apply_zonal_shear_u` in `src/sim/shaders/turbulence.wgsl`) that sustains multi-band counter-flowing planetary jets without artificially damping resolved Kelvin–Helmholtz eddies $u' = u - \bar{u}_j$ and preserves exact zero divergence on periodic-X domains.
  - Coupled with per-pigment Boussinesq buoyancy ($\mathbf{f}_b = \mathbf{g} \sum_k \rho_k h_k$) and soft Kubelka–Munk optical blending (`opticalMode: 'turbulent'`) in the `jovian-bands` workflow, while `rayleigh-taylor-plumes` isolates gravity-driven per-pigment buoyancy overturning with sharp marbling K–M optics (`src/sim/workflows.ts`).

### Christopher Batty & Robert Bridson — *Accurate Viscous Free Surfaces for Buckling, Coiling, and Rotating Liquids* (SCA 2008)
- **Source:** Batty, C., & Bridson, R. (2008). *Accurate Viscous Free Surfaces for Buckling, Coiling, and Rotating Liquids*. ACM SIGGRAPH / Eurographics Symposium on Computer Animation (SCA 2008).
- **Ideas adopted:**
  - Symmetric positive-definite variable-viscosity MAC discretization $\nabla \cdot (\nu(\mathbf{x}) \nabla \mathbf{u})$ using cell-centered normal conductances and 4-cell corner averages for tangential shear (`stepVariableViscosity2DRef` in `src/sim/turbulenceMath.ts`, `build_nu_field` / `diffuse_u_var` / `diffuse_v_var` in `src/sim/shaders/turbulence.wgsl`), enabling thickness-coupled rheology $\nu(\mathbf{x}) = \nu_0 + \nu_H \operatorname{clamp}(\sum_k w_k h_k, 0, 4)$ so thick paint layers resist shear more strongly than bare bath.

### Controlled Sub-Grid Pigment Diffusion & Analytical Obstacles (von Kármán Vortex Streets)
- **Source:** Standard finite-volume conservative heat equation discretization (explicit flux-form substeps + implicit Red-Black SOR with Gauss–Seidel warm-up/polish and single post-solve non-negativity projection) and NACA 4-digit closed-trailing-edge airfoil profiles (Abbott & von Doenhoff, *Theory of Wing Sections*).
- **Ideas adopted:**
  - Mass-conserving 8-channel sub-grid pigment diffusion $D \nabla^2 h_k$ with zero-flux Neumann wall/obstacle boundaries (`computeInkDiffusionPlan` / `stepInkDiffusion2DRef` in `src/sim/turbulenceMath.ts`, `ink_diffuse_explicit` / `ink_diffuse_rb` / `ink_clamp_nonneg` in `src/sim/shaders/turbulence.wgsl`) transitioning smoothly between crisp immiscible marbling ($D = 0$) and soft atmospheric Jovian cloud blending ($D > 0$).
  - Interactive draggable parametric analytical SDF obstacles (cylinder, ellipse, NACA airfoil with live aspect/angle controls and 1-connected/unsealed topology enforcement) plus ambient inflow/outflow wind for live von Kármán vortex shedding (`src/sim/obstacles.ts`, `src/sim/engine.ts`, `src/ui/viewport.ts`, `src/sim/workflows.ts`).

### S. Dong, G. E. Karniadakis & C. Chryssostomidis — *Energy-Stable Open Outflow Boundary Condition* (JCP 2014) & Discrete MAC Weber Gauge
- **Source:** Dong, S., Karniadakis, G. E., & Chryssostomidis, C. (2014). *A robust and accurate outflow boundary condition for incompressible flow simulations on severely-truncated unbounded domains*. Journal of Computational Physics, 261, 83–105; Weber's covector gauge $\mathbf{m} = \mathbf{u} - \nabla \varphi$ (Nabizadeh et al., SIGGRAPH 2022).
- **Ideas adopted:**
  - Exact discrete MAC Weber-gauge boundary extraction (`lfm_compute_outflow_sl` + `lfm_build_outflow_gauge` in `src/sim/shaders/lfm_velocity.wgsl`, CPU reference `buildOutflowWeberGauge` in `src/sim/flowMapMath.ts`) integrating tangential increments $(m_t - v_{\text{SL}})$ along open outflow edges (with periodic loop closure, cyclic arc handling on obstructed periodic exits, and shared corner anchoring on double-outflow domains; `diagnoseDomainTopology` in `src/sim/obstacles.ts` enforces a single connected open outflow arc so 1D boundary integration is exact on every admissible domain) and feeding `p_out` into `compute_div_rhs` / `project_u` / `project_v` (`src/sim/shaders/divergence_project.wgsl`) so Covector/LFM projection cancels $-\nabla \varphi$ and enforces physical ambient pressure without spurious exit boundary layers.
  - Energy-stable open-boundary backflow pressure $p_{\text{DK}} = -\frac{1}{2}(N \Delta t)|\mathbf{u}|^2 \Theta_0(\mathbf{u}\cdot\mathbf{n})$ (in discrete MAC grid pressure units, full $\beta = 1.0$, overflow-guarded and 5-point binomial filtered `[1, 4, 6, 4, 1]/16` to eliminate high-wavenumber Nyquist ringing) combined with resolution-independent exterior ambient decay on backflow characteristics (`src/sim/shaders/lfm_velocity.wgsl`, `src/sim/shaders/advect.wgsl`) to prevent exiting von Kármán vortices from igniting reverse backflow jets.

---

## Implemented in Milestone 6

### Cyril Soler & Sébastien Truchet — *Smith–Truchet Dual-Arc Tilings* (1704 / 1987)
- **Source:** Truchet, S. (1704). *Mémoire sur les combinaisons*; Smith, C. S. (1987). *The tiling patterns of Sébastien Truchet and the topology of structural hierarchy*. Leonardo 20(4), 373–385.
- **Ideas adopted:**
  - Balanced 4×4 periodic Smith–Truchet quarter-circle arc combing preset (`truchet`) and 120° regular honeycomb lattice (`hexagonal`) compiled cleanly into multi-pass direction-preserving Mixwell cylindrical-tine `CombPass` strokes (`src/sim/combPatterns.ts`).

### Henri Poincaré — *Poincaré Disk Hyperbolic Geodesics*
- **Source:** Standard conformal Poincaré disk model of the hyperbolic plane $\mathbb{H}^2$, where geodesics are orthogonal Euclidean circle arcs intersecting the disk boundary at right angles.
- **Ideas adopted:**
  - Exact orthogonal circular arc helper (`poincareGeodesicArc` in `src/sim/combPatterns.ts`) generating a 7-fold rotationally symmetric `hyperbolic` combing tiling preset (`src/sim/combPatterns.ts`).

### Direct Velocity Brushes & Image-Encoded Vector Fields
- **Source:** Real-time flow-map RG vector encoding (`u = 2R - 1, v = 2G - 1`, alpha-premultiplied box downsampling) and Bridson et al. (SIGGRAPH 2007) luminance streamfunction curl $(\partial_y L, -\partial_x L)$.
- **Ideas adopted:**
  - Smooth singularity-free $C^\infty$ direct velocity brushes (`directional`, `vortex-cw`, `vortex-ccw`, plus midpoint-centered divergence-free 4-lobe starburst streamfunction curl $\psi(\mathbf{x}) = 1.5\,dx\,dy\,(dx^2 - dy^2)e^{-(dx^2+dy^2)}$ for `radial-out`/`radial-in`), analytic preset velocity fields (`vortex-lattice`, `swirl-ring`, `radial-burst`), and arbitrary 2D image-to-velocity-field decoding injected through the MAC MGPCG projection pipeline (`src/sim/velocityField.ts`, `src/sim/shaders/velocity_field.wgsl`).

### Non-Destructive Procedural Operation Timeline & Offline Tiled Print Export
- **Source:** Non-destructive parametric DAG/stack replay workflows (common in procedural graphics and digital paint tools) and viewport-tiled WebGPU offscreen rendering.
- **Ideas adopted:**
  - Pure operation timeline model over the canonical `RecipeOp[]` log with locked setup prefix, coalesced `stir`/`velocity-brush` row collapsing, inline parameter editing, mute/unmute, reorder, delete, and auto-pausing scrub playback backed by single-step `'timeline'` undo (`src/sim/timeline.ts`, `src/ui/timeline.ts`, `src/sim/history.ts`).
  - Gap-free top-to-bottom `uvRect`-transformed tiled offscreen print export (`2K–8K`, reusable per-dimension GPU readback cache, optional higher-`inkRes` recipe replay with lossless live session restore, and embedded `pHYs` DPI metadata) (`src/sim/offlineExport.ts`, `src/sim/renderer.ts`, `src/sim/shaders/render.wgsl`).
  - Visual thin-film Kubelka–Munk pigment palette dock rendering live paper-to-masstone gradient wells (`h = 0.25, 0.75, 1.8`) with zero-history live uniform preview and 5 curated palettes (`src/sim/kubelkaMunk.ts`, `src/ui/paletteDock.ts`).


