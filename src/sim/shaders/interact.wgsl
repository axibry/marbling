struct InteractParams {
  n: u32,
  bcX: u32,
  bcY: u32,
  mode: u32,
  x0: f32,
  y0: f32,
  x1: f32,
  y1: f32,
  radius: f32,
  strength: f32,
  fx: f32,
  fy: f32,
  r: f32,
  g: f32,
  b: f32,
  solidVal: f32,
};

@group(0) @binding(0) var<uniform> params: InteractParams;
@group(0) @binding(1) var<storage, read_write> u: array<f32>;
@group(0) @binding(2) var<storage, read_write> v: array<f32>;
@group(0) @binding(3) var<storage, read_write> dye: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> solid: array<f32>;

fn idx_cell(i: u32, j: u32, n: u32) -> u32 {
  return j * n + i;
}

fn idx_u(i: u32, j: u32, n: u32) -> u32 {
  return j * (n + 1u) + i;
}

fn idx_v(i: u32, j: u32, n: u32) -> u32 {
  return j * n + i;
}

fn shortest_delta(d: f32, periodic: bool) -> f32 {
  if (!periodic) {
    return d;
  }
  return d - round(d);
}

// Distance squared from point p in [0, 1]^2 to unwrapped segment (p0 -> p1), periodic-aware.
fn seg_dist_sq(p: vec2<f32>, p0: vec2<f32>, p1: vec2<f32>, perX: bool, perY: bool) -> f32 {
  let seg = p1 - p0;
  let mid = 0.5 * (p0 + p1);
  let pNear = mid + vec2<f32>(
    shortest_delta(p.x - mid.x, perX),
    shortest_delta(p.y - mid.y, perY),
  );
  let rel = pNear - p0;
  let len2 = dot(seg, seg);
  var t = 0.0;
  if (len2 > 1e-10) {
    t = clamp(dot(rel, seg) / len2, 0.0, 1.0);
  }
  let diff = rel - seg * t;
  return dot(diff, diff);
}

// Bindings: 0 (params), 1 (u), 4 (solid)
@compute @workgroup_size(8, 8)
fn stir_u(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n = params.n;
  let i = gid.x;
  let j = gid.y;
  if (i > n || j >= n) { return; }

  let pos = vec2<f32>(f32(i) / f32(n), (f32(j) + 0.5) / f32(n));
  let d2 = seg_dist_sq(pos, vec2<f32>(params.x0, params.y0), vec2<f32>(params.x1, params.y1), params.bcX == 0u, params.bcY == 0u);
  let r2 = max(params.radius * params.radius, 1e-6);
  let w = exp(-d2 / r2);
  if (w > 1e-4) {
    u[idx_u(i, j, n)] += params.fx * params.strength * w;
  }
}

// Bindings: 0 (params), 2 (v), 4 (solid)
@compute @workgroup_size(8, 8)
fn stir_v(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n = params.n;
  let i = gid.x;
  let j = gid.y;
  if (i >= n || j > n) { return; }

  let pos = vec2<f32>((f32(i) + 0.5) / f32(n), f32(j) / f32(n));
  let d2 = seg_dist_sq(pos, vec2<f32>(params.x0, params.y0), vec2<f32>(params.x1, params.y1), params.bcX == 0u, params.bcY == 0u);
  let r2 = max(params.radius * params.radius, 1e-6);
  let w = exp(-d2 / r2);
  if (w > 1e-4) {
    v[idx_v(i, j, n)] += params.fy * params.strength * w;
  }
}

fn one_hot_h0(slot: u32, thickness: f32) -> vec4<f32> {
  return vec4<f32>(
    select(0.0, thickness, slot == 0u),
    select(0.0, thickness, slot == 1u),
    select(0.0, thickness, slot == 2u),
    select(0.0, thickness, slot == 3u),
  );
}

fn one_hot_h1(slot: u32, thickness: f32) -> vec4<f32> {
  return vec4<f32>(
    select(0.0, thickness, slot == 4u),
    select(0.0, thickness, slot == 5u),
    select(0.0, thickness, slot == 6u),
    select(0.0, thickness, slot == 7u),
  );
}

// Bindings: 0 (params: n=inkRes, mode=simRes, r=pigmentIndex, strength=targetThickness), 3 (dye=packed 8-ch ink), 4 (solid)
@compute @workgroup_size(8, 8)
fn splat_dye(@builtin(global_invocation_id) gid: vec3<u32>) {
  let m = params.n;
  let i = gid.x;
  let j = gid.y;
  if (i >= m || j >= m) { return; }

  let pos = vec2<f32>((f32(i) + 0.5) / f32(m), (f32(j) + 0.5) / f32(m));
  let simN = max(params.mode, 1u);
  let sx = min(u32(floor(pos.x * f32(simN))), simN - 1u);
  let sy = min(u32(floor(pos.y * f32(simN))), simN - 1u);
  if (solid[idx_cell(sx, sy, simN)] > 0.5) { return; }

  let cid = idx_cell(i, j, m);
  let d2 = seg_dist_sq(
    pos,
    vec2<f32>(params.x0, params.y0),
    vec2<f32>(params.x1, params.y1),
    params.bcX == 0u,
    params.bcY == 0u,
  );
  let d = sqrt(d2);
  let edge = max(1.5 / f32(m), params.radius * 0.12);
  let mask = 1.0 - smoothstep(params.radius - edge, params.radius + edge, d);
  if (mask > 1e-4) {
    let b = cid * 2u;
    let slot = min(u32(max(params.r, 0.0) + 0.5), 7u);
    let thick = max(params.strength, 0.0);
    let t0 = one_hot_h0(slot, thick);
    let t1 = one_hot_h1(slot, thick);
    dye[b] = mix(dye[b], t0, mask);
    dye[b + 1u] = mix(dye[b + 1u], t1, mask);
  }
}

// Bindings: 0 (params), 4 (solid)
@compute @workgroup_size(8, 8)
fn paint_obstacle(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n = params.n;
  let i = gid.x;
  let j = gid.y;
  if (i >= n || j >= n) { return; }

  let pos = vec2<f32>((f32(i) + 0.5) / f32(n), (f32(j) + 0.5) / f32(n));
  let d2 = seg_dist_sq(
    pos,
    vec2<f32>(params.x0, params.y0),
    vec2<f32>(params.x1, params.y1),
    params.bcX == 0u,
    params.bcY == 0u,
  );
  if (d2 <= params.radius * params.radius) {
    solid[idx_cell(i, j, n)] = params.solidVal;
  }
}


// True Lamb-Oseen vortex velocity with nonzero circulation Gamma:
// u_theta(r) = (Gamma / (2*pi*r)) * (1 - exp(-r^2 / a^2))
fn lamb_oseen_vel(d: vec2<f32>, gamma: f32, a2: f32) -> vec2<f32> {
  let r2 = dot(d, d);
  let u = r2 / a2;
  let factor = select(
    (1.0 - exp(-u)) / r2,
    (1.0 - u * (0.5 - u * (0.16666667 - u * 0.04166667))) / a2,
    u < 0.05,
  );
  let coeff = (gamma / 6.28318530718) * factor;
  return vec2<f32>(-d.y * coeff, d.x * coeff);
}

// Closed-form velocity of an infinite 1D periodic row of point vortices spaced by 1 along x
// (Weiss & McWilliams 1991), using the cancellation-free half-angle denominator:
// 1 - 2*e1*cos(s) + e1^2 = (1 - e1)^2 + 4*e1*sin^2(s/2).
fn periodic_row_vel(dx: f32, dy: f32, gamma: f32) -> vec2<f32> {
  let pi2 = 6.28318530718;
  let t = pi2 * dy;
  let s = pi2 * dx;
  let at = abs(t);
  let e1 = exp(-at);
  let oneMinusE1 = select(
    1.0 - e1,
    at * (1.0 - at * (0.5 - at * (0.16666667 - at * 0.04166667))),
    at < 0.05,
  );
  let sh = sin(0.5 * s);
  let denom = max(oneMinusE1 * oneMinusE1 + 4.0 * e1 * sh * sh, 1e-12);
  let sgn = select(1.0, -1.0, t < 0.0);
  let ux = -0.5 * gamma * sgn * (oneMinusE1 * (1.0 + e1)) / denom;
  let uy = 0.5 * gamma * (2.0 * e1 * sin(s)) / denom;
  return vec2<f32>(ux, uy);
}

// Regular k=0 periodic remainder: periodic_row_vel(dx, dy) - point_vortex(dx, dy).
// Uses the 3-term Laurent expansion of pi*cot(pi*z) - 1/z for r < 0.10 (error < 1.2e-8)
// to eliminate O(1/r) - O(1/r) catastrophic cancellation under f32 / WGSL fast-trig.
fn periodic_row_rem(dx: f32, dy: f32, gamma: f32) -> vec2<f32> {
  let r2 = dx * dx + dy * dy;
  if (r2 < 0.01) {
    let dx2 = dx * dx;
    let dy2 = dy * dy;
    let z2r = dx2 - dy2;
    let z2i = 2.0 * dx * dy;
    let z3r = dx * z2r - dy * z2i;
    let z3i = dx * z2i + dy * z2r;
    let z5r = z3r * z2r - z3i * z2i;
    let z5i = z3r * z2i + z3i * z2r;
    let c1 = 0.5235987756; // pi / 6
    let c3 = 0.3445141853; // pi^3 / 90
    let c5 = 0.3238303543; // pi^5 / 945
    return vec2<f32>(
      -gamma * (c1 * dy + c3 * z3i + c5 * z5i),
      -gamma * (c1 * dx + c3 * z3r + c5 * z5r),
    );
  }
  let row0 = periodic_row_vel(dx, dy, gamma);
  let pt0 = vec2<f32>(-dy, dx) * (gamma / (6.28318530718 * r2));
  return row0 - pt0;
}

// Smooth Lamb-Oseen vortex velocity that respects per-axis periodicity without antipodal jump cuts.
fn vortex_vel(pos: vec2<f32>, center: vec2<f32>, gamma: f32, a2: f32, perX: bool, perY: bool) -> vec2<f32> {
  if (!perX && !perY) {
    return lamb_oseen_vel(pos - center, gamma, a2);
  }

  // If only Y is periodic, rotate coordinates 90 deg so periodic axis is X, then rotate back.
  if (!perX && perY) {
    let dx = shortest_delta(pos.y - center.y, true);
    let dy = -(pos.x - center.x);
    let d = vec2<f32>(dx, dy);
    let vRot = lamb_oseen_vel(d, gamma, a2) + periodic_row_rem(dx, dy, gamma);
    return vec2<f32>(-vRot.y, vRot.x);
  }

  let dx = shortest_delta(pos.x - center.x, true);
  let dy = select(pos.y - center.y, shortest_delta(pos.y - center.y, true), perY);
  let d = vec2<f32>(dx, dy);

  // Smooth Lamb-Oseen core + regular k=0 periodic remainder (cancels 1/r singularity analytically)
  var vel = lamb_oseen_vel(d, gamma, a2) + periodic_row_rem(dx, dy, gamma);

  // Doubly-periodic torus: sum image rows k = +-1, +-2, +-3 (truncation error < 1e-9 << f32 eps)
  if (perY) {
    vel += periodic_row_vel(dx, dy - 3.0, gamma);
    vel += periodic_row_vel(dx, dy - 2.0, gamma);
    vel += periodic_row_vel(dx, dy - 1.0, gamma);
    vel += periodic_row_vel(dx, dy + 1.0, gamma);
    vel += periodic_row_vel(dx, dy + 2.0, gamma);
    vel += periodic_row_vel(dx, dy + 3.0, gamma);
  }
  return vel;
}

// Preset initializer on solid mask (at simRes)
// mode 0 = swirl, 1 = vortex-pair, 2 = shear-jet, 3 = channel-obstacle, 4 = rayleigh-taylor
// Bindings: 0 (params: n=simRes), 4 (solid)
@compute @workgroup_size(8, 8)
fn init_preset_solid(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n = params.n;
  let i = gid.x;
  let j = gid.y;
  if (i >= n || j >= n) { return; }

  let cid = idx_cell(i, j, n);
  let x = (f32(i) + 0.5) / f32(n);
  let y = (f32(j) + 0.5) / f32(n);
  var isSolid = 0.0;
  if (params.mode == 3u) {
    let dx = x - 0.28;
    let dy = y - 0.50;
    if (dx * dx + dy * dy <= 0.075 * 0.075) {
      isSolid = 1.0;
    }
  }
  solid[cid] = isSolid;
}

// Preset initializer on decoupled high-res 8-channel ink thickness (at inkRes)
// mode 0 = swirl, 1 = vortex-pair, 2 = shear-jet, 3 = channel-obstacle, 4 = rayleigh-taylor, 5 = stone (bare bath)
// Bindings: 0 (params: n=inkRes), 3 (dye = packed 2*M*M vec4f)
@compute @workgroup_size(8, 8)
fn init_preset_dye(@builtin(global_invocation_id) gid: vec3<u32>) {
  let m = params.n;
  let i = gid.x;
  let j = gid.y;
  if (i >= m || j >= m) { return; }

  let cid = idx_cell(i, j, m);
  let b = cid * 2u;
  let x = (f32(i) + 0.5) / f32(m);
  let y = (f32(j) + 0.5) / f32(m);
  var h0 = vec4<f32>(0.0);
  var h1 = vec4<f32>(0.0);

  if (params.mode == 0u) {
    // Swirl: vibrant 5-pigment horizontal marbling stripes with subtle wave
    let wy = y + 0.025 * sin(x * 6.2831853 * 2.0 + params.strength);
    let slot = u32(floor(fract(wy) * 10.0)) % 5u;
    h0 = one_hot_h0(slot, 1.4);
    h1 = one_hot_h1(slot, 1.4);
  } else if (params.mode == 1u) {
    // Vortex-pair: crisp 8-band marbled canvas across 5 pigments
    let slot = u32(floor(y * 8.0)) % 5u;
    h0 = one_hot_h0(slot, 1.4);
    h1 = one_hot_h1(slot, 1.4);
  } else if (params.mode == 2u) {
    // Shear-jet (Jovian preview): alternating 4 atmospheric cloud bands
    let slot = u32(floor(y * 10.0)) % 4u;
    h0 = one_hot_h0(slot, 1.4);
  } else if (params.mode == 3u) {
    // Channel-obstacle: alternating pigment 0 (blue) / pigment 1 (amber) banded stream
    let band = step(0.5, fract(y * 8.0));
    h0 = vec4<f32>((1.0 - band) * 2.0, band * 2.0, 0.0, 0.0);
  } else if (params.mode == 4u) {
    // Rayleigh-Taylor benchmark: sharp heavy cobalt (slot 1, density=+1) over light amber (slot 0, density=-1)
    let pi2 = 6.28318530718;
    let yMid = 0.5 + 0.035 * cos(pi2 * x);
    let aa = 0.75 / f32(m);
    let t = smoothstep(-aa, aa, y - yMid);
    h0 = vec4<f32>(1.0 - t, t, 0.0, 0.0);
  }
  // mode 5u (stone) starts as bare bath (h0 = 0, h1 = 0) before analytic Stone drops are stamped

  dye[b] = h0;
  dye[b + 1u] = h1;
}

// Preset velocity initializer on u faces
// Bindings: 0 (params), 1 (u)
@compute @workgroup_size(8, 8)
fn init_preset_u(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n = params.n;
  let i = gid.x;
  let j = gid.y;
  if (i > n || j >= n) { return; }

  let x = f32(i) / f32(n);
  let y = (f32(j) + 0.5) / f32(n);
  let pi2 = 6.28318530718;
  var val = 0.0;

  if (params.mode == 0u) {
    // Taylor-Green-like smooth counter-rotating swirl
    val = 0.55 * sin(pi2 * x) * cos(pi2 * y);
  } else if (params.mode == 1u) {
    // Smooth periodic Lamb-Oseen vortex dipole (equal & opposite net circulation)
    let pos = vec2<f32>(x, y);
    let c1 = vec2<f32>(0.42, 0.30);
    let c2 = vec2<f32>(0.58, 0.30);
    let a2 = 0.045 * 0.045;
    let perX = params.bcX == 0u;
    let perY = params.bcY == 0u;
    // Left vortex positive (CCW), right vortex negative (CW) => mutual induction propels dipole upward (+y)
    let vel = vortex_vel(pos, c1, 0.35, a2, perX, perY) + vortex_vel(pos, c2, -0.35, a2, perX, perY);
    val = vel.x;
  } else if (params.mode == 2u) {
    // Alternating zonal shear jets
    val = 0.65 * sin(pi2 * 2.0 * y);
  } else if (params.mode == 3u) {
    // Uniform channel flow (inflowSpeed passed in fx)
    val = params.fx;
  }
  // mode 4 (rayleigh-taylor) starts at rest (val = 0.0)

  u[idx_u(i, j, n)] = val;
}

// Preset velocity initializer on v faces
// Bindings: 0 (params), 2 (v)
@compute @workgroup_size(8, 8)
fn init_preset_v(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n = params.n;
  let i = gid.x;
  let j = gid.y;
  if (i >= n || j > n) { return; }

  let x = (f32(i) + 0.5) / f32(n);
  let y = f32(j) / f32(n);
  let pi2 = 6.28318530718;
  var val = 0.0;

  if (params.mode == 0u) {
    val = -0.55 * cos(pi2 * x) * sin(pi2 * y);
  } else if (params.mode == 1u) {
    let pos = vec2<f32>(x, y);
    let c1 = vec2<f32>(0.42, 0.30);
    let c2 = vec2<f32>(0.58, 0.30);
    let a2 = 0.045 * 0.045;
    let perX = params.bcX == 0u;
    let perY = params.bcY == 0u;
    let vel = vortex_vel(pos, c1, 0.35, a2, perX, perY) + vortex_vel(pos, c2, -0.35, a2, perX, perY);
    val = vel.y;
  } else if (params.mode == 2u) {
    // Small sinusoidal perturbation to trigger Kelvin-Helmholtz roll-up
    val = 0.08 * sin(pi2 * 3.0 * x + params.strength) * sin(pi2 * y);
  } else if (params.mode == 3u) {
    // Tiny asymmetry behind cylinder to seed von Karman shedding
    let dx = x - 0.38;
    let dy = y - 0.50;
    val = 0.04 * exp(-(dx * dx + dy * dy) / (0.06 * 0.06));
  }
  // mode 4 (rayleigh-taylor) starts at rest (val = 0.0)

  v[idx_v(i, j, n)] = val;
}
