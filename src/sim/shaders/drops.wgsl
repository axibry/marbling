// Milestone 3: Analytic Jaffer drops (Strang-split finite-tray contraction) &
// Physics-driven divergent-Poisson ink drops (Compressible Flow Maps conservative thickness transport).
// References:
// - Jaffer, A., "Dropping Paint"; Lu, Jaffer et al. (IEEE CG&A 2012), "Mathematical Marbling"
// - Chen et al. (SIGGRAPH 2025), "Fluid Simulation on Compressible Flow Maps"

const PI: f32 = 3.14159265359;
const TWO_PI: f32 = 6.28318530718;
const E_2PI: f32 = 0.0018674427317079888;   // exp(-2 * pi)
const E_4PI: f32 = 3.487342356229622e-6;    // exp(-4 * pi)
const C1: f32 = 0.5235987756;   // pi / 6
const C3: f32 = 0.3445141853;   // pi^3 / 90
const C5: f32 = 0.3238303543;   // pi^5 / 945
const MAX_BATCH_DROPS: u32 = 64u;

struct DropItem {
  cx: f32,
  cy: f32,
  radius: f32,
  thickness: f32,
  pigment: i32, // 0..7 or -1 for clear surfactant drop
  pad0: u32,
  pad1: u32,
  pad2: u32,
};

struct AnalyticBatchParams {
  inkRes: u32,
  simRes: u32,
  bcX: u32,
  bcY: u32,
  count: u32,
  rowOffset: u32,
  pad1: u32,
  pad2: u32,
  drops: array<DropItem, 64>,
};

struct PhysicsDropParams {
  simRes: u32,
  inkRes: u32,
  bcX: u32,
  bcY: u32,
  pigment: i32,
  numGroupsSim: u32,
  isClosed: u32,
  pad0: u32,
  cx: f32,
  cy: f32,
  nominalRadius: f32,
  nominalThickness: f32,
  surfacePressure: f32,
  surfactant: f32,
  maxArea: f32,
  pad1: f32,
};

struct DropNormState {
  effRadius: f32,
  effThickness: f32,
  effArea: f32,
  tauTotal: f32,
  hSrc: f32,
  invSumRaw: f32,
  cUniform: f32,
  localH: f32,
};

struct MapStatsRo {
  maxDistBits: u32,
  reinitCount: u32,
  lastReinitTiles: u32,
  forceGlobal: u32,
  inkNanCount: u32,
  hasDirty: u32,
  totalVolBits: u32,
  pad2: u32,
};

struct Ink8 {
  h0: vec4<f32>,
  h1: vec4<f32>,
};

@group(0) @binding(0) var<uniform> batchParams: AnalyticBatchParams;
@group(0) @binding(1) var<storage, read> ink_in: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> ink_out: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> solid: array<f32>;
@group(0) @binding(4) var<storage, read_write> dropField: array<vec2<f32>>; // .x = source s_1, .y = div(u_drop)
@group(0) @binding(5) var<storage, read_write> rhsOrP: array<f32>;          // rhs_out or p_in
@group(0) @binding(6) var<storage, read_write> u_drop: array<f32>;
@group(0) @binding(7) var<storage, read_write> v_drop: array<f32>;
@group(0) @binding(8) var<storage, read> mapStats: MapStatsRo;
@group(0) @binding(9) var<storage, read_write> dropNorm: DropNormState;
@group(0) @binding(10) var<storage, read_write> partials: array<vec2<f32>>;
@group(0) @binding(11) var<uniform> physParams: PhysicsDropParams;

var<workgroup> wg_sumA: array<f32, 256>;
var<workgroup> wg_sumB: array<f32, 256>;

fn wrap_f(x: f32, n: f32) -> f32 {
  return x - floor(x / n) * n;
}

fn wrap_i(i: i32, n: i32) -> u32 {
  let m = i % n;
  return u32(select(m, m + n, m < 0));
}

fn resolve_i(i: i32, n: u32, periodic: bool) -> u32 {
  if (periodic) {
    return wrap_i(i, i32(n));
  }
  return u32(clamp(i, 0, i32(n) - 1));
}

fn shortest_delta(d: f32, periodic: bool) -> f32 {
  return select(d, d - round(d), periodic);
}

fn idx_cell(i: u32, j: u32, n: u32) -> u32 {
  return j * n + i;
}

fn idx_u(i: u32, j: u32, n: u32) -> u32 {
  return j * (n + 1u) + i;
}

fn idx_v(i: u32, j: u32, n: u32) -> u32 {
  return j * n + i;
}

fn one_hot_ink(slot: i32, thickness: f32) -> Ink8 {
  if (slot < 0 || thickness <= 0.0) {
    return Ink8(vec4<f32>(0.0), vec4<f32>(0.0));
  }
  let s = u32(slot);
  return Ink8(
    vec4<f32>(
      select(0.0, thickness, s == 0u),
      select(0.0, thickness, s == 1u),
      select(0.0, thickness, s == 2u),
      select(0.0, thickness, s == 3u),
    ),
    vec4<f32>(
      select(0.0, thickness, s == 4u),
      select(0.0, thickness, s == 5u),
      select(0.0, thickness, s == 6u),
      select(0.0, thickness, s == 7u),
    ),
  );
}

fn read_ink_in(cid: u32) -> Ink8 {
  let b = cid * 2u;
  return Ink8(ink_in[b], ink_in[b + 1u]);
}

fn write_ink_out(cid: u32, v: Ink8) {
  let b = cid * 2u;
  ink_out[b] = max(vec4<f32>(0.0), v.h0);
  ink_out[b + 1u] = max(vec4<f32>(0.0), v.h1);
}

fn catmull_weights(t: f32) -> vec4<f32> {
  let t2 = t * t;
  let t3 = t2 * t;
  return vec4<f32>(
    -0.5 * t + t2 - 0.5 * t3,
    1.0 - 2.5 * t2 + 1.5 * t3,
    0.5 * t + 2.0 * t2 - 1.5 * t3,
    -0.5 * t2 + 0.5 * t3,
  );
}

fn is_solid_tray(u: f32, v: f32, simN: u32, bcX: u32, bcY: u32) -> bool {
  let nf = f32(simN);
  let gx = select(clamp(u * nf, 0.0, nf - 1e-4), wrap_f(u * nf, nf), bcX == 0u);
  let gy = select(clamp(v * nf, 0.0, nf - 1e-4), wrap_f(v * nf, nf), bcY == 0u);
  let cx = min(u32(max(floor(gx), 0.0)), simN - 1u);
  let cy = min(u32(max(floor(gy), 0.0)), simN - 1u);
  return solid[idx_cell(cx, cy, simN)] > 0.5;
}

fn is_solid_ink(i: u32, j: u32, m: u32, simN: u32, bcX: u32, bcY: u32) -> bool {
  let mf = f32(m);
  return is_solid_tray((f32(i) + 0.5) / mf, (f32(j) + 0.5) / mf, simN, bcX, bcY);
}

fn sample_ink_catmull(
  pos: vec2<f32>,
  m: u32,
  simN: u32,
  bcX: u32,
  bcY: u32,
  fallbackCid: u32,
) -> Ink8 {
  let mf = f32(m);
  let perX = bcX == 0u;
  let perY = bcY == 0u;
  let fx = select(clamp(pos.x * mf - 0.5, 0.0, mf - 1.0), wrap_f(pos.x * mf - 0.5, mf), perX);
  let fy = select(clamp(pos.y * mf - 0.5, 0.0, mf - 1.0), wrap_f(pos.y * mf - 0.5, mf), perY);
  let i0 = i32(select(min(floor(fx), mf - 2.0), floor(fx), perX));
  let j0 = i32(select(min(floor(fy), mf - 2.0), floor(fy), perY));
  let tx = fx - f32(i0);
  let ty = fy - f32(j0);

  var ix: array<u32, 4>;
  var iy: array<u32, 4>;
  var canBicubic = true;
  for (var a = 0; a < 4; a++) {
    ix[a] = resolve_i(i0 + a - 1, m, perX);
    iy[a] = resolve_i(j0 + a - 1, m, perY);
  }
  for (var b = 0; b < 4; b++) {
    for (var a = 0; a < 4; a++) {
      if (is_solid_ink(ix[a], iy[b], m, simN, bcX, bcY)) {
        canBicubic = false;
      }
    }
  }

  let id00 = idx_cell(ix[1], iy[1], m);
  let id10 = idx_cell(ix[2], iy[1], m);
  let id01 = idx_cell(ix[1], iy[2], m);
  let id11 = idx_cell(ix[2], iy[2], m);

  if (canBicubic) {
    let wx = catmull_weights(tx);
    let wy = catmull_weights(ty);
    let c00 = read_ink_in(id00);
    let c10 = read_ink_in(id10);
    let c01 = read_ink_in(id01);
    let c11 = read_ink_in(id11);
    let min0 = min(min(c00.h0, c10.h0), min(c01.h0, c11.h0));
    let max0 = max(max(c00.h0, c10.h0), max(c01.h0, c11.h0));
    let min1 = min(min(c00.h1, c10.h1), min(c01.h1, c11.h1));
    let max1 = max(max(c00.h1, c10.h1), max(c01.h1, c11.h1));
    var val0 = vec4<f32>(0.0);
    var val1 = vec4<f32>(0.0);
    for (var b = 0; b < 4; b++) {
      let k0 = read_ink_in(idx_cell(ix[0], iy[b], m));
      let k1 = read_ink_in(idx_cell(ix[1], iy[b], m));
      let k2 = read_ink_in(idx_cell(ix[2], iy[b], m));
      let k3 = read_ink_in(idx_cell(ix[3], iy[b], m));
      val0 += wy[b] * (wx.x * k0.h0 + wx.y * k1.h0 + wx.z * k2.h0 + wx.w * k3.h0);
      val1 += wy[b] * (wx.x * k0.h1 + wx.y * k1.h1 + wx.z * k2.h1 + wx.w * k3.h1);
    }
    return Ink8(
      max(vec4<f32>(0.0), clamp(val0, min0, max0)),
      max(vec4<f32>(0.0), clamp(val1, min1, max1)),
    );
  }

  let w00 = select((1.0 - tx) * (1.0 - ty), 0.0, is_solid_ink(ix[1], iy[1], m, simN, bcX, bcY));
  let w10 = select(tx * (1.0 - ty), 0.0, is_solid_ink(ix[2], iy[1], m, simN, bcX, bcY));
  let w01 = select((1.0 - tx) * ty, 0.0, is_solid_ink(ix[1], iy[2], m, simN, bcX, bcY));
  let w11 = select(tx * ty, 0.0, is_solid_ink(ix[2], iy[2], m, simN, bcX, bcY));
  let wSum = w00 + w10 + w01 + w11;
  if (wSum > 1e-6) {
    let c00 = read_ink_in(id00);
    let c10 = read_ink_in(id10);
    let c01 = read_ink_in(id01);
    let c11 = read_ink_in(id11);
    let invW = 1.0 / wSum;
    return Ink8(
      max(vec4<f32>(0.0), (c00.h0 * w00 + c10.h0 * w10 + c01.h0 * w01 + c11.h0 * w11) * invW),
      max(vec4<f32>(0.0), (c00.h1 * w00 + c10.h1 * w10 + c01.h1 * w01 + c11.h1 * w11) * invW),
    );
  }
  return read_ink_in(fallbackCid);
}

// ---------- Analytic Jaffer finite-tray source potentials ----------

// Evaluates the k = 0 periodic source row using precomputed trig/exp values:
// sinS = sin(2*pi*dx), sh2_4 = 4*sin^2(pi*dx), ep = exp(2*pi*dy), em = exp(-2*pi*dy).
fn periodic_row_k0(
  dx: f32,
  dy: f32,
  sinS: f32,
  sh2_4: f32,
  ep: f32,
  em: f32,
  subtractSingular: bool,
) -> vec2<f32> {
  let r2 = dx * dx + dy * dy;
  if (subtractSingular && r2 < 0.01) {
    let dx2 = dx * dx;
    let dy2 = dy * dy;
    let z2r = dx2 - dy2;
    let z2i = 2.0 * dx * dy;
    let z3r = dx * z2r - dy * z2i;
    let z3i = dx * z2i + dy * z2r;
    let z5r = z3r * z2r - z3i * z2i;
    let z5i = z3r * z2i + z3i * z2r;
    return vec2<f32>(
      -(C1 * dx + C3 * z3r + C5 * z5r),
      C1 * dy + C3 * z3i + C5 * z5i,
    );
  }
  let t = TWO_PI * dy;
  let at = abs(t);
  let e1 = select(em, ep, t < 0.0);
  let oneMinusE1 = select(
    1.0 - e1,
    at * (1.0 - at * (0.5 - at * (0.16666667 - at * 0.04166667))),
    at < 0.05,
  );
  let denom = max(oneMinusE1 * oneMinusE1 + e1 * sh2_4, 1e-12);
  let sgn = select(1.0, -1.0, t < 0.0);
  var res = vec2<f32>(
    (e1 * sinS) / denom,
    0.5 * sgn * (oneMinusE1 * (1.0 + e1)) / denom,
  );
  if (subtractSingular) {
    let inv = 1.0 / (TWO_PI * r2);
    res -= vec2<f32>(dx * inv, dy * inv);
  }
  return res;
}

// Evaluates unit-torus source potential for dx, dy in [-0.5, 0.5] using precomputed trig/exp
// values (zero transcendentals inside; cancellation-free k = +-1 and k = +-2 pairs).
fn periodic_source_precomp(
  dx: f32,
  dy: f32,
  sinS: f32,
  cosS: f32,
  sh2_4: f32,
  ep: f32,
  em: f32,
  subtractSingular: bool,
) -> vec2<f32> {
  var vel = periodic_row_k0(dx, dy, sinS, sh2_4, ep, em, subtractSingular);

  // Exact k = -1 (sgn = +1) and k = +1 (sgn = -1) rows with +-0.5 analytically canceled:
  // 0.5*(1 - e^2)/denom - 0.5 = e*(cos(2*pi*dx) - e)/denom
  let eM1 = E_2PI * em;
  let eP1 = E_2PI * ep;
  let omM1 = 1.0 - eM1;
  let omP1 = 1.0 - eP1;
  let invDM1 = 1.0 / (omM1 * omM1 + eM1 * sh2_4);
  let invDP1 = 1.0 / (omP1 * omP1 + eP1 * sh2_4);
  vel.x += sinS * (eM1 * invDM1 + eP1 * invDP1);
  vel.y += eM1 * (cosS - eM1) * invDM1 - eP1 * (cosS - eP1) * invDP1;

  // k = -2, +2 rows (e <= 8.1e-5, O(e^2) <= 1.3e-8 < f32 eps)
  let eM2 = E_4PI * em;
  let eP2 = E_4PI * ep;
  vel.x += sinS * (eM2 + eP2);
  vel.y += cosS * (eM2 - eP2);

  return vec2<f32>(vel.x, vel.y - dy);
}

fn finite_tray_source_rem(p: vec2<f32>, c: vec2<f32>, bcX: u32, bcY: u32) -> vec2<f32> {
  let perX = bcX == 0u;
  let perY = bcY == 0u;
  if (perX && perY) {
    let dx = shortest_delta(p.x - c.x, true);
    let dy = shortest_delta(p.y - c.y, true);
    let sh = sin(PI * dx);
    let ch = cos(PI * dx);
    let sinS = 2.0 * sh * ch;
    let sh2_4 = 4.0 * sh * sh;
    let cosS = 1.0 - 0.5 * sh2_4;
    let ep = exp(TWO_PI * dy);
    let em = 1.0 / ep;
    return periodic_source_precomp(dx, dy, sinS, cosS, sh2_4, ep, em, true);
  }
  if (!perX && !perY) {
    // 4-fold mirror images share only 2 unique dx values and 2 unique dy values:
    // 2 exp() + 2 sin/cos instead of 20 exp() + 40 sin()!
    let dx0 = shortest_delta(0.5 * (p.x - c.x), true);
    let dx1 = shortest_delta(0.5 * (p.x + c.x), true);
    let dy0 = shortest_delta(0.5 * (p.y - c.y), true);
    let dy1 = shortest_delta(0.5 * (p.y + c.y), true);

    let sh0 = sin(PI * dx0);
    let ch0 = cos(PI * dx0);
    let sinS0 = 2.0 * sh0 * ch0;
    let sh2_4_0 = 4.0 * sh0 * sh0;
    let cosS0 = 1.0 - 0.5 * sh2_4_0;

    let sh1 = sin(PI * dx1);
    let ch1 = cos(PI * dx1);
    let sinS1 = 2.0 * sh1 * ch1;
    let sh2_4_1 = 4.0 * sh1 * sh1;
    let cosS1 = 1.0 - 0.5 * sh2_4_1;

    let ep0 = exp(TWO_PI * dy0);
    let em0 = 1.0 / ep0;
    let ep1 = exp(TWO_PI * dy1);
    let em1 = 1.0 / ep1;

    var sum = periodic_source_precomp(dx0, dy0, sinS0, cosS0, sh2_4_0, ep0, em0, true);
    sum += periodic_source_precomp(dx1, dy0, sinS1, cosS1, sh2_4_1, ep0, em0, false);
    sum += periodic_source_precomp(dx0, dy1, sinS0, cosS0, sh2_4_0, ep1, em1, false);
    sum += periodic_source_precomp(dx1, dy1, sinS1, cosS1, sh2_4_1, ep1, em1, false);
    return 0.5 * sum;
  }
  // Mixed periodic / walled channel: handle both orientations with shared trig & exp
  let swapAxes = !perX && perY;
  let a = select(p.x, p.y, swapAxes);
  let ca = select(c.x, c.y, swapAxes);
  let b = select(p.y, p.x, swapAxes);
  let cb = select(c.y, c.x, swapAxes);
  let da = shortest_delta(a - ca, true);
  let db1 = shortest_delta(0.5 * (b - cb), true) * 2.0;
  let db2 = shortest_delta(0.5 * (b + cb), true) * 2.0;

  let sh = sin(PI * da);
  let ch = cos(PI * da);
  let sinS = 2.0 * sh * ch;
  let sh2_4 = 4.0 * sh * sh;
  let cosS = 1.0 - 0.5 * sh2_4;

  let ep1 = exp(TWO_PI * db1);
  let em1 = 1.0 / ep1;
  let ep2 = exp(TWO_PI * db2);
  let em2 = 1.0 / ep2;

  var vel = periodic_row_k0(da, db1, sinS, sh2_4, ep1, em1, true);
  vel += periodic_row_k0(da, db2, sinS, sh2_4, ep2, em2, false);

  // Period-2 mirror rows k = +-1 (|db +- 2| >= 1 -> e <= exp(-2*pi) = 0.00187; k = +-2 is < 1e-8)
  let eM1a = E_4PI * em1;
  let eP1a = E_4PI * ep1;
  let omM1a = 1.0 - eM1a;
  let omP1a = 1.0 - eP1a;
  let invDM1a = 1.0 / (omM1a * omM1a + eM1a * sh2_4);
  let invDP1a = 1.0 / (omP1a * omP1a + eP1a * sh2_4);
  vel.x += sinS * (eM1a * invDM1a + eP1a * invDP1a);
  vel.y += eM1a * (cosS - eM1a) * invDM1a - eP1a * (cosS - eP1a) * invDP1a;

  let eM1b = E_4PI * em2;
  let eP1b = E_4PI * ep2;
  let omM1b = 1.0 - eM1b;
  let omP1b = 1.0 - eP1b;
  let invDM1b = 1.0 / (omM1b * omM1b + eM1b * sh2_4);
  let invDP1b = 1.0 / (omP1b * omP1b + eP1b * sh2_4);
  vel.x += sinS * (eM1b * invDM1b + eP1b * invDP1b);
  vel.y += eM1b * (cosS - eM1b) * invDM1b - eP1b * (cosS - eP1b) * invDP1b;

  let res = vec2<f32>(vel.x, vel.y - 0.5 * (db1 + db2));
  return select(res, vec2<f32>(res.y, res.x), swapAxes);
}

fn clamp_or_wrap(p: vec2<f32>, perX: bool, perY: bool) -> vec2<f32> {
  return vec2<f32>(
    select(clamp(p.x, 0.0, 1.0), wrap_f(p.x, 1.0), perX),
    select(clamp(p.y, 0.0, 1.0), wrap_f(p.y, 1.0), perY),
  );
}

fn step_reg_rk2(pIn: vec2<f32>, c: vec2<f32>, dt: f32, bcX: u32, bcY: u32) -> vec2<f32> {
  let perX = bcX == 0u;
  let perY = bcY == 0u;
  var pEval = pIn;
  var v = vec2<f32>(0.0);
  for (var st = 0u; st < 2u; st++) {
    v = finite_tray_source_rem(pEval, c, bcX, bcY);
    let vLen = length(v);
    if (vLen > 8.0) {
      v = v * (8.0 / vLen);
    }
    if (st == 0u) {
      pEval = clamp_or_wrap(pIn - 0.5 * dt * v, perX, perY);
    }
  }
  return clamp_or_wrap(pIn - dt * v, perX, perY);
}

// Kernel 1: Batched analytic Jaffer drops (up to 64 drops in ONE zero-blur shader pass, optionally
// row-banded via batchParams.rowOffset so high-res Vulkan dispatches stay far below GPU TDR limits).
// Composes backward Strang-split finite-tray pullbacks newest -> oldest with subpixel edge AA
// and exact volume-conserving Jacobian thickness scaling (1 / (1 - A_k)).
// Bindings: 0 (batchParams), 1 (ink_in), 2 (ink_out), 3 (solid) (3 storage buffers)
@compute @workgroup_size(8, 8)
fn apply_analytic_drops(@builtin(global_invocation_id) gid: vec3<u32>) {
  let m = batchParams.inkRes;
  let i = gid.x;
  let j = gid.y + batchParams.rowOffset;
  if (i >= m || j >= m) { return; }

  let cid = idx_cell(i, j, m);
  let mf = f32(m);
  let origPos = vec2<f32>((f32(i) + 0.5) / mf, (f32(j) + 0.5) / mf);
  let simN = batchParams.simRes;
  let bcX = batchParams.bcX;
  let bcY = batchParams.bcY;
  let perX = bcX == 0u;
  let perY = bcY == 0u;

  if (is_solid_tray(origPos.x, origPos.y, simN, bcX, bcY)) {
    write_ink_out(cid, read_ink_in(cid));
    return;
  }

  let count = min(batchParams.count, MAX_BATCH_DROPS);
  var p = origPos;
  var scale = 1.0;
  var accum0 = vec4<f32>(0.0);
  var accum1 = vec4<f32>(0.0);
  var remain = 1.0;
  let aa = 0.75 / mf;

  var k = i32(count) - 1;
  while (k >= 0) {
    let drop = batchParams.drops[u32(k)];
    let area = min(0.45, PI * drop.radius * drop.radius);
    if (area > 1e-8) {
      let c = vec2<f32>(
        select(clamp(drop.cx, 0.015, 0.985), drop.cx, perX),
        select(clamp(drop.cy, 0.015, 0.985), drop.cy, perY),
      );
      let tau = -log(1.0 - area);
      let halfTau = 0.5 * tau;
      let jacDet = 1.0 / (1.0 - area);
      let rCore2 = (area / PI) / sqrt(1.0 - area);
      let rCore = sqrt(rCore2);

      // Strang split using a single call site to step_reg_rk2 (halves SwiftShader SPIR-V size)
      var hitDrop = false;
      for (var half = 0u; half < 2u; half++) {
        p = step_reg_rk2(p, c, halfTau, bcX, bcY);
        if (half == 0u) {
          let dVec = vec2<f32>(shortest_delta(p.x - c.x, perX), shortest_delta(p.y - c.y, perY));
          let d2 = dot(dVec, dVec);
          let d = sqrt(d2);

          if (d <= rCore - aa) {
            let hDrop = one_hot_ink(drop.pigment, drop.thickness * scale);
            accum0 += hDrop.h0 * remain;
            accum1 += hDrop.h1 * remain;
            remain = 0.0;
            hitDrop = true;
            break;
          }

          if (d < rCore + aa) {
            let alpha = smoothstep(rCore + aa, rCore - aa, d);
            let hDrop = one_hot_ink(drop.pigment, drop.thickness * scale);
            accum0 += hDrop.h0 * (remain * alpha);
            accum1 += hDrop.h1 * (remain * alpha);
            remain *= (1.0 - alpha);
            if (remain <= 1e-4) {
              remain = 0.0;
              hitDrop = true;
              break;
            }
          }

          let dSafe2 = max(d2, rCore2 + 1e-6);
          let radScale = sqrt(max(0.0, 1.0 - rCore2 / dSafe2));
          p = clamp_or_wrap(c + dVec * radScale, perX, perY);
        }
      }
      if (hitDrop) {
        break;
      }
      scale *= jacDet;
    }
    k -= 1;
  }

  if (remain > 1e-4) {
    let baseInk = sample_ink_catmull(p, m, simN, bcX, bcY, cid);
    accum0 += baseInk.h0 * (scale * remain);
    accum1 += baseInk.h1 * (scale * remain);
  }

  write_ink_out(cid, Ink8(accum0, accum1));
}

// ---------- Physics-driven Divergent-Poisson Drop Kernels ----------

// Kernel 2: Measure local thickness H around (cx, cy) and compute effective drop radius & thickness
// from surface pressure Pi(H_eff) with H_eff = 0.7 * meanH + 0.3 * localH.
// Single workgroup (256 threads) -> zero CPU-GPU readback stalls!
// Bindings: 1 (ink_in), 3 (solid), 8 (mapStats), 9 (dropNorm), 11 (physParams) (4 storage buffers)
@compute @workgroup_size(16, 16)
fn measure_local_thickness(@builtin(local_invocation_id) lid: vec3<u32>) {
  let lidx = lid.y * 16u + lid.x;
  let m = physParams.inkRes;
  let mf = f32(m);
  let simN = physParams.simRes;
  let simNf = f32(simN);
  let perX = physParams.bcX == 0u;
  let perY = physParams.bcY == 0u;

  let u = ((f32(lid.x) + 0.5) / 16.0) * 2.0 - 1.0;
  let v = ((f32(lid.y) + 0.5) / 16.0) * 2.0 - 1.0;
  let rad = max(physParams.nominalRadius * 2.0, 2.0 / mf);

  var hVal = 0.0;
  var wt = 0.0;
  if (u * u + v * v <= 1.0) {
    let sp = clamp_or_wrap(vec2<f32>(physParams.cx + u * rad, physParams.cy + v * rad), perX, perY);
    let sx = min(u32(floor(sp.x * simNf)), simN - 1u);
    let sy = min(u32(floor(sp.y * simNf)), simN - 1u);
    if (solid[idx_cell(sx, sy, simN)] <= 0.5) {
      let ix = min(u32(floor(sp.x * mf)), m - 1u);
      let iy = min(u32(floor(sp.y * mf)), m - 1u);
      let ink = read_ink_in(idx_cell(ix, iy, m));
      hVal = dot(max(ink.h0, vec4<f32>(0.0)), vec4<f32>(1.0)) + dot(max(ink.h1, vec4<f32>(0.0)), vec4<f32>(1.0));
      wt = 1.0;
    }
  }

  wg_sumA[lidx] = hVal;
  wg_sumB[lidx] = wt;
  workgroupBarrier();

  var stride = 128u;
  while (stride > 0u) {
    if (lidx < stride) {
      wg_sumA[lidx] += wg_sumA[lidx + stride];
      wg_sumB[lidx] += wg_sumB[lidx + stride];
    }
    workgroupBarrier();
    stride >>= 1u;
  }

  if (lidx == 0u) {
    let localH = select(0.0, wg_sumA[0] / wg_sumB[0], wg_sumB[0] > 0.5);
    let meanH = max(0.0, bitcast<f32>(mapStats.totalVolBits));
    let hEff = 0.7 * meanH + 0.3 * localH;
    let pressure = max(0.0, physParams.surfacePressure) * hEff;
    let sigma = max(0.15, physParams.surfactant);
    let resist = 1.0 + pressure / sigma;

    let r0 = max(1e-4, physParams.nominalRadius);
    let h0 = max(0.0, physParams.nominalThickness);
    let nomArea = PI * r0 * r0;
    let vol = nomArea * h0;
    let effArea = clamp(nomArea / resist, 1e-6, physParams.maxArea);
    let effRadius = sqrt(effArea / PI);
    let effThickness = select(0.0, vol / effArea, h0 > 0.0);

    dropNorm.effRadius = effRadius;
    dropNorm.effThickness = effThickness;
    dropNorm.effArea = effArea;
    dropNorm.tauTotal = effArea;
    dropNorm.hSrc = vol;
    dropNorm.invSumRaw = 0.0;
    dropNorm.cUniform = 0.0;
    dropNorm.localH = localH;
  }
}

// Kernel 3: Stamp smooth Gaussian source profile on simRes fluid cells & reduce sumRaw + fluidCount.
// Bindings: 3 (solid), 4 (dropField), 9 (dropNorm), 10 (partials), 11 (physParams) (4 storage buffers)
@compute @workgroup_size(8, 8)
fn stamp_drop_source(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(workgroup_id) wid: vec3<u32>,
) {
  let n = physParams.simRes;
  let i = gid.x;
  let j = gid.y;
  let lidx = lid.y * 8u + lid.x;

  var w = 0.0;
  var fl = 0.0;
  if (i < n && j < n) {
    let cid = idx_cell(i, j, n);
    if (solid[cid] <= 0.5) {
      fl = 1.0;
      let nf = f32(n);
      let x = (f32(i) + 0.5) / nf;
      let y = (f32(j) + 0.5) / nf;
      let dx = shortest_delta(x - physParams.cx, physParams.bcX == 0u);
      let dy = shortest_delta(y - physParams.cy, physParams.bcY == 0u);
      let sigma = max(0.75 / nf, 0.20 * dropNorm.effRadius);
      w = exp(-(dx * dx + dy * dy) / (2.0 * sigma * sigma));
    }
    dropField[cid] = vec2<f32>(w, 0.0);
  }

  wg_sumA[lidx] = w;
  wg_sumB[lidx] = fl;
  workgroupBarrier();

  var stride = 32u;
  while (stride > 0u) {
    if (lidx < stride) {
      wg_sumA[lidx] += wg_sumA[lidx + stride];
      wg_sumB[lidx] += wg_sumB[lidx + stride];
    }
    workgroupBarrier();
    stride >>= 1u;
  }

  if (lidx == 0u) {
    let groupsX = (n + 7u) / 8u;
    partials[wid.y * groupsX + wid.x] = vec2<f32>(wg_sumA[0], wg_sumB[0]);
  }
}

// Kernel 4: Finalize discrete normalization, exact closed-domain contraction cUniform, tauTotal & hSrc.
// Bindings: 9 (dropNorm), 10 (partials), 11 (physParams) (2 storage buffers)
@compute @workgroup_size(256)
fn finalize_drop_norm(@builtin(local_invocation_id) lid: vec3<u32>) {
  let idx = lid.x;
  let count = physParams.numGroupsSim;
  var sumW = 0.0;
  var sumFl = 0.0;
  var g = idx;
  while (g < count) {
    let p = partials[g];
    sumW += p.x;
    sumFl += p.y;
    g += 256u;
  }

  wg_sumA[idx] = sumW;
  wg_sumB[idx] = sumFl;
  workgroupBarrier();

  var stride = 128u;
  while (stride > 0u) {
    if (idx < stride) {
      wg_sumA[idx] += wg_sumA[idx + stride];
      wg_sumB[idx] += wg_sumB[idx + stride];
    }
    workgroupBarrier();
    stride >>= 1u;
  }

  if (idx == 0u) {
    let totalCells = f32(physParams.simRes) * f32(physParams.simRes);
    let totalW = wg_sumA[0];
    let totalFl = wg_sumB[0];
    let fluidFrac = max(totalFl / max(totalCells, 1.0), 1e-7);

    let hasSupport = totalW >= 0.05 && totalFl > 0.5;
    dropNorm.invSumRaw = select(0.0, totalCells / totalW, hasSupport);
    let isClosed = physParams.isClosed != 0u;
    dropNorm.cUniform = select(0.0, totalCells / max(totalFl, 1.0), isClosed && hasSupport);

    // Exact area expansion time tau so drop reaches effArea while the fluid domain contracts by (1 - effArea/fluidFrac)
    let effA = min(dropNorm.effArea, fluidFrac * 0.55);
    let tau = select(effA, -fluidFrac * log(max(1.0 - effA / fluidFrac, 0.2)), isClosed);
    let vol = dropNorm.hSrc; // stored nominal pipette volume pi * r0^2 * h0 in pass 1
    dropNorm.tauTotal = select(0.0, tau, hasSupport);
    dropNorm.hSrc = select(0.0, vol / max(tau, 1e-8), tau > 1e-8 && hasSupport);
  }
}

// Kernel 5: Normalize dropField.x to unit integral and write exact zero-mean Poisson RHS (s_1 - c_1) / N
// across fluid cells (zero RHS in solid obstacle cells).
// Bindings: 3 (solid), 4 (dropField), 5 (rhsOrP = grid.rhs), 9 (dropNorm), 11 (physParams) (4 storage buffers)
@compute @workgroup_size(8, 8)
fn normalize_drop_rhs(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n = physParams.simRes;
  let i = gid.x;
  let j = gid.y;
  if (i >= n || j >= n) { return; }

  let cid = idx_cell(i, j, n);
  if (solid[cid] > 0.5) {
    dropField[cid] = vec2<f32>(0.0, 0.0);
    rhsOrP[cid] = 0.0;
    return;
  }

  let s1 = dropField[cid].x * dropNorm.invSumRaw;
  dropField[cid] = vec2<f32>(s1, 0.0);
  rhsOrP[cid] = (s1 - dropNorm.cUniform) / f32(n);
}

// Kernel 6a: Compute pure drop potential velocity u_drop = -dp/dx on vertical MAC faces.
// Zero normal velocity on walled, solid, AND inflow faces; Dirichlet p_out = 0 on outflow face.
// Bindings: 3 (solid), 5 (rhsOrP = grid.p), 6 (u_drop), 11 (physParams) (3 storage buffers)
@compute @workgroup_size(8, 8)
fn drop_grad_p_u(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n = physParams.simRes;
  let i = gid.x;
  let j = gid.y;
  if (i > n || j >= n) { return; }

  let uid = idx_u(i, j, n);
  if (i == 0u) {
    if (physParams.bcX == 0u) {
      if (solid[idx_cell(n - 1u, j, n)] > 0.5 || solid[idx_cell(0u, j, n)] > 0.5) {
        u_drop[uid] = 0.0;
      } else {
        u_drop[uid] = -(rhsOrP[idx_cell(0u, j, n)] - rhsOrP[idx_cell(n - 1u, j, n)]);
      }
    } else {
      u_drop[uid] = 0.0;
    }
    return;
  }
  if (i == n) {
    if (physParams.bcX == 0u) {
      if (solid[idx_cell(n - 1u, j, n)] > 0.5 || solid[idx_cell(0u, j, n)] > 0.5) {
        u_drop[uid] = 0.0;
      } else {
        u_drop[uid] = -(rhsOrP[idx_cell(0u, j, n)] - rhsOrP[idx_cell(n - 1u, j, n)]);
      }
    } else if (physParams.bcX == 2u && solid[idx_cell(n - 1u, j, n)] <= 0.5) {
      u_drop[uid] = rhsOrP[idx_cell(n - 1u, j, n)];
    } else {
      u_drop[uid] = 0.0;
    }
    return;
  }
  if (solid[idx_cell(i - 1u, j, n)] > 0.5 || solid[idx_cell(i, j, n)] > 0.5) {
    u_drop[uid] = 0.0;
  } else {
    u_drop[uid] = -(rhsOrP[idx_cell(i, j, n)] - rhsOrP[idx_cell(i - 1u, j, n)]);
  }
}

// Kernel 6b: Compute pure drop potential velocity v_drop = -dp/dy on horizontal MAC faces.
// Bindings: 3 (solid), 5 (rhsOrP = grid.p), 7 (v_drop), 11 (physParams) (3 storage buffers)
@compute @workgroup_size(8, 8)
fn drop_grad_p_v(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n = physParams.simRes;
  let i = gid.x;
  let j = gid.y;
  if (i >= n || j > n) { return; }

  let vid = idx_v(i, j, n);
  if (j == 0u) {
    if (physParams.bcY == 0u) {
      if (solid[idx_cell(i, n - 1u, n)] > 0.5 || solid[idx_cell(i, 0u, n)] > 0.5) {
        v_drop[vid] = 0.0;
      } else {
        v_drop[vid] = -(rhsOrP[idx_cell(i, 0u, n)] - rhsOrP[idx_cell(i, n - 1u, n)]);
      }
    } else {
      v_drop[vid] = 0.0;
    }
    return;
  }
  if (j == n) {
    if (physParams.bcY == 0u) {
      if (solid[idx_cell(i, n - 1u, n)] > 0.5 || solid[idx_cell(i, 0u, n)] > 0.5) {
        v_drop[vid] = 0.0;
      } else {
        v_drop[vid] = -(rhsOrP[idx_cell(i, 0u, n)] - rhsOrP[idx_cell(i, n - 1u, n)]);
      }
    } else if (physParams.bcY == 2u && solid[idx_cell(i, n - 1u, n)] <= 0.5) {
      v_drop[vid] = rhsOrP[idx_cell(i, n - 1u, n)];
    } else {
      v_drop[vid] = 0.0;
    }
    return;
  }
  if (solid[idx_cell(i, j - 1u, n)] > 0.5 || solid[idx_cell(i, j, n)] > 0.5) {
    v_drop[vid] = 0.0;
  } else {
    v_drop[vid] = -(rhsOrP[idx_cell(i, j, n)] - rhsOrP[idx_cell(i, j - 1u, n)]);
  }
}

// Kernel 6c: Compute actual discrete physical divergence div(u_drop) into dropField.y.
// Bindings: 3 (solid), 4 (dropField), 6 (u_drop), 7 (v_drop), 11 (physParams) (4 storage buffers)
@compute @workgroup_size(8, 8)
fn drop_compute_div(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n = physParams.simRes;
  let i = gid.x;
  let j = gid.y;
  if (i >= n || j >= n) { return; }

  let cid = idx_cell(i, j, n);
  if (solid[cid] > 0.5) {
    dropField[cid].y = 0.0;
    return;
  }
  let dCell =
    (u_drop[idx_u(i + 1u, j, n)] - u_drop[idx_u(i, j, n)]) +
    (v_drop[idx_v(i, j + 1u, n)] - v_drop[idx_v(i, j, n)]);
  dropField[cid].y = dCell * f32(n);
}

fn sample_drop_u(px: f32, py: f32) -> f32 {
  let n = physParams.simRes;
  let nf = f32(n);
  let ni = i32(n);
  var i0: u32;
  var i1: u32;
  var tx: f32;
  if (physParams.bcX == 0u) {
    let fx = wrap_f(px, nf);
    let fi = floor(fx);
    tx = fx - fi;
    i0 = wrap_i(i32(fi), ni);
    i1 = (i0 + 1u) % n;
  } else {
    let fx = clamp(px, 0.0, nf);
    let fi = min(floor(fx), nf - 1.0);
    tx = fx - fi;
    i0 = u32(fi);
    i1 = i0 + 1u;
  }
  let fy = py - 0.5;
  var j0: u32;
  var j1: u32;
  var ty: f32;
  if (physParams.bcY == 0u) {
    let fyw = wrap_f(fy, nf);
    let fj = floor(fyw);
    ty = fyw - fj;
    j0 = wrap_i(i32(fj), ni);
    j1 = (j0 + 1u) % n;
  } else {
    let fyc = clamp(fy, 0.0, nf - 1.0);
    let fj = min(floor(fyc), nf - 2.0);
    ty = fyc - fj;
    j0 = u32(fj);
    j1 = min(j0 + 1u, n - 1u);
  }
  let a = mix(u_drop[idx_u(i0, j0, n)], u_drop[idx_u(i1, j0, n)], tx);
  let b = mix(u_drop[idx_u(i0, j1, n)], u_drop[idx_u(i1, j1, n)], tx);
  return mix(a, b, ty);
}

fn sample_drop_v(px: f32, py: f32) -> f32 {
  let n = physParams.simRes;
  let nf = f32(n);
  let ni = i32(n);
  let fx = px - 0.5;
  var i0: u32;
  var i1: u32;
  var tx: f32;
  if (physParams.bcX == 0u) {
    let fxw = wrap_f(fx, nf);
    let fi = floor(fxw);
    tx = fxw - fi;
    i0 = wrap_i(i32(fi), ni);
    i1 = (i0 + 1u) % n;
  } else {
    let fxc = clamp(fx, 0.0, nf - 1.0);
    let fi = min(floor(fxc), nf - 2.0);
    tx = fxc - fi;
    i0 = u32(fi);
    i1 = min(i0 + 1u, n - 1u);
  }
  var j0: u32;
  var j1: u32;
  var ty: f32;
  if (physParams.bcY == 0u) {
    let fy = wrap_f(py, nf);
    let fj = floor(fy);
    ty = fy - fj;
    j0 = wrap_i(i32(fj), ni);
    j1 = (j0 + 1u) % n;
  } else {
    let fy = clamp(py, 0.0, nf);
    let fj = min(floor(fy), nf - 1.0);
    ty = fy - fj;
    j0 = u32(fj);
    j1 = j0 + 1u;
  }
  let a = mix(v_drop[idx_v(i0, j0, n)], v_drop[idx_v(i1, j0, n)], tx);
  let b = mix(v_drop[idx_v(i0, j1, n)], v_drop[idx_v(i1, j1, n)], tx);
  return mix(a, b, ty);
}

fn sample_drop_vel(pos: vec2<f32>) -> vec2<f32> {
  let nf = f32(physParams.simRes);
  return vec2<f32>(sample_drop_u(pos.x * nf, pos.y * nf), sample_drop_v(pos.x * nf, pos.y * nf));
}

fn sample_drop_field(pos: vec2<f32>) -> vec2<f32> {
  let n = physParams.simRes;
  let nf = f32(n);
  let perX = physParams.bcX == 0u;
  let perY = physParams.bcY == 0u;
  let fx = select(clamp(pos.x * nf - 0.5, 0.0, nf - 1.0), wrap_f(pos.x * nf - 0.5, nf), perX);
  let fy = select(clamp(pos.y * nf - 0.5, 0.0, nf - 1.0), wrap_f(pos.y * nf - 0.5, nf), perY);
  let i0 = i32(select(min(floor(fx), nf - 2.0), floor(fx), perX));
  let j0 = i32(select(min(floor(fy), nf - 2.0), floor(fy), perY));
  let tx = fx - f32(i0);
  let ty = fy - f32(j0);
  let ix0 = resolve_i(i0, n, perX);
  let ix1 = resolve_i(i0 + 1, n, perX);
  let iy0 = resolve_i(j0, n, perY);
  let iy1 = resolve_i(j0 + 1, n, perY);
  let id00 = idx_cell(ix0, iy0, n);
  let id10 = idx_cell(ix1, iy0, n);
  let id01 = idx_cell(ix0, iy1, n);
  let id11 = idx_cell(ix1, iy1, n);

  let w00 = select((1.0 - tx) * (1.0 - ty), 0.0, solid[id00] > 0.5);
  let w10 = select(tx * (1.0 - ty), 0.0, solid[id10] > 0.5);
  let w01 = select((1.0 - tx) * ty, 0.0, solid[id01] > 0.5);
  let w11 = select(tx * ty, 0.0, solid[id11] > 0.5);
  let wSum = w00 + w10 + w01 + w11;
  if (wSum <= 1e-6) {
    return vec2<f32>(0.0, 0.0);
  }
  return (dropField[id00] * w00 + dropField[id10] * w10 + dropField[id01] * w01 + dropField[id11] * w11) / wSum;
}

// Kernel 7: Conservative compressible-flow-map backward RK4 integration for a physics-driven drop.
// Integrates dh/dt + (div u_drop) h = s_1 * h_src over [0, tauTotal] in 16 RK4 substeps,
// sampling ink_in ONCE via clamped Catmull-Rom so existing rings stay sharp, contract visibly,
// deepen saturation via F_old = exp(-integral div dt), and conserve total pigment volume < 1%.
// Bindings: 1 (ink_in), 2 (ink_out), 3 (solid), 4 (dropField), 6 (u_drop), 7 (v_drop), 9 (dropNorm), 11 (physParams) (7 storage buffers)
@compute @workgroup_size(8, 8)
fn apply_physics_drop(@builtin(global_invocation_id) gid: vec3<u32>) {
  let m = physParams.inkRes;
  let i = gid.x;
  let j = gid.y;
  if (i >= m || j >= m) { return; }

  let cid = idx_cell(i, j, m);
  let mf = f32(m);
  let origPos = vec2<f32>((f32(i) + 0.5) / mf, (f32(j) + 0.5) / mf);
  let simN = physParams.simRes;
  let bcX = physParams.bcX;
  let bcY = physParams.bcY;
  let perX = bcX == 0u;
  let perY = bcY == 0u;

  if (is_solid_tray(origPos.x, origPos.y, simN, bcX, bcY) || dropNorm.tauTotal <= 1e-9) {
    write_ink_out(cid, read_ink_in(cid));
    return;
  }

  let substeps = 16u;
  let dt = dropNorm.tauTotal / f32(substeps);
  var p = origPos;
  var logJ = 0.0;
  var injected = 0.0;
  let hasPigment = physParams.pigment >= 0 && dropNorm.hSrc > 0.0;

  for (var s = 0u; s < substeps; s++) {
    // Looped 4-stage RK4 backward characteristic step (prevents SwiftShader unroll compile stalls)
    var pStage = p;
    var kSum = vec2<f32>(0.0);
    var divSum = 0.0;
    var srcSum = 0.0;

    for (var st = 0u; st < 4u; st++) {
      let vel = sample_drop_vel(pStage);
      let sf = sample_drop_field(pStage);
      let wStage = select(2.0, 1.0, st == 0u || st == 3u);
      kSum += wStage * (-vel);
      srcSum += wStage * sf.x;
      divSum += wStage * sf.y;

      let stepFrac = select(1.0, 0.5, st < 2u);
      if (st < 3u) {
        pStage = clamp_or_wrap(p + stepFrac * dt * (-vel), perX, perY);
      }
    }

    let divAvg = divSum / 6.0;
    let srcAvg = srcSum / 6.0;
    let z = -divAvg * dt;
    if (hasPigment && srcAvg > 1e-6) {
      let phi1 = select((exp(z) - 1.0) / z, 1.0 + z * (0.5 + z * 0.16666667), abs(z) < 1e-3);
      injected += exp(clamp(logJ, -30.0, 6.0)) * dropNorm.hSrc * srcAvg * dt * phi1;
    }
    logJ += z;
    p = clamp_or_wrap(p + (dt / 6.0) * kSum, perX, perY);
  }

  let fOld = exp(clamp(logJ, -30.0, 4.0));
  let sampled = sample_ink_catmull(p, m, simN, bcX, bcY, cid);
  var h0 = sampled.h0 * fOld;
  var h1 = sampled.h1 * fOld;

  if (hasPigment && injected > 0.0) {
    let added = one_hot_ink(physParams.pigment, injected);
    h0 += added.h0;
    h1 += added.h1;
  }

  write_ink_out(cid, Ink8(h0, h1));
}
