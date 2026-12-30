// Milestone 4: Mixwell cylindrical-tine RDF combing (Analytic, Hybrid wake, Physical moving tines)
// and discrete exact divergence-free 2D Curl Noise forcing.
//
// References:
// - James, D. L., & James, E. (SIGGRAPH 2026), "Mixwell: Sharp 2D Fluid Brushes for Progressive
//   Physics-Based Mixing" (MIT License, https://github.com/dougjam/mixwell-2026)
// - Bridson, R., Hourihan, J., & Nordenstam, M. (SIGGRAPH 2007), "Curl-Noise for Procedural Fluid Flow"

const PI: f32 = 3.14159265359;
const TWO_PI: f32 = 6.28318530718;
const MIXWELL_ADAPTIVE_STEP_FACTOR: f32 = 0.14;
const MIXWELL_MAX_STEPS: u32 = 512u;
const WALL_CURL_TAPER_WIDTH: f32 = 0.08;

struct CombParams {
  inkRes: u32,
  simRes: u32,
  bcX: u32,
  bcY: u32,
  strokeCount: u32, // stroke count for wake/physical kernels
  passCount: u32,   // number of deferred analytic comb passes in passMeta[]
  strength: f32,    // wake strength (hybrid) or blend factor (physical)
  rowOffset: u32,   // vertical tile row offset for high-res banded dispatches
};

struct CombPassMeta {
  kind: u32,        // 0 = general simultaneous Mixwell RK2, 1 = infinite periodic 1D Maxwell
  strokeStart: u32, // first index into strokeMeta[]
  strokeCount: u32, // number of strokes in this pass
  axis: u32,        // for kind == 1: 0 = X-axis, 1 = Y-axis
  bcX: u32,
  bcY: u32,
  pad0: u32,
  pad1: u32,
};

struct CombStrokeMeta {
  ptOffset: u32,
  ptCount: u32,
  flags: u32, // bit 0: infinite periodic stroke (uniform hybrid wake across seam)
  pad1: u32,
  radius: f32,
  rMax: f32,
  totalLen: f32,
  speed: f32,
  minX: f32,
  maxX: f32,
  minY: f32,
  maxY: f32,
};

struct CurlNoiseParams {
  simRes: u32,
  bcX: u32,
  bcY: u32,
  seed: i32,
  scale: f32,
  strength: f32,
  pad0: u32,
  pad1: u32,
};

struct Ink8 {
  h0: vec4<f32>,
  h1: vec4<f32>,
};

@group(0) @binding(0) var<uniform> combParams: CombParams;
@group(0) @binding(1) var<storage, read> ink_in: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> ink_out: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> solid: array<f32>;
@group(0) @binding(4) var<storage, read> strokeMeta: array<CombStrokeMeta>;
@group(0) @binding(5) var<storage, read> strokePts: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> u_buf: array<f32>;
@group(0) @binding(7) var<storage, read_write> v_buf: array<f32>;
@group(0) @binding(8) var<uniform> curlParams: CurlNoiseParams;
@group(0) @binding(9) var<storage, read> passMeta: array<CombPassMeta>;

// ---------------------------------------------------------------------------
// Grid, boundary, and 8-channel clamped Catmull-Rom ink helpers
// ---------------------------------------------------------------------------

fn wrap_f(x: f32, n: f32) -> f32 {
  return x - floor(x / n) * n;
}

fn wrap_unit(x: f32) -> f32 {
  return x - floor(x);
}

fn wrap_delta(d: f32) -> f32 {
  return d - round(d);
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

fn idx_cell(i: u32, j: u32, n: u32) -> u32 {
  return j * n + i;
}

fn idx_u(i: u32, j: u32, n: u32) -> u32 {
  return j * (n + 1u) + i;
}

fn idx_v(i: u32, j: u32, n: u32) -> u32 {
  return j * n + i;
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

fn is_solid_ink_cell(ix: u32, iy: u32, inkN: u32, simN: u32) -> bool {
  let cx = min((ix * simN) / inkN, simN - 1u);
  let cy = min((iy * simN) / inkN, simN - 1u);
  return solid[idx_cell(cx, cy, simN)] > 0.5;
}

fn sample_ink_catmull(u: f32, v: f32, inkN: u32, simN: u32, bcX: u32, bcY: u32) -> Ink8 {
  let mf = f32(inkN);
  let px = select(clamp(u, 0.0, 1.0), wrap_unit(u), bcX == 0u);
  let py = select(clamp(v, 0.0, 1.0), wrap_unit(v), bcY == 0u);
  let fx = select(clamp(px * mf - 0.5, 0.0, mf - 1.0), wrap_f(px * mf - 0.5, mf), bcX == 0u);
  let fy = select(clamp(py * mf - 0.5, 0.0, mf - 1.0), wrap_f(py * mf - 0.5, mf), bcY == 0u);

  let i0 = i32(floor(fx));
  let j0 = i32(floor(fy));
  let tx = fx - f32(i0);
  let ty = fy - f32(j0);
  let perX = (bcX == 0u);
  let perY = (bcY == 0u);

  let ix0 = resolve_i(i0, inkN, perX);
  let ix1 = resolve_i(i0 + 1, inkN, perX);
  let iy0 = resolve_i(j0, inkN, perY);
  let iy1 = resolve_i(j0 + 1, inkN, perY);

  let c00 = read_ink_in(idx_cell(ix0, iy0, inkN));
  let c10 = read_ink_in(idx_cell(ix1, iy0, inkN));
  let c01 = read_ink_in(idx_cell(ix0, iy1, inkN));
  let c11 = read_ink_in(idx_cell(ix1, iy1, inkN));

  let s00 = is_solid_ink_cell(ix0, iy0, inkN, simN);
  let s10 = is_solid_ink_cell(ix1, iy0, inkN, simN);
  let s01 = is_solid_ink_cell(ix0, iy1, inkN, simN);
  let s11 = is_solid_ink_cell(ix1, iy1, inkN, simN);

  if (s00 || s10 || s01 || s11) {
    let w00 = select((1.0 - tx) * (1.0 - ty), 0.0, s00);
    let w10 = select(tx * (1.0 - ty), 0.0, s10);
    let w01 = select((1.0 - tx) * ty, 0.0, s01);
    let w11 = select(tx * ty, 0.0, s11);
    let wsum = w00 + w10 + w01 + w11;
    if (wsum > 1e-6) {
      let invW = 1.0 / wsum;
      return Ink8(
        (c00.h0 * w00 + c10.h0 * w10 + c01.h0 * w01 + c11.h0 * w11) * invW,
        (c00.h1 * w00 + c10.h1 * w10 + c01.h1 * w01 + c11.h1 * w11) * invW,
      );
    }
    return Ink8(vec4<f32>(0.0), vec4<f32>(0.0));
  }

  let wx = catmull_weights(tx);
  let wy = catmull_weights(ty);

  var acc0 = vec4<f32>(0.0);
  var acc1 = vec4<f32>(0.0);
  var anySolid = false;
  for (var dy = -1; dy <= 2; dy = dy + 1) {
    let sy = resolve_i(j0 + dy, inkN, perY);
    var row0 = vec4<f32>(0.0);
    var row1 = vec4<f32>(0.0);
    for (var dx = -1; dx <= 2; dx = dx + 1) {
      let sx = resolve_i(i0 + dx, inkN, perX);
      if (is_solid_ink_cell(sx, sy, inkN, simN)) {
        anySolid = true;
      }
      let tap = read_ink_in(idx_cell(sx, sy, inkN));
      let wxc = wx[u32(dx + 1)];
      row0 = row0 + tap.h0 * wxc;
      row1 = row1 + tap.h1 * wxc;
    }
    let wyc = wy[u32(dy + 1)];
    acc0 = acc0 + row0 * wyc;
    acc1 = acc1 + row1 * wyc;
  }

  if (anySolid) {
    let b0 = mix(mix(c00.h0, c10.h0, tx), mix(c01.h0, c11.h0, tx), ty);
    let b1 = mix(mix(c00.h1, c10.h1, tx), mix(c01.h1, c11.h1, tx), ty);
    return Ink8(max(vec4<f32>(0.0), b0), max(vec4<f32>(0.0), b1));
  }

  let lo0 = min(min(c00.h0, c10.h0), min(c01.h0, c11.h0));
  let hi0 = max(max(c00.h0, c10.h0), max(c01.h0, c11.h0));
  let lo1 = min(min(c00.h1, c10.h1), min(c01.h1, c11.h1));
  let hi1 = max(max(c00.h1, c10.h1), max(c01.h1, c11.h1));
  return Ink8(clamp(acc0, lo0, hi0), clamp(acc1, lo1, hi1));
}

// ---------------------------------------------------------------------------
// Mixwell Cylindrical-Tine RDF Math (James & James, SIGGRAPH 2026, MIT)
// ---------------------------------------------------------------------------

const MIXWELL_CORE_ALPHA: f32 = 0.20;
const MIXWELL_RD1D_CORE_EPS: f32 = 0.0241;
// Pre-filter band matches smooth core radius (0.20r) + 0.75px sub-pixel pad so outer flanks
// stay sharp 1-tap while all high-stretch core trajectories remain covered (0/20 detached dots).
const MIXWELL_SS_RADIUS_FACTOR: f32 = 0.20;
const MIXWELL_SS_PIXEL_PAD: f32 = 0.75;
const MIXWELL_STRETCH_BLEND5_LO: f32 = 1.5;
const MIXWELL_STRETCH_BLEND5_HI: f32 = 2.2;
const MIXWELL_STRETCH_BLEND9_LO: f32 = 2.5;
const MIXWELL_STRETCH_BLEND9_HI: f32 = 3.5;
const MIXWELL_RGSS_RAD: f32 = 0.3952847075; // hypot(0.375, 0.125)

fn rd_line_1d(height: f32, r: f32) -> f32 {
  let rr = max(r, 1e-5);
  let yRaw = abs(height) / rr;
  let eps = MIXWELL_RD1D_CORE_EPS;
  let y = sqrt(yRaw * yRaw + eps * eps);

  var dx: f32 = 0.0;
  if (y > 6.50416858646776) {
    let h = 1.0 / y;
    let h2 = h * h;
    let h3 = h * h2;
    let poly = (((6615.0 * h2 - 1960.0) * h2 + 600.0) * h2 - 192.0) * h2 + 64.0;
    dx = -(PI / 256.0) * h3 * poly;
  } else if (y > 0.8220844420096408) {
    let dy = y - 2.3;
    let num = ((((-1.01973e-7 * dy + 1.77539e-6) * dy - 0.0068946) * dy - 0.043355) * dy - 0.0937878) * dy - 0.0413839;
    let den = (((((0.00875686 * dy + 0.115772) * dy + 0.665761) * dy + 2.08615) * dy + 3.66495) * dy + 3.26035) * dy + 1.0;
    dx = num / den;
  } else {
    let z = y * y;
    let A = (((0.00015811568 * z - 0.00096477622) * z + 0.0076619254) * z - 0.16369764) * z - 0.039720771;
    let B = (((-0.00018775463 * z + 0.0010681152) * z - 0.0073242188) * z + 0.09375) * z + 0.5;
    dx = A + B * log(y);
  }
  return 2.0 * rr * dx;
}

fn mixwell_windowed_vel(v: vec2<f32>, d: vec2<f32>, eps: f32, rMax: f32) -> vec2<f32> {
  let r2 = dot(v, v);
  if (r2 >= rMax * rMax) {
    return vec2<f32>(0.0);
  }
  let e = max(eps, 1e-5);
  let e2 = e * e;
  let delta = MIXWELL_CORE_ALPHA * e;
  let d2 = delta * delta;
  let s = r2 + e2;
  let q = r2 + d2;
  let invSqrtS = inverseSqrt(s);
  let sqrtQ = sqrt(q);
  // Smooth C^infinity streamfunction psi_alpha = (d x v) * (1 - sqrt(r^2 + delta^2) / sqrt(r^2 + e^2))
  // whose curl is identically divergence-free (det J === 1) with finite u(0) = (1 - alpha) * d.
  let f = 1.0 - sqrtQ * invSqrtS;
  let df = -0.5 * (e2 - d2) * invSqrtS / (sqrtQ * s);
  let crossVD = -v.x * d.y + v.y * d.x;
  let kd = f * d + (2.0 * crossVD * df) * vec2<f32>(v.y, -v.x);

  let rIn = 0.5 * rMax;
  if (r2 <= rIn * rIn) {
    return kd;
  }

  let R = sqrt(r2);
  let invR = 1.0 / max(R, 1e-6);
  let span = max(rMax - rIn, 1e-6);
  let t = (R - rIn) / span;
  let om = 1.0 - t;
  let t2 = t * t;
  let t3 = t2 * t;
  // C^3 septic taper from 1 -> 0 so u = curl(w * psi_alpha) is C^2 smooth and identically divergence-free
  let w = 1.0 - t3 * t * (35.0 - 84.0 * t + 70.0 * t2 - 20.0 * t3);
  let dwdr = (-140.0 * t3 * om * om * om) / span;
  let psi = crossVD * f;
  let corr = psi * dwdr * invR;
  return w * kd + corr * vec2<f32>(v.y, -v.x);
}

fn eval_mixwell_boundary_vel(
  p: vec2<f32>,
  b: vec2<f32>,
  vel: vec2<f32>,
  radius: f32,
  rMax: f32,
  bcX: u32,
  bcY: u32,
) -> vec2<f32> {
  if ((bcX == 1u && (b.x < 0.0 || b.x > 1.0)) || (bcY == 1u && (b.y < 0.0 || b.y > 1.0))) {
    return vec2<f32>(0.0);
  }
  let needMirrorX = (bcX == 1u) && (p.x < rMax || p.x > 1.0 - rMax);
  let needMirrorY = (bcY == 1u) && (p.y < rMax || p.y > 1.0 - rMax);
  let nX = select(1u, 2u, needMirrorX);
  let nY = select(1u, 2u, needMirrorY);
  let mirrorBx = select(2.0 - b.x, -b.x, b.x < 0.5);
  let mirrorBy = select(2.0 - b.y, -b.y, b.y < 0.5);

  var acc = vec2<f32>(0.0);
  for (var ix = 0u; ix < nX; ix = ix + 1u) {
    let imgBx = select(mirrorBx, b.x, ix == 0u);
    let imgVx = select(-vel.x, vel.x, ix == 0u);
    let dx = select(p.x - imgBx, wrap_delta(p.x - imgBx), bcX == 0u);
    if (abs(dx) >= rMax) {
      continue;
    }
    for (var iy = 0u; iy < nY; iy = iy + 1u) {
      let imgBy = select(mirrorBy, b.y, iy == 0u);
      let imgVy = select(-vel.y, vel.y, iy == 0u);
      let dy = select(p.y - imgBy, wrap_delta(p.y - imgBy), bcY == 0u);
      if (dx * dx + dy * dy >= rMax * rMax) {
        continue;
      }
      acc = acc + mixwell_windowed_vel(vec2<f32>(dx, dy), vec2<f32>(imgVx, imgVy), radius, rMax);
    }
  }
  return acc;
}

fn boundary_dist(p: vec2<f32>, b: vec2<f32>, bcX: u32, bcY: u32) -> f32 {
  let dx = select(p.x - b.x, wrap_delta(p.x - b.x), bcX == 0u);
  let dy = select(p.y - b.y, wrap_delta(p.y - b.y), bcY == 0u);
  return length(vec2<f32>(dx, dy));
}

fn sample_stroke_pos(st: CombStrokeMeta, t: f32) -> vec2<f32> {
  let tc = clamp(t, 0.0, 1.0);
  let off = st.ptOffset;
  if (st.ptCount == 2u) {
    return mix(strokePts[off].xy, strokePts[off + 1u].xy, tc);
  }
  let targetDist = tc * st.totalLen;
  var lo = 0u;
  var hi = st.ptCount - 2u;
  for (var iter = 0u; iter < 20u; iter = iter + 1u) {
    if (lo >= hi) {
      break;
    }
    let mid = (lo + hi) >> 1u;
    if (targetDist > strokePts[off + mid + 1u].z) {
      lo = mid + 1u;
    } else {
      hi = mid;
    }
  }
  let p0 = strokePts[off + lo];
  let p1 = strokePts[off + lo + 1u];
  let segLen = max(p1.z - p0.z, 1e-8);
  let alpha = clamp((targetDist - p0.z) / segLen, 0.0, 1.0);
  return mix(p0.xy, p1.xy, alpha);
}

fn axis_near_bounds(p: f32, lo: f32, hi: f32, pad: f32, bc: u32) -> bool {
  if (bc == 0u) {
    if (hi - lo + 2.0 * pad >= 1.0) {
      return true;
    }
    let mid = 0.5 * (lo + hi);
    let half = 0.5 * (hi - lo) + pad;
    return abs(wrap_delta(p - mid)) <= half;
  }
  return p >= lo - pad && p <= hi + pad;
}

fn sample_comb_ink(p: vec2<f32>, cid: u32, m: u32, simN: u32, bcX: u32, bcY: u32) -> Ink8 {
  if (is_solid_tray(p.x, p.y, simN, bcX, bcY)) {
    return read_ink_in(cid);
  }
  return sample_ink_catmull(p.x, p.y, m, simN, bcX, bcY);
}

fn ss_offset(idx: u32) -> vec2<f32> {
  switch (idx) {
    // Tier 1: 4 RGSS offsets (paired with center => 5-tap average)
    case 0u: { return vec2<f32>(-0.375, -0.125); }
    case 1u: { return vec2<f32>(0.125, -0.375); }
    case 2u: { return vec2<f32>(-0.125, 0.375); }
    case 3u: { return vec2<f32>(0.375, 0.125); }
    // Tier 2: 4 complementary mirrored RGSS offsets (combined => 9-tap symmetric stencil)
    case 4u: { return vec2<f32>(-0.125, -0.375); }
    case 5u: { return vec2<f32>(0.375, -0.125); }
    case 6u: { return vec2<f32>(-0.375, 0.125); }
    default: { return vec2<f32>(0.125, 0.375); }
  }
}

fn normalize_tray_point(p: vec2<f32>, bcX: u32, bcY: u32) -> vec2<f32> {
  let px = select(clamp(p.x, 0.0, 1.0), wrap_unit(p.x), bcX == 0u);
  let py = select(clamp(p.y, 0.0, 1.0), wrap_unit(p.y), bcY == 0u);
  return vec2<f32>(px, py);
}

// ---------------------------------------------------------------------------
// Entry 1: Deferred Analytic Mixwell Comb Chain (Infinite 1D & General RK2)
// Evaluates consecutive analytic comb passes in continuous float32 from newest
// to oldest and samples untouched dyeInit once with stretch-gated 2-tier SS.
// ---------------------------------------------------------------------------

fn eval_infinite_shift(
  perpCoord: f32,
  perpBc: u32,
  strokeStart: u32,
  strokeCount: u32,
  invM: f32,
  trackSuper: bool,
) -> vec2<f32> {
  var shift: f32 = 0.0;
  var needSuper: f32 = 0.0;
  let strokeEnd = strokeStart + strokeCount;
  for (var k = strokeStart; k < strokeEnd; k = k + 1u) {
    let st = strokeMeta[k];
    let c0 = st.minX;      // perpendicular line coordinate
    let dirSign = st.maxX; // +1 or -1
    let ssThresh = MIXWELL_SS_RADIUS_FACTOR * st.radius + MIXWELL_SS_PIXEL_PAD * invM;
    if (perpBc == 0u) {
      let dBase = wrap_delta(perpCoord - c0);
      if (trackSuper && abs(dBase) < ssThresh) {
        needSuper = 1.0;
      }
      for (var img = -1; img <= 1; img = img + 1) {
        shift = shift + rd_line_1d(abs(dBase + f32(img)), st.radius) * dirSign;
      }
    } else if (c0 >= 0.0 && c0 <= 1.0) {
      let dist = abs(perpCoord - c0);
      if (trackSuper && dist < ssThresh) {
        needSuper = 1.0;
      }
      shift = shift + rd_line_1d(dist, st.radius) * dirSign;
    }
  }
  return vec2<f32>(shift, needSuper);
}

const MAX_NEAR_STROKES: u32 = 16u;
const NEAR_REBUILD_MARGIN: f32 = 0.045;
const RK_EVAL_MARGIN: f32 = 0.025;

fn trace_mixwell_pullback(
  pStart: vec2<f32>,
  strokeStart: u32,
  strokeCount: u32,
  bcX: u32,
  bcY: u32,
  invM: f32,
  trackSuper: bool,
) -> vec3<f32> {
  // Build exact per-pixel nearby-stroke list within (rMax + NEAR_REBUILD_MARGIN) of pAnchor.
  // Automatically rebuilds if p drifts >= 0.45 * NEAR_REBUILD_MARGIN from pAnchor, and falls back
  // to scanning all strokes in [strokeStart, strokeEnd) if > MAX_NEAR_STROKES overlap (zero approximation).
  var nearIdx: array<u32, 16>;
  var nearB0: array<vec2<f32>, 16>;
  var nearR: array<f32, 16>;
  var actIdx: array<u32, 16>;
  var actB0: array<vec2<f32>, 16>;
  var actDb: array<vec2<f32>, 16>;

  let strokeEnd = strokeStart + strokeCount;
  var nearCount: u32 = 0u;
  var useNearList = true;
  var pAnchor = pStart;
  var anyExactNear = false;
  for (var k = strokeStart; k < strokeEnd; k = k + 1u) {
    let rMax = strokeMeta[k].rMax;
    let minX = strokeMeta[k].minX;
    let maxX = strokeMeta[k].maxX;
    let minY = strokeMeta[k].minY;
    let maxY = strokeMeta[k].maxY;
    let pad = rMax + NEAR_REBUILD_MARGIN;
    if (axis_near_bounds(pStart.x, minX, maxX, pad, bcX) && axis_near_bounds(pStart.y, minY, maxY, pad, bcY)) {
      if (axis_near_bounds(pStart.x, minX, maxX, rMax, bcX) && axis_near_bounds(pStart.y, minY, maxY, rMax, bcY)) {
        anyExactNear = true;
      }
      if (useNearList) {
        if (nearCount < MAX_NEAR_STROKES) {
          nearIdx[nearCount] = k;
          nearCount = nearCount + 1u;
        } else {
          useNearList = false;
        }
      }
    }
  }
  // Exact all-or-nothing initial early-out: if outside every stroke's padded AABB, u(pStart, t) === 0
  if (!anyExactNear) {
    return vec3<f32>(pStart.x, pStart.y, 0.0);
  }

  var p = pStart;
  var t: f32 = 1.0;
  var needSuper = false;

  for (var iter = 0u; iter < MIXWELL_MAX_STEPS; iter = iter + 1u) {
    if (t <= 1e-6) {
      break;
    }

    if (useNearList && boundary_dist(p, pAnchor, bcX, bcY) >= 0.45 * NEAR_REBUILD_MARGIN) {
      pAnchor = p;
      nearCount = 0u;
      for (var k = strokeStart; k < strokeEnd; k = k + 1u) {
        let pad = strokeMeta[k].rMax + NEAR_REBUILD_MARGIN;
        if (
          axis_near_bounds(pAnchor.x, strokeMeta[k].minX, strokeMeta[k].maxX, pad, bcX) &&
          axis_near_bounds(pAnchor.y, strokeMeta[k].minY, strokeMeta[k].maxY, pad, bcY)
        ) {
          if (nearCount < MAX_NEAR_STROKES) {
            nearIdx[nearCount] = k;
            nearCount = nearCount + 1u;
          } else {
            useNearList = false;
            break;
          }
        }
      }
      if (useNearList && nearCount == 0u) {
        break;
      }
    }

    var dt = t;
    var minGap = t;
    let scanCount = select(strokeCount, nearCount, useNearList);
    for (var j = 0u; j < scanCount; j = j + 1u) {
      let k = select(strokeStart + j, nearIdx[j], useNearList);
      let rMax = strokeMeta[k].rMax;
      if (
        !axis_near_bounds(p.x, strokeMeta[k].minX, strokeMeta[k].maxX, rMax, bcX) ||
        !axis_near_bounds(p.y, strokeMeta[k].minY, strokeMeta[k].maxY, rMax, bcY)
      ) {
        if (useNearList) {
          nearR[j] = -1.0; // outside tight AABB; check RK_EVAL_MARGIN only if step is active
        }
        continue;
      }
      let st = strokeMeta[k];
      let b0 = sample_stroke_pos(st, t);
      let R = boundary_dist(p, b0, bcX, bcY);
      if (useNearList) {
        nearB0[j] = b0;
        nearR[j] = R;
      }
      if (trackSuper && !needSuper && R < MIXWELL_SS_RADIUS_FACTOR * st.radius + MIXWELL_SS_PIXEL_PAD * invM) {
        needSuper = true;
      }
      let invLen = 1.0 / max(st.totalLen, 1e-6);
      minGap = min(minGap, (R - rMax) * invLen);
      let dtStroke = MIXWELL_ADAPTIVE_STEP_FACTOR * max(st.radius, R) * invLen;
      dt = min(dt, dtStroke);
    }
    let minFloor = t / f32(MIXWELL_MAX_STEPS - iter);
    // Exact zero-velocity skip: because |db/dt| <= totalLen (arc-length parameterized) and
    // walled mirror images are always >= real-tine distance for p, b in [0, 1]^2, u(p, t') === 0
    // identically across [t - minGap, t] whenever every stroke has R - rMax > 0.
    if (minGap >= t) {
      break;
    }
    if (minGap > max(1e-4, 0.5 * minFloor)) {
      t = max(0.0, t - minGap * 0.98);
      continue;
    }

    dt = min(t, max(minFloor, dt));
    let tNext = max(0.0, t - dt);

    var actCount: u32 = 0u;
    if (useNearList) {
      for (var j = 0u; j < nearCount; j = j + 1u) {
        let k = nearIdx[j];
        let rMax = strokeMeta[k].rMax;
        let maxReach = rMax + strokeMeta[k].totalLen * dt + RK_EVAL_MARGIN;
        var R = nearR[j];
        var b0 = nearB0[j];
        if (R < 0.0) {
          let pad = rMax + RK_EVAL_MARGIN;
          if (
            !axis_near_bounds(p.x, strokeMeta[k].minX, strokeMeta[k].maxX, pad, bcX) ||
            !axis_near_bounds(p.y, strokeMeta[k].minY, strokeMeta[k].maxY, pad, bcY)
          ) {
            continue;
          }
          let st = strokeMeta[k];
          b0 = sample_stroke_pos(st, t);
          R = boundary_dist(p, b0, bcX, bcY);
        }
        if (R > maxReach) {
          continue;
        }
        let st = strokeMeta[k];
        let b1 = sample_stroke_pos(st, tNext);
        actIdx[actCount] = k;
        actB0[actCount] = b0;
        actDb[actCount] = b1 - b0;
        actCount = actCount + 1u;
      }
    }

    // Compact 2-stage RK2 midpoint loop (single call site to eval_mixwell_boundary_vel for SwiftShader)
    var pEval = p;
    var disp = vec2<f32>(0.0);
    var stageUseFast = useNearList;
    for (var stage = 0u; stage < 2u; stage = stage + 1u) {
      var uSum = vec2<f32>(0.0);
      let halfShift = select(0.5, 0.0, stage == 0u);
      let rkCount = select(strokeCount, actCount, stageUseFast);
      for (var j = 0u; j < rkCount; j = j + 1u) {
        var k: u32;
        var b0: vec2<f32>;
        var db: vec2<f32>;
        var stRadius: f32;
        var stRMax: f32;
        if (stageUseFast) {
          k = actIdx[j];
          b0 = actB0[j];
          db = actDb[j];
          stRadius = strokeMeta[k].radius;
          stRMax = strokeMeta[k].rMax;
        } else {
          k = strokeStart + j;
          stRMax = strokeMeta[k].rMax;
          if (
            !axis_near_bounds(pEval.x, strokeMeta[k].minX, strokeMeta[k].maxX, stRMax, bcX) ||
            !axis_near_bounds(pEval.y, strokeMeta[k].minY, strokeMeta[k].maxY, stRMax, bcY)
          ) {
            continue;
          }
          let st = strokeMeta[k];
          b0 = sample_stroke_pos(st, t);
          let b1 = sample_stroke_pos(st, tNext);
          db = b1 - b0;
          stRadius = st.radius;
        }
        let bEval = b0 + halfShift * db;
        uSum = uSum + eval_mixwell_boundary_vel(pEval, bEval, db, stRadius, stRMax, bcX, bcY);
      }
      if (stage == 0u) {
        pEval = p + 0.5 * uSum;
        if (bcX == 1u) {
          pEval.x = clamp(pEval.x, 0.0, 1.0);
        }
        if (bcY == 1u) {
          pEval.y = clamp(pEval.y, 0.0, 1.0);
        }
        // Preserve zero-approximation exactness when overlapping/large-radius strokes carry pEval
        // beyond RK_EVAL_MARGIN from p or NEAR_REBUILD_MARGIN from pAnchor.
        if (
          stageUseFast &&
          (boundary_dist(pEval, p, bcX, bcY) > RK_EVAL_MARGIN ||
            boundary_dist(pEval, pAnchor, bcX, bcY) >= NEAR_REBUILD_MARGIN)
        ) {
          stageUseFast = false;
        }
      } else {
        disp = uSum;
      }
    }

    p = p + disp;
    if (bcX == 1u) {
      p.x = clamp(p.x, 0.0, 1.0);
    }
    if (bcY == 1u) {
      p.y = clamp(p.y, 0.0, 1.0);
    }
    t = tNext;
  }

  return vec3<f32>(p.x, p.y, select(0.0, 1.0, needSuper));
}

fn trace_comb_chain(
  pStart: vec2<f32>,
  passCount: u32,
  invM: f32,
  trackSuper: bool,
) -> vec3<f32> {
  var p = pStart;
  var needSuper = false;
  for (var rev = 0u; rev < passCount; rev = rev + 1u) {
    let passIdx = passCount - 1u - rev;
    let pm = passMeta[passIdx];
    if (pm.strokeCount == 0u) {
      continue;
    }
    if (pm.kind == 1u) {
      let isXAxis = (pm.axis == 0u);
      let perpBc = select(pm.bcX, pm.bcY, isXAxis);
      let perpCoord = select(p.x, p.y, isXAxis);
      let ev = eval_infinite_shift(
        perpCoord,
        perpBc,
        pm.strokeStart,
        pm.strokeCount,
        invM,
        trackSuper && !needSuper,
      );
      p = p + select(vec2<f32>(0.0, ev.x), vec2<f32>(ev.x, 0.0), isXAxis);
      if (ev.y > 0.5) {
        needSuper = true;
      }
    } else {
      let res = trace_mixwell_pullback(
        p,
        pm.strokeStart,
        pm.strokeCount,
        pm.bcX,
        pm.bcY,
        invM,
        trackSuper && !needSuper,
      );
      p = res.xy;
      if (res.z > 0.5) {
        needSuper = true;
      }
    }
    p = normalize_tray_point(p, pm.bcX, pm.bcY);
  }
  return vec3<f32>(p.x, p.y, select(0.0, 1.0, needSuper));
}

fn trace_infinite_chain(
  pStart: vec2<f32>,
  passCount: u32,
  invM: f32,
  trackSuper: bool,
) -> vec3<f32> {
  var p = pStart;
  var needSuper = false;
  for (var rev = 0u; rev < passCount; rev = rev + 1u) {
    let passIdx = passCount - 1u - rev;
    let pm = passMeta[passIdx];
    if (pm.strokeCount == 0u) {
      continue;
    }
    let isXAxis = (pm.axis == 0u);
    let perpBc = select(pm.bcX, pm.bcY, isXAxis);
    let perpCoord = select(p.x, p.y, isXAxis);
    let ev = eval_infinite_shift(
      perpCoord,
      perpBc,
      pm.strokeStart,
      pm.strokeCount,
      invM,
      trackSuper && !needSuper,
    );
    p = p + select(vec2<f32>(0.0, ev.x), vec2<f32>(ev.x, 0.0), isXAxis);
    if (ev.y > 0.5) {
      needSuper = true;
    }
    p = normalize_tray_point(p, pm.bcX, pm.bcY);
  }
  return vec3<f32>(p.x, p.y, select(0.0, 1.0, needSuper));
}

@compute @workgroup_size(8, 8)
fn apply_comb_infinite_chain_pass(@builtin(global_invocation_id) gid: vec3<u32>) {
  let m = combParams.inkRes;
  let gy = gid.y + combParams.rowOffset;
  if (gid.x >= m || gy >= m) {
    return;
  }
  let cid = idx_cell(gid.x, gy, m);
  let passCount = combParams.passCount;
  if (passCount == 0u || is_solid_ink_cell(gid.x, gy, m, combParams.simRes)) {
    write_ink_out(cid, read_ink_in(cid));
    return;
  }

  let mf = f32(m);
  let invM = 1.0 / mf;
  let p0 = vec2<f32>((f32(gid.x) + 0.5) * invM, (f32(gy) + 0.5) * invM);
  let bcX = combParams.bcX;
  let bcY = combParams.bcY;

  var centerPos = p0;
  var centerTap = Ink8(vec4<f32>(0.0), vec4<f32>(0.0));
  var subPos: array<vec2<f32>, 4>;
  var maxSubDist: f32 = 0.0;
  var sum9_0 = vec4<f32>(0.0);
  var sum9_1 = vec4<f32>(0.0);
  var out0 = vec4<f32>(0.0);
  var out1 = vec4<f32>(0.0);
  var blend9: f32 = 0.0;

  for (var s = 0u; s < 9u; s = s + 1u) {
    let pEval = select(p0 + ss_offset(s - 1u) * invM, p0, s == 0u);
    let traced = trace_infinite_chain(pEval, passCount, invM, s == 0u);
    if (s == 0u) {
      centerPos = traced.xy;
      centerTap = sample_comb_ink(centerPos, cid, m, combParams.simRes, bcX, bcY);
      if (traced.z < 0.5) {
        write_ink_out(cid, centerTap);
        return;
      }
    } else if (s <= 4u) {
      subPos[s - 1u] = traced.xy;
      maxSubDist = max(maxSubDist, boundary_dist(traced.xy, centerPos, bcX, bcY));
      if (s == 2u && maxSubDist <= 1.25 * MIXWELL_RGSS_RAD * invM) {
        write_ink_out(cid, centerTap);
        return;
      }
      if (s == 4u) {
        let stretch = maxSubDist / (MIXWELL_RGSS_RAD * invM);
        let blend5 = smoothstep(MIXWELL_STRETCH_BLEND5_LO, MIXWELL_STRETCH_BLEND5_HI, stretch);
        if (blend5 <= 1e-5) {
          write_ink_out(cid, centerTap);
          return;
        }
        sum9_0 = centerTap.h0;
        sum9_1 = centerTap.h1;
        for (var k = 0u; k < 4u; k = k + 1u) {
          let tap = sample_comb_ink(subPos[k], cid, m, combParams.simRes, bcX, bcY);
          sum9_0 = sum9_0 + tap.h0;
          sum9_1 = sum9_1 + tap.h1;
        }
        out0 = mix(centerTap.h0, sum9_0 * 0.2, blend5);
        out1 = mix(centerTap.h1, sum9_1 * 0.2, blend5);
        if (stretch <= MIXWELL_STRETCH_BLEND9_LO) {
          write_ink_out(cid, Ink8(out0, out1));
          return;
        }
        blend9 = smoothstep(MIXWELL_STRETCH_BLEND9_LO, MIXWELL_STRETCH_BLEND9_HI, stretch);
      }
    } else {
      let tap = sample_comb_ink(traced.xy, cid, m, combParams.simRes, bcX, bcY);
      sum9_0 = sum9_0 + tap.h0;
      sum9_1 = sum9_1 + tap.h1;
    }
  }

  let inv9: f32 = 1.0 / 9.0;
  write_ink_out(cid, Ink8(mix(out0, sum9_0 * inv9, blend9), mix(out1, sum9_1 * inv9, blend9)));
}

@compute @workgroup_size(8, 8)
fn apply_comb_chain_pass(@builtin(global_invocation_id) gid: vec3<u32>) {
  let m = combParams.inkRes;
  let gy = gid.y + combParams.rowOffset;
  if (gid.x >= m || gy >= m) {
    return;
  }
  let cid = idx_cell(gid.x, gy, m);
  let passCount = combParams.passCount;
  if (passCount == 0u || is_solid_ink_cell(gid.x, gy, m, combParams.simRes)) {
    write_ink_out(cid, read_ink_in(cid));
    return;
  }

  let mf = f32(m);
  let invM = 1.0 / mf;
  let p0 = vec2<f32>((f32(gid.x) + 0.5) * invM, (f32(gy) + 0.5) * invM);
  let bcX = combParams.bcX;
  let bcY = combParams.bcY;

  var centerPos = p0;
  var centerTap = Ink8(vec4<f32>(0.0), vec4<f32>(0.0));
  var subPos: array<vec2<f32>, 4>;
  var maxSubDist: f32 = 0.0;
  var sum9_0 = vec4<f32>(0.0);
  var sum9_1 = vec4<f32>(0.0);
  var out0 = vec4<f32>(0.0);
  var out1 = vec4<f32>(0.0);
  var blend9: f32 = 0.0;

  // Single call site to trace_comb_chain avoids 3x function inlining/register bloat on software & mobile GPUs.
  for (var s = 0u; s < 9u; s = s + 1u) {
    let pEval = select(p0 + ss_offset(s - 1u) * invM, p0, s == 0u);
    let traced = trace_comb_chain(pEval, passCount, invM, s == 0u);
    if (s == 0u) {
      centerPos = traced.xy;
      centerTap = sample_comb_ink(centerPos, cid, m, combParams.simRes, bcX, bcY);
      if (traced.z < 0.5) {
        write_ink_out(cid, centerTap);
        return;
      }
    } else if (s <= 4u) {
      subPos[s - 1u] = traced.xy;
      maxSubDist = max(maxSubDist, boundary_dist(traced.xy, centerPos, bcX, bcY));
      if (s == 2u && maxSubDist <= 1.25 * MIXWELL_RGSS_RAD * invM) {
        write_ink_out(cid, centerTap);
        return;
      }
      if (s == 4u) {
        let stretch = maxSubDist / (MIXWELL_RGSS_RAD * invM);
        let blend5 = smoothstep(MIXWELL_STRETCH_BLEND5_LO, MIXWELL_STRETCH_BLEND5_HI, stretch);
        if (blend5 <= 1e-5) {
          write_ink_out(cid, centerTap);
          return;
        }
        sum9_0 = centerTap.h0;
        sum9_1 = centerTap.h1;
        for (var k = 0u; k < 4u; k = k + 1u) {
          let tap = sample_comb_ink(subPos[k], cid, m, combParams.simRes, bcX, bcY);
          sum9_0 = sum9_0 + tap.h0;
          sum9_1 = sum9_1 + tap.h1;
        }
        out0 = mix(centerTap.h0, sum9_0 * 0.2, blend5);
        out1 = mix(centerTap.h1, sum9_1 * 0.2, blend5);
        if (stretch <= MIXWELL_STRETCH_BLEND9_LO) {
          write_ink_out(cid, Ink8(out0, out1));
          return;
        }
        blend9 = smoothstep(MIXWELL_STRETCH_BLEND9_LO, MIXWELL_STRETCH_BLEND9_HI, stretch);
      }
    } else {
      let tap = sample_comb_ink(traced.xy, cid, m, combParams.simRes, bcX, bcY);
      sum9_0 = sum9_0 + tap.h0;
      sum9_1 = sum9_1 + tap.h1;
    }
  }

  let inv9: f32 = 1.0 / 9.0;
  write_ink_out(cid, Ink8(mix(out0, sum9_0 * inv9, blend9), mix(out1, sum9_1 * inv9, blend9)));
}

// ---------------------------------------------------------------------------
// Entries 3 & 4: Hybrid Mode Fluid Wake Injection along Comb Strokes
// ---------------------------------------------------------------------------

fn compute_comb_wake_vel(pos: vec2<f32>) -> vec2<f32> {
  let count = combParams.strokeCount;
  let bcX = combParams.bcX;
  let bcY = combParams.bcY;
  let wakeStrength = combParams.strength;
  let invN = 1.0 / f32(combParams.simRes);

  var acc = vec2<f32>(0.0);
  for (var k = 0u; k < count; k = k + 1u) {
    let st = strokeMeta[k];
    let sigma = max(1.6 * st.radius, 1.2 * invN);
    let pad = 3.5 * sigma;
    if (
      !axis_near_bounds(pos.x, st.minX, st.maxX, pad, bcX) ||
      !axis_near_bounds(pos.y, st.minY, st.maxY, pad, bcY)
    ) {
      continue;
    }

    let off = st.ptOffset;
    let segCount = st.ptCount - 1u;
    var bestD2: f32 = 1e9;
    var bestDir = vec2<f32>(0.0);
    var bestFrac: f32 = 0.0;

    for (var s = 0u; s < segCount; s = s + 1u) {
      let a = strokePts[off + s];
      let b = strokePts[off + s + 1u];
      let seg = b.xy - a.xy;
      let segL2 = dot(seg, seg);
      if (segL2 <= 1e-10) {
        continue;
      }
      // Wrap relative to segment midpoint so segments up to length 1.0 (e.g. full-span periodic combs)
      // never lose their trailing half across the +/-0.5 periodic cut.
      let mid = 0.5 * (a.xy + b.xy);
      var pm = pos - mid;
      if (bcX == 0u) {
        pm.x = wrap_delta(pm.x);
      }
      if (bcY == 0u) {
        pm.y = wrap_delta(pm.y);
      }
      let pa = pm + 0.5 * seg;
      let h = clamp(dot(pa, seg) / segL2, 0.0, 1.0);
      let closest = a.xy + h * seg;
      if ((bcX == 1u && (closest.x < 0.0 || closest.x > 1.0)) || (bcY == 1u && (closest.y < 0.0 || closest.y > 1.0))) {
        continue;
      }
      let diff = pa - h * seg;
      let d2 = dot(diff, diff);
      if (d2 < bestD2) {
        bestD2 = d2;
        bestDir = seg * inverseSqrt(segL2);
        bestFrac = (a.z + h * (b.z - a.z)) / max(st.totalLen, 1e-6);
      }
    }

    if (bestD2 < pad * pad) {
      // Weight wake toward trailing end of finite strokes (0.35 -> 1.0), keeping infinite strokes seamless
      let trail = select(0.35 + 0.65 * bestFrac, 0.75, (st.flags & 1u) != 0u);
      let w = exp(-bestD2 / (2.0 * sigma * sigma));
      acc = acc + bestDir * (wakeStrength * st.speed * trail * w);
    }
  }
  return acc;
}

@compute @workgroup_size(8, 8)
fn inject_comb_wake_u(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n = combParams.simRes;
  if (gid.x > n || gid.y >= n) {
    return;
  }
  if (combParams.bcX == 1u && (gid.x == 0u || gid.x == n)) {
    return;
  }
  if (combParams.bcX == 2u && gid.x == 0u) {
    return;
  }
  let leftX = select(gid.x - 1u, n - 1u, gid.x == 0u);
  let rightX = select(gid.x, 0u, gid.x == n);
  let solidL = (gid.x > 0u || combParams.bcX == 0u) && solid[idx_cell(leftX, gid.y, n)] > 0.5;
  let solidR = (gid.x < n || combParams.bcX == 0u) && solid[idx_cell(rightX, gid.y, n)] > 0.5;
  if (solidL || solidR) {
    return;
  }

  let nf = f32(n);
  let faceI = select(gid.x, 0u, combParams.bcX == 0u && gid.x == n);
  let pos = vec2<f32>(f32(faceI) / nf, (f32(gid.y) + 0.5) / nf);
  let vel = compute_comb_wake_vel(pos);
  let id = idx_u(gid.x, gid.y, n);
  u_buf[id] = u_buf[id] + vel.x;
}

@compute @workgroup_size(8, 8)
fn inject_comb_wake_v(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n = combParams.simRes;
  if (gid.x >= n || gid.y > n) {
    return;
  }
  if (combParams.bcY == 1u && (gid.y == 0u || gid.y == n)) {
    return;
  }
  if (combParams.bcY == 2u && gid.y == 0u) {
    return;
  }
  let botY = select(gid.y - 1u, n - 1u, gid.y == 0u);
  let topY = select(gid.y, 0u, gid.y == n);
  let solidB = (gid.y > 0u || combParams.bcY == 0u) && solid[idx_cell(gid.x, botY, n)] > 0.5;
  let solidT = (gid.y < n || combParams.bcY == 0u) && solid[idx_cell(gid.x, topY, n)] > 0.5;
  if (solidB || solidT) {
    return;
  }

  let nf = f32(n);
  let faceJ = select(gid.y, 0u, combParams.bcY == 0u && gid.y == n);
  let pos = vec2<f32>((f32(gid.x) + 0.5) / nf, f32(faceJ) / nf);
  let vel = compute_comb_wake_vel(pos);
  let id = idx_v(gid.x, gid.y, n);
  v_buf[id] = v_buf[id] + vel.y;
}

// ---------------------------------------------------------------------------
// Entries 5 & 6: Physical Mode Immersed-Boundary Moving Cylindrical Tines
// strokePts[2*k] stores vec4(x0, y0, x1, y1) (swept capsule segment for current substep);
// strokePts[2*k + 1] stores vec4(vx, vy, 0.0, 0.0); strokeMeta[k].radius stores tine radius.
// ---------------------------------------------------------------------------

fn eval_moving_tines_target(pos: vec2<f32>) -> vec3<f32> {
  let count = combParams.strokeCount;
  let bcX = combParams.bcX;
  let bcY = combParams.bcY;
  let invN = 1.0 / f32(combParams.simRes);

  var vSum = vec2<f32>(0.0);
  var wSum: f32 = 0.0;
  for (var k = 0u; k < count; k = k + 1u) {
    let segEnd = strokePts[k * 2u];
    let velRec = strokePts[k * 2u + 1u];
    let p0 = segEnd.xy;
    let p1 = segEnd.zw;
    let seg = p1 - p0;
    let segL2 = dot(seg, seg);
    let mid = 0.5 * (p0 + p1);

    let sigma = max(1.4 * strokeMeta[k].radius, 1.2 * invN);
    let pad = 3.2 * sigma;

    var pm = pos - mid;
    if (bcX == 0u) {
      pm.x = wrap_delta(pm.x);
    }
    if (bcY == 0u) {
      pm.y = wrap_delta(pm.y);
    }
    if (abs(pm.x) >= 0.5 * abs(seg.x) + pad || abs(pm.y) >= 0.5 * abs(seg.y) + pad) {
      continue;
    }

    var h: f32 = 0.5;
    var diff = pm;
    if (segL2 > 1e-10) {
      let pa = pm + 0.5 * seg;
      h = clamp(dot(pa, seg) / segL2, 0.0, 1.0);
      diff = pa - h * seg;
    }
    let closest = p0 + h * seg;
    if ((bcX == 1u && (closest.x < 0.0 || closest.x > 1.0)) || (bcY == 1u && (closest.y < 0.0 || closest.y > 1.0))) {
      continue;
    }

    let d2 = dot(diff, diff);
    if (d2 >= pad * pad) {
      continue;
    }
    let w = exp(-d2 / (sigma * sigma));
    vSum = vSum + velRec.xy * w;
    wSum = wSum + w;
  }
  if (wSum <= 1e-6) {
    return vec3<f32>(0.0);
  }
  return vec3<f32>(vSum / wSum, min(wSum * combParams.strength, 0.92));
}

@compute @workgroup_size(8, 8)
fn inject_comb_tines_u(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n = combParams.simRes;
  if (gid.x > n || gid.y >= n) {
    return;
  }
  if (combParams.bcX == 1u && (gid.x == 0u || gid.x == n)) {
    return;
  }
  if (combParams.bcX == 2u && gid.x == 0u) {
    return;
  }
  let leftX = select(gid.x - 1u, n - 1u, gid.x == 0u);
  let rightX = select(gid.x, 0u, gid.x == n);
  let solidL = (gid.x > 0u || combParams.bcX == 0u) && solid[idx_cell(leftX, gid.y, n)] > 0.5;
  let solidR = (gid.x < n || combParams.bcX == 0u) && solid[idx_cell(rightX, gid.y, n)] > 0.5;
  if (solidL || solidR) {
    return;
  }

  let nf = f32(n);
  let faceI = select(gid.x, 0u, combParams.bcX == 0u && gid.x == n);
  let pos = vec2<f32>(f32(faceI) / nf, (f32(gid.y) + 0.5) / nf);
  let res = eval_moving_tines_target(pos);
  if (res.z > 1e-6) {
    let id = idx_u(gid.x, gid.y, n);
    u_buf[id] = mix(u_buf[id], res.x, res.z);
  }
}

@compute @workgroup_size(8, 8)
fn inject_comb_tines_v(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n = combParams.simRes;
  if (gid.x >= n || gid.y > n) {
    return;
  }
  if (combParams.bcY == 1u && (gid.y == 0u || gid.y == n)) {
    return;
  }
  if (combParams.bcY == 2u && gid.y == 0u) {
    return;
  }
  let botY = select(gid.y - 1u, n - 1u, gid.y == 0u);
  let topY = select(gid.y, 0u, gid.y == n);
  let solidB = (gid.y > 0u || combParams.bcY == 0u) && solid[idx_cell(gid.x, botY, n)] > 0.5;
  let solidT = (gid.y < n || combParams.bcY == 0u) && solid[idx_cell(gid.x, topY, n)] > 0.5;
  if (solidB || solidT) {
    return;
  }

  let nf = f32(n);
  let faceJ = select(gid.y, 0u, combParams.bcY == 0u && gid.y == n);
  let pos = vec2<f32>((f32(gid.x) + 0.5) / nf, f32(faceJ) / nf);
  let res = eval_moving_tines_target(pos);
  if (res.z > 1e-6) {
    let id = idx_v(gid.x, gid.y, n);
    v_buf[id] = mix(v_buf[id], res.y, res.z);
  }
}

// ---------------------------------------------------------------------------
// Entries 7 & 8: Discrete Exact Divergence-Free 2D Curl Noise on MAC Grid
// Evaluates streamfunction psi at cell corners (i/N, j/N) so discrete curl
//   du[i,j] = N*(psi[i,j+1] - psi[i,j]), dv[i,j] = -N*(psi[i+1,j] - psi[i,j])
// satisfies div_h(du, dv) === 0 identically at every fluid cell!
// ---------------------------------------------------------------------------

fn hash2u32(ix: i32, iy: i32, seed: i32) -> u32 {
  var h = bitcast<u32>(ix) * 374761393u + bitcast<u32>(iy) * 668265263u + bitcast<u32>(seed) * 1442695041u;
  h = (h ^ (h >> 13u)) * 1274126177u;
  return h ^ (h >> 16u);
}

fn grad2_from_hash(ix: i32, iy: i32, seed: i32) -> vec2<f32> {
  let h = hash2u32(ix, iy, seed);
  let angle = (f32(h) / 4294967296.0) * TWO_PI;
  return vec2<f32>(cos(angle), sin(angle));
}

fn quintic_fade(t: f32) -> f32 {
  return t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
}

fn mod_pos_i(a: i32, m: i32) -> i32 {
  let r = a % m;
  return select(r, r + m, r < 0);
}

fn grad_noise_2d(x: f32, y: f32, periodX: i32, periodY: i32, seed: i32) -> f32 {
  let ix0 = i32(floor(x));
  let iy0 = i32(floor(y));
  let fx = x - f32(ix0);
  let fy = y - f32(iy0);

  let gx0 = select(ix0, mod_pos_i(ix0, periodX), periodX > 0);
  let gx1 = select(ix0 + 1, mod_pos_i(ix0 + 1, periodX), periodX > 0);
  let gy0 = select(iy0, mod_pos_i(iy0, periodY), periodY > 0);
  let gy1 = select(iy0 + 1, mod_pos_i(iy0 + 1, periodY), periodY > 0);

  let g00 = grad2_from_hash(gx0, gy0, seed);
  let g10 = grad2_from_hash(gx1, gy0, seed);
  let g01 = grad2_from_hash(gx0, gy1, seed);
  let g11 = grad2_from_hash(gx1, gy1, seed);

  let n00 = dot(g00, vec2<f32>(fx, fy));
  let n10 = dot(g10, vec2<f32>(fx - 1.0, fy));
  let n01 = dot(g01, vec2<f32>(fx, fy - 1.0));
  let n11 = dot(g11, vec2<f32>(fx - 1.0, fy - 1.0));

  let u = quintic_fade(fx);
  let v = quintic_fade(fy);
  return mix(mix(n00, n10, u), mix(n01, n11, u), v);
}

fn wall_ramp(coord: f32, bc: u32) -> f32 {
  if (bc == 0u) {
    return 1.0;
  }
  if (bc == 1u) {
    if (coord <= 0.0 || coord >= 1.0) {
      return 0.0;
    }
    if (coord < WALL_CURL_TAPER_WIDTH) {
      return quintic_fade(coord / WALL_CURL_TAPER_WIDTH);
    }
    if (coord > 1.0 - WALL_CURL_TAPER_WIDTH) {
      return quintic_fade((1.0 - coord) / WALL_CURL_TAPER_WIDTH);
    }
    return 1.0;
  }
  // Inflow axis (bc == 2u): taper smoothly to 0 at Dirichlet inlet coord == 0 so discrete curl
  // telescopes to exact zero divergence at column 0 / row 0 while remaining free at open outflow.
  if (coord <= 0.0) {
    return 0.0;
  }
  if (coord < WALL_CURL_TAPER_WIDTH) {
    return quintic_fade(coord / WALL_CURL_TAPER_WIDTH);
  }
  return 1.0;
}

fn corner_touches_solid(ci: u32, cj: u32, n: u32, bcX: u32, bcY: u32) -> bool {
  for (var dx = -1; dx <= 0; dx = dx + 1) {
    let ii = i32(ci) + dx;
    if (bcX != 0u && (ii < 0 || ii >= i32(n))) {
      continue;
    }
    let rx = resolve_i(ii, n, bcX == 0u);
    for (var dy = -1; dy <= 0; dy = dy + 1) {
      let jj = i32(cj) + dy;
      if (bcY != 0u && (jj < 0 || jj >= i32(n))) {
        continue;
      }
      let ry = resolve_i(jj, n, bcY == 0u);
      if (solid[idx_cell(rx, ry, n)] > 0.5) {
        return true;
      }
    }
  }
  return false;
}

fn eval_corner_psi(ci: u32, cj: u32) -> f32 {
  let n = curlParams.simRes;
  let bcX = curlParams.bcX;
  let bcY = curlParams.bcY;
  let rci = select(ci, 0u, bcX == 0u && ci == n);
  let rcj = select(cj, 0u, bcY == 0u && cj == n);
  if (corner_touches_solid(rci, rcj, n, bcX, bcY)) {
    return 0.0;
  }
  let nf = f32(n);
  let x = f32(rci) / nf;
  let y = f32(rcj) / nf;
  let freq = max(1, i32(round(curlParams.scale)));
  let ff = f32(freq);
  let pX0 = select(0, freq, bcX == 0u);
  let pY0 = select(0, freq, bcY == 0u);

  let n0 = grad_noise_2d(x * ff, y * ff, pX0, pY0, curlParams.seed);
  let seed1 = bitcast<i32>(bitcast<u32>(curlParams.seed) + 1013904223u);
  let n1 = grad_noise_2d(x * ff * 2.0, y * ff * 2.0, pX0 * 2, pY0 * 2, seed1);
  let norm = 1.0 / (TWO_PI * ff);
  let rawPsi = (n0 + 0.45 * n1) * norm;
  return wall_ramp(x, bcX) * wall_ramp(y, bcY) * rawPsi;
}

@compute @workgroup_size(8, 8)
fn apply_curl_noise_u(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n = curlParams.simRes;
  if (gid.x > n || gid.y >= n) {
    return;
  }
  if (curlParams.bcX == 1u && (gid.x == 0u || gid.x == n)) {
    return;
  }
  if (curlParams.bcX == 2u && gid.x == 0u) {
    return;
  }
  let ci = select(gid.x, 0u, curlParams.bcX == 0u && gid.x == n);
  let psiBot = eval_corner_psi(ci, gid.y);
  let psiTop = eval_corner_psi(ci, gid.y + 1u);
  let du = curlParams.strength * f32(n) * (psiTop - psiBot);
  let id = idx_u(gid.x, gid.y, n);
  u_buf[id] = u_buf[id] + du;
}

@compute @workgroup_size(8, 8)
fn apply_curl_noise_v(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n = curlParams.simRes;
  if (gid.x >= n || gid.y > n) {
    return;
  }
  if (curlParams.bcY == 1u && (gid.y == 0u || gid.y == n)) {
    return;
  }
  if (curlParams.bcY == 2u && gid.y == 0u) {
    return;
  }
  let cj = select(gid.y, 0u, curlParams.bcY == 0u && gid.y == n);
  let psiLeft = eval_corner_psi(gid.x, cj);
  let psiRight = eval_corner_psi(gid.x + 1u, cj);
  let dv = -curlParams.strength * f32(n) * (psiRight - psiLeft);
  let id = idx_v(gid.x, gid.y, n);
  v_buf[id] = v_buf[id] + dv;
}
