// Covector / Leapfrog Flow-Map (LFM) velocity advection + Boussinesq buoyancy
// References:
// - Nabizadeh et al. (SIGGRAPH 2022), "Covector Fluids": m = T^T u_0(Psi) + Duhamel forcing
// - Sun et al. (SIGGRAPH 2025), "Leapfrog Flow Maps": GPU velocity ring buffer + backward RK4

struct LfmParams {
  n: u32,
  bcX: u32,
  bcY: u32,
  wallSlip: u32,
  windowLen: u32,   // number of midpoint steps currently in ring [1..16] (or target slot for record_delta)
  uStride: u32,     // (n + 1) * n
  vStride: u32,     // n * (n + 1)
  inkRes: u32,
  damping: f32,
  inflowSpeed: f32,
  buoyancy: f32,
  stepDt: f32,
  dts: array<vec4<f32>, 4>,       // chronological dt[0..15]
  hasDelta: array<vec4<u32>, 4>,  // 1u if impulse delta duRing/dvRing[s] is non-zero
};

@group(0) @binding(0) var<uniform> params: LfmParams;
@group(0) @binding(1) var<storage, read> uRing: array<f32>;
@group(0) @binding(2) var<storage, read> vRing: array<f32>;
@group(0) @binding(3) var<storage, read> uBase: array<f32>;
@group(0) @binding(4) var<storage, read> vBase: array<f32>;
@group(0) @binding(5) var<storage, read> duRing: array<f32>;
@group(0) @binding(6) var<storage, read> dvRing: array<f32>;
@group(0) @binding(7) var<storage, read> solid: array<f32>;
@group(0) @binding(8) var<storage, read_write> outField: array<f32>;
@group(0) @binding(9) var<storage, read> dyeRo: array<vec4<f32>>;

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

fn idx_cell(i: u32, j: u32, n: u32) -> u32 {
  return j * n + i;
}

fn idx_u(i: u32, j: u32, n: u32) -> u32 {
  return j * (n + 1u) + i;
}

fn idx_v(i: u32, j: u32, n: u32) -> u32 {
  return j * n + i;
}

fn get_dt(k: u32) -> f32 {
  return params.dts[k >> 2u][k & 3u];
}

fn get_has_delta(k: u32) -> bool {
  return params.hasDelta[k >> 2u][k & 3u] != 0u;
}

fn inflow_edge_index(p: f32, bc: u32, n: u32) -> u32 {
  if (bc == 0u) {
    return wrap_i(i32(floor(p)), i32(n));
  }
  return min(u32(max(floor(p), 0.0)), n - 1u);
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

fn is_solid_at(px: f32, py: f32) -> bool {
  let n = params.n;
  let nf = f32(n);
  let gx = select(clamp(px, 0.0, nf - 1e-4), wrap_f(px, nf), params.bcX == 0u);
  let gy = select(clamp(py, 0.0, nf - 1e-4), wrap_f(py, nf), params.bcY == 0u);
  let cx = min(u32(max(floor(gx), 0.0)), n - 1u);
  let cy = min(u32(max(floor(gy), 0.0)), n - 1u);
  return solid[idx_cell(cx, cy, n)] > 0.5;
}

// Simultaneous bilinear value + C0-continuous, mirror-symmetric centered spatial gradient in grid units:
// returns vec3(u, du/dpx, du/dpy). Uses linearly interpolated centered node slopes so derivatives at
// exact MAC face coordinates (tx=0, ty=0) are central differences rather than one-sided biased jumps.
fn sample_u_and_grad(slotBase: u32, px: f32, py: f32) -> vec3<f32> {
  let n = params.n;
  let nf = f32(n);
  let ni = i32(n);

  let perX = params.bcX == 0u;
  let perY = params.bcY == 0u;

  var i0: u32;
  var i1: u32;
  var tx: f32;
  var dxdx = 1.0;
  if (perX) {
    let fx = wrap_f(px, nf);
    let fi = floor(fx);
    tx = fx - fi;
    i0 = wrap_i(i32(fi), ni);
    i1 = (i0 + 1u) % n;
  } else {
    let fx = clamp(px, 0.0, nf);
    if (px < 0.0 || px > nf) { dxdx = 0.0; }
    let fi = min(floor(fx), nf - 1.0);
    tx = fx - fi;
    i0 = u32(fi);
    i1 = i0 + 1u;
  }

  let fyRaw = py - 0.5;
  var j0: u32;
  var j1: u32;
  var ty: f32;
  var dydy = 1.0;
  var slipScale = 1.0;
  var dSlipDy = 0.0;
  if (perY) {
    let fy = wrap_f(fyRaw, nf);
    let fj = floor(fy);
    ty = fy - fj;
    j0 = wrap_i(i32(fj), ni);
    j1 = (j0 + 1u) % n;
  } else {
    if (params.wallSlip == 1u && params.bcY == 1u) {
      if (py < 0.5) {
        slipScale = clamp(py * 2.0, 0.0, 1.0);
        if (py > 0.0) { dSlipDy = 2.0; }
      } else if (py > nf - 0.5) {
        slipScale = clamp((nf - py) * 2.0, 0.0, 1.0);
        if (py < nf) { dSlipDy = -2.0; }
      }
    }
    if (fyRaw < 0.0 || fyRaw > nf - 1.0) { dydy = 0.0; }
    let fyc = clamp(fyRaw, 0.0, nf - 1.0);
    let fj = min(floor(fyc), nf - 2.0);
    ty = fyc - fj;
    j0 = u32(fj);
    j1 = min(j0 + 1u, n - 1u);
  }

  let f00 = uRing[slotBase + idx_u(i0, j0, n)];
  let f10 = uRing[slotBase + idx_u(i1, j0, n)];
  let f01 = uRing[slotBase + idx_u(i0, j1, n)];
  let f11 = uRing[slotBase + idx_u(i1, j1, n)];

  let a = mix(f00, f10, tx);
  let b = mix(f01, f11, tx);
  let valRaw = mix(a, b, ty);

  // Symmetric centered x-slopes at nodes i0 and i1, bilinearly interpolated
  let im = select(select(i0 - 1u, 0u, i0 == 0u), (i0 + n - 1u) % n, perX);
  let ip = select(select(i1 + 1u, n, i1 >= n), (i1 + 1u) % n, perX);
  let fm0 = uRing[slotBase + idx_u(im, j0, n)];
  let fm1 = uRing[slotBase + idx_u(im, j1, n)];
  let fp0 = uRing[slotBase + idx_u(ip, j0, n)];
  let fp1 = uRing[slotBase + idx_u(ip, j1, n)];
  let gx0_0 = select(0.5 * (f10 - fm0), f10 - f00, !perX && i0 == 0u);
  let gx0_1 = select(0.5 * (f11 - fm1), f11 - f01, !perX && i0 == 0u);
  let gx1_0 = select(0.5 * (fp0 - f00), f10 - f00, !perX && i1 >= n);
  let gx1_1 = select(0.5 * (fp1 - f01), f11 - f01, !perX && i1 >= n);
  let du_dx = mix(mix(gx0_0, gx1_0, tx), mix(gx0_1, gx1_1, tx), ty) * dxdx * slipScale;

  // Symmetric centered y-slopes at nodes j0 and j1 (with mirror-exact wall ghost cells)
  let noSlipY = params.bcY == 1u && params.wallSlip == 1u;
  let jm = select(select(j0 - 1u, 0u, j0 == 0u), (j0 + n - 1u) % n, perY);
  let jp = select(select(j1 + 1u, n - 1u, j1 >= n - 1u), (j1 + 1u) % n, perY);
  let f0m = select(uRing[slotBase + idx_u(i0, jm, n)], select(f00, -f00, noSlipY), !perY && j0 == 0u);
  let f1m = select(uRing[slotBase + idx_u(i1, jm, n)], select(f10, -f10, noSlipY), !perY && j0 == 0u);
  let f0p = select(uRing[slotBase + idx_u(i0, jp, n)], select(f01, -f01, noSlipY), !perY && j1 >= n - 1u);
  let f1p = select(uRing[slotBase + idx_u(i1, jp, n)], select(f11, -f11, noSlipY), !perY && j1 >= n - 1u);
  let gy0_0 = 0.5 * (f01 - f0m);
  let gy0_1 = 0.5 * (f11 - f1m);
  let gy1_0 = 0.5 * (f0p - f00);
  let gy1_1 = 0.5 * (f1p - f10);
  let du_dy = mix(mix(gy0_0, gy0_1, tx), mix(gy1_0, gy1_1, tx), ty) * dydy * slipScale + valRaw * dSlipDy;
  return vec3<f32>(valRaw * slipScale, du_dx, du_dy);
}

// Simultaneous bilinear value + C0-continuous, mirror-symmetric centered spatial gradient in grid units:
// returns vec3(v, dv/dpx, dv/dpy).
fn sample_v_and_grad(slotBase: u32, px: f32, py: f32) -> vec3<f32> {
  let n = params.n;
  let nf = f32(n);
  let ni = i32(n);

  let perX = params.bcX == 0u;
  let perY = params.bcY == 0u;

  let fxRaw = px - 0.5;
  var i0: u32;
  var i1: u32;
  var tx: f32;
  var dxdx = 1.0;
  var slipScale = 1.0;
  var dSlipDx = 0.0;
  if (perX) {
    let fx = wrap_f(fxRaw, nf);
    let fi = floor(fx);
    tx = fx - fi;
    i0 = wrap_i(i32(fi), ni);
    i1 = (i0 + 1u) % n;
  } else {
    if (params.wallSlip == 1u && params.bcX == 1u) {
      if (px < 0.5) {
        slipScale = clamp(px * 2.0, 0.0, 1.0);
        if (px > 0.0) { dSlipDx = 2.0; }
      } else if (px > nf - 0.5) {
        slipScale = clamp((nf - px) * 2.0, 0.0, 1.0);
        if (px < nf) { dSlipDx = -2.0; }
      }
    }
    if (fxRaw < 0.0 || fxRaw > nf - 1.0) { dxdx = 0.0; }
    let fxc = clamp(fxRaw, 0.0, nf - 1.0);
    let fi = min(floor(fxc), nf - 2.0);
    tx = fxc - fi;
    i0 = u32(fi);
    i1 = min(i0 + 1u, n - 1u);
  }

  var j0: u32;
  var j1: u32;
  var ty: f32;
  var dydy = 1.0;
  if (perY) {
    let fy = wrap_f(py, nf);
    let fj = floor(fy);
    ty = fy - fj;
    j0 = wrap_i(i32(fj), ni);
    j1 = (j0 + 1u) % n;
  } else {
    let fy = clamp(py, 0.0, nf);
    if (py < 0.0 || py > nf) { dydy = 0.0; }
    let fj = min(floor(fy), nf - 1.0);
    ty = fy - fj;
    j0 = u32(fj);
    j1 = j0 + 1u;
  }

  let f00 = vRing[slotBase + idx_v(i0, j0, n)];
  let f10 = vRing[slotBase + idx_v(i1, j0, n)];
  let f01 = vRing[slotBase + idx_v(i0, j1, n)];
  let f11 = vRing[slotBase + idx_v(i1, j1, n)];

  let a = mix(f00, f10, tx);
  let b = mix(f01, f11, tx);
  let valRaw = mix(a, b, ty);

  // Symmetric centered x-slopes at nodes i0 and i1 (with mirror-exact wall ghost cells)
  let noSlipX = params.bcX == 1u && params.wallSlip == 1u;
  let im = select(select(i0 - 1u, 0u, i0 == 0u), (i0 + n - 1u) % n, perX);
  let ip = select(select(i1 + 1u, n - 1u, i1 >= n - 1u), (i1 + 1u) % n, perX);
  let fm0 = select(vRing[slotBase + idx_v(im, j0, n)], select(f00, -f00, noSlipX), !perX && i0 == 0u);
  let fm1 = select(vRing[slotBase + idx_v(im, j1, n)], select(f01, -f01, noSlipX), !perX && i0 == 0u);
  let fp0 = select(vRing[slotBase + idx_v(ip, j0, n)], select(f10, -f10, noSlipX), !perX && i1 >= n - 1u);
  let fp1 = select(vRing[slotBase + idx_v(ip, j1, n)], select(f11, -f11, noSlipX), !perX && i1 >= n - 1u);
  let gx0_0 = 0.5 * (f10 - fm0);
  let gx0_1 = 0.5 * (f11 - fm1);
  let gx1_0 = 0.5 * (fp0 - f00);
  let gx1_1 = 0.5 * (fp1 - f01);
  let dv_dx = mix(mix(gx0_0, gx1_0, tx), mix(gx0_1, gx1_1, tx), ty) * dxdx * slipScale + valRaw * dSlipDx;

  // Symmetric centered y-slopes at nodes j0 and j1, bilinearly interpolated
  let jm = select(select(j0 - 1u, 0u, j0 == 0u), (j0 + n - 1u) % n, perY);
  let jp = select(select(j1 + 1u, n, j1 >= n), (j1 + 1u) % n, perY);
  let f0m = vRing[slotBase + idx_v(i0, jm, n)];
  let f1m = vRing[slotBase + idx_v(i1, jm, n)];
  let f0p = vRing[slotBase + idx_v(i0, jp, n)];
  let f1p = vRing[slotBase + idx_v(i1, jp, n)];
  let gy0_0 = select(0.5 * (f01 - f0m), f01 - f00, !perY && j0 == 0u);
  let gy0_1 = select(0.5 * (f11 - f1m), f11 - f10, !perY && j0 == 0u);
  let gy1_0 = select(0.5 * (f0p - f00), f01 - f00, !perY && j1 >= n);
  let gy1_1 = select(0.5 * (f1p - f10), f11 - f10, !perY && j1 >= n);
  let dv_dy = mix(mix(gy0_0, gy0_1, tx), mix(gy1_0, gy1_1, tx), ty) * dydy * slipScale;
  return vec3<f32>(valRaw * slipScale, dv_dx, dv_dy);
}

// Bilinear delta sample from duRing/dvRing[slotBase..]
fn sample_du_ring(slotBase: u32, px: f32, py: f32) -> f32 {
  let n = params.n;
  let nf = f32(n);
  let ni = i32(n);
  var i0: u32;
  var i1: u32;
  var tx: f32;
  if (params.bcX == 0u) {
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
  var fy = py - 0.5;
  var j0: u32;
  var j1: u32;
  var ty: f32;
  if (params.bcY == 0u) {
    fy = wrap_f(fy, nf);
    let fj = floor(fy);
    ty = fy - fj;
    j0 = wrap_i(i32(fj), ni);
    j1 = (j0 + 1u) % n;
  } else {
    let fyc = clamp(fy, 0.0, nf - 1.0);
    let fj = min(floor(fyc), nf - 2.0);
    ty = fyc - fj;
    j0 = u32(fj);
    j1 = min(j0 + 1u, n - 1u);
  }
  let a = mix(duRing[slotBase + idx_u(i0, j0, n)], duRing[slotBase + idx_u(i1, j0, n)], tx);
  let b = mix(duRing[slotBase + idx_u(i0, j1, n)], duRing[slotBase + idx_u(i1, j1, n)], tx);
  return mix(a, b, ty);
}

fn sample_dv_ring(slotBase: u32, px: f32, py: f32) -> f32 {
  let n = params.n;
  let nf = f32(n);
  let ni = i32(n);
  var fx = px - 0.5;
  var i0: u32;
  var i1: u32;
  var tx: f32;
  if (params.bcX == 0u) {
    fx = wrap_f(fx, nf);
    let fi = floor(fx);
    tx = fx - fi;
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
  if (params.bcY == 0u) {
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
  let a = mix(dvRing[slotBase + idx_v(i0, j0, n)], dvRing[slotBase + idx_v(i1, j0, n)], tx);
  let b = mix(dvRing[slotBase + idx_v(i0, j1, n)], dvRing[slotBase + idx_v(i1, j1, n)], tx);
  return mix(a, b, ty);
}

// Clamped Catmull-Rom bicubic sampling of uBase at grid coords (px, py)
fn sample_u_base_bicubic(px: f32, py: f32) -> f32 {
  let n = params.n;
  let nf = f32(n);
  let ni = i32(n);

  let perX = params.bcX == 0u;
  let perY = params.bcY == 0u;

  var slipScale = 1.0;
  if (!perY && params.wallSlip == 1u && params.bcY == 1u) {
    if (py < 0.5) {
      slipScale = clamp(py * 2.0, 0.0, 1.0);
    } else if (py > nf - 0.5) {
      slipScale = clamp((nf - py) * 2.0, 0.0, 1.0);
    }
  }

  let fx = select(clamp(px, 0.0, nf), wrap_f(px, nf), perX);
  let fy = select(clamp(py - 0.5, 0.0, nf - 1.0), wrap_f(py - 0.5, nf), perY);

  let i0 = i32(select(min(floor(fx), nf - 1.0), floor(fx), perX));
  let j0 = i32(select(min(floor(fy), nf - 2.0), floor(fy), perY));
  let tx = fx - f32(i0);
  let ty = fy - f32(j0);

  let wx = catmull_weights(tx);
  let wy = catmull_weights(ty);

  var ix: array<u32, 4>;
  var iy: array<u32, 4>;
  for (var a = 0; a < 4; a++) {
    let xi = i0 + a - 1;
    ix[a] = select(u32(clamp(xi, 0, ni)), wrap_i(xi, ni), perX);
    iy[a] = resolve_i(j0 + a - 1, n, perY);
  }

  let c00 = uBase[idx_u(ix[1], iy[1], n)];
  let c10 = uBase[idx_u(ix[2], iy[1], n)];
  let c01 = uBase[idx_u(ix[1], iy[2], n)];
  let c11 = uBase[idx_u(ix[2], iy[2], n)];
  let cMin = min(min(c00, c10), min(c01, c11));
  let cMax = max(max(c00, c10), max(c01, c11));

  var val = 0.0;
  for (var b = 0; b < 4; b++) {
    let rowVal =
      wx.x * uBase[idx_u(ix[0], iy[b], n)] +
      wx.y * uBase[idx_u(ix[1], iy[b], n)] +
      wx.z * uBase[idx_u(ix[2], iy[b], n)] +
      wx.w * uBase[idx_u(ix[3], iy[b], n)];
    val += wy[b] * rowVal;
  }

  return clamp(val, cMin, cMax) * slipScale;
}

// Clamped Catmull-Rom bicubic sampling of vBase at grid coords (px, py)
fn sample_v_base_bicubic(px: f32, py: f32) -> f32 {
  let n = params.n;
  let nf = f32(n);
  let ni = i32(n);

  let perX = params.bcX == 0u;
  let perY = params.bcY == 0u;

  var slipScale = 1.0;
  if (!perX && params.wallSlip == 1u && params.bcX == 1u) {
    if (px < 0.5) {
      slipScale = clamp(px * 2.0, 0.0, 1.0);
    } else if (px > nf - 0.5) {
      slipScale = clamp((nf - px) * 2.0, 0.0, 1.0);
    }
  }

  let fx = select(clamp(px - 0.5, 0.0, nf - 1.0), wrap_f(px - 0.5, nf), perX);
  let fy = select(clamp(py, 0.0, nf), wrap_f(py, nf), perY);

  let i0 = i32(select(min(floor(fx), nf - 2.0), floor(fx), perX));
  let j0 = i32(select(min(floor(fy), nf - 1.0), floor(fy), perY));
  let tx = fx - f32(i0);
  let ty = fy - f32(j0);

  let wx = catmull_weights(tx);
  let wy = catmull_weights(ty);

  var ix: array<u32, 4>;
  var iy: array<u32, 4>;
  for (var a = 0; a < 4; a++) {
    ix[a] = resolve_i(i0 + a - 1, n, perX);
    let yi = j0 + a - 1;
    iy[a] = select(u32(clamp(yi, 0, ni)), wrap_i(yi, ni), perY);
  }

  let c00 = vBase[idx_v(ix[1], iy[1], n)];
  let c10 = vBase[idx_v(ix[2], iy[1], n)];
  let c01 = vBase[idx_v(ix[1], iy[2], n)];
  let c11 = vBase[idx_v(ix[2], iy[2], n)];
  let cMin = min(min(c00, c10), min(c01, c11));
  let cMax = max(max(c00, c10), max(c01, c11));

  var val = 0.0;
  for (var b = 0; b < 4; b++) {
    let rowVal =
      wx.x * vBase[idx_v(ix[0], iy[b], n)] +
      wx.y * vBase[idx_v(ix[1], iy[b], n)] +
      wx.z * vBase[idx_v(ix[2], iy[b], n)] +
      wx.w * vBase[idx_v(ix[3], iy[b], n)];
    val += wy[b] * rowVal;
  }

  return clamp(val, cMin, cMax) * slipScale;
}

fn mat2_mul_neg(G: vec4<f32>, J: vec4<f32>) -> vec4<f32> {
  return vec4<f32>(
    -(G.x * J.x + G.y * J.z),
    -(G.x * J.y + G.y * J.w),
    -(G.z * J.x + G.w * J.z),
    -(G.z * J.y + G.w * J.w),
  );
}

fn safe_jacobian(J: vec4<f32>) -> vec4<f32> {
  let det = J.x * J.w - J.y * J.z;
  // Exact closest pure rotation R in SO(2) via 2x2 polar decomposition:
  // M = [[a+d, b-c], [c-b, a+d]], R = M / sqrt((a+d)^2 + (b-c)^2)
  let cCos = J.x + J.w;
  let cSin = J.z - J.y;
  let rNorm = sqrt(max(cCos * cCos + cSin * cSin, 1e-8));
  let rc = cCos / rNorm;
  let rs = cSin / rNorm;
  let R = vec4<f32>(rc, -rs, rs, rc);

  // Smoothly project onto area-preserving SL(2) (det = 1)
  var Jn: vec4<f32>;
  if (det > 0.25) {
    Jn = J * inverseSqrt(det);
  } else {
    let blend = clamp(det * 4.0, 0.0, 1.0);
    Jn = mix(R, J * inverseSqrt(max(det, 0.25)), blend);
  }

  // Smoothly damp extreme sub-grid shear stretch (frob2 > 8.0, gamma > 2.45) toward closest pure rotation R
  // while leaving all rotations (frob2 = 2) and physical moderate shear 100% exact in SL(2).
  let frob2 = dot(Jn, Jn);
  if (frob2 <= 8.0) {
    return Jn;
  }
  let w = inverseSqrt(1.0 + (frob2 - 8.0) * 0.25);
  let Jreg = mix(R, Jn, w);
  let detReg = Jreg.x * Jreg.w - Jreg.y * Jreg.z;
  return Jreg * inverseSqrt(max(detReg, 0.25));
}

fn clamp_domain(p: vec2<f32>) -> vec2<f32> {
  let nf = f32(params.n);
  var out = p;
  if (params.bcX == 0u) {
    out.x = wrap_f(out.x, nf);
  } else if (params.bcX == 1u) {
    out.x = clamp(out.x, 0.0, nf);
  } else {
    out.x = min(out.x, nf);
  }
  if (params.bcY == 0u) {
    out.y = wrap_f(out.y, nf);
  } else if (params.bcY == 1u) {
    out.y = clamp(out.y, 0.0, nf);
  } else {
    out.y = min(out.y, nf);
  }
  return out;
}

// Backward RK4 march through uRing/vRing[0..windowLen-1] with coupled Jacobian & Duhamel delta pullback.
// Uses a 4-stage loop + analytic bilinear gradients (1 sampler call site instead of 40) to avoid SPIR-V
// inlining blowup and reduce global memory bandwidth 5x.
fn lfm_covector_pullback(pos: vec2<f32>) -> vec2<f32> {
  let nf = f32(params.n);
  let dampRate = max(params.damping, 0.0);
  var p = pos;
  var J = vec4<f32>(1.0, 0.0, 0.0, 1.0);
  var mAcc = vec2<f32>(0.0, 0.0);
  var elapsedT = 0.0;

  var s = i32(params.windowLen) - 1;
  while (s >= 0) {
    let su = u32(s);
    let dt = get_dt(su);
    let h = dt * nf; // step in grid-cell units
    let uSlotBase = su * params.uStride;
    let vSlotBase = su * params.vStride;

    var pStage = p;
    var JStage = J;
    var kSum = vec2<f32>(0.0);
    var KSum = vec4<f32>(0.0);

    for (var st = 0u; st < 4u; st++) {
      let uInfo = sample_u_and_grad(uSlotBase, pStage.x, pStage.y);
      let vInfo = sample_v_and_grad(vSlotBase, pStage.x, pStage.y);
      let k = vec2<f32>(-uInfo.x, -vInfo.x);
      // Project centered velocity gradient onto exact trace-free (incompressible) part so det(J) stays 1
      let halfDiv = 0.5 * (uInfo.y + vInfo.z);
      let G = vec4<f32>(uInfo.y - halfDiv, uInfo.z, vInfo.y, vInfo.z - halfDiv);
      let K = mat2_mul_neg(G, JStage);
      let rkW = select(2.0, 1.0, st == 0u || st == 3u);
      kSum += rkW * k;
      KSum += rkW * K;
      if (st < 3u) {
        let stepFrac = select(0.5, 1.0, st == 2u);
        pStage = p + (stepFrac * h) * k;
        JStage = J + (stepFrac * h) * K;
      }
    }

    let pRaw = p + (h / 6.0) * kSum;
    let JCand = J + (h / 6.0) * KSum;

    let crossX = params.bcX == 2u && pRaw.x <= 0.0;
    let crossY = params.bcY == 2u && pRaw.y <= 0.0;
    if (crossX || crossY) {
      let tx = select(2.0, clamp(p.x / max(p.x - pRaw.x, 1e-6), 0.0, 1.0), crossX);
      let ty = select(2.0, clamp(p.y / max(p.y - pRaw.y, 1e-6), 0.0, 1.0), crossY);
      let frac = min(tx, ty);
      p = clamp_domain(mix(p, pRaw, frac));
      J = safe_jacobian(mix(J, JCand, frac));
      elapsedT += frac * dt;
      break;
    }

    let pCand = clamp_domain(pRaw);
    if (!is_solid_at(pCand.x, pCand.y)) {
      p = pCand;
      J = safe_jacobian(JCand);
    }
    elapsedT += dt;

    // Accumulate Duhamel impulse delta applied at the end of previous step (s - 1)
    if (s > 0 && get_has_delta(su - 1u)) {
      let prevSlot = su - 1u;
      let du = sample_du_ring(prevSlot * params.uStride, p.x, p.y);
      let dv = sample_dv_ring(prevSlot * params.vStride, p.x, p.y);
      let Js = safe_jacobian(J);
      let dampWeight = exp(-dampRate * elapsedT);
      mAcc += dampWeight * vec2<f32>(Js.x * du + Js.z * dv, Js.y * du + Js.w * dv);
    }

    s -= 1;
  }

  let u0 = sample_u_base_bicubic(p.x, p.y);
  let v0 = sample_v_base_bicubic(p.x, p.y);
  let dampTotal = exp(-dampRate * elapsedT);
  let Js = safe_jacobian(J);
  let mBase = vec2<f32>(Js.x * u0 + Js.z * v0, Js.y * u0 + Js.w * v0);
  return mAcc + mBase * dampTotal;
}

// Covector/LFM advection for horizontal u faces: (N + 1) x N
// Bindings: 0..8
@compute @workgroup_size(8, 8)
fn lfm_advect_u(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n = params.n;
  let i = gid.x;
  let j = gid.y;
  if (i > n || j >= n) { return; }

  let uid = idx_u(i, j, n);
  if (i == 0u) {
    if (params.bcX == 1u) { outField[uid] = 0.0; return; }
    if (params.bcX == 2u) { outField[uid] = uBase[uid]; return; }
    if (solid[idx_cell(n - 1u, j, n)] > 0.5 || solid[idx_cell(0u, j, n)] > 0.5) {
      outField[uid] = 0.0;
      return;
    }
  } else if (i == n) {
    if (params.bcX == 1u) { outField[uid] = 0.0; return; }
    if (params.bcX == 0u) {
      if (solid[idx_cell(n - 1u, j, n)] > 0.5 || solid[idx_cell(0u, j, n)] > 0.5) {
        outField[uid] = 0.0;
        return;
      }
    } else if (solid[idx_cell(n - 1u, j, n)] > 0.5) {
      outField[uid] = 0.0;
      return;
    }
  } else {
    if (solid[idx_cell(i - 1u, j, n)] > 0.5 || solid[idx_cell(i, j, n)] > 0.5) {
      outField[uid] = 0.0;
      return;
    }
  }

  let pos = vec2<f32>(f32(i), f32(j) + 0.5);
  let m = lfm_covector_pullback(pos);
  outField[uid] = m.x;
}

// Covector/LFM advection for vertical v faces: N x (N + 1)
// Bindings: 0..8
@compute @workgroup_size(8, 8)
fn lfm_advect_v(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n = params.n;
  let i = gid.x;
  let j = gid.y;
  if (i >= n || j > n) { return; }

  let vid = idx_v(i, j, n);
  if (j == 0u) {
    if (params.bcY == 1u) { outField[vid] = 0.0; return; }
    if (params.bcY == 2u) { outField[vid] = vBase[vid]; return; }
    if (solid[idx_cell(i, n - 1u, n)] > 0.5 || solid[idx_cell(i, 0u, n)] > 0.5) {
      outField[vid] = 0.0;
      return;
    }
  } else if (j == n) {
    if (params.bcY == 1u) { outField[vid] = 0.0; return; }
    if (params.bcY == 0u) {
      if (solid[idx_cell(i, n - 1u, n)] > 0.5 || solid[idx_cell(i, 0u, n)] > 0.5) {
        outField[vid] = 0.0;
        return;
      }
    } else if (solid[idx_cell(i, n - 1u, n)] > 0.5) {
      outField[vid] = 0.0;
      return;
    }
  } else {
    if (solid[idx_cell(i, j - 1u, n)] > 0.5 || solid[idx_cell(i, j, n)] > 0.5) {
      outField[vid] = 0.0;
      return;
    }
  }

  let pos = vec2<f32>(f32(i) + 0.5, f32(j));
  let m = lfm_covector_pullback(pos);
  outField[vid] = m.y;
}

fn sample_density_at(uCoord: f32, vCoord: f32) -> f32 {
  let m = params.inkRes;
  let mf = f32(m);
  let fx = select(clamp(uCoord * mf - 0.5, 0.0, mf - 1.0), wrap_f(uCoord * mf - 0.5, mf), params.bcX == 0u);
  let fy = select(clamp(vCoord * mf - 0.5, 0.0, mf - 1.0), wrap_f(vCoord * mf - 0.5, mf), params.bcY == 0u);
  let i0 = resolve_i(i32(floor(fx)), m, params.bcX == 0u);
  let i1 = resolve_i(i32(floor(fx)) + 1, m, params.bcX == 0u);
  let j0 = resolve_i(i32(floor(fy)), m, params.bcY == 0u);
  let j1 = resolve_i(i32(floor(fy)) + 1, m, params.bcY == 0u);
  let tx = fx - floor(fx);
  let ty = fy - floor(fy);
  let a = mix(dyeRo[j0 * m + i0].a, dyeRo[j0 * m + i1].a, tx);
  let b = mix(dyeRo[j1 * m + i0].a, dyeRo[j1 * m + i1].a, tx);
  return mix(a, b, ty);
}

// Boussinesq vertical buoyancy force from dye.a density contrast (heavy a > 0.5 sinks, light a < 0.5 rises).
// Bindings: 0 (params), 7 (solid), 8 (outField = v_rw), 9 (dyeRo)
@compute @workgroup_size(8, 8)
fn apply_buoyancy_v(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n = params.n;
  let i = gid.x;
  let j = gid.y;
  if (i >= n || j > n) { return; }

  // Skip domain wall/inflow boundary faces
  if (j == 0u || j == n) {
    if (params.bcY != 0u) { return; }
    if (solid[idx_cell(i, n - 1u, n)] > 0.5 || solid[idx_cell(i, 0u, n)] > 0.5) { return; }
  } else {
    if (solid[idx_cell(i, j - 1u, n)] > 0.5 || solid[idx_cell(i, j, n)] > 0.5) { return; }
  }

  let nf = f32(n);
  let cx = (f32(i) + 0.5) / nf;
  let cy = f32(j) / nf;
  let invN = 1.0 / nf;
  // 4x4 separable B-spline filter couples razor-sharp inkRes interfaces to simRes faces without grid staircases
  let offs = vec4<f32>(-0.75, -0.25, 0.25, 0.75) * invN;
  let wts = vec4<f32>(0.125, 0.375, 0.375, 0.125);
  var rho = 0.0;
  for (var oy = 0; oy < 4; oy++) {
    let wy = wts[oy];
    let sy = cy + offs[oy];
    var row = 0.0;
    for (var ox = 0; ox < 4; ox++) {
      row += wts[ox] * sample_density_at(cx + offs[ox], sy);
    }
    rho += wy * row;
  }
  let vid = idx_v(i, j, n);
  outField[vid] -= params.buoyancy * (rho - 0.5) * params.stepDt;
}

// Record impulse delta outField[slot * stride + id] = after[id] - before[id]
// Bindings: 0 (params), 3 (uBase = after), 4 (vBase = before), 8 (outField = duRing or dvRing)
@compute @workgroup_size(256)
fn record_delta_u(@builtin(global_invocation_id) gid: vec3<u32>) {
  let id = gid.x;
  if (id >= params.uStride) { return; }
  let slotBase = params.windowLen * params.uStride;
  outField[slotBase + id] = uBase[id] - vBase[id];
}

@compute @workgroup_size(256)
fn record_delta_v(@builtin(global_invocation_id) gid: vec3<u32>) {
  let id = gid.x;
  if (id >= params.vStride) { return; }
  let slotBase = params.windowLen * params.vStride;
  outField[slotBase + id] = uBase[id] - vBase[id];
}
