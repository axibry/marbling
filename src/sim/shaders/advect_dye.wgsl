struct SimParams {
  n: u32,
  bcX: u32,
  bcY: u32,
  wallSlip: u32,
  dt: f32,
  damping: f32,
  viscosity: f32,
  inflowSpeed: f32,
};

@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var<storage, read> u_in: array<f32>;
@group(0) @binding(2) var<storage, read> v_in: array<f32>;
@group(0) @binding(3) var<storage, read> solid: array<f32>;
@group(0) @binding(4) var<storage, read> dye_in: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> dye_out: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read> inflowMask: array<f32>;

fn wrap_f(x: f32, n: f32) -> f32 {
  return x - floor(x / n) * n;
}

fn wrap_i(i: i32, n: i32) -> u32 {
  let m = i % n;
  return u32(select(m, m + n, m < 0));
}

fn idx_u(i: u32, j: u32, n: u32) -> u32 {
  return j * (n + 1u) + i;
}

fn idx_v(i: u32, j: u32, n: u32) -> u32 {
  return j * n + i;
}

fn idx_cell(i: u32, j: u32, n: u32) -> u32 {
  return j * n + i;
}

fn inflow_edge_index(p: f32, bc: u32, n: u32) -> u32 {
  if (bc == 0u) {
    return wrap_i(i32(floor(p)), i32(n));
  }
  return min(u32(max(floor(p), 0.0)), n - 1u);
}

fn sample_u(px: f32, py: f32) -> f32 {
  let n = params.n;
  let nf = f32(n);
  let ni = i32(n);
  if (params.bcX == 2u && px <= 0.0) {
    let jRow = inflow_edge_index(py, params.bcY, n);
    let inflowOpen = solid[idx_cell(0u, jRow, n)] < 0.5 && inflowMask[jRow] > 0.5;
    return select(0.0, params.inflowSpeed, inflowOpen);
  }
  // Tangential u extrapolates with zero normal gradient at Y inflow (matches advect.wgsl).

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

  let fy = py - 0.5;
  var j0: u32;
  var j1: u32;
  var ty: f32;
  if (params.bcY == 0u) {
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

  let a = mix(u_in[idx_u(i0, j0, n)], u_in[idx_u(i1, j0, n)], tx);
  let b = mix(u_in[idx_u(i0, j1, n)], u_in[idx_u(i1, j1, n)], tx);
  return mix(a, b, ty);
}

fn sample_v(px: f32, py: f32) -> f32 {
  let n = params.n;
  let nf = f32(n);
  let ni = i32(n);
  if (params.bcY == 2u && py <= 0.0) {
    let iCol = inflow_edge_index(px, params.bcX, n);
    let inflowOpen = solid[idx_cell(iCol, 0u, n)] < 0.5 && inflowMask[n + iCol] > 0.5;
    return select(0.0, params.inflowSpeed, inflowOpen);
  }
  // Tangential v extrapolates with zero normal gradient at X inflow (matches advect.wgsl).

  let fx = px - 0.5;
  var i0: u32;
  var i1: u32;
  var tx: f32;
  if (params.bcX == 0u) {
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

  let a = mix(v_in[idx_v(i0, j0, n)], v_in[idx_v(i1, j0, n)], tx);
  let b = mix(v_in[idx_v(i0, j1, n)], v_in[idx_v(i1, j1, n)], tx);
  return mix(a, b, ty);
}

fn inflow_band_dye(coord: f32, nf: f32, periodic: bool) -> vec4<f32> {
  let norm = select(clamp(coord / nf, 0.0, 1.0 - 1e-6), fract(coord / nf), periodic);
  let band = step(0.5, fract(norm * 8.0));
  let cA = vec3<f32>(0.11, 0.30, 0.48);
  let cB = vec3<f32>(0.93, 0.67, 0.28);
  return vec4<f32>(mix(cA, cB, band), 1.0);
}

fn sample_dye(pos: vec2<f32>, prev: vec2<f32>, fallback: vec4<f32>) -> vec4<f32> {
  let n = params.n;
  let nf = f32(n);
  let ni = i32(n);
  let px = prev.x;
  let py = prev.y;

  // At active inflow boundary, intersect backtrace ray (pos -> prev) with x = 0 / y = 0
  // so injected stream bands align continuously with interior streamlines.
  let crossX = params.bcX == 2u && px < 0.0;
  let crossY = params.bcY == 2u && py < 0.0;
  let txCross = select(2.0, pos.x / max(pos.x - px, 1e-6), crossX);
  let tyCross = select(2.0, pos.y / max(pos.y - py, 1e-6), crossY);

  if (crossX && (!crossY || txCross <= tyCross)) {
    let pyCross = mix(pos.y, py, clamp(txCross, 0.0, 1.0));
    let jRow = inflow_edge_index(pyCross, params.bcY, n);
    if (inflowMask[jRow] > 0.5) {
      return inflow_band_dye(pyCross, nf, params.bcY == 0u);
    }
  }
  if (crossY) {
    let pxCross = mix(pos.x, px, clamp(tyCross, 0.0, 1.0));
    let iCol = inflow_edge_index(pxCross, params.bcX, n);
    if (inflowMask[n + iCol] > 0.5) {
      return inflow_band_dye(pxCross, nf, params.bcX == 0u);
    }
  }
  if (crossX && crossY && tyCross < txCross) {
    let pyCross = mix(pos.y, py, clamp(txCross, 0.0, 1.0));
    let jRow = inflow_edge_index(pyCross, params.bcY, n);
    if (inflowMask[jRow] > 0.5) {
      return inflow_band_dye(pyCross, nf, params.bcY == 0u);
    }
  }

  let fx = px - 0.5;
  let fy = py - 0.5;

  var i0: u32;
  var i1: u32;
  var tx: f32;
  if (params.bcX == 0u) {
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
  if (params.bcY == 0u) {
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

  let id00 = idx_cell(i0, j0, n);
  let id10 = idx_cell(i1, j0, n);
  let id01 = idx_cell(i0, j1, n);
  let id11 = idx_cell(i1, j1, n);

  // Zero-weight solid neighbors so frozen dye inside obstacles never leaks into the fluid
  let w00 = select((1.0 - tx) * (1.0 - ty), 0.0, solid[id00] > 0.5);
  let w10 = select(tx * (1.0 - ty), 0.0, solid[id10] > 0.5);
  let w01 = select((1.0 - tx) * ty, 0.0, solid[id01] > 0.5);
  let w11 = select(tx * ty, 0.0, solid[id11] > 0.5);
  let wSum = w00 + w10 + w01 + w11;

  if (wSum <= 1e-6) {
    return fallback;
  }

  return (
    dye_in[id00] * w00 +
    dye_in[id10] * w10 +
    dye_in[id01] * w01 +
    dye_in[id11] * w11
  ) / wSum;
}

@compute @workgroup_size(8, 8)
fn advect_dye(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n = params.n;
  let i = gid.x;
  let j = gid.y;
  if (i >= n || j >= n) {
    return;
  }
  let cid = idx_cell(i, j, n);
  let selfDye = dye_in[cid];
  if (solid[cid] > 0.5) {
    dye_out[cid] = selfDye;
    return;
  }

  let pos = vec2<f32>(f32(i) + 0.5, f32(j) + 0.5);
  let scale = params.dt * f32(n);
  let v0 = vec2<f32>(sample_u(pos.x, pos.y), sample_v(pos.x, pos.y));
  let mid = pos - 0.5 * scale * v0;
  let v1 = vec2<f32>(sample_u(mid.x, mid.y), sample_v(mid.x, mid.y));
  let prev = pos - scale * v1;
  dye_out[cid] = sample_dye(pos, prev, selfDye);
}
