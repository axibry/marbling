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
@group(0) @binding(4) var<storage, read_write> out_field: array<f32>;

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

// Sample horizontal velocity u at grid coordinates (px, py) in [0, N]^2.
// u[i, j] lives at (i, j + 0.5).
fn sample_u(px_in: f32, py_in: f32) -> f32 {
  let n = params.n;
  let nf = f32(n);
  let ni = i32(n);

  var px = px_in;
  var py = py_in;

  if (params.bcX == 2u && px <= 0.0) {
    let jRow = inflow_edge_index(py, params.bcY, n);
    let inflowOpen = solid[idx_cell(0u, jRow, n)] < 0.5;
    let ambDecayY = select(1.0, exp(-(py - nf) / (nf * 0.02)), params.bcY == 2u && py > nf);
    return select(0.0, params.inflowSpeed * ambDecayY, inflowOpen);
  }
  var amb_decay = 1.0;
  if (params.bcX == 2u && px > nf) {
    amb_decay *= exp(-(px - nf) / (nf * 0.02));
  }
  if (params.bcY == 2u && py > nf) {
    amb_decay *= exp(-(py - nf) / (nf * 0.02));
  }
  // Note: when bcY == 2u and py <= 0.0, tangential u extrapolates with zero normal
  // gradient (du/dy = 0 via clamp below) so uniform inflow remains irrotational.

  var fx: f32;
  var i0: u32;
  var i1: u32;
  var tx: f32;
  if (params.bcX == 0u) {
    fx = wrap_f(px, nf);
    let fi = floor(fx);
    tx = fx - fi;
    i0 = wrap_i(i32(fi), ni);
    i1 = (i0 + 1u) % n;
  } else {
    fx = clamp(px, 0.0, nf);
    let fi = min(floor(fx), nf - 1.0);
    tx = fx - fi;
    i0 = u32(fi);
    i1 = i0 + 1u;
  }

  var fy = py - 0.5;
  var j0: u32;
  var j1: u32;
  var ty: f32;
  var slip_scale = 1.0;
  if (params.bcY == 0u) {
    fy = wrap_f(fy, nf);
    let fj = floor(fy);
    ty = fy - fj;
    j0 = wrap_i(i32(fj), ni);
    j1 = (j0 + 1u) % n;
  } else {
    if (params.wallSlip == 1u && params.bcY == 1u) {
      // No-slip tangential decay to 0 at wall y = 0 and y = N
      if (py < 0.5) {
        slip_scale = clamp(py * 2.0, 0.0, 1.0);
      } else if (py > nf - 0.5) {
        slip_scale = clamp((nf - py) * 2.0, 0.0, 1.0);
      }
    }
    let fyc = clamp(fy, 0.0, nf - 1.0);
    let fj = min(floor(fyc), nf - 2.0);
    ty = fyc - fj;
    j0 = u32(fj);
    j1 = min(j0 + 1u, n - 1u);
  }

  let u00 = u_in[idx_u(i0, j0, n)];
  let u10 = u_in[idx_u(i1, j0, n)];
  let u01 = u_in[idx_u(i0, j1, n)];
  let u11 = u_in[idx_u(i1, j1, n)];

  let a = mix(u00, u10, tx);
  let b = mix(u01, u11, tx);
  return mix(a, b, ty) * slip_scale * amb_decay;
}

// Sample vertical velocity v at grid coordinates (px, py) in [0, N]^2.
// v[i, j] lives at (i + 0.5, j).
fn sample_v(px_in: f32, py_in: f32) -> f32 {
  let n = params.n;
  let nf = f32(n);
  let ni = i32(n);

  var px = px_in;
  var py = py_in;

  if (params.bcY == 2u && py <= 0.0) {
    let iCol = inflow_edge_index(px, params.bcX, n);
    let inflowOpen = solid[idx_cell(iCol, 0u, n)] < 0.5;
    let ambDecayX = select(1.0, exp(-(px - nf) / (nf * 0.02)), params.bcX == 2u && px > nf);
    return select(0.0, params.inflowSpeed * ambDecayX, inflowOpen);
  }
  var amb_decay = 1.0;
  if (params.bcX == 2u && px > nf) {
    amb_decay *= exp(-(px - nf) / (nf * 0.02));
  }
  if (params.bcY == 2u && py > nf) {
    amb_decay *= exp(-(py - nf) / (nf * 0.02));
  }
  // Note: when bcX == 2u and px <= 0.0, tangential v extrapolates with zero normal
  // gradient (dv/dx = 0 via clamp below) so uniform inflow remains irrotational.

  var fx = px - 0.5;
  var i0: u32;
  var i1: u32;
  var tx: f32;
  var slip_scale = 1.0;
  if (params.bcX == 0u) {
    fx = wrap_f(fx, nf);
    let fi = floor(fx);
    tx = fx - fi;
    i0 = wrap_i(i32(fi), ni);
    i1 = (i0 + 1u) % n;
  } else {
    if (params.wallSlip == 1u && params.bcX == 1u) {
      if (px < 0.5) {
        slip_scale = clamp(px * 2.0, 0.0, 1.0);
      } else if (px > nf - 0.5) {
        slip_scale = clamp((nf - px) * 2.0, 0.0, 1.0);
      }
    }
    let fxc = clamp(fx, 0.0, nf - 1.0);
    let fi = min(floor(fxc), nf - 2.0);
    tx = fxc - fi;
    i0 = u32(fi);
    i1 = min(i0 + 1u, n - 1u);
  }

  var fy: f32;
  var j0: u32;
  var j1: u32;
  var ty: f32;
  if (params.bcY == 0u) {
    fy = wrap_f(py, nf);
    let fj = floor(fy);
    ty = fy - fj;
    j0 = wrap_i(i32(fj), ni);
    j1 = (j0 + 1u) % n;
  } else {
    fy = clamp(py, 0.0, nf);
    let fj = min(floor(fy), nf - 1.0);
    ty = fy - fj;
    j0 = u32(fj);
    j1 = j0 + 1u;
  }

  let v00 = v_in[idx_v(i0, j0, n)];
  let v10 = v_in[idx_v(i1, j0, n)];
  let v01 = v_in[idx_v(i0, j1, n)];
  let v11 = v_in[idx_v(i1, j1, n)];

  let a = mix(v00, v10, tx);
  let b = mix(v01, v11, tx);
  return mix(a, b, ty) * slip_scale * amb_decay;
}

fn backtrace_rk2(pos: vec2<f32>) -> vec2<f32> {
  let scale = params.dt * f32(params.n);
  let v0 = vec2<f32>(sample_u(pos.x, pos.y), sample_v(pos.x, pos.y));
  let mid = pos - 0.5 * scale * v0;
  let v1 = vec2<f32>(sample_u(mid.x, mid.y), sample_v(mid.x, mid.y));
  return pos - scale * v1;
}

@compute @workgroup_size(8, 8)
fn advect_u(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n = params.n;
  let i = gid.x;
  let j = gid.y;
  if (i > n || j >= n) {
    return;
  }

  let uid = idx_u(i, j, n);

  // Wall / inflow boundaries
  if (i == 0u) {
    if (params.bcX == 1u) {
      out_field[uid] = 0.0;
      return;
    }
    if (params.bcX == 2u) {
      let inflowOpen = solid[idx_cell(0u, j, n)] < 0.5;
      out_field[uid] = select(0.0, params.inflowSpeed, inflowOpen);
      return;
    }
    if (solid[idx_cell(n - 1u, j, n)] > 0.5 || solid[idx_cell(0u, j, n)] > 0.5) {
      out_field[uid] = 0.0;
      return;
    }
  } else if (i == n) {
    if (params.bcX == 1u) {
      out_field[uid] = 0.0;
      return;
    }
    if (params.bcX == 0u) {
      if (solid[idx_cell(n - 1u, j, n)] > 0.5 || solid[idx_cell(0u, j, n)] > 0.5) {
        out_field[uid] = 0.0;
        return;
      }
    } else if (solid[idx_cell(n - 1u, j, n)] > 0.5) {
      out_field[uid] = 0.0;
      return;
    }
  } else {
    if (solid[idx_cell(i - 1u, j, n)] > 0.5 || solid[idx_cell(i, j, n)] > 0.5) {
      out_field[uid] = 0.0;
      return;
    }
  }

  let pos = vec2<f32>(f32(i), f32(j) + 0.5);
  let prev = backtrace_rk2(pos);
  let damp = exp(-max(params.damping, 0.0) * params.dt);
  out_field[uid] = sample_u(prev.x, prev.y) * damp;
}

@compute @workgroup_size(8, 8)
fn advect_v(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n = params.n;
  let i = gid.x;
  let j = gid.y;
  if (i >= n || j > n) {
    return;
  }

  let vid = idx_v(i, j, n);

  if (j == 0u) {
    if (params.bcY == 1u) {
      out_field[vid] = 0.0;
      return;
    }
    if (params.bcY == 2u) {
      let inflowOpen = solid[idx_cell(i, 0u, n)] < 0.5;
      out_field[vid] = select(0.0, params.inflowSpeed, inflowOpen);
      return;
    }
    if (solid[idx_cell(i, n - 1u, n)] > 0.5 || solid[idx_cell(i, 0u, n)] > 0.5) {
      out_field[vid] = 0.0;
      return;
    }
  } else if (j == n) {
    if (params.bcY == 1u) {
      out_field[vid] = 0.0;
      return;
    }
    if (params.bcY == 0u) {
      if (solid[idx_cell(i, n - 1u, n)] > 0.5 || solid[idx_cell(i, 0u, n)] > 0.5) {
        out_field[vid] = 0.0;
        return;
      }
    } else if (solid[idx_cell(i, n - 1u, n)] > 0.5) {
      out_field[vid] = 0.0;
      return;
    }
  } else {
    if (solid[idx_cell(i, j - 1u, n)] > 0.5 || solid[idx_cell(i, j, n)] > 0.5) {
      out_field[vid] = 0.0;
      return;
    }
  }

  let pos = vec2<f32>(f32(i) + 0.5, f32(j));
  let prev = backtrace_rk2(pos);
  let damp = exp(-max(params.damping, 0.0) * params.dt);
  out_field[vid] = sample_v(prev.x, prev.y) * damp;
}
