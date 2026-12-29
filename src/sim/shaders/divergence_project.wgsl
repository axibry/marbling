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
@group(0) @binding(1) var<storage, read_write> u: array<f32>;
@group(0) @binding(2) var<storage, read_write> v: array<f32>;
@group(0) @binding(3) var<storage, read> p: array<f32>;
@group(0) @binding(4) var<storage, read> solid: array<f32>;
@group(0) @binding(5) var<storage, read_write> div_out: array<f32>;
@group(0) @binding(6) var<storage, read_write> rhs_or_vort: array<f32>;
@group(0) @binding(7) var<storage, read> p_out: array<f32>;

fn idx_cell(i: u32, j: u32, n: u32) -> u32 {
  return j * n + i;
}

fn idx_u(i: u32, j: u32, n: u32) -> u32 {
  return j * (n + 1u) + i;
}

fn idx_v(i: u32, j: u32, n: u32) -> u32 {
  return j * n + i;
}

// Compute cell divergence (stored physically as d*N in div_out) and Poisson RHS (-d_cell + p_out in rhs_or_vort).
@compute @workgroup_size(8, 8)
fn compute_div_rhs(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n = params.n;
  let i = gid.x;
  let j = gid.y;
  if (i >= n || j >= n) {
    return;
  }
  let cid = idx_cell(i, j, n);
  if (solid[cid] > 0.5) {
    div_out[cid] = 0.0;
    rhs_or_vort[cid] = 0.0;
    return;
  }

  let uL = u[idx_u(i, j, n)];
  let uR = u[idx_u(i + 1u, j, n)];
  let vB = v[idx_v(i, j, n)];
  let vT = v[idx_v(i, j + 1u, n)];

  let d_cell = (uR - uL) + (vT - vB);
  div_out[cid] = d_cell * f32(n);
  var rhs = -d_cell;
  if (params.bcX == 2u && i + 1u == n) {
    rhs += p_out[j];
  }
  if (params.bcY == 2u && j + 1u == n) {
    rhs += p_out[n + i];
  }
  rhs_or_vort[cid] = rhs;
}

// Subtract pressure gradient from u faces: u[i, j] -= p[i, j] - p[i - 1, j]
@compute @workgroup_size(8, 8)
fn project_u(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n = params.n;
  let i = gid.x;
  let j = gid.y;
  if (i > n || j >= n) {
    return;
  }

  let uid = idx_u(i, j, n);

  if (i == 0u) {
    if (params.bcX == 0u) {
      if (solid[idx_cell(n - 1u, j, n)] > 0.5 || solid[idx_cell(0u, j, n)] > 0.5) {
        u[uid] = 0.0;
      } else {
        u[uid] -= p[idx_cell(0u, j, n)] - p[idx_cell(n - 1u, j, n)];
      }
    } else if (params.bcX == 1u) {
      u[uid] = 0.0;
    } else {
      let inflowOpen = solid[idx_cell(0u, j, n)] < 0.5;
      u[uid] = select(0.0, params.inflowSpeed, inflowOpen);
    }
    return;
  }

  if (i == n) {
    if (params.bcX == 0u) {
      if (solid[idx_cell(n - 1u, j, n)] > 0.5 || solid[idx_cell(0u, j, n)] > 0.5) {
        u[uid] = 0.0;
      } else {
        // Compute identically to i == 0 to avoid race conditions across the seam
        u[uid] -= p[idx_cell(0u, j, n)] - p[idx_cell(n - 1u, j, n)];
      }
    } else if (params.bcX == 1u) {
      u[uid] = 0.0;
    } else {
      // Outflow Dirichlet p_out[j] (0 for SL/post-viscosity; exact Weber gauge -varphi for LFM)
      if (solid[idx_cell(n - 1u, j, n)] > 0.5) {
        u[uid] = 0.0;
      } else {
        u[uid] -= p_out[j] - p[idx_cell(n - 1u, j, n)];
      }
    }
    return;
  }

  if (solid[idx_cell(i - 1u, j, n)] > 0.5 || solid[idx_cell(i, j, n)] > 0.5) {
    u[uid] = 0.0;
  } else {
    u[uid] -= p[idx_cell(i, j, n)] - p[idx_cell(i - 1u, j, n)];
  }
}

// Subtract pressure gradient from v faces: v[i, j] -= p[i, j] - p[i, j - 1]
@compute @workgroup_size(8, 8)
fn project_v(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n = params.n;
  let i = gid.x;
  let j = gid.y;
  if (i >= n || j > n) {
    return;
  }

  let vid = idx_v(i, j, n);

  if (j == 0u) {
    if (params.bcY == 0u) {
      if (solid[idx_cell(i, n - 1u, n)] > 0.5 || solid[idx_cell(i, 0u, n)] > 0.5) {
        v[vid] = 0.0;
      } else {
        v[vid] -= p[idx_cell(i, 0u, n)] - p[idx_cell(i, n - 1u, n)];
      }
    } else if (params.bcY == 1u) {
      v[vid] = 0.0;
    } else {
      let inflowOpen = solid[idx_cell(i, 0u, n)] < 0.5;
      v[vid] = select(0.0, params.inflowSpeed, inflowOpen);
    }
    return;
  }

  if (j == n) {
    if (params.bcY == 0u) {
      if (solid[idx_cell(i, n - 1u, n)] > 0.5 || solid[idx_cell(i, 0u, n)] > 0.5) {
        v[vid] = 0.0;
      } else {
        v[vid] -= p[idx_cell(i, 0u, n)] - p[idx_cell(i, n - 1u, n)];
      }
    } else if (params.bcY == 1u) {
      v[vid] = 0.0;
    } else {
      if (solid[idx_cell(i, n - 1u, n)] > 0.5) {
        v[vid] = 0.0;
      } else {
        v[vid] -= p_out[n + i] - p[idx_cell(i, n - 1u, n)];
      }
    }
    return;
  }

  if (solid[idx_cell(i, j - 1u, n)] > 0.5 || solid[idx_cell(i, j, n)] > 0.5) {
    v[vid] = 0.0;
  } else {
    v[vid] -= p[idx_cell(i, j, n)] - p[idx_cell(i, j - 1u, n)];
  }
}

fn cell_center_u(i: u32, j: u32, n: u32) -> f32 {
  return 0.5 * (u[idx_u(i, j, n)] + u[idx_u(i + 1u, j, n)]);
}

fn cell_center_v(i: u32, j: u32, n: u32) -> f32 {
  return 0.5 * (v[idx_v(i, j, n)] + v[idx_v(i, j + 1u, n)]);
}

// Compute post-projection physical divergence (div_out) and cell-centered vorticity (rhs_or_vort).
@compute @workgroup_size(8, 8)
fn compute_div_and_vort(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n = params.n;
  let i = gid.x;
  let j = gid.y;
  if (i >= n || j >= n) {
    return;
  }
  let cid = idx_cell(i, j, n);
  if (solid[cid] > 0.5) {
    div_out[cid] = 0.0;
    rhs_or_vort[cid] = 0.0;
    return;
  }

  let d_cell = (u[idx_u(i + 1u, j, n)] - u[idx_u(i, j, n)]) +
               (v[idx_v(i, j + 1u, n)] - v[idx_v(i, j, n)]);
  div_out[cid] = d_cell * f32(n);

  let iL = select(select(0u, n - 1u, params.bcX == 0u), i - 1u, i > 0u);
  let iR = select(select(n - 1u, 0u, params.bcX == 0u), i + 1u, i + 1u < n);
  let jD = select(select(0u, n - 1u, params.bcY == 0u), j - 1u, j > 0u);
  let jU = select(select(n - 1u, 0u, params.bcY == 0u), j + 1u, j + 1u < n);

  let xOneSided = params.bcX != 0u && (i == 0u || i + 1u == n);
  let yOneSided = params.bcY != 0u && (j == 0u || j + 1u == n);
  let xSpan = select(2.0, 1.0, xOneSided);
  let ySpan = select(2.0, 1.0, yOneSided);

  let dv_dx = (cell_center_v(iR, j, n) - cell_center_v(iL, j, n)) * (f32(n) / xSpan);
  let du_dy = (cell_center_u(i, jU, n) - cell_center_u(i, jD, n)) * (f32(n) / ySpan);
  rhs_or_vort[cid] = dv_dx - du_dy;
}
