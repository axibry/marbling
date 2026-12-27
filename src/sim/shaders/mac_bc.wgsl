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
@group(0) @binding(3) var<storage, read> solid: array<f32>;
@group(0) @binding(4) var<storage, read> inflowMask: array<f32>;

fn idx_cell(i: u32, j: u32, n: u32) -> u32 {
  return j * n + i;
}

fn idx_u(i: u32, j: u32, n: u32) -> u32 {
  return j * (n + 1u) + i;
}

fn idx_v(i: u32, j: u32, n: u32) -> u32 {
  return j * n + i;
}

@compute @workgroup_size(8, 8)
fn bc_u(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n = params.n;
  let i = gid.x;
  let j = gid.y;
  if (i > n || j >= n) {
    return;
  }

  let uid = idx_u(i, j, n);

  if (i == 0u) {
    if (params.bcX == 0u) {
      // Periodic: keep seamless wrap (solid check across seam)
      if (solid[idx_cell(n - 1u, j, n)] > 0.5 || solid[idx_cell(0u, j, n)] > 0.5) {
        u[uid] = 0.0;
      }
    } else if (params.bcX == 1u) {
      u[uid] = 0.0;
    } else {
      // Inflow (0 if cell is solid or disconnected from outflow)
      let inflowOpen = solid[idx_cell(0u, j, n)] < 0.5 && inflowMask[j] > 0.5;
      u[uid] = select(0.0, params.inflowSpeed, inflowOpen);
    }
    return;
  }

  if (i == n) {
    if (params.bcX == 0u) {
      if (solid[idx_cell(n - 1u, j, n)] > 0.5 || solid[idx_cell(0u, j, n)] > 0.5) {
        u[uid] = 0.0;
      } else {
        u[uid] = u[idx_u(0u, j, n)];
      }
    } else if (params.bcX == 1u) {
      u[uid] = 0.0;
    } else {
      // Outflow: solid boundary still blocks flow
      if (solid[idx_cell(n - 1u, j, n)] > 0.5) {
        u[uid] = 0.0;
      }
    }
    return;
  }

  // Interior vertical face between (i - 1, j) and (i, j)
  if (solid[idx_cell(i - 1u, j, n)] > 0.5 || solid[idx_cell(i, j, n)] > 0.5) {
    u[uid] = 0.0;
  }
}

@compute @workgroup_size(8, 8)
fn bc_v(@builtin(global_invocation_id) gid: vec3<u32>) {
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
      }
    } else if (params.bcY == 1u) {
      v[vid] = 0.0;
    } else {
      let inflowOpen = solid[idx_cell(i, 0u, n)] < 0.5 && inflowMask[n + i] > 0.5;
      v[vid] = select(0.0, params.inflowSpeed, inflowOpen);
    }
    return;
  }

  if (j == n) {
    if (params.bcY == 0u) {
      if (solid[idx_cell(i, n - 1u, n)] > 0.5 || solid[idx_cell(i, 0u, n)] > 0.5) {
        v[vid] = 0.0;
      } else {
        v[vid] = v[idx_v(i, 0u, n)];
      }
    } else if (params.bcY == 1u) {
      v[vid] = 0.0;
    } else {
      if (solid[idx_cell(i, n - 1u, n)] > 0.5) {
        v[vid] = 0.0;
      }
    }
    return;
  }

  // Interior horizontal face between (i, j - 1) and (i, j)
  if (solid[idx_cell(i, j - 1u, n)] > 0.5 || solid[idx_cell(i, j, n)] > 0.5) {
    v[vid] = 0.0;
  }
}
