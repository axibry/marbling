struct ViscParams {
  n: u32,
  bcX: u32,
  bcY: u32,
  parity: u32,
  alpha: f32,
  inflowSpeed: f32,
  wallSlip: u32,
  omega: f32,
};

@group(0) @binding(0) var<uniform> params: ViscParams;
@group(0) @binding(1) var<storage, read> rhs: array<f32>;
@group(0) @binding(2) var<storage, read_write> vel: array<f32>;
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

// Implicit Red-Black Gauss-Seidel for (I - alpha * Laplacian) u = rhs
@compute @workgroup_size(8, 8)
fn diffuse_u(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n = params.n;
  let i = gid.x;
  let j = gid.y;
  if (i > n || j >= n) {
    return;
  }
  if (((i + j) & 1u) != params.parity) {
    return;
  }

  let uid = idx_u(i, j, n);
  if (i == 0u) {
    if (params.bcX == 1u) {
      vel[uid] = 0.0;
      return;
    }
    if (params.bcX == 2u) {
      let inflowOpen = solid[idx_cell(0u, j, n)] < 0.5 && inflowMask[j] > 0.5;
      vel[uid] = select(0.0, params.inflowSpeed, inflowOpen);
      return;
    }
  }
  if (i == n) {
    if (params.bcX == 1u) {
      vel[uid] = 0.0;
      return;
    }
    if (params.bcX == 0u) {
      // Seam updated identically to i == 0 after pass via bc_u
      return;
    }
  }

  let leftCell = select(i - 1u, n - 1u, i == 0u);
  let rightCell = select(i, 0u, i == n);
  if (i < n && solid[idx_cell(rightCell, j, n)] > 0.5) {
    vel[uid] = 0.0;
    return;
  }
  if ((i > 0u || params.bcX == 0u) && solid[idx_cell(leftCell, j, n)] > 0.5) {
    vel[uid] = 0.0;
    return;
  }

  let a = params.alpha;
  var sum = 0.0;
  var count = 0.0;

  // X neighbors
  if (i > 0u) {
    sum += vel[idx_u(i - 1u, j, n)];
    count += 1.0;
  } else if (params.bcX == 0u) {
    sum += vel[idx_u(n - 1u, j, n)];
    count += 1.0;
  }

  if (i < n) {
    let ir = select(i + 1u, 0u, params.bcX == 0u && i + 1u == n);
    sum += vel[idx_u(ir, j, n)];
    count += 1.0;
  }

  // Y neighbors
  if (j > 0u) {
    sum += vel[idx_u(i, j - 1u, n)];
    count += 1.0;
  } else if (params.bcY == 0u) {
    sum += vel[idx_u(i, n - 1u, n)];
    count += 1.0;
  } else if (params.wallSlip == 1u && params.bcY == 1u) {
    // No-slip ghost = -u => contributes +2*alpha to diagonal
    count += 2.0;
  }

  if (j + 1u < n) {
    sum += vel[idx_u(i, j + 1u, n)];
    count += 1.0;
  } else if (params.bcY == 0u) {
    sum += vel[idx_u(i, 0u, n)];
    count += 1.0;
  } else if (params.wallSlip == 1u && params.bcY == 1u) {
    count += 2.0;
  }

  let gs = (rhs[uid] + a * sum) / (1.0 + a * count);
  vel[uid] += params.omega * (gs - vel[uid]);
}

@compute @workgroup_size(8, 8)
fn diffuse_v(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n = params.n;
  let i = gid.x;
  let j = gid.y;
  if (i >= n || j > n) {
    return;
  }
  if (((i + j) & 1u) != params.parity) {
    return;
  }

  let vid = idx_v(i, j, n);
  if (j == 0u) {
    if (params.bcY == 1u) {
      vel[vid] = 0.0;
      return;
    }
    if (params.bcY == 2u) {
      let inflowOpen = solid[idx_cell(i, 0u, n)] < 0.5 && inflowMask[n + i] > 0.5;
      vel[vid] = select(0.0, params.inflowSpeed, inflowOpen);
      return;
    }
  }
  if (j == n) {
    if (params.bcY == 1u) {
      vel[vid] = 0.0;
      return;
    }
    if (params.bcY == 0u) {
      return;
    }
  }

  let downCell = select(j - 1u, n - 1u, j == 0u);
  let upCell = select(j, 0u, j == n);
  if (j < n && solid[idx_cell(i, upCell, n)] > 0.5) {
    vel[vid] = 0.0;
    return;
  }
  if ((j > 0u || params.bcY == 0u) && solid[idx_cell(i, downCell, n)] > 0.5) {
    vel[vid] = 0.0;
    return;
  }

  let a = params.alpha;
  var sum = 0.0;
  var count = 0.0;

  // X neighbors
  if (i > 0u) {
    sum += vel[idx_v(i - 1u, j, n)];
    count += 1.0;
  } else if (params.bcX == 0u) {
    sum += vel[idx_v(n - 1u, j, n)];
    count += 1.0;
  } else if (params.wallSlip == 1u && params.bcX == 1u) {
    count += 2.0;
  }

  if (i + 1u < n) {
    sum += vel[idx_v(i + 1u, j, n)];
    count += 1.0;
  } else if (params.bcX == 0u) {
    sum += vel[idx_v(0u, j, n)];
    count += 1.0;
  } else if (params.wallSlip == 1u && params.bcX == 1u) {
    count += 2.0;
  }

  // Y neighbors
  if (j > 0u) {
    sum += vel[idx_v(i, j - 1u, n)];
    count += 1.0;
  } else if (params.bcY == 0u) {
    sum += vel[idx_v(i, n - 1u, n)];
    count += 1.0;
  }

  if (j < n) {
    let ju = select(j + 1u, 0u, params.bcY == 0u && j + 1u == n);
    sum += vel[idx_v(i, ju, n)];
    count += 1.0;
  }

  let gs = (rhs[vid] + a * sum) / (1.0 + a * count);
  vel[vid] += params.omega * (gs - vel[vid]);
}
