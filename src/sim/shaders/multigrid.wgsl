struct MgParams {
  n: u32,
  bcX: u32,
  bcY: u32,
  parity: u32,
  coarseN: u32,
  pad0: u32,
  pad1: u32,
  pad2: u32,
};

@group(0) @binding(0) var<uniform> params: MgParams;
@group(0) @binding(1) var<storage, read_write> x_rw: array<f32>;
@group(0) @binding(2) var<storage, read> x_ro: array<f32>;
@group(0) @binding(3) var<storage, read> b_ro: array<f32>;
@group(0) @binding(4) var<storage, read_write> out_rw: array<f32>;
@group(0) @binding(5) var<storage, read> solid: array<f32>;

fn idx(i: u32, j: u32, n: u32) -> u32 {
  return j * n + i;
}

fn stencil_sum_diag_rw(i: u32, j: u32, n: u32, bcX: u32, bcY: u32) -> vec2<f32> {
  var neighborSum = 0.0;
  var diag = 0.0;

  if (i > 0u) {
    let nid = idx(i - 1u, j, n);
    if (solid[nid] < 0.5) { diag += 1.0; neighborSum += x_rw[nid]; }
  } else if (bcX == 0u) {
    let nid = idx(n - 1u, j, n);
    if (solid[nid] < 0.5) { diag += 1.0; neighborSum += x_rw[nid]; }
  }

  if (i + 1u < n) {
    let nid = idx(i + 1u, j, n);
    if (solid[nid] < 0.5) { diag += 1.0; neighborSum += x_rw[nid]; }
  } else if (bcX == 0u) {
    let nid = idx(0u, j, n);
    if (solid[nid] < 0.5) { diag += 1.0; neighborSum += x_rw[nid]; }
  } else if (bcX == 2u) {
    diag += 1.0;
  }

  if (j > 0u) {
    let nid = idx(i, j - 1u, n);
    if (solid[nid] < 0.5) { diag += 1.0; neighborSum += x_rw[nid]; }
  } else if (bcY == 0u) {
    let nid = idx(i, n - 1u, n);
    if (solid[nid] < 0.5) { diag += 1.0; neighborSum += x_rw[nid]; }
  }

  if (j + 1u < n) {
    let nid = idx(i, j + 1u, n);
    if (solid[nid] < 0.5) { diag += 1.0; neighborSum += x_rw[nid]; }
  } else if (bcY == 0u) {
    let nid = idx(i, 0u, n);
    if (solid[nid] < 0.5) { diag += 1.0; neighborSum += x_rw[nid]; }
  } else if (bcY == 2u) {
    diag += 1.0;
  }

  return vec2<f32>(neighborSum, diag);
}

fn stencil_sum_diag_ro(i: u32, j: u32, n: u32, bcX: u32, bcY: u32) -> vec2<f32> {
  var neighborSum = 0.0;
  var diag = 0.0;

  if (i > 0u) {
    let nid = idx(i - 1u, j, n);
    if (solid[nid] < 0.5) { diag += 1.0; neighborSum += x_ro[nid]; }
  } else if (bcX == 0u) {
    let nid = idx(n - 1u, j, n);
    if (solid[nid] < 0.5) { diag += 1.0; neighborSum += x_ro[nid]; }
  }

  if (i + 1u < n) {
    let nid = idx(i + 1u, j, n);
    if (solid[nid] < 0.5) { diag += 1.0; neighborSum += x_ro[nid]; }
  } else if (bcX == 0u) {
    let nid = idx(0u, j, n);
    if (solid[nid] < 0.5) { diag += 1.0; neighborSum += x_ro[nid]; }
  } else if (bcX == 2u) {
    diag += 1.0;
  }

  if (j > 0u) {
    let nid = idx(i, j - 1u, n);
    if (solid[nid] < 0.5) { diag += 1.0; neighborSum += x_ro[nid]; }
  } else if (bcY == 0u) {
    let nid = idx(i, n - 1u, n);
    if (solid[nid] < 0.5) { diag += 1.0; neighborSum += x_ro[nid]; }
  }

  if (j + 1u < n) {
    let nid = idx(i, j + 1u, n);
    if (solid[nid] < 0.5) { diag += 1.0; neighborSum += x_ro[nid]; }
  } else if (bcY == 0u) {
    let nid = idx(i, 0u, n);
    if (solid[nid] < 0.5) { diag += 1.0; neighborSum += x_ro[nid]; }
  } else if (bcY == 2u) {
    diag += 1.0;
  }

  return vec2<f32>(neighborSum, diag);
}

// Bindings used: 0 (params), 1 (x_rw), 3 (b_ro), 5 (solid)
@compute @workgroup_size(8, 8)
fn rbgs_smooth(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n = params.n;
  let i = gid.x;
  let j = gid.y;
  if (i >= n || j >= n) { return; }
  if (((i + j) & 1u) != params.parity) { return; }

  let cid = idx(i, j, n);
  if (solid[cid] > 0.5) {
    x_rw[cid] = 0.0;
    return;
  }

  let sd = stencil_sum_diag_rw(i, j, n, params.bcX, params.bcY);
  if (sd.y > 0.0) {
    x_rw[cid] = (b_ro[cid] + sd.x) / sd.y;
  } else {
    x_rw[cid] = 0.0;
  }
}

// Residual: out_rw = b_ro - A * x_ro
// Bindings used: 0 (params), 2 (x_ro), 3 (b_ro), 4 (out_rw), 5 (solid)
@compute @workgroup_size(8, 8)
fn compute_residual(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n = params.n;
  let i = gid.x;
  let j = gid.y;
  if (i >= n || j >= n) { return; }
  let cid = idx(i, j, n);
  if (solid[cid] > 0.5) {
    out_rw[cid] = 0.0;
    return;
  }
  let sd = stencil_sum_diag_ro(i, j, n, params.bcX, params.bcY);
  out_rw[cid] = b_ro[cid] - (sd.y * x_ro[cid] - sd.x);
}

// Apply A: out_rw = A * x_ro
// Bindings used: 0 (params), 2 (x_ro), 4 (out_rw), 5 (solid)
@compute @workgroup_size(8, 8)
fn apply_A(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n = params.n;
  let i = gid.x;
  let j = gid.y;
  if (i >= n || j >= n) { return; }
  let cid = idx(i, j, n);
  if (solid[cid] > 0.5) {
    out_rw[cid] = 0.0;
    return;
  }
  let sd = stencil_sum_diag_ro(i, j, n, params.bcX, params.bcY);
  out_rw[cid] = sd.y * x_ro[cid] - sd.x;
}

// Cell-centered 1D bilinear interpolation partner & weights for fine cell fi on coarse grid of size cn.
// Returns vec4f(c0, w0, c1, w1) where c1 < 0 indicates no partner contribution.
fn fine_to_coarse_1d(fi: u32, cn: u32, bc: u32) -> vec4<f32> {
  let c0 = i32(fi >> 1u);
  let s = select(1, -1, (fi & 1u) == 0u);
  let raw1 = c0 + s;
  let cni = i32(cn);
  if (raw1 >= 0 && raw1 < cni) {
    return vec4<f32>(f32(c0), 0.75, f32(raw1), 0.25);
  }
  if (bc == 0u) {
    let wrapped = (raw1 + cni) % cni;
    return vec4<f32>(f32(c0), 0.75, f32(wrapped), 0.25);
  }
  if (bc == 2u && raw1 >= cni) {
    // Outflow Dirichlet p = 0 outside domain
    return vec4<f32>(f32(c0), 0.75, -1.0, 0.0);
  }
  // Neumann wall / inflow: clamp to c0 so total weight = 1.0
  return vec4<f32>(f32(c0), 1.0, -1.0, 0.0);
}

fn fine_weight_1d(fi: u32, ci: i32, cn: u32, bc: u32) -> f32 {
  let fc = fine_to_coarse_1d(fi, cn, bc);
  var w = 0.0;
  if (i32(fc.x) == ci) { w += fc.y; }
  if (fc.z >= 0.0 && i32(fc.z) == ci) { w += fc.w; }
  return w;
}

// Exact algebraic transpose R = P^T of cell-centered bilinear prolongation (total weight = 4.0).
// Bindings used: 0 (params), 2 (x_ro = r_fine), 4 (out_rw = b_coarse), 5 (solid_fine)
@compute @workgroup_size(8, 8)
fn restrict_residual(@builtin(global_invocation_id) gid: vec3<u32>) {
  let cn = params.coarseN;
  let ci = gid.x;
  let cj = gid.y;
  if (ci >= cn || cj >= cn) { return; }
  let fn_ = params.n;
  let fni = i32(fn_);

  var sum = 0.0;
  for (var dj: i32 = -1; dj <= 2; dj++) {
    var fj = i32(cj) * 2 + dj;
    if (fj < 0 || fj >= fni) {
      if (params.bcY == 0u) {
        fj = (fj + fni) % fni;
      } else {
        continue;
      }
    }
    let wy = fine_weight_1d(u32(fj), i32(cj), cn, params.bcY);
    if (wy == 0.0) { continue; }

    for (var di: i32 = -1; di <= 2; di++) {
      var fi = i32(ci) * 2 + di;
      if (fi < 0 || fi >= fni) {
        if (params.bcX == 0u) {
          fi = (fi + fni) % fni;
        } else {
          continue;
        }
      }
      let wx = fine_weight_1d(u32(fi), i32(ci), cn, params.bcX);
      if (wx == 0.0) { continue; }

      let cid = idx(u32(fi), u32(fj), fn_);
      if (solid[cid] < 0.5) {
        sum += wx * wy * x_ro[cid];
      }
    }
  }

  out_rw[idx(ci, cj, cn)] = sum;
}

// Restrict solid mask: coarse cell is solid iff all 4 fine cells are solid.
// Bindings used: 0 (params), 4 (out_rw = solid_coarse), 5 (solid_fine)
@compute @workgroup_size(8, 8)
fn restrict_solid(@builtin(global_invocation_id) gid: vec3<u32>) {
  let cn = params.coarseN;
  let ci = gid.x;
  let cj = gid.y;
  if (ci >= cn || cj >= cn) { return; }
  let fn_ = params.n;
  let fi = ci * 2u;
  let fj = cj * 2u;

  let s00 = solid[idx(fi, fj, fn_)];
  let s10 = solid[idx(fi + 1u, fj, fn_)];
  let s01 = solid[idx(fi, fj + 1u, fn_)];
  let s11 = solid[idx(fi + 1u, fj + 1u, fn_)];

  out_rw[idx(ci, cj, cn)] = min(min(s00, s10), min(s01, s11));
}

// Cell-centered bilinear prolongation & add: x_rw (x_fine) += P * b_ro (x_coarse) on fluid cells.
// Bindings used: 0 (params), 1 (x_rw = x_fine), 3 (b_ro = x_coarse), 5 (solid_fine)
@compute @workgroup_size(8, 8)
fn prolong_add(@builtin(global_invocation_id) gid: vec3<u32>) {
  let fn_ = params.n;
  let fi = gid.x;
  let fj = gid.y;
  if (fi >= fn_ || fj >= fn_) { return; }
  let cid = idx(fi, fj, fn_);
  if (solid[cid] > 0.5) {
    x_rw[cid] = 0.0;
    return;
  }

  let cn = params.coarseN;
  let fx = fine_to_coarse_1d(fi, cn, params.bcX);
  let fy = fine_to_coarse_1d(fj, cn, params.bcY);
  let cx0 = u32(fx.x);
  let cy0 = u32(fy.x);

  var val = fx.y * fy.y * b_ro[idx(cx0, cy0, cn)];
  if (fx.z >= 0.0) {
    val += fx.w * fy.y * b_ro[idx(u32(fx.z), cy0, cn)];
  }
  if (fy.z >= 0.0) {
    val += fx.y * fy.w * b_ro[idx(cx0, u32(fy.z), cn)];
  }
  if (fx.z >= 0.0 && fy.z >= 0.0) {
    val += fx.w * fy.w * b_ro[idx(u32(fx.z), u32(fy.z), cn)];
  }
  x_rw[cid] += val;
}

// Symmetric nullspace projection (x -= mean(x) over fluid cells) on the coarsest 4x4 level.
// Eliminates constant-mode pressure gauge drift in periodic/walled (all-Neumann) solves.
// Bindings used: 0 (params), 1 (x_rw), 5 (solid)
@compute @workgroup_size(1)
fn zero_mean_coarse() {
  let n = params.n;
  let totalCells = n * n;
  var sum = 0.0;
  var count = 0.0;
  for (var k = 0u; k < totalCells; k++) {
    if (solid[k] < 0.5) {
      sum += x_rw[k];
      count += 1.0;
    }
  }
  if (count <= 0.0) { return; }
  let mean = sum / count;
  for (var k = 0u; k < totalCells; k++) {
    if (solid[k] < 0.5) {
      x_rw[k] -= mean;
    } else {
      x_rw[k] = 0.0;
    }
  }
}

