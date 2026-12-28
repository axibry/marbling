struct MgParams {
  n: u32,
  bcX: u32,
  bcY: u32,
  parity: u32,
  coarseN: u32,
  coarseHalfIters: u32,
  hasNullspace: u32,
  pad2: u32,
};

struct Transfer4 {
  c0: i32,
  c1: i32,
  c2: i32,
  c3: i32,
  w0: f32,
  w1: f32,
  w2: f32,
  w3: f32,
};

@group(0) @binding(0) var<uniform> params: MgParams;
@group(0) @binding(1) var<storage, read_write> x_rw: array<f32>;
@group(0) @binding(2) var<storage, read> x_ro: array<f32>;
@group(0) @binding(3) var<storage, read> b_ro: array<f32>;
@group(0) @binding(4) var<storage, read_write> out_rw: array<f32>;
@group(0) @binding(5) var<storage, read> solid: array<f32>;
@group(0) @binding(6) var<storage, read> face_ro: array<vec2<f32>>;
@group(0) @binding(7) var<storage, read_write> face_rw: array<vec2<f32>>;
@group(0) @binding(8) var<storage, read> solid_coarse: array<f32>;

fn idx(i: u32, j: u32, n: u32) -> u32 {
  return j * n + i;
}

// Build level-0 face conductances (right=.x, top=.y) from fine solid mask & boundary modes.
// Bindings used: 0 (params), 5 (solid), 7 (face_rw)
@compute @workgroup_size(8, 8)
fn build_fine_faces(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n = params.n;
  let i = gid.x;
  let j = gid.y;
  if (i >= n || j >= n) { return; }

  let cid = idx(i, j, n);
  if (solid[cid] > 0.5) {
    face_rw[cid] = vec2<f32>(0.0, 0.0);
    return;
  }

  var fx = 0.0;
  if (i + 1u < n) {
    fx = select(0.0, 1.0, solid[idx(i + 1u, j, n)] < 0.5);
  } else if (params.bcX == 0u) {
    fx = select(0.0, 1.0, solid[idx(0u, j, n)] < 0.5);
  } else if (params.bcX == 2u) {
    // Outflow Dirichlet p = 0 outside x = N
    fx = 1.0;
  }

  var fy = 0.0;
  if (j + 1u < n) {
    fy = select(0.0, 1.0, solid[idx(i, j + 1u, n)] < 0.5);
  } else if (params.bcY == 0u) {
    fy = select(0.0, 1.0, solid[idx(i, 0u, n)] < 0.5);
  } else if (params.bcY == 2u) {
    // Outflow Dirichlet p = 0 outside y = N
    fy = 1.0;
  }

  face_rw[cid] = vec2<f32>(fx, fy);
}

// Coarsen solid mask and finite-volume boundary face apertures (average of the 2 fine faces
// on each coarse-cell boundary). Preserves thin 1-cell barriers on every coarse level!
// Bindings used: 0 (params), 4 (out_rw = solid_coarse), 5 (solid = solid_fine),
//                6 (face_ro = face_fine), 7 (face_rw = face_coarse)
@compute @workgroup_size(8, 8)
fn restrict_solid_and_faces(@builtin(global_invocation_id) gid: vec3<u32>) {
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

  let ccid = idx(ci, cj, cn);
  out_rw[ccid] = min(min(s00, s10), min(s01, s11));

  let fxC = 0.5 * (face_ro[idx(fi + 1u, fj, fn_)].x + face_ro[idx(fi + 1u, fj + 1u, fn_)].x);
  let fyC = 0.5 * (face_ro[idx(fi, fj + 1u, fn_)].y + face_ro[idx(fi + 1u, fj + 1u, fn_)].y);
  face_rw[ccid] = vec2<f32>(fxC, fyC);
}

fn stencil_sum_diag_rw(i: u32, j: u32, n: u32, bcX: u32, bcY: u32) -> vec2<f32> {
  let cid = idx(i, j, n);
  let ownFace = face_ro[cid];
  var neighborSum = 0.0;
  var diag = 0.0;

  // Left face
  if (i > 0u) {
    let lid = idx(i - 1u, j, n);
    let w = face_ro[lid].x;
    if (w > 0.0) { diag += w; neighborSum += w * x_rw[lid]; }
  } else if (bcX == 0u) {
    let lid = idx(n - 1u, j, n);
    let w = face_ro[lid].x;
    if (w > 0.0) { diag += w; neighborSum += w * x_rw[lid]; }
  }

  // Right face (for bcX == 2u at i == n - 1, Dirichlet p = 0 => diag += w, neighborSum += 0)
  if (ownFace.x > 0.0) {
    diag += ownFace.x;
    if (i + 1u < n) {
      neighborSum += ownFace.x * x_rw[idx(i + 1u, j, n)];
    } else if (bcX == 0u) {
      neighborSum += ownFace.x * x_rw[idx(0u, j, n)];
    }
  }

  // Bottom face
  if (j > 0u) {
    let did = idx(i, j - 1u, n);
    let w = face_ro[did].y;
    if (w > 0.0) { diag += w; neighborSum += w * x_rw[did]; }
  } else if (bcY == 0u) {
    let did = idx(i, n - 1u, n);
    let w = face_ro[did].y;
    if (w > 0.0) { diag += w; neighborSum += w * x_rw[did]; }
  }

  // Top face (for bcY == 2u at j == n - 1, Dirichlet p = 0 => diag += w, neighborSum += 0)
  if (ownFace.y > 0.0) {
    diag += ownFace.y;
    if (j + 1u < n) {
      neighborSum += ownFace.y * x_rw[idx(i, j + 1u, n)];
    } else if (bcY == 0u) {
      neighborSum += ownFace.y * x_rw[idx(i, 0u, n)];
    }
  }

  return vec2<f32>(neighborSum, diag);
}

fn stencil_sum_diag_ro(i: u32, j: u32, n: u32, bcX: u32, bcY: u32) -> vec2<f32> {
  let cid = idx(i, j, n);
  let ownFace = face_ro[cid];
  var neighborSum = 0.0;
  var diag = 0.0;

  if (i > 0u) {
    let lid = idx(i - 1u, j, n);
    let w = face_ro[lid].x;
    if (w > 0.0) { diag += w; neighborSum += w * x_ro[lid]; }
  } else if (bcX == 0u) {
    let lid = idx(n - 1u, j, n);
    let w = face_ro[lid].x;
    if (w > 0.0) { diag += w; neighborSum += w * x_ro[lid]; }
  }

  if (ownFace.x > 0.0) {
    diag += ownFace.x;
    if (i + 1u < n) {
      neighborSum += ownFace.x * x_ro[idx(i + 1u, j, n)];
    } else if (bcX == 0u) {
      neighborSum += ownFace.x * x_ro[idx(0u, j, n)];
    }
  }

  if (j > 0u) {
    let did = idx(i, j - 1u, n);
    let w = face_ro[did].y;
    if (w > 0.0) { diag += w; neighborSum += w * x_ro[did]; }
  } else if (bcY == 0u) {
    let did = idx(i, n - 1u, n);
    let w = face_ro[did].y;
    if (w > 0.0) { diag += w; neighborSum += w * x_ro[did]; }
  }

  if (ownFace.y > 0.0) {
    diag += ownFace.y;
    if (j + 1u < n) {
      neighborSum += ownFace.y * x_ro[idx(i, j + 1u, n)];
    } else if (bcY == 0u) {
      neighborSum += ownFace.y * x_ro[idx(i, 0u, n)];
    }
  }

  return vec2<f32>(neighborSum, diag);
}

// Bindings used: 0 (params), 1 (x_rw), 3 (b_ro), 5 (solid), 6 (face_ro)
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
// Bindings used: 0 (params), 2 (x_ro), 3 (b_ro), 4 (out_rw), 5 (solid), 6 (face_ro)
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
// Bindings used: 0 (params), 2 (x_ro), 4 (out_rw), 5 (solid), 6 (face_ro)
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

// Shared face-blocked bilinear transfer weights for fine cell (fi, fj).
// Both prolong_add and restrict_residual call this exact function so R == P^T identically.
fn fine_transfer_weights(fi: u32, fj: u32) -> Transfer4 {
  let n = params.n;
  let ni = i32(n);
  let cn = params.coarseN;
  let cni = i32(cn);

  let cx0 = i32(fi >> 1u);
  let cy0 = i32(fj >> 1u);

  // X partner
  let sx = select(1, -1, (fi & 1u) == 0u);
  let rx = cx0 + sx;
  var cx1: i32 = -1;
  var wx0: f32 = 0.75;
  var wx1: f32 = 0.25;
  if (rx >= 0 && rx < cni) {
    cx1 = rx;
  } else if (params.bcX == 0u) {
    cx1 = (rx + cni) % cni;
  } else if (params.bcX == 2u && rx >= cni) {
    cx1 = -1;
    wx0 = 0.75;
    wx1 = 0.0;
  } else {
    cx1 = -1;
    wx0 = 1.0;
    wx1 = 0.0;
  }

  var fiNbr: u32 = fi;
  if (cx1 >= 0) {
    fiNbr = u32((i32(fi) + sx + ni) % ni);
    let faceColF = select(fiNbr, fi, sx == 1);
    if (face_ro[idx(faceColF, fj, n)].x <= 0.0 || solid_coarse[idx(u32(cx1), u32(cy0), cn)] > 0.5) {
      cx1 = -1;
      wx0 = 1.0;
      wx1 = 0.0;
    }
  }

  // Y partner
  let sy = select(1, -1, (fj & 1u) == 0u);
  let ry = cy0 + sy;
  var cy1: i32 = -1;
  var wy0: f32 = 0.75;
  var wy1: f32 = 0.25;
  if (ry >= 0 && ry < cni) {
    cy1 = ry;
  } else if (params.bcY == 0u) {
    cy1 = (ry + cni) % cni;
  } else if (params.bcY == 2u && ry >= cni) {
    cy1 = -1;
    wy0 = 0.75;
    wy1 = 0.0;
  } else {
    cy1 = -1;
    wy0 = 1.0;
    wy1 = 0.0;
  }

  var fjNbr: u32 = fj;
  if (cy1 >= 0) {
    fjNbr = u32((i32(fj) + sy + ni) % ni);
    let faceRowF = select(fjNbr, fj, sy == 1);
    if (face_ro[idx(fi, faceRowF, n)].y <= 0.0 || solid_coarse[idx(u32(cx0), u32(cy1), cn)] > 0.5) {
      cy1 = -1;
      wy0 = 1.0;
      wy1 = 0.0;
    }
  }

  let c00 = i32(idx(u32(cx0), u32(cy0), cn));
  let c10 = select(-1, i32(idx(u32(cx1), u32(cy0), cn)), cx1 >= 0);
  let c01 = select(-1, i32(idx(u32(cx0), u32(cy1), cn)), cy1 >= 0);
  var c11: i32 = -1;
  var w00 = wx0 * wy0;
  let w10 = wx1 * wy0;
  let w01 = wx0 * wy1;
  var w11 = 0.0;

  if (cx1 >= 0 && cy1 >= 0) {
    let diagCid = idx(u32(cx1), u32(cy1), cn);
    let faceColF = select(fiNbr, fi, sx == 1);
    let faceRowF = select(fjNbr, fj, sy == 1);
    let pathXY = face_ro[idx(fiNbr, faceRowF, n)].y > 0.0;
    let pathYX = face_ro[idx(faceColF, fjNbr, n)].x > 0.0;
    if (solid_coarse[diagCid] < 0.5 && pathXY && pathYX) {
      c11 = i32(diagCid);
      w11 = wx1 * wy1;
    } else {
      // Wall blocks diagonal corner: fold corner weight back to parent cell
      w00 += wx1 * wy1;
    }
  }

  return Transfer4(c00, c10, c01, c11, w00, w10, w01, w11);
}

// Exact algebraic transpose R = P^T of face-blocked bilinear prolongation.
// Bindings used: 0 (params), 2 (x_ro = r_fine), 4 (out_rw = b_coarse),
//                5 (solid = solid_fine), 6 (face_ro = face_fine), 8 (solid_coarse)
@compute @workgroup_size(8, 8)
fn restrict_residual(@builtin(global_invocation_id) gid: vec3<u32>) {
  let cn = params.coarseN;
  let ci = gid.x;
  let cj = gid.y;
  if (ci >= cn || cj >= cn) { return; }

  let ccid = idx(ci, cj, cn);
  if (solid_coarse[ccid] > 0.5) {
    out_rw[ccid] = 0.0;
    return;
  }

  let fn_ = params.n;
  let fni = i32(fn_);
  let targetC = i32(ccid);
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

    for (var di: i32 = -1; di <= 2; di++) {
      var fi = i32(ci) * 2 + di;
      if (fi < 0 || fi >= fni) {
        if (params.bcX == 0u) {
          fi = (fi + fni) % fni;
        } else {
          continue;
        }
      }

      let fcid = idx(u32(fi), u32(fj), fn_);
      if (solid[fcid] > 0.5) { continue; }
      let tr = fine_transfer_weights(u32(fi), u32(fj));
      var w = 0.0;
      if (tr.c0 == targetC) { w += tr.w0; }
      if (tr.c1 == targetC) { w += tr.w1; }
      if (tr.c2 == targetC) { w += tr.w2; }
      if (tr.c3 == targetC) { w += tr.w3; }
      if (w > 0.0) {
        sum += w * x_ro[fcid];
      }
    }
  }

  out_rw[ccid] = sum;
}

// Face-blocked bilinear prolongation & add: x_rw (x_fine) += P * b_ro (x_coarse) on fluid cells.
// Bindings used: 0 (params), 1 (x_rw = x_fine), 3 (b_ro = x_coarse),
//                5 (solid = solid_fine), 6 (face_ro = face_fine), 8 (solid_coarse)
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

  let tr = fine_transfer_weights(fi, fj);
  var val = tr.w0 * b_ro[u32(tr.c0)];
  if (tr.c1 >= 0) { val += tr.w1 * b_ro[u32(tr.c1)]; }
  if (tr.c2 >= 0) { val += tr.w2 * b_ro[u32(tr.c2)]; }
  if (tr.c3 >= 0) { val += tr.w3 * b_ro[u32(tr.c3)]; }
  x_rw[cid] += val;
}

var<workgroup> wg_x: array<f32, 16>;
var<workgroup> wg_b: array<f32, 16>;
var<workgroup> wg_solid: array<f32, 16>;
var<workgroup> wg_face: array<vec2<f32>, 16>;

fn coarse_step_cell(i: u32, j: u32, cid: u32, bcX: u32, bcY: u32) -> f32 {
  if (wg_solid[cid] > 0.5) {
    return 0.0;
  }
  let ownFace = wg_face[cid];
  var neighborSum = 0.0;
  var diag = 0.0;

  if (i > 0u) {
    let lid = j * 4u + (i - 1u);
    let w = wg_face[lid].x;
    if (w > 0.0) { diag += w; neighborSum += w * wg_x[lid]; }
  } else if (bcX == 0u) {
    let lid = j * 4u + 3u;
    let w = wg_face[lid].x;
    if (w > 0.0) { diag += w; neighborSum += w * wg_x[lid]; }
  }

  if (ownFace.x > 0.0) {
    diag += ownFace.x;
    if (i + 1u < 4u) {
      neighborSum += ownFace.x * wg_x[j * 4u + (i + 1u)];
    } else if (bcX == 0u) {
      neighborSum += ownFace.x * wg_x[j * 4u];
    }
  }

  if (j > 0u) {
    let did = (j - 1u) * 4u + i;
    let w = wg_face[did].y;
    if (w > 0.0) { diag += w; neighborSum += w * wg_x[did]; }
  } else if (bcY == 0u) {
    let did = 3u * 4u + i;
    let w = wg_face[did].y;
    if (w > 0.0) { diag += w; neighborSum += w * wg_x[did]; }
  }

  if (ownFace.y > 0.0) {
    diag += ownFace.y;
    if (j + 1u < 4u) {
      neighborSum += ownFace.y * wg_x[(j + 1u) * 4u + i];
    } else if (bcY == 0u) {
      neighborSum += ownFace.y * wg_x[i];
    }
  }

  if (diag > 0.0) {
    return (wg_b[cid] + neighborSum) / diag;
  }
  return 0.0;
}

// Fused symmetric 4x4 coarse solve: optional zero-mean on b, half Red->Black + half Black->Red
// RBGS sweeps in workgroup shared memory, and optional zero-mean on x — all in 1 dispatch!
// Bindings used: 0 (params), 1 (x_rw), 3 (b_ro), 5 (solid), 6 (face_ro)
@compute @workgroup_size(4, 4)
fn coarse_solve(@builtin(local_invocation_id) lid: vec3<u32>) {
  let i = lid.x;
  let j = lid.y;
  let cid = j * 4u + i;
  let parity = (i + j) & 1u;
  let bcX = params.bcX;
  let bcY = params.bcY;
  let halfIters = params.coarseHalfIters;
  let hasNullspace = params.hasNullspace != 0u;

  wg_x[cid] = 0.0;
  wg_b[cid] = b_ro[cid];
  wg_solid[cid] = solid[cid];
  wg_face[cid] = face_ro[cid];
  workgroupBarrier();

  if (hasNullspace) {
    if (cid == 0u) {
      var sum = 0.0;
      var count = 0.0;
      for (var k = 0u; k < 16u; k++) {
        if (wg_solid[k] < 0.5) {
          sum += wg_b[k];
          count += 1.0;
        }
      }
      if (count > 0.0) {
        let mean = sum / count;
        for (var k = 0u; k < 16u; k++) {
          wg_b[k] = select(0.0, wg_b[k] - mean, wg_solid[k] < 0.5);
        }
      }
    }
    workgroupBarrier();
  }

  // Forward sweeps: Red (0) then Black (1)
  for (var s = 0u; s < halfIters; s++) {
    if (parity == 0u) {
      wg_x[cid] = coarse_step_cell(i, j, cid, bcX, bcY);
    }
    workgroupBarrier();
    if (parity == 1u) {
      wg_x[cid] = coarse_step_cell(i, j, cid, bcX, bcY);
    }
    workgroupBarrier();
  }

  // Reverse sweeps: Black (1) then Red (0) for exact V-cycle symmetry
  for (var s = 0u; s < halfIters; s++) {
    if (parity == 1u) {
      wg_x[cid] = coarse_step_cell(i, j, cid, bcX, bcY);
    }
    workgroupBarrier();
    if (parity == 0u) {
      wg_x[cid] = coarse_step_cell(i, j, cid, bcX, bcY);
    }
    workgroupBarrier();
  }

  if (hasNullspace) {
    if (cid == 0u) {
      var sum = 0.0;
      var count = 0.0;
      for (var k = 0u; k < 16u; k++) {
        if (wg_solid[k] < 0.5) {
          sum += wg_x[k];
          count += 1.0;
        }
      }
      if (count > 0.0) {
        let mean = sum / count;
        for (var k = 0u; k < 16u; k++) {
          wg_x[k] = select(0.0, wg_x[k] - mean, wg_solid[k] < 0.5);
        }
      }
    }
    workgroupBarrier();
  }

  x_rw[cid] = wg_x[cid];
}
