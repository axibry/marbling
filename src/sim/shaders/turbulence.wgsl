// Milestone 5 GPU compute kernels:
// - Zonal-mean Newtonian shear-jet forcing (apply_zonal_shear_u) preserving eddies & zero periodic divergence
// - Thickness-coupled variable viscosity field builder (build_nu_field) and symmetric SPD Red-Black SOR
//   (diffuse_u_var, diffuse_v_var) coupling pigment viscosity weights w_k and thickness h_k
// - Controlled conservative zero-flux 8-channel pigment diffusion (ink_diffuse_explicit, ink_diffuse_rb,
//   ink_clamp_nonneg) for smooth atmospheric Jovian cloud blending vs sharp immiscible marbling

struct TurbParams {
  n: u32,             // simRes
  inkRes: u32,        // inkRes
  bcX: u32,           // 0 = periodic, 1 = walled, 2 = inflow
  bcY: u32,           // 0 = periodic, 1 = walled, 2 = inflow
  parity: u32,        // Red-Black checkerboard parity (0 or 1)
  wallSlip: u32,      // 0 = free-slip, 1 = no-slip
  bands: u32,         // zonal shear-jet sinusoidal band pairs (1..8)
  flags: u32,         // reserved flags
  paramA: f32,        // relaxFactor (shear), baseAlpha (nu), subAlpha / alpha (ink diff)
  paramB: f32,        // shearStrength (shear), thickAlpha (nu), omega (SOR)
  inflowSpeed: f32,   // Dirichlet inlet velocity when bc == 2
  pad0: f32,
  viscW03: vec4<f32>, // pigment viscosity weights 0..3
  viscW47: vec4<f32>, // pigment viscosity weights 4..7
};

@group(0) @binding(0) var<uniform> params: TurbParams;
@group(0) @binding(1) var<storage, read> rhsScalar: array<f32>;
@group(0) @binding(2) var<storage, read_write> velScalar: array<f32>;
@group(0) @binding(3) var<storage, read> solid: array<f32>;
@group(0) @binding(4) var<storage, read_write> nuFieldRw: array<f32>;
@group(0) @binding(5) var<storage, read> dyeIn: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> dyeOut: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read> nuFieldRo: array<f32>;

var<workgroup> wg_sum: array<f32, 256>;
var<workgroup> wg_cnt: array<u32, 256>;

fn idx_cell(i: u32, j: u32, n: u32) -> u32 {
  return j * n + i;
}

fn idx_u(i: u32, j: u32, n: u32) -> u32 {
  return j * (n + 1u) + i;
}

fn idx_v(i: u32, j: u32, n: u32) -> u32 {
  return j * n + i;
}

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

fn is_solid_ink(i: u32, j: u32, m: u32, n: u32) -> bool {
  let nf = f32(n);
  let mf = f32(m);
  let gx = clamp(((f32(i) + 0.5) / mf) * nf, 0.0, nf - 1e-4);
  let gy = clamp(((f32(j) + 0.5) / mf) * nf, 0.0, nf - 1e-4);
  let cx = min(u32(floor(gx)), n - 1u);
  let cy = min(u32(floor(gy)), n - 1u);
  return solid[idx_cell(cx, cy, n)] > 0.5;
}

fn is_zonal_u_open(i: u32, j: u32, n: u32) -> bool {
  if (params.bcX == 0u) {
    if (i >= n) { return false; }
    let leftCell = select(i - 1u, n - 1u, i == 0u);
    return solid[idx_cell(leftCell, j, n)] <= 0.5 && solid[idx_cell(i, j, n)] <= 0.5;
  }
  if (params.bcX == 1u) {
    if (i == 0u || i >= n) { return false; }
    return solid[idx_cell(i - 1u, j, n)] <= 0.5 && solid[idx_cell(i, j, n)] <= 0.5;
  }
  // Inflow X: keep Dirichlet inlet i == 0 untouched; relax interior + outflow faces i in [1..n]
  if (i == 0u || i > n) { return false; }
  if (i == n) {
    return solid[idx_cell(n - 1u, j, n)] <= 0.5;
  }
  return solid[idx_cell(i - 1u, j, n)] <= 0.5 && solid[idx_cell(i, j, n)] <= 0.5;
}

// 1 workgroup per horizontal row j = wid.x: relaxes the fluid row zonal mean toward
// U_goal(y) = shearStrength * sin(2*pi*bands*y) while leaving eddy perturbations u' = u - u_bar untouched.
// Bindings: 0 (params), 2 (velScalar = u rw), 3 (solid) (2 storage buffers)
@compute @workgroup_size(256)
fn apply_zonal_shear_u(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let n = params.n;
  let j = wid.x;
  if (j >= n) { return; }

  let lidx = lid.x;
  let maxIdx = select(n - 1u, n, params.bcX == 2u);

  var localSum = 0.0;
  var localCnt = 0u;
  var i = lidx;
  while (i <= maxIdx) {
    if (is_zonal_u_open(i, j, n)) {
      localSum += velScalar[idx_u(i, j, n)];
      localCnt += 1u;
    }
    i += 256u;
  }

  wg_sum[lidx] = localSum;
  wg_cnt[lidx] = localCnt;
  workgroupBarrier();

  var stride = 128u;
  while (stride > 0u) {
    if (lidx < stride) {
      wg_sum[lidx] += wg_sum[lidx + stride];
      wg_cnt[lidx] += wg_cnt[lidx + stride];
    }
    workgroupBarrier();
    stride >>= 1u;
  }

  let totalCnt = wg_cnt[0];
  if (totalCnt > 0u) {
    let meanU = wg_sum[0] / f32(totalCnt);
    let y = (f32(j) + 0.5) / f32(n);
    let goalU = params.paramB * sin(6.28318530718 * f32(params.bands) * y);
    let deltaU = params.paramA * (goalU - meanU);

    i = lidx;
    while (i <= maxIdx) {
      if (is_zonal_u_open(i, j, n)) {
        velScalar[idx_u(i, j, n)] += deltaU;
      }
      i += 256u;
    }
  }
  if (params.bcX == 0u && lidx == 0u) {
    velScalar[idx_u(n, j, n)] = velScalar[idx_u(0u, j, n)];
  }
}

fn sanitize_nonneg4(v: vec4<f32>) -> vec4<f32> {
  let expBits = (bitcast<vec4<u32>>(v) >> vec4<u32>(23u)) & vec4<u32>(0xffu);
  let nonFinite = expBits >= vec4<u32>(255u);
  return select(max(v, vec4<f32>(0.0)), vec4<f32>(0.0), nonFinite);
}

fn cell_weighted_ink(cid: u32) -> f32 {
  let b = cid * 2u;
  let h0 = sanitize_nonneg4(dyeIn[b]);
  let h1 = sanitize_nonneg4(dyeIn[b + 1u]);
  return dot(h0, params.viscW03) + dot(h1, params.viscW47);
}

// Downsamples (or bilinearly upsamples when inkRes < simRes) weighted 8-channel ink thickness
// onto simRes cell centers: nuFieldRw[c] = baseAlpha + thickAlpha * clamp(H_w, 0, 4).
// Bindings: 0 (params), 4 (nuFieldRw), 5 (dyeIn) (2 storage buffers)
@compute @workgroup_size(8, 8)
fn build_nu_field(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n = params.n;
  let i = gid.x;
  let j = gid.y;
  if (i >= n || j >= n) { return; }

  let m = params.inkRes;
  var hw = 0.0;

  if (m >= n) {
    let ratio = m / n;
    let sampleStep = max(1u, ratio / 8u);
    let startOff = sampleStep >> 1u;
    let x0 = i * ratio;
    let y0 = j * ratio;
    var acc = 0.0;
    var cnt = 0.0;
    var dy = startOff;
    while (dy < ratio) {
      let rowOff = (y0 + dy) * m;
      var dx = startOff;
      while (dx < ratio) {
        acc += cell_weighted_ink(rowOff + x0 + dx);
        cnt += 1.0;
        dx += sampleStep;
      }
      dy += sampleStep;
    }
    hw = acc / max(cnt, 1.0);
  } else {
    let mf = f32(m);
    let nf = f32(n);
    let uCoord = (f32(i) + 0.5) / nf;
    let vCoord = (f32(j) + 0.5) / nf;
    let perX = params.bcX == 0u;
    let perY = params.bcY == 0u;
    let fx = select(clamp(uCoord * mf - 0.5, 0.0, mf - 1.0), wrap_f(uCoord * mf - 0.5, mf), perX);
    let fy = select(clamp(vCoord * mf - 0.5, 0.0, mf - 1.0), wrap_f(vCoord * mf - 0.5, mf), perY);
    let i0 = resolve_i(i32(floor(fx)), m, perX);
    let i1 = resolve_i(i32(floor(fx)) + 1, m, perX);
    let j0 = resolve_i(i32(floor(fy)), m, perY);
    let j1 = resolve_i(i32(floor(fy)) + 1, m, perY);
    let tx = fx - floor(fx);
    let ty = fy - floor(fy);
    let a = mix(cell_weighted_ink(j0 * m + i0), cell_weighted_ink(j0 * m + i1), tx);
    let b = mix(cell_weighted_ink(j1 * m + i0), cell_weighted_ink(j1 * m + i1), tx);
    hw = mix(a, b, ty);
  }

  nuFieldRw[idx_cell(i, j, n)] = params.paramA + params.paramB * clamp(hw, 0.0, 4.0);
}

// Symmetric 4-cell average of nuFieldRo around grid corner vertex (iVert, jVert) in [0..n] x [0..n].
fn corner_alpha(iVert: u32, jVert: u32, n: u32) -> f32 {
  let hasL = (iVert > 0u) || (params.bcX == 0u);
  let hasR = (iVert < n) || (params.bcX == 0u);
  let hasD = (jVert > 0u) || (params.bcY == 0u);
  let hasU = (jVert < n) || (params.bcY == 0u);
  let iL = select(n - 1u, iVert - 1u, iVert > 0u);
  let iR = select(0u, iVert, iVert < n);
  let jD = select(n - 1u, jVert - 1u, jVert > 0u);
  let jU = select(0u, jVert, jVert < n);

  var acc = 0.0;
  var cnt = 0.0;
  if (hasL && hasD) {
    acc += nuFieldRo[idx_cell(iL, jD, n)];
    cnt += 1.0;
  }
  if (hasR && hasD) {
    acc += nuFieldRo[idx_cell(iR, jD, n)];
    cnt += 1.0;
  }
  if (hasL && hasU) {
    acc += nuFieldRo[idx_cell(iL, jU, n)];
    cnt += 1.0;
  }
  if (hasR && hasU) {
    acc += nuFieldRo[idx_cell(iR, jU, n)];
    cnt += 1.0;
  }
  return select(0.0, acc / cnt, cnt > 0.0);
}

// Symmetric SPD variable-viscosity Red-Black SOR for MAC horizontal u faces: (N + 1) x N.
// Bindings: 0 (params), 1 (rhsScalar), 2 (velScalar = u rw), 3 (solid), 7 (nuFieldRo) (4 storage buffers)
@compute @workgroup_size(8, 8)
fn diffuse_u_var(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n = params.n;
  let i = gid.x;
  let j = gid.y;
  if (i > n || j >= n) { return; }
  if (((i + j) & 1u) != params.parity) { return; }

  let uid = idx_u(i, j, n);
  if (i == 0u) {
    if (params.bcX == 1u) {
      velScalar[uid] = 0.0;
      return;
    }
    if (params.bcX == 2u) {
      let inflowOpen = solid[idx_cell(0u, j, n)] < 0.5;
      velScalar[uid] = select(0.0, params.inflowSpeed, inflowOpen);
      return;
    }
  }
  if (i == n) {
    if (params.bcX == 1u) {
      velScalar[uid] = 0.0;
      return;
    }
    if (params.bcX == 0u) {
      return;
    }
  }

  let leftCell = select(i - 1u, n - 1u, i == 0u);
  let rightCell = select(i, 0u, i == n);
  if (i < n && solid[idx_cell(rightCell, j, n)] > 0.5) {
    velScalar[uid] = 0.0;
    return;
  }
  if ((i > 0u || params.bcX == 0u) && solid[idx_cell(leftCell, j, n)] > 0.5) {
    velScalar[uid] = 0.0;
    return;
  }

  var acc = 0.0;
  var diag = 0.0;

  // X neighbors (exact symmetric cell conductances)
  if (i > 0u) {
    let aL = nuFieldRo[idx_cell(i - 1u, j, n)];
    acc += aL * velScalar[idx_u(i - 1u, j, n)];
    diag += aL;
  } else if (params.bcX == 0u) {
    let aL = nuFieldRo[idx_cell(n - 1u, j, n)];
    acc += aL * velScalar[idx_u(n - 1u, j, n)];
    diag += aL;
  }

  if (i < n) {
    let ir = select(i + 1u, 0u, params.bcX == 0u && i + 1u == n);
    let aR = nuFieldRo[idx_cell(i, j, n)];
    acc += aR * velScalar[idx_u(ir, j, n)];
    diag += aR;
  }

  // Y neighbors (exact symmetric corner vertex conductances)
  if (j > 0u) {
    let aD = corner_alpha(i, j, n);
    acc += aD * velScalar[idx_u(i, j - 1u, n)];
    diag += aD;
  } else if (params.bcY == 0u) {
    let aD = corner_alpha(i, 0u, n);
    acc += aD * velScalar[idx_u(i, n - 1u, n)];
    diag += aD;
  } else if (params.wallSlip == 1u && params.bcY == 1u) {
    diag += 2.0 * corner_alpha(i, 0u, n);
  }

  if (j + 1u < n) {
    let aU = corner_alpha(i, j + 1u, n);
    acc += aU * velScalar[idx_u(i, j + 1u, n)];
    diag += aU;
  } else if (params.bcY == 0u) {
    let aU = corner_alpha(i, n, n);
    acc += aU * velScalar[idx_u(i, 0u, n)];
    diag += aU;
  } else if (params.wallSlip == 1u && params.bcY == 1u) {
    diag += 2.0 * corner_alpha(i, n, n);
  }

  if (diag <= 1e-12) {
    velScalar[uid] = rhsScalar[uid];
  } else {
    let gs = (rhsScalar[uid] + acc) / (1.0 + diag);
    velScalar[uid] += params.paramB * (gs - velScalar[uid]);
  }
}

// Symmetric SPD variable-viscosity Red-Black SOR for MAC vertical v faces: N x (N + 1).
// Bindings: 0 (params), 1 (rhsScalar), 2 (velScalar = v rw), 3 (solid), 7 (nuFieldRo) (4 storage buffers)
@compute @workgroup_size(8, 8)
fn diffuse_v_var(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n = params.n;
  let i = gid.x;
  let j = gid.y;
  if (i >= n || j > n) { return; }
  if (((i + j) & 1u) != params.parity) { return; }

  let vid = idx_v(i, j, n);
  if (j == 0u) {
    if (params.bcY == 1u) {
      velScalar[vid] = 0.0;
      return;
    }
    if (params.bcY == 2u) {
      let inflowOpen = solid[idx_cell(i, 0u, n)] < 0.5;
      velScalar[vid] = select(0.0, params.inflowSpeed, inflowOpen);
      return;
    }
  }
  if (j == n) {
    if (params.bcY == 1u) {
      velScalar[vid] = 0.0;
      return;
    }
    if (params.bcY == 0u) {
      return;
    }
  }

  let downCell = select(j - 1u, n - 1u, j == 0u);
  let upCell = select(j, 0u, j == n);
  if (j < n && solid[idx_cell(i, upCell, n)] > 0.5) {
    velScalar[vid] = 0.0;
    return;
  }
  if ((j > 0u || params.bcY == 0u) && solid[idx_cell(i, downCell, n)] > 0.5) {
    velScalar[vid] = 0.0;
    return;
  }

  var acc = 0.0;
  var diag = 0.0;

  // X neighbors (exact symmetric corner vertex conductances)
  if (i > 0u) {
    let aL = corner_alpha(i, j, n);
    acc += aL * velScalar[idx_v(i - 1u, j, n)];
    diag += aL;
  } else if (params.bcX == 0u) {
    let aL = corner_alpha(0u, j, n);
    acc += aL * velScalar[idx_v(n - 1u, j, n)];
    diag += aL;
  } else if (params.wallSlip == 1u && params.bcX == 1u) {
    diag += 2.0 * corner_alpha(0u, j, n);
  }

  if (i + 1u < n) {
    let aR = corner_alpha(i + 1u, j, n);
    acc += aR * velScalar[idx_v(i + 1u, j, n)];
    diag += aR;
  } else if (params.bcX == 0u) {
    let aR = corner_alpha(n, j, n);
    acc += aR * velScalar[idx_v(0u, j, n)];
    diag += aR;
  } else if (params.wallSlip == 1u && params.bcX == 1u) {
    diag += 2.0 * corner_alpha(n, j, n);
  }

  // Y neighbors (exact symmetric cell conductances)
  if (j > 0u) {
    let aD = nuFieldRo[idx_cell(i, j - 1u, n)];
    acc += aD * velScalar[idx_v(i, j - 1u, n)];
    diag += aD;
  } else if (params.bcY == 0u) {
    let aD = nuFieldRo[idx_cell(i, n - 1u, n)];
    acc += aD * velScalar[idx_v(i, n - 1u, n)];
    diag += aD;
  }

  if (j < n) {
    let ju = select(j + 1u, 0u, params.bcY == 0u && j + 1u == n);
    let aU = nuFieldRo[idx_cell(i, j, n)];
    acc += aU * velScalar[idx_v(i, ju, n)];
    diag += aU;
  }

  if (diag <= 1e-12) {
    velScalar[vid] = rhsScalar[vid];
  } else {
    let gs = (rhsScalar[vid] + acc) / (1.0 + diag);
    velScalar[vid] += params.paramB * (gs - velScalar[vid]);
  }
}

// Conservative explicit flux-form 8-channel ink diffusion substep (subAlpha <= 0.18 < 0.25 CFL).
// Zero-flux on solid obstacles and non-periodic domain edges -> exact telescoping volume conservation.
// Bindings: 0 (params), 3 (solid), 5 (dyeIn), 6 (dyeOut) (3 storage buffers)
@compute @workgroup_size(8, 8)
fn ink_diffuse_explicit(@builtin(global_invocation_id) gid: vec3<u32>) {
  let m = params.inkRes;
  let i = gid.x;
  let j = gid.y;
  if (i >= m || j >= m) { return; }

  let n = params.n;
  let b = (j * m + i) * 2u;
  let self0 = dyeIn[b];
  let self1 = dyeIn[b + 1u];
  if (is_solid_ink(i, j, m, n)) {
    dyeOut[b] = self0;
    dyeOut[b + 1u] = self1;
    return;
  }

  let perX = params.bcX == 0u;
  let perY = params.bcY == 0u;
  var flux0 = vec4<f32>(0.0);
  var flux1 = vec4<f32>(0.0);

  if (i > 0u || perX) {
    let ni = select(m - 1u, i - 1u, i > 0u);
    if (!is_solid_ink(ni, j, m, n)) {
      let nb = (j * m + ni) * 2u;
      flux0 += dyeIn[nb] - self0;
      flux1 += dyeIn[nb + 1u] - self1;
    }
  }
  if (i + 1u < m || perX) {
    let ni = select(0u, i + 1u, i + 1u < m);
    if (!is_solid_ink(ni, j, m, n)) {
      let nb = (j * m + ni) * 2u;
      flux0 += dyeIn[nb] - self0;
      flux1 += dyeIn[nb + 1u] - self1;
    }
  }
  if (j > 0u || perY) {
    let nj = select(m - 1u, j - 1u, j > 0u);
    if (!is_solid_ink(i, nj, m, n)) {
      let nb = (nj * m + i) * 2u;
      flux0 += dyeIn[nb] - self0;
      flux1 += dyeIn[nb + 1u] - self1;
    }
  }
  if (j + 1u < m || perY) {
    let nj = select(0u, j + 1u, j + 1u < m);
    if (!is_solid_ink(i, nj, m, n)) {
      let nb = (nj * m + i) * 2u;
      flux0 += dyeIn[nb] - self0;
      flux1 += dyeIn[nb + 1u] - self1;
    }
  }

  let subAlpha = params.paramA;
  dyeOut[b] = max(vec4<f32>(0.0), self0 + subAlpha * flux0);
  dyeOut[b + 1u] = max(vec4<f32>(0.0), self1 + subAlpha * flux1);
}

// Implicit Red-Black SOR sweep for conservative zero-flux 8-channel ink diffusion:
// (I - alpha * L_neumann) h = dyeIn. No inner clamping so linear mass conservation is preserved!
// Bindings: 0 (params), 3 (solid), 5 (dyeIn = rhs), 6 (dyeOut = cur rw) (3 storage buffers)
@compute @workgroup_size(8, 8)
fn ink_diffuse_rb(@builtin(global_invocation_id) gid: vec3<u32>) {
  let m = params.inkRes;
  let i = gid.x;
  let j = gid.y;
  if (i >= m || j >= m) { return; }
  if (((i + j) & 1u) != params.parity) { return; }

  let n = params.n;
  if (is_solid_ink(i, j, m, n)) { return; }

  let perX = params.bcX == 0u;
  let perY = params.bcY == 0u;
  var nbSum0 = vec4<f32>(0.0);
  var nbSum1 = vec4<f32>(0.0);
  var nbCnt = 0.0;

  if (i > 0u || perX) {
    let ni = select(m - 1u, i - 1u, i > 0u);
    if (!is_solid_ink(ni, j, m, n)) {
      let nb = (j * m + ni) * 2u;
      nbSum0 += dyeOut[nb];
      nbSum1 += dyeOut[nb + 1u];
      nbCnt += 1.0;
    }
  }
  if (i + 1u < m || perX) {
    let ni = select(0u, i + 1u, i + 1u < m);
    if (!is_solid_ink(ni, j, m, n)) {
      let nb = (j * m + ni) * 2u;
      nbSum0 += dyeOut[nb];
      nbSum1 += dyeOut[nb + 1u];
      nbCnt += 1.0;
    }
  }
  if (j > 0u || perY) {
    let nj = select(m - 1u, j - 1u, j > 0u);
    if (!is_solid_ink(i, nj, m, n)) {
      let nb = (nj * m + i) * 2u;
      nbSum0 += dyeOut[nb];
      nbSum1 += dyeOut[nb + 1u];
      nbCnt += 1.0;
    }
  }
  if (j + 1u < m || perY) {
    let nj = select(0u, j + 1u, j + 1u < m);
    if (!is_solid_ink(i, nj, m, n)) {
      let nb = (nj * m + i) * 2u;
      nbSum0 += dyeOut[nb];
      nbSum1 += dyeOut[nb + 1u];
      nbCnt += 1.0;
    }
  }

  let b = (j * m + i) * 2u;
  let alpha = params.paramA;
  let omega = params.paramB;
  let invDenom = 1.0 / (1.0 + alpha * nbCnt);
  let gs0 = (dyeIn[b] + alpha * nbSum0) * invDenom;
  let gs1 = (dyeIn[b + 1u] + alpha * nbSum1) * invDenom;
  dyeOut[b] = dyeOut[b] + omega * (gs0 - dyeOut[b]);
  dyeOut[b + 1u] = dyeOut[b + 1u] + omega * (gs1 - dyeOut[b + 1u]);
}

// Single post-solve non-negativity clamp after implicit Red-Black SOR completes.
// Bindings: 0 (params), 3 (solid), 6 (dyeOut rw) (2 storage buffers)
@compute @workgroup_size(8, 8)
fn ink_clamp_nonneg(@builtin(global_invocation_id) gid: vec3<u32>) {
  let m = params.inkRes;
  let i = gid.x;
  let j = gid.y;
  if (i >= m || j >= m) { return; }
  if (is_solid_ink(i, j, m, params.n)) { return; }

  let b = (j * m + i) * 2u;
  dyeOut[b] = max(vec4<f32>(0.0), dyeOut[b]);
  dyeOut[b + 1u] = max(vec4<f32>(0.0), dyeOut[b + 1u]);
}
