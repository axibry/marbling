// Decoupled high-resolution (inkRes) bidirectional ink flow maps (BiMocq2 + clamped Catmull-Rom)
// Stores displacement fields d_psi(x) = psi(x) - x and d_phi(x) = phi(x) - x in normalized [0, 1] units
// so fields remain continuous across periodic seams with full f32 precision.

struct InkMapParams {
  simRes: u32,
  inkRes: u32,
  bcX: u32,
  bcY: u32,
  tilesPerSide: u32,
  localReinit: u32,
  nextEpoch: u32,
  flags: u32,
  dt: f32,
  inflowSpeed: f32,
  reinitThreshold: f32,
  pad0: f32,
};

const INFLOW_EPOCH_BIT: u32 = 0x80000000u;
const SOLID_EPOCH_BIT: u32 = 0x40000000u;

@group(0) @binding(0) var<uniform> params: InkMapParams;
@group(0) @binding(1) var<storage, read> u_in: array<f32>;
@group(0) @binding(2) var<storage, read> v_in: array<f32>;
@group(0) @binding(3) var<storage, read> solid: array<f32>;
@group(0) @binding(4) var<storage, read> map_in: array<vec2<f32>>;
@group(0) @binding(5) var<storage, read_write> map_out: array<vec2<f32>>;
@group(0) @binding(6) var<storage, read> epoch_in: array<u32>;
@group(0) @binding(7) var<storage, read_write> epoch_out: array<u32>;
@group(0) @binding(8) var<storage, read> dye_in: array<vec4<f32>>;
@group(0) @binding(9) var<storage, read_write> dye_out: array<vec4<f32>>;
@group(0) @binding(10) var<storage, read> tileEpoch: array<u32>;
@group(0) @binding(11) var<storage, read> dye_base: array<vec4<f32>>;
@group(0) @binding(12) var<storage, read_write> phi_base_rw: array<vec2<f32>>;

struct Ink8 {
  h0: vec4<f32>,
  h1: vec4<f32>,
};

fn read_ref_ink(idx: u32, useBase: bool) -> Ink8 {
  let b = idx * 2u;
  if (useBase) {
    return Ink8(dye_base[b], dye_base[b + 1u]);
  }
  return Ink8(dye_in[b], dye_in[b + 1u]);
}

fn read_in_ink(idx: u32) -> Ink8 {
  let b = idx * 2u;
  return Ink8(dye_in[b], dye_in[b + 1u]);
}

fn write_out_ink(idx: u32, v: Ink8) {
  let b = idx * 2u;
  dye_out[b] = v.h0;
  dye_out[b + 1u] = v.h1;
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

fn idx_u(i: u32, j: u32, n: u32) -> u32 {
  return j * (n + 1u) + i;
}

fn idx_v(i: u32, j: u32, n: u32) -> u32 {
  return j * n + i;
}

fn idx_cell(i: u32, j: u32, n: u32) -> u32 {
  return j * n + i;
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

fn inflow_edge_index(p: f32, bc: u32, n: u32) -> u32 {
  if (bc == 0u) {
    return wrap_i(i32(floor(p)), i32(n));
  }
  return min(u32(max(floor(p), 0.0)), n - 1u);
}

fn is_solid_tray(u: f32, v: f32) -> bool {
  let n = params.simRes;
  let nf = f32(n);
  let gx = select(clamp(u * nf, 0.0, nf - 1e-4), wrap_f(u * nf, nf), params.bcX == 0u);
  let gy = select(clamp(v * nf, 0.0, nf - 1e-4), wrap_f(v * nf, nf), params.bcY == 0u);
  let cx = min(u32(max(floor(gx), 0.0)), n - 1u);
  let cy = min(u32(max(floor(gy), 0.0)), n - 1u);
  return solid[idx_cell(cx, cy, n)] > 0.5;
}

fn is_solid_ink_cell(i: u32, j: u32) -> bool {
  let m = f32(params.inkRes);
  return is_solid_tray((f32(i) + 0.5) / m, (f32(j) + 0.5) / m);
}

fn sample_u_grid(px: f32, py: f32) -> f32 {
  let n = params.simRes;
  let nf = f32(n);
  let ni = i32(n);
  if (params.bcX == 2u && px <= 0.0) {
    let jRow = inflow_edge_index(py, params.bcY, n);
    let inflowOpen = solid[idx_cell(0u, jRow, n)] < 0.5;
    return select(0.0, params.inflowSpeed, inflowOpen);
  }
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

fn sample_v_grid(px: f32, py: f32) -> f32 {
  let n = params.simRes;
  let nf = f32(n);
  let ni = i32(n);
  if (params.bcY == 2u && py <= 0.0) {
    let iCol = inflow_edge_index(px, params.bcX, n);
    let inflowOpen = solid[idx_cell(iCol, 0u, n)] < 0.5;
    return select(0.0, params.inflowSpeed, inflowOpen);
  }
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

fn sample_vel_tray(pos: vec2<f32>) -> vec2<f32> {
  let nf = f32(params.simRes);
  return vec2<f32>(sample_u_grid(pos.x * nf, pos.y * nf), sample_v_grid(pos.x * nf, pos.y * nf));
}

fn trace_rk4_tray(pos: vec2<f32>, dtSigned: f32) -> vec2<f32> {
  let k1 = sample_vel_tray(pos);
  let k2 = sample_vel_tray(pos + 0.5 * dtSigned * k1);
  let k3 = sample_vel_tray(pos + 0.5 * dtSigned * k2);
  let k4 = sample_vel_tray(pos + dtSigned * k3);
  return pos + (dtSigned / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
}

fn inflow_band_ink(coord01: f32, periodic: bool) -> Ink8 {
  let c = select(clamp(coord01, 0.0, 1.0), wrap_f(coord01, 1.0), periodic);
  let band = step(0.5, fract(c * 8.0));
  // Alternating pigment 0 and pigment 1 streams at rich optical thickness h = 2.0
  let h0 = vec4<f32>((1.0 - band) * 2.0, band * 2.0, 0.0, 0.0);
  return Ink8(h0, vec4<f32>(0.0));
}

// Advect backward ink displacement map d_psi(x) = psi(x) - x by one RK4 backward step.
// Uses clamped Catmull-Rom bicubic interpolation when all 4x4 stencil cells share the same
// epoch and are non-solid; falls back to same-epoch non-solid bilinear at epoch/solid seams.
// Bindings: 0..7 (7 storage buffers)
@compute @workgroup_size(8, 8)
fn ink_advect_psi(@builtin(global_invocation_id) gid: vec3<u32>) {
  let m = params.inkRes;
  let i = gid.x;
  let j = gid.y;
  if (i >= m || j >= m) { return; }

  let cid = idx_cell(i, j, m);
  let mf = f32(m);
  let pos = vec2<f32>((f32(i) + 0.5) / mf, (f32(j) + 0.5) / mf);

  if (is_solid_tray(pos.x, pos.y)) {
    map_out[cid] = vec2<f32>(0.0, 0.0);
    epoch_out[cid] = SOLID_EPOCH_BIT;
    return;
  }

  let prev = trace_rk4_tray(pos, -params.dt);

  let perX = params.bcX == 0u;
  let perY = params.bcY == 0u;

  // Check direct active inflow boundary crossing; store continuous displacement d_psi = entry - pos
  // so periodic tangential advection, Show Disp, and readField('psi') stay smooth and physically exact.
  let n = params.simRes;
  let nf = f32(n);
  let crossX = params.bcX == 2u && prev.x < 0.0;
  let crossY = params.bcY == 2u && prev.y < 0.0;
  let txCross = select(2.0, pos.x / max(pos.x - prev.x, 1e-6), crossX);
  let tyCross = select(2.0, pos.y / max(pos.y - prev.y, 1e-6), crossY);

  if (crossX && (!crossY || txCross <= tyCross)) {
    let pyCross = mix(pos.y, prev.y, clamp(txCross, 0.0, 1.0));
    let jRow = inflow_edge_index(pyCross * nf, params.bcY, n);
    if (solid[idx_cell(0u, jRow, n)] < 0.5) {
      let entryY = select(clamp(pyCross, 0.0, 1.0), pyCross, perY);
      map_out[cid] = vec2<f32>(-pos.x, entryY - pos.y);
      epoch_out[cid] = INFLOW_EPOCH_BIT | 0u;
      return;
    }
  }
  if (crossY) {
    let pxCross = mix(pos.x, prev.x, clamp(tyCross, 0.0, 1.0));
    let iCol = inflow_edge_index(pxCross * nf, params.bcX, n);
    if (solid[idx_cell(iCol, 0u, n)] < 0.5) {
      let entryX = select(clamp(pxCross, 0.0, 1.0), pxCross, perX);
      map_out[cid] = vec2<f32>(entryX - pos.x, -pos.y);
      epoch_out[cid] = INFLOW_EPOCH_BIT | 1u;
      return;
    }
  }
  if (crossX && crossY && tyCross < txCross) {
    let pyCross = mix(pos.y, prev.y, clamp(txCross, 0.0, 1.0));
    let jRow = inflow_edge_index(pyCross * nf, params.bcY, n);
    if (solid[idx_cell(0u, jRow, n)] < 0.5) {
      let entryY = select(clamp(pyCross, 0.0, 1.0), pyCross, perY);
      map_out[cid] = vec2<f32>(-pos.x, entryY - pos.y);
      epoch_out[cid] = INFLOW_EPOCH_BIT | 0u;
      return;
    }
  }

  var prevClamped = prev;
  if (!perX) { prevClamped.x = clamp(prevClamped.x, 0.0, 1.0); }
  if (!perY) { prevClamped.y = clamp(prevClamped.y, 0.0, 1.0); }

  let fx = select(clamp(prevClamped.x * mf - 0.5, 0.0, mf - 1.0), wrap_f(prevClamped.x * mf - 0.5, mf), perX);
  let fy = select(clamp(prevClamped.y * mf - 0.5, 0.0, mf - 1.0), wrap_f(prevClamped.y * mf - 0.5, mf), perY);

  let i0 = i32(select(min(floor(fx), mf - 2.0), floor(fx), perX));
  let j0 = i32(select(min(floor(fy), mf - 2.0), floor(fy), perY));
  let tx = fx - f32(i0);
  let ty = fy - f32(j0);

  let ix0 = resolve_i(i0, m, perX);
  let ix1 = resolve_i(i0 + 1, m, perX);
  let iy0 = resolve_i(j0, m, perY);
  let iy1 = resolve_i(j0 + 1, m, perY);

  let id00 = idx_cell(ix0, iy0, m);
  let id10 = idx_cell(ix1, iy0, m);
  let id01 = idx_cell(ix0, iy1, m);
  let id11 = idx_cell(ix1, iy1, m);

  let ni = select(ix0, ix1, tx >= 0.5);
  let nj = select(iy0, iy1, ty >= 0.5);
  var refEpoch = epoch_in[idx_cell(ni, nj, m)];
  if (is_solid_ink_cell(ni, nj)) {
    if (!is_solid_ink_cell(ix0, iy0)) {
      refEpoch = epoch_in[id00];
    } else if (!is_solid_ink_cell(ix1, iy0)) {
      refEpoch = epoch_in[id10];
    } else if (!is_solid_ink_cell(ix0, iy1)) {
      refEpoch = epoch_in[id01];
    } else if (!is_solid_ink_cell(ix1, iy1)) {
      refEpoch = epoch_in[id11];
    } else {
      refEpoch = epoch_in[cid];
    }
  }

  var ix: array<u32, 4>;
  var iy: array<u32, 4>;
  for (var a = 0; a < 4; a++) {
    ix[a] = resolve_i(i0 + a - 1, m, perX);
    iy[a] = resolve_i(j0 + a - 1, m, perY);
  }

  var canBicubic = true;
  for (var b = 0; b < 4; b++) {
    for (var a = 0; a < 4; a++) {
      let tid = idx_cell(ix[a], iy[b], m);
      if (epoch_in[tid] != refEpoch || is_solid_ink_cell(ix[a], iy[b])) {
        canBicubic = false;
      }
    }
  }

  let stepDisp = prevClamped - pos;
  var dNew = map_in[cid];
  var outEp = epoch_in[cid];

  if (canBicubic) {
    let wx = catmull_weights(tx);
    let wy = catmull_weights(ty);

    let d00 = map_in[id00];
    let d10 = map_in[id10];
    let d01 = map_in[id01];
    let d11 = map_in[id11];
    let dMin = min(min(d00, d10), min(d01, d11));
    let dMax = max(max(d00, d10), max(d01, d11));

    var acc = vec2<f32>(0.0, 0.0);
    for (var b = 0; b < 4; b++) {
      let rowVal =
        wx.x * map_in[idx_cell(ix[0], iy[b], m)] +
        wx.y * map_in[idx_cell(ix[1], iy[b], m)] +
        wx.z * map_in[idx_cell(ix[2], iy[b], m)] +
        wx.w * map_in[idx_cell(ix[3], iy[b], m)];
      acc += wy[b] * rowVal;
    }
    dNew = stepDisp + clamp(acc, dMin, dMax);
    outEp = refEpoch;
  } else {
    // Same-epoch non-solid bilinear on displacement d_psi: avoids non-periodic Catmull-Rom
    // wall-knot bias and ensures sub-half-cell flow never stalls across epoch/inflow seams.
    let w00 = select(0.0, (1.0 - tx) * (1.0 - ty), epoch_in[id00] == refEpoch && !is_solid_ink_cell(ix0, iy0));
    let w10 = select(0.0, tx * (1.0 - ty), epoch_in[id10] == refEpoch && !is_solid_ink_cell(ix1, iy0));
    let w01 = select(0.0, (1.0 - tx) * ty, epoch_in[id01] == refEpoch && !is_solid_ink_cell(ix0, iy1));
    let w11 = select(0.0, tx * ty, epoch_in[id11] == refEpoch && !is_solid_ink_cell(ix1, iy1));
    let wSum = w00 + w10 + w01 + w11;
    if (wSum > 1e-6) {
      let dInterp = (w00 * map_in[id00] + w10 * map_in[id10] + w01 * map_in[id01] + w11 * map_in[id11]) / wSum;
      dNew = stepDisp + dInterp;
      outEp = refEpoch;
    }
  }

  // Inflow-origin cells keep exact normal displacement to the inflow plane (x=0 or y=0)
  // while their tangential displacement advects smoothly across periodic seams.
  if ((outEp & INFLOW_EPOCH_BIT) != 0u) {
    if ((outEp & 1u) == 0u) {
      dNew.x = -pos.x;
      if (!perY) {
        dNew.y = clamp(pos.y + dNew.y, 0.0, 1.0) - pos.y;
      }
    } else {
      dNew.y = -pos.y;
      if (!perX) {
        dNew.x = clamp(pos.x + dNew.x, 0.0, 1.0) - pos.x;
      }
    }
    map_out[cid] = dNew;
    epoch_out[cid] = outEp;
    return;
  }

  // Detect accumulated sub-half-cell inflow entry when u*dt < 0.5/inkRes prevents single-step crossing
  let src = pos + dNew;
  let accCrossX = params.bcX == 2u && src.x <= 0.0;
  let accCrossY = params.bcY == 2u && src.y <= 0.0;
  let txAcc = select(2.0, clamp(prevClamped.x / max(prevClamped.x - src.x, 1e-6), 0.0, 1.0), accCrossX);
  let tyAcc = select(2.0, clamp(prevClamped.y / max(prevClamped.y - src.y, 1e-6), 0.0, 1.0), accCrossY);

  if (accCrossX && (!accCrossY || txAcc <= tyAcc)) {
    let pyCross = mix(prevClamped.y, src.y, txAcc);
    let jRow = inflow_edge_index(pyCross * nf, params.bcY, n);
    if (solid[idx_cell(0u, jRow, n)] < 0.5) {
      let entryY = select(clamp(pyCross, 0.0, 1.0), pyCross, perY);
      map_out[cid] = vec2<f32>(-pos.x, entryY - pos.y);
      epoch_out[cid] = INFLOW_EPOCH_BIT | 0u;
      return;
    }
  }
  if (accCrossY) {
    let pxCross = mix(prevClamped.x, src.x, tyAcc);
    let iCol = inflow_edge_index(pxCross * nf, params.bcX, n);
    if (solid[idx_cell(iCol, 0u, n)] < 0.5) {
      let entryX = select(clamp(pxCross, 0.0, 1.0), pxCross, perX);
      map_out[cid] = vec2<f32>(entryX - pos.x, -pos.y);
      epoch_out[cid] = INFLOW_EPOCH_BIT | 1u;
      return;
    }
  }
  if (accCrossX && accCrossY && tyAcc < txAcc) {
    let pyCross = mix(prevClamped.y, src.y, txAcc);
    let jRow = inflow_edge_index(pyCross * nf, params.bcY, n);
    if (solid[idx_cell(0u, jRow, n)] < 0.5) {
      let entryY = select(clamp(pyCross, 0.0, 1.0), pyCross, perY);
      map_out[cid] = vec2<f32>(-pos.x, entryY - pos.y);
      epoch_out[cid] = INFLOW_EPOCH_BIT | 0u;
      return;
    }
  }

  // Clamp non-periodic backward coordinates to [0, 1] so walled/outflow suction never drifts unboundedly
  if (!perX) {
    dNew.x = clamp(pos.x + dNew.x, 0.0, 1.0) - pos.x;
  }
  if (!perY) {
    dNew.y = clamp(pos.y + dNew.y, 0.0, 1.0) - pos.y;
  }
  map_out[cid] = dNew;
  epoch_out[cid] = outEp;
}

fn step_phi_displacement(pos: vec2<f32>, dOld: vec2<f32>) -> vec2<f32> {
  let cur = pos + dOld;
  // Particles that already exited an outflow boundary stop marching
  if ((params.bcX == 2u && (cur.x >= 1.0 || cur.x < 0.0)) || (params.bcY == 2u && (cur.y >= 1.0 || cur.y < 0.0))) {
    return dOld;
  }
  let curSample = vec2<f32>(
    select(clamp(cur.x, 0.0, 1.0), wrap_f(cur.x, 1.0), params.bcX == 0u),
    select(clamp(cur.y, 0.0, 1.0), wrap_f(cur.y, 1.0), params.bcY == 0u),
  );
  let nextPos = trace_rk4_tray(curSample, params.dt);
  var dNew = dOld + (nextPos - curSample);
  if (params.bcX == 1u) {
    dNew.x = clamp(pos.x + dNew.x, 0.0, 1.0) - pos.x;
  }
  if (params.bcY == 1u) {
    dNew.y = clamp(pos.y + dNew.y, 0.0, 1.0) - pos.y;
  }
  return dNew;
}

// Purely Lagrangian in-place RK4 forward update of epoch-0 phi_base_rw and local tile phi (zero map blur!).
// Epoch-0 tiles share phi == phi_base_rw with a single RK4 trace; locally reinitialized tiles also advance phi.
// Bindings: 0, 1, 2, 3, 5 (phi rw), 10 (tileEpoch r), 12 (phi_base_rw rw) (6 storage buffers)
@compute @workgroup_size(8, 8)
fn ink_advect_phi(@builtin(global_invocation_id) gid: vec3<u32>) {
  let m = params.inkRes;
  let i = gid.x;
  let j = gid.y;
  if (i >= m || j >= m) { return; }

  let cid = idx_cell(i, j, m);
  let mf = f32(m);
  let pos = vec2<f32>((f32(i) + 0.5) / mf, (f32(j) + 0.5) / mf);

  if (is_solid_tray(pos.x, pos.y)) {
    map_out[cid] = vec2<f32>(0.0, 0.0);
    phi_base_rw[cid] = vec2<f32>(0.0, 0.0);
    return;
  }

  let dBaseNew = step_phi_displacement(pos, phi_base_rw[cid]);
  phi_base_rw[cid] = dBaseNew;

  let tid = (j >> 4u) * params.tilesPerSide + (i >> 4u);
  if (tileEpoch[tid] == 0u) {
    map_out[cid] = dBaseNew;
  } else {
    map_out[cid] = step_phi_displacement(pos, map_out[cid]);
  }
}

// Reconstruct 8-channel ink thickness at inkRes from immutable inkBase (epoch 0) or mutable inkInit (local epochs > 0)
// via clamped Catmull-Rom bicubic sampling at x + d_psi(x).
// Bindings: 0, 3 (solid), 4 (psi_in), 6 (epoch_in), 8 (inkInit), 9 (ink_out), 10 (tileEpoch), 11 (inkBase) (7 storage buffers)
@compute @workgroup_size(8, 8)
fn ink_reconstruct_dye(@builtin(global_invocation_id) gid: vec3<u32>) {
  let m = params.inkRes;
  let i = gid.x;
  let j = gid.y;
  if (i >= m || j >= m) { return; }

  let cid = idx_cell(i, j, m);
  let mf = f32(m);
  let pos = vec2<f32>((f32(i) + 0.5) / mf, (f32(j) + 0.5) / mf);

  if (is_solid_tray(pos.x, pos.y)) {
    write_out_ink(cid, read_ref_ink(cid, true));
    return;
  }

  let ep = epoch_in[cid];
  let d = map_in[cid];
  if ((ep & INFLOW_EPOCH_BIT) != 0u) {
    let isYAxis = (ep & 1u) != 0u;
    let perTangential = select(params.bcY == 0u, params.bcX == 0u, isYAxis);
    let entryCoord = select(pos.y + d.y, pos.x + d.x, isYAxis);
    write_out_ink(cid, inflow_band_ink(entryCoord, perTangential));
    return;
  }

  let useBase = ep == 0u;
  let src = pos + d;
  let perX = params.bcX == 0u;
  let perY = params.bcY == 0u;
  let fx = select(clamp(src.x * mf - 0.5, 0.0, mf - 1.0), wrap_f(src.x * mf - 0.5, mf), perX);
  let fy = select(clamp(src.y * mf - 0.5, 0.0, mf - 1.0), wrap_f(src.y * mf - 0.5, mf), perY);

  let i0 = i32(select(min(floor(fx), mf - 2.0), floor(fx), perX));
  let j0 = i32(select(min(floor(fy), mf - 2.0), floor(fy), perY));
  let tx = fx - f32(i0);
  let ty = fy - f32(j0);

  let tps = params.tilesPerSide;
  var ix: array<u32, 4>;
  var iy: array<u32, 4>;
  var canBicubic = true;
  for (var a = 0; a < 4; a++) {
    ix[a] = resolve_i(i0 + a - 1, m, perX);
    iy[a] = resolve_i(j0 + a - 1, m, perY);
  }
  for (var b = 0; b < 4; b++) {
    let tyRow = (iy[b] >> 4u) * tps;
    for (var a = 0; a < 4; a++) {
      let tid = tyRow + (ix[a] >> 4u);
      if (is_solid_ink_cell(ix[a], iy[b]) || (!useBase && tileEpoch[tid] != ep)) {
        canBicubic = false;
      }
    }
  }

  let id00 = idx_cell(ix[1], iy[1], m);
  let id10 = idx_cell(ix[2], iy[1], m);
  let id01 = idx_cell(ix[1], iy[2], m);
  let id11 = idx_cell(ix[2], iy[2], m);

  if (canBicubic) {
    let wx = catmull_weights(tx);
    let wy = catmull_weights(ty);

    let c00 = read_ref_ink(id00, useBase);
    let c10 = read_ref_ink(id10, useBase);
    let c01 = read_ref_ink(id01, useBase);
    let c11 = read_ref_ink(id11, useBase);
    let min0 = min(min(c00.h0, c10.h0), min(c01.h0, c11.h0));
    let max0 = max(max(c00.h0, c10.h0), max(c01.h0, c11.h0));
    let min1 = min(min(c00.h1, c10.h1), min(c01.h1, c11.h1));
    let max1 = max(max(c00.h1, c10.h1), max(c01.h1, c11.h1));

    var val0 = vec4<f32>(0.0);
    var val1 = vec4<f32>(0.0);
    for (var b = 0; b < 4; b++) {
      let k0 = read_ref_ink(idx_cell(ix[0], iy[b], m), useBase);
      let k1 = read_ref_ink(idx_cell(ix[1], iy[b], m), useBase);
      let k2 = read_ref_ink(idx_cell(ix[2], iy[b], m), useBase);
      let k3 = read_ref_ink(idx_cell(ix[3], iy[b], m), useBase);
      val0 += wy[b] * (wx.x * k0.h0 + wx.y * k1.h0 + wx.z * k2.h0 + wx.w * k3.h0);
      val1 += wy[b] * (wx.x * k0.h1 + wx.y * k1.h1 + wx.z * k2.h1 + wx.w * k3.h1);
    }
    write_out_ink(
      cid,
      Ink8(
        max(vec4<f32>(0.0), clamp(val0, min0, max0)),
        max(vec4<f32>(0.0), clamp(val1, min1, max1)),
      ),
    );
    return;
  }

  let t00 = (iy[1] >> 4u) * tps + (ix[1] >> 4u);
  let t10 = (iy[1] >> 4u) * tps + (ix[2] >> 4u);
  let t01 = (iy[2] >> 4u) * tps + (ix[1] >> 4u);
  let t11 = (iy[2] >> 4u) * tps + (ix[2] >> 4u);
  let w00 = select((1.0 - tx) * (1.0 - ty), 0.0, is_solid_ink_cell(ix[1], iy[1]) || (!useBase && tileEpoch[t00] != ep));
  let w10 = select(tx * (1.0 - ty), 0.0, is_solid_ink_cell(ix[2], iy[1]) || (!useBase && tileEpoch[t10] != ep));
  let w01 = select((1.0 - tx) * ty, 0.0, is_solid_ink_cell(ix[1], iy[2]) || (!useBase && tileEpoch[t01] != ep));
  let w11 = select(tx * ty, 0.0, is_solid_ink_cell(ix[2], iy[2]) || (!useBase && tileEpoch[t11] != ep));
  let wSum = w00 + w10 + w01 + w11;
  if (wSum > 1e-6) {
    let c00 = read_ref_ink(id00, useBase);
    let c10 = read_ref_ink(id10, useBase);
    let c01 = read_ref_ink(id01, useBase);
    let c11 = read_ref_ink(id11, useBase);
    let invW = 1.0 / wSum;
    write_out_ink(
      cid,
      Ink8(
        max(vec4<f32>(0.0), (c00.h0 * w00 + c10.h0 * w10 + c01.h0 * w01 + c11.h0 * w11) * invW),
        max(vec4<f32>(0.0), (c00.h1 * w00 + c10.h1 * w10 + c01.h1 * w01 + c11.h1 * w11) * invW),
      ),
    );
    return;
  }
  if (!useBase) {
    return;
  }
  write_out_ink(cid, read_ref_ink(cid, true));
}

// Baseline Semi-Lagrangian 8-channel ink advection at decoupled inkRes.
// Bindings: 0, 1, 2, 3, 8 (ink_in), 9 (ink_out) (5 storage buffers)
@compute @workgroup_size(8, 8)
fn ink_advect_sl(@builtin(global_invocation_id) gid: vec3<u32>) {
  let m = params.inkRes;
  let i = gid.x;
  let j = gid.y;
  if (i >= m || j >= m) { return; }

  let cid = idx_cell(i, j, m);
  let selfInk = read_in_ink(cid);
  let mf = f32(m);
  let pos = vec2<f32>((f32(i) + 0.5) / mf, (f32(j) + 0.5) / mf);
  if (is_solid_tray(pos.x, pos.y)) {
    write_out_ink(cid, selfInk);
    return;
  }

  let v0 = sample_vel_tray(pos);
  let mid = pos - 0.5 * params.dt * v0;
  let v1 = sample_vel_tray(mid);
  let prev = pos - params.dt * v1;

  let n = params.simRes;
  let nf = f32(n);
  let crossX = params.bcX == 2u && prev.x < 0.0;
  let crossY = params.bcY == 2u && prev.y < 0.0;
  let txCross = select(2.0, pos.x / max(pos.x - prev.x, 1e-6), crossX);
  let tyCross = select(2.0, pos.y / max(pos.y - prev.y, 1e-6), crossY);

  if (crossX && (!crossY || txCross <= tyCross)) {
    let pyCross = mix(pos.y, prev.y, clamp(txCross, 0.0, 1.0));
    let jRow = inflow_edge_index(pyCross * nf, params.bcY, n);
    if (solid[idx_cell(0u, jRow, n)] < 0.5) {
      write_out_ink(cid, inflow_band_ink(pyCross, params.bcY == 0u));
      return;
    }
  }
  if (crossY) {
    let pxCross = mix(pos.x, prev.x, clamp(tyCross, 0.0, 1.0));
    let iCol = inflow_edge_index(pxCross * nf, params.bcX, n);
    if (solid[idx_cell(iCol, 0u, n)] < 0.5) {
      write_out_ink(cid, inflow_band_ink(pxCross, params.bcX == 0u));
      return;
    }
  }
  if (crossX && crossY && tyCross < txCross) {
    let pyCross = mix(pos.y, prev.y, clamp(txCross, 0.0, 1.0));
    let jRow = inflow_edge_index(pyCross * nf, params.bcY, n);
    if (solid[idx_cell(0u, jRow, n)] < 0.5) {
      write_out_ink(cid, inflow_band_ink(pyCross, params.bcY == 0u));
      return;
    }
  }

  let perX = params.bcX == 0u;
  let perY = params.bcY == 0u;
  let fx = select(clamp(prev.x * mf - 0.5, 0.0, mf - 1.0), wrap_f(prev.x * mf - 0.5, mf), perX);
  let fy = select(clamp(prev.y * mf - 0.5, 0.0, mf - 1.0), wrap_f(prev.y * mf - 0.5, mf), perY);
  let i0 = i32(select(min(floor(fx), mf - 2.0), floor(fx), perX));
  let j0 = i32(select(min(floor(fy), mf - 2.0), floor(fy), perY));
  let tx = fx - f32(i0);
  let ty = fy - f32(j0);

  let ix0 = resolve_i(i0, m, perX);
  let ix1 = resolve_i(i0 + 1, m, perX);
  let iy0 = resolve_i(j0, m, perY);
  let iy1 = resolve_i(j0 + 1, m, perY);

  let id00 = idx_cell(ix0, iy0, m);
  let id10 = idx_cell(ix1, iy0, m);
  let id01 = idx_cell(ix0, iy1, m);
  let id11 = idx_cell(ix1, iy1, m);

  let w00 = select((1.0 - tx) * (1.0 - ty), 0.0, is_solid_ink_cell(ix0, iy0));
  let w10 = select(tx * (1.0 - ty), 0.0, is_solid_ink_cell(ix1, iy0));
  let w01 = select((1.0 - tx) * ty, 0.0, is_solid_ink_cell(ix0, iy1));
  let w11 = select(tx * ty, 0.0, is_solid_ink_cell(ix1, iy1));
  let wSum = w00 + w10 + w01 + w11;
  var sampled = selfInk;
  if (wSum > 1e-6) {
    let c00 = read_in_ink(id00);
    let c10 = read_in_ink(id10);
    let c01 = read_in_ink(id01);
    let c11 = read_in_ink(id11);
    let invW = 1.0 / wSum;
    sampled = Ink8(
      (c00.h0 * w00 + c10.h0 * w10 + c01.h0 * w01 + c11.h0 * w11) * invW,
      (c00.h1 * w00 + c10.h1 * w10 + c01.h1 * w01 + c11.h1 * w11) * invW,
    );
  }

  let halfCell = 0.5 / mf;
  let nearX = params.bcX == 2u && prev.x >= 0.0 && prev.x < halfCell &&
    solid[idx_cell(0u, inflow_edge_index(prev.y * nf, params.bcY, n), n)] < 0.5;
  let nearY = params.bcY == 2u && prev.y >= 0.0 && prev.y < halfCell &&
    solid[idx_cell(inflow_edge_index(prev.x * nf, params.bcX, n), 0u, n)] < 0.5;
  if (nearX && (!nearY || prev.x <= prev.y)) {
    let alpha = clamp(prev.x * mf * 2.0, 0.0, 1.0);
    let inf = inflow_band_ink(prev.y, perY);
    sampled = Ink8(mix(inf.h0, sampled.h0, alpha), mix(inf.h1, sampled.h1, alpha));
  } else if (nearY) {
    let alpha = clamp(prev.y * mf * 2.0, 0.0, 1.0);
    let inf = inflow_band_ink(prev.x, perX);
    sampled = Ink8(mix(inf.h0, sampled.h0, alpha), mix(inf.h1, sampled.h1, alpha));
  }

  write_out_ink(cid, Ink8(max(vec4<f32>(0.0), sampled.h0), max(vec4<f32>(0.0), sampled.h1)));
}

// High-order RK4 + clamped Catmull-Rom direct 8-channel ink advection at inkRes.
// Used when controlled physical pigment diffusion (inkDiffusion > 0) is active in LFM mode so
// numerical advection blur stays minimal and only physical D * laplacian(h_k) diffuses interfaces.
// Bindings: 0, 1 (u_in), 2 (v_in), 3 (solid), 8 (dye_in), 9 (dye_out) (5 storage buffers)
@compute @workgroup_size(8, 8)
fn ink_advect_catmull(@builtin(global_invocation_id) gid: vec3<u32>) {
  let m = params.inkRes;
  let i = gid.x;
  let j = gid.y;
  if (i >= m || j >= m) { return; }

  let cid = idx_cell(i, j, m);
  let selfInk = read_in_ink(cid);
  let mf = f32(m);
  let pos = vec2<f32>((f32(i) + 0.5) / mf, (f32(j) + 0.5) / mf);
  if (is_solid_tray(pos.x, pos.y)) {
    write_out_ink(cid, selfInk);
    return;
  }

  let prev = trace_rk4_tray(pos, -params.dt);

  let n = params.simRes;
  let nf = f32(n);
  let crossX = params.bcX == 2u && prev.x < 0.0;
  let crossY = params.bcY == 2u && prev.y < 0.0;
  let txCross = select(2.0, pos.x / max(pos.x - prev.x, 1e-6), crossX);
  let tyCross = select(2.0, pos.y / max(pos.y - prev.y, 1e-6), crossY);

  if (crossX && (!crossY || txCross <= tyCross)) {
    let pyCross = mix(pos.y, prev.y, clamp(txCross, 0.0, 1.0));
    let jRow = inflow_edge_index(pyCross * nf, params.bcY, n);
    if (solid[idx_cell(0u, jRow, n)] < 0.5) {
      write_out_ink(cid, inflow_band_ink(pyCross, params.bcY == 0u));
      return;
    }
  }
  if (crossY) {
    let pxCross = mix(pos.x, prev.x, clamp(tyCross, 0.0, 1.0));
    let iCol = inflow_edge_index(pxCross * nf, params.bcX, n);
    if (solid[idx_cell(iCol, 0u, n)] < 0.5) {
      write_out_ink(cid, inflow_band_ink(pxCross, params.bcX == 0u));
      return;
    }
  }
  if (crossX && crossY && tyCross < txCross) {
    let pyCross = mix(pos.y, prev.y, clamp(txCross, 0.0, 1.0));
    let jRow = inflow_edge_index(pyCross * nf, params.bcY, n);
    if (solid[idx_cell(0u, jRow, n)] < 0.5) {
      write_out_ink(cid, inflow_band_ink(pyCross, params.bcY == 0u));
      return;
    }
  }

  let perX = params.bcX == 0u;
  let perY = params.bcY == 0u;
  let fx = select(clamp(prev.x * mf - 0.5, 0.0, mf - 1.0), wrap_f(prev.x * mf - 0.5, mf), perX);
  let fy = select(clamp(prev.y * mf - 0.5, 0.0, mf - 1.0), wrap_f(prev.y * mf - 0.5, mf), perY);
  let i0 = i32(select(min(floor(fx), mf - 2.0), floor(fx), perX));
  let j0 = i32(select(min(floor(fy), mf - 2.0), floor(fy), perY));
  let tx = fx - f32(i0);
  let ty = fy - f32(j0);

  var ix: array<u32, 4>;
  var iy: array<u32, 4>;
  for (var a = 0; a < 4; a++) {
    ix[a] = resolve_i(i0 + a - 1, m, perX);
    iy[a] = resolve_i(j0 + a - 1, m, perY);
  }

  var canBicubic = true;
  for (var b = 0; b < 4; b++) {
    for (var a = 0; a < 4; a++) {
      if (is_solid_ink_cell(ix[a], iy[b])) {
        canBicubic = false;
      }
    }
  }

  let id00 = idx_cell(ix[1], iy[1], m);
  let id10 = idx_cell(ix[2], iy[1], m);
  let id01 = idx_cell(ix[1], iy[2], m);
  let id11 = idx_cell(ix[2], iy[2], m);

  var sampled = selfInk;
  if (canBicubic) {
    let wx = catmull_weights(tx);
    let wy = catmull_weights(ty);
    let c00 = read_in_ink(id00);
    let c10 = read_in_ink(id10);
    let c01 = read_in_ink(id01);
    let c11 = read_in_ink(id11);
    let min0 = min(min(c00.h0, c10.h0), min(c01.h0, c11.h0));
    let max0 = max(max(c00.h0, c10.h0), max(c01.h0, c11.h0));
    let min1 = min(min(c00.h1, c10.h1), min(c01.h1, c11.h1));
    let max1 = max(max(c00.h1, c10.h1), max(c01.h1, c11.h1));

    var val0 = vec4<f32>(0.0);
    var val1 = vec4<f32>(0.0);
    for (var b = 0; b < 4; b++) {
      let k0 = read_in_ink(idx_cell(ix[0], iy[b], m));
      let k1 = read_in_ink(idx_cell(ix[1], iy[b], m));
      let k2 = read_in_ink(idx_cell(ix[2], iy[b], m));
      let k3 = read_in_ink(idx_cell(ix[3], iy[b], m));
      val0 += wy[b] * (wx.x * k0.h0 + wx.y * k1.h0 + wx.z * k2.h0 + wx.w * k3.h0);
      val1 += wy[b] * (wx.x * k0.h1 + wx.y * k1.h1 + wx.z * k2.h1 + wx.w * k3.h1);
    }
    sampled = Ink8(clamp(val0, min0, max0), clamp(val1, min1, max1));
  } else {
    let w00 = select((1.0 - tx) * (1.0 - ty), 0.0, is_solid_ink_cell(ix[1], iy[1]));
    let w10 = select(tx * (1.0 - ty), 0.0, is_solid_ink_cell(ix[2], iy[1]));
    let w01 = select((1.0 - tx) * ty, 0.0, is_solid_ink_cell(ix[1], iy[2]));
    let w11 = select(tx * ty, 0.0, is_solid_ink_cell(ix[2], iy[2]));
    let wSum = w00 + w10 + w01 + w11;
    if (wSum > 1e-6) {
      let c00 = read_in_ink(id00);
      let c10 = read_in_ink(id10);
      let c01 = read_in_ink(id01);
      let c11 = read_in_ink(id11);
      let invW = 1.0 / wSum;
      sampled = Ink8(
        (c00.h0 * w00 + c10.h0 * w10 + c01.h0 * w01 + c11.h0 * w11) * invW,
        (c00.h1 * w00 + c10.h1 * w10 + c01.h1 * w01 + c11.h1 * w11) * invW,
      );
    }
  }

  let halfCell = 0.5 / mf;
  let nearX = params.bcX == 2u && prev.x >= 0.0 && prev.x < halfCell &&
    solid[idx_cell(0u, inflow_edge_index(prev.y * nf, params.bcY, n), n)] < 0.5;
  let nearY = params.bcY == 2u && prev.y >= 0.0 && prev.y < halfCell &&
    solid[idx_cell(inflow_edge_index(prev.x * nf, params.bcX, n), 0u, n)] < 0.5;
  if (nearX && (!nearY || prev.x <= prev.y)) {
    let alpha = clamp(prev.x * mf * 2.0, 0.0, 1.0);
    let inf = inflow_band_ink(prev.y, perY);
    sampled = Ink8(mix(inf.h0, sampled.h0, alpha), mix(inf.h1, sampled.h1, alpha));
  } else if (nearY) {
    let alpha = clamp(prev.y * mf * 2.0, 0.0, 1.0);
    let inf = inflow_band_ink(prev.x, perX);
    sampled = Ink8(mix(inf.h0, sampled.h0, alpha), mix(inf.h1, sampled.h1, alpha));
  }

  write_out_ink(cid, Ink8(max(vec4<f32>(0.0), sampled.h0), max(vec4<f32>(0.0), sampled.h1)));
}
