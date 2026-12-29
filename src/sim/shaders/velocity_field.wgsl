// Milestone 6: Direct velocity-field brush & arbitrary 2D vector-field image injection
// Storage buffer budget per entry point (all <= 3 / 8 maxStorageBuffersPerShaderStage):
// - vel_brush_u:        params(0), u(1), solid(4)                -> 2 storage
// - vel_brush_v:        params(0), v(2), solid(4)                -> 2 storage
// - inject_vel_field_u: fieldParams(5), u(1), fieldVecs(3), solid(4) -> 3 storage
// - inject_vel_field_v: fieldParams(5), v(2), fieldVecs(3), solid(4) -> 3 storage

struct VelBrushParams {
  n: u32,
  bcX: u32,
  bcY: u32,
  mode: u32, // 0=directional, 1=vortex-cw, 2=vortex-ccw, 3=radial-out, 4=radial-in
  x0: f32,
  y0: f32,
  x1: f32,
  y1: f32,
  radius: f32,
  strength: f32,
  dirX: f32,
  dirY: f32,
  pad0: f32,
  pad1: f32,
  pad2: f32,
  pad3: f32,
};

struct VelFieldParams {
  n: u32,
  bcX: u32,
  bcY: u32,
  blend: u32, // 0=add, 1=replace
  fieldW: u32,
  fieldH: u32,
  strength: f32,
  pad0: f32,
};

@group(0) @binding(0) var<uniform> brushParams: VelBrushParams;
@group(0) @binding(1) var<storage, read_write> u_field: array<f32>;
@group(0) @binding(2) var<storage, read_write> v_field: array<f32>;
@group(0) @binding(3) var<storage, read> fieldVecs: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read> solid: array<f32>;
@group(0) @binding(5) var<uniform> fieldParams: VelFieldParams;

fn idx_cell(i: u32, j: u32, n: u32) -> u32 {
  return j * n + i;
}

fn idx_u(i: u32, j: u32, n: u32) -> u32 {
  return j * (n + 1u) + i;
}

fn idx_v(i: u32, j: u32, n: u32) -> u32 {
  return j * n + i;
}

fn shortest_delta(d: f32, periodic: bool) -> f32 {
  if (!periodic) {
    return d;
  }
  return d - round(d);
}

fn is_solid_u_face(i: u32, j: u32, n: u32, bcX: u32) -> bool {
  if (bcX == 0u) {
    let iL = select(i - 1u, n - 1u, i == 0u);
    let iR = select(i, 0u, i == n);
    return solid[idx_cell(iL, j, n)] > 0.5 || solid[idx_cell(iR, j, n)] > 0.5;
  }
  if (i > 0u && solid[idx_cell(i - 1u, j, n)] > 0.5) {
    return true;
  }
  if (i < n && solid[idx_cell(i, j, n)] > 0.5) {
    return true;
  }
  return false;
}

fn is_solid_v_face(i: u32, j: u32, n: u32, bcY: u32) -> bool {
  if (bcY == 0u) {
    let jB = select(j - 1u, n - 1u, j == 0u);
    let jT = select(j, 0u, j == n);
    return solid[idx_cell(i, jB, n)] > 0.5 || solid[idx_cell(i, jT, n)] > 0.5;
  }
  if (j > 0u && solid[idx_cell(i, j - 1u, n)] > 0.5) {
    return true;
  }
  if (j < n && solid[idx_cell(i, j, n)] > 0.5) {
    return true;
  }
  return false;
}

fn eval_brush_vel(pos: vec2<f32>) -> vec2<f32> {
  let perX = brushParams.bcX == 0u;
  let perY = brushParams.bcY == 0u;
  let p0 = vec2<f32>(brushParams.x0, brushParams.y0);
  let p1 = vec2<f32>(brushParams.x1, brushParams.y1);
  let seg = p1 - p0;
  let mid = 0.5 * (p0 + p1);
  let pNear = mid + vec2<f32>(
    shortest_delta(pos.x - mid.x, perX),
    shortest_delta(pos.y - mid.y, perY),
  );
  let rel0 = pNear - p0;
  let len2 = dot(seg, seg);
  var t = 0.0;
  if (len2 > 1e-10) {
    t = clamp(dot(rel0, seg) / len2, 0.0, 1.0);
  }
  let isRadial = brushParams.mode == 3u || brushParams.mode == 4u;
  let rel = select(rel0 - seg * t, pNear - mid, isRadial);
  let r = max(brushParams.radius, 1e-4);
  let d2 = dot(rel, rel);
  let invR = 1.0 / r;
  let w = exp(-d2 * invR * invR);
  if (w <= 1e-7) {
    return vec2<f32>(0.0);
  }
  let s = brushParams.strength * w;
  let dx = rel.x * invR;
  let dy = rel.y * invR;
  switch (brushParams.mode) {
    case 1u: {
      return vec2<f32>(dy, -dx) * s;
    }
    case 2u: {
      return vec2<f32>(-dy, dx) * s;
    }
    case 3u: {
      let dx2 = dx * dx;
      let dy2 = dy * dy;
      let diff = dx2 - dy2;
      let rx = 1.5 * dx * (dx2 - 3.0 * dy2 - 2.0 * dy2 * diff);
      let ry = 1.5 * dy * (dy2 - 3.0 * dx2 + 2.0 * dx2 * diff);
      return vec2<f32>(rx, ry) * s;
    }
    case 4u: {
      let dx2 = dx * dx;
      let dy2 = dy * dy;
      let diff = dx2 - dy2;
      let rx = 1.5 * dx * (dx2 - 3.0 * dy2 - 2.0 * dy2 * diff);
      let ry = 1.5 * dy * (dy2 - 3.0 * dx2 + 2.0 * dx2 * diff);
      return vec2<f32>(-rx, -ry) * s;
    }
    default: {
      return vec2<f32>(brushParams.dirX, brushParams.dirY) * s;
    }
  }
}

fn wrap_i(i: i32, size: i32) -> u32 {
  let m = i % size;
  return u32(select(m, m + size, m < 0));
}

fn sample_vector_field(uv: vec2<f32>) -> vec2<f32> {
  let fw = fieldParams.fieldW;
  let fh = fieldParams.fieldH;
  let fwi = i32(fw);
  let fhi = i32(fh);
  let fx = uv.x * f32(fw) - 0.5;
  let fy = uv.y * f32(fh) - 0.5;

  var i0: u32;
  var i1: u32;
  var tx: f32;
  if (fieldParams.bcX == 0u) {
    let fi = i32(floor(fx));
    i0 = wrap_i(fi, fwi);
    i1 = (i0 + 1u) % fw;
    tx = fx - floor(fx);
  } else {
    let fxc = clamp(fx, 0.0, f32(fw - 1u));
    let fi = floor(fxc);
    i0 = min(u32(fi), fw - 1u);
    i1 = min(i0 + 1u, fw - 1u);
    tx = fxc - fi;
  }

  var j0: u32;
  var j1: u32;
  var ty: f32;
  if (fieldParams.bcY == 0u) {
    let fj = i32(floor(fy));
    j0 = wrap_i(fj, fhi);
    j1 = (j0 + 1u) % fh;
    ty = fy - floor(fy);
  } else {
    let fyc = clamp(fy, 0.0, f32(fh - 1u));
    let fj = floor(fyc);
    j0 = min(u32(fj), fh - 1u);
    j1 = min(j0 + 1u, fh - 1u);
    ty = fyc - fj;
  }

  let v00 = fieldVecs[j0 * fw + i0];
  let v10 = fieldVecs[j0 * fw + i1];
  let v01 = fieldVecs[j1 * fw + i0];
  let v11 = fieldVecs[j1 * fw + i1];
  return mix(mix(v00, v10, tx), mix(v01, v11, tx), ty);
}

// Bindings: 0 (brushParams), 1 (u_field), 4 (solid)
@compute @workgroup_size(8, 8)
fn vel_brush_u(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n = brushParams.n;
  let i = gid.x;
  let j = gid.y;
  if (i > n || j >= n) { return; }
  if (is_solid_u_face(i, j, n, brushParams.bcX)) { return; }
  let pos = vec2<f32>(f32(i) / f32(n), (f32(j) + 0.5) / f32(n));
  let vel = eval_brush_vel(pos);
  if (abs(vel.x) > 0.0) {
    u_field[idx_u(i, j, n)] += vel.x;
  }
}

// Bindings: 0 (brushParams), 2 (v_field), 4 (solid)
@compute @workgroup_size(8, 8)
fn vel_brush_v(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n = brushParams.n;
  let i = gid.x;
  let j = gid.y;
  if (i >= n || j > n) { return; }
  if (is_solid_v_face(i, j, n, brushParams.bcY)) { return; }
  let pos = vec2<f32>((f32(i) + 0.5) / f32(n), f32(j) / f32(n));
  let vel = eval_brush_vel(pos);
  if (abs(vel.y) > 0.0) {
    v_field[idx_v(i, j, n)] += vel.y;
  }
}

// Bindings: 1 (u_field), 3 (fieldVecs), 4 (solid), 5 (fieldParams)
@compute @workgroup_size(8, 8)
fn inject_vel_field_u(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n = fieldParams.n;
  let i = gid.x;
  let j = gid.y;
  if (i > n || j >= n) { return; }
  let id = idx_u(i, j, n);
  if (is_solid_u_face(i, j, n, fieldParams.bcX)) {
    if (fieldParams.blend == 1u) {
      u_field[id] = 0.0;
    }
    return;
  }
  let pos = vec2<f32>(f32(i) / f32(n), (f32(j) + 0.5) / f32(n));
  let val = sample_vector_field(pos).x * fieldParams.strength;
  if (fieldParams.blend == 1u) {
    u_field[id] = val;
  } else {
    u_field[id] += val;
  }
}

// Bindings: 2 (v_field), 3 (fieldVecs), 4 (solid), 5 (fieldParams)
@compute @workgroup_size(8, 8)
fn inject_vel_field_v(@builtin(global_invocation_id) gid: vec3<u32>) {
  let n = fieldParams.n;
  let i = gid.x;
  let j = gid.y;
  if (i >= n || j > n) { return; }
  let id = idx_v(i, j, n);
  if (is_solid_v_face(i, j, n, fieldParams.bcY)) {
    if (fieldParams.blend == 1u) {
      v_field[id] = 0.0;
    }
    return;
  }
  let pos = vec2<f32>((f32(i) + 0.5) / f32(n), f32(j) / f32(n));
  let val = sample_vector_field(pos).y * fieldParams.strength;
  if (fieldParams.blend == 1u) {
    v_field[id] = val;
  } else {
    v_field[id] += val;
  }
}
