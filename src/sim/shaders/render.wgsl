struct RenderParams {
  n: u32,
  viewMode: u32,
  tiled: u32,
  bcX: u32,
  bcY: u32,
  gain: f32,
  pad0: f32,
  pad1: f32,
};

struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
  var positions = array<vec2<f32>, 3>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>(3.0, -1.0),
    vec2<f32>(-1.0, 3.0),
  );
  let p = positions[vid];
  var out: VsOut;
  out.pos = vec4<f32>(p, 0.0, 1.0);
  // Map NDC to [0, 1] with y=0 at bottom of tray (standard fluid coords)
  out.uv = vec2<f32>(p.x * 0.5 + 0.5, p.y * 0.5 + 0.5);
  return out;
}

@group(0) @binding(0) var<uniform> params: RenderParams;
@group(0) @binding(1) var<storage, read> dye: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> u_field: array<f32>;
@group(0) @binding(3) var<storage, read> v_field: array<f32>;
@group(0) @binding(4) var<storage, read> p_field: array<f32>;
@group(0) @binding(5) var<storage, read> div_field: array<f32>;
@group(0) @binding(6) var<storage, read> vort_field: array<f32>;
@group(0) @binding(7) var<storage, read> solid: array<f32>;

fn idx_cell(i: u32, j: u32, n: u32) -> u32 {
  return j * n + i;
}

fn wrap_i(i: i32, n: i32) -> u32 {
  let m = i % n;
  return u32(select(m, m + n, m < 0));
}

fn cell_coords(uv: vec2<f32>) -> vec4<u32> {
  let n = params.n;
  let nf = f32(n);
  let ni = i32(n);
  let fx = uv.x * nf - 0.5;
  let fy = uv.y * nf - 0.5;

  var i0: u32;
  var i1: u32;
  if (params.bcX == 0u) {
    let fi = i32(floor(fx));
    i0 = wrap_i(fi, ni);
    i1 = (i0 + 1u) % n;
  } else {
    let fxc = clamp(fx, 0.0, nf - 1.0);
    i0 = min(u32(floor(fxc)), n - 1u);
    i1 = min(i0 + 1u, n - 1u);
  }

  var j0: u32;
  var j1: u32;
  if (params.bcY == 0u) {
    let fj = i32(floor(fy));
    j0 = wrap_i(fj, ni);
    j1 = (j0 + 1u) % n;
  } else {
    let fyc = clamp(fy, 0.0, nf - 1.0);
    j0 = min(u32(floor(fyc)), n - 1u);
    j1 = min(j0 + 1u, n - 1u);
  }

  return vec4<u32>(i0, i1, j0, j1);
}

fn cell_frac(uv: vec2<f32>) -> vec2<f32> {
  let nf = f32(params.n);
  var fx = uv.x * nf - 0.5;
  var fy = uv.y * nf - 0.5;
  if (params.bcX != 0u) {
    fx = clamp(fx, 0.0, nf - 1.0);
  }
  if (params.bcY != 0u) {
    fy = clamp(fy, 0.0, nf - 1.0);
  }
  return vec2<f32>(fx - floor(fx), fy - floor(fy));
}

fn diverging_cmap(val: f32) -> vec3<f32> {
  let x = clamp(val, -1.0, 1.0);
  let neg = vec3<f32>(0.14, 0.52, 0.92);
  let mid = vec3<f32>(0.08, 0.09, 0.12);
  let pos = vec3<f32>(0.95, 0.36, 0.22);
  if (x >= 0.0) {
    return mix(mid, pos, pow(x, 0.78));
  }
  return mix(mid, neg, pow(-x, 0.78));
}

fn heat_cmap(t_in: f32) -> vec3<f32> {
  let t = clamp(t_in, 0.0, 1.0);
  let c0 = vec3<f32>(0.05, 0.06, 0.09);
  let c1 = vec3<f32>(0.18, 0.32, 0.68);
  let c2 = vec3<f32>(0.92, 0.52, 0.18);
  let c3 = vec3<f32>(0.99, 0.96, 0.78);
  if (t < 0.33) { return mix(c0, c1, t / 0.33); }
  if (t < 0.66) { return mix(c1, c2, (t - 0.33) / 0.33); }
  return mix(c2, c3, (t - 0.66) / 0.34);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
  var uv = in.uv;
  let isTiled = params.tiled != 0u;
  var tileLine = 0.0;
  if (isTiled) {
    let f = fract(uv * 2.0);
    let edgeDist = min(min(f.x, 1.0 - f.x), min(f.y, 1.0 - f.y));
    tileLine = select(0.0, 1.0, edgeDist < 0.0025);
    uv = f;
  }

  let n = params.n;
  let c = cell_coords(uv);
  let t = cell_frac(uv);

  let iNear = min(u32(floor(uv.x * f32(n))), n - 1u);
  let jNear = min(u32(floor(uv.y * f32(n))), n - 1u);
  let isSolid = solid[idx_cell(iNear, jNear, n)] > 0.5;

  var color = vec3<f32>(0.0);

  if (isSolid) {
    // Subtle dark metallic hatch for solid obstacles
    let hatch = 0.5 + 0.5 * sin((uv.x + uv.y) * 140.0);
    color = mix(vec3<f32>(0.16, 0.18, 0.22), vec3<f32>(0.24, 0.27, 0.32), hatch * 0.35);
  } else if (params.viewMode == 0u) {
    // Dye view (zero-weight solid neighbors to prevent frozen-dye halo around obstacles)
    let id00 = idx_cell(c.x, c.z, n);
    let id10 = idx_cell(c.y, c.z, n);
    let id01 = idx_cell(c.x, c.w, n);
    let id11 = idx_cell(c.y, c.w, n);
    let w00 = select((1.0 - t.x) * (1.0 - t.y), 0.0, solid[id00] > 0.5);
    let w10 = select(t.x * (1.0 - t.y), 0.0, solid[id10] > 0.5);
    let w01 = select((1.0 - t.x) * t.y, 0.0, solid[id01] > 0.5);
    let w11 = select(t.x * t.y, 0.0, solid[id11] > 0.5);
    let wSum = w00 + w10 + w01 + w11;
    if (wSum <= 1e-6) {
      color = dye[idx_cell(iNear, jNear, n)].rgb;
    } else {
      color = (
        dye[id00].rgb * w00 +
        dye[id10].rgb * w10 +
        dye[id01].rgb * w01 +
        dye[id11].rgb * w11
      ) / wSum;
    }
  } else if (params.viewMode == 1u) {
    // Velocity field: speed magnitude + subtle direction hue
    let ux = 0.5 * (u_field[jNear * (n + 1u) + iNear] + u_field[jNear * (n + 1u) + iNear + 1u]);
    let vy = 0.5 * (v_field[jNear * n + iNear] + v_field[(jNear + 1u) * n + iNear]);
    let spd = sqrt(ux * ux + vy * vy) * params.gain * 1.4;
    let dirTint = vec3<f32>(0.5 + 0.5 * (ux / max(spd, 0.05)), 0.55, 0.5 + 0.5 * (vy / max(spd, 0.05)));
    color = mix(heat_cmap(spd), dirTint * clamp(spd, 0.0, 1.0), 0.32);
  } else if (params.viewMode == 2u) {
    // Vorticity
    let v00 = vort_field[idx_cell(c.x, c.z, n)];
    let v10 = vort_field[idx_cell(c.y, c.z, n)];
    let v01 = vort_field[idx_cell(c.x, c.w, n)];
    let v11 = vort_field[idx_cell(c.y, c.w, n)];
    let vVal = mix(mix(v00, v10, t.x), mix(v01, v11, t.x), t.y);
    color = diverging_cmap(tanh(vVal * 0.12 * params.gain));
  } else if (params.viewMode == 3u) {
    // Pressure
    let p00 = p_field[idx_cell(c.x, c.z, n)];
    let p10 = p_field[idx_cell(c.y, c.z, n)];
    let p01 = p_field[idx_cell(c.x, c.w, n)];
    let p11 = p_field[idx_cell(c.y, c.w, n)];
    let pVal = mix(mix(p00, p10, t.x), mix(p01, p11, t.x), t.y);
    color = diverging_cmap(tanh(pVal * 2.5 * params.gain));
  } else {
    // Divergence error (log-scaled heatmap so 1e-6 .. 1e0 are inspectable)
    let dv = abs(div_field[idx_cell(iNear, jNear, n)]);
    let logv = clamp((log2(max(dv, 1e-7)) + 20.0) / 20.0, 0.0, 1.0);
    color = heat_cmap(logv * params.gain);
  }

  if (tileLine > 0.5) {
    color = mix(color, vec3<f32>(1.0, 1.0, 1.0), 0.28);
  }

  return vec4<f32>(color, 1.0);
}
