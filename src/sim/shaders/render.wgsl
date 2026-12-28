struct RenderParams {
  n: u32,
  viewMode: u32,
  tiled: u32,
  bcX: u32,
  bcY: u32,
  gain: f32,
  inkRes: u32,
  pad1: u32,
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
@group(0) @binding(8) var<storage, read> psi_field: array<vec2<f32>>;

fn idx_cell(i: u32, j: u32, n: u32) -> u32 {
  return j * n + i;
}

fn wrap_i(i: i32, n: i32) -> u32 {
  let m = i % n;
  return u32(select(m, m + n, m < 0));
}

fn cell_coords_res(uv: vec2<f32>, res: u32) -> vec4<u32> {
  let nf = f32(res);
  let ni = i32(res);
  let fx = uv.x * nf - 0.5;
  let fy = uv.y * nf - 0.5;

  var i0: u32;
  var i1: u32;
  if (params.bcX == 0u) {
    let fi = i32(floor(fx));
    i0 = wrap_i(fi, ni);
    i1 = (i0 + 1u) % res;
  } else {
    let fxc = clamp(fx, 0.0, nf - 1.0);
    i0 = min(u32(floor(fxc)), res - 1u);
    i1 = min(i0 + 1u, res - 1u);
  }

  var j0: u32;
  var j1: u32;
  if (params.bcY == 0u) {
    let fj = i32(floor(fy));
    j0 = wrap_i(fj, ni);
    j1 = (j0 + 1u) % res;
  } else {
    let fyc = clamp(fy, 0.0, nf - 1.0);
    j0 = min(u32(floor(fyc)), res - 1u);
    j1 = min(j0 + 1u, res - 1u);
  }

  return vec4<u32>(i0, i1, j0, j1);
}

fn cell_frac_res(uv: vec2<f32>, res: u32) -> vec2<f32> {
  let nf = f32(res);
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

fn is_solid_ink(i: u32, j: u32, m: u32) -> bool {
  let n = params.n;
  let sx = min(u32(floor((f32(i) + 0.5) / f32(m) * f32(n))), n - 1u);
  let sy = min(u32(floor((f32(j) + 0.5) / f32(m) * f32(n))), n - 1u);
  return solid[idx_cell(sx, sy, n)] > 0.5;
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

fn displacement_cmap(d: vec2<f32>, uv: vec2<f32>, gain: f32) -> vec3<f32> {
  let mag = length(d) * gain * 3.0;
  let ang = atan2(d.y, d.x);
  // Smooth cyclic hue from displacement direction
  let hue = 0.55 + 0.45 * cos(vec3<f32>(0.0, 2.0943951, 4.1887902) + ang);
  let base = mix(vec3<f32>(0.07, 0.08, 0.11), hue, clamp(tanh(mag * 1.15), 0.0, 1.0));
  // Subtle Lagrangian pullback reference grid lines (uv + d) to expose stretching/folding
  let src = fract((uv + d) * 16.0);
  let lineDist = min(min(src.x, 1.0 - src.x), min(src.y, 1.0 - src.y));
  let gridLine = 1.0 - smoothstep(0.02, 0.06, lineDist);
  return mix(base, vec3<f32>(0.96, 0.97, 1.0), gridLine * 0.22);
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
  let m = params.inkRes;
  let c = cell_coords_res(uv, n);
  let t = cell_frac_res(uv, n);

  let iNear = min(u32(floor(uv.x * f32(n))), n - 1u);
  let jNear = min(u32(floor(uv.y * f32(n))), n - 1u);
  let isSolid = solid[idx_cell(iNear, jNear, n)] > 0.5;

  var color = vec3<f32>(0.0);

  if (isSolid) {
    // Subtle dark metallic hatch for solid obstacles
    let hatch = 0.5 + 0.5 * sin((uv.x + uv.y) * 140.0);
    color = mix(vec3<f32>(0.16, 0.18, 0.22), vec3<f32>(0.24, 0.27, 0.32), hatch * 0.35);
  } else if (params.viewMode == 0u) {
    // High-resolution dye view at inkRes (zero-weight solid neighbors to prevent obstacle halo)
    let cm = cell_coords_res(uv, m);
    let tm = cell_frac_res(uv, m);
    let id00 = idx_cell(cm.x, cm.z, m);
    let id10 = idx_cell(cm.y, cm.z, m);
    let id01 = idx_cell(cm.x, cm.w, m);
    let id11 = idx_cell(cm.y, cm.w, m);
    let w00 = select((1.0 - tm.x) * (1.0 - tm.y), 0.0, is_solid_ink(cm.x, cm.z, m));
    let w10 = select(tm.x * (1.0 - tm.y), 0.0, is_solid_ink(cm.y, cm.z, m));
    let w01 = select((1.0 - tm.x) * tm.y, 0.0, is_solid_ink(cm.x, cm.w, m));
    let w11 = select(tm.x * tm.y, 0.0, is_solid_ink(cm.y, cm.w, m));
    let wSum = w00 + w10 + w01 + w11;
    if (wSum <= 1e-6) {
      let im = min(u32(floor(uv.x * f32(m))), m - 1u);
      let jm = min(u32(floor(uv.y * f32(m))), m - 1u);
      color = dye[idx_cell(im, jm, m)].rgb;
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
  } else if (params.viewMode == 4u) {
    // Divergence error (log-scaled heatmap so 1e-6 .. 1e0 are inspectable)
    let dv = abs(div_field[idx_cell(iNear, jNear, n)]);
    let logv = clamp((log2(max(dv, 1e-7)) + 20.0) / 20.0, 0.0, 1.0);
    color = heat_cmap(logv * params.gain);
  } else {
    // Show Disp (viewMode == 5u): backward flow-map displacement d_psi(x) = psi(x) - x
    // Zero-weight solid neighbors to prevent zero-displacement halo around obstacles
    let cm = cell_coords_res(uv, m);
    let tm = cell_frac_res(uv, m);
    let id00 = idx_cell(cm.x, cm.z, m);
    let id10 = idx_cell(cm.y, cm.z, m);
    let id01 = idx_cell(cm.x, cm.w, m);
    let id11 = idx_cell(cm.y, cm.w, m);
    let w00 = select((1.0 - tm.x) * (1.0 - tm.y), 0.0, is_solid_ink(cm.x, cm.z, m));
    let w10 = select(tm.x * (1.0 - tm.y), 0.0, is_solid_ink(cm.y, cm.z, m));
    let w01 = select((1.0 - tm.x) * tm.y, 0.0, is_solid_ink(cm.x, cm.w, m));
    let w11 = select(tm.x * tm.y, 0.0, is_solid_ink(cm.y, cm.w, m));
    let wSum = w00 + w10 + w01 + w11;
    var dVal: vec2<f32>;
    if (wSum <= 1e-6) {
      let im = min(u32(floor(uv.x * f32(m))), m - 1u);
      let jm = min(u32(floor(uv.y * f32(m))), m - 1u);
      dVal = psi_field[idx_cell(im, jm, m)];
    } else {
      dVal = (
        psi_field[id00] * w00 +
        psi_field[id10] * w10 +
        psi_field[id01] * w01 +
        psi_field[id11] * w11
      ) / wSum;
    }
    color = displacement_cmap(dVal, uv, params.gain);
  }

  if (tileLine > 0.5) {
    color = mix(color, vec3<f32>(1.0, 1.0, 1.0), 0.28);
  }

  return vec4<f32>(color, 1.0);
}
