// Digital Marbling WebGPU Renderer — Thin-Film Kubelka-Munk Optics & Solver Debug Views
// References:
// - Kubelka & Munk (1931); Kubelka (1948): analytical thin-film reflectance over substrate
// - Amanda Ghassaei (2022): 2x2 seamless tiling preview & solver debug visualizations

struct RenderParams {
  n: u32,
  viewMode: u32,
  tiled: u32,
  bcX: u32,
  bcY: u32,
  gain: f32,
  inkRes: u32,
  showTileLines: u32,
  uvMinX: f32,
  uvMinY: f32,
  uvSpanX: f32,
  uvSpanY: f32,
};

struct PaletteUniform {
  // K[i].rgb = absorption coefficients, K[i].a = buoyancy density
  K: array<vec4<f32>, 8>,
  // S[i].rgb = scattering coefficients, S[i].a = opacity
  S: array<vec4<f32>, 8>,
  // paperAndMode.rgb = linear paper/bath reflectance R_g, paperAndMode.a = opticalMode (0=marbling, 1=turbulent)
  paperAndMode: vec4<f32>,
  // opticalParams.x = depthScale, opticalParams.y = softOpticalBlend
  opticalParams: vec4<f32>,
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

// Per-entry-point storage buffer budget (all <= 3 / 8 maxStorageBuffersPerShaderStage):
// - fs_ink (dye, thickness):        params(0), solid(1), palette(2), ink(3)                -> 2 storage
// - fs_velocity (velocity):         params(0), solid(1), u_field(4), v_field(5)            -> 3 storage
// - fs_scalar (vort/press/div):     params(0), solid(1), scalar_field(6)                   -> 2 storage
// - fs_displacement (displacement): params(0), solid(1), psi_field(7)                      -> 2 storage
@group(0) @binding(0) var<uniform> params: RenderParams;
@group(0) @binding(1) var<storage, read> solid: array<f32>;
@group(0) @binding(2) var<uniform> palette: PaletteUniform;
@group(0) @binding(3) var<storage, read> ink: array<vec4<f32>>;      // packed 2*M*M: h03, h47
@group(0) @binding(4) var<storage, read> u_field: array<f32>;
@group(0) @binding(5) var<storage, read> v_field: array<f32>;
@group(0) @binding(6) var<storage, read> scalar_field: array<f32>;   // vort, p, or div
@group(0) @binding(7) var<storage, read> psi_field: array<vec2<f32>>;

struct Ink8 {
  h0: vec4<f32>,
  h1: vec4<f32>,
};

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

fn read_ink_cell(cid: u32) -> Ink8 {
  let b = cid * 2u;
  return Ink8(ink[b], ink[b + 1u]);
}

fn sample_ink_bilinear(uvIn: vec2<f32>, m: u32) -> Ink8 {
  let uv = vec2<f32>(
    select(clamp(uvIn.x, 0.0, 1.0), uvIn.x - floor(uvIn.x), params.bcX == 0u),
    select(clamp(uvIn.y, 0.0, 1.0), uvIn.y - floor(uvIn.y), params.bcY == 0u),
  );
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
    return read_ink_cell(idx_cell(im, jm, m));
  }
  let c00 = read_ink_cell(id00);
  let c10 = read_ink_cell(id10);
  let c01 = read_ink_cell(id01);
  let c11 = read_ink_cell(id11);
  let invW = 1.0 / wSum;
  return Ink8(
    max(vec4<f32>(0.0), (c00.h0 * w00 + c10.h0 * w10 + c01.h0 * w01 + c11.h0 * w11) * invW),
    max(vec4<f32>(0.0), (c00.h1 * w00 + c10.h1 * w10 + c01.h1 * w01 + c11.h1 * w11) * invW),
  );
}

fn linear_to_srgb_ch(c: f32) -> f32 {
  let x = clamp(c, 0.0, 1.0);
  if (x <= 0.0031308) {
    return x * 12.92;
  }
  return 1.055 * pow(x, 1.0 / 2.4) - 0.055;
}

fn linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
  return vec3<f32>(linear_to_srgb_ch(c.r), linear_to_srgb_ch(c.g), linear_to_srgb_ch(c.b));
}

// Overflow-free exact single-channel thin-film Kubelka-Munk reflectance over substrate R_g.
fn eval_km_channel(kh: f32, sh: f32, rg: f32) -> f32 {
  let k = max(0.0, kh);
  let s = max(0.0, sh);
  let g = clamp(rg, 0.0, 1.0);
  let a = k + s;
  if (a <= 1e-7) {
    return g;
  }
  let b = sqrt(max(0.0, k * (k + 2.0 * s)));
  if (b < 1e-4) {
    let r0 = s / (1.0 + s);
    let t0 = 1.0 / (1.0 + s);
    return clamp(r0 + (t0 * t0 * g) / max(1e-7, 1.0 - r0 * g), 0.0, 1.0);
  }
  let e1 = exp(-min(b, 40.0));
  let e2 = e1 * e1;
  let oneMinusE2 = 1.0 - e2;
  let denom = max(1e-12, a * oneMinusE2 + b * (1.0 + e2));
  let r0 = (s * oneMinusE2) / denom;
  let t0 = (2.0 * b * e1) / denom;
  return clamp(r0 + (t0 * t0 * g) / max(1e-7, 1.0 - r0 * g), 0.0, 1.0);
}

fn eval_km_srgb(h: Ink8, depthScale: f32) -> vec3<f32> {
  let h0 = max(vec4<f32>(0.0), h.h0) * depthScale;
  let h1 = max(vec4<f32>(0.0), h.h1) * depthScale;
  let kh =
    h0.x * palette.K[0].rgb +
    h0.y * palette.K[1].rgb +
    h0.z * palette.K[2].rgb +
    h0.w * palette.K[3].rgb +
    h1.x * palette.K[4].rgb +
    h1.y * palette.K[5].rgb +
    h1.z * palette.K[6].rgb +
    h1.w * palette.K[7].rgb;
  let sh =
    h0.x * palette.S[0].rgb +
    h0.y * palette.S[1].rgb +
    h0.z * palette.S[2].rgb +
    h0.w * palette.S[3].rgb +
    h1.x * palette.S[4].rgb +
    h1.y * palette.S[5].rgb +
    h1.z * palette.S[6].rgb +
    h1.w * palette.S[7].rgb;
  let rg = palette.paperAndMode.rgb;
  let lin = vec3<f32>(
    eval_km_channel(kh.r, sh.r, rg.r),
    eval_km_channel(kh.g, sh.g, rg.g),
    eval_km_channel(kh.b, sh.b, rg.b),
  );
  return linear_to_srgb(lin);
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

fn thickness_cmap(hTotal: f32, gain: f32) -> vec3<f32> {
  let t = clamp(1.0 - exp(-max(0.0, hTotal) * 0.65 * gain), 0.0, 1.0);
  let c0 = vec3<f32>(0.055, 0.07, 0.10);
  let c1 = vec3<f32>(0.09, 0.40, 0.52);
  let c2 = vec3<f32>(0.24, 0.72, 0.60);
  let c3 = vec3<f32>(0.93, 0.66, 0.22);
  let c4 = vec3<f32>(0.99, 0.96, 0.84);
  var base: vec3<f32>;
  if (t < 0.25) { base = mix(c0, c1, t / 0.25); }
  else if (t < 0.50) { base = mix(c1, c2, (t - 0.25) / 0.25); }
  else if (t < 0.78) { base = mix(c2, c3, (t - 0.50) / 0.28); }
  else { base = mix(c3, c4, (t - 0.78) / 0.22); }

  // Subtle iso-thickness contour lines every 0.5 thickness units above bare bath
  if (hTotal > 0.05) {
    let phase = fract(hTotal * 2.0);
    let dist = min(phase, 1.0 - phase);
    let contour = 1.0 - smoothstep(0.015, 0.045, dist);
    base = mix(base, vec3<f32>(1.0, 1.0, 1.0), contour * 0.18);
  }
  return base;
}

fn displacement_cmap(d: vec2<f32>, uv: vec2<f32>, gain: f32) -> vec3<f32> {
  let mag = length(d) * gain * 3.0;
  let ang = atan2(d.y, d.x);
  let hue = 0.55 + 0.45 * cos(vec3<f32>(0.0, 2.0943951, 4.1887902) + ang);
  let base = mix(vec3<f32>(0.07, 0.08, 0.11), hue, clamp(tanh(mag * 1.15), 0.0, 1.0));
  let src = fract((uv + d) * 16.0);
  let lineDist = min(min(src.x, 1.0 - src.x), min(src.y, 1.0 - src.y));
  let gridLine = 1.0 - smoothstep(0.02, 0.06, lineDist);
  return mix(base, vec3<f32>(0.96, 0.97, 1.0), gridLine * 0.22);
}

struct FragCtx {
  uv: vec2<f32>,
  tileLine: f32,
  iNear: u32,
  jNear: u32,
  isSolid: bool,
};

fn prepare_fragment(uvIn: vec2<f32>) -> FragCtx {
  var uv = vec2<f32>(
    params.uvMinX + uvIn.x * params.uvSpanX,
    params.uvMinY + uvIn.y * params.uvSpanY,
  );
  var tileLine = 0.0;
  if (params.tiled != 0u) {
    let f = fract(uv * 2.0);
    if (params.showTileLines != 0u) {
      let edgeDist = min(min(f.x, 1.0 - f.x), min(f.y, 1.0 - f.y));
      tileLine = select(0.0, 1.0, edgeDist < 0.0025);
    }
    uv = f;
  }
  let n = params.n;
  let iNear = min(u32(floor(uv.x * f32(n))), n - 1u);
  let jNear = min(u32(floor(uv.y * f32(n))), n - 1u);
  let isSolid = solid[idx_cell(iNear, jNear, n)] > 0.5;
  return FragCtx(uv, tileLine, iNear, jNear, isSolid);
}

fn solid_hatch_color(uv: vec2<f32>) -> vec3<f32> {
  let hatch = 0.5 + 0.5 * sin((uv.x + uv.y) * 140.0);
  return mix(vec3<f32>(0.16, 0.18, 0.22), vec3<f32>(0.24, 0.27, 0.32), hatch * 0.35);
}

fn finalize_fragment(colorIn: vec3<f32>, tileLine: f32) -> vec4<f32> {
  var color = colorIn;
  if (tileLine > 0.5) {
    color = mix(color, vec3<f32>(1.0, 1.0, 1.0), 0.28);
  }
  return vec4<f32>(color, 1.0);
}

// View modes 0 (dye / Kubelka-Munk) and 6 (thickness heatmap): 2 storage buffers (solid, ink)
@fragment
fn fs_ink(in: VsOut) -> @location(0) vec4<f32> {
  let ctx = prepare_fragment(in.uv);
  var color = vec3<f32>(0.0);

  if (ctx.isSolid) {
    color = solid_hatch_color(ctx.uv);
  } else if (params.viewMode == 0u) {
    // High-resolution 8-channel thin-film Kubelka-Munk optical shading
    let m = params.inkRes;
    let depthScale = palette.opticalParams.x;
    if (palette.paperAndMode.a > 0.5) {
      // Turbulent (Soft Optical K-M): 5-tap subpixel optical-depth integration prevents muddy RGB averaging
      let stepUv = 0.75 / f32(m);
      let offsets = array<vec2<f32>, 5>(
        vec2<f32>(0.0, 0.0),
        vec2<f32>(stepUv, stepUv),
        vec2<f32>(-stepUv, stepUv),
        vec2<f32>(stepUv, -stepUv),
        vec2<f32>(-stepUv, -stepUv),
      );
      let weights = array<f32, 5>(0.4, 0.15, 0.15, 0.15, 0.15);
      var sum0 = vec4<f32>(0.0);
      var sum1 = vec4<f32>(0.0);
      for (var tap = 0u; tap < 5u; tap++) {
        let s = sample_ink_bilinear(ctx.uv + offsets[tap], m);
        sum0 += s.h0 * weights[tap];
        sum1 += s.h1 * weights[tap];
      }
      color = eval_km_srgb(Ink8(sum0, sum1), depthScale);
    } else {
      // Marbling (Sharp K-M): crisp single-tap thin-film Kubelka-Munk
      let h = sample_ink_bilinear(ctx.uv, m);
      color = eval_km_srgb(h, depthScale);
    }
  } else {
    // Thickness Heatmap (viewMode == 6u): total ink thickness H = sum_{k=0..7} h_k
    let h = sample_ink_bilinear(ctx.uv, params.inkRes);
    let hTotal = dot(h.h0, vec4<f32>(1.0)) + dot(h.h1, vec4<f32>(1.0));
    color = thickness_cmap(hTotal, params.gain);
  }

  return finalize_fragment(color, ctx.tileLine);
}

// View mode 1 (velocity magnitude + direction tint): 3 storage buffers (solid, u_field, v_field)
@fragment
fn fs_velocity(in: VsOut) -> @location(0) vec4<f32> {
  let ctx = prepare_fragment(in.uv);
  var color = vec3<f32>(0.0);

  if (ctx.isSolid) {
    color = solid_hatch_color(ctx.uv);
  } else {
    let n = params.n;
    let ux = 0.5 * (u_field[ctx.jNear * (n + 1u) + ctx.iNear] + u_field[ctx.jNear * (n + 1u) + ctx.iNear + 1u]);
    let vy = 0.5 * (v_field[ctx.jNear * n + ctx.iNear] + v_field[(ctx.jNear + 1u) * n + ctx.iNear]);
    let spd = sqrt(ux * ux + vy * vy) * params.gain * 1.4;
    let dirTint = vec3<f32>(0.5 + 0.5 * (ux / max(spd, 0.05)), 0.55, 0.5 + 0.5 * (vy / max(spd, 0.05)));
    color = mix(heat_cmap(spd), dirTint * clamp(spd, 0.0, 1.0), 0.32);
  }

  return finalize_fragment(color, ctx.tileLine);
}

// View modes 2 (vorticity), 3 (pressure), 4 (divergence): 2 storage buffers (solid, scalar_field)
@fragment
fn fs_scalar(in: VsOut) -> @location(0) vec4<f32> {
  let ctx = prepare_fragment(in.uv);
  var color = vec3<f32>(0.0);

  if (ctx.isSolid) {
    color = solid_hatch_color(ctx.uv);
  } else if (params.viewMode == 2u || params.viewMode == 3u) {
    let n = params.n;
    let c = cell_coords_res(ctx.uv, n);
    let t = cell_frac_res(ctx.uv, n);
    let s00 = scalar_field[idx_cell(c.x, c.z, n)];
    let s10 = scalar_field[idx_cell(c.y, c.z, n)];
    let s01 = scalar_field[idx_cell(c.x, c.w, n)];
    let s11 = scalar_field[idx_cell(c.y, c.w, n)];
    let val = mix(mix(s00, s10, t.x), mix(s01, s11, t.x), t.y);
    let scale = select(2.5, 0.12, params.viewMode == 2u);
    color = diverging_cmap(tanh(val * scale * params.gain));
  } else {
    let dv = abs(scalar_field[idx_cell(ctx.iNear, ctx.jNear, params.n)]);
    let logv = clamp((log2(max(dv, 1e-7)) + 20.0) / 20.0, 0.0, 1.0);
    color = heat_cmap(logv * params.gain);
  }

  return finalize_fragment(color, ctx.tileLine);
}

// View mode 5 (flow-map displacement psi): 2 storage buffers (solid, psi_field)
@fragment
fn fs_displacement(in: VsOut) -> @location(0) vec4<f32> {
  let ctx = prepare_fragment(in.uv);
  var color = vec3<f32>(0.0);

  if (ctx.isSolid) {
    color = solid_hatch_color(ctx.uv);
  } else {
    let m = params.inkRes;
    let cm = cell_coords_res(ctx.uv, m);
    let tm = cell_frac_res(ctx.uv, m);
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
      let im = min(u32(floor(ctx.uv.x * f32(m))), m - 1u);
      let jm = min(u32(floor(ctx.uv.y * f32(m))), m - 1u);
      dVal = psi_field[idx_cell(im, jm, m)];
    } else {
      dVal = (
        psi_field[id00] * w00 +
        psi_field[id10] * w10 +
        psi_field[id01] * w01 +
        psi_field[id11] * w11
      ) / wSum;
    }
    color = displacement_cmap(dVal, ctx.uv, params.gain);
  }

  return finalize_fragment(color, ctx.tileLine);
}
