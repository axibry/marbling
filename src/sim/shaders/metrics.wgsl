struct MetricsParams {
  n: u32,
  numGroups: u32,
  pad0: u32,
  pad1: u32,
};

struct MetricBlock {
  maxDiv: f32,
  sumAbsDiv: f32,
  maxSpeed: f32,
  sumKE: f32,
  sumEnstrophy: f32,
  fluidCells: f32,
  nanCount: f32,
  pad: f32,
};

@group(0) @binding(0) var<uniform> params: MetricsParams;
@group(0) @binding(1) var<storage, read> u: array<f32>;
@group(0) @binding(2) var<storage, read> v: array<f32>;
@group(0) @binding(3) var<storage, read> p: array<f32>;
@group(0) @binding(4) var<storage, read> div_field: array<f32>;
@group(0) @binding(5) var<storage, read> vort_field: array<f32>;
@group(0) @binding(6) var<storage, read> solid: array<f32>;
@group(0) @binding(7) var<storage, read_write> partials: array<MetricBlock>;
@group(0) @binding(8) var<storage, read> dye: array<vec4<f32>>;

var<workgroup> wg_maxDiv: array<f32, 64>;
var<workgroup> wg_sumAbsDiv: array<f32, 64>;
var<workgroup> wg_maxSpeed: array<f32, 64>;
var<workgroup> wg_sumKE: array<f32, 64>;
var<workgroup> wg_sumEnst: array<f32, 64>;
var<workgroup> wg_fluid: array<f32, 64>;
var<workgroup> wg_nan: array<f32, 64>;

fn is_bad(val: f32) -> bool {
  // WGSL allows compilers to assume finite floats and optimize away (val != val).
  // Inspect IEEE-754 exponent bits directly: >= 190 catches |val| >= 2^63 (~9.2e18, safely
  // below sqrt(FLT_MAX) so squaring ux/vy/vt cannot overflow), Inf (255), and NaN (255).
  return ((bitcast<u32>(val) >> 23u) & 0xffu) >= 190u;
}

// Pass 1: 8x8 workgroup reduction across N x N cells
// Bindings: 0..8
@compute @workgroup_size(8, 8)
fn reduce_cells(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
) {
  let n = params.n;
  let lidx = lid.y * 8u + lid.x;
  let i = gid.x;
  let j = gid.y;

  var mDiv = 0.0;
  var sDiv = 0.0;
  var mSpd = 0.0;
  var sKE = 0.0;
  var sEnst = 0.0;
  var fCell = 0.0;
  var bad = 0.0;

  if (i < n && j < n) {
    let cid = j * n + i;
    let isSolid = solid[cid] > 0.5;
    let uL = u[j * (n + 1u) + i];
    let uR = u[j * (n + 1u) + i + 1u];
    let vB = v[j * n + i];
    let vT = v[(j + 1u) * n + i];
    let pv = p[cid];
    let dv = div_field[cid];
    let vt = vort_field[cid];
    let dc = dye[cid];

    if (
      is_bad(uL) || is_bad(uR) || is_bad(vB) || is_bad(vT) ||
      is_bad(pv) || is_bad(dv) || is_bad(vt) ||
      is_bad(dc.r) || is_bad(dc.g) || is_bad(dc.b) || is_bad(dc.a)
    ) {
      bad = 1.0;
    } else if (!isSolid) {
      let ux = 0.5 * (uL + uR);
      let vy = 0.5 * (vB + vT);
      let spd2 = ux * ux + vy * vy;
      let invArea = 1.0 / f32(n * n);
      mDiv = abs(dv);
      sDiv = abs(dv);
      mSpd = sqrt(spd2);
      sKE = 0.5 * spd2 * invArea;
      sEnst = 0.5 * vt * vt * invArea;
      fCell = 1.0;
    }
  }

  wg_maxDiv[lidx] = mDiv;
  wg_sumAbsDiv[lidx] = sDiv;
  wg_maxSpeed[lidx] = mSpd;
  wg_sumKE[lidx] = sKE;
  wg_sumEnst[lidx] = sEnst;
  wg_fluid[lidx] = fCell;
  wg_nan[lidx] = bad;
  workgroupBarrier();

  var stride = 32u;
  while (stride > 0u) {
    if (lidx < stride) {
      let o = lidx + stride;
      wg_maxDiv[lidx] = max(wg_maxDiv[lidx], wg_maxDiv[o]);
      wg_sumAbsDiv[lidx] += wg_sumAbsDiv[o];
      wg_maxSpeed[lidx] = max(wg_maxSpeed[lidx], wg_maxSpeed[o]);
      wg_sumKE[lidx] += wg_sumKE[o];
      wg_sumEnst[lidx] += wg_sumEnst[o];
      wg_fluid[lidx] += wg_fluid[o];
      wg_nan[lidx] += wg_nan[o];
    }
    workgroupBarrier();
    stride >>= 1u;
  }

  if (lidx == 0u) {
    let widx = wid.y * nwg.x + wid.x;
    partials[widx] = MetricBlock(
      wg_maxDiv[0],
      wg_sumAbsDiv[0],
      wg_maxSpeed[0],
      wg_sumKE[0],
      wg_sumEnst[0],
      wg_fluid[0],
      wg_nan[0],
      0.0,
    );
  }
}

// Pass 2: finalize partials into partials[0] (1 workgroup of 64 threads)
// Bindings: 0 (params), 7 (partials)
@compute @workgroup_size(64)
fn finalize_metrics(@builtin(local_invocation_id) lid: vec3<u32>) {
  var mDiv = 0.0;
  var sDiv = 0.0;
  var mSpd = 0.0;
  var sKE = 0.0;
  var sEnst = 0.0;
  var fCell = 0.0;
  var bad = 0.0;

  var i = lid.x;
  while (i < params.numGroups) {
    let b = partials[i];
    mDiv = max(mDiv, b.maxDiv);
    sDiv += b.sumAbsDiv;
    mSpd = max(mSpd, b.maxSpeed);
    sKE += b.sumKE;
    sEnst += b.sumEnstrophy;
    fCell += b.fluidCells;
    bad += b.nanCount;
    i += 64u;
  }

  wg_maxDiv[lid.x] = mDiv;
  wg_sumAbsDiv[lid.x] = sDiv;
  wg_maxSpeed[lid.x] = mSpd;
  wg_sumKE[lid.x] = sKE;
  wg_sumEnst[lid.x] = sEnst;
  wg_fluid[lid.x] = fCell;
  wg_nan[lid.x] = bad;
  workgroupBarrier();

  var stride = 32u;
  while (stride > 0u) {
    if (lid.x < stride) {
      let o = lid.x + stride;
      wg_maxDiv[lid.x] = max(wg_maxDiv[lid.x], wg_maxDiv[o]);
      wg_sumAbsDiv[lid.x] += wg_sumAbsDiv[o];
      wg_maxSpeed[lid.x] = max(wg_maxSpeed[lid.x], wg_maxSpeed[o]);
      wg_sumKE[lid.x] += wg_sumKE[o];
      wg_sumEnst[lid.x] += wg_sumEnst[o];
      wg_fluid[lid.x] += wg_fluid[o];
      wg_nan[lid.x] += wg_nan[o];
    }
    workgroupBarrier();
    stride >>= 1u;
  }

  if (lid.x == 0u) {
    partials[0] = MetricBlock(
      wg_maxDiv[0],
      wg_sumAbsDiv[0],
      wg_maxSpeed[0],
      wg_sumKE[0],
      wg_sumEnst[0],
      wg_fluid[0],
      wg_nan[0],
      0.0,
    );
  }
}
