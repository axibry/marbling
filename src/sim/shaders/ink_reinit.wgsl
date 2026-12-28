// GPU parallel distortion reduction & adaptive per-tile / global ink flow-map reinitialization
// References:
// - Qu et al. (SIGGRAPH 2019), "BiMocq2": max ||psi(phi(x)) - x|| distortion metric
// - Narita & Ando (SCA 2022), "Tiled Characteristic Maps": per-tile local reinitialization

struct InkReinitParams {
  simRes: u32,
  inkRes: u32,
  bcX: u32,
  bcY: u32,
  tilesPerSide: u32,
  localReinit: u32,
  nextEpoch: u32,
  numTiles: u32,
  reinitThreshold: f32,
  flags: u32,
  pad1: u32,
  pad2: u32,
};

struct MapStats {
  maxDistBits: u32,      // bitcast<f32> max round-trip distortion in sim-grid cells
  reinitCount: u32,      // cumulative reinit events (tile or global) since preset load
  lastReinitTiles: u32,  // how many tiles reinitialized on most recent reinit
  forceGlobal: u32,      // 1u when global reinit should run this step
  inkNanCount: u32,      // IEEE-754 exponent >= 190u count across ink dye/psi/phi
  pad0: u32,
  pad1: u32,
  pad2: u32,
};

const INFLOW_EPOCH_BIT: u32 = 0x80000000u;

@group(0) @binding(0) var<uniform> params: InkReinitParams;
@group(0) @binding(1) var<storage, read> solid: array<f32>;
@group(0) @binding(2) var<storage, read_write> psi: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read_write> phi: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read_write> cellEpoch: array<u32>;
@group(0) @binding(5) var<storage, read_write> tileDist: array<f32>;
@group(0) @binding(6) var<storage, read_write> tileReinit: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read_write> mapStats: MapStats;
@group(0) @binding(8) var<storage, read> dyeCur: array<vec4<f32>>;
@group(0) @binding(9) var<storage, read_write> dyeInit: array<vec4<f32>>;
@group(0) @binding(10) var<storage, read_write> tileEpoch: array<u32>;

var<workgroup> wg_maxErr: array<f32, 256>;
var<workgroup> wg_nan: array<u32, 256>;
var<workgroup> wg_dirtyTiles: array<u32, 256>;

fn is_bad(val: f32) -> bool {
  return ((bitcast<u32>(val) >> 23u) & 0xffu) >= 190u;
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

fn is_solid_tray(u: f32, v: f32) -> bool {
  let n = params.simRes;
  let nf = f32(n);
  let gx = select(clamp(u * nf, 0.0, nf - 1e-4), wrap_f(u * nf, nf), params.bcX == 0u);
  let gy = select(clamp(v * nf, 0.0, nf - 1e-4), wrap_f(v * nf, nf), params.bcY == 0u);
  let cx = min(u32(max(floor(gx), 0.0)), n - 1u);
  let cy = min(u32(max(floor(gy), 0.0)), n - 1u);
  return solid[cy * n + cx] > 0.5;
}

fn tile_of_tray(p: vec2<f32>) -> u32 {
  let tps = params.tilesPerSide;
  let tpsf = f32(tps);
  let u = select(clamp(p.x, 0.0, 1.0 - 1e-6), wrap_f(p.x, 1.0), params.bcX == 0u);
  let v = select(clamp(p.y, 0.0, 1.0 - 1e-6), wrap_f(p.y, 1.0), params.bcY == 0u);
  let tx = min(u32(floor(u * tpsf)), tps - 1u);
  let ty = min(u32(floor(v * tpsf)), tps - 1u);
  return ty * tps + tx;
}

// Pass 1: Per-tile (16x16) max round-trip error ||d_phi(x) + d_psi(x + d_phi(x))|| * simRes + ink NaN count.
// Bindings: 0, 1 (solid), 2 (psi), 3 (phi), 4 (cellEpoch), 5 (tileDist), 6 (tileReinit), 8 (dyeCur), 10 (tileEpoch) (8 storage buffers)
@compute @workgroup_size(16, 16)
fn measure_tile_distortion(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(workgroup_id) wid: vec3<u32>,
) {
  let m = params.inkRes;
  let mf = f32(m);
  let i = gid.x;
  let j = gid.y;
  let lidx = lid.y * 16u + lid.x;
  let myTile = wid.y * params.tilesPerSide + wid.x;
  let myTileEp = tileEpoch[myTile];

  var errCells = 0.0;
  var bad = 0u;

  if (i < m && j < m) {
    let cid = j * m + i;
    let dPsiSelf = psi[cid];
    let dPhi = phi[cid];
    let dc = dyeCur[cid];

    if (
      is_bad(dPsiSelf.x) || is_bad(dPsiSelf.y) ||
      is_bad(dPhi.x) || is_bad(dPhi.y) ||
      is_bad(dc.r) || is_bad(dc.g) || is_bad(dc.b) || is_bad(dc.a)
    ) {
      bad = 1u;
    } else {
      let pos = vec2<f32>((f32(i) + 0.5) / mf, (f32(j) + 0.5) / mf);
      if (!is_solid_tray(pos.x, pos.y)) {
        let fwd = pos + dPhi;
        let outOfInflow =
          (params.bcX == 2u && (fwd.x < 0.0 || fwd.x >= 1.0)) ||
          (params.bcY == 2u && (fwd.y < 0.0 || fwd.y >= 1.0));
        if (!outOfInflow) {
          let perX = params.bcX == 0u;
          let perY = params.bcY == 0u;
          let fx = select(clamp(fwd.x * mf - 0.5, 0.0, mf - 1.0), wrap_f(fwd.x * mf - 0.5, mf), perX);
          let fy = select(clamp(fwd.y * mf - 0.5, 0.0, mf - 1.0), wrap_f(fwd.y * mf - 0.5, mf), perY);
          let i0 = i32(select(min(floor(fx), mf - 2.0), floor(fx), perX));
          let j0 = i32(select(min(floor(fy), mf - 2.0), floor(fy), perY));
          let tx = fx - f32(i0);
          let ty = fy - f32(j0);

          let ix0 = resolve_i(i0, m, perX);
          let ix1 = resolve_i(i0 + 1, m, perX);
          let iy0 = resolve_i(j0, m, perY);
          let iy1 = resolve_i(j0 + 1, m, perY);

          let id00 = iy0 * m + ix0;
          let id10 = iy0 * m + ix1;
          let id01 = iy1 * m + ix0;
          let id11 = iy1 * m + ix1;

          // phi[cid] tracks forward from myTileEp; psi[fwd] is its inverse iff all 4 corners share myTileEp
          if (
            cellEpoch[id00] == myTileEp &&
            cellEpoch[id10] == myTileEp &&
            cellEpoch[id01] == myTileEp &&
            cellEpoch[id11] == myTileEp
          ) {
            let a = mix(psi[id00], psi[id10], tx);
            let b = mix(psi[id01], psi[id11], tx);
            let dPsiFwd = mix(a, b, ty);
            let roundTrip = dPhi + dPsiFwd;
            errCells = length(roundTrip) * f32(params.simRes);
          }
        }
      }
    }
  }

  wg_maxErr[lidx] = errCells;
  wg_nan[lidx] = bad;
  workgroupBarrier();

  var stride = 128u;
  while (stride > 0u) {
    if (lidx < stride) {
      wg_maxErr[lidx] = max(wg_maxErr[lidx], wg_maxErr[lidx + stride]);
      wg_nan[lidx] += wg_nan[lidx + stride];
    }
    workgroupBarrier();
    stride >>= 1u;
  }

  if (lidx == 0u) {
    let tileId = wid.y * params.tilesPerSide + wid.x;
    let maxE = wg_maxErr[0];
    tileDist[tileId] = maxE;
    let dirty = select(0u, 1u, maxE > params.reinitThreshold);
    // Bit 0 = dirty set A, bit 1 = dirty set B, bit 2 = closure-incomplete, bits 8..31 = tile NaN count
    atomicStore(&tileReinit[tileId], dirty | (wg_nan[0] << 8u));
  }
}

// Pass 2 (run alternating passes: flags=0 (A->B), flags=1 (B->A), flags=0 (A->B), flags=3 (verify B->A)):
// Propagates tile dirty bit across psi (including 4x4 Catmull-Rom 2-px halo) and phi references.
// Alternating bit 0 and bit 1 ensures no workgroup ever reads a bit written by another workgroup
// in the same dispatch (100% deterministic & mirror-symmetric across GPU schedules).
// Bindings: 0, 2 (psi), 3 (phi), 4 (cellEpoch), 6 (tileReinit) (4 storage buffers)
@compute @workgroup_size(16, 16)
fn propagate_tile_reinit(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(workgroup_id) wid: vec3<u32>,
) {
  let m = params.inkRes;
  let i = gid.x;
  let j = gid.y;
  if (i >= m || j >= m) { return; }

  let readOdd = (params.flags & 1u) != 0u;
  let isVerify = (params.flags & 2u) != 0u;
  let readMask = select(1u, 2u, readOdd);
  let writeMask = select(2u, 1u, readOdd);
  let markBits = select(writeMask, writeMask | 4u, isVerify);

  let myTile = wid.y * params.tilesPerSide + wid.x;
  let myDirty = (atomicLoad(&tileReinit[myTile]) & readMask) != 0u;

  // Monotonically carry forward existing dirty bit into the alternate bit slot
  if (lid.x == 0u && lid.y == 0u && myDirty) {
    atomicOr(&tileReinit[myTile], writeMask);
  }

  let cid = j * m + i;
  let ep = cellEpoch[cid];
  if ((ep & INFLOW_EPOCH_BIT) != 0u) { return; }

  let mf = f32(m);
  let pos = vec2<f32>((f32(i) + 0.5) / mf, (f32(j) + 0.5) / mf);

  if (!myDirty) {
    let srcTile = tile_of_tray(pos + psi[cid]);
    if ((atomicLoad(&tileReinit[srcTile]) & readMask) != 0u) {
      atomicOr(&tileReinit[myTile], markBits);
    }
  } else if (!isVerify) {
    let fwd = pos + phi[cid];
    let outOfInflow =
      (params.bcX == 2u && (fwd.x < 0.0 || fwd.x >= 1.0)) ||
      (params.bcY == 2u && (fwd.y < 0.0 || fwd.y >= 1.0));
    if (!outOfInflow) {
      let dstTile = tile_of_tray(fwd);
      if ((atomicLoad(&tileReinit[dstTile]) & readMask) == 0u) {
        atomicOr(&tileReinit[dstTile], writeMask);
      }
    }
  }
}

// Pass 3: Single-workgroup reduction over all tiles -> updates mapStats & decides local vs global reinit.
// flags == 0u: full LFM reinit decision + stats update (reads final dirty bit 0, incomplete bit 2, NaN bits 8..31)
// flags == 1u: NaN-only refresh (updates inkNanCount only; preserves maxDistBits & reinitCount)
// flags == 2u: Semi-Lagrangian finalize (updates inkNanCount and zeroes maxDistBits & forceGlobal)
// Bindings: 0, 5 (tileDist), 6 (tileReinit), 7 (mapStats) (3 storage buffers)
@compute @workgroup_size(256)
fn finalize_tile_reinit(@builtin(local_invocation_id) lid: vec3<u32>) {
  let idx = lid.x;
  let numTiles = params.numTiles;
  var maxE = 0.0;
  var dirtySum = 0u;
  var incompleteSum = 0u;
  var nanSum = 0u;

  var t = idx;
  while (t < numTiles) {
    maxE = max(maxE, tileDist[t]);
    let packed = atomicLoad(&tileReinit[t]);
    dirtySum += (packed & 1u);
    incompleteSum += ((packed >> 2u) & 1u);
    nanSum += (packed >> 8u);
    t += 256u;
  }

  wg_maxErr[idx] = maxE;
  // Pack dirtySum (low 16) and incomplete flag (bit 16) into wg_dirtyTiles
  wg_dirtyTiles[idx] = dirtySum | (select(0u, 1u, incompleteSum > 0u) << 16u);
  wg_nan[idx] = nanSum;
  workgroupBarrier();

  var stride = 128u;
  while (stride > 0u) {
    if (idx < stride) {
      wg_maxErr[idx] = max(wg_maxErr[idx], wg_maxErr[idx + stride]);
      let a = wg_dirtyTiles[idx];
      let b = wg_dirtyTiles[idx + stride];
      let dSum = (a & 0xffffu) + (b & 0xffffu);
      let incFlag = (a | b) & 0x10000u;
      wg_dirtyTiles[idx] = dSum | incFlag;
      wg_nan[idx] += wg_nan[idx + stride];
    }
    workgroupBarrier();
    stride >>= 1u;
  }

  if (idx == 0u) {
    mapStats.inkNanCount = wg_nan[0];
    if (params.flags == 1u) {
      return;
    }
    if (params.flags == 2u) {
      mapStats.maxDistBits = 0u;
      mapStats.forceGlobal = 0u;
      return;
    }
    let totalDirty = wg_dirtyTiles[0] & 0xffffu;
    let closureIncomplete = (wg_dirtyTiles[0] & 0x10000u) != 0u;
    let forceGlob = select(
      0u,
      1u,
      totalDirty > 0u && (params.localReinit == 0u || closureIncomplete || totalDirty * 2u >= numTiles),
    );
    mapStats.maxDistBits = bitcast<u32>(wg_maxErr[0]);
    mapStats.forceGlobal = forceGlob;
    if (totalDirty > 0u) {
      mapStats.reinitCount += 1u;
      mapStats.lastReinitTiles = select(totalDirty, numTiles, forceGlob != 0u);
    }
  }
}

// Pass 4: Apply adaptive tile or global reinitialization (bakes dyeCur -> dyeInit, resets psi/phi = 0).
// Bindings: 0, 2 (psi), 3 (phi), 4 (cellEpoch), 6 (tileReinit), 7 (mapStats), 8 (dyeCur), 9 (dyeInit), 10 (tileEpoch) (8 storage buffers)
@compute @workgroup_size(16, 16)
fn apply_tile_reinit(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(workgroup_id) wid: vec3<u32>,
) {
  let m = params.inkRes;
  let i = gid.x;
  let j = gid.y;
  if (i >= m || j >= m) { return; }

  let tileId = wid.y * params.tilesPerSide + wid.x;
  let shouldReinit = (mapStats.forceGlobal != 0u) || ((atomicLoad(&tileReinit[tileId]) & 1u) != 0u);
  if (!shouldReinit) {
    return;
  }

  let cid = j * m + i;
  dyeInit[cid] = dyeCur[cid];
  psi[cid] = vec2<f32>(0.0, 0.0);
  phi[cid] = vec2<f32>(0.0, 0.0);
  cellEpoch[cid] = params.nextEpoch;
  if (lid.x == 0u && lid.y == 0u) {
    tileEpoch[tileId] = params.nextEpoch;
  }
}

// Standalone ink-only NaN check for Semi-Lagrangian mode or out-of-step metrics scan.
// Bindings: 0, 5 (tileDist), 6 (tileReinit), 8 (dyeCur) (3 storage buffers)
@compute @workgroup_size(16, 16)
fn measure_ink_nan_sl(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(workgroup_id) wid: vec3<u32>,
) {
  let m = params.inkRes;
  let i = gid.x;
  let j = gid.y;
  let lidx = lid.y * 16u + lid.x;

  var bad = 0u;
  if (i < m && j < m) {
    let dc = dyeCur[j * m + i];
    if (is_bad(dc.r) || is_bad(dc.g) || is_bad(dc.b) || is_bad(dc.a)) {
      bad = 1u;
    }
  }
  wg_nan[lidx] = bad;
  workgroupBarrier();

  var stride = 128u;
  while (stride > 0u) {
    if (lidx < stride) {
      wg_nan[lidx] += wg_nan[lidx + stride];
    }
    workgroupBarrier();
    stride >>= 1u;
  }

  if (lidx == 0u) {
    let tileId = wid.y * params.tilesPerSide + wid.x;
    tileDist[tileId] = 0.0;
    atomicStore(&tileReinit[tileId], wg_nan[0] << 8u);
  }
}
