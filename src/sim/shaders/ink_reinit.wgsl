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
  inkNanCount: u32,      // IEEE-754 exponent >= 190u count across ink h0..h7, psi, phi
  hasDirty: u32,         // 1u when at least one tile exceeded reinitThreshold this step
  totalVolBits: u32,     // bitcast<f32> tray-integrated total ink volume (1/M^2) * sum h_k
  occupiedMask: u32,     // bit k (0..7) = 1 iff any ink cell holds thickness h_k > 1e-4
};

const INFLOW_EPOCH_BIT: u32 = 0x80000000u;
const SOLID_EPOCH_BIT: u32 = 0x40000000u;

@group(0) @binding(0) var<uniform> params: InkReinitParams;
@group(0) @binding(1) var<storage, read_write> phiBase: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> psi: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read_write> phi: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read_write> cellEpoch: array<u32>;
@group(0) @binding(5) var<storage, read_write> tileDist: array<vec2<f32>>; // .x = maxDist, .y = tileVolSum
@group(0) @binding(6) var<storage, read_write> tileReinit: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read_write> mapStats: MapStats;
@group(0) @binding(8) var<storage, read> dyeCur: array<vec4<f32>>;       // packed 2*M*M (h03, h47)
@group(0) @binding(9) var<storage, read_write> dyeInit: array<vec4<f32>>; // packed 2*M*M (h03, h47)
@group(0) @binding(10) var<storage, read_write> tileEpoch: array<u32>;

var<workgroup> wg_maxErr: array<f32, 256>;
var<workgroup> wg_vol: array<f32, 256>;
var<workgroup> wg_nan: array<u32, 256>;
var<workgroup> wg_occ: array<u32, 256>;
var<workgroup> wg_dirtyTiles: array<u32, 256>;
var<workgroup> wg_incomplete: array<u32, 256>;

fn is_bad(val: f32) -> bool {
  return ((bitcast<u32>(val) >> 23u) & 0xffu) >= 190u;
}

fn is_bad_vec4(v: vec4<f32>) -> bool {
  return is_bad(v.x) || is_bad(v.y) || is_bad(v.z) || is_bad(v.w);
}

fn ink_occ_mask(h0: vec4<f32>, h1: vec4<f32>) -> u32 {
  let eps = 1e-4;
  var mask = 0u;
  mask |= select(0u, 1u, h0.x > eps);
  mask |= select(0u, 2u, h0.y > eps);
  mask |= select(0u, 4u, h0.z > eps);
  mask |= select(0u, 8u, h0.w > eps);
  mask |= select(0u, 16u, h1.x > eps);
  mask |= select(0u, 32u, h1.y > eps);
  mask |= select(0u, 64u, h1.z > eps);
  mask |= select(0u, 128u, h1.w > eps);
  return mask;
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

fn tile_of_tray(p: vec2<f32>) -> u32 {
  let tps = params.tilesPerSide;
  let tpsf = f32(tps);
  let u = select(clamp(p.x, 0.0, 1.0 - 1e-6), wrap_f(p.x, 1.0), params.bcX == 0u);
  let v = select(clamp(p.y, 0.0, 1.0 - 1e-6), wrap_f(p.y, 1.0), params.bcY == 0u);
  let tx = min(u32(floor(u * tpsf)), tps - 1u);
  let ty = min(u32(floor(v * tpsf)), tps - 1u);
  return ty * tps + tx;
}

// Pass 1: Per-tile (16x16) max Eulerian round-trip error ||d_psi(x) + d_phi(x + d_psi(x))|| * simRes,
// total ink thickness volume sum, and 8-channel ink/map NaN count.
// Bindings: 0, 1 (phiBase), 2 (psi), 3 (phi), 4 (cellEpoch), 5 (tileDist), 6 (tileReinit), 8 (dyeCur), 10 (tileEpoch) (8 storage buffers)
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
  let tps = params.tilesPerSide;

  var errCells = 0.0;
  var volCell = 0.0;
  var bad = 0u;
  var occ = 0u;

  if (i < m && j < m) {
    let cid = j * m + i;
    let dPsi = psi[cid];
    let dPhiSelf = phi[cid];
    let dPhiBaseSelf = phiBase[cid];
    let h0 = dyeCur[cid * 2u];
    let h1 = dyeCur[cid * 2u + 1u];

    if (
      is_bad(dPsi.x) || is_bad(dPsi.y) ||
      is_bad(dPhiSelf.x) || is_bad(dPhiSelf.y) ||
      is_bad(dPhiBaseSelf.x) || is_bad(dPhiBaseSelf.y) ||
      is_bad_vec4(h0) || is_bad_vec4(h1)
    ) {
      bad = 1u;
    } else {
      let ep = cellEpoch[cid];
      volCell = dot(max(h0, vec4<f32>(0.0)), vec4<f32>(1.0)) + dot(max(h1, vec4<f32>(0.0)), vec4<f32>(1.0));
      occ = ink_occ_mask(h0, h1);
      if ((ep & (INFLOW_EPOCH_BIT | SOLID_EPOCH_BIT)) == 0u) {
        if (dPsi.x == 0.0 && dPsi.y == 0.0) {
          let myTile = wid.y * tps + wid.x;
          if (ep == 0u) {
            errCells = length(dPhiBaseSelf) * f32(params.simRes);
          } else if (tileEpoch[myTile] == ep) {
            errCells = length(dPhiSelf) * f32(params.simRes);
          }
        } else {
          let pos = vec2<f32>((f32(i) + 0.5) / mf, (f32(j) + 0.5) / mf);
          let src = pos + dPsi;
          let outOfInflow =
            (params.bcX == 2u && (src.x < 0.0 || src.x >= 1.0)) ||
            (params.bcY == 2u && (src.y < 0.0 || src.y >= 1.0));
          if (!outOfInflow) {
            let perX = params.bcX == 0u;
            let perY = params.bcY == 0u;
            let fx = select(clamp(src.x * mf - 0.5, 0.0, mf - 1.0), wrap_f(src.x * mf - 0.5, mf), perX);
            let fy = select(clamp(src.y * mf - 0.5, 0.0, mf - 1.0), wrap_f(src.y * mf - 0.5, mf), perY);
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

            let fluid00 = (cellEpoch[id00] & SOLID_EPOCH_BIT) == 0u;
            let fluid10 = (cellEpoch[id10] & SOLID_EPOCH_BIT) == 0u;
            let fluid01 = (cellEpoch[id01] & SOLID_EPOCH_BIT) == 0u;
            let fluid11 = (cellEpoch[id11] & SOLID_EPOCH_BIT) == 0u;

            if (ep == 0u) {
              let w00 = select(0.0, (1.0 - tx) * (1.0 - ty), fluid00);
              let w10 = select(0.0, tx * (1.0 - ty), fluid10);
              let w01 = select(0.0, (1.0 - tx) * ty, fluid01);
              let w11 = select(0.0, tx * ty, fluid11);
              let wSum = w00 + w10 + w01 + w11;
              if (wSum > 1e-6) {
                let dPhiSrc = (
                  w00 * phiBase[id00] +
                  w10 * phiBase[id10] +
                  w01 * phiBase[id01] +
                  w11 * phiBase[id11]
                ) / wSum;
                errCells = length(dPsi + dPhiSrc) * f32(params.simRes);
              }
            } else {
              let t00 = (iy0 >> 4u) * tps + (ix0 >> 4u);
              let t10 = (iy0 >> 4u) * tps + (ix1 >> 4u);
              let t01 = (iy1 >> 4u) * tps + (ix0 >> 4u);
              let t11 = (iy1 >> 4u) * tps + (ix1 >> 4u);
              let match00 = !fluid00 || tileEpoch[t00] == ep;
              let match10 = !fluid10 || tileEpoch[t10] == ep;
              let match01 = !fluid01 || tileEpoch[t01] == ep;
              let match11 = !fluid11 || tileEpoch[t11] == ep;
              if (match00 && match10 && match01 && match11) {
                let w00 = select(0.0, (1.0 - tx) * (1.0 - ty), fluid00);
                let w10 = select(0.0, tx * (1.0 - ty), fluid10);
                let w01 = select(0.0, (1.0 - tx) * ty, fluid01);
                let w11 = select(0.0, tx * ty, fluid11);
                let wSum = w00 + w10 + w01 + w11;
                if (wSum > 1e-6) {
                  let dPhiSrc = (
                    w00 * phi[id00] +
                    w10 * phi[id10] +
                    w01 * phi[id01] +
                    w11 * phi[id11]
                  ) / wSum;
                  errCells = length(dPsi + dPhiSrc) * f32(params.simRes);
                }
              }
            }
          }
        }
      }
    }
  }

  wg_maxErr[lidx] = errCells;
  wg_vol[lidx] = volCell;
  wg_nan[lidx] = bad;
  wg_occ[lidx] = occ;
  workgroupBarrier();

  var stride = 128u;
  while (stride > 0u) {
    if (lidx < stride) {
      wg_maxErr[lidx] = max(wg_maxErr[lidx], wg_maxErr[lidx + stride]);
      wg_vol[lidx] += wg_vol[lidx + stride];
      wg_nan[lidx] += wg_nan[lidx + stride];
      wg_occ[lidx] |= wg_occ[lidx + stride];
    }
    workgroupBarrier();
    stride >>= 1u;
  }

  if (lidx == 0u) {
    let tileId = wid.y * tps + wid.x;
    let maxE = wg_maxErr[0];
    tileDist[tileId] = vec2<f32>(maxE, wg_vol[0]);
    let hardDirty = select(0u, 1u, maxE > params.reinitThreshold);
    let softDirty = select(0u, 8u, maxE > params.reinitThreshold * 0.5);
    atomicStore(&tileReinit[tileId], hardDirty | softDirty | (wg_nan[0] << 8u) | (wg_occ[0] << 24u));
  }
}

// Pass 1b (localReinit only): Single-workgroup check whether ANY tile crossed reinitThreshold (bit 0).
// Bindings: 0, 6 (tileReinit), 7 (mapStats) (2 storage buffers)
@compute @workgroup_size(256)
fn seed_hysteresis_tiles(@builtin(local_invocation_id) lid: vec3<u32>) {
  let idx = lid.x;
  let numTiles = params.numTiles;
  var anyHard = 0u;
  var t = idx;
  while (t < numTiles) {
    anyHard |= (atomicLoad(&tileReinit[t]) & 1u);
    t += 256u;
  }
  wg_incomplete[idx] = anyHard;
  workgroupBarrier();

  var stride = 128u;
  while (stride > 0u) {
    if (idx < stride) {
      wg_incomplete[idx] |= wg_incomplete[idx + stride];
    }
    workgroupBarrier();
    stride >>= 1u;
  }

  let triggered = wg_incomplete[0];
  if (idx == 0u) {
    mapStats.hasDirty = triggered;
  }
  if (triggered == 0u) {
    return;
  }

  t = idx;
  while (t < numTiles) {
    let packed = atomicLoad(&tileReinit[t]);
    if ((packed & 8u) != 0u) {
      atomicOr(&tileReinit[t], 1u);
    }
    t += 256u;
  }
}

// Pass 2: Race-free alternating-bit propagation across mutable local-epoch (epoch > 0) dependencies.
// Bindings: 0, 2 (psi), 3 (phi), 4 (cellEpoch), 6 (tileReinit), 7 (mapStats), 10 (tileEpoch) (6 storage buffers)
@compute @workgroup_size(16, 16)
fn propagate_tile_reinit(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(workgroup_id) wid: vec3<u32>,
) {
  if (mapStats.hasDirty == 0u) { return; }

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

  if (lid.x == 0u && lid.y == 0u && myDirty) {
    atomicOr(&tileReinit[myTile], writeMask);
  }

  let cid = j * m + i;
  let ep = cellEpoch[cid];
  let mf = f32(m);
  let pos = vec2<f32>((f32(i) + 0.5) / mf, (f32(j) + 0.5) / mf);

  if (!myDirty) {
    if (ep != 0u && (ep & (INFLOW_EPOCH_BIT | SOLID_EPOCH_BIT)) == 0u) {
      let srcTile = tile_of_tray(pos + psi[cid]);
      if (tileEpoch[srcTile] == ep && (atomicLoad(&tileReinit[srcTile]) & readMask) != 0u) {
        atomicOr(&tileReinit[myTile], markBits);
      }
    }
  } else if (!isVerify) {
    let myTileEp = tileEpoch[myTile];
    if (myTileEp != 0u && (ep & SOLID_EPOCH_BIT) == 0u) {
      let fwd = pos + phi[cid];
      let outOfInflow =
        (params.bcX == 2u && (fwd.x < 0.0 || fwd.x >= 1.0)) ||
        (params.bcY == 2u && (fwd.y < 0.0 || fwd.y >= 1.0));
      if (!outOfInflow) {
        let uFwd = select(clamp(fwd.x, 0.0, 1.0 - 1e-6), wrap_f(fwd.x, 1.0), params.bcX == 0u);
        let vFwd = select(clamp(fwd.y, 0.0, 1.0 - 1e-6), wrap_f(fwd.y, 1.0), params.bcY == 0u);
        let fi = min(u32(floor(uFwd * mf)), m - 1u);
        let fj = min(u32(floor(vFwd * mf)), m - 1u);
        if (cellEpoch[fj * m + fi] == myTileEp) {
          let dstTile = (fj >> 4u) * params.tilesPerSide + (fi >> 4u);
          if ((atomicLoad(&tileReinit[dstTile]) & readMask) == 0u) {
            atomicOr(&tileReinit[dstTile], writeMask);
          }
        }
      }
    }
  }
}

// Pass 3: Single-workgroup reduction over all tiles -> updates mapStats (incl. totalInkVolume).
// flags == 0u: full LFM reinit decision + stats update
// flags == 1u: NaN + totalInkVolume refresh (preserves maxDistBits & reinitCount)
// flags == 2u: Semi-Lagrangian finalize (updates inkNanCount + totalInkVolume; zeroes distortion/reinit flags)
// Bindings: 0, 5 (tileDist), 6 (tileReinit), 7 (mapStats) (3 storage buffers)
@compute @workgroup_size(256)
fn finalize_tile_reinit(@builtin(local_invocation_id) lid: vec3<u32>) {
  let idx = lid.x;
  let numTiles = params.numTiles;
  var maxE = 0.0;
  var volSum = 0.0;
  var dirtySum = 0u;
  var incompleteSum = 0u;
  var nanSum = 0u;
  var occMask = 0u;

  var t = idx;
  while (t < numTiles) {
    let ts = tileDist[t];
    maxE = max(maxE, ts.x);
    volSum += ts.y;
    let packed = atomicLoad(&tileReinit[t]);
    dirtySum += (packed & 1u);
    incompleteSum += ((packed >> 2u) & 1u);
    nanSum += ((packed >> 8u) & 0x1ffu);
    occMask |= (packed >> 24u);
    t += 256u;
  }

  wg_maxErr[idx] = maxE;
  wg_vol[idx] = volSum;
  wg_dirtyTiles[idx] = dirtySum;
  wg_incomplete[idx] = select(0u, 1u, incompleteSum > 0u);
  wg_nan[idx] = nanSum;
  wg_occ[idx] = occMask;
  workgroupBarrier();

  var stride = 128u;
  while (stride > 0u) {
    if (idx < stride) {
      wg_maxErr[idx] = max(wg_maxErr[idx], wg_maxErr[idx + stride]);
      wg_vol[idx] += wg_vol[idx + stride];
      wg_dirtyTiles[idx] += wg_dirtyTiles[idx + stride];
      wg_incomplete[idx] |= wg_incomplete[idx + stride];
      wg_nan[idx] += wg_nan[idx + stride];
      wg_occ[idx] |= wg_occ[idx + stride];
    }
    workgroupBarrier();
    stride >>= 1u;
  }

  if (idx == 0u) {
    let totalCells = f32(params.inkRes) * f32(params.inkRes);
    let totalVol = wg_vol[0] / max(totalCells, 1.0);
    mapStats.inkNanCount = wg_nan[0];
    mapStats.totalVolBits = bitcast<u32>(totalVol);
    mapStats.occupiedMask = wg_occ[0];
    if (params.flags == 1u) {
      return;
    }
    if (params.flags == 2u) {
      mapStats.maxDistBits = 0u;
      mapStats.forceGlobal = 0u;
      mapStats.hasDirty = 0u;
      mapStats.lastReinitTiles = 0u;
      return;
    }
    let totalDirty = wg_dirtyTiles[0];
    let closureIncomplete = wg_incomplete[0] != 0u;
    let forceGlob = select(
      0u,
      1u,
      totalDirty > 0u && (params.localReinit == 0u || closureIncomplete || totalDirty * 2u >= numTiles),
    );
    mapStats.maxDistBits = bitcast<u32>(wg_maxErr[0]);
    mapStats.forceGlobal = forceGlob;
    mapStats.hasDirty = select(0u, 1u, totalDirty > 0u);
    if (totalDirty > 0u) {
      mapStats.reinitCount += 1u;
      mapStats.lastReinitTiles = select(totalDirty, numTiles, forceGlob != 0u);
    }
  }
}

// Pass 4: Apply adaptive tile or global reinitialization (bakes 8-channel inkCur -> inkInit, resets psi/phi = 0).
// Bindings: 0, 2 (psi), 3 (phi), 4 (cellEpoch), 6 (tileReinit), 7 (mapStats), 8 (dyeCur), 9 (dyeInit), 10 (tileEpoch) (8 storage buffers)
@compute @workgroup_size(16, 16)
fn apply_tile_reinit(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(workgroup_id) wid: vec3<u32>,
) {
  if (mapStats.hasDirty == 0u) { return; }

  let m = params.inkRes;
  let i = gid.x;
  let j = gid.y;
  if (i >= m || j >= m) { return; }

  let isGlobal = mapStats.forceGlobal != 0u;
  let tileId = wid.y * params.tilesPerSide + wid.x;
  let shouldReinit = isGlobal || ((atomicLoad(&tileReinit[tileId]) & 1u) != 0u);
  if (!shouldReinit) {
    return;
  }

  let targetEpoch = select(params.nextEpoch, 0u, isGlobal);
  if (lid.x == 0u && lid.y == 0u) {
    tileEpoch[tileId] = targetEpoch;
  }
  let cid = j * m + i;
  if ((cellEpoch[cid] & SOLID_EPOCH_BIT) != 0u) {
    psi[cid] = vec2<f32>(0.0, 0.0);
    phi[cid] = vec2<f32>(0.0, 0.0);
    return;
  }
  let b = cid * 2u;
  dyeInit[b] = dyeCur[b];
  dyeInit[b + 1u] = dyeCur[b + 1u];
  psi[cid] = vec2<f32>(0.0, 0.0);
  phi[cid] = vec2<f32>(0.0, 0.0);
  cellEpoch[cid] = targetEpoch;
}

// Pass 4b: When forceGlobal != 0, refresh immutable epoch-0 inkBase (aliased at slot 9) and reset phiBase (slot 1).
// Bindings: 0, 1 (phiBase), 7 (mapStats), 8 (dyeCur), 9 (dyeBase bound at dyeInit slot) (4 storage buffers)
@compute @workgroup_size(16, 16)
fn sync_global_dye_base(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (mapStats.forceGlobal == 0u) { return; }
  let m = params.inkRes;
  if (gid.x >= m || gid.y >= m) { return; }
  let cid = gid.y * m + gid.x;
  let b = cid * 2u;
  dyeInit[b] = dyeCur[b];
  dyeInit[b + 1u] = dyeCur[b + 1u];
  phiBase[cid] = vec2<f32>(0.0, 0.0);
}

// Standalone ink-only NaN, totalInkVolume & occupiedMask scan for Semi-Lagrangian mode or out-of-step metrics/drop refresh.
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
  var occ = 0u;
  var volCell = 0.0;
  if (i < m && j < m) {
    let b = (j * m + i) * 2u;
    let h0 = dyeCur[b];
    let h1 = dyeCur[b + 1u];
    if (is_bad_vec4(h0) || is_bad_vec4(h1)) {
      bad = 1u;
    } else {
      volCell = dot(max(h0, vec4<f32>(0.0)), vec4<f32>(1.0)) + dot(max(h1, vec4<f32>(0.0)), vec4<f32>(1.0));
      occ = ink_occ_mask(h0, h1);
    }
  }
  wg_vol[lidx] = volCell;
  wg_nan[lidx] = bad;
  wg_occ[lidx] = occ;
  workgroupBarrier();

  var stride = 128u;
  while (stride > 0u) {
    if (lidx < stride) {
      wg_vol[lidx] += wg_vol[lidx + stride];
      wg_nan[lidx] += wg_nan[lidx + stride];
      wg_occ[lidx] |= wg_occ[lidx + stride];
    }
    workgroupBarrier();
    stride >>= 1u;
  }

  if (lidx == 0u) {
    let tileId = wid.y * params.tilesPerSide + wid.x;
    tileDist[tileId] = vec2<f32>(0.0, wg_vol[0]);
    atomicStore(&tileReinit[tileId], (wg_nan[0] << 8u) | (wg_occ[0] << 24u));
  }
}
