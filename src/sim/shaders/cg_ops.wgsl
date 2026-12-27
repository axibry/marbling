struct CgParams {
  count: u32,
  mode: u32,
  pad0: u32,
  pad1: u32,
};

@group(0) @binding(0) var<uniform> params: CgParams;
@group(0) @binding(1) var<storage, read> vecA: array<f32>;
@group(0) @binding(2) var<storage, read> vecB: array<f32>;
@group(0) @binding(3) var<storage, read_write> outBuf: array<f32>;

var<workgroup> wg_dot: array<f32, 256>;

// Partial dot product: outBuf[wid] = sum(vecA * vecB)
// Using workgroup_size(256) keeps dispatch count <= 16,384 even on 2048x2048 (WebGPU limit: 65,535).
// Bindings: 0 (params), 1 (vecA), 2 (vecB), 3 (partialOut)
@compute @workgroup_size(256)
fn cg_dot_reduce(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(workgroup_id) wid: vec3<u32>,
) {
  let i = gid.x;
  var val = 0.0;
  if (i < params.count) {
    val = vecA[i] * vecB[i];
  }
  wg_dot[lid.x] = val;
  workgroupBarrier();

  var stride = 128u;
  while (stride > 0u) {
    if (lid.x < stride) {
      wg_dot[lid.x] += wg_dot[lid.x + stride];
    }
    workgroupBarrier();
    stride >>= 1u;
  }

  if (lid.x == 0u) {
    outBuf[wid.x] = wg_dot[0];
  }
}

// Finalize partial dot product into scalars [rho, rhoOld, sigma, alpha, beta, rho0]
// Bindings: 0 (params), 1 (vecA = partial), 3 (outBuf = scalars)
@compute @workgroup_size(256)
fn cg_finalize_dot(@builtin(local_invocation_id) lid: vec3<u32>) {
  var acc = 0.0;
  var i = lid.x;
  while (i < params.count) {
    acc += vecA[i];
    i += 256u;
  }
  wg_dot[lid.x] = acc;
  workgroupBarrier();

  var stride = 128u;
  while (stride > 0u) {
    if (lid.x < stride) {
      wg_dot[lid.x] += wg_dot[lid.x + stride];
    }
    workgroupBarrier();
    stride >>= 1u;
  }

  if (lid.x == 0u) {
    let total = wg_dot[0];
    if (params.mode == 0u) {
      outBuf[0] = total; // rho
      outBuf[1] = total; // rhoOld
      outBuf[2] = 0.0;   // sigma
      outBuf[3] = 0.0;   // alpha
      outBuf[4] = 0.0;   // beta
      outBuf[5] = max(total, 0.0); // rho0 (initial preconditioned residual norm^2)
    } else if (params.mode == 1u) {
      let rho = outBuf[0];
      let rho0 = outBuf[5];
      let converged = (rho <= 1e-15) || (rho <= rho0 * 1e-12);
      outBuf[2] = total;
      if (!converged && total > 1e-15) {
        outBuf[3] = rho / total;
      } else {
        outBuf[3] = 0.0;
      }
    } else {
      let rhoOld = outBuf[0];
      let rho0 = outBuf[5];
      outBuf[1] = rhoOld;
      outBuf[0] = total;
      let converged = (total <= 1e-15) || (total <= rho0 * 1e-12) || (rhoOld <= 1e-15);
      if (!converged && total > 0.0) {
        outBuf[4] = clamp(total / rhoOld, 0.0, 10.0);
      } else {
        outBuf[4] = 0.0;
      }
    }
  }
}

// outBuf (x) += scalars[3] * vecA (p)
// Bindings: 0 (params), 1 (vecA = p), 2 (vecB = scalars), 3 (outBuf = x)
@compute @workgroup_size(256)
fn cg_axpy_x(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.count) { return; }
  outBuf[i] += vecB[3] * vecA[i];
}

// outBuf (r) -= scalars[3] * vecA (Ap)
// Bindings: 0 (params), 1 (vecA = Ap), 2 (vecB = scalars), 3 (outBuf = r)
@compute @workgroup_size(256)
fn cg_axpy_r(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.count) { return; }
  outBuf[i] -= vecB[3] * vecA[i];
}

// outBuf (p) = vecA (z) + scalars[4] * outBuf (p)
// Bindings: 0 (params), 1 (vecA = z), 2 (vecB = scalars), 3 (outBuf = p)
@compute @workgroup_size(256)
fn cg_update_p(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.count) { return; }
  outBuf[i] = vecA[i] + vecB[4] * outBuf[i];
}
