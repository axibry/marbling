import type { GpuContext } from '../gpu/context';
import { PingPongBuffer, StorageBuffer } from '../gpu/bufferPool';

export interface MultigridLevel {
  level: number;
  n: number;
  x: StorageBuffer;
  b: StorageBuffer;
  r: StorageBuffer;
  solid: StorageBuffer;
  /** Per-cell right (.x) and top (.y) open-face conductances in [0, 1] for finite-volume coarsening. */
  face: StorageBuffer;
}

/**
 * Allocates all 2D MAC staggered grid storage buffers and the Geometric Multigrid pyramid.
 *
 * MAC layout for N x N cells:
 *   - Cell-centered fields (p, div, rhs, solid, vort): N * N
 *   - Vertical-face u velocity: (N + 1) * N
 *   - Horizontal-face v velocity: N * (N + 1)
 */
export class MacGrid {
  readonly n: number;
  readonly u: PingPongBuffer;
  readonly v: PingPongBuffer;

  readonly p: StorageBuffer;
  readonly div: StorageBuffer;
  readonly rhs: StorageBuffer;
  readonly vort: StorageBuffer;
  readonly solid: StorageBuffer;
  readonly inflowMask: StorageBuffer;
  readonly cellRegion: StorageBuffer;

  // MGPCG scratch vectors at finest level
  readonly cgR: StorageBuffer;
  readonly cgZ: StorageBuffer;
  readonly cgP: StorageBuffer;
  readonly cgAp: StorageBuffer;

  // Multigrid pyramid (level 0 is finest N x N, coarsest is 4 x 4)
  readonly levels: MultigridLevel[];

  constructor(gpu: GpuContext, n: number) {
    if ((n & (n - 1)) !== 0 || n < 16) {
      throw new Error(`MacGrid resolution must be a power of two >= 16, got ${n}`);
    }
    this.n = n;
    const cellCount = n * n;
    const uCount = (n + 1) * n;
    const vCount = n * (n + 1);

    this.u = new PingPongBuffer(gpu, `mac:u:${n}`, uCount, 4);
    this.v = new PingPongBuffer(gpu, `mac:v:${n}`, vCount, 4);

    this.p = new StorageBuffer(gpu, `mac:p:${n}`, cellCount, 4);
    this.div = new StorageBuffer(gpu, `mac:div:${n}`, cellCount, 4);
    this.rhs = new StorageBuffer(gpu, `mac:rhs:${n}`, cellCount, 4);
    this.vort = new StorageBuffer(gpu, `mac:vort:${n}`, cellCount, 4);
    this.solid = new StorageBuffer(gpu, `mac:solid:${n}`, cellCount, 4);
    this.inflowMask = new StorageBuffer(gpu, `mac:inflowMask:${n}`, 2 * n, 4);
    const defaultMask = new Float32Array(2 * n);
    defaultMask.fill(1.0);
    this.inflowMask.write(defaultMask);

    this.cellRegion = new StorageBuffer(gpu, `mac:cellRegion:${n}`, cellCount, 4);
    const defaultRegion = new Uint32Array(cellCount);
    defaultRegion.fill(1);
    this.cellRegion.write(defaultRegion);

    this.cgR = new StorageBuffer(gpu, `cg:r:${n}`, cellCount, 4);
    this.cgZ = new StorageBuffer(gpu, `cg:z:${n}`, cellCount, 4);
    this.cgP = new StorageBuffer(gpu, `cg:p:${n}`, cellCount, 4);
    this.cgAp = new StorageBuffer(gpu, `cg:Ap:${n}`, cellCount, 4);

    this.levels = [];
    let levelN = n;
    let levelIdx = 0;
    while (levelN >= 4) {
      const count = levelN * levelN;
      this.levels.push({
        level: levelIdx,
        n: levelN,
        x: new StorageBuffer(gpu, `mg:x:L${levelIdx}:${levelN}`, count, 4),
        b: new StorageBuffer(gpu, `mg:b:L${levelIdx}:${levelN}`, count, 4),
        r: new StorageBuffer(gpu, `mg:r:L${levelIdx}:${levelN}`, count, 4),
        solid:
          levelIdx === 0
            ? this.solid
            : new StorageBuffer(gpu, `mg:solid:L${levelIdx}:${levelN}`, count, 4),
        face: new StorageBuffer(gpu, `mg:face:L${levelIdx}:${levelN}`, count, 8),
      });
      levelN >>= 1;
      levelIdx++;
    }
  }

  clearAll(encoder?: GPUCommandEncoder): void {
    this.u.clearBoth(encoder);
    this.v.clearBoth(encoder);
    this.p.clear(encoder);
    this.div.clear(encoder);
    this.rhs.clear(encoder);
    this.vort.clear(encoder);
    this.solid.clear(encoder);
    this.cgR.clear(encoder);
    this.cgZ.clear(encoder);
    this.cgP.clear(encoder);
    this.cgAp.clear(encoder);
    for (const lvl of this.levels) {
      lvl.x.clear(encoder);
      lvl.b.clear(encoder);
      lvl.r.clear(encoder);
      if (lvl.level > 0) lvl.solid.clear(encoder);
      lvl.face.clear(encoder);
    }
  }

  destroy(): void {
    this.u.destroy();
    this.v.destroy();
    this.p.destroy();
    this.div.destroy();
    this.rhs.destroy();
    this.vort.destroy();
    this.solid.destroy();
    this.inflowMask.destroy();
    this.cellRegion.destroy();
    this.cgR.destroy();
    this.cgZ.destroy();
    this.cgP.destroy();
    this.cgAp.destroy();
    for (const lvl of this.levels) {
      lvl.x.destroy();
      lvl.b.destroy();
      lvl.r.destroy();
      if (lvl.level > 0) lvl.solid.destroy();
      lvl.face.destroy();
    }
  }
}
