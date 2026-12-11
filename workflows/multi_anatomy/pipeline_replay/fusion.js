"use strict";

globalThis.SonoFusion = class {
  constructor(xyz, voxel, score, count) {
    Object.assign(this, {xyz, voxel, score, count, end: 0});
    this.sum = new Float64Array(count * 3);
    this.size = new Uint32Array(count);
    this.distance = new Float64Array(count);
    this.chosen = new Int32Array(count);
  }

  seek(end) {
    if (end < this.end) {
      this.sum.fill(0);
      this.size.fill(0);
      this.end = 0;
    }
    const {xyz, voxel, score, sum, size, distance, chosen} = this;
    for (let i = this.end; i < end; i++) {
      const v = voxel[i], j = 3*i, k = 3*v;
      size[v]++;
      sum[k] += xyz[j]; sum[k+1] += xyz[j+1]; sum[k+2] += xyz[j+2];
    }
    this.end = end;
    distance.fill(Infinity);
    chosen.fill(-1);
    for (let i = 0; i < end; i++) {
      const v = voxel[i], j = 3*i, k = 3*v, n = size[v];
      const x = xyz[j]-sum[k]/n, y = xyz[j+1]-sum[k+1]/n, z = xyz[j+2]-sum[k+2]/n;
      const d = x*x+y*y+z*z;
      if (d < distance[v] || (d === distance[v] && score[i] > score[chosen[v]])) {
        distance[v] = d; chosen[v] = i;
      }
    }
    return chosen;
  }
};
