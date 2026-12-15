/**
 * Precision 3D Orbit / Pan / Zoom Perspective Camera for Molecular Dynamics Viewports.
 * Right-handed world space (nm), WebGPU clip depth [0, 1].
 */

import type { CameraSnapshot } from './types.ts';

function normalize3(v: [number, number, number]): [number, number, number] {
  const len = Math.hypot(v[0], v[1], v[2]);
  if (len < 1e-12) return [0, 0, 1];
  return [v[0] / len, v[1] / len, v[2] / len];
}

function cross3(a: [number, number, number], b: [number, number, number]): [number, number, number] {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

function dot3(a: [number, number, number], b: [number, number, number]): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

export class OrbitCamera {
  yaw = 0.68; // rad
  pitch = 0.38; // rad
  distance = 6.5; // nm
  target: [number, number, number] = [1.5, 1.5, 1.5];
  fovYRad = (42 * Math.PI) / 180;
  near = 0.05;
  far = 400.0;

  orbit(dxPx: number, dyPx: number): void {
    const sens = 0.0065;
    this.yaw -= dxPx * sens;
    this.pitch = Math.max(-1.52, Math.min(1.52, this.pitch + dyPx * sens));
  }

  pan(dxPx: number, dyPx: number, viewportHeightCss: number): void {
    const { right, up } = this.getBasis();
    const nmPerPx = this.getNmPerCssPixel(viewportHeightCss);
    const tx = -dxPx * nmPerPx;
    const ty = dyPx * nmPerPx;
    this.target[0] += right[0] * tx + up[0] * ty;
    this.target[1] += right[1] * tx + up[1] * ty;
    this.target[2] += right[2] * tx + up[2] * ty;
  }

  zoom(wheelDelta: number): void {
    const clamped = Math.max(-400, Math.min(400, wheelDelta));
    const factor = Math.exp(clamped * 0.0014);
    this.distance = Math.max(0.35, Math.min(180.0, this.distance * factor));
  }

  fitBox(boxH9: readonly number[] | Float32Array): void {
    const ax = boxH9[0] ?? 3.0;
    const ay = boxH9[1] ?? 0.0;
    const az = boxH9[2] ?? 0.0;
    const bx = boxH9[3] ?? 0.0;
    const by = boxH9[4] ?? 3.0;
    const bz = boxH9[5] ?? 0.0;
    const cx = boxH9[6] ?? 0.0;
    const cy = boxH9[7] ?? 0.0;
    const cz = boxH9[8] ?? 3.0;

    this.target = [0.5 * (ax + bx + cx), 0.5 * (ay + by + cy), 0.5 * (az + bz + cz)];
    const diag = Math.hypot(ax + bx + cx, ay + by + cy, az + bz + cz);
    const radius = Math.max(0.5, 0.5 * diag);
    this.distance = (radius / Math.sin(0.5 * this.fovYRad)) * 0.92;
  }

  focusPoint(center: [number, number, number], radiusNm?: number): void {
    this.target = [center[0], center[1], center[2]];
    if (radiusNm !== undefined && radiusNm > 0) {
      this.distance = Math.max(0.85, (radiusNm / Math.sin(0.5 * this.fovYRad)) * 1.45);
    }
  }

  snapAxis(axis: '+x' | '-x' | '+y' | '-y' | '+z' | '-z'): void {
    switch (axis) {
      case '+x':
        this.yaw = Math.PI * 0.5;
        this.pitch = 0.0;
        break;
      case '-x':
        this.yaw = -Math.PI * 0.5;
        this.pitch = 0.0;
        break;
      case '+y':
        this.yaw = 0.0;
        this.pitch = 1.50;
        break;
      case '-y':
        this.yaw = 0.0;
        this.pitch = -1.50;
        break;
      case '+z':
        this.yaw = 0.0;
        this.pitch = 0.0;
        break;
      case '-z':
        this.yaw = Math.PI;
        this.pitch = 0.0;
        break;
    }
  }

  getBasis(): {
    eye: [number, number, number];
    right: [number, number, number];
    up: [number, number, number];
    forward: [number, number, number];
  } {
    const cp = Math.cos(this.pitch);
    const sp = Math.sin(this.pitch);
    const sy = Math.sin(this.yaw);
    const cy = Math.cos(this.yaw);

    // Direction from target to eye
    const dir: [number, number, number] = [cp * sy, sp, cp * cy];
    const eye: [number, number, number] = [
      this.target[0] + dir[0] * this.distance,
      this.target[1] + dir[1] * this.distance,
      this.target[2] + dir[2] * this.distance,
    ];
    // Camera looks down -z_view = forward
    const forward: [number, number, number] = [-dir[0], -dir[1], -dir[2]];
    const worldUp: [number, number, number] = [0, 1, 0];
    const right = normalize3(cross3(forward, worldUp));
    const up = normalize3(cross3(right, forward));
    return { eye, right, up, forward };
  }

  /** Column-major 4x4 View matrix (world -> camera view space). */
  getViewMatrix(): Float32Array {
    const { eye, right, up, forward } = this.getBasis();
    // View space z-axis points out of screen (-forward)
    const back: [number, number, number] = [-forward[0], -forward[1], -forward[2]];
    const m = new Float32Array(16);
    m[0] = right[0];
    m[1] = up[0];
    m[2] = back[0];
    m[3] = 0;

    m[4] = right[1];
    m[5] = up[1];
    m[6] = back[1];
    m[7] = 0;

    m[8] = right[2];
    m[9] = up[2];
    m[10] = back[2];
    m[11] = 0;

    m[12] = -dot3(right, eye);
    m[13] = -dot3(up, eye);
    m[14] = -dot3(back, eye);
    m[15] = 1;
    return m;
  }

  /** Column-major 4x4 WebGPU Perspective Projection matrix (depth z in [0, 1]). */
  getProjMatrix(aspect: number): Float32Array {
    const f = 1.0 / Math.tan(0.5 * this.fovYRad);
    const nf = 1.0 / (this.near - this.far);
    const m = new Float32Array(16);
    m[0] = f / Math.max(0.05, aspect);
    m[5] = f;
    m[10] = this.far * nf;
    m[11] = -1.0;
    m[14] = this.far * this.near * nf;
    return m;
  }

  getNmPerCssPixel(viewportHeightCss: number): number {
    const h = Math.max(1, viewportHeightCss);
    return (2.0 * this.distance * Math.tan(0.5 * this.fovYRad)) / h;
  }

  getSnapshot(viewportHeightCss: number): CameraSnapshot {
    const { right, up, forward } = this.getBasis();
    return {
      yaw: this.yaw,
      pitch: this.pitch,
      distance: this.distance,
      target: [this.target[0], this.target[1], this.target[2]],
      basis3x3: [
        right[0], right[1], right[2],
        up[0], up[1], up[2],
        -forward[0], -forward[1], -forward[2],
      ],
      nmPerCssPixel: this.getNmPerCssPixel(viewportHeightCss),
    };
  }
}
