// Power-of-2 Radix-2 Stockham 3D WGSL FFT (1D batched pencil kernel for X, Y, or Z axes).
// Zero bit-reversal permutation passes; supports any power-of-2 axis length N in [4, 512]
// (including non-cubic grids Kx x Ky x Kz).
//
// Resource audit (ARCHITECTURE.md Section 4.4):
// - Storage buffers: 2 (fft_buf, sim_state) <= 8
// - Workgroup size: 256 <= 256 (packs 512 / N independent 1D lines per workgroup -> 100% occupancy)
// - Workgroup shared memory: 2 * 512 * 8 B = 8.0 KiB <= 16 KiB
// - Uniform control flow around every workgroupBarrier()

const STOCKHAM_PI: f32 = 3.14159265358979323846;

struct FftAxisCfg {
  kx: u32,
  ky: u32,
  kz: u32,
  axis: u32,          // 0 = X, 1 = Y, 2 = Z
  log2_n: u32,        // 2..9 => N in [4, 512]
  lines_per_wg: u32,  // 512 / N
  total_lines: u32,   // (kx * ky * kz) / N
  wg_grid_x: u32,     // 2D dispatch width
  dir_sign: f32,      // -1.0 = Forward FFT, +1.0 = Inverse (Backward) FFT
  pad0: u32,
  pad1: u32,
  pad2: u32,
};

@group(0) @binding(0) var<uniform> cfg: FftAxisCfg;
@group(0) @binding(1) var<storage, read_write> fft_buf: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> sim_state: SimState;

var<workgroup> sh_a: array<vec2<f32>, 512>;
var<workgroup> sh_b: array<vec2<f32>, 512>;

fn fft_elem_addr(line_idx: u32, t: u32) -> u32 {
  if (cfg.axis == 0u) {
    return t + cfg.kx * line_idx;
  } else if (cfg.axis == 1u) {
    let x = line_idx % cfg.kx;
    let z = line_idx / cfg.kx;
    return x + cfg.kx * (t + cfg.ky * z);
  }
  let x = line_idx % cfg.kx;
  let y = line_idx / cfg.kx;
  return x + cfg.kx * (y + cfg.ky * t);
}

@compute @workgroup_size(256)
fn stockham_fft_1d(
  @builtin(local_invocation_id) lid_v: vec3<u32>,
  @builtin(workgroup_id) wg_v: vec3<u32>
) {
  let lid = lid_v.x;
  let wg_id = wg_v.x + wg_v.y * cfg.wg_grid_x;

  let n = 1u << cfg.log2_n;
  let half_n = n >> 1u;
  let local_line = lid / half_n;
  let k = lid - local_line * half_n;
  let line_idx = wg_id * cfg.lines_per_wg + local_line;
  let is_active = (sim_state.batch_aborted == 0u) && (line_idx < cfg.total_lines);
  let sh_base = local_line * n;

  if (is_active) {
    sh_a[sh_base + k] = fft_buf[fft_elem_addr(line_idx, k)];
    sh_a[sh_base + k + half_n] = fft_buf[fft_elem_addr(line_idx, k + half_n)];
  }

  for (var stage: u32 = 0u; stage < cfg.log2_n; stage = stage + 1u) {
    workgroupBarrier();
    if (is_active) {
      let half = 1u << stage;
      let j = k & (half - 1u);
      let p = k >> stage;
      let out0 = sh_base + (p << (stage + 1u)) + j;
      let out1 = out0 + half;

      var u_val: vec2<f32>;
      var v_val: vec2<f32>;
      if ((stage & 1u) == 0u) {
        u_val = sh_a[sh_base + k];
        v_val = sh_a[sh_base + k + half_n];
      } else {
        u_val = sh_b[sh_base + k];
        v_val = sh_b[sh_base + k + half_n];
      }

      let angle = cfg.dir_sign * STOCKHAM_PI * (f32(j) / f32(half));
      let c = cos(angle);
      let s = sin(angle);
      let t = vec2<f32>(v_val.x * c - v_val.y * s, v_val.x * s + v_val.y * c);
      let r0 = u_val + t;
      let r1 = u_val - t;

      if ((stage & 1u) == 0u) {
        sh_b[out0] = r0;
        sh_b[out1] = r1;
      } else {
        sh_a[out0] = r0;
        sh_a[out1] = r1;
      }
    }
  }

  workgroupBarrier();

  if (is_active) {
    if ((cfg.log2_n & 1u) == 0u) {
      fft_buf[fft_elem_addr(line_idx, k)] = sh_a[sh_base + k];
      fft_buf[fft_elem_addr(line_idx, k + half_n)] = sh_a[sh_base + k + half_n];
    } else {
      fft_buf[fft_elem_addr(line_idx, k)] = sh_b[sh_base + k];
      fft_buf[fft_elem_addr(line_idx, k + half_n)] = sh_b[sh_base + k + half_n];
    }
  }
}
