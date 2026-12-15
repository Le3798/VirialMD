// Smooth Particle Mesh Ewald (SPME — Essmann et al. 1995, JCP 103:8577) Reciprocal-Space Kernels:
//   - pme_clear_grid:      zeroes i32 fixed-point charge mesh
//   - pme_spread_charges:  zero-float-atomic 4th-order cubic B-spline charge spreading in fractional
//                          coordinates s = H^-1 r using i32 fixed-point (2^24 counts/e, +/-128 e
//                          headroom/node) with exact signed-overflow checks logged to diag.pme_fixed_overflow
//   - pme_grid_to_complex: converts i32 mesh to complex vec2<f32> input for 3D Stockham FFT
//   - pme_recip_conv:      evaluates reciprocal lattice vectors m = (H^-1)^T k, tinfoil Green's
//                          function (epsilon_surface = inf, k=0 excluded), reciprocal energy & virial
//                          tensor Pass-1 reduction, and multiplies FFT mesh in-place
//   - pme_reduce_pass2:    deterministic Pass-2 df tree reduction + analytical self-energy & neutralizing
//                          background energy/virial (when Q_tot != 0)
//   - pme_gather_forces:   4th-order B-spline analytical force interpolation F_i = -(H^-1)^T * (K * dE/du)
//                          accumulated into force_buf in hi/lo double-float (zero float atomics)
//
// Resource audit (ARCHITECTURE.md Section 4.4):
// - Every entry point binds <= 5 storage buffers (<= 8 cap)
// - Workgroup sizes: 128 or 256 (<= 256 cap)
// - Max shared memory: 7.0 KiB (<= 16 KiB cap)

const PME_PI: f32 = 3.14159265358979323846;
const PME_PI_HI: f32 = 3.14159274;
const PME_PI_LO: f32 = -8.74227766e-8;
const PME_FIXED_SCALE: f32 = 16777216.0;          // 2^24 counts / e
const PME_INV_FIXED_SCALE: f32 = 5.9604644775390625e-8; // 2^-24 e / count

struct PmeUniforms {
  kx: u32,
  ky: u32,
  kz: u32,
  n_grid: u32,

  n_grid_wg128: u32,
  bmod_y_off: u32,
  bmod_z_off: u32,
  pad0: u32,

  sum_q_hi: f32,
  sum_q_lo: f32,
  sum_q2_hi: f32,
  sum_q2_lo: f32,

  beta_hi: f32,
  beta_lo: f32,
  f_coul_hi: f32,
  f_coul_lo: f32,
};

@group(0) @binding(0) var<uniform> u: SimUniforms;
@group(0) @binding(1) var<uniform> pme: PmeUniforms;
@group(0) @binding(2) var<storage, read> pos_buf: array<AtomPosDF>;
@group(0) @binding(3) var<storage, read_write> sim_state: SimState;
@group(0) @binding(4) var<storage, read_write> pme_grid_i32: array<atomic<i32>>;
@group(0) @binding(5) var<storage, read_write> fft_buf: array<vec2<f32>>;
@group(0) @binding(6) var<storage, read> pme_bmod: array<f32>;
@group(0) @binding(7) var<storage, read_write> force_buf: array<AtomForceDF>;
@group(0) @binding(8) var<storage, read_write> reduce_scratch: array<ReducePartial>;
@group(0) @binding(9) var<storage, read_write> ext_state: EnergyVirialExt;
@group(0) @binding(10) var<storage, read_write> diag: GpuDiagnostics;

var<workgroup> sh_e_rec: array<vec2<f32>, 128>;
var<workgroup> sh_wxx: array<vec2<f32>, 128>;
var<workgroup> sh_wyy: array<vec2<f32>, 128>;
var<workgroup> sh_wzz: array<vec2<f32>, 128>;
var<workgroup> sh_wxy: array<vec2<f32>, 128>;
var<workgroup> sh_wxz: array<vec2<f32>, 128>;
var<workgroup> sh_wyz: array<vec2<f32>, 128>;

fn pme_wrap_frac_df(s_in: vec2<f32>) -> vec2<f32> {
  let fl = floor(s_in.x);
  var s = df_sub(s_in, vec2<f32>(fl, 0.0));
  let z = vec2<f32>(0.0, 0.0);
  let one = vec2<f32>(1.0, 0.0);
  if (df_lt(s, z)) {
    s = df_add(s, one);
  } else if (df_ge(s, one)) {
    s = df_sub(s, one);
  }
  return s;
}

// 4th-order cardinal cubic B-spline values M_4(w + 3 - j) for j = 0,1,2,3 (ascending grid index g + j).
fn bspline4_vals(w: f32) -> vec4<f32> {
  let omw = 1.0 - w;
  let w2 = w * w;
  let w3 = w2 * w;
  let c0 = (1.0 / 6.0) * omw * omw * omw;
  let c1 = (1.0 / 6.0) * (3.0 * w3 - 6.0 * w2 + 4.0);
  let c2 = (1.0 / 6.0) * (-3.0 * w3 + 3.0 * w2 + 3.0 * w + 1.0);
  let c3 = (1.0 / 6.0) * w3;
  return vec4<f32>(c0, c1, c2, c3);
}

// Analytical derivatives d/du M_4(w + 3 - j) for j = 0,1,2,3.
fn bspline4_derivs(w: f32) -> vec4<f32> {
  let omw = 1.0 - w;
  let w2 = w * w;
  let d0 = -0.5 * omw * omw;
  let d1 = 0.5 * (3.0 * w2 - 4.0 * w);
  let d2 = 0.5 * (-3.0 * w2 + 2.0 * w + 1.0);
  let d3 = 0.5 * w2;
  return vec4<f32>(d0, d1, d2, d3);
}

// Pass 1: Clear fixed-point i32 charge mesh.
// Storage buffers: 2 (sim_state, pme_grid_i32).
@compute @workgroup_size(256)
fn pme_clear_grid(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (sim_state.batch_aborted != 0u) {
    return;
  }
  let idx = gid.x;
  if (idx >= pme.n_grid) {
    return;
  }
  atomicStore(&pme_grid_i32[idx], 0i);
}

// Pass 2: Spread atomic charges onto 3D mesh with 4th-order cubic B-splines in fractional coords.
// Storage buffers: 4 (pos_buf, sim_state, pme_grid_i32, diag).
@compute @workgroup_size(128)
fn pme_spread_charges(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (sim_state.batch_aborted != 0u) {
    return;
  }
  let i = gid.x;
  if (i >= u.n_atoms) {
    return;
  }
  let pi = pos_buf[i];
  let qi = pi.hi.w;
  if (qi == 0.0) {
    return;
  }

  let box_df = make_box_df(sim_state.h_col_hi, sim_state.h_col_lo, sim_state.hinv_row_hi, sim_state.hinv_row_lo);
  let s_raw = df_frac_coords(
    vec2<f32>(pi.hi.x, pi.lo.x),
    vec2<f32>(pi.hi.y, pi.lo.y),
    vec2<f32>(pi.hi.z, pi.lo.z),
    box_df
  );
  let sx = pme_wrap_frac_df(s_raw.x);
  let sy = pme_wrap_frac_df(s_raw.y);
  let sz = pme_wrap_frac_df(s_raw.z);

  let ux = df_mul_f32(sx, f32(pme.kx));
  let uy = df_mul_f32(sy, f32(pme.ky));
  let uz = df_mul_f32(sz, f32(pme.kz));

  let fx_fl = floor(ux.x);
  let fy_fl = floor(uy.x);
  let fz_fl = floor(uz.x);

  let gx = u32(i32(fx_fl)) & (pme.kx - 1u);
  let gy = u32(i32(fy_fl)) & (pme.ky - 1u);
  let gz = u32(i32(fz_fl)) & (pme.kz - 1u);

  let wx = clamp(df_sub(ux, vec2<f32>(fx_fl, 0.0)).x, 0.0, 1.0);
  let wy = clamp(df_sub(uy, vec2<f32>(fy_fl, 0.0)).x, 0.0, 1.0);
  let wz = clamp(df_sub(uz, vec2<f32>(fz_fl, 0.0)).x, 0.0, 1.0);

  let bx = bspline4_vals(wx);
  let by = bspline4_vals(wy);
  let bz = bspline4_vals(wz);

  let mask_x = pme.kx - 1u;
  let mask_y = pme.ky - 1u;
  let mask_z = pme.kz - 1u;
  let q_scaled = qi * PME_FIXED_SCALE;

  let bza = array<f32, 4>(bz.x, bz.y, bz.z, bz.w);
  let bya = array<f32, 4>(by.x, by.y, by.z, by.w);
  let bxa = array<f32, 4>(bx.x, bx.y, bx.z, bx.w);

  for (var jz: u32 = 0u; jz < 4u; jz = jz + 1u) {
    let nz = (gz + jz) & mask_z;
    let qz = q_scaled * bza[jz];
    for (var jy: u32 = 0u; jy < 4u; jy = jy + 1u) {
      let ny = (gy + jy) & mask_y;
      let qyz = qz * bya[jy];
      let row_base = pme.kx * (ny + pme.ky * nz);
      for (var jx: u32 = 0u; jx < 4u; jx = jx + 1u) {
        let nx = (gx + jx) & mask_x;
        let val_f = qyz * bxa[jx];
        if (is_nan_or_inf(val_f) || abs(val_f) >= 2147483520.0) {
          atomicAdd(&diag.pme_fixed_overflow, 1u);
          continue;
        }
        let val_i = i32(round(val_f));
        if (val_i != 0i) {
          let old_i = atomicAdd(&pme_grid_i32[row_base + nx], val_i);
          let i32_min = -2147483647i - 1i;
          if (
            (val_i > 0i && old_i > (2147483647i - val_i)) ||
            (val_i < 0i && old_i < (i32_min - val_i))
          ) {
            atomicAdd(&diag.pme_fixed_overflow, 1u);
          }
        }
      }
    }
  }
}

// Pass 3: Convert i32 fixed-point mesh to complex f32 mesh for 3D Forward FFT.
// Storage buffers: 3 (sim_state, pme_grid_i32, fft_buf).
@compute @workgroup_size(256)
fn pme_grid_to_complex(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (sim_state.batch_aborted != 0u) {
    return;
  }
  let idx = gid.x;
  if (idx >= pme.n_grid) {
    return;
  }
  let v_i32 = atomicLoad(&pme_grid_i32[idx]);
  fft_buf[idx] = vec2<f32>(f32(v_i32) * PME_INV_FIXED_SCALE, 0.0);
}

// Pass 4: Reciprocal-space Green's function convolution + Pass-1 energy & virial tree reduction.
// Storage buffers: 5 (sim_state, fft_buf, pme_bmod, reduce_scratch, diag).
// Workgroup size: 128. Shared memory: 7.0 KiB (<= 16 KiB).
@compute @workgroup_size(128)
fn pme_recip_conv(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(local_invocation_id) lid_v: vec3<u32>,
  @builtin(workgroup_id) wg_v: vec3<u32>
) {
  let lid = lid_v.x;
  let idx = gid.x;

  var e_k_df = vec2<f32>(0.0, 0.0);
  var wxx_df = vec2<f32>(0.0, 0.0);
  var wyy_df = vec2<f32>(0.0, 0.0);
  var wzz_df = vec2<f32>(0.0, 0.0);
  var wxy_df = vec2<f32>(0.0, 0.0);
  var wxz_df = vec2<f32>(0.0, 0.0);
  var wyz_df = vec2<f32>(0.0, 0.0);

  if (sim_state.batch_aborted == 0u && idx < pme.n_grid) {
    if (idx == 0u) {
      // Tinfoil conducting boundary (epsilon_surface = inf): exclude k = (0, 0, 0).
      fft_buf[0] = vec2<f32>(0.0, 0.0);
    } else {
      let kx_i = idx % pme.kx;
      let tmp = idx / pme.kx;
      let ky_i = tmp % pme.ky;
      let kz_i = tmp / pme.ky;

      let mkx = f32(select(i32(kx_i) - i32(pme.kx), i32(kx_i), kx_i < (pme.kx >> 1u)));
      let mky = f32(select(i32(ky_i) - i32(pme.ky), i32(ky_i), ky_i < (pme.ky >> 1u)));
      let mkz = f32(select(i32(kz_i) - i32(pme.kz), i32(kz_i), kz_i < (pme.kz >> 1u)));

      // Reciprocal lattice vector m = (H^-1)^T * k (cycles / nm)
      let i00 = sim_state.hinv_row_hi[0].x + sim_state.hinv_row_lo[0].x;
      let i01 = sim_state.hinv_row_hi[0].y + sim_state.hinv_row_lo[0].y;
      let i02 = sim_state.hinv_row_hi[0].z + sim_state.hinv_row_lo[0].z;
      let i11 = sim_state.hinv_row_hi[1].y + sim_state.hinv_row_lo[1].y;
      let i12 = sim_state.hinv_row_hi[1].z + sim_state.hinv_row_lo[1].z;
      let i22 = sim_state.hinv_row_hi[2].z + sim_state.hinv_row_lo[2].z;

      let mx = i00 * mkx;
      let my = i01 * mkx + i11 * mky;
      let mz = i02 * mkx + i12 * mky + i22 * mkz;
      let m2 = mx * mx + my * my + mz * mz;

      let beta = pme.beta_hi + pme.beta_lo;
      let pi_over_beta = PME_PI / beta;
      let c_ew = pi_over_beta * pi_over_beta;
      let arg = c_ew * m2;

      if (m2 > 0.0 && arg < 80.0) {
        let lx = sim_state.h_col_hi[0].x + sim_state.h_col_lo[0].x;
        let ly = sim_state.h_col_hi[1].y + sim_state.h_col_lo[1].y;
        let lz = sim_state.h_col_hi[2].z + sim_state.h_col_lo[2].z;
        let vol = lx * ly * lz;
        let bmod3 = pme_bmod[kx_i] * pme_bmod[pme.bmod_y_off + ky_i] * pme_bmod[pme.bmod_z_off + kz_i];
        let g_inf = ((pme.f_coul_hi + pme.f_coul_lo) / (PME_PI * vol)) * (exp(-arg) / m2) * bmod3;

        let qh = fft_buf[idx];
        let q2 = qh.x * qh.x + qh.y * qh.y;
        let e_k = 0.5 * g_inf * q2;
        let v_fac = 2.0 * (1.0 + arg) / m2;

        e_k_df = vec2<f32>(e_k, 0.0);
        wxx_df = vec2<f32>(e_k * (1.0 - v_fac * mx * mx), 0.0);
        wyy_df = vec2<f32>(e_k * (1.0 - v_fac * my * my), 0.0);
        wzz_df = vec2<f32>(e_k * (1.0 - v_fac * mz * mz), 0.0);
        wxy_df = vec2<f32>(e_k * (-v_fac * mx * my), 0.0);
        wxz_df = vec2<f32>(e_k * (-v_fac * mx * mz), 0.0);
        wyz_df = vec2<f32>(e_k * (-v_fac * my * mz), 0.0);

        fft_buf[idx] = qh * g_inf;
      } else {
        fft_buf[idx] = vec2<f32>(0.0, 0.0);
      }
    }
  }

  sh_e_rec[lid] = e_k_df;
  sh_wxx[lid] = wxx_df;
  sh_wyy[lid] = wyy_df;
  sh_wzz[lid] = wzz_df;
  sh_wxy[lid] = wxy_df;
  sh_wxz[lid] = wxz_df;
  sh_wyz[lid] = wyz_df;

  for (var stride: u32 = 64u; stride > 0u; stride = stride >> 1u) {
    workgroupBarrier();
    if (lid < stride) {
      sh_e_rec[lid] = df_add(sh_e_rec[lid], sh_e_rec[lid + stride]);
      sh_wxx[lid] = df_add(sh_wxx[lid], sh_wxx[lid + stride]);
      sh_wyy[lid] = df_add(sh_wyy[lid], sh_wyy[lid + stride]);
      sh_wzz[lid] = df_add(sh_wzz[lid], sh_wzz[lid + stride]);
      sh_wxy[lid] = df_add(sh_wxy[lid], sh_wxy[lid + stride]);
      sh_wxz[lid] = df_add(sh_wxz[lid], sh_wxz[lid + stride]);
      sh_wyz[lid] = df_add(sh_wyz[lid], sh_wyz[lid + stride]);
    }
  }

  if (lid == 0u && sim_state.batch_aborted == 0u) {
    let z = vec2<f32>(0.0, 0.0);
    reduce_scratch[wg_v.x] = ReducePartial(
      sh_e_rec[0], z,
      sh_wxx[0], sh_wyy[0], sh_wzz[0],
      sh_wxy[0], sh_wxz[0], sh_wyz[0],
      z, z
    );
  }
}

// Pass 5: Deterministic Pass-2 reduction of E_rec & W_rec + analytical E_self + E_bg + W_bg.
// Storage buffers: 3 (sim_state, reduce_scratch, ext_state).
// Workgroup size: 128. Shared memory: 7.0 KiB (<= 16 KiB).
@compute @workgroup_size(128)
fn pme_reduce_pass2(@builtin(local_invocation_id) lid_v: vec3<u32>) {
  let lid = lid_v.x;

  var e_rec = vec2<f32>(0.0, 0.0);
  var t0 = vec2<f32>(0.0, 0.0);
  var t1 = vec2<f32>(0.0, 0.0);
  var t2 = vec2<f32>(0.0, 0.0);
  var t3 = vec2<f32>(0.0, 0.0);
  var t4 = vec2<f32>(0.0, 0.0);
  var t5 = vec2<f32>(0.0, 0.0);

  if (sim_state.batch_aborted == 0u) {
    for (var k: u32 = lid; k < pme.n_grid_wg128; k = k + 128u) {
      let rp = reduce_scratch[k];
      e_rec = df_add(e_rec, rp.e0);
      t0 = df_add(t0, rp.t0);
      t1 = df_add(t1, rp.t1);
      t2 = df_add(t2, rp.t2);
      t3 = df_add(t3, rp.t3);
      t4 = df_add(t4, rp.t4);
      t5 = df_add(t5, rp.t5);
    }
  }

  sh_e_rec[lid] = e_rec;
  sh_wxx[lid] = t0;
  sh_wyy[lid] = t1;
  sh_wzz[lid] = t2;
  sh_wxy[lid] = t3;
  sh_wxz[lid] = t4;
  sh_wyz[lid] = t5;

  for (var stride: u32 = 64u; stride > 0u; stride = stride >> 1u) {
    workgroupBarrier();
    if (lid < stride) {
      sh_e_rec[lid] = df_add(sh_e_rec[lid], sh_e_rec[lid + stride]);
      sh_wxx[lid] = df_add(sh_wxx[lid], sh_wxx[lid + stride]);
      sh_wyy[lid] = df_add(sh_wyy[lid], sh_wyy[lid + stride]);
      sh_wzz[lid] = df_add(sh_wzz[lid], sh_wzz[lid + stride]);
      sh_wxy[lid] = df_add(sh_wxy[lid], sh_wxy[lid + stride]);
      sh_wxz[lid] = df_add(sh_wxz[lid], sh_wxz[lid + stride]);
      sh_wyz[lid] = df_add(sh_wyz[lid], sh_wyz[lid + stride]);
    }
  }

  if (lid == 0u && sim_state.batch_aborted == 0u) {
    let f_df = vec2<f32>(pme.f_coul_hi, pme.f_coul_lo);
    let beta_df = vec2<f32>(pme.beta_hi, pme.beta_lo);
    let q2_df = vec2<f32>(pme.sum_q2_hi, pme.sum_q2_lo);
    let inv_sqrt_pi_df = vec2<f32>(INV_SQRT_PI, INV_SQRT_PI_LO);

    // Self-energy: E_self = -f * (beta / sqrt(pi)) * sum_i q_i^2
    let e_self_df = df_neg(df_mul(df_mul(f_df, df_mul(beta_df, inv_sqrt_pi_df)), q2_df));

    // Neutralizing background energy & virial (when Q_tot != 0):
    //   E_bg = -f * pi * Q_tot^2 / (2 * beta^2 * V),   W_bg = E_bg * I
    var e_bg_df = vec2<f32>(0.0, 0.0);
    let q_tot_df = vec2<f32>(pme.sum_q_hi, pme.sum_q_lo);
    if (abs(pme.sum_q_hi) > 1e-12) {
      let lx_df = vec2<f32>(sim_state.h_col_hi[0].x, sim_state.h_col_lo[0].x);
      let ly_df = vec2<f32>(sim_state.h_col_hi[1].y, sim_state.h_col_lo[1].y);
      let lz_df = vec2<f32>(sim_state.h_col_hi[2].z, sim_state.h_col_lo[2].z);
      let vol_df = df_mul(df_mul(lx_df, ly_df), lz_df);
      let pi_df = vec2<f32>(PME_PI_HI, PME_PI_LO);
      let q_sq_df = df_mul(q_tot_df, q_tot_df);
      let denom_df = df_mul(df_mul_f32(df_mul(beta_df, beta_df), 2.0), vol_df);
      e_bg_df = df_neg(df_mul(df_mul(df_mul(f_df, pi_df), q_sq_df), df_recip(denom_df)));
    }

    let e_lr_df = df_add(df_add(sh_e_rec[0], e_self_df), e_bg_df);
    ext_state.e_excl_lr = vec4<f32>(ext_state.e_excl_lr.x, ext_state.e_excl_lr.y, e_lr_df.x, e_lr_df.y);
    sim_state.e_lr_bonded = vec4<f32>(e_lr_df.x, e_lr_df.y, sim_state.e_lr_bonded.z, sim_state.e_lr_bonded.w);
    let new_pot = df_add(vec2<f32>(sim_state.e_kin_tot.z, sim_state.e_kin_tot.w), e_lr_df);
    sim_state.e_kin_tot = vec4<f32>(sim_state.e_kin_tot.x, sim_state.e_kin_tot.y, new_pot.x, new_pot.y);

    // Add W_rec + W_bg (= E_bg * I) into unconstrained force virial and sim_state.vir
    let w0 = df_add(vec2<f32>(ext_state.wforce_diag_hi.x, ext_state.wforce_diag_lo.x), df_add(sh_wxx[0], e_bg_df));
    let w1 = df_add(vec2<f32>(ext_state.wforce_diag_hi.y, ext_state.wforce_diag_lo.y), df_add(sh_wyy[0], e_bg_df));
    let w2 = df_add(vec2<f32>(ext_state.wforce_diag_hi.z, ext_state.wforce_diag_lo.z), df_add(sh_wzz[0], e_bg_df));
    let w3 = df_add(vec2<f32>(ext_state.wforce_diag_hi.w, ext_state.wforce_diag_lo.w), sh_wxy[0]);
    let w4 = df_add(vec2<f32>(ext_state.wforce_off_df.x, ext_state.wforce_off_df.y), sh_wxz[0]);
    let w5 = df_add(vec2<f32>(ext_state.wforce_off_df.z, ext_state.wforce_off_df.w), sh_wyz[0]);

    ext_state.wforce_diag_hi = vec4<f32>(w0.x, w1.x, w2.x, w3.x);
    ext_state.wforce_diag_lo = vec4<f32>(w0.y, w1.y, w2.y, w3.y);
    ext_state.wforce_off_df = vec4<f32>(w4.x, w4.y, w5.x, w5.y);

    sim_state.vir_diag_hi = ext_state.wforce_diag_hi;
    sim_state.vir_diag_lo = ext_state.wforce_diag_lo;
    sim_state.vir_off_df = ext_state.wforce_off_df;
  }
}

// Pass 6: Interpolate reciprocal-space forces onto atoms via analytical 4th-order B-spline derivatives.
// Storage buffers: 5 (pos_buf, sim_state, fft_buf, force_buf, diag).
@compute @workgroup_size(128)
fn pme_gather_forces(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (sim_state.batch_aborted != 0u) {
    return;
  }
  let i = gid.x;
  if (i >= u.n_atoms) {
    return;
  }
  let pi = pos_buf[i];
  let qi = pi.hi.w;
  if (qi == 0.0) {
    return;
  }

  let box_df = make_box_df(sim_state.h_col_hi, sim_state.h_col_lo, sim_state.hinv_row_hi, sim_state.hinv_row_lo);
  let s_raw = df_frac_coords(
    vec2<f32>(pi.hi.x, pi.lo.x),
    vec2<f32>(pi.hi.y, pi.lo.y),
    vec2<f32>(pi.hi.z, pi.lo.z),
    box_df
  );
  let sx = pme_wrap_frac_df(s_raw.x);
  let sy = pme_wrap_frac_df(s_raw.y);
  let sz = pme_wrap_frac_df(s_raw.z);

  let ux = df_mul_f32(sx, f32(pme.kx));
  let uy = df_mul_f32(sy, f32(pme.ky));
  let uz = df_mul_f32(sz, f32(pme.kz));

  let fx_fl = floor(ux.x);
  let fy_fl = floor(uy.x);
  let fz_fl = floor(uz.x);

  let gx = u32(i32(fx_fl)) & (pme.kx - 1u);
  let gy = u32(i32(fy_fl)) & (pme.ky - 1u);
  let gz = u32(i32(fz_fl)) & (pme.kz - 1u);

  let wx = clamp(df_sub(ux, vec2<f32>(fx_fl, 0.0)).x, 0.0, 1.0);
  let wy = clamp(df_sub(uy, vec2<f32>(fy_fl, 0.0)).x, 0.0, 1.0);
  let wz = clamp(df_sub(uz, vec2<f32>(fz_fl, 0.0)).x, 0.0, 1.0);

  let bx = bspline4_vals(wx);
  let by = bspline4_vals(wy);
  let bz = bspline4_vals(wz);
  let dbx = bspline4_derivs(wx);
  let dby = bspline4_derivs(wy);
  let dbz = bspline4_derivs(wz);

  let bxa = array<f32, 4>(bx.x, bx.y, bx.z, bx.w);
  let bya = array<f32, 4>(by.x, by.y, by.z, by.w);
  let bza = array<f32, 4>(bz.x, bz.y, bz.z, bz.w);
  let dbxa = array<f32, 4>(dbx.x, dbx.y, dbx.z, dbx.w);
  let dbya = array<f32, 4>(dby.x, dby.y, dby.z, dby.w);
  let dbza = array<f32, 4>(dbz.x, dbz.y, dbz.z, dbz.w);

  let mask_x = pme.kx - 1u;
  let mask_y = pme.ky - 1u;
  let mask_z = pme.kz - 1u;

  var du_x: f32 = 0.0;
  var du_y: f32 = 0.0;
  var du_z: f32 = 0.0;

  for (var jz: u32 = 0u; jz < 4u; jz = jz + 1u) {
    let nz = (gz + jz) & mask_z;
    let vz = bza[jz];
    let dz = dbza[jz];
    for (var jy: u32 = 0u; jy < 4u; jy = jy + 1u) {
      let ny = (gy + jy) & mask_y;
      let vy = bya[jy];
      let dy = dbya[jy];
      let row_base = pme.kx * (ny + pme.ky * nz);
      var sx_phi: f32 = 0.0;
      var sx_dphi: f32 = 0.0;
      for (var jx: u32 = 0u; jx < 4u; jx = jx + 1u) {
        let nx = (gx + jx) & mask_x;
        let phi = fft_buf[row_base + nx].x;
        sx_phi = sx_phi + phi * bxa[jx];
        sx_dphi = sx_dphi + phi * dbxa[jx];
      }
      du_x = du_x + sx_dphi * vy * vz;
      du_y = du_y + sx_phi * dy * vz;
      du_z = du_z + sx_phi * vy * dz;
    }
  }

  let gx_f = qi * f32(pme.kx) * du_x;
  let gy_f = qi * f32(pme.ky) * du_y;
  let gz_f = qi * f32(pme.kz) * du_z;

  // Cartesian force F_i = -(H^-1)^T * (K * dE/du) (exact for orthorhombic & triclinic H)
  let i00 = sim_state.hinv_row_hi[0].x + sim_state.hinv_row_lo[0].x;
  let i01 = sim_state.hinv_row_hi[0].y + sim_state.hinv_row_lo[0].y;
  let i02 = sim_state.hinv_row_hi[0].z + sim_state.hinv_row_lo[0].z;
  let i11 = sim_state.hinv_row_hi[1].y + sim_state.hinv_row_lo[1].y;
  let i12 = sim_state.hinv_row_hi[1].z + sim_state.hinv_row_lo[1].z;
  let i22 = sim_state.hinv_row_hi[2].z + sim_state.hinv_row_lo[2].z;

  let fx_rec = -(i00 * gx_f);
  let fy_rec = -(i01 * gx_f + i11 * gy_f);
  let fz_rec = -(i02 * gx_f + i12 * gy_f + i22 * gz_f);

  if (is_nan_or_inf(fx_rec) || is_nan_or_inf(fy_rec) || is_nan_or_inf(fz_rec)) {
    atomicAdd(&diag.nan_inf_detected, 1u);
    return;
  }

  let cur = force_buf[i];
  let nfx = df_add_f32(vec2<f32>(cur.hi.x, cur.lo.x), fx_rec);
  let nfy = df_add_f32(vec2<f32>(cur.hi.y, cur.lo.y), fy_rec);
  let nfz = df_add_f32(vec2<f32>(cur.hi.z, cur.lo.z), fz_rec);
  force_buf[i] = AtomForceDF(
    vec4<f32>(nfx.x, nfy.x, nfz.x, cur.hi.w),
    vec4<f32>(nfx.y, nfy.y, nfz.y, cur.lo.w)
  );
}
