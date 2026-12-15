// Excluded-Pair & Self-Energy Coulomb Gather Pass over `excl_csr` (1-2/1-3/1-4 exclusions).
// Handles:
//   - GROMACS Reaction-Field (coul_mode == 3):
//       self energy: -0.5 * f * c_rf * q_i^2
//       excluded pair (i,j): V = f * q_i * q_j * (k_rf * r^2 - c_rf), F_ij = -2 * f * q_i * q_j * k_rf * r_ij
//   - LAMMPS Damped Shifted Force coul/dsf (coul_mode == 4):
//       self energy: -f * (0.5 * (B_c + A_c * r_c) + alpha / sqrt(pi)) * q_i^2
//       excluded pair (i,j) with r < r_c:
//         V = f * q_i * q_j * (-erf(alpha*r)/r - B_c + A_c*(r - r_c))
//         F_ij = f * q_i * q_j * ((-erf(alpha*r)/r + (2*alpha/sqrt(pi))*exp(-a^2*r^2))/r^2 - A_c/r) * r_ij
//
// Accumulates into `force_buf` in hi/lo double-float (zero float atomics).
// Storage buffers: 6 (<= 8). Workgroup size: 128. Shared memory: 7.0 KiB (<= 16 KiB).

@group(0) @binding(0) var<uniform> u: SimUniforms;
@group(0) @binding(1) var<storage, read> pos_buf: array<AtomPosDF>;
@group(0) @binding(2) var<storage, read> sim_state: SimState;
@group(0) @binding(3) var<storage, read> excl_csr: array<u32>;
@group(0) @binding(4) var<storage, read_write> force_buf: array<AtomForceDF>;
@group(0) @binding(5) var<storage, read_write> reduce_scratch: array<ReducePartial>;
@group(0) @binding(6) var<storage, read_write> diag: GpuDiagnostics;

var<workgroup> sh_e_excl: array<vec2<f32>, 128>;
var<workgroup> sh_wxx: array<vec2<f32>, 128>;
var<workgroup> sh_wyy: array<vec2<f32>, 128>;
var<workgroup> sh_wzz: array<vec2<f32>, 128>;
var<workgroup> sh_wxy: array<vec2<f32>, 128>;
var<workgroup> sh_wxz: array<vec2<f32>, 128>;
var<workgroup> sh_wyz: array<vec2<f32>, 128>;

@compute @workgroup_size(128)
fn force_excl_coul(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(local_invocation_id) lid_v: vec3<u32>,
  @builtin(workgroup_id) wg_v: vec3<u32>
) {
  let lid = lid_v.x;
  let i = gid.x;

  var fx_df = vec2<f32>(0.0, 0.0);
  var fy_df = vec2<f32>(0.0, 0.0);
  var fz_df = vec2<f32>(0.0, 0.0);
  var e_df = vec2<f32>(0.0, 0.0);
  var wxx_df = vec2<f32>(0.0, 0.0);
  var wyy_df = vec2<f32>(0.0, 0.0);
  var wzz_df = vec2<f32>(0.0, 0.0);
  var wxy_df = vec2<f32>(0.0, 0.0);
  var wxz_df = vec2<f32>(0.0, 0.0);
  var wyz_df = vec2<f32>(0.0, 0.0);

  let coul_mode = (u.flags >> 5u) & 7u;

  if (sim_state.batch_aborted == 0u && i < u.n_atoms && (coul_mode == 3u || coul_mode == 4u || coul_mode == 5u)) {
    let pi = pos_buf[i];
    let qi = pi.hi.w;
    if (qi != 0.0) {
      let box_df = make_box_df(sim_state.h_col_hi, sim_state.h_col_lo, sim_state.hinv_row_hi, sim_state.hinv_row_lo);

      // Self-energy contribution (double-float to avoid bias across 10^5 kJ/mol cancellation).
      // Note: For PME (coul_mode == 5), analytical self-energy & neutralizing background energy/virial
      // are applied in `pme_reduce_pass2` so `coulLrKjMol` stays cleanly separated from `coulExclKjMol`.
      if (coul_mode == 3u) {
        let e_self_df = df_mul_f32(df_mul_f32(two_prod(qi, qi), u.coulomb_const), -0.5 * u.rf_crf);
        e_df = df_add(e_df, e_self_df);
      } else if (coul_mode == 4u) {
        let e_shift_df = df_add(vec2<f32>(u.rf_crf, 0.0), two_prod(u.rf_krf, u.rc));
        let a_inv_sqrt_pi = df_mul(vec2<f32>(u.ewald_beta, 0.0), vec2<f32>(INV_SQRT_PI, INV_SQRT_PI_LO));
        let pref_df = df_add(df_mul_f32(e_shift_df, 0.5), a_inv_sqrt_pi);
        let f_qq_self = df_mul_f32(two_prod(qi, qi), u.coulomb_const);
        e_df = df_sub(e_df, df_mul(f_qq_self, pref_df));
      }

      let start = excl_csr[i];
      let end = excl_csr[i + 1u];
      for (var k: u32 = start; k < end; k = k + 1u) {
        let j = excl_csr[u.excl_data_base + k];
        let pj = pos_buf[j];
        let qj = pj.hi.w;
        if (qj == 0.0) {
          continue;
        }
        let d_df = df_mic_vec3(pi.hi.xyz, pi.lo.xyz, pj.hi.xyz, pj.lo.xyz, box_df);
        let dx_df = d_df.x;
        let dy_df = d_df.y;
        let dz_df = d_df.z;
        let dx = dx_df.x;
        let dy = dy_df.x;
        let dz = dz_df.x;
        let r2 = dx * dx + dy * dy + dz * dz;
        let f_qq = u.coulomb_const * qi * qj;

        var v_ex_df = vec2<f32>(0.0, 0.0);
        var f_over_r: f32 = 0.0;
        if (coul_mode == 3u) {
          v_ex_df = vec2<f32>(f_qq * (u.rf_krf * r2 - u.rf_crf), 0.0);
          f_over_r = -2.0 * f_qq * u.rf_krf;
        } else if (coul_mode == 4u && r2 < u.rc2 && r2 > 0.0) {
          let r0 = sqrt(r2);
          let inv_r0 = 1.0 / r0;
          let r2_df = df_add(df_add(df_mul(dx_df, dx_df), df_mul(dy_df, dy_df)), df_mul(dz_df, dz_df));
          let y2_df = two_prod(inv_r0, inv_r0);
          let nr_err = df_sub(vec2<f32>(1.0, 0.0), df_mul(r2_df, y2_df)).x;
          let inv_r_df = quick_two_sum(inv_r0, 0.5 * inv_r0 * nr_err);
          let r_df = df_mul(r2_df, inv_r_df);
          let inv_r2 = inv_r_df.x * inv_r_df.x;
          let alpha = u.ewald_beta;
          let ar_df = df_mul_f32(r_df, alpha);
          let erfc_minus_1_df = df_sub(erfc_as_df(ar_df), vec2<f32>(1.0, 0.0));
          let exp_term = TWO_OVER_SQRT_PI * alpha * exp(-ar_df.x * ar_df.x);
          let f_qq_df = df_mul_f32(two_prod(qi, qj), u.coulomb_const);
          let term_df = df_add(
            df_sub(df_mul(inv_r_df, erfc_minus_1_df), vec2<f32>(u.rf_crf, 0.0)),
            df_mul_f32(df_sub(r_df, vec2<f32>(u.rc, 0.0)), u.rf_krf)
          );
          v_ex_df = df_mul(f_qq_df, term_df);
          f_over_r = f_qq * ((erfc_minus_1_df.x * inv_r_df.x + exp_term) * inv_r2 - u.rf_krf * inv_r_df.x);
        } else if (coul_mode == 5u && r2 > 0.0) {
          // SPME real-space reciprocal-leakage subtraction over all 1-2/1-3/1-4 excluded pairs:
          //   V_excl = -f * q_i * q_j * erf(beta * r) / r
          //   F_ij   =  f * q_i * q_j * ((2*beta/sqrt(pi))*exp(-beta^2*r^2) - erf(beta*r)/r) * r_ij / r^2
          let r0 = sqrt(r2);
          let inv_r0 = 1.0 / r0;
          let r2_df = df_add(df_add(df_mul(dx_df, dx_df), df_mul(dy_df, dy_df)), df_mul(dz_df, dz_df));
          let y2_df = two_prod(inv_r0, inv_r0);
          let nr_err = df_sub(vec2<f32>(1.0, 0.0), df_mul(r2_df, y2_df)).x;
          let inv_r_df = quick_two_sum(inv_r0, 0.5 * inv_r0 * nr_err);
          let r_df = df_mul(r2_df, inv_r_df);
          let beta = u.ewald_beta;
          let br_df = df_mul_f32(r_df, beta);
          let erf_br_df = erf_cody_df(br_df);
          let f_qq_df = df_mul_f32(two_prod(qi, qj), u.coulomb_const);
          v_ex_df = df_neg(df_mul(f_qq_df, df_mul(erf_br_df, inv_r_df)));
          if (br_df.x < 0.5) {
            // Cancellation-free Maclaurin series for -(beta/r^2)*(erf(x)/x - (2/sqrt(pi))*exp(-x^2))
            let x2 = br_df.x * br_df.x;
            let b3 = beta * beta * beta;
            let series = 0.333333343
              - x2 * (0.2
              - x2 * (0.0714285746
              - x2 * (0.0185185187
              - x2 * (0.00378787889
              - x2 * 0.00064102566))));
            f_over_r = -f_qq * b3 * (2.0 * TWO_OVER_SQRT_PI) * series;
          } else {
            let exp_df = df_exp(df_neg(df_mul(br_df, br_df)));
            let term = df_sub(
              df_mul_f32(exp_df, TWO_OVER_SQRT_PI * beta),
              df_mul(erf_br_df, inv_r_df)
            ).x;
            f_over_r = f_qq * term * (inv_r_df.x * inv_r_df.x);
          }
        }

        let fij_x = f_over_r * dx;
        let fij_y = f_over_r * dy;
        let fij_z = f_over_r * dz;

        fx_df = df_add_f32(fx_df, fij_x);
        fy_df = df_add_f32(fy_df, fij_y);
        fz_df = df_add_f32(fz_df, fij_z);

        // Symmetric exclusion list visits both (i,j) and (j,i) => factor 0.5
        e_df = df_add(e_df, df_mul_f32(v_ex_df, 0.5));
        wxx_df = df_add_f32(wxx_df, 0.5 * dx * fij_x);
        wyy_df = df_add_f32(wyy_df, 0.5 * dy * fij_y);
        wzz_df = df_add_f32(wzz_df, 0.5 * dz * fij_z);
        wxy_df = df_add_f32(wxy_df, 0.5 * dx * fij_y);
        wxz_df = df_add_f32(wxz_df, 0.5 * dx * fij_z);
        wyz_df = df_add_f32(wyz_df, 0.5 * dy * fij_z);
      }

      if (is_nan_or_inf(fx_df.x) || is_nan_or_inf(fy_df.x) || is_nan_or_inf(fz_df.x) || is_nan_or_inf(e_df.x)) {
        atomicAdd(&diag.nan_inf_detected, 1u);
      }

      let cur = force_buf[i];
      let nfx = df_add(vec2<f32>(cur.hi.x, cur.lo.x), fx_df);
      let nfy = df_add(vec2<f32>(cur.hi.y, cur.lo.y), fy_df);
      let nfz = df_add(vec2<f32>(cur.hi.z, cur.lo.z), fz_df);
      let nep = df_add(vec2<f32>(cur.hi.w, cur.lo.w), e_df);
      force_buf[i] = AtomForceDF(
        vec4<f32>(nfx.x, nfy.x, nfz.x, nep.x),
        vec4<f32>(nfx.y, nfy.y, nfz.y, nep.y)
      );
    }
  }

  sh_e_excl[lid] = e_df;
  sh_wxx[lid] = wxx_df;
  sh_wyy[lid] = wyy_df;
  sh_wzz[lid] = wzz_df;
  sh_wxy[lid] = wxy_df;
  sh_wxz[lid] = wxz_df;
  sh_wyz[lid] = wyz_df;

  for (var stride: u32 = 64u; stride > 0u; stride = stride >> 1u) {
    workgroupBarrier();
    if (lid < stride) {
      sh_e_excl[lid] = df_add(sh_e_excl[lid], sh_e_excl[lid + stride]);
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
      sh_e_excl[0], z,
      sh_wxx[0], sh_wyy[0], sh_wzz[0],
      sh_wxy[0], sh_wxz[0], sh_wyz[0],
      z, z
    );
  }
}
