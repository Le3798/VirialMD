// Non-bonded Force Kernel (LJ: Force-switch, Potential-shift, Force-shift/linear, Cut-off;
// Coulomb: None, Cut-off, Potential-shift, GROMACS Reaction-Field, LAMMPS DSF)
// + Deterministic Pass-1 Workgroup Tree Reduction (E_lj, E_coul_sr, and internal virial tensor W).
//
// Invariants:
// - Pairwise separation & orthorhombic MIC in hi/lo double-float before narrowing to f32
//   => exact antisymmetry F_ij = -F_ji.
// - Per-atom neighbor CSR slice sorted ascending => bitwise-identical summation order.
// - Strict `if (r2 < u.rc2)` cutoff guard => skin neighbors contribute exact zero.
// - Compensated double-float force, energy, and virial accumulation.
// - Storage buffers: 8 (<= 8). Workgroup size: 128 (<= 256). Shared memory: 8.0 KiB (<= 16 KiB).

@group(0) @binding(0) var<uniform> u: SimUniforms;
@group(0) @binding(1) var<storage, read> pos_buf: array<AtomPosDF>;
@group(0) @binding(2) var<storage, read> sim_state: SimState;
@group(0) @binding(3) var<storage, read> nb_pair_params: array<NbPairParam>;
@group(0) @binding(4) var<storage, read> nlist_offsets: array<u32>;
@group(0) @binding(5) var<storage, read> nlist_indices: array<u32>;
@group(0) @binding(6) var<storage, read_write> force_buf: array<AtomForceDF>;
@group(0) @binding(7) var<storage, read_write> reduce_scratch: array<ReducePartial>;
@group(0) @binding(8) var<storage, read_write> diag: GpuDiagnostics;

var<workgroup> sh_e_lj: array<vec2<f32>, 128>;
var<workgroup> sh_e_coul: array<vec2<f32>, 128>;
var<workgroup> sh_wxx: array<vec2<f32>, 128>;
var<workgroup> sh_wyy: array<vec2<f32>, 128>;
var<workgroup> sh_wzz: array<vec2<f32>, 128>;
var<workgroup> sh_wxy: array<vec2<f32>, 128>;
var<workgroup> sh_wxz: array<vec2<f32>, 128>;
var<workgroup> sh_wyz: array<vec2<f32>, 128>;

@compute @workgroup_size(128)
fn force_nb(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(local_invocation_id) lid_v: vec3<u32>,
  @builtin(workgroup_id) wg_v: vec3<u32>
) {
  let lid = lid_v.x;
  let i = gid.x;

  var fx_df = vec2<f32>(0.0, 0.0);
  var fy_df = vec2<f32>(0.0, 0.0);
  var fz_df = vec2<f32>(0.0, 0.0);
  var e_lj_df = vec2<f32>(0.0, 0.0);
  var e_coul_df = vec2<f32>(0.0, 0.0);
  var wxx_df = vec2<f32>(0.0, 0.0);
  var wyy_df = vec2<f32>(0.0, 0.0);
  var wzz_df = vec2<f32>(0.0, 0.0);
  var wxy_df = vec2<f32>(0.0, 0.0);
  var wxz_df = vec2<f32>(0.0, 0.0);
  var wyz_df = vec2<f32>(0.0, 0.0);

  if (sim_state.batch_aborted == 0u && i < u.n_atoms) {
    let pi = pos_buf[i];
    let qi = pi.hi.w;
    let type_i = bitcast<u32>(pi.lo.w);
    let box_df = make_box_df(sim_state.h_col_hi, sim_state.h_col_lo, sim_state.hinv_row_hi, sim_state.hinv_row_lo);

    let is_force_switch = (u.flags & 2u) != 0u;
    let is_force_shift = (u.flags & 16u) != 0u;
    let is_coul_shift = (u.flags & 8192u) != 0u;
    let coul_mode = (u.flags >> 5u) & 7u;
    let has_coul_i = (coul_mode != 0u) && (qi != 0.0);

    let r_switch2 = u.r_switch * u.r_switch;
    let start = nlist_offsets[i];
    let end = nlist_offsets[i + 1u];

    for (var k: u32 = start; k < end; k = k + 1u) {
      let j = nlist_indices[k];
      let pj = pos_buf[j];

      // Exact antisymmetric hi/lo separation + orthorhombic/triclinic Wigner-Seitz PBC wrap.
      let d_df = df_mic_vec3(pi.hi.xyz, pi.lo.xyz, pj.hi.xyz, pj.lo.xyz, box_df);
      let dx_df = d_df.x;
      let dy_df = d_df.y;
      let dz_df = d_df.z;
      let dx = dx_df.x;
      let dy = dy_df.x;
      let dz = dz_df.x;
      let r2 = dx * dx + dy * dy + dz * dz;

      if (r2 < u.rc2) {
        if (r2 <= 0.0) {
          atomicAdd(&diag.nan_inf_detected, 1u);
          continue;
        }
        let type_j = bitcast<u32>(pj.lo.w);
        let pair = nb_pair_params[type_i * u.n_types + type_j];
        let qj = pj.hi.w;

        let inv_r2 = 1.0 / r2;
        var f_over_r: f32 = 0.0;
        var v_lj: f32 = 0.0;
        var v_coul_df = vec2<f32>(0.0, 0.0);

        // 1. Lennard-Jones contribution (skip when both c6 and c12 are zero, e.g. water H)
        if (pair.c6 != 0.0 || pair.c12 != 0.0) {
          let inv_r6 = inv_r2 * inv_r2 * inv_r2;
          let inv_r12 = inv_r6 * inv_r6;

          var phi6 = inv_r6 - u.c6_shift;
          var phi12 = inv_r12 - u.c12_shift;
          var psi6_over_r = 6.0 * inv_r6 * inv_r2;
          var psi12_over_r = 12.0 * inv_r12 * inv_r2;

          if (is_force_switch && r2 > r_switch2) {
            let r = sqrt(r2);
            let inv_r = 1.0 / r;
            let s = r - u.r_switch;
            let s2 = s * s;
            let s3 = s2 * s;
            let s4 = s2 * s2;

            phi6 = phi6 - (u.a6 * (1.0 / 3.0)) * s3 - (u.b6 * 0.25) * s4;
            phi12 = phi12 - (u.a12 * (1.0 / 3.0)) * s3 - (u.b12 * 0.25) * s4;

            psi6_over_r = psi6_over_r + (u.a6 * s2 + u.b6 * s3) * inv_r;
            psi12_over_r = psi12_over_r + (u.a12 * s2 + u.b12 * s3) * inv_r;
          } else if (is_force_shift) {
            // Linear force-shift (lj/smooth/linear): u.a6 = 6*rc^-7, u.a12 = 12*rc^-13, c_shift = rc^-p
            let r = sqrt(r2);
            let inv_r = 1.0 / r;
            let dr = r - u.rc;
            phi6 = phi6 + u.a6 * dr;
            phi12 = phi12 + u.a12 * dr;
            psi6_over_r = psi6_over_r - u.a6 * inv_r;
            psi12_over_r = psi12_over_r - u.a12 * inv_r;
          }

          v_lj = pair.c12 * phi12 - pair.c6 * phi6;
          f_over_r = f_over_r + (pair.c12 * psi12_over_r - pair.c6 * psi6_over_r);
        }

        // 2. Short-range Coulomb electrostatics (with double-float inv_r energy accuracy against sign cancellation)
        if (has_coul_i && qj != 0.0) {
          let f_qq = u.coulomb_const * qi * qj;
          let r = sqrt(r2);
          let inv_r = 1.0 / r;
          if (coul_mode == 1u) {
            // Plain truncated Coulomb (lj/cut/coul/cut) with 1-step df Newton inv_r refinement
            let r2_df = df_add(df_add(df_mul(dx_df, dx_df), df_mul(dy_df, dy_df)), df_mul(dz_df, dz_df));
            let y2_df = two_prod(inv_r, inv_r);
            let nr_err = df_sub(vec2<f32>(1.0, 0.0), df_mul(r2_df, y2_df)).x;
            let inv_r_df = quick_two_sum(inv_r, 0.5 * inv_r * nr_err);
            let f_qq_df = df_mul_f32(two_prod(qi, qj), u.coulomb_const);
            v_coul_df = df_mul(f_qq_df, inv_r_df);
            f_over_r = f_over_r + f_qq * inv_r * inv_r2;
          } else if (coul_mode == 2u) {
            // Potential-shifted Coulomb (rf_crf stores 1/rc)
            let r2_df = df_add(df_add(df_mul(dx_df, dx_df), df_mul(dy_df, dy_df)), df_mul(dz_df, dz_df));
            let y2_df = two_prod(inv_r, inv_r);
            let nr_err = df_sub(vec2<f32>(1.0, 0.0), df_mul(r2_df, y2_df)).x;
            let inv_r_df = quick_two_sum(inv_r, 0.5 * inv_r * nr_err);
            let f_qq_df = df_mul_f32(two_prod(qi, qj), u.coulomb_const);
            v_coul_df = df_mul(f_qq_df, df_sub(inv_r_df, vec2<f32>(u.rf_crf, 0.0)));
            f_over_r = f_over_r + f_qq * inv_r * inv_r2;
          } else if (coul_mode == 3u) {
            // GROMACS-exact Reaction-Field (k_rf, c_rf)
            v_coul_df = vec2<f32>(f_qq * (inv_r + u.rf_krf * r2 - u.rf_crf), 0.0);
            f_over_r = f_over_r + f_qq * (inv_r * inv_r2 - 2.0 * u.rf_krf);
          } else if (coul_mode == 4u) {
            // Fennell-Gezelter / LAMMPS coul/dsf (ewald_beta = alpha, rf_krf = A_c, rf_crf = B_c)
            let r2_df = df_add(df_add(df_mul(dx_df, dx_df), df_mul(dy_df, dy_df)), df_mul(dz_df, dz_df));
            let y2_df = two_prod(inv_r, inv_r);
            let nr_err = df_sub(vec2<f32>(1.0, 0.0), df_mul(r2_df, y2_df)).x;
            let inv_r_df = quick_two_sum(inv_r, 0.5 * inv_r * nr_err);
            let r_df = df_mul(r2_df, inv_r_df);
            let alpha = u.ewald_beta;
            let ar = alpha * r_df.x;
            let erfc_ar = erfc_f32(ar);
            let exp_term = TWO_OVER_SQRT_PI * alpha * exp(-ar * ar);
            let f_qq_df = df_mul_f32(two_prod(qi, qj), u.coulomb_const);
            let term_df = df_add(
              df_sub(df_mul_f32(inv_r_df, erfc_ar), vec2<f32>(u.rf_crf, 0.0)),
              df_mul_f32(df_sub(r_df, vec2<f32>(u.rc, 0.0)), u.rf_krf)
            );
            v_coul_df = df_mul(f_qq_df, term_df);
            f_over_r = f_over_r + f_qq * ((erfc_ar * inv_r_df.x + exp_term) * inv_r2 - u.rf_krf * inv_r_df.x);
          } else if (coul_mode == 5u) {
            // SPME direct-space Coulomb: V = f*qi*qj*(erfc(beta*r)/r [- erfc(beta*rc)/rc])
            let r2_df = df_add(df_add(df_mul(dx_df, dx_df), df_mul(dy_df, dy_df)), df_mul(dz_df, dz_df));
            let y2_df = two_prod(inv_r, inv_r);
            let nr_err = df_sub(vec2<f32>(1.0, 0.0), df_mul(r2_df, y2_df)).x;
            let inv_r_df = quick_two_sum(inv_r, 0.5 * inv_r * nr_err);
            let r_df = df_mul(r2_df, inv_r_df);
            let beta = u.ewald_beta;
            let br_df = df_mul_f32(r_df, beta);
            let erfc_br_df = erfc_cody_df(br_df);
            let ysq = floor(br_df.x * 16.0) * 0.0625;
            let ex_br = exp(-ysq * ysq) * exp(-(br_df.x - ysq) * (br_df.x + ysq));
            let exp_term = TWO_OVER_SQRT_PI * beta * ex_br;
            let f_qq_df = df_mul_f32(two_prod(qi, qj), u.coulomb_const);
            var pot_term = df_mul(erfc_br_df, inv_r_df);
            if (is_coul_shift) {
              pot_term = df_sub(pot_term, vec2<f32>(u.rf_crf, 0.0));
            }
            v_coul_df = df_mul(f_qq_df, pot_term);
            f_over_r = f_over_r + f_qq * (erfc_br_df.x * inv_r_df.x + exp_term) * inv_r2;
          }
        }

        let fij_x = f_over_r * dx;
        let fij_y = f_over_r * dy;
        let fij_z = f_over_r * dz;

        fx_df = df_add_f32(fx_df, fij_x);
        fy_df = df_add_f32(fy_df, fij_y);
        fz_df = df_add_f32(fz_df, fij_z);

        // Full neighbor list visits (i, j) and (j, i), so accumulate 0.5 * energy and 0.5 * virial.
        e_lj_df = df_add_f32(e_lj_df, 0.5 * v_lj);
        e_coul_df = df_add(e_coul_df, df_mul_f32(v_coul_df, 0.5));
        wxx_df = df_add_f32(wxx_df, 0.5 * dx * fij_x);
        wyy_df = df_add_f32(wyy_df, 0.5 * dy * fij_y);
        wzz_df = df_add_f32(wzz_df, 0.5 * dz * fij_z);
        wxy_df = df_add_f32(wxy_df, 0.5 * dx * fij_y);
        wxz_df = df_add_f32(wxz_df, 0.5 * dx * fij_z);
        wyz_df = df_add_f32(wyz_df, 0.5 * dy * fij_z);
      }
    }

    if (
      is_nan_or_inf(fx_df.x) || is_nan_or_inf(fy_df.x) ||
      is_nan_or_inf(fz_df.x) || is_nan_or_inf(e_lj_df.x) || is_nan_or_inf(e_coul_df.x)
    ) {
      atomicAdd(&diag.nan_inf_detected, 1u);
    }

    let e_atom_df = df_add(e_lj_df, e_coul_df);
    force_buf[i] = AtomForceDF(
      vec4<f32>(fx_df.x, fy_df.x, fz_df.x, e_atom_df.x),
      vec4<f32>(fx_df.y, fy_df.y, fz_df.y, e_atom_df.y)
    );
  }

  // Deterministic Pass-1 fixed-order binary tree reduction within workgroup.
  sh_e_lj[lid] = e_lj_df;
  sh_e_coul[lid] = e_coul_df;
  sh_wxx[lid] = wxx_df;
  sh_wyy[lid] = wyy_df;
  sh_wzz[lid] = wzz_df;
  sh_wxy[lid] = wxy_df;
  sh_wxz[lid] = wxz_df;
  sh_wyz[lid] = wyz_df;

  for (var stride: u32 = 64u; stride > 0u; stride = stride >> 1u) {
    workgroupBarrier();
    if (lid < stride) {
      sh_e_lj[lid] = df_add(sh_e_lj[lid], sh_e_lj[lid + stride]);
      sh_e_coul[lid] = df_add(sh_e_coul[lid], sh_e_coul[lid + stride]);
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
      sh_e_lj[0], sh_e_coul[0],
      sh_wxx[0], sh_wyy[0], sh_wzz[0],
      sh_wxy[0], sh_wxz[0], sh_wyz[0],
      z, z
    );
  }
}
