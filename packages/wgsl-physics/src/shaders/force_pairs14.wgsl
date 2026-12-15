// Atom-Centric CSR 1-4 Pairs Kernel:
//   - mode 0 (GROMACS [ pairs ]): bare LJ (c6, c12, no cutoff/shift) + bare scaled Coulomb (fudge_qq * f * qi * qj / r)
//   - mode 1 (LAMMPS special_bonds): scaled NB LJ (with cutoff/modifier) + scaled Coulomb (works cleanly with DSF/excl decomposition)
// Tracks LJ-14 (e0) and Coulomb-14 (e1) separately for per-term energy oracle verification.
// Storage buffers: 7 (<= 8). Workgroup size: 128. Shared memory: 8.0 KiB (<= 16 KiB).

@group(0) @binding(0) var<uniform> u: SimUniforms;
@group(0) @binding(1) var<storage, read> pos_buf: array<AtomPosDF>;
@group(0) @binding(2) var<storage, read> sim_state: SimState;
@group(0) @binding(3) var<storage, read> term_csr: array<u32>;
@group(0) @binding(4) var<storage, read> term_data: array<Pair14Param>;
@group(0) @binding(5) var<storage, read_write> force_buf: array<AtomForceDF>;
@group(0) @binding(6) var<storage, read_write> reduce_scratch: array<ReducePartial>;
@group(0) @binding(7) var<storage, read_write> diag: GpuDiagnostics;

var<workgroup> sh_e_lj14: array<vec2<f32>, 128>;
var<workgroup> sh_e_qq14: array<vec2<f32>, 128>;
var<workgroup> sh_wxx: array<vec2<f32>, 128>;
var<workgroup> sh_wyy: array<vec2<f32>, 128>;
var<workgroup> sh_wzz: array<vec2<f32>, 128>;
var<workgroup> sh_wxy: array<vec2<f32>, 128>;
var<workgroup> sh_wxz: array<vec2<f32>, 128>;
var<workgroup> sh_wyz: array<vec2<f32>, 128>;

@compute @workgroup_size(128)
fn force_pairs14(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(local_invocation_id) lid_v: vec3<u32>,
  @builtin(workgroup_id) wg_v: vec3<u32>
) {
  let lid = lid_v.x;
  let atom_idx = gid.x;

  var fx_df = vec2<f32>(0.0, 0.0);
  var fy_df = vec2<f32>(0.0, 0.0);
  var fz_df = vec2<f32>(0.0, 0.0);
  var e_lj_df = vec2<f32>(0.0, 0.0);
  var e_qq_df = vec2<f32>(0.0, 0.0);
  var wxx_df = vec2<f32>(0.0, 0.0);
  var wyy_df = vec2<f32>(0.0, 0.0);
  var wzz_df = vec2<f32>(0.0, 0.0);
  var wxy_df = vec2<f32>(0.0, 0.0);
  var wxz_df = vec2<f32>(0.0, 0.0);
  var wyz_df = vec2<f32>(0.0, 0.0);

  if (sim_state.batch_aborted == 0u && atom_idx < u.n_atoms) {
    let start = term_csr[atom_idx];
    let end = term_csr[atom_idx + 1u];
    if (start < end) {
      let data_base = u.n_atoms + 1u;
      let box_df = make_box_df(sim_state.h_col_hi, sim_state.h_col_lo, sim_state.hinv_row_hi, sim_state.hinv_row_lo);

      let is_force_switch = (u.flags & 2u) != 0u;
      let is_force_shift = (u.flags & 16u) != 0u;
      let coul_mode = (u.flags >> 5u) & 7u;
      let r_switch2 = u.r_switch * u.r_switch;

      for (var t: u32 = start; t < end; t = t + 1u) {
        let ref_u = term_csr[data_base + t];
        let term_idx = ref_u >> 2u;
        let role = ref_u & 3u;
        let term = term_data[term_idx];

        let pa = pos_buf[term.atoms.x];
        let pb = pos_buf[term.atoms.y];
        let mode = term.atoms.z;

        let d_df = df_mic_vec3(pa.hi.xyz, pa.lo.xyz, pb.hi.xyz, pb.lo.xyz, box_df);
        let dx = d_df.x.x;
        let dy = d_df.y.x;
        let dz = d_df.z.x;
        let r2 = dx * dx + dy * dy + dz * dz;
        if (r2 <= 0.0) {
          atomicAdd(&diag.nan_inf_detected, 1u);
          continue;
        }
        if (mode == 1u && r2 >= u.rc2) {
          continue;
        }

        let inv_r2 = 1.0 / r2;
        let r = sqrt(r2);
        let inv_r = 1.0 / r;
        let c6 = term.params.x;
        let c12 = term.params.y;
        let fudge_qq = term.params.z;

        var v_lj: f32 = 0.0;
        var v_qq: f32 = 0.0;
        var f_over_r: f32 = 0.0;

        if (c6 != 0.0 || c12 != 0.0) {
          let inv_r6 = inv_r2 * inv_r2 * inv_r2;
          let inv_r12 = inv_r6 * inv_r6;
          if (mode == 0u) {
            // GROMACS bare 1-4 LJ (no cutoff/shift)
            v_lj = c12 * inv_r12 - c6 * inv_r6;
            f_over_r = f_over_r + (12.0 * c12 * inv_r12 - 6.0 * c6 * inv_r6) * inv_r2;
          } else {
            var phi6 = inv_r6 - u.c6_shift;
            var phi12 = inv_r12 - u.c12_shift;
            var psi6_over_r = 6.0 * inv_r6 * inv_r2;
            var psi12_over_r = 12.0 * inv_r12 * inv_r2;
            if (is_force_switch && r2 > r_switch2) {
              let s = r - u.r_switch;
              let s2 = s * s;
              let s3 = s2 * s;
              let s4 = s2 * s2;
              phi6 = phi6 - (u.a6 * (1.0 / 3.0)) * s3 - (u.b6 * 0.25) * s4;
              phi12 = phi12 - (u.a12 * (1.0 / 3.0)) * s3 - (u.b12 * 0.25) * s4;
              psi6_over_r = psi6_over_r + (u.a6 * s2 + u.b6 * s3) * inv_r;
              psi12_over_r = psi12_over_r + (u.a12 * s2 + u.b12 * s3) * inv_r;
            } else if (is_force_shift) {
              let dr = r - u.rc;
              phi6 = phi6 + u.a6 * dr;
              phi12 = phi12 + u.a12 * dr;
              psi6_over_r = psi6_over_r - u.a6 * inv_r;
              psi12_over_r = psi12_over_r - u.a12 * inv_r;
            }
            v_lj = c12 * phi12 - c6 * phi6;
            f_over_r = f_over_r + (c12 * psi12_over_r - c6 * psi6_over_r);
          }
        }

        let qa = pa.hi.w;
        let qb = pb.hi.w;
        if (fudge_qq != 0.0 && qa != 0.0 && qb != 0.0 && coul_mode != 0u) {
          let f_qq = fudge_qq * u.coulomb_const * qa * qb;
          if (mode == 1u && coul_mode == 2u) {
            v_qq = f_qq * (inv_r - u.rf_crf);
            f_over_r = f_over_r + f_qq * inv_r * inv_r2;
          } else {
            // Bare scaled 1-4 Coulomb (also exact for LAMMPS DSF since excl pass already added -erf/r - Bc + Ac*(r-rc)!)
            v_qq = f_qq * inv_r;
            f_over_r = f_over_r + f_qq * inv_r * inv_r2;
          }
        }

        let fa_x = f_over_r * dx;
        let fa_y = f_over_r * dy;
        let fa_z = f_over_r * dz;
        let sgn = select(-1.0, 1.0, role == 0u);
        fx_df = df_add_f32(fx_df, sgn * fa_x);
        fy_df = df_add_f32(fy_df, sgn * fa_y);
        fz_df = df_add_f32(fz_df, sgn * fa_z);

        if (role == 0u) {
          e_lj_df = df_add_f32(e_lj_df, v_lj);
          e_qq_df = df_add_f32(e_qq_df, v_qq);
          wxx_df = df_add_f32(wxx_df, dx * fa_x);
          wyy_df = df_add_f32(wyy_df, dy * fa_y);
          wzz_df = df_add_f32(wzz_df, dz * fa_z);
          wxy_df = df_add_f32(wxy_df, dx * fa_y);
          wxz_df = df_add_f32(wxz_df, dx * fa_z);
          wyz_df = df_add_f32(wyz_df, dy * fa_z);
        }
      }

      if (is_nan_or_inf(fx_df.x) || is_nan_or_inf(fy_df.x) || is_nan_or_inf(fz_df.x)) {
        atomicAdd(&diag.nan_inf_detected, 1u);
      }

      let cur = force_buf[atom_idx];
      let nfx = df_add(vec2<f32>(cur.hi.x, cur.lo.x), fx_df);
      let nfy = df_add(vec2<f32>(cur.hi.y, cur.lo.y), fy_df);
      let nfz = df_add(vec2<f32>(cur.hi.z, cur.lo.z), fz_df);
      let nep = df_add(vec2<f32>(cur.hi.w, cur.lo.w), df_add(e_lj_df, e_qq_df));
      force_buf[atom_idx] = AtomForceDF(
        vec4<f32>(nfx.x, nfy.x, nfz.x, nep.x),
        vec4<f32>(nfx.y, nfy.y, nfz.y, nep.y)
      );
    }
  }

  sh_e_lj14[lid] = e_lj_df;
  sh_e_qq14[lid] = e_qq_df;
  sh_wxx[lid] = wxx_df;
  sh_wyy[lid] = wyy_df;
  sh_wzz[lid] = wzz_df;
  sh_wxy[lid] = wxy_df;
  sh_wxz[lid] = wxz_df;
  sh_wyz[lid] = wyz_df;

  for (var stride: u32 = 64u; stride > 0u; stride = stride >> 1u) {
    workgroupBarrier();
    if (lid < stride) {
      sh_e_lj14[lid] = df_add(sh_e_lj14[lid], sh_e_lj14[lid + stride]);
      sh_e_qq14[lid] = df_add(sh_e_qq14[lid], sh_e_qq14[lid + stride]);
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
      sh_e_lj14[0], sh_e_qq14[0],
      sh_wxx[0], sh_wyy[0], sh_wzz[0],
      sh_wxy[0], sh_wxz[0], sh_wyz[0],
      z, z
    );
  }
}
