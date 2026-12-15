// Atom-Centric CSR Proper Dihedrals Kernel:
//   - funct 1 & 9 (periodic / multi-term periodic): V = k_phi * (1 + cos(n * phi - phi_s))
//   - funct 3 (Ryckaert-Bellemans): V = sum_{m=0}^5 C_m * (-cos(phi))^m  (polymer psi = phi - pi)
// Singularity-free Blondel & Karplus (1996) gradients + relative-MIC 4-body virial:
//   W = r_ij (x) F_i + r_kj (x) F_k + (r_lk + r_kj) (x) F_l
// Storage buffers: 7 (<= 8). Workgroup size: 128. Shared memory: 7.0 KiB (<= 16 KiB).

@group(0) @binding(0) var<uniform> u: SimUniforms;
@group(0) @binding(1) var<storage, read> pos_buf: array<AtomPosDF>;
@group(0) @binding(2) var<storage, read> sim_state: SimState;
@group(0) @binding(3) var<storage, read> term_csr: array<u32>;
@group(0) @binding(4) var<storage, read> term_data: array<ProperDihParam>;
@group(0) @binding(5) var<storage, read_write> force_buf: array<AtomForceDF>;
@group(0) @binding(6) var<storage, read_write> reduce_scratch: array<ReducePartial>;
@group(0) @binding(7) var<storage, read_write> diag: GpuDiagnostics;

var<workgroup> sh_e: array<vec2<f32>, 128>;
var<workgroup> sh_wxx: array<vec2<f32>, 128>;
var<workgroup> sh_wyy: array<vec2<f32>, 128>;
var<workgroup> sh_wzz: array<vec2<f32>, 128>;
var<workgroup> sh_wxy: array<vec2<f32>, 128>;
var<workgroup> sh_wxz: array<vec2<f32>, 128>;
var<workgroup> sh_wyz: array<vec2<f32>, 128>;

@compute @workgroup_size(128)
fn force_dihedrals_proper(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(local_invocation_id) lid_v: vec3<u32>,
  @builtin(workgroup_id) wg_v: vec3<u32>
) {
  let lid = lid_v.x;
  let atom_idx = gid.x;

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

  if (sim_state.batch_aborted == 0u && atom_idx < u.n_atoms) {
    let start = term_csr[atom_idx];
    let end = term_csr[atom_idx + 1u];
    if (start < end) {
      let data_base = u.n_atoms + 1u;
      let box_df = make_box_df(sim_state.h_col_hi, sim_state.h_col_lo, sim_state.hinv_row_hi, sim_state.hinv_row_lo);

      for (var t: u32 = start; t < end; t = t + 1u) {
        let ref_u = term_csr[data_base + t];
        let term_idx = ref_u >> 2u;
        let role = ref_u & 3u;
        let term = term_data[term_idx];

        let pi = pos_buf[term.atoms.x];
        let pj = pos_buf[term.atoms.y];
        let pk = pos_buf[term.atoms.z];
        let pl = pos_buf[term.atoms.w];

        // Blondel-Karplus vectors: F = r_i - r_j, G = r_j - r_k, H = r_l - r_k
        let F_df = df_mic_vec3(pi.hi.xyz, pi.lo.xyz, pj.hi.xyz, pj.lo.xyz, box_df);
        let G_df = df_mic_vec3(pj.hi.xyz, pj.lo.xyz, pk.hi.xyz, pk.lo.xyz, box_df);
        let H_df = df_mic_vec3(pl.hi.xyz, pl.lo.xyz, pk.hi.xyz, pk.lo.xyz, box_df);
        let Fv = vec3<f32>(F_df.x.x, F_df.y.x, F_df.z.x);
        let Gv = vec3<f32>(G_df.x.x, G_df.y.x, G_df.z.x);
        let Hv = vec3<f32>(H_df.x.x, H_df.y.x, H_df.z.x);

        let A = cross(Fv, Gv);
        let B = cross(Hv, Gv);
        let a2 = dot(A, A);
        let b2 = dot(B, B);
        let g2 = dot(Gv, Gv);
        if (a2 <= 1e-20 || b2 <= 1e-20 || g2 <= 1e-20) {
          continue;
        }

        let g_len = sqrt(g2);
        let sin_num = dot(cross(B, A), Gv) / g_len;
        let cos_num = dot(A, B);
        let phi = atan2(sin_num, cos_num);

        let funct = term.kind_mult.x;
        var v_dih: f32 = 0.0;
        var dv_dphi: f32 = 0.0;

        if (funct == 3u) {
          // Ryckaert-Bellemans: x = cos(phi - pi) = -cos(phi), dx/dphi = sin(phi)
          let x = -cos(phi);
          let c0 = term.p0.x;
          let c1 = term.p0.y;
          let c2 = term.p0.z;
          let c3 = term.p0.w;
          let c4 = term.p1.x;
          let c5 = term.p1.y;
          v_dih = c0 + x * (c1 + x * (c2 + x * (c3 + x * (c4 + x * c5))));
          let dv_dx = c1 + x * (2.0 * c2 + x * (3.0 * c3 + x * (4.0 * c4 + x * 5.0 * c5)));
          dv_dphi = dv_dx * sin(phi);
        } else {
          // Periodic (funct 1) or multi-term periodic (funct 9)
          let mult = f32(term.kind_mult.y);
          let phi_s = term.p0.x;
          let k_phi = term.p0.y;
          let arg = mult * phi - phi_s;
          v_dih = k_phi * (1.0 + cos(arg));
          dv_dphi = -k_phi * mult * sin(arg);
        }

        let inv_g2 = 1.0 / g2;
        let fi = (dv_dphi * g_len / a2) * A;
        let fl = (-dv_dphi * g_len / b2) * B;
        let fg = dot(Fv, Gv) * inv_g2;
        let hg = dot(Hv, Gv) * inv_g2;
        let fj = -(1.0 + fg) * fi - hg * fl;
        let fk = fg * fi + (hg - 1.0) * fl;

        var f_self = fi;
        if (role == 1u) {
          f_self = fj;
        } else if (role == 2u) {
          f_self = fk;
        } else if (role == 3u) {
          f_self = fl;
        }

        fx_df = df_add_f32(fx_df, f_self.x);
        fy_df = df_add_f32(fy_df, f_self.y);
        fz_df = df_add_f32(fz_df, f_self.z);

        // Energy & 4-body relative-MIC virial counted once per term (role == 0).
        if (role == 0u) {
          e_df = df_add_f32(e_df, v_dih);
          let rkj = -Gv;
          let rlj = Hv + rkj; // r_lk + r_kj
          wxx_df = df_add_f32(wxx_df, Fv.x * fi.x + rkj.x * fk.x + rlj.x * fl.x);
          wyy_df = df_add_f32(wyy_df, Fv.y * fi.y + rkj.y * fk.y + rlj.y * fl.y);
          wzz_df = df_add_f32(wzz_df, Fv.z * fi.z + rkj.z * fk.z + rlj.z * fl.z);
          wxy_df = df_add_f32(wxy_df, Fv.x * fi.y + rkj.x * fk.y + rlj.x * fl.y);
          wxz_df = df_add_f32(wxz_df, Fv.x * fi.z + rkj.x * fk.z + rlj.x * fl.z);
          wyz_df = df_add_f32(wyz_df, Fv.y * fi.z + rkj.y * fk.z + rlj.y * fl.z);
        }
      }

      if (is_nan_or_inf(fx_df.x) || is_nan_or_inf(fy_df.x) || is_nan_or_inf(fz_df.x) || is_nan_or_inf(e_df.x)) {
        atomicAdd(&diag.nan_inf_detected, 1u);
      }

      let cur = force_buf[atom_idx];
      let nfx = df_add(vec2<f32>(cur.hi.x, cur.lo.x), fx_df);
      let nfy = df_add(vec2<f32>(cur.hi.y, cur.lo.y), fy_df);
      let nfz = df_add(vec2<f32>(cur.hi.z, cur.lo.z), fz_df);
      let nep = df_add(vec2<f32>(cur.hi.w, cur.lo.w), e_df);
      force_buf[atom_idx] = AtomForceDF(
        vec4<f32>(nfx.x, nfy.x, nfz.x, nep.x),
        vec4<f32>(nfx.y, nfy.y, nfz.y, nep.y)
      );
    }
  }

  sh_e[lid] = e_df;
  sh_wxx[lid] = wxx_df;
  sh_wyy[lid] = wyy_df;
  sh_wzz[lid] = wzz_df;
  sh_wxy[lid] = wxy_df;
  sh_wxz[lid] = wxz_df;
  sh_wyz[lid] = wyz_df;

  for (var stride: u32 = 64u; stride > 0u; stride = stride >> 1u) {
    workgroupBarrier();
    if (lid < stride) {
      sh_e[lid] = df_add(sh_e[lid], sh_e[lid + stride]);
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
      sh_e[0], z,
      sh_wxx[0], sh_wyy[0], sh_wzz[0],
      sh_wxy[0], sh_wxz[0], sh_wyz[0],
      z, z
    );
  }
}
