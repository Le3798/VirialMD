// Atom-Centric CSR Harmonic (funct=1) & Urey-Bradley (funct=5) Angles Kernel.
// Computes 3-body virial strictly from relative minimum-image vectors to central atom j:
//   W = r_ij (x) F_i + r_kj (x) F_k  (never wrapped atomic positions!).
// Storage buffers: 7 (<= 8). Workgroup size: 128. Shared memory: 7.0 KiB (<= 16 KiB).

@group(0) @binding(0) var<uniform> u: SimUniforms;
@group(0) @binding(1) var<storage, read> pos_buf: array<AtomPosDF>;
@group(0) @binding(2) var<storage, read> sim_state: SimState;
@group(0) @binding(3) var<storage, read> term_csr: array<u32>;
@group(0) @binding(4) var<storage, read> term_data: array<AngleParam>;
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
fn force_angles(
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

        let rij_df = df_mic_vec3(pi.hi.xyz, pi.lo.xyz, pj.hi.xyz, pj.lo.xyz, box_df);
        let rkj_df = df_mic_vec3(pk.hi.xyz, pk.lo.xyz, pj.hi.xyz, pj.lo.xyz, box_df);
        let rij = vec3<f32>(rij_df.x.x, rij_df.y.x, rij_df.z.x);
        let rkj = vec3<f32>(rkj_df.x.x, rkj_df.y.x, rkj_df.z.x);

        let rij2 = dot(rij, rij);
        let rkj2 = dot(rkj, rkj);
        if (rij2 <= 0.0 || rkj2 <= 0.0) {
          atomicAdd(&diag.nan_inf_detected, 1u);
          continue;
        }

        let n_cross = cross(rij, rkj);
        let n_len = length(n_cross);
        let d_dot = dot(rij, rkj);
        // Accurate angle in [0, pi] without acos cancellation near 0 or pi
        let theta = atan2(n_len, d_dot);
        let theta0 = term.params.x;
        let k_theta = term.params.y;
        let dth = theta - theta0;
        let dv_dth = k_theta * dth;

        var fi = vec3<f32>(0.0, 0.0, 0.0);
        var fk = vec3<f32>(0.0, 0.0, 0.0);
        if (n_len > 1e-12) {
          let inv_n = 1.0 / n_len;
          // dtheta/dr_i = (r_ij x (r_ij x r_kj)) / (|r_ij|^2 * |r_ij x r_kj|)
          // dtheta/dr_k = ((r_ij x r_kj) x r_kj) / (|r_kj|^2 * |r_ij x r_kj|)
          fi = (-dv_dth * inv_n / rij2) * cross(rij, n_cross);
          fk = (-dv_dth * inv_n / rkj2) * cross(n_cross, rkj);
        }

        var v_ang = 0.5 * k_theta * dth * dth;

        // Optional Urey-Bradley 1-3 bond term (funct == 5)
        if (term.atoms.w == 5u && term.params.w != 0.0) {
          let rik = rij - rkj;
          let rik_len = length(rik);
          if (rik_len > 0.0) {
            let dr_ub = rik_len - term.params.z;
            let k_ub = term.params.w;
            let fub = (-k_ub * dr_ub / rik_len) * rik;
            fi = fi + fub;
            fk = fk - fub;
            v_ang = v_ang + 0.5 * k_ub * dr_ub * dr_ub;
          }
        }

        let fj = -(fi + fk);
        var f_self = fi;
        if (role == 1u) {
          f_self = fj;
        } else if (role == 2u) {
          f_self = fk;
        }

        fx_df = df_add_f32(fx_df, f_self.x);
        fy_df = df_add_f32(fy_df, f_self.y);
        fz_df = df_add_f32(fz_df, f_self.z);

        // Energy & 3-body relative-MIC virial counted once per angle (role == 0).
        if (role == 0u) {
          e_df = df_add_f32(e_df, v_ang);
          wxx_df = df_add_f32(wxx_df, rij.x * fi.x + rkj.x * fk.x);
          wyy_df = df_add_f32(wyy_df, rij.y * fi.y + rkj.y * fk.y);
          wzz_df = df_add_f32(wzz_df, rij.z * fi.z + rkj.z * fk.z);
          wxy_df = df_add_f32(wxy_df, rij.x * fi.y + rkj.x * fk.y);
          wxz_df = df_add_f32(wxz_df, rij.x * fi.z + rkj.x * fk.z);
          wyz_df = df_add_f32(wyz_df, rij.y * fi.z + rkj.y * fk.z);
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
