// Atom-Centric CSR Harmonic Bonds Kernel (zero float atomics, unbounded valence).
// Uses hi/lo double-float MIC separation and cancellation-free (r^2 - r0^2)/(r + r0) for stiff bonds.
// Storage buffers: 7 (<= 8). Workgroup size: 128. Shared memory: 7.0 KiB (<= 16 KiB).

@group(0) @binding(0) var<uniform> u: SimUniforms;
@group(0) @binding(1) var<storage, read> pos_buf: array<AtomPosDF>;
@group(0) @binding(2) var<storage, read> sim_state: SimState;
@group(0) @binding(3) var<storage, read> term_csr: array<u32>;
@group(0) @binding(4) var<storage, read> term_data: array<BondParam>;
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
fn force_bonds(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(local_invocation_id) lid_v: vec3<u32>,
  @builtin(workgroup_id) wg_v: vec3<u32>
) {
  let lid = lid_v.x;
  let atom_i = gid.x;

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

  if (sim_state.batch_aborted == 0u && atom_i < u.n_atoms) {
    let start = term_csr[atom_i];
    let end = term_csr[atom_i + 1u];
    if (start < end) {
      let data_base = u.n_atoms + 1u;
      let box_df = make_box_df(sim_state.h_col_hi, sim_state.h_col_lo, sim_state.hinv_row_hi, sim_state.hinv_row_lo);

      for (var k: u32 = start; k < end; k = k + 1u) {
        let ref_u = term_csr[data_base + k];
        let term_idx = ref_u >> 2u;
        let role = ref_u & 3u;
        let term = term_data[term_idx];
        let pa = pos_buf[term.atoms.x];
        let pb = pos_buf[term.atoms.y];

        let d_df = df_mic_vec3(pa.hi.xyz, pa.lo.xyz, pb.hi.xyz, pb.lo.xyz, box_df);
        let dx_df = d_df.x;
        let dy_df = d_df.y;
        let dz_df = d_df.z;

        let r2_df = df_add(df_add(df_mul(dx_df, dx_df), df_mul(dy_df, dy_df)), df_mul(dz_df, dz_df));
        let r2 = r2_df.x;
        if (r2 <= 0.0) {
          atomicAdd(&diag.nan_inf_detected, 1u);
          continue;
        }
        let r = sqrt(r2);
        let r0_df = vec2<f32>(term.params.x, term.params.z);
        let kb = term.params.y;
        // Cancellation-free dr = (r^2 - r0^2) / (r + r0) in double-float
        let r0_sq_df = df_mul(r0_df, r0_df);
        let dr = df_sub(r2_df, r0_sq_df).x / (r + r0_df.x);
        let f_over_r = -kb * dr / r;

        let dx = dx_df.x;
        let dy = dy_df.x;
        let dz = dz_df.x;
        let fa_x = f_over_r * dx;
        let fa_y = f_over_r * dy;
        let fa_z = f_over_r * dz;

        let sgn = select(-1.0, 1.0, role == 0u);
        fx_df = df_add_f32(fx_df, sgn * fa_x);
        fy_df = df_add_f32(fy_df, sgn * fa_y);
        fz_df = df_add_f32(fz_df, sgn * fa_z);

        // Energy & virial counted exactly once per bond (by role == 0 atom).
        if (role == 0u) {
          e_df = df_add_f32(e_df, 0.5 * kb * dr * dr);
          wxx_df = df_add_f32(wxx_df, dx * fa_x);
          wyy_df = df_add_f32(wyy_df, dy * fa_y);
          wzz_df = df_add_f32(wzz_df, dz * fa_z);
          wxy_df = df_add_f32(wxy_df, dx * fa_y);
          wxz_df = df_add_f32(wxz_df, dx * fa_z);
          wyz_df = df_add_f32(wyz_df, dy * fa_z);
        }
      }

      if (is_nan_or_inf(fx_df.x) || is_nan_or_inf(fy_df.x) || is_nan_or_inf(fz_df.x) || is_nan_or_inf(e_df.x)) {
        atomicAdd(&diag.nan_inf_detected, 1u);
      }

      let cur = force_buf[atom_i];
      let nfx = df_add(vec2<f32>(cur.hi.x, cur.lo.x), fx_df);
      let nfy = df_add(vec2<f32>(cur.hi.y, cur.lo.y), fy_df);
      let nfz = df_add(vec2<f32>(cur.hi.z, cur.lo.z), fz_df);
      let nep = df_add(vec2<f32>(cur.hi.w, cur.lo.w), e_df);
      force_buf[atom_i] = AtomForceDF(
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
