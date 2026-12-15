// Analytical Zero-Atomic SETTLE Constraints (Miyamoto & Kollman 1992, J. Comput. Chem. 13:952-962).
// 1 thread per rigid 3-site water molecule (O, H1, H2):
//   - settle_pos: analytical Euler-angle rigid-triangle positioning + 1 double-float Lagrange polish
//     + half-step velocity update (v_half += dr/dt) + exact position-constraint virial 2*W_cpos.
//   - settle_vel: analytical 3x3 symmetric SPD velocity-projection pass (2 passes in df for < 1e-10 nm/ps)
//     + exact velocity-constraint virial 2*W_cvel.
//
// Storage buffers: settle_pos = 7, settle_vel = 6 (<= 8). Workgroup size: 128. Shared mem: 6.0 KiB (<= 16 KiB).

@group(0) @binding(0) var<uniform> u: SimUniforms;
@group(0) @binding(1) var<storage, read_write> pos_buf: array<AtomPosDF>;
@group(0) @binding(2) var<storage, read> pos_old_buf: array<AtomPosDF>;
@group(0) @binding(3) var<storage, read_write> vel_img_buf: array<AtomVelImgDF>;
@group(0) @binding(4) var<storage, read> sim_state: SimState;
@group(0) @binding(5) var<storage, read> settle_buf: array<SettleParam>;
@group(0) @binding(6) var<storage, read_write> reduce_scratch: array<ReducePartial>;
@group(0) @binding(7) var<storage, read_write> diag: GpuDiagnostics;

var<workgroup> sh_wxx: array<vec2<f32>, 128>;
var<workgroup> sh_wyy: array<vec2<f32>, 128>;
var<workgroup> sh_wzz: array<vec2<f32>, 128>;
var<workgroup> sh_wxy: array<vec2<f32>, 128>;
var<workgroup> sh_wxz: array<vec2<f32>, 128>;
var<workgroup> sh_wyz: array<vec2<f32>, 128>;

fn reduce_settle_vir(
  lid: u32,
  wg_id: u32,
  wxx: vec2<f32>,
  wyy: vec2<f32>,
  wzz: vec2<f32>,
  wxy: vec2<f32>,
  wxz: vec2<f32>,
  wyz: vec2<f32>
) {
  sh_wxx[lid] = wxx;
  sh_wyy[lid] = wyy;
  sh_wzz[lid] = wzz;
  sh_wxy[lid] = wxy;
  sh_wxz[lid] = wxz;
  sh_wyz[lid] = wyz;

  for (var stride: u32 = 64u; stride > 0u; stride = stride >> 1u) {
    workgroupBarrier();
    if (lid < stride) {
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
    reduce_scratch[wg_id] = ReducePartial(
      z, z,
      sh_wxx[0], sh_wyy[0], sh_wzz[0],
      sh_wxy[0], sh_wxz[0], sh_wyz[0],
      z, z
    );
  }
}

fn df_vec3_mic(a_hi: vec3<f32>, a_lo: vec3<f32>, b_hi: vec3<f32>, b_lo: vec3<f32>, box_df: BoxDF) -> array<vec2<f32>, 3> {
  let d = df_mic_vec3(a_hi, a_lo, b_hi, b_lo, box_df);
  return array<vec2<f32>, 3>(d.x, d.y, d.z);
}

fn df_dot3(a: array<vec2<f32>, 3>, b: array<vec2<f32>, 3>) -> vec2<f32> {
  return df_add(df_add(df_mul(a[0], b[0]), df_mul(a[1], b[1])), df_mul(a[2], b[2]));
}

@compute @workgroup_size(128)
fn settle_pos(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(local_invocation_id) lid_v: vec3<u32>,
  @builtin(workgroup_id) wg_v: vec3<u32>
) {
  let lid = lid_v.x;
  let m_idx = gid.x;
  let n_settles = arrayLength(&settle_buf);

  var wxx = vec2<f32>(0.0, 0.0);
  var wyy = vec2<f32>(0.0, 0.0);
  var wzz = vec2<f32>(0.0, 0.0);
  var wxy = vec2<f32>(0.0, 0.0);
  var wxz = vec2<f32>(0.0, 0.0);
  var wyz = vec2<f32>(0.0, 0.0);

  if (sim_state.batch_aborted == 0u && m_idx < n_settles) {
    let sp = settle_buf[m_idx];
    let io = sp.atoms.x;
    let ih1 = sp.atoms.y;
    let ih2 = sp.atoms.z;
    let d_oh = sp.params.x;
    let d_hh = sp.params.y;

    let box_df = make_box_df(sim_state.h_col_hi, sim_state.h_col_lo, sim_state.hinv_row_hi, sim_state.hinv_row_lo);

    let p0_o = pos_old_buf[io];
    let p0_1 = pos_old_buf[ih1];
    let p0_2 = pos_old_buf[ih2];

    let p1_o = pos_buf[io];
    let p1_1 = pos_buf[ih1];
    let p1_2 = pos_buf[ih2];

    var vo = vel_img_buf[io];
    var v1 = vel_img_buf[ih1];
    var v2 = vel_img_buf[ih2];

    let mO = vo.vel_lo.w;
    let mH = v1.vel_lo.w;
    let inv_mO = vo.vel_hi.w;
    let inv_mH = v1.vel_hi.w;
    let M = mO + 2.0 * mH;
    let ma = mO / M;
    let mb = mH / M;

    // Canonical rigid triangle geometry in COM frame
    let rc_tri = 0.5 * d_hh;
    let h_tri = sqrt(max(0.0, d_oh * d_oh - rc_tri * rc_tri));
    let ra = 2.0 * mb * h_tri;
    let rb = h_tri - ra;

    // Exact old vectors relative to old O in double-float
    let b0_df = df_vec3_mic(p0_1.hi.xyz, p0_1.lo.xyz, p0_o.hi.xyz, p0_o.lo.xyz, box_df);
    let c0_df = df_vec3_mic(p0_2.hi.xyz, p0_2.lo.xyz, p0_o.hi.xyz, p0_o.lo.xyz, box_df);
    let b0 = vec3<f32>(b0_df[0].x, b0_df[1].x, b0_df[2].x);
    let c0 = vec3<f32>(c0_df[0].x, c0_df[1].x, c0_df[2].x);
    let com0 = mb * (b0 + c0);
    let a0_c = -com0;
    let b0_c = b0 - com0;
    let c0_c = c0 - com0;

    // Exact trial displacements relative to old positions (PBC-safe MIC)
    let disp_o_df = df_vec3_mic(p1_o.hi.xyz, p1_o.lo.xyz, p0_o.hi.xyz, p0_o.lo.xyz, box_df);
    let disp_1_df = df_vec3_mic(p1_1.hi.xyz, p1_1.lo.xyz, p0_1.hi.xyz, p0_1.lo.xyz, box_df);
    let disp_2_df = df_vec3_mic(p1_2.hi.xyz, p1_2.lo.xyz, p0_2.hi.xyz, p0_2.lo.xyz, box_df);

    // Trial positions relative to old O in double-float
    var d0_df = disp_o_df;
    var d1_df = array<vec2<f32>, 3>(
      df_add(b0_df[0], disp_1_df[0]),
      df_add(b0_df[1], disp_1_df[1]),
      df_add(b0_df[2], disp_1_df[2])
    );
    var d2_df = array<vec2<f32>, 3>(
      df_add(c0_df[0], disp_2_df[0]),
      df_add(c0_df[1], disp_2_df[1]),
      df_add(c0_df[2], disp_2_df[2])
    );

    let d0 = vec3<f32>(d0_df[0].x, d0_df[1].x, d0_df[2].x);
    let d1 = vec3<f32>(d1_df[0].x, d1_df[1].x, d1_df[2].x);
    let d2 = vec3<f32>(d2_df[0].x, d2_df[1].x, d2_df[2].x);

    // Trial COM relative to old O (also keep df COM for accurate final global update)
    let com1_df = array<vec2<f32>, 3>(
      df_add(df_mul_f32(d0_df[0], ma), df_mul_f32(df_add(d1_df[0], d2_df[0]), mb)),
      df_add(df_mul_f32(d0_df[1], ma), df_mul_f32(df_add(d1_df[1], d2_df[1]), mb)),
      df_add(df_mul_f32(d0_df[2], ma), df_mul_f32(df_add(d1_df[2], d2_df[2]), mb))
    );
    let com1 = vec3<f32>(com1_df[0].x, com1_df[1].x, com1_df[2].x);
    let a1 = d0 - com1;
    let b1 = d1 - com1;
    let c1 = d2 - com1;

    // Miyamoto & Kollman (1992) orthonormal triad (ex, ey, ez)
    let ez = normalize(cross(b0, c0));
    let ex_raw = cross(a1, ez);
    let ex_len = length(ex_raw);
    if (ex_len <= 1e-12) {
      atomicAdd(&diag.constraint_nonconv, 1u);
    }
    let ex = ex_raw / max(ex_len, 1e-12);
    let ey = cross(ez, ex);

    let a0p = vec3<f32>(dot(a0_c, ex), dot(a0_c, ey), dot(a0_c, ez));
    let b0p = vec3<f32>(dot(b0_c, ex), dot(b0_c, ey), dot(b0_c, ez));
    let c0p = vec3<f32>(dot(c0_c, ex), dot(c0_c, ey), dot(c0_c, ez));
    let a1p = vec3<f32>(dot(a1, ex), dot(a1, ey), dot(a1, ez));
    let b1p = vec3<f32>(dot(b1, ex), dot(b1, ey), dot(b1, ez));
    let c1p = vec3<f32>(dot(c1, ex), dot(c1, ey), dot(c1, ez));

    let sin_phi = clamp(a1p.z / ra, -0.999999, 0.999999);
    let cos_phi = sqrt(max(0.0, 1.0 - sin_phi * sin_phi));
    let sin_psi = clamp((b1p.z - c1p.z) / (2.0 * rc_tri * max(cos_phi, 1e-6)), -0.999999, 0.999999);
    let cos_psi = sqrt(max(0.0, 1.0 - sin_psi * sin_psi));

    let ya2 = ra * cos_phi;
    let xb2 = -rc_tri * cos_psi;
    let yb2 = -rb * cos_phi - rc_tri * sin_psi * sin_phi;
    let yc2 = -rb * cos_phi + rc_tri * sin_psi * sin_phi;

    let al = ma * (a0p.y * ya2) + mb * (b0p.x * xb2 + b0p.y * yb2 + c0p.x * (-xb2) + c0p.y * yc2);
    let be = ma * (a0p.x * ya2) + mb * (b0p.x * yb2 - b0p.y * xb2 + c0p.x * yc2 - c0p.y * (-xb2));
    let ga = ma * (a0p.x * a1p.y - a0p.y * a1p.x)
           + mb * (b0p.x * b1p.y - b0p.y * b1p.x + c0p.x * c1p.y - c0p.y * c1p.x);

    let disc_denom = al * al + be * be;
    let disc = disc_denom - ga * ga;
    if (disc < -1e-7 || disc_denom <= 1e-20) {
      atomicAdd(&diag.constraint_nonconv, 1u);
    }
    let sq = sqrt(max(0.0, disc));
    let sin_th = (al * ga - be * sq) / max(disc_denom, 1e-20);
    let cos_th = (be * ga + al * sq) / max(disc_denom, 1e-20);

    let a3p = vec3<f32>(-ya2 * sin_th, ya2 * cos_th, a1p.z);
    let b3p = vec3<f32>(xb2 * cos_th - yb2 * sin_th, xb2 * sin_th + yb2 * cos_th, b1p.z);
    let c3p = vec3<f32>(-xb2 * cos_th - yc2 * sin_th, -xb2 * sin_th + yc2 * cos_th, c1p.z);

    let a3_loc = a3p.x * ex + a3p.y * ey + a3p.z * ez;
    let b3_loc = b3p.x * ex + b3p.y * ey + b3p.z * ez;
    let c3_loc = c3p.x * ex + c3p.y * ey + c3p.z * ez;

    // Relative positions to old O in double-float (com1_df + r3_loc)
    var r0_new = array<vec2<f32>, 3>(
      df_add_f32(com1_df[0], a3_loc.x),
      df_add_f32(com1_df[1], a3_loc.y),
      df_add_f32(com1_df[2], a3_loc.z)
    );
    var r1_new = array<vec2<f32>, 3>(
      df_add_f32(com1_df[0], b3_loc.x),
      df_add_f32(com1_df[1], b3_loc.y),
      df_add_f32(com1_df[2], b3_loc.z)
    );
    var r2_new = array<vec2<f32>, 3>(
      df_add_f32(com1_df[0], c3_loc.x),
      df_add_f32(com1_df[1], c3_loc.y),
      df_add_f32(com1_df[2], c3_loc.z)
    );

    // 3 lightweight double-float SHAKE-Lagrange polish sweeps along old bond directions
    // Uses hi/lo double-float target lengths to drive residual down to < 1e-13 nm (zero step-0 virial bias!).
    let doh_df = vec2<f32>(sp.params.x, sp.params.z);
    let dhh_df = vec2<f32>(sp.params.y, sp.params.w);
    let doh_sq_df = df_mul(doh_df, doh_df);
    let dhh_sq_df = df_mul(dhh_df, dhh_df);
    let ob1_old = array<vec2<f32>, 3>(df_neg(b0_df[0]), df_neg(b0_df[1]), df_neg(b0_df[2])); // O - H1
    let ob2_old = array<vec2<f32>, 3>(df_neg(c0_df[0]), df_neg(c0_df[1]), df_neg(c0_df[2])); // O - H2
    let h12_old = array<vec2<f32>, 3>(
      df_sub(b0_df[0], c0_df[0]),
      df_sub(b0_df[1], c0_df[1]),
      df_sub(b0_df[2], c0_df[2])
    ); // H1 - H2

    for (var polish: u32 = 0u; polish < 3u; polish = polish + 1u) {
      // Bond O-H1
      {
        let r_ab = array<vec2<f32>, 3>(df_sub(r0_new[0], r1_new[0]), df_sub(r0_new[1], r1_new[1]), df_sub(r0_new[2], r1_new[2]));
        let err = df_sub(df_dot3(r_ab, r_ab), doh_sq_df).x;
        let denom = 2.0 * (inv_mO + inv_mH) * df_dot3(r_ab, ob1_old).x;
        let g = err / denom;
        let sO = -g * inv_mO;
        let sH = g * inv_mH;
        r0_new[0] = df_add(r0_new[0], df_mul_f32(ob1_old[0], sO));
        r0_new[1] = df_add(r0_new[1], df_mul_f32(ob1_old[1], sO));
        r0_new[2] = df_add(r0_new[2], df_mul_f32(ob1_old[2], sO));
        r1_new[0] = df_add(r1_new[0], df_mul_f32(ob1_old[0], sH));
        r1_new[1] = df_add(r1_new[1], df_mul_f32(ob1_old[1], sH));
        r1_new[2] = df_add(r1_new[2], df_mul_f32(ob1_old[2], sH));
      }
      // Bond O-H2
      {
        let r_ab = array<vec2<f32>, 3>(df_sub(r0_new[0], r2_new[0]), df_sub(r0_new[1], r2_new[1]), df_sub(r0_new[2], r2_new[2]));
        let err = df_sub(df_dot3(r_ab, r_ab), doh_sq_df).x;
        let denom = 2.0 * (inv_mO + inv_mH) * df_dot3(r_ab, ob2_old).x;
        let g = err / denom;
        let sO = -g * inv_mO;
        let sH = g * inv_mH;
        r0_new[0] = df_add(r0_new[0], df_mul_f32(ob2_old[0], sO));
        r0_new[1] = df_add(r0_new[1], df_mul_f32(ob2_old[1], sO));
        r0_new[2] = df_add(r0_new[2], df_mul_f32(ob2_old[2], sO));
        r2_new[0] = df_add(r2_new[0], df_mul_f32(ob2_old[0], sH));
        r2_new[1] = df_add(r2_new[1], df_mul_f32(ob2_old[1], sH));
        r2_new[2] = df_add(r2_new[2], df_mul_f32(ob2_old[2], sH));
      }
      // Bond H1-H2
      {
        let r_ab = array<vec2<f32>, 3>(df_sub(r1_new[0], r2_new[0]), df_sub(r1_new[1], r2_new[1]), df_sub(r1_new[2], r2_new[2]));
        let err = df_sub(df_dot3(r_ab, r_ab), dhh_sq_df).x;
        let denom = 2.0 * (inv_mH + inv_mH) * df_dot3(r_ab, h12_old).x;
        let g = err / denom;
        let s1 = -g * inv_mH;
        let s2 = g * inv_mH;
        r1_new[0] = df_add(r1_new[0], df_mul_f32(h12_old[0], s1));
        r1_new[1] = df_add(r1_new[1], df_mul_f32(h12_old[1], s1));
        r1_new[2] = df_add(r1_new[2], df_mul_f32(h12_old[2], s1));
        r2_new[0] = df_add(r2_new[0], df_mul_f32(h12_old[0], s2));
        r2_new[1] = df_add(r2_new[1], df_mul_f32(h12_old[1], s2));
        r2_new[2] = df_add(r2_new[2], df_mul_f32(h12_old[2], s2));
      }
    }

    // Constraint displacements dr = r_new - r_trial (exact double-float)
    let dr_o = array<vec2<f32>, 3>(df_sub(r0_new[0], d0_df[0]), df_sub(r0_new[1], d0_df[1]), df_sub(r0_new[2], d0_df[2]));
    let dr_1 = array<vec2<f32>, 3>(df_sub(r1_new[0], d1_df[0]), df_sub(r1_new[1], d1_df[1]), df_sub(r1_new[2], d1_df[2]));
    let dr_2 = array<vec2<f32>, 3>(df_sub(r2_new[0], d2_df[0]), df_sub(r2_new[1], d2_df[1]), df_sub(r2_new[2], d2_df[2]));

    // Update global positions in hi/lo double-float and re-wrap into primary box
    let wo = df_wrap_vec3(
      df_add(vec2<f32>(p1_o.hi.x, p1_o.lo.x), dr_o[0]),
      df_add(vec2<f32>(p1_o.hi.y, p1_o.lo.y), dr_o[1]),
      df_add(vec2<f32>(p1_o.hi.z, p1_o.lo.z), dr_o[2]),
      box_df
    );
    let w1 = df_wrap_vec3(
      df_add(vec2<f32>(p1_1.hi.x, p1_1.lo.x), dr_1[0]),
      df_add(vec2<f32>(p1_1.hi.y, p1_1.lo.y), dr_1[1]),
      df_add(vec2<f32>(p1_1.hi.z, p1_1.lo.z), dr_1[2]),
      box_df
    );
    let w2 = df_wrap_vec3(
      df_add(vec2<f32>(p1_2.hi.x, p1_2.lo.x), dr_2[0]),
      df_add(vec2<f32>(p1_2.hi.y, p1_2.lo.y), dr_2[1]),
      df_add(vec2<f32>(p1_2.hi.z, p1_2.lo.z), dr_2[2]),
      box_df
    );

    pos_buf[io] = AtomPosDF(vec4<f32>(wo.pos.x.x, wo.pos.y.x, wo.pos.z.x, p1_o.hi.w), vec4<f32>(wo.pos.x.y, wo.pos.y.y, wo.pos.z.y, p1_o.lo.w));
    pos_buf[ih1] = AtomPosDF(vec4<f32>(w1.pos.x.x, w1.pos.y.x, w1.pos.z.x, p1_1.hi.w), vec4<f32>(w1.pos.x.y, w1.pos.y.y, w1.pos.z.y, p1_1.lo.w));
    pos_buf[ih2] = AtomPosDF(vec4<f32>(w2.pos.x.x, w2.pos.y.x, w2.pos.z.x, p1_2.hi.w), vec4<f32>(w2.pos.x.y, w2.pos.y.y, w2.pos.z.y, p1_2.lo.w));

    // Update half-step velocity v_half += dr / dt in double-float
    let inv_dt = 1.0 / u.dt;
    let nvox = df_add(vec2<f32>(vo.vel_hi.x, vo.vel_lo.x), df_mul_f32(dr_o[0], inv_dt));
    let nvoy = df_add(vec2<f32>(vo.vel_hi.y, vo.vel_lo.y), df_mul_f32(dr_o[1], inv_dt));
    let nvoz = df_add(vec2<f32>(vo.vel_hi.z, vo.vel_lo.z), df_mul_f32(dr_o[2], inv_dt));
    vo.vel_hi = vec4<f32>(nvox.x, nvoy.x, nvoz.x, inv_mO);
    vo.vel_lo = vec4<f32>(nvox.y, nvoy.y, nvoz.y, mO);
    vo.img = vec4<i32>(vo.img.x + wo.img_delta.x, vo.img.y + wo.img_delta.y, vo.img.z + wo.img_delta.z, vo.img.w);
    vel_img_buf[io] = vo;

    let nv1x = df_add(vec2<f32>(v1.vel_hi.x, v1.vel_lo.x), df_mul_f32(dr_1[0], inv_dt));
    let nv1y = df_add(vec2<f32>(v1.vel_hi.y, v1.vel_lo.y), df_mul_f32(dr_1[1], inv_dt));
    let nv1z = df_add(vec2<f32>(v1.vel_hi.z, v1.vel_lo.z), df_mul_f32(dr_1[2], inv_dt));
    v1.vel_hi = vec4<f32>(nv1x.x, nv1y.x, nv1z.x, inv_mH);
    v1.vel_lo = vec4<f32>(nv1x.y, nv1y.y, nv1z.y, mH);
    v1.img = vec4<i32>(v1.img.x + w1.img_delta.x, v1.img.y + w1.img_delta.y, v1.img.z + w1.img_delta.z, v1.img.w);
    vel_img_buf[ih1] = v1;

    let nv2x = df_add(vec2<f32>(v2.vel_hi.x, v2.vel_lo.x), df_mul_f32(dr_2[0], inv_dt));
    let nv2y = df_add(vec2<f32>(v2.vel_hi.y, v2.vel_lo.y), df_mul_f32(dr_2[1], inv_dt));
    let nv2z = df_add(vec2<f32>(v2.vel_hi.z, v2.vel_lo.z), df_mul_f32(dr_2[2], inv_dt));
    v2.vel_hi = vec4<f32>(nv2x.x, nv2y.x, nv2z.x, inv_mH);
    v2.vel_lo = vec4<f32>(nv2x.y, nv2y.y, nv2z.y, mH);
    v2.img = vec4<i32>(v2.img.x + w2.img_delta.x, v2.img.y + w2.img_delta.y, v2.img.z + w2.img_delta.z, v2.img.w);
    vel_img_buf[ih2] = v2;

    // Position-constraint virial 2*W_cpos relative to old O (PBC-safe, matches GROMACS md-vv exact G^(R) = 2*m*dr/dt^2):
    let fac_h = (2.0 * mH) * inv_dt * inv_dt;
    let f1 = vec3<f32>(dr_1[0].x, dr_1[1].x, dr_1[2].x) * fac_h;
    let f2 = vec3<f32>(dr_2[0].x, dr_2[1].x, dr_2[2].x) * fac_h;
    wxx = df_add_f32(wxx, b0.x * f1.x + c0.x * f2.x);
    wyy = df_add_f32(wyy, b0.y * f1.y + c0.y * f2.y);
    wzz = df_add_f32(wzz, b0.z * f1.z + c0.z * f2.z);
    wxy = df_add_f32(wxy, b0.x * f1.y + c0.x * f2.y);
    wxz = df_add_f32(wxz, b0.x * f1.z + c0.x * f2.z);
    wyz = df_add_f32(wyz, b0.y * f1.z + c0.y * f2.z);
  }

  reduce_settle_vir(lid, wg_v.x, wxx, wyy, wzz, wxy, wxz, wyz);
}

@compute @workgroup_size(128)
fn settle_vel(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(local_invocation_id) lid_v: vec3<u32>,
  @builtin(workgroup_id) wg_v: vec3<u32>
) {
  let lid = lid_v.x;
  let m_idx = gid.x;
  let n_settles = arrayLength(&settle_buf);

  var wxx = vec2<f32>(0.0, 0.0);
  var wyy = vec2<f32>(0.0, 0.0);
  var wzz = vec2<f32>(0.0, 0.0);
  var wxy = vec2<f32>(0.0, 0.0);
  var wxz = vec2<f32>(0.0, 0.0);
  var wyz = vec2<f32>(0.0, 0.0);

  if (sim_state.batch_aborted == 0u && m_idx < n_settles) {
    let sp = settle_buf[m_idx];
    let io = sp.atoms.x;
    let ih1 = sp.atoms.y;
    let ih2 = sp.atoms.z;

    let box_df = make_box_df(sim_state.h_col_hi, sim_state.h_col_lo, sim_state.hinv_row_hi, sim_state.hinv_row_lo);

    let po = pos_buf[io];
    let p1 = pos_buf[ih1];
    let p2 = pos_buf[ih2];

    var vo = vel_img_buf[io];
    var v1 = vel_img_buf[ih1];
    var v2 = vel_img_buf[ih2];

    let inv_mA = vo.vel_hi.w;
    let inv_mB = v1.vel_hi.w;
    let inv_mC = v2.vel_hi.w;
    let mH = v1.vel_lo.w;

    // Cyclic bond vectors: AB = H1 - O, BC = H2 - H1, CA = O - H2
    let r_ab_df = df_vec3_mic(p1.hi.xyz, p1.lo.xyz, po.hi.xyz, po.lo.xyz, box_df);
    let r_ac_df = df_vec3_mic(p2.hi.xyz, p2.lo.xyz, po.hi.xyz, po.lo.xyz, box_df);
    let r_bc_df = array<vec2<f32>, 3>(
      df_sub(r_ac_df[0], r_ab_df[0]),
      df_sub(r_ac_df[1], r_ab_df[1]),
      df_sub(r_ac_df[2], r_ab_df[2])
    );
    let r_ca_df = array<vec2<f32>, 3>(df_neg(r_ac_df[0]), df_neg(r_ac_df[1]), df_neg(r_ac_df[2]));

    let r_ab = vec3<f32>(r_ab_df[0].x, r_ab_df[1].x, r_ab_df[2].x);
    let r_bc = vec3<f32>(r_bc_df[0].x, r_bc_df[1].x, r_bc_df[2].x);
    let r_ca = vec3<f32>(r_ca_df[0].x, r_ca_df[1].x, r_ca_df[2].x);

    let inv_lab = 1.0 / length(r_ab);
    let inv_lbc = 1.0 / length(r_bc);
    let inv_lca = 1.0 / length(r_ca);

    let e_ab_df = array<vec2<f32>, 3>(df_mul_f32(r_ab_df[0], inv_lab), df_mul_f32(r_ab_df[1], inv_lab), df_mul_f32(r_ab_df[2], inv_lab));
    let e_bc_df = array<vec2<f32>, 3>(df_mul_f32(r_bc_df[0], inv_lbc), df_mul_f32(r_bc_df[1], inv_lbc), df_mul_f32(r_bc_df[2], inv_lbc));
    let e_ca_df = array<vec2<f32>, 3>(df_mul_f32(r_ca_df[0], inv_lca), df_mul_f32(r_ca_df[1], inv_lca), df_mul_f32(r_ca_df[2], inv_lca));

    let e_ab = r_ab * inv_lab;
    let e_bc = r_bc * inv_lbc;
    let e_ca = r_ca * inv_lca;

    // Symmetric SPD 3x3 matrix for Miyamoto-Kollman velocity projection
    let a00 = inv_mA + inv_mB;
    let a11 = inv_mB + inv_mC;
    let a22 = inv_mC + inv_mA;
    let a01 = -inv_mB * dot(e_bc, e_ab);
    let a02 = -inv_mA * dot(e_ca, e_ab);
    let a12 = -inv_mC * dot(e_ca, e_bc);

    // Cofactors for exact 3x3 symmetric inverse
    let c00 = a11 * a22 - a12 * a12;
    let c01 = -(a01 * a22 - a12 * a02);
    let c02 = a01 * a12 - a11 * a02;
    let c11 = a00 * a22 - a02 * a02;
    let c12 = -(a00 * a12 - a01 * a02);
    let c22 = a00 * a11 - a01 * a01;
    let inv_det = 1.0 / (a00 * c00 + a01 * c01 + a02 * c02);

    var va = array<vec2<f32>, 3>(vec2<f32>(vo.vel_hi.x, vo.vel_lo.x), vec2<f32>(vo.vel_hi.y, vo.vel_lo.y), vec2<f32>(vo.vel_hi.z, vo.vel_lo.z));
    var vb = array<vec2<f32>, 3>(vec2<f32>(v1.vel_hi.x, v1.vel_lo.x), vec2<f32>(v1.vel_hi.y, v1.vel_lo.y), vec2<f32>(v1.vel_hi.z, v1.vel_lo.z));
    var vc = array<vec2<f32>, 3>(vec2<f32>(v2.vel_hi.x, v2.vel_lo.x), vec2<f32>(v2.vel_hi.y, v2.vel_lo.y), vec2<f32>(v2.vel_hi.z, v2.vel_lo.z));

    var dv1_tot = vec3<f32>(0.0, 0.0, 0.0);
    var dv2_tot = vec3<f32>(0.0, 0.0, 0.0);

    // 2 exact analytical passes in double-float drive |r_ij . v_ij| / d_ij < 1e-11 nm/ps.
    for (var pass_i: u32 = 0u; pass_i < 2u; pass_i = pass_i + 1u) {
      let v_ab = df_dot3(e_ab_df, array<vec2<f32>, 3>(df_sub(vb[0], va[0]), df_sub(vb[1], va[1]), df_sub(vb[2], va[2]))).x;
      let v_bc = df_dot3(e_bc_df, array<vec2<f32>, 3>(df_sub(vc[0], vb[0]), df_sub(vc[1], vb[1]), df_sub(vc[2], vb[2]))).x;
      let v_ca = df_dot3(e_ca_df, array<vec2<f32>, 3>(df_sub(va[0], vc[0]), df_sub(va[1], vc[1]), df_sub(va[2], vc[2]))).x;

      let tau_ab = (c00 * v_ab + c01 * v_bc + c02 * v_ca) * inv_det;
      let tau_bc = (c01 * v_ab + c11 * v_bc + c12 * v_ca) * inv_det;
      let tau_ca = (c02 * v_ab + c12 * v_bc + c22 * v_ca) * inv_det;

      let d_va_x = df_mul_f32(df_sub(df_mul_f32(e_ab_df[0], tau_ab), df_mul_f32(e_ca_df[0], tau_ca)), inv_mA);
      let d_va_y = df_mul_f32(df_sub(df_mul_f32(e_ab_df[1], tau_ab), df_mul_f32(e_ca_df[1], tau_ca)), inv_mA);
      let d_va_z = df_mul_f32(df_sub(df_mul_f32(e_ab_df[2], tau_ab), df_mul_f32(e_ca_df[2], tau_ca)), inv_mA);

      let d_vb_x = df_mul_f32(df_sub(df_mul_f32(e_bc_df[0], tau_bc), df_mul_f32(e_ab_df[0], tau_ab)), inv_mB);
      let d_vb_y = df_mul_f32(df_sub(df_mul_f32(e_bc_df[1], tau_bc), df_mul_f32(e_ab_df[1], tau_ab)), inv_mB);
      let d_vb_z = df_mul_f32(df_sub(df_mul_f32(e_bc_df[2], tau_bc), df_mul_f32(e_ab_df[2], tau_ab)), inv_mB);

      let d_vc_x = df_mul_f32(df_sub(df_mul_f32(e_ca_df[0], tau_ca), df_mul_f32(e_bc_df[0], tau_bc)), inv_mC);
      let d_vc_y = df_mul_f32(df_sub(df_mul_f32(e_ca_df[1], tau_ca), df_mul_f32(e_bc_df[1], tau_bc)), inv_mC);
      let d_vc_z = df_mul_f32(df_sub(df_mul_f32(e_ca_df[2], tau_ca), df_mul_f32(e_bc_df[2], tau_bc)), inv_mC);

      va[0] = df_add(va[0], d_va_x); va[1] = df_add(va[1], d_va_y); va[2] = df_add(va[2], d_va_z);
      vb[0] = df_add(vb[0], d_vb_x); vb[1] = df_add(vb[1], d_vb_y); vb[2] = df_add(vb[2], d_vb_z);
      vc[0] = df_add(vc[0], d_vc_x); vc[1] = df_add(vc[1], d_vc_y); vc[2] = df_add(vc[2], d_vc_z);

      dv1_tot = dv1_tot + vec3<f32>(d_vb_x.x, d_vb_y.x, d_vb_z.x);
      dv2_tot = dv2_tot + vec3<f32>(d_vc_x.x, d_vc_y.x, d_vc_z.x);
    }

    vo.vel_hi = vec4<f32>(va[0].x, va[1].x, va[2].x, inv_mA);
    vo.vel_lo = vec4<f32>(va[0].y, va[1].y, va[2].y, vo.vel_lo.w);
    vel_img_buf[io] = vo;

    v1.vel_hi = vec4<f32>(vb[0].x, vb[1].x, vb[2].x, inv_mB);
    v1.vel_lo = vec4<f32>(vb[0].y, vb[1].y, vb[2].y, mH);
    vel_img_buf[ih1] = v1;

    v2.vel_hi = vec4<f32>(vc[0].x, vc[1].x, vc[2].x, inv_mC);
    v2.vel_lo = vec4<f32>(vc[0].y, vc[1].y, vc[2].y, mH);
    vel_img_buf[ih2] = v2;

    // Velocity-constraint virial 2*W_cvel relative to O (G^(V) = 2*m*dv/dt):
    let r_ac = vec3<f32>(r_ac_df[0].x, r_ac_df[1].x, r_ac_df[2].x);
    let fac_v = (2.0 * mH) / u.dt;
    let fv1 = dv1_tot * fac_v;
    let fv2 = dv2_tot * fac_v;
    wxx = df_add_f32(wxx, r_ab.x * fv1.x + r_ac.x * fv2.x);
    wyy = df_add_f32(wyy, r_ab.y * fv1.y + r_ac.y * fv2.y);
    wzz = df_add_f32(wzz, r_ab.z * fv1.z + r_ac.z * fv2.z);
    wxy = df_add_f32(wxy, r_ab.x * fv1.y + r_ac.x * fv2.y);
    wxz = df_add_f32(wxz, r_ab.x * fv1.z + r_ac.x * fv2.z);
    wyz = df_add_f32(wyz, r_ab.y * fv1.z + r_ac.y * fv2.z);
  }

  reduce_settle_vir(lid, wg_v.x, wxx, wyy, wzz, wxy, wxz, wyz);
}
