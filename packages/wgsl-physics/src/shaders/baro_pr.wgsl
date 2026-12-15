// GPU-Side Anisotropic & Isotropic Parrinello-Rahman Barostat (Parrinello & Rahman 1981;
// Nosé & Klein 1983) for Upper-Triangular Column-Vector Box Matrix H = [a, b, c].
//
// Invariants:
// - Maintains strictly upper-triangular H (zero rigid box rotation) and enforces reduced triclinic
//   tilt bounds (|xy| <= lx/2, |xz| <= lx/2, |yz| <= ly/2) via continuous unimodular basis shifts.
// - Applies deformation M = H_unflipped * H_old^-1 rigidly to molecule / constraint-cluster COMs
//   and M^-T to molecule COM velocities (zero intra-molecular bond stretch, preserves r_ij . v_ij = 0
//   for rigid water SETTLE and SHAKE/LINCS clusters, volume-preserving phase-space map det(M)*det(M^-T)=1).
// - Guards perpendicular box heights h_perp_alpha >= cell_n_alpha * r_list into diag.cell_overflow.
//
// Resource audit (ARCHITECTURE.md Section 4.4):
// - Storage buffers: baro_pr_ctrl = 3, baro_pr_scale_mols = 5 (<= 8 cap)
// - Workgroup size: 1 (ctrl), 128 (scale_mols) (<= 256 cap). Shared memory: 0 B.

struct PrState {
  // Upper-triangular box velocity v_H = dH/dt (nm/ps) in hi/lo double-float
  vh0: vec4<f32>, // (vlx_hi, vly_hi, vlz_hi, vxy_hi)
  vh1: vec4<f32>, // (vlx_lo, vly_lo, vlz_lo, vxy_lo)
  vh2: vec4<f32>, // (vxz_hi, vyz_hi, vxz_lo, vyz_lo)

  // Target pressure tensor P_0 (bar)
  p0_diag: vec4<f32>, // (P0_xx, P0_yy, P0_zz, P0_xy)
  p0_off: vec4<f32>,  // (P0_xz, P0_yz, 0, 0)

  // Inverse box inertia W_inv = 4*pi^2 * beta / (3 * tau_P^2 * L_max)
  winv_diag: vec4<f32>, // (W_xx, W_yy, W_zz, W_xy)
  winv_off: vec4<f32>,  // (W_xz, W_yz, active_f32, 0)

  // Stashed H_old and H_old^-1 for baro_pr_scale_mols
  hold_col_hi: array<vec4<f32>, 3>,
  hold_col_lo: array<vec4<f32>, 3>,
  hold_inv_hi: array<vec4<f32>, 3>,
  hold_inv_lo: array<vec4<f32>, 3>,

  // Deformation matrices for molecular COM scaling:
  // m_pos: upper-triangular (M - I), where M = H_unflipped * H_old^-1
  m_pos: array<vec4<f32>, 3>,
  // m_vel: lower-triangular (M^-T - I), preserving exact canonical phase-space volume
  m_vel: array<vec4<f32>, 3>,
};

@group(0) @binding(0) var<uniform> u: SimUniforms;
@group(0) @binding(1) var<storage, read_write> pos_buf: array<AtomPosDF>;
@group(0) @binding(2) var<storage, read_write> vel_img_buf: array<AtomVelImgDF>;
@group(0) @binding(3) var<storage, read_write> sim_state: SimState;
@group(0) @binding(4) var<storage, read> mol_csr: array<u32>;
@group(0) @binding(5) var<storage, read_write> pr_state: PrState;
@group(0) @binding(6) var<storage, read_write> diag: GpuDiagnostics;

fn df_recip_pr(b: vec2<f32>) -> vec2<f32> {
  let y0 = 1.0 / b.x;
  let r1 = df_sub(vec2<f32>(1.0, 0.0), df_mul_f32(b, y0));
  let y1 = df_add(vec2<f32>(y0, 0.0), df_mul_f32(r1, y0));
  let r2 = df_sub(vec2<f32>(1.0, 0.0), df_mul(b, y1));
  return df_add(y1, df_mul(y1, r2));
}

// 1-thread GPU Parrinello-Rahman control kernel (zero CPU readbacks).
// Storage buffers: 3 (sim_state, pr_state, diag).
@compute @workgroup_size(1)
fn baro_pr_ctrl() {
  if (sim_state.batch_aborted != 0u) {
    return;
  }
  let baro_mode = (u.flags >> 10u) & 3u;
  if (baro_mode != 2u || u.tau_p <= 0.0) {
    pr_state.m_pos[0] = vec4<f32>(0.0);
    pr_state.m_pos[1] = vec4<f32>(0.0);
    pr_state.m_pos[2] = vec4<f32>(0.0);
    pr_state.m_vel[0] = vec4<f32>(0.0);
    pr_state.m_vel[1] = vec4<f32>(0.0);
    pr_state.m_vel[2] = vec4<f32>(0.0);
    return;
  }

  // Stash H_old and H_old^-1
  for (var c: u32 = 0u; c < 3u; c = c + 1u) {
    pr_state.hold_col_hi[c] = sim_state.h_col_hi[c];
    pr_state.hold_col_lo[c] = sim_state.h_col_lo[c];
    pr_state.hold_inv_hi[c] = sim_state.hinv_row_hi[c];
    pr_state.hold_inv_lo[c] = sim_state.hinv_row_lo[c];
  }

  let lx_old = vec2<f32>(sim_state.h_col_hi[0].x, sim_state.h_col_lo[0].x);
  let ly_old = vec2<f32>(sim_state.h_col_hi[1].y, sim_state.h_col_lo[1].y);
  let lz_old = vec2<f32>(sim_state.h_col_hi[2].z, sim_state.h_col_lo[2].z);
  let xy_old = vec2<f32>(sim_state.h_col_hi[1].x, sim_state.h_col_lo[1].x);
  let xz_old = vec2<f32>(sim_state.h_col_hi[2].x, sim_state.h_col_lo[2].x);
  let yz_old = vec2<f32>(sim_state.h_col_hi[2].y, sim_state.h_col_lo[2].y);

  let i00_o = sim_state.hinv_row_hi[0].x + sim_state.hinv_row_lo[0].x;
  let i01_o = sim_state.hinv_row_hi[0].y + sim_state.hinv_row_lo[0].y;
  let i02_o = sim_state.hinv_row_hi[0].z + sim_state.hinv_row_lo[0].z;
  let i11_o = sim_state.hinv_row_hi[1].y + sim_state.hinv_row_lo[1].y;
  let i12_o = sim_state.hinv_row_hi[1].z + sim_state.hinv_row_lo[1].z;
  let i22_o = sim_state.hinv_row_hi[2].z + sim_state.hinv_row_lo[2].z;

  let vol = (lx_old.x + lx_old.y) * (ly_old.x + ly_old.y) * (lz_old.x + lz_old.y);
  let pf_over_v = u.p_fac / vol;

  // Instantaneous symmetric pressure tensor P = (P_fac / V) * (2K + W) in bar
  let kxx = sim_state.kin_diag_hi.x + sim_state.kin_diag_lo.x;
  let kyy = sim_state.kin_diag_hi.y + sim_state.kin_diag_lo.y;
  let kzz = sim_state.kin_diag_hi.z + sim_state.kin_diag_lo.z;
  let kxy = sim_state.kin_diag_hi.w + sim_state.kin_diag_lo.w;
  let kxz = sim_state.kin_off_df.x + sim_state.kin_off_df.y;
  let kyz = sim_state.kin_off_df.z + sim_state.kin_off_df.w;

  let wxx = sim_state.vir_diag_hi.x + sim_state.vir_diag_lo.x;
  let wyy = sim_state.vir_diag_hi.y + sim_state.vir_diag_lo.y;
  let wzz = sim_state.vir_diag_hi.z + sim_state.vir_diag_lo.z;
  let wxy = sim_state.vir_diag_hi.w + sim_state.vir_diag_lo.w;
  let wxz = sim_state.vir_off_df.x + sim_state.vir_off_df.y;
  let wyz = sim_state.vir_off_df.z + sim_state.vir_off_df.w;

  let pxx = pf_over_v * (2.0 * kxx + wxx);
  let pyy = pf_over_v * (2.0 * kyy + wyy);
  let pzz = pf_over_v * (2.0 * kzz + wzz);
  let pxy = pf_over_v * (2.0 * kxy + wxy);
  let pxz = pf_over_v * (2.0 * kxz + wxz);
  let pyz = pf_over_v * (2.0 * kyz + wyz);

  let is_aniso = (u.flags & 16384u) != 0u;

  var vlx = vec2<f32>(pr_state.vh0.x, pr_state.vh1.x);
  var vly = vec2<f32>(pr_state.vh0.y, pr_state.vh1.y);
  var vlz = vec2<f32>(pr_state.vh0.z, pr_state.vh1.z);
  var vxy = vec2<f32>(pr_state.vh0.w, pr_state.vh1.w);
  var vxz = vec2<f32>(pr_state.vh2.x, pr_state.vh2.z);
  var vyz = vec2<f32>(pr_state.vh2.y, pr_state.vh2.w);

  var a_lx: f32 = 0.0;
  var a_ly: f32 = 0.0;
  var a_lz: f32 = 0.0;
  var a_xy: f32 = 0.0;
  var a_xz: f32 = 0.0;
  var a_yz: f32 = 0.0;

  if (is_aniso) {
    // Upper-triangular column-vector PR acceleration:
    //   d2H/dt2 = W_inv * V * ((P - P_0) * H^-T)  (upper-triangular entries i <= j)
    let dpxx = pxx - pr_state.p0_diag.x;
    let dpyy = pyy - pr_state.p0_diag.y;
    let dpzz = pzz - pr_state.p0_diag.z;
    let dpxy = pxy - pr_state.p0_diag.w;
    let dpxz = pxz - pr_state.p0_off.x;
    let dpyz = pyz - pr_state.p0_off.y;

    // Columns of H^-T are rows of H^-1:
    // col0 = (i00, i01, i02), col1 = (0, i11, i12), col2 = (0, 0, i22)
    let f00 = dpxx * i00_o + dpxy * i01_o + dpxz * i02_o;
    let f01 = dpxy * i11_o + dpxz * i12_o;
    let f02 = dpxz * i22_o;
    let f11 = dpyy * i11_o + dpyz * i12_o;
    let f12 = dpyz * i22_o;
    let f22 = dpzz * i22_o;

    a_lx = pr_state.winv_diag.x * vol * f00;
    a_ly = pr_state.winv_diag.y * vol * f11;
    a_lz = pr_state.winv_diag.z * vol * f22;
    a_xy = pr_state.winv_diag.w * vol * f01;
    a_xz = pr_state.winv_off.x * vol * f02;
    a_yz = pr_state.winv_off.y * vol * f12;
  } else {
    // Isotropic Parrinello-Rahman: couple scalar pressure trace equally to all 6 components of H
    let p_iso = (1.0 / 3.0) * (pxx + pyy + pzz);
    let p0_iso = (1.0 / 3.0) * (pr_state.p0_diag.x + pr_state.p0_diag.y + pr_state.p0_diag.z);
    let dp_iso = p_iso - p0_iso;
    let inv_vol_13 = pow(vol, -1.0 / 3.0);
    let scale_acc = pr_state.winv_diag.x * vol * dp_iso * inv_vol_13 * inv_vol_13;
    a_lx = scale_acc * lx_old.x;
    a_ly = scale_acc * ly_old.x;
    a_lz = scale_acc * lz_old.x;
    a_xy = scale_acc * xy_old.x;
    a_xz = scale_acc * xz_old.x;
    a_yz = scale_acc * yz_old.x;
  }

  // Symplectic Leapfrog box-velocity update: v_H(t + dt/2) = v_H(t - dt/2) + dt * a_H(t)
  vlx = df_add_f32(vlx, u.dt * a_lx);
  vly = df_add_f32(vly, u.dt * a_ly);
  vlz = df_add_f32(vlz, u.dt * a_lz);
  vxy = df_add_f32(vxy, u.dt * a_xy);
  vxz = df_add_f32(vxz, u.dt * a_xz);
  vyz = df_add_f32(vyz, u.dt * a_yz);

  // Per-step deformation safety clamp (<= 1% per step, prevents runaway box inversion on bad starts)
  let max_dlx = 0.01 * lx_old.x / u.dt;
  let max_dly = 0.01 * ly_old.x / u.dt;
  let max_dlz = 0.01 * lz_old.x / u.dt;
  if (abs(vlx.x) > max_dlx) { vlx = vec2<f32>(clamp(vlx.x, -max_dlx, max_dlx), 0.0); }
  if (abs(vly.x) > max_dly) { vly = vec2<f32>(clamp(vly.x, -max_dly, max_dly), 0.0); }
  if (abs(vlz.x) > max_dlz) { vlz = vec2<f32>(clamp(vlz.x, -max_dlz, max_dlz), 0.0); }
  if (abs(vxy.x) > max_dlx) { vxy = vec2<f32>(clamp(vxy.x, -max_dlx, max_dlx), 0.0); }
  if (abs(vxz.x) > max_dlx) { vxz = vec2<f32>(clamp(vxz.x, -max_dlx, max_dlx), 0.0); }
  if (abs(vyz.x) > max_dly) { vyz = vec2<f32>(clamp(vyz.x, -max_dly, max_dly), 0.0); }

  // Unflipped new box H' = H_old + dt * v_H
  var lx_new = df_add(lx_old, df_mul_f32(vlx, u.dt));
  var ly_new = df_add(ly_old, df_mul_f32(vly, u.dt));
  var lz_new = df_add(lz_old, df_mul_f32(vlz, u.dt));
  var xy_new = df_add(xy_old, df_mul_f32(vxy, u.dt));
  var xz_new = df_add(xz_old, df_mul_f32(vxz, u.dt));
  var yz_new = df_add(yz_old, df_mul_f32(vyz, u.dt));

  // Deformation matrix M = H_unflipped * H_old^-1 (applied BEFORE unimodular tilt reduction so atoms move smoothly!)
  let lxf = lx_new.x + lx_new.y;
  let lyf = ly_new.x + ly_new.y;
  let lzf = lz_new.x + lz_new.y;
  let xyf = xy_new.x + xy_new.y;
  let xzf = xz_new.x + xz_new.y;
  let yzf = yz_new.x + yz_new.y;

  let m00 = lxf * i00_o;
  let m01 = lxf * i01_o + xyf * i11_o;
  let m02 = lxf * i02_o + xyf * i12_o + xzf * i22_o;
  let m11 = lyf * i11_o;
  let m12 = lyf * i12_o + yzf * i22_o;
  let m22 = lzf * i22_o;

  let j00 = 1.0 / m00;
  let j11 = 1.0 / m11;
  let j22 = 1.0 / m22;
  let j01 = -m01 * j00 * j11;
  let j12 = -m12 * j11 * j22;
  let j02 = (m01 * m12 - m11 * m02) * (j00 * j11 * j22);

  pr_state.m_pos[0] = vec4<f32>(m00 - 1.0, m01, m02, 0.0);
  pr_state.m_pos[1] = vec4<f32>(0.0, m11 - 1.0, m12, 0.0);
  pr_state.m_pos[2] = vec4<f32>(0.0, 0.0, m22 - 1.0, 0.0);

  // M^-T - I (lower-triangular)
  pr_state.m_vel[0] = vec4<f32>(j00 - 1.0, 0.0, 0.0, 0.0);
  pr_state.m_vel[1] = vec4<f32>(j01, j11 - 1.0, 0.0, 0.0);
  pr_state.m_vel[2] = vec4<f32>(j02, j12, j22 - 1.0, 0.0);

  // Unimodular reduced-box tilt reduction (keeps |xy| <= lx/2, |xz| <= lx/2, |yz| <= ly/2)
  if ((u.flags & 1u) != 0u) {
    let half_ly = vec2<f32>(0.5 * ly_new.x, 0.5 * ly_new.y);
    if (df_gt(yz_new, half_ly)) {
      yz_new = df_sub(yz_new, ly_new);
      xz_new = df_sub(xz_new, xy_new);
      vyz = df_sub(vyz, vly);
      vxz = df_sub(vxz, vxy);
    } else if (df_lt(yz_new, df_neg(half_ly))) {
      yz_new = df_add(yz_new, ly_new);
      xz_new = df_add(xz_new, xy_new);
      vyz = df_add(vyz, vly);
      vxz = df_add(vxz, vxy);
    }
    let half_lx = vec2<f32>(0.5 * lx_new.x, 0.5 * lx_new.y);
    if (df_gt(xz_new, half_lx)) {
      xz_new = df_sub(xz_new, lx_new);
      vxz = df_sub(vxz, vlx);
    } else if (df_lt(xz_new, df_neg(half_lx))) {
      xz_new = df_add(xz_new, lx_new);
      vxz = df_add(vxz, vlx);
    }
    if (df_gt(xy_new, half_lx)) {
      xy_new = df_sub(xy_new, lx_new);
      vxy = df_sub(vxy, vlx);
    } else if (df_lt(xy_new, df_neg(half_lx))) {
      xy_new = df_add(xy_new, lx_new);
      vxy = df_add(vxy, vlx);
    }
  }

  // Persist updated box velocity v_H
  pr_state.vh0 = vec4<f32>(vlx.x, vly.x, vlz.x, vxy.x);
  pr_state.vh1 = vec4<f32>(vlx.y, vly.y, vlz.y, vxy.y);
  pr_state.vh2 = vec4<f32>(vxz.x, vyz.x, vxz.y, vyz.y);

  // Store reduced H_new and exact double-float H_new^-1 in sim_state
  sim_state.h_col_hi[0] = vec4<f32>(lx_new.x, 0.0, 0.0, 0.0);
  sim_state.h_col_lo[0] = vec4<f32>(lx_new.y, 0.0, 0.0, 0.0);
  sim_state.h_col_hi[1] = vec4<f32>(xy_new.x, ly_new.x, 0.0, 0.0);
  sim_state.h_col_lo[1] = vec4<f32>(xy_new.y, ly_new.y, 0.0, 0.0);
  sim_state.h_col_hi[2] = vec4<f32>(xz_new.x, yz_new.x, lz_new.x, 0.0);
  sim_state.h_col_lo[2] = vec4<f32>(xz_new.y, yz_new.y, lz_new.y, 0.0);

  let i00_n = df_recip_pr(lx_new);
  let i11_n = df_recip_pr(ly_new);
  let i22_n = df_recip_pr(lz_new);
  let i01_n = df_neg(df_mul(df_mul(xy_new, i00_n), i11_n));
  let i12_n = df_neg(df_mul(df_mul(yz_new, i11_n), i22_n));
  let num02 = df_sub(df_mul(xy_new, yz_new), df_mul(ly_new, xz_new));
  let i02_n = df_mul(df_mul(df_mul(num02, i00_n), i11_n), i22_n);

  let h_perp_x = 1.0 / sqrt(i00_n.x * i00_n.x + i01_n.x * i01_n.x + i02_n.x * i02_n.x);
  let h_perp_y = 1.0 / sqrt(i11_n.x * i11_n.x + i12_n.x * i12_n.x);
  let h_perp_z = lz_new.x;
  let min_hp = min(h_perp_x, min(h_perp_y, h_perp_z));

  sim_state.hinv_row_hi[0] = vec4<f32>(i00_n.x, i01_n.x, i02_n.x, 0.249 * min_hp * min_hp);
  sim_state.hinv_row_lo[0] = vec4<f32>(i00_n.y, i01_n.y, i02_n.y, 0.0);
  sim_state.hinv_row_hi[1] = vec4<f32>(0.0, i11_n.x, i12_n.x, 0.0);
  sim_state.hinv_row_lo[1] = vec4<f32>(0.0, i11_n.y, i12_n.y, 0.0);
  sim_state.hinv_row_hi[2] = vec4<f32>(0.0, 0.0, i22_n.x, 0.0);
  sim_state.hinv_row_lo[2] = vec4<f32>(0.0, 0.0, i22_n.y, 0.0);

  if (
    is_nan_or_inf(lx_new.x) || is_nan_or_inf(ly_new.x) || is_nan_or_inf(lz_new.x) ||
    lx_new.x <= 0.0 || ly_new.x <= 0.0 || lz_new.x <= 0.0
  ) {
    atomicAdd(&diag.nan_inf_detected, 1u);
    sim_state.batch_aborted = 1u;
    return;
  }

  // Guard perpendicular-height cell width under triclinic NPT deformation
  if (
    (u.cell_nx > 1u && h_perp_x < f32(u.cell_nx) * u.r_list) ||
    (u.cell_ny > 1u && h_perp_y < f32(u.cell_ny) * u.r_list) ||
    (u.cell_nz > 1u && h_perp_z < f32(u.cell_nz) * u.r_list)
  ) {
    atomicAdd(&diag.cell_overflow, 1u);
    sim_state.batch_aborted = 1u;
  }
}

// 1 thread per molecule / constraint cluster:
// Applies rigid COM position shift (M - I) * r_com and COM velocity shift (M^-T - I) * v_com.
// Storage buffers: 5 (pos_buf, vel_img_buf, sim_state, mol_csr, pr_state).
@compute @workgroup_size(128)
fn baro_pr_scale_mols(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (sim_state.batch_aborted != 0u) {
    return;
  }
  let n_mols = mol_csr[0];
  let m = gid.x;
  if (m >= n_mols) {
    return;
  }
  let off_base = 1u;
  let data_base = 1u + n_mols + 1u;
  let start = mol_csr[off_base + m];
  let end = mol_csr[off_base + m + 1u];
  if (start >= end) {
    return;
  }

  let box_old = make_box_df(pr_state.hold_col_hi, pr_state.hold_col_lo, pr_state.hold_inv_hi, pr_state.hold_inv_lo);
  let box_new = make_box_df(sim_state.h_col_hi, sim_state.h_col_lo, sim_state.hinv_row_hi, sim_state.hinv_row_lo);

  let a0 = mol_csr[data_base + start];
  let p0 = pos_buf[a0];
  let r0x = vec2<f32>(p0.hi.x, p0.lo.x);
  let r0y = vec2<f32>(p0.hi.y, p0.lo.y);
  let r0z = vec2<f32>(p0.hi.z, p0.lo.z);

  var sum_mx = vec2<f32>(0.0, 0.0);
  var sum_my = vec2<f32>(0.0, 0.0);
  var sum_mz = vec2<f32>(0.0, 0.0);
  var sum_mvx = vec2<f32>(0.0, 0.0);
  var sum_mvy = vec2<f32>(0.0, 0.0);
  var sum_mvz = vec2<f32>(0.0, 0.0);
  var tot_m: f32 = 0.0;

  for (var k: u32 = start; k < end; k = k + 1u) {
    let idx = mol_csr[data_base + k];
    let pk = pos_buf[idx];
    let vk = vel_img_buf[idx];
    let mk = vk.vel_lo.w;
    let d_df = df_mic_vec3(pk.hi.xyz, pk.lo.xyz, p0.hi.xyz, p0.lo.xyz, box_old);
    sum_mx = df_add(sum_mx, df_mul_f32(d_df.x, mk));
    sum_my = df_add(sum_my, df_mul_f32(d_df.y, mk));
    sum_mz = df_add(sum_mz, df_mul_f32(d_df.z, mk));
    sum_mvx = df_add(sum_mvx, df_mul_f32(vec2<f32>(vk.vel_hi.x, vk.vel_lo.x), mk));
    sum_mvy = df_add(sum_mvy, df_mul_f32(vec2<f32>(vk.vel_hi.y, vk.vel_lo.y), mk));
    sum_mvz = df_add(sum_mvz, df_mul_f32(vec2<f32>(vk.vel_hi.z, vk.vel_lo.z), mk));
    tot_m = tot_m + mk;
  }

  let inv_m = select(0.0, 1.0 / tot_m, tot_m > 0.0);
  let com_x = df_add(r0x, df_mul_f32(sum_mx, inv_m));
  let com_y = df_add(r0y, df_mul_f32(sum_my, inv_m));
  let com_z = df_add(r0z, df_mul_f32(sum_mz, inv_m));

  let vcom_x = df_mul_f32(sum_mvx, inv_m);
  let vcom_y = df_mul_f32(sum_mvy, inv_m);
  let vcom_z = df_mul_f32(sum_mvz, inv_m);

  // Rigid COM position shift: dr_com = (M - I) * r_com (upper-triangular)
  let mp0 = pr_state.m_pos[0];
  let mp1 = pr_state.m_pos[1];
  let mp2 = pr_state.m_pos[2];
  let shift_x = df_add(df_add(df_mul_f32(com_x, mp0.x), df_mul_f32(com_y, mp0.y)), df_mul_f32(com_z, mp0.z));
  let shift_y = df_add(df_mul_f32(com_y, mp1.y), df_mul_f32(com_z, mp1.z));
  let shift_z = df_mul_f32(com_z, mp2.z);

  // Rigid COM velocity shift: dv_com = (M^-T - I) * v_com (lower-triangular; preserves internal bond orthogonality!)
  let mv0 = pr_state.m_vel[0];
  let mv1 = pr_state.m_vel[1];
  let mv2 = pr_state.m_vel[2];
  let dv_x = df_mul_f32(vcom_x, mv0.x);
  let dv_y = df_add(df_mul_f32(vcom_x, mv1.x), df_mul_f32(vcom_y, mv1.y));
  let dv_z = df_add(df_add(df_mul_f32(vcom_x, mv2.x), df_mul_f32(vcom_y, mv2.y)), df_mul_f32(vcom_z, mv2.z));

  for (var k: u32 = start; k < end; k = k + 1u) {
    let idx = mol_csr[data_base + k];
    let pk = pos_buf[idx];
    var vk = vel_img_buf[idx];

    let d_df = df_mic_vec3(pk.hi.xyz, pk.lo.xyz, p0.hi.xyz, p0.lo.xyz, box_old);
    let raw_dx = df_sub(vec2<f32>(pk.hi.x, pk.lo.x), r0x);
    let raw_dy = df_sub(vec2<f32>(pk.hi.y, pk.lo.y), r0y);
    let raw_dz = df_sub(vec2<f32>(pk.hi.z, pk.lo.z), r0z);
    let diff_x = df_sub(d_df.x, raw_dx);
    let diff_y = df_sub(d_df.y, raw_dy);
    let diff_z = df_sub(d_df.z, raw_dz);
    let s_m = df_frac_coords(diff_x, diff_y, diff_z, box_old);
    let mx = i32(round(s_m.x.x));
    let my = i32(round(s_m.y.x));
    let mz = i32(round(s_m.z.x));

    let rx_new = df_add(df_add(r0x, d_df.x), shift_x);
    let ry_new = df_add(df_add(r0y, d_df.y), shift_y);
    let rz_new = df_add(df_add(r0z, d_df.z), shift_z);
    let nw = df_wrap_vec3(rx_new, ry_new, rz_new, box_new);

    pos_buf[idx] = AtomPosDF(
      vec4<f32>(nw.pos.x.x, nw.pos.y.x, nw.pos.z.x, pk.hi.w),
      vec4<f32>(nw.pos.x.y, nw.pos.y.y, nw.pos.z.y, pk.lo.w)
    );

    if (vk.vel_hi.w > 0.0) {
      let nvx = df_add(vec2<f32>(vk.vel_hi.x, vk.vel_lo.x), dv_x);
      let nvy = df_add(vec2<f32>(vk.vel_hi.y, vk.vel_lo.y), dv_y);
      let nvz = df_add(vec2<f32>(vk.vel_hi.z, vk.vel_lo.z), dv_z);
      vk.vel_hi = vec4<f32>(nvx.x, nvy.x, nvz.x, vk.vel_hi.w);
      vk.vel_lo = vec4<f32>(nvx.y, nvy.y, nvz.y, vk.vel_lo.w);
    }
    vk.img = vec4<i32>(
      vk.img.x + nw.img_delta.x - mx,
      vk.img.y + nw.img_delta.y - my,
      vk.img.z + nw.img_delta.z - mz,
      vk.img.w
    );
    vel_img_buf[idx] = vk;
  }
}
