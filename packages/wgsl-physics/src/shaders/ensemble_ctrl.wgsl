// GPU-Side Thermostat/Barostat Control Kernels & Helpers (zero per-step CPU readbacks):
//   - save_pos_old: snapshots pos_buf -> pos_old_buf before vv_step1 for SETTLE/SHAKE
//   - check_disp_pass1: post-constraint / post-barostat MIC max_disp^2 Pass-1 reduction
//   - thermo_vrescale_ctrl: 1-thread Bussi-Donadio-Parrinello (2007) V-rescale control (exact N_dof, Philox4x32-10)
//   - apply_vel_scale: parallel velocity scaling in hi/lo double-float
//   - langevin_o_pre / langevin_o_post: deterministic OBABO Langevin half-steps (Philox4x32-10)
//   - baro_crescale_ctrl: 1-thread Bernetti-Bussi (2020) isotropic C-rescale control (exact units, Philox4x32-10)
//   - baro_scale_mols: zero-atomic per-molecule/cluster COM coordinate scaling + inverse velocity scaling
//   - init_vel_mb: deterministic Philox Maxwell-Boltzmann velocity initialization
//
// Storage buffers: max 7 per entry point (<= 8). Workgroup size: 128. Shared mem: 1.0 KiB (<= 16 KiB).

@group(0) @binding(0) var<uniform> u: SimUniforms;
@group(0) @binding(1) var<storage, read_write> pos_buf: array<AtomPosDF>;
@group(0) @binding(2) var<storage, read_write> pos_old_buf: array<AtomPosDF>;
@group(0) @binding(3) var<storage, read_write> vel_img_buf: array<AtomVelImgDF>;
@group(0) @binding(4) var<storage, read> ref_buf: array<AtomRefDF>;
@group(0) @binding(5) var<storage, read_write> sim_state: SimState;
@group(0) @binding(6) var<storage, read> mol_csr: array<u32>;
@group(0) @binding(7) var<storage, read_write> reduce_scratch: array<ReducePartial>;
@group(0) @binding(8) var<storage, read_write> diag: GpuDiagnostics;

// Note: WebGPU auto-layout only binds storage buffers statically referenced by each entry point,
// so every individual entry point binds strictly <= 6 storage buffers (well under the 8-buffer cap)!

var<workgroup> sh_disp2: array<f32, 128>;

@compute @workgroup_size(128)
fn save_pos_old(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (sim_state.batch_aborted != 0u) {
    return;
  }
  let i = gid.x;
  if (i >= u.n_atoms) {
    return;
  }
  pos_old_buf[i] = pos_buf[i];
}

@compute @workgroup_size(128)
fn check_disp_pass1(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(local_invocation_id) lid_v: vec3<u32>,
  @builtin(workgroup_id) wg_v: vec3<u32>
) {
  let lid = lid_v.x;
  let i = gid.x;
  var d2: f32 = 0.0;
  if (sim_state.batch_aborted == 0u && i < u.n_atoms) {
    let p = pos_buf[i];
    let r = ref_buf[i];
    let box_df = make_box_df(sim_state.h_col_hi, sim_state.h_col_lo, sim_state.hinv_row_hi, sim_state.hinv_row_lo);
    let d_df = df_mic_vec3(p.hi.xyz, p.lo.xyz, r.r_ref_hi.xyz, r.r_ref_lo.xyz, box_df);
    let dx = d_df.x.x;
    let dy = d_df.y.x;
    let dz = d_df.z.x;
    d2 = dx * dx + dy * dy + dz * dz;
  }
  sh_disp2[lid] = d2;
  for (var stride: u32 = 64u; stride > 0u; stride = stride >> 1u) {
    workgroupBarrier();
    if (lid < stride) {
      sh_disp2[lid] = max(sh_disp2[lid], sh_disp2[lid + stride]);
    }
  }
  if (lid == 0u && sim_state.batch_aborted == 0u) {
    let z = vec2<f32>(0.0, 0.0);
    reduce_scratch[wg_v.x] = ReducePartial(z, vec2<f32>(sh_disp2[0], 0.0), z, z, z, z, z, z, z, z);
  }
}

// 1-thread GPU control kernel for Bussi-Donadio-Parrinello (2007) V-rescale thermostat.
@compute @workgroup_size(1)
fn thermo_vrescale_ctrl() {
  if (sim_state.batch_aborted != 0u) {
    return;
  }
  let thermo_mode = (u.flags >> 8u) & 3u;
  if (thermo_mode != 1u || u.tau_t <= 0.0 || u.target_temp <= 0.0) {
    sim_state.thermo_baro.x = 1.0;
    return;
  }

  let k_cur = sim_state.e_kin_tot.x + sim_state.e_kin_tot.y;
  if (k_cur <= 1e-20) {
    sim_state.thermo_baro.x = 1.0;
    return;
  }

  let ndof = max(1.0, u.n_dof);
  let k_bar = 0.5 * ndof * u.kb_const * u.target_temp;
  let c = exp(-u.dt / u.tau_t);
  let one_minus_c = 1.0 - c;

  let key = vec2<u32>(u.prng_seed_lo, u.prng_seed_hi);
  let n4 = philox_normal4(vec4<u32>(sim_state.step_lo, sim_state.step_hi, 0x56524553u, 0u), key);
  let r1 = n4.x;
  let s_rest = philox_chi2(ndof - 1.0, sim_state.step_lo, sim_state.step_hi, 0x56524554u, key);

  let k_new = k_cur
    + one_minus_c * ((k_bar / ndof) * (r1 * r1 + s_rest) - k_cur)
    + 2.0 * r1 * sqrt(max(0.0, c * one_minus_c * (k_bar / ndof) * k_cur));

  let alpha = sqrt(max(0.0, k_new) / k_cur);
  sim_state.thermo_baro.x = alpha;

  // Update reduced kinetic energy & tensor consistently on GPU
  let a2 = alpha * alpha;
  let ekin_s = df_mul_f32(vec2<f32>(sim_state.e_kin_tot.x, sim_state.e_kin_tot.y), a2);
  sim_state.e_kin_tot = vec4<f32>(ekin_s.x, ekin_s.y, sim_state.e_kin_tot.z, sim_state.e_kin_tot.w);

  let kxx = df_mul_f32(vec2<f32>(sim_state.kin_diag_hi.x, sim_state.kin_diag_lo.x), a2);
  let kyy = df_mul_f32(vec2<f32>(sim_state.kin_diag_hi.y, sim_state.kin_diag_lo.y), a2);
  let kzz = df_mul_f32(vec2<f32>(sim_state.kin_diag_hi.z, sim_state.kin_diag_lo.z), a2);
  let kxy = df_mul_f32(vec2<f32>(sim_state.kin_diag_hi.w, sim_state.kin_diag_lo.w), a2);
  let kxz = df_mul_f32(vec2<f32>(sim_state.kin_off_df.x, sim_state.kin_off_df.y), a2);
  let kyz = df_mul_f32(vec2<f32>(sim_state.kin_off_df.z, sim_state.kin_off_df.w), a2);
  sim_state.kin_diag_hi = vec4<f32>(kxx.x, kyy.x, kzz.x, kxy.x);
  sim_state.kin_diag_lo = vec4<f32>(kxx.y, kyy.y, kzz.y, kxy.y);
  sim_state.kin_off_df = vec4<f32>(kxz.x, kxz.y, kyz.x, kyz.y);
}

@compute @workgroup_size(128)
fn apply_vel_scale(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (sim_state.batch_aborted != 0u) {
    return;
  }
  let i = gid.x;
  if (i >= u.n_atoms) {
    return;
  }
  let alpha = sim_state.thermo_baro.x;
  if (alpha == 1.0) {
    return;
  }
  var v = vel_img_buf[i];
  if (v.vel_hi.w == 0.0) {
    return;
  }
  let vx = df_mul_f32(vec2<f32>(v.vel_hi.x, v.vel_lo.x), alpha);
  let vy = df_mul_f32(vec2<f32>(v.vel_hi.y, v.vel_lo.y), alpha);
  let vz = df_mul_f32(vec2<f32>(v.vel_hi.z, v.vel_lo.z), alpha);
  v.vel_hi = vec4<f32>(vx.x, vy.x, vz.x, v.vel_hi.w);
  v.vel_lo = vec4<f32>(vx.y, vy.y, vz.y, v.vel_lo.w);
  vel_img_buf[i] = v;
}

fn run_langevin_o_half(i: u32, substream: u32) {
  if (sim_state.batch_aborted != 0u || i >= u.n_atoms) {
    return;
  }
  let thermo_mode = (u.flags >> 8u) & 3u;
  if (thermo_mode != 2u || u.tau_t <= 0.0) {
    return;
  }
  var v = vel_img_buf[i];
  let inv_m = v.vel_hi.w;
  if (inv_m == 0.0) {
    return;
  }
  // Exact Ornstein-Uhlenbeck half-step h = dt / 2 for friction gamma = 1 / tau_t:
  // v <- c1 * v + c2 * sqrt(kB * T * inv_m) * N(0, 1)
  let c1 = exp(-u.half_dt / u.tau_t);
  let c2 = sqrt(max(0.0, 1.0 - c1 * c1));
  let sigma = c2 * sqrt(max(0.0, u.kb_const * u.target_temp * inv_m));

  let key = vec2<u32>(u.prng_seed_lo, u.prng_seed_hi);
  let n4 = philox_normal4(vec4<u32>(sim_state.step_lo, sim_state.step_hi, substream, i), key);

  let vx = df_add_f32(df_mul_f32(vec2<f32>(v.vel_hi.x, v.vel_lo.x), c1), sigma * n4.x);
  let vy = df_add_f32(df_mul_f32(vec2<f32>(v.vel_hi.y, v.vel_lo.y), c1), sigma * n4.y);
  let vz = df_add_f32(df_mul_f32(vec2<f32>(v.vel_hi.z, v.vel_lo.z), c1), sigma * n4.z);
  v.vel_hi = vec4<f32>(vx.x, vy.x, vz.x, inv_m);
  v.vel_lo = vec4<f32>(vx.y, vy.y, vz.y, v.vel_lo.w);
  vel_img_buf[i] = v;
}

@compute @workgroup_size(128)
fn langevin_o_pre(@builtin(global_invocation_id) gid: vec3<u32>) {
  run_langevin_o_half(gid.x, 0x4C414E30u);
}

@compute @workgroup_size(128)
fn langevin_o_post(@builtin(global_invocation_id) gid: vec3<u32>) {
  run_langevin_o_half(gid.x, 0x4C414E31u);
}

// 1-thread GPU control kernel for isotropic C-rescale barostat (Bernetti & Bussi 2020, JCP 153:114107).
@compute @workgroup_size(1)
fn baro_crescale_ctrl() {
  if (sim_state.batch_aborted != 0u) {
    return;
  }
  let baro_mode = (u.flags >> 10u) & 3u;
  if (baro_mode != 1u || u.tau_p <= 0.0 || u.compressibility <= 0.0) {
    sim_state.thermo_baro.y = 1.0;
    sim_state.thermo_baro.z = 1.0;
    return;
  }

  let lx_old = vec2<f32>(sim_state.h_col_hi[0].x, sim_state.h_col_lo[0].x);
  let ly_old = vec2<f32>(sim_state.h_col_hi[1].y, sim_state.h_col_lo[1].y);
  let lz_old = vec2<f32>(sim_state.h_col_hi[2].z, sim_state.h_col_lo[2].z);
  let xy_old = vec2<f32>(sim_state.h_col_hi[1].x, sim_state.h_col_lo[1].x);
  let xz_old = vec2<f32>(sim_state.h_col_hi[2].x, sim_state.h_col_lo[2].x);
  let yz_old = vec2<f32>(sim_state.h_col_hi[2].y, sim_state.h_col_lo[2].y);

  // Stash full old H in baro_tensor[0..2] for baro_scale_mols
  sim_state.baro_tensor[0] = vec4<f32>(lx_old.x, ly_old.x, lz_old.x, xy_old.x);
  sim_state.baro_tensor[1] = vec4<f32>(lx_old.y, ly_old.y, lz_old.y, xy_old.y);
  sim_state.baro_tensor[2] = vec4<f32>(xz_old.x, yz_old.x, xz_old.y, yz_old.y);

  let vol = (lx_old.x + lx_old.y) * (ly_old.x + ly_old.y) * (lz_old.x + lz_old.y);
  let e_kin = sim_state.e_kin_tot.x + sim_state.e_kin_tot.y;
  let w_tr = (sim_state.vir_diag_hi.x + sim_state.vir_diag_lo.x)
           + (sim_state.vir_diag_hi.y + sim_state.vir_diag_lo.y)
           + (sim_state.vir_diag_hi.z + sim_state.vir_diag_lo.z);
  let p_inst = (u.p_fac / (3.0 * vol)) * (2.0 * e_kin + w_tr);

  // Bernetti & Bussi (2020) exact exponential isotropic scaling:
  // d(ln V) = -(beta_T * dt / tau_P) * (P_0 - P) + sqrt(2 * kB * T_0 * P_fac * beta_T * dt / (V * tau_P)) * R_p
  let key = vec2<u32>(u.prng_seed_lo, u.prng_seed_hi);
  let n4 = philox_normal4(vec4<u32>(sim_state.step_lo, sim_state.step_hi, 0x43524553u, 0u), key);
  let rp = n4.x;

  let drift = -(u.compressibility * u.dt / u.tau_p) * (u.target_press - p_inst);
  let var_ln_v = max(0.0, (2.0 * u.kb_const * u.target_temp * u.p_fac * u.compressibility * u.dt) / (vol * u.tau_p));
  let d_ln_l = (1.0 / 3.0) * (drift + sqrt(var_ln_v) * rp);
  let mu = clamp(exp(d_ln_l), 0.99, 1.01);
  let inv_mu = 1.0 / mu;

  sim_state.thermo_baro.y = mu;
  sim_state.thermo_baro.z = inv_mu;

  // Update active box H = mu * H_old and H^-1 = (1/mu) * H_old^-1 in hi/lo double-float (orthorhombic & triclinic)
  let lx_new = df_mul_f32(lx_old, mu);
  let ly_new = df_mul_f32(ly_old, mu);
  let lz_new = df_mul_f32(lz_old, mu);
  let xy_new = df_mul_f32(xy_old, mu);
  let xz_new = df_mul_f32(xz_old, mu);
  let yz_new = df_mul_f32(yz_old, mu);

  sim_state.h_col_hi[0].x = lx_new.x;
  sim_state.h_col_lo[0].x = lx_new.y;
  sim_state.h_col_hi[1].x = xy_new.x;
  sim_state.h_col_lo[1].x = xy_new.y;
  sim_state.h_col_hi[1].y = ly_new.x;
  sim_state.h_col_lo[1].y = ly_new.y;
  sim_state.h_col_hi[2].x = xz_new.x;
  sim_state.h_col_lo[2].x = xz_new.y;
  sim_state.h_col_hi[2].y = yz_new.x;
  sim_state.h_col_lo[2].y = yz_new.y;
  sim_state.h_col_hi[2].z = lz_new.x;
  sim_state.h_col_lo[2].z = lz_new.y;

  let i00_new = df_mul_f32(vec2<f32>(sim_state.hinv_row_hi[0].x, sim_state.hinv_row_lo[0].x), inv_mu);
  let i01_new = df_mul_f32(vec2<f32>(sim_state.hinv_row_hi[0].y, sim_state.hinv_row_lo[0].y), inv_mu);
  let i02_new = df_mul_f32(vec2<f32>(sim_state.hinv_row_hi[0].z, sim_state.hinv_row_lo[0].z), inv_mu);
  let i11_new = df_mul_f32(vec2<f32>(sim_state.hinv_row_hi[1].y, sim_state.hinv_row_lo[1].y), inv_mu);
  let i12_new = df_mul_f32(vec2<f32>(sim_state.hinv_row_hi[1].z, sim_state.hinv_row_lo[1].z), inv_mu);
  let i22_new = df_mul_f32(vec2<f32>(sim_state.hinv_row_hi[2].z, sim_state.hinv_row_lo[2].z), inv_mu);

  let h_perp_x = 1.0 / sqrt(i00_new.x * i00_new.x + i01_new.x * i01_new.x + i02_new.x * i02_new.x);
  let h_perp_y = 1.0 / sqrt(i11_new.x * i11_new.x + i12_new.x * i12_new.x);
  let h_perp_z = lz_new.x;
  let min_hp = min(h_perp_x, min(h_perp_y, h_perp_z));

  sim_state.hinv_row_hi[0] = vec4<f32>(i00_new.x, i01_new.x, i02_new.x, 0.249 * min_hp * min_hp);
  sim_state.hinv_row_lo[0] = vec4<f32>(i00_new.y, i01_new.y, i02_new.y, 0.0);
  sim_state.hinv_row_hi[1] = vec4<f32>(0.0, i11_new.x, i12_new.x, 0.0);
  sim_state.hinv_row_lo[1] = vec4<f32>(0.0, i11_new.y, i12_new.y, 0.0);
  sim_state.hinv_row_hi[2] = vec4<f32>(0.0, 0.0, i22_new.x, 0.0);
  sim_state.hinv_row_lo[2] = vec4<f32>(0.0, 0.0, i22_new.y, 0.0);

  // Guard perpendicular-height cell width under NPT compression: h_perp_alpha >= cell_n_alpha * r_list
  if (
    (u.cell_nx > 1u && h_perp_x < f32(u.cell_nx) * u.r_list) ||
    (u.cell_ny > 1u && h_perp_y < f32(u.cell_ny) * u.r_list) ||
    (u.cell_nz > 1u && h_perp_z < f32(u.cell_nz) * u.r_list)
  ) {
    atomicAdd(&diag.cell_overflow, 1u);
    sim_state.batch_aborted = 1u;
  }

  // Update reduced kinetic energy & tensor for inverse velocity scaling v <- v / mu
  let inv_m2 = inv_mu * inv_mu;
  let ekin_s = df_mul_f32(vec2<f32>(sim_state.e_kin_tot.x, sim_state.e_kin_tot.y), inv_m2);
  sim_state.e_kin_tot = vec4<f32>(ekin_s.x, ekin_s.y, sim_state.e_kin_tot.z, sim_state.e_kin_tot.w);
  let kxx = df_mul_f32(vec2<f32>(sim_state.kin_diag_hi.x, sim_state.kin_diag_lo.x), inv_m2);
  let kyy = df_mul_f32(vec2<f32>(sim_state.kin_diag_hi.y, sim_state.kin_diag_lo.y), inv_m2);
  let kzz = df_mul_f32(vec2<f32>(sim_state.kin_diag_hi.z, sim_state.kin_diag_lo.z), inv_m2);
  let kxy = df_mul_f32(vec2<f32>(sim_state.kin_diag_hi.w, sim_state.kin_diag_lo.w), inv_m2);
  let kxz = df_mul_f32(vec2<f32>(sim_state.kin_off_df.x, sim_state.kin_off_df.y), inv_m2);
  let kyz = df_mul_f32(vec2<f32>(sim_state.kin_off_df.z, sim_state.kin_off_df.w), inv_m2);
  sim_state.kin_diag_hi = vec4<f32>(kxx.x, kyy.x, kzz.x, kxy.x);
  sim_state.kin_diag_lo = vec4<f32>(kxx.y, kyy.y, kzz.y, kxy.y);
  sim_state.kin_off_df = vec4<f32>(kxz.x, kxz.y, kyz.x, kyz.y);
}

// 1 thread per molecule / constraint cluster: scales molecular COM by mu (leaving intra-molecular
// bond lengths untouched!) and scales velocities by 1/mu (preserving r_ij . v_ij = 0).
@compute @workgroup_size(128)
fn baro_scale_mols(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (sim_state.batch_aborted != 0u) {
    return;
  }
  let mu = sim_state.thermo_baro.y;
  let inv_mu = sim_state.thermo_baro.z;
  if (mu == 1.0) {
    return;
  }
  let n_mols = mol_csr[0];
  let m = gid.x;
  if (m >= n_mols) {
    return;
  }
  // Combined mol_csr layout: [ n_mols | offsets (n_mols + 1) | atom_ids (n_atoms) ]
  let off_base = 1u;
  let data_base = 1u + n_mols + 1u;
  let start = mol_csr[off_base + m];
  let end = mol_csr[off_base + m + 1u];
  if (start >= end) {
    return;
  }

  let Lx_old = vec2<f32>(sim_state.baro_tensor[0].x, sim_state.baro_tensor[1].x);
  let Ly_old = vec2<f32>(sim_state.baro_tensor[0].y, sim_state.baro_tensor[1].y);
  let Lz_old = vec2<f32>(sim_state.baro_tensor[0].z, sim_state.baro_tensor[1].z);
  let xy_old = vec2<f32>(sim_state.baro_tensor[0].w, sim_state.baro_tensor[1].w);
  let xz_old = vec2<f32>(sim_state.baro_tensor[2].x, sim_state.baro_tensor[2].z);
  let yz_old = vec2<f32>(sim_state.baro_tensor[2].y, sim_state.baro_tensor[2].w);

  let box_new = make_box_df(sim_state.h_col_hi, sim_state.h_col_lo, sim_state.hinv_row_hi, sim_state.hinv_row_lo);
  // Build BoxDF for H_old (H_old^-1 = mu * H_new^-1)
  let box_old = BoxDF(
    Lx_old, Ly_old, Lz_old,
    xy_old, xz_old, yz_old,
    df_mul_f32(box_new.inv00, mu),
    df_mul_f32(box_new.inv01, mu),
    df_mul_f32(box_new.inv02, mu),
    df_mul_f32(box_new.inv11, mu),
    df_mul_f32(box_new.inv12, mu),
    df_mul_f32(box_new.inv22, mu),
    box_new.ws_r2_bound * inv_mu * inv_mu,
    box_new.is_triclinic
  );

  let a0 = mol_csr[data_base + start];
  let p0 = pos_buf[a0];
  let r0x = vec2<f32>(p0.hi.x, p0.lo.x);
  let r0y = vec2<f32>(p0.hi.y, p0.lo.y);
  let r0z = vec2<f32>(p0.hi.z, p0.lo.z);

  // Compute molecule COM relative to atom a0 using H_old MIC
  var sum_mx = vec2<f32>(0.0, 0.0);
  var sum_my = vec2<f32>(0.0, 0.0);
  var sum_mz = vec2<f32>(0.0, 0.0);
  var tot_m: f32 = 0.0;

  for (var k: u32 = start; k < end; k = k + 1u) {
    let idx = mol_csr[data_base + k];
    let pk = pos_buf[idx];
    let mk = vel_img_buf[idx].vel_lo.w;
    let d_df = df_mic_vec3(pk.hi.xyz, pk.lo.xyz, p0.hi.xyz, p0.lo.xyz, box_old);
    sum_mx = df_add(sum_mx, df_mul_f32(d_df.x, mk));
    sum_my = df_add(sum_my, df_mul_f32(d_df.y, mk));
    sum_mz = df_add(sum_mz, df_mul_f32(d_df.z, mk));
    tot_m = tot_m + mk;
  }

  let inv_m = select(0.0, 1.0 / tot_m, tot_m > 0.0);
  let com_x = df_add(r0x, df_mul_f32(sum_mx, inv_m));
  let com_y = df_add(r0y, df_mul_f32(sum_my, inv_m));
  let com_z = df_add(r0z, df_mul_f32(sum_mz, inv_m));

  // Shift every atom in molecule rigidly by (mu - 1) * r_com and wrap into H_new
  let d_mu = mu - 1.0;
  let shift_x = df_mul_f32(com_x, d_mu);
  let shift_y = df_mul_f32(com_y, d_mu);
  let shift_z = df_mul_f32(com_z, d_mu);

  for (var k: u32 = start; k < end; k = k + 1u) {
    let idx = mol_csr[data_base + k];
    let pk = pos_buf[idx];
    var vk = vel_img_buf[idx];

    // Exact MIC displacement from a0 under H_old and corresponding integer image offset
    let d_df = df_mic_vec3(pk.hi.xyz, pk.lo.xyz, p0.hi.xyz, p0.lo.xyz, box_old);
    let raw_dx = df_sub(vec2<f32>(pk.hi.x, pk.lo.x), r0x);
    let raw_dy = df_sub(vec2<f32>(pk.hi.y, pk.lo.y), r0y);
    let raw_dz = df_sub(vec2<f32>(pk.hi.z, pk.lo.z), r0z);
    // diff = d_df - raw = H_old * m_k (integer periodic shift applied during unwrapping)
    let diff_x = df_sub(d_df.x, raw_dx);
    let diff_y = df_sub(d_df.y, raw_dy);
    let diff_z = df_sub(d_df.z, raw_dz);
    let s_m = df_frac_coords(diff_x, diff_y, diff_z, box_old);
    let mx = i32(round(s_m.x.x));
    let my = i32(round(s_m.y.x));
    let mz = i32(round(s_m.z.x));

    // Rigidly shift the unwrapped atom by (mu - 1)*r_com so intra-molecular bonds NEVER stretch across PBC!
    let rx_shifted = df_add(df_add(r0x, d_df.x), shift_x);
    let ry_shifted = df_add(df_add(r0y, d_df.y), shift_y);
    let rz_shifted = df_add(df_add(r0z, d_df.z), shift_z);

    let nw = df_wrap_vec3(rx_shifted, ry_shifted, rz_shifted, box_new);

    pos_buf[idx] = AtomPosDF(
      vec4<f32>(nw.pos.x.x, nw.pos.y.x, nw.pos.z.x, pk.hi.w),
      vec4<f32>(nw.pos.x.y, nw.pos.y.y, nw.pos.z.y, pk.lo.w)
    );
    let nvx = df_mul_f32(vec2<f32>(vk.vel_hi.x, vk.vel_lo.x), inv_mu);
    let nvy = df_mul_f32(vec2<f32>(vk.vel_hi.y, vk.vel_lo.y), inv_mu);
    let nvz = df_mul_f32(vec2<f32>(vk.vel_hi.z, vk.vel_lo.z), inv_mu);
    vk.vel_hi = vec4<f32>(nvx.x, nvy.x, nvz.x, vk.vel_hi.w);
    vk.vel_lo = vec4<f32>(nvx.y, nvy.y, nvz.y, vk.vel_lo.w);
    vk.img = vec4<i32>(
      vk.img.x + nw.img_delta.x - mx,
      vk.img.y + nw.img_delta.y - my,
      vk.img.z + nw.img_delta.z - mz,
      vk.img.w
    );
    vel_img_buf[idx] = vk;
  }
}

// Deterministic Philox Maxwell-Boltzmann velocity initialization (when .gro omits velocities).
@compute @workgroup_size(128)
fn init_vel_mb(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= u.n_atoms) {
    return;
  }
  var v = vel_img_buf[i];
  let inv_m = v.vel_hi.w;
  if (inv_m == 0.0 || u.target_temp <= 0.0) {
    return;
  }
  let sigma = sqrt(u.kb_const * u.target_temp * inv_m);
  let key = vec2<u32>(u.prng_seed_lo, u.prng_seed_hi);
  let n4 = philox_normal4(vec4<u32>(0u, 0u, 0x494E4954u, i), key);
  v.vel_hi = vec4<f32>(sigma * n4.x, sigma * n4.y, sigma * n4.z, inv_m);
  v.vel_lo = vec4<f32>(0.0, 0.0, 0.0, v.vel_lo.w);
  vel_img_buf[i] = v;
}
