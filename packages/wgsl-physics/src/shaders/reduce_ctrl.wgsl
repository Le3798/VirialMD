// Deterministic Pass-2 Single-Workgroup Tree Reductions & GPU Control Kernels.
// Handles:
//   - check_rebuild_pass2: max_disp2 Pass-2 (+ NPT box-change guard) & indirect dispatch args update
//   - force_rebuild_setup: forces rebuild indirect dispatch args (step 0 / resume)
//   - nlist_check_cap: checks CSR total <= capacity; increments rebuild_count or aborts batch
//   - reduce_nb_pass2: deterministic df Pass-2 for E_lj, E_coul_sr, W_nb (resets step force accumulators)
//   - reduce_term_pass2: deterministic df Pass-2 accumulating bonded / excl / constraint virial terms
//   - finalize_step_virial: folds 0.5*(2*W_cpos) + 0.5*(2*W_cvel) into total sim_state.vir
//   - reduce_kin_pass2 / reduce_kin_pass2_no_inc: deterministic df Pass-2 for E_kin, K[6], + step increment
//
// Storage buffers: max 6 per entry point (<= 8). Workgroup size: 128 (<= 256). Shared mem: 8.5 KiB (<= 16 KiB).

struct ReduceTermCfg {
  n_wg: u32,
  slot: u32, // 0=excl, 1=bond, 2=angle, 3=prop_dih, 4=imp_dih, 5=pairs14, 6=cpos_reset, 7=cpos_add, 8=cvel_reset, 9=cvel_add
  pad0: u32,
  pad1: u32,
};

@group(0) @binding(0) var<uniform> u: SimUniforms;
@group(0) @binding(1) var<storage, read> reduce_scratch: array<ReducePartial>;
@group(0) @binding(2) var<storage, read> nlist_offsets: array<u32>;
@group(0) @binding(3) var<storage, read_write> sim_state: SimState;
@group(0) @binding(4) var<storage, read_write> indirect_args: IndirectDispatchArgs;
@group(0) @binding(5) var<storage, read_write> diag: GpuDiagnostics;
@group(0) @binding(6) var<storage, read_write> ext_state: EnergyVirialExt;
@group(0) @binding(7) var<uniform> term_cfg: ReduceTermCfg;

var<workgroup> sh_max_d2: array<f32, 128>;
var<workgroup> sh_e0: array<vec2<f32>, 128>;
var<workgroup> sh_e1: array<vec2<f32>, 128>;
var<workgroup> sh_t0: array<vec2<f32>, 128>;
var<workgroup> sh_t1: array<vec2<f32>, 128>;
var<workgroup> sh_t2: array<vec2<f32>, 128>;
var<workgroup> sh_t3: array<vec2<f32>, 128>;
var<workgroup> sh_t4: array<vec2<f32>, 128>;
var<workgroup> sh_t5: array<vec2<f32>, 128>;

fn ceil_div(a: u32, b: u32) -> u32 {
  return (a + b - 1u) / b;
}

fn write_rebuild_indirect(do_rebuild: bool) {
  let yz = select(0u, 1u, do_rebuild);
  indirect_args.slots[0] = vec4<u32>(select(0u, ceil_div(u.n_atoms, 128u), do_rebuild), yz, yz, 0u);
  indirect_args.slots[1] = vec4<u32>(select(0u, ceil_div(u.n_cells, 128u), do_rebuild), yz, yz, 0u);
  indirect_args.slots[2] = vec4<u32>(select(0u, ceil_div(u.n_cells, 64u), do_rebuild), yz, yz, 0u);
  indirect_args.slots[3] = vec4<u32>(select(0u, ceil_div(u.n_atoms, 64u), do_rebuild), yz, yz, 0u);
  indirect_args.slots[4] = vec4<u32>(select(0u, ceil_div(u.n_cells, 512u), do_rebuild), yz, yz, 0u);
  indirect_args.slots[5] = vec4<u32>(select(0u, ceil_div(u.n_atoms, 512u), do_rebuild), yz, yz, 0u);
  indirect_args.slots[6] = vec4<u32>(select(0u, 1u, do_rebuild), yz, yz, 0u);
}

@compute @workgroup_size(1)
fn force_rebuild_setup() {
  let do_rebuild = (sim_state.batch_aborted == 0u) && (sim_state.rebuild_needed != 0u);
  write_rebuild_indirect(do_rebuild);
}

@compute @workgroup_size(128)
fn check_rebuild_pass2(@builtin(local_invocation_id) lid_v: vec3<u32>) {
  let lid = lid_v.x;
  let n_wg = ceil_div(u.n_atoms, 128u);

  var m: f32 = 0.0;
  if (sim_state.batch_aborted == 0u) {
    for (var k: u32 = lid; k < n_wg; k = k + 128u) {
      m = max(m, reduce_scratch[k].e1.x);
    }
  }
  sh_max_d2[lid] = m;

  for (var stride: u32 = 64u; stride > 0u; stride = stride >> 1u) {
    workgroupBarrier();
    if (lid < stride) {
      sh_max_d2[lid] = max(sh_max_d2[lid], sh_max_d2[lid + stride]);
    }
  }

  if (lid == 0u) {
    if (sim_state.batch_aborted != 0u) {
      write_rebuild_indirect(false);
      return;
    }
    let max_d2 = sh_max_d2[0];
    sim_state.max_disp2_u32 = bitcast<u32>(max_d2);

    // Account for NPT orthorhombic or triclinic box change since last neighbor rebuild (0 identically in NVE/NVT).
    let dlx = abs(sim_state.h_col_hi[0].x - sim_state.href_col_hi[0].x);
    let dly = abs(sim_state.h_col_hi[1].y - sim_state.href_col_hi[1].y);
    let dlz = abs(sim_state.h_col_hi[2].z - sim_state.href_col_hi[2].z);
    let dxy = abs(sim_state.h_col_hi[1].x - sim_state.href_col_hi[1].x);
    let dxz = abs(sim_state.h_col_hi[2].x - sim_state.href_col_hi[2].x);
    let dyz = abs(sim_state.h_col_hi[2].y - sim_state.href_col_hi[2].y);
    let dh_frob = sqrt(dlx * dlx + dly * dly + dlz * dlz + dxy * dxy + dxz * dxz + dyz * dyz);

    var need = (max_d2 >= u.half_skin2) || (sim_state.rebuild_needed != 0u);
    if (dh_frob > 0.0) {
      let eff_d = sqrt(max_d2) + dh_frob;
      need = need || (eff_d * eff_d >= u.half_skin2);
    }
    sim_state.rebuild_needed = select(0u, 1u, need);
    write_rebuild_indirect(need);
  }
}

@compute @workgroup_size(1)
fn nlist_check_cap() {
  if (sim_state.batch_aborted != 0u) {
    return;
  }
  let total = nlist_offsets[u.n_atoms];
  sim_state.nlist_entries = total;
  if (total > sim_state.nlist_capacity) {
    atomicAdd(&diag.nlist_overflow, 1u);
    atomicMax(&diag.required_nlist_cap, total);
    sim_state.batch_aborted = 1u;
    return;
  }
  sim_state.rebuild_count = sim_state.rebuild_count + 1u;
  sim_state.rebuild_needed = 0u;
}

fn pass2_reduce_partials(lid: u32, n_wg: u32) {
  var e0 = vec2<f32>(0.0, 0.0);
  var e1 = vec2<f32>(0.0, 0.0);
  var t0 = vec2<f32>(0.0, 0.0);
  var t1 = vec2<f32>(0.0, 0.0);
  var t2 = vec2<f32>(0.0, 0.0);
  var t3 = vec2<f32>(0.0, 0.0);
  var t4 = vec2<f32>(0.0, 0.0);
  var t5 = vec2<f32>(0.0, 0.0);

  if (sim_state.batch_aborted == 0u) {
    // Fixed ascending workgroup index order => bitwise-repeatable reduction.
    for (var k: u32 = lid; k < n_wg; k = k + 128u) {
      let p = reduce_scratch[k];
      e0 = df_add(e0, p.e0);
      e1 = df_add(e1, p.e1);
      t0 = df_add(t0, p.t0);
      t1 = df_add(t1, p.t1);
      t2 = df_add(t2, p.t2);
      t3 = df_add(t3, p.t3);
      t4 = df_add(t4, p.t4);
      t5 = df_add(t5, p.t5);
    }
  }

  sh_e0[lid] = e0;
  sh_e1[lid] = e1;
  sh_t0[lid] = t0;
  sh_t1[lid] = t1;
  sh_t2[lid] = t2;
  sh_t3[lid] = t3;
  sh_t4[lid] = t4;
  sh_t5[lid] = t5;

  for (var stride: u32 = 64u; stride > 0u; stride = stride >> 1u) {
    workgroupBarrier();
    if (lid < stride) {
      sh_e0[lid] = df_add(sh_e0[lid], sh_e0[lid + stride]);
      sh_e1[lid] = df_add(sh_e1[lid], sh_e1[lid + stride]);
      sh_t0[lid] = df_add(sh_t0[lid], sh_t0[lid + stride]);
      sh_t1[lid] = df_add(sh_t1[lid], sh_t1[lid + stride]);
      sh_t2[lid] = df_add(sh_t2[lid], sh_t2[lid + stride]);
      sh_t3[lid] = df_add(sh_t3[lid], sh_t3[lid + stride]);
      sh_t4[lid] = df_add(sh_t4[lid], sh_t4[lid + stride]);
      sh_t5[lid] = df_add(sh_t5[lid], sh_t5[lid + stride]);
    }
  }
}

fn add_to_force_virial(t0: vec2<f32>, t1: vec2<f32>, t2: vec2<f32>, t3: vec2<f32>, t4: vec2<f32>, t5: vec2<f32>) {
  let wxx = df_add(vec2<f32>(ext_state.wforce_diag_hi.x, ext_state.wforce_diag_lo.x), t0);
  let wyy = df_add(vec2<f32>(ext_state.wforce_diag_hi.y, ext_state.wforce_diag_lo.y), t1);
  let wzz = df_add(vec2<f32>(ext_state.wforce_diag_hi.z, ext_state.wforce_diag_lo.z), t2);
  let wxy = df_add(vec2<f32>(ext_state.wforce_diag_hi.w, ext_state.wforce_diag_lo.w), t3);
  let wxz = df_add(vec2<f32>(ext_state.wforce_off_df.x, ext_state.wforce_off_df.y), t4);
  let wyz = df_add(vec2<f32>(ext_state.wforce_off_df.z, ext_state.wforce_off_df.w), t5);

  ext_state.wforce_diag_hi = vec4<f32>(wxx.x, wyy.x, wzz.x, wxy.x);
  ext_state.wforce_diag_lo = vec4<f32>(wxx.y, wyy.y, wzz.y, wxy.y);
  ext_state.wforce_off_df = vec4<f32>(wxz.x, wxz.y, wyz.x, wyz.y);

  sim_state.vir_diag_hi = ext_state.wforce_diag_hi;
  sim_state.vir_diag_lo = ext_state.wforce_diag_lo;
  sim_state.vir_off_df = ext_state.wforce_off_df;
}

@compute @workgroup_size(128)
fn reduce_nb_pass2(@builtin(local_invocation_id) lid_v: vec3<u32>) {
  let lid = lid_v.x;
  let n_wg = ceil_div(u.n_atoms, 128u);
  pass2_reduce_partials(lid, n_wg);

  if (lid == 0u && sim_state.batch_aborted == 0u) {
    let e_lj = sh_e0[0];
    let e_coul = sh_e1[0];
    let e_pot = df_add(e_lj, e_coul);
    sim_state.e_lj_coul = vec4<f32>(e_lj.x, e_lj.y, e_coul.x, e_coul.y);
    sim_state.e_lr_bonded = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    sim_state.e_kin_tot = vec4<f32>(sim_state.e_kin_tot.x, sim_state.e_kin_tot.y, e_pot.x, e_pot.y);

    sim_state.vir_diag_hi = vec4<f32>(sh_t0[0].x, sh_t1[0].x, sh_t2[0].x, sh_t3[0].x);
    sim_state.vir_diag_lo = vec4<f32>(sh_t0[0].y, sh_t1[0].y, sh_t2[0].y, sh_t3[0].y);
    sim_state.vir_off_df = vec4<f32>(sh_t4[0].x, sh_t4[0].y, sh_t5[0].x, sh_t5[0].y);

    // Reset per-term energy accumulators and record NB force virial in ext_state
    let z4 = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    ext_state.e_lj_coul_sr = vec4<f32>(e_lj.x, e_lj.y, e_coul.x, e_coul.y);
    ext_state.e_bond_angle = z4;
    ext_state.e_prop_imp = z4;
    ext_state.e_14_lj_coul = z4;
    ext_state.e_excl_lr = z4;
    ext_state.wforce_diag_hi = sim_state.vir_diag_hi;
    ext_state.wforce_diag_lo = sim_state.vir_diag_lo;
    ext_state.wforce_off_df = sim_state.vir_off_df;
  }
}

@compute @workgroup_size(128)
fn reduce_term_pass2(@builtin(local_invocation_id) lid_v: vec3<u32>) {
  let lid = lid_v.x;
  pass2_reduce_partials(lid, term_cfg.n_wg);

  if (lid == 0u && sim_state.batch_aborted == 0u) {
    let e0 = sh_e0[0];
    let e1 = sh_e1[0];
    let slot = term_cfg.slot;

    if (slot == 0u) {
      // Excluded-pair + self Coulomb (Reaction-Field / DSF)
      ext_state.e_excl_lr = vec4<f32>(e0.x, e0.y, ext_state.e_excl_lr.z, ext_state.e_excl_lr.w);
      let new_coul = df_add(vec2<f32>(sim_state.e_lj_coul.z, sim_state.e_lj_coul.w), e0);
      sim_state.e_lj_coul = vec4<f32>(sim_state.e_lj_coul.x, sim_state.e_lj_coul.y, new_coul.x, new_coul.y);
      let new_pot = df_add(vec2<f32>(sim_state.e_kin_tot.z, sim_state.e_kin_tot.w), e0);
      sim_state.e_kin_tot = vec4<f32>(sim_state.e_kin_tot.x, sim_state.e_kin_tot.y, new_pot.x, new_pot.y);
      add_to_force_virial(sh_t0[0], sh_t1[0], sh_t2[0], sh_t3[0], sh_t4[0], sh_t5[0]);
    } else if (slot >= 1u && slot <= 5u) {
      var e_add = e0;
      if (slot == 1u) {
        ext_state.e_bond_angle = vec4<f32>(e0.x, e0.y, ext_state.e_bond_angle.z, ext_state.e_bond_angle.w);
      } else if (slot == 2u) {
        ext_state.e_bond_angle = vec4<f32>(ext_state.e_bond_angle.x, ext_state.e_bond_angle.y, e0.x, e0.y);
      } else if (slot == 3u) {
        ext_state.e_prop_imp = vec4<f32>(e0.x, e0.y, ext_state.e_prop_imp.z, ext_state.e_prop_imp.w);
      } else if (slot == 4u) {
        ext_state.e_prop_imp = vec4<f32>(ext_state.e_prop_imp.x, ext_state.e_prop_imp.y, e0.x, e0.y);
      } else {
        ext_state.e_14_lj_coul = vec4<f32>(e0.x, e0.y, e1.x, e1.y);
        e_add = df_add(e0, e1);
      }
      let new_b = df_add(vec2<f32>(sim_state.e_lr_bonded.z, sim_state.e_lr_bonded.w), e_add);
      sim_state.e_lr_bonded = vec4<f32>(sim_state.e_lr_bonded.x, sim_state.e_lr_bonded.y, new_b.x, new_b.y);
      let new_pot = df_add(vec2<f32>(sim_state.e_kin_tot.z, sim_state.e_kin_tot.w), e_add);
      sim_state.e_kin_tot = vec4<f32>(sim_state.e_kin_tot.x, sim_state.e_kin_tot.y, new_pot.x, new_pot.y);
      add_to_force_virial(sh_t0[0], sh_t1[0], sh_t2[0], sh_t3[0], sh_t4[0], sh_t5[0]);
    } else if (slot == 6u) {
      // Position-constraint virial 2*W_cpos (reset)
      ext_state.wcpos_diag_hi = vec4<f32>(sh_t0[0].x, sh_t1[0].x, sh_t2[0].x, sh_t3[0].x);
      ext_state.wcpos_diag_lo = vec4<f32>(sh_t0[0].y, sh_t1[0].y, sh_t2[0].y, sh_t3[0].y);
      ext_state.wcpos_off_df = vec4<f32>(sh_t4[0].x, sh_t4[0].y, sh_t5[0].x, sh_t5[0].y);
    } else if (slot == 7u) {
      // Position-constraint virial 2*W_cpos (accumulate e.g. SHAKE after SETTLE)
      let c0 = df_add(vec2<f32>(ext_state.wcpos_diag_hi.x, ext_state.wcpos_diag_lo.x), sh_t0[0]);
      let c1 = df_add(vec2<f32>(ext_state.wcpos_diag_hi.y, ext_state.wcpos_diag_lo.y), sh_t1[0]);
      let c2 = df_add(vec2<f32>(ext_state.wcpos_diag_hi.z, ext_state.wcpos_diag_lo.z), sh_t2[0]);
      let c3 = df_add(vec2<f32>(ext_state.wcpos_diag_hi.w, ext_state.wcpos_diag_lo.w), sh_t3[0]);
      let c4 = df_add(vec2<f32>(ext_state.wcpos_off_df.x, ext_state.wcpos_off_df.y), sh_t4[0]);
      let c5 = df_add(vec2<f32>(ext_state.wcpos_off_df.z, ext_state.wcpos_off_df.w), sh_t5[0]);
      ext_state.wcpos_diag_hi = vec4<f32>(c0.x, c1.x, c2.x, c3.x);
      ext_state.wcpos_diag_lo = vec4<f32>(c0.y, c1.y, c2.y, c3.y);
      ext_state.wcpos_off_df = vec4<f32>(c4.x, c4.y, c5.x, c5.y);
    } else if (slot == 8u) {
      // Velocity-constraint virial 2*W_cvel (reset)
      ext_state.wcvel_diag_hi = vec4<f32>(sh_t0[0].x, sh_t1[0].x, sh_t2[0].x, sh_t3[0].x);
      ext_state.wcvel_diag_lo = vec4<f32>(sh_t0[0].y, sh_t1[0].y, sh_t2[0].y, sh_t3[0].y);
      ext_state.wcvel_off_df = vec4<f32>(sh_t4[0].x, sh_t4[0].y, sh_t5[0].x, sh_t5[0].y);
    } else if (slot == 9u) {
      // Velocity-constraint virial 2*W_cvel (accumulate e.g. RATTLE after SETTLE)
      let c0 = df_add(vec2<f32>(ext_state.wcvel_diag_hi.x, ext_state.wcvel_diag_lo.x), sh_t0[0]);
      let c1 = df_add(vec2<f32>(ext_state.wcvel_diag_hi.y, ext_state.wcvel_diag_lo.y), sh_t1[0]);
      let c2 = df_add(vec2<f32>(ext_state.wcvel_diag_hi.z, ext_state.wcvel_diag_lo.z), sh_t2[0]);
      let c3 = df_add(vec2<f32>(ext_state.wcvel_diag_hi.w, ext_state.wcvel_diag_lo.w), sh_t3[0]);
      let c4 = df_add(vec2<f32>(ext_state.wcvel_off_df.x, ext_state.wcvel_off_df.y), sh_t4[0]);
      let c5 = df_add(vec2<f32>(ext_state.wcvel_off_df.z, ext_state.wcvel_off_df.w), sh_t5[0]);
      ext_state.wcvel_diag_hi = vec4<f32>(c0.x, c1.x, c2.x, c3.x);
      ext_state.wcvel_diag_lo = vec4<f32>(c0.y, c1.y, c2.y, c3.y);
      ext_state.wcvel_off_df = vec4<f32>(c4.x, c4.y, c5.x, c5.y);
    }
  }
}

// Combines unconstrained force virial W_force with time-centered constraint virial 0.5*(2*W_cpos + 2*W_cvel)
// into sim_state.vir_* for exact NPT pressure & barostat control.
@compute @workgroup_size(1)
fn finalize_step_virial() {
  if (sim_state.batch_aborted != 0u) {
    return;
  }
  let cp0 = vec2<f32>(ext_state.wcpos_diag_hi.x, ext_state.wcpos_diag_lo.x);
  let cp1 = vec2<f32>(ext_state.wcpos_diag_hi.y, ext_state.wcpos_diag_lo.y);
  let cp2 = vec2<f32>(ext_state.wcpos_diag_hi.z, ext_state.wcpos_diag_lo.z);
  let cp3 = vec2<f32>(ext_state.wcpos_diag_hi.w, ext_state.wcpos_diag_lo.w);
  let cp4 = vec2<f32>(ext_state.wcpos_off_df.x, ext_state.wcpos_off_df.y);
  let cp5 = vec2<f32>(ext_state.wcpos_off_df.z, ext_state.wcpos_off_df.w);

  let cv0 = vec2<f32>(ext_state.wcvel_diag_hi.x, ext_state.wcvel_diag_lo.x);
  let cv1 = vec2<f32>(ext_state.wcvel_diag_hi.y, ext_state.wcvel_diag_lo.y);
  let cv2 = vec2<f32>(ext_state.wcvel_diag_hi.z, ext_state.wcvel_diag_lo.z);
  let cv3 = vec2<f32>(ext_state.wcvel_diag_hi.w, ext_state.wcvel_diag_lo.w);
  let cv4 = vec2<f32>(ext_state.wcvel_off_df.x, ext_state.wcvel_off_df.y);
  let cv5 = vec2<f32>(ext_state.wcvel_off_df.z, ext_state.wcvel_off_df.w);

  let w0 = df_add(vec2<f32>(ext_state.wforce_diag_hi.x, ext_state.wforce_diag_lo.x), df_mul_f32(df_add(cp0, cv0), 0.5));
  let w1 = df_add(vec2<f32>(ext_state.wforce_diag_hi.y, ext_state.wforce_diag_lo.y), df_mul_f32(df_add(cp1, cv1), 0.5));
  let w2 = df_add(vec2<f32>(ext_state.wforce_diag_hi.z, ext_state.wforce_diag_lo.z), df_mul_f32(df_add(cp2, cv2), 0.5));
  let w3 = df_add(vec2<f32>(ext_state.wforce_diag_hi.w, ext_state.wforce_diag_lo.w), df_mul_f32(df_add(cp3, cv3), 0.5));
  let w4 = df_add(vec2<f32>(ext_state.wforce_off_df.x, ext_state.wforce_off_df.y), df_mul_f32(df_add(cp4, cv4), 0.5));
  let w5 = df_add(vec2<f32>(ext_state.wforce_off_df.z, ext_state.wforce_off_df.w), df_mul_f32(df_add(cp5, cv5), 0.5));

  sim_state.vir_diag_hi = vec4<f32>(w0.x, w1.x, w2.x, w3.x);
  sim_state.vir_diag_lo = vec4<f32>(w0.y, w1.y, w2.y, w3.y);
  sim_state.vir_off_df = vec4<f32>(w4.x, w4.y, w5.x, w5.y);
}

@compute @workgroup_size(128)
fn reduce_kin_pass2(@builtin(local_invocation_id) lid_v: vec3<u32>) {
  let lid = lid_v.x;
  let n_wg = ceil_div(u.n_atoms, 128u);
  pass2_reduce_partials(lid, n_wg);

  if (lid == 0u && sim_state.batch_aborted == 0u) {
    let e_kin = sh_e0[0];
    sim_state.e_kin_tot = vec4<f32>(e_kin.x, e_kin.y, sim_state.e_kin_tot.z, sim_state.e_kin_tot.w);
    sim_state.kin_diag_hi = vec4<f32>(sh_t0[0].x, sh_t1[0].x, sh_t2[0].x, sh_t3[0].x);
    sim_state.kin_diag_lo = vec4<f32>(sh_t0[0].y, sh_t1[0].y, sh_t2[0].y, sh_t3[0].y);
    sim_state.kin_off_df = vec4<f32>(sh_t4[0].x, sh_t4[0].y, sh_t5[0].x, sh_t5[0].y);

    let next_lo = sim_state.step_lo + 1u;
    sim_state.step_lo = next_lo;
    if (next_lo == 0u) {
      sim_state.step_hi = sim_state.step_hi + 1u;
    }
  }
}

@compute @workgroup_size(128)
fn reduce_kin_pass2_no_inc(@builtin(local_invocation_id) lid_v: vec3<u32>) {
  let lid = lid_v.x;
  let n_wg = ceil_div(u.n_atoms, 128u);
  pass2_reduce_partials(lid, n_wg);

  if (lid == 0u && sim_state.batch_aborted == 0u) {
    let e_kin = sh_e0[0];
    sim_state.e_kin_tot = vec4<f32>(e_kin.x, e_kin.y, sim_state.e_kin_tot.z, sim_state.e_kin_tot.w);
    sim_state.kin_diag_hi = vec4<f32>(sh_t0[0].x, sh_t1[0].x, sh_t2[0].x, sh_t3[0].x);
    sim_state.kin_diag_lo = vec4<f32>(sh_t0[0].y, sh_t1[0].y, sh_t2[0].y, sh_t3[0].y);
    sim_state.kin_off_df = vec4<f32>(sh_t4[0].x, sh_t4[0].y, sh_t5[0].x, sh_t5[0].y);
  }
}
