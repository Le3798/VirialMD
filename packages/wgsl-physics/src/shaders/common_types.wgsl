// Frozen 16-byte-aligned WGSL structs matching ARCHITECTURE.md Section 4.2 + Phase 2a extensions.

struct SimUniforms {
  n_atoms: u32,
  n_types: u32,
  n_cells: u32,
  flags: u32,

  dt: f32,
  half_dt: f32,
  rc: f32,
  rc2: f32,

  r_switch: f32,
  r_list: f32,
  r_list2: f32,
  half_skin2: f32,

  zero_u32: u32,
  prng_seed_lo: u32,
  prng_seed_hi: u32,
  cell_atoms_base: u32,

  cell_nx: u32,
  cell_ny: u32,
  cell_nz: u32,
  excl_data_base: u32,

  a6: f32,
  b6: f32,
  c6_shift: f32,
  shake_tol: f32,

  a12: f32,
  b12: f32,
  c12_shift: f32,
  pad1: f32,

  rf_krf: f32,
  rf_crf: f32,
  coulomb_const: f32,
  kb_const: f32,

  p_fac: f32,
  ewald_beta: f32,
  n_dof: f32,
  target_temp: f32,

  target_press: f32,
  tau_t: f32,
  tau_p: f32,
  compressibility: f32,
};

struct AtomPosDF {
  hi: vec4<f32>, // xyz = pos_hi (nm), w = charge (e)
  lo: vec4<f32>, // xyz = pos_lo (nm), w = bitcast<f32>(atom_type_id: u32)
};

struct AtomVelImgDF {
  vel_hi: vec4<f32>, // xyz = vel_hi (nm/ps), w = inv_mass (1/amu; 0 = frozen)
  vel_lo: vec4<f32>, // xyz = vel_lo (nm/ps), w = mass (amu)
  img: vec4<i32>,    // xyz = periodic image flags, w = mol_id
};

struct AtomForceDF {
  hi: vec4<f32>, // xyz = force_hi (kJ/(mol*nm)), w = e_pot_atom_hi (kJ/mol)
  lo: vec4<f32>, // xyz = force_lo (kJ/(mol*nm)), w = e_pot_atom_lo (kJ/mol)
};

struct AtomRefDF {
  r_ref_hi: vec4<f32>,
  r_ref_lo: vec4<f32>,
};

struct NbPairParam {
  c6: f32,
  c12: f32,
  sigma: f32,
  eps: f32,
};

struct SimState {
  h_col_hi: array<vec4<f32>, 3>,
  h_col_lo: array<vec4<f32>, 3>,
  hinv_row_hi: array<vec4<f32>, 3>,
  hinv_row_lo: array<vec4<f32>, 3>,
  href_col_hi: array<vec4<f32>, 3>,
  href_col_lo: array<vec4<f32>, 3>,

  e_lj_coul: vec4<f32>,   // xy = e_lj_df, zw = e_coul_sr_df
  e_lr_bonded: vec4<f32>, // xy = e_coul_lr_df, zw = e_bonded_df
  e_kin_tot: vec4<f32>,   // xy = e_kin_df, zw = e_pot_total_df

  vir_diag_hi: vec4<f32>, // xyz = W_xx, W_yy, W_zz (hi), w = W_xy (hi)
  vir_diag_lo: vec4<f32>, // xyz = W_xx, W_yy, W_zz (lo), w = W_xy (lo)
  vir_off_df: vec4<f32>,  // xy = W_xz_df, zw = W_yz_df

  kin_diag_hi: vec4<f32>, // xyz = K_xx, K_yy, K_zz (hi), w = K_xy (hi)
  kin_diag_lo: vec4<f32>, // xyz = K_xx, K_yy, K_zz (lo), w = K_xy (lo)
  kin_off_df: vec4<f32>,  // xy = K_xz_df, zw = K_yz_df

  thermo_baro: vec4<f32>, // x = vel_scale, y = iso_box_scale, z = inv_box_scale, w = reserved
  baro_tensor: array<vec4<f32>, 3>,

  step_lo: u32,
  step_hi: u32,
  rebuild_needed: u32,
  rebuild_count: u32,

  nlist_capacity: u32,
  nlist_entries: u32,
  max_disp2_u32: u32,
  batch_aborted: u32,
};

// Phase 2a+ per-term energy & separated force/constraint virial telemetry (224 bytes, 16-byte aligned).
struct EnergyVirialExt {
  e_lj_coul_sr: vec4<f32>, // xy = lj_sr_df,      zw = coul_sr_df
  e_bond_angle: vec4<f32>, // xy = bond_df,       zw = angle_df
  e_prop_imp: vec4<f32>,   // xy = proper_dih_df, zw = improper_dih_df
  e_14_lj_coul: vec4<f32>, // xy = lj_14_df,      zw = coul_14_df
  e_excl_lr: vec4<f32>,    // xy = coul_excl_df,  zw = coul_lr_df

  // Unconstrained force virial W_force[6] (NB + bonded + excluded Coulomb)
  wforce_diag_hi: vec4<f32>,
  wforce_diag_lo: vec4<f32>,
  wforce_off_df: vec4<f32>,

  // Position-constraint virial 2*W_cpos[6] (acting during step n-1 -> n)
  wcpos_diag_hi: vec4<f32>,
  wcpos_diag_lo: vec4<f32>,
  wcpos_off_df: vec4<f32>,

  // Velocity-constraint virial 2*W_cvel[6] (acting at step n)
  wcvel_diag_hi: vec4<f32>,
  wcvel_diag_lo: vec4<f32>,
  wcvel_off_df: vec4<f32>,
};

struct GpuDiagnostics {
  cell_overflow: atomic<u32>,
  nlist_overflow: atomic<u32>,
  pme_fixed_overflow: atomic<u32>,
  constraint_nonconv: atomic<u32>,
  nan_inf_detected: atomic<u32>,
  max_nlist_degree: atomic<u32>,
  required_nlist_cap: atomic<u32>,
  reserved: array<atomic<u32>, 9>,
};

struct ReducePartial {
  e0: vec2<f32>,
  e1: vec2<f32>,
  t0: vec2<f32>,
  t1: vec2<f32>,
  t2: vec2<f32>,
  t3: vec2<f32>,
  t4: vec2<f32>,
  t5: vec2<f32>,
  extra0: vec2<f32>,
  extra1: vec2<f32>,
};

// Indirect dispatch argument table (7 slots × 16 bytes each = 112 bytes)
// Slot 0: atoms_128  | Slot 1: cells_128  | Slot 2: cells_64
// Slot 3: atoms_64   | Slot 4: scan_cell  | Slot 5: scan_atom | Slot 6: single_wg
struct IndirectDispatchArgs {
  slots: array<vec4<u32>, 7>,
};

// --- Phase 2a Bonded & Constraint Parameter Structs (16-byte aligned) ---

struct BondParam {
  atoms: vec4<u32>,  // x=i, y=j
  params: vec4<f32>, // x=r0_hi, y=kb_kj_mol_nm2, z=r0_lo
};

struct AngleParam {
  atoms: vec4<u32>,  // x=i, y=j, z=k, w=funct (1=harmonic, 5=Urey-Bradley)
  params: vec4<f32>, // x=theta0_rad, y=k_theta, z=r_ub_nm, w=k_ub
};

struct ProperDihParam {
  atoms: vec4<u32>,     // x=i, y=j, z=k, w=l
  kind_mult: vec4<u32>, // x=funct (1, 3, 9), y=mult
  p0: vec4<f32>,        // funct 1/9: (phi_s_rad, k_phi, 0, 0); funct 3: (c0, c1, c2, c3)
  p1: vec4<f32>,        // funct 3: (c4, c5, 0, 0)
};

struct ImproperDihParam {
  atoms: vec4<u32>,     // x=i, y=j, z=k, w=l
  kind_mult: vec4<u32>, // x=funct (2=harmonic, 4=periodic), y=mult
  params: vec4<f32>,    // x=xi0_rad, y=k_xi
};

struct Pair14Param {
  atoms: vec4<u32>,  // x=i, y=j, z=mode (0=GMX bare, 1=LAMMPS scaled NB)
  params: vec4<f32>, // x=c6, y=c12, z=fudge_qq
};

struct SettleParam {
  atoms: vec4<u32>,  // x=o, y=h1, z=h2
  params: vec4<f32>, // x=d_oh_hi, y=d_hh_hi, z=d_oh_lo, w=d_hh_lo
};

struct ShakeBondParam {
  atoms: vec4<u32>,  // x=i, y=j
  params: vec4<f32>, // x=d0_hi, y=d0_sq_hi, z=d0_lo, w=d0_sq_lo
};
