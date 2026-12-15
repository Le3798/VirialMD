use serde::{Deserialize, Serialize};
use std::collections::{BTreeSet, VecDeque};

use crate::constants::{
    COULOMB_CONST_KJ_NM_MOL_E2, KB_KJ_MOL_K, PRESSURE_FAC_BAR_PER_KJ_MOL_NM3,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VdwModifier {
    None,
    PotentialShift,
    ForceSwitch,
    ForceShift,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CoulombType {
    None,
    Cutoff,
    CutoffShift,
    ReactionField,
    Dsf,
    Pme,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ThermostatType {
    None,
    VRescale,
    Langevin,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BarostatType {
    None,
    CRescale,
    ParrinelloRahman,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConstraintAlgorithm {
    Shake,
    Lincs,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CommMode {
    None,
    Linear,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UnitMode {
    Canonical,
    ReducedLj,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NbPairEntry {
    pub type_i: u32,
    pub type_j: u32,
    pub sigma_nm: f64,
    pub epsilon_kj_mol: f64,
    pub c6: f64,
    pub c12: f64,
}

/// Harmonic bond: V = 0.5 * k_b * (r - r0)^2 (canonical kJ/(mol*nm^2), nm).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BondTerm {
    pub i: u32,
    pub j: u32,
    pub r0_nm: f64,
    pub kb_kj_mol_nm2: f64,
}

/// Harmonic (funct=1) or Urey-Bradley (funct=5) angle:
/// V = 0.5 * k_theta * (theta - theta0)^2 + 0.5 * k_ub * (r_ik - r_ub)^2.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AngleTerm {
    pub i: u32,
    pub j: u32,
    pub k: u32,
    pub funct: u32,
    pub theta0_rad: f64,
    pub k_theta_kj_mol_rad2: f64,
    pub r_ub_nm: f64,
    pub k_ub_kj_mol_nm2: f64,
}

/// Proper dihedral:
/// - funct 1 or 9: V = k_phi * (1 + cos(mult * phi - phi_s))
/// - funct 3 (Ryckaert-Bellemans): V = sum_{n=0}^5 c[n] * (-cos(phi))^n
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProperDihedralTerm {
    pub i: u32,
    pub j: u32,
    pub k: u32,
    pub l: u32,
    pub funct: u32,
    pub mult: u32,
    /// For funct 1/9: [phi_s_rad, k_phi, 0, 0, 0, 0]; for funct 3: [c0, c1, c2, c3, c4, c5].
    pub params: [f64; 6],
}

/// Improper dihedral:
/// - funct 2 (harmonic): V = 0.5 * k_xi * (xi - xi0)^2 (wrapped to (-pi, pi])
/// - funct 4 (periodic): V = k_xi * (1 + cos(mult * xi - xi0))
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImproperDihedralTerm {
    pub i: u32,
    pub j: u32,
    pub k: u32,
    pub l: u32,
    pub funct: u32,
    pub mult: u32,
    pub xi0_rad: f64,
    pub k_xi: f64,
}

/// 1-4 Pair interaction:
/// - mode 0 (GROMACS [pairs]): bare LJ (c6, c12, no cutoff) + bare Coulomb (fudge_qq * f * qi * qj / r)
/// - mode 1 (LAMMPS special_bonds): scaled NB LJ + scaled NB Coulomb
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Pair14Term {
    pub i: u32,
    pub j: u32,
    pub mode: u32,
    pub c6: f64,
    pub c12: f64,
    pub fudge_qq: f64,
}

/// Rigid 3-site water SETTLE constraint (O, H1, H2).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SettleGroup {
    pub o: u32,
    pub h1: u32,
    pub h2: u32,
    pub d_oh_nm: f64,
    pub d_hh_nm: f64,
}

/// Distance constraint bond for SHAKE/RATTLE.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConstraintBond {
    pub i: u32,
    pub j: u32,
    pub d0_nm: f64,
}

/// Atom-centric CSR gather index:
/// `offsets` has length `n_atoms + 1`, `packed_refs` stores `(term_idx << 2) | atom_role`
/// sorted ascending by `term_idx` for deterministic summation order.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct AtomTermCsr {
    pub offsets: Vec<u32>,
    pub packed_refs: Vec<u32>,
}

/// Plain CSR index (used for exclusions, constraint clusters, and molecule COM groups).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PlainCsr {
    pub offsets: Vec<u32>,
    pub indices: Vec<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimulationParams {
    pub unit_mode: UnitMode,
    pub kb_const: f64,
    pub coulomb_const: f64,
    pub pressure_fac: f64,
    pub dt_ps: f64,
    pub nsteps: u64,
    pub rc_nm: f64,
    pub r_switch_nm: f64,
    pub r_skin_nm: f64,
    pub vdw_modifier: VdwModifier,
    pub coulomb_type: CoulombType,
    pub epsilon_r: f64,
    /// `0.0` denotes epsilon_rf = infinity (GROMACS convention).
    pub epsilon_rf: f64,
    pub dsf_alpha_nm_inv: f64,
    /// Explicit power-of-2 PME FFT mesh [kx, ky, kz]; `[0, 0, 0]` selects auto from `fourier_spacing_nm`.
    pub pme_grid: [u32; 3],
    pub fourier_spacing_nm: f64,
    pub ewald_rtol: f64,
    /// Explicit Ewald splitting parameter beta (nm^-1); `0.0` solves erfc(beta * rc) = ewald_rtol.
    pub ewald_beta_nm_inv: f64,
    /// Shift direct-space PME potential by -erfc(beta*rc)/rc (GROMACS Potential-shift-Verlet).
    pub coulomb_shift: bool,
    pub thermostat: ThermostatType,
    pub target_temp_k: f64,
    pub tau_t_ps: f64,
    pub barostat: BarostatType,
    pub target_press_bar: f64,
    pub tau_p_ps: f64,
    pub compressibility_bar_inv: f64,
    pub pr_anisotropic: bool,
    /// Full symmetric target pressure tensor [Pxx, Pyy, Pzz, Pxy, Pxz, Pyz] in bar.
    pub target_press_tensor_bar: [f64; 6],
    /// Full symmetric compressibility tensor [Cxx, Cyy, Czz, Cxy, Cxz, Cyz] in bar^-1.
    pub compressibility_tensor_bar_inv: [f64; 6],
    pub comm_mode: CommMode,
    pub constraint_algorithm: ConstraintAlgorithm,
    pub lincs_order: u32,
    pub lincs_iter: u32,
    pub shake_tol: f64,
    pub gen_vel: bool,
    pub gen_temp_k: f64,
    pub prng_seed: [u32; 2],
}

impl Default for SimulationParams {
    fn default() -> Self {
        Self {
            unit_mode: UnitMode::Canonical,
            kb_const: KB_KJ_MOL_K,
            coulomb_const: COULOMB_CONST_KJ_NM_MOL_E2,
            pressure_fac: PRESSURE_FAC_BAR_PER_KJ_MOL_NM3,
            dt_ps: 0.001,
            nsteps: 0,
            rc_nm: 0.9,
            r_switch_nm: 0.9,
            r_skin_nm: 0.2,
            vdw_modifier: VdwModifier::PotentialShift,
            coulomb_type: CoulombType::Cutoff,
            epsilon_r: 1.0,
            epsilon_rf: 0.0,
            dsf_alpha_nm_inv: 2.0,
            pme_grid: [0, 0, 0],
            fourier_spacing_nm: 0.12,
            ewald_rtol: 1e-5,
            ewald_beta_nm_inv: 0.0,
            coulomb_shift: false,
            thermostat: ThermostatType::None,
            target_temp_k: 300.0,
            tau_t_ps: 0.5,
            barostat: BarostatType::None,
            target_press_bar: 1.0,
            tau_p_ps: 2.0,
            compressibility_bar_inv: 4.5e-5,
            pr_anisotropic: false,
            target_press_tensor_bar: [1.0, 1.0, 1.0, 0.0, 0.0, 0.0],
            compressibility_tensor_bar_inv: [4.5e-5, 4.5e-5, 4.5e-5, 0.0, 0.0, 0.0],
            comm_mode: CommMode::None,
            constraint_algorithm: ConstraintAlgorithm::Lincs,
            lincs_order: 4,
            lincs_iter: 2,
            shake_tol: 1e-6,
            gen_vel: false,
            gen_temp_k: 300.0,
            prng_seed: [0x5649_5241, 0x4C4D_4432],
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParsedSystem {
    pub title: String,
    pub n_atoms: u32,
    pub n_types: u32,
    pub atom_type_names: Vec<String>,
    pub atom_names: Vec<String>,
    pub res_names: Vec<String>,
    pub res_ids: Vec<i32>,
    /// Interleaved [x0, y0, z0, ...] in canonical nm.
    pub positions_nm: Vec<f64>,
    /// Interleaved [vx0, vy0, vz0, ...] in canonical nm/ps.
    pub velocities_nm_ps: Vec<f64>,
    pub has_velocities: bool,
    pub masses_amu: Vec<f64>,
    pub charges_e: Vec<f64>,
    pub atom_types: Vec<u32>,
    pub mol_ids: Vec<i32>,
    /// Interleaved [nx, ny, nz, ...] periodic image flags.
    pub image_flags: Vec<i32>,
    /// Upper-triangular box H = [a, b, c] column vectors: [lx, ly, lz, xy, xz, yz] in nm.
    pub box_h_nm: [f64; 6],
    pub nb_pairs: Vec<NbPairEntry>,

    pub bonds: Vec<BondTerm>,
    pub angles: Vec<AngleTerm>,
    pub dihedrals_proper: Vec<ProperDihedralTerm>,
    pub dihedrals_improper: Vec<ImproperDihedralTerm>,
    pub pairs_14: Vec<Pair14Term>,
    pub settles: Vec<SettleGroup>,
    pub constraint_bonds: Vec<ConstraintBond>,

    /// Prebuilt deterministic atom-centric CSR gather structures (ready for GPU upload).
    pub bonds_csr: AtomTermCsr,
    pub angles_csr: AtomTermCsr,
    pub dihedrals_proper_csr: AtomTermCsr,
    pub dihedrals_improper_csr: AtomTermCsr,
    pub pairs_14_csr: AtomTermCsr,
    /// Sorted per-atom 1-2/1-3/1-4 exclusion CSR (reused for RF/DSF exclusions & Phase 2b SPME).
    pub exclusions_csr: PlainCsr,
    /// Connected SHAKE/RATTLE constraint clusters: offsets into `shake_cluster_bonds`.
    pub shake_cluster_offsets: Vec<u32>,
    /// Reordered constraint bonds grouped by connected component.
    pub shake_cluster_bonds: Vec<ConstraintBond>,
    /// Molecule / constraint-cluster COM scaling groups for barostat coordinate scaling.
    pub mol_groups_csr: PlainCsr,

    /// Exact degree-of-freedom accounting: 3*N_free - N_constraints - N_com.
    pub n_constraints: u32,
    pub n_dof: f64,
    pub params: SimulationParams,
}

/// Builds an atom-centric CSR gather table from a slice of terms, keeping each atom's
/// incident terms sorted in ascending `term_idx` order.
pub fn build_atom_term_csr<T>(
    n_atoms: usize,
    terms: &[T],
    atoms_of: impl Fn(&T) -> &[u32],
) -> AtomTermCsr {
    let mut lists: Vec<Vec<u32>> = vec![Vec::new(); n_atoms];
    for (term_idx, term) in terms.iter().enumerate() {
        let tid = term_idx as u32;
        for (role, &atom_id) in atoms_of(term).iter().enumerate() {
            let a = atom_id as usize;
            if a < n_atoms {
                lists[a].push((tid << 2) | (role as u32 & 3));
            }
        }
    }
    let mut offsets = Vec::with_capacity(n_atoms + 1);
    let mut packed_refs = Vec::new();
    offsets.push(0);
    for mut refs in lists {
        // Ascending by term_idx (and role tie-break) guarantees bitwise-deterministic accumulation.
        refs.sort_unstable();
        packed_refs.extend_from_slice(&refs);
        offsets.push(packed_refs.len() as u32);
    }
    AtomTermCsr {
        offsets,
        packed_refs,
    }
}

/// Builds sorted symmetric exclusion CSR from adjacency sets (excluding self).
pub fn build_exclusion_csr(n_atoms: usize, excl_sets: &[BTreeSet<u32>]) -> PlainCsr {
    let mut offsets = Vec::with_capacity(n_atoms + 1);
    let mut indices = Vec::new();
    offsets.push(0);
    for (i, set) in excl_sets.iter().enumerate() {
        let self_id = i as u32;
        for &j in set {
            if j != self_id && (j as usize) < n_atoms {
                indices.push(j);
            }
        }
        offsets.push(indices.len() as u32);
    }
    PlainCsr { offsets, indices }
}

/// Partitions SHAKE/RATTLE constraint bonds into vertex-disjoint connected components so
/// 1 GPU thread processes 1 connected cluster with zero float atomics.
pub fn build_shake_clusters(
    n_atoms: usize,
    bonds: &[ConstraintBond],
) -> (Vec<u32>, Vec<ConstraintBond>) {
    if bonds.is_empty() {
        return (vec![0], Vec::new());
    }
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n_atoms];
    for (b_idx, b) in bonds.iter().enumerate() {
        adj[b.i as usize].push(b_idx);
        adj[b.j as usize].push(b_idx);
    }
    let mut visited_bond = vec![false; bonds.len()];
    let mut visited_atom = vec![false; n_atoms];
    let mut offsets = vec![0u32];
    let mut grouped = Vec::with_capacity(bonds.len());

    for start_bond in 0..bonds.len() {
        if visited_bond[start_bond] {
            continue;
        }
        let mut comp_bonds: Vec<usize> = Vec::new();
        let mut queue: VecDeque<usize> = VecDeque::new();
        visited_bond[start_bond] = true;
        comp_bonds.push(start_bond);
        for &a in &[bonds[start_bond].i as usize, bonds[start_bond].j as usize] {
            if !visited_atom[a] {
                visited_atom[a] = true;
                queue.push_back(a);
            }
        }
        while let Some(a) = queue.pop_front() {
            for &nb in &adj[a] {
                if !visited_bond[nb] {
                    visited_bond[nb] = true;
                    comp_bonds.push(nb);
                    for &other in &[bonds[nb].i as usize, bonds[nb].j as usize] {
                        if !visited_atom[other] {
                            visited_atom[other] = true;
                            queue.push_back(other);
                        }
                    }
                }
            }
        }
        comp_bonds.sort_unstable();
        for b_idx in comp_bonds {
            grouped.push(bonds[b_idx].clone());
        }
        offsets.push(grouped.len() as u32);
    }
    (offsets, grouped)
}

/// Builds molecule / constraint-cluster COM scaling groups from `mol_ids`, ensuring any
/// SETTLE or SHAKE-connected atoms stay inside the same scaling group so box rescaling
/// never stretches constrained bonds.
pub fn build_mol_groups_csr(
    n_atoms: usize,
    mol_ids: &[i32],
    settles: &[SettleGroup],
    constraint_bonds: &[ConstraintBond],
) -> PlainCsr {
    // Disjoint-set union over atoms: merge atoms sharing mol_id, SETTLE, or constraint bond.
    let mut parent: Vec<usize> = (0..n_atoms).collect();
    fn find(p: &mut [usize], mut x: usize) -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    }
    fn union(p: &mut [usize], a: usize, b: usize) {
        let ra = find(p, a);
        let rb = find(p, b);
        if ra != rb {
            if ra < rb {
                p[rb] = ra;
            } else {
                p[ra] = rb;
            }
        }
    }

    // Group by mol_id
    let mut first_atom_for_mol = std::collections::HashMap::<i32, usize>::new();
    for (i, &mid) in mol_ids.iter().enumerate() {
        if let Some(&first) = first_atom_for_mol.get(&mid) {
            union(&mut parent, first, i);
        } else {
            first_atom_for_mol.insert(mid, i);
        }
    }
    for s in settles {
        union(&mut parent, s.o as usize, s.h1 as usize);
        union(&mut parent, s.o as usize, s.h2 as usize);
    }
    for cb in constraint_bonds {
        union(&mut parent, cb.i as usize, cb.j as usize);
    }

    let mut groups: std::collections::BTreeMap<usize, Vec<u32>> = std::collections::BTreeMap::new();
    for i in 0..n_atoms {
        let r = find(&mut parent, i);
        groups.entry(r).or_default().push(i as u32);
    }

    let mut offsets = Vec::with_capacity(groups.len() + 1);
    let mut indices = Vec::with_capacity(n_atoms);
    offsets.push(0);
    for (_, mut atoms) in groups {
        atoms.sort_unstable();
        indices.extend_from_slice(&atoms);
        offsets.push(indices.len() as u32);
    }
    PlainCsr { offsets, indices }
}

/// Computes exact degrees of freedom: 3 * N_free - N_constraints - N_com.
pub fn compute_n_dof(
    masses_amu: &[f64],
    n_settles: usize,
    n_constraint_bonds: usize,
    comm_mode: CommMode,
) -> (u32, f64) {
    let n_free = masses_amu.iter().filter(|&&m| m > 0.0).count();
    let n_constraints = (n_settles * 3 + n_constraint_bonds) as u32;
    let n_com: usize = match comm_mode {
        CommMode::None => 0,
        CommMode::Linear => 3,
    };
    let raw = (3 * n_free) as isize - (n_constraints as isize) - (n_com as isize);
    (n_constraints, raw.max(1) as f64)
}

/// Finalizes all CSR structures, clusters, molecule groups, and exact N_dof on a `ParsedSystem`.
pub fn finalize_parsed_system(mut sys: ParsedSystem, excl_sets: &[BTreeSet<u32>]) -> ParsedSystem {
    let n = sys.n_atoms as usize;
    let bond_atoms: Vec<[u32; 2]> = sys.bonds.iter().map(|t| [t.i, t.j]).collect();
    sys.bonds_csr = build_atom_term_csr(n, &bond_atoms, |a| a.as_slice());

    let angle_atoms: Vec<[u32; 3]> = sys.angles.iter().map(|t| [t.i, t.j, t.k]).collect();
    sys.angles_csr = build_atom_term_csr(n, &angle_atoms, |a| a.as_slice());

    let prop_atoms: Vec<[u32; 4]> = sys
        .dihedrals_proper
        .iter()
        .map(|t| [t.i, t.j, t.k, t.l])
        .collect();
    sys.dihedrals_proper_csr = build_atom_term_csr(n, &prop_atoms, |a| a.as_slice());

    let imp_atoms: Vec<[u32; 4]> = sys
        .dihedrals_improper
        .iter()
        .map(|t| [t.i, t.j, t.k, t.l])
        .collect();
    sys.dihedrals_improper_csr = build_atom_term_csr(n, &imp_atoms, |a| a.as_slice());

    let p14_atoms: Vec<[u32; 2]> = sys.pairs_14.iter().map(|t| [t.i, t.j]).collect();
    sys.pairs_14_csr = build_atom_term_csr(n, &p14_atoms, |a| a.as_slice());

    sys.exclusions_csr = build_exclusion_csr(n, excl_sets);

    let (cl_off, cl_bonds) = build_shake_clusters(n, &sys.constraint_bonds);
    sys.shake_cluster_offsets = cl_off;
    sys.shake_cluster_bonds = cl_bonds;

    sys.mol_groups_csr =
        build_mol_groups_csr(n, &sys.mol_ids, &sys.settles, &sys.constraint_bonds);

    let (n_c, n_dof) = compute_n_dof(
        &sys.masses_amu,
        sys.settles.len(),
        sys.constraint_bonds.len(),
        sys.params.comm_mode,
    );
    sys.n_constraints = n_c;
    sys.n_dof = n_dof;
    sys
}
