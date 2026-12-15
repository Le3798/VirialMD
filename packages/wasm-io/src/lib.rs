pub mod checkpoint;
pub mod constants;
pub mod error;
pub mod gromacs;
pub mod lammps;
pub mod model;
pub mod sha256;
pub mod trajectory;

use std::collections::HashMap;
use wasm_bindgen::prelude::*;

pub use checkpoint::{
    decode_checkpoint, encode_checkpoint, CheckpointHeader, CheckpointState, VirialHistoryEntry,
    VMDCHK_HEADER_BYTES, VMDCHK_MAGIC, VMDCHK_VERSION,
};
pub use error::{ParseError, ParseResult};
pub use gromacs::parse_gromacs_bundle;
pub use lammps::parse_lammps_bundle;
pub use model::ParsedSystem;
pub use sha256::{crc32_ieee, sha256_bytes, sha256_hex};
pub use trajectory::{
    decode_trajectory_frame, encode_trajectory_chunk, parse_trajectory_header,
    parse_trajectory_index, DecodedTrajectoryFrame, TrajectoryChunkHeader,
    TrajectoryFrameIndexEntry, TrajectoryFrameInput, VMDTRJ_HEADER_BYTES, VMDTRJ_INDEX_STRIDE,
    VMDTRJ_MAGIC, VMDTRJ_VERSION,
};

/// WASM entrypoint: parses a GROMACS virtual file bundle (JSON map `{ filename: content }`)
/// and returns a serialized canonical `ParsedSystem` JSON string.
#[wasm_bindgen]
pub fn parse_gromacs_bundle_json(
    files_json: &str,
    gro_file: &str,
    top_file: &str,
    mdp_file: Option<String>,
    defines_json: Option<String>,
) -> Result<String, JsValue> {
    let files: HashMap<String, String> = serde_json::from_str(files_json)
        .map_err(|e| JsValue::from_str(&format!("Invalid files JSON map: {e}")))?;
    let defines: Vec<String> = match defines_json {
        Some(s) if !s.trim().is_empty() => serde_json::from_str(&s)
            .map_err(|e| JsValue::from_str(&format!("Invalid defines JSON array: {e}")))?,
        _ => Vec::new(),
    };
    let parsed = parse_gromacs_bundle(&files, gro_file, top_file, mdp_file.as_deref(), &defines)
        .map_err(|e| JsValue::from_str(&e.to_string()))?;
    serde_json::to_string(&parsed)
        .map_err(|e| JsValue::from_str(&format!("Failed to serialize ParsedSystem: {e}")))
}

/// WASM entrypoint: parses a static LAMMPS `.in` + `.data` virtual file bundle (JSON map)
/// and returns a serialized canonical `ParsedSystem` JSON string.
#[wasm_bindgen]
pub fn parse_lammps_bundle_json(
    files_json: &str,
    in_file: &str,
    data_file: Option<String>,
) -> Result<String, JsValue> {
    let files: HashMap<String, String> = serde_json::from_str(files_json)
        .map_err(|e| JsValue::from_str(&format!("Invalid files JSON map: {e}")))?;
    let parsed = parse_lammps_bundle(&files, in_file, data_file.as_deref())
        .map_err(|e| JsValue::from_str(&e.to_string()))?;
    serde_json::to_string(&parsed)
        .map_err(|e| JsValue::from_str(&format!("Failed to serialize ParsedSystem: {e}")))
}

#[wasm_bindgen]
pub fn sha256_hex_wasm(data: &[u8]) -> String {
    sha256_hex(&sha256_bytes(data))
}

#[wasm_bindgen]
pub struct WasmEncodedCheckpoint {
    bytes: Vec<u8>,
    sha256_hex: String,
}

#[wasm_bindgen]
impl WasmEncodedCheckpoint {
    pub fn bytes(&self) -> Vec<u8> {
        self.bytes.clone()
    }
    pub fn sha256_hex(&self) -> String {
        self.sha256_hex.clone()
    }
}

#[wasm_bindgen]
pub struct WasmDecodedCheckpoint {
    header_json: String,
    virial_history_json: String,
    sha256_hex: String,
    pos_hi_u32: Vec<u32>,
    pos_lo_u32: Vec<u32>,
    vel_hi_u32: Vec<u32>,
    vel_lo_u32: Vec<u32>,
    img_i32: Vec<i32>,
    r_ref_hi_u32: Vec<u32>,
    r_ref_lo_u32: Vec<u32>,
    pr_vh_u32: Vec<u32>,
    hinv_u32: Vec<u32>,
}

#[wasm_bindgen]
impl WasmDecodedCheckpoint {
    pub fn header_json(&self) -> String {
        self.header_json.clone()
    }
    pub fn virial_history_json(&self) -> String {
        self.virial_history_json.clone()
    }
    pub fn sha256_hex(&self) -> String {
        self.sha256_hex.clone()
    }
    pub fn pos_hi_u32(&self) -> Vec<u32> {
        self.pos_hi_u32.clone()
    }
    pub fn pos_lo_u32(&self) -> Vec<u32> {
        self.pos_lo_u32.clone()
    }
    pub fn vel_hi_u32(&self) -> Vec<u32> {
        self.vel_hi_u32.clone()
    }
    pub fn vel_lo_u32(&self) -> Vec<u32> {
        self.vel_lo_u32.clone()
    }
    pub fn img_i32(&self) -> Vec<i32> {
        self.img_i32.clone()
    }
    pub fn r_ref_hi_u32(&self) -> Vec<u32> {
        self.r_ref_hi_u32.clone()
    }
    pub fn r_ref_lo_u32(&self) -> Vec<u32> {
        self.r_ref_lo_u32.clone()
    }
    pub fn pr_vh_u32(&self) -> Vec<u32> {
        self.pr_vh_u32.clone()
    }
    pub fn hinv_u32(&self) -> Vec<u32> {
        self.hinv_u32.clone()
    }
}

/// WASM entrypoint: encodes a `VMDCHK01` little-endian binary checkpoint with embedded SHA-256 digest.
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn encode_vmdchk01(
    header_json: &str,
    pos_hi_u32: &[u32],
    pos_lo_u32: &[u32],
    vel_hi_u32: &[u32],
    vel_lo_u32: &[u32],
    img_i32: &[i32],
    r_ref_hi_u32: &[u32],
    r_ref_lo_u32: &[u32],
    pr_vh_u32: &[u32],
    hinv_u32: &[u32],
    virial_history_json: &str,
) -> Result<WasmEncodedCheckpoint, JsValue> {
    let header: CheckpointHeader = serde_json::from_str(header_json)
        .map_err(|e| JsValue::from_str(&format!("Invalid CheckpointHeader JSON: {e}")))?;
    let virial_history: Vec<VirialHistoryEntry> = serde_json::from_str(virial_history_json)
        .map_err(|e| JsValue::from_str(&format!("Invalid virial history JSON: {e}")))?;
    if pr_vh_u32.len() != 12 {
        return Err(JsValue::from_str(&format!(
            "pr_vh_u32 must have length 12, got {}",
            pr_vh_u32.len()
        )));
    }
    if hinv_u32.len() != 13 {
        return Err(JsValue::from_str(&format!(
            "hinv_u32 must have length 13, got {}",
            hinv_u32.len()
        )));
    }
    let mut pr_arr = [0u32; 12];
    pr_arr.copy_from_slice(pr_vh_u32);
    let mut hinv_arr = [0u32; 13];
    hinv_arr.copy_from_slice(hinv_u32);

    let (bytes, digest) = encode_checkpoint(
        &header,
        pos_hi_u32,
        pos_lo_u32,
        vel_hi_u32,
        vel_lo_u32,
        img_i32,
        r_ref_hi_u32,
        r_ref_lo_u32,
        &pr_arr,
        &hinv_arr,
        &virial_history,
    )
    .map_err(|e| JsValue::from_str(&e))?;

    Ok(WasmEncodedCheckpoint {
        bytes,
        sha256_hex: sha256_hex(&digest),
    })
}

/// WASM entrypoint: decodes and SHA-256 verifies a `VMDCHK01` binary checkpoint.
#[wasm_bindgen]
pub fn decode_vmdchk01(bytes: &[u8]) -> Result<WasmDecodedCheckpoint, JsValue> {
    let st = decode_checkpoint(bytes).map_err(|e| JsValue::from_str(&e))?;
    let header_json = serde_json::to_string(&st.header)
        .map_err(|e| JsValue::from_str(&format!("Failed to serialize CheckpointHeader: {e}")))?;
    let virial_history_json = serde_json::to_string(&st.virial_history)
        .map_err(|e| JsValue::from_str(&format!("Failed to serialize virial history: {e}")))?;
    let sha_hex = st.sha256_hex();
    Ok(WasmDecodedCheckpoint {
        header_json,
        virial_history_json,
        sha256_hex: sha_hex,
        pos_hi_u32: st.pos_hi_u32,
        pos_lo_u32: st.pos_lo_u32,
        vel_hi_u32: st.vel_hi_u32,
        vel_lo_u32: st.vel_lo_u32,
        img_i32: st.img_i32,
        r_ref_hi_u32: st.r_ref_hi_u32,
        r_ref_lo_u32: st.r_ref_lo_u32,
        pr_vh_u32: st.pr_vh_bits.to_vec(),
        hinv_u32: st.hinv_bits.to_vec(),
    })
}

#[wasm_bindgen]
pub struct WasmEncodedTrajectoryChunk {
    bytes: Vec<u8>,
    header_json: String,
    index_json: String,
}

#[wasm_bindgen]
impl WasmEncodedTrajectoryChunk {
    pub fn bytes(&self) -> Vec<u8> {
        self.bytes.clone()
    }
    pub fn header_json(&self) -> String {
        self.header_json.clone()
    }
    pub fn index_json(&self) -> String {
        self.index_json.clone()
    }
}

#[wasm_bindgen]
pub struct WasmDecodedTrajectoryFrame {
    step: u64,
    time_ps: f64,
    box_h_9: Vec<f32>,
    positions_nm: Vec<f32>,
    image_flags: Vec<i32>,
    unwrapped_positions_nm: Vec<f64>,
}

#[wasm_bindgen]
impl WasmDecodedTrajectoryFrame {
    pub fn step(&self) -> f64 {
        self.step as f64
    }
    pub fn time_ps(&self) -> f64 {
        self.time_ps
    }
    pub fn box_h_9(&self) -> Vec<f32> {
        self.box_h_9.clone()
    }
    pub fn positions_nm(&self) -> Vec<f32> {
        self.positions_nm.clone()
    }
    pub fn image_flags(&self) -> Vec<i32> {
        self.image_flags.clone()
    }
    pub fn unwrapped_positions_nm(&self) -> Vec<f64> {
        self.unwrapped_positions_nm.clone()
    }
}

/// WASM entrypoint: encodes a fixed-index `VMDTRJ01` quantized trajectory chunk.
#[wasm_bindgen]
pub fn encode_vmdtrj01_chunk(
    n_atoms: u32,
    precision_nm: f32,
    steps_json: &str,
    times_ps: &[f64],
    boxes_h9: &[f32],
    positions_nm: &[f32],
    image_flags: &[i32],
) -> Result<WasmEncodedTrajectoryChunk, JsValue> {
    let steps: Vec<u64> = serde_json::from_str(steps_json)
        .map_err(|e| JsValue::from_str(&format!("Invalid steps JSON: {e}")))?;
    let n_frames = steps.len();
    let n = n_atoms as usize;
    if times_ps.len() != n_frames {
        return Err(JsValue::from_str("times_ps length mismatch"));
    }
    if boxes_h9.len() != n_frames * 9 {
        return Err(JsValue::from_str("boxes_h9 length mismatch"));
    }
    if positions_nm.len() != n_frames * n * 3 {
        return Err(JsValue::from_str("positions_nm length mismatch"));
    }
    if image_flags.len() != n_frames * n * 3 {
        return Err(JsValue::from_str("image_flags length mismatch"));
    }

    let mut inputs = Vec::with_capacity(n_frames);
    for f in 0..n_frames {
        let mut h = [0.0f32; 9];
        h.copy_from_slice(&boxes_h9[f * 9..(f + 1) * 9]);
        inputs.push(TrajectoryFrameInput {
            step: steps[f],
            time_ps: times_ps[f],
            box_h_9: h,
            positions_nm: &positions_nm[f * n * 3..(f + 1) * n * 3],
            image_flags: &image_flags[f * n * 3..(f + 1) * n * 3],
        });
    }

    let (bytes, header, index) =
        encode_trajectory_chunk(n_atoms, precision_nm, &inputs).map_err(|e| JsValue::from_str(&e))?;
    let header_json = serde_json::to_string(&header)
        .map_err(|e| JsValue::from_str(&format!("Serialize header failed: {e}")))?;
    let index_json = serde_json::to_string(&index)
        .map_err(|e| JsValue::from_str(&format!("Serialize index failed: {e}")))?;

    Ok(WasmEncodedTrajectoryChunk {
        bytes,
        header_json,
        index_json,
    })
}

/// WASM entrypoint: parses the 64-byte `VMDTRJ01` header (from `Range: bytes=0-63`).
#[wasm_bindgen]
pub fn parse_vmdtrj01_header_json(header_bytes: &[u8]) -> Result<String, JsValue> {
    let hdr = parse_trajectory_header(header_bytes).map_err(|e| JsValue::from_str(&e))?;
    serde_json::to_string(&hdr).map_err(|e| JsValue::from_str(&format!("Serialize header: {e}")))
}

/// WASM entrypoint: parses the fixed-stride frame index table.
#[wasm_bindgen]
pub fn parse_vmdtrj01_index_json(index_bytes: &[u8], frame_count: u32) -> Result<String, JsValue> {
    let idx = parse_trajectory_index(index_bytes, frame_count).map_err(|e| JsValue::from_str(&e))?;
    serde_json::to_string(&idx).map_err(|e| JsValue::from_str(&format!("Serialize index: {e}")))
}

/// WASM entrypoint: decodes a standalone `VMDTRJ01` frame record (from HTTP `Range` read).
#[wasm_bindgen]
pub fn decode_vmdtrj01_frame(
    frame_bytes: &[u8],
    n_atoms: u32,
    precision_nm: f32,
    expected_crc32: Option<u32>,
) -> Result<WasmDecodedTrajectoryFrame, JsValue> {
    let fr = decode_trajectory_frame(frame_bytes, n_atoms, precision_nm, expected_crc32)
        .map_err(|e| JsValue::from_str(&e))?;
    let unwrapped = fr.unwrapped_positions_nm();
    Ok(WasmDecodedTrajectoryFrame {
        step: fr.step,
        time_ps: fr.time_ps,
        box_h_9: fr.box_h_9.to_vec(),
        positions_nm: fr.positions_nm,
        image_flags: fr.image_flags,
        unwrapped_positions_nm: unwrapped,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::constants::{
        COULOMB_CONST_KJ_NM_MOL_E2, KB_KJ_MOL_K, LAMMPS_METAL_ENERGY_KJ_PER_EV,
        LAMMPS_REAL_ENERGY_KJ_PER_KCAL, PRESSURE_FAC_BAR_PER_KJ_MOL_NM3,
    };
    use crate::model::{
        BarostatType, ConstraintAlgorithm, CoulombType, ThermostatType, UnitMode, VdwModifier,
    };

    #[test]
    fn test_gromacs_virtual_map_include_comb_rules_pairtypes_and_funct_12349() {
        let mut files = HashMap::new();
        files.insert(
            "ff/types.itp".to_string(),
            r#"
[ defaults ]
; nbfunc comb-rule gen-pairs fudgeLJ fudgeQQ
1        3         yes       0.5     0.8333333333333334

[ atomtypes ]
; name  atnum  mass    charge  ptype  sigma  epsilon
CA      6      12.011  0.0     A      0.35   0.276144
HA      1      1.008   0.0     A      0.25   0.12552
OW      8      15.9994 0.0     A      0.316557 0.650194
HW      1      1.008   0.0     A      0.0    0.0

[ pairtypes ]
; explicit 1-4 override takes precedence over gen-pairs * fudgeLJ!
CA CA 1 0.33 0.40
"#
            .to_string(),
        );
        files.insert(
            "mol/solute.itp".to_string(),
            r#"
[ moleculetype ]
TESTMOL 3

[ atoms ]
1 CA 1 MOL C1 1  0.2 12.011
2 CA 1 MOL C2 1 -0.2 12.011
3 CA 1 MOL C3 1  0.1 12.011
4 CA 1 MOL C4 1 -0.1 12.011
5 HA 1 MOL H1 1  0.0 1.008

[ bonds ]
1 2 1 0.152 250000.0
2 3 1 0.152 250000.0
3 4 1 0.152 250000.0
1 5 1 0.109 284512.0

[ pairs ]
1 4 1
4 5 1

[ angles ]
1 2 3 1 110.0 520.0
2 3 4 5 109.5 480.0 0.25 10000.0

[ dihedrals ]
; funct 1 proper
1 2 3 4 1 180.0 4.0 2
; funct 9 multi-term proper (two terms on same quartet!)
1 2 3 4 9 0.0   2.5 1
1 2 3 4 9 180.0 1.2 3
; funct 3 Ryckaert-Bellemans
1 2 3 4 3 1.0 2.0 3.0 4.0 5.0 6.0
; funct 2 harmonic improper
2 1 3 5 2 0.0 167.36
; funct 4 periodic improper
2 1 3 5 4 180.0 4.6024 2

[ moleculetype ]
SOL 2

[ atoms ]
1 OW 1 SOL OW  1 -0.8476 15.9994
2 HW 1 SOL HW1 1  0.4238 1.008
3 HW 1 SOL HW2 1  0.4238 1.008

[ settles ]
1 1 0.1 0.1632993161855452

[ exclusions ]
1 2 3
2 1 3
3 1 2
"#
            .to_string(),
        );
        files.insert(
            "topol.top".to_string(),
            r#"
#define USE_SOLUTE
#include "ff/types.itp"
#ifdef USE_SOLUTE
#include "mol/solute.itp"
#endif

[ system ]
Unit Test System

[ molecules ]
TESTMOL 1
SOL 2
"#
            .to_string(),
        );
        files.insert(
            "conf.gro".to_string(),
            r#"Unit Test System
11
    1MOL     C1    1   1.000   1.000   1.000
    1MOL     C2    2   1.150   1.000   1.000
    1MOL     C3    3   1.200   1.140   1.000
    1MOL     C4    4   1.350   1.140   1.050
    1MOL     H1    5   0.950   1.090   1.000
    2SOL     OW    6   2.000   2.000   2.000
    2SOL    HW1    7   2.100   2.000   2.000
    2SOL    HW2    8   1.967   2.094   2.000
    3SOL     OW    9   2.500   2.000   2.000
    3SOL    HW1   10   2.600   2.000   2.000
    3SOL    HW2   11   2.467   2.094   2.000
   3.50000   3.50000   3.50000
"#
            .to_string(),
        );
        files.insert(
            "run.mdp".to_string(),
            r#"
integrator = md-vv
dt = 0.002
nsteps = 5000
comm-mode = None
rlist = 1.1
rvdw = 0.9
vdw-modifier = Potential-shift-Verlet
coulombtype = Reaction-Field
rcoulomb = 0.9
epsilon-rf = 0
tcoupl = V-rescale
tau-t = 0.5
ref-t = 300
pcoupl = C-rescale
tau-p = 2.0
ref-p = 1.0
compressibility = 4.5e-5
constraints = h-bonds
"#
            .to_string(),
        );

        let sys = parse_gromacs_bundle(&files, "conf.gro", "topol.top", Some("run.mdp"), &[])
            .expect("GROMACS bundle should parse");

        assert_eq!(sys.n_atoms, 11);
        assert!(!sys.has_velocities);
        // OPLS comb-rule 3 geometric mixing: CA-HA sigma = sqrt(0.35 * 0.25)
        let ca_ha = sys
            .nb_pairs
            .iter()
            .find(|p| p.type_i == 0 && p.type_j == 1)
            .unwrap();
        assert!((ca_ha.sigma_nm - (0.35f64 * 0.25).sqrt()).abs() < 1e-12);
        assert!((ca_ha.epsilon_kj_mol - (0.276144f64 * 0.12552).sqrt()).abs() < 1e-12);

        // Pair 1-4 (CA-CA) uses [ pairtypes ] override (sigma=0.33, eps=0.40) instead of fudgeLJ!
        assert_eq!(sys.pairs_14.len(), 2);
        let p_caca = &sys.pairs_14[0];
        let exp_c6 = 4.0 * 0.40 * 0.33f64.powi(6);
        assert!((p_caca.c6 - exp_c6).abs() < 1e-12);
        // Pair 4-5 (CA-HA) uses gen-pairs geometric mixing * fudgeLJ (0.5)!
        let p_caha = &sys.pairs_14[1];
        let exp_c6_gen = 4.0 * (0.5 * (0.276144f64 * 0.12552).sqrt()) * (0.35f64 * 0.25).sqrt().powi(6);
        assert!((p_caha.c6 - exp_c6_gen).abs() < 1e-12);

        // H-bond (1-5) converted to SHAKE constraint, 3 C-C bonds remain harmonic!
        assert_eq!(sys.bonds.len(), 3);
        assert_eq!(sys.constraint_bonds.len(), 1);
        assert_eq!(sys.settles.len(), 2);
        // Exact N_dof: 3*11 - (2*3 settles + 1 shake) - 0 com = 33 - 7 = 26
        assert_eq!(sys.n_constraints, 7);
        assert!((sys.n_dof - 26.0).abs() < 1e-12);

        // Proper dihedrals: 1 (funct 1) + 2 (funct 9) + 1 (funct 3) = 4
        assert_eq!(sys.dihedrals_proper.len(), 4);
        // Improper dihedrals: 1 (funct 2) + 1 (funct 4) = 2
        assert_eq!(sys.dihedrals_improper.len(), 2);
        // Angles: 1 harmonic + 1 Urey-Bradley
        assert_eq!(sys.angles.len(), 2);
        assert_eq!(sys.angles[1].funct, 5);

        // Params from MDP
        assert_eq!(sys.params.coulomb_type, CoulombType::ReactionField);
        assert_eq!(sys.params.vdw_modifier, VdwModifier::PotentialShift);
        assert_eq!(sys.params.thermostat, ThermostatType::VRescale);
        assert_eq!(sys.params.barostat, BarostatType::CRescale);
        assert_eq!(sys.mol_groups_csr.offsets.len(), 4); // 3 molecules -> 4 CSR offsets
    }

    #[test]
    fn test_gromacs_error_reports_file_and_line() {
        let mut files = HashMap::new();
        files.insert("conf.gro".to_string(), "t\n1\n    1A       A    1   0.000   0.000   0.000\n 2 2 2\n".to_string());
        files.insert("topol.top".to_string(), "[ defaults ]\n1 1 no 1 1\n".to_string());
        let err = parse_gromacs_bundle(&files, "conf.gro", "topol.top", None, &[]).unwrap_err();
        assert_eq!(err.file, "topol.top");
        assert_eq!(err.line, 2);
        assert!(err.message.contains("comb-rule=1"));
    }

    #[test]
    fn test_lammps_real_metal_and_lj_reduced_units() {
        // 1. LAMMPS `units real` with full atom_style, image flags, bonds, angles, dihedrals, impropers, rattle, coul/dsf
        let data_real = r#"Test real

4 atoms
2 atom types
3 bonds
1 bond types
2 angles
1 angle types
1 dihedrals
1 dihedral types
1 impropers
1 improper types

0.0 30.0 xlo xhi
0.0 30.0 ylo yhi
0.0 30.0 zlo zhi

Masses

1 12.011
2 1.008

Atoms # full

1 1 1  0.2 10.0 10.0 10.0 1 0 -1
2 1 1 -0.2 11.5 10.0 10.0 0 0 0
3 1 1  0.1 12.0 11.4 10.0 0 0 0
4 1 2 -0.1 13.5 11.4 10.5 0 0 0

Velocities

1 0.01 0.0 0.0
2 0.0 0.01 0.0
3 0.0 0.0 0.01
4 0.0 0.0 0.0

Bonds

1 1 1 2
2 1 2 3
3 1 3 4

Angles

1 1 1 2 3
2 1 2 3 4

Dihedrals

1 1 1 2 3 4

Impropers

1 1 2 1 3 4
"#;
        let in_real = r#"
units real
atom_style full
boundary p p p
read_data sys.data
pair_style hybrid/overlay lj/cut 9.0 coul/dsf 0.2 9.0
pair_modify mix arithmetic
pair_coeff 1 1 lj/cut 0.1 3.4
pair_coeff 2 2 lj/cut 0.03 2.5
pair_coeff * * coul/dsf
bond_style harmonic
bond_coeff 1 300.0 1.5
angle_style harmonic
angle_coeff 1 50.0 109.5
dihedral_style harmonic
dihedral_coeff 1 2.0 -1 2
improper_style harmonic
improper_coeff 1 25.0 0.0
special_bonds lj/coul 0.0 0.0 0.5
timestep 1.0
fix 1 all nve
run 100
"#;
        let mut files = HashMap::new();
        files.insert("sys.data".to_string(), data_real.to_string());
        files.insert("run.in".to_string(), in_real.to_string());
        let sys = parse_lammps_bundle(&files, "run.in", None).expect("LAMMPS real should parse");
        assert_eq!(sys.params.unit_mode, UnitMode::Canonical);
        assert!((sys.params.kb_const - KB_KJ_MOL_K).abs() < 1e-12);
        assert!((sys.params.coulomb_const - COULOMB_CONST_KJ_NM_MOL_E2).abs() < 1e-12);
        assert!((sys.params.pressure_fac - PRESSURE_FAC_BAR_PER_KJ_MOL_NM3).abs() < 1e-12);
        assert!((sys.box_h_nm[0] - 3.0).abs() < 1e-12);
        assert!((sys.positions_nm[0] - 1.0).abs() < 1e-12);
        assert!((sys.velocities_nm_ps[0] - 1.0).abs() < 1e-12); // 0.01 A/fs * 100 = 1.0 nm/ps
        assert_eq!(&sys.image_flags[0..3], &[1, 0, -1]);
        assert_eq!(sys.params.coulomb_type, CoulombType::Dsf);
        assert!((sys.params.dsf_alpha_nm_inv - 2.0).abs() < 1e-12); // 0.2 A^-1 = 2.0 nm^-1
        // Harmonic bond k_canon = 2 * 300 kcal/(mol*A^2) * 4.184 / 0.01 = 251040 kJ/(mol*nm^2)
        assert!((sys.bonds[0].kb_kj_mol_nm2 - 2.0 * 300.0 * LAMMPS_REAL_ENERGY_KJ_PER_KCAL / 0.01).abs() < 1e-6);
        // 1-4 pair (atom 0 - atom 3) with special_bonds 0.5
        assert_eq!(sys.pairs_14.len(), 1);
        assert!((sys.pairs_14[0].fudge_qq - 0.5).abs() < 1e-12);

        // 2. LAMMPS `units metal`
        let in_metal = r#"
units metal
atom_style atomic
boundary p p p
read_data m.data
pair_style lj/cut 8.0
pair_coeff 1 1 0.01 3.4
timestep 0.001
fix 1 all nve
run 10
"#;
        let data_metal = "Metal\n\n1 atoms\n1 atom types\n\n0 20 xlo xhi\n0 20 ylo yhi\n0 20 zlo zhi\n\nMasses\n\n1 39.948\n\nAtoms # atomic\n\n1 1 5.0 5.0 5.0\n\nVelocities\n\n1 2.0 0.0 0.0\n";
        let mut mf = HashMap::new();
        mf.insert("m.in".to_string(), in_metal.to_string());
        mf.insert("m.data".to_string(), data_metal.to_string());
        let sm = parse_lammps_bundle(&mf, "m.in", None).expect("LAMMPS metal should parse");
        assert!((sm.nb_pairs[0].epsilon_kj_mol - 0.01 * LAMMPS_METAL_ENERGY_KJ_PER_EV).abs() < 1e-10);
        assert!((sm.velocities_nm_ps[0] - 0.2).abs() < 1e-12); // 2.0 A/ps * 0.1 = 0.2 nm/ps
        assert!((sm.params.dt_ps - 0.001).abs() < 1e-12);

        // 3. LAMMPS `units lj` reduced mode (k_B = f = P_fac = 1)
        let in_lj = r#"
units lj
atom_style atomic
boundary p p p
read_data lj.data
pair_style lj/cut 2.5
pair_coeff 1 1 1.0 1.0
timestep 0.005
fix 1 all nvt temp 1.2 1.2 0.5
run 100
"#;
        let data_lj = "LJ\n\n1 atoms\n1 atom types\n\n0 10 xlo xhi\n0 10 ylo yhi\n0 10 zlo zhi\n\nMasses\n\n1 1.0\n\nAtoms # atomic\n\n1 1 2.0 3.0 4.0\n";
        let mut lf = HashMap::new();
        lf.insert("lj.in".to_string(), in_lj.to_string());
        lf.insert("lj.data".to_string(), data_lj.to_string());
        let slj = parse_lammps_bundle(&lf, "lj.in", None).expect("LAMMPS lj reduced should parse");
        assert_eq!(slj.params.unit_mode, UnitMode::ReducedLj);
        assert_eq!(slj.params.kb_const, 1.0);
        assert_eq!(slj.params.coulomb_const, 1.0);
        assert_eq!(slj.params.pressure_fac, 1.0);
        assert_eq!(slj.nb_pairs[0].sigma_nm, 1.0);
        assert_eq!(slj.nb_pairs[0].epsilon_kj_mol, 1.0);
        assert_eq!(slj.params.rc_nm, 2.5);
        assert_eq!(slj.params.dt_ps, 0.005);

        // 4. Reject dynamic LAMMPS scripting with file:line error
        let mut bad = HashMap::new();
        bad.insert("bad.in".to_string(), "units real\nvariable x equal 5\n".to_string());
        let err = parse_lammps_bundle(&bad, "bad.in", None).unwrap_err();
        assert_eq!(err.file, "bad.in");
        assert_eq!(err.line, 2);
        assert!(err.message.contains("variable"));
    }

    #[test]
    fn test_shake_cluster_decomposition_and_comb_rule_2_and_triclinic_gro() {
        let mut files = HashMap::new();
        files.insert(
            "topol.top".to_string(),
            r#"
[ defaults ]
1 2 yes 0.5 0.8333

[ atomtypes ]
CT 12.011 0.0 A 0.34 0.4577
HC  1.008 0.0 A 0.26 0.0657
N  14.007 0.0 A 0.325 0.7113

[ moleculetype ]
CH3NH 3

[ atoms ]
1 CT 1 M C  1  0.0 12.011
2 HC 1 M H1 1  0.0  1.008
3 HC 1 M H2 1  0.0  1.008
4 HC 1 M H3 1  0.0  1.008
5 N  1 M N  1  0.0 14.007
6 HC 1 M HN 1  0.0  1.008

[ bonds ]
1 2 1 0.109 284512.0
1 3 1 0.109 284512.0
1 4 1 0.109 284512.0
1 5 1 0.145 282001.0
5 6 1 0.101 363171.0

[ system ]
Methylamine fragment

[ molecules ]
CH3NH 1
"#
            .to_string(),
        );
        // Triclinic GRO box: v1x v2y v3z v1y v1z v2x v2z v3x v3y
        files.insert(
            "conf.gro".to_string(),
            r#"Triclinic test
6
    1M       C    1   1.000   1.000   1.000   0.100   0.000   0.000
    1M      H1    2   1.109   1.000   1.000   0.100   0.000   0.000
    1M      H2    3   0.964   1.103   1.000   0.100   0.000   0.000
    1M      H3    4   0.964   0.948   1.089   0.100   0.000   0.000
    1M       N    5   0.950   0.950   0.865   0.100   0.000   0.000
    1M      HN    6   0.850   0.950   0.865   0.100   0.000   0.000
   3.00000   2.80000   2.90000   0.00000   0.00000   0.40000   0.00000   0.20000   0.15000
"#
            .to_string(),
        );
        files.insert("run.mdp".to_string(), "constraints = h-bonds\ncomm-mode = Linear\n".to_string());

        let sys = parse_gromacs_bundle(&files, "conf.gro", "topol.top", Some("run.mdp"), &[]).unwrap();
        assert!(sys.has_velocities);
        // Lorentz-Berthelot comb-rule 2: sigma(CT, HC) = 0.5*(0.34+0.26) = 0.30
        let ct_hc = sys.nb_pairs.iter().find(|p| p.type_i == 0 && p.type_j == 1).unwrap();
        assert!((ct_hc.sigma_nm - 0.30).abs() < 1e-12);
        // Triclinic H = B_GMX^T: [lx, ly, lz, xy=v2x, xz=v3x, yz=v3y]
        assert_eq!(sys.box_h_nm, [3.0, 2.8, 2.9, 0.4, 0.2, 0.15]);
        // Two disjoint H-bond SHAKE clusters: CH3 (3 bonds) and NH (1 bond); C-N stays harmonic
        assert_eq!(sys.bonds.len(), 1);
        assert_eq!(sys.constraint_bonds.len(), 4);
        assert_eq!(sys.shake_cluster_offsets, vec![0, 3, 4]);
        // Exact N_dof: 3*6 - 4 constraints - 3 linear COM = 11
        assert!((sys.n_dof - 11.0).abs() < 1e-12);
    }

    #[test]
    fn test_cyclic_include_rejected_with_error() {
        let mut files = HashMap::new();
        files.insert("conf.gro".to_string(), "t\n1\n    1A       A    1   0.000   0.000   0.000\n 2 2 2\n".to_string());
        files.insert("a.top".to_string(), "#include \"b.itp\"\n".to_string());
        files.insert("b.itp".to_string(), "#include \"a.top\"\n".to_string());
        let err = parse_gromacs_bundle(&files, "conf.gro", "a.top", None, &[]).unwrap_err();
        assert!(err.message.contains("Cyclic #include"));
    }

    #[test]
    fn test_phase2b_pme_lincs_and_triclinic_pr_parsing() {
        let mut files = HashMap::new();
        files.insert(
            "topol.top".to_string(),
            r#"
[ defaults ]
1 2 yes 0.5 0.8333

[ atomtypes ]
OW 15.9994 0.0 A 0.316557 0.650194
HW 1.008   0.0 A 0.0 0.0

[ moleculetype ]
SOL 2

[ atoms ]
1 OW 1 SOL OW  1 -0.8476 15.9994
2 HW 1 SOL HW1 1  0.4238 1.008
3 HW 1 SOL HW2 1  0.4238 1.008

[ bonds ]
1 2 1 0.1 500000.0
1 3 1 0.1 500000.0

[ system ]
PME PR Test

[ molecules ]
SOL 1
"#
            .to_string(),
        );
        files.insert(
            "conf.gro".to_string(),
            r#"PME PR Test
3
    1SOL     OW    1   1.000   1.000   1.000
    1SOL    HW1    2   1.100   1.000   1.000
    1SOL    HW2    3   0.967   1.094   1.000
   3.20000   3.00000   3.10000   0.00000   0.00000   0.50000   0.00000   0.30000   0.25000
"#
            .to_string(),
        );
        files.insert(
            "pme_pr.mdp".to_string(),
            r#"
integrator = md-vv
dt = 0.002
coulombtype = PME
coulomb-modifier = None
rcoulomb = 0.9
rvdw = 0.9
fourier-nx = 32
fourier-ny = 32
fourier-nz = 32
pme-order = 4
ewald-rtol = 1e-5
epsilon-surface = 0
constraints = h-bonds
constraint-algorithm = LINCS
lincs-order = 6
lincs-iter = 2
pcoupl = Parrinello-Rahman
pcoupltype = anisotropic
tau-p = 4.0
ref-p = 1.0 2.0 3.0 0.0 0.0 0.0
compressibility = 4.5e-5 4.5e-5 4.5e-5 4.5e-5 4.5e-5 4.5e-5
"#
            .to_string(),
        );

        let sys = parse_gromacs_bundle(&files, "conf.gro", "topol.top", Some("pme_pr.mdp"), &[])
            .expect("Phase 2b PME+LINCS+PR MDP should parse");
        assert_eq!(sys.params.coulomb_type, CoulombType::Pme);
        assert_eq!(sys.params.pme_grid, [32, 32, 32]);
        assert!(!sys.params.coulomb_shift);
        assert_eq!(sys.params.constraint_algorithm, ConstraintAlgorithm::Lincs);
        assert_eq!(sys.params.lincs_order, 6);
        assert_eq!(sys.params.lincs_iter, 2);
        assert_eq!(sys.params.barostat, BarostatType::ParrinelloRahman);
        assert!(sys.params.pr_anisotropic);
        assert_eq!(sys.params.target_press_tensor_bar, [1.0, 2.0, 3.0, 0.0, 0.0, 0.0]);
        assert_eq!(sys.box_h_nm, [3.2, 3.0, 3.1, 0.5, 0.3, 0.25]);

        // Reject unsupported pme-order != 4 and epsilon-surface != 0
        files.insert("bad_pme.mdp".to_string(), "pme-order = 6\n".to_string());
        let err = parse_gromacs_bundle(&files, "conf.gro", "topol.top", Some("bad_pme.mdp"), &[]).unwrap_err();
        assert!(err.message.contains("pme-order=6"));

        files.insert("bad_eps.mdp".to_string(), "epsilon-surface = 78.5\n".to_string());
        let err2 = parse_gromacs_bundle(&files, "conf.gro", "topol.top", Some("bad_eps.mdp"), &[]).unwrap_err();
        assert!(err2.message.contains("epsilon-surface"));

        // Verify LAMMPS kspace_modify gewald/mesh + fix npt tri
        let mut lf = HashMap::new();
        lf.insert(
            "tri.data".to_string(),
            "Tri\n\n1 atoms\n1 atom types\n\n0 30 xlo xhi\n0 30 ylo yhi\n0 30 zlo zhi\n3.0 2.0 1.5 xy xz yz\n\nMasses\n\n1 39.948\n\nAtoms # full\n\n1 1 1 0.5 5.0 5.0 5.0\n".to_string(),
        );
        lf.insert(
            "tri.in".to_string(),
            "units real\natom_style full\nboundary p p p\nread_data tri.data\npair_style lj/cut/coul/long 9.0\npair_coeff 1 1 0.1 3.4\nkspace_style pppm 1e-5\nkspace_modify gewald 0.35 mesh 32 32 32 order 4\nfix 1 all npt temp 300 300 100 tri 1.0 1.0 1000\nrun 10\n".to_string(),
        );
        let lsys = parse_lammps_bundle(&lf, "tri.in", None).expect("LAMMPS triclinic PME+NPT should parse");
        assert_eq!(lsys.params.coulomb_type, CoulombType::Pme);
        assert_eq!(lsys.params.pme_grid, [32, 32, 32]);
        assert!((lsys.params.ewald_beta_nm_inv - 3.5).abs() < 1e-12); // 0.35 A^-1 = 3.5 nm^-1
        assert_eq!(lsys.params.barostat, BarostatType::ParrinelloRahman);
        assert!(lsys.params.pr_anisotropic);
        let exp_h = [3.0, 3.0, 3.0, 0.3, 0.2, 0.15];
        for k in 0..6 {
            assert!((lsys.box_h_nm[k] - exp_h[k]).abs() < 1e-12);
        }
    }

    #[test]
    fn test_sha256_nist_vectors() {
        assert_eq!(
            sha256_hex(&sha256_bytes(b"")),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(&sha256_bytes(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_hex(&sha256_bytes(
                b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"
            )),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
        let million_a = vec![b'a'; 1_000_000];
        assert_eq!(
            sha256_hex(&sha256_bytes(&million_a)),
            "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"
        );
    }

    #[test]
    fn test_vmdchk01_roundtrip_endianness_and_sha256_tamper_rejection() {
        let header = CheckpointHeader {
            version: VMDCHK_VERSION,
            flags: 0x0000_40A3,
            n_atoms: 3,
            step: 123456789012,
            rebuild_count: 987,
            prng_seed: 0x4C4D_4431_5649_5241,
            prng_step: 123456789012,
            h_col_hi_bits: [
                3.2f32.to_bits(), 0, 0,
                0.45f32.to_bits(), 3.0f32.to_bits(), 0,
                (-0.3f32).to_bits(), 0.25f32.to_bits(), 2.9f32.to_bits(),
            ],
            h_col_lo_bits: [
                1.2e-8f32.to_bits(), 0, 0,
                (-2.3e-9f32).to_bits(), 3.4e-8f32.to_bits(), 0,
                0, (-1.1e-8f32).to_bits(), 5.6e-9f32.to_bits(),
            ],
            href_col_hi_bits: [
                3.19f32.to_bits(), 0, 0,
                0.44f32.to_bits(), 2.99f32.to_bits(), 0,
                (-0.29f32).to_bits(), 0.24f32.to_bits(), 2.89f32.to_bits(),
            ],
            href_col_lo_bits: [0; 9],
            thermo_baro_bits: [
                1.0002f32.to_bits(),
                0.9998f32.to_bits(),
                1.00020004f32.to_bits(),
                (-0.0f32).to_bits(),
            ],
        };
        let pos_hi: Vec<u32> = [0.1f32, 0.2, 0.3, 1.4, 2.5, 0.6, 2.7, 1.8, 2.1]
            .iter()
            .map(|v| v.to_bits())
            .collect();
        let pos_lo: Vec<u32> = [1e-9f32, -2e-9, 3e-9, -0.0, 4e-9, -5e-9, 6e-9, -7e-9, 8e-9]
            .iter()
            .map(|v| v.to_bits())
            .collect();
        let vel_hi: Vec<u32> = [0.5f32, -0.3, 0.1, -0.2, 0.4, -0.6, 0.7, 0.8, -0.9]
            .iter()
            .map(|v| v.to_bits())
            .collect();
        let vel_lo: Vec<u32> = [1e-10f32; 9].iter().map(|v| v.to_bits()).collect();
        let img = vec![1, -2, 3, 0, 0, -1, 4, -5, 6];
        let r_ref_hi: Vec<u32> = [0.09f32, 0.21, 0.31, 1.39, 2.49, 0.61, 2.69, 1.81, 2.09]
            .iter()
            .map(|v| v.to_bits())
            .collect();
        let r_ref_lo: Vec<u32> = [-1e-9f32; 9].iter().map(|v| v.to_bits()).collect();
        let pr_vh = [
            0.01f32.to_bits(), (-0.02f32).to_bits(), 0.03f32.to_bits(), 0.004f32.to_bits(),
            1e-9f32.to_bits(), (-1e-9f32).to_bits(), 2e-9f32.to_bits(), 3e-9f32.to_bits(),
            (-0.005f32).to_bits(), 0.006f32.to_bits(), 4e-9f32.to_bits(), (-4e-9f32).to_bits(),
        ];
        let hinv = [
            0.3125f32.to_bits(), (-0.046875f32).to_bits(), 0.03f32.to_bits(),
            0.33333334f32.to_bits(), (-0.0287356f32).to_bits(), 0.3448276f32.to_bits(),
            0, 0, 0, 0, 0, 0, 2.09f32.to_bits(),
        ];
        let vir_hist = vec![
            VirialHistoryEntry {
                step: 123456789011,
                pressure_bar: 1.25,
                virial_kj_mol: [10.0, 20.0, 30.0, -1.5, 2.5, -3.5],
            },
            VirialHistoryEntry {
                step: 123456789012,
                pressure_bar: -2.75,
                virial_kj_mol: [11.0, 21.0, 31.0, -1.2, 2.2, -3.2],
            },
        ];

        let (blob, digest) = encode_checkpoint(
            &header, &pos_hi, &pos_lo, &vel_hi, &vel_lo, &img, &r_ref_hi, &r_ref_lo, &pr_vh,
            &hinv, &vir_hist,
        )
        .expect("encode VMDCHK01");

        assert_eq!(&blob[0..8], VMDCHK_MAGIC);
        assert_eq!(blob.len(), VMDCHK_HEADER_BYTES + 3 * 84 + 104 + 2 * 64);
        assert_eq!(&blob[224..256], &digest);

        let decoded = decode_checkpoint(&blob).expect("decode VMDCHK01");
        assert_eq!(decoded.header, header);
        assert_eq!(decoded.pos_hi_u32, pos_hi);
        assert_eq!(decoded.pos_lo_u32, pos_lo);
        assert_eq!(decoded.vel_hi_u32, vel_hi);
        assert_eq!(decoded.vel_lo_u32, vel_lo);
        assert_eq!(decoded.img_i32, img);
        assert_eq!(decoded.r_ref_hi_u32, r_ref_hi);
        assert_eq!(decoded.r_ref_lo_u32, r_ref_lo);
        assert_eq!(decoded.pr_vh_bits, pr_vh);
        assert_eq!(decoded.hinv_bits, hinv);
        assert_eq!(decoded.virial_history, vir_hist);
        assert_eq!(decoded.sha256, digest);

        // Flip 1 bit in header -> SHA-256 rejection
        let mut tampered_hdr = blob.clone();
        tampered_hdr[24] ^= 0x01;
        let err_hdr = decode_checkpoint(&tampered_hdr).unwrap_err();
        assert!(err_hdr.contains("SHA-256"));

        // Flip 1 bit in payload -> SHA-256 rejection
        let mut tampered_pay = blob.clone();
        tampered_pay[VMDCHK_HEADER_BYTES + 5] ^= 0x80;
        let err_pay = decode_checkpoint(&tampered_pay).unwrap_err();
        assert!(err_pay.contains("SHA-256"));

        // Truncated buffer -> rejected
        assert!(decode_checkpoint(&blob[..blob.len() - 1]).is_err());
    }

    #[test]
    fn test_vmdtrj01_fixed_index_range_decode_and_triclinic_unwrap() {
        let h0 = [3.0f32, 0.0, 0.0, 0.4, 2.8, 0.0, -0.2, 0.15, 2.9];
        let h1 = [3.05f32, 0.0, 0.0, 0.42, 2.82, 0.0, -0.18, 0.16, 2.91];
        let pos0 = [0.1234f32, 1.5678, 2.8901, 0.2234, 1.6678, 2.7901, 2.9992, 0.0011, 1.4444];
        let img0 = [1i32, -2, 0, 1, -2, 0, -3, 2, 1];
        let pos1 = [0.1334f32, 1.5778, 2.8801, 0.2334, 1.6778, 2.7801, 0.0052, 0.0111, 1.4544];
        let img1 = [1i32, -2, 0, 1, -2, 0, -2, 2, 1];

        let frames = [
            TrajectoryFrameInput {
                step: 100,
                time_ps: 0.2,
                box_h_9: h0,
                positions_nm: &pos0,
                image_flags: &img0,
            },
            TrajectoryFrameInput {
                step: 200,
                time_ps: 0.4,
                box_h_9: h1,
                positions_nm: &pos1,
                image_flags: &img1,
            },
        ];

        let (chunk, hdr, idx) =
            encode_trajectory_chunk(3, 0.001, &frames).expect("encode VMDTRJ01");
        assert_eq!(hdr.frame_count, 2);
        assert_eq!(hdr.index_stride as usize, VMDTRJ_INDEX_STRIDE);
        assert_eq!(hdr.index_offset as usize, VMDTRJ_HEADER_BYTES);
        assert_eq!(chunk.len() as u64, hdr.chunk_bytes);

        // Simulate HTTP Range reads: header (0..64), index (64..128), frame 1 only
        let parsed_hdr = parse_trajectory_header(&chunk[0..VMDTRJ_HEADER_BYTES]).unwrap();
        assert_eq!(parsed_hdr, hdr);
        let idx_end = parsed_hdr.index_offset as usize
            + (parsed_hdr.frame_count as usize) * (parsed_hdr.index_stride as usize);
        let parsed_idx =
            parse_trajectory_index(&chunk[parsed_hdr.index_offset as usize..idx_end], parsed_hdr.frame_count)
                .unwrap();
        assert_eq!(parsed_idx, idx);

        let e1 = &parsed_idx[1];
        let f1_slice = &chunk[e1.byte_offset as usize..(e1.byte_offset as usize + e1.byte_length as usize)];
        let f1 = decode_trajectory_frame(f1_slice, parsed_hdr.n_atoms, parsed_hdr.precision_nm, Some(e1.frame_crc32))
            .expect("decode single Range frame");
        assert_eq!(f1.step, 200);
        assert_eq!(f1.time_ps, 0.4);
        assert_eq!(f1.box_h_9, h1);
        assert_eq!(f1.image_flags, img1);
        for k in 0..9 {
            assert!(
                (f1.positions_nm[k] - pos1[k]).abs() <= 0.000501,
                "quantization error too large at {k}: {} vs {}",
                f1.positions_nm[k],
                pos1[k]
            );
        }

        // Verify triclinic unwrapping r_unwrapped = r_wrapped + H * img
        let unwrapped = f1.unwrapped_positions_nm();
        // Atom 2: img = [-2, 2, 1], H columns = [3.05,0,0], [0.42,2.82,0], [-0.18,0.16,2.91]
        let exp_ux = f1.positions_nm[6] as f64 + (-2.0) * (h1[0] as f64) + 2.0 * (h1[3] as f64) + 1.0 * (h1[6] as f64);
        let exp_uy = f1.positions_nm[7] as f64 + 2.0 * (h1[4] as f64) + 1.0 * (h1[7] as f64);
        let exp_uz = f1.positions_nm[8] as f64 + 1.0 * (h1[8] as f64);
        assert!((unwrapped[6] - exp_ux).abs() < 1e-12);
        assert!((unwrapped[7] - exp_uy).abs() < 1e-12);
        assert!((unwrapped[8] - exp_uz).abs() < 1e-12);

        // Tamper 1 byte in frame -> CRC32 rejection
        let mut bad_frame = f1_slice.to_vec();
        bad_frame[20] ^= 0x04;
        assert!(decode_trajectory_frame(&bad_frame, 3, 0.001, Some(e1.frame_crc32)).is_err());
    }
}
