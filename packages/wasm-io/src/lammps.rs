use std::collections::{BTreeSet, HashMap, HashSet};

use crate::constants::{
    COULOMB_CONST_KJ_NM_MOL_E2, DEG_TO_RAD, KB_KJ_MOL_K, LAMMPS_METAL_ENERGY_KJ_PER_EV,
    LAMMPS_METAL_LENGTH_NM_PER_A, LAMMPS_METAL_PRESSURE_BAR_PER_BAR, LAMMPS_METAL_TIME_PS_PER_PS,
    LAMMPS_METAL_VELOCITY_NM_PS_PER_A_PS, LAMMPS_REAL_ENERGY_KJ_PER_KCAL,
    LAMMPS_REAL_LENGTH_NM_PER_A, LAMMPS_REAL_PRESSURE_BAR_PER_ATM, LAMMPS_REAL_TIME_PS_PER_FS,
    LAMMPS_REAL_VELOCITY_NM_PS_PER_A_FS, PRESSURE_FAC_BAR_PER_KJ_MOL_NM3,
};
use crate::error::{ParseError, ParseResult};
use crate::model::{
    finalize_parsed_system, AngleTerm, BarostatType, BondTerm, CommMode, ConstraintAlgorithm,
    ConstraintBond, CoulombType, ImproperDihedralTerm, NbPairEntry, Pair14Term, ParsedSystem,
    ProperDihedralTerm, SettleGroup, SimulationParams, ThermostatType, UnitMode, VdwModifier,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LmpUnits {
    Real,
    Metal,
    Lj,
}

impl LmpUnits {
    fn length_fac(self) -> f64 {
        match self {
            LmpUnits::Real => LAMMPS_REAL_LENGTH_NM_PER_A,
            LmpUnits::Metal => LAMMPS_METAL_LENGTH_NM_PER_A,
            LmpUnits::Lj => 1.0,
        }
    }
    fn time_fac(self) -> f64 {
        match self {
            LmpUnits::Real => LAMMPS_REAL_TIME_PS_PER_FS,
            LmpUnits::Metal => LAMMPS_METAL_TIME_PS_PER_PS,
            LmpUnits::Lj => 1.0,
        }
    }
    fn energy_fac(self) -> f64 {
        match self {
            LmpUnits::Real => LAMMPS_REAL_ENERGY_KJ_PER_KCAL,
            LmpUnits::Metal => LAMMPS_METAL_ENERGY_KJ_PER_EV,
            LmpUnits::Lj => 1.0,
        }
    }
    fn velocity_fac(self) -> f64 {
        match self {
            LmpUnits::Real => LAMMPS_REAL_VELOCITY_NM_PS_PER_A_FS,
            LmpUnits::Metal => LAMMPS_METAL_VELOCITY_NM_PS_PER_A_PS,
            LmpUnits::Lj => 1.0,
        }
    }
    fn pressure_fac(self) -> f64 {
        match self {
            LmpUnits::Real => LAMMPS_REAL_PRESSURE_BAR_PER_ATM,
            LmpUnits::Metal => LAMMPS_METAL_PRESSURE_BAR_PER_BAR,
            LmpUnits::Lj => 1.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LmpAtomStyle {
    Atomic,
    Full,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LmpMixRule {
    Geometric,
    Arithmetic,
}

#[derive(Debug, Clone)]
enum LmpDihedralCoeff {
    Harmonic { k_e: f64, d: i32, n: u32 },
    Charmm { k_e: f64, n: u32, d_deg: f64 },
    Opls { k1: f64, k2: f64, k3: f64, k4: f64 },
    Fourier { terms: Vec<(f64, u32, f64)> },
}

#[derive(Debug, Clone)]
enum LmpImproperCoeff {
    Harmonic { k_e: f64, chi0_deg: f64 },
    Cvff { k_e: f64, d: i32, n: u32 },
}

#[derive(Debug, Clone)]
struct LmpAngleCoeff {
    k_e: f64,
    theta0_deg: f64,
    k_ub_e_l2: f64,
    r_ub_l: f64,
    is_ub: bool,
}

fn strip_lmp_comment(line: &str) -> &str {
    match line.find('#') {
        Some(idx) => &line[..idx],
        None => line,
    }
}

/// Joins LAMMPS `&` line continuations while preserving starting line numbers.
fn join_lmp_lines(content: &str) -> Vec<(usize, String)> {
    let mut out = Vec::new();
    let mut acc = String::new();
    let mut start_line = 0usize;
    for (idx, raw) in content.lines().enumerate() {
        let line_no = idx + 1;
        let clean = strip_lmp_comment(raw).trim_end();
        if let Some(prefix) = clean.strip_suffix('&') {
            if start_line == 0 {
                start_line = line_no;
            }
            acc.push_str(prefix);
            acc.push(' ');
        } else {
            if start_line == 0 {
                start_line = line_no;
            }
            acc.push_str(clean);
            let final_str = acc.trim().to_string();
            if !final_str.is_empty() {
                out.push((start_line, final_str));
            }
            acc.clear();
            start_line = 0;
        }
    }
    if !acc.trim().is_empty() {
        out.push((start_line, acc.trim().to_string()));
    }
    out
}

fn parse_type_range(tok: &str, max_type: usize, file: &str, line: usize) -> ParseResult<(usize, usize)> {
    if tok == "*" {
        return Ok((1, max_type));
    }
    if let Some((a, b)) = tok.split_once('*') {
        let lo = if a.is_empty() {
            1
        } else {
            a.parse::<usize>().map_err(|_| ParseError::new(file, line, format!("Invalid range '{tok}'")))?
        };
        let hi = if b.is_empty() {
            max_type
        } else {
            b.parse::<usize>().map_err(|_| ParseError::new(file, line, format!("Invalid range '{tok}'")))?
        };
        return Ok((lo, hi));
    }
    let v = tok
        .parse::<usize>()
        .map_err(|_| ParseError::new(file, line, format!("Invalid type index '{tok}'")))?;
    Ok((v, v))
}

#[derive(Debug, Default)]
struct LmpDataParsed {
    title: String,
    n_atoms: usize,
    n_types: usize,
    n_bond_types: usize,
    n_angle_types: usize,
    n_dihedral_types: usize,
    n_improper_types: usize,
    xlo: f64,
    xhi: f64,
    ylo: f64,
    yhi: f64,
    zlo: f64,
    zhi: f64,
    xy: f64,
    xz: f64,
    yz: f64,
    masses: HashMap<usize, f64>,
    pair_coeffs_diag: HashMap<usize, (f64, f64)>, // (eps_raw, sigma_raw)
    pairij_coeffs: HashMap<(usize, usize), (f64, f64)>,
    bond_coeffs: HashMap<usize, (f64, f64)>, // (k_raw, r0_raw)
    angle_coeffs: HashMap<usize, LmpAngleCoeff>,
    dihedral_coeffs: HashMap<usize, LmpDihedralCoeff>,
    improper_coeffs: HashMap<usize, LmpImproperCoeff>,
    atoms: Vec<(usize, i32, usize, f64, [f64; 3], [i32; 3])>, // (id, mol, type, q, pos, img)
    velocities: HashMap<usize, [f64; 3]>,
    bonds: Vec<(usize, usize, usize)>,                 // (type, i_id, j_id)
    angles: Vec<(usize, usize, usize, usize)>,         // (type, i, j, k)
    dihedrals: Vec<(usize, usize, usize, usize, usize)>,
    impropers: Vec<(usize, usize, usize, usize, usize)>,
}

fn parse_lammps_data(
    filename: &str,
    content: &str,
    atom_style: LmpAtomStyle,
    angle_style: &str,
    dihedral_style: &str,
    improper_style: &str,
) -> ParseResult<LmpDataParsed> {
    let mut data = LmpDataParsed::default();
    let lines: Vec<&str> = content.lines().collect();
    if lines.is_empty() {
        return Err(ParseError::new(filename, 1, "Empty LAMMPS data file"));
    }
    data.title = lines[0].trim().to_string();

    let mut section = String::from("HEADER");
    let mut detected_atom_style = atom_style;

    for (idx, raw_line) in lines.iter().enumerate().skip(1) {
        let line_no = idx + 1;
        // Detect section headers (may carry `# full` / `# atomic` hint on Atoms line)
        let trimmed_full = raw_line.trim();
        let before_comment = strip_lmp_comment(raw_line).trim();
        if before_comment.is_empty() {
            continue;
        }

        match before_comment {
            "Masses"
            | "Pair Coeffs"
            | "PairIJ Coeffs"
            | "Bond Coeffs"
            | "Angle Coeffs"
            | "Dihedral Coeffs"
            | "Improper Coeffs"
            | "Atoms"
            | "Velocities"
            | "Bonds"
            | "Angles"
            | "Dihedrals"
            | "Impropers" => {
                section = before_comment.to_string();
                if section == "Atoms" {
                    if let Some((_, hint)) = trimmed_full.split_once('#') {
                        match hint.trim().to_ascii_lowercase().as_str() {
                            "atomic" => detected_atom_style = LmpAtomStyle::Atomic,
                            "full" => detected_atom_style = LmpAtomStyle::Full,
                            _ => {}
                        }
                    }
                }
                continue;
            }
            _ => {}
        }

        let toks: Vec<&str> = before_comment.split_whitespace().collect();
        let pf = |i: usize| -> ParseResult<f64> {
            toks.get(i)
                .ok_or_else(|| ParseError::new(filename, line_no, format!("Missing float col {i} in {section}")))?
                .parse::<f64>()
                .map_err(|_| ParseError::new(filename, line_no, format!("Invalid float '{}' in {section}", toks[i])))
        };
        let pu = |i: usize| -> ParseResult<usize> {
            toks.get(i)
                .ok_or_else(|| ParseError::new(filename, line_no, format!("Missing int col {i} in {section}")))?
                .parse::<usize>()
                .map_err(|_| ParseError::new(filename, line_no, format!("Invalid int '{}' in {section}", toks[i])))
        };
        let pi = |i: usize| -> ParseResult<i32> {
            toks.get(i)
                .ok_or_else(|| ParseError::new(filename, line_no, format!("Missing int col {i} in {section}")))?
                .parse::<i32>()
                .map_err(|_| ParseError::new(filename, line_no, format!("Invalid int '{}' in {section}", toks[i])))
        };

        match section.as_str() {
            "HEADER" => {
                if toks.len() >= 2 && toks[1] == "atoms" {
                    data.n_atoms = pu(0)?;
                } else if toks.len() >= 3 && toks[1] == "atom" && toks[2] == "types" {
                    data.n_types = pu(0)?;
                } else if toks.len() >= 3 && toks[1] == "bond" && toks[2] == "types" {
                    data.n_bond_types = pu(0)?;
                } else if toks.len() >= 3 && toks[1] == "angle" && toks[2] == "types" {
                    data.n_angle_types = pu(0)?;
                } else if toks.len() >= 3 && toks[1] == "dihedral" && toks[2] == "types" {
                    data.n_dihedral_types = pu(0)?;
                } else if toks.len() >= 3 && toks[1] == "improper" && toks[2] == "types" {
                    data.n_improper_types = pu(0)?;
                } else if toks.len() >= 4 && toks[2] == "xlo" && toks[3] == "xhi" {
                    data.xlo = pf(0)?;
                    data.xhi = pf(1)?;
                } else if toks.len() >= 4 && toks[2] == "ylo" && toks[3] == "yhi" {
                    data.ylo = pf(0)?;
                    data.yhi = pf(1)?;
                } else if toks.len() >= 4 && toks[2] == "zlo" && toks[3] == "zhi" {
                    data.zlo = pf(0)?;
                    data.zhi = pf(1)?;
                } else if toks.len() >= 6 && toks[3] == "xy" && toks[4] == "xz" && toks[5] == "yz" {
                    data.xy = pf(0)?;
                    data.xz = pf(1)?;
                    data.yz = pf(2)?;
                }
            }
            "Masses" => {
                data.masses.insert(pu(0)?, pf(1)?);
            }
            "Pair Coeffs" => {
                data.pair_coeffs_diag.insert(pu(0)?, (pf(1)?, pf(2)?));
            }
            "PairIJ Coeffs" => {
                let a = pu(0)?;
                let b = pu(1)?;
                let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
                data.pairij_coeffs.insert((lo, hi), (pf(2)?, pf(3)?));
            }
            "Bond Coeffs" => {
                data.bond_coeffs.insert(pu(0)?, (pf(1)?, pf(2)?));
            }
            "Angle Coeffs" => {
                let tid = pu(0)?;
                let coeff = parse_lmp_angle_coeff(angle_style, &toks, 1, filename, line_no)?;
                data.angle_coeffs.insert(tid, coeff);
            }
            "Dihedral Coeffs" => {
                let tid = pu(0)?;
                let coeff = parse_lmp_dihedral_coeff(dihedral_style, &toks, 1, filename, line_no)?;
                data.dihedral_coeffs.insert(tid, coeff);
            }
            "Improper Coeffs" => {
                let tid = pu(0)?;
                let coeff = parse_lmp_improper_coeff(improper_style, &toks, 1, filename, line_no)?;
                data.improper_coeffs.insert(tid, coeff);
            }
            "Atoms" => match detected_atom_style {
                LmpAtomStyle::Atomic => {
                    let id = pu(0)?;
                    let ty = pu(1)?;
                    let pos = [pf(2)?, pf(3)?, pf(4)?];
                    let img = if toks.len() >= 8 {
                        [pi(5)?, pi(6)?, pi(7)?]
                    } else {
                        [0, 0, 0]
                    };
                    data.atoms.push((id, id as i32, ty, 0.0, pos, img));
                }
                LmpAtomStyle::Full => {
                    let id = pu(0)?;
                    let mol = pi(1)?;
                    let ty = pu(2)?;
                    let q = pf(3)?;
                    let pos = [pf(4)?, pf(5)?, pf(6)?];
                    let img = if toks.len() >= 10 {
                        [pi(7)?, pi(8)?, pi(9)?]
                    } else {
                        [0, 0, 0]
                    };
                    data.atoms.push((id, mol, ty, q, pos, img));
                }
            },
            "Velocities" => {
                let id = pu(0)?;
                data.velocities.insert(id, [pf(1)?, pf(2)?, pf(3)?]);
            }
            "Bonds" => {
                data.bonds.push((pu(1)?, pu(2)?, pu(3)?));
            }
            "Angles" => {
                data.angles.push((pu(1)?, pu(2)?, pu(3)?, pu(4)?));
            }
            "Dihedrals" => {
                data.dihedrals.push((pu(1)?, pu(2)?, pu(3)?, pu(4)?, pu(5)?));
            }
            "Impropers" => {
                data.impropers.push((pu(1)?, pu(2)?, pu(3)?, pu(4)?, pu(5)?));
            }
            _ => {}
        }
    }

    if data.atoms.len() != data.n_atoms {
        return Err(ParseError::new(
            filename,
            0,
            format!(
                "LAMMPS data header declares {} atoms, found {}",
                data.n_atoms,
                data.atoms.len()
            ),
        ));
    }
    Ok(data)
}

fn parse_lmp_angle_coeff(
    style: &str,
    toks: &[&str],
    start: usize,
    file: &str,
    line: usize,
) -> ParseResult<LmpAngleCoeff> {
    let pf = |i: usize| -> ParseResult<f64> {
        toks.get(i)
            .ok_or_else(|| ParseError::new(file, line, format!("Missing angle coeff col {i}")))?
            .parse::<f64>()
            .map_err(|_| ParseError::new(file, line, format!("Invalid float '{}'", toks[i])))
    };
    match style {
        "charmm" => Ok(LmpAngleCoeff {
            k_e: pf(start)?,
            theta0_deg: pf(start + 1)?,
            k_ub_e_l2: pf(start + 2)?,
            r_ub_l: pf(start + 3)?,
            is_ub: true,
        }),
        "harmonic" | "" | "none" => Ok(LmpAngleCoeff {
            k_e: pf(start)?,
            theta0_deg: pf(start + 1)?,
            k_ub_e_l2: 0.0,
            r_ub_l: 0.0,
            is_ub: false,
        }),
        other => Err(ParseError::new(
            file,
            line,
            format!("Unsupported LAMMPS angle_style '{other}'"),
        )),
    }
}

fn parse_lmp_dihedral_coeff(
    style: &str,
    toks: &[&str],
    start: usize,
    file: &str,
    line: usize,
) -> ParseResult<LmpDihedralCoeff> {
    let pf = |i: usize| -> ParseResult<f64> {
        toks.get(i)
            .ok_or_else(|| ParseError::new(file, line, format!("Missing dihedral coeff col {i}")))?
            .parse::<f64>()
            .map_err(|_| ParseError::new(file, line, format!("Invalid float '{}'", toks[i])))
    };
    let pi = |i: usize| -> ParseResult<i32> {
        toks.get(i)
            .ok_or_else(|| ParseError::new(file, line, format!("Missing dihedral int col {i}")))?
            .parse::<i32>()
            .map_err(|_| ParseError::new(file, line, format!("Invalid int '{}'", toks[i])))
    };
    match style {
        "harmonic" | "" => Ok(LmpDihedralCoeff::Harmonic {
            k_e: pf(start)?,
            d: pi(start + 1)?,
            n: pi(start + 2)? as u32,
        }),
        "charmm" => Ok(LmpDihedralCoeff::Charmm {
            k_e: pf(start)?,
            n: pi(start + 1)? as u32,
            d_deg: pf(start + 2)?,
        }),
        "opls" => Ok(LmpDihedralCoeff::Opls {
            k1: pf(start)?,
            k2: pf(start + 1)?,
            k3: pf(start + 2)?,
            k4: pf(start + 3)?,
        }),
        "fourier" => {
            let m = pi(start)? as usize;
            let mut terms = Vec::with_capacity(m);
            for t in 0..m {
                let base = start + 1 + 3 * t;
                terms.push((pf(base)?, pi(base + 1)? as u32, pf(base + 2)?));
            }
            Ok(LmpDihedralCoeff::Fourier { terms })
        }
        other => Err(ParseError::new(
            file,
            line,
            format!("Unsupported LAMMPS dihedral_style '{other}'"),
        )),
    }
}

fn parse_lmp_improper_coeff(
    style: &str,
    toks: &[&str],
    start: usize,
    file: &str,
    line: usize,
) -> ParseResult<LmpImproperCoeff> {
    let pf = |i: usize| -> ParseResult<f64> {
        toks.get(i)
            .ok_or_else(|| ParseError::new(file, line, format!("Missing improper coeff col {i}")))?
            .parse::<f64>()
            .map_err(|_| ParseError::new(file, line, format!("Invalid float '{}'", toks[i])))
    };
    let pi = |i: usize| -> ParseResult<i32> {
        toks.get(i)
            .ok_or_else(|| ParseError::new(file, line, format!("Missing improper int col {i}")))?
            .parse::<i32>()
            .map_err(|_| ParseError::new(file, line, format!("Invalid int '{}'", toks[i])))
    };
    match style {
        "harmonic" | "" => Ok(LmpImproperCoeff::Harmonic {
            k_e: pf(start)?,
            chi0_deg: pf(start + 1)?,
        }),
        "cvff" => Ok(LmpImproperCoeff::Cvff {
            k_e: pf(start)?,
            d: pi(start + 1)?,
            n: pi(start + 2)? as u32,
        }),
        other => Err(ParseError::new(
            file,
            line,
            format!("Unsupported LAMMPS improper_style '{other}'"),
        )),
    }
}

/// Parses a static LAMMPS `.in` + `.data` bundle from an in-memory virtual file map,
/// converting `real` and `metal` units into canonical GROMACS units and supporting
/// explicit dimensionless reduced-unit mode (`units lj`, k_B = f = P_fac = 1).
pub fn parse_lammps_bundle(
    files: &HashMap<String, String>,
    in_file: &str,
    override_data_file: Option<&str>,
) -> ParseResult<ParsedSystem> {
    let in_content = files.get(in_file).ok_or_else(|| {
        ParseError::new(in_file, 0, format!("LAMMPS input file '{in_file}' not found in virtual file map"))
    })?;

    let mut units = LmpUnits::Real;
    let mut atom_style = LmpAtomStyle::Atomic;
    let mut data_file_name: Option<String> = override_data_file.map(|s| s.to_string());
    let mut mix_rule = LmpMixRule::Geometric;
    let mut pair_shift = false;
    let mut vdw_modifier = VdwModifier::None;
    let mut coulomb_type = CoulombType::None;
    let mut rc_raw = 10.0f64;
    let mut r_switch_raw = 10.0f64;
    let mut r_skin_raw = 2.0f64;
    let mut dsf_alpha_raw = 0.2f64;
    let mut ewald_beta_raw = 0.0f64;
    let mut pme_grid = [0u32; 3];
    let mut dt_raw = 1.0f64;
    let mut nsteps = 0u64;

    let mut angle_style = String::new();
    let mut dihedral_style = String::new();
    let mut improper_style = String::new();

    // Special bonds weights: (lj_12, lj_13, lj_14), (coul_12, coul_13, coul_14)
    let mut spec_lj = [0.0f64, 0.0, 0.0];
    let mut spec_coul = [0.0f64, 0.0, 0.0];

    let mut thermostat = ThermostatType::None;
    let mut target_temp = 300.0f64;
    let mut tau_t_raw = 100.0f64;
    let mut barostat = BarostatType::None;
    let mut pr_anisotropic = false;
    let mut target_press_raw = 1.0f64;
    let mut target_press_tensor_raw = [1.0f64, 1.0, 1.0, 0.0, 0.0, 0.0];
    let mut tau_p_raw = 1000.0f64;
    let mut shake_tol = 1e-6f64;
    let mut shake_bond_types: HashSet<usize> = HashSet::new();
    let mut shake_angle_types: HashSet<usize> = HashSet::new();

    // Deferred script coeff directives (applied after read_data so type count is known)
    let mut pair_coeff_cmds: Vec<(usize, Vec<String>)> = Vec::new();
    let mut bond_coeff_cmds: Vec<(usize, Vec<String>)> = Vec::new();
    let mut angle_coeff_cmds: Vec<(usize, Vec<String>)> = Vec::new();
    let mut dihedral_coeff_cmds: Vec<(usize, Vec<String>)> = Vec::new();
    let mut improper_coeff_cmds: Vec<(usize, Vec<String>)> = Vec::new();

    for (line_no, line) in join_lmp_lines(in_content) {
        let toks: Vec<&str> = line.split_whitespace().collect();
        if toks.is_empty() {
            continue;
        }
        let cmd = toks[0];
        let pf = |i: usize| -> ParseResult<f64> {
            toks.get(i)
                .ok_or_else(|| ParseError::new(in_file, line_no, format!("Missing float argument {i} for '{cmd}'")))?
                .parse::<f64>()
                .map_err(|_| ParseError::new(in_file, line_no, format!("Invalid float '{}' in '{cmd}'", toks[i])))
        };

        match cmd {
            // Explicitly reject dynamic scripting directives per MVP parser spec
            "variable" | "loop" | "jump" | "if" | "next" | "label" => {
                return Err(ParseError::new(
                    in_file,
                    line_no,
                    format!("Dynamic LAMMPS scripting directive '{cmd}' is outside the static MVP subset"),
                ));
            }
            "units" => match toks.get(1).copied().unwrap_or("") {
                "real" => units = LmpUnits::Real,
                "metal" => units = LmpUnits::Metal,
                "lj" => units = LmpUnits::Lj,
                other => {
                    return Err(ParseError::new(
                        in_file,
                        line_no,
                        format!("Unsupported LAMMPS units '{other}' (supported: real, metal, lj)"),
                    ));
                }
            },
            "atom_style" => match toks.get(1).copied().unwrap_or("") {
                "atomic" => atom_style = LmpAtomStyle::Atomic,
                "full" => atom_style = LmpAtomStyle::Full,
                other => {
                    return Err(ParseError::new(
                        in_file,
                        line_no,
                        format!("Unsupported atom_style '{other}' (supported: atomic, full)"),
                    ));
                }
            },
            "boundary" => {
                if toks.len() >= 4 && (toks[1] != "p" || toks[2] != "p" || toks[3] != "p") {
                    return Err(ParseError::new(
                        in_file,
                        line_no,
                        "Only periodic boundaries ('boundary p p p') are supported",
                    ));
                }
            }
            "read_data" => {
                if data_file_name.is_none() {
                    data_file_name = Some(
                        toks.get(1)
                            .ok_or_else(|| ParseError::new(in_file, line_no, "Missing filename for read_data"))?
                            .to_string(),
                    );
                }
            }
            "pair_style" => {
                let style = toks.get(1).copied().unwrap_or("");
                match style {
                    "lj/cut" => {
                        vdw_modifier = if pair_shift { VdwModifier::PotentialShift } else { VdwModifier::None };
                        coulomb_type = CoulombType::None;
                        rc_raw = pf(2)?;
                        r_switch_raw = rc_raw;
                    }
                    "lj/gromacs" => {
                        vdw_modifier = VdwModifier::ForceSwitch;
                        coulomb_type = CoulombType::None;
                        r_switch_raw = pf(2)?;
                        rc_raw = pf(3)?;
                    }
                    "lj/smooth/linear" => {
                        vdw_modifier = VdwModifier::ForceShift;
                        coulomb_type = CoulombType::None;
                        rc_raw = pf(2)?;
                        r_switch_raw = rc_raw;
                    }
                    "lj/cut/coul/cut" => {
                        vdw_modifier = if pair_shift { VdwModifier::PotentialShift } else { VdwModifier::None };
                        coulomb_type = CoulombType::Cutoff;
                        rc_raw = pf(2)?;
                        r_switch_raw = rc_raw;
                    }
                    "lj/cut/coul/long" => {
                        vdw_modifier = if pair_shift { VdwModifier::PotentialShift } else { VdwModifier::None };
                        coulomb_type = CoulombType::Pme;
                        rc_raw = pf(2)?;
                        r_switch_raw = rc_raw;
                    }
                    "coul/dsf" => {
                        coulomb_type = CoulombType::Dsf;
                        dsf_alpha_raw = pf(2)?;
                        rc_raw = pf(3)?;
                        r_switch_raw = rc_raw;
                    }
                    "lj/cut/coul/dsf" => {
                        vdw_modifier = if pair_shift { VdwModifier::PotentialShift } else { VdwModifier::None };
                        coulomb_type = CoulombType::Dsf;
                        dsf_alpha_raw = pf(2)?;
                        rc_raw = pf(3)?;
                        r_switch_raw = rc_raw;
                    }
                    "hybrid/overlay" => {
                        // Support common combo: hybrid/overlay lj/cut <rc> coul/dsf <alpha> <rc>
                        let mut k = 2usize;
                        while k < toks.len() {
                            match toks[k] {
                                "lj/cut" => {
                                    vdw_modifier = if pair_shift { VdwModifier::PotentialShift } else { VdwModifier::None };
                                    rc_raw = pf(k + 1)?;
                                    r_switch_raw = rc_raw;
                                    k += 2;
                                }
                                "lj/gromacs" => {
                                    vdw_modifier = VdwModifier::ForceSwitch;
                                    r_switch_raw = pf(k + 1)?;
                                    rc_raw = pf(k + 2)?;
                                    k += 3;
                                }
                                "coul/dsf" => {
                                    coulomb_type = CoulombType::Dsf;
                                    dsf_alpha_raw = pf(k + 1)?;
                                    rc_raw = pf(k + 2)?;
                                    k += 3;
                                }
                                "coul/cut" => {
                                    coulomb_type = CoulombType::Cutoff;
                                    rc_raw = pf(k + 1)?;
                                    k += 2;
                                }
                                other => {
                                    return Err(ParseError::new(
                                        in_file,
                                        line_no,
                                        format!("Unsupported hybrid/overlay sub-style '{other}'"),
                                    ));
                                }
                            }
                        }
                    }
                    other => {
                        return Err(ParseError::new(
                            in_file,
                            line_no,
                            format!("Unsupported LAMMPS pair_style '{other}'"),
                        ));
                    }
                }
            }
            "pair_modify" => {
                let mut k = 1usize;
                while k + 1 < toks.len() {
                    match toks[k] {
                        "mix" => {
                            match toks[k + 1] {
                                "arithmetic" => mix_rule = LmpMixRule::Arithmetic,
                                "geometric" => mix_rule = LmpMixRule::Geometric,
                                other => {
                                    return Err(ParseError::new(
                                        in_file,
                                        line_no,
                                        format!("Unsupported pair_modify mix '{other}'"),
                                    ));
                                }
                            }
                            k += 2;
                        }
                        "shift" => {
                            pair_shift = toks[k + 1].eq_ignore_ascii_case("yes");
                            if pair_shift && vdw_modifier == VdwModifier::None {
                                vdw_modifier = VdwModifier::PotentialShift;
                            }
                            k += 2;
                        }
                        "tail" => {
                            if toks[k + 1].eq_ignore_ascii_case("yes") {
                                return Err(ParseError::new(
                                    in_file,
                                    line_no,
                                    "Long-range dispersion tail correction ('pair_modify tail yes') is not supported",
                                ));
                            }
                            k += 2;
                        }
                        _ => k += 1,
                    }
                }
            }
            "kspace_style" => {
                let ks = toks.get(1).copied().unwrap_or("");
                if !matches!(ks, "ewald" | "pppm" | "none") {
                    return Err(ParseError::new(
                        in_file,
                        line_no,
                        format!("Unsupported kspace_style '{ks}'"),
                    ));
                }
                if ks != "none" {
                    coulomb_type = CoulombType::Pme;
                }
            }
            "kspace_modify" => {
                let mut k = 1usize;
                while k < toks.len() {
                    match toks[k] {
                        "gewald" => {
                            ewald_beta_raw = pf(k + 1)?;
                            k += 2;
                        }
                        "mesh" => {
                            let nx: u32 = toks.get(k + 1).and_then(|s| s.parse().ok()).ok_or_else(|| {
                                ParseError::new(in_file, line_no, "Invalid kspace_modify mesh nx")
                            })?;
                            let ny: u32 = toks.get(k + 2).and_then(|s| s.parse().ok()).ok_or_else(|| {
                                ParseError::new(in_file, line_no, "Invalid kspace_modify mesh ny")
                            })?;
                            let nz: u32 = toks.get(k + 3).and_then(|s| s.parse().ok()).ok_or_else(|| {
                                ParseError::new(in_file, line_no, "Invalid kspace_modify mesh nz")
                            })?;
                            pme_grid = [nx, ny, nz];
                            k += 4;
                        }
                        "order" => {
                            k += 2;
                        }
                        "slab" => {
                            return Err(ParseError::new(
                                in_file,
                                line_no,
                                "kspace_modify slab is unsupported (only 3D periodic tinfoil PME is supported)",
                            ));
                        }
                        _ => k += 1,
                    }
                }
            }
            "bond_style" => {
                let bs = toks.get(1).copied().unwrap_or("");
                if !matches!(bs, "harmonic" | "none" | "") {
                    return Err(ParseError::new(
                        in_file,
                        line_no,
                        format!("Unsupported LAMMPS bond_style '{bs}' (supported: harmonic, none)"),
                    ));
                }
            }
            "angle_style" => angle_style = toks.get(1).copied().unwrap_or("").to_string(),
            "dihedral_style" => dihedral_style = toks.get(1).copied().unwrap_or("").to_string(),
            "improper_style" => improper_style = toks.get(1).copied().unwrap_or("").to_string(),
            "pair_coeff" => pair_coeff_cmds.push((line_no, toks.iter().map(|s| s.to_string()).collect())),
            "bond_coeff" => bond_coeff_cmds.push((line_no, toks.iter().map(|s| s.to_string()).collect())),
            "angle_coeff" => angle_coeff_cmds.push((line_no, toks.iter().map(|s| s.to_string()).collect())),
            "dihedral_coeff" => dihedral_coeff_cmds.push((line_no, toks.iter().map(|s| s.to_string()).collect())),
            "improper_coeff" => improper_coeff_cmds.push((line_no, toks.iter().map(|s| s.to_string()).collect())),
            "special_bonds" => {
                let mut k = 1usize;
                while k < toks.len() {
                    match toks[k] {
                        "amber" => {
                            spec_lj = [0.0, 0.0, 0.5];
                            spec_coul = [0.0, 0.0, 5.0 / 6.0];
                            k += 1;
                        }
                        "charmm" => {
                            spec_lj = [0.0, 0.0, 0.0];
                            spec_coul = [0.0, 0.0, 0.0];
                            k += 1;
                        }
                        "opls" => {
                            spec_lj = [0.0, 0.0, 0.5];
                            spec_coul = [0.0, 0.0, 0.5];
                            k += 1;
                        }
                        "lj/coul" => {
                            spec_lj = [pf(k + 1)?, pf(k + 2)?, pf(k + 3)?];
                            spec_coul = spec_lj;
                            k += 4;
                        }
                        "lj" => {
                            spec_lj = [pf(k + 1)?, pf(k + 2)?, pf(k + 3)?];
                            k += 4;
                        }
                        "coul" => {
                            spec_coul = [pf(k + 1)?, pf(k + 2)?, pf(k + 3)?];
                            k += 4;
                        }
                        _ => k += 1,
                    }
                }
            }
            "timestep" => dt_raw = pf(1)?,
            "neighbor" => r_skin_raw = pf(1)?,
            "run" => {
                nsteps = toks
                    .get(1)
                    .ok_or_else(|| ParseError::new(in_file, line_no, "Missing step count for run"))?
                    .parse::<u64>()
                    .map_err(|_| ParseError::new(in_file, line_no, "Invalid step count for run"))?;
            }
            "fix" => {
                let fstyle = toks.get(3).copied().unwrap_or("");
                match fstyle {
                    "nve" => {}
                    "nvt" => {
                        thermostat = ThermostatType::VRescale;
                        for k in 4..toks.len() {
                            if toks[k] == "temp" && k + 3 < toks.len() {
                                target_temp = pf(k + 1)?;
                                tau_t_raw = pf(k + 3)?;
                            }
                        }
                    }
                    "npt" => {
                        thermostat = ThermostatType::VRescale;
                        barostat = BarostatType::CRescale;
                        for k in 4..toks.len() {
                            if toks[k] == "temp" && k + 3 < toks.len() {
                                target_temp = pf(k + 1)?;
                                tau_t_raw = pf(k + 3)?;
                            } else if toks[k] == "iso" && k + 3 < toks.len() {
                                target_press_raw = pf(k + 1)?;
                                target_press_tensor_raw = [
                                    target_press_raw,
                                    target_press_raw,
                                    target_press_raw,
                                    0.0,
                                    0.0,
                                    0.0,
                                ];
                                tau_p_raw = pf(k + 3)?;
                            } else if matches!(toks[k], "aniso" | "tri") && k + 3 < toks.len() {
                                barostat = BarostatType::ParrinelloRahman;
                                pr_anisotropic = true;
                                target_press_raw = pf(k + 1)?;
                                target_press_tensor_raw = [
                                    target_press_raw,
                                    target_press_raw,
                                    target_press_raw,
                                    0.0,
                                    0.0,
                                    0.0,
                                ];
                                tau_p_raw = pf(k + 3)?;
                            }
                        }
                    }
                    "langevin" => {
                        thermostat = ThermostatType::Langevin;
                        target_temp = pf(4)?;
                        tau_t_raw = pf(6)?;
                    }
                    "shake" | "rattle" => {
                        shake_tol = pf(4)?;
                        let mut k = 7usize;
                        while k < toks.len() {
                            match toks[k] {
                                "b" => {
                                    k += 1;
                                    while k < toks.len() {
                                        if let Ok(bt) = toks[k].parse::<usize>() {
                                            shake_bond_types.insert(bt);
                                            k += 1;
                                        } else {
                                            break;
                                        }
                                    }
                                }
                                "a" => {
                                    k += 1;
                                    while k < toks.len() {
                                        if let Ok(at) = toks[k].parse::<usize>() {
                                            shake_angle_types.insert(at);
                                            k += 1;
                                        } else {
                                            break;
                                        }
                                    }
                                }
                                _ => k += 1,
                            }
                        }
                    }
                    other => {
                        return Err(ParseError::new(
                            in_file,
                            line_no,
                            format!("Unsupported LAMMPS fix style '{other}'"),
                        ));
                    }
                }
            }
            "neigh_modify" | "thermo" | "thermo_style" | "thermo_modify" | "dump"
            | "dump_modify" | "compute" | "velocity" | "dimension" | "processors" | "echo"
            | "log" | "package" | "newton" => {}
            other => {
                return Err(ParseError::new(
                    in_file,
                    line_no,
                    format!("Unsupported LAMMPS input command '{other}'"),
                ));
            }
        }
    }

    let data_name = data_file_name.ok_or_else(|| {
        ParseError::new(in_file, 0, "No 'read_data' file specified in LAMMPS input")
    })?;
    let data_content = files.get(&data_name).ok_or_else(|| {
        ParseError::new(
            in_file,
            0,
            format!("LAMMPS data file '{data_name}' not found in virtual file map"),
        )
    })?;

    let mut data = parse_lammps_data(
        &data_name,
        data_content,
        atom_style,
        &angle_style,
        &dihedral_style,
        &improper_style,
    )?;

    let l_fac = units.length_fac();
    let t_fac = units.time_fac();
    let e_fac = units.energy_fac();
    let v_fac = units.velocity_fac();
    let p_fac_unit = units.pressure_fac();

    // Apply script-level coeff commands
    for (line_no, toks) in &pair_coeff_cmds {
        if toks.len() < 4 {
            continue;
        }
        let (i_lo, i_hi) = parse_type_range(&toks[1], data.n_types, in_file, *line_no)?;
        let (j_lo, j_hi) = parse_type_range(&toks[2], data.n_types, in_file, *line_no)?;
        let (eps_idx, sig_idx) = if matches!(toks[3].as_str(), "lj/cut" | "lj/gromacs" | "lj/smooth/linear") {
            (4usize, 5usize)
        } else if matches!(toks[3].as_str(), "coul/dsf" | "coul/cut") {
            continue;
        } else {
            (3usize, 4usize)
        };
        if toks.len() <= sig_idx {
            continue;
        }
        let eps_raw: f64 = toks[eps_idx].parse().map_err(|_| {
            ParseError::new(in_file, *line_no, format!("Invalid pair_coeff eps '{}'", toks[eps_idx]))
        })?;
        let sig_raw: f64 = toks[sig_idx].parse().map_err(|_| {
            ParseError::new(in_file, *line_no, format!("Invalid pair_coeff sigma '{}'", toks[sig_idx]))
        })?;
        for ti in i_lo..=i_hi {
            for tj in j_lo..=j_hi {
                if ti <= tj {
                    data.pairij_coeffs.insert((ti, tj), (eps_raw, sig_raw));
                }
            }
        }
    }
    for (line_no, toks) in &bond_coeff_cmds {
        let (lo, hi) = parse_type_range(&toks[1], data.n_bond_types.max(1), in_file, *line_no)?;
        let k_raw: f64 = toks[2].parse().map_err(|_| ParseError::new(in_file, *line_no, "Invalid bond_coeff k"))?;
        let r0_raw: f64 = toks[3].parse().map_err(|_| ParseError::new(in_file, *line_no, "Invalid bond_coeff r0"))?;
        for t in lo..=hi {
            data.bond_coeffs.insert(t, (k_raw, r0_raw));
        }
    }
    for (line_no, toks) in &angle_coeff_cmds {
        let refs: Vec<&str> = toks.iter().map(|s| s.as_str()).collect();
        let (lo, hi) = parse_type_range(&toks[1], data.n_angle_types.max(1), in_file, *line_no)?;
        let c = parse_lmp_angle_coeff(&angle_style, &refs, 2, in_file, *line_no)?;
        for t in lo..=hi {
            data.angle_coeffs.insert(t, c.clone());
        }
    }
    for (line_no, toks) in &dihedral_coeff_cmds {
        let refs: Vec<&str> = toks.iter().map(|s| s.as_str()).collect();
        let (lo, hi) = parse_type_range(&toks[1], data.n_dihedral_types.max(1), in_file, *line_no)?;
        let c = parse_lmp_dihedral_coeff(&dihedral_style, &refs, 2, in_file, *line_no)?;
        for t in lo..=hi {
            data.dihedral_coeffs.insert(t, c.clone());
        }
    }
    for (line_no, toks) in &improper_coeff_cmds {
        let refs: Vec<&str> = toks.iter().map(|s| s.as_str()).collect();
        let (lo, hi) = parse_type_range(&toks[1], data.n_improper_types.max(1), in_file, *line_no)?;
        let c = parse_lmp_improper_coeff(&improper_style, &refs, 2, in_file, *line_no)?;
        for t in lo..=hi {
            data.improper_coeffs.insert(t, c.clone());
        }
    }

    // Sort atoms by ascending LAMMPS atom ID and build id -> 0-based index map
    data.atoms.sort_by_key(|a| a.0);
    let mut id_to_idx: HashMap<usize, u32> = HashMap::with_capacity(data.n_atoms);
    for (idx, a) in data.atoms.iter().enumerate() {
        id_to_idx.insert(a.0, idx as u32);
    }

    let box_h_nm = [
        (data.xhi - data.xlo) * l_fac,
        (data.yhi - data.ylo) * l_fac,
        (data.zhi - data.zlo) * l_fac,
        data.xy * l_fac,
        data.xz * l_fac,
        data.yz * l_fac,
    ];

    let mut positions_nm = Vec::with_capacity(data.n_atoms * 3);
    let mut velocities_nm_ps = Vec::with_capacity(data.n_atoms * 3);
    let mut masses_amu = Vec::with_capacity(data.n_atoms);
    let mut charges_e = Vec::with_capacity(data.n_atoms);
    let mut atom_types = Vec::with_capacity(data.n_atoms);
    let mut mol_ids = Vec::with_capacity(data.n_atoms);
    let mut image_flags = Vec::with_capacity(data.n_atoms * 3);
    let mut atom_names = Vec::with_capacity(data.n_atoms);
    let mut res_names = Vec::with_capacity(data.n_atoms);
    let mut res_ids = Vec::with_capacity(data.n_atoms);
    let has_velocities = !data.velocities.is_empty();

    for (id, mol, ty, q, pos, img) in &data.atoms {
        // Shift origin from (xlo, ylo, zlo) to (0, 0, 0) in canonical nm
        positions_nm.push((pos[0] - data.xlo) * l_fac);
        positions_nm.push((pos[1] - data.ylo) * l_fac);
        positions_nm.push((pos[2] - data.zlo) * l_fac);
        if let Some(v) = data.velocities.get(id) {
            velocities_nm_ps.push(v[0] * v_fac);
            velocities_nm_ps.push(v[1] * v_fac);
            velocities_nm_ps.push(v[2] * v_fac);
        } else {
            velocities_nm_ps.extend_from_slice(&[0.0, 0.0, 0.0]);
        }
        let m = *data.masses.get(ty).ok_or_else(|| {
            ParseError::new(&data_name, 0, format!("Missing mass for atom type {ty}"))
        })?;
        masses_amu.push(m);
        charges_e.push(*q);
        atom_types.push((*ty - 1) as u32);
        mol_ids.push(*mol);
        image_flags.extend_from_slice(img);
        atom_names.push(format!("T{ty}"));
        res_names.push(String::from("MOL"));
        res_ids.push(*mol);
    }

    // Build NB pair matrix (canonical nm, kJ/mol)
    let mut nb_pairs = Vec::with_capacity(data.n_types * data.n_types);
    let mut type_diag: Vec<(f64, f64)> = vec![(0.0, 0.0); data.n_types];
    for t in 1..=data.n_types {
        if let Some(&(e, s)) = data.pairij_coeffs.get(&(t, t)).or_else(|| data.pair_coeffs_diag.get(&t)) {
            type_diag[t - 1] = (e * e_fac, s * l_fac);
        }
    }
    for i in 1..=data.n_types {
        for j in 1..=data.n_types {
            let key = if i <= j { (i, j) } else { (j, i) };
            let (eps, sigma) = if let Some(&(er, sr)) = data.pairij_coeffs.get(&key) {
                (er * e_fac, sr * l_fac)
            } else {
                let (e1, s1) = type_diag[i - 1];
                let (e2, s2) = type_diag[j - 1];
                let eps_m = (e1 * e2).sqrt();
                let sig_m = match mix_rule {
                    LmpMixRule::Arithmetic => 0.5 * (s1 + s2),
                    LmpMixRule::Geometric => (s1 * s2).sqrt(),
                };
                (eps_m, sig_m)
            };
            let s6 = sigma.powi(6);
            let c6 = 4.0 * eps * s6;
            let c12 = c6 * s6;
            nb_pairs.push(NbPairEntry {
                type_i: (i - 1) as u32,
                type_j: (j - 1) as u32,
                sigma_nm: sigma,
                epsilon_kj_mol: eps,
                c6,
                c12,
            });
        }
    }

    // Build topology terms and detect rigid water SETTLE vs SHAKE constraints
    let mut bonds: Vec<BondTerm> = Vec::new();
    let mut angles: Vec<AngleTerm> = Vec::new();
    let mut dihedrals_proper: Vec<ProperDihedralTerm> = Vec::new();
    let mut dihedrals_improper: Vec<ImproperDihedralTerm> = Vec::new();
    let mut settles: Vec<SettleGroup> = Vec::new();
    let mut constraint_bonds: Vec<ConstraintBond> = Vec::new();
    let mut settled_bonds: HashSet<(u32, u32)> = HashSet::new();

    // Check frozen water angles in `fix shake/rattle ... a <atype>` -> convert 3-site symmetric water to SETTLE!
    let mut bond_len_map: HashMap<(u32, u32), f64> = HashMap::new();
    for &(bt, id1, id2) in &data.bonds {
        let i = id_to_idx[&id1];
        let j = id_to_idx[&id2];
        if let Some(&(_, r0_raw)) = data.bond_coeffs.get(&bt) {
            let r0 = r0_raw * l_fac;
            bond_len_map.insert((i.min(j), i.max(j)), r0);
        }
    }

    for &(at, id1, id2, id3) in &data.angles {
        let i = id_to_idx[&id1];
        let j = id_to_idx[&id2];
        let k = id_to_idx[&id3];
        let coeff = data.angle_coeffs.get(&at).ok_or_else(|| {
            ParseError::new(&data_name, 0, format!("Missing Angle Coeffs for type {at}"))
        })?;
        if shake_angle_types.contains(&at) {
            let d1 = bond_len_map.get(&(i.min(j), i.max(j))).copied().unwrap_or(0.1);
            let d2 = bond_len_map.get(&(k.min(j), k.max(j))).copied().unwrap_or(0.1);
            let th_rad = coeff.theta0_deg * DEG_TO_RAD;
            let d_ik = (d1 * d1 + d2 * d2 - 2.0 * d1 * d2 * th_rad.cos()).sqrt();
            if (d1 - d2).abs() < 1e-9 && (masses_amu[i as usize] - masses_amu[k as usize]).abs() < 1e-6 {
                settles.push(SettleGroup {
                    o: j,
                    h1: i,
                    h2: k,
                    d_oh_nm: d1,
                    d_hh_nm: d_ik,
                });
                settled_bonds.insert((i.min(j), i.max(j)));
                settled_bonds.insert((k.min(j), k.max(j)));
            } else {
                constraint_bonds.push(ConstraintBond { i, j: k, d0_nm: d_ik });
            }
            continue;
        }
        // LAMMPS harmonic angle: E = K*(theta - theta0)^2 => canonical k_theta = 2 * K * e_fac
        angles.push(AngleTerm {
            i,
            j,
            k,
            funct: if coeff.is_ub { 5 } else { 1 },
            theta0_rad: coeff.theta0_deg * DEG_TO_RAD,
            k_theta_kj_mol_rad2: 2.0 * coeff.k_e * e_fac,
            r_ub_nm: coeff.r_ub_l * l_fac,
            k_ub_kj_mol_nm2: 2.0 * coeff.k_ub_e_l2 * e_fac / (l_fac * l_fac),
        });
    }

    let mut bond_adj: Vec<Vec<u32>> = vec![Vec::new(); data.n_atoms];
    for &(bt, id1, id2) in &data.bonds {
        let i = id_to_idx[&id1];
        let j = id_to_idx[&id2];
        bond_adj[i as usize].push(j);
        bond_adj[j as usize].push(i);
        let coeff = data.bond_coeffs.get(&bt).ok_or_else(|| {
            ParseError::new(&data_name, 0, format!("Missing Bond Coeffs for type {bt}"))
        })?;
        let r0_nm = coeff.1 * l_fac;
        let key = (i.min(j), i.max(j));
        if settled_bonds.contains(&key) {
            continue;
        }
        if shake_bond_types.contains(&bt) {
            constraint_bonds.push(ConstraintBond { i, j, d0_nm: r0_nm });
        } else {
            // LAMMPS harmonic bond: E = K*(r - r0)^2 => canonical k_b = 2 * K * e_fac / l_fac^2
            let kb = 2.0 * coeff.0 * e_fac / (l_fac * l_fac);
            if kb.abs() > 0.0 {
                bonds.push(BondTerm {
                    i,
                    j,
                    r0_nm,
                    kb_kj_mol_nm2: kb,
                });
            }
        }
    }

    for &(dt, id1, id2, id3, id4) in &data.dihedrals {
        let i = id_to_idx[&id1];
        let j = id_to_idx[&id2];
        let k = id_to_idx[&id3];
        let l = id_to_idx[&id4];
        let coeff = data.dihedral_coeffs.get(&dt).ok_or_else(|| {
            ParseError::new(&data_name, 0, format!("Missing Dihedral Coeffs for type {dt}"))
        })?;
        match coeff {
            LmpDihedralCoeff::Harmonic { k_e, d, n } => {
                let phi_s = if *d >= 0 { 0.0 } else { std::f64::consts::PI };
                dihedrals_proper.push(ProperDihedralTerm {
                    i,
                    j,
                    k,
                    l,
                    funct: 1,
                    mult: *n,
                    params: [phi_s, k_e * e_fac, 0.0, 0.0, 0.0, 0.0],
                });
            }
            LmpDihedralCoeff::Charmm { k_e, n, d_deg } => {
                dihedrals_proper.push(ProperDihedralTerm {
                    i,
                    j,
                    k,
                    l,
                    funct: 9,
                    mult: *n,
                    params: [d_deg * DEG_TO_RAD, k_e * e_fac, 0.0, 0.0, 0.0, 0.0],
                });
            }
            LmpDihedralCoeff::Opls { k1, k2, k3, k4 } => {
                let terms = [
                    (1u32, 0.0, 0.5 * k1 * e_fac),
                    (2u32, std::f64::consts::PI, 0.5 * k2 * e_fac),
                    (3u32, 0.0, 0.5 * k3 * e_fac),
                    (4u32, std::f64::consts::PI, 0.5 * k4 * e_fac),
                ];
                for (n, phi_s, kf) in terms {
                    if kf.abs() > 0.0 {
                        dihedrals_proper.push(ProperDihedralTerm {
                            i,
                            j,
                            k,
                            l,
                            funct: 9,
                            mult: n,
                            params: [phi_s, kf, 0.0, 0.0, 0.0, 0.0],
                        });
                    }
                }
            }
            LmpDihedralCoeff::Fourier { terms } => {
                for &(k_e, n, d_deg) in terms {
                    dihedrals_proper.push(ProperDihedralTerm {
                        i,
                        j,
                        k,
                        l,
                        funct: 9,
                        mult: n,
                        params: [d_deg * DEG_TO_RAD, k_e * e_fac, 0.0, 0.0, 0.0, 0.0],
                    });
                }
            }
        }
    }

    for &(it, id1, id2, id3, id4) in &data.impropers {
        let i = id_to_idx[&id1];
        let j = id_to_idx[&id2];
        let k = id_to_idx[&id3];
        let l = id_to_idx[&id4];
        let coeff = data.improper_coeffs.get(&it).ok_or_else(|| {
            ParseError::new(&data_name, 0, format!("Missing Improper Coeffs for type {it}"))
        })?;
        match coeff {
            LmpImproperCoeff::Harmonic { k_e, chi0_deg } => {
                dihedrals_improper.push(ImproperDihedralTerm {
                    i,
                    j,
                    k,
                    l,
                    funct: 2,
                    mult: 0,
                    xi0_rad: chi0_deg * DEG_TO_RAD,
                    k_xi: 2.0 * k_e * e_fac,
                });
            }
            LmpImproperCoeff::Cvff { k_e, d, n } => {
                let xi0 = if *d >= 0 { 0.0 } else { std::f64::consts::PI };
                dihedrals_improper.push(ImproperDihedralTerm {
                    i,
                    j,
                    k,
                    l,
                    funct: 4,
                    mult: *n,
                    xi0_rad: xi0,
                    k_xi: k_e * e_fac,
                });
            }
        }
    }

    // Build 1-2, 1-3, 1-4 topological distances from bond graph for exclusions + 1-4 pairs.
    let mut excl_sets: Vec<BTreeSet<u32>> = vec![BTreeSet::new(); data.n_atoms];
    let mut pairs_14: Vec<Pair14Term> = Vec::new();
    let mut seen_14: HashSet<(u32, u32)> = HashSet::new();

    for i in 0..data.n_atoms {
        let mut dist = HashMap::<u32, u8>::new();
        dist.insert(i as u32, 0);
        let mut frontier = vec![i as u32];
        for depth in 1..=3u8 {
            let mut next = Vec::new();
            for u in frontier {
                for &v in &bond_adj[u as usize] {
                    if !dist.contains_key(&v) {
                        dist.insert(v, depth);
                        next.push(v);
                    }
                }
            }
            frontier = next;
        }
        for (&j, &d) in &dist {
            if d == 0 {
                continue;
            }
            if d == 1 && spec_lj[0] == 0.0 && spec_coul[0] == 0.0 {
                excl_sets[i].insert(j);
            } else if d == 2 && spec_lj[1] == 0.0 && spec_coul[1] == 0.0 {
                excl_sets[i].insert(j);
            } else if d == 3 {
                excl_sets[i].insert(j);
                let pair_key = ( (i as u32).min(j), (i as u32).max(j) );
                if (spec_lj[2] > 0.0 || spec_coul[2] > 0.0) && seen_14.insert(pair_key) {
                    let ti = atom_types[pair_key.0 as usize] as usize;
                    let tj = atom_types[pair_key.1 as usize] as usize;
                    let nb = &nb_pairs[ti * data.n_types + tj];
                    pairs_14.push(Pair14Term {
                        i: pair_key.0,
                        j: pair_key.1,
                        mode: 1, // LAMMPS scaled 1-4
                        c6: nb.c6 * spec_lj[2],
                        c12: nb.c12 * spec_lj[2],
                        fudge_qq: spec_coul[2],
                    });
                }
            }
        }
    }

    let (unit_mode, kb_const, coulomb_const, pressure_fac) = match units {
        LmpUnits::Lj => (UnitMode::ReducedLj, 1.0, 1.0, 1.0),
        LmpUnits::Real | LmpUnits::Metal => (
            UnitMode::Canonical,
            KB_KJ_MOL_K,
            COULOMB_CONST_KJ_NM_MOL_E2,
            PRESSURE_FAC_BAR_PER_KJ_MOL_NM3,
        ),
    };

    let params = SimulationParams {
        unit_mode,
        kb_const,
        coulomb_const,
        pressure_fac,
        dt_ps: dt_raw * t_fac,
        nsteps,
        rc_nm: rc_raw * l_fac,
        r_switch_nm: r_switch_raw * l_fac,
        r_skin_nm: r_skin_raw * l_fac,
        vdw_modifier,
        coulomb_type,
        epsilon_r: 1.0,
        epsilon_rf: 0.0,
        dsf_alpha_nm_inv: dsf_alpha_raw / l_fac,
        pme_grid,
        fourier_spacing_nm: 0.12,
        ewald_rtol: 1e-5,
        ewald_beta_nm_inv: if ewald_beta_raw > 0.0 {
            ewald_beta_raw / l_fac
        } else {
            0.0
        },
        coulomb_shift: false,
        thermostat,
        target_temp_k: target_temp,
        tau_t_ps: tau_t_raw * t_fac,
        barostat,
        target_press_bar: target_press_raw * p_fac_unit,
        tau_p_ps: tau_p_raw * t_fac,
        compressibility_bar_inv: 4.5e-5,
        pr_anisotropic,
        target_press_tensor_bar: [
            target_press_tensor_raw[0] * p_fac_unit,
            target_press_tensor_raw[1] * p_fac_unit,
            target_press_tensor_raw[2] * p_fac_unit,
            target_press_tensor_raw[3] * p_fac_unit,
            target_press_tensor_raw[4] * p_fac_unit,
            target_press_tensor_raw[5] * p_fac_unit,
        ],
        compressibility_tensor_bar_inv: if pr_anisotropic {
            [4.5e-5, 4.5e-5, 4.5e-5, 4.5e-5, 4.5e-5, 4.5e-5]
        } else {
            [4.5e-5, 4.5e-5, 4.5e-5, 0.0, 0.0, 0.0]
        },
        // LAMMPS 3D periodic thermo_temp subtracts 3 COM degrees of freedom by default (extra/dof = 3).
        comm_mode: if data.n_atoms > 1 {
            CommMode::Linear
        } else {
            CommMode::None
        },
        constraint_algorithm: ConstraintAlgorithm::Shake,
        lincs_order: 4,
        lincs_iter: 2,
        shake_tol,
        gen_vel: false,
        gen_temp_k: target_temp,
        prng_seed: [0x5649_5241, 0x4C4D_4432],
    };

    let sys = ParsedSystem {
        title: data.title,
        n_atoms: data.n_atoms as u32,
        n_types: data.n_types as u32,
        atom_type_names: (1..=data.n_types).map(|t| format!("T{t}")).collect(),
        atom_names,
        res_names,
        res_ids,
        positions_nm,
        velocities_nm_ps,
        has_velocities,
        masses_amu,
        charges_e,
        atom_types,
        mol_ids,
        image_flags,
        box_h_nm,
        nb_pairs,
        bonds,
        angles,
        dihedrals_proper,
        dihedrals_improper,
        pairs_14,
        settles,
        constraint_bonds,
        bonds_csr: Default::default(),
        angles_csr: Default::default(),
        dihedrals_proper_csr: Default::default(),
        dihedrals_improper_csr: Default::default(),
        pairs_14_csr: Default::default(),
        exclusions_csr: Default::default(),
        shake_cluster_offsets: Vec::new(),
        shake_cluster_bonds: Vec::new(),
        mol_groups_csr: Default::default(),
        n_constraints: 0,
        n_dof: 0.0,
        params,
    };

    Ok(finalize_parsed_system(sys, &excl_sets))
}
