use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};

use crate::constants::DEG_TO_RAD;
use crate::error::{ParseError, ParseResult};
use crate::model::{
    finalize_parsed_system, AngleTerm, BarostatType, BondTerm, CommMode, ConstraintAlgorithm,
    ConstraintBond, CoulombType, ImproperDihedralTerm, NbPairEntry, Pair14Term, ParsedSystem,
    ProperDihedralTerm, SettleGroup, SimulationParams, ThermostatType, UnitMode, VdwModifier,
};

#[derive(Debug, Clone)]
pub struct GroData {
    pub title: String,
    pub n_atoms: usize,
    pub res_ids: Vec<i32>,
    pub res_names: Vec<String>,
    pub atom_names: Vec<String>,
    pub positions_nm: Vec<f64>,
    pub velocities_nm_ps: Vec<f64>,
    pub has_velocities: bool,
    /// Upper-triangular H = [lx, ly, lz, xy, xz, yz] in nm.
    pub box_h_nm: [f64; 6],
}

/// Parses a GROMACS `.gro` file (supports standard fixed-width 8-char columns as well as
/// higher-precision columns, optional velocities, and orthorhombic or triclinic box lines).
pub fn parse_gro(filename: &str, content: &str) -> ParseResult<GroData> {
    let lines: Vec<&str> = content.lines().collect();
    if lines.len() < 3 {
        return Err(ParseError::new(
            filename,
            1,
            "GRO file too short (expected title, atom count, coordinates, and box line)",
        ));
    }
    let title = lines[0].trim().to_string();
    let n_atoms: usize = lines[1].trim().parse().map_err(|_| {
        ParseError::new(
            filename,
            2,
            format!("Invalid atom count '{}'", lines[1].trim()),
        )
    })?;
    if lines.len() < 2 + n_atoms + 1 {
        return Err(ParseError::new(
            filename,
            lines.len(),
            format!(
                "GRO file has {} lines but atom count {} requires at least {} lines",
                lines.len(),
                n_atoms,
                2 + n_atoms + 1
            ),
        ));
    }

    let mut res_ids = Vec::with_capacity(n_atoms);
    let mut res_names = Vec::with_capacity(n_atoms);
    let mut atom_names = Vec::with_capacity(n_atoms);
    let mut positions_nm = Vec::with_capacity(n_atoms * 3);
    let mut velocities_nm_ps = Vec::with_capacity(n_atoms * 3);
    let mut any_vel = false;

    for idx in 0..n_atoms {
        let line_no = idx + 3;
        let line = lines[idx + 2];
        if line.len() < 20 {
            return Err(ParseError::new(
                filename,
                line_no,
                "GRO atom line shorter than 20 header characters",
            ));
        }
        let res_id: i32 = line[0..5].trim().parse().map_err(|_| {
            ParseError::new(
                filename,
                line_no,
                format!("Invalid residue number '{}'", &line[0..5]),
            )
        })?;
        let res_name = line[5..10].trim().to_string();
        let atom_name = line[10..15].trim().to_string();

        let coord_part = &line[20..];
        let (x, y, z, vel_opt) = parse_gro_coords(filename, line_no, coord_part)?;
        res_ids.push(res_id);
        res_names.push(res_name);
        atom_names.push(atom_name);
        positions_nm.push(x);
        positions_nm.push(y);
        positions_nm.push(z);
        if let Some([vx, vy, vz]) = vel_opt {
            any_vel = true;
            velocities_nm_ps.push(vx);
            velocities_nm_ps.push(vy);
            velocities_nm_ps.push(vz);
        } else {
            velocities_nm_ps.extend_from_slice(&[0.0, 0.0, 0.0]);
        }
    }

    let box_line_no = 2 + n_atoms + 1;
    let box_tokens: Vec<f64> = lines[2 + n_atoms]
        .split_whitespace()
        .map(|t| {
            t.parse::<f64>().map_err(|_| {
                ParseError::new(filename, box_line_no, format!("Invalid box value '{t}'"))
            })
        })
        .collect::<ParseResult<Vec<_>>>()?;

    let box_h_nm = match box_tokens.len() {
        3 => [box_tokens[0], box_tokens[1], box_tokens[2], 0.0, 0.0, 0.0],
        9 => {
            // GROMACS box line order: v1x v2y v3z v1y v1z v2x v2z v3x v3y.
            // Upper-triangular column-vector H = B_GMX^T => lx=v1x, ly=v2y, lz=v3z, xy=v2x, xz=v3x, yz=v3y.
            if box_tokens[3].abs() > 1e-12
                || box_tokens[4].abs() > 1e-12
                || box_tokens[6].abs() > 1e-12
            {
                return Err(ParseError::new(
                    filename,
                    box_line_no,
                    "Non-standard rotated GROMACS box (v1y, v1z, v2z must be 0 in GROMACS lower-triangular convention)",
                ));
            }
            [
                box_tokens[0],
                box_tokens[1],
                box_tokens[2],
                box_tokens[5],
                box_tokens[7],
                box_tokens[8],
            ]
        }
        other => {
            return Err(ParseError::new(
                filename,
                box_line_no,
                format!("Expected 3 or 9 box vector values in GRO file, got {other}"),
            ));
        }
    };

    Ok(GroData {
        title,
        n_atoms,
        res_ids,
        res_names,
        atom_names,
        positions_nm,
        velocities_nm_ps,
        has_velocities: any_vel,
        box_h_nm,
    })
}

fn parse_gro_coords(
    filename: &str,
    line_no: usize,
    coord_part: &str,
) -> ParseResult<(f64, f64, f64, Option<[f64; 3]>)> {
    // Detect column width from decimal point spacing if coordinates are fixed-width concatenated
    // (e.g. " -10.123-100.456   1.234"), otherwise whitespace split works cleanly too.
    let dot_positions: Vec<usize> = coord_part
        .char_indices()
        .filter_map(|(idx, ch)| if ch == '.' { Some(idx) } else { None })
        .collect();

    if dot_positions.len() >= 3 {
        let width = dot_positions[1] - dot_positions[0];
        if width >= 4 && dot_positions[2] - dot_positions[1] == width && coord_part.len() >= 3 * width {
            let parse_slice = |s: &str| -> ParseResult<f64> {
                s.trim().parse::<f64>().map_err(|_| {
                    ParseError::new(filename, line_no, format!("Invalid GRO float '{}'", s.trim()))
                })
            };
            let x = parse_slice(&coord_part[0..width])?;
            let y = parse_slice(&coord_part[width..2 * width])?;
            let z = parse_slice(&coord_part[2 * width..3 * width])?;
            let rem = &coord_part[3 * width..];
            if rem.trim().is_empty() {
                return Ok((x, y, z, None));
            }
            let vel_dots: Vec<usize> = rem
                .char_indices()
                .filter_map(|(idx, ch)| if ch == '.' { Some(idx) } else { None })
                .collect();
            if vel_dots.len() >= 3 {
                let vw = vel_dots[1] - vel_dots[0];
                if vw >= 4 && vel_dots[2] - vel_dots[1] == vw && rem.len() >= 3 * vw {
                    let vx = parse_slice(&rem[0..vw])?;
                    let vy = parse_slice(&rem[vw..2 * vw])?;
                    let vz = parse_slice(&rem[2 * vw..3 * vw])?;
                    return Ok((x, y, z, Some([vx, vy, vz])));
                }
            }
        }
    }

    // Fallback: whitespace-delimited tokens
    let toks: Vec<&str> = coord_part.split_whitespace().collect();
    if toks.len() < 3 {
        return Err(ParseError::new(
            filename,
            line_no,
            format!("Expected at least 3 coordinates in GRO line, got {}", toks.len()),
        ));
    }
    let pf = |tok: &str| -> ParseResult<f64> {
        tok.parse::<f64>()
            .map_err(|_| ParseError::new(filename, line_no, format!("Invalid GRO float '{tok}'")))
    };
    let x = pf(toks[0])?;
    let y = pf(toks[1])?;
    let z = pf(toks[2])?;
    let vel = if toks.len() >= 6 {
        Some([pf(toks[3])?, pf(toks[4])?, pf(toks[5])?])
    } else {
        None
    };
    Ok((x, y, z, vel))
}

#[derive(Debug, Clone)]
pub struct MdpOverrides {
    pub params: SimulationParams,
    pub defines: Vec<String>,
    pub constraints_mode: ConstraintsMode,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConstraintsMode {
    None,
    HBonds,
    AllBonds,
}

/// Parses a GROMACS `.mdp` key-value configuration file.
pub fn parse_mdp(filename: &str, content: &str) -> ParseResult<MdpOverrides> {
    let mut params = SimulationParams::default();
    let mut defines: Vec<String> = Vec::new();
    let mut constraints_mode = ConstraintsMode::None;
    let mut rlist_opt: Option<f64> = None;
    let mut rvdw_opt: Option<f64> = None;
    let mut rcoul_opt: Option<f64> = None;
    let mut rvdw_switch_opt: Option<f64> = None;
    let mut coul_shift_opt: Option<bool> = None;
    let mut comp_tensor_explicit = false;

    for (idx, raw_line) in content.lines().enumerate() {
        let line_no = idx + 1;
        let line = strip_gmx_comment(raw_line).trim();
        if line.is_empty() {
            continue;
        }
        let Some((raw_key, raw_val)) = line.split_once('=') else {
            return Err(ParseError::new(
                filename,
                line_no,
                format!("Expected 'key = value' in MDP file, got '{line}'"),
            ));
        };
        let key = raw_key.trim().to_ascii_lowercase().replace('_', "-");
        let val = raw_val.trim();
        let val_low = val.to_ascii_lowercase();

        let parse_f64 = |s: &str| -> ParseResult<f64> {
            s.split_whitespace()
                .next()
                .unwrap_or("")
                .parse::<f64>()
                .map_err(|_| {
                    ParseError::new(filename, line_no, format!("Invalid float for '{key}': '{s}'"))
                })
        };

        match key.as_str() {
            "define" => {
                for tok in val.split_whitespace() {
                    if let Some(d) = tok.strip_prefix("-D") {
                        defines.push(d.to_string());
                    }
                }
            }
            "integrator" => match val_low.as_str() {
                "md-vv" | "md" => {}
                "sd" => {
                    params.thermostat = ThermostatType::Langevin;
                }
                other => {
                    return Err(ParseError::new(
                        filename,
                        line_no,
                        format!("Unsupported MDP integrator '{other}' (supported: md-vv, md, sd)"),
                    ));
                }
            },
            "dt" => params.dt_ps = parse_f64(val)?,
            "nsteps" => {
                let n: i64 = val.parse().map_err(|_| {
                    ParseError::new(filename, line_no, format!("Invalid nsteps '{val}'"))
                })?;
                params.nsteps = n.max(0) as u64;
            }
            "comm-mode" => match val_low.as_str() {
                "none" => params.comm_mode = CommMode::None,
                "linear" => params.comm_mode = CommMode::Linear,
                other => {
                    return Err(ParseError::new(
                        filename,
                        line_no,
                        format!("Unsupported comm-mode '{other}' (supported: None, Linear)"),
                    ));
                }
            },
            "rlist" => rlist_opt = Some(parse_f64(val)?),
            "rvdw" => rvdw_opt = Some(parse_f64(val)?),
            "rvdw-switch" => rvdw_switch_opt = Some(parse_f64(val)?),
            "rcoulomb" => rcoul_opt = Some(parse_f64(val)?),
            "vdw-modifier" => match val_low.as_str() {
                "none" => params.vdw_modifier = VdwModifier::None,
                "potential-shift" | "potential-shift-verlet" => {
                    params.vdw_modifier = VdwModifier::PotentialShift;
                }
                "force-switch" => params.vdw_modifier = VdwModifier::ForceSwitch,
                "force-shift" => params.vdw_modifier = VdwModifier::ForceShift,
                other => {
                    return Err(ParseError::new(
                        filename,
                        line_no,
                        format!("Unsupported vdw-modifier '{other}'"),
                    ));
                }
            },
            "coulombtype" => match val_low.as_str() {
                "cut-off" | "cutoff" => params.coulomb_type = CoulombType::Cutoff,
                "reaction-field" | "reaction-field-zero" => {
                    params.coulomb_type = CoulombType::ReactionField;
                }
                "pme" => params.coulomb_type = CoulombType::Pme,
                other => {
                    return Err(ParseError::new(
                        filename,
                        line_no,
                        format!("Unsupported coulombtype '{other}'"),
                    ));
                }
            },
            "coulomb-modifier" => match val_low.as_str() {
                "none" => coul_shift_opt = Some(false),
                "potential-shift" | "potential-shift-verlet" => coul_shift_opt = Some(true),
                other => {
                    return Err(ParseError::new(
                        filename,
                        line_no,
                        format!("Unsupported coulomb-modifier '{other}'"),
                    ));
                }
            },
            "epsilon-r" => params.epsilon_r = parse_f64(val)?,
            "epsilon-rf" => params.epsilon_rf = parse_f64(val)?,
            "epsilon-surface" => {
                let es = parse_f64(val)?;
                if es.abs() > 1e-12 {
                    return Err(ParseError::new(
                        filename,
                        line_no,
                        format!(
                            "Unsupported epsilon-surface={es} (only tinfoil conducting boundary epsilon-surface = 0 is supported)"
                        ),
                    ));
                }
            }
            "fourier-nx" => {
                let n: u32 = val.parse().map_err(|_| {
                    ParseError::new(filename, line_no, format!("Invalid fourier-nx '{val}'"))
                })?;
                params.pme_grid[0] = n;
            }
            "fourier-ny" => {
                let n: u32 = val.parse().map_err(|_| {
                    ParseError::new(filename, line_no, format!("Invalid fourier-ny '{val}'"))
                })?;
                params.pme_grid[1] = n;
            }
            "fourier-nz" => {
                let n: u32 = val.parse().map_err(|_| {
                    ParseError::new(filename, line_no, format!("Invalid fourier-nz '{val}'"))
                })?;
                params.pme_grid[2] = n;
            }
            "fourierspacing" => params.fourier_spacing_nm = parse_f64(val)?,
            "pme-order" => {
                let ord: u32 = val.parse().map_err(|_| {
                    ParseError::new(filename, line_no, format!("Invalid pme-order '{val}'"))
                })?;
                if ord != 4 {
                    return Err(ParseError::new(
                        filename,
                        line_no,
                        format!("Unsupported pme-order={ord} (only 4th-order cubic B-spline SPME is supported)"),
                    ));
                }
            }
            "ewald-rtol" => params.ewald_rtol = parse_f64(val)?,
            "tcoupl" => match val_low.as_str() {
                "no" | "none" => {
                    if params.thermostat != ThermostatType::Langevin {
                        params.thermostat = ThermostatType::None;
                    }
                }
                "v-rescale" => params.thermostat = ThermostatType::VRescale,
                "sd" | "langevin" => params.thermostat = ThermostatType::Langevin,
                other => {
                    return Err(ParseError::new(
                        filename,
                        line_no,
                        format!("Unsupported tcoupl '{other}' (supported: no, V-rescale, sd)"),
                    ));
                }
            },
            "tau-t" => params.tau_t_ps = parse_f64(val)?,
            "ref-t" => params.target_temp_k = parse_f64(val)?,
            "pcoupl" => match val_low.as_str() {
                "no" | "none" => params.barostat = BarostatType::None,
                "c-rescale" => params.barostat = BarostatType::CRescale,
                "parrinello-rahman" => params.barostat = BarostatType::ParrinelloRahman,
                other => {
                    return Err(ParseError::new(
                        filename,
                        line_no,
                        format!(
                            "Unsupported pcoupl '{other}' (supported: no, C-rescale, Parrinello-Rahman)"
                        ),
                    ));
                }
            },
            "pcoupltype" => match val_low.as_str() {
                "isotropic" => params.pr_anisotropic = false,
                "anisotropic" => params.pr_anisotropic = true,
                other => {
                    return Err(ParseError::new(
                        filename,
                        line_no,
                        format!(
                            "Unsupported pcoupltype '{other}' (supported: isotropic, anisotropic)"
                        ),
                    ));
                }
            },
            "tau-p" => params.tau_p_ps = parse_f64(val)?,
            "ref-p" => {
                let vals: Vec<f64> = val
                    .split_whitespace()
                    .map(|t| {
                        t.parse::<f64>().map_err(|_| {
                            ParseError::new(filename, line_no, format!("Invalid ref-p value '{t}'"))
                        })
                    })
                    .collect::<ParseResult<Vec<_>>>()?;
                match vals.len() {
                    1 => {
                        params.target_press_bar = vals[0];
                        params.target_press_tensor_bar = [vals[0], vals[0], vals[0], 0.0, 0.0, 0.0];
                    }
                    6 => {
                        params.target_press_tensor_bar = [
                            vals[0], vals[1], vals[2], vals[3], vals[4], vals[5],
                        ];
                        params.target_press_bar = (vals[0] + vals[1] + vals[2]) / 3.0;
                    }
                    other => {
                        return Err(ParseError::new(
                            filename,
                            line_no,
                            format!("Expected 1 or 6 values for ref-p, got {other}"),
                        ));
                    }
                }
            }
            "compressibility" => {
                let vals: Vec<f64> = val
                    .split_whitespace()
                    .map(|t| {
                        t.parse::<f64>().map_err(|_| {
                            ParseError::new(
                                filename,
                                line_no,
                                format!("Invalid compressibility value '{t}'"),
                            )
                        })
                    })
                    .collect::<ParseResult<Vec<_>>>()?;
                match vals.len() {
                    1 => {
                        params.compressibility_bar_inv = vals[0];
                        params.compressibility_tensor_bar_inv =
                            [vals[0], vals[0], vals[0], 0.0, 0.0, 0.0];
                        comp_tensor_explicit = false;
                    }
                    6 => {
                        params.compressibility_tensor_bar_inv = [
                            vals[0], vals[1], vals[2], vals[3], vals[4], vals[5],
                        ];
                        params.compressibility_bar_inv = (vals[0] + vals[1] + vals[2]) / 3.0;
                        comp_tensor_explicit = true;
                    }
                    other => {
                        return Err(ParseError::new(
                            filename,
                            line_no,
                            format!("Expected 1 or 6 values for compressibility, got {other}"),
                        ));
                    }
                }
            }
            "constraints" => match val_low.as_str() {
                "none" | "no" => constraints_mode = ConstraintsMode::None,
                "h-bonds" | "hbonds" => constraints_mode = ConstraintsMode::HBonds,
                "all-bonds" => constraints_mode = ConstraintsMode::AllBonds,
                other => {
                    return Err(ParseError::new(
                        filename,
                        line_no,
                        format!("Unsupported constraints '{other}'"),
                    ));
                }
            },
            "constraint-algorithm" => match val_low.as_str() {
                "lincs" => params.constraint_algorithm = ConstraintAlgorithm::Lincs,
                "shake" => params.constraint_algorithm = ConstraintAlgorithm::Shake,
                other => {
                    return Err(ParseError::new(
                        filename,
                        line_no,
                        format!("Unsupported constraint-algorithm '{other}' (supported: LINCS, SHAKE)"),
                    ));
                }
            },
            "lincs-order" => {
                params.lincs_order = val.parse().map_err(|_| {
                    ParseError::new(filename, line_no, format!("Invalid lincs-order '{val}'"))
                })?;
            }
            "lincs-iter" => {
                params.lincs_iter = val.parse().map_err(|_| {
                    ParseError::new(filename, line_no, format!("Invalid lincs-iter '{val}'"))
                })?;
            }
            "shake-tol" => params.shake_tol = parse_f64(val)?,
            "gen-vel" => params.gen_vel = matches!(val_low.as_str(), "yes" | "true" | "1"),
            "gen-temp" => params.gen_temp_k = parse_f64(val)?,
            "gen-seed" => {
                if let Ok(s) = val.parse::<i64>() {
                    if s >= 0 {
                        let u = s as u64;
                        params.prng_seed = [(u & 0xFFFF_FFFF) as u32, ((u >> 32) & 0xFFFF_FFFF) as u32];
                    }
                }
            }
            // Recognized benign GROMACS MDP parameters ignored by single-group GPU runtime
            "cutoff-scheme"
            | "verlet-buffer-tolerance"
            | "nstlist"
            | "vdwtype"
            | "dispcorr"
            | "tc-grps"
            | "ewald-geometry"
            | "lincs-warnangle"
            | "nstxout"
            | "nstvout"
            | "nstfout"
            | "nstenergy"
            | "nstlog"
            | "nstxout-compressed"
            | "pbc"
            | "nsttcouple"
            | "nstpcouple"
            | "continuation"
            | "title"
            | "nstcomm"
            | "comm-grps" => {}
            _ => {
                // Unknown MDP directive — surface clear warning-free parse error only if clearly unsupported
                if key.starts_with("free-energy") || key == "pull" || key == "awh" {
                    return Err(ParseError::new(
                        filename,
                        line_no,
                        format!("Unsupported MDP directive '{key}'"),
                    ));
                }
            }
        }
    }

    if let Some(rc) = rvdw_opt.or(rcoul_opt) {
        params.rc_nm = rc;
    }
    if let Some(rs) = rvdw_switch_opt {
        params.r_switch_nm = rs;
    } else {
        params.r_switch_nm = params.rc_nm;
    }
    if let Some(rl) = rlist_opt {
        if rl > params.rc_nm {
            params.r_skin_nm = rl - params.rc_nm;
        }
    }
    if let Some(shift) = coul_shift_opt {
        if shift && params.coulomb_type == CoulombType::Cutoff {
            params.coulomb_type = CoulombType::CutoffShift;
        } else if params.coulomb_type == CoulombType::Pme {
            params.coulomb_shift = shift;
        }
    }
    if params.pr_anisotropic && !comp_tensor_explicit {
        let c = params.compressibility_bar_inv;
        params.compressibility_tensor_bar_inv = [c, c, c, c, c, c];
    }

    Ok(MdpOverrides {
        params,
        defines,
        constraints_mode,
    })
}

fn strip_gmx_comment(line: &str) -> &str {
    match line.find(';') {
        Some(idx) => &line[..idx],
        None => line,
    }
}

#[derive(Debug, Clone)]
struct SourceLine {
    file: String,
    line_no: usize,
    text: String,
}

fn lookup_virtual_file<'a>(
    files: &'a HashMap<String, String>,
    current_file: &str,
    include_target: &str,
) -> Option<(String, &'a str)> {
    let norm = include_target.replace('\\', "/");
    let trimmed = norm.trim_start_matches("./");
    if let Some(c) = files.get(trimmed) {
        return Some((trimmed.to_string(), c.as_str()));
    }
    if let Some(c) = files.get(include_target) {
        return Some((include_target.to_string(), c.as_str()));
    }
    // Resolve relative to current file's directory
    let cur_norm = current_file.replace('\\', "/");
    if let Some(slash) = cur_norm.rfind('/') {
        let dir = &cur_norm[..slash];
        let joined = format!("{dir}/{trimmed}");
        if let Some(c) = files.get(&joined) {
            return Some((joined, c.as_str()));
        }
    }
    // Match by basename fallback
    let base = trimmed.rsplit('/').next().unwrap_or(trimmed);
    for (k, v) in files {
        let kn = k.replace('\\', "/");
        if kn == base || kn.ends_with(&format!("/{base}")) {
            return Some((k.clone(), v.as_str()));
        }
    }
    None
}

/// Preprocesses a GROMACS `.top`/`.itp` tree from an in-memory virtual file map,
/// handling `#include`, `#define`, `#undef`, `#ifdef`, `#ifndef`, `#else`, `#endif`.
fn preprocess_topology(
    files: &HashMap<String, String>,
    entry_file: &str,
    initial_defines: &[String],
) -> ParseResult<Vec<SourceLine>> {
    let mut defines: HashMap<String, String> = HashMap::new();
    for d in initial_defines {
        defines.insert(d.clone(), String::new());
    }
    let mut out = Vec::new();
    let mut include_stack: Vec<String> = Vec::new();

    fn process_file(
        files: &HashMap<String, String>,
        file_name: &str,
        defines: &mut HashMap<String, String>,
        include_stack: &mut Vec<String>,
        out: &mut Vec<SourceLine>,
    ) -> ParseResult<()> {
        if include_stack.iter().any(|f| f == file_name) {
            return Err(ParseError::new(
                file_name,
                1,
                format!("Cyclic #include detected: {file_name}"),
            ));
        }
        let content = files.get(file_name).ok_or_else(|| {
            ParseError::new(file_name, 0, format!("File '{file_name}' not found in virtual file map"))
        })?;
        include_stack.push(file_name.to_string());

        // Conditional stack entries: (parent_active, branch_active, seen_else)
        let mut cond_stack: Vec<(bool, bool, bool)> = Vec::new();
        let is_active = |stack: &[(bool, bool, bool)]| -> bool {
            stack.last().map(|&(_, act, _)| act).unwrap_or(true)
        };

        for (idx, raw_line) in content.lines().enumerate() {
            let line_no = idx + 1;
            let trimmed = strip_gmx_comment(raw_line).trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Some(rest) = trimmed.strip_prefix('#') {
                let mut parts = rest.trim().splitn(2, char::is_whitespace);
                let directive = parts.next().unwrap_or("");
                let arg = parts.next().unwrap_or("").trim();
                match directive {
                    "ifdef" => {
                        let parent = is_active(&cond_stack);
                        let sym = arg.split_whitespace().next().unwrap_or("");
                        let act = parent && defines.contains_key(sym);
                        cond_stack.push((parent, act, false));
                    }
                    "ifndef" => {
                        let parent = is_active(&cond_stack);
                        let sym = arg.split_whitespace().next().unwrap_or("");
                        let act = parent && !defines.contains_key(sym);
                        cond_stack.push((parent, act, false));
                    }
                    "else" => {
                        let top = cond_stack.last_mut().ok_or_else(|| {
                            ParseError::new(file_name, line_no, "Unmatched #else directive")
                        })?;
                        if top.2 {
                            return Err(ParseError::new(
                                file_name,
                                line_no,
                                "Duplicate #else in conditional block",
                            ));
                        }
                        top.1 = top.0 && !top.1;
                        top.2 = true;
                    }
                    "endif" => {
                        if cond_stack.pop().is_none() {
                            return Err(ParseError::new(
                                file_name,
                                line_no,
                                "Unmatched #endif directive",
                            ));
                        }
                    }
                    "define" => {
                        if is_active(&cond_stack) {
                            let mut dp = arg.splitn(2, char::is_whitespace);
                            let name = dp.next().unwrap_or("").trim();
                            let val = dp.next().unwrap_or("").trim();
                            if name.is_empty() {
                                return Err(ParseError::new(
                                    file_name,
                                    line_no,
                                    "Empty #define name",
                                ));
                            }
                            defines.insert(name.to_string(), val.to_string());
                        }
                    }
                    "undef" => {
                        if is_active(&cond_stack) {
                            let name = arg.split_whitespace().next().unwrap_or("");
                            defines.remove(name);
                        }
                    }
                    "include" => {
                        if is_active(&cond_stack) {
                            let inc = arg.trim_matches('"').trim_matches('<').trim_matches('>');
                            let Some((resolved_name, _)) =
                                lookup_virtual_file(files, file_name, inc)
                            else {
                                return Err(ParseError::new(
                                    file_name,
                                    line_no,
                                    format!("Included file '{inc}' not found in virtual file map"),
                                ));
                            };
                            process_file(files, &resolved_name, defines, include_stack, out)?;
                        }
                    }
                    other => {
                        return Err(ParseError::new(
                            file_name,
                            line_no,
                            format!("Unsupported preprocessor directive '#{other}'"),
                        ));
                    }
                }
                continue;
            }

            if is_active(&cond_stack) {
                // Perform simple token-level macro substitution for value-bearing #define macros
                let mut text = trimmed.to_string();
                for (k, v) in defines.iter() {
                    if !v.is_empty() && text.contains(k.as_str()) {
                        let replaced: Vec<&str> = text
                            .split_whitespace()
                            .map(|tok| if tok == k { v.as_str() } else { tok })
                            .collect();
                        text = replaced.join(" ");
                    }
                }
                out.push(SourceLine {
                    file: file_name.to_string(),
                    line_no,
                    text,
                });
            }
        }

        if !cond_stack.is_empty() {
            return Err(ParseError::new(
                file_name,
                content.lines().count(),
                "Unterminated #ifdef/#ifndef block (missing #endif)",
            ));
        }
        include_stack.pop();
        Ok(())
    }

    process_file(files, entry_file, &mut defines, &mut include_stack, &mut out)?;
    Ok(out)
}

#[derive(Debug, Clone)]
struct AtomTypeDef {
    id: u32,
    name: String,
    bond_type: String,
    mass: f64,
    charge: f64,
    sigma_nm: f64,
    epsilon_kj_mol: f64,
}

#[derive(Debug, Clone)]
struct BondTypeDef {
    r0_nm: f64,
    kb: f64,
}

#[derive(Debug, Clone)]
struct AngleTypeDef {
    theta0_rad: f64,
    k_theta: f64,
    r_ub_nm: f64,
    k_ub: f64,
}

#[derive(Debug, Clone)]
struct DihedralTypeDef {
    t1: String,
    t2: String,
    t3: String,
    t4: String,
    funct: u32,
    mult: u32,
    params: [f64; 6],
}

#[derive(Debug, Clone)]
struct MolAtom {
    type_name: String,
    res_nr: i32,
    res_name: String,
    atom_name: String,
    charge: f64,
    mass: f64,
}

#[derive(Debug, Clone)]
struct MolPairEntry {
    i: usize,
    j: usize,
    explicit: Option<(f64, f64)>, // (sigma, eps)
    fudge_qq_override: Option<f64>,
}

#[derive(Debug, Clone)]
struct MoleculeType {
    name: String,
    nrexcl: usize,
    atoms: Vec<MolAtom>,
    bonds: Vec<(usize, usize, f64, f64)>,
    constraints: Vec<(usize, usize, f64)>,
    pairs: Vec<MolPairEntry>,
    angles: Vec<(usize, usize, usize, u32, f64, f64, f64, f64)>,
    dihedrals_proper: Vec<(usize, usize, usize, usize, u32, u32, [f64; 6])>,
    dihedrals_improper: Vec<(usize, usize, usize, usize, u32, u32, f64, f64)>,
    settles: Vec<(usize, f64, f64)>,
    explicit_exclusions: Vec<(usize, usize)>,
}

fn mix_lj(comb_rule: u32, s1: f64, e1: f64, s2: f64, e2: f64) -> (f64, f64) {
    let eps = (e1 * e2).sqrt();
    let sigma = if comb_rule == 3 {
        (s1 * s2).sqrt()
    } else {
        0.5 * (s1 + s2)
    };
    (sigma, eps)
}

fn canon_pair_key(a: &str, b: &str) -> (String, String) {
    if a <= b {
        (a.to_string(), b.to_string())
    } else {
        (b.to_string(), a.to_string())
    }
}

fn lookup_dihedral_types(
    defs: &[DihedralTypeDef],
    a: &str,
    b: &str,
    c: &str,
    d: &str,
    funct: u32,
) -> Vec<DihedralTypeDef> {
    let matches_dir = |dt: &DihedralTypeDef, x1: &str, x2: &str, x3: &str, x4: &str| -> Option<u32> {
        let mut wilds = 0u32;
        for (pat, val) in [(dt.t1.as_str(), x1), (dt.t2.as_str(), x2), (dt.t3.as_str(), x3), (dt.t4.as_str(), x4)] {
            if pat == val {
                continue;
            } else if pat == "X" {
                wilds += 1;
            } else {
                return None;
            }
        }
        Some(wilds)
    };

    let mut best_wilds = u32::MAX;
    let mut candidates: Vec<(u32, DihedralTypeDef)> = Vec::new();
    for dt in defs {
        if dt.funct != funct {
            continue;
        }
        let w = matches_dir(dt, a, b, c, d).or_else(|| matches_dir(dt, d, c, b, a));
        if let Some(wilds) = w {
            if wilds < best_wilds {
                best_wilds = wilds;
            }
            candidates.push((wilds, dt.clone()));
        }
    }
    candidates
        .into_iter()
        .filter(|(w, _)| *w == best_wilds)
        .map(|(_, dt)| dt)
        .collect()
}

/// Parses a complete GROMACS virtual file bundle (`.gro` + `.top` + included `.itp` + optional `.mdp`)
/// into a canonical `ParsedSystem` with prebuilt atom-centric CSR gather arrays.
pub fn parse_gromacs_bundle(
    files: &HashMap<String, String>,
    gro_file: &str,
    top_file: &str,
    mdp_file: Option<&str>,
    extra_defines: &[String],
) -> ParseResult<ParsedSystem> {
    let gro_content = files.get(gro_file).ok_or_else(|| {
        ParseError::new(gro_file, 0, format!("GRO file '{gro_file}' not found in virtual file map"))
    })?;
    let gro = parse_gro(gro_file, gro_content)?;

    let mut mdp = if let Some(mf) = mdp_file {
        let mc = files.get(mf).ok_or_else(|| {
            ParseError::new(mf, 0, format!("MDP file '{mf}' not found in virtual file map"))
        })?;
        parse_mdp(mf, mc)?
    } else {
        MdpOverrides {
            params: SimulationParams::default(),
            defines: Vec::new(),
            constraints_mode: ConstraintsMode::None,
        }
    };
    mdp.defines.extend(extra_defines.iter().cloned());

    let lines = preprocess_topology(files, top_file, &mdp.defines)?;

    let mut comb_rule: u32 = 2;
    let mut gen_pairs = false;
    let mut fudge_lj: f64 = 1.0;
    let mut fudge_qq: f64 = 1.0;
    let mut seen_defaults = false;

    let mut atom_types_order: Vec<String> = Vec::new();
    let mut atom_types_map: HashMap<String, AtomTypeDef> = HashMap::new();
    let mut nonbond_overrides: HashMap<(String, String), (f64, f64)> = HashMap::new();
    let mut pairtypes: HashMap<(String, String), (f64, f64)> = HashMap::new();
    let mut bondtypes: HashMap<(String, String), BondTypeDef> = HashMap::new();
    let mut angletypes: HashMap<(String, String, String), AngleTypeDef> = HashMap::new();
    let mut dihedraltypes: Vec<DihedralTypeDef> = Vec::new();

    let mut mol_types: HashMap<String, MoleculeType> = HashMap::new();
    let mut current_mol: Option<String> = None;
    let mut system_title = gro.title.clone();
    let mut molecules_list: Vec<(String, usize)> = Vec::new();

    let mut section = String::new();

    for sl in &lines {
        let text = sl.text.trim();
        if text.starts_with('[') && text.ends_with(']') {
            section = text[1..text.len() - 1].trim().to_ascii_lowercase();
            continue;
        }
        let toks: Vec<&str> = text.split_whitespace().collect();
        if toks.is_empty() {
            continue;
        }

        let pf = |idx: usize| -> ParseResult<f64> {
            toks.get(idx)
                .ok_or_else(|| {
                    ParseError::new(&sl.file, sl.line_no, format!("Missing column {idx} in [{section}]"))
                })?
                .parse::<f64>()
                .map_err(|_| {
                    ParseError::new(
                        &sl.file,
                        sl.line_no,
                        format!("Invalid float '{}' in [{section}]", toks[idx]),
                    )
                })
        };
        let pu = |idx: usize| -> ParseResult<usize> {
            toks.get(idx)
                .ok_or_else(|| {
                    ParseError::new(&sl.file, sl.line_no, format!("Missing column {idx} in [{section}]"))
                })?
                .parse::<usize>()
                .map_err(|_| {
                    ParseError::new(
                        &sl.file,
                        sl.line_no,
                        format!("Invalid integer '{}' in [{section}]", toks[idx]),
                    )
                })
        };

        match section.as_str() {
            "defaults" => {
                if seen_defaults {
                    return Err(ParseError::new(&sl.file, sl.line_no, "Duplicate [ defaults ] section"));
                }
                seen_defaults = true;
                let nbfunc = pu(0)?;
                if nbfunc != 1 {
                    return Err(ParseError::new(
                        &sl.file,
                        sl.line_no,
                        format!("Unsupported nbfunc={nbfunc} (only 1=Lennard-Jones supported)"),
                    ));
                }
                comb_rule = pu(1)? as u32;
                if comb_rule != 2 && comb_rule != 3 {
                    return Err(ParseError::new(
                        &sl.file,
                        sl.line_no,
                        format!("Unsupported comb-rule={comb_rule} (supported: 2=Lorentz-Berthelot, 3=OPLS geometric)"),
                    ));
                }
                if let Some(&gp) = toks.get(2) {
                    gen_pairs = gp.eq_ignore_ascii_case("yes");
                }
                if toks.len() >= 4 {
                    fudge_lj = pf(3)?;
                }
                if toks.len() >= 5 {
                    fudge_qq = pf(4)?;
                }
            }
            "atomtypes" => {
                // Locate ptype token ("A", "D", "S", "V") to handle 6, 7, or 8 column variants cleanly.
                let ptype_idx = toks
                    .iter()
                    .enumerate()
                    .skip(2)
                    .find(|(_, &t)| matches!(t, "A" | "D" | "S" | "V"))
                    .map(|(i, _)| i)
                    .ok_or_else(|| {
                        ParseError::new(
                            &sl.file,
                            sl.line_no,
                            "Could not locate particle type (A/D/S/V) in [ atomtypes ]",
                        )
                    })?;
                if toks.len() < ptype_idx + 3 || ptype_idx < 3 {
                    return Err(ParseError::new(
                        &sl.file,
                        sl.line_no,
                        "Malformed [ atomtypes ] line",
                    ));
                }
                let name = toks[0].to_string();
                let bond_type = if ptype_idx >= 4 && toks[1].parse::<f64>().is_err() {
                    toks[1].to_string()
                } else {
                    name.clone()
                };
                let mass = pf(ptype_idx - 2)?;
                let charge = pf(ptype_idx - 1)?;
                let sigma = pf(ptype_idx + 1)?;
                let eps = pf(ptype_idx + 2)?;
                let id = if let Some(existing) = atom_types_map.get(&name) {
                    existing.id
                } else {
                    let next = atom_types_order.len() as u32;
                    atom_types_order.push(name.clone());
                    next
                };
                atom_types_map.insert(
                    name.clone(),
                    AtomTypeDef {
                        id,
                        name,
                        bond_type,
                        mass,
                        charge,
                        sigma_nm: sigma,
                        epsilon_kj_mol: eps,
                    },
                );
            }
            "nonbond_params" => {
                let funct = pu(2)?;
                if funct != 1 {
                    return Err(ParseError::new(
                        &sl.file,
                        sl.line_no,
                        format!("Unsupported [ nonbond_params ] funct={funct}"),
                    ));
                }
                let key = canon_pair_key(toks[0], toks[1]);
                nonbond_overrides.insert(key, (pf(3)?, pf(4)?));
            }
            "pairtypes" => {
                let funct = pu(2)?;
                if funct != 1 {
                    return Err(ParseError::new(
                        &sl.file,
                        sl.line_no,
                        format!("Unsupported [ pairtypes ] funct={funct}"),
                    ));
                }
                let key = canon_pair_key(toks[0], toks[1]);
                pairtypes.insert(key, (pf(3)?, pf(4)?));
            }
            "bondtypes" => {
                let funct = pu(2)?;
                if funct != 1 {
                    return Err(ParseError::new(
                        &sl.file,
                        sl.line_no,
                        format!("Unsupported [ bondtypes ] funct={funct}"),
                    ));
                }
                bondtypes.insert(
                    canon_pair_key(toks[0], toks[1]),
                    BondTypeDef {
                        r0_nm: pf(3)?,
                        kb: pf(4)?,
                    },
                );
            }
            "angletypes" => {
                let funct = pu(3)? as u32;
                let (k0, k2) = if toks[0] <= toks[2] {
                    (toks[0].to_string(), toks[2].to_string())
                } else {
                    (toks[2].to_string(), toks[0].to_string())
                };
                let key = (k0, toks[1].to_string(), k2);
                match funct {
                    1 => {
                        angletypes.insert(
                            key,
                            AngleTypeDef {
                                theta0_rad: pf(4)? * DEG_TO_RAD,
                                k_theta: pf(5)?,
                                r_ub_nm: 0.0,
                                k_ub: 0.0,
                            },
                        );
                    }
                    5 => {
                        angletypes.insert(
                            key,
                            AngleTypeDef {
                                theta0_rad: pf(4)? * DEG_TO_RAD,
                                k_theta: pf(5)?,
                                r_ub_nm: pf(6)?,
                                k_ub: pf(7)?,
                            },
                        );
                    }
                    _ => {
                        return Err(ParseError::new(
                            &sl.file,
                            sl.line_no,
                            format!("Unsupported [ angletypes ] funct={funct} (supported: 1, 5)"),
                        ));
                    }
                }
            }
            "dihedraltypes" => {
                let (t1, t2, t3, t4, f_idx) = if toks.len() >= 6 && toks[4].parse::<usize>().is_ok() {
                    (toks[0], toks[1], toks[2], toks[3], 4usize)
                } else if toks.len() >= 4 && toks[2].parse::<usize>().is_ok() {
                    // 2-atom shorthand in [ dihedraltypes ]: X t2 t3 X
                    ("X", toks[0], toks[1], "X", 2usize)
                } else {
                    return Err(ParseError::new(
                        &sl.file,
                        sl.line_no,
                        "Malformed [ dihedraltypes ] line",
                    ));
                };
                let funct = pu(f_idx)? as u32;
                let (mult, params) = parse_dihedral_params(sl, &toks, f_idx + 1, funct)?;
                dihedraltypes.push(DihedralTypeDef {
                    t1: t1.to_string(),
                    t2: t2.to_string(),
                    t3: t3.to_string(),
                    t4: t4.to_string(),
                    funct,
                    mult,
                    params,
                });
            }
            "moleculetype" => {
                let name = toks[0].to_string();
                let nrexcl = pu(1)?;
                mol_types.insert(
                    name.clone(),
                    MoleculeType {
                        name: name.clone(),
                        nrexcl,
                        atoms: Vec::new(),
                        bonds: Vec::new(),
                        constraints: Vec::new(),
                        pairs: Vec::new(),
                        angles: Vec::new(),
                        dihedrals_proper: Vec::new(),
                        dihedrals_improper: Vec::new(),
                        settles: Vec::new(),
                        explicit_exclusions: Vec::new(),
                    },
                );
                current_mol = Some(name);
            }
            "atoms" => {
                let mname = current_mol.as_ref().ok_or_else(|| {
                    ParseError::new(&sl.file, sl.line_no, "[ atoms ] appeared before [ moleculetype ]")
                })?;
                let nr = pu(0)?;
                let type_name = toks[1].to_string();
                let at_def = atom_types_map.get(&type_name).ok_or_else(|| {
                    ParseError::new(
                        &sl.file,
                        sl.line_no,
                        format!("Unknown atom type '{type_name}' in [ atoms ]"),
                    )
                })?;
                let res_nr: i32 = toks[2].parse().map_err(|_| {
                    ParseError::new(&sl.file, sl.line_no, format!("Invalid resnr '{}'", toks[2]))
                })?;
                let res_name = toks[3].to_string();
                let atom_name = toks[4].to_string();
                let charge = if toks.len() >= 7 { pf(6)? } else { at_def.charge };
                let mass = if toks.len() >= 8 { pf(7)? } else { at_def.mass };
                let mol = mol_types.get_mut(mname).unwrap();
                if nr != mol.atoms.len() + 1 {
                    return Err(ParseError::new(
                        &sl.file,
                        sl.line_no,
                        format!(
                            "Expected sequential atom nr {} in [ atoms ], got {nr}",
                            mol.atoms.len() + 1
                        ),
                    ));
                }
                mol.atoms.push(MolAtom {
                    type_name,
                    res_nr,
                    res_name,
                    atom_name,
                    charge,
                    mass,
                });
            }
            "bonds" => {
                let mname = current_mol.as_ref().ok_or_else(|| {
                    ParseError::new(&sl.file, sl.line_no, "[ bonds ] before [ moleculetype ]")
                })?;
                let ai = pu(0)? - 1;
                let aj = pu(1)? - 1;
                let funct = pu(2)? as u32;
                if funct != 1 {
                    return Err(ParseError::new(
                        &sl.file,
                        sl.line_no,
                        format!("Unsupported [ bonds ] funct={funct} (supported: 1=harmonic)"),
                    ));
                }
                let mol = mol_types.get_mut(mname).unwrap();
                let (r0, kb) = if toks.len() >= 5 {
                    (pf(3)?, pf(4)?)
                } else {
                    let ti = &atom_types_map[&mol.atoms[ai].type_name].bond_type;
                    let tj = &atom_types_map[&mol.atoms[aj].type_name].bond_type;
                    let bt = bondtypes.get(&canon_pair_key(ti, tj)).ok_or_else(|| {
                        ParseError::new(
                            &sl.file,
                            sl.line_no,
                            format!("No [ bondtypes ] entry found for ({ti}, {tj})"),
                        )
                    })?;
                    (bt.r0_nm, bt.kb)
                };
                mol.bonds.push((ai, aj, r0, kb));
            }
            "constraints" => {
                let mname = current_mol.as_ref().ok_or_else(|| {
                    ParseError::new(&sl.file, sl.line_no, "[ constraints ] before [ moleculetype ]")
                })?;
                let ai = pu(0)? - 1;
                let aj = pu(1)? - 1;
                let funct = pu(2)? as u32;
                if funct != 1 {
                    return Err(ParseError::new(
                        &sl.file,
                        sl.line_no,
                        format!("Unsupported [ constraints ] funct={funct} (supported: 1)"),
                    ));
                }
                let mol = mol_types.get_mut(mname).unwrap();
                let d0 = if toks.len() >= 4 {
                    pf(3)?
                } else {
                    let ti = &atom_types_map[&mol.atoms[ai].type_name].bond_type;
                    let tj = &atom_types_map[&mol.atoms[aj].type_name].bond_type;
                    bondtypes
                        .get(&canon_pair_key(ti, tj))
                        .ok_or_else(|| {
                            ParseError::new(
                                &sl.file,
                                sl.line_no,
                                format!("No [ bondtypes ] length found for constraint ({ti}, {tj})"),
                            )
                        })?
                        .r0_nm
                };
                mol.constraints.push((ai, aj, d0));
            }
            "pairs" => {
                let mname = current_mol.as_ref().ok_or_else(|| {
                    ParseError::new(&sl.file, sl.line_no, "[ pairs ] before [ moleculetype ]")
                })?;
                let ai = pu(0)? - 1;
                let aj = pu(1)? - 1;
                let funct = pu(2)? as u32;
                let mol = mol_types.get_mut(mname).unwrap();
                match funct {
                    1 => {
                        let explicit = if toks.len() >= 5 {
                            Some((pf(3)?, pf(4)?))
                        } else {
                            None
                        };
                        mol.pairs.push(MolPairEntry {
                            i: ai,
                            j: aj,
                            explicit,
                            fudge_qq_override: None,
                        });
                    }
                    2 => {
                        // funct 2: fudgeQQ qi qj V(sigma) W(eps)
                        let fqq = pf(3)?;
                        let sig = pf(6)?;
                        let eps = pf(7)?;
                        mol.pairs.push(MolPairEntry {
                            i: ai,
                            j: aj,
                            explicit: Some((sig, eps)),
                            fudge_qq_override: Some(fqq),
                        });
                    }
                    _ => {
                        return Err(ParseError::new(
                            &sl.file,
                            sl.line_no,
                            format!("Unsupported [ pairs ] funct={funct} (supported: 1, 2)"),
                        ));
                    }
                }
            }
            "angles" => {
                let mname = current_mol.as_ref().ok_or_else(|| {
                    ParseError::new(&sl.file, sl.line_no, "[ angles ] before [ moleculetype ]")
                })?;
                let ai = pu(0)? - 1;
                let aj = pu(1)? - 1;
                let ak = pu(2)? - 1;
                let funct = pu(3)? as u32;
                let mol = mol_types.get_mut(mname).unwrap();
                match funct {
                    1 => {
                        let (th0, kth) = if toks.len() >= 6 {
                            (pf(4)? * DEG_TO_RAD, pf(5)?)
                        } else {
                            let ti = &atom_types_map[&mol.atoms[ai].type_name].bond_type;
                            let tj = &atom_types_map[&mol.atoms[aj].type_name].bond_type;
                            let tk = &atom_types_map[&mol.atoms[ak].type_name].bond_type;
                            let (k0, k2) = if ti <= tk {
                                (ti.clone(), tk.clone())
                            } else {
                                (tk.clone(), ti.clone())
                            };
                            let at = angletypes.get(&(k0, tj.clone(), k2)).ok_or_else(|| {
                                ParseError::new(
                                    &sl.file,
                                    sl.line_no,
                                    format!("No [ angletypes ] entry for ({ti}, {tj}, {tk})"),
                                )
                            })?;
                            (at.theta0_rad, at.k_theta)
                        };
                        mol.angles.push((ai, aj, ak, 1, th0, kth, 0.0, 0.0));
                    }
                    5 => {
                        let (th0, kth, rub, kub) = if toks.len() >= 8 {
                            (pf(4)? * DEG_TO_RAD, pf(5)?, pf(6)?, pf(7)?)
                        } else {
                            let ti = &atom_types_map[&mol.atoms[ai].type_name].bond_type;
                            let tj = &atom_types_map[&mol.atoms[aj].type_name].bond_type;
                            let tk = &atom_types_map[&mol.atoms[ak].type_name].bond_type;
                            let (k0, k2) = if ti <= tk {
                                (ti.clone(), tk.clone())
                            } else {
                                (tk.clone(), ti.clone())
                            };
                            let at = angletypes.get(&(k0, tj.clone(), k2)).ok_or_else(|| {
                                ParseError::new(
                                    &sl.file,
                                    sl.line_no,
                                    format!("No Urey-Bradley [ angletypes ] entry for ({ti}, {tj}, {tk})"),
                                )
                            })?;
                            (at.theta0_rad, at.k_theta, at.r_ub_nm, at.k_ub)
                        };
                        mol.angles.push((ai, aj, ak, 5, th0, kth, rub, kub));
                    }
                    _ => {
                        return Err(ParseError::new(
                            &sl.file,
                            sl.line_no,
                            format!("Unsupported [ angles ] funct={funct} (supported: 1=harmonic, 5=Urey-Bradley)"),
                        ));
                    }
                }
            }
            "dihedrals" => {
                let mname = current_mol.as_ref().ok_or_else(|| {
                    ParseError::new(&sl.file, sl.line_no, "[ dihedrals ] before [ moleculetype ]")
                })?;
                let ai = pu(0)? - 1;
                let aj = pu(1)? - 1;
                let ak = pu(2)? - 1;
                let al = pu(3)? - 1;
                let funct = pu(4)? as u32;
                let mol = mol_types.get_mut(mname).unwrap();

                let entries: Vec<(u32, [f64; 6])> = if toks.len() > 5 {
                    vec![parse_dihedral_params(sl, &toks, 5, funct)?]
                } else {
                    let ti = &atom_types_map[&mol.atoms[ai].type_name].bond_type;
                    let tj = &atom_types_map[&mol.atoms[aj].type_name].bond_type;
                    let tk = &atom_types_map[&mol.atoms[ak].type_name].bond_type;
                    let tl = &atom_types_map[&mol.atoms[al].type_name].bond_type;
                    let found = lookup_dihedral_types(&dihedraltypes, ti, tj, tk, tl, funct);
                    if found.is_empty() {
                        return Err(ParseError::new(
                            &sl.file,
                            sl.line_no,
                            format!("No [ dihedraltypes ] entry for ({ti}, {tj}, {tk}, {tl}) funct={funct}"),
                        ));
                    }
                    found.into_iter().map(|d| (d.mult, d.params)).collect()
                };

                for (mult, params) in entries {
                    match funct {
                        1 | 3 | 9 => {
                            mol.dihedrals_proper
                                .push((ai, aj, ak, al, funct, mult, params));
                        }
                        2 | 4 => {
                            mol.dihedrals_improper.push((
                                ai,
                                aj,
                                ak,
                                al,
                                funct,
                                mult,
                                params[0],
                                params[1],
                            ));
                        }
                        _ => unreachable!(),
                    }
                }
            }
            "settles" => {
                let mname = current_mol.as_ref().ok_or_else(|| {
                    ParseError::new(&sl.file, sl.line_no, "[ settles ] before [ moleculetype ]")
                })?;
                let ow = pu(0)? - 1;
                let funct = pu(1)? as u32;
                if funct != 1 {
                    return Err(ParseError::new(
                        &sl.file,
                        sl.line_no,
                        format!("Unsupported [ settles ] funct={funct} (only 1 supported)"),
                    ));
                }
                let d_oh = pf(2)?;
                let d_hh = pf(3)?;
                mol_types.get_mut(mname).unwrap().settles.push((ow, d_oh, d_hh));
            }
            "exclusions" => {
                let mname = current_mol.as_ref().ok_or_else(|| {
                    ParseError::new(&sl.file, sl.line_no, "[ exclusions ] before [ moleculetype ]")
                })?;
                let ai = pu(0)? - 1;
                let mol = mol_types.get_mut(mname).unwrap();
                for col in 1..toks.len() {
                    let aj = pu(col)? - 1;
                    if aj != ai {
                        mol.explicit_exclusions.push((ai, aj));
                    }
                }
            }
            "system" => {
                system_title = text.to_string();
            }
            "molecules" => {
                let name = toks[0].to_string();
                let count = pu(1)?;
                molecules_list.push((name, count));
            }
            "position_restraints" => {
                // Benign optional section when #ifdef POSRES is inactive or skipped in Phase 2a
            }
            other => {
                return Err(ParseError::new(
                    &sl.file,
                    sl.line_no,
                    format!("Unsupported GROMACS topology section '[ {other} ]'"),
                ));
            }
        }
    }

    // Build full n_types x n_types NB pair table with mixing rule (2=LB, 3=OPLS geometric) + [ nonbond_params ] overrides.
    let n_types = atom_types_order.len() as u32;
    let mut nb_pairs = Vec::with_capacity((n_types * n_types) as usize);
    for i in 0..atom_types_order.len() {
        let ti = &atom_types_map[&atom_types_order[i]];
        for j in 0..atom_types_order.len() {
            let tj = &atom_types_map[&atom_types_order[j]];
            let key = canon_pair_key(&ti.name, &tj.name);
            let (sigma, eps) = if let Some(&ov) = nonbond_overrides.get(&key) {
                ov
            } else {
                mix_lj(comb_rule, ti.sigma_nm, ti.epsilon_kj_mol, tj.sigma_nm, tj.epsilon_kj_mol)
            };
            let s6 = sigma.powi(6);
            let c6 = 4.0 * eps * s6;
            let c12 = c6 * s6;
            nb_pairs.push(NbPairEntry {
                type_i: ti.id,
                type_j: tj.id,
                sigma_nm: sigma,
                epsilon_kj_mol: eps,
                c6,
                c12,
            });
        }
    }

    // Instantiate molecules in [ molecules ] order and build global topology + exclusions.
    let mut masses_amu = Vec::with_capacity(gro.n_atoms);
    let mut charges_e = Vec::with_capacity(gro.n_atoms);
    let mut atom_types = Vec::with_capacity(gro.n_atoms);
    let mut mol_ids = Vec::with_capacity(gro.n_atoms);
    let mut atom_names = Vec::with_capacity(gro.n_atoms);
    let mut res_names = Vec::with_capacity(gro.n_atoms);
    let mut res_ids = Vec::with_capacity(gro.n_atoms);

    let mut bonds: Vec<BondTerm> = Vec::new();
    let mut angles: Vec<AngleTerm> = Vec::new();
    let mut dihedrals_proper: Vec<ProperDihedralTerm> = Vec::new();
    let mut dihedrals_improper: Vec<ImproperDihedralTerm> = Vec::new();
    let mut pairs_14: Vec<Pair14Term> = Vec::new();
    let mut settles: Vec<SettleGroup> = Vec::new();
    let mut constraint_bonds: Vec<ConstraintBond> = Vec::new();

    // First compute total atoms to size excl_sets
    let mut expected_atoms = 0usize;
    for (mname, count) in &molecules_list {
        let mt = mol_types.get(mname).ok_or_else(|| {
            ParseError::new(top_file, 0, format!("Unknown moleculetype '{mname}' in [ molecules ]"))
        })?;
        expected_atoms += mt.atoms.len() * count;
    }
    if expected_atoms != gro.n_atoms {
        return Err(ParseError::new(
            top_file,
            0,
            format!(
                "Atom count mismatch: topology defines {expected_atoms} atoms but GRO file has {}",
                gro.n_atoms
            ),
        ));
    }

    let mut excl_sets: Vec<BTreeSet<u32>> = vec![BTreeSet::new(); gro.n_atoms];
    let mut atom_offset = 0usize;
    let mut mol_counter = 0i32;

    for (mname, count) in &molecules_list {
        let mt = &mol_types[mname];
        let nat = mt.atoms.len();

        // Precompute local exclusion adjacency for this moleculetype (1..nrexcl via BFS + settles + explicit exclusions)
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); nat];
        for &(i, j, _, _) in &mt.bonds {
            adj[i].push(j);
            adj[j].push(i);
        }
        for &(i, j, _) in &mt.constraints {
            adj[i].push(j);
            adj[j].push(i);
        }
        let mut settle_atoms: HashSet<usize> = HashSet::new();
        for &(ow, _, _) in &mt.settles {
            if ow + 2 >= nat {
                return Err(ParseError::new(
                    top_file,
                    0,
                    format!("SETTLE index {} out of bounds for molecule '{}'", ow + 1, mt.name),
                ));
            }
            settle_atoms.insert(ow);
            settle_atoms.insert(ow + 1);
            settle_atoms.insert(ow + 2);
            adj[ow].push(ow + 1);
            adj[ow + 1].push(ow);
            adj[ow].push(ow + 2);
            adj[ow + 2].push(ow);
            adj[ow + 1].push(ow + 2);
            adj[ow + 2].push(ow + 1);
        }

        let mut local_excl: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); nat];
        if mt.nrexcl > 0 {
            for start in 0..nat {
                let mut dist = vec![usize::MAX; nat];
                let mut q = VecDeque::new();
                dist[start] = 0;
                q.push_back(start);
                while let Some(u) = q.pop_front() {
                    if dist[u] >= mt.nrexcl {
                        continue;
                    }
                    for &v in &adj[u] {
                        if dist[v] == usize::MAX {
                            dist[v] = dist[u] + 1;
                            local_excl[start].insert(v);
                            q.push_back(v);
                        }
                    }
                }
            }
        }
        for &(a, b) in &mt.explicit_exclusions {
            local_excl[a].insert(b);
            local_excl[b].insert(a);
        }
        // Any explicit [ pairs ] entry must also be excluded from normal non-bonded interaction.
        for p in &mt.pairs {
            local_excl[p.i].insert(p.j);
            local_excl[p.j].insert(p.i);
        }

        // Pre-resolve local 1-4 pair parameters (precedence: inline > [ pairtypes ] > gen-pairs + fudgeLJ)
        let mut resolved_pairs: Vec<(usize, usize, f64, f64, f64)> = Vec::with_capacity(mt.pairs.len());
        for p in &mt.pairs {
            let ti = &atom_types_map[&mt.atoms[p.i].type_name];
            let tj = &atom_types_map[&mt.atoms[p.j].type_name];
            let key = canon_pair_key(&ti.name, &tj.name);
            let (sigma14, eps14) = if let Some(exp) = p.explicit {
                exp
            } else if let Some(&pt) = pairtypes.get(&key) {
                pt
            } else if gen_pairs {
                let (s, e) = mix_lj(comb_rule, ti.sigma_nm, ti.epsilon_kj_mol, tj.sigma_nm, tj.epsilon_kj_mol);
                (s, e * fudge_lj)
            } else {
                return Err(ParseError::new(
                    top_file,
                    0,
                    format!(
                        "No [ pairtypes ] found for 1-4 pair ({}, {}) and gen-pairs = no",
                        ti.name, tj.name
                    ),
                ));
            };
            let s6 = sigma14.powi(6);
            let c6 = 4.0 * eps14 * s6;
            let c12 = c6 * s6;
            let fqq = p.fudge_qq_override.unwrap_or(fudge_qq);
            resolved_pairs.push((p.i, p.j, c6, c12, fqq));
        }

        for _copy in 0..*count {
            let base = atom_offset;
            for a in &mt.atoms {
                let at_def = &atom_types_map[&a.type_name];
                masses_amu.push(a.mass);
                charges_e.push(a.charge);
                atom_types.push(at_def.id);
                mol_ids.push(mol_counter);
                atom_names.push(a.atom_name.clone());
                res_names.push(a.res_name.clone());
                res_ids.push(a.res_nr);
            }

            // Copy exclusions
            for i_loc in 0..nat {
                let g_i = base + i_loc;
                for &j_loc in &local_excl[i_loc] {
                    excl_sets[g_i].insert((base + j_loc) as u32);
                }
            }

            // Bonds (converting H-bonds or all-bonds to SHAKE constraints if requested by .mdp)
            for &(i, j, r0, kb) in &mt.bonds {
                let in_settle = settle_atoms.contains(&i) && settle_atoms.contains(&j);
                if in_settle {
                    continue;
                }
                let is_h = mt.atoms[i].mass < 2.5
                    || mt.atoms[j].mass < 2.5
                    || mt.atoms[i].atom_name.starts_with('H')
                    || mt.atoms[j].atom_name.starts_with('H');
                let convert_to_constraint = match mdp.constraints_mode {
                    ConstraintsMode::None => false,
                    ConstraintsMode::HBonds => is_h,
                    ConstraintsMode::AllBonds => true,
                };
                if convert_to_constraint {
                    constraint_bonds.push(ConstraintBond {
                        i: (base + i) as u32,
                        j: (base + j) as u32,
                        d0_nm: r0,
                    });
                } else {
                    bonds.push(BondTerm {
                        i: (base + i) as u32,
                        j: (base + j) as u32,
                        r0_nm: r0,
                        kb_kj_mol_nm2: kb,
                    });
                }
            }

            for &(i, j, d0) in &mt.constraints {
                constraint_bonds.push(ConstraintBond {
                    i: (base + i) as u32,
                    j: (base + j) as u32,
                    d0_nm: d0,
                });
            }

            for &(ow, d_oh, d_hh) in &mt.settles {
                settles.push(SettleGroup {
                    o: (base + ow) as u32,
                    h1: (base + ow + 1) as u32,
                    h2: (base + ow + 2) as u32,
                    d_oh_nm: d_oh,
                    d_hh_nm: d_hh,
                });
            }

            for &(i, j, k, funct, th0, kth, rub, kub) in &mt.angles {
                angles.push(AngleTerm {
                    i: (base + i) as u32,
                    j: (base + j) as u32,
                    k: (base + k) as u32,
                    funct,
                    theta0_rad: th0,
                    k_theta_kj_mol_rad2: kth,
                    r_ub_nm: rub,
                    k_ub_kj_mol_nm2: kub,
                });
            }

            for &(i, j, k, l, funct, mult, params) in &mt.dihedrals_proper {
                dihedrals_proper.push(ProperDihedralTerm {
                    i: (base + i) as u32,
                    j: (base + j) as u32,
                    k: (base + k) as u32,
                    l: (base + l) as u32,
                    funct,
                    mult,
                    params,
                });
            }

            for &(i, j, k, l, funct, mult, xi0, kxi) in &mt.dihedrals_improper {
                dihedrals_improper.push(ImproperDihedralTerm {
                    i: (base + i) as u32,
                    j: (base + j) as u32,
                    k: (base + k) as u32,
                    l: (base + l) as u32,
                    funct,
                    mult,
                    xi0_rad: xi0,
                    k_xi: kxi,
                });
            }

            for &(i, j, c6, c12, fqq) in &resolved_pairs {
                pairs_14.push(Pair14Term {
                    i: (base + i) as u32,
                    j: (base + j) as u32,
                    mode: 0, // GROMACS bare 1-4
                    c6,
                    c12,
                    fudge_qq: fqq,
                });
            }

            atom_offset += nat;
            mol_counter += 1;
        }
    }

    let mut params = mdp.params;
    params.unit_mode = UnitMode::Canonical;

    let sys = ParsedSystem {
        title: system_title,
        n_atoms: gro.n_atoms as u32,
        n_types,
        atom_type_names: atom_types_order,
        atom_names,
        res_names,
        res_ids,
        positions_nm: gro.positions_nm,
        velocities_nm_ps: gro.velocities_nm_ps,
        has_velocities: gro.has_velocities,
        masses_amu,
        charges_e,
        atom_types,
        mol_ids,
        image_flags: vec![0; gro.n_atoms * 3],
        box_h_nm: gro.box_h_nm,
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

fn parse_dihedral_params(
    sl: &SourceLine,
    toks: &[&str],
    start: usize,
    funct: u32,
) -> ParseResult<(u32, [f64; 6])> {
    let pf = |idx: usize| -> ParseResult<f64> {
        toks.get(idx)
            .ok_or_else(|| {
                ParseError::new(
                    &sl.file,
                    sl.line_no,
                    format!("Missing dihedral parameter at column {idx} for funct={funct}"),
                )
            })?
            .parse::<f64>()
            .map_err(|_| {
                ParseError::new(
                    &sl.file,
                    sl.line_no,
                    format!("Invalid float '{}' in dihedral funct={funct}", toks[idx]),
                )
            })
    };
    match funct {
        1 | 4 | 9 => {
            let phi_s_rad = pf(start)? * DEG_TO_RAD;
            let k_phi = pf(start + 1)?;
            let mult: u32 = toks
                .get(start + 2)
                .ok_or_else(|| {
                    ParseError::new(
                        &sl.file,
                        sl.line_no,
                        format!("Missing multiplicity in dihedral funct={funct}"),
                    )
                })?
                .parse()
                .map_err(|_| {
                    ParseError::new(
                        &sl.file,
                        sl.line_no,
                        format!("Invalid multiplicity '{}'", toks[start + 2]),
                    )
                })?;
            Ok((mult, [phi_s_rad, k_phi, 0.0, 0.0, 0.0, 0.0]))
        }
        2 => {
            let xi0_rad = pf(start)? * DEG_TO_RAD;
            let k_xi = pf(start + 1)?;
            Ok((0, [xi0_rad, k_xi, 0.0, 0.0, 0.0, 0.0]))
        }
        3 => {
            let mut c = [0.0f64; 6];
            for (k, slot) in c.iter_mut().enumerate() {
                *slot = pf(start + k)?;
            }
            Ok((0, c))
        }
        other => Err(ParseError::new(
            &sl.file,
            sl.line_no,
            format!("Unsupported dihedral funct={other} (supported: 1, 2, 3, 4, 9)"),
        )),
    }
}
