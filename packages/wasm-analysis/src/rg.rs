//! Mass-weighted Radius of Gyration (`R_g`) matching `MDAnalysis.AtomGroup.radius_of_gyration()`.

use serde::Serialize;

use crate::box_mic::unwrap_trajectory;

#[derive(Debug, Clone, Serialize)]
pub struct RgResult {
    pub rg_nm: Vec<f64>,
    pub mean_rg_nm: f64,
    pub std_rg_nm: f64,
    pub n_frames: usize,
    pub n_selected: usize,
}

#[allow(clippy::too_many_arguments)]
pub fn compute_rg(
    n_frames: usize,
    n_atoms: usize,
    positions_nm: &[f64],
    boxes_h9: &[f64],
    image_flags: Option<&[i32]>,
    already_unwrapped: bool,
    masses_amu: &[f64],
    sel_indices: &[u32],
) -> Result<RgResult, String> {
    if n_frames == 0 {
        return Err("compute_rg requires at least 1 frame".to_string());
    }
    if masses_amu.len() != n_atoms {
        return Err("masses_amu length must equal n_atoms".to_string());
    }
    if sel_indices.is_empty() {
        return Err("compute_rg requires at least 1 selected atom".to_string());
    }

    let mut total_mass = 0.0_f64;
    for &idx_u32 in sel_indices {
        let idx = idx_u32 as usize;
        if idx >= n_atoms {
            return Err(format!("Atom index {} out of range (n_atoms={})", idx, n_atoms));
        }
        total_mass += masses_amu[idx];
    }
    if !(total_mass > 0.0) {
        return Err("Selected atoms have zero total mass".to_string());
    }

    let unwrapped_owned: Vec<f64>;
    let coords: &[f64] = if already_unwrapped {
        if positions_nm.len() != n_frames * n_atoms * 3 {
            return Err("positions_nm length mismatch".to_string());
        }
        positions_nm
    } else {
        unwrapped_owned = unwrap_trajectory(n_frames, n_atoms, positions_nm, boxes_h9, image_flags)?;
        &unwrapped_owned
    };

    let inv_m = 1.0 / total_mass;
    let stride = n_atoms * 3;
    let mut rg_nm = Vec::with_capacity(n_frames);

    for f in 0..n_frames {
        let f_off = f * stride;
        let mut com = [0.0_f64; 3];
        for &idx_u32 in sel_indices {
            let idx = idx_u32 as usize;
            let m = masses_amu[idx];
            let p = f_off + idx * 3;
            com[0] += m * coords[p];
            com[1] += m * coords[p + 1];
            com[2] += m * coords[p + 2];
        }
        com[0] *= inv_m;
        com[1] *= inv_m;
        com[2] *= inv_m;

        let mut mr2 = 0.0_f64;
        for &idx_u32 in sel_indices {
            let idx = idx_u32 as usize;
            let m = masses_amu[idx];
            let p = f_off + idx * 3;
            let dx = coords[p] - com[0];
            let dy = coords[p + 1] - com[1];
            let dz = coords[p + 2] - com[2];
            mr2 += m * (dx * dx + dy * dy + dz * dz);
        }
        rg_nm.push((mr2 * inv_m).sqrt());
    }

    let mean_rg_nm = rg_nm.iter().sum::<f64>() / (n_frames as f64);
    let var = rg_nm
        .iter()
        .map(|&v| {
            let d = v - mean_rg_nm;
            d * d
        })
        .sum::<f64>()
        / (n_frames as f64);

    Ok(RgResult {
        rg_nm,
        mean_rg_nm,
        std_rg_nm: var.sqrt(),
        n_frames,
        n_selected: sel_indices.len(),
    })
}
