//! Geometric Hydrogen-Bond Analysis matching `MDAnalysis.analysis.hydrogenbonds.HBondAnalysis`:
//!   - Donor–acceptor MIC distance `d(D, A) <= da_cutoff_nm` (default `0.30 nm = 3.0 Å`)
//!   - Angle `angle(D-H-A) >= dha_angle_deg` (default `150.0°`) evaluated at vertex H via MIC vectors.

use serde::Serialize;

use crate::box_mic::BoxH;

#[derive(Debug, Clone, Serialize)]
pub struct HBondResult {
    pub counts_per_frame: Vec<u32>,
    pub mean_count: f64,
    pub std_count: f64,
    pub total_hbonds: u64,
    pub n_frames: usize,
    pub da_cutoff_nm: f64,
    pub dha_angle_deg: f64,
}

/// Computes geometric H-bond counts per frame.
/// `donor_h_pairs` is a flat array `[d0, h0, d1, h1, ...]` of covalent donor–hydrogen atom index pairs.
/// `acceptors` is a list of acceptor atom indices.
#[allow(clippy::too_many_arguments)]
pub fn compute_hbonds(
    n_frames: usize,
    n_atoms: usize,
    positions_nm: &[f64],
    boxes_h9: &[f64],
    donor_h_pairs: &[u32],
    acceptors: &[u32],
    da_cutoff_nm: f64,
    dha_angle_deg: f64,
) -> Result<HBondResult, String> {
    if n_frames == 0 {
        return Err("compute_hbonds requires at least 1 frame".to_string());
    }
    if donor_h_pairs.len() % 2 != 0 {
        return Err("donor_h_pairs must have even length [d0, h0, d1, h1, ...]".to_string());
    }
    if positions_nm.len() != n_frames * n_atoms * 3 {
        return Err("positions_nm length mismatch".to_string());
    }
    if boxes_h9.len() != n_frames * 9 {
        return Err("boxes_h9 length mismatch".to_string());
    }
    if !(da_cutoff_nm > 0.0 && dha_angle_deg >= 0.0 && dha_angle_deg <= 180.0) {
        return Err("Invalid H-bond cutoff parameters".to_string());
    }

    let n_dh = donor_h_pairs.len() / 2;
    for k in 0..n_dh {
        if (donor_h_pairs[2 * k] as usize) >= n_atoms || (donor_h_pairs[2 * k + 1] as usize) >= n_atoms {
            return Err("Donor/hydrogen atom index out of range".to_string());
        }
    }
    for &a in acceptors {
        if (a as usize) >= n_atoms {
            return Err(format!("Acceptor atom index {} out of range", a));
        }
    }

    let da_cut2 = da_cutoff_nm * da_cutoff_nm;
    let cos_thresh = dha_angle_deg.to_radians().cos();
    let stride = n_atoms * 3;
    let mut counts_per_frame = Vec::with_capacity(n_frames);
    let mut total_hbonds = 0_u64;

    for f in 0..n_frames {
        let box_h = BoxH::from_col_major(&boxes_h9[f * 9..(f + 1) * 9])?;
        let frame_pos = &positions_nm[f * stride..(f + 1) * stride];
        let mut frame_count = 0_u32;

        for k in 0..n_dh {
            let d_idx = donor_h_pairs[2 * k] as usize;
            let h_idx = donor_h_pairs[2 * k + 1] as usize;
            let dx_p = frame_pos[d_idx * 3];
            let dy_p = frame_pos[d_idx * 3 + 1];
            let dz_p = frame_pos[d_idx * 3 + 2];

            let hx_p = frame_pos[h_idx * 3];
            let hy_p = frame_pos[h_idx * 3 + 1];
            let hz_p = frame_pos[h_idx * 3 + 2];

            // Vector H -> D under MIC
            let hd = box_h.mic(dx_p - hx_p, dy_p - hy_p, dz_p - hz_p);
            let hd_norm = (hd[0] * hd[0] + hd[1] * hd[1] + hd[2] * hd[2]).sqrt();
            if hd_norm <= 1e-12 {
                continue;
            }
            let inv_hd = 1.0 / hd_norm;

            for &a_u32 in acceptors {
                let a_idx = a_u32 as usize;
                if a_idx == d_idx || a_idx == h_idx {
                    continue;
                }
                let ax_p = frame_pos[a_idx * 3];
                let ay_p = frame_pos[a_idx * 3 + 1];
                let az_p = frame_pos[a_idx * 3 + 2];

                // Donor-acceptor MIC distance
                let da = box_h.mic(ax_p - dx_p, ay_p - dy_p, az_p - dz_p);
                let da2 = da[0] * da[0] + da[1] * da[1] + da[2] * da[2];
                if da2 > da_cut2 {
                    continue;
                }

                // Vector H -> A under MIC (consistent with D-H and D-A)
                let ha = box_h.mic(ax_p - hx_p, ay_p - hy_p, az_p - hz_p);
                let ha_norm = (ha[0] * ha[0] + ha[1] * ha[1] + ha[2] * ha[2]).sqrt();
                if ha_norm <= 1e-12 {
                    continue;
                }
                // Angle D-H-A >= dha_angle_deg <=> cos(angle) <= cos(dha_angle_deg)
                let cos_ang =
                    ((hd[0] * ha[0] + hd[1] * ha[1] + hd[2] * ha[2]) * inv_hd / ha_norm).clamp(-1.0, 1.0);
                if cos_ang <= cos_thresh {
                    frame_count += 1;
                }
            }
        }
        counts_per_frame.push(frame_count);
        total_hbonds += frame_count as u64;
    }

    let mean_count = (total_hbonds as f64) / (n_frames as f64);
    let var = counts_per_frame
        .iter()
        .map(|&c| {
            let d = (c as f64) - mean_count;
            d * d
        })
        .sum::<f64>()
        / (n_frames as f64);

    Ok(HBondResult {
        counts_per_frame,
        mean_count,
        std_count: var.sqrt(),
        total_hbonds,
        n_frames,
        da_cutoff_nm,
        dha_angle_deg,
    })
}
