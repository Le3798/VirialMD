//! Radial Distribution Function `g(r)` and running coordination number matching
//! `MDAnalysis.analysis.rdf.InterRDF` (exact spherical-shell volume & NPT average volume).

use std::collections::HashSet;
use std::f64::consts::PI;

use serde::Serialize;

use crate::box_mic::BoxH;

#[derive(Debug, Clone, Serialize)]
pub struct RdfResult {
    pub r_min_nm: f64,
    pub r_max_nm: f64,
    pub n_bins: usize,
    pub bin_edges_nm: Vec<f64>,
    pub bin_centers_nm: Vec<f64>,
    pub g_r: Vec<f64>,
    pub coord_number: Vec<f64>,
    pub raw_counts: Vec<u64>,
    pub avg_volume_nm3: f64,
    pub n_frames: usize,
    pub n_pairs_per_frame: usize,
}

/// Computes `g(r)` using exact spherical-shell volumes `V_shell(k) = (4/3) * pi * (r_hi^3 - r_lo^3)`
/// and running coordination number `N_coord(r_hi) = cum_count / (n_frames * |A|)`.
///
/// Normalization matches `MDAnalysis 2.9.0` `InterRDF`:
///   `g(r_k) = count_k / (n_frames * n_pairs * V_shell(k) / V_avg)`
/// where `V_avg = (1 / n_frames) * sum_f V_f` (using per-frame NPT volume `det(H_f)`).
pub fn compute_rdf(
    n_frames: usize,
    n_atoms: usize,
    positions_nm: &[f64],
    boxes_h9: &[f64],
    sel_a: &[u32],
    sel_b: &[u32],
    r_min_nm: f64,
    r_max_nm: f64,
    n_bins: usize,
    exclude_self: bool,
) -> Result<RdfResult, String> {
    if n_frames == 0 {
        return Err("compute_rdf requires at least 1 frame".to_string());
    }
    if n_bins == 0 || !(r_max_nm > r_min_nm && r_min_nm >= 0.0) {
        return Err(format!(
            "Invalid RDF range [{}, {}] with n_bins={}",
            r_min_nm, r_max_nm, n_bins
        ));
    }
    if positions_nm.len() != n_frames * n_atoms * 3 {
        return Err("positions_nm length mismatch".to_string());
    }
    if boxes_h9.len() != n_frames * 9 {
        return Err("boxes_h9 length mismatch".to_string());
    }
    if sel_a.is_empty() || sel_b.is_empty() {
        return Err("RDF selection groups must be non-empty".to_string());
    }
    for &idx in sel_a.iter().chain(sel_b.iter()) {
        if (idx as usize) >= n_atoms {
            return Err(format!("Atom index {} out of range (n_atoms={})", idx, n_atoms));
        }
    }

    let set_a: HashSet<u32> = sel_a.iter().copied().collect();
    let overlap = if exclude_self {
        sel_b.iter().filter(|id| set_a.contains(id)).count()
    } else {
        0
    };
    let n_pairs = sel_a.len() * sel_b.len() - overlap;
    if n_pairs == 0 {
        return Err("No valid pairs in RDF selection".to_string());
    }

    let dr = (r_max_nm - r_min_nm) / (n_bins as f64);
    let inv_dr = 1.0 / dr;
    let r_min2 = r_min_nm * r_min_nm;
    let r_max2 = r_max_nm * r_max_nm;

    let mut counts = vec![0_u64; n_bins];
    let mut vol_sum = 0.0_f64;

    let stride = n_atoms * 3;
    for f in 0..n_frames {
        let box_h = BoxH::from_col_major(&boxes_h9[f * 9..(f + 1) * 9])?;
        vol_sum += box_h.volume;
        let frame_pos = &positions_nm[f * stride..(f + 1) * stride];

        for &ia_u32 in sel_a {
            let ia = ia_u32 as usize;
            let ax = frame_pos[ia * 3];
            let ay = frame_pos[ia * 3 + 1];
            let az = frame_pos[ia * 3 + 2];

            for &ib_u32 in sel_b {
                if exclude_self && ia_u32 == ib_u32 {
                    continue;
                }
                let ib = ib_u32 as usize;
                let dx = frame_pos[ib * 3] - ax;
                let dy = frame_pos[ib * 3 + 1] - ay;
                let dz = frame_pos[ib * 3 + 2] - az;
                let d = box_h.mic(dx, dy, dz);
                let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                if r2 < r_min2 || r2 > r_max2 {
                    continue;
                }
                let r = r2.sqrt();
                if r < r_min_nm || r > r_max_nm {
                    continue;
                }
                let mut bin = ((r - r_min_nm) * inv_dr).floor() as isize;
                // Match numpy.histogram rightmost edge inclusion (r == r_max -> last bin)
                if bin == n_bins as isize && (r - r_max_nm).abs() <= 1e-12 {
                    bin = (n_bins - 1) as isize;
                }
                if bin >= 0 && (bin as usize) < n_bins {
                    counts[bin as usize] += 1;
                }
            }
        }
    }

    let avg_volume_nm3 = vol_sum / (n_frames as f64);
    let mut bin_edges_nm = Vec::with_capacity(n_bins + 1);
    for k in 0..=n_bins {
        bin_edges_nm.push(r_min_nm + (k as f64) * dr);
    }
    let mut bin_centers_nm = Vec::with_capacity(n_bins);
    let mut g_r = Vec::with_capacity(n_bins);
    let mut coord_number = Vec::with_capacity(n_bins);

    let norm_prefactor = (n_frames as f64) * (n_pairs as f64) / avg_volume_nm3;
    let coord_denom = (n_frames as f64) * (sel_a.len() as f64);
    let mut cum_count = 0_u64;

    for k in 0..n_bins {
        let r_lo = bin_edges_nm[k];
        let r_hi = bin_edges_nm[k + 1];
        bin_centers_nm.push(0.5 * (r_lo + r_hi));
        // Exact spherical-shell volume: (4/3) * pi * (r_hi^3 - r_lo^3)
        let v_shell = (4.0 / 3.0) * PI * (r_hi * r_hi * r_hi - r_lo * r_lo * r_lo);
        let c = counts[k];
        g_r.push(if v_shell > 0.0 {
            (c as f64) / (norm_prefactor * v_shell)
        } else {
            0.0
        });
        cum_count += c;
        coord_number.push((cum_count as f64) / coord_denom);
    }

    Ok(RdfResult {
        r_min_nm,
        r_max_nm,
        n_bins,
        bin_edges_nm,
        bin_centers_nm,
        g_r,
        coord_number,
        raw_counts: counts,
        avg_volume_nm3,
        n_frames,
        n_pairs_per_frame: n_pairs,
    })
}
