//! Shrake-Rupley (1973) Solvent Accessible Surface Area (SASA) using Golden-Spiral
//! Fibonacci sphere quadrature (default probe `0.14 nm`, default `1200` sphere points/atom).

use std::f64::consts::PI;

use serde::Serialize;

use crate::box_mic::BoxH;

#[derive(Debug, Clone, Serialize)]
pub struct SasaResult {
    pub total_sasa_nm2: Vec<f64>,
    pub mean_total_sasa_nm2: f64,
    pub per_atom_mean_sasa_nm2: Vec<f64>,
    pub probe_radius_nm: f64,
    pub n_sphere_points: usize,
    pub n_frames: usize,
    pub n_selected: usize,
}

/// Generates `n_points` uniformly distributed unit vectors on the sphere via the Golden-Spiral Fibonacci lattice.
fn generate_fibonacci_sphere(n_points: usize) -> Vec<[f64; 3]> {
    let mut pts = Vec::with_capacity(n_points);
    let golden_angle = PI * (3.0 - 5.0_f64.sqrt());
    let inv_n = 1.0 / (n_points as f64);
    for k in 0..n_points {
        let z = 1.0 - (2.0 * (k as f64) + 1.0) * inv_n;
        let rho = (1.0 - z * z).max(0.0).sqrt();
        let phi = golden_angle * (k as f64);
        pts.push([rho * phi.cos(), rho * phi.sin(), z]);
    }
    pts
}

/// Computes Shrake-Rupley SASA for `sel_indices` (occluded by all atoms in `sel_indices`)
/// across all frames in `nm^2`.
#[allow(clippy::too_many_arguments)]
pub fn compute_sasa(
    n_frames: usize,
    n_atoms: usize,
    positions_nm: &[f64],
    boxes_h9: Option<&[f64]>,
    vdw_radii_nm: &[f64],
    sel_indices: &[u32],
    probe_radius_nm: f64,
    n_sphere_points: usize,
) -> Result<SasaResult, String> {
    if n_frames == 0 {
        return Err("compute_sasa requires at least 1 frame".to_string());
    }
    if positions_nm.len() != n_frames * n_atoms * 3 {
        return Err("positions_nm length mismatch".to_string());
    }
    if vdw_radii_nm.len() != n_atoms {
        return Err("vdw_radii_nm length must equal n_atoms".to_string());
    }
    if sel_indices.is_empty() {
        return Err("compute_sasa requires at least 1 selected atom".to_string());
    }
    if n_sphere_points < 32 {
        return Err("n_sphere_points must be >= 32".to_string());
    }
    if probe_radius_nm < 0.0 {
        return Err("probe_radius_nm must be >= 0".to_string());
    }
    if let Some(bh) = boxes_h9 {
        if bh.len() != n_frames * 9 {
            return Err("boxes_h9 length mismatch".to_string());
        }
    }

    let n_sel = sel_indices.len();
    let mut eff_r = Vec::with_capacity(n_sel);
    for &idx_u32 in sel_indices {
        let idx = idx_u32 as usize;
        if idx >= n_atoms {
            return Err(format!("Atom index {} out of range", idx));
        }
        let rv = vdw_radii_nm[idx];
        eff_r.push(if rv > 0.0 { rv + probe_radius_nm } else { 0.0 });
    }

    let sphere_pts = generate_fibonacci_sphere(n_sphere_points);
    let inv_pts = 1.0 / (n_sphere_points as f64);
    let stride = n_atoms * 3;

    let mut total_sasa_nm2 = Vec::with_capacity(n_frames);
    let mut per_atom_accum = vec![0.0_f64; n_sel];
    let mut neighbors: Vec<([f64; 3], f64)> = Vec::new();

    for f in 0..n_frames {
        let box_h = match boxes_h9 {
            Some(bh) => Some(BoxH::from_col_major(&bh[f * 9..(f + 1) * 9])?),
            None => None,
        };
        let frame_pos = &positions_nm[f * stride..(f + 1) * stride];
        let mut frame_total = 0.0_f64;

        for si in 0..n_sel {
            let ri = eff_r[si];
            if ri <= 0.0 {
                continue;
            }
            let ai = sel_indices[si] as usize;
            let xi = frame_pos[ai * 3];
            let yi = frame_pos[ai * 3 + 1];
            let zi = frame_pos[ai * 3 + 2];

            neighbors.clear();
            let mut completely_buried = false;
            for sj in 0..n_sel {
                if sj == si {
                    continue;
                }
                let rj = eff_r[sj];
                if rj <= 0.0 {
                    continue;
                }
                let aj = sel_indices[sj] as usize;
                let dx = frame_pos[aj * 3] - xi;
                let dy = frame_pos[aj * 3 + 1] - yi;
                let dz = frame_pos[aj * 3 + 2] - zi;
                let rel = match &box_h {
                    Some(bh) => bh.mic(dx, dy, dz),
                    None => [dx, dy, dz],
                };
                let d2 = rel[0] * rel[0] + rel[1] * rel[1] + rel[2] * rel[2];
                let r_sum = ri + rj;
                if d2 < r_sum * r_sum {
                    // Check if sphere i is completely engulfed inside sphere j
                    if rj > ri {
                        let diff = rj - ri;
                        if d2 <= diff * diff {
                            completely_buried = true;
                            break;
                        }
                    }
                    neighbors.push((rel, rj * rj));
                }
            }

            if completely_buried {
                continue;
            }

            let area = if neighbors.is_empty() {
                4.0 * PI * ri * ri
            } else {
                // Sort neighbors by largest rj^2 first for quick early-exit occlusion
                neighbors.sort_by(|a, b| b.1.total_cmp(&a.1));
                let mut exposed = 0usize;
                for u in &sphere_pts {
                    let px = ri * u[0];
                    let py = ri * u[1];
                    let pz = ri * u[2];
                    let mut buried = false;
                    for &(nrel, rj2) in &neighbors {
                        let ex = px - nrel[0];
                        let ey = py - nrel[1];
                        let ez = pz - nrel[2];
                        if ex * ex + ey * ey + ez * ez < rj2 {
                            buried = true;
                            break;
                        }
                    }
                    if !buried {
                        exposed += 1;
                    }
                }
                4.0 * PI * ri * ri * (exposed as f64) * inv_pts
            };

            per_atom_accum[si] += area;
            frame_total += area;
        }
        total_sasa_nm2.push(frame_total);
    }

    let inv_f = 1.0 / (n_frames as f64);
    for v in &mut per_atom_accum {
        *v *= inv_f;
    }
    let mean_total_sasa_nm2 = total_sasa_nm2.iter().sum::<f64>() * inv_f;

    Ok(SasaResult {
        total_sasa_nm2,
        mean_total_sasa_nm2,
        per_atom_mean_sasa_nm2: per_atom_accum,
        probe_radius_nm,
        n_sphere_points,
        n_frames,
        n_selected: n_sel,
    })
}
