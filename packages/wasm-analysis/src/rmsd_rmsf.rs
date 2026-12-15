//! Unweighted Kabsch / Horn (1987) quaternion optimal rigid-body superposition,
//! RMSD, and RMSF around the **time-averaged aligned coordinates** `<r_i>`
//! (matching `MDAnalysis.analysis.rms.RMSD` & `MDAnalysis.analysis.rms.RMSF`).

use std::collections::BTreeMap;

use serde::Serialize;

use crate::box_mic::unwrap_trajectory;

#[derive(Debug, Clone, Serialize)]
pub struct ResidueRmsfEntry {
    pub res_id: i32,
    pub mean_rmsf_nm: f64,
    pub max_rmsf_nm: f64,
    pub atom_count: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct RmsdRmsfResult {
    pub rmsd_nm: Vec<f64>,
    pub rmsf_atom_nm: Vec<f64>,
    pub residue_rmsf: Vec<ResidueRmsfEntry>,
    pub mean_aligned_coords_nm: Vec<f64>,
    pub n_frames: usize,
    pub n_selected: usize,
}

/// Computes the symmetric 4x4 eigendecomposition via Jacobi rotations (exact to ~1e-15).
/// Returns `(eigenvalues, eigenvectors)` where `eigenvectors[col]` is the `col`-th eigenvector.
fn jacobi_eigen_4x4(mut a: [[f64; 4]; 4]) -> ([f64; 4], [[f64; 4]; 4]) {
    let mut v = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];

    for _sweep in 0..64 {
        let mut max_off = 0.0_f64;
        for p in 0..4 {
            for q in (p + 1)..4 {
                max_off = max_off.max(a[p][q].abs());
            }
        }
        if max_off < 1e-15 {
            break;
        }
        for p in 0..4 {
            for q in (p + 1)..4 {
                let apq = a[p][q];
                if apq.abs() < 1e-16 {
                    continue;
                }
                let app = a[p][p];
                let aqq = a[q][q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                a[p][p] = app - t * apq;
                a[q][q] = aqq + t * apq;
                a[p][q] = 0.0;
                a[q][p] = 0.0;

                for r in 0..4 {
                    if r == p || r == q {
                        continue;
                    }
                    let arp = a[r][p];
                    let arq = a[r][q];
                    a[r][p] = c * arp - s * arq;
                    a[p][r] = a[r][p];
                    a[r][q] = s * arp + c * arq;
                    a[q][r] = a[r][q];
                }
                for r in 0..4 {
                    let vrp = v[r][p];
                    let vrq = v[r][q];
                    v[r][p] = c * vrp - s * vrq;
                    v[r][q] = s * vrp + c * vrq;
                }
            }
        }
    }

    let evals = [a[0][0], a[1][1], a[2][2], a[3][3]];
    let mut evecs = [[0.0_f64; 4]; 4];
    for col in 0..4 {
        for row in 0..4 {
            evecs[col][row] = v[row][col];
        }
    }
    (evals, evecs)
}

/// Horn (1987) optimal proper rotation matrix `R` (`det(R) = +1`) aligning centered mobile
/// coordinates `mob` onto centered reference coordinates `ref_c`: `mob_aligned = R * mob`.
pub fn horn_optimal_rotation(mob: &[[f64; 3]], ref_c: &[[f64; 3]]) -> [[f64; 3]; 3] {
    let mut s = [[0.0_f64; 3]; 3];
    for (p, q) in mob.iter().zip(ref_c.iter()) {
        for i in 0..3 {
            for j in 0..3 {
                s[i][j] += p[i] * q[j];
            }
        }
    }

    let sxx = s[0][0];
    let sxy = s[0][1];
    let sxz = s[0][2];
    let syx = s[1][0];
    let syy = s[1][1];
    let syz = s[1][2];
    let szx = s[2][0];
    let szy = s[2][1];
    let szz = s[2][2];

    let n_mat = [
        [sxx + syy + szz, syz - szy, szx - sxz, sxy - syx],
        [syz - szy, sxx - syy - szz, sxy + syx, szx + sxz],
        [szx - sxz, sxy + syx, -sxx + syy - szz, syz + szy],
        [sxy - syx, szx + sxz, syz + szy, -sxx - syy + szz],
    ];

    let (evals, evecs) = jacobi_eigen_4x4(n_mat);
    let mut best_col = 0;
    for c in 1..4 {
        if evals[c] > evals[best_col] {
            best_col = c;
        }
    }
    let q = evecs[best_col];
    let norm = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    let (q0, q1, q2, q3) = if norm > 0.0 {
        (q[0] / norm, q[1] / norm, q[2] / norm, q[3] / norm)
    } else {
        (1.0, 0.0, 0.0, 0.0)
    };

    [
        [
            1.0 - 2.0 * (q2 * q2 + q3 * q3),
            2.0 * (q1 * q2 - q0 * q3),
            2.0 * (q1 * q3 + q0 * q2),
        ],
        [
            2.0 * (q1 * q2 + q0 * q3),
            1.0 - 2.0 * (q1 * q1 + q3 * q3),
            2.0 * (q2 * q3 - q0 * q1),
        ],
        [
            2.0 * (q1 * q3 - q0 * q2),
            2.0 * (q2 * q3 + q0 * q1),
            1.0 - 2.0 * (q1 * q1 + q2 * q2),
        ],
    ]
}

#[inline]
fn mat3_mul_vec(r: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        r[0][0] * v[0] + r[0][1] * v[1] + r[0][2] * v[2],
        r[1][0] * v[0] + r[1][1] * v[1] + r[1][2] * v[2],
        r[2][0] * v[0] + r[2][1] * v[1] + r[2][2] * v[2],
    ]
}

/// Computes unweighted Kabsch/Horn superposed RMSD (relative to `ref_frame` or explicit `ref_coords`)
/// and unweighted RMSF around the **time-averaged aligned coordinates** `<r_i>`.
#[allow(clippy::too_many_arguments)]
pub fn compute_rmsd_rmsf(
    n_frames: usize,
    n_atoms: usize,
    positions_nm: &[f64],
    boxes_h9: &[f64],
    image_flags: Option<&[i32]>,
    already_unwrapped: bool,
    sel_indices: &[u32],
    ref_frame: usize,
    res_ids_for_sel: Option<&[i32]>,
) -> Result<RmsdRmsfResult, String> {
    if n_frames == 0 {
        return Err("compute_rmsd_rmsf requires at least 1 frame".to_string());
    }
    if sel_indices.is_empty() {
        return Err("compute_rmsd_rmsf requires at least 1 selected atom".to_string());
    }
    if ref_frame >= n_frames {
        return Err(format!(
            "ref_frame {} out of range (n_frames={})",
            ref_frame, n_frames
        ));
    }
    for &idx in sel_indices {
        if (idx as usize) >= n_atoms {
            return Err(format!("Atom index {} out of range (n_atoms={})", idx, n_atoms));
        }
    }
    if let Some(rids) = res_ids_for_sel {
        if rids.len() != sel_indices.len() {
            return Err("res_ids_for_sel length must match sel_indices".to_string());
        }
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

    let n_sel = sel_indices.len();
    let stride = n_atoms * 3;

    // Extract reference coordinates & center
    let mut ref_raw = vec![[0.0_f64; 3]; n_sel];
    let mut ref_com = [0.0_f64; 3];
    let ref_off = ref_frame * stride;
    for (k, &idx_u32) in sel_indices.iter().enumerate() {
        let p = ref_off + (idx_u32 as usize) * 3;
        ref_raw[k] = [coords[p], coords[p + 1], coords[p + 2]];
        ref_com[0] += ref_raw[k][0];
        ref_com[1] += ref_raw[k][1];
        ref_com[2] += ref_raw[k][2];
    }
    let inv_n_sel = 1.0 / (n_sel as f64);
    ref_com[0] *= inv_n_sel;
    ref_com[1] *= inv_n_sel;
    ref_com[2] *= inv_n_sel;

    let mut ref_centered = vec![[0.0_f64; 3]; n_sel];
    for k in 0..n_sel {
        ref_centered[k] = [
            ref_raw[k][0] - ref_com[0],
            ref_raw[k][1] - ref_com[1],
            ref_raw[k][2] - ref_com[2],
        ];
    }

    let mut rmsd_nm = Vec::with_capacity(n_frames);
    let mut aligned_frames = vec![[0.0_f64; 3]; n_frames * n_sel];
    let mut mean_aligned = vec![[0.0_f64; 3]; n_sel];
    let mut mob_centered = vec![[0.0_f64; 3]; n_sel];

    for f in 0..n_frames {
        let f_off = f * stride;
        let mut mob_com = [0.0_f64; 3];
        for (k, &idx_u32) in sel_indices.iter().enumerate() {
            let p = f_off + (idx_u32 as usize) * 3;
            let xyz = [coords[p], coords[p + 1], coords[p + 2]];
            mob_centered[k] = xyz;
            mob_com[0] += xyz[0];
            mob_com[1] += xyz[1];
            mob_com[2] += xyz[2];
        }
        mob_com[0] *= inv_n_sel;
        mob_com[1] *= inv_n_sel;
        mob_com[2] *= inv_n_sel;
        for k in 0..n_sel {
            mob_centered[k][0] -= mob_com[0];
            mob_centered[k][1] -= mob_com[1];
            mob_centered[k][2] -= mob_com[2];
        }

        let rot = horn_optimal_rotation(&mob_centered, &ref_centered);

        let mut ssd = 0.0_f64;
        for k in 0..n_sel {
            let r_rot = mat3_mul_vec(&rot, mob_centered[k]);
            let dx = r_rot[0] - ref_centered[k][0];
            let dy = r_rot[1] - ref_centered[k][1];
            let dz = r_rot[2] - ref_centered[k][2];
            ssd += dx * dx + dy * dy + dz * dz;

            let aligned = [
                r_rot[0] + ref_com[0],
                r_rot[1] + ref_com[1],
                r_rot[2] + ref_com[2],
            ];
            aligned_frames[f * n_sel + k] = aligned;
            mean_aligned[k][0] += aligned[0];
            mean_aligned[k][1] += aligned[1];
            mean_aligned[k][2] += aligned[2];
        }
        rmsd_nm.push((ssd * inv_n_sel).sqrt());
    }

    let inv_n_frames = 1.0 / (n_frames as f64);
    let mut mean_aligned_flat = Vec::with_capacity(n_sel * 3);
    for k in 0..n_sel {
        mean_aligned[k][0] *= inv_n_frames;
        mean_aligned[k][1] *= inv_n_frames;
        mean_aligned[k][2] *= inv_n_frames;
        mean_aligned_flat.push(mean_aligned[k][0]);
        mean_aligned_flat.push(mean_aligned[k][1]);
        mean_aligned_flat.push(mean_aligned[k][2]);
    }

    // RMSF around time-averaged aligned coordinates <r_i> (NEVER frame 0!)
    let mut rmsf_atom_nm = vec![0.0_f64; n_sel];
    for f in 0..n_frames {
        let base = f * n_sel;
        for k in 0..n_sel {
            let a = aligned_frames[base + k];
            let m = mean_aligned[k];
            let dx = a[0] - m[0];
            let dy = a[1] - m[1];
            let dz = a[2] - m[2];
            rmsf_atom_nm[k] += dx * dx + dy * dy + dz * dz;
        }
    }
    for k in 0..n_sel {
        rmsf_atom_nm[k] = (rmsf_atom_nm[k] * inv_n_frames).sqrt();
    }

    let mut residue_rmsf = Vec::new();
    if let Some(rids) = res_ids_for_sel {
        let mut by_res: BTreeMap<i32, Vec<f64>> = BTreeMap::new();
        for (&rid, &val) in rids.iter().zip(rmsf_atom_nm.iter()) {
            by_res.entry(rid).or_default().push(val);
        }
        for (res_id, vals) in by_res {
            let mean_val = vals.iter().sum::<f64>() / (vals.len() as f64);
            let max_val = vals.iter().copied().fold(0.0_f64, f64::max);
            residue_rmsf.push(ResidueRmsfEntry {
                res_id,
                mean_rmsf_nm: mean_val,
                max_rmsf_nm: max_val,
                atom_count: vals.len(),
            });
        }
    }

    Ok(RmsdRmsfResult {
        rmsd_nm,
        rmsf_atom_nm,
        residue_rmsf,
        mean_aligned_coords_nm: mean_aligned_flat,
        n_frames,
        n_selected: n_sel,
    })
}
