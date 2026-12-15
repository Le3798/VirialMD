//! Upper-triangular column-major 3x3 box geometry `H = [a, b, c]`,
//! exact orthorhombic & reduced-triclinic Wigner-Seitz minimum-image convention (MIC),
//! and mandatory PBC trajectory unwrapping.

/// Column-major 3x3 box matrix `H = [ax, ay, az, bx, by, bz, cx, cy, cz]` in nm.
#[derive(Debug, Clone, Copy)]
pub struct BoxH {
    pub a: [f64; 3],
    pub b: [f64; 3],
    pub c: [f64; 3],
    pub h_inv: [[f64; 3]; 3],
    pub volume: f64,
    pub is_triclinic: bool,
    pub ws_r2_bound: f64,
}

impl BoxH {
    /// Constructs `BoxH` from column-major 9-element array `[ax, ay, az, bx, by, bz, cx, cy, cz]`.
    pub fn from_col_major(h9: &[f64]) -> Result<Self, String> {
        if h9.len() < 9 {
            return Err("box_h_9 requires 9 elements".to_string());
        }
        let a = [h9[0], h9[1], h9[2]];
        let b = [h9[3], h9[4], h9[5]];
        let c = [h9[6], h9[7], h9[8]];

        // General 3x3 determinant & inverse (supports both upper-triangular and general H)
        let det = a[0] * (b[1] * c[2] - b[2] * c[1])
            - b[0] * (a[1] * c[2] - a[2] * c[1])
            + c[0] * (a[1] * b[2] - a[2] * b[1]);
        if !(det.is_finite() && det > 0.0) {
            return Err(format!("Invalid box volume det(H) = {}", det));
        }

        let inv_det = 1.0 / det;
        // Columns of H are a, b, c; row i of H is [a[i], b[i], c[i]]
        // H^-1 = adj(H) / det
        let h_inv = [
            [
                (b[1] * c[2] - b[2] * c[1]) * inv_det,
                (c[0] * b[2] - b[0] * c[2]) * inv_det,
                (b[0] * c[1] - c[0] * b[1]) * inv_det,
            ],
            [
                (a[2] * c[1] - a[1] * c[2]) * inv_det,
                (a[0] * c[2] - a[2] * c[0]) * inv_det,
                (c[0] * a[1] - a[0] * c[1]) * inv_det,
            ],
            [
                (a[1] * b[2] - a[2] * b[1]) * inv_det,
                (b[0] * a[2] - a[0] * b[2]) * inv_det,
                (a[0] * b[1] - b[0] * a[1]) * inv_det,
            ],
        ];

        let is_triclinic = a[1].abs() > 1e-12
            || a[2].abs() > 1e-12
            || b[0].abs() > 1e-12
            || b[2].abs() > 1e-12
            || c[0].abs() > 1e-12
            || c[1].abs() > 1e-12;

        // Perpendicular heights h_perp_alpha = 1 / ||(H^-1)_row_alpha||
        let mut min_h_perp = f64::INFINITY;
        for row in &h_inv {
            let norm = (row[0] * row[0] + row[1] * row[1] + row[2] * row[2]).sqrt();
            if norm > 0.0 {
                min_h_perp = min_h_perp.min(1.0 / norm);
            }
        }
        let ws_r2_bound = 0.249 * min_h_perp * min_h_perp;

        Ok(Self {
            a,
            b,
            c,
            h_inv,
            volume: det,
            is_triclinic,
            ws_r2_bound,
        })
    }

    pub fn from_col_major_f32(h9: &[f32]) -> Result<Self, String> {
        if h9.len() < 9 {
            return Err("box_h_9 requires 9 elements".to_string());
        }
        let arr: [f64; 9] = [
            h9[0] as f64,
            h9[1] as f64,
            h9[2] as f64,
            h9[3] as f64,
            h9[4] as f64,
            h9[5] as f64,
            h9[6] as f64,
            h9[7] as f64,
            h9[8] as f64,
        ];
        Self::from_col_major(&arr)
    }

    /// Exact minimum-image displacement vector `MIC(dr)` in nm.
    /// For orthorhombic boxes, executes fast direct rounding.
    /// For triclinic boxes, performs fractional rounding followed by exact Wigner-Seitz
    /// 27-neighbor verification whenever `|dr|^2 >= ws_r2_bound`.
    #[inline]
    pub fn mic(&self, dx: f64, dy: f64, dz: f64) -> [f64; 3] {
        if !self.is_triclinic {
            let rx = dx - (dx * self.h_inv[0][0]).round() * self.a[0];
            let ry = dy - (dy * self.h_inv[1][1]).round() * self.b[1];
            let rz = dz - (dz * self.h_inv[2][2]).round() * self.c[2];
            return [rx, ry, rz];
        }

        // Fractional coordinates s = H^-1 * dr
        let sx = self.h_inv[0][0] * dx + self.h_inv[0][1] * dy + self.h_inv[0][2] * dz;
        let sy = self.h_inv[1][0] * dx + self.h_inv[1][1] * dy + self.h_inv[1][2] * dz;
        let sz = self.h_inv[2][0] * dx + self.h_inv[2][1] * dy + self.h_inv[2][2] * dz;

        let nx = sx.round();
        let ny = sy.round();
        let nz = sz.round();

        let base_x = dx - (nx * self.a[0] + ny * self.b[0] + nz * self.c[0]);
        let base_y = dy - (nx * self.a[1] + ny * self.b[1] + nz * self.c[1]);
        let base_z = dz - (nx * self.a[2] + ny * self.b[2] + nz * self.c[2]);
        let mut best_x = base_x;
        let mut best_y = base_y;
        let mut best_z = base_z;
        let mut best_r2 = base_x * base_x + base_y * base_y + base_z * base_z;

        if best_r2 < self.ws_r2_bound {
            return [best_x, best_y, best_z];
        }

        // Exact Wigner-Seitz check over adjacent lattice shifts dn in {-1, 0, +1}^3
        for iz in -1..=1 {
            let fz = iz as f64;
            for iy in -1..=1 {
                let fy = iy as f64;
                for ix in -1..=1 {
                    if ix == 0 && iy == 0 && iz == 0 {
                        continue;
                    }
                    let fx = ix as f64;
                    let cx = base_x + fx * self.a[0] + fy * self.b[0] + fz * self.c[0];
                    let cy = base_y + fx * self.a[1] + fy * self.b[1] + fz * self.c[1];
                    let cz = base_z + fx * self.a[2] + fy * self.b[2] + fz * self.c[2];
                    let r2 = cx * cx + cy * cy + cz * cz;
                    if r2 < best_r2 {
                        best_r2 = r2;
                        best_x = cx;
                        best_y = cy;
                        best_z = cz;
                    }
                }
            }
        }
        [best_x, best_y, best_z]
    }
}

/// Unwraps a multi-frame trajectory into continuous Cartesian coordinates (in nm, f64).
///
/// - If `image_flags` is `Some(flags)` (length = `n_frames * n_atoms * 3`), computes exact
///   `r_unwrap(t) = r_wrap(t) + H(t) * img(t)` per frame (matching `VMDTRJ01` and GPU engine `img`).
/// - If `image_flags` is `None`, unwraps step-by-step using consecutive-frame MIC displacements
///   `r_unwrap(t) = r_unwrap(t-1) + MIC_{H(t)}(r_wrap(t) - r_wrap(t-1))`.
pub fn unwrap_trajectory(
    n_frames: usize,
    n_atoms: usize,
    positions_nm: &[f64],
    boxes_h9: &[f64],
    image_flags: Option<&[i32]>,
) -> Result<Vec<f64>, String> {
    let expected_pos = n_frames * n_atoms * 3;
    if positions_nm.len() != expected_pos {
        return Err(format!(
            "positions length {} != n_frames*n_atoms*3 ({})",
            positions_nm.len(),
            expected_pos
        ));
    }
    if boxes_h9.len() != n_frames * 9 {
        return Err(format!(
            "boxes_h9 length {} != n_frames*9 ({})",
            boxes_h9.len(),
            n_frames * 9
        ));
    }

    let mut out = vec![0.0_f64; expected_pos];
    if n_frames == 0 || n_atoms == 0 {
        return Ok(out);
    }

    if let Some(flags) = image_flags {
        if flags.len() != expected_pos {
            return Err(format!(
                "image_flags length {} != n_frames*n_atoms*3 ({})",
                flags.len(),
                expected_pos
            ));
        }
        for f in 0..n_frames {
            let h = &boxes_h9[f * 9..(f + 1) * 9];
            let f_off = f * n_atoms * 3;
            for i in 0..n_atoms {
                let p = f_off + i * 3;
                let ix = flags[p] as f64;
                let iy = flags[p + 1] as f64;
                let iz = flags[p + 2] as f64;
                out[p] = positions_nm[p] + ix * h[0] + iy * h[3] + iz * h[6];
                out[p + 1] = positions_nm[p + 1] + ix * h[1] + iy * h[4] + iz * h[7];
                out[p + 2] = positions_nm[p + 2] + ix * h[2] + iy * h[5] + iz * h[8];
            }
        }
        return Ok(out);
    }

    // Continuous consecutive-frame MIC unwrapping
    let stride = n_atoms * 3;
    out[0..stride].copy_from_slice(&positions_nm[0..stride]);
    for f in 1..n_frames {
        let box_h = BoxH::from_col_major(&boxes_h9[f * 9..(f + 1) * 9])?;
        let prev_off = (f - 1) * stride;
        let curr_off = f * stride;
        for i in 0..n_atoms {
            let p_prev = prev_off + i * 3;
            let p_curr = curr_off + i * 3;
            let dx = positions_nm[p_curr] - positions_nm[p_prev];
            let dy = positions_nm[p_curr + 1] - positions_nm[p_prev + 1];
            let dz = positions_nm[p_curr + 2] - positions_nm[p_prev + 2];
            let mic_d = box_h.mic(dx, dy, dz);
            out[p_curr] = out[p_prev] + mic_d[0];
            out[p_curr + 1] = out[p_prev + 1] + mic_d[1];
            out[p_curr + 2] = out[p_prev + 2] + mic_d[2];
        }
    }
    Ok(out)
}
