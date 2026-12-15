//! `@virialmd/wasm-analysis`: Clean-room Rust/WASM trajectory observables strictly matching
//! frozen `MDAnalysis 2.9.0` conventions (`ARCHITECTURE.md` Section 6).

pub mod box_mic;
pub mod hbonds;
pub mod msd;
pub mod rdf;
pub mod rg;
pub mod rmsd_rmsf;
pub mod sasa;
pub mod stats;

use wasm_bindgen::prelude::*;

fn to_js_err(msg: String) -> JsValue {
    JsValue::from_str(&msg)
}

#[wasm_bindgen]
pub fn unwrap_trajectory_wasm(
    n_frames: usize,
    n_atoms: usize,
    positions_nm: &[f64],
    boxes_h9: &[f64],
    image_flags: Option<Vec<i32>>,
) -> Result<Vec<f64>, JsValue> {
    box_mic::unwrap_trajectory(
        n_frames,
        n_atoms,
        positions_nm,
        boxes_h9,
        image_flags.as_deref(),
    )
    .map_err(to_js_err)
}

#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn compute_rdf_json(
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
) -> Result<String, JsValue> {
    let res = rdf::compute_rdf(
        n_frames,
        n_atoms,
        positions_nm,
        boxes_h9,
        sel_a,
        sel_b,
        r_min_nm,
        r_max_nm,
        n_bins,
        exclude_self,
    )
    .map_err(to_js_err)?;
    serde_json::to_string(&res).map_err(|e| to_js_err(e.to_string()))
}

#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn compute_msd_json(
    n_frames: usize,
    n_atoms: usize,
    positions_nm: &[f64],
    boxes_h9: &[f64],
    image_flags: Option<Vec<i32>>,
    already_unwrapped: bool,
    sel_indices: &[u32],
    dt_frame_ps: f64,
    fit_min_ps: Option<f64>,
    fit_max_ps: Option<f64>,
) -> Result<String, JsValue> {
    let res = msd::compute_msd(
        n_frames,
        n_atoms,
        positions_nm,
        boxes_h9,
        image_flags.as_deref(),
        already_unwrapped,
        sel_indices,
        dt_frame_ps,
        fit_min_ps,
        fit_max_ps,
    )
    .map_err(to_js_err)?;
    serde_json::to_string(&res).map_err(|e| to_js_err(e.to_string()))
}

#[wasm_bindgen]
pub fn fit_msd_diffusion_json(
    lag_times_ps: &[f64],
    msd_nm2: &[f64],
    fit_min_ps: f64,
    fit_max_ps: f64,
) -> Result<String, JsValue> {
    let res = msd::fit_msd_diffusion(lag_times_ps, msd_nm2, fit_min_ps, fit_max_ps)
        .map_err(to_js_err)?;
    serde_json::to_string(&res).map_err(|e| to_js_err(e.to_string()))
}

#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn compute_rmsd_rmsf_json(
    n_frames: usize,
    n_atoms: usize,
    positions_nm: &[f64],
    boxes_h9: &[f64],
    image_flags: Option<Vec<i32>>,
    already_unwrapped: bool,
    sel_indices: &[u32],
    ref_frame: usize,
    res_ids_for_sel: Option<Vec<i32>>,
) -> Result<String, JsValue> {
    let res = rmsd_rmsf::compute_rmsd_rmsf(
        n_frames,
        n_atoms,
        positions_nm,
        boxes_h9,
        image_flags.as_deref(),
        already_unwrapped,
        sel_indices,
        ref_frame,
        res_ids_for_sel.as_deref(),
    )
    .map_err(to_js_err)?;
    serde_json::to_string(&res).map_err(|e| to_js_err(e.to_string()))
}

#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn compute_rg_json(
    n_frames: usize,
    n_atoms: usize,
    positions_nm: &[f64],
    boxes_h9: &[f64],
    image_flags: Option<Vec<i32>>,
    already_unwrapped: bool,
    masses_amu: &[f64],
    sel_indices: &[u32],
) -> Result<String, JsValue> {
    let res = rg::compute_rg(
        n_frames,
        n_atoms,
        positions_nm,
        boxes_h9,
        image_flags.as_deref(),
        already_unwrapped,
        masses_amu,
        sel_indices,
    )
    .map_err(to_js_err)?;
    serde_json::to_string(&res).map_err(|e| to_js_err(e.to_string()))
}

#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn compute_hbonds_json(
    n_frames: usize,
    n_atoms: usize,
    positions_nm: &[f64],
    boxes_h9: &[f64],
    donor_h_pairs: &[u32],
    acceptors: &[u32],
    da_cutoff_nm: f64,
    dha_angle_deg: f64,
) -> Result<String, JsValue> {
    let res = hbonds::compute_hbonds(
        n_frames,
        n_atoms,
        positions_nm,
        boxes_h9,
        donor_h_pairs,
        acceptors,
        da_cutoff_nm,
        dha_angle_deg,
    )
    .map_err(to_js_err)?;
    serde_json::to_string(&res).map_err(|e| to_js_err(e.to_string()))
}

#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn compute_sasa_json(
    n_frames: usize,
    n_atoms: usize,
    positions_nm: &[f64],
    boxes_h9: Option<Vec<f64>>,
    vdw_radii_nm: &[f64],
    sel_indices: &[u32],
    probe_radius_nm: f64,
    n_sphere_points: usize,
) -> Result<String, JsValue> {
    let res = sasa::compute_sasa(
        n_frames,
        n_atoms,
        positions_nm,
        boxes_h9.as_deref(),
        vdw_radii_nm,
        sel_indices,
        probe_radius_nm,
        n_sphere_points,
    )
    .map_err(to_js_err)?;
    serde_json::to_string(&res).map_err(|e| to_js_err(e.to_string()))
}

#[wasm_bindgen]
pub fn flyvbjerg_petersen_json(values: &[f64]) -> Result<String, JsValue> {
    let res = stats::flyvbjerg_petersen_blocking(values).map_err(to_js_err)?;
    serde_json::to_string(&res).map_err(|e| to_js_err(e.to_string()))
}

#[wasm_bindgen]
pub fn analyze_thermodynamics_json(
    times_ps: &[f64],
    values: &[f64],
    z_threshold: f64,
) -> Result<String, JsValue> {
    let res = stats::analyze_thermodynamics(times_ps, values, z_threshold).map_err(to_js_err)?;
    serde_json::to_string(&res).map_err(|e| to_js_err(e.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    #[test]
    fn test_rdf_exact_spherical_shell_and_npt_volume() {
        // Exact match to our MDAnalysis 2.9.0 NPT check (4 atoms, 2 frames with different box volumes)
        let pos = vec![
            0.0, 0.0, 0.0, 0.2, 0.0, 0.0, 0.0, 0.2, 0.0, 0.0, 0.0, 0.2,
            0.0, 0.0, 0.0, 0.21, 0.0, 0.0, 0.0, 0.21, 0.0, 0.0, 0.0, 0.21,
        ];
        let boxes = vec![
            1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0,
            1.1, 0.0, 0.0, 0.0, 1.1, 0.0, 0.0, 0.0, 1.1,
        ];
        let sel = vec![0u32, 1, 2, 3];
        let res = rdf::compute_rdf(2, 4, &pos, &boxes, &sel, &sel, 0.0, 0.5, 10, true).unwrap();
        let v_avg = 0.5 * (1.0 + 1.331);
        let v_shell_4 = (4.0 / 3.0) * PI * (0.25_f64.powi(3) - 0.20_f64.powi(3));
        let exp_g4 = 12.0 / (2.0 * 12.0 * v_shell_4 / v_avg);
        assert!((res.g_r[4] - exp_g4).abs() / exp_g4 < 1e-12);
        assert_eq!(res.raw_counts[4], 12);
        assert!((res.coord_number[4] - 12.0 / (2.0 * 4.0)).abs() < 1e-12);
    }

    #[test]
    fn test_msd_pbc_unwrap_and_fft_direct_parity() {
        // Constant velocity particle wrapping across PBC L=2.0 nm -> MSD(tau) = v^2 * tau^2 exact
        let n_frames = 1100usize; // > 1024 exercises FFT path too
        let box_l = 2.0_f64;
        let dt = 0.1_f64;
        let vx = 0.7_f64;
        let vy = -0.4_f64;
        let vz = 0.3_f64;
        let mut pos_wrap = Vec::with_capacity(n_frames * 3);
        let mut img = Vec::with_capacity(n_frames * 3);
        let mut boxes = Vec::with_capacity(n_frames * 9);
        for f in 0..n_frames {
            let t = (f as f64) * dt;
            let ux = 0.2 + vx * t;
            let uy = 0.5 + vy * t;
            let uz = 1.1 + vz * t;
            let ix = (ux / box_l).floor() as i32;
            let iy = (uy / box_l).floor() as i32;
            let iz = (uz / box_l).floor() as i32;
            pos_wrap.extend_from_slice(&[
                ux - (ix as f64) * box_l,
                uy - (iy as f64) * box_l,
                uz - (iz as f64) * box_l,
            ]);
            img.extend_from_slice(&[ix, iy, iz]);
            boxes.extend_from_slice(&[box_l, 0.0, 0.0, 0.0, box_l, 0.0, 0.0, 0.0, box_l]);
        }
        let res = msd::compute_msd(
            n_frames,
            1,
            &pos_wrap,
            &boxes,
            Some(&img),
            false,
            &[0],
            dt,
            Some(1.0),
            Some(5.0),
        )
        .unwrap();
        let v2 = vx * vx + vy * vy + vz * vz;
        for m in [1usize, 10, 50, 250, 1099] {
            let tau = (m as f64) * dt;
            let expected = v2 * tau * tau;
            let rel_err = (res.msd_nm2[m] - expected).abs() / expected;
            assert!(rel_err < 1e-8, "MSD FFT err at m={}: {}", m, rel_err);
        }

        // Also test direct path (n_frames = 120 <= 1024) for machine precision < 1e-13
        let res_dir = msd::compute_msd(
            120,
            1,
            &pos_wrap[..120 * 3],
            &boxes[..120 * 9],
            Some(&img[..120 * 3]),
            false,
            &[0],
            dt,
            Some(1.0),
            Some(5.0),
        )
        .unwrap();
        for m in [1usize, 10, 60, 119] {
            let tau = (m as f64) * dt;
            let expected = v2 * tau * tau;
            let rel_err = (res_dir.msd_nm2[m] - expected).abs() / expected;
            assert!(rel_err < 1e-13, "MSD direct err at m={}: {}", m, rel_err);
        }
    }

    #[test]
    fn test_kabsch_rmsd_zero_on_rigid_motion_and_rmsf_about_mean() {
        let base = [
            [0.0, 0.0, 0.0],
            [0.15, 0.02, 0.01],
            [0.25, 0.14, -0.05],
            [0.10, 0.22, 0.12],
            [-0.12, 0.08, 0.19],
        ];
        // Frame 1: exact 90-deg rotation around Z + translation [2.3, -1.7, 0.9] -> RMSD must be 0
        // Frame 2: same + atom 4 displaced by +0.10 nm in Z -> RMSF about mean != RMSF about frame 0
        let mut pos = Vec::new();
        for p in &base {
            pos.extend_from_slice(p);
        }
        for p in &base {
            pos.extend_from_slice(&[-p[1] + 2.3, p[0] - 1.7, p[2] + 0.9]);
        }
        for (i, p) in base.iter().enumerate() {
            let dz = if i == 4 { 0.10 } else { 0.0 };
            pos.extend_from_slice(&[-p[1] + 2.3, p[0] - 1.7, p[2] + 0.9 + dz]);
        }
        let boxes = vec![
            5.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 5.0,
            5.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 5.0,
            5.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 5.0,
        ];
        let sel = vec![0u32, 1, 2, 3, 4];
        let res = rmsd_rmsf::compute_rmsd_rmsf(
            3,
            5,
            &pos,
            &boxes,
            None,
            true,
            &sel,
            0,
            Some(&[1, 1, 2, 2, 3]),
        )
        .unwrap();
        assert!(res.rmsd_nm[0] < 1e-14);
        assert!(res.rmsd_nm[1] < 1e-13, "Rigid motion RMSD = {}", res.rmsd_nm[1]);
        assert!(res.rmsd_nm[2] > 0.01);
        // Atom 4 has the highest RMSF -> residue 3 highest
        assert!(res.rmsf_atom_nm[4] > res.rmsf_atom_nm[0]);
        assert_eq!(res.residue_rmsf.len(), 3);
    }

    #[test]
    fn test_sasa_analytical_isolated_and_overlapping_dimers() {
        let probe = 0.14_f64;
        let n_pts = 4096usize;

        // 1. Isolated sphere
        let r_vdw = 0.17_f64;
        let r_eff = r_vdw + probe;
        let expected_iso = 4.0 * PI * r_eff * r_eff;
        let res_iso = sasa::compute_sasa(1, 1, &[0.0, 0.0, 0.0], None, &[r_vdw], &[0], probe, n_pts).unwrap();
        assert!((res_iso.total_sasa_nm2[0] - expected_iso).abs() / expected_iso < 1e-13);

        // 2. Symmetric overlapping dimer (r1 = r2 = 0.31 nm, d = 0.36 nm)
        let d = 0.36_f64;
        let h_cap = r_eff - d * 0.5;
        let expected_sym = 2.0 * (4.0 * PI * r_eff * r_eff - 2.0 * PI * r_eff * h_cap);
        let res_sym = sasa::compute_sasa(
            1,
            2,
            &[0.0, 0.0, 0.0, d, 0.0, 0.0],
            None,
            &[r_vdw, r_vdw],
            &[0, 1],
            probe,
            n_pts,
        )
        .unwrap();
        let sym_err = (res_sym.total_sasa_nm2[0] - expected_sym).abs() / expected_sym;
        assert!(sym_err < 1e-3, "Symmetric dimer SASA rel err = {}", sym_err);

        // 3. Asymmetric overlapping dimer (r1 = 0.32 nm, r2 = 0.24 nm, d = 0.35 nm)
        let r1_v = 0.18_f64;
        let r2_v = 0.10_f64;
        let r1 = r1_v + probe;
        let r2 = r2_v + probe;
        let d_a = 0.35_f64;
        let h1 = r1 - (d_a * d_a + r1 * r1 - r2 * r2) / (2.0 * d_a);
        let h2 = r2 - (d_a * d_a + r2 * r2 - r1 * r1) / (2.0 * d_a);
        let expected_asym =
            4.0 * PI * r1 * r1 + 4.0 * PI * r2 * r2 - 2.0 * PI * r1 * h1 - 2.0 * PI * r2 * h2;
        let res_asym = sasa::compute_sasa(
            1,
            2,
            &[0.0, 0.0, 0.0, d_a * 0.6, d_a * 0.8, 0.0],
            None,
            &[r1_v, r2_v],
            &[0, 1],
            probe,
            n_pts,
        )
        .unwrap();
        let asym_err = (res_asym.total_sasa_nm2[0] - expected_asym).abs() / expected_asym;
        assert!(asym_err < 1e-3, "Asymmetric dimer SASA rel err = {}", asym_err);
    }

    #[test]
    fn test_hbonds_exact_geometric_pbc() {
        // Two waters forming 1 clean linear H-bond across PBC (L = 2.0 nm):
        // D1=(1.95, 1.0, 1.0), H1=(0.05, 1.0, 1.0) [d_DH = 0.10 across x=2.0], A2=(0.22, 1.0, 1.0) [d_DA = 0.27 <= 0.30, angle = 180 deg]
        let pos = vec![
            1.95, 1.0, 1.0, // 0: D1
            0.05, 1.0, 1.0, // 1: H1 (points straight at A2)
            1.90, 1.08, 1.0, // 2: H2 (points away)
            0.22, 1.0, 1.0, // 3: A2
        ];
        let boxes = vec![2.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 2.0];
        let res = hbonds::compute_hbonds(1, 4, &pos, &boxes, &[0, 1, 0, 2], &[0, 3], 0.30, 150.0).unwrap();
        assert_eq!(res.counts_per_frame, vec![1]);
    }

    #[test]
    fn test_equilibration_exclusion_and_flyvbjerg_petersen() {
        // Synthetic series: exponential transient decay over first 80 points + stationary oscillation around -100
        let n = 400usize;
        let mut times = Vec::with_capacity(n);
        let mut vals = Vec::with_capacity(n);
        for i in 0..n {
            times.push((i as f64) * 0.05);
            let transient = 25.0 * (-(i as f64) / 22.0).exp();
            let noise = 0.4 * ((i as f64) * 1.7).sin() + 0.3 * ((i as f64) * 2.9).cos();
            vals.push(-100.0 + transient + noise);
        }
        let summary = stats::analyze_thermodynamics(&times, &vals, 3.5).unwrap();
        assert!(
            summary.equilibration.eq_index >= 50 && summary.equilibration.eq_index <= 160,
            "Unexpected eq_index={}",
            summary.equilibration.eq_index
        );
        assert!(
            (summary.equilibration.prod_mean - (-100.0)).abs() < 0.15,
            "prod_mean={} did not exclude transient bias",
            summary.equilibration.prod_mean
        );
        assert!(summary.equilibration.prod_fp.levels.len() >= 5);
    }
}
