//! PBC-unwrapped all-origin windowed Mean Square Displacement (MSD) matching
//! `MDAnalysis.analysis.msd.EinsteinMSD`, plus OLS Einstein self-diffusion `D` over
//! an explicit lag window `[fit_min_ps, fit_max_ps]`.

use std::f64::consts::PI;

use serde::Serialize;

use crate::box_mic::unwrap_trajectory;

#[derive(Debug, Clone, Serialize)]
pub struct DiffusionFitResult {
    pub fit_min_ps: f64,
    pub fit_max_ps: f64,
    pub slope_nm2_per_ps: f64,
    pub intercept_nm2: f64,
    /// Self-diffusion coefficient `D = slope / 6` in `nm^2 / ps`.
    pub diffusion_nm2_per_ps: f64,
    /// Self-diffusion coefficient `D` in `10^-5 cm^2 / s` (`1 nm^2/ps = 1000 * 10^-5 cm^2/s`).
    pub diffusion_1e5_cm2_per_s: f64,
    pub r_squared: f64,
    pub n_points: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct MsdResult {
    pub lag_times_ps: Vec<f64>,
    pub msd_nm2: Vec<f64>,
    pub msd_x_nm2: Vec<f64>,
    pub msd_y_nm2: Vec<f64>,
    pub msd_z_nm2: Vec<f64>,
    pub n_frames: usize,
    pub n_selected: usize,
    pub fit: DiffusionFitResult,
}

/// In-place radix-2 Cooley-Tukey FFT in f64 (used for O(N_F log N_F) exact Calandrini MSD).
fn fft_radix2(re: &mut [f64], im: &mut [f64], inverse: bool) {
    let n = re.len();
    debug_assert!(n.is_power_of_two() && im.len() == n);

    // Bit-reversal permutation
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }

    let sign = if inverse { 1.0 } else { -1.0 };
    let mut len = 2usize;
    while len <= n {
        let ang = sign * 2.0 * PI / (len as f64);
        let wlen_re = ang.cos();
        let wlen_im = ang.sin();
        let half = len >> 1;
        let mut i = 0;
        while i < n {
            let mut w_re = 1.0;
            let mut w_im = 0.0;
            for k in 0..half {
                let u_re = re[i + k];
                let u_im = im[i + k];
                let v_re = re[i + k + half] * w_re - im[i + k + half] * w_im;
                let v_im = re[i + k + half] * w_im + im[i + k + half] * w_re;
                re[i + k] = u_re + v_re;
                im[i + k] = u_im + v_im;
                re[i + k + half] = u_re - v_re;
                im[i + k + half] = u_im - v_im;
                let next_re = w_re * wlen_re - w_im * wlen_im;
                let next_im = w_re * wlen_im + w_im * wlen_re;
                w_re = next_re;
                w_im = next_im;
            }
            i += len;
        }
        len <<= 1;
    }

    if inverse {
        let inv_n = 1.0 / (n as f64);
        for k in 0..n {
            re[k] *= inv_n;
            im[k] *= inv_n;
        }
    }
}

/// Computes exact 1D all-origin windowed MSD for a single coordinate trajectory `x[0..n_frames]`
/// using the exact Calandrini et al. (2011) / nMoldyn FFT identity (identical to `EinsteinMSD(fft=True)`).
fn msd_1d_fft(x: &[f64], out_accum: &mut [f64], buf_re: &mut [f64], buf_im: &mut [f64]) {
    let n = x.len();
    let fft_len = buf_re.len();

    // S_1(m) = sum_{t=0}^{n-1-m} [x(t)^2 + x(t+m)^2] via cumulative sum of squares
    let mut sq = Vec::with_capacity(n);
    let mut q_total = 0.0_f64;
    for &v in x {
        let s = v * v;
        sq.push(s);
        q_total += s;
    }

    // Autocorrelation S_2(m) = sum_{t=0}^{n-1-m} x(t) x(t+m) via zero-padded FFT
    buf_re.fill(0.0);
    buf_im.fill(0.0);
    buf_re[..n].copy_from_slice(x);
    fft_radix2(buf_re, buf_im, false);
    for k in 0..fft_len {
        let r = buf_re[k];
        let im = buf_im[k];
        buf_re[k] = r * r + im * im;
        buf_im[k] = 0.0;
    }
    fft_radix2(buf_re, buf_im, true);

    let mut q = 2.0 * q_total;
    // m = 0 contributes 0
    for m in 1..n {
        q = q - sq[m - 1] - sq[n - m];
        let denom = (n - m) as f64;
        let val = (q - 2.0 * buf_re[m]) / denom;
        out_accum[m] += val.max(0.0);
    }
}

/// Direct exact O(N_F^2) 1D all-origin windowed MSD (zero FFT rounding for short trajectories).
fn msd_1d_direct(x: &[f64], out_accum: &mut [f64]) {
    let n = x.len();
    for m in 1..n {
        let mut s = 0.0_f64;
        let count = n - m;
        for t in 0..count {
            let d = x[t + m] - x[t];
            s += d * d;
        }
        out_accum[m] += s / (count as f64);
    }
}

/// Ordinary least-squares (OLS) linear fit of `msd(tau) = slope * tau + intercept`
/// over the explicit lag window `[fit_min_ps, fit_max_ps]`, returning `D = slope / 6`.
pub fn fit_msd_diffusion(
    lag_times_ps: &[f64],
    msd_nm2: &[f64],
    fit_min_ps: f64,
    fit_max_ps: f64,
) -> Result<DiffusionFitResult, String> {
    if lag_times_ps.len() != msd_nm2.len() {
        return Err("lag_times_ps and msd_nm2 length mismatch".to_string());
    }
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    for (&t, &y) in lag_times_ps.iter().zip(msd_nm2.iter()) {
        if t >= fit_min_ps - 1e-12 && t <= fit_max_ps + 1e-12 {
            xs.push(t);
            ys.push(y);
        }
    }
    if xs.len() < 2 {
        return Err(format!(
            "OLS MSD fit window [{}, {}] contains fewer than 2 points ({})",
            fit_min_ps,
            fit_max_ps,
            xs.len()
        ));
    }

    let n = xs.len() as f64;
    let mean_x = xs.iter().sum::<f64>() / n;
    let mean_y = ys.iter().sum::<f64>() / n;
    let mut sxx = 0.0_f64;
    let mut sxy = 0.0_f64;
    let mut syy = 0.0_f64;
    for (&x, &y) in xs.iter().zip(ys.iter()) {
        let dx = x - mean_x;
        let dy = y - mean_y;
        sxx += dx * dx;
        sxy += dx * dy;
        syy += dy * dy;
    }
    if sxx <= 0.0 {
        return Err("Degenerate lag-time window (zero variance in tau)".to_string());
    }
    let slope = sxy / sxx;
    let intercept = mean_y - slope * mean_x;
    let mut ss_res = 0.0_f64;
    for (&x, &y) in xs.iter().zip(ys.iter()) {
        let err = y - (slope * x + intercept);
        ss_res += err * err;
    }
    let r_squared = if syy > 0.0 {
        (1.0 - ss_res / syy).clamp(0.0, 1.0)
    } else {
        1.0
    };
    let d_nm2_ps = slope / 6.0;
    // 1 nm^2 / ps = 10^-18 m^2 / 10^-12 s = 10^-6 m^2/s = 10^-2 cm^2/s = 1000 * 10^-5 cm^2/s
    let d_1e5_cm2_s = d_nm2_ps * 1000.0;

    Ok(DiffusionFitResult {
        fit_min_ps,
        fit_max_ps,
        slope_nm2_per_ps: slope,
        intercept_nm2: intercept,
        diffusion_nm2_per_ps: d_nm2_ps,
        diffusion_1e5_cm2_per_s: d_1e5_cm2_s,
        r_squared,
        n_points: xs.len(),
    })
}

/// Computes PBC-unwrapped all-origin windowed MSD and OLS self-diffusion `D`.
///
/// Always unwraps PBC coordinates using per-frame `boxes_h9` + optional `image_flags`
/// (unless `already_unwrapped == true`), guaranteeing zero periodic-jump artifacts.
#[allow(clippy::too_many_arguments)]
pub fn compute_msd(
    n_frames: usize,
    n_atoms: usize,
    positions_nm: &[f64],
    boxes_h9: &[f64],
    image_flags: Option<&[i32]>,
    already_unwrapped: bool,
    sel_indices: &[u32],
    dt_frame_ps: f64,
    fit_min_ps: Option<f64>,
    fit_max_ps: Option<f64>,
) -> Result<MsdResult, String> {
    if n_frames < 2 {
        return Err("compute_msd requires at least 2 frames".to_string());
    }
    if sel_indices.is_empty() {
        return Err("compute_msd requires at least 1 selected atom".to_string());
    }
    if !(dt_frame_ps > 0.0 && dt_frame_ps.is_finite()) {
        return Err(format!("Invalid dt_frame_ps = {}", dt_frame_ps));
    }
    for &idx in sel_indices {
        if (idx as usize) >= n_atoms {
            return Err(format!("Atom index {} out of range (n_atoms={})", idx, n_atoms));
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

    let mut msd_x = vec![0.0_f64; n_frames];
    let mut msd_y = vec![0.0_f64; n_frames];
    let mut msd_z = vec![0.0_f64; n_frames];

    let use_fft = n_frames > 1024;
    let fft_len = if use_fft {
        (2 * n_frames).next_power_of_two()
    } else {
        0
    };
    let mut buf_re = vec![0.0_f64; fft_len];
    let mut buf_im = vec![0.0_f64; fft_len];
    let mut series_x = vec![0.0_f64; n_frames];
    let mut series_y = vec![0.0_f64; n_frames];
    let mut series_z = vec![0.0_f64; n_frames];

    let stride = n_atoms * 3;
    let inv_nf = 1.0 / (n_frames as f64);
    for &idx_u32 in sel_indices {
        let idx = idx_u32 as usize;
        // Center each atom's trajectory by its mean to minimize f64 cancellation in FFT mode
        let mut mx = 0.0_f64;
        let mut my = 0.0_f64;
        let mut mz = 0.0_f64;
        for f in 0..n_frames {
            let p = f * stride + idx * 3;
            mx += coords[p];
            my += coords[p + 1];
            mz += coords[p + 2];
        }
        mx *= inv_nf;
        my *= inv_nf;
        mz *= inv_nf;
        for f in 0..n_frames {
            let p = f * stride + idx * 3;
            series_x[f] = coords[p] - mx;
            series_y[f] = coords[p + 1] - my;
            series_z[f] = coords[p + 2] - mz;
        }
        if use_fft {
            msd_1d_fft(&series_x, &mut msd_x, &mut buf_re, &mut buf_im);
            msd_1d_fft(&series_y, &mut msd_y, &mut buf_re, &mut buf_im);
            msd_1d_fft(&series_z, &mut msd_z, &mut buf_re, &mut buf_im);
        } else {
            msd_1d_direct(&series_x, &mut msd_x);
            msd_1d_direct(&series_y, &mut msd_y);
            msd_1d_direct(&series_z, &mut msd_z);
        }
    }

    let inv_n_sel = 1.0 / (sel_indices.len() as f64);
    let mut lag_times_ps = Vec::with_capacity(n_frames);
    let mut msd_nm2 = Vec::with_capacity(n_frames);
    for m in 0..n_frames {
        msd_x[m] *= inv_n_sel;
        msd_y[m] *= inv_n_sel;
        msd_z[m] *= inv_n_sel;
        lag_times_ps.push((m as f64) * dt_frame_ps);
        msd_nm2.push(msd_x[m] + msd_y[m] + msd_z[m]);
    }

    let total_t = ((n_frames - 1) as f64) * dt_frame_ps;
    let fmin = fit_min_ps.unwrap_or_else(|| (0.1 * total_t).max(dt_frame_ps));
    let fmax = fit_max_ps.unwrap_or_else(|| (0.6 * total_t).max(fmin + dt_frame_ps).min(total_t));
    let fit = fit_msd_diffusion(&lag_times_ps, &msd_nm2, fmin, fmax).unwrap_or(DiffusionFitResult {
        fit_min_ps: fmin,
        fit_max_ps: fmax,
        slope_nm2_per_ps: 0.0,
        intercept_nm2: 0.0,
        diffusion_nm2_per_ps: 0.0,
        diffusion_1e5_cm2_per_s: 0.0,
        r_squared: 0.0,
        n_points: 0,
    });

    Ok(MsdResult {
        lag_times_ps,
        msd_nm2,
        msd_x_nm2: msd_x,
        msd_y_nm2: msd_y,
        msd_z_nm2: msd_z,
        n_frames,
        n_selected: sel_indices.len(),
        fit,
    })
}
