//! Statistical physics time-series analysis:
//!   - Flyvbjerg & Petersen (1989) recursive block-averaging error bars
//!   - Automatic equilibration-window detection & exclusion (White 1997 MSER + Chodera 2016 statistical inefficiency)
//!   - Linear secular drift regression & anomaly timestamp detection for timeline pins and AI Copilot.

use serde::Serialize;

#[derive(Debug, Clone, Serialize)]
pub struct BlockLevel {
    pub level: usize,
    pub block_size: usize,
    pub n_blocks: usize,
    pub standard_error: f64,
    pub se_uncertainty: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct FlyvbjergPetersenResult {
    pub mean: f64,
    pub sample_std: f64,
    pub naive_se: f64,
    pub recommended_se: f64,
    pub recommended_se_uncertainty: f64,
    pub plateau_level: usize,
    pub plateau_detected: bool,
    pub levels: Vec<BlockLevel>,
}

#[derive(Debug, Clone, Serialize)]
pub struct EquilibrationResult {
    pub eq_index: usize,
    pub eq_time_ps: f64,
    pub eq_fraction: f64,
    pub production_count: usize,
    pub stat_inefficiency_g: f64,
    pub effective_samples: f64,
    pub mser_min: f64,
    pub prod_mean: f64,
    pub prod_fp: FlyvbjergPetersenResult,
}

#[derive(Debug, Clone, Serialize)]
pub struct AnomalyEvent {
    pub index: usize,
    pub time_ps: f64,
    pub value: f64,
    pub z_score: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct ThermoSeriesSummary {
    pub n_samples: usize,
    pub equilibration: EquilibrationResult,
    pub prod_slope_per_ps: f64,
    pub prod_secular_drift_rel: f64,
    pub anomalies: Vec<AnomalyEvent>,
}

/// Flyvbjerg & Petersen (1989), *J. Chem. Phys.* 91, 461–466 recursive block transformation.
pub fn flyvbjerg_petersen_blocking(values: &[f64]) -> Result<FlyvbjergPetersenResult, String> {
    if values.len() < 2 {
        return Err("Flyvbjerg-Petersen blocking requires at least 2 samples".to_string());
    }
    let n0 = values.len();
    let mean0 = values.iter().sum::<f64>() / (n0 as f64);
    let var0_unbiased = values
        .iter()
        .map(|&v| {
            let d = v - mean0;
            d * d
        })
        .sum::<f64>()
        / ((n0 - 1) as f64);
    let sample_std = var0_unbiased.sqrt();

    let mut curr = values.to_vec();
    let mut levels = Vec::new();
    let mut level = 0usize;
    let mut block_size = 1usize;

    while curr.len() >= 2 {
        let nb = curr.len();
        let mu = curr.iter().sum::<f64>() / (nb as f64);
        let c0 = curr
            .iter()
            .map(|&v| {
                let d = v - mu;
                d * d
            })
            .sum::<f64>()
            / (nb as f64);
        // Eq. (20): sigma_mean^2 = c0 / (n - 1)
        let se = (c0 / ((nb - 1) as f64)).sqrt();
        // Eq. (28): uncertainty on sigma_mean is se / sqrt(2 * (n - 1))
        let se_unc = se / (2.0 * ((nb - 1) as f64)).sqrt();

        levels.push(BlockLevel {
            level,
            block_size,
            n_blocks: nb,
            standard_error: se,
            se_uncertainty: se_unc,
        });

        let half = nb / 2;
        if half < 2 {
            break;
        }
        let mut next = Vec::with_capacity(half);
        for k in 0..half {
            next.push(0.5 * (curr[2 * k] + curr[2 * k + 1]));
        }
        curr = next;
        level += 1;
        block_size *= 2;
    }

    let naive_se = levels[0].standard_error;

    // Identify plateau among statistically reliable levels (n_blocks >= 4):
    // First level where next level stops rising significantly (se[b+1] <= se[b] + 0.5*unc[b])
    // and fall back to the maximum SE among n_blocks >= 4 (conservative bound).
    let reliable_end = levels
        .iter()
        .rposition(|l| l.n_blocks >= 4)
        .unwrap_or(0);

    let mut plateau_level = reliable_end;
    let mut plateau_detected = false;
    if reliable_end >= 1 {
        for b in 0..reliable_end {
            let cur = &levels[b];
            let nxt = &levels[b + 1];
            if cur.n_blocks >= 8 && nxt.standard_error <= cur.standard_error + cur.se_uncertainty {
                // Verify it's near or above earlier levels (not just a dip at level 0)
                if cur.standard_error >= naive_se * 0.95 {
                    plateau_level = b;
                    plateau_detected = true;
                    break;
                }
            }
        }
        if !plateau_detected {
            // Pick conservative maximum SE among reliable levels (n_blocks >= 4)
            let mut best_idx = 0;
            let mut best_se = levels[0].standard_error;
            for b in 1..=reliable_end {
                if levels[b].standard_error > best_se {
                    best_se = levels[b].standard_error;
                    best_idx = b;
                }
            }
            plateau_level = best_idx;
        }
    }

    let rec = &levels[plateau_level];
    Ok(FlyvbjergPetersenResult {
        mean: mean0,
        sample_std,
        naive_se,
        recommended_se: rec.standard_error,
        recommended_se_uncertainty: rec.se_uncertainty,
        plateau_level,
        plateau_detected,
        levels,
    })
}

/// Computes Chodera (2016) / Geyer initial-positive-sequence statistical inefficiency `g >= 1.0`.
fn statistical_inefficiency(series: &[f64]) -> f64 {
    let n = series.len();
    if n < 4 {
        return 1.0;
    }
    let mu = series.iter().sum::<f64>() / (n as f64);
    let mut centered = Vec::with_capacity(n);
    let mut c0 = 0.0_f64;
    for &v in series {
        let d = v - mu;
        centered.push(d);
        c0 += d * d;
    }
    c0 /= n as f64;
    if c0 <= 1e-30 {
        return 1.0;
    }

    let max_lag = (n / 2).min(256);
    let mut g = 1.0_f64;
    for lag in 1..max_lag {
        let count = n - lag;
        let mut cov = 0.0_f64;
        for t in 0..count {
            cov += centered[t] * centered[t + lag];
        }
        let acf = (cov / (count as f64)) / c0;
        if acf <= 0.0 {
            break;
        }
        g += 2.0 * acf * (1.0 - (lag as f64) / (n as f64));
    }
    g.max(1.0)
}

/// Automatically detects the equilibration window `[0 .. eq_index)` via the Marginal Standard Error Rule
/// (MSER, White 1997) combined with Chodera statistical inefficiency and Flyvbjerg-Petersen production error bars.
pub fn detect_equilibration_window(
    times_ps: &[f64],
    values: &[f64],
) -> Result<EquilibrationResult, String> {
    let n = values.len();
    if n < 4 {
        return Err("Equilibration detection requires at least 4 samples".to_string());
    }
    if times_ps.len() != n {
        return Err("times_ps and values length mismatch".to_string());
    }

    // Allow trimming at most 60% of the trajectory so >= 40% remains for production statistics
    let max_trim = ((n as f64) * 0.6).floor() as usize;
    let max_trim = max_trim.min(n.saturating_sub(4));

    // Prefix sums for O(N) exact MSER evaluation across all candidate t0
    let mut pref_sum = vec![0.0_f64; n + 1];
    let mut pref_sq = vec![0.0_f64; n + 1];
    // Shift by final-half mean for catastrophic-cancellation safety
    let tail_start = n / 2;
    let shift = values[tail_start..].iter().sum::<f64>() / ((n - tail_start) as f64);
    for i in 0..n {
        let d = values[i] - shift;
        pref_sum[i + 1] = pref_sum[i] + d;
        pref_sq[i + 1] = pref_sq[i] + d * d;
    }

    let mut best_t0 = 0usize;
    let mut best_mser = f64::INFINITY;
    let mut mser_zero = f64::INFINITY;

    for t0 in 0..=max_trim {
        let m = (n - t0) as f64;
        let s1 = pref_sum[n] - pref_sum[t0];
        let s2 = pref_sq[n] - pref_sq[t0];
        let sse = (s2 - (s1 * s1) / m).max(0.0);
        // MSER(t0) = sse / m^2
        let mser = sse / (m * m);
        if t0 == 0 {
            mser_zero = mser;
        }
        if mser < best_mser {
            best_mser = mser;
            best_t0 = t0;
        }
    }

    // Only exclude an equilibration prefix if MSER improves meaningfully (> 5%) over keeping all frames,
    // preventing false trimming of already-equilibrated stationary noise!
    let eq_index = if mser_zero > 0.0 && best_mser < 0.95 * mser_zero {
        best_t0
    } else {
        0
    };

    let prod = &values[eq_index..];
    let g = statistical_inefficiency(prod);
    let prod_fp = flyvbjerg_petersen_blocking(prod)?;

    Ok(EquilibrationResult {
        eq_index,
        eq_time_ps: times_ps[eq_index],
        eq_fraction: (eq_index as f64) / (n as f64),
        production_count: prod.len(),
        stat_inefficiency_g: g,
        effective_samples: (prod.len() as f64) / g,
        mser_min: best_mser,
        prod_mean: prod_fp.mean,
        prod_fp,
    })
}

/// Complete thermodynamic series analysis: equilibration exclusion, Flyvbjerg-Petersen error bars,
/// linear production secular drift, and z-score anomaly timestamps.
pub fn analyze_thermodynamics(
    times_ps: &[f64],
    values: &[f64],
    z_threshold: f64,
) -> Result<ThermoSeriesSummary, String> {
    let eq = detect_equilibration_window(times_ps, values)?;
    let n = values.len();
    let t_prod = &times_ps[eq.eq_index..];
    let v_prod = &values[eq.eq_index..];
    let m = v_prod.len() as f64;

    let mean_t = t_prod.iter().sum::<f64>() / m;
    let mean_v = eq.prod_mean;
    let mut stt = 0.0_f64;
    let mut stv = 0.0_f64;
    for (&t, &v) in t_prod.iter().zip(v_prod.iter()) {
        let dt = t - mean_t;
        stt += dt * dt;
        stv += dt * (v - mean_v);
    }
    let slope = if stt > 1e-24 { stv / stt } else { 0.0 };
    let span = (t_prod[t_prod.len() - 1] - t_prod[0]).abs();
    let drift_rel = if mean_v.abs() > 1e-12 {
        (slope * span).abs() / mean_v.abs()
    } else {
        0.0
    };

    let thresh = if z_threshold > 0.0 { z_threshold } else { 3.2 };
    let sd = eq.prod_fp.sample_std;
    let mut anomalies = Vec::new();
    if sd > 1e-15 {
        for i in 0..n {
            let z = (values[i] - mean_v) / sd;
            if z.abs() >= thresh {
                anomalies.push(AnomalyEvent {
                    index: i,
                    time_ps: times_ps[i],
                    value: values[i],
                    z_score: z,
                });
            }
        }
    }
    // Keep top 12 highest-magnitude anomalies sorted chronologically
    if anomalies.len() > 12 {
        anomalies.sort_by(|a, b| b.z_score.abs().total_cmp(&a.z_score.abs()));
        anomalies.truncate(12);
        anomalies.sort_by_key(|a| a.index);
    }

    Ok(ThermoSeriesSummary {
        n_samples: n,
        equilibration: eq,
        prod_slope_per_ps: slope,
        prod_secular_drift_rel: drift_rel,
        anomalies,
    })
}
