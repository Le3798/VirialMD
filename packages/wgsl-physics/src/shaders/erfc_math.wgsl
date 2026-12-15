// Accurate single-precision erfc(x) and erf(x) for x >= 0 (Fennell-Gezelter DSF & Phase 2b SPME).
// - Abramowitz & Stegun 7.1.26 rational polynomial for erfc(x) (max abs error < 1.5e-7).
// - Direct power series for erf(x) when x < 0.5 to avoid 1 - erfc(x) catastrophic cancellation.

const TWO_OVER_SQRT_PI: f32 = 1.1283791670955126;
const INV_SQRT_PI: f32 = 0.564189613;
const INV_SQRT_PI_LO: f32 = -2.93176914e-8;

fn erfc_f32(x: f32) -> f32 {
  let ax = abs(x);
  let denom = 1.0 + 0.3275911 * ax;
  let t0 = 1.0 / denom;
  let t = t0 + t0 * (1.0 - denom * t0);
  let poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
  let res = poly * exp(-ax * ax);
  return select(2.0 - res, res, x >= 0.0);
}

// Double-float reciprocal: 1 / b via 2 Newton steps in df (accurate to ~1e-13).
fn df_recip(b: vec2<f32>) -> vec2<f32> {
  let y0 = 1.0 / b.x;
  let r1 = df_sub(vec2<f32>(1.0, 0.0), df_mul_f32(b, y0));
  let y1 = df_add(vec2<f32>(y0, 0.0), df_mul_f32(r1, y0));
  let r2 = df_sub(vec2<f32>(1.0, 0.0), df_mul(b, y1));
  return df_add(y1, df_mul(y1, r2));
}

// Double-float exp(z) via range reduction z = k*ln(2) + r (|r| <= ln(2)/2) and degree-9 Taylor series.
fn df_exp(z: vec2<f32>) -> vec2<f32> {
  let k_f = round(z.x * 1.44269504);
  let ln2_df = vec2<f32>(0.693147182, -1.90465421e-9);
  let r = df_sub(z, df_mul_f32(ln2_df, k_f));
  // Degree-9 Horner evaluation of exp(r) in df
  var p = vec2<f32>(2.7557319e-6, 0.0);                          // 1/9!
  p = df_add(vec2<f32>(2.4801587e-5, 0.0), df_mul(r, p));        // 1/8!
  p = df_add(vec2<f32>(1.9841270e-4, 0.0), df_mul(r, p));        // 1/7!
  p = df_add(vec2<f32>(1.3888889e-3, 0.0), df_mul(r, p));        // 1/6!
  p = df_add(vec2<f32>(8.3333338e-3, -4.346172e-10), df_mul(r, p)); // 1/5!
  p = df_add(vec2<f32>(0.0416666679, -1.24176344e-9), df_mul(r, p)); // 1/4!
  p = df_add(vec2<f32>(0.166666672, -4.96705375e-9), df_mul(r, p));  // 1/3!
  p = df_add(vec2<f32>(0.5, 0.0), df_mul(r, p));                 // 1/2!
  p = df_add(vec2<f32>(1.0, 0.0), df_mul(r, p));                 // 1/1!
  p = df_add(vec2<f32>(1.0, 0.0), df_mul(r, p));                 // 1/0!
  let scale = exp2(k_f);
  return vec2<f32>(p.x * scale, p.y * scale);
}

// Double-float evaluation of Abramowitz & Stegun 7.1.26 erfc(x) (zero ULP drift on repeated short bonds).
fn erfc_as_df(x: vec2<f32>) -> vec2<f32> {
  let neg = x.x < 0.0;
  let ax = select(x, df_neg(x), neg);
  let p_c = vec2<f32>(0.327591091, 8.60557581e-9);
  let a1 = vec2<f32>(0.254829586, 6.44778453e-9);
  let a2 = vec2<f32>(-0.284496725, -1.13944401e-8);
  let a3 = vec2<f32>(1.42141378, -3.82587295e-8);
  let a4 = vec2<f32>(-1.45315206, 3.35087265e-8);
  let a5 = vec2<f32>(1.06140542, 8.69665495e-9);

  let denom = df_add(vec2<f32>(1.0, 0.0), df_mul(p_c, ax));
  let t = df_recip(denom);
  var poly = df_add(a4, df_mul(t, a5));
  poly = df_add(a3, df_mul(t, poly));
  poly = df_add(a2, df_mul(t, poly));
  poly = df_add(a1, df_mul(t, poly));
  poly = df_mul(t, poly);

  let neg_x2 = df_neg(df_mul(ax, ax));
  let res = df_mul(poly, df_exp(neg_x2));
  if (neg) {
    return df_sub(vec2<f32>(2.0, 0.0), res);
  }
  return res;
}

fn erf_f32(x: f32) -> f32 {
  let ax = abs(x);
  if (ax < 0.5) {
    let x2 = ax * ax;
    // Alternating Maclaurin series: erf(x) = (2/sqrt(pi)) * x * sum_{n=0}^6 (-x^2)^n / (n! * (2n+1))
    // Truncation error at x=0.5 is < 2e-9 (well below f32 ULP).
    let s = 1.0
      - x2 * (0.33333334
      - x2 * (0.10000000
      - x2 * (0.023809524
      - x2 * (0.0046296296
      - x2 * (0.00075757576
      - x2 * 0.00010683761)))));
    let r = TWO_OVER_SQRT_PI * ax * s;
    return select(-r, r, x >= 0.0);
  }
  let r = 1.0 - erfc_f32(ax);
  return select(-r, r, x >= 0.0);
}

// High-accuracy Cody (1969) rational Chebyshev approximation for erfc(x) in double-float
// (< 1e-12 relative error on [0, 9]; prevents cancellation bias in SPME direct & excluded Coulomb).
fn erfc_cody_df(x: vec2<f32>) -> vec2<f32> {
  let neg = x.x < 0.0;
  let ax = select(x, df_neg(x), neg);

  var res: vec2<f32>;
  if (ax.x <= 0.46875) {
    let x2 = df_mul(ax, ax);
    var num = df_mul(vec2<f32>(0.185777709, -2.7034508e-09), x2);
    var den = x2;
    num = df_mul(df_add(num, vec2<f32>(3.16112375, -8.72342909e-09)), x2);
    den = df_mul(df_add(den, vec2<f32>(23.6012917, -7.04150011e-07)), x2);
    num = df_mul(df_add(num, vec2<f32>(113.864151, 3.15007355e-06)), x2);
    den = df_mul(df_add(den, vec2<f32>(244.024643, -5.00989154e-06)), x2);
    num = df_mul(df_add(num, vec2<f32>(377.485229, 8.19311481e-06)), x2);
    den = df_mul(df_add(den, vec2<f32>(1282.61658, -5.1071067e-05)), x2);
    num = df_add(num, vec2<f32>(3209.37769, -9.64084029e-05));
    den = df_add(den, vec2<f32>(2844.23682, 1.70329204e-05));
    let erf_v = df_mul(ax, df_mul(num, df_recip(den)));
    if (neg) {
      return df_add(vec2<f32>(1.0, 0.0), erf_v);
    }
    return df_sub(vec2<f32>(1.0, 0.0), erf_v);
  } else if (ax.x <= 4.0) {
    var num = df_mul(vec2<f32>(2.15311537e-08, -2.01370159e-16), ax);
    var den = ax;
    num = df_mul(df_add(num, vec2<f32>(0.56418848, 1.66114731e-08)), ax);
    den = df_mul(df_add(den, vec2<f32>(15.7449265, -3.41926892e-07)), ax);
    num = df_mul(df_add(num, vec2<f32>(8.8831501, -3.06319635e-07)), ax);
    den = df_mul(df_add(den, vec2<f32>(117.693954, -3.57646104e-06)), ax);
    num = df_mul(df_add(num, vec2<f32>(66.119194, -3.39362009e-06)), ax);
    den = df_mul(df_add(den, vec2<f32>(537.181091, 1.05534164e-05)), ax);
    num = df_mul(df_add(num, vec2<f32>(298.635132, 6.36146251e-06)), ax);
    den = df_mul(df_add(den, vec2<f32>(1621.38953, 4.81995012e-05)), ax);
    num = df_mul(df_add(num, vec2<f32>(881.952209, 1.17691125e-05)), ax);
    den = df_mul(df_add(den, vec2<f32>(3290.79932, -8.06727912e-05)), ax);
    num = df_mul(df_add(num, vec2<f32>(1712.04761, 5.2121959e-06)), ax);
    den = df_mul(df_add(den, vec2<f32>(4362.61914, -5.04817508e-05)), ax);
    num = df_mul(df_add(num, vec2<f32>(2051.07837, 8.68544703e-06)), ax);
    den = df_mul(df_add(den, vec2<f32>(3439.36768, -1.63752838e-06)), ax);
    num = df_add(num, vec2<f32>(1230.33936, -6.70752797e-07));
    den = df_add(den, vec2<f32>(1230.33936, -6.65000471e-07));
    let ex = df_exp(df_neg(df_mul(ax, ax)));
    res = df_mul(ex, df_mul(num, df_recip(den)));
  } else {
    let inv_x2 = df_recip(df_mul(ax, ax));
    var num = df_mul(vec2<f32>(0.0163153876, -4.24615204e-10), inv_x2);
    var den = inv_x2;
    num = df_mul(df_add(num, vec2<f32>(0.305326641, -5.64469405e-09)), inv_x2);
    den = df_mul(df_add(den, vec2<f32>(2.56852031, -1.15251069e-07)), inv_x2);
    num = df_mul(df_add(num, vec2<f32>(0.360344887, 1.31700197e-08)), inv_x2);
    den = df_mul(df_add(den, vec2<f32>(1.87295282, 3.10529167e-08)), inv_x2);
    num = df_mul(df_add(num, vec2<f32>(0.12578173, -3.70616116e-09)), inv_x2);
    den = df_mul(df_add(den, vec2<f32>(0.527905107, -3.59306629e-09)), inv_x2);
    num = df_mul(df_add(num, vec2<f32>(0.0160837844, 7.47325479e-10)), inv_x2);
    den = df_mul(df_add(den, vec2<f32>(0.060518343, -1.68916281e-09)), inv_x2);
    num = df_add(num, vec2<f32>(0.000658749137, 2.4456083e-11));
    den = df_add(den, vec2<f32>(0.00233520498, 5.89174976e-13));
    let ex = df_exp(df_neg(df_mul(ax, ax)));
    let inv_sqrt_pi_df = vec2<f32>(INV_SQRT_PI, INV_SQRT_PI_LO);
    let inner = df_sub(inv_sqrt_pi_df, df_mul(inv_x2, df_mul(num, df_recip(den))));
    res = df_mul(df_mul(ex, df_recip(ax)), inner);
  }
  if (neg) {
    return df_sub(vec2<f32>(2.0, 0.0), res);
  }
  return res;
}

// High-accuracy erf(x) in double-float (exact small-x rational, zero 1-erfc cancellation).
fn erf_cody_df(x: vec2<f32>) -> vec2<f32> {
  let neg = x.x < 0.0;
  let ax = select(x, df_neg(x), neg);
  var res: vec2<f32>;
  if (ax.x <= 0.46875) {
    let x2 = df_mul(ax, ax);
    var num = df_mul(vec2<f32>(0.185777709, -2.7034508e-09), x2);
    var den = x2;
    num = df_mul(df_add(num, vec2<f32>(3.16112375, -8.72342909e-09)), x2);
    den = df_mul(df_add(den, vec2<f32>(23.6012917, -7.04150011e-07)), x2);
    num = df_mul(df_add(num, vec2<f32>(113.864151, 3.15007355e-06)), x2);
    den = df_mul(df_add(den, vec2<f32>(244.024643, -5.00989154e-06)), x2);
    num = df_mul(df_add(num, vec2<f32>(377.485229, 8.19311481e-06)), x2);
    den = df_mul(df_add(den, vec2<f32>(1282.61658, -5.1071067e-05)), x2);
    num = df_add(num, vec2<f32>(3209.37769, -9.64084029e-05));
    den = df_add(den, vec2<f32>(2844.23682, 1.70329204e-05));
    res = df_mul(ax, df_mul(num, df_recip(den)));
  } else {
    res = df_sub(vec2<f32>(1.0, 0.0), erfc_cody_df(ax));
  }
  return select(res, df_neg(res), neg);
}

// Fast f32 Cody erfc with exact ysq=floor(16x)/16 split (< 1e-6 rel err on [0,5]).
fn erfc_cody_f32(x: f32) -> f32 {
  let ax = abs(x);
  if (ax <= 0.46875) {
    let x2 = ax * ax;
    let num = (((0.185777709 * x2 + 3.16112375) * x2 + 113.864151) * x2 + 377.485229) * x2 + 3209.37769;
    let den = (((x2 + 23.6012917) * x2 + 244.024643) * x2 + 1282.61658) * x2 + 2844.23682;
    let erf_v = ax * (num / den);
    return select(1.0 + erf_v, 1.0 - erf_v, x >= 0.0);
  }
  let ysq = floor(ax * 16.0) * 0.0625;
  let ex = exp(-ysq * ysq) * exp(-(ax - ysq) * (ax + ysq));
  var res: f32;
  if (ax <= 4.0) {
    let num = (((((((2.15311537e-8 * ax + 0.564188480) * ax + 8.88314915) * ax + 66.1191940) * ax + 298.635132) * ax + 881.952209) * ax + 1712.04761) * ax + 2051.07837) * ax + 1230.33936;
    let den = (((((((ax + 15.7449265) * ax + 117.693954) * ax + 537.181091) * ax + 1621.38953) * ax + 3290.79932) * ax + 4362.61914) * ax + 3439.36768) * ax + 1230.33936;
    res = ex * (num / den);
  } else {
    let inv_x2 = 1.0 / (ax * ax);
    let num = ((((0.0163153876 * inv_x2 + 0.305326641) * inv_x2 + 0.360344887) * inv_x2 + 0.125781715) * inv_x2 + 0.0160837844) * inv_x2 + 6.58749137e-4;
    let den = ((((inv_x2 + 2.56852007) * inv_x2 + 1.87295282) * inv_x2 + 0.527905107) * inv_x2 + 0.0605183430) * inv_x2 + 2.33520498e-3;
    res = (ex / ax) * (INV_SQRT_PI - inv_x2 * (num / den));
  }
  return select(2.0 - res, res, x >= 0.0);
}
