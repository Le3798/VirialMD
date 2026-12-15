// Stateless Counter-Based PRNG: Philox4x32-10 (Salmon et al., SC'11).
// Deterministic across threads, workgroups, and checkpoint resumes.
// Includes exact 32x32->64-bit unsigned multiplication (portable WGSL),
// Box-Muller normal variates, and Marsaglia-Tsang (2000) exact Gamma/Chi-squared sampling.

const PHILOX_M0: u32 = 0xD2511F53u;
const PHILOX_M1: u32 = 0xCD9E8D57u;
const PHILOX_W0: u32 = 0x9E3779B9u;
const PHILOX_W1: u32 = 0xBB67AE85u;
const PHILOX_TWO_PI: f32 = 6.28318530717958647692;

// Exact 32x32 -> 64-bit unsigned multiply returning vec2<u32>(lo, hi).
fn mul_u32_64(a: u32, b: u32) -> vec2<u32> {
  let a_lo = a & 0xFFFFu;
  let a_hi = a >> 16u;
  let b_lo = b & 0xFFFFu;
  let b_hi = b >> 16u;

  let p0 = a_lo * b_lo;
  let p1 = a_lo * b_hi;
  let p2 = a_hi * b_lo;
  let p3 = a_hi * b_hi;

  let mid1 = (p0 >> 16u) + (p1 & 0xFFFFu) + (p2 & 0xFFFFu);
  let lo = (p0 & 0xFFFFu) | ((mid1 & 0xFFFFu) << 16u);
  let hi = p3 + (p1 >> 16u) + (p2 >> 16u) + (mid1 >> 16u);
  return vec2<u32>(lo, hi);
}

fn philox4x32_round(ctr: vec4<u32>, key: vec2<u32>) -> vec4<u32> {
  let p0 = mul_u32_64(PHILOX_M0, ctr.x);
  let p1 = mul_u32_64(PHILOX_M1, ctr.z);
  return vec4<u32>(
    p1.y ^ ctr.y ^ key.x,
    p1.x,
    p0.y ^ ctr.w ^ key.y,
    p0.x
  );
}

fn philox4x32_10(ctr_in: vec4<u32>, key_in: vec2<u32>) -> vec4<u32> {
  var c = ctr_in;
  var k = key_in;
  for (var r: u32 = 0u; r < 10u; r = r + 1u) {
    c = philox4x32_round(c, k);
    k = vec2<u32>(k.x + PHILOX_W0, k.y + PHILOX_W1);
  }
  return c;
}

// Maps u32 strictly into open interval (0, 1) so log(u) is always finite.
fn u32_to_open01(x: u32) -> f32 {
  return (f32(x) + 0.5) * 2.3283064365386963e-10;
}

// Generates 4 independent standard normal N(0, 1) variates via Box-Muller.
fn philox_normal4(ctr: vec4<u32>, key: vec2<u32>) -> vec4<f32> {
  let r = philox4x32_10(ctr, key);
  let u0 = max(u32_to_open01(r.x), 1e-30);
  let u1 = u32_to_open01(r.y);
  let u2 = max(u32_to_open01(r.z), 1e-30);
  let u3 = u32_to_open01(r.w);

  let rad0 = sqrt(-2.0 * log(u0));
  let ang0 = PHILOX_TWO_PI * u1;
  let rad1 = sqrt(-2.0 * log(u2));
  let ang1 = PHILOX_TWO_PI * u3;

  return vec4<f32>(
    rad0 * cos(ang0),
    rad0 * sin(ang0),
    rad1 * cos(ang1),
    rad1 * sin(ang1)
  );
}

// Exact Chi-squared(df) sample via Marsaglia & Tsang (2000) Gamma(df/2, 1) rejection sampling.
// Used by the 1-thread GPU V-rescale thermostat control kernel.
fn philox_chi2(df: f32, step_lo: u32, step_hi: u32, stream_id: u32, key: vec2<u32>) -> f32 {
  if (df <= 0.0) {
    return 0.0;
  }
  if (df < 1.5) {
    let n = philox_normal4(vec4<u32>(step_lo, step_hi, stream_id, 0u), key);
    return n.x * n.x;
  }
  if (df < 2.5) {
    let n = philox_normal4(vec4<u32>(step_lo, step_hi, stream_id, 0u), key);
    return n.x * n.x + n.y * n.y;
  }
  let alpha = 0.5 * df;
  let d = alpha - (1.0 / 3.0);
  let c = 1.0 / sqrt(9.0 * d);

  for (var iter: u32 = 0u; iter < 64u; iter = iter + 1u) {
    let raw = philox4x32_10(vec4<u32>(step_lo, step_hi, stream_id, iter + 1u), key);
    let u_bm0 = max(u32_to_open01(raw.x), 1e-30);
    let u_bm1 = u32_to_open01(raw.y);
    let z = sqrt(-2.0 * log(u_bm0)) * cos(PHILOX_TWO_PI * u_bm1);
    let t = 1.0 + c * z;
    if (t <= 0.0) {
      continue;
    }
    let v = t * t * t;
    let u_acc = max(u32_to_open01(raw.z), 1e-30);
    let z2 = z * z;
    if (u_acc < 1.0 - 0.0331 * z2 * z2) {
      return 2.0 * d * v;
    }
    if (log(u_acc) < 0.5 * z2 + d * (1.0 - v + log(v))) {
      return 2.0 * d * v;
    }
  }
  return df;
}
