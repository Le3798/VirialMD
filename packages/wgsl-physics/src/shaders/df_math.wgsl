// Double-float (hi/lo) arithmetic with uniform-backed bitwise algebraic barrier.
// References: Knuth (1969) TwoSum; Dekker (1971) Veltkamp splitting & TwoProd;
// Hida, Li & Bailey (2001) symmetric IEEE-accurate double-float addition.
//
// Requires `@group(0) @binding(0) var<uniform> u: SimUniforms;` in the composed module.

fn no_opt(x: f32) -> f32 {
  return bitcast<f32>(bitcast<u32>(x) ^ u.zero_u32);
}

fn is_nan_or_inf(x: f32) -> bool {
  return (bitcast<u32>(x) & 0x7f800000u) == 0x7f800000u;
}

fn two_sum(a: f32, b: f32) -> vec2<f32> {
  let s = no_opt(a + b);
  let bb = no_opt(s - a);
  let e = no_opt(no_opt(a - no_opt(s - bb)) + no_opt(b - bb));
  return vec2<f32>(s, e);
}

fn quick_two_sum(a: f32, b: f32) -> vec2<f32> {
  let s = no_opt(a + b);
  let e = no_opt(b - no_opt(s - a));
  return vec2<f32>(s, e);
}

// Veltkamp splitting for IEEE-754 binary32 (C = 2^12 + 1 = 4097.0).
fn split_veltkamp(a: f32) -> vec2<f32> {
  let c = no_opt(4097.0 * a);
  let a_big = no_opt(c - a);
  let a_hi = no_opt(c - a_big);
  let a_lo = no_opt(a - a_hi);
  return vec2<f32>(a_hi, a_lo);
}

// Portable exact TwoProd via Veltkamp splitting (never relies on unguaranteed WGSL fma()).
fn two_prod(a: f32, b: f32) -> vec2<f32> {
  let p = no_opt(a * b);
  let sa = split_veltkamp(a);
  let sb = split_veltkamp(b);
  let err1 = no_opt(no_opt(sa.x * sb.x) - p);
  let err2 = no_opt(err1 + no_opt(sa.x * sb.y));
  let err3 = no_opt(err2 + no_opt(sa.y * sb.x));
  let e = no_opt(err3 + no_opt(sa.y * sb.y));
  return vec2<f32>(p, e);
}

// Symmetric IEEE-accurate double-float addition: df_add(a, b) == df_add(b, a) bitwise.
fn df_add(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
  let s = two_sum(a.x, b.x);
  let t = two_sum(a.y, b.y);
  let c = no_opt(s.y + t.x);
  let v = quick_two_sum(s.x, c);
  let w = no_opt(t.y + v.y);
  return quick_two_sum(v.x, w);
}

fn df_neg(a: vec2<f32>) -> vec2<f32> {
  return vec2<f32>(-a.x, -a.y);
}

// Exact antisymmetric subtraction: df_sub(a, b) == -df_sub(b, a) bitwise.
fn df_sub(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
  return df_add(a, df_neg(b));
}

fn df_add_f32(a: vec2<f32>, b: f32) -> vec2<f32> {
  let s = two_sum(a.x, b);
  let lo = no_opt(a.y + s.y);
  return quick_two_sum(s.x, lo);
}

fn df_mul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
  let p = two_prod(a.x, b.x);
  let cross = no_opt(no_opt(a.x * b.y) + no_opt(a.y * b.x));
  return quick_two_sum(p.x, no_opt(p.y + cross));
}

fn df_mul_f32(a: vec2<f32>, b: f32) -> vec2<f32> {
  let p = two_prod(a.x, b);
  return quick_two_sum(p.x, no_opt(p.y + no_opt(a.y * b)));
}

fn df_gt(a: vec2<f32>, b: vec2<f32>) -> bool {
  return (a.x > b.x) || (a.x == b.x && a.y > b.y);
}

fn df_lt(a: vec2<f32>, b: vec2<f32>) -> bool {
  return (a.x < b.x) || (a.x == b.x && a.y < b.y);
}

fn df_ge(a: vec2<f32>, b: vec2<f32>) -> bool {
  return (a.x > b.x) || (a.x == b.x && a.y >= b.y);
}

// Antisymmetric orthorhombic minimum-image convention in hi/lo double-float.
// Assumes primary-box coordinates in [0, L) so |d_in| < L.
fn df_mic_1d(d_in: vec2<f32>, L: vec2<f32>) -> vec2<f32> {
  var d = d_in;
  let half_L = vec2<f32>(0.5 * L.x, 0.5 * L.y);
  let neg_half_L = df_neg(half_L);
  if (df_gt(d, half_L)) {
    d = df_sub(d, L);
  } else if (df_lt(d, neg_half_L)) {
    d = df_add(d, L);
  }
  return d;
}

struct WrapResult {
  val: vec2<f32>,
  img_delta: i32,
};

// Wraps a 1D coordinate into [0, L) in hi/lo double-float and returns the periodic image shift.
fn df_wrap_1d(x_in: vec2<f32>, L: vec2<f32>) -> WrapResult {
  var x = x_in;
  var delta: i32 = 0i;
  let zero_df = vec2<f32>(0.0, 0.0);
  // Bounded loop protects against runaway NaN/Inf while handling multi-box hops.
  for (var iter: u32 = 0u; iter < 16u; iter = iter + 1u) {
    if (df_ge(x, L)) {
      x = df_sub(x, L);
      delta = delta + 1i;
    } else if (df_lt(x, zero_df)) {
      x = df_add(x, L);
      delta = delta - 1i;
    } else {
      break;
    }
  }
  return WrapResult(x, delta);
}

// --- Phase 2b: Upper-Triangular Column-Vector Triclinic Box H & Exact Wigner-Seitz MIC ---
// Frozen convention (ARCHITECTURE.md Section 3.3):
//   H = [a, b, c] = [[lx, xy, xz], [0, ly, yz], [0, 0, lz]]
//   H^-1 rows stored in sim_state.hinv_row_hi / hinv_row_lo;
//   sim_state.hinv_row_hi[0].w stores ws_r2_bound = 0.249 * min(h_perp)^2.

struct Vec3DF {
  x: vec2<f32>,
  y: vec2<f32>,
  z: vec2<f32>,
};

struct WrapBoxResult {
  pos: Vec3DF,
  img_delta: vec3<i32>,
};

struct BoxDF {
  lx: vec2<f32>,
  ly: vec2<f32>,
  lz: vec2<f32>,
  xy: vec2<f32>,
  xz: vec2<f32>,
  yz: vec2<f32>,
  inv00: vec2<f32>,
  inv01: vec2<f32>,
  inv02: vec2<f32>,
  inv11: vec2<f32>,
  inv12: vec2<f32>,
  inv22: vec2<f32>,
  ws_r2_bound: f32,
  is_triclinic: bool,
};

fn make_box_df(
  h_hi: array<vec4<f32>, 3>,
  h_lo: array<vec4<f32>, 3>,
  hinv_hi: array<vec4<f32>, 3>,
  hinv_lo: array<vec4<f32>, 3>
) -> BoxDF {
  return BoxDF(
    vec2<f32>(h_hi[0].x, h_lo[0].x),
    vec2<f32>(h_hi[1].y, h_lo[1].y),
    vec2<f32>(h_hi[2].z, h_lo[2].z),
    vec2<f32>(h_hi[1].x, h_lo[1].x),
    vec2<f32>(h_hi[2].x, h_lo[2].x),
    vec2<f32>(h_hi[2].y, h_lo[2].y),
    vec2<f32>(hinv_hi[0].x, hinv_lo[0].x),
    vec2<f32>(hinv_hi[0].y, hinv_lo[0].y),
    vec2<f32>(hinv_hi[0].z, hinv_lo[0].z),
    vec2<f32>(hinv_hi[1].y, hinv_lo[1].y),
    vec2<f32>(hinv_hi[1].z, hinv_lo[1].z),
    vec2<f32>(hinv_hi[2].z, hinv_lo[2].z),
    hinv_hi[0].w,
    (u.flags & 1u) != 0u
  );
}

// Fractional coordinates s = H^-1 r in hi/lo double-float.
fn df_frac_coords(rx: vec2<f32>, ry: vec2<f32>, rz: vec2<f32>, box_df: BoxDF) -> Vec3DF {
  let sz = df_mul(box_df.inv22, rz);
  if (!box_df.is_triclinic) {
    let sy = df_mul(box_df.inv11, ry);
    let sx = df_mul(box_df.inv00, rx);
    return Vec3DF(sx, sy, sz);
  }
  let sy = df_add(df_mul(box_df.inv11, ry), df_mul(box_df.inv12, rz));
  let sx = df_add(df_add(df_mul(box_df.inv00, rx), df_mul(box_df.inv01, ry)), df_mul(box_df.inv02, rz));
  return Vec3DF(sx, sy, sz);
}

// Exact antisymmetric minimum-image convention for orthorhombic (fast path) and
// reduced triclinic boxes (back-substitution + exact Wigner-Seitz lattice-shift verification).
// Guarantees bitwise antisymmetry: df_mic_raw_vec3(-dr) == -df_mic_raw_vec3(dr) for every vector
// strictly inside the Wigner-Seitz Voronoi cell (and every interacting pair r < h_perp_min / 2).
fn df_mic_raw_vec3(dr_x: vec2<f32>, dr_y: vec2<f32>, dr_z: vec2<f32>, box_df: BoxDF) -> Vec3DF {
  if (!box_df.is_triclinic) {
    return Vec3DF(
      df_mic_1d(dr_x, box_df.lx),
      df_mic_1d(dr_y, box_df.ly),
      df_mic_1d(dr_z, box_df.lz)
    );
  }

  // Step 1: Upper-triangular back-substitution into rectangular brick [-lx/2,lx/2]x[-ly/2,ly/2]x[-lz/2,lz/2]
  let lx = box_df.lx.x;
  let ly = box_df.ly.x;
  let lz = box_df.lz.x;
  let xy = box_df.xy.x;
  let xz = box_df.xz.x;
  let yz = box_df.yz.x;
  let inv_lx = box_df.inv00.x;
  let inv_ly = box_df.inv11.x;
  let inv_lz = box_df.inv22.x;

  var kz = round(dr_z.x * inv_lz);
  var dz = dr_z.x - kz * lz;
  let dy1 = dr_y.x - kz * yz;
  var ky = round(dy1 * inv_ly);
  var dy = dy1 - ky * ly;
  let dx2 = dr_x.x - ky * xy - kz * xz;
  var kx = round(dx2 * inv_lx);
  var dx = dx2 - kx * lx;

  var best_r2 = dx * dx + dy * dy + dz * dz;

  // Step 2: If outside Wigner-Seitz inscribed sphere (0.249 * h_perp_min^2), verify exact
  // shortest periodic image across all adjacent (my, mz) in {-1,0,+1}^2 with exact optimal mx.
  if (best_r2 >= box_df.ws_r2_bound) {
    for (var pass_i: u32 = 0u; pass_i < 4u; pass_i = pass_i + 1u) {
      var improved = false;
      var b_mx: f32 = 0.0;
      var b_my: f32 = 0.0;
      var b_mz: f32 = 0.0;
      var b_dx = dx;
      var b_dy = dy;
      var b_dz = dz;
      for (var mz_i: i32 = -1i; mz_i <= 1i; mz_i = mz_i + 1i) {
        let mz = f32(mz_i);
        let cz = dz - mz * lz;
        for (var my_i: i32 = -1i; my_i <= 1i; my_i = my_i + 1i) {
          if (my_i == 0i && mz_i == 0i) {
            continue;
          }
          let my = f32(my_i);
          let cy = dy - my * ly - mz * yz;
          let cx_raw = dx - my * xy - mz * xz;
          let mx = round(cx_raw * inv_lx);
          let cx = cx_raw - mx * lx;
          let r2 = cx * cx + cy * cy + cz * cz;
          if (r2 < best_r2 * (1.0 - 1e-6) && r2 < best_r2) {
            best_r2 = r2;
            b_mx = mx;
            b_my = my;
            b_mz = mz;
            b_dx = cx;
            b_dy = cy;
            b_dz = cz;
            improved = true;
          }
        }
      }
      if (improved) {
        kx = kx + b_mx;
        ky = ky + b_my;
        kz = kz + b_mz;
        dx = b_dx;
        dy = b_dy;
        dz = b_dz;
      } else {
        break;
      }
    }
  }

  // Step 3: Apply total integer lattice shifts (kx, ky, kz) in hi/lo double-float (exact antisymmetry).
  let out_z = df_sub(dr_z, df_mul_f32(box_df.lz, kz));
  let out_y = df_sub(df_sub(dr_y, df_mul_f32(box_df.ly, ky)), df_mul_f32(box_df.yz, kz));
  let out_x = df_sub(
    df_sub(df_sub(dr_x, df_mul_f32(box_df.lx, kx)), df_mul_f32(box_df.xy, ky)),
    df_mul_f32(box_df.xz, kz)
  );
  return Vec3DF(out_x, out_y, out_z);
}

fn df_mic_vec3(
  ra_hi: vec3<f32>,
  ra_lo: vec3<f32>,
  rb_hi: vec3<f32>,
  rb_lo: vec3<f32>,
  box_df: BoxDF
) -> Vec3DF {
  let dr_x = df_sub(vec2<f32>(ra_hi.x, ra_lo.x), vec2<f32>(rb_hi.x, rb_lo.x));
  let dr_y = df_sub(vec2<f32>(ra_hi.y, ra_lo.y), vec2<f32>(rb_hi.y, rb_lo.y));
  let dr_z = df_sub(vec2<f32>(ra_hi.z, ra_lo.z), vec2<f32>(rb_hi.z, rb_lo.z));
  return df_mic_raw_vec3(dr_x, dr_y, dr_z, box_df);
}

// Wraps a 3D coordinate in hi/lo double-float into the primary parallelepiped s = H^-1 r in [0, 1)^3
// and returns the exact periodic image delta (nx, ny, nz).
fn df_wrap_vec3(rx: vec2<f32>, ry: vec2<f32>, rz: vec2<f32>, box_df: BoxDF) -> WrapBoxResult {
  if (!box_df.is_triclinic) {
    let wx = df_wrap_1d(rx, box_df.lx);
    let wy = df_wrap_1d(ry, box_df.ly);
    let wz = df_wrap_1d(rz, box_df.lz);
    return WrapBoxResult(Vec3DF(wx.val, wy.val, wz.val), vec3<i32>(wx.img_delta, wy.img_delta, wz.img_delta));
  }

  let s0 = df_frac_coords(rx, ry, rz, box_df);
  var nx = i32(floor(s0.x.x));
  var ny = i32(floor(s0.y.x));
  var nz = i32(floor(s0.z.x));

  var out_z = df_sub(rz, df_mul_f32(box_df.lz, f32(nz)));
  var out_y = df_sub(df_sub(ry, df_mul_f32(box_df.ly, f32(ny))), df_mul_f32(box_df.yz, f32(nz)));
  var out_x = df_sub(
    df_sub(df_sub(rx, df_mul_f32(box_df.lx, f32(nx))), df_mul_f32(box_df.xy, f32(ny))),
    df_mul_f32(box_df.xz, f32(nz))
  );

  // Double-float boundary polish (eliminates f32 floor/rounding-to-1.0 edge drift).
  let zero_df = vec2<f32>(0.0, 0.0);
  let one_df = vec2<f32>(1.0, 0.0);
  for (var iter: u32 = 0u; iter < 4u; iter = iter + 1u) {
    var changed = false;
    if (df_lt(out_z, zero_df)) {
      nz = nz - 1i;
      out_z = df_add(out_z, box_df.lz);
      out_y = df_add(out_y, box_df.yz);
      out_x = df_add(out_x, box_df.xz);
      changed = true;
    } else if (df_ge(out_z, box_df.lz)) {
      nz = nz + 1i;
      out_z = df_sub(out_z, box_df.lz);
      out_y = df_sub(out_y, box_df.yz);
      out_x = df_sub(out_x, box_df.xz);
      changed = true;
    }
    let sy = df_add(df_mul(box_df.inv11, out_y), df_mul(box_df.inv12, out_z));
    if (df_lt(sy, zero_df)) {
      ny = ny - 1i;
      out_y = df_add(out_y, box_df.ly);
      out_x = df_add(out_x, box_df.xy);
      changed = true;
    } else if (df_ge(sy, one_df)) {
      ny = ny + 1i;
      out_y = df_sub(out_y, box_df.ly);
      out_x = df_sub(out_x, box_df.xy);
      changed = true;
    }
    let sx = df_add(
      df_add(df_mul(box_df.inv00, out_x), df_mul(box_df.inv01, out_y)),
      df_mul(box_df.inv02, out_z)
    );
    if (df_lt(sx, zero_df)) {
      nx = nx - 1i;
      out_x = df_add(out_x, box_df.lx);
      changed = true;
    } else if (df_ge(sx, one_df)) {
      nx = nx + 1i;
      out_x = df_sub(out_x, box_df.lx);
      changed = true;
    }
    if (!changed) {
      break;
    }
  }

  return WrapBoxResult(Vec3DF(out_x, out_y, out_z), vec3<i32>(nx, ny, nz));
}
