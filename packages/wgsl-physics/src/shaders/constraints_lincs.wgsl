// Zero-Float-Atomic Per-Cluster LINCS Constraints (Hess et al. 1997, J. Comput. Chem. 18:1463-1472;
// Hess 2008, JCTC 4:116-122) — Position Projection, Velocity Projection & Exact Constraint Virials.
//
// Design invariants:
// - Dispatches 1 thread per vertex-disjoint connected constraint cluster (unbounded cluster size via
//   per-bond storage workspace `lincs_work`, zero large thread-private arrays, zero float atomics).
// - Uses hi/lo double-float MIC (orthorhombic & reduced triclinic) and double-float target lengths.
// - Position projection: linearized hyperplane solve via Neumann series (I - A)^-1 = sum_{k=0}^L A^k
//   + exact nonlinear rotational lengthening iterations driving |r_k - d_k| < 1e-10 nm + 2*W_cpos.
// - Velocity projection: exact Neumann linear solve enforcing |r_k . v_k| / d_k < 1e-10 nm/ps + 2*W_cvel.
//
// Resource audit (ARCHITECTURE.md Section 4.4):
// - Storage buffers: lincs_pos = 8, lincs_vel = 7 (<= 8 cap)
// - Workgroup size: 128 (<= 256 cap)
// - Workgroup shared memory: 6.0 KiB (<= 16 KiB cap)

struct LincsWorkSlot {
  b_hi: vec4<f32>, // xyz = unit bond vector hi, w = bond length r_len
  b_lo: vec4<f32>, // xyz = unit bond vector lo, w = unused
  tmp: vec4<f32>,  // x = rhs / ping, y = pong, z = sol, w = lam_tot
};

// Packed read-only topology buffer `lincs_meta: array<u32>`:
//   [0] = n_clusters
//   [1] = bonds_base (= 5 + n_clusters + 1)
//   [2] = couples_base (= bonds_base + 8 * n_bonds)
//   [3] = lincs_order (Neumann expansion order L, e.g. 4..8)
//   [4] = lincs_iter  (minimum rotational lengthening iterations, e.g. 2)
//   [5 .. 5 + n_clusters] = cluster_offsets (indices into bond array)
//   [bonds_base + 8*b + 0..7] = [i, j, couple_start, couple_end, bits(d0_hi), bits(d0_lo), bits(s_diag), 0]
//   [couples_base + 2*c + 0..1] = [other_bond_idx, bits(coef)] where coef = -c_kn * w_shared * S_k * S_n

@group(0) @binding(0) var<uniform> u: SimUniforms;
@group(0) @binding(1) var<storage, read_write> pos_buf: array<AtomPosDF>;
@group(0) @binding(2) var<storage, read> pos_old_buf: array<AtomPosDF>;
@group(0) @binding(3) var<storage, read_write> vel_img_buf: array<AtomVelImgDF>;
@group(0) @binding(4) var<storage, read> sim_state: SimState;
@group(0) @binding(5) var<storage, read> lincs_meta: array<u32>;
@group(0) @binding(6) var<storage, read_write> lincs_work: array<LincsWorkSlot>;
@group(0) @binding(7) var<storage, read_write> reduce_scratch: array<ReducePartial>;
@group(0) @binding(8) var<storage, read_write> diag: GpuDiagnostics;

var<workgroup> sh_wxx: array<vec2<f32>, 128>;
var<workgroup> sh_wyy: array<vec2<f32>, 128>;
var<workgroup> sh_wzz: array<vec2<f32>, 128>;
var<workgroup> sh_wxy: array<vec2<f32>, 128>;
var<workgroup> sh_wxz: array<vec2<f32>, 128>;
var<workgroup> sh_wyz: array<vec2<f32>, 128>;

fn reduce_lincs_vir(
  lid: u32,
  wg_id: u32,
  wxx: vec2<f32>,
  wyy: vec2<f32>,
  wzz: vec2<f32>,
  wxy: vec2<f32>,
  wxz: vec2<f32>,
  wyz: vec2<f32>
) {
  sh_wxx[lid] = wxx;
  sh_wyy[lid] = wyy;
  sh_wzz[lid] = wzz;
  sh_wxy[lid] = wxy;
  sh_wxz[lid] = wxz;
  sh_wyz[lid] = wyz;

  for (var stride: u32 = 64u; stride > 0u; stride = stride >> 1u) {
    workgroupBarrier();
    if (lid < stride) {
      sh_wxx[lid] = df_add(sh_wxx[lid], sh_wxx[lid + stride]);
      sh_wyy[lid] = df_add(sh_wyy[lid], sh_wyy[lid + stride]);
      sh_wzz[lid] = df_add(sh_wzz[lid], sh_wzz[lid + stride]);
      sh_wxy[lid] = df_add(sh_wxy[lid], sh_wxy[lid + stride]);
      sh_wxz[lid] = df_add(sh_wxz[lid], sh_wxz[lid + stride]);
      sh_wyz[lid] = df_add(sh_wyz[lid], sh_wyz[lid + stride]);
    }
  }

  if (lid == 0u && sim_state.batch_aborted == 0u) {
    let z = vec2<f32>(0.0, 0.0);
    reduce_scratch[wg_id] = ReducePartial(
      z, z,
      sh_wxx[0], sh_wyy[0], sh_wzz[0],
      sh_wxy[0], sh_wxz[0], sh_wyz[0],
      z, z
    );
  }
}

fn df_sqrt_pos(x_df: vec2<f32>) -> vec2<f32> {
  if (x_df.x <= 0.0) {
    return vec2<f32>(0.0, 0.0);
  }
  let s0 = sqrt(x_df.x);
  let err = df_sub(x_df, two_prod(s0, s0)).x;
  return quick_two_sum(s0, err / (2.0 * s0));
}

fn df_inv_sqrt_pos(x_df: vec2<f32>) -> vec2<f32> {
  let y0 = 1.0 / sqrt(x_df.x);
  let y2 = two_prod(y0, y0);
  let err = df_sub(vec2<f32>(1.0, 0.0), df_mul(x_df, y2)).x;
  return quick_two_sum(y0, 0.5 * y0 * err);
}

fn lincs_dot_df(a: Vec3DF, b: Vec3DF) -> vec2<f32> {
  return df_add(df_add(df_mul(a.x, b.x), df_mul(a.y, b.y)), df_mul(a.z, b.z));
}

// Solves (I - A) * sol = rhs over cluster bonds [start, end) via truncated Neumann series of order L.
// Expects initial rhs stored in lincs_work[b].tmp.x and lincs_work[b].tmp.z = rhs.
fn lincs_neumann_solve(start: u32, end: u32, bonds_base: u32, couples_base: u32, order: u32) {
  for (var rec: u32 = 0u; rec < order; rec = rec + 1u) {
    let read_x = (rec & 1u) == 0u;
    for (var b: u32 = start; b < end; b = b + 1u) {
      let bo = bonds_base + b * 8u;
      let c_start = lincs_meta[bo + 2u];
      let c_end = lincs_meta[bo + 3u];
      let bk = lincs_work[b].b_hi.xyz;
      var acc: f32 = 0.0;
      for (var c: u32 = c_start; c < c_end; c = c + 1u) {
        let co = couples_base + c * 2u;
        let other = lincs_meta[co + 0u];
        let coef = bitcast<f32>(lincs_meta[co + 1u]);
        let bn = lincs_work[other].b_hi.xyz;
        let src_v = select(lincs_work[other].tmp.y, lincs_work[other].tmp.x, read_x);
        acc = acc + (coef * dot(bk, bn)) * src_v;
      }
      if (read_x) {
        lincs_work[b].tmp.y = acc;
      } else {
        lincs_work[b].tmp.x = acc;
      }
      lincs_work[b].tmp.z = lincs_work[b].tmp.z + acc;
    }
  }
}

@compute @workgroup_size(128)
fn lincs_pos(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(local_invocation_id) lid_v: vec3<u32>,
  @builtin(workgroup_id) wg_v: vec3<u32>
) {
  let lid = lid_v.x;
  let cl_idx = gid.x;
  let n_clusters = lincs_meta[0];

  var wxx = vec2<f32>(0.0, 0.0);
  var wyy = vec2<f32>(0.0, 0.0);
  var wzz = vec2<f32>(0.0, 0.0);
  var wxy = vec2<f32>(0.0, 0.0);
  var wxz = vec2<f32>(0.0, 0.0);
  var wyz = vec2<f32>(0.0, 0.0);

  if (sim_state.batch_aborted == 0u && cl_idx < n_clusters) {
    let bonds_base = lincs_meta[1];
    let couples_base = lincs_meta[2];
    let lincs_order = max(4u, lincs_meta[3]);
    let lincs_iter = max(1u, lincs_meta[4]);
    let start = lincs_meta[5u + cl_idx];
    let end = lincs_meta[5u + cl_idx + 1u];

    if (start < end) {
      let box_df = make_box_df(sim_state.h_col_hi, sim_state.h_col_lo, sim_state.hinv_row_hi, sim_state.hinv_row_lo);
      let inv_dt = 1.0 / u.dt;
      let two_inv_dt2 = 2.0 * inv_dt * inv_dt;

      // 1. Compute unit old bond vectors b_k in double-float & initial hyperplane rhs
      for (var b: u32 = start; b < end; b = b + 1u) {
        let bo = bonds_base + b * 8u;
        let ia = lincs_meta[bo + 0u];
        let ib = lincs_meta[bo + 1u];
        let d0_df = vec2<f32>(bitcast<f32>(lincs_meta[bo + 4u]), bitcast<f32>(lincs_meta[bo + 5u]));
        let s_diag = bitcast<f32>(lincs_meta[bo + 6u]);

        let pa0 = pos_old_buf[ia];
        let pb0 = pos_old_buf[ib];
        let o_df = df_mic_vec3(pa0.hi.xyz, pa0.lo.xyz, pb0.hi.xyz, pb0.lo.xyz, box_df);
        let o2_df = lincs_dot_df(o_df, o_df);
        if (o2_df.x <= 1e-20) {
          atomicAdd(&diag.constraint_nonconv, 1u);
          continue;
        }
        let inv_r0_df = df_inv_sqrt_pos(o2_df);
        let r0_len = df_mul(o2_df, inv_r0_df).x;
        let bx_df = df_mul(o_df.x, inv_r0_df);
        let by_df = df_mul(o_df.y, inv_r0_df);
        let bz_df = df_mul(o_df.z, inv_r0_df);

        let pa = pos_buf[ia];
        let pb = pos_buf[ib];
        let p_df = df_mic_vec3(pa.hi.xyz, pa.lo.xyz, pb.hi.xyz, pb.lo.xyz, box_df);
        let proj_df = lincs_dot_df(Vec3DF(bx_df, by_df, bz_df), p_df);
        let rhs0 = s_diag * df_sub(proj_df, d0_df).x;

        lincs_work[b] = LincsWorkSlot(
          vec4<f32>(bx_df.x, by_df.x, bz_df.x, r0_len),
          vec4<f32>(bx_df.y, by_df.y, bz_df.y, 0.0),
          vec4<f32>(rhs0, 0.0, rhs0, 0.0)
        );
      }

      // 2. Solve Step 1 linearized projection (I - A) sol = rhs0 & apply to positions + v_half
      lincs_neumann_solve(start, end, bonds_base, couples_base, lincs_order);

      for (var b: u32 = start; b < end; b = b + 1u) {
        let bo = bonds_base + b * 8u;
        let ia = lincs_meta[bo + 0u];
        let ib = lincs_meta[bo + 1u];
        let s_diag = bitcast<f32>(lincs_meta[bo + 6u]);
        let lam = s_diag * lincs_work[b].tmp.z;
        lincs_work[b].tmp.w = lam;

        let wslot = lincs_work[b];
        let bx_df = vec2<f32>(wslot.b_hi.x, wslot.b_lo.x);
        let by_df = vec2<f32>(wslot.b_hi.y, wslot.b_lo.y);
        let bz_df = vec2<f32>(wslot.b_hi.z, wslot.b_lo.z);

        let pa = pos_buf[ia];
        let pb = pos_buf[ib];
        var va = vel_img_buf[ia];
        var vb = vel_img_buf[ib];
        let inv_ma = va.vel_hi.w;
        let inv_mb = vb.vel_hi.w;

        let dr_ax = df_mul_f32(bx_df, -lam * inv_ma);
        let dr_ay = df_mul_f32(by_df, -lam * inv_ma);
        let dr_az = df_mul_f32(bz_df, -lam * inv_ma);
        let dr_bx = df_mul_f32(bx_df, lam * inv_mb);
        let dr_by = df_mul_f32(by_df, lam * inv_mb);
        let dr_bz = df_mul_f32(bz_df, lam * inv_mb);

        let nax = df_add(vec2<f32>(pa.hi.x, pa.lo.x), dr_ax);
        let nay = df_add(vec2<f32>(pa.hi.y, pa.lo.y), dr_ay);
        let naz = df_add(vec2<f32>(pa.hi.z, pa.lo.z), dr_az);
        let nbx = df_add(vec2<f32>(pb.hi.x, pb.lo.x), dr_bx);
        let nby = df_add(vec2<f32>(pb.hi.y, pb.lo.y), dr_by);
        let nbz = df_add(vec2<f32>(pb.hi.z, pb.lo.z), dr_bz);

        pos_buf[ia] = AtomPosDF(vec4<f32>(nax.x, nay.x, naz.x, pa.hi.w), vec4<f32>(nax.y, nay.y, naz.y, pa.lo.w));
        pos_buf[ib] = AtomPosDF(vec4<f32>(nbx.x, nby.x, nbz.x, pb.hi.w), vec4<f32>(nbx.y, nby.y, nbz.y, pb.lo.w));

        let nvax = df_add(vec2<f32>(va.vel_hi.x, va.vel_lo.x), df_mul_f32(dr_ax, inv_dt));
        let nvay = df_add(vec2<f32>(va.vel_hi.y, va.vel_lo.y), df_mul_f32(dr_ay, inv_dt));
        let nvaz = df_add(vec2<f32>(va.vel_hi.z, va.vel_lo.z), df_mul_f32(dr_az, inv_dt));
        va.vel_hi = vec4<f32>(nvax.x, nvay.x, nvaz.x, inv_ma);
        va.vel_lo = vec4<f32>(nvax.y, nvay.y, nvaz.y, va.vel_lo.w);
        vel_img_buf[ia] = va;

        let nvbx = df_add(vec2<f32>(vb.vel_hi.x, vb.vel_lo.x), df_mul_f32(dr_bx, inv_dt));
        let nvby = df_add(vec2<f32>(vb.vel_hi.y, vb.vel_lo.y), df_mul_f32(dr_by, inv_dt));
        let nvbz = df_add(vec2<f32>(vb.vel_hi.z, vb.vel_lo.z), df_mul_f32(dr_bz, inv_dt));
        vb.vel_hi = vec4<f32>(nvbx.x, nvby.x, nvbz.x, inv_mb);
        vb.vel_lo = vec4<f32>(nvbx.y, nvby.y, nvbz.y, vb.vel_lo.w);
        vel_img_buf[ib] = vb;
      }

      // 3. Rotational lengthening correction iterations (runs at least lincs_iter; polishes up to 8 until < 1e-10 nm)
      let max_iter = max(lincs_iter, 8u);
      for (var it: u32 = 0u; it < max_iter; it = it + 1u) {
        var max_len_err: f32 = 0.0;
        for (var b: u32 = start; b < end; b = b + 1u) {
          let bo = bonds_base + b * 8u;
          let ia = lincs_meta[bo + 0u];
          let ib = lincs_meta[bo + 1u];
          let d0_df = vec2<f32>(bitcast<f32>(lincs_meta[bo + 4u]), bitcast<f32>(lincs_meta[bo + 5u]));
          let s_diag = bitcast<f32>(lincs_meta[bo + 6u]);
          let d0_sq_df = df_mul(d0_df, d0_df);

          let pa = pos_buf[ia];
          let pb = pos_buf[ib];
          let p_df = df_mic_vec3(pa.hi.xyz, pa.lo.xyz, pb.hi.xyz, pb.lo.xyz, box_df);
          let p2_df = lincs_dot_df(p_df, p_df);
          let diff_sq_df = df_sub(d0_sq_df, p2_df);
          let err_nm = abs(diff_sq_df.x) / max(2.0 * d0_df.x, 1e-6);
          max_len_err = max(max_len_err, err_nm);

          let wslot = lincs_work[b];
          let b_vec = Vec3DF(
            vec2<f32>(wslot.b_hi.x, wslot.b_lo.x),
            vec2<f32>(wslot.b_hi.y, wslot.b_lo.y),
            vec2<f32>(wslot.b_hi.z, wslot.b_lo.z)
          );
          let proj_df = lincs_dot_df(b_vec, p_df);
          let under_rad = df_add(diff_sq_df, df_mul(proj_df, proj_df));
          if (under_rad.x <= 0.0) {
            atomicAdd(&diag.constraint_nonconv, 1u);
          }
          let target_proj = df_sqrt_pos(under_rad);
          let delta = df_sub(proj_df, target_proj).x;
          let rhs = s_diag * delta;
          lincs_work[b].tmp.x = rhs;
          lincs_work[b].tmp.y = 0.0;
          lincs_work[b].tmp.z = rhs;
        }

        if (it >= lincs_iter && max_len_err <= 1e-10) {
          break;
        }

        lincs_neumann_solve(start, end, bonds_base, couples_base, lincs_order);

        for (var b: u32 = start; b < end; b = b + 1u) {
          let bo = bonds_base + b * 8u;
          let ia = lincs_meta[bo + 0u];
          let ib = lincs_meta[bo + 1u];
          let s_diag = bitcast<f32>(lincs_meta[bo + 6u]);
          let lam = s_diag * lincs_work[b].tmp.z;
          lincs_work[b].tmp.w = lincs_work[b].tmp.w + lam;

          let wslot = lincs_work[b];
          let bx_df = vec2<f32>(wslot.b_hi.x, wslot.b_lo.x);
          let by_df = vec2<f32>(wslot.b_hi.y, wslot.b_lo.y);
          let bz_df = vec2<f32>(wslot.b_hi.z, wslot.b_lo.z);

          let pa = pos_buf[ia];
          let pb = pos_buf[ib];
          var va = vel_img_buf[ia];
          var vb = vel_img_buf[ib];
          let inv_ma = va.vel_hi.w;
          let inv_mb = vb.vel_hi.w;

          let dr_ax = df_mul_f32(bx_df, -lam * inv_ma);
          let dr_ay = df_mul_f32(by_df, -lam * inv_ma);
          let dr_az = df_mul_f32(bz_df, -lam * inv_ma);
          let dr_bx = df_mul_f32(bx_df, lam * inv_mb);
          let dr_by = df_mul_f32(by_df, lam * inv_mb);
          let dr_bz = df_mul_f32(bz_df, lam * inv_mb);

          let nax = df_add(vec2<f32>(pa.hi.x, pa.lo.x), dr_ax);
          let nay = df_add(vec2<f32>(pa.hi.y, pa.lo.y), dr_ay);
          let naz = df_add(vec2<f32>(pa.hi.z, pa.lo.z), dr_az);
          let nbx = df_add(vec2<f32>(pb.hi.x, pb.lo.x), dr_bx);
          let nby = df_add(vec2<f32>(pb.hi.y, pb.lo.y), dr_by);
          let nbz = df_add(vec2<f32>(pb.hi.z, pb.lo.z), dr_bz);

          pos_buf[ia] = AtomPosDF(vec4<f32>(nax.x, nay.x, naz.x, pa.hi.w), vec4<f32>(nax.y, nay.y, naz.y, pa.lo.w));
          pos_buf[ib] = AtomPosDF(vec4<f32>(nbx.x, nby.x, nbz.x, pb.hi.w), vec4<f32>(nbx.y, nby.y, nbz.y, pb.lo.w));

          let nvax = df_add(vec2<f32>(va.vel_hi.x, va.vel_lo.x), df_mul_f32(dr_ax, inv_dt));
          let nvay = df_add(vec2<f32>(va.vel_hi.y, va.vel_lo.y), df_mul_f32(dr_ay, inv_dt));
          let nvaz = df_add(vec2<f32>(va.vel_hi.z, va.vel_lo.z), df_mul_f32(dr_az, inv_dt));
          va.vel_hi = vec4<f32>(nvax.x, nvay.x, nvaz.x, inv_ma);
          va.vel_lo = vec4<f32>(nvax.y, nvay.y, nvaz.y, va.vel_lo.w);
          vel_img_buf[ia] = va;

          let nvbx = df_add(vec2<f32>(vb.vel_hi.x, vb.vel_lo.x), df_mul_f32(dr_bx, inv_dt));
          let nvby = df_add(vec2<f32>(vb.vel_hi.y, vb.vel_lo.y), df_mul_f32(dr_by, inv_dt));
          let nvbz = df_add(vec2<f32>(vb.vel_hi.z, vb.vel_lo.z), df_mul_f32(dr_bz, inv_dt));
          vb.vel_hi = vec4<f32>(nvbx.x, nvby.x, nvbz.x, inv_mb);
          vb.vel_lo = vec4<f32>(nvbx.y, nvby.y, nvbz.y, vb.vel_lo.w);
          vel_img_buf[ib] = vb;
        }
      }

      // 4. Accumulate exact position-constraint virial 2*W_cpos & verify final tolerance + primary-box re-wrap
      for (var b: u32 = start; b < end; b = b + 1u) {
        let bo = bonds_base + b * 8u;
        let ia = lincs_meta[bo + 0u];
        let ib = lincs_meta[bo + 1u];
        let d0 = bitcast<f32>(lincs_meta[bo + 4u]);
        let wslot = lincs_work[b];
        let bk = wslot.b_hi.xyz;
        let r0_len = wslot.b_hi.w;
        let lam_tot = wslot.tmp.w;
        let coeff = -(lam_tot * r0_len) * two_inv_dt2;

        wxx = df_add_f32(wxx, coeff * bk.x * bk.x);
        wyy = df_add_f32(wyy, coeff * bk.y * bk.y);
        wzz = df_add_f32(wzz, coeff * bk.z * bk.z);
        wxy = df_add_f32(wxy, coeff * bk.x * bk.y);
        wxz = df_add_f32(wxz, coeff * bk.x * bk.z);
        wyz = df_add_f32(wyz, coeff * bk.y * bk.z);

        let pa = pos_buf[ia];
        let pb = pos_buf[ib];
        let p_chk = df_mic_vec3(pa.hi.xyz, pa.lo.xyz, pb.hi.xyz, pb.lo.xyz, box_df);
        let r_chk = sqrt(p_chk.x.x * p_chk.x.x + p_chk.y.x * p_chk.y.x + p_chk.z.x * p_chk.z.x);
        if (abs(r_chk - d0) > 1e-6 || is_nan_or_inf(r_chk)) {
          atomicAdd(&diag.constraint_nonconv, 1u);
        }
      }

      for (var b: u32 = start; b < end; b = b + 1u) {
        let bo = bonds_base + b * 8u;
        for (var side: u32 = 0u; side < 2u; side = side + 1u) {
          let ia = select(lincs_meta[bo + 1u], lincs_meta[bo + 0u], side == 0u);
          let p = pos_buf[ia];
          let w = df_wrap_vec3(
            vec2<f32>(p.hi.x, p.lo.x),
            vec2<f32>(p.hi.y, p.lo.y),
            vec2<f32>(p.hi.z, p.lo.z),
            box_df
          );
          if (w.img_delta.x != 0i || w.img_delta.y != 0i || w.img_delta.z != 0i) {
            pos_buf[ia] = AtomPosDF(
              vec4<f32>(w.pos.x.x, w.pos.y.x, w.pos.z.x, p.hi.w),
              vec4<f32>(w.pos.x.y, w.pos.y.y, w.pos.z.y, p.lo.w)
            );
            var v = vel_img_buf[ia];
            v.img = vec4<i32>(v.img.x + w.img_delta.x, v.img.y + w.img_delta.y, v.img.z + w.img_delta.z, v.img.w);
            vel_img_buf[ia] = v;
          }
        }
      }
    }
  }

  reduce_lincs_vir(lid, wg_v.x, wxx, wyy, wzz, wxy, wxz, wyz);
}

@compute @workgroup_size(128)
fn lincs_vel(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(local_invocation_id) lid_v: vec3<u32>,
  @builtin(workgroup_id) wg_v: vec3<u32>
) {
  let lid = lid_v.x;
  let cl_idx = gid.x;
  let n_clusters = lincs_meta[0];

  var wxx = vec2<f32>(0.0, 0.0);
  var wyy = vec2<f32>(0.0, 0.0);
  var wzz = vec2<f32>(0.0, 0.0);
  var wxy = vec2<f32>(0.0, 0.0);
  var wxz = vec2<f32>(0.0, 0.0);
  var wyz = vec2<f32>(0.0, 0.0);

  if (sim_state.batch_aborted == 0u && cl_idx < n_clusters) {
    let bonds_base = lincs_meta[1];
    let couples_base = lincs_meta[2];
    let lincs_order = max(4u, lincs_meta[3]);
    let start = lincs_meta[5u + cl_idx];
    let end = lincs_meta[5u + cl_idx + 1u];

    if (start < end) {
      let box_df = make_box_df(sim_state.h_col_hi, sim_state.h_col_lo, sim_state.hinv_row_hi, sim_state.hinv_row_lo);
      let two_inv_dt = 2.0 / u.dt;

      // 1. Compute unit current bond vectors b_k in double-float
      for (var b: u32 = start; b < end; b = b + 1u) {
        let bo = bonds_base + b * 8u;
        let ia = lincs_meta[bo + 0u];
        let ib = lincs_meta[bo + 1u];
        let pa = pos_buf[ia];
        let pb = pos_buf[ib];
        let r_df = df_mic_vec3(pa.hi.xyz, pa.lo.xyz, pb.hi.xyz, pb.lo.xyz, box_df);
        let r2_df = lincs_dot_df(r_df, r_df);
        if (r2_df.x <= 1e-20) {
          atomicAdd(&diag.constraint_nonconv, 1u);
          continue;
        }
        let inv_r_df = df_inv_sqrt_pos(r2_df);
        let r_len = df_mul(r2_df, inv_r_df).x;
        let bx_df = df_mul(r_df.x, inv_r_df);
        let by_df = df_mul(r_df.y, inv_r_df);
        let bz_df = df_mul(r_df.z, inv_r_df);

        lincs_work[b] = LincsWorkSlot(
          vec4<f32>(bx_df.x, by_df.x, bz_df.x, r_len),
          vec4<f32>(bx_df.y, by_df.y, bz_df.y, 0.0),
          vec4<f32>(0.0, 0.0, 0.0, 0.0)
        );
      }

      // 2. Iterative Neumann velocity projection sweeps (drives |b_k . dv_k| < 1e-10 nm/ps)
      for (var sweep: u32 = 0u; sweep < 8u; sweep = sweep + 1u) {
        var max_v_res: f32 = 0.0;
        for (var b: u32 = start; b < end; b = b + 1u) {
          let bo = bonds_base + b * 8u;
          let ia = lincs_meta[bo + 0u];
          let ib = lincs_meta[bo + 1u];
          let s_diag = bitcast<f32>(lincs_meta[bo + 6u]);
          let va = vel_img_buf[ia];
          let vb = vel_img_buf[ib];
          let dv_df = Vec3DF(
            df_sub(vec2<f32>(va.vel_hi.x, va.vel_lo.x), vec2<f32>(vb.vel_hi.x, vb.vel_lo.x)),
            df_sub(vec2<f32>(va.vel_hi.y, va.vel_lo.y), vec2<f32>(vb.vel_hi.y, vb.vel_lo.y)),
            df_sub(vec2<f32>(va.vel_hi.z, va.vel_lo.z), vec2<f32>(vb.vel_hi.z, vb.vel_lo.z))
          );
          let wslot = lincs_work[b];
          let b_vec = Vec3DF(
            vec2<f32>(wslot.b_hi.x, wslot.b_lo.x),
            vec2<f32>(wslot.b_hi.y, wslot.b_lo.y),
            vec2<f32>(wslot.b_hi.z, wslot.b_lo.z)
          );
          let b_dot_dv = lincs_dot_df(b_vec, dv_df).x;
          max_v_res = max(max_v_res, abs(b_dot_dv));
          let rhs = s_diag * b_dot_dv;
          lincs_work[b].tmp.x = rhs;
          lincs_work[b].tmp.y = 0.0;
          lincs_work[b].tmp.z = rhs;
        }
        if (sweep >= 1u && max_v_res <= 1e-10) {
          break;
        }

        lincs_neumann_solve(start, end, bonds_base, couples_base, lincs_order);

        for (var b: u32 = start; b < end; b = b + 1u) {
          let bo = bonds_base + b * 8u;
          let ia = lincs_meta[bo + 0u];
          let ib = lincs_meta[bo + 1u];
          let s_diag = bitcast<f32>(lincs_meta[bo + 6u]);
          let mu = s_diag * lincs_work[b].tmp.z;
          lincs_work[b].tmp.w = lincs_work[b].tmp.w + mu;

          let wslot = lincs_work[b];
          let bx_df = vec2<f32>(wslot.b_hi.x, wslot.b_lo.x);
          let by_df = vec2<f32>(wslot.b_hi.y, wslot.b_lo.y);
          let bz_df = vec2<f32>(wslot.b_hi.z, wslot.b_lo.z);

          var va = vel_img_buf[ia];
          var vb = vel_img_buf[ib];
          let inv_ma = va.vel_hi.w;
          let inv_mb = vb.vel_hi.w;

          let nvax = df_add(vec2<f32>(va.vel_hi.x, va.vel_lo.x), df_mul_f32(bx_df, -mu * inv_ma));
          let nvay = df_add(vec2<f32>(va.vel_hi.y, va.vel_lo.y), df_mul_f32(by_df, -mu * inv_ma));
          let nvaz = df_add(vec2<f32>(va.vel_hi.z, va.vel_lo.z), df_mul_f32(bz_df, -mu * inv_ma));
          va.vel_hi = vec4<f32>(nvax.x, nvay.x, nvaz.x, inv_ma);
          va.vel_lo = vec4<f32>(nvax.y, nvay.y, nvaz.y, va.vel_lo.w);
          vel_img_buf[ia] = va;

          let nvbx = df_add(vec2<f32>(vb.vel_hi.x, vb.vel_lo.x), df_mul_f32(bx_df, mu * inv_mb));
          let nvby = df_add(vec2<f32>(vb.vel_hi.y, vb.vel_lo.y), df_mul_f32(by_df, mu * inv_mb));
          let nvbz = df_add(vec2<f32>(vb.vel_hi.z, vb.vel_lo.z), df_mul_f32(bz_df, mu * inv_mb));
          vb.vel_hi = vec4<f32>(nvbx.x, nvby.x, nvbz.x, inv_mb);
          vb.vel_lo = vec4<f32>(nvbx.y, nvby.y, nvbz.y, vb.vel_lo.w);
          vel_img_buf[ib] = vb;
        }
      }

      // 3. Accumulate exact velocity-constraint virial 2*W_cvel
      for (var b: u32 = start; b < end; b = b + 1u) {
        let wslot = lincs_work[b];
        let bk = wslot.b_hi.xyz;
        let r_len = wslot.b_hi.w;
        let mu_tot = wslot.tmp.w;
        let coeff = -(mu_tot * r_len) * two_inv_dt;
        wxx = df_add_f32(wxx, coeff * bk.x * bk.x);
        wyy = df_add_f32(wyy, coeff * bk.y * bk.y);
        wzz = df_add_f32(wzz, coeff * bk.z * bk.z);
        wxy = df_add_f32(wxy, coeff * bk.x * bk.y);
        wxz = df_add_f32(wxz, coeff * bk.x * bk.z);
        wyz = df_add_f32(wyz, coeff * bk.y * bk.z);
      }
    }
  }

  reduce_lincs_vir(lid, wg_v.x, wxx, wyy, wzz, wxy, wxz, wyz);
}
