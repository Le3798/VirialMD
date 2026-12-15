// Zero-Atomic Per-Cluster SHAKE (Position) & RATTLE (Velocity) Constraint Kernels
// (Ryckaert et al. 1977; Andersen 1983).
// Dispatches 1 thread per vertex-disjoint connected constraint cluster (e.g. CH3, NH3+, all-bonds)
// so shared central atoms never require float atomics or large thread-private arrays.
//
// Storage buffers: shake_pos = 8, rattle_vel = 7 (<= 8). Workgroup size: 128. Shared mem: 6.0 KiB (<= 16 KiB).

@group(0) @binding(0) var<uniform> u: SimUniforms;
@group(0) @binding(1) var<storage, read_write> pos_buf: array<AtomPosDF>;
@group(0) @binding(2) var<storage, read> pos_old_buf: array<AtomPosDF>;
@group(0) @binding(3) var<storage, read_write> vel_img_buf: array<AtomVelImgDF>;
@group(0) @binding(4) var<storage, read> sim_state: SimState;
@group(0) @binding(5) var<storage, read> cluster_offsets: array<u32>;
@group(0) @binding(6) var<storage, read> cluster_bonds: array<ShakeBondParam>;
@group(0) @binding(7) var<storage, read_write> reduce_scratch: array<ReducePartial>;
@group(0) @binding(8) var<storage, read_write> diag: GpuDiagnostics;

var<workgroup> sh_wxx: array<vec2<f32>, 128>;
var<workgroup> sh_wyy: array<vec2<f32>, 128>;
var<workgroup> sh_wzz: array<vec2<f32>, 128>;
var<workgroup> sh_wxy: array<vec2<f32>, 128>;
var<workgroup> sh_wxz: array<vec2<f32>, 128>;
var<workgroup> sh_wyz: array<vec2<f32>, 128>;

fn reduce_shake_vir(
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

@compute @workgroup_size(128)
fn shake_pos(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(local_invocation_id) lid_v: vec3<u32>,
  @builtin(workgroup_id) wg_v: vec3<u32>
) {
  let lid = lid_v.x;
  let cl_idx = gid.x;
  let n_clusters = arrayLength(&cluster_offsets) - 1u;

  var wxx = vec2<f32>(0.0, 0.0);
  var wyy = vec2<f32>(0.0, 0.0);
  var wzz = vec2<f32>(0.0, 0.0);
  var wxy = vec2<f32>(0.0, 0.0);
  var wxz = vec2<f32>(0.0, 0.0);
  var wyz = vec2<f32>(0.0, 0.0);

  if (sim_state.batch_aborted == 0u && cl_idx < n_clusters) {
    let start = cluster_offsets[cl_idx];
    let end = cluster_offsets[cl_idx + 1u];
    if (start < end) {
      let box_df = make_box_df(sim_state.h_col_hi, sim_state.h_col_lo, sim_state.hinv_row_hi, sim_state.hinv_row_lo);

      let inv_dt = 1.0 / u.dt;
      let two_inv_dt2 = 2.0 * inv_dt * inv_dt;
      // Tight relative squared-distance tolerance (ensures |r - d0| < 1e-10 nm << 1e-6 nm gate)
      let rel_tol = min(1e-9, max(1e-12, u.shake_tol * 1e-3));

      var converged = false;
      for (var iter: u32 = 0u; iter < 250u; iter = iter + 1u) {
        var all_ok = true;
        for (var b: u32 = start; b < end; b = b + 1u) {
          let cb = cluster_bonds[b];
          let ia = cb.atoms.x;
          let ib = cb.atoms.y;
          let d0_sq = cb.params.y;
          let d0_sq_df = vec2<f32>(cb.params.y, cb.params.w);

          let pa = pos_buf[ia];
          let pb = pos_buf[ib];
          let r_df = df_mic_vec3(pa.hi.xyz, pa.lo.xyz, pb.hi.xyz, pb.lo.xyz, box_df);
          let rx_df = r_df.x;
          let ry_df = r_df.y;
          let rz_df = r_df.z;

          let r2_df = df_add(df_add(df_mul(rx_df, rx_df), df_mul(ry_df, ry_df)), df_mul(rz_df, rz_df));
          let diff = df_sub(r2_df, d0_sq_df).x;
          if (abs(diff) <= rel_tol * d0_sq) {
            continue;
          }
          all_ok = false;

          let pa0 = pos_old_buf[ia];
          let pb0 = pos_old_buf[ib];
          let o_df = df_mic_vec3(pa0.hi.xyz, pa0.lo.xyz, pb0.hi.xyz, pb0.lo.xyz, box_df);
          let ox_df = o_df.x;
          let oy_df = o_df.y;
          let oz_df = o_df.z;

          let r_dot_o = rx_df.x * ox_df.x + ry_df.x * oy_df.x + rz_df.x * oz_df.x;
          if (abs(r_dot_o) < 1e-12) {
            atomicAdd(&diag.constraint_nonconv, 1u);
            continue;
          }

          var va = vel_img_buf[ia];
          var vb = vel_img_buf[ib];
          let inv_ma = va.vel_hi.w;
          let inv_mb = vb.vel_hi.w;
          let g = diff / (2.0 * (inv_ma + inv_mb) * r_dot_o);

          let dr_ax = df_mul_f32(ox_df, -g * inv_ma);
          let dr_ay = df_mul_f32(oy_df, -g * inv_ma);
          let dr_az = df_mul_f32(oz_df, -g * inv_ma);
          let dr_bx = df_mul_f32(ox_df, g * inv_mb);
          let dr_by = df_mul_f32(oy_df, g * inv_mb);
          let dr_bz = df_mul_f32(oz_df, g * inv_mb);

          let nax = df_add(vec2<f32>(pa.hi.x, pa.lo.x), dr_ax);
          let nay = df_add(vec2<f32>(pa.hi.y, pa.lo.y), dr_ay);
          let naz = df_add(vec2<f32>(pa.hi.z, pa.lo.z), dr_az);
          let nbx = df_add(vec2<f32>(pb.hi.x, pb.lo.x), dr_bx);
          let nby = df_add(vec2<f32>(pb.hi.y, pb.lo.y), dr_by);
          let nbz = df_add(vec2<f32>(pb.hi.z, pb.lo.z), dr_bz);

          pos_buf[ia] = AtomPosDF(vec4<f32>(nax.x, nay.x, naz.x, pa.hi.w), vec4<f32>(nax.y, nay.y, naz.y, pa.lo.w));
          pos_buf[ib] = AtomPosDF(vec4<f32>(nbx.x, nby.x, nbz.x, pb.hi.w), vec4<f32>(nbx.y, nby.y, nbz.y, pb.lo.w));

          // Increment half-step velocities: v_half += dr / dt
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

          // Position-constraint virial 2*W_cpos: r_ab_old (x) (-2 * g / dt^2 * r_ab_old)
          let coeff = -g * two_inv_dt2;
          let ox = ox_df.x;
          let oy = oy_df.x;
          let oz = oz_df.x;
          wxx = df_add_f32(wxx, coeff * ox * ox);
          wyy = df_add_f32(wyy, coeff * oy * oy);
          wzz = df_add_f32(wzz, coeff * oz * oz);
          wxy = df_add_f32(wxy, coeff * ox * oy);
          wxz = df_add_f32(wxz, coeff * ox * oz);
          wyz = df_add_f32(wyz, coeff * oy * oz);
        }
        if (all_ok) {
          converged = true;
          break;
        }
      }
      if (!converged) {
        atomicAdd(&diag.constraint_nonconv, 1u);
      }

      // Idempotent primary-box re-wrap + periodic image update for all cluster atoms
      for (var b: u32 = start; b < end; b = b + 1u) {
        let cb = cluster_bonds[b];
        for (var side: u32 = 0u; side < 2u; side = side + 1u) {
          let ia = select(cb.atoms.y, cb.atoms.x, side == 0u);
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

  reduce_shake_vir(lid, wg_v.x, wxx, wyy, wzz, wxy, wxz, wyz);
}

@compute @workgroup_size(128)
fn rattle_vel(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(local_invocation_id) lid_v: vec3<u32>,
  @builtin(workgroup_id) wg_v: vec3<u32>
) {
  let lid = lid_v.x;
  let cl_idx = gid.x;
  let n_clusters = arrayLength(&cluster_offsets) - 1u;

  var wxx = vec2<f32>(0.0, 0.0);
  var wyy = vec2<f32>(0.0, 0.0);
  var wzz = vec2<f32>(0.0, 0.0);
  var wxy = vec2<f32>(0.0, 0.0);
  var wxz = vec2<f32>(0.0, 0.0);
  var wyz = vec2<f32>(0.0, 0.0);

  if (sim_state.batch_aborted == 0u && cl_idx < n_clusters) {
    let start = cluster_offsets[cl_idx];
    let end = cluster_offsets[cl_idx + 1u];
    if (start < end) {
      let box_df = make_box_df(sim_state.h_col_hi, sim_state.h_col_lo, sim_state.hinv_row_hi, sim_state.hinv_row_lo);
      let two_inv_dt = 2.0 / u.dt;

      var converged = false;
      for (var iter: u32 = 0u; iter < 250u; iter = iter + 1u) {
        var all_ok = true;
        for (var b: u32 = start; b < end; b = b + 1u) {
          let cb = cluster_bonds[b];
          let ia = cb.atoms.x;
          let ib = cb.atoms.y;
          let d0 = cb.params.x;
          let d0_sq = cb.params.y;

          let pa = pos_buf[ia];
          let pb = pos_buf[ib];
          let r_df = df_mic_vec3(pa.hi.xyz, pa.lo.xyz, pb.hi.xyz, pb.lo.xyz, box_df);
          let rx_df = r_df.x;
          let ry_df = r_df.y;
          let rz_df = r_df.z;

          var va = vel_img_buf[ia];
          var vb = vel_img_buf[ib];
          let dvx_df = df_sub(vec2<f32>(va.vel_hi.x, va.vel_lo.x), vec2<f32>(vb.vel_hi.x, vb.vel_lo.x));
          let dvy_df = df_sub(vec2<f32>(va.vel_hi.y, va.vel_lo.y), vec2<f32>(vb.vel_hi.y, vb.vel_lo.y));
          let dvz_df = df_sub(vec2<f32>(va.vel_hi.z, va.vel_lo.z), vec2<f32>(vb.vel_hi.z, vb.vel_lo.z));

          let r_dot_v = df_add(df_add(df_mul(rx_df, dvx_df), df_mul(ry_df, dvy_df)), df_mul(rz_df, dvz_df)).x;
          // Target velocity orthogonality residual |r_ij . v_ij| / d_ij <= 1e-10 nm/ps (<< 1e-6 gate)
          if (abs(r_dot_v) <= 1e-10 * d0) {
            continue;
          }
          all_ok = false;

          let inv_ma = va.vel_hi.w;
          let inv_mb = vb.vel_hi.w;
          let k = r_dot_v / ((inv_ma + inv_mb) * d0_sq);

          let nvax = df_add(vec2<f32>(va.vel_hi.x, va.vel_lo.x), df_mul_f32(rx_df, -k * inv_ma));
          let nvay = df_add(vec2<f32>(va.vel_hi.y, va.vel_lo.y), df_mul_f32(ry_df, -k * inv_ma));
          let nvaz = df_add(vec2<f32>(va.vel_hi.z, va.vel_lo.z), df_mul_f32(rz_df, -k * inv_ma));
          va.vel_hi = vec4<f32>(nvax.x, nvay.x, nvaz.x, inv_ma);
          va.vel_lo = vec4<f32>(nvax.y, nvay.y, nvaz.y, va.vel_lo.w);
          vel_img_buf[ia] = va;

          let nvbx = df_add(vec2<f32>(vb.vel_hi.x, vb.vel_lo.x), df_mul_f32(rx_df, k * inv_mb));
          let nvby = df_add(vec2<f32>(vb.vel_hi.y, vb.vel_lo.y), df_mul_f32(ry_df, k * inv_mb));
          let nvbz = df_add(vec2<f32>(vb.vel_hi.z, vb.vel_lo.z), df_mul_f32(rz_df, k * inv_mb));
          vb.vel_hi = vec4<f32>(nvbx.x, nvby.x, nvbz.x, inv_mb);
          vb.vel_lo = vec4<f32>(nvbx.y, nvby.y, nvbz.y, vb.vel_lo.w);
          vel_img_buf[ib] = vb;

          // Velocity-constraint virial 2*W_cvel: r_ab (x) (-2 * k / dt * r_ab)
          let coeff = -k * two_inv_dt;
          let rx = rx_df.x;
          let ry = ry_df.x;
          let rz = rz_df.x;
          wxx = df_add_f32(wxx, coeff * rx * rx);
          wyy = df_add_f32(wyy, coeff * ry * ry);
          wzz = df_add_f32(wzz, coeff * rz * rz);
          wxy = df_add_f32(wxy, coeff * rx * ry);
          wxz = df_add_f32(wxz, coeff * rx * rz);
          wyz = df_add_f32(wyz, coeff * ry * rz);
        }
        if (all_ok) {
          converged = true;
          break;
        }
      }
      if (!converged) {
        atomicAdd(&diag.constraint_nonconv, 1u);
      }
    }
  }

  reduce_shake_vir(lid, wg_v.x, wxx, wyy, wzz, wxy, wxz, wyz);
}
