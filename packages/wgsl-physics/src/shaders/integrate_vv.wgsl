// Velocity Verlet Integrator (Step 1: half-kick + drift + hi/lo PBC wrap + MIC max-disp^2;
// Step 2: second half-kick + deterministic Pass-1 kinetic energy/tensor reduction;
// Step 0 helper: kinetic energy/tensor evaluation without velocity kick).
// Storage buffers: vv_step1 = 7, vv_step2 = 5, eval_kin_only = 5 (<= 8).
// Workgroup size: 128 (<= 256). Shared memory: 7.0 KiB (<= 16 KiB).

@group(0) @binding(0) var<uniform> u: SimUniforms;
@group(0) @binding(1) var<storage, read_write> pos_buf: array<AtomPosDF>;
@group(0) @binding(2) var<storage, read_write> vel_img_buf: array<AtomVelImgDF>;
@group(0) @binding(3) var<storage, read> force_buf: array<AtomForceDF>;
@group(0) @binding(4) var<storage, read> ref_buf: array<AtomRefDF>;
@group(0) @binding(5) var<storage, read> sim_state: SimState;
@group(0) @binding(6) var<storage, read_write> reduce_scratch: array<ReducePartial>;
@group(0) @binding(7) var<storage, read_write> diag: GpuDiagnostics;

var<workgroup> sh_max_disp2: array<f32, 128>;
var<workgroup> sh_ekin: array<vec2<f32>, 128>;
var<workgroup> sh_kxx: array<vec2<f32>, 128>;
var<workgroup> sh_kyy: array<vec2<f32>, 128>;
var<workgroup> sh_kzz: array<vec2<f32>, 128>;
var<workgroup> sh_kxy: array<vec2<f32>, 128>;
var<workgroup> sh_kxz: array<vec2<f32>, 128>;
var<workgroup> sh_kyz: array<vec2<f32>, 128>;

@compute @workgroup_size(128)
fn vv_step1(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(local_invocation_id) lid_v: vec3<u32>,
  @builtin(workgroup_id) wg_v: vec3<u32>
) {
  let lid = lid_v.x;
  let i = gid.x;
  var disp2: f32 = 0.0;

  if (sim_state.batch_aborted == 0u && i < u.n_atoms) {
    let p = pos_buf[i];
    var v = vel_img_buf[i];
    let f = force_buf[i];
    let inv_m = v.vel_hi.w;

    let half_dt_invm = two_prod(u.half_dt, inv_m);
    let dvx = df_mul(vec2<f32>(f.hi.x, f.lo.x), half_dt_invm);
    let dvy = df_mul(vec2<f32>(f.hi.y, f.lo.y), half_dt_invm);
    let dvz = df_mul(vec2<f32>(f.hi.z, f.lo.z), half_dt_invm);

    let vx_half = df_add(vec2<f32>(v.vel_hi.x, v.vel_lo.x), dvx);
    let vy_half = df_add(vec2<f32>(v.vel_hi.y, v.vel_lo.y), dvy);
    let vz_half = df_add(vec2<f32>(v.vel_hi.z, v.vel_lo.z), dvz);

    let rx_raw = df_add(vec2<f32>(p.hi.x, p.lo.x), df_mul_f32(vx_half, u.dt));
    let ry_raw = df_add(vec2<f32>(p.hi.y, p.lo.y), df_mul_f32(vy_half, u.dt));
    let rz_raw = df_add(vec2<f32>(p.hi.z, p.lo.z), df_mul_f32(vz_half, u.dt));

    let box_df = make_box_df(sim_state.h_col_hi, sim_state.h_col_lo, sim_state.hinv_row_hi, sim_state.hinv_row_lo);
    let w = df_wrap_vec3(rx_raw, ry_raw, rz_raw, box_df);

    if (
      is_nan_or_inf(w.pos.x.x) || is_nan_or_inf(w.pos.y.x) || is_nan_or_inf(w.pos.z.x) ||
      is_nan_or_inf(vx_half.x) || is_nan_or_inf(vy_half.x) || is_nan_or_inf(vz_half.x)
    ) {
      atomicAdd(&diag.nan_inf_detected, 1u);
    }

    pos_buf[i] = AtomPosDF(
      vec4<f32>(w.pos.x.x, w.pos.y.x, w.pos.z.x, p.hi.w),
      vec4<f32>(w.pos.x.y, w.pos.y.y, w.pos.z.y, p.lo.w)
    );
    v.vel_hi = vec4<f32>(vx_half.x, vy_half.x, vz_half.x, inv_m);
    v.vel_lo = vec4<f32>(vx_half.y, vy_half.y, vz_half.y, v.vel_lo.w);
    v.img = vec4<i32>(
      v.img.x + w.img_delta.x,
      v.img.y + w.img_delta.y,
      v.img.z + w.img_delta.z,
      v.img.w
    );
    vel_img_buf[i] = v;

    // Minimum-image displacement relative to Verlet reference coordinates r_ref (never triggers false PBC rebuilds).
    let rref = ref_buf[i];
    let d_ref = df_mic_vec3(
      vec3<f32>(w.pos.x.x, w.pos.y.x, w.pos.z.x),
      vec3<f32>(w.pos.x.y, w.pos.y.y, w.pos.z.y),
      rref.r_ref_hi.xyz,
      rref.r_ref_lo.xyz,
      box_df
    );
    let drx = d_ref.x.x;
    let dry = d_ref.y.x;
    let drz = d_ref.z.x;
    disp2 = drx * drx + dry * dry + drz * drz;
  }

  sh_max_disp2[lid] = disp2;
  for (var stride: u32 = 64u; stride > 0u; stride = stride >> 1u) {
    workgroupBarrier();
    if (lid < stride) {
      sh_max_disp2[lid] = max(sh_max_disp2[lid], sh_max_disp2[lid + stride]);
    }
  }

  if (lid == 0u && sim_state.batch_aborted == 0u) {
    let z = vec2<f32>(0.0, 0.0);
    reduce_scratch[wg_v.x] = ReducePartial(
      z, vec2<f32>(sh_max_disp2[0], 0.0),
      z, z, z, z, z, z, z, z
    );
  }
}

fn reduce_kinetic_workgroup(
  lid: u32,
  wg_id: u32,
  ek: vec2<f32>,
  kxx: vec2<f32>,
  kyy: vec2<f32>,
  kzz: vec2<f32>,
  kxy: vec2<f32>,
  kxz: vec2<f32>,
  kyz: vec2<f32>
) {
  sh_ekin[lid] = ek;
  sh_kxx[lid] = kxx;
  sh_kyy[lid] = kyy;
  sh_kzz[lid] = kzz;
  sh_kxy[lid] = kxy;
  sh_kxz[lid] = kxz;
  sh_kyz[lid] = kyz;

  for (var stride: u32 = 64u; stride > 0u; stride = stride >> 1u) {
    workgroupBarrier();
    if (lid < stride) {
      sh_ekin[lid] = df_add(sh_ekin[lid], sh_ekin[lid + stride]);
      sh_kxx[lid] = df_add(sh_kxx[lid], sh_kxx[lid + stride]);
      sh_kyy[lid] = df_add(sh_kyy[lid], sh_kyy[lid + stride]);
      sh_kzz[lid] = df_add(sh_kzz[lid], sh_kzz[lid + stride]);
      sh_kxy[lid] = df_add(sh_kxy[lid], sh_kxy[lid + stride]);
      sh_kxz[lid] = df_add(sh_kxz[lid], sh_kxz[lid + stride]);
      sh_kyz[lid] = df_add(sh_kyz[lid], sh_kyz[lid + stride]);
    }
  }

  if (lid == 0u && sim_state.batch_aborted == 0u) {
    let z = vec2<f32>(0.0, 0.0);
    reduce_scratch[wg_id] = ReducePartial(
      sh_ekin[0], z,
      sh_kxx[0], sh_kyy[0], sh_kzz[0],
      sh_kxy[0], sh_kxz[0], sh_kyz[0],
      z, z
    );
  }
}

@compute @workgroup_size(128)
fn vv_step2(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(local_invocation_id) lid_v: vec3<u32>,
  @builtin(workgroup_id) wg_v: vec3<u32>
) {
  let lid = lid_v.x;
  let i = gid.x;

  var ek = vec2<f32>(0.0, 0.0);
  var kxx = vec2<f32>(0.0, 0.0);
  var kyy = vec2<f32>(0.0, 0.0);
  var kzz = vec2<f32>(0.0, 0.0);
  var kxy = vec2<f32>(0.0, 0.0);
  var kxz = vec2<f32>(0.0, 0.0);
  var kyz = vec2<f32>(0.0, 0.0);

  if (sim_state.batch_aborted == 0u && i < u.n_atoms) {
    var v = vel_img_buf[i];
    let f = force_buf[i];
    let inv_m = v.vel_hi.w;
    let mass = v.vel_lo.w;

    let half_dt_invm = two_prod(u.half_dt, inv_m);
    let vx = df_add(vec2<f32>(v.vel_hi.x, v.vel_lo.x), df_mul(vec2<f32>(f.hi.x, f.lo.x), half_dt_invm));
    let vy = df_add(vec2<f32>(v.vel_hi.y, v.vel_lo.y), df_mul(vec2<f32>(f.hi.y, f.lo.y), half_dt_invm));
    let vz = df_add(vec2<f32>(v.vel_hi.z, v.vel_lo.z), df_mul(vec2<f32>(f.hi.z, f.lo.z), half_dt_invm));

    if (is_nan_or_inf(vx.x) || is_nan_or_inf(vy.x) || is_nan_or_inf(vz.x)) {
      atomicAdd(&diag.nan_inf_detected, 1u);
    }

    v.vel_hi = vec4<f32>(vx.x, vy.x, vz.x, inv_m);
    v.vel_lo = vec4<f32>(vx.y, vy.y, vz.y, mass);
    vel_img_buf[i] = v;

    let half_m = 0.5 * mass;
    kxx = df_mul_f32(df_mul(vx, vx), half_m);
    kyy = df_mul_f32(df_mul(vy, vy), half_m);
    kzz = df_mul_f32(df_mul(vz, vz), half_m);
    kxy = df_mul_f32(df_mul(vx, vy), half_m);
    kxz = df_mul_f32(df_mul(vx, vz), half_m);
    kyz = df_mul_f32(df_mul(vy, vz), half_m);
    ek = df_add(df_add(kxx, kyy), kzz);
  }

  reduce_kinetic_workgroup(lid, wg_v.x, ek, kxx, kyy, kzz, kxy, kxz, kyz);
}

@compute @workgroup_size(128)
fn eval_kin_only(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(local_invocation_id) lid_v: vec3<u32>,
  @builtin(workgroup_id) wg_v: vec3<u32>
) {
  let lid = lid_v.x;
  let i = gid.x;

  var ek = vec2<f32>(0.0, 0.0);
  var kxx = vec2<f32>(0.0, 0.0);
  var kyy = vec2<f32>(0.0, 0.0);
  var kzz = vec2<f32>(0.0, 0.0);
  var kxy = vec2<f32>(0.0, 0.0);
  var kxz = vec2<f32>(0.0, 0.0);
  var kyz = vec2<f32>(0.0, 0.0);

  if (sim_state.batch_aborted == 0u && i < u.n_atoms) {
    let v = vel_img_buf[i];
    let mass = v.vel_lo.w;
    let vx = vec2<f32>(v.vel_hi.x, v.vel_lo.x);
    let vy = vec2<f32>(v.vel_hi.y, v.vel_lo.y);
    let vz = vec2<f32>(v.vel_hi.z, v.vel_lo.z);
    let half_m = 0.5 * mass;
    kxx = df_mul_f32(df_mul(vx, vx), half_m);
    kyy = df_mul_f32(df_mul(vy, vy), half_m);
    kzz = df_mul_f32(df_mul(vz, vz), half_m);
    kxy = df_mul_f32(df_mul(vx, vy), half_m);
    kxz = df_mul_f32(df_mul(vx, vz), half_m);
    kyz = df_mul_f32(df_mul(vy, vz), half_m);
    ek = df_add(df_add(kxx, kyy), kzz);
  }

  reduce_kinetic_workgroup(lid, wg_v.x, ek, kxx, kyy, kzz, kxy, kxz, kyz);
}
