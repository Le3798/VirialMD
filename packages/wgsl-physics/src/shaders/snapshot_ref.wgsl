// Snapshots active positions and box H into Verlet reference buffers (r_ref, H_ref)
// whenever a neighbor-list rebuild is triggered.
// Storage buffers: 3 (<= 8).

@group(0) @binding(0) var<uniform> u: SimUniforms;
@group(0) @binding(1) var<storage, read> pos_buf: array<AtomPosDF>;
@group(0) @binding(2) var<storage, read_write> ref_buf: array<AtomRefDF>;
@group(0) @binding(3) var<storage, read_write> sim_state: SimState;

@compute @workgroup_size(128)
fn snapshot_ref(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (sim_state.batch_aborted != 0u) {
    return;
  }
  let i = gid.x;
  if (i == 0u) {
    sim_state.href_col_hi[0] = sim_state.h_col_hi[0];
    sim_state.href_col_hi[1] = sim_state.h_col_hi[1];
    sim_state.href_col_hi[2] = sim_state.h_col_hi[2];
    sim_state.href_col_lo[0] = sim_state.h_col_lo[0];
    sim_state.href_col_lo[1] = sim_state.h_col_lo[1];
    sim_state.href_col_lo[2] = sim_state.h_col_lo[2];
  }
  if (i >= u.n_atoms) {
    return;
  }
  let p = pos_buf[i];
  ref_buf[i] = AtomRefDF(
    vec4<f32>(p.hi.x, p.hi.y, p.hi.z, 0.0),
    vec4<f32>(p.lo.x, p.lo.y, p.lo.z, 0.0)
  );
}
