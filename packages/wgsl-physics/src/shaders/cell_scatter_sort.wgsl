// Cell List Pass 3 & 4: Scatter atom IDs into combined cell_csr buffer and sort each
// cell deterministically by ascending atom_id in-place using Ciura Shell sort.
// Combined cell_csr layout: [ cell_offsets (0..n_cells) | cell_atoms (cell_atoms_base..+n_atoms) ]
// Storage buffers: cell_scatter = 5, cell_sort = 2 (<= 8).

@group(0) @binding(0) var<uniform> u: SimUniforms;
@group(0) @binding(1) var<storage, read> pos_buf: array<AtomPosDF>;
@group(0) @binding(2) var<storage, read> sim_state: SimState;
@group(0) @binding(3) var<storage, read_write> cell_csr: array<u32>;
@group(0) @binding(4) var<storage, read_write> cell_cursor: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> diag: GpuDiagnostics;

fn atom_cell_index_scatter(p: AtomPosDF) -> u32 {
  var sx: f32;
  var sy: f32;
  var sz: f32;
  if ((u.flags & 1u) == 0u) {
    sx = p.hi.x * sim_state.hinv_row_hi[0].x;
    sy = p.hi.y * sim_state.hinv_row_hi[1].y;
    sz = p.hi.z * sim_state.hinv_row_hi[2].z;
  } else {
    let box_df = make_box_df(sim_state.h_col_hi, sim_state.h_col_lo, sim_state.hinv_row_hi, sim_state.hinv_row_lo);
    let s = df_frac_coords(vec2<f32>(p.hi.x, p.lo.x), vec2<f32>(p.hi.y, p.lo.y), vec2<f32>(p.hi.z, p.lo.z), box_df);
    sx = s.x.x - floor(s.x.x);
    sy = s.y.x - floor(s.y.x);
    sz = s.z.x - floor(s.z.x);
  }
  let cx = clamp(i32(floor(sx * f32(u.cell_nx))), 0i, i32(u.cell_nx) - 1i);
  let cy = clamp(i32(floor(sy * f32(u.cell_ny))), 0i, i32(u.cell_ny) - 1i);
  let cz = clamp(i32(floor(sz * f32(u.cell_nz))), 0i, i32(u.cell_nz) - 1i);
  return u32(cx) + u.cell_nx * (u32(cy) + u.cell_ny * u32(cz));
}

@compute @workgroup_size(128)
fn cell_scatter(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (sim_state.batch_aborted != 0u) {
    return;
  }
  let i = gid.x;
  if (i >= u.n_atoms) {
    return;
  }
  let p = pos_buf[i];
  let c = atom_cell_index_scatter(p);
  if (c >= u.n_cells) {
    atomicAdd(&diag.cell_overflow, 1u);
    return;
  }
  let start = cell_csr[c];
  let end = cell_csr[c + 1u];
  let local_slot = atomicAdd(&cell_cursor[c], 1u);
  let slot = start + local_slot;
  if (slot >= end) {
    atomicAdd(&diag.cell_overflow, 1u);
    return;
  }
  cell_csr[u.cell_atoms_base + slot] = i;
}

// 1 thread per cell: in-place Ciura Shell sort by ascending atom_id in storage memory.
@compute @workgroup_size(64)
fn cell_sort(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (sim_state.batch_aborted != 0u) {
    return;
  }
  let c = gid.x;
  if (c >= u.n_cells) {
    return;
  }
  let start = cell_csr[c];
  let end = cell_csr[c + 1u];
  if (end <= start + 1u) {
    return;
  }
  let count = end - start;
  let base = u.cell_atoms_base + start;
  let gaps = array<u32, 9>(1750u, 701u, 301u, 132u, 57u, 23u, 10u, 4u, 1u);

  for (var g: u32 = 0u; g < 9u; g = g + 1u) {
    let gap = gaps[g];
    if (gap >= count) {
      continue;
    }
    for (var i: u32 = gap; i < count; i = i + 1u) {
      let val = cell_csr[base + i];
      var j = i;
      while (j >= gap) {
        let prev = cell_csr[base + j - gap];
        if (prev <= val) {
          break;
        }
        cell_csr[base + j] = prev;
        j = j - gap;
      }
      cell_csr[base + j] = val;
    }
  }
}
