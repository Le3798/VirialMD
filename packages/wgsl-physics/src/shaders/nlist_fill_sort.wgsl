// Compact CSR Full Verlet Neighbor List — Pass 3 (Fill CSR slices) & Pass 4 (In-place Ciura Shell Sort).
// Storage buffers: nlist_fill = 7, nlist_sort = 3 (<= 8).

@group(0) @binding(0) var<uniform> u: SimUniforms;
@group(0) @binding(1) var<storage, read> pos_buf: array<AtomPosDF>;
@group(0) @binding(2) var<storage, read> sim_state: SimState;
@group(0) @binding(3) var<storage, read> cell_csr: array<u32>;
@group(0) @binding(4) var<storage, read> excl_csr: array<u32>;
@group(0) @binding(5) var<storage, read> nlist_offsets: array<u32>;
@group(0) @binding(6) var<storage, read_write> nlist_indices: array<u32>;
@group(0) @binding(7) var<storage, read_write> diag: GpuDiagnostics;

fn is_excluded_fill(atom_i: u32, atom_j: u32) -> bool {
  let start = excl_csr[atom_i];
  let end = excl_csr[atom_i + 1u];
  if (start >= end) {
    return false;
  }
  var lo = start;
  var hi = end;
  while (lo < hi) {
    let mid = lo + ((hi - lo) >> 1u);
    let val = excl_csr[u.excl_data_base + mid];
    if (val == atom_j) {
      return true;
    } else if (val < atom_j) {
      lo = mid + 1u;
    } else {
      hi = mid;
    }
  }
  return false;
}

fn wrap_cell_coord_fill(c: i32, d: i32, n: u32) -> u32 {
  let ni = i32(n);
  var r = c + d;
  if (r < 0i) {
    r = r + ni;
  } else if (r >= ni) {
    r = r - ni;
  }
  return u32(r);
}

@compute @workgroup_size(128)
fn nlist_fill(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (sim_state.batch_aborted != 0u) {
    return;
  }
  let i = gid.x;
  if (i >= u.n_atoms) {
    return;
  }

  let out_start = nlist_offsets[i];
  let out_end = nlist_offsets[i + 1u];
  if (out_end > sim_state.nlist_capacity) {
    atomicAdd(&diag.nlist_overflow, 1u);
    return;
  }
  if (out_start == out_end) {
    return;
  }

  let pi = pos_buf[i];
  let box_df = make_box_df(sim_state.h_col_hi, sim_state.h_col_lo, sim_state.hinv_row_hi, sim_state.hinv_row_lo);

  var sx: f32;
  var sy: f32;
  var sz: f32;
  if (!box_df.is_triclinic) {
    sx = pi.hi.x * box_df.inv00.x;
    sy = pi.hi.y * box_df.inv11.x;
    sz = pi.hi.z * box_df.inv22.x;
  } else {
    let s = df_frac_coords(vec2<f32>(pi.hi.x, pi.lo.x), vec2<f32>(pi.hi.y, pi.lo.y), vec2<f32>(pi.hi.z, pi.lo.z), box_df);
    sx = s.x.x - floor(s.x.x);
    sy = s.y.x - floor(s.y.x);
    sz = s.z.x - floor(s.z.x);
  }

  let cx = clamp(i32(floor(sx * f32(u.cell_nx))), 0i, i32(u.cell_nx) - 1i);
  let cy = clamp(i32(floor(sy * f32(u.cell_ny))), 0i, i32(u.cell_ny) - 1i);
  let cz = clamp(i32(floor(sz * f32(u.cell_nz))), 0i, i32(u.cell_nz) - 1i);

  let dx_min = select(0i, -1i, u.cell_nx >= 3u);
  let dx_max = select(i32(u.cell_nx) - 1i, 1i, u.cell_nx >= 3u);
  let dy_min = select(0i, -1i, u.cell_ny >= 3u);
  let dy_max = select(i32(u.cell_ny) - 1i, 1i, u.cell_ny >= 3u);
  let dz_min = select(0i, -1i, u.cell_nz >= 3u);
  let dz_max = select(i32(u.cell_nz) - 1i, 1i, u.cell_nz >= 3u);

  var cursor = out_start;
  for (var dz: i32 = dz_min; dz <= dz_max; dz = dz + 1i) {
    let nz = wrap_cell_coord_fill(cz, dz, u.cell_nz);
    for (var dy: i32 = dy_min; dy <= dy_max; dy = dy + 1i) {
      let ny = wrap_cell_coord_fill(cy, dy, u.cell_ny);
      for (var dx_c: i32 = dx_min; dx_c <= dx_max; dx_c = dx_c + 1i) {
        let nx = wrap_cell_coord_fill(cx, dx_c, u.cell_nx);
        let c_idx = nx + u.cell_nx * (ny + u.cell_ny * nz);
        let c_start = cell_csr[c_idx];
        let c_end = cell_csr[c_idx + 1u];
        for (var k: u32 = c_start; k < c_end; k = k + 1u) {
          let j = cell_csr[u.cell_atoms_base + k];
          if (j == i) {
            continue;
          }
          if (is_excluded_fill(i, j)) {
            continue;
          }
          let pj = pos_buf[j];
          let d_df = df_mic_vec3(pi.hi.xyz, pi.lo.xyz, pj.hi.xyz, pj.lo.xyz, box_df);
          let d_x = d_df.x.x;
          let d_y = d_df.y.x;
          let d_z = d_df.z.x;
          let r2 = d_x * d_x + d_y * d_y + d_z * d_z;
          if (r2 < u.r_list2) {
            if (cursor < out_end) {
              nlist_indices[cursor] = j;
              cursor = cursor + 1u;
            } else {
              atomicAdd(&diag.nlist_overflow, 1u);
            }
          }
        }
      }
    }
  }
}

// 1 thread per atom: sorts nlist_indices[start..end] ascending by neighbor_atom_id
// in-place in storage memory using extended Ciura Shell sort (O(K^1.3), zero private arrays).
@compute @workgroup_size(64)
fn nlist_sort(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (sim_state.batch_aborted != 0u) {
    return;
  }
  let i = gid.x;
  if (i >= u.n_atoms) {
    return;
  }
  let start = nlist_offsets[i];
  let end = nlist_offsets[i + 1u];
  if (end <= start + 1u) {
    return;
  }
  let count = end - start;
  let gaps = array<u32, 9>(1750u, 701u, 301u, 132u, 57u, 23u, 10u, 4u, 1u);

  for (var g: u32 = 0u; g < 9u; g = g + 1u) {
    let gap = gaps[g];
    if (gap >= count) {
      continue;
    }
    for (var k: u32 = gap; k < count; k = k + 1u) {
      let val = nlist_indices[start + k];
      var j = k;
      while (j >= gap) {
        let prev = nlist_indices[start + j - gap];
        if (prev <= val) {
          break;
        }
        nlist_indices[start + j] = prev;
        j = j - gap;
      }
      nlist_indices[start + j] = val;
    }
  }
}
