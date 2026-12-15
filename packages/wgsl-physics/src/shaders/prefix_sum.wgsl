// Deterministic 2-level Blelloch exclusive prefix sum (workgroup_size = 256, 512 elems/block, 2 KiB shared mem).
// Supports up to 512 * 512 = 262,144 elements (covers > 2.6x the 100k-atom envelope).
// Storage buffers: 3 (<= 8).

struct ScanParams {
  count: u32,
  num_blocks: u32,
  pad0: u32,
  pad1: u32,
};

@group(0) @binding(0) var<uniform> sp: ScanParams;
@group(0) @binding(1) var<storage, read> in_buf: array<u32>;
@group(0) @binding(2) var<storage, read_write> out_buf: array<u32>;
@group(0) @binding(3) var<storage, read_write> block_sums: array<u32>;

var<workgroup> temp: array<u32, 512>;

// Pass 1: Exclusive scan per 512-element block; writes block total to block_sums[wg_id].
@compute @workgroup_size(256)
fn scan_blocks(
  @builtin(local_invocation_id) lid_v: vec3<u32>,
  @builtin(workgroup_id) wg_v: vec3<u32>
) {
  let lid = lid_v.x;
  let base = wg_v.x * 512u;
  let i0 = base + lid;
  let i1 = base + lid + 256u;

  temp[lid] = select(0u, in_buf[i0], i0 < sp.count);
  temp[lid + 256u] = select(0u, in_buf[i1], i1 < sp.count);

  var offset: u32 = 1u;
  for (var d: u32 = 256u; d > 0u; d = d >> 1u) {
    workgroupBarrier();
    if (lid < d) {
      let ai = offset * (2u * lid + 1u) - 1u;
      let bi = offset * (2u * lid + 2u) - 1u;
      temp[bi] = temp[bi] + temp[ai];
    }
    offset = offset << 1u;
  }

  workgroupBarrier();
  if (lid == 0u) {
    block_sums[wg_v.x] = temp[511u];
    temp[511u] = 0u;
  }

  for (var d: u32 = 1u; d < 512u; d = d << 1u) {
    offset = offset >> 1u;
    workgroupBarrier();
    if (lid < d) {
      let ai = offset * (2u * lid + 1u) - 1u;
      let bi = offset * (2u * lid + 2u) - 1u;
      let t = temp[ai];
      temp[ai] = temp[bi];
      temp[bi] = temp[bi] + t;
    }
  }

  workgroupBarrier();
  if (i0 < sp.count) {
    out_buf[i0] = temp[lid];
  }
  if (i1 < sp.count) {
    out_buf[i1] = temp[lid + 256u];
  }
}

// Pass 2: Single-workgroup exclusive scan of block_sums[0 .. num_blocks - 1].
// Writes grand total to out_buf[sp.count] (the CSR sentinel entry!).
@compute @workgroup_size(256)
fn scan_top(@builtin(local_invocation_id) lid_v: vec3<u32>) {
  let lid = lid_v.x;
  let n = sp.num_blocks;
  temp[lid] = select(0u, block_sums[lid], lid < n);
  temp[lid + 256u] = select(0u, block_sums[lid + 256u], (lid + 256u) < n);

  var offset: u32 = 1u;
  for (var d: u32 = 256u; d > 0u; d = d >> 1u) {
    workgroupBarrier();
    if (lid < d) {
      let ai = offset * (2u * lid + 1u) - 1u;
      let bi = offset * (2u * lid + 2u) - 1u;
      temp[bi] = temp[bi] + temp[ai];
    }
    offset = offset << 1u;
  }

  workgroupBarrier();
  if (lid == 0u) {
    out_buf[sp.count] = temp[511u];
    temp[511u] = 0u;
  }

  for (var d: u32 = 1u; d < 512u; d = d << 1u) {
    offset = offset >> 1u;
    workgroupBarrier();
    if (lid < d) {
      let ai = offset * (2u * lid + 1u) - 1u;
      let bi = offset * (2u * lid + 2u) - 1u;
      let t = temp[ai];
      temp[ai] = temp[bi];
      temp[bi] = temp[bi] + t;
    }
  }

  workgroupBarrier();
  if (lid < n) {
    block_sums[lid] = temp[lid];
  }
  if ((lid + 256u) < n) {
    block_sums[lid + 256u] = temp[lid + 256u];
  }
}

// Pass 3: Add scanned block offsets back into out_buf[0 .. count - 1].
@compute @workgroup_size(256)
fn scan_add(
  @builtin(local_invocation_id) lid_v: vec3<u32>,
  @builtin(workgroup_id) wg_v: vec3<u32>
) {
  let lid = lid_v.x;
  let base = wg_v.x * 512u;
  let add_val = block_sums[wg_v.x];
  let i0 = base + lid;
  let i1 = base + lid + 256u;
  if (i0 < sp.count) {
    out_buf[i0] = out_buf[i0] + add_val;
  }
  if (i1 < sp.count) {
    out_buf[i1] = out_buf[i1] + add_val;
  }
}
