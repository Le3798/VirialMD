// Double-float contraction unit-test shader verifying TwoSum, Veltkamp TwoProd,
// df_sub antisymmetry, and cumulative compensated summation on normal f32 vectors.

struct DfTestInput {
  op: u32,    // 0 = two_sum, 1 = two_prod, 2 = df_sub, 3 = cumulative df_add_f32
  count: u32,
  pad0: u32,
  pad1: u32,
  a: vec2<f32>,
  b: vec2<f32>,
};

struct DfTestOutput {
  res: vec2<f32>,
  pad: vec2<f32>,
};

@group(0) @binding(0) var<uniform> u: SimUniforms;
@group(0) @binding(1) var<storage, read> test_in: array<DfTestInput>;
@group(0) @binding(2) var<storage, read_write> test_out: array<DfTestOutput>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= arrayLength(&test_in)) {
    return;
  }
  let tc = test_in[idx];
  var out = vec2<f32>(0.0, 0.0);
  if (tc.op == 0u) {
    out = two_sum(tc.a.x, tc.b.x);
  } else if (tc.op == 1u) {
    out = two_prod(tc.a.x, tc.b.x);
  } else if (tc.op == 2u) {
    out = df_sub(tc.a, tc.b);
  } else if (tc.op == 3u) {
    var acc = tc.a;
    for (var k: u32 = 0u; k < tc.count; k = k + 1u) {
      acc = df_add_f32(acc, tc.b.x);
    }
    out = acc;
  }
  test_out[idx] = DfTestOutput(out, vec2<f32>(0.0, 0.0));
}
