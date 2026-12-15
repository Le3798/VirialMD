/**
 * Zero-Copy WebGPU 3D Molecular Shaders (WGSL).
 *
 * Strictly <= 3 storage buffers per stage (hard limit <= 8):
 *   - Sphere impostors: `pos_buf` (AtomPosDF, live GPU physics buffer!) + `visual_atoms`
 *   - Bond cylinders:   `pos_buf` (AtomPosDF) + `visual_atoms` + `bonds`
 *   - PBC wireframe:    `sim_state_box` (reads live H columns h_col_hi[0..2])
 */

export const SPHERE_SHADER_WGSL = /* wgsl */ `
struct RenderUniforms {
  view: mat4x4<f32>,
  proj: mat4x4<f32>,
  params0: vec4<f32>, // x = rep_mode (0=spacefill, 1=ball_stick, 2=licorice), y = atom_scale, z = solvent_opacity, w = pass_mode (0=all_opaque, 1=solute_only, 2=solvent_only)
  params1: vec4<f32>, // x = is_light_theme (0/1), y = highlight_res_id_f32 (<0 none), z = time_sec, w = unused
  bg_color: vec4<f32>,
};

struct AtomPosDF {
  hi: vec4<f32>, // xyz = pos_hi (nm), w = charge
  lo: vec4<f32>, // xyz = pos_lo (nm), w = bitcast<f32>(atom_type_id)
};

struct VisualAtom {
  color_dark_r: vec4<f32>,  // rgb = refined CPK dark color, a = vdw_radius_nm
  color_light_s: vec4<f32>, // rgb = refined CPK light color, a = is_bonded (0/1)
  info: vec4<u32>,          // x = is_solvent (0/1), y = residue_id (u32), z = flags (bit0 = highlighted, bit1 = hidden), w = unused
};

@group(0) @binding(0) var<uniform> u: RenderUniforms;
@group(0) @binding(1) var<storage, read> atoms: array<AtomPosDF>;
@group(0) @binding(2) var<storage, read> visuals: array<VisualAtom>;

struct VsOut {
  @builtin(position) clip_pos: vec4<f32>,
  @location(0) quad_uv: vec2<f32>,
  @location(1) view_center: vec3<f32>,
  @location(2) color: vec3<f32>,
  @location(3) radius: f32,
  @location(4) alpha: f32,
  @location(5) highlight: f32,
};

@vertex
fn vs_main(
  @builtin(vertex_index) vid: u32,
  @builtin(instance_index) inst: u32,
) -> VsOut {
  var out: VsOut;
  let vis = visuals[inst];
  let is_solv = vis.info.x;
  let flags = vis.info.z;
  let pass_mode = u32(u.params0.w + 0.5);
  let solv_opacity = u.params0.z;

  // Cull hidden atoms or wrong pass
  var culled = (flags & 2u) != 0u;
  if (is_solv == 1u && solv_opacity <= 0.01) {
    culled = true;
  }
  if (pass_mode == 1u && is_solv == 1u) {
    culled = true;
  }
  if (pass_mode == 2u && is_solv == 0u) {
    culled = true;
  }

  if (culled) {
    out.clip_pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
    out.quad_uv = vec2<f32>(0.0);
    out.view_center = vec3<f32>(0.0);
    out.color = vec3<f32>(0.0);
    out.radius = 0.0;
    out.alpha = 0.0;
    out.highlight = 0.0;
    return out;
  }

  let world_pos = atoms[inst].hi.xyz;
  let view_pos4 = u.view * vec4<f32>(world_pos, 1.0);
  let view_center = view_pos4.xyz;

  // Cull behind camera near plane
  if (view_center.z > -0.02) {
    out.clip_pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
    out.quad_uv = vec2<f32>(0.0);
    out.view_center = view_center;
    out.color = vec3<f32>(0.0);
    out.radius = 0.0;
    out.alpha = 0.0;
    out.highlight = 0.0;
    return out;
  }

  let rep_mode = u32(u.params0.x + 0.5);
  let base_vdw = vis.color_dark_r.a;
  let is_bonded = vis.color_light_s.a > 0.5;
  var radius = base_vdw * u.params0.y;
  if (rep_mode == 1u) {
    // Ball-and-Stick
    if (is_bonded) {
      let scale = select(0.38, 0.30, is_solv == 1u);
      radius = clamp(base_vdw * scale, 0.028, 0.085) * u.params0.y;
    } else {
      radius = base_vdw * 0.55 * u.params0.y;
    }
  } else if (rep_mode == 2u) {
    // Licorice: flush sphere caps at stick radius (monatomic atoms stay visible)
    if (is_bonded) {
      radius = select(0.030, 0.022, is_solv == 1u) * u.params0.y;
    } else {
      radius = base_vdw * 0.48 * u.params0.y;
    }
  }

  let is_hl = ((flags & 1u) != 0u) || (u.params1.y >= 0.0 && f32(vis.info.y) == u.params1.y);
  if (is_hl) {
    radius = radius * 1.18;
  }

  var corners = array<vec2<f32>, 6>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>( 1.0, -1.0),
    vec2<f32>( 1.0,  1.0),
    vec2<f32>(-1.0, -1.0),
    vec2<f32>( 1.0,  1.0),
    vec2<f32>(-1.0,  1.0),
  );
  // Slight 1.18x billboard margin handles perspective silhouette foreshortening cleanly
  let uv = corners[vid] * 1.18;
  let offset_view = vec3<f32>(view_center.x + uv.x * radius, view_center.y + uv.y * radius, view_center.z);
  out.clip_pos = u.proj * vec4<f32>(offset_view, 1.0);
  out.quad_uv = uv;
  out.view_center = view_center;

  let base_col = select(vis.color_dark_r.rgb, vis.color_light_s.rgb, u.params1.x > 0.5);
  let hl_col = vec3<f32>(1.0, 0.72, 0.05); // Crisp Okabe-Ito gold-amber highlight
  out.color = select(base_col, mix(base_col, hl_col, 0.78), is_hl);
  out.radius = radius;
  out.alpha = select(1.0, solv_opacity, is_solv == 1u && pass_mode == 2u);
  out.highlight = select(0.0, 1.0, is_hl);
  return out;
}

struct FsOut {
  @location(0) color: vec4<f32>,
  @builtin(frag_depth) depth: f32,
};

@fragment
fn fs_main(in: VsOut) -> FsOut {
  let r2 = dot(in.quad_uv, in.quad_uv);
  if (r2 > 1.0) {
    discard;
  }
  let nz = sqrt(max(0.0, 1.0 - r2));
  let normal = vec3<f32>(in.quad_uv.x, in.quad_uv.y, nz);

  // Exact perspective sphere surface depth in WebGPU [0, 1]
  let hit_view = in.view_center + normal * in.radius;
  let clip = u.proj * vec4<f32>(hit_view, 1.0);
  let frag_depth = clamp(clip.z / clip.w, 0.0, 1.0);

  // Studio 3-point lighting + hemisphere fill + specular
  let key_dir = normalize(vec3<f32>(0.45, 0.65, 0.62));
  let fill_dir = normalize(vec3<f32>(-0.65, -0.30, 0.50));
  let view_dir = vec3<f32>(0.0, 0.0, 1.0);

  let diff_key = max(dot(normal, key_dir), 0.0);
  let diff_fill = max(dot(normal, fill_dir), 0.0);
  let hemi = 0.5 + 0.5 * normal.y;
  let ambient = mix(0.24, 0.36, hemi);

  let half_vec = normalize(key_dir + view_dir);
  let spec_pow = select(42.0, 28.0, u.params1.x > 0.5);
  let spec = pow(max(dot(normal, half_vec), 0.0), spec_pow) * select(0.34, 0.24, u.params1.x > 0.5);

  // Subtle silhouette rim / publication outline crispness
  let rim = pow(1.0 - nz, 2.6);
  var lit = in.color * (ambient + 0.68 * diff_key + 0.18 * diff_fill) + vec3<f32>(spec);

  if (in.highlight > 0.5) {
    lit = lit + vec3<f32>(1.0, 0.78, 0.18) * (0.45 * rim + 0.12);
  } else if (u.params1.x > 0.5) {
    // Crisp dark silhouette edge on white publication canvas
    lit = mix(lit, lit * 0.45, smoothstep(0.55, 0.96, rim));
  } else {
    lit = lit + vec3<f32>(0.22, 0.30, 0.44) * (0.16 * rim);
  }

  var out: FsOut;
  out.color = vec4<f32>(clamp(lit, vec3<f32>(0.0), vec3<f32>(1.0)), in.alpha);
  out.depth = frag_depth;
  return out;
}
`;

export const BOND_SHADER_WGSL = /* wgsl */ `
struct RenderUniforms {
  view: mat4x4<f32>,
  proj: mat4x4<f32>,
  params0: vec4<f32>, // x = rep_mode, y = atom_scale, z = solvent_opacity, w = pass_mode
  params1: vec4<f32>, // x = is_light_theme, y = highlight_res_id_f32
  bg_color: vec4<f32>,
};

struct AtomPosDF {
  hi: vec4<f32>,
  lo: vec4<f32>,
};

struct VisualAtom {
  color_dark_r: vec4<f32>,
  color_light_s: vec4<f32>,
  info: vec4<u32>,
};

struct BondPair {
  a: u32,
  b: u32,
  is_solvent: u32,
  pad: u32,
};

@group(0) @binding(0) var<uniform> u: RenderUniforms;
@group(0) @binding(1) var<storage, read> atoms: array<AtomPosDF>;
@group(0) @binding(2) var<storage, read> visuals: array<VisualAtom>;
@group(0) @binding(3) var<storage, read> bonds: array<BondPair>;

struct VsOut {
  @builtin(position) clip_pos: vec4<f32>,
  @location(0) view_normal: vec3<f32>,
  @location(1) color: vec3<f32>,
  @location(2) alpha: f32,
  @location(3) highlight: f32,
};

// 10-sided split-colored cylinder: 2 halves * 10 segments * 6 verts = 120 vertices per bond instance
const N_SEG: u32 = 10u;

@vertex
fn vs_main(
  @builtin(vertex_index) vid: u32,
  @builtin(instance_index) inst: u32,
) -> VsOut {
  var out: VsOut;
  let rep_mode = u32(u.params0.x + 0.5);
  let bond = bonds[inst];
  let pass_mode = u32(u.params0.w + 0.5);
  let solv_opacity = u.params0.z;

  var culled = rep_mode == 0u; // No bonds in Spacefill
  if (bond.is_solvent == 1u && solv_opacity <= 0.01) {
    culled = true;
  }
  if (pass_mode == 1u && bond.is_solvent == 1u) {
    culled = true;
  }
  if (pass_mode == 2u && bond.is_solvent == 0u) {
    culled = true;
  }

  let vis_a = visuals[bond.a];
  let vis_b = visuals[bond.b];
  if (((vis_a.info.z | vis_b.info.z) & 2u) != 0u) {
    culled = true;
  }

  let p_a = atoms[bond.a].hi.xyz;
  let p_b = atoms[bond.b].hi.xyz;
  let delta = p_b - p_a;
  let bond_len = length(delta);

  // Skip bonds split across PBC wrap boundary (> 0.35 nm) or degenerate
  if (culled || bond_len < 1e-4 || bond_len > 0.35) {
    out.clip_pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
    out.view_normal = vec3<f32>(0.0, 0.0, 1.0);
    out.color = vec3<f32>(0.0);
    out.alpha = 0.0;
    out.highlight = 0.0;
    return out;
  }

  // Decode half (0 = atom A half, 1 = atom B half), segment [0..N_SEG-1], and quad vertex [0..5]
  let half_idx = vid / (N_SEG * 6u);
  let rem = vid % (N_SEG * 6u);
  let seg = rem / 6u;
  let v_in_quad = rem % 6u;

  var s_off = 0u;
  var t_end = 0u;
  switch (v_in_quad) {
    case 0u: { s_off = 0u; t_end = 0u; }
    case 1u: { s_off = 1u; t_end = 0u; }
    case 2u: { s_off = 1u; t_end = 1u; }
    case 3u: { s_off = 0u; t_end = 0u; }
    case 4u: { s_off = 1u; t_end = 1u; }
    default: { s_off = 0u; t_end = 1u; }
  }

  let seg_id = (seg + s_off) % N_SEG;
  let ang = f32(seg_id) * (6.28318530718 / f32(N_SEG));
  let ca = cos(ang);
  let sa = sin(ang);

  let axis = delta / bond_len;
  let ref_up = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(axis.y) > 0.9);
  let u_vec = normalize(cross(ref_up, axis));
  let v_vec = cross(axis, u_vec);

  let cyl_rad_base = select(
    select(0.020, 0.014, bond.is_solvent == 1u), // Ball-and-stick
    select(0.030, 0.022, bond.is_solvent == 1u), // Licorice
    rep_mode == 2u,
  );
  let cyl_rad = cyl_rad_base * u.params0.y;

  let t_frac = select(
    select(0.0, 0.5, t_end == 1u),
    select(0.5, 1.0, t_end == 1u),
    half_idx == 1u,
  );

  let radial = u_vec * ca + v_vec * sa;
  let world_pos = mix(p_a, p_b, t_frac) + radial * cyl_rad;
  let view_pos = u.view * vec4<f32>(world_pos, 1.0);
  out.clip_pos = u.proj * view_pos;
  out.view_normal = normalize((u.view * vec4<f32>(radial, 0.0)).xyz);

  var vis_cur = vis_a;
  if (half_idx == 1u) {
    vis_cur = vis_b;
  }
  let is_hl = ((vis_cur.info.z & 1u) != 0u) || (u.params1.y >= 0.0 && f32(vis_cur.info.y) == u.params1.y);
  let base_col = select(vis_cur.color_dark_r.rgb, vis_cur.color_light_s.rgb, u.params1.x > 0.5);
  let hl_col = vec3<f32>(1.0, 0.72, 0.05);
  out.color = select(base_col, mix(base_col, hl_col, 0.78), is_hl);
  out.alpha = select(1.0, solv_opacity, bond.is_solvent == 1u && pass_mode == 2u);
  out.highlight = select(0.0, 1.0, is_hl);
  return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
  let n = normalize(in.view_normal);
  let key_dir = normalize(vec3<f32>(0.45, 0.65, 0.62));
  let fill_dir = normalize(vec3<f32>(-0.65, -0.30, 0.50));
  let diff = 0.28 + 0.62 * max(dot(n, key_dir), 0.0) + 0.16 * max(dot(n, fill_dir), 0.0);
  let half_vec = normalize(key_dir + vec3<f32>(0.0, 0.0, 1.0));
  let spec = pow(max(dot(n, half_vec), 0.0), 32.0) * 0.24;
  var col = in.color * diff + vec3<f32>(spec);
  if (in.highlight > 0.5) {
    col = col + vec3<f32>(0.18, 0.12, 0.02);
  }
  return vec4<f32>(clamp(col, vec3<f32>(0.0), vec3<f32>(1.0)), in.alpha);
}
`;

export const BOX_WIRE_SHADER_WGSL = /* wgsl */ `
struct RenderUniforms {
  view: mat4x4<f32>,
  proj: mat4x4<f32>,
  params0: vec4<f32>,
  params1: vec4<f32>, // x = is_light_theme
  bg_color: vec4<f32>,
};

// Reads the first 48 bytes of SimState (or scrub_box_buf): h_col_hi[0..2] = columns a, b, c of H!
struct BoxCols {
  a: vec4<f32>,
  b: vec4<f32>,
  c: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: RenderUniforms;
@group(0) @binding(1) var<storage, read> box_cols: BoxCols;

struct VsOut {
  @builtin(position) clip_pos: vec4<f32>,
  @location(0) color: vec4<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
  let a = box_cols.a.xyz;
  let b = box_cols.b.xyz;
  let c = box_cols.c.xyz;

  var corners = array<vec3<f32>, 8>(
    vec3<f32>(0.0, 0.0, 0.0),
    a,
    b,
    a + b,
    c,
    a + c,
    b + c,
    a + b + c,
  );
  // 12 edges = 24 line-list vertices
  var edges = array<u32, 24>(
    0u, 1u,  2u, 3u,  4u, 5u,  6u, 7u, // along a
    0u, 2u,  1u, 3u,  4u, 6u,  5u, 7u, // along b
    0u, 4u,  1u, 5u,  2u, 6u,  3u, 7u, // along c
  );

  let p = corners[edges[vid]];
  var out: VsOut;
  out.clip_pos = u.proj * u.view * vec4<f32>(p, 1.0);
  // Color axes a/b/c slightly at origin, subtle technical wireframe elsewhere
  let is_light = u.params1.x > 0.5;
  let base_wire = select(vec4<f32>(0.34, 0.45, 0.62, 0.68), vec4<f32>(0.22, 0.28, 0.38, 0.72), is_light);
  if (vid < 2u) {
    out.color = vec4<f32>(0.90, 0.36, 0.28, 0.85); // a-axis
  } else if (vid >= 8u && vid < 10u) {
    out.color = vec4<f32>(0.18, 0.76, 0.48, 0.85); // b-axis
  } else if (vid >= 16u && vid < 18u) {
    out.color = vec4<f32>(0.32, 0.66, 0.95, 0.85); // c-axis
  } else {
    out.color = base_wire;
  }
  return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
  return in.color;
}
`;
