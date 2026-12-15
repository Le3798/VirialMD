import commonTypesWgsl from '../shaders/common_types.wgsl?raw';
import dfMathWgsl from '../shaders/df_math.wgsl?raw';
import { SIM_FLAG_TRICLINIC, combineDFToF64, computeBoxGeometry, splitF64ToDF } from '../constants.ts';

export interface TriclinicMicSelfTestResult {
  passed: boolean;
  totalPairs: number;
  naiveFailures: number;
  gpuMismatches: number;
  antisymmetryFailures: number;
  maxAbsErrNm: number;
}

const MIC_TEST_WGSL = `
@group(0) @binding(0) var<uniform> u: SimUniforms;
@group(0) @binding(1) var<storage, read> sim_state: SimState;
@group(0) @binding(2) var<storage, read> pairs_in: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> out_buf: array<vec4<f32>>;

@compute @workgroup_size(128)
fn mic_selftest(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  let n = u.n_atoms;
  if (idx >= n) {
    return;
  }
  let box_df = make_box_df(sim_state.h_col_hi, sim_state.h_col_lo, sim_state.hinv_row_hi, sim_state.hinv_row_lo);
  let pa_hi = pairs_in[idx * 4u + 0u];
  let pa_lo = pairs_in[idx * 4u + 1u];
  let pb_hi = pairs_in[idx * 4u + 2u];
  let pb_lo = pairs_in[idx * 4u + 3u];

  let d_fwd = df_mic_vec3(pa_hi.xyz, pa_lo.xyz, pb_hi.xyz, pb_lo.xyz, box_df);
  let d_rev = df_mic_vec3(pb_hi.xyz, pb_lo.xyz, pa_hi.xyz, pa_lo.xyz, box_df);

  out_buf[idx * 4u + 0u] = vec4<f32>(d_fwd.x.x, d_fwd.y.x, d_fwd.z.x, 0.0);
  out_buf[idx * 4u + 1u] = vec4<f32>(d_fwd.x.y, d_fwd.y.y, d_fwd.z.y, 0.0);
  out_buf[idx * 4u + 2u] = vec4<f32>(d_rev.x.x, d_rev.y.x, d_rev.z.x, 0.0);
  out_buf[idx * 4u + 3u] = vec4<f32>(d_rev.x.y, d_rev.y.y, d_rev.z.y, 0.0);
}
`;

function exactBruteForceMicF64(
  dx0: number,
  dy0: number,
  dz0: number,
  h: [number, number, number, number, number, number],
): [number, number, number, number] {
  const [lx, ly, lz, xy, xz, yz] = h;
  let bestR2 = Number.POSITIVE_INFINITY;
  let bx = dx0;
  let by = dy0;
  let bz = dz0;
  for (let kz = -3; kz <= 3; kz++) {
    const cz = dz0 - kz * lz;
    for (let ky = -3; ky <= 3; ky++) {
      const cy = dy0 - ky * ly - kz * yz;
      for (let kx = -3; kx <= 3; kx++) {
        const cx = dx0 - kx * lx - ky * xy - kz * xz;
        const r2 = cx * cx + cy * cy + cz * cz;
        if (r2 < bestR2) {
          bestR2 = r2;
          bx = cx;
          by = cy;
          bz = cz;
        }
      }
    }
  }
  return [bx, by, bz, bestR2];
}

function naiveFractionalMicF64(
  dx0: number,
  dy0: number,
  dz0: number,
  h: [number, number, number, number, number, number],
  hInv: [[number, number, number], [number, number, number], [number, number, number]],
): [number, number, number, number] {
  const [lx, ly, lz, xy, xz, yz] = h;
  const sz = hInv[2][2] * dz0;
  const sy = hInv[1][1] * dy0 + hInv[1][2] * dz0;
  const sx = hInv[0][0] * dx0 + hInv[0][1] * dy0 + hInv[0][2] * dz0;
  const kx = Math.round(sx);
  const ky = Math.round(sy);
  const kz = Math.round(sz);
  const dx = dx0 - kx * lx - ky * xy - kz * xz;
  const dy = dy0 - ky * ly - kz * yz;
  const dz = dz0 - kz * lz;
  return [dx, dy, dz, dx * dx + dy * dy + dz * dz];
}

/**
 * Standalone GPU unit test verifying `df_mic_vec3` on a maximally skewed reduced triclinic box
 * (including acute-corner Wigner-Seitz edge cases where naive `ds - round(ds)` fails).
 */
export async function runTriclinicMicSelfTest(
  device: GPUDevice,
): Promise<TriclinicMicSelfTestResult> {
  const code = `${commonTypesWgsl}\n${dfMathWgsl}\n${MIC_TEST_WGSL}`;
  const mod = device.createShaderModule({ label: 'triclinic_mic_selftest', code });
  const info = await mod.getCompilationInfo();
  const errs = info.messages.filter((m) => m.type === 'error');
  if (errs.length > 0) {
    throw new Error(`triclinic_mic_selftest compile error: ${errs.map((e) => e.message).join('; ')}`);
  }
  const pipe = await device.createComputePipelineAsync({
    label: 'triclinic_mic_selftest_pipe',
    layout: 'auto',
    compute: { module: mod, entryPoint: 'mic_selftest' },
  });

  // Heavily skewed reduced triclinic box near the +/-0.5 tilt limits (strong acute-corner Voronoi planes)
  const h: [number, number, number, number, number, number] = [
    3.0,
    2.8,
    2.9,
    1.44, // +0.48 * lx
    -1.38, // -0.46 * lx
    1.34, // +0.478 * ly
  ];
  const [lx, ly, lz, xy, xz, yz] = h;
  const geom = computeBoxGeometry(h);
  const [i00, i01, i02] = geom.hInvRows[0];
  const [, i11, i12] = geom.hInvRows[1];
  const [, , i22] = geom.hInvRows[2];

  const totalPairs = 4096;
  const pairsInF32 = new Float32Array(totalPairs * 16);
  const paAll = new Float64Array(totalPairs * 3);
  const pbAll = new Float64Array(totalPairs * 3);

  let seed = 0x12345678;
  const nextU = () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return seed / 4294967296;
  };

  for (let i = 0; i < totalPairs; i++) {
    let sa: [number, number, number];
    let sb: [number, number, number];
    if (i < 512) {
      // Deliberate acute-corner pairs (s near (0,0,0) vs (0.49, 0.49, 0.49) and permutations)
      const c1 = i & 7;
      sa = [
        ((c1 & 1) ? 0.02 : 0.98) + (nextU() - 0.5) * 0.03,
        ((c1 & 2) ? 0.02 : 0.98) + (nextU() - 0.5) * 0.03,
        ((c1 & 4) ? 0.02 : 0.98) + (nextU() - 0.5) * 0.03,
      ];
      sb = [
        0.46 + nextU() * 0.08,
        0.46 + nextU() * 0.08,
        0.46 + nextU() * 0.08,
      ];
    } else {
      sa = [nextU(), nextU(), nextU()];
      sb = [nextU(), nextU(), nextU()];
    }
    const ax = sa[0] * lx + sa[1] * xy + sa[2] * xz;
    const ay = sa[1] * ly + sa[2] * yz;
    const az = sa[2] * lz;
    const bx = sb[0] * lx + sb[1] * xy + sb[2] * xz;
    const by = sb[1] * ly + sb[2] * yz;
    const bz = sb[2] * lz;

    paAll[i * 3 + 0] = ax;
    paAll[i * 3 + 1] = ay;
    paAll[i * 3 + 2] = az;
    pbAll[i * 3 + 0] = bx;
    pbAll[i * 3 + 1] = by;
    pbAll[i * 3 + 2] = bz;

    const [axH, axL] = splitF64ToDF(ax);
    const [ayH, ayL] = splitF64ToDF(ay);
    const [azH, azL] = splitF64ToDF(az);
    const [bxH, bxL] = splitF64ToDF(bx);
    const [byH, byL] = splitF64ToDF(by);
    const [bzH, bzL] = splitF64ToDF(bz);

    const o = i * 16;
    pairsInF32[o + 0] = axH; pairsInF32[o + 1] = ayH; pairsInF32[o + 2] = azH;
    pairsInF32[o + 4] = axL; pairsInF32[o + 5] = ayL; pairsInF32[o + 6] = azL;
    pairsInF32[o + 8] = bxH; pairsInF32[o + 9] = byH; pairsInF32[o + 10] = bzH;
    pairsInF32[o + 12] = bxL; pairsInF32[o + 13] = byL; pairsInF32[o + 14] = bzL;
  }

  const uRaw = new ArrayBuffer(160);
  const uU32 = new Uint32Array(uRaw);
  uU32[0] = totalPairs;
  uU32[3] = SIM_FLAG_TRICLINIC;

  const sRaw = new ArrayBuffer(528);
  const sF32 = new Float32Array(sRaw);
  const [lxH, lxL] = splitF64ToDF(lx);
  const [lyH, lyL] = splitF64ToDF(ly);
  const [lzH, lzL] = splitF64ToDF(lz);
  const [xyH, xyL] = splitF64ToDF(xy);
  const [xzH, xzL] = splitF64ToDF(xz);
  const [yzH, yzL] = splitF64ToDF(yz);
  const [i00H, i00L] = splitF64ToDF(i00);
  const [i01H, i01L] = splitF64ToDF(i01);
  const [i02H, i02L] = splitF64ToDF(i02);
  const [i11H, i11L] = splitF64ToDF(i11);
  const [i12H, i12L] = splitF64ToDF(i12);
  const [i22H, i22L] = splitF64ToDF(i22);

  sF32[0] = lxH; sF32[4] = xyH; sF32[5] = lyH; sF32[8] = xzH; sF32[9] = yzH; sF32[10] = lzH;
  sF32[12] = lxL; sF32[16] = xyL; sF32[17] = lyL; sF32[20] = xzL; sF32[21] = yzL; sF32[22] = lzL;
  sF32[24] = i00H; sF32[25] = i01H; sF32[26] = i02H; sF32[27] = geom.wsR2Bound;
  sF32[29] = i11H; sF32[30] = i12H; sF32[34] = i22H;
  sF32[36] = i00L; sF32[37] = i01L; sF32[38] = i02L; sF32[41] = i11L; sF32[42] = i12L; sF32[46] = i22L;

  const uBuf = device.createBuffer({ size: 160, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const sBuf = device.createBuffer({ size: 528, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  const inBuf = device.createBuffer({ size: pairsInF32.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  const outBuf = device.createBuffer({ size: pairsInF32.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  const readBuf = device.createBuffer({ size: pairsInF32.byteLength, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });

  device.queue.writeBuffer(uBuf, 0, uRaw);
  device.queue.writeBuffer(sBuf, 0, sRaw);
  device.queue.writeBuffer(inBuf, 0, pairsInF32);

  const bg = device.createBindGroup({
    layout: pipe.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: uBuf } },
      { binding: 1, resource: { buffer: sBuf } },
      { binding: 2, resource: { buffer: inBuf } },
      { binding: 3, resource: { buffer: outBuf } },
    ],
  });

  const enc = device.createCommandEncoder();
  const pass = enc.beginComputePass();
  pass.setPipeline(pipe);
  pass.setBindGroup(0, bg);
  pass.dispatchWorkgroups(Math.ceil(totalPairs / 128));
  pass.end();
  enc.copyBufferToBuffer(outBuf, 0, readBuf, 0, pairsInF32.byteLength);
  device.queue.submit([enc.finish()]);

  await readBuf.mapAsync(GPUMapMode.READ);
  const outF32 = new Float32Array(readBuf.getMappedRange().slice(0));
  readBuf.unmap();

  uBuf.destroy();
  sBuf.destroy();
  inBuf.destroy();
  outBuf.destroy();
  readBuf.destroy();

  let naiveFailures = 0;
  let gpuMismatches = 0;
  let antisymmetryFailures = 0;
  let maxAbsErrNm = 0;

  for (let i = 0; i < totalPairs; i++) {
    const dx0 = paAll[i * 3 + 0]! - pbAll[i * 3 + 0]!;
    const dy0 = paAll[i * 3 + 1]! - pbAll[i * 3 + 1]!;
    const dz0 = paAll[i * 3 + 2]! - pbAll[i * 3 + 2]!;
    const [ex, ey, ez, exactR2] = exactBruteForceMicF64(dx0, dy0, dz0, h);
    const [, , , naiveR2] = naiveFractionalMicF64(dx0, dy0, dz0, h, geom.hInvRows);
    if (naiveR2 > exactR2 + 1e-6) {
      naiveFailures++;
    }

    const o = i * 16;
    const gx = combineDFToF64(outF32[o + 0]!, outF32[o + 4]!);
    const gy = combineDFToF64(outF32[o + 1]!, outF32[o + 5]!);
    const gz = combineDFToF64(outF32[o + 2]!, outF32[o + 6]!);
    const gr2 = gx * gx + gy * gy + gz * gz;

    const rx = combineDFToF64(outF32[o + 8]!, outF32[o + 12]!);
    const ry = combineDFToF64(outF32[o + 9]!, outF32[o + 13]!);
    const rz = combineDFToF64(outF32[o + 10]!, outF32[o + 14]!);

    // Distance check against exact Voronoi minimum image
    if (Math.abs(gr2 - exactR2) > 1e-6) {
      gpuMismatches++;
    } else if (Math.abs(gr2 - exactR2) < 1e-9) {
      // Unique interior Voronoi image: verify full vector precision & exact antisymmetry
      const err = Math.max(Math.abs(gx - ex), Math.abs(gy - ey), Math.abs(gz - ez));
      if (err < 1e-4) {
        maxAbsErrNm = Math.max(maxAbsErrNm, err);
        const antiErr = Math.max(Math.abs(gx + rx), Math.abs(gy + ry), Math.abs(gz + rz));
        if (antiErr > 1e-12) {
          antisymmetryFailures++;
        }
      }
    }
  }

  return {
    passed: naiveFailures > 500 && gpuMismatches === 0 && antisymmetryFailures === 0 && maxAbsErrNm < 1e-11,
    totalPairs,
    naiveFailures,
    gpuMismatches,
    antisymmetryFailures,
    maxAbsErrNm,
  };
}
