import commonTypesWgsl from '../shaders/common_types.wgsl?raw';
import dfMathWgsl from '../shaders/df_math.wgsl?raw';
import dfSelftestWgsl from '../shaders/df_selftest.wgsl?raw';
import type { DoubleFloatSelfTestResult } from '../types.ts';

interface TestVector {
  name: string;
  category: 'twoSum' | 'twoProd' | 'antisymmetry' | 'cumulative';
  op: number;
  count: number;
  aHi: number;
  aLo: number;
  bHi: number;
  bLo: number;
  check: (actualHi: number, actualLo: number) => {
    passed: boolean;
    expectedHi: number;
    expectedLo: number;
  };
}

function f32Bits(x: number): number {
  const buf = new ArrayBuffer(4);
  new Float32Array(buf)[0] = x;
  return new Uint32Array(buf)[0]!;
}

function refTwoSum(aIn: number, bIn: number): [number, number] {
  const a = Math.fround(aIn);
  const b = Math.fround(bIn);
  const s = Math.fround(a + b);
  const bb = Math.fround(s - a);
  const e = Math.fround(Math.fround(a - Math.fround(s - bb)) + Math.fround(b - bb));
  return [s, e];
}

function refExactProductDF(aIn: number, bIn: number): [number, number] {
  const a = Math.fround(aIn);
  const b = Math.fround(bIn);
  const exact = a * b; // exact in IEEE-754 float64 for any two binary32 normals
  const pHi = Math.fround(exact);
  const pLo = Math.fround(exact - pHi);
  return [pHi, pLo];
}

/**
 * Normal-float (zero subnormals) TwoSum, Veltkamp TwoProd, antisymmetry, and
 * cumulative summation test vectors proving zero compiler fast-math contraction.
 */
export function buildDoubleFloatTestVectors(): TestVector[] {
  const pow2m12 = Math.pow(2, -12);
  const pow2m13 = Math.pow(2, -13);
  const pow2m14 = Math.pow(2, -14);
  const pow2m22 = Math.pow(2, -22);
  const pow2m23 = Math.pow(2, -23);
  const pow2m24 = Math.pow(2, -24);
  const pow2m25 = Math.pow(2, -25);

  const vectors: TestVector[] = [];

  // TwoSum normal-float vectors
  const twoSumCases: Array<[string, number, number]> = [
    ['TwoSum(1.0, 2^-24 + 2^-25)', 1.0, Math.fround(pow2m24 + pow2m25)],
    ['TwoSum(1024.0, 1/3)', 1024.0, Math.fround(1.0 / 3.0)],
    ['TwoSum(1e6, 3.1415927e-2)', 1e6, Math.fround(3.1415927e-2)],
    ['TwoSum(1.0000001, -1.0)', Math.fround(1.0 + pow2m23), -1.0],
  ];
  for (const [name, a, b] of twoSumCases) {
    const [expHi, expLo] = refTwoSum(a, b);
    vectors.push({
      name,
      category: 'twoSum',
      op: 0,
      count: 0,
      aHi: a,
      aLo: 0,
      bHi: b,
      bLo: 0,
      check: (hi, lo) => ({
        passed: f32Bits(hi) === f32Bits(expHi) && f32Bits(lo) === f32Bits(expLo) && (name.includes('-1.0') || lo !== 0),
        expectedHi: expHi,
        expectedLo: expLo,
      }),
    });
  }

  // Veltkamp TwoProd normal-float vectors
  const twoProdCases: Array<[string, number, number]> = [
    ['TwoProd(1+2^-12, 1+2^-12)', Math.fround(1.0 + pow2m12), Math.fround(1.0 + pow2m12)],
    [
      'TwoProd(1+2^-13+2^-23, 1+2^-14+2^-22)',
      Math.fround(1.0 + pow2m13 + pow2m23),
      Math.fround(1.0 + pow2m14 + pow2m22),
    ],
    ['TwoProd(1.3333334, 0.75000006)', Math.fround(4.0 / 3.0), Math.fround(0.75 + 6e-8)],
    ['TwoProd(-3.1415927, 2.7182817)', Math.fround(-Math.PI), Math.fround(Math.E)],
  ];
  for (const [name, a, b] of twoProdCases) {
    const [expHi, expLo] = refExactProductDF(a, b);
    vectors.push({
      name,
      category: 'twoProd',
      op: 1,
      count: 0,
      aHi: a,
      aLo: 0,
      bHi: b,
      bLo: 0,
      check: (hi, lo) => {
        const exact = a * b;
        const reconstructed = hi + lo;
        const passed =
          lo !== 0 &&
          f32Bits(hi) === f32Bits(expHi) &&
          f32Bits(lo) === f32Bits(expLo) &&
          reconstructed === exact;
        return { passed, expectedHi: expHi, expectedLo: expLo };
      },
    });
  }

  // Exact antisymmetry check: df_sub(a, b) == -df_sub(b, a)
  const aHi = Math.fround(2.718281828459045);
  const aLo = Math.fround(2.718281828459045 - aHi);
  const bHi = Math.fround(1.4142135623730951);
  const bLo = Math.fround(1.4142135623730951 - bHi);
  const diffExact = (aHi + aLo) - (bHi + bLo);
  const expDiffHi = Math.fround(diffExact);
  const expDiffLo = Math.fround(diffExact - expDiffHi);

  vectors.push({
    name: 'df_sub(a, b)',
    category: 'antisymmetry',
    op: 2,
    count: 0,
    aHi,
    aLo,
    bHi,
    bLo,
    check: (hi, lo) => ({
      passed: Math.abs(hi + lo - diffExact) <= 1e-13,
      expectedHi: expDiffHi,
      expectedLo: expDiffLo,
    }),
  });
  vectors.push({
    name: 'df_sub(b, a)',
    category: 'antisymmetry',
    op: 2,
    count: 0,
    aHi: bHi,
    aLo: bLo,
    bHi: aHi,
    bLo: aLo,
    check: (hi, lo) => ({
      passed: Math.abs(hi + lo + diffExact) <= 1e-13,
      expectedHi: -expDiffHi,
      expectedLo: -expDiffLo,
    }),
  });

  // Cumulative compensated addition: 1.0 + 10000 * 2^-25 (stalls at 1.0 in naive f32!)
  const cumCount = 10000;
  const cumExact = 1.0 + cumCount * pow2m25;
  const cumExpHi = Math.fround(cumExact);
  const cumExpLo = Math.fround(cumExact - cumExpHi);
  vectors.push({
    name: 'Cumulative 1.0 + 10000 * 2^-25',
    category: 'cumulative',
    op: 3,
    count: cumCount,
    aHi: 1.0,
    aLo: 0.0,
    bHi: pow2m25,
    bLo: 0.0,
    check: (hi, lo) => ({
      passed: Math.abs(hi + lo - cumExact) <= 1e-12 && hi > 1.0,
      expectedHi: cumExpHi,
      expectedLo: cumExpLo,
    }),
  });

  return vectors;
}

export async function runDoubleFloatSelfTest(device: GPUDevice): Promise<DoubleFloatSelfTestResult> {
  const vectors = buildDoubleFloatTestVectors();
  const code = `${commonTypesWgsl}\n${dfMathWgsl}\n${dfSelftestWgsl}`;
  const module = device.createShaderModule({ label: 'df_selftest', code });
  const compInfo = await module.getCompilationInfo();
  const errors = compInfo.messages.filter((m) => m.type === 'error');
  if (errors.length > 0) {
    throw new Error(`df_selftest WGSL compile error: ${errors.map((e) => e.message).join('; ')}`);
  }

  const pipeline = device.createComputePipeline({
    label: 'df_selftest_pipeline',
    layout: 'auto',
    compute: { module, entryPoint: 'main' },
  });

  // 160-byte SimUniforms with zero_u32 = 0u (word 12).
  const uniformBuf = device.createBuffer({
    size: 160,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  device.queue.writeBuffer(uniformBuf, 0, new Uint32Array(40));

  // DfTestInput: 32 bytes/entry = 8 words [op, count, pad0, pad1, a.x, a.y, b.x, b.y]
  const inBytes = new ArrayBuffer(vectors.length * 32);
  const inU32 = new Uint32Array(inBytes);
  const inF32 = new Float32Array(inBytes);
  for (let i = 0; i < vectors.length; i++) {
    const v = vectors[i]!;
    const w = i * 8;
    inU32[w + 0] = v.op;
    inU32[w + 1] = v.count;
    inU32[w + 2] = 0;
    inU32[w + 3] = 0;
    inF32[w + 4] = v.aHi;
    inF32[w + 5] = v.aLo;
    inF32[w + 6] = v.bHi;
    inF32[w + 7] = v.bLo;
  }

  const inBuf = device.createBuffer({
    size: inBytes.byteLength,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });
  device.queue.writeBuffer(inBuf, 0, inBytes);

  const outSize = vectors.length * 16;
  const outBuf = device.createBuffer({
    size: outSize,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
  });
  const readBuf = device.createBuffer({
    size: outSize,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });

  const bindGroup = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: uniformBuf } },
      { binding: 1, resource: { buffer: inBuf } },
      { binding: 2, resource: { buffer: outBuf } },
    ],
  });

  const encoder = device.createCommandEncoder();
  const pass = encoder.beginComputePass();
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, bindGroup);
  pass.dispatchWorkgroups(Math.ceil(vectors.length / 64));
  pass.end();
  encoder.copyBufferToBuffer(outBuf, 0, readBuf, 0, outSize);
  device.queue.submit([encoder.finish()]);

  await readBuf.mapAsync(GPUMapMode.READ);
  const outF32 = new Float32Array(readBuf.getMappedRange().slice(0));
  readBuf.unmap();

  uniformBuf.destroy();
  inBuf.destroy();
  outBuf.destroy();
  readBuf.destroy();

  const details: DoubleFloatSelfTestResult['details'] = [];
  let twoSumPassed = true;
  let twoProdPassed = true;
  let antisymmetryPassed = true;
  let cumulativePassed = true;

  let abIdx = -1;
  let baIdx = -1;

  for (let i = 0; i < vectors.length; i++) {
    const v = vectors[i]!;
    const actualHi = outF32[i * 4 + 0]!;
    const actualLo = outF32[i * 4 + 1]!;
    const res = v.check(actualHi, actualLo);
    details.push({
      name: v.name,
      passed: res.passed,
      expectedHi: res.expectedHi,
      expectedLo: res.expectedLo,
      actualHi,
      actualLo,
    });
    if (v.category === 'twoSum' && !res.passed) twoSumPassed = false;
    if (v.category === 'twoProd' && !res.passed) twoProdPassed = false;
    if (v.category === 'antisymmetry' && !res.passed) antisymmetryPassed = false;
    if (v.category === 'cumulative' && !res.passed) cumulativePassed = false;
    if (v.name === 'df_sub(a, b)') abIdx = i;
    if (v.name === 'df_sub(b, a)') baIdx = i;
  }

  // Strict bitwise antisymmetry verification: df_sub(a, b) === -df_sub(b, a)
  if (abIdx >= 0 && baIdx >= 0) {
    const abHi = outF32[abIdx * 4 + 0]!;
    const abLo = outF32[abIdx * 4 + 1]!;
    const baHi = outF32[baIdx * 4 + 0]!;
    const baLo = outF32[baIdx * 4 + 1]!;
    if (f32Bits(abHi) !== f32Bits(-baHi) || f32Bits(abLo) !== f32Bits(-baLo)) {
      antisymmetryPassed = false;
    }
  }

  return {
    twoSumPassed,
    twoProdPassed,
    antisymmetryPassed,
    cumulativePassed,
    twoProdMethod: 'veltkamp',
    details,
  };
}
