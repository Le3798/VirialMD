import commonTypesWgsl from '../shaders/common_types.wgsl?raw';
import stockhamFftWgsl from '../shaders/stockham_fft.wgsl?raw';

export interface StockhamFftTestResult {
  passed: boolean;
  cases: Array<{
    dims: [number, number, number];
    fwdRelL2Err: number;
    roundTripRelL2Err: number;
    parsevalRelErr: number;
    passed: boolean;
  }>;
}

export function buildFftAxisCfgU32(
  kx: number,
  ky: number,
  kz: number,
  axis: 0 | 1 | 2,
  dirSign: -1 | 1,
): { bytes: ArrayBuffer; wgX: number; wgY: number } {
  const n = axis === 0 ? kx : axis === 1 ? ky : kz;
  const log2N = Math.round(Math.log2(n));
  const linesPerWg = 512 / n;
  const totalLines = (kx * ky * kz) / n;
  const totalWg = Math.ceil(totalLines / linesPerWg);
  const wgX = Math.min(totalWg, 32768);
  const wgY = Math.ceil(totalWg / wgX);

  const bytes = new ArrayBuffer(48);
  const u32 = new Uint32Array(bytes);
  const f32 = new Float32Array(bytes);
  u32[0] = kx;
  u32[1] = ky;
  u32[2] = kz;
  u32[3] = axis;
  u32[4] = log2N;
  u32[5] = linesPerWg;
  u32[6] = totalLines;
  u32[7] = wgX;
  f32[8] = dirSign;
  return { bytes, wgX, wgY };
}

/** Exact CPU float64 1D DFT along one axis of a 3D complex grid (used as ground-truth reference). */
function cpuDft3DF64(
  reIn: Float64Array,
  imIn: Float64Array,
  kx: number,
  ky: number,
  kz: number,
  dirSign: -1 | 1,
): { re: Float64Array; im: Float64Array } {
  const n = kx * ky * kz;
  let reA = new Float64Array(reIn);
  let imA = new Float64Array(imIn);
  let reB = new Float64Array(n);
  let imB = new Float64Array(n);

  const transformAxis = (axis: 0 | 1 | 2) => {
    const len = axis === 0 ? kx : axis === 1 ? ky : kz;
    const twoPiOverLen = (dirSign * 2.0 * Math.PI) / len;
    const cosTab = new Float64Array(len * len);
    const sinTab = new Float64Array(len * len);
    for (let k = 0; k < len; k++) {
      for (let t = 0; t < len; t++) {
        const ang = twoPiOverLen * k * t;
        cosTab[k * len + t] = Math.cos(ang);
        sinTab[k * len + t] = Math.sin(ang);
      }
    }
    const addr = (x: number, y: number, z: number) => x + kx * (y + ky * z);
    if (axis === 0) {
      for (let z = 0; z < kz; z++) {
        for (let y = 0; y < ky; y++) {
          const base = addr(0, y, z);
          for (let k = 0; k < kx; k++) {
            let sr = 0;
            let si = 0;
            const cOff = k * kx;
            for (let t = 0; t < kx; t++) {
              const ar = reA[base + t]!;
              const ai = imA[base + t]!;
              const c = cosTab[cOff + t]!;
              const s = sinTab[cOff + t]!;
              sr += ar * c - ai * s;
              si += ar * s + ai * c;
            }
            reB[base + k] = sr;
            imB[base + k] = si;
          }
        }
      }
    } else if (axis === 1) {
      for (let z = 0; z < kz; z++) {
        for (let x = 0; x < kx; x++) {
          for (let k = 0; k < ky; k++) {
            let sr = 0;
            let si = 0;
            const cOff = k * ky;
            for (let t = 0; t < ky; t++) {
              const idx = addr(x, t, z);
              const ar = reA[idx]!;
              const ai = imA[idx]!;
              const c = cosTab[cOff + t]!;
              const s = sinTab[cOff + t]!;
              sr += ar * c - ai * s;
              si += ar * s + ai * c;
            }
            const outIdx = addr(x, k, z);
            reB[outIdx] = sr;
            imB[outIdx] = si;
          }
        }
      }
    } else {
      for (let y = 0; y < ky; y++) {
        for (let x = 0; x < kx; x++) {
          for (let k = 0; k < kz; k++) {
            let sr = 0;
            let si = 0;
            const cOff = k * kz;
            for (let t = 0; t < kz; t++) {
              const idx = addr(x, y, t);
              const ar = reA[idx]!;
              const ai = imA[idx]!;
              const c = cosTab[cOff + t]!;
              const s = sinTab[cOff + t]!;
              sr += ar * c - ai * s;
              si += ar * s + ai * c;
            }
            const outIdx = addr(x, y, k);
            reB[outIdx] = sr;
            imB[outIdx] = si;
          }
        }
      }
    }
    [reA, reB] = [reB, reA];
    [imA, imB] = [imB, imA];
  };

  transformAxis(0);
  transformAxis(1);
  transformAxis(2);
  return { re: reA, im: imA };
}

/**
 * Standalone GPU unit test verifying the radix-2 Stockham 3D WGSL FFT against exact CPU f64 3D DFT,
 * inverse round-trip recovery, and Parseval's identity on cubic and non-cubic power-of-2 grids.
 */
export async function runStockhamFftSelfTest(device: GPUDevice): Promise<StockhamFftTestResult> {
  const code = `${commonTypesWgsl}\n${stockhamFftWgsl}`;
  const mod = device.createShaderModule({ label: 'stockham_fft_selftest', code });
  const info = await mod.getCompilationInfo();
  const errs = info.messages.filter((m) => m.type === 'error');
  if (errs.length > 0) {
    throw new Error(`stockham_fft WGSL compile error: ${errs.map((e) => e.message).join('; ')}`);
  }
  const pipeline = await device.createComputePipelineAsync({
    label: 'stockham_fft_selftest_pipe',
    layout: 'auto',
    compute: { module: mod, entryPoint: 'stockham_fft_1d' },
  });

  const simStateBuf = device.createBuffer({
    size: 528,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });
  device.queue.writeBuffer(simStateBuf, 0, new Uint32Array(528 / 4));

  const dimsList: Array<[number, number, number]> = [
    [8, 16, 4],
    [16, 32, 8],
    [32, 32, 32],
  ];
  const cases: StockhamFftTestResult['cases'] = [];

  for (const [kx, ky, kz] of dimsList) {
    const n = kx * ky * kz;
    const reIn = new Float64Array(n);
    const imIn = new Float64Array(n);
    const inF32 = new Float32Array(n * 2);

    // Deterministic LCG complex input signal
    let seed = (kx * 73856093 ^ ky * 19349663 ^ kz * 83492791) >>> 0;
    const nextF = () => {
      seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
      return (seed / 4294967296) * 2.0 - 1.0;
    };
    let inEnergy = 0;
    for (let i = 0; i < n; i++) {
      const r = Math.fround(nextF());
      const im = Math.fround(nextF());
      reIn[i] = r;
      imIn[i] = im;
      inF32[2 * i] = r;
      inF32[2 * i + 1] = im;
      inEnergy += r * r + im * im;
    }

    const fftBuf = device.createBuffer({
      size: inF32.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    });
    const readBuf = device.createBuffer({
      size: inF32.byteLength,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    device.queue.writeBuffer(fftBuf, 0, inF32);

    const axes: Array<0 | 1 | 2> = [0, 1, 2];
    const mkCfg = (axis: 0 | 1 | 2, dir: -1 | 1) => {
      const c = buildFftAxisCfgU32(kx, ky, kz, axis, dir);
      const buf = device.createBuffer({
        size: 48,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
      device.queue.writeBuffer(buf, 0, c.bytes);
      const bg = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: buf } },
          { binding: 1, resource: { buffer: fftBuf } },
          { binding: 2, resource: { buffer: simStateBuf } },
        ],
      });
      return { buf, bg, wgX: c.wgX, wgY: c.wgY };
    };

    const fwd = axes.map((ax) => mkCfg(ax, -1));
    const bwd = ([2, 1, 0] as Array<0 | 1 | 2>).map((ax) => mkCfg(ax, 1));

    // 1. Run 3D Forward FFT
    let enc = device.createCommandEncoder();
    let pass = enc.beginComputePass();
    pass.setPipeline(pipeline);
    for (const st of fwd) {
      pass.setBindGroup(0, st.bg);
      pass.dispatchWorkgroups(st.wgX, st.wgY);
    }
    pass.end();
    enc.copyBufferToBuffer(fftBuf, 0, readBuf, 0, inF32.byteLength);
    device.queue.submit([enc.finish()]);

    await readBuf.mapAsync(GPUMapMode.READ);
    const fwdOut = new Float32Array(readBuf.getMappedRange().slice(0));
    readBuf.unmap();

    // Compare against CPU f64 DFT + Parseval
    const cpuFwd = cpuDft3DF64(reIn, imIn, kx, ky, kz, -1);
    let numFwd = 0;
    let denFwd = 0;
    let outEnergy = 0;
    for (let i = 0; i < n; i++) {
      const gr = fwdOut[2 * i]!;
      const gi = fwdOut[2 * i + 1]!;
      const dr = gr - cpuFwd.re[i]!;
      const di = gi - cpuFwd.im[i]!;
      numFwd += dr * dr + di * di;
      denFwd += cpuFwd.re[i]! * cpuFwd.re[i]! + cpuFwd.im[i]! * cpuFwd.im[i]!;
      outEnergy += gr * gr + gi * gi;
    }
    const fwdRelL2Err = Math.sqrt(numFwd / denFwd);
    const parsevalRelErr = Math.abs(outEnergy / n - inEnergy) / inEnergy;

    // 2. Run 3D Backward FFT (unnormalized => should recover N * input)
    enc = device.createCommandEncoder();
    pass = enc.beginComputePass();
    pass.setPipeline(pipeline);
    for (const st of bwd) {
      pass.setBindGroup(0, st.bg);
      pass.dispatchWorkgroups(st.wgX, st.wgY);
    }
    pass.end();
    enc.copyBufferToBuffer(fftBuf, 0, readBuf, 0, inF32.byteLength);
    device.queue.submit([enc.finish()]);

    await readBuf.mapAsync(GPUMapMode.READ);
    const bwdOut = new Float32Array(readBuf.getMappedRange().slice(0));
    readBuf.unmap();

    let numRt = 0;
    for (let i = 0; i < n; i++) {
      const dr = bwdOut[2 * i]! / n - reIn[i]!;
      const di = bwdOut[2 * i + 1]! / n - imIn[i]!;
      numRt += dr * dr + di * di;
    }
    const roundTripRelL2Err = Math.sqrt(numRt / inEnergy);

    fftBuf.destroy();
    readBuf.destroy();
    for (const st of [...fwd, ...bwd]) st.buf.destroy();

    const ok = fwdRelL2Err < 1e-5 && roundTripRelL2Err < 1e-5 && parsevalRelErr < 1e-5;
    cases.push({ dims: [kx, ky, kz], fwdRelL2Err, roundTripRelL2Err, parsevalRelErr, passed: ok });
  }

  simStateBuf.destroy();
  return { passed: cases.every((c) => c.passed), cases };
}
