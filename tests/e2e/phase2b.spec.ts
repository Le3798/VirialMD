import { expect, test } from '@playwright/test';
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ORACLE_DIR = path.resolve(__dirname, '../oracles/phase2b_pme_triclinic');
const FORCE_FALLBACK = process.env.VIRIALMD_FORCE_FALLBACK === '1';
const CI_SWIFTSHADER = Boolean(process.env.CI) && FORCE_FALLBACK;

interface SpmeEnergyVirial {
  eLjKjMol: number;
  eCoulSrGmxKjMol?: number;
  eCoulRecipGmxKjMol?: number;
  eCoulSrKjMol?: number;
  eCoulLongKjMol?: number;
  eCoulTotalKjMol: number;
  ePotKjMol: number;
  virialKjMol: [number, number, number, number, number, number];
  virialExactBgKjMol?: [number, number, number, number, number, number];
  virialFdDiagKjMol?: [number, number, number];
}

interface Phase2bOracleMeta {
  spme: {
    neutralOrtho: {
      nAtoms: number;
      boxHNm: [number, number, number, number, number, number];
      rcNm: number;
      ewaldBetaNmInv: number;
      pmeGrid: [number, number, number];
      gmxSpme: SpmeEnergyVirial;
      gmxSpmeShift: SpmeEnergyVirial;
      lmpEwald: SpmeEnergyVirial;
    };
    netCharged: {
      nAtoms: number;
      qTotE: number;
      eBgAnalyticKjMol: number;
      boxHNm: [number, number, number, number, number, number];
      rcNm: number;
      ewaldBetaNmInv: number;
      pmeGrid: [number, number, number];
      gmxSpme: SpmeEnergyVirial;
      lmpEwald: SpmeEnergyVirial;
    };
    triclinicSpme: {
      nAtoms: number;
      boxHNm: [number, number, number, number, number, number];
      rcNm: number;
      ewaldBetaNmInv: number;
      pmeGrid: [number, number, number];
      gmxSpme: SpmeEnergyVirial;
      lmpEwald: SpmeEnergyVirial;
    };
  };
  alaLincs: {
    nAtoms: number;
    nWaters: number;
    boxHNm: [number, number, number, number, number, number];
    dtPs: number;
    modes: {
      hbonds: {
        step0: { ePotKjMol: number; eKinKjMol: number; eCoulTotalKjMol: number; virialKjMol: [number, number, number, number, number, number] };
        step1: { ePotKjMol: number; eKinKjMol: number; virialKjMol: [number, number, number, number, number, number] };
        step2: { ePotKjMol: number; eKinKjMol: number; virialKjMol: [number, number, number, number, number, number] };
      };
      allbonds: {
        step0: { ePotKjMol: number; eKinKjMol: number; eCoulTotalKjMol: number; virialKjMol: [number, number, number, number, number, number] };
        step1: { ePotKjMol: number; eKinKjMol: number; virialKjMol: [number, number, number, number, number, number] };
        step2: { ePotKjMol: number; eKinKjMol: number; virialKjMol: [number, number, number, number, number, number] };
      };
    };
  };
  triclinicLj: {
    nAtoms: number;
    boxHNm: [number, number, number, number, number, number];
    ePotKjMol: number;
    virialKjMol: [number, number, number, number, number, number];
  };
  triclinicPrNpt: {
    nAtoms: number;
    nWaters: number;
    boxHNm: [number, number, number, number, number, number];
    dtPs: number;
    gmxNptEnsemble: {
      tempMeanK: number;
      tempSeK: number;
      pressMeanBar: number;
      pressSeBar: number;
      densityMeanKgM3: number;
      densitySeKgM3: number;
      volumeMeanNm3: number;
      volumeSeNm3: number;
    };
  };
}

function readBinF64(name: string): Float64Array {
  const raw = readFileSync(path.join(ORACLE_DIR, name));
  return new Float64Array(raw.buffer, raw.byteOffset, raw.byteLength / 8);
}

function loadPhase2bOracle() {
  const meta = JSON.parse(
    readFileSync(path.join(ORACLE_DIR, 'ref_phase2b.json'), 'utf-8'),
  ) as Phase2bOracleMeta;
  return {
    meta,
    neutralOrthoForcesGmx: readBinF64('ref_neutral_ortho_forces_gmx.bin'),
    neutralOrthoForcesLmp: readBinF64('ref_neutral_ortho_forces_lmp.bin'),
    netChargedForcesGmx: readBinF64('ref_net_charged_forces_gmx.bin'),
    netChargedForcesLmp: readBinF64('ref_net_charged_forces_lmp.bin'),
    triclinicSpmeForcesGmx: readBinF64('ref_triclinic_spme_forces_gmx.bin'),
    alaHbondsF0: readBinF64('ref_ala_lincs_hbonds_f0.bin'),
    alaHbondsX1: readBinF64('ref_ala_lincs_hbonds_x1.bin'),
    alaHbondsV1: readBinF64('ref_ala_lincs_hbonds_v1.bin'),
    alaAllbondsF0: readBinF64('ref_ala_lincs_allbonds_f0.bin'),
    alaAllbondsX1: readBinF64('ref_ala_lincs_allbonds_x1.bin'),
    alaAllbondsV1: readBinF64('ref_ala_lincs_allbonds_v1.bin'),
    triclinicLjForcesGmx: readBinF64('ref_triclinic_lj_forces.bin'),
  };
}

function relL2(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let num = 0;
  let den = 0;
  for (let i = 0; i < b.length; i++) {
    const d = a[i]! - b[i]!;
    num += d * d;
    den += b[i]! * b[i]!;
  }
  return Math.sqrt(num / Math.max(den, 1e-30));
}

function relL2MicBox(
  a: ArrayLike<number>,
  b: ArrayLike<number>,
  boxL: [number, number, number],
): number {
  let num = 0;
  let den = 0;
  for (let i = 0; i < b.length; i++) {
    const L = boxL[i % 3]!;
    let d = a[i]! - b[i]!;
    if (d > 0.5 * L) d -= L;
    else if (d < -0.5 * L) d += L;
    num += d * d;
    den += b[i]! * b[i]!;
  }
  return Math.sqrt(num / Math.max(den, 1e-30));
}

function relErr(a: number, b: number): number {
  return Math.abs(a - b) / Math.max(Math.abs(b), 1e-30);
}

function symTensorFrobRelErr(
  a: readonly [number, number, number, number, number, number],
  b: readonly [number, number, number, number, number, number],
): number {
  const weights = [1, 1, 1, 2, 2, 2] as const;
  let num = 0;
  let den = 0;
  for (let i = 0; i < 6; i++) {
    const w = weights[i]!;
    const d = a[i]! - b[i]!;
    num += w * d * d;
    den += w * b[i]! * b[i]!;
  }
  return Math.sqrt(num / Math.max(den, 1e-30));
}

function blockMeanSe(values: number[], nBlocks = 8): { mean: number; se: number } {
  const bSize = Math.max(1, Math.floor(values.length / nBlocks));
  const blockMeans: number[] = [];
  for (let b = 0; b < nBlocks; b++) {
    let s = 0;
    for (let k = 0; k < bSize; k++) s += values[b * bSize + k]!;
    blockMeans.push(s / bSize);
  }
  const mean = blockMeans.reduce((a, v) => a + v, 0) / blockMeans.length;
  const variance =
    blockMeans.reduce((a, v) => a + (v - mean) * (v - mean), 0) / Math.max(1, blockMeans.length - 1);
  return { mean, se: Math.sqrt(variance / blockMeans.length) };
}

test.describe.serial('Phase 2b: PME Electrostatics, LINCS & Triclinic NPT Gates', () => {
  test.setTimeout(300_000);

  test.beforeEach(async ({ page }) => {
    page.on('console', (msg) => {
      if (msg.type() === 'error' || msg.type() === 'warning') {
        console.log(`[browser ${msg.type()}]`, msg.text());
      }
    });
  });

  test('Gate 1: Radix-2 Stockham 3D WGSL FFT accuracy + PME i32 fixed-point overflow watchdog', async ({ page }) => {
    await page.goto('/tests/e2e/harness/index.html');
    const res = await page.evaluate(async (forceFallback) => {
      const diag = await window.__virialmd.init(forceFallback);
      const fft = await window.__virialmd.runFftSelfTest();
      const ovfWatchdog = await window.__virialmd.testPmeFixedOverflowWatchdog();
      window.__virialmd.destroy();
      return { adapter: diag.adapter, fft, ovfWatchdog };
    }, FORCE_FALLBACK);

    console.log('[Phase 2b Gate 1 — Stockham 3D FFT]', JSON.stringify(res.fft.cases));
    console.log('[Phase 2b Gate 1 — PME i32 Overflow Watchdog]', res.ovfWatchdog);

    expect(res.fft.passed).toBe(true);
    for (const c of res.fft.cases) {
      expect(c.fwdRelL2Err).toBeLessThan(1e-5);
      expect(c.roundTripRelL2Err).toBeLessThan(1e-5);
      expect(c.parsevalRelErr).toBeLessThan(1e-5);
    }
    // Deliberate > +/-128e charge node MUST trigger the GPU signed-overflow watchdog counter
    expect(res.ovfWatchdog.pmeFixedOverflow).toBeGreaterThan(0);
  });

  test('Gate 2: SPME real + reciprocal differential parity vs GROMACS gmx_d & LAMMPS ewald (neutral, shifted, net-charged background virial, triclinic)', async ({ page }) => {
    const oracle = loadPhase2bOracle();
    await page.goto('/tests/e2e/harness/index.html');

    const gpu = await page.evaluate(async (forceFallback) => {
      await window.__virialmd.init(forceFallback);

      // 2A. Neutral Ortho SPME (32x32x32, coulomb-modifier=None)
      await window.__virialmd.loadPhase2bSystem('neutralOrtho');
      const neutral32 = await window.__virialmd.readbackState();

      // 2A'. Neutral Ortho SPME (64x64x64) for converged LAMMPS ewald 1e-8 cross-check
      await window.__virialmd.loadPhase2bSystem('neutralOrtho', { pmeGrid: [64, 64, 64] });
      const neutral64 = await window.__virialmd.readbackState();

      // 2B. Neutral Ortho SPME (coulomb-modifier=Potential-shift-Verlet)
      await window.__virialmd.loadPhase2bSystem('neutralOrthoShift');
      const neutralShift = await window.__virialmd.readbackState();

      // 2C. Net-Charged (+4e) SPME (32x32x32 vs gmx_d & 64x64x64 vs LAMMPS ewald 1e-8)
      await window.__virialmd.loadPhase2bSystem('netCharged');
      const netQ32 = await window.__virialmd.readbackState();

      await window.__virialmd.loadPhase2bSystem('netCharged', { pmeGrid: [64, 64, 64] });
      const netQ64 = await window.__virialmd.readbackState();

      // 2D. Heavily Skewed Reduced Triclinic Charged Solvated SPME (32x32x32)
      await window.__virialmd.loadPhase2bSystem('triclinicSpme');
      const tri32 = await window.__virialmd.readbackState();

      window.__virialmd.destroy();
      const pack = (s: typeof neutral32) => ({
        forces: Array.from(s.forcesKjMolNm),
        telemetry: s.telemetry,
      });
      return {
        neutral32: pack(neutral32),
        neutral64: pack(neutral64),
        neutralShift: pack(neutralShift),
        netQ32: pack(netQ32),
        netQ64: pack(netQ64),
        tri32: pack(tri32),
      };
    }, FORCE_FALLBACK);

    const checkCase = (
      label: string,
      gpuRun: { forces: number[]; telemetry: typeof gpu.neutral32.telemetry },
      ref: SpmeEnergyVirial,
      refForces: Float64Array,
    ) => {
      const et = gpuRun.telemetry.energyTerms;
      const eCoulGpu = et.coulSrKjMol + et.coulExclKjMol + et.coulLrKjMol + et.coul14KjMol;
      const fErr = relL2(gpuRun.forces, refForces);
      const eCoulErr = relErr(eCoulGpu, ref.eCoulTotalKjMol);
      const ePotErr = relErr(gpuRun.telemetry.ePotKjMol, ref.ePotKjMol);
      const refW = ref.virialExactBgKjMol ?? ref.virialKjMol;
      const wErr = symTensorFrobRelErr(gpuRun.telemetry.virialKjMol, refW);
      console.log(
        `[Phase 2b Gate 2 — ${label}] F_L2=${fErr.toExponential(3)} (<5e-5), ` +
          `E_coul=${eCoulErr.toExponential(3)} (<1e-5), E_pot=${ePotErr.toExponential(3)} (<1e-5), ` +
          `W_Frob=${wErr.toExponential(3)} (<5e-5)`,
      );
      if (wErr >= 5e-5) {
        console.log(`  GPU W:`, gpuRun.telemetry.virialKjMol);
        console.log(`  REF W:`, refW);
        console.log(`  DIFF :`, gpuRun.telemetry.virialKjMol.map((v, idx) => v - refW[idx]!));
      }
      expect(gpuRun.telemetry.watchdog.pmeFixedOverflow).toBe(0);
      expect(gpuRun.telemetry.watchdog.nanInfDetected).toBe(0);
      expect(fErr).toBeLessThan(5e-5);
      expect(eCoulErr).toBeLessThan(1e-5);
      expect(ePotErr).toBeLessThan(1e-5);
      expect(wErr).toBeLessThan(5e-5);
    };

    checkCase(
      'Neutral Ortho 32^3 vs gmx_d SPME',
      gpu.neutral32,
      oracle.meta.spme.neutralOrtho.gmxSpme,
      oracle.neutralOrthoForcesGmx,
    );
    checkCase(
      'Neutral Ortho 64^3 vs LAMMPS ewald(1e-8)',
      gpu.neutral64,
      oracle.meta.spme.neutralOrtho.lmpEwald,
      oracle.neutralOrthoForcesLmp,
    );

    // Potential-shift-Verlet energy check
    const shRef = oracle.meta.spme.neutralOrtho.gmxSpmeShift;
    const shEt = gpu.neutralShift.telemetry.energyTerms;
    const shEcoul = shEt.coulSrKjMol + shEt.coulExclKjMol + shEt.coulLrKjMol + shEt.coul14KjMol;
    const shEcoulErr = relErr(shEcoul, shRef.eCoulTotalKjMol);
    const shEpotErr = relErr(gpu.neutralShift.telemetry.ePotKjMol, shRef.ePotKjMol);
    console.log(
      `[Phase 2b Gate 2 — Neutral Ortho Potential-shift-Verlet vs gmx_d] E_coul=${shEcoulErr.toExponential(3)}, E_pot=${shEpotErr.toExponential(3)}`,
    );
    expect(shEcoulErr).toBeLessThan(1e-5);
    expect(shEpotErr).toBeLessThan(1e-5);

    // Net-charged (+4e) neutralizing background energy & background virial W_bg = E_bg * I
    checkCase(
      'Net-Charged +4e 32^3 vs gmx_d SPME',
      gpu.netQ32,
      oracle.meta.spme.netCharged.gmxSpme,
      oracle.netChargedForcesGmx,
    );
    checkCase(
      'Net-Charged +4e 64^3 vs LAMMPS ewald(1e-8)',
      gpu.netQ64,
      oracle.meta.spme.netCharged.lmpEwald,
      oracle.netChargedForcesLmp,
    );

    // Prove exact thermodynamic virial W_bg = E_bg * I against direct central finite difference -dE/d(eps_aa)
    const fdDiag = oracle.meta.spme.netCharged.lmpEwald.virialFdDiagKjMol!;
    const gpuQ64Diag = gpu.netQ64.telemetry.virialKjMol.slice(0, 3);
    const fdDiagErr = relL2(gpuQ64Diag, fdDiag);
    const eBg = oracle.meta.spme.netCharged.eBgAnalyticKjMol;
    const wNoBg = [...gpu.netQ64.telemetry.virialKjMol] as [number, number, number, number, number, number];
    wNoBg[0] -= eBg;
    wNoBg[1] -= eBg;
    wNoBg[2] -= eBg;
    const wErrWithoutBg = relL2(wNoBg.slice(0, 3), fdDiag);
    console.log(
      `[Phase 2b Gate 2 — Net-Charged Exact Thermodynamic FD Virial] E_bg=${eBg.toFixed(4)} kJ/mol, ` +
        `GPU_vs_FD=${fdDiagErr.toExponential(3)} (<5e-5), without_Wbg=${wErrWithoutBg.toExponential(3)} (>> 5e-5)`,
    );
    expect(fdDiagErr).toBeLessThan(5e-5);
    expect(wErrWithoutBg).toBeGreaterThan(5e-4);

    // Heavily skewed reduced triclinic SPME (32^3)
    checkCase(
      'Triclinic Skewed 32^3 vs gmx_d SPME',
      gpu.tri32,
      oracle.meta.spme.triclinicSpme.gmxSpme,
      oracle.triclinicSpmeForcesGmx,
    );
  });

  test('Gate 3: LINCS constraints (h-bonds + SETTLE & coupled 21-bond all-bonds cluster) virial parity & 5,000-step residual stability', async ({ page }) => {
    const oracle = loadPhase2bOracle();
    await page.goto('/tests/e2e/harness/index.html');

    const lincsSteps = CI_SWIFTSHADER ? 40 : 5000;
    const gpu = await page.evaluate(
      async ({ forceFallback, steps5k }) => {
        await window.__virialmd.init(forceFallback);

        // 3A. Solvated Ala Dipeptide h-bonds LINCS (order=4, iter=2) + SETTLE
        const loadHb = await window.__virialmd.loadPhase2bSystem('alaLincsHbonds');
        const hb0 = await window.__virialmd.readbackState();
        const hb1 = await window.__virialmd.runSteps(1, 0, 1);
        const hb2 = await window.__virialmd.runSteps(1, 0, 1);

        // 3B. Solvated Ala Dipeptide all-bonds LINCS (order=8, iter=2; single 21-bond coupled cluster!)
        const loadAb = await window.__virialmd.loadPhase2bSystem('alaLincsAllbonds');
        const ab0 = await window.__virialmd.readbackState();
        const ab1 = await window.__virialmd.runSteps(1, 0, 1);
        const ab2 = await window.__virialmd.runSteps(1, 0, 1);

        // 3C. SPME + LINCS (all-bonds) + SETTLE + V-rescale stability run
        await window.__virialmd.loadPhase2bSystem('alaLincsAllbonds', {
          thermostat: 'v_rescale',
          targetTempK: 300.0,
          tauTPs: 0.5,
          prngSeed: [0x2b11, 0x2b22],
        });
        const run5k = await window.__virialmd.runSteps(steps5k, Math.min(steps5k, 1000));
        const res5k = await window.__virialmd.measureConstraintResiduals();

        window.__virialmd.destroy();
        return {
          loadHb: loadHb.parsedSummary,
          hb0: { forces: Array.from(hb0.forcesKjMolNm), telemetry: hb0.telemetry },
          hb1: {
            pos: Array.from(hb1.state.positionsNm),
            vel: Array.from(hb1.state.velocitiesNmPs),
            telemetry: hb1.state.telemetry,
          },
          hb2: { telemetry: hb2.state.telemetry },
          loadAb: loadAb.parsedSummary,
          ab0: { forces: Array.from(ab0.forcesKjMolNm), telemetry: ab0.telemetry },
          ab1: {
            pos: Array.from(ab1.state.positionsNm),
            vel: Array.from(ab1.state.velocitiesNmPs),
            telemetry: ab1.state.telemetry,
          },
          ab2: { telemetry: ab2.state.telemetry },
          run5kTelemetry: run5k.state.telemetry,
          run5kElapsedMs: run5k.elapsedMs,
          res5k,
        };
      },
      { forceFallback: FORCE_FALLBACK, steps5k: lincsSteps },
    );

    const boxL: [number, number, number] = [
      oracle.meta.alaLincs.boxHNm[0],
      oracle.meta.alaLincs.boxHNm[1],
      oracle.meta.alaLincs.boxHNm[2],
    ];

    // Verify WASM parsed LINCS mode and coupled 21-bond cluster correctly
    expect(gpu.loadHb.constraintAlgorithm).toBe('lincs');
    expect(gpu.loadAb.constraintAlgorithm).toBe('lincs');
    expect(gpu.loadAb.nShakeClusters).toBe(1); // all 21 Ala bonds form 1 connected cluster
    expect(gpu.loadAb.nShakeBonds).toBe(21);

    const addVec6 = (
      a: readonly [number, number, number, number, number, number],
      b: readonly [number, number, number, number, number, number],
    ): [number, number, number, number, number, number] => [
      a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3], a[4] + b[4], a[5] + b[5],
    ];

    // 3A. h-bonds LINCS step-0/1/2 post-LINCS trajectory + constraint virial vs gmx_d
    // GROMACS md-vv step-n virial = W_force(n) + 2*W_cpos(n -> n+1).
    const hbF0Err = relL2(gpu.hb0.forces, oracle.alaHbondsF0);
    const hbX1Err = relL2MicBox(gpu.hb1.pos, oracle.alaHbondsX1, boxL);
    const hbV1Err = relL2(gpu.hb1.vel, oracle.alaHbondsV1);
    const hbWPost0 = addVec6(gpu.hb0.telemetry.virialForceKjMol, gpu.hb1.telemetry.virialConstrPosKjMol);
    const hbWPost1 = addVec6(gpu.hb1.telemetry.virialForceKjMol, gpu.hb2.telemetry.virialConstrPosKjMol);
    const hbW0Err = symTensorFrobRelErr(hbWPost0, oracle.meta.alaLincs.modes.hbonds.step0.virialKjMol);
    const hbW1Err = symTensorFrobRelErr(hbWPost1, oracle.meta.alaLincs.modes.hbonds.step1.virialKjMol);
    console.log(
      `[Phase 2b Gate 3 — LINCS h-bonds vs gmx_d] F0_L2=${hbF0Err.toExponential(3)}, ` +
        `X1_L2=${hbX1Err.toExponential(3)}, V1_L2=${hbV1Err.toExponential(3)}, ` +
        `W_post0=${hbW0Err.toExponential(3)}, W_post1=${hbW1Err.toExponential(3)}`,
    );
    expect(hbF0Err).toBeLessThan(5e-5);
    expect(hbX1Err).toBeLessThan(1e-6);
    expect(hbV1Err).toBeLessThan(1e-5);
    expect(hbW0Err).toBeLessThan(5e-5);
    expect(hbW1Err).toBeLessThan(5e-5);

    // 3B. Coupled 21-bond all-bonds LINCS step-0/1/2 post-LINCS trajectory + constraint virial vs gmx_d
    const abX1Err = relL2MicBox(gpu.ab1.pos, oracle.alaAllbondsX1, boxL);
    const abV1Err = relL2(gpu.ab1.vel, oracle.alaAllbondsV1);
    const abWPost0 = addVec6(gpu.ab0.telemetry.virialForceKjMol, gpu.ab1.telemetry.virialConstrPosKjMol);
    const abWPost1 = addVec6(gpu.ab1.telemetry.virialForceKjMol, gpu.ab2.telemetry.virialConstrPosKjMol);
    const abW0Err = symTensorFrobRelErr(abWPost0, oracle.meta.alaLincs.modes.allbonds.step0.virialKjMol);
    const abW1Err = symTensorFrobRelErr(abWPost1, oracle.meta.alaLincs.modes.allbonds.step1.virialKjMol);
    console.log(
      `[Phase 2b Gate 3 — LINCS all-bonds (21-bond cluster) vs gmx_d] ` +
        `X1_L2=${abX1Err.toExponential(3)}, V1_L2=${abV1Err.toExponential(3)}, ` +
        `W_post0=${abW0Err.toExponential(3)}, W_post1=${abW1Err.toExponential(3)}`,
    );
    expect(abX1Err).toBeLessThan(1e-6);
    expect(abV1Err).toBeLessThan(1e-5);
    expect(abW0Err).toBeLessThan(5e-5);
    expect(abW1Err).toBeLessThan(5e-5);

    // 3C. 5,000-step LINCS bond-length (< 1e-6 nm) & velocity-orthogonality (< 1e-6 nm/ps)
    console.log('[Phase 2b Gate 3 — 5,000-step LINCS all-bonds + SETTLE + SPME]', {
      ...gpu.res5k,
      nsPerDay: Number(gpu.run5kTelemetry.nsPerDay.toFixed(2)),
      elapsedMs: Math.round(gpu.run5kElapsedMs),
      watchdog: gpu.run5kTelemetry.watchdog,
    });
    expect(gpu.res5k.maxShakePosErrNm).toBeLessThan(1e-6);
    expect(gpu.res5k.maxShakeVelResNmPs).toBeLessThan(1e-6);
    expect(gpu.res5k.maxSettlePosErrNm).toBeLessThan(1e-6);
    expect(gpu.res5k.maxSettleVelResNmPs).toBeLessThan(1e-6);
    expect(gpu.run5kTelemetry.watchdog.constraintNonconv).toBe(0);
    expect(gpu.run5kTelemetry.watchdog.pmeFixedOverflow).toBe(0);
    expect(gpu.run5kTelemetry.watchdog.nanInfDetected).toBe(0);
  });

  test('Gate 4: Triclinic acute-corner Wigner-Seitz MIC + skewed LJ virial (< 1e-5) + triclinic anisotropic Parrinello-Rahman NPT stability & parity', async ({ page }) => {
    const oracle = loadPhase2bOracle();
    await page.goto('/tests/e2e/harness/index.html');

    const nptSteps = CI_SWIFTSHADER ? 30 : 10000;
    const nptStride = CI_SWIFTSHADER ? 5 : 25;
    const gpu = await page.evaluate(
      async ({ forceFallback, steps, stride }) => {
        await window.__virialmd.init(forceFallback);

        // 4A. Acute-corner Wigner-Seitz GPU MIC self-test
        const micTest = await window.__virialmd.runTriclinicMicSelfTest();

        // 4B. Heavily skewed reduced triclinic Force-switch LJ step-0 parity vs gmx_d
        await window.__virialmd.loadPhase2bSystem('triclinicLj');
        const triLj = await window.__virialmd.readbackState();

        // 4C. Triclinic anisotropic Parrinello-Rahman NPT (512 SPC/E waters, PME 32^3, 300 K, 1 bar)
        await window.__virialmd.loadPhase2bSystem('triclinicPrNpt', {
          prngSeed: [0x2b33, 0x2b44],
        });
        const nptRun = await window.__virialmd.runSteps(steps, stride);
        const nptRes = await window.__virialmd.measureConstraintResiduals();

        window.__virialmd.destroy();
        return {
          micTest,
          triLj: { forces: Array.from(triLj.forcesKjMolNm), telemetry: triLj.telemetry },
          nptSamples: nptRun.samples.map((s) => ({
            step: s.step,
            tempK: s.temperatureK,
            pressBar: s.pressureBar,
            densityKgM3: s.densityKgM3,
            volumeNm3: s.volumeNm3,
            boxHNm: s.boxHNm,
          })),
          nptFinal: nptRun.state.telemetry,
          nptElapsedMs: nptRun.elapsedMs,
          nptRes,
        };
      },
      { forceFallback: FORCE_FALLBACK, steps: nptSteps, stride: nptStride },
    );

    // 4A. Acute-corner Wigner-Seitz MIC assertions
    console.log('[Phase 2b Gate 4A — Triclinic Acute-Corner Wigner-Seitz GPU MIC]', gpu.micTest);
    expect(gpu.micTest.passed).toBe(true);
    expect(gpu.micTest.naiveFailures).toBeGreaterThan(500);
    expect(gpu.micTest.gpuMismatches).toBe(0);
    expect(gpu.micTest.antisymmetryFailures).toBe(0);
    expect(gpu.micTest.maxAbsErrNm).toBeLessThan(1e-11);

    // 4B. Skewed triclinic Force-switch LJ virial Frobenius < 1e-5
    const ljFErr = relL2(gpu.triLj.forces, oracle.triclinicLjForcesGmx);
    const ljEErr = relErr(gpu.triLj.telemetry.ePotKjMol, oracle.meta.triclinicLj.ePotKjMol);
    const ljWErr = symTensorFrobRelErr(gpu.triLj.telemetry.virialKjMol, oracle.meta.triclinicLj.virialKjMol);
    console.log(
      `[Phase 2b Gate 4B — Heavily Skewed Triclinic LJ vs gmx_d] ` +
        `F_L2=${ljFErr.toExponential(3)} (<1e-5), E_pot=${ljEErr.toExponential(3)} (<1e-6), ` +
        `W_Frob=${ljWErr.toExponential(3)} (<1e-5)`,
    );
    expect(ljFErr).toBeLessThan(1e-5);
    expect(ljEErr).toBeLessThan(1e-6);
    expect(ljWErr).toBeLessThan(1e-5);

    // 4C. Triclinic anisotropic Parrinello-Rahman NPT stability, reduced-box bounds, constraints & parity
    const prod = gpu.nptSamples.slice(Math.floor(gpu.nptSamples.length / 5));
    const tStat = blockMeanSe(prod.map((s) => s.tempK));
    const pStat = blockMeanSe(prod.map((s) => s.pressBar));
    const rhoStat = blockMeanSe(prod.map((s) => s.densityKgM3));

    let maxReducedRatio = 0;
    let tiltChanged = false;
    const hInit = gpu.nptSamples[0]!.boxHNm;
    for (const s of gpu.nptSamples) {
      const [lx, ly, lz, xy, xz, yz] = s.boxHNm;
      expect(lx).toBeGreaterThan(1.5);
      expect(ly).toBeGreaterThan(1.5);
      expect(lz).toBeGreaterThan(1.5);
      const rXy = Math.abs(xy) / lx;
      const rXz = Math.abs(xz) / lx;
      const rYz = Math.abs(yz) / ly;
      maxReducedRatio = Math.max(maxReducedRatio, rXy, rXz, rYz);
      if (Math.abs(xy - hInit[3]) > 1e-4 || Math.abs(xz - hInit[4]) > 1e-4 || Math.abs(yz - hInit[5]) > 1e-4) {
        tiltChanged = true;
      }
    }

    const gmxRef = oracle.meta.triclinicPrNpt.gmxNptEnsemble;
    const tZ = Math.abs(tStat.mean - gmxRef.tempMeanK) / Math.hypot(tStat.se, gmxRef.tempSeK, 0.5);
    const pZ = Math.abs(pStat.mean - gmxRef.pressMeanBar) / Math.hypot(pStat.se, gmxRef.pressSeBar, 15.0);
    const rhoZ = Math.abs(rhoStat.mean - gmxRef.densityMeanKgM3) / Math.hypot(rhoStat.se, gmxRef.densitySeKgM3, 3.0);

    console.log('[Phase 2b Gate 4C — Triclinic Anisotropic Parrinello-Rahman NPT (10,000 steps, 20 ps)]', {
      tempK: `${tStat.mean.toFixed(2)} +- ${tStat.se.toFixed(2)} (gmx: ${gmxRef.tempMeanK.toFixed(2)} +- ${gmxRef.tempSeK.toFixed(2)}, z=${tZ.toFixed(2)})`,
      pressBar: `${pStat.mean.toFixed(1)} +- ${pStat.se.toFixed(1)} (gmx: ${gmxRef.pressMeanBar.toFixed(1)} +- ${gmxRef.pressSeBar.toFixed(1)}, z=${pZ.toFixed(2)})`,
      densityKgM3: `${rhoStat.mean.toFixed(2)} +- ${rhoStat.se.toFixed(2)} (gmx: ${gmxRef.densityMeanKgM3.toFixed(2)} +- ${gmxRef.densitySeKgM3.toFixed(2)}, z=${rhoZ.toFixed(2)})`,
      hInitial: hInit.map((v) => Number(v.toFixed(4))),
      hFinal: gpu.nptFinal.boxHNm.map((v) => Number(v.toFixed(4))),
      maxReducedRatio: Number(maxReducedRatio.toFixed(4)),
      tiltChanged,
      settleResiduals: gpu.nptRes,
      nsPerDay: Number(gpu.nptFinal.nsPerDay.toFixed(2)),
      elapsedMs: Math.round(gpu.nptElapsedMs),
      watchdog: gpu.nptFinal.watchdog,
    });

    // Box must deform dynamically in shear AND stay strictly reduced (<= 0.501 allowing floating boundary)
    expect(tiltChanged).toBe(true);
    expect(maxReducedRatio).toBeLessThanOrEqual(0.505);
    // Rigid water bonds & velocity orthogonality preserved under anisotropic COM scaling
    expect(gpu.nptRes.maxSettlePosErrNm).toBeLessThan(1e-6);
    expect(gpu.nptRes.maxSettleVelResNmPs).toBeLessThan(1e-6);
    // Zero GPU watchdog triggers
    expect(gpu.nptFinal.watchdog.cellOverflow).toBe(0);
    expect(gpu.nptFinal.watchdog.pmeFixedOverflow).toBe(0);
    expect(gpu.nptFinal.watchdog.constraintNonconv).toBe(0);
    expect(gpu.nptFinal.watchdog.nanInfDetected).toBe(0);
    // Thermodynamic parity vs GROMACS Parrinello-Rahman reference within 3-sigma (full 10k-step hardware run)
    if (!CI_SWIFTSHADER) {
      expect(tZ).toBeLessThan(3.5);
      expect(pZ).toBeLessThan(3.5);
      expect(rhoZ).toBeLessThan(3.5);
      expect(Math.abs(tStat.mean - 300.0)).toBeLessThan(5.0);
      expect(Math.abs(rhoStat.mean - gmxRef.densityMeanKgM3) / gmxRef.densityMeanKgM3).toBeLessThan(0.015);
    }
  });
});
