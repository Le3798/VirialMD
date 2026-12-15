import { expect, test } from '@playwright/test';
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { computeForceSwitchCoeffs } from '../../packages/wgsl-physics/src/constants.ts';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ORACLE_DIR = path.resolve(__dirname, '../oracles/phase1_argon');
const FORCE_FALLBACK = process.env.VIRIALMD_FORCE_FALLBACK === '1';
const CI_SWIFTSHADER = Boolean(process.env.CI) && FORCE_FALLBACK;

interface OracleStepSummary {
  e_pot: number;
  e_kin: number;
  e_tot: number;
  temp_k?: number;
  press_bar?: number;
  virial_w: [number, number, number, number, number, number];
}

interface OracleRefMeta {
  system: {
    name: string;
    nAtoms: number;
    boxLengthsNm: [number, number, number];
    sigmaNm: number;
    epsilonKjMol: number;
    massAmu: number;
    rSwitchNm: number;
    rcNm: number;
    rSkinNm: number;
    dtPs: number;
  };
  gromacs: {
    binary: string;
    precision: string;
    step0: OracleStepSummary;
    step1: OracleStepSummary;
  };
  lammps: {
    binary: string;
    precision: string;
    step0: OracleStepSummary;
    step1: OracleStepSummary;
  } | null;
  oracleCrossCheck: {
    forceRelL2: number;
    ePotRelErr: number;
    virialFrobRelErr: number;
  } | null;
}

function loadOracleRef(): {
  meta: OracleRefMeta;
  f0Gmx: Float64Array;
  x1Gmx: Float64Array;
  v1Gmx: Float64Array;
  f1Gmx: Float64Array;
  f0Lmp: Float64Array | null;
} {
  const meta = JSON.parse(readFileSync(path.join(ORACLE_DIR, 'ref_data.json'), 'utf-8')) as OracleRefMeta;
  const raw = readFileSync(path.join(ORACLE_DIR, 'ref_forces.bin'));
  const f64 = new Float64Array(raw.buffer, raw.byteOffset, raw.byteLength / 8);
  const stride = 3 * meta.system.nAtoms;
  const f0Gmx = f64.slice(0, stride);
  const x1Gmx = f64.slice(stride, 2 * stride);
  const v1Gmx = f64.slice(2 * stride, 3 * stride);
  const f1Gmx = f64.slice(3 * stride, 4 * stride);
  const f0Lmp = f64.length >= 5 * stride ? f64.slice(4 * stride, 5 * stride) : null;
  return { meta, f0Gmx, x1Gmx, v1Gmx, f1Gmx, f0Lmp };
}

function relL2Error(actual: Float64Array | number[], ref: Float64Array | number[]): number {
  let num = 0;
  let den = 0;
  for (let i = 0; i < ref.length; i++) {
    const d = actual[i]! - ref[i]!;
    num += d * d;
    den += ref[i]! * ref[i]!;
  }
  return Math.sqrt(num / den);
}

function virialFrobRelError(
  actual: readonly number[],
  ref: readonly number[],
): number {
  // Symmetric 3x3 tensor: [xx, yy, zz, xy, xz, yz] -> off-diagonals counted twice in Frobenius norm
  const weights = [1, 1, 1, 2, 2, 2];
  let num = 0;
  let den = 0;
  for (let k = 0; k < 6; k++) {
    const d = actual[k]! - ref[k]!;
    num += weights[k]! * d * d;
    den += weights[k]! * ref[k]! * ref[k]!;
  }
  return Math.sqrt(num / den);
}

/** Exact float64 O(N^2) CPU reference for small-box stencil deduplication test (n_alpha < 3). */
function cpuForceSwitchReference(
  positions: number[],
  boxL: [number, number, number],
  sigma: number,
  eps: number,
  rSwitch: number,
  rc: number,
): { forces: Float64Array; ePot: number; virialW: number[] } {
  const n = positions.length / 3;
  const forces = new Float64Array(3 * n);
  const virialW = [0, 0, 0, 0, 0, 0];
  let ePot = 0;

  const s6 = Math.pow(sigma, 6);
  const c6 = 4 * eps * s6;
  const c12 = c6 * s6;
  const fs = computeForceSwitchCoeffs(rSwitch, rc);
  const rc2 = rc * rc;
  const rSwitch2 = rSwitch * rSwitch;

  const mic = (d: number, L: number) => {
    if (d > 0.5 * L) return d - L;
    if (d < -0.5 * L) return d + L;
    return d;
  };

  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      const dx = mic(positions[3 * i + 0]! - positions[3 * j + 0]!, boxL[0]);
      const dy = mic(positions[3 * i + 1]! - positions[3 * j + 1]!, boxL[1]);
      const dz = mic(positions[3 * i + 2]! - positions[3 * j + 2]!, boxL[2]);
      const r2 = dx * dx + dy * dy + dz * dz;
      if (r2 >= rc2) continue;

      const invR2 = 1 / r2;
      const invR6 = invR2 * invR2 * invR2;
      const invR12 = invR6 * invR6;
      let phi6 = invR6 - fs.c6Shift;
      let phi12 = invR12 - fs.c12Shift;
      let psi6OverR = 6 * invR6 * invR2;
      let psi12OverR = 12 * invR12 * invR2;

      if (r2 > rSwitch2) {
        const r = Math.sqrt(r2);
        const invR = 1 / r;
        const s = r - rSwitch;
        const s2 = s * s;
        const s3 = s2 * s;
        const s4 = s2 * s2;
        phi6 -= (fs.a6 / 3) * s3 + (fs.b6 / 4) * s4;
        phi12 -= (fs.a12 / 3) * s3 + (fs.b12 / 4) * s4;
        psi6OverR += (fs.a6 * s2 + fs.b6 * s3) * invR;
        psi12OverR += (fs.a12 * s2 + fs.b12 * s3) * invR;
      }

      ePot += c12 * phi12 - c6 * phi6;
      const fOverR = c12 * psi12OverR - c6 * psi6OverR;
      const fx = fOverR * dx;
      const fy = fOverR * dy;
      const fz = fOverR * dz;

      forces[3 * i + 0] = forces[3 * i + 0]! + fx;
      forces[3 * i + 1] = forces[3 * i + 1]! + fy;
      forces[3 * i + 2] = forces[3 * i + 2]! + fz;
      forces[3 * j + 0] = forces[3 * j + 0]! - fx;
      forces[3 * j + 1] = forces[3 * j + 1]! - fy;
      forces[3 * j + 2] = forces[3 * j + 2]! - fz;

      virialW[0] = virialW[0]! + dx * fx;
      virialW[1] = virialW[1]! + dy * fy;
      virialW[2] = virialW[2]! + dz * fz;
      virialW[3] = virialW[3]! + dx * fy;
      virialW[4] = virialW[4]! + dx * fz;
      virialW[5] = virialW[5]! + dy * fz;
    }
  }
  return { forces, ePot, virialW };
}

test.describe.serial('Phase 1: Core WebGPU Physics & Differential Oracle Gates', () => {
  test.beforeEach(async ({ page }) => {
    page.on('console', (msg) => {
      if (msg.type() === 'error') {
        console.error('[Browser console.error]', msg.text());
      }
    });
    await page.goto('/tests/e2e/harness/index.html');
    await page.waitForFunction(() => Boolean(window.__virialmd));
  });

  test('Gate 1: WebGPU adapter logging + normal-float TwoSum & Veltkamp TwoProd contraction test', async ({
    page,
  }) => {
    const diag = await page.evaluate(async (fallback) => {
      const d = await window.__virialmd.init(fallback);
      const df = await window.__virialmd.runDfSelfTest();
      window.__virialmd.destroy();
      return { d, df };
    }, FORCE_FALLBACK);

    console.log('\n[Phase 1 Adapter Info]', JSON.stringify(diag.d.adapter, null, 2));
    console.log('[Phase 1 Double-Float Self-Test]', {
      twoSumPassed: diag.df.twoSumPassed,
      twoProdPassed: diag.df.twoProdPassed,
      antisymmetryPassed: diag.df.antisymmetryPassed,
      cumulativePassed: diag.df.cumulativePassed,
      method: diag.df.twoProdMethod,
      vectors: diag.df.details.length,
    });

    expect(diag.df.twoSumPassed).toBe(true);
    expect(diag.df.twoProdPassed).toBe(true);
    expect(diag.df.antisymmetryPassed).toBe(true);
    expect(diag.df.cumulativePassed).toBe(true);
    for (const item of diag.df.details) {
      expect(item.passed, `Failed DF vector: ${item.name}`).toBe(true);
    }
  });

  test('Gate 2: Small-box stencil deduplication (n_alpha = 1 & 2) + dynamic CSR neighbor overflow recovery', async ({
    page,
  }) => {
    const sigma = 0.3405;
    const eps = 0.996075;
    const rSwitch = 0.9;
    const rc = 1.0;
    const rSkin = 0.2;

    // Test both n_alpha = 1 (L = 2.2 nm -> floor(2.2/1.2) = 1) and n_alpha = 2 (L = 2.6 nm -> floor(2.6/1.2) = 2)
    for (const boxL of [2.2, 2.6]) {
      const positions: number[] = [];
      const velocities: number[] = [];
      // 4x4x4 jittered lattice (64 atoms) well spaced
      const step = boxL / 4;
      let seed = boxL === 2.2 ? 12345 : 67890;
      const rand = () => {
        seed = (1664525 * seed + 1013904223) >>> 0;
        return seed / 4294967296;
      };
      for (let ix = 0; ix < 4; ix++) {
        for (let iy = 0; iy < 4; iy++) {
          for (let iz = 0; iz < 4; iz++) {
            positions.push(
              (ix + 0.25 + 0.3 * rand()) * step,
              (iy + 0.25 + 0.3 * rand()) * step,
              (iz + 0.25 + 0.3 * rand()) * step,
            );
            velocities.push(0, 0, 0);
          }
        }
      }
      const cpuRef = cpuForceSwitchReference(positions, [boxL, boxL, boxL], sigma, eps, rSwitch, rc);

      const gpuRes = await page.evaluate(
        async ({ fallback, pos, vel, L, s, e, r1, rcut, skin }) => {
          await window.__virialmd.init(fallback);
          await window.__virialmd.loadSystem({
            nAtoms: 64,
            nTypes: 1,
            positionsNm: pos,
            velocitiesNmPs: vel,
            massesAmu: Array(64).fill(39.948),
            atomTypes: Array(64).fill(0),
            boxLengthsNm: [L, L, L],
            nbPairs: [{ typeI: 0, typeJ: 0, sigmaNm: s, epsilonKjMol: e }],
            dtPs: 0.001,
            rSwitchNm: r1,
            rcNm: rcut,
            rSkinNm: skin,
          });
          const st = await window.__virialmd.readbackState();
          window.__virialmd.destroy();
          return {
            forces: Array.from<number>(st.forcesKjMolNm),
            ePot: st.telemetry.ePotKjMol,
            virialW: st.telemetry.virialKjMol,
            watchdog: st.telemetry.watchdog,
          };
        },
        { fallback: FORCE_FALLBACK, pos: positions, vel: velocities, L: boxL, s: sigma, e: eps, r1: rSwitch, rcut: rc, skin: rSkin },
      );

      const fErr = relL2Error(gpuRes.forces, cpuRef.forces);
      const eErr = Math.abs(gpuRes.ePot - cpuRef.ePot) / Math.abs(cpuRef.ePot);
      const wErr = virialFrobRelError(gpuRes.virialW, cpuRef.virialW);
      console.log(
        `[Phase 1 Small-Box L=${boxL} nm (n_cell=${Math.floor(boxL / 1.2)})] F_L2=${fErr.toExponential(3)}, E_pot=${eErr.toExponential(3)}, W_Frob=${wErr.toExponential(3)}`,
      );
      expect(fErr).toBeLessThan(1e-6);
      expect(eErr).toBeLessThan(1e-6);
      expect(wErr).toBeLessThan(1e-6);
      expect(gpuRes.watchdog.cellOverflow).toBe(0);
      expect(gpuRes.watchdog.nlistOverflow).toBe(0);
      expect(gpuRes.watchdog.nanInfDetected).toBe(0);
    }

    // Verify dynamic CSR neighbor-list buffer growth on capacity pressure (zero silent truncation)
    const { meta } = loadOracleRef();
    const ov = await page.evaluate(
      async (fallback) => window.__virialmd.testNeighborOverflowRecovery(fallback),
      FORCE_FALLBACK,
    );
    const ovEErr = Math.abs(ov.ePotAfterRecovery - meta.gromacs.step0.e_pot) / Math.abs(meta.gromacs.step0.e_pot);
    console.log(
      `[Phase 1 CSR Overflow Recovery] cap ${ov.initialCap} -> ${ov.finalCap} (entries=${ov.nlistEntries}), E_pot_err=${ovEErr.toExponential(3)}`,
    );
    expect(ov.finalCap).toBeGreaterThan(ov.nlistEntries);
    expect(ovEErr).toBeLessThan(1e-6);
    expect(ov.watchdogAfterRecovery.nlistOverflow).toBe(0);
  });

  test('Gate 3: Single-step differential oracle parity (Argon 1372 vs GROMACS gmx_d & LAMMPS lmp)', async ({
    page,
  }) => {
    const { meta, f0Gmx, x1Gmx, v1Gmx, f1Gmx, f0Lmp } = loadOracleRef();
    if (meta.oracleCrossCheck) {
      console.log('[Oracle Cross-Check gmx_d vs lmp]', meta.oracleCrossCheck);
    }

    const gpu = await page.evaluate(async (fallback) => {
      await window.__virialmd.init(fallback);
      await window.__virialmd.loadOracleArgon();
      const s0 = await window.__virialmd.readbackState();
      const r1 = await window.__virialmd.runSteps(1, 0, 1);
      window.__virialmd.destroy();
      return {
        s0: {
          forces: Array.from<number>(s0.forcesKjMolNm),
          telemetry: s0.telemetry,
        },
        s1: {
          positions: Array.from<number>(r1.state.positionsNm),
          velocities: Array.from<number>(r1.state.velocitiesNmPs),
          forces: Array.from<number>(r1.state.forcesKjMolNm),
          telemetry: r1.state.telemetry,
        },
      };
    }, FORCE_FALLBACK);

    // Step 0 parity vs GROMACS gmx_d
    const f0ErrGmx = relL2Error(gpu.s0.forces, f0Gmx);
    const e0ErrGmx = Math.abs(gpu.s0.telemetry.ePotKjMol - meta.gromacs.step0.e_pot) / Math.abs(meta.gromacs.step0.e_pot);
    const w0ErrGmx = virialFrobRelError(gpu.s0.telemetry.virialKjMol, meta.gromacs.step0.virial_w);

    console.log(
      `[Phase 1 Step-0 vs GROMACS ${meta.gromacs.precision}] ` +
        `F_L2=${f0ErrGmx.toExponential(3)} (<1e-5), E_pot=${e0ErrGmx.toExponential(3)} (<1e-6), W_Frob=${w0ErrGmx.toExponential(3)} (<1e-5)`,
    );
    expect(f0ErrGmx).toBeLessThan(1e-5);
    expect(e0ErrGmx).toBeLessThan(1e-6);
    expect(w0ErrGmx).toBeLessThan(1e-5);

    // Step 0 parity vs LAMMPS lmp (when present)
    if (meta.lammps && f0Lmp) {
      const f0ErrLmp = relL2Error(gpu.s0.forces, f0Lmp);
      const e0ErrLmp = Math.abs(gpu.s0.telemetry.ePotKjMol - meta.lammps.step0.e_pot) / Math.abs(meta.lammps.step0.e_pot);
      const w0ErrLmp = virialFrobRelError(gpu.s0.telemetry.virialKjMol, meta.lammps.step0.virial_w);
      console.log(
        `[Phase 1 Step-0 vs LAMMPS lj/gromacs] ` +
          `F_L2=${f0ErrLmp.toExponential(3)} (<1e-5), E_pot=${e0ErrLmp.toExponential(3)} (<1e-6), W_Frob=${w0ErrLmp.toExponential(3)} (<1e-5)`,
      );
      expect(f0ErrLmp).toBeLessThan(1e-5);
      expect(e0ErrLmp).toBeLessThan(1e-6);
      expect(w0ErrLmp).toBeLessThan(1e-5);
    }

    // Step 1 Velocity Verlet trajectory parity vs GROMACS md-vv
    // Account for PBC box wrap when comparing step-1 positions
    const boxL = meta.system.boxLengthsNm[0];
    const x1MicDiff = new Float64Array(x1Gmx.length);
    for (let i = 0; i < x1Gmx.length; i++) {
      let d = gpu.s1.positions[i]! - x1Gmx[i]!;
      if (d > 0.5 * boxL) d -= boxL;
      if (d < -0.5 * boxL) d += boxL;
      x1MicDiff[i] = d + x1Gmx[i]!;
    }
    const x1Err = relL2Error(x1MicDiff, x1Gmx);
    const v1Err = relL2Error(gpu.s1.velocities, v1Gmx);
    const f1Err = relL2Error(gpu.s1.forces, f1Gmx);
    const e1Err = Math.abs(gpu.s1.telemetry.ePotKjMol - meta.gromacs.step1.e_pot) / Math.abs(meta.gromacs.step1.e_pot);
    const w1Err = virialFrobRelError(gpu.s1.telemetry.virialKjMol, meta.gromacs.step1.virial_w);

    console.log(
      `[Phase 1 Step-1 VV vs GROMACS md-vv] ` +
        `X_L2=${x1Err.toExponential(3)}, V_L2=${v1Err.toExponential(3)}, F_L2=${f1Err.toExponential(3)}, E_pot=${e1Err.toExponential(3)}, W_Frob=${w1Err.toExponential(3)}`,
    );
    expect(x1Err).toBeLessThan(1e-6);
    expect(v1Err).toBeLessThan(1e-5);
    expect(f1Err).toBeLessThan(1e-5);
    expect(e1Err).toBeLessThan(1e-6);
    expect(w1Err).toBeLessThan(1e-5);

    for (const wd of [gpu.s0.telemetry.watchdog, gpu.s1.telemetry.watchdog]) {
      expect(wd.cellOverflow).toBe(0);
      expect(wd.nlistOverflow).toBe(0);
      expect(wd.nanInfDetected).toBe(0);
    }
  });

  test('Gate 4: Bitwise determinism across two independent 1,000-step runs on the same adapter', async ({
    page,
  }) => {
    const detSteps = CI_SWIFTSHADER ? 60 : 1000;
    const det = await page.evaluate(async ({ fallback, steps }) => {
      const runOnce = async () => {
        await window.__virialmd.init(fallback);
        await window.__virialmd.loadOracleArgon();
        const r = await window.__virialmd.runSteps(steps, 0);
        window.__virialmd.destroy();
        return {
          pos: r.state.posRawU32,
          vel: r.state.velImgRawU32,
          telemetry: r.state.telemetry,
        };
      };

      const a = await runOnce();
      const b = await runOnce();

      let posBitDiffs = 0;
      for (let i = 0; i < a.pos.length; i++) {
        if (a.pos[i] !== b.pos[i]) posBitDiffs++;
      }
      let velBitDiffs = 0;
      for (let i = 0; i < a.vel.length; i++) {
        if (a.vel[i] !== b.vel[i]) velBitDiffs++;
      }
      return {
        posWords: a.pos.length,
        velWords: a.vel.length,
        posBitDiffs,
        velBitDiffs,
        rebuildsA: a.telemetry.rebuildCount,
        rebuildsB: b.telemetry.rebuildCount,
        eTotA: a.telemetry.eTotKjMol,
        eTotB: b.telemetry.eTotKjMol,
        watchdogA: a.telemetry.watchdog,
        watchdogB: b.telemetry.watchdog,
      };
    }, { fallback: FORCE_FALLBACK, steps: detSteps });

    console.log(`[Phase 1 Determinism (${detSteps} steps)]`, det);
    expect(det.posBitDiffs).toBe(0);
    expect(det.velBitDiffs).toBe(0);
    expect(det.rebuildsA).toBeGreaterThan(CI_SWIFTSHADER ? 0 : 1);
    expect(det.rebuildsA).toBe(det.rebuildsB);
    expect(det.eTotA).toBe(det.eTotB);
    expect(det.watchdogA.nanInfDetected).toBe(0);
    expect(det.watchdogA.nlistOverflow).toBe(0);
    expect(det.watchdogA.cellOverflow).toBe(0);
  });

  test('Gate 5: 10,000-step NVE energy conservation (dt = 1 fs, Force-switch LJ)', async ({ page }) => {
    const nveSteps = CI_SWIFTSHADER ? 200 : 10000;
    const sampleStride = CI_SWIFTSHADER ? 10 : 50;
    const res = await page.evaluate(async ({ fallback, steps, stride }) => {
      const diag = await window.__virialmd.init(fallback);
      await window.__virialmd.loadOracleArgon();
      const s0 = await window.__virialmd.readbackState();

      // Compute initial linear momentum magnitude sum
      let p0x = 0, p0y = 0, p0z = 0, pAbsSum = 0;
      const n = s0.velocitiesNmPs.length / 3;
      const m = 39.948;
      for (let i = 0; i < n; i++) {
        const vx = s0.velocitiesNmPs[3 * i + 0]!;
        const vy = s0.velocitiesNmPs[3 * i + 1]!;
        const vz = s0.velocitiesNmPs[3 * i + 2]!;
        p0x += m * vx;
        p0y += m * vy;
        p0z += m * vz;
        pAbsSum += m * Math.hypot(vx, vy, vz);
      }

      const run = await window.__virialmd.runSteps(steps, stride);

      let p1x = 0, p1y = 0, p1z = 0;
      for (let i = 0; i < n; i++) {
        p1x += m * run.state.velocitiesNmPs[3 * i + 0]!;
        p1y += m * run.state.velocitiesNmPs[3 * i + 1]!;
        p1z += m * run.state.velocitiesNmPs[3 * i + 2]!;
      }

      const finalDiag = await window.__virialmd.getDiagnostics();
      window.__virialmd.destroy();
      return {
        adapter: diag.adapter,
        samples: run.samples,
        elapsedMs: run.elapsedMs,
        finalTelemetry: run.state.telemetry,
        finalDiag,
        momentumDriftRel: Math.hypot(p1x - p0x, p1y - p0y, p1z - p0z) / pAbsSum,
      };
    }, { fallback: FORCE_FALLBACK, steps: nveSteps, stride: sampleStride });

    const samples = res.samples;
    expect(samples.length).toBeGreaterThanOrEqual(CI_SWIFTSHADER ? 20 : 200);

    const e0 = samples[0]!.eTotKjMol;
    expect(Math.abs(e0)).toBeGreaterThan(1000); // Well-conditioned state point far from E_0 = 0

    // OLS linear regression E(t) = a + s * t
    const nPts = samples.length;
    let meanT = 0;
    let meanE = 0;
    for (const s of samples) {
      meanT += s.timePs;
      meanE += s.eTotKjMol;
    }
    meanT /= nPts;
    meanE /= nPts;

    let covTE = 0;
    let varT = 0;
    let varE = 0;
    for (const s of samples) {
      const dt = s.timePs - meanT;
      const de = s.eTotKjMol - meanE;
      covTE += dt * de;
      varT += dt * dt;
      varE += de * de;
    }
    const slope = covTE / varT; // kJ / (mol * ps)
    const tRun = samples[nPts - 1]!.timePs - samples[0]!.timePs; // 10.0 ps
    const secularDriftRel = Math.abs((slope * tRun) / e0);
    const rmsFluctRel = Math.sqrt(varE / nPts) / Math.abs(e0);
    const nsPerDay = ((nveSteps * 0.001 * 1e-3) / (res.elapsedMs / 1000)) * 86400;

    console.log('\n[Phase 1 10,000-Step NVE Energy Conservation]', {
      adapter: `${res.adapter.vendor}/${res.adapter.architecture} (fallback=${res.adapter.isFallbackAdapter})`,
      e0KjMol: e0,
      eFinalKjMol: res.finalTelemetry.eTotKjMol,
      meanTempK: samples.reduce((a, s) => a + s.temperatureK, 0) / nPts,
      secularDriftRel,
      rmsFluctRel,
      momentumDriftRel: res.momentumDriftRel,
      rebuilds: res.finalTelemetry.rebuildCount,
      maxDegree: res.finalTelemetry.watchdog.maxNlistDegree,
      elapsedMs: Math.round(res.elapsedMs),
      nsPerDay: Number(nsPerDay.toFixed(2)),
      watchdog: res.finalTelemetry.watchdog,
    });

    expect(secularDriftRel).toBeLessThan(1e-5);
    expect(rmsFluctRel).toBeLessThan(5e-5);
    expect(res.momentumDriftRel).toBeLessThan(1e-6);
    expect(res.finalTelemetry.rebuildCount).toBeGreaterThan(CI_SWIFTSHADER ? 1 : 5);
    expect(res.finalTelemetry.watchdog.cellOverflow).toBe(0);
    expect(res.finalTelemetry.watchdog.nlistOverflow).toBe(0);
    expect(res.finalTelemetry.watchdog.nanInfDetected).toBe(0);
  });
});
