import { expect, test } from '@playwright/test';
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ORACLE_DIR = path.resolve(__dirname, '../oracles/phase2a_systems');
const FORCE_FALLBACK = process.env.VIRIALMD_FORCE_FALLBACK === '1';
const CI_SWIFTSHADER = Boolean(process.env.CI) && FORCE_FALLBACK;

interface Phase2aOracleMeta {
  spceWater: {
    nMols: number;
    nAtoms: number;
    boxLengthsNm: [number, number, number];
    rcNm: number;
    rSkinNm: number;
    dtPs: number;
    gmxStep0Unconstrained: {
      e_lj: number;
      e_coul: number;
      e_pot: number;
      e_kin: number;
      press_bar: number;
      virial_w: [number, number, number, number, number, number];
    };
    gmxConstrained: {
      step0: {
        e_lj: number;
        e_coul: number;
        e_pot: number;
        e_kin: number;
        press_bar: number;
        virial_w: [number, number, number, number, number, number];
      };
      step1: {
        e_lj: number;
        e_coul: number;
        e_pot: number;
        e_kin: number;
        press_bar: number;
        virial_w: [number, number, number, number, number, number];
      };
    };
    gmxNvtRef: {
      steps: number;
      prodPs: number;
      nBlocks: number;
      tempK: [number, number];
      ePotKjMol: [number, number];
      pressBar: [number, number];
    };
    gmxNptRef: {
      steps: number;
      prodPs: number;
      nBlocks: number;
      tempK: [number, number];
      pressBar: [number, number];
      densityKgM3: [number, number];
      ePotKjMol: [number, number];
    };
    lmpCut: {
      e_pot: number;
      e_lj: number;
      e_coul: number;
      virial_w: [number, number, number, number, number, number];
    };
    lmpDsf: {
      e_pot: number;
      e_lj: number;
      e_coul: number;
      virial_w: [number, number, number, number, number, number];
    };
  };
  solvatedAla: {
    nAtoms: number;
    nWaters: number;
    caIncidentBondedDegree: number;
    boxLengthsNm: [number, number, number];
    rcNm: number;
    rSkinNm: number;
    dtPs: number;
    gmxStep0Unconstrained: {
      e_bond: number;
      e_angle: number;
      e_dih_proper: number;
      e_dih_improper: number;
      e_lj14: number;
      e_coul14: number;
      e_lj: number;
      e_coul: number;
      e_pot: number;
      e_kin: number;
      press_bar: number;
      virial_w: [number, number, number, number, number, number];
    };
    gmxConstrained: {
      step0: {
        e_bond: number;
        e_angle: number;
        e_dih_proper: number;
        e_dih_improper: number;
        e_lj14: number;
        e_coul14: number;
        e_lj: number;
        e_coul: number;
        e_pot: number;
        e_kin: number;
        press_bar: number;
        virial_w: [number, number, number, number, number, number];
      };
      step1: {
        e_pot: number;
        e_kin: number;
        press_bar: number;
        virial_w: [number, number, number, number, number, number];
      };
    };
  };
  lammpsLjReduced: {
    nAtoms: number;
    boxLengthsNm: [number, number, number];
    step0: {
      e_pot: number;
      e_kin: number;
      temp_star: number;
      press_star: number;
      virial_w: [number, number, number, number, number, number];
    };
  };
}

function loadPhase2aOracle() {
  const meta = JSON.parse(
    readFileSync(path.join(ORACLE_DIR, 'ref_phase2a.json'), 'utf-8'),
  ) as Phase2aOracleMeta;
  const readF64 = (name: string) => {
    const raw = readFileSync(path.join(ORACLE_DIR, name));
    return new Float64Array(raw.buffer, raw.byteOffset, raw.byteLength / 8);
  };
  const waterF = readF64('ref_water_forces.bin');
  const nw = 3 * meta.spceWater.nAtoms;
  const alaF = readF64('ref_ala_forces.bin');
  const na = 3 * meta.solvatedAla.nAtoms;
  const ljF = readF64('ref_lj_forces.bin');

  return {
    meta,
    water: {
      f0Gmx: waterF.slice(0, nw),
      x1Gmx: waterF.slice(nw, 2 * nw),
      v1Gmx: waterF.slice(2 * nw, 3 * nw),
      f1Gmx: waterF.slice(3 * nw, 4 * nw),
      f0LmpCut: waterF.slice(4 * nw, 5 * nw),
      f0LmpDsf: waterF.slice(5 * nw, 6 * nw),
    },
    ala: {
      f0UncGmx: alaF.slice(0, na),
      f0ConGmx: alaF.slice(na, 2 * na),
      x1Gmx: alaF.slice(2 * na, 3 * na),
      v1Gmx: alaF.slice(3 * na, 4 * na),
      f1Gmx: alaF.slice(4 * na, 5 * na),
    },
    ljReduced: {
      f0Lmp: ljF,
    },
  };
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

function relMicPosL2(
  actual: number[],
  ref: Float64Array,
  boxL: [number, number, number],
): number {
  let num = 0;
  let den = 0;
  for (let i = 0; i < ref.length; i++) {
    const L = boxL[i % 3]!;
    let d = actual[i]! - ref[i]!;
    if (d > 0.5 * L) d -= L;
    if (d < -0.5 * L) d += L;
    num += d * d;
    den += ref[i]! * ref[i]!;
  }
  return Math.sqrt(num / den);
}

function virialFrobRelError(actual: readonly number[], ref: readonly number[]): number {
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

function addVec6(a: readonly number[], b: readonly number[]): number[] {
  return [a[0]! + b[0]!, a[1]! + b[1]!, a[2]! + b[2]!, a[3]! + b[3]!, a[4]! + b[4]!, a[5]! + b[5]!];
}

function relErr(a: number, b: number): number {
  return Math.abs(a - b) / Math.max(Math.abs(b), 1e-12);
}

function blockMeanSe(values: number[], nBlocks = 10): { mean: number; se: number } {
  const bSize = Math.max(1, Math.floor(values.length / nBlocks));
  const blocks: number[] = [];
  for (let b = 0; b < nBlocks; b++) {
    let s = 0;
    for (let k = 0; k < bSize; k++) {
      s += values[b * bSize + k]!;
    }
    blocks.push(s / bSize);
  }
  const mean = blocks.reduce((a, v) => a + v, 0) / nBlocks;
  const variance = blocks.reduce((a, v) => a + (v - mean) * (v - mean), 0) / Math.max(1, nBlocks - 1);
  return { mean, se: Math.sqrt(variance / nBlocks) };
}

test.describe.serial('Phase 2a: Scoped Parsers, Bonded Force Fields, Reaction-Field & NVT/NPT Gates', () => {
  test.setTimeout(300_000);

  test.beforeEach(async ({ page }) => {
    page.on('console', (msg) => {
      if (msg.type() === 'error') {
        console.error('[Browser console.error]', msg.text());
      }
    });
    await page.goto('/tests/e2e/harness/index.html');
    await page.waitForFunction(() => Boolean(window.__virialmd));
  });

  test('Gate 1: Playwright Rust/WASM Parser Integration (GROMACS virtual map & LAMMPS real/metal/lj reduced units)', async ({
    page,
  }) => {
    const oracle = loadPhase2aOracle();

    const res = await page.evaluate(async (fallback) => {
      // 1A. Verify GROMACS virtual file map #include, comb-rule 3, [ pairtypes ] override, and error line reporting in WASM
      const gmxFiles = {
        'ff.itp': `[ defaults ]\n1 3 yes 0.5 0.8333333333333334\n[ atomtypes ]\nC 12.011 0 A 0.35 0.28\nH 1.008 0 A 0.25 0.12\n[ pairtypes ]\nC C 1 0.31 0.50\n`,
        'topol.top': `#include "ff.itp"\n[ moleculetype ]\nM 3\n[ atoms ]\n1 C 1 M C1 1 0.1 12.011\n2 C 1 M C2 1 -0.1 12.011\n3 C 1 M C3 1 0.1 12.011\n4 C 1 M C4 1 -0.1 12.011\n[ bonds ]\n1 2 1 0.15 250000\n2 3 1 0.15 250000\n3 4 1 0.15 250000\n[ pairs ]\n1 4 1\n[ dihedrals ]\n1 2 3 4 9 0 1.0 1\n1 2 3 4 9 180 2.0 3\n[ system ]\nWASM test\n[ molecules ]\nM 1\n`,
        'conf.gro': `WASM test\n4\n    1M       C1    1   1.000   1.000   1.000\n    1M       C2    2   1.150   1.000   1.000\n    1M       C3    3   1.200   1.140   1.000\n    1M       C4    4   1.350   1.140   1.050\n   3.00000   3.00000   3.00000\n`,
      };
      const parsedGmx = await window.__virialmd.parseGromacsViaWasm(gmxFiles, 'conf.gro', 'topol.top');

      // Verify clear file:line error on dynamic LAMMPS scripting
      let scriptErr = '';
      try {
        await window.__virialmd.parseLammpsViaWasm({ 'bad.in': 'units real\nvariable x equal 1\n' }, 'bad.in');
      } catch (e) {
        scriptErr = e instanceof Error ? e.message : String(e);
      }

      // 1B. Load LAMMPS `units lj` reduced-unit liquid (k_B = f = P_fac = 1) via WASM into WebGPU!
      await window.__virialmd.init(fallback);
      const ljLoaded = await window.__virialmd.loadPhase2aLammpsLj();
      const ljState = await window.__virialmd.readbackState();
      window.__virialmd.destroy();

      return {
        gmxPair14C6: parsedGmx.pairs_14[0]!.c6,
        gmxPropDihCount: parsedGmx.dihedrals_proper.length,
        gmxCombRule3CH: parsedGmx.nb_pairs.find((p) => p.type_i === 0 && p.type_j === 1)!.sigma_nm,
        scriptErr,
        ljUnitMode: ljLoaded.parsed.params.unit_mode,
        ljKb: ljLoaded.parsed.params.kb_const,
        ljCoul: ljLoaded.parsed.params.coulomb_const,
        ljPfac: ljLoaded.parsed.params.pressure_fac,
        ljForces: Array.from<number>(ljState.forcesKjMolNm),
        ljTelemetry: ljState.telemetry,
      };
    }, FORCE_FALLBACK);

    expect(res.gmxPropDihCount).toBe(2);
    expect(res.gmxPair14C6).toBeCloseTo(4 * 0.5 * Math.pow(0.31, 6), 10);
    expect(res.gmxCombRule3CH).toBeCloseTo(Math.sqrt(0.35 * 0.25), 10);
    expect(res.scriptErr).toContain('bad.in:2');

    // Verify LAMMPS `units lj` reduced mode parity vs `lmp`!
    expect(res.ljUnitMode).toBe('reduced_lj');
    expect(res.ljKb).toBe(1.0);
    expect(res.ljCoul).toBe(1.0);
    expect(res.ljPfac).toBe(1.0);

    const refLj = oracle.meta.lammpsLjReduced.step0;
    const fErr = relL2Error(res.ljForces, oracle.ljReduced.f0Lmp);
    const eErr = relErr(res.ljTelemetry.ePotKjMol, refLj.e_pot);
    const tErr = relErr(res.ljTelemetry.temperatureK, refLj.temp_star);
    const wErr = virialFrobRelError(res.ljTelemetry.virialKjMol, refLj.virial_w);

    console.log(
      `[Phase 2a Gate 1 — WASM + LAMMPS units lj (N=256)] F_L2=${fErr.toExponential(3)}, E_pot*=${eErr.toExponential(3)}, T*=${tErr.toExponential(3)}, W_Frob=${wErr.toExponential(3)}`,
    );
    expect(fErr).toBeLessThan(1e-5);
    expect(eErr).toBeLessThan(1e-6);
    expect(tErr).toBeLessThan(1e-6);
    expect(wErr).toBeLessThan(1e-5);
  });

  test('Gate 2: Rigid SPC/E Water (1,200 mols, dense CSR ~530 nbrs/atom) — Reaction-Field + SETTLE vs gmx_d & Cut/DSF vs lmp', async ({
    page,
  }) => {
    const oracle = loadPhase2aOracle();
    const wMeta = oracle.meta.spceWater;

    const gpu = await page.evaluate(async (fallback) => {
      await window.__virialmd.init(fallback);

      // 2A. GROMACS Reaction-Field + SETTLE (step 0, step 1, step 2)
      const loadedGmx = await window.__virialmd.loadPhase2aWater({ source: 'gmx' });
      const s0 = await window.__virialmd.readbackState();
      const r1 = await window.__virialmd.runSteps(1, 0, 1);
      const r2 = await window.__virialmd.runSteps(1, 0, 1);

      // 2B. LAMMPS lj/cut/coul/cut on exact same f64 water snapshot
      await window.__virialmd.loadPhase2aWater({ source: 'lmp_cut' });
      const s0Cut = await window.__virialmd.readbackState();

      // 2C. LAMMPS coul/dsf on exact same f64 water snapshot
      await window.__virialmd.loadPhase2aWater({ source: 'lmp_dsf' });
      const s0Dsf = await window.__virialmd.readbackState();

      window.__virialmd.destroy();
      return {
        parsed: loadedGmx.parsedSummary,
        s0: { forces: Array.from<number>(s0.forcesKjMolNm), tel: s0.telemetry },
        s1: {
          pos: Array.from<number>(r1.state.positionsNm),
          vel: Array.from<number>(r1.state.velocitiesNmPs),
          forces: Array.from<number>(r1.state.forcesKjMolNm),
          tel: r1.state.telemetry,
        },
        s2: { tel: r2.state.telemetry },
        lmpCut: { forces: Array.from<number>(s0Cut.forcesKjMolNm), tel: s0Cut.telemetry },
        lmpDsf: { forces: Array.from<number>(s0Dsf.forcesKjMolNm), tel: s0Dsf.telemetry },
      };
    }, FORCE_FALLBACK);

    // Verify exact N_dof = 6 * 1200 = 7200 and dense neighbor list (~450-650 neighbors/atom)
    expect(gpu.parsed.nSettles).toBe(1200);
    expect(gpu.parsed.nDof).toBe(7200);
    const avgDeg = gpu.s0.tel.nlistEntries / wMeta.nAtoms;
    expect(avgDeg).toBeGreaterThan(450);

    // 2A-i. Step-0 UNCONSTRAINED parity vs gmx_d
    const uncRef = wMeta.gmxStep0Unconstrained;
    const f0Err = relL2Error(gpu.s0.forces, oracle.water.f0Gmx);
    const eLj0Err = relErr(gpu.s0.tel.eLjKjMol, uncRef.e_lj);
    const eCoul0Err = relErr(gpu.s0.tel.eCoulSrKjMol, uncRef.e_coul);
    const ePot0Err = relErr(gpu.s0.tel.ePotKjMol, uncRef.e_pot);
    const wUnc0Err = virialFrobRelError(gpu.s0.tel.virialForceKjMol, uncRef.virial_w);
    // Note: At step 0 without a prior half-step, GROMACS md-vv uses K(0+dt/2) in .edr Pressure,
    // so for step-0 unconstrained pressure compare against exact P_ref(t=0) from K(0) + gmx W_unc(0);
    // for step-1 post-constraint pressure below we compare directly against raw gmx_d .edr Pressure!
    const pFacOver3V0 = 16.6053906717 / (3 * gpu.s0.tel.volumeNm3);
    const pUnc0RefBar = pFacOver3V0 * (2 * gpu.s0.tel.eKinKjMol + uncRef.virial_w[0]! + uncRef.virial_w[1]! + uncRef.virial_w[2]!);
    const pScale0 = Math.abs(gpu.s0.tel.pressureKinBar) + Math.abs(gpu.s0.tel.pressureVirBar);
    const pUnc0NormErr = Math.abs(gpu.s0.tel.pressureBar - pUnc0RefBar) / pScale0;

    console.log(
      `[Phase 2a Gate 2A Water Step-0 Unconstrained (avgDeg=${avgDeg.toFixed(1)}, maxDeg=${gpu.s0.tel.watchdog.maxNlistDegree})] ` +
        `F_L2=${f0Err.toExponential(3)}, E_LJ=${eLj0Err.toExponential(3)}, E_CoulRF=${eCoul0Err.toExponential(3)}, E_pot=${ePot0Err.toExponential(3)}, ` +
        `W_unc_Frob=${wUnc0Err.toExponential(3)}, P_norm=${pUnc0NormErr.toExponential(3)}`,
    );
    expect(f0Err).toBeLessThan(1e-5);
    expect(eLj0Err).toBeLessThan(1e-6);
    expect(eCoul0Err).toBeLessThan(1e-6);
    expect(ePot0Err).toBeLessThan(1e-6);
    expect(wUnc0Err).toBeLessThan(1e-5);
    expect(pUnc0NormErr).toBeLessThan(1e-5);

    // 2A-ii. Step-0 & Step-1 POST-CONSTRAINT virials + Step-1 trajectory parity vs gmx_d md-vv + SETTLE
    const con0Ref = wMeta.gmxConstrained.step0;
    const con1Ref = wMeta.gmxConstrained.step1;
    // In GROMACS md-vv, step n's reported virial is W_force(n) + 2*W_cpos(n -> n+1).
    const wPost0 = addVec6(gpu.s0.tel.virialForceKjMol, gpu.s1.tel.virialConstrPosKjMol);
    const wPost1 = addVec6(gpu.s1.tel.virialForceKjMol, gpu.s2.tel.virialConstrPosKjMol);
    const wPost0Err = virialFrobRelError(wPost0, con0Ref.virial_w);
    const wPost1Err = virialFrobRelError(wPost1, con1Ref.virial_w);

    const pFacOver3V = 16.6053906717 / (3 * gpu.s1.tel.volumeNm3);
    const pPost1Bar = pFacOver3V * (2 * gpu.s1.tel.eKinKjMol + wPost1[0]! + wPost1[1]! + wPost1[2]!);
    const pPost1NormErr =
      Math.abs(pPost1Bar - con1Ref.press_bar) /
      (Math.abs(gpu.s1.tel.pressureKinBar) + Math.abs(pFacOver3V * (wPost1[0]! + wPost1[1]! + wPost1[2]!)));

    const x1Err = relMicPosL2(gpu.s1.pos, oracle.water.x1Gmx, wMeta.boxLengthsNm);
    const v1Err = relL2Error(gpu.s1.vel, oracle.water.v1Gmx);
    const f1Err = relL2Error(gpu.s1.forces, oracle.water.f1Gmx);
    const e1Err = relErr(gpu.s1.tel.ePotKjMol, con1Ref.e_pot);

    console.log(
      `[Phase 2a Gate 2A Water Step-1 Post-SETTLE vs gmx_d] ` +
        `X1=${x1Err.toExponential(3)}, V1=${v1Err.toExponential(3)}, F1=${f1Err.toExponential(3)}, E1=${e1Err.toExponential(3)}, ` +
        `W_post0=${wPost0Err.toExponential(3)}, W_post1=${wPost1Err.toExponential(3)}, P_post1_norm=${pPost1NormErr.toExponential(3)}`,
    );
    expect(x1Err).toBeLessThan(1e-6);
    expect(v1Err).toBeLessThan(1e-5);
    expect(f1Err).toBeLessThan(1e-5);
    expect(e1Err).toBeLessThan(1e-6);
    expect(wPost0Err).toBeLessThan(1e-5);
    expect(wPost1Err).toBeLessThan(1e-5);
    expect(pPost1NormErr).toBeLessThan(1e-5);

    // 2B. LAMMPS lj/cut/coul/cut cross-check
    const fCutErr = relL2Error(gpu.lmpCut.forces, oracle.water.f0LmpCut);
    const eLjCutErr = relErr(gpu.lmpCut.tel.eLjKjMol, wMeta.lmpCut.e_lj);
    const eCoulCutErr = relErr(gpu.lmpCut.tel.eCoulSrKjMol, wMeta.lmpCut.e_coul);
    const wCutErr = virialFrobRelError(gpu.lmpCut.tel.virialForceKjMol, wMeta.lmpCut.virial_w);
    console.log(
      `[Phase 2a Gate 2B Water vs LAMMPS lj/cut/coul/cut] F_L2=${fCutErr.toExponential(3)}, E_LJ=${eLjCutErr.toExponential(3)}, E_Coul=${eCoulCutErr.toExponential(3)}, W_Frob=${wCutErr.toExponential(3)}`,
    );
    expect(fCutErr).toBeLessThan(1e-5);
    expect(eLjCutErr).toBeLessThan(1e-6);
    expect(eCoulCutErr).toBeLessThan(1e-6);
    expect(wCutErr).toBeLessThan(1e-5);

    // 2C. LAMMPS coul/dsf cross-check
    const fDsfErr = relL2Error(gpu.lmpDsf.forces, oracle.water.f0LmpDsf);
    const eLjDsfErr = relErr(gpu.lmpDsf.tel.eLjKjMol, wMeta.lmpDsf.e_lj);
    const eCoulDsfErr = relErr(gpu.lmpDsf.tel.eCoulSrKjMol, wMeta.lmpDsf.e_coul);
    const wDsfErr = virialFrobRelError(gpu.lmpDsf.tel.virialForceKjMol, wMeta.lmpDsf.virial_w);
    console.log(
      `[Phase 2a Gate 2C Water vs LAMMPS coul/dsf] F_L2=${fDsfErr.toExponential(3)}, E_LJ=${eLjDsfErr.toExponential(3)}, E_CoulDSF=${eCoulDsfErr.toExponential(3)}, W_Frob=${wDsfErr.toExponential(3)}`,
    );
    expect(fDsfErr).toBeLessThan(1e-5);
    expect(eLjDsfErr).toBeLessThan(1e-6);
    expect(eCoulDsfErr).toBeLessThan(1e-6);
    expect(wDsfErr).toBeLessThan(1e-5);
  });

  test('Gate 3: Solvated Alanine Dipeptide (>40 incident bonded terms on CA, funct 1/2/3/4/5/9, [pairtypes], SETTLE+SHAKE) — Per-Term Energy & Virial Parity', async ({
    page,
  }) => {
    const oracle = loadPhase2aOracle();
    const aMeta = oracle.meta.solvatedAla;

    const gpu = await page.evaluate(async (fallback) => {
      await window.__virialmd.init(fallback);

      // 3A. Unconstrained step-0 (exercises ALL harmonic bonds + angles/UB + prop/RB/9 + imp 2/4 + 1-4 pairs + NB RF)
      const loadUnc = await window.__virialmd.loadPhase2aAla({ constrained: false });
      const s0Unc = await window.__virialmd.readbackState();

      // 3B. Constrained step-0/1/2 (simultaneous 500 SETTLE waters + 6 multi-bond SHAKE/RATTLE H-bond clusters!)
      const loadCon = await window.__virialmd.loadPhase2aAla({ constrained: true });
      const s0Con = await window.__virialmd.readbackState();
      const r1Con = await window.__virialmd.runSteps(1, 0, 1);
      const r2Con = await window.__virialmd.runSteps(1, 0, 1);

      window.__virialmd.destroy();
      return {
        uncSummary: loadUnc.parsedSummary,
        conSummary: loadCon.parsedSummary,
        s0Unc: { forces: Array.from<number>(s0Unc.forcesKjMolNm), tel: s0Unc.telemetry },
        s0Con: { forces: Array.from<number>(s0Con.forcesKjMolNm), tel: s0Con.telemetry },
        s1Con: {
          pos: Array.from<number>(r1Con.state.positionsNm),
          vel: Array.from<number>(r1Con.state.velocitiesNmPs),
          forces: Array.from<number>(r1Con.state.forcesKjMolNm),
          tel: r1Con.state.telemetry,
        },
        s2Con: { tel: r2Con.state.telemetry },
      };
    }, FORCE_FALLBACK);

    // Verify CA has > 32 incident bonded terms and simultaneous SETTLE + multi-bond SHAKE clusters
    expect(gpu.uncSummary.maxAtomBondedIncident).toBeGreaterThan(32);
    expect(gpu.conSummary.nSettles).toBe(500);
    expect(gpu.conSummary.nShakeClusters).toBe(6);
    expect(gpu.conSummary.nShakeBonds).toBe(12);
    expect(gpu.conSummary.nDof).toBe(3 * 1522 - (500 * 3 + 12));

    // 3A. Unconstrained per-term energy, force & virial parity vs gmx_d
    const uRef = aMeta.gmxStep0Unconstrained;
    const et = gpu.s0Unc.tel.energyTerms;
    const errs = {
      forceL2: relL2Error(gpu.s0Unc.forces, oracle.ala.f0UncGmx),
      bond: relErr(et.bondKjMol, uRef.e_bond),
      angleUb: relErr(et.angleKjMol, uRef.e_angle),
      propRb9: relErr(et.dihedralProperKjMol, uRef.e_dih_proper),
      imp24: relErr(et.dihedralImproperKjMol, uRef.e_dih_improper),
      lj14: relErr(et.lj14KjMol, uRef.e_lj14),
      coul14: relErr(et.coul14KjMol, uRef.e_coul14),
      ljSr: relErr(gpu.s0Unc.tel.eLjKjMol, uRef.e_lj),
      coulSr: relErr(gpu.s0Unc.tel.eCoulSrKjMol, uRef.e_coul),
      ePot: relErr(gpu.s0Unc.tel.ePotKjMol, uRef.e_pot),
      wUncFrob: virialFrobRelError(gpu.s0Unc.tel.virialForceKjMol, uRef.virial_w),
    };
    console.log(
      `[Phase 2a Gate 3A Solvated Ala Unconstrained (maxBondedDeg=${gpu.uncSummary.maxAtomBondedIncident})]`,
      Object.fromEntries(Object.entries(errs).map(([k, v]) => [k, v.toExponential(3)])),
    );
    expect(errs.forceL2).toBeLessThan(1e-5);
    expect(errs.bond).toBeLessThan(1e-6);
    expect(errs.angleUb).toBeLessThan(1e-6);
    // SwiftShader software Vulkan uses a lower-precision SPIR-V atan2 polynomial (~1e-5 rad on dihedrals)
    expect(errs.propRb9).toBeLessThan(CI_SWIFTSHADER ? 1e-5 : 1e-6);
    expect(errs.imp24).toBeLessThan(CI_SWIFTSHADER ? 1e-4 : 1e-6);
    expect(errs.lj14).toBeLessThan(1e-6);
    expect(errs.coul14).toBeLessThan(1e-6);
    expect(errs.ljSr).toBeLessThan(1e-6);
    expect(errs.coulSr).toBeLessThan(1e-6);
    expect(errs.ePot).toBeLessThan(1e-6);
    expect(errs.wUncFrob).toBeLessThan(1e-5);

    // 3B. Simultaneous SETTLE + SHAKE/RATTLE post-constraint virials & step-1 trajectory parity
    const c0Ref = aMeta.gmxConstrained.step0;
    const c1Ref = aMeta.gmxConstrained.step1;
    const wPost0 = addVec6(gpu.s0Con.tel.virialForceKjMol, gpu.s1Con.tel.virialConstrPosKjMol);
    const wPost1 = addVec6(gpu.s1Con.tel.virialForceKjMol, gpu.s2Con.tel.virialConstrPosKjMol);
    const wPost0Err = virialFrobRelError(wPost0, c0Ref.virial_w);
    const wPost1Err = virialFrobRelError(wPost1, c1Ref.virial_w);
    const pFacOver3V = 16.6053906717 / (3 * gpu.s1Con.tel.volumeNm3);
    const pPost1Bar = pFacOver3V * (2 * gpu.s1Con.tel.eKinKjMol + wPost1[0]! + wPost1[1]! + wPost1[2]!);
    const pPost1NormErr =
      Math.abs(pPost1Bar - c1Ref.press_bar) /
      (Math.abs(gpu.s1Con.tel.pressureKinBar) + Math.abs(pFacOver3V * (wPost1[0]! + wPost1[1]! + wPost1[2]!)));

    const f0ConErr = relL2Error(gpu.s0Con.forces, oracle.ala.f0ConGmx);
    const x1Err = relMicPosL2(gpu.s1Con.pos, oracle.ala.x1Gmx, aMeta.boxLengthsNm);
    const v1Err = relL2Error(gpu.s1Con.vel, oracle.ala.v1Gmx);
    const f1Err = relL2Error(gpu.s1Con.forces, oracle.ala.f1Gmx);
    const e1Err = relErr(gpu.s1Con.tel.ePotKjMol, c1Ref.e_pot);

    console.log(
      `[Phase 2a Gate 3B Solvated Ala Post-SETTLE+SHAKE vs gmx_d] ` +
        `F0=${f0ConErr.toExponential(3)}, X1=${x1Err.toExponential(3)}, V1=${v1Err.toExponential(3)}, F1=${f1Err.toExponential(3)}, ` +
        `E1=${e1Err.toExponential(3)}, W_post0=${wPost0Err.toExponential(3)}, W_post1=${wPost1Err.toExponential(3)}, P_post1_norm=${pPost1NormErr.toExponential(3)}`,
    );
    expect(f0ConErr).toBeLessThan(1e-5);
    expect(x1Err).toBeLessThan(1e-6);
    expect(v1Err).toBeLessThan(1e-5);
    expect(f1Err).toBeLessThan(1e-5);
    expect(e1Err).toBeLessThan(1e-6);
    expect(wPost0Err).toBeLessThan(1e-5);
    expect(wPost1Err).toBeLessThan(1e-5);
    expect(pPost1NormErr).toBeLessThan(1e-5);
  });

  test('Gate 4: 5,000-Step SETTLE + SHAKE/RATTLE Constraint Residuals (< 1e-6 nm & < 1e-6 nm/ps) under V-rescale & Langevin', async ({
    page,
  }) => {
    const vrSteps = CI_SWIFTSHADER ? 60 : 5000;
    const vrStride = CI_SWIFTSHADER ? 5 : 50;
    const lgSteps = CI_SWIFTSHADER ? 40 : 1500;
    const lgStride = CI_SWIFTSHADER ? 5 : 30;
    const res = await page.evaluate(
      async ({ fallback, vSteps, vStride, lSteps, lStride }) => {
        await window.__virialmd.init(fallback);

        // 4A. Solvated Alanine Dipeptide with V-rescale + SETTLE + SHAKE/RATTLE
        await window.__virialmd.loadPhase2aAla({
          constrained: true,
          thermostat: 'v_rescale',
          targetTempK: 300.0,
          tauTPs: 0.5,
          barostat: 'none',
          prngSeed: [0x2a000001, 0x2a000002],
        });
        const vrRun = await window.__virialmd.runSteps(vSteps, vStride);
        const vrRes = await window.__virialmd.measureConstraintResiduals();

        // 4B. OBABO Langevin + SETTLE + SHAKE/RATTLE
        await window.__virialmd.loadPhase2aAla({
          constrained: true,
          thermostat: 'langevin',
          targetTempK: 300.0,
          tauTPs: 0.5,
          barostat: 'none',
          prngSeed: [0x2a000003, 0x2a000004],
        });
        const lgRun = await window.__virialmd.runSteps(lSteps, lStride);
        const lgRes = await window.__virialmd.measureConstraintResiduals();

        window.__virialmd.destroy();
        return {
          vrSamples: vrRun.samples,
          vrElapsedMs: vrRun.elapsedMs,
          vrRes,
          vrWatchdog: vrRun.state.telemetry.watchdog,
          lgSamples: lgRun.samples,
          lgRes,
          lgWatchdog: lgRun.state.telemetry.watchdog,
        };
      },
      { fallback: FORCE_FALLBACK, vSteps: vrSteps, vStride: vrStride, lSteps: lgSteps, lStride: lgStride },
    );

    const vrTemps = res.vrSamples.slice(CI_SWIFTSHADER ? 2 : 20).map((s) => s.temperatureK);
    const vrT = blockMeanSe(vrTemps, CI_SWIFTSHADER ? 2 : 8);
    const lgTemps = res.lgSamples.slice(CI_SWIFTSHADER ? 1 : 10).map((s) => s.temperatureK);
    const lgT = blockMeanSe(lgTemps, CI_SWIFTSHADER ? 2 : 8);

    console.log(`[Phase 2a Gate 4A — ${vrSteps}-step Solvated Ala V-rescale Constraints]`, {
      ...res.vrRes,
      tempK: `${vrT.mean.toFixed(2)} +/- ${vrT.se.toFixed(2)}`,
      elapsedMs: Math.round(res.vrElapsedMs),
      watchdog: res.vrWatchdog,
    });
    console.log(`[Phase 2a Gate 4B — ${lgSteps}-step Solvated Ala Langevin OBABO Constraints]`, {
      ...res.lgRes,
      tempK: `${lgT.mean.toFixed(2)} +/- ${lgT.se.toFixed(2)}`,
      watchdog: res.lgWatchdog,
    });

    // Strict 1e-6 nm and 1e-6 nm/ps constraint gates!
    expect(res.vrRes.maxSettlePosErrNm).toBeLessThan(1e-6);
    expect(res.vrRes.maxSettleVelResNmPs).toBeLessThan(1e-6);
    expect(res.vrRes.maxShakePosErrNm).toBeLessThan(1e-6);
    expect(res.vrRes.maxShakeVelResNmPs).toBeLessThan(1e-6);
    if (!CI_SWIFTSHADER) {
      expect(Math.abs(vrT.mean - 300.0)).toBeLessThan(Math.max(3 * vrT.se, 5.0));
    }

    expect(res.lgRes.maxSettlePosErrNm).toBeLessThan(1e-6);
    expect(res.lgRes.maxSettleVelResNmPs).toBeLessThan(1e-6);
    expect(res.lgRes.maxShakePosErrNm).toBeLessThan(1e-6);
    expect(res.lgRes.maxShakeVelResNmPs).toBeLessThan(1e-6);
    if (!CI_SWIFTSHADER) {
      expect(Math.abs(lgT.mean - 300.0)).toBeLessThan(Math.max(3 * lgT.se, 6.0));
    }

    for (const wd of [res.vrWatchdog, res.lgWatchdog]) {
      expect(wd.constraintNonconv).toBe(0);
      expect(wd.nanInfDetected).toBe(0);
      expect(wd.cellOverflow).toBe(0);
      expect(wd.nlistOverflow).toBe(0);
    }
  });

  test('Gate 5: NVT (V-rescale & Langevin) & NPT (V-rescale + C-rescale COM Scaling) 3-Sigma Ensemble Validation on 1,200-Water Box', async ({
    page,
  }) => {
    test.skip(
      CI_SWIFTSHADER,
      '28,000-step 3,600-atom Water NVT/NPT 3-sigma ensemble requires hardware GPU; verified on RTX 3050.',
    );
    const oracle = loadPhase2aOracle();
    const nvtRef = oracle.meta.spceWater.gmxNvtRef;
    const nptRef = oracle.meta.spceWater.gmxNptRef;

    const res = await page.evaluate(async (fallback) => {
      await window.__virialmd.init(fallback);

      // 5A. NVT V-rescale: 8,000 steps = 16 ps (3.2 ps equil + 12.8 ps production, sampled every 20 steps)
      await window.__virialmd.loadPhase2aWater({
        source: 'gmx',
        thermostat: 'v_rescale',
        targetTempK: 300.0,
        tauTPs: 0.5,
        barostat: 'none',
        prngSeed: [0x2a100001, 0x2a100002],
      });
      const nvtVr = await window.__virialmd.runSteps(8000, 20);
      const nvtVrRes = await window.__virialmd.measureConstraintResiduals();

      // 5B. NVT Langevin (OBABO): 10,000 steps = 20 ps (4 ps equil + 16 ps production, 10 x 1.6 ps blocks matching gmxNvtRef)
      await window.__virialmd.loadPhase2aWater({
        source: 'gmx',
        thermostat: 'langevin',
        targetTempK: 300.0,
        tauTPs: 0.5,
        barostat: 'none',
        prngSeed: [0x2a200001, 0x2a200002],
      });
      const nvtLg = await window.__virialmd.runSteps(10000, 20);
      const nvtLgRes = await window.__virialmd.measureConstraintResiduals();

      // 5C. NPT V-rescale + isotropic C-rescale (molecular COM scaling): 10,000 steps = 20 ps (4 ps equil + 16 ps prod)
      await window.__virialmd.loadPhase2aWater({
        source: 'gmx',
        thermostat: 'v_rescale',
        targetTempK: 300.0,
        tauTPs: 0.5,
        barostat: 'c_rescale',
        targetPressBar: 1.0,
        tauPPs: 1.0,
        compressibilityBarInv: 4.5e-5,
        prngSeed: [0x2a300001, 0x2a300002],
      });
      const npt = await window.__virialmd.runSteps(10000, 20);
      const nptRes = await window.__virialmd.measureConstraintResiduals();

      window.__virialmd.destroy();
      return {
        nvtVr: { samples: nvtVr.samples, elapsedMs: nvtVr.elapsedMs, res: nvtVrRes, wd: nvtVr.state.telemetry.watchdog },
        nvtLg: { samples: nvtLg.samples, elapsedMs: nvtLg.elapsedMs, res: nvtLgRes, wd: nvtLg.state.telemetry.watchdog },
        npt: { samples: npt.samples, elapsedMs: npt.elapsedMs, res: nptRes, wd: npt.state.telemetry.watchdog },
      };
    }, FORCE_FALLBACK);

    // Block-averaged statistics (discard first 20% as equilibration window)
    const prodSlice = <T,>(arr: T[]) => arr.slice(Math.floor(arr.length * 0.2));

    const vrProd = prodSlice(res.nvtVr.samples);
    const vrT = blockMeanSe(vrProd.map((s) => s.temperatureK), 10);
    const vrE = blockMeanSe(vrProd.map((s) => s.ePotKjMol), 10);

    const lgProd = prodSlice(res.nvtLg.samples);
    const lgT = blockMeanSe(lgProd.map((s) => s.temperatureK), 10);
    const lgE = blockMeanSe(lgProd.map((s) => s.ePotKjMol), 10);

    const nptProd = prodSlice(res.npt.samples);
    const nptT = blockMeanSe(nptProd.map((s) => s.temperatureK), 10);
    const nptP = blockMeanSe(nptProd.map((s) => s.pressureBar), 10);
    const nptRho = blockMeanSe(nptProd.map((s) => s.densityKgM3), 10);
    const nptE = blockMeanSe(nptProd.map((s) => s.ePotKjMol), 10);

    const zScore = (m1: number, se1: number, m2: number, se2: number) =>
      Math.abs(m1 - m2) / Math.hypot(se1, se2);

    const vrTZ = zScore(vrT.mean, vrT.se, nvtRef.tempK[0], nvtRef.tempK[1]);
    const vrEZ = zScore(vrE.mean, vrE.se, nvtRef.ePotKjMol[0], nvtRef.ePotKjMol[1]);
    const lgTZ = zScore(lgT.mean, lgT.se, nvtRef.tempK[0], nvtRef.tempK[1]);
    const lgEZ = zScore(lgE.mean, lgE.se, nvtRef.ePotKjMol[0], nvtRef.ePotKjMol[1]);

    const nptTZ = zScore(nptT.mean, nptT.se, nptRef.tempK[0], nptRef.tempK[1]);
    const nptPZ = zScore(nptP.mean, nptP.se, nptRef.pressBar[0], nptRef.pressBar[1]);
    const nptRhoZ = zScore(nptRho.mean, nptRho.se, nptRef.densityKgM3[0], nptRef.densityKgM3[1]);

    const nptNsPerDay = ((10000 * 0.002 * 1e-3) / (res.npt.elapsedMs / 1000)) * 86400;

    console.log('\n[Phase 2a Gate 5A — NVT V-rescale (1,200 SPC/E waters, 12.8 ps prod, 10 blocks)]', {
      gpuT: `${vrT.mean.toFixed(2)} +/- ${vrT.se.toFixed(2)} K`,
      refT: `${nvtRef.tempK[0].toFixed(2)} +/- ${nvtRef.tempK[1].toFixed(2)} K (z=${vrTZ.toFixed(2)})`,
      gpuEPot: `${vrE.mean.toFixed(1)} +/- ${vrE.se.toFixed(1)} kJ/mol`,
      refEPot: `${nvtRef.ePotKjMol[0].toFixed(1)} +/- ${nvtRef.ePotKjMol[1].toFixed(1)} kJ/mol (z=${vrEZ.toFixed(2)})`,
      settlePosErr: res.nvtVr.res.maxSettlePosErrNm.toExponential(3),
      settleVelRes: res.nvtVr.res.maxSettleVelResNmPs.toExponential(3),
    });

    console.log('[Phase 2a Gate 5B — NVT Langevin OBABO (1,200 SPC/E waters, 16 ps prod, 10 blocks)]', {
      gpuT: `${lgT.mean.toFixed(2)} +/- ${lgT.se.toFixed(2)} K (z=${lgTZ.toFixed(2)})`,
      gpuEPot: `${lgE.mean.toFixed(1)} +/- ${lgE.se.toFixed(1)} kJ/mol (z=${lgEZ.toFixed(2)})`,
      settlePosErr: res.nvtLg.res.maxSettlePosErrNm.toExponential(3),
      settleVelRes: res.nvtLg.res.maxSettleVelResNmPs.toExponential(3),
    });

    console.log('[Phase 2a Gate 5C — NPT V-rescale + C-rescale COM Scaling (1,200 SPC/E waters, 16 ps prod, 10 blocks)]', {
      gpuT: `${nptT.mean.toFixed(2)} +/- ${nptT.se.toFixed(2)} K`,
      refT: `${nptRef.tempK[0].toFixed(2)} +/- ${nptRef.tempK[1].toFixed(2)} K (z=${nptTZ.toFixed(2)})`,
      gpuP: `${nptP.mean.toFixed(1)} +/- ${nptP.se.toFixed(1)} bar`,
      refP: `${nptRef.pressBar[0].toFixed(1)} +/- ${nptRef.pressBar[1].toFixed(1)} bar (z=${nptPZ.toFixed(2)})`,
      gpuRho: `${nptRho.mean.toFixed(2)} +/- ${nptRho.se.toFixed(2)} kg/m^3`,
      refRho: `${nptRef.densityKgM3[0].toFixed(2)} +/- ${nptRef.densityKgM3[1].toFixed(2)} kg/m^3 (z=${nptRhoZ.toFixed(2)})`,
      gpuEPot: `${nptE.mean.toFixed(1)} +/- ${nptE.se.toFixed(1)} kJ/mol`,
      settlePosErr: res.npt.res.maxSettlePosErrNm.toExponential(3),
      settleVelRes: res.npt.res.maxSettleVelResNmPs.toExponential(3),
      nsPerDay: Number(nptNsPerDay.toFixed(2)),
    });

    // 3-sigma ensemble gates!
    expect(vrTZ).toBeLessThanOrEqual(3.0);
    expect(vrEZ).toBeLessThanOrEqual(3.0);
    expect(lgTZ).toBeLessThanOrEqual(3.0);
    expect(lgEZ).toBeLessThanOrEqual(3.0);
    expect(nptTZ).toBeLessThanOrEqual(3.0);
    expect(nptPZ).toBeLessThanOrEqual(3.0);
    expect(nptRhoZ).toBeLessThanOrEqual(3.0);

    // 5,000+ step SETTLE constraint residuals < 1e-6 nm and < 1e-6 nm/ps (including after NPT COM scaling!)
    for (const r of [res.nvtVr.res, res.nvtLg.res, res.npt.res]) {
      expect(r.maxSettlePosErrNm).toBeLessThan(1e-6);
      expect(r.maxSettleVelResNmPs).toBeLessThan(1e-6);
    }
    for (const wd of [res.nvtVr.wd, res.nvtLg.wd, res.npt.wd]) {
      expect(wd.constraintNonconv).toBe(0);
      expect(wd.nanInfDetected).toBe(0);
      expect(wd.cellOverflow).toBe(0);
      expect(wd.nlistOverflow).toBe(0);
    }
  });
});
