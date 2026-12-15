import type {
  BarostatKind,
  CheckpointRawState,
  DoubleFloatSelfTestResult,
  FullStateReadback,
  GpuDiagnosticsBundle,
  InitialSystemPayload,
  MainToWorkerMsg,
  StockhamFftTestResult,
  TelemetrySnapshot,
  ThermostatKind,
  TrajectoryFrameReadback,
  TriclinicMicSelfTestResult,
  WorkerToMainMsg,
} from '@virialmd/wgsl-physics';
import { WebGPUMDEngine } from '@virialmd/wgsl-physics';
import {
  computeSha256Hex,
  decodeCheckpointVmdChk01,
  decodeTrajectoryFrameVmdTrj01,
  encodeCheckpointVmdChk01,
  encodeTrajectoryChunkVmdTrj01,
  initWasmIo,
  parseGromacsBundle,
  parseLammpsBundle,
  parsedSystemToEnginePayload,
  parseTrajectoryHeaderVmdTrj01,
  parseTrajectoryIndexVmdTrj01,
  type ParsedSystemJson,
  type TrajectoryFrameEncodeInput,
} from '@virialmd/wasm-io';
import {
  CloudApiError,
  VirialCloudClient,
  VirialLocalStore,
  type LocalStoreOptions,
} from '@virialmd/web/persistence';

interface SerializedSystemInput {
  nAtoms: number;
  nTypes: number;
  positionsNm: number[];
  velocitiesNmPs: number[];
  massesAmu: number[];
  atomTypes: number[];
  boxLengthsNm: [number, number, number];
  nbPairs: InitialSystemPayload['nbPairs'];
  dtPs: number;
  rSwitchNm: number;
  rcNm: number;
  rSkinNm: number;
}

interface OracleInitBundle {
  meta: {
    system: {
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
  };
  initBase64: string;
}

interface Phase2aBundle {
  meta: {
    spceWater: {
      nMols: number;
      nAtoms: number;
      boxLengthsNm: [number, number, number];
      rcNm: number;
      rSkinNm: number;
      dtPs: number;
      filesGmx: Record<string, string>;
      filesLmp: Record<string, string>;
    };
    solvatedAla: {
      nAtoms: number;
      nWaters: number;
      caIncidentBondedDegree: number;
      boxLengthsNm: [number, number, number];
      rcNm: number;
      rSkinNm: number;
      dtPs: number;
      filesGmxUnconstrained: Record<string, string>;
      filesGmxConstrained: Record<string, string>;
    };
    lammpsLjReduced: {
      nAtoms: number;
      boxLengthsNm: [number, number, number];
      filesLmp: Record<string, string>;
    };
  };
  waterInitBase64: string;
  alaInitBase64: string;
}

function decodeBase64ToFloat64(b64: string): Float64Array {
  const binStr = atob(b64);
  const bytes = new Uint8Array(binStr.length);
  for (let i = 0; i < binStr.length; i++) {
    bytes[i] = binStr.charCodeAt(i);
  }
  return new Float64Array(bytes.buffer);
}

async function fetchOracleInitBundle(): Promise<{
  meta: OracleInitBundle['meta'];
  f64: Float64Array;
}> {
  const res = await fetch('/__oracle/init-bundle.json');
  if (!res.ok) {
    throw new Error(`Failed to fetch oracle init bundle (${res.status})`);
  }
  const bundle = (await res.json()) as OracleInitBundle;
  const f64 = decodeBase64ToFloat64(bundle.initBase64);
  const expectedLen = bundle.meta.system.nAtoms * 6;
  if (f64.length !== expectedLen) {
    throw new Error(`Unexpected oracle f64 length: got ${f64.length}, expected ${expectedLen}`);
  }
  return { meta: bundle.meta, f64 };
}

let cachedPhase2aBundle: Phase2aBundle | null = null;
async function fetchPhase2aBundle(): Promise<Phase2aBundle> {
  if (!cachedPhase2aBundle) {
    const res = await fetch('/__oracle/phase2a-bundle.json');
    if (!res.ok) {
      throw new Error(`Failed to fetch Phase 2a bundle (${res.status})`);
    }
    cachedPhase2aBundle = (await res.json()) as Phase2aBundle;
  }
  return cachedPhase2aBundle;
}

interface Phase2bBundle {
  meta: {
    spme: {
      neutralOrtho: {
        nAtoms: number;
        boxHNm: [number, number, number, number, number, number];
        filesGmx: Record<string, string>;
      };
      netCharged: {
        nAtoms: number;
        boxHNm: [number, number, number, number, number, number];
        filesGmx: Record<string, string>;
      };
      triclinicSpme: {
        nAtoms: number;
        boxHNm: [number, number, number, number, number, number];
        filesGmx: Record<string, string>;
      };
    };
    alaLincs: {
      nAtoms: number;
      boxHNm: [number, number, number, number, number, number];
      filesGmxCommon: Record<string, string>;
      modes: {
        hbonds: { mdpText: string };
        allbonds: { mdpText: string };
      };
    };
    triclinicLj: {
      nAtoms: number;
      boxHNm: [number, number, number, number, number, number];
      filesGmx: Record<string, string>;
    };
    triclinicPrNpt: {
      nAtoms: number;
      boxHNm: [number, number, number, number, number, number];
      filesGmx: Record<string, string>;
    };
  };
  neutralOrthoInitBase64: string;
  netChargedInitBase64: string;
  triclinicSpmeInitBase64: string;
  alaLincsInitBase64: string;
  triclinicLjInitBase64: string;
  triclinicPrInitBase64: string;
}

let cachedPhase2bBundle: Phase2bBundle | null = null;
async function fetchPhase2bBundle(): Promise<Phase2bBundle> {
  if (!cachedPhase2bBundle) {
    const res = await fetch('/__oracle/phase2b-bundle.json');
    if (!res.ok) {
      throw new Error(`Failed to fetch Phase 2b bundle (${res.status})`);
    }
    cachedPhase2bBundle = (await res.json()) as Phase2bBundle;
  }
  return cachedPhase2bBundle;
}

export interface ConstraintResidualReport {
  settleCount: number;
  shakeBondCount: number;
  maxSettlePosErrNm: number;
  maxSettleVelResNmPs: number;
  maxShakePosErrNm: number;
  maxShakeVelResNmPs: number;
}

function mic1d(d: number, L: number): number {
  if (d > 0.5 * L) return d - L;
  if (d < -0.5 * L) return d + L;
  return d;
}

function micVec3Triclinic(
  dx0: number,
  dy0: number,
  dz0: number,
  boxH: [number, number, number, number, number, number],
): [number, number, number] {
  const [lx, ly, lz, xy, xz, yz] = boxH;
  if (Math.abs(xy) <= 1e-12 && Math.abs(xz) <= 1e-12 && Math.abs(yz) <= 1e-12) {
    return [mic1d(dx0, lx), mic1d(dy0, ly), mic1d(dz0, lz)];
  }
  const kz0 = Math.round(dz0 / lz);
  const dz1 = dz0 - kz0 * lz;
  const dy1 = dy0 - kz0 * yz;
  const ky0 = Math.round(dy1 / ly);
  const dy2 = dy1 - ky0 * ly;
  const dx1 = dx0 - ky0 * xy - kz0 * xz;
  const kx0 = Math.round(dx1 / lx);
  const dx2 = dx1 - kx0 * lx;

  let bestR2 = dx2 * dx2 + dy2 * dy2 + dz1 * dz1;
  let bx = dx2, by = dy2, bz = dz1;
  for (let mz = -1; mz <= 1; mz++) {
    const cz = dz1 - mz * lz;
    for (let my = -1; my <= 1; my++) {
      const cy = dy2 - my * ly - mz * yz;
      const cxRaw = dx2 - my * xy - mz * xz;
      const mx = Math.round(cxRaw / lx);
      const cx = cxRaw - mx * lx;
      const r2 = cx * cx + cy * cy + cz * cz;
      if (r2 < bestR2) {
        bestR2 = r2;
        bx = cx;
        by = cy;
        bz = cz;
      }
    }
  }
  return [bx, by, bz];
}

function computeConstraintResiduals(
  parsed: ParsedSystemJson,
  pos: Float64Array,
  vel: Float64Array,
  boxH: [number, number, number, number, number, number],
): ConstraintResidualReport {
  const checkBond = (a: number, b: number, d0: number): [number, number] => {
    const [dx, dy, dz] = micVec3Triclinic(
      pos[3 * a + 0]! - pos[3 * b + 0]!,
      pos[3 * a + 1]! - pos[3 * b + 1]!,
      pos[3 * a + 2]! - pos[3 * b + 2]!,
      boxH,
    );
    const r = Math.hypot(dx, dy, dz);
    const dvx = vel[3 * a + 0]! - vel[3 * b + 0]!;
    const dvy = vel[3 * a + 1]! - vel[3 * b + 1]!;
    const dvz = vel[3 * a + 2]! - vel[3 * b + 2]!;
    const rDotV = Math.abs(dx * dvx + dy * dvy + dz * dvz) / d0;
    return [Math.abs(r - d0), rDotV];
  };

  let maxSettlePosErrNm = 0;
  let maxSettleVelResNmPs = 0;
  for (const s of parsed.settles) {
    for (const [a, b, d0] of [
      [s.o, s.h1, s.d_oh_nm],
      [s.o, s.h2, s.d_oh_nm],
      [s.h1, s.h2, s.d_hh_nm],
    ] as const) {
      const [pe, ve] = checkBond(a, b, d0);
      if (pe > maxSettlePosErrNm) maxSettlePosErrNm = pe;
      if (ve > maxSettleVelResNmPs) maxSettleVelResNmPs = ve;
    }
  }

  let maxShakePosErrNm = 0;
  let maxShakeVelResNmPs = 0;
  for (const cb of parsed.shake_cluster_bonds) {
    const [pe, ve] = checkBond(cb.i, cb.j, cb.d0_nm);
    if (pe > maxShakePosErrNm) maxShakePosErrNm = pe;
    if (ve > maxShakeVelResNmPs) maxShakeVelResNmPs = ve;
  }

  return {
    settleCount: parsed.settles.length,
    shakeBondCount: parsed.shake_cluster_bonds.length,
    maxSettlePosErrNm,
    maxSettleVelResNmPs,
    maxShakePosErrNm,
    maxShakeVelResNmPs,
  };
}

class WorkerHarnessClient {
  private worker: Worker | null = null;
  private canvas: HTMLCanvasElement | null = null;
  private lastParsed: ParsedSystemJson | null = null;

  private ensureWorker(): Worker {
    if (!this.worker) {
      throw new Error('Worker not initialized. Call init() first.');
    }
    return this.worker;
  }

  private sendAndWait<T extends WorkerToMainMsg['type']>(
    msg: MainToWorkerMsg,
    expectedType: T,
    transfer?: Transferable[],
  ): Promise<Extract<WorkerToMainMsg, { type: T }>> {
    const worker = this.ensureWorker();
    return new Promise((resolve, reject) => {
      const onMsg = (ev: MessageEvent<WorkerToMainMsg>) => {
        const data = ev.data;
        if (data.type === 'ERROR') {
          worker.removeEventListener('message', onMsg);
          worker.removeEventListener('error', onErr);
          reject(new Error(`Worker ERROR [${data.code}]: ${data.message}`));
          return;
        }
        if (data.type === expectedType) {
          worker.removeEventListener('message', onMsg);
          worker.removeEventListener('error', onErr);
          resolve(data as Extract<WorkerToMainMsg, { type: T }>);
        }
      };
      const onErr = (err: ErrorEvent) => {
        worker.removeEventListener('message', onMsg);
        worker.removeEventListener('error', onErr);
        reject(new Error(`Worker uncaught error: ${err.message}`));
      };
      worker.addEventListener('message', onMsg);
      worker.addEventListener('error', onErr);
      if (transfer && transfer.length > 0) {
        worker.postMessage(msg, transfer);
      } else {
        worker.postMessage(msg);
      }
    });
  }

  async initWasm(): Promise<void> {
    await initWasmIo();
  }

  async parseGromacsViaWasm(
    files: Record<string, string>,
    groFile: string,
    topFile: string,
    mdpFile?: string,
    defines?: string[],
  ): Promise<ParsedSystemJson> {
    await initWasmIo();
    return parseGromacsBundle(files, groFile, topFile, mdpFile, defines);
  }

  async parseLammpsViaWasm(
    files: Record<string, string>,
    inFile: string,
    dataFile?: string,
  ): Promise<ParsedSystemJson> {
    await initWasmIo();
    return parseLammpsBundle(files, inFile, dataFile);
  }

  async init(preferFallback = false): Promise<GpuDiagnosticsBundle> {
    this.destroy();

    const oldCanvas = document.getElementById('viewport');
    const canvas = document.createElement('canvas');
    canvas.id = 'viewport';
    canvas.width = 320;
    canvas.height = 240;
    if (oldCanvas && oldCanvas.parentNode) {
      oldCanvas.parentNode.replaceChild(canvas, oldCanvas);
    } else {
      document.body.prepend(canvas);
    }
    this.canvas = canvas;

    const offscreen = canvas.transferControlToOffscreen();
    this.worker = new Worker(
      new URL('../../../packages/wgsl-physics/src/runtime/compute-worker.ts', import.meta.url),
      { type: 'module' },
    );

    const res = await this.sendAndWait(
      {
        type: 'INIT',
        canvas: offscreen,
        preferFallback,
        width: 320,
        height: 240,
        dpr: 1,
      },
      'READY',
      [offscreen],
    );
    const statusEl = document.getElementById('status');
    if (statusEl) {
      statusEl.textContent = `Ready (${res.diagnostics.adapter.vendor}/${res.diagnostics.adapter.architecture})`;
    }
    return res.diagnostics;
  }

  async loadSystem(input: SerializedSystemInput): Promise<TelemetrySnapshot> {
    const payload: InitialSystemPayload = {
      nAtoms: input.nAtoms,
      nTypes: input.nTypes,
      positionsNm: Float64Array.from(input.positionsNm),
      velocitiesNmPs: Float64Array.from(input.velocitiesNmPs),
      massesAmu: Float64Array.from(input.massesAmu),
      atomTypes: Uint32Array.from(input.atomTypes),
      boxLengthsNm: input.boxLengthsNm,
      nbPairs: input.nbPairs,
      dtPs: input.dtPs,
      rSwitchNm: input.rSwitchNm,
      rcNm: input.rcNm,
      rSkinNm: input.rSkinNm,
    };
    const res = await this.sendAndWait({ type: 'LOAD_SYSTEM', payload }, 'SYSTEM_LOADED');
    return res.telemetry;
  }

  async loadOracleArgon(overrides?: {
    thermostat?: ThermostatKind;
    barostat?: BarostatKind;
    prAnisotropic?: boolean;
    targetTempK?: number;
    tauTPs?: number;
    targetPressBar?: number;
    tauPPs?: number;
    compressibilityBarInv?: number;
    prngSeed?: [number, number];
  }): Promise<{ meta: unknown; telemetry: TelemetrySnapshot }> {
    const { meta, f64 } = await fetchOracleInitBundle();
    const n = meta.system.nAtoms;
    const positionsNm = f64.slice(0, 3 * n);
    const velocitiesNmPs = f64.slice(3 * n, 6 * n);
    const massesAmu = new Float64Array(n).fill(meta.system.massAmu);
    const atomTypes = new Uint32Array(n);

    const payload: InitialSystemPayload = {
      nAtoms: n,
      nTypes: 1,
      positionsNm,
      velocitiesNmPs,
      massesAmu,
      atomTypes,
      boxLengthsNm: meta.system.boxLengthsNm,
      nbPairs: [
        {
          typeI: 0,
          typeJ: 0,
          sigmaNm: meta.system.sigmaNm,
          epsilonKjMol: meta.system.epsilonKjMol,
        },
      ],
      dtPs: meta.system.dtPs,
      rSwitchNm: meta.system.rSwitchNm,
      rcNm: meta.system.rcNm,
      rSkinNm: meta.system.rSkinNm,
      ...(overrides ?? {}),
    };
    const res = await this.sendAndWait({ type: 'LOAD_SYSTEM', payload }, 'SYSTEM_LOADED');
    return { meta, telemetry: res.telemetry };
  }

  async loadPhase2aWater(options: {
    source: 'gmx' | 'lmp_cut' | 'lmp_dsf';
    thermostat?: ThermostatKind;
    barostat?: BarostatKind;
    targetTempK?: number;
    tauTPs?: number;
    targetPressBar?: number;
    tauPPs?: number;
    compressibilityBarInv?: number;
    prngSeed?: [number, number];
  }): Promise<{ parsedSummary: { nAtoms: number; nSettles: number; nDof: number }; telemetry: TelemetrySnapshot }> {
    await initWasmIo();
    const bundle = await fetchPhase2aBundle();
    const w = bundle.meta.spceWater;
    const f64 = decodeBase64ToFloat64(bundle.waterInitBase64);
    const n = w.nAtoms;
    const x0 = f64.slice(0, 3 * n);
    const v0 = f64.slice(3 * n, 6 * n);

    let parsed: ParsedSystemJson;
    if (options.source === 'gmx') {
      parsed = parseGromacsBundle(w.filesGmx, 'init.gro', 'topol.top', 'run.mdp');
    } else if (options.source === 'lmp_cut') {
      parsed = parseLammpsBundle(w.filesLmp, 'lmp_cut.in', 'water.data');
    } else {
      parsed = parseLammpsBundle(w.filesLmp, 'lmp_dsf.in', 'water.data');
    }
    this.lastParsed = parsed;

    const payload = parsedSystemToEnginePayload(parsed, {
      positionsNm: x0,
      velocitiesNmPs: v0,
      boxLengthsNm: w.boxLengthsNm,
    });
    if (options.thermostat !== undefined) payload.thermostat = options.thermostat;
    if (options.barostat !== undefined) payload.barostat = options.barostat;
    if (options.targetTempK !== undefined) payload.targetTempK = options.targetTempK;
    if (options.tauTPs !== undefined) payload.tauTPs = options.tauTPs;
    if (options.targetPressBar !== undefined) payload.targetPressBar = options.targetPressBar;
    if (options.tauPPs !== undefined) payload.tauPPs = options.tauPPs;
    if (options.compressibilityBarInv !== undefined) payload.compressibilityBarInv = options.compressibilityBarInv;
    if (options.prngSeed !== undefined) payload.prngSeed = options.prngSeed;

    const res = await this.sendAndWait({ type: 'LOAD_SYSTEM', payload }, 'SYSTEM_LOADED');
    return {
      parsedSummary: { nAtoms: parsed.n_atoms, nSettles: parsed.settles.length, nDof: parsed.n_dof },
      telemetry: res.telemetry,
    };
  }

  async loadPhase2aAla(options: {
    constrained: boolean;
    thermostat?: ThermostatKind;
    barostat?: BarostatKind;
    targetTempK?: number;
    tauTPs?: number;
    targetPressBar?: number;
    tauPPs?: number;
    prngSeed?: [number, number];
  }): Promise<{
    parsedSummary: {
      nAtoms: number;
      nBonds: number;
      nAngles: number;
      nPropDih: number;
      nImpDih: number;
      nPairs14: number;
      nSettles: number;
      nShakeClusters: number;
      nShakeBonds: number;
      nDof: number;
      maxAtomBondedIncident: number;
    };
    telemetry: TelemetrySnapshot;
  }> {
    await initWasmIo();
    const bundle = await fetchPhase2aBundle();
    const a = bundle.meta.solvatedAla;
    const f64 = decodeBase64ToFloat64(bundle.alaInitBase64);
    const n = a.nAtoms;
    const x0 = f64.slice(0, 3 * n);
    const v0 = f64.slice(3 * n, 6 * n);

    const files = options.constrained ? a.filesGmxConstrained : a.filesGmxUnconstrained;
    const parsed = parseGromacsBundle(files, 'init.gro', 'topol.top', 'run.mdp');
    this.lastParsed = parsed;

    // Verify max incident bonded count across all CSR tables (must exceed 32 on CA!)
    let maxAtomBondedIncident = 0;
    for (let i = 0; i < parsed.n_atoms; i++) {
      const deg =
        (parsed.bonds_csr.offsets[i + 1]! - parsed.bonds_csr.offsets[i]!) +
        (parsed.angles_csr.offsets[i + 1]! - parsed.angles_csr.offsets[i]!) +
        (parsed.dihedrals_proper_csr.offsets[i + 1]! - parsed.dihedrals_proper_csr.offsets[i]!) +
        (parsed.dihedrals_improper_csr.offsets[i + 1]! - parsed.dihedrals_improper_csr.offsets[i]!) +
        (parsed.pairs_14_csr.offsets[i + 1]! - parsed.pairs_14_csr.offsets[i]!);
      if (deg > maxAtomBondedIncident) maxAtomBondedIncident = deg;
    }

    const payload = parsedSystemToEnginePayload(parsed, {
      positionsNm: x0,
      velocitiesNmPs: v0,
      boxLengthsNm: a.boxLengthsNm,
    });
    if (options.thermostat !== undefined) payload.thermostat = options.thermostat;
    if (options.barostat !== undefined) payload.barostat = options.barostat;
    if (options.targetTempK !== undefined) payload.targetTempK = options.targetTempK;
    if (options.tauTPs !== undefined) payload.tauTPs = options.tauTPs;
    if (options.targetPressBar !== undefined) payload.targetPressBar = options.targetPressBar;
    if (options.tauPPs !== undefined) payload.tauPPs = options.tauPPs;
    if (options.prngSeed !== undefined) payload.prngSeed = options.prngSeed;

    const res = await this.sendAndWait({ type: 'LOAD_SYSTEM', payload }, 'SYSTEM_LOADED');
    return {
      parsedSummary: {
        nAtoms: parsed.n_atoms,
        nBonds: parsed.bonds.length,
        nAngles: parsed.angles.length,
        nPropDih: parsed.dihedrals_proper.length,
        nImpDih: parsed.dihedrals_improper.length,
        nPairs14: parsed.pairs_14.length,
        nSettles: parsed.settles.length,
        nShakeClusters: Math.max(0, parsed.shake_cluster_offsets.length - 1),
        nShakeBonds: parsed.shake_cluster_bonds.length,
        nDof: parsed.n_dof,
        maxAtomBondedIncident,
      },
      telemetry: res.telemetry,
    };
  }

  async loadPhase2aLammpsLj(): Promise<{ parsed: ParsedSystemJson; telemetry: TelemetrySnapshot }> {
    await initWasmIo();
    const bundle = await fetchPhase2aBundle();
    const lj = bundle.meta.lammpsLjReduced;
    const parsed = parseLammpsBundle(lj.filesLmp, 'lj.in', 'lj.data');
    this.lastParsed = parsed;
    const payload = parsedSystemToEnginePayload(parsed);
    const res = await this.sendAndWait({ type: 'LOAD_SYSTEM', payload }, 'SYSTEM_LOADED');
    return { parsed, telemetry: res.telemetry };
  }

  async measureConstraintResiduals(): Promise<ConstraintResidualReport> {
    if (!this.lastParsed) {
      throw new Error('No parsed system active for constraint residual check.');
    }
    const st = await this.readbackState();
    return computeConstraintResiduals(
      this.lastParsed,
      st.positionsNm,
      st.velocitiesNmPs,
      st.telemetry.boxHNm,
    );
  }

  async loadPhase2bSystem(
    key:
      | 'neutralOrtho'
      | 'neutralOrthoShift'
      | 'netCharged'
      | 'triclinicSpme'
      | 'alaLincsHbonds'
      | 'alaLincsAllbonds'
      | 'triclinicLj'
      | 'triclinicPrNpt',
    overrides?: {
      pmeGrid?: [number, number, number];
      thermostat?: ThermostatKind;
      barostat?: BarostatKind;
      prAnisotropic?: boolean;
      targetTempK?: number;
      tauTPs?: number;
      targetPressBar?: number;
      tauPPs?: number;
      prngSeed?: [number, number];
    },
  ): Promise<{
    parsedSummary: {
      nAtoms: number;
      nSettles: number;
      nShakeClusters: number;
      nShakeBonds: number;
      nDof: number;
      boxHNm: [number, number, number, number, number, number];
      constraintAlgorithm: string;
    };
    telemetry: TelemetrySnapshot;
  }> {
    await initWasmIo();
    const bundle = await fetchPhase2bBundle();

    let files: Record<string, string>;
    let mdpName = 'run.mdp';
    let b64: string;
    let nAtoms: number;
    let boxHNm: [number, number, number, number, number, number];

    if (key === 'neutralOrtho' || key === 'neutralOrthoShift') {
      const s = bundle.meta.spme.neutralOrtho;
      files = s.filesGmx;
      mdpName = key === 'neutralOrthoShift' ? 'run_shift.mdp' : 'run.mdp';
      b64 = bundle.neutralOrthoInitBase64;
      nAtoms = s.nAtoms;
      boxHNm = s.boxHNm;
    } else if (key === 'netCharged') {
      const s = bundle.meta.spme.netCharged;
      files = s.filesGmx;
      b64 = bundle.netChargedInitBase64;
      nAtoms = s.nAtoms;
      boxHNm = s.boxHNm;
    } else if (key === 'triclinicSpme') {
      const s = bundle.meta.spme.triclinicSpme;
      files = s.filesGmx;
      b64 = bundle.triclinicSpmeInitBase64;
      nAtoms = s.nAtoms;
      boxHNm = s.boxHNm;
    } else if (key === 'alaLincsHbonds' || key === 'alaLincsAllbonds') {
      const s = bundle.meta.alaLincs;
      const modeMdp = key === 'alaLincsHbonds' ? s.modes.hbonds.mdpText : s.modes.allbonds.mdpText;
      files = { ...s.filesGmxCommon, 'run.mdp': modeMdp };
      b64 = bundle.alaLincsInitBase64;
      nAtoms = s.nAtoms;
      boxHNm = s.boxHNm;
    } else if (key === 'triclinicLj') {
      const s = bundle.meta.triclinicLj;
      files = s.filesGmx;
      b64 = bundle.triclinicLjInitBase64;
      nAtoms = s.nAtoms;
      boxHNm = s.boxHNm;
    } else {
      const s = bundle.meta.triclinicPrNpt;
      files = s.filesGmx;
      b64 = bundle.triclinicPrInitBase64;
      nAtoms = s.nAtoms;
      boxHNm = s.boxHNm;
    }

    const parsed = parseGromacsBundle(files, 'init.gro', 'topol.top', mdpName);
    this.lastParsed = parsed;

    const f64 = decodeBase64ToFloat64(b64);
    const x0 = f64.slice(0, 3 * nAtoms);
    const v0 = f64.slice(3 * nAtoms, 6 * nAtoms);

    const payload = parsedSystemToEnginePayload(parsed, {
      positionsNm: x0,
      velocitiesNmPs: v0,
      boxHNm,
    });
    if (overrides?.pmeGrid !== undefined) payload.pmeGrid = overrides.pmeGrid;
    if (overrides?.thermostat !== undefined) payload.thermostat = overrides.thermostat;
    if (overrides?.barostat !== undefined) payload.barostat = overrides.barostat;
    if (overrides?.prAnisotropic !== undefined) payload.prAnisotropic = overrides.prAnisotropic;
    if (overrides?.targetTempK !== undefined) payload.targetTempK = overrides.targetTempK;
    if (overrides?.tauTPs !== undefined) payload.tauTPs = overrides.tauTPs;
    if (overrides?.targetPressBar !== undefined) {
      payload.targetPressBar = overrides.targetPressBar;
      payload.targetPressTensorBar = [
        overrides.targetPressBar,
        overrides.targetPressBar,
        overrides.targetPressBar,
        0,
        0,
        0,
      ];
    }
    if (overrides?.tauPPs !== undefined) payload.tauPPs = overrides.tauPPs;
    if (overrides?.prngSeed !== undefined) payload.prngSeed = overrides.prngSeed;

    const res = await this.sendAndWait({ type: 'LOAD_SYSTEM', payload }, 'SYSTEM_LOADED');
    return {
      parsedSummary: {
        nAtoms: parsed.n_atoms,
        nSettles: parsed.settles.length,
        nShakeClusters: Math.max(0, parsed.shake_cluster_offsets.length - 1),
        nShakeBonds: parsed.shake_cluster_bonds.length,
        nDof: parsed.n_dof,
        boxHNm: parsed.box_h_nm,
        constraintAlgorithm: parsed.params.constraint_algorithm,
      },
      telemetry: res.telemetry,
    };
  }

  async runFftSelfTest(): Promise<StockhamFftTestResult> {
    const res = await this.sendAndWait({ type: 'RUN_FFT_SELFTEST' }, 'FFT_SELFTEST_RESULT');
    return res.result;
  }

  async runTriclinicMicSelfTest(): Promise<TriclinicMicSelfTestResult> {
    const res = await this.sendAndWait(
      { type: 'RUN_TRICLINIC_MIC_SELFTEST' },
      'TRICLINIC_MIC_SELFTEST_RESULT',
    );
    return res.result;
  }

  async testPmeFixedOverflowWatchdog(): Promise<TelemetrySnapshot['watchdog']> {
    // Peak 3D cubic B-spline weight is (2/3)^3 = 8/27 (~0.2963).
    // Placing two +300e charges at the exact same grid node deposits ~88.9e each (individually < 128e),
    // whose atomicAdd sum (~177.8e) exceeds i32 2^24 headroom (+/-128e) and triggers diag.pme_fixed_overflow!
    const payload: InitialSystemPayload = {
      nAtoms: 4,
      nTypes: 1,
      positionsNm: Float64Array.from([
        0.6, 0.6, 0.6,
        0.6, 0.6, 0.6001,
        1.8, 1.8, 1.8,
        1.8, 1.8, 1.8001,
      ]),
      velocitiesNmPs: new Float64Array(12),
      massesAmu: Float64Array.from([23.0, 23.0, 35.0, 35.0]),
      chargesE: Float64Array.from([300.0, 300.0, -300.0, -300.0]),
      atomTypes: Uint32Array.from([0, 0, 0, 0]),
      boxLengthsNm: [2.4, 2.4, 2.4],
      nbPairs: [{ typeI: 0, typeJ: 0, sigmaNm: 0.3, epsilonKjMol: 0.1 }],
      dtPs: 0.001,
      rSwitchNm: 0.9,
      rcNm: 0.9,
      rSkinNm: 0.15,
      vdwModifier: 'potential_shift',
      coulombType: 'pme',
      pmeGrid: [16, 16, 16],
      ewaldRtol: 1e-5,
    };
    const res = await this.sendAndWait({ type: 'LOAD_SYSTEM', payload }, 'SYSTEM_LOADED');
    return res.telemetry.watchdog;
  }

  async readbackState(): Promise<FullStateReadback> {
    const res = await this.sendAndWait({ type: 'READBACK_STATE' }, 'STATE_READBACK');
    return res.state;
  }

  async captureCheckpointRaw(): Promise<{ raw: CheckpointRawState; telemetry: TelemetrySnapshot }> {
    const res = await this.sendAndWait({ type: 'CAPTURE_CHECKPOINT_RAW' }, 'CHECKPOINT_RAW_READY');
    return { raw: res.raw, telemetry: res.telemetry };
  }

  async captureCheckpointVmdChk01(): Promise<{
    bytes: Uint8Array;
    sha256Hex: string;
    raw: CheckpointRawState;
    telemetry: TelemetrySnapshot;
  }> {
    await initWasmIo();
    const { raw, telemetry } = await this.captureCheckpointRaw();
    const encoded = encodeCheckpointVmdChk01(raw);
    return { bytes: encoded.bytes, sha256Hex: encoded.sha256Hex, raw, telemetry };
  }

  async restoreCheckpointVmdChk01(bytes: Uint8Array): Promise<{
    sha256Hex: string;
    raw: CheckpointRawState;
    telemetry: TelemetrySnapshot;
    state: FullStateReadback;
  }> {
    await initWasmIo();
    // Strict SHA-256 verification BEFORE uploading any buffer to GPU!
    const decoded = decodeCheckpointVmdChk01(bytes);
    const res = await this.sendAndWait(
      { type: 'RESTORE_CHECKPOINT_RAW', raw: decoded.raw },
      'CHECKPOINT_RESTORED',
    );
    return {
      sha256Hex: decoded.sha256Hex,
      raw: decoded.raw,
      telemetry: res.telemetry,
      state: res.state,
    };
  }

  async decodeCheckpointOnly(bytes: Uint8Array): Promise<{ sha256Hex: string; raw: CheckpointRawState }> {
    await initWasmIo();
    return decodeCheckpointVmdChk01(bytes);
  }

  async sha256Hex(bytes: Uint8Array): Promise<string> {
    await initWasmIo();
    return computeSha256Hex(bytes);
  }

  async captureTrajectoryFrame(): Promise<TrajectoryFrameReadback> {
    const res = await this.sendAndWait({ type: 'CAPTURE_TRAJECTORY_FRAME' }, 'TRAJECTORY_FRAME_READY');
    return res.frame;
  }

  async encodeTrajectoryChunk(
    nAtoms: number,
    frames: readonly TrajectoryFrameEncodeInput[],
    precisionNm = 0.001,
  ) {
    await initWasmIo();
    return encodeTrajectoryChunkVmdTrj01(nAtoms, frames, precisionNm);
  }

  async parseTrajectoryHeader(headerBytes: Uint8Array) {
    await initWasmIo();
    return parseTrajectoryHeaderVmdTrj01(headerBytes);
  }

  async parseTrajectoryIndex(indexBytes: Uint8Array, frameCount: number) {
    await initWasmIo();
    return parseTrajectoryIndexVmdTrj01(indexBytes, frameCount);
  }

  async decodeTrajectoryFrame(
    frameBytes: Uint8Array,
    nAtoms: number,
    precisionNm: number,
    expectedCrc32?: number,
  ) {
    await initWasmIo();
    return decodeTrajectoryFrameVmdTrj01(frameBytes, nAtoms, precisionNm, expectedCrc32);
  }

  createLocalStore(options?: LocalStoreOptions): VirialLocalStore {
    return new VirialLocalStore(options);
  }

  createCloudClient(basePath = '/api'): VirialCloudClient {
    return new VirialCloudClient(basePath);
  }

  isCloudApiError(err: unknown): err is CloudApiError {
    return err instanceof CloudApiError;
  }

  async runSteps(
    steps: number,
    sampleEvery = 0,
    fixedBatchSize?: number,
  ): Promise<{ state: FullStateReadback; samples: TelemetrySnapshot[]; elapsedMs: number }> {
    const res = await this.sendAndWait(
      { type: 'RUN_STEPS', steps, sampleEvery, fixedBatchSize },
      'RUN_COMPLETE',
    );
    return { state: res.state, samples: res.samples, elapsedMs: res.elapsedMs };
  }

  async runDfSelfTest(): Promise<DoubleFloatSelfTestResult> {
    const res = await this.sendAndWait({ type: 'RUN_DF_SELFTEST' }, 'DF_SELFTEST_RESULT');
    return res.result;
  }

  async getDiagnostics(): Promise<GpuDiagnosticsBundle> {
    const res = await this.sendAndWait({ type: 'REQUEST_DIAGNOSTICS' }, 'DIAGNOSTICS');
    return res.bundle;
  }

  async testNeighborOverflowRecovery(preferFallback = false): Promise<{
    initialCap: number;
    finalCap: number;
    nlistEntries: number;
    ePotAfterRecovery: number;
    watchdogAfterRecovery: TelemetrySnapshot['watchdog'];
  }> {
    const { meta, f64 } = await fetchOracleInitBundle();
    const n = meta.system.nAtoms;
    const engine = await WebGPUMDEngine.create({ preferFallback });
    try {
      const tinyCap = 4096;
      const t0 = await engine.loadSystem(
        {
          nAtoms: n,
          nTypes: 1,
          positionsNm: f64.slice(0, 3 * n),
          velocitiesNmPs: f64.slice(3 * n, 6 * n),
          massesAmu: new Float64Array(n).fill(meta.system.massAmu),
          atomTypes: new Uint32Array(n),
          boxLengthsNm: meta.system.boxLengthsNm,
          nbPairs: [
            {
              typeI: 0,
              typeJ: 0,
              sigmaNm: meta.system.sigmaNm,
              epsilonKjMol: meta.system.epsilonKjMol,
            },
          ],
          dtPs: meta.system.dtPs,
          rSwitchNm: meta.system.rSwitchNm,
          rcNm: meta.system.rcNm,
          rSkinNm: meta.system.rSkinNm,
        },
        tinyCap,
      );
      const diag = engine.getDiagnostics();
      return {
        initialCap: tinyCap,
        finalCap: diag.simulation.nlistCapacity,
        nlistEntries: t0.nlistEntries,
        ePotAfterRecovery: t0.ePotKjMol,
        watchdogAfterRecovery: t0.watchdog,
      };
    } finally {
      engine.destroy();
    }
  }

  destroy(): void {
    if (this.worker) {
      this.worker.postMessage({ type: 'DESTROY' } satisfies MainToWorkerMsg);
      this.worker.terminate();
      this.worker = null;
    }
    this.canvas = null;
  }
}

declare global {
  interface Window {
    __virialmd: WorkerHarnessClient;
  }
}

window.__virialmd = new WorkerHarnessClient();
