import {
  BARO_MODE_CRESCALE,
  BARO_MODE_NONE,
  BARO_MODE_PR,
  BARO_MODE_SHIFT,
  COULOMB_CONST_KJ_NM_MOL_E2,
  COUL_MODE_CUTOFF,
  COUL_MODE_CUTOFF_SHIFT,
  COUL_MODE_DSF,
  COUL_MODE_NONE,
  COUL_MODE_PME,
  COUL_MODE_REACTION_FIELD,
  COUL_MODE_SHIFT,
  KB_KJ_MOL_K,
  LAMMPS_LJ_REDUCED,
  PRESSURE_FAC_BAR_PER_KJ_MOL_NM3,
  SIM_FLAG_COMM_LINEAR,
  SIM_FLAG_COUL_SHIFT,
  SIM_FLAG_LJ_FORCE_SHIFT,
  SIM_FLAG_LJ_FORCE_SWITCH,
  SIM_FLAG_LJ_POTENTIAL_SHIFT,
  SIM_FLAG_PR_ANISO,
  SIM_FLAG_REDUCED_LJ,
  SIM_FLAG_TRICLINIC,
  THERMO_MODE_LANGEVIN,
  THERMO_MODE_NONE,
  THERMO_MODE_SHIFT,
  THERMO_MODE_VRESCALE,
  combineDFToF64,
  computeBoxGeometry,
  computeDsfCoeffs,
  computeEwaldBeta,
  computeForceSwitchCoeffs,
  computePmeBsplineModSq,
  computeReactionFieldCoeffs,
  erfcF64,
  isPow2Grid,
  nextPow2Grid,
  splitF64ToDF,
} from '../constants.ts';
import commonTypesWgsl from '../shaders/common_types.wgsl?raw';
import dfMathWgsl from '../shaders/df_math.wgsl?raw';
import erfcMathWgsl from '../shaders/erfc_math.wgsl?raw';
import philoxWgsl from '../shaders/philox.wgsl?raw';
import snapshotRefWgsl from '../shaders/snapshot_ref.wgsl?raw';
import cellCountWgsl from '../shaders/cell_count.wgsl?raw';
import cellScatterSortWgsl from '../shaders/cell_scatter_sort.wgsl?raw';
import prefixSumWgsl from '../shaders/prefix_sum.wgsl?raw';
import nlistCountWgsl from '../shaders/nlist_count.wgsl?raw';
import nlistFillSortWgsl from '../shaders/nlist_fill_sort.wgsl?raw';
import forceNbWgsl from '../shaders/force_nb.wgsl?raw';
import forceExclCoulWgsl from '../shaders/force_excl_coul.wgsl?raw';
import forceBondsWgsl from '../shaders/force_bonds.wgsl?raw';
import forceAnglesWgsl from '../shaders/force_angles.wgsl?raw';
import forceDihedralsProperWgsl from '../shaders/force_dihedrals_proper.wgsl?raw';
import forceDihedralsImproperWgsl from '../shaders/force_dihedrals_improper.wgsl?raw';
import forcePairs14Wgsl from '../shaders/force_pairs14.wgsl?raw';
import constraintsSettleWgsl from '../shaders/constraints_settle.wgsl?raw';
import constraintsShakeWgsl from '../shaders/constraints_shake.wgsl?raw';
import constraintsLincsWgsl from '../shaders/constraints_lincs.wgsl?raw';
import stockhamFftWgsl from '../shaders/stockham_fft.wgsl?raw';
import pmeSpmeWgsl from '../shaders/pme_spme.wgsl?raw';
import baroPrWgsl from '../shaders/baro_pr.wgsl?raw';
import ensembleCtrlWgsl from '../shaders/ensemble_ctrl.wgsl?raw';
import integrateVvWgsl from '../shaders/integrate_vv.wgsl?raw';
import reduceCtrlWgsl from '../shaders/reduce_ctrl.wgsl?raw';
import { runDoubleFloatSelfTest } from './df-selftest.ts';
import { buildFftAxisCfgU32 } from './fft-selftest.ts';
import type {
  AdapterInfoSummary,
  AtomTermCsrPayload,
  CheckpointRawState,
  DoubleFloatSelfTestResult,
  EnergyBreakdown,
  FullStateReadback,
  GpuDiagnosticsBundle,
  InitialSystemPayload,
  TelemetrySnapshot,
  TrajectoryFrameReadback,
  VirialHistorySample,
  WatchdogFlags,
} from '../types.ts';

const SIM_UNIFORMS_BYTES = 160;
const SIM_STATE_BYTES = 528;
const EXT_STATE_BYTES = 224;
const DIAG_BYTES = 64;
const INDIRECT_ARGS_BYTES = 112; // 7 * vec4<u32>
const REDUCE_PARTIAL_BYTES = 80; // 10 * vec2<f32>
const SCAN_PARAMS_BYTES = 16;
const REDUCE_CFG_BYTES = 16;
const PME_UNIFORMS_BYTES = 64;
const FFT_AXIS_CFG_BYTES = 48;
const PR_STATE_BYTES = 400;
const LINCS_WORK_SLOT_BYTES = 48;

const F32_U32_SCRATCH_AB = new ArrayBuffer(4);
const F32_SCRATCH_VIEW = new Float32Array(F32_U32_SCRATCH_AB);
const U32_SCRATCH_VIEW = new Uint32Array(F32_U32_SCRATCH_AB);
function f32ToU32Bits(v: number): number {
  F32_SCRATCH_VIEW[0] = v;
  return U32_SCRATCH_VIEW[0]!;
}

function buildLincsMetaArray(
  clusterOffsets: Uint32Array,
  clusterBonds: ReadonlyArray<{ i: number; j: number; d0Nm: number }>,
  massesAmu: Float64Array,
  lincsOrder: number,
  lincsIter: number,
): Uint32Array<ArrayBuffer> {
  const nClusters = clusterBonds.length > 0 ? Math.max(0, clusterOffsets.length - 1) : 0;
  const nBonds = clusterBonds.length;
  if (nClusters === 0 || nBonds === 0) {
    const empty = new Uint32Array(new ArrayBuffer(8 * 4));
    empty[0] = 0;
    empty[1] = 6;
    empty[2] = 6;
    empty[3] = lincsOrder;
    empty[4] = lincsIter;
    return empty;
  }

  const sDiag = new Float64Array(nBonds);
  for (let b = 0; b < nBonds; b++) {
    const cb = clusterBonds[b]!;
    const wi = massesAmu[cb.i]! > 0 ? 1.0 / massesAmu[cb.i]! : 0.0;
    const wj = massesAmu[cb.j]! > 0 ? 1.0 / massesAmu[cb.j]! : 0.0;
    sDiag[b] = wi + wj > 0 ? 1.0 / Math.sqrt(wi + wj) : 0.0;
  }

  const coupleStarts = new Uint32Array(nBonds);
  const coupleEnds = new Uint32Array(nBonds);
  const coupleOthers: number[] = [];
  const coupleCoefs: number[] = [];

  for (let cl = 0; cl < nClusters; cl++) {
    const start = clusterOffsets[cl]!;
    const end = clusterOffsets[cl + 1]!;
    for (let b = start; b < end; b++) {
      coupleStarts[b] = coupleOthers.length;
      const bk = clusterBonds[b]!;
      const sk = sDiag[b]!;
      for (let n = start; n < end; n++) {
        if (n === b) continue;
        const bn = clusterBonds[n]!;
        let sharedAtom = -1;
        let ckn = 0;
        if (bk.i === bn.i) {
          sharedAtom = bk.i;
          ckn = 1;
        } else if (bk.j === bn.j) {
          sharedAtom = bk.j;
          ckn = 1;
        } else if (bk.i === bn.j) {
          sharedAtom = bk.i;
          ckn = -1;
        } else if (bk.j === bn.i) {
          sharedAtom = bk.j;
          ckn = -1;
        }
        if (sharedAtom >= 0) {
          const wShared = massesAmu[sharedAtom]! > 0 ? 1.0 / massesAmu[sharedAtom]! : 0.0;
          const coef = -ckn * wShared * sk * sDiag[n]!;
          coupleOthers.push(n);
          coupleCoefs.push(coef);
        }
      }
      coupleEnds[b] = coupleOthers.length;
    }
  }

  const bondsBase = 5 + nClusters + 1;
  const couplesBase = bondsBase + 8 * nBonds;
  const totalU32 = couplesBase + Math.max(2, 2 * coupleOthers.length);
  const out = new Uint32Array(new ArrayBuffer(totalU32 * 4));
  out[0] = nClusters;
  out[1] = bondsBase;
  out[2] = couplesBase;
  out[3] = Math.max(4, Math.floor(lincsOrder));
  out[4] = Math.max(1, Math.floor(lincsIter));
  for (let cl = 0; cl <= nClusters; cl++) {
    out[5 + cl] = clusterOffsets[cl]!;
  }
  for (let b = 0; b < nBonds; b++) {
    const cb = clusterBonds[b]!;
    const [d0Hi, d0Lo] = splitF64ToDF(cb.d0Nm);
    const bo = bondsBase + 8 * b;
    out[bo + 0] = cb.i;
    out[bo + 1] = cb.j;
    out[bo + 2] = coupleStarts[b]!;
    out[bo + 3] = coupleEnds[b]!;
    out[bo + 4] = f32ToU32Bits(d0Hi);
    out[bo + 5] = f32ToU32Bits(d0Lo);
    out[bo + 6] = f32ToU32Bits(sDiag[b]!);
    out[bo + 7] = 0;
  }
  for (let c = 0; c < coupleOthers.length; c++) {
    const co = couplesBase + 2 * c;
    out[co + 0] = coupleOthers[c]!;
    out[co + 1] = f32ToU32Bits(coupleCoefs[c]!);
  }
  return out;
}

// Indirect dispatch byte offsets in IndirectDispatchArgs (7 * 16 bytes)
const IND_ATOMS_128 = 0;
const IND_CELLS_128 = 16;
const IND_CELLS_64 = 32;
const IND_ATOMS_64 = 48;
const IND_SCAN_CELL = 64;
const IND_SCAN_ATOM = 80;
const IND_SINGLE_WG = 96;

function ceilDiv(a: number, b: number): number {
  return Math.max(1, Math.ceil(a / b));
}

function packCombinedAtomCsr(nAtoms: number, csr?: AtomTermCsrPayload): Uint32Array<ArrayBuffer> {
  const offsets = csr?.offsets ?? new Uint32Array(nAtoms + 1);
  const refs = csr?.packedRefs ?? new Uint32Array(1);
  const out = new Uint32Array(new ArrayBuffer((nAtoms + 1 + Math.max(1, refs.length)) * 4));
  out.set(offsets, 0);
  if (refs.length > 0) {
    out.set(refs, nAtoms + 1);
  }
  return out;
}

interface Pipelines {
  snapshotRef: GPUComputePipeline;
  cellZero: GPUComputePipeline;
  cellCount: GPUComputePipeline;
  cellScatter: GPUComputePipeline;
  cellSort: GPUComputePipeline;
  scanBlocks: GPUComputePipeline;
  scanTop: GPUComputePipeline;
  scanAdd: GPUComputePipeline;
  nlistCount: GPUComputePipeline;
  nlistFill: GPUComputePipeline;
  nlistSort: GPUComputePipeline;
  forceNb: GPUComputePipeline;
  forceExclCoul: GPUComputePipeline;
  forceBonds: GPUComputePipeline;
  forceAngles: GPUComputePipeline;
  forceDihedralsProper: GPUComputePipeline;
  forceDihedralsImproper: GPUComputePipeline;
  forcePairs14: GPUComputePipeline;
  settlePos: GPUComputePipeline;
  settleVel: GPUComputePipeline;
  shakePos: GPUComputePipeline;
  rattleVel: GPUComputePipeline;
  lincsPos: GPUComputePipeline;
  lincsVel: GPUComputePipeline;
  stockhamFft1d: GPUComputePipeline;
  pmeClearGrid: GPUComputePipeline;
  pmeSpreadCharges: GPUComputePipeline;
  pmeGridToComplex: GPUComputePipeline;
  pmeRecipConv: GPUComputePipeline;
  pmeReducePass2: GPUComputePipeline;
  pmeGatherForces: GPUComputePipeline;
  baroPrCtrl: GPUComputePipeline;
  baroPrScaleMols: GPUComputePipeline;
  savePosOld: GPUComputePipeline;
  checkDispPass1: GPUComputePipeline;
  thermoVrescaleCtrl: GPUComputePipeline;
  applyVelScale: GPUComputePipeline;
  langevinOPre: GPUComputePipeline;
  langevinOPost: GPUComputePipeline;
  baroCrescaleCtrl: GPUComputePipeline;
  baroScaleMols: GPUComputePipeline;
  initVelMb: GPUComputePipeline;
  vvStep1: GPUComputePipeline;
  vvStep2: GPUComputePipeline;
  evalKinOnly: GPUComputePipeline;
  forceRebuildSetup: GPUComputePipeline;
  checkRebuildPass2: GPUComputePipeline;
  nlistCheckCap: GPUComputePipeline;
  reduceNbPass2: GPUComputePipeline;
  reduceTermPass2: GPUComputePipeline;
  finalizeStepVirial: GPUComputePipeline;
  reduceKinPass2: GPUComputePipeline;
  reduceKinPass2NoInc: GPUComputePipeline;
}

interface SystemBuffers {
  uniforms: GPUBuffer;
  cellScanParams: GPUBuffer;
  atomScanParams: GPUBuffer;
  pos: GPUBuffer;
  posOld: GPUBuffer;
  velImg: GPUBuffer;
  force: GPUBuffer;
  ref: GPUBuffer;
  nbPairParams: GPUBuffer;
  simState: GPUBuffer;
  extState: GPUBuffer;
  diag: GPUBuffer;
  indirectArgs: GPUBuffer;
  cellCounts: GPUBuffer;
  cellCursor: GPUBuffer;
  cellCsr: GPUBuffer;
  exclCsr: GPUBuffer;
  scanBlockSums: GPUBuffer;
  nlistCounts: GPUBuffer;
  nlistOffsets: GPUBuffer;
  nlistIndices: GPUBuffer;
  reduceScratch: GPUBuffer;
  // Phase 2a bonded, constraint, and molecule COM buffers
  bondsCsr: GPUBuffer;
  bondsData: GPUBuffer;
  anglesCsr: GPUBuffer;
  anglesData: GPUBuffer;
  propDihCsr: GPUBuffer;
  propDihData: GPUBuffer;
  impDihCsr: GPUBuffer;
  impDihData: GPUBuffer;
  pairs14Csr: GPUBuffer;
  pairs14Data: GPUBuffer;
  settleData: GPUBuffer;
  shakeOffsets: GPUBuffer;
  shakeBonds: GPUBuffer;
  molCsr: GPUBuffer;
  // Phase 2b SPME, LINCS & Parrinello-Rahman buffers
  pmeUniforms: GPUBuffer;
  pmeBmod: GPUBuffer;
  pmeGridI32: GPUBuffer;
  fftBuf: GPUBuffer;
  fftCfgFwdX: GPUBuffer;
  fftCfgFwdY: GPUBuffer;
  fftCfgFwdZ: GPUBuffer;
  fftCfgBwdZ: GPUBuffer;
  fftCfgBwdY: GPUBuffer;
  fftCfgBwdX: GPUBuffer;
  lincsMeta: GPUBuffer;
  lincsWork: GPUBuffer;
  prState: GPUBuffer;
  // Pre-populated 16-byte ReduceTermCfg uniforms (0 per-step CPU writes)
  redCfgExcl: GPUBuffer;
  redCfgBond: GPUBuffer;
  redCfgAngle: GPUBuffer;
  redCfgProp: GPUBuffer;
  redCfgImp: GPUBuffer;
  redCfgPairs14: GPUBuffer;
  redCfgCposSettle: GPUBuffer;
  redCfgCposShake: GPUBuffer;
  redCfgCvelSettle: GPUBuffer;
  redCfgCvelShake: GPUBuffer;
  // Reusable staging buffers for compact telemetry/watchdog readbacks
  simStateRead: GPUBuffer;
  extStateRead: GPUBuffer;
  diagRead: GPUBuffer;
}

interface SystemBindGroups {
  snapshotRef: GPUBindGroup;
  cellZero: GPUBindGroup;
  cellCount: GPUBindGroup;
  cellScanBlocks: GPUBindGroup;
  cellScanTop: GPUBindGroup;
  cellScanAdd: GPUBindGroup;
  cellScatter: GPUBindGroup;
  cellSort: GPUBindGroup;
  nlistCount: GPUBindGroup;
  nlistScanBlocks: GPUBindGroup;
  nlistScanTop: GPUBindGroup;
  nlistScanAdd: GPUBindGroup;
  nlistCheckCap: GPUBindGroup;
  nlistFill: GPUBindGroup;
  nlistSort: GPUBindGroup;
  forceNb: GPUBindGroup;
  forceExclCoul: GPUBindGroup;
  forceBonds: GPUBindGroup;
  forceAngles: GPUBindGroup;
  forceDihedralsProper: GPUBindGroup;
  forceDihedralsImproper: GPUBindGroup;
  forcePairs14: GPUBindGroup;
  settlePos: GPUBindGroup;
  settleVel: GPUBindGroup;
  shakePos: GPUBindGroup;
  rattleVel: GPUBindGroup;
  lincsPos: GPUBindGroup;
  lincsVel: GPUBindGroup;
  pmeClearGrid: GPUBindGroup;
  pmeSpreadCharges: GPUBindGroup;
  pmeGridToComplex: GPUBindGroup;
  pmeRecipConv: GPUBindGroup;
  pmeReducePass2: GPUBindGroup;
  pmeGatherForces: GPUBindGroup;
  fftFwdX: GPUBindGroup;
  fftFwdY: GPUBindGroup;
  fftFwdZ: GPUBindGroup;
  fftBwdZ: GPUBindGroup;
  fftBwdY: GPUBindGroup;
  fftBwdX: GPUBindGroup;
  baroPrCtrl: GPUBindGroup;
  baroPrScaleMols: GPUBindGroup;
  savePosOld: GPUBindGroup;
  checkDispPass1: GPUBindGroup;
  thermoVrescaleCtrl: GPUBindGroup;
  applyVelScale: GPUBindGroup;
  langevinOPre: GPUBindGroup;
  langevinOPost: GPUBindGroup;
  baroCrescaleCtrl: GPUBindGroup;
  baroScaleMols: GPUBindGroup;
  initVelMb: GPUBindGroup;
  vvStep1: GPUBindGroup;
  vvStep2: GPUBindGroup;
  evalKinOnly: GPUBindGroup;
  forceRebuildSetup: GPUBindGroup;
  checkRebuildPass2: GPUBindGroup;
  reduceNbPass2: GPUBindGroup;
  reduceExclPass2: GPUBindGroup;
  reduceBondPass2: GPUBindGroup;
  reduceAnglePass2: GPUBindGroup;
  reducePropPass2: GPUBindGroup;
  reduceImpPass2: GPUBindGroup;
  reducePairs14Pass2: GPUBindGroup;
  reduceCposSettlePass2: GPUBindGroup;
  reduceCposShakePass2: GPUBindGroup;
  reduceCvelSettlePass2: GPUBindGroup;
  reduceCvelShakePass2: GPUBindGroup;
  finalizeStepVirial: GPUBindGroup;
  reduceKinPass2: GPUBindGroup;
  reduceKinPass2NoInc: GPUBindGroup;
}

export class WebGPUMDEngine {
  readonly device: GPUDevice;
  readonly adapterInfo: AdapterInfoSummary;
  readonly dfSelfTest: DoubleFloatSelfTestResult;
  private readonly pipelines: Pipelines;
  private canvasCtx: GPUCanvasContext | null = null;
  private canvasFormat: GPUTextureFormat = 'bgra8unorm';

  private buffers: SystemBuffers | null = null;
  private bg: SystemBindGroups | null = null;

  private nAtoms = 0;
  private nCells = 0;
  private dtPs = 0.001;
  private nDof = 0;
  private kbConst = KB_KJ_MOL_K;
  private pressureFac = PRESSURE_FAC_BAR_PER_KJ_MOL_NM3;
  private totalMassAmu = 0;
  private nlistCapacity = 0;
  private currentStep = 0;
  private currentBatchSize = 8;
  private lastTelemetry: TelemetrySnapshot | null = null;
  private simFlags = 0;
  private prngSeed: [number, number] = [0x56495241, 0x4c4d4431];
  private topologyCharges = new Float32Array(0);
  private topologyAtomTypes = new Uint32Array(0);
  private topologyInvMasses = new Float32Array(0);
  private topologyMasses = new Float32Array(0);
  private topologyMolIds = new Int32Array(0);
  private virialHistory: VirialHistorySample[] = [];
  private static readonly MAX_VIRIAL_HISTORY = 64;

  // Active Phase 2a feature counts / modes (0 means pass is skipped with zero overhead)
  private coulMode = COUL_MODE_NONE;
  private thermoMode = THERMO_MODE_NONE;
  private baroMode = BARO_MODE_NONE;
  private nBonds = 0;
  private nAngles = 0;
  private nPropDih = 0;
  private nImpDih = 0;
  private nPairs14 = 0;
  private nSettles = 0;
  private nShakeClusters = 0;
  private nMolGroups = 0;
  private useLincs = false;
  private pmeGrid: [number, number, number] = [4, 4, 4];
  private pmeFftDispatches: Array<{
    bgKey: 'fftFwdX' | 'fftFwdY' | 'fftFwdZ' | 'fftBwdZ' | 'fftBwdY' | 'fftBwdX';
    gx: number;
    gy: number;
  }> = [];

  private constructor(
    device: GPUDevice,
    adapterInfo: AdapterInfoSummary,
    dfSelfTest: DoubleFloatSelfTestResult,
    pipelines: Pipelines,
    canvasCtx: GPUCanvasContext | null,
    canvasFormat: GPUTextureFormat,
  ) {
    this.device = device;
    this.adapterInfo = adapterInfo;
    this.dfSelfTest = dfSelfTest;
    this.pipelines = pipelines;
    this.canvasCtx = canvasCtx;
    this.canvasFormat = canvasFormat;
  }

  static async create(options: {
    canvas?: OffscreenCanvas;
    preferFallback?: boolean;
    onDeviceLost?: (reason: string) => void;
  } = {}): Promise<WebGPUMDEngine> {
    if (typeof navigator === 'undefined' || !navigator.gpu) {
      throw new Error('WebGPU is unavailable in this browser/worker context.');
    }

    let adapter = await navigator.gpu.requestAdapter(
      options.preferFallback
        ? { forceFallbackAdapter: true }
        : { powerPreference: 'high-performance' },
    );
    if (!adapter) {
      adapter = await navigator.gpu.requestAdapter(
        options.preferFallback ? {} : { forceFallbackAdapter: true },
      );
    }
    if (!adapter) {
      throw new Error(
        `Failed to acquire WebGPU adapter (preferFallback=${Boolean(options.preferFallback)}).`,
      );
    }

    const lim = adapter.limits;
    const adapterInfo: AdapterInfoSummary = {
      vendor: adapter.info?.vendor ?? '',
      architecture: adapter.info?.architecture ?? '',
      device: adapter.info?.device ?? '',
      description: adapter.info?.description ?? '',
      isFallbackAdapter: Boolean(adapter.info?.isFallbackAdapter),
      limits: {
        maxStorageBufferBindingSize: lim.maxStorageBufferBindingSize,
        maxBufferSize: lim.maxBufferSize,
        maxStorageBuffersPerShaderStage: lim.maxStorageBuffersPerShaderStage,
        maxComputeWorkgroupStorageSize: lim.maxComputeWorkgroupStorageSize,
        maxComputeInvocationsPerWorkgroup: lim.maxComputeInvocationsPerWorkgroup,
        maxComputeWorkgroupSizeX: lim.maxComputeWorkgroupSizeX,
        maxComputeWorkgroupSizeY: lim.maxComputeWorkgroupSizeY,
        maxComputeWorkgroupSizeZ: lim.maxComputeWorkgroupSizeZ,
        maxComputeWorkgroupsPerDimension: lim.maxComputeWorkgroupsPerDimension,
      },
    };

    const requiredLimits: Record<string, number> = {
      maxStorageBufferBindingSize: Math.min(lim.maxStorageBufferBindingSize, 1024 * 1024 * 1024),
      maxBufferSize: Math.min(lim.maxBufferSize, 1024 * 1024 * 1024),
      maxStorageBuffersPerShaderStage: Math.min(lim.maxStorageBuffersPerShaderStage, 8),
      maxComputeWorkgroupStorageSize: Math.min(lim.maxComputeWorkgroupStorageSize, 16384),
      maxComputeInvocationsPerWorkgroup: Math.min(lim.maxComputeInvocationsPerWorkgroup, 256),
    };

    const device = await adapter.requestDevice({ requiredLimits });
    device.addEventListener('uncapturederror', (ev) => {
      console.error('[WebGPU uncapturederror]', ev.error.message);
    });
    device.lost.then((info) => {
      options.onDeviceLost?.(`${info.reason}: ${info.message}`);
    });

    const dfSelfTest = await runDoubleFloatSelfTest(device);
    if (
      !dfSelfTest.twoSumPassed ||
      !dfSelfTest.twoProdPassed ||
      !dfSelfTest.antisymmetryPassed ||
      !dfSelfTest.cumulativePassed
    ) {
      const failed = dfSelfTest.details
        .filter((d) => !d.passed)
        .map((d) => `${d.name} (got [${d.actualHi}, ${d.actualLo}], exp [${d.expectedHi}, ${d.expectedLo}])`)
        .join('; ');
      throw new Error(
        `Double-float shader contraction self-test FAILED on adapter ${adapterInfo.vendor}/${adapterInfo.architecture}: ${failed}`,
      );
    }

    let canvasCtx: GPUCanvasContext | null = null;
    let canvasFormat: GPUTextureFormat = 'bgra8unorm';
    if (options.canvas) {
      canvasCtx = options.canvas.getContext('webgpu');
      if (canvasCtx) {
        canvasFormat = navigator.gpu.getPreferredCanvasFormat();
        canvasCtx.configure({
          device,
          format: canvasFormat,
          alphaMode: 'opaque',
        });
      }
    }

    const pipelines = await WebGPUMDEngine.compilePipelines(device);
    return new WebGPUMDEngine(device, adapterInfo, dfSelfTest, pipelines, canvasCtx, canvasFormat);
  }

  private static async createModuleChecked(
    device: GPUDevice,
    label: string,
    code: string,
  ): Promise<GPUShaderModule> {
    const mod = device.createShaderModule({ label, code });
    const info = await mod.getCompilationInfo();
    const errs = info.messages.filter((m) => m.type === 'error');
    if (errs.length > 0) {
      throw new Error(
        `WGSL compilation failed in ${label}: ${errs.map((e) => `L${e.lineNum}:${e.linePos} ${e.message}`).join(' | ')}`,
      );
    }
    return mod;
  }

  private static async compilePipelines(device: GPUDevice): Promise<Pipelines> {
    const withMath = (src: string) => `${commonTypesWgsl}\n${dfMathWgsl}\n${src}`;
    const withErfc = (src: string) => `${commonTypesWgsl}\n${dfMathWgsl}\n${erfcMathWgsl}\n${src}`;
    const withPhilox = (src: string) => `${commonTypesWgsl}\n${dfMathWgsl}\n${philoxWgsl}\n${src}`;

    const [
      modSnap,
      modCellCount,
      modCellScatter,
      modScan,
      modNlistCount,
      modNlistFill,
      modForceNb,
      modForceExcl,
      modForceBonds,
      modForceAngles,
      modForceProp,
      modForceImp,
      modForceP14,
      modSettle,
      modShake,
      modLincs,
      modStockhamFft,
      modPmeSpme,
      modBaroPr,
      modEnsemble,
      modVv,
      modReduce,
    ] = await Promise.all([
      this.createModuleChecked(device, 'snapshot_ref', withMath(snapshotRefWgsl)),
      this.createModuleChecked(device, 'cell_count', withMath(cellCountWgsl)),
      this.createModuleChecked(device, 'cell_scatter_sort', withMath(cellScatterSortWgsl)),
      this.createModuleChecked(device, 'prefix_sum', prefixSumWgsl),
      this.createModuleChecked(device, 'nlist_count', withMath(nlistCountWgsl)),
      this.createModuleChecked(device, 'nlist_fill_sort', withMath(nlistFillSortWgsl)),
      this.createModuleChecked(device, 'force_nb', withErfc(forceNbWgsl)),
      this.createModuleChecked(device, 'force_excl_coul', withErfc(forceExclCoulWgsl)),
      this.createModuleChecked(device, 'force_bonds', withMath(forceBondsWgsl)),
      this.createModuleChecked(device, 'force_angles', withMath(forceAnglesWgsl)),
      this.createModuleChecked(device, 'force_dihedrals_proper', withMath(forceDihedralsProperWgsl)),
      this.createModuleChecked(device, 'force_dihedrals_improper', withMath(forceDihedralsImproperWgsl)),
      this.createModuleChecked(device, 'force_pairs14', withMath(forcePairs14Wgsl)),
      this.createModuleChecked(device, 'constraints_settle', withMath(constraintsSettleWgsl)),
      this.createModuleChecked(device, 'constraints_shake', withMath(constraintsShakeWgsl)),
      this.createModuleChecked(device, 'constraints_lincs', withMath(constraintsLincsWgsl)),
      this.createModuleChecked(device, 'stockham_fft', `${commonTypesWgsl}\n${stockhamFftWgsl}`),
      this.createModuleChecked(device, 'pme_spme', withErfc(pmeSpmeWgsl)),
      this.createModuleChecked(device, 'baro_pr', withMath(baroPrWgsl)),
      this.createModuleChecked(device, 'ensemble_ctrl', withPhilox(ensembleCtrlWgsl)),
      this.createModuleChecked(device, 'integrate_vv', withMath(integrateVvWgsl)),
      this.createModuleChecked(device, 'reduce_ctrl', withMath(reduceCtrlWgsl)),
    ]);

    const mk = (label: string, module: GPUShaderModule, entryPoint: string) =>
      device.createComputePipelineAsync({
        label,
        layout: 'auto',
        compute: { module, entryPoint },
      });

    const entries = {
      snapshotRef: mk('snapshot_ref', modSnap, 'snapshot_ref'),
      cellZero: mk('cell_zero', modCellCount, 'cell_zero'),
      cellCount: mk('cell_count', modCellCount, 'cell_count'),
      cellScatter: mk('cell_scatter', modCellScatter, 'cell_scatter'),
      cellSort: mk('cell_sort', modCellScatter, 'cell_sort'),
      scanBlocks: mk('scan_blocks', modScan, 'scan_blocks'),
      scanTop: mk('scan_top', modScan, 'scan_top'),
      scanAdd: mk('scan_add', modScan, 'scan_add'),
      nlistCount: mk('nlist_count', modNlistCount, 'nlist_count'),
      nlistFill: mk('nlist_fill', modNlistFill, 'nlist_fill'),
      nlistSort: mk('nlist_sort', modNlistFill, 'nlist_sort'),
      forceNb: mk('force_nb', modForceNb, 'force_nb'),
      forceExclCoul: mk('force_excl_coul', modForceExcl, 'force_excl_coul'),
      forceBonds: mk('force_bonds', modForceBonds, 'force_bonds'),
      forceAngles: mk('force_angles', modForceAngles, 'force_angles'),
      forceDihedralsProper: mk('force_dihedrals_proper', modForceProp, 'force_dihedrals_proper'),
      forceDihedralsImproper: mk('force_dihedrals_improper', modForceImp, 'force_dihedrals_improper'),
      forcePairs14: mk('force_pairs14', modForceP14, 'force_pairs14'),
      settlePos: mk('settle_pos', modSettle, 'settle_pos'),
      settleVel: mk('settle_vel', modSettle, 'settle_vel'),
      shakePos: mk('shake_pos', modShake, 'shake_pos'),
      rattleVel: mk('rattle_vel', modShake, 'rattle_vel'),
      lincsPos: mk('lincs_pos', modLincs, 'lincs_pos'),
      lincsVel: mk('lincs_vel', modLincs, 'lincs_vel'),
      stockhamFft1d: mk('stockham_fft_1d', modStockhamFft, 'stockham_fft_1d'),
      pmeClearGrid: mk('pme_clear_grid', modPmeSpme, 'pme_clear_grid'),
      pmeSpreadCharges: mk('pme_spread_charges', modPmeSpme, 'pme_spread_charges'),
      pmeGridToComplex: mk('pme_grid_to_complex', modPmeSpme, 'pme_grid_to_complex'),
      pmeRecipConv: mk('pme_recip_conv', modPmeSpme, 'pme_recip_conv'),
      pmeReducePass2: mk('pme_reduce_pass2', modPmeSpme, 'pme_reduce_pass2'),
      pmeGatherForces: mk('pme_gather_forces', modPmeSpme, 'pme_gather_forces'),
      baroPrCtrl: mk('baro_pr_ctrl', modBaroPr, 'baro_pr_ctrl'),
      baroPrScaleMols: mk('baro_pr_scale_mols', modBaroPr, 'baro_pr_scale_mols'),
      savePosOld: mk('save_pos_old', modEnsemble, 'save_pos_old'),
      checkDispPass1: mk('check_disp_pass1', modEnsemble, 'check_disp_pass1'),
      thermoVrescaleCtrl: mk('thermo_vrescale_ctrl', modEnsemble, 'thermo_vrescale_ctrl'),
      applyVelScale: mk('apply_vel_scale', modEnsemble, 'apply_vel_scale'),
      langevinOPre: mk('langevin_o_pre', modEnsemble, 'langevin_o_pre'),
      langevinOPost: mk('langevin_o_post', modEnsemble, 'langevin_o_post'),
      baroCrescaleCtrl: mk('baro_crescale_ctrl', modEnsemble, 'baro_crescale_ctrl'),
      baroScaleMols: mk('baro_scale_mols', modEnsemble, 'baro_scale_mols'),
      initVelMb: mk('init_vel_mb', modEnsemble, 'init_vel_mb'),
      vvStep1: mk('vv_step1', modVv, 'vv_step1'),
      vvStep2: mk('vv_step2', modVv, 'vv_step2'),
      evalKinOnly: mk('eval_kin_only', modVv, 'eval_kin_only'),
      forceRebuildSetup: mk('force_rebuild_setup', modReduce, 'force_rebuild_setup'),
      checkRebuildPass2: mk('check_rebuild_pass2', modReduce, 'check_rebuild_pass2'),
      nlistCheckCap: mk('nlist_check_cap', modReduce, 'nlist_check_cap'),
      reduceNbPass2: mk('reduce_nb_pass2', modReduce, 'reduce_nb_pass2'),
      reduceTermPass2: mk('reduce_term_pass2', modReduce, 'reduce_term_pass2'),
      finalizeStepVirial: mk('finalize_step_virial', modReduce, 'finalize_step_virial'),
      reduceKinPass2: mk('reduce_kin_pass2', modReduce, 'reduce_kin_pass2'),
      reduceKinPass2NoInc: mk('reduce_kin_pass2_no_inc', modReduce, 'reduce_kin_pass2_no_inc'),
    };
    const keys = Object.keys(entries) as Array<keyof Pipelines>;
    const resolved = await Promise.all(keys.map((k) => entries[k]));
    const out = {} as Record<keyof Pipelines, GPUComputePipeline>;
    for (let i = 0; i < keys.length; i++) {
      out[keys[i]!] = resolved[i]!;
    }
    return out;
  }

  private destroySystemBuffers(): void {
    if (!this.buffers) return;
    for (const buf of Object.values(this.buffers)) {
      buf.destroy();
    }
    this.buffers = null;
    this.bg = null;
  }

  renderStepBoundaryFrame(): void {
    if (!this.canvasCtx) return;
    const texture = this.canvasCtx.getCurrentTexture();
    const encoder = this.device.createCommandEncoder({ label: 'step_boundary_render' });
    const pass = encoder.beginRenderPass({
      colorAttachments: [
        {
          view: texture.createView(),
          loadOp: 'clear',
          storeOp: 'store',
          clearValue: { r: 0.043, g: 0.055, b: 0.078, a: 1.0 },
        },
      ],
    });
    pass.end();
    this.device.queue.submit([encoder.finish()]);
  }

  async loadSystem(payload: InitialSystemPayload, initialNlistCapacity?: number): Promise<TelemetrySnapshot> {
    this.destroySystemBuffers();

    const { nAtoms, nTypes, boxLengthsNm, dtPs, rSwitchNm, rcNm, rSkinNm } = payload;
    const rawH: [number, number, number, number, number, number] = payload.boxHNm
      ? [
          payload.boxHNm[0],
          payload.boxHNm[1],
          payload.boxHNm[2],
          payload.boxHNm[3],
          payload.boxHNm[4],
          payload.boxHNm[5],
        ]
      : [boxLengthsNm[0], boxLengthsNm[1], boxLengthsNm[2], 0, 0, 0];
    const [Lx, Ly, Lz, xy, xz, yz] = rawH;
    const boxGeom = computeBoxGeometry(rawH);
    const [hPerpX, hPerpY, hPerpZ] = boxGeom.hPerpNm;
    const rList = rcNm + rSkinNm;

    if (nAtoms <= 0 || nAtoms > 262144) {
      throw new Error(`Unsupported nAtoms=${nAtoms}; expected 1..262144.`);
    }
    if (
      payload.positionsNm.length !== nAtoms * 3 ||
      payload.velocitiesNmPs.length !== nAtoms * 3 ||
      payload.massesAmu.length !== nAtoms ||
      payload.atomTypes.length !== nAtoms
    ) {
      throw new Error(
        `Input array length mismatch for nAtoms=${nAtoms}: pos=${payload.positionsNm.length}, vel=${payload.velocitiesNmPs.length}, mass=${payload.massesAmu.length}, types=${payload.atomTypes.length}`,
      );
    }
    if (hPerpX <= 2 * rcNm || hPerpY <= 2 * rcNm || hPerpZ <= 2 * rcNm) {
      throw new Error(
        `Box perpendicular heights [${hPerpX.toFixed(4)}, ${hPerpY.toFixed(4)}, ${hPerpZ.toFixed(4)}] nm violate minimum-image condition h_perp > 2*rc (${2 * rcNm} nm).`,
      );
    }

    const baroKind = payload.barostat ?? 'none';
    const baroMode =
      baroKind === 'c_rescale'
        ? BARO_MODE_CRESCALE
        : baroKind === 'parrinello_rahman'
          ? BARO_MODE_PR
          : BARO_MODE_NONE;
    const prAnisotropic = baroMode === BARO_MODE_PR && Boolean(payload.prAnisotropic);
    const useTriclinic = boxGeom.isTriclinic || prAnisotropic;
    // Under NPT, leave compression/shear margin on perpendicular-height cell sizing so normal volume/tilt fluctuations
    // never violate h_perp_alpha >= n_cell_alpha * r_list.
    const cellSafety = baroMode === BARO_MODE_PR ? 0.85 : baroMode !== BARO_MODE_NONE ? 0.92 : 1.0;
    const cellNx = Math.max(1, Math.floor((hPerpX * cellSafety) / rList));
    const cellNy = Math.max(1, Math.floor((hPerpY * cellSafety) / rList));
    const cellNz = Math.max(1, Math.floor((hPerpZ * cellSafety) / rList));
    const nCells = cellNx * cellNy * cellNz;
    if (nCells > 262144) {
      throw new Error(`Cell count ${nCells} exceeds 2-level scan limit (262144).`);
    }

    // Resolve flags and physical constants
    const isReduced = payload.unitMode === 'reduced_lj';
    this.kbConst = isReduced ? LAMMPS_LJ_REDUCED.kb : KB_KJ_MOL_K;
    const coulBase = isReduced ? LAMMPS_LJ_REDUCED.coulombConst : COULOMB_CONST_KJ_NM_MOL_E2;
    this.pressureFac = isReduced ? LAMMPS_LJ_REDUCED.pressureFac : PRESSURE_FAC_BAR_PER_KJ_MOL_NM3;
    const epsR = payload.epsilonR ?? 1.0;
    const coulEff = coulBase / epsR;

    const vdwMod = payload.vdwModifier ?? 'force_switch';
    const coulKind = payload.coulombType ?? 'none';
    const thermoKind = payload.thermostat ?? 'none';
    const commKind = payload.commMode ?? 'none';

    let coulMode = COUL_MODE_NONE;
    if (coulKind === 'cutoff') coulMode = COUL_MODE_CUTOFF;
    else if (coulKind === 'cutoff_shift') coulMode = COUL_MODE_CUTOFF_SHIFT;
    else if (coulKind === 'reaction_field') coulMode = COUL_MODE_REACTION_FIELD;
    else if (coulKind === 'dsf') coulMode = COUL_MODE_DSF;
    else if (coulKind === 'pme') coulMode = COUL_MODE_PME;

    let thermoMode = THERMO_MODE_NONE;
    if (thermoKind === 'v_rescale') thermoMode = THERMO_MODE_VRESCALE;
    else if (thermoKind === 'langevin') thermoMode = THERMO_MODE_LANGEVIN;

    const useCoulShift = coulMode === COUL_MODE_PME && Boolean(payload.coulombShift);

    let flags = 0;
    if (useTriclinic) flags |= SIM_FLAG_TRICLINIC;
    if (vdwMod === 'force_switch') flags |= SIM_FLAG_LJ_FORCE_SWITCH;
    else if (vdwMod === 'potential_shift') flags |= SIM_FLAG_LJ_POTENTIAL_SHIFT;
    else if (vdwMod === 'force_shift') flags |= SIM_FLAG_LJ_FORCE_SHIFT;
    if (isReduced) flags |= SIM_FLAG_REDUCED_LJ;
    flags |= (coulMode & 7) << COUL_MODE_SHIFT;
    flags |= (thermoMode & 3) << THERMO_MODE_SHIFT;
    flags |= (baroMode & 3) << BARO_MODE_SHIFT;
    if (commKind === 'linear') flags |= SIM_FLAG_COMM_LINEAR;
    if (useCoulShift) flags |= SIM_FLAG_COUL_SHIFT;
    if (prAnisotropic) flags |= SIM_FLAG_PR_ANISO;

    // LJ modifier coefficients
    let a6 = 0, b6 = 0, c6Shift = 0, a12 = 0, b12 = 0, c12Shift = 0;
    if (vdwMod === 'force_switch') {
      const fs = computeForceSwitchCoeffs(rSwitchNm, rcNm);
      ({ a6, b6, c6Shift, a12, b12, c12Shift } = fs);
    } else if (vdwMod === 'potential_shift') {
      const invRc6 = Math.pow(rcNm, -6);
      c6Shift = invRc6;
      c12Shift = invRc6 * invRc6;
    } else if (vdwMod === 'force_shift') {
      const invRc6 = Math.pow(rcNm, -6);
      const invRc12 = invRc6 * invRc6;
      c6Shift = invRc6;
      c12Shift = invRc12;
      a6 = 6.0 * invRc6 / rcNm;
      a12 = 12.0 * invRc12 / rcNm;
    }

    // Coulomb coefficients
    let rfKrf = 0, rfCrf = 0, ewaldBeta = 0;
    if (coulMode === COUL_MODE_CUTOFF_SHIFT) {
      rfCrf = 1.0 / rcNm;
    } else if (coulMode === COUL_MODE_REACTION_FIELD) {
      const rf = computeReactionFieldCoeffs(rcNm, epsR, payload.epsilonRf ?? 0.0);
      rfKrf = rf.kRf;
      rfCrf = rf.cRf;
    } else if (coulMode === COUL_MODE_DSF) {
      ewaldBeta = payload.dsfAlphaNmInv ?? 2.0;
      const dsf = computeDsfCoeffs(rcNm, ewaldBeta);
      rfKrf = dsf.aCut;
      rfCrf = dsf.bCut;
    } else if (coulMode === COUL_MODE_PME) {
      ewaldBeta =
        payload.ewaldBetaNmInv && payload.ewaldBetaNmInv > 0
          ? payload.ewaldBetaNmInv
          : computeEwaldBeta(rcNm, payload.ewaldRtol ?? 1e-5);
      if (useCoulShift) {
        rfCrf = erfcF64(ewaldBeta * rcNm) / rcNm;
      }
    }

    // Resolve power-of-2 PME grid (4..512 per axis)
    let pmeKx = 4;
    let pmeKy = 4;
    let pmeKz = 4;
    if (coulMode === COUL_MODE_PME) {
      if (payload.pmeGrid) {
        [pmeKx, pmeKy, pmeKz] = payload.pmeGrid;
        if (!isPow2Grid(pmeKx) || !isPow2Grid(pmeKy) || !isPow2Grid(pmeKz)) {
          throw new Error(
            `PME grid [${pmeKx}, ${pmeKy}, ${pmeKz}] must be power-of-2 in [4, 512] per axis.`,
          );
        }
      } else {
        const spacing = payload.fourierSpacingNm && payload.fourierSpacingNm > 0 ? payload.fourierSpacingNm : 0.12;
        pmeKx = nextPow2Grid(Math.ceil(hPerpX / spacing));
        pmeKy = nextPow2Grid(Math.ceil(hPerpY / spacing));
        pmeKz = nextPow2Grid(Math.ceil(hPerpZ / spacing));
      }
    }
    this.pmeGrid = [pmeKx, pmeKy, pmeKz];
    const pmeNGrid = pmeKx * pmeKy * pmeKz;
    const pmeNGridWg128 = ceilDiv(pmeNGrid, 128);

    // Bonded & constraint counts
    const bonded = payload.bonded;
    this.nBonds = bonded?.bonds?.length ?? 0;
    this.nAngles = bonded?.angles?.length ?? 0;
    this.nPropDih = bonded?.dihedralsProper?.length ?? 0;
    this.nImpDih = bonded?.dihedralsImproper?.length ?? 0;
    this.nPairs14 = bonded?.pairs14?.length ?? 0;
    this.nSettles = bonded?.settles?.length ?? 0;
    const shakeOff = bonded?.shakeClusterOffsets ?? new Uint32Array([0]);
    const shakeBondsList = bonded?.shakeClusterBonds ?? [];
    this.nShakeClusters = shakeBondsList.length > 0 ? Math.max(0, shakeOff.length - 1) : 0;
    this.useLincs = (payload.constraintAlgorithm ?? 'shake') === 'lincs' && this.nShakeClusters > 0;

    let totalMass = 0;
    let nFree = 0;
    for (let i = 0; i < nAtoms; i++) {
      const m = payload.massesAmu[i]!;
      totalMass += m;
      if (m > 0) nFree++;
    }
    this.totalMassAmu = totalMass;

    const autoNDof = Math.max(
      1,
      3 * nFree - (3 * this.nSettles + shakeBondsList.length) - (commKind === 'linear' ? 3 : 0),
    );
    this.nDof = payload.nDof ?? autoNDof;

    this.nAtoms = nAtoms;
    this.nCells = nCells;
    this.dtPs = dtPs;
    this.coulMode = coulMode;
    this.thermoMode = thermoMode;
    this.baroMode = baroMode;
    this.currentStep = 0;
    this.simFlags = flags >>> 0;
    this.prngSeed = [
      (payload.prngSeed?.[0] ?? 0x56495241) >>> 0,
      (payload.prngSeed?.[1] ?? 0x4c4d4431) >>> 0,
    ];
    this.virialHistory = [];
    this.topologyCharges = new Float32Array(nAtoms);
    this.topologyAtomTypes = new Uint32Array(nAtoms);
    this.topologyInvMasses = new Float32Array(nAtoms);
    this.topologyMasses = new Float32Array(nAtoms);
    this.topologyMolIds = new Int32Array(nAtoms);

    const volNm3 = Lx * Ly * Lz;
    const numDensity = nAtoms / volNm3;
    const expectedAvgDeg = (4 / 3) * Math.PI * rList * rList * rList * numDensity;
    const autoCap = Math.max(65536, Math.ceil(nAtoms * Math.max(32, expectedAvgDeg * 2.0)));
    this.nlistCapacity = initialNlistCapacity ?? autoCap;

    // Build SimUniforms (160 bytes)
    const uBuf = new ArrayBuffer(SIM_UNIFORMS_BYTES);
    const uU32 = new Uint32Array(uBuf);
    const uF32 = new Float32Array(uBuf);
    uU32[0] = nAtoms;
    uU32[1] = nTypes;
    uU32[2] = nCells;
    uU32[3] = flags >>> 0;

    uF32[4] = dtPs;
    uF32[5] = 0.5 * dtPs;
    uF32[6] = rcNm;
    uF32[7] = rcNm * rcNm;

    uF32[8] = rSwitchNm;
    uF32[9] = rList;
    uF32[10] = rList * rList;
    uF32[11] = (0.5 * rSkinNm) * (0.5 * rSkinNm);

    uU32[12] = 0; // zero_u32 algebraic barrier
    uU32[13] = payload.prngSeed?.[0] ?? 0x56495241;
    uU32[14] = payload.prngSeed?.[1] ?? 0x4c4d4431;
    uU32[15] = nCells + 1;

    uU32[16] = cellNx;
    uU32[17] = cellNy;
    uU32[18] = cellNz;
    uU32[19] = nAtoms + 1;

    uF32[20] = a6;
    uF32[21] = b6;
    uF32[22] = c6Shift;
    uF32[23] = payload.shakeTol ?? 1e-6;

    uF32[24] = a12;
    uF32[25] = b12;
    uF32[26] = c12Shift;
    uF32[27] = 0;

    uF32[28] = rfKrf;
    uF32[29] = rfCrf;
    uF32[30] = coulEff;
    uF32[31] = this.kbConst;

    uF32[32] = this.pressureFac;
    uF32[33] = ewaldBeta;
    uF32[34] = this.nDof;
    uF32[35] = payload.targetTempK ?? payload.genTempK ?? 0;

    uF32[36] = payload.targetPressBar ?? 1.0;
    uF32[37] = payload.tauTPs ?? 0.5;
    uF32[38] = payload.tauPPs ?? 2.0;
    uF32[39] = payload.compressibilityBarInv ?? 4.5e-5;

    // Pack AtomPosDF (32 B/atom) & AtomVelImgDF (48 B/atom)
    const posRaw = new ArrayBuffer(nAtoms * 32);
    const posF32 = new Float32Array(posRaw);
    const posU32 = new Uint32Array(posRaw);

    const velRaw = new ArrayBuffer(nAtoms * 48);
    const velF32 = new Float32Array(velRaw);
    const velI32 = new Int32Array(velRaw);

    const [i00, i01, i02] = boxGeom.hInvRows[0];
    const [, i11, i12] = boxGeom.hInvRows[1];
    const [, , i22] = boxGeom.hInvRows[2];
    let sumQ = 0;
    let sumQ2 = 0;

    for (let i = 0; i < nAtoms; i++) {
      let x = payload.positionsNm[i * 3 + 0]!;
      let y = payload.positionsNm[i * 3 + 1]!;
      let z = payload.positionsNm[i * 3 + 2]!;
      let ix = 0;
      let iy = 0;
      let iz = 0;
      if (useTriclinic) {
        // Wrap into fractional primary parallelepiped s = H^-1 r in [0, 1)^3
        const sz = i22 * z;
        const sy = i11 * y + i12 * z;
        const sx = i00 * x + i01 * y + i02 * z;
        iz = Math.floor(sz);
        iy = Math.floor(sy);
        ix = Math.floor(sx);
        x -= ix * Lx + iy * xy + iz * xz;
        y -= iy * Ly + iz * yz;
        z -= iz * Lz;
        // Guard fractional boundary rounding at 1.0
        if (i22 * z >= 1.0) { z -= Lz; y -= yz; x -= xz; iz += 1; }
        if (i11 * y + i12 * z >= 1.0) { y -= Ly; x -= xy; iy += 1; }
        if (i00 * x + i01 * y + i02 * z >= 1.0) { x -= Lx; ix += 1; }
      } else {
        ix = Math.floor(x / Lx);
        iy = Math.floor(y / Ly);
        iz = Math.floor(z / Lz);
        x -= ix * Lx;
        y -= iy * Ly;
        z -= iz * Lz;
        if (x >= Lx) { x -= Lx; ix += 1; }
        if (y >= Ly) { y -= Ly; iy += 1; }
        if (z >= Lz) { z -= Lz; iz += 1; }
      }

      const [xHi, xLo] = splitF64ToDF(x);
      const [yHi, yLo] = splitF64ToDF(y);
      const [zHi, zLo] = splitF64ToDF(z);
      const q = payload.chargesE ? payload.chargesE[i]! : 0;
      sumQ += q;
      sumQ2 += q * q;
      const typeId = payload.atomTypes[i]!;

      const pBase = i * 8;
      posF32[pBase + 0] = xHi;
      posF32[pBase + 1] = yHi;
      posF32[pBase + 2] = zHi;
      posF32[pBase + 3] = q;
      posF32[pBase + 4] = xLo;
      posF32[pBase + 5] = yLo;
      posF32[pBase + 6] = zLo;
      posU32[pBase + 7] = typeId;

      const [vxHi, vxLo] = splitF64ToDF(payload.velocitiesNmPs[i * 3 + 0]!);
      const [vyHi, vyLo] = splitF64ToDF(payload.velocitiesNmPs[i * 3 + 1]!);
      const [vzHi, vzLo] = splitF64ToDF(payload.velocitiesNmPs[i * 3 + 2]!);
      const mass = payload.massesAmu[i]!;
      const invMass = mass > 0 ? 1.0 / mass : 0.0;

      const vBase = i * 12;
      velF32[vBase + 0] = vxHi;
      velF32[vBase + 1] = vyHi;
      velF32[vBase + 2] = vzHi;
      velF32[vBase + 3] = invMass;
      velF32[vBase + 4] = vxLo;
      velF32[vBase + 5] = vyLo;
      velF32[vBase + 6] = vzLo;
      velF32[vBase + 7] = mass;

      const baseIx = payload.imageFlags ? payload.imageFlags[i * 3 + 0]! : 0;
      const baseIy = payload.imageFlags ? payload.imageFlags[i * 3 + 1]! : 0;
      const baseIz = payload.imageFlags ? payload.imageFlags[i * 3 + 2]! : 0;
      const molId = payload.molIds ? payload.molIds[i]! : i;
      velI32[vBase + 8] = baseIx + ix;
      velI32[vBase + 9] = baseIy + iy;
      velI32[vBase + 10] = baseIz + iz;
      velI32[vBase + 11] = molId;

      this.topologyCharges[i] = q;
      this.topologyAtomTypes[i] = typeId;
      this.topologyInvMasses[i] = invMass;
      this.topologyMasses[i] = mass;
      this.topologyMolIds[i] = molId;
    }

    // Build NbPairParam matrix (nTypes * nTypes * 16 bytes)
    const pairF32 = new Float32Array(nTypes * nTypes * 4);
    for (const pair of payload.nbPairs) {
      const s6 = Math.pow(pair.sigmaNm, 6);
      const c6 = pair.c6 ?? 4.0 * pair.epsilonKjMol * s6;
      const c12 = pair.c12 ?? c6 * s6;
      const setEntry = (ti: number, tj: number) => {
        const idx = (ti * nTypes + tj) * 4;
        pairF32[idx + 0] = c6;
        pairF32[idx + 1] = c12;
        pairF32[idx + 2] = pair.sigmaNm;
        pairF32[idx + 3] = pair.epsilonKjMol;
      };
      setEntry(pair.typeI, pair.typeJ);
      setEntry(pair.typeJ, pair.typeI);
    }

    // Pack bonded & constraint parameter arrays (at least 1 dummy struct per buffer for valid binding)
    const bondsCsrArr = packCombinedAtomCsr(nAtoms, bonded?.bondsCsr);
    const bondsRaw = new ArrayBuffer(Math.max(1, this.nBonds) * 32);
    if (this.nBonds > 0 && bonded?.bonds) {
      const bu = new Uint32Array(bondsRaw);
      const bf = new Float32Array(bondsRaw);
      for (let t = 0; t < this.nBonds; t++) {
        const b = bonded.bonds[t]!;
        const o = t * 8;
        const [r0Hi, r0Lo] = splitF64ToDF(b.r0Nm);
        bu[o + 0] = b.i;
        bu[o + 1] = b.j;
        bf[o + 4] = r0Hi;
        bf[o + 5] = b.kbKjMolNm2;
        bf[o + 6] = r0Lo;
      }
    }

    const anglesCsrArr = packCombinedAtomCsr(nAtoms, bonded?.anglesCsr);
    const anglesRaw = new ArrayBuffer(Math.max(1, this.nAngles) * 32);
    if (this.nAngles > 0 && bonded?.angles) {
      const au = new Uint32Array(anglesRaw);
      const af = new Float32Array(anglesRaw);
      for (let t = 0; t < this.nAngles; t++) {
        const a = bonded.angles[t]!;
        const o = t * 8;
        au[o + 0] = a.i;
        au[o + 1] = a.j;
        au[o + 2] = a.k;
        au[o + 3] = a.funct;
        af[o + 4] = a.theta0Rad;
        af[o + 5] = a.kThetaKjMolRad2;
        af[o + 6] = a.rUbNm;
        af[o + 7] = a.kUbKjMolNm2;
      }
    }

    const propCsrArr = packCombinedAtomCsr(nAtoms, bonded?.dihedralsProperCsr);
    const propRaw = new ArrayBuffer(Math.max(1, this.nPropDih) * 64);
    if (this.nPropDih > 0 && bonded?.dihedralsProper) {
      const pu = new Uint32Array(propRaw);
      const pf = new Float32Array(propRaw);
      for (let t = 0; t < this.nPropDih; t++) {
        const d = bonded.dihedralsProper[t]!;
        const o = t * 16;
        pu[o + 0] = d.i;
        pu[o + 1] = d.j;
        pu[o + 2] = d.k;
        pu[o + 3] = d.l;
        pu[o + 4] = d.funct;
        pu[o + 5] = d.mult;
        pf[o + 8] = d.params[0];
        pf[o + 9] = d.params[1];
        pf[o + 10] = d.params[2];
        pf[o + 11] = d.params[3];
        pf[o + 12] = d.params[4];
        pf[o + 13] = d.params[5];
      }
    }

    const impCsrArr = packCombinedAtomCsr(nAtoms, bonded?.dihedralsImproperCsr);
    const impRaw = new ArrayBuffer(Math.max(1, this.nImpDih) * 48);
    if (this.nImpDih > 0 && bonded?.dihedralsImproper) {
      const iu = new Uint32Array(impRaw);
      const if32 = new Float32Array(impRaw);
      for (let t = 0; t < this.nImpDih; t++) {
        const d = bonded.dihedralsImproper[t]!;
        const o = t * 12;
        iu[o + 0] = d.i;
        iu[o + 1] = d.j;
        iu[o + 2] = d.k;
        iu[o + 3] = d.l;
        iu[o + 4] = d.funct;
        iu[o + 5] = d.mult;
        if32[o + 8] = d.xi0Rad;
        if32[o + 9] = d.kXi;
      }
    }

    const p14CsrArr = packCombinedAtomCsr(nAtoms, bonded?.pairs14Csr);
    const p14Raw = new ArrayBuffer(Math.max(1, this.nPairs14) * 32);
    if (this.nPairs14 > 0 && bonded?.pairs14) {
      const qu = new Uint32Array(p14Raw);
      const qf = new Float32Array(p14Raw);
      for (let t = 0; t < this.nPairs14; t++) {
        const q = bonded.pairs14[t]!;
        const o = t * 8;
        qu[o + 0] = q.i;
        qu[o + 1] = q.j;
        qu[o + 2] = q.mode;
        qf[o + 4] = q.c6;
        qf[o + 5] = q.c12;
        qf[o + 6] = q.fudgeQq;
      }
    }

    const settleRaw = new ArrayBuffer(Math.max(1, this.nSettles) * 32);
    if (this.nSettles > 0 && bonded?.settles) {
      const su = new Uint32Array(settleRaw);
      const sf = new Float32Array(settleRaw);
      for (let t = 0; t < this.nSettles; t++) {
        const s = bonded.settles[t]!;
        const o = t * 8;
        su[o + 0] = s.o;
        su[o + 1] = s.h1;
        su[o + 2] = s.h2;
        const [dOhHi, dOhLo] = splitF64ToDF(s.dOhNm);
        const [dHhHi, dHhLo] = splitF64ToDF(s.dHhNm);
        sf[o + 4] = dOhHi;
        sf[o + 5] = dHhHi;
        sf[o + 6] = dOhLo;
        sf[o + 7] = dHhLo;
      }
    }

    const shakeOffsetsArr = new Uint32Array(
      new ArrayBuffer(Math.max(2, shakeOff.length) * 4),
    );
    if (shakeOff.length >= 2) {
      shakeOffsetsArr.set(shakeOff);
    }
    const shakeBondsRaw = new ArrayBuffer(Math.max(1, shakeBondsList.length) * 32);
    if (shakeBondsList.length > 0) {
      const sbu = new Uint32Array(shakeBondsRaw);
      const sbf = new Float32Array(shakeBondsRaw);
      for (let t = 0; t < shakeBondsList.length; t++) {
        const cb = shakeBondsList[t]!;
        const o = t * 8;
        sbu[o + 0] = cb.i;
        sbu[o + 1] = cb.j;
        const [d0Hi, d0Lo] = splitF64ToDF(cb.d0Nm);
        const [d0SqHi, d0SqLo] = splitF64ToDF(cb.d0Nm * cb.d0Nm);
        sbf[o + 4] = d0Hi;
        sbf[o + 5] = d0SqHi;
        sbf[o + 6] = d0Lo;
        sbf[o + 7] = d0SqLo;
      }
    }

    // Molecule / constraint-cluster COM CSR: [ nMols | offsets (nMols+1) | indices (nAtoms) ]
    let molCsrCombined: Uint32Array<ArrayBuffer>;
    if (bonded?.molGroupsCsr && bonded.molGroupsCsr.offsets.length >= 2) {
      const nMols = bonded.molGroupsCsr.offsets.length - 1;
      this.nMolGroups = nMols;
      molCsrCombined = new Uint32Array(
        new ArrayBuffer((1 + nMols + 1 + Math.max(1, bonded.molGroupsCsr.indices.length)) * 4),
      );
      molCsrCombined[0] = nMols;
      molCsrCombined.set(bonded.molGroupsCsr.offsets, 1);
      molCsrCombined.set(bonded.molGroupsCsr.indices, 1 + nMols + 1);
    } else {
      // Fallback: 1 group per atom
      this.nMolGroups = nAtoms;
      molCsrCombined = new Uint32Array(new ArrayBuffer((1 + nAtoms + 1 + nAtoms) * 4));
      molCsrCombined[0] = nAtoms;
      for (let i = 0; i <= nAtoms; i++) molCsrCombined[1 + i] = i;
      for (let i = 0; i < nAtoms; i++) molCsrCombined[2 + nAtoms + i] = i;
    }

    // Build SimState (528 bytes) — all 6 elements of upper-triangular H, H^-1, H_ref + wsR2Bound
    const stateRaw = new ArrayBuffer(SIM_STATE_BYTES);
    const stateF32 = new Float32Array(stateRaw);
    const stateU32 = new Uint32Array(stateRaw);
    const [lxHi, lxLo] = splitF64ToDF(Lx);
    const [lyHi, lyLo] = splitF64ToDF(Ly);
    const [lzHi, lzLo] = splitF64ToDF(Lz);
    const [xyHi, xyLo] = splitF64ToDF(xy);
    const [xzHi, xzLo] = splitF64ToDF(xz);
    const [yzHi, yzLo] = splitF64ToDF(yz);
    const [i00Hi, i00Lo] = splitF64ToDF(i00);
    const [i01Hi, i01Lo] = splitF64ToDF(i01);
    const [i02Hi, i02Lo] = splitF64ToDF(i02);
    const [i11Hi, i11Lo] = splitF64ToDF(i11);
    const [i12Hi, i12Lo] = splitF64ToDF(i12);
    const [i22Hi, i22Lo] = splitF64ToDF(i22);

    // h_col_hi[0..2] (indices 0..11)
    stateF32[0] = lxHi;
    stateF32[4] = xyHi; stateF32[5] = lyHi;
    stateF32[8] = xzHi; stateF32[9] = yzHi; stateF32[10] = lzHi;
    // h_col_lo[0..2] (indices 12..23)
    stateF32[12] = lxLo;
    stateF32[16] = xyLo; stateF32[17] = lyLo;
    stateF32[20] = xzLo; stateF32[21] = yzLo; stateF32[22] = lzLo;
    // hinv_row_hi[0..2] (indices 24..35), hinv_row_hi[0].w = ws_r2_bound
    stateF32[24] = i00Hi; stateF32[25] = i01Hi; stateF32[26] = i02Hi; stateF32[27] = boxGeom.wsR2Bound;
    stateF32[29] = i11Hi; stateF32[30] = i12Hi;
    stateF32[34] = i22Hi;
    // hinv_row_lo[0..2] (indices 36..47)
    stateF32[36] = i00Lo; stateF32[37] = i01Lo; stateF32[38] = i02Lo;
    stateF32[41] = i11Lo; stateF32[42] = i12Lo;
    stateF32[46] = i22Lo;
    // href_col_hi[0..2] (indices 48..59) & href_col_lo[0..2] (indices 60..71)
    stateF32[48] = lxHi;
    stateF32[52] = xyHi; stateF32[53] = lyHi;
    stateF32[56] = xzHi; stateF32[57] = yzHi; stateF32[58] = lzHi;
    stateF32[60] = lxLo;
    stateF32[64] = xyLo; stateF32[65] = lyLo;
    stateF32[68] = xzLo; stateF32[69] = yzLo; stateF32[70] = lzLo;

    // Build Phase 2b PME uniforms, B-spline moduli & 6 FFT axis configs
    const pmeUniformRaw = new ArrayBuffer(PME_UNIFORMS_BYTES);
    const pmeU32 = new Uint32Array(pmeUniformRaw);
    const pmeF32 = new Float32Array(pmeUniformRaw);
    const [sumQHi, sumQLo] = splitF64ToDF(sumQ);
    const [sumQ2Hi, sumQ2Lo] = splitF64ToDF(sumQ2);
    const [betaHi, betaLo] = splitF64ToDF(ewaldBeta);
    const [fcoulHi, fcoulLo] = splitF64ToDF(coulEff);
    pmeU32[0] = pmeKx;
    pmeU32[1] = pmeKy;
    pmeU32[2] = pmeKz;
    pmeU32[3] = pmeNGrid;
    pmeU32[4] = pmeNGridWg128;
    pmeU32[5] = pmeKx;
    pmeU32[6] = pmeKx + pmeKy;
    pmeU32[7] = 0;
    pmeF32[8] = sumQHi;
    pmeF32[9] = sumQLo;
    pmeF32[10] = sumQ2Hi;
    pmeF32[11] = sumQ2Lo;
    pmeF32[12] = betaHi;
    pmeF32[13] = betaLo;
    pmeF32[14] = fcoulHi;
    pmeF32[15] = fcoulLo;

    const pmeBmodArr = new Float32Array(new ArrayBuffer((pmeKx + pmeKy + pmeKz) * 4));
    pmeBmodArr.set(computePmeBsplineModSq(pmeKx), 0);
    pmeBmodArr.set(computePmeBsplineModSq(pmeKy), pmeKx);
    pmeBmodArr.set(computePmeBsplineModSq(pmeKz), pmeKx + pmeKy);

    const fftFwdX = buildFftAxisCfgU32(pmeKx, pmeKy, pmeKz, 0, -1.0);
    const fftFwdY = buildFftAxisCfgU32(pmeKx, pmeKy, pmeKz, 1, -1.0);
    const fftFwdZ = buildFftAxisCfgU32(pmeKx, pmeKy, pmeKz, 2, -1.0);
    const fftBwdZ = buildFftAxisCfgU32(pmeKx, pmeKy, pmeKz, 2, +1.0);
    const fftBwdY = buildFftAxisCfgU32(pmeKx, pmeKy, pmeKz, 1, +1.0);
    const fftBwdX = buildFftAxisCfgU32(pmeKx, pmeKy, pmeKz, 0, +1.0);
    this.pmeFftDispatches = [
      { bgKey: 'fftFwdX', gx: fftFwdX.wgX, gy: fftFwdX.wgY },
      { bgKey: 'fftFwdY', gx: fftFwdY.wgX, gy: fftFwdY.wgY },
      { bgKey: 'fftFwdZ', gx: fftFwdZ.wgX, gy: fftFwdZ.wgY },
      { bgKey: 'fftBwdZ', gx: fftBwdZ.wgX, gy: fftBwdZ.wgY },
      { bgKey: 'fftBwdY', gx: fftBwdY.wgX, gy: fftBwdY.wgY },
      { bgKey: 'fftBwdX', gx: fftBwdX.wgX, gy: fftBwdX.wgY },
    ];

    // Build LINCS packed topology buffer
    const lincsMetaArr = buildLincsMetaArray(
      shakeOff,
      shakeBondsList,
      payload.massesAmu,
      payload.lincsOrder ?? 4,
      payload.lincsIter ?? 2,
    );

    // Build Parrinello-Rahman PrState buffer (400 bytes = 25 * vec4<f32>)
    const prStateRaw = new ArrayBuffer(PR_STATE_BYTES);
    const prF32 = new Float32Array(prStateRaw);
    const p0Iso = payload.targetPressBar ?? 1.0;
    const p0Tensor = payload.targetPressTensorBar ?? [p0Iso, p0Iso, p0Iso, 0, 0, 0];
    const compIso = payload.compressibilityBarInv ?? 4.5e-5;
    const compTensor = payload.compressibilityTensorBarInv ?? [
      compIso,
      compIso,
      compIso,
      prAnisotropic ? compIso : 0,
      prAnisotropic ? compIso : 0,
      prAnisotropic ? compIso : 0,
    ];
    const tauP = payload.tauPPs ?? 2.0;
    const lMax = Math.max(Lx, Ly, Lz);
    const wFac = tauP > 0 && lMax > 0 ? (4.0 * Math.PI * Math.PI) / (3.0 * tauP * tauP * lMax) : 0.0;
    // p0_diag (floats 12..15), p0_off (floats 16..19)
    prF32[12] = p0Tensor[0];
    prF32[13] = p0Tensor[1];
    prF32[14] = p0Tensor[2];
    prF32[15] = p0Tensor[3];
    prF32[16] = p0Tensor[4];
    prF32[17] = p0Tensor[5];
    // winv_diag (floats 20..23), winv_off (floats 24..27)
    prF32[20] = wFac * compTensor[0];
    prF32[21] = wFac * compTensor[1];
    prF32[22] = wFac * compTensor[2];
    prF32[23] = wFac * compTensor[3];
    prF32[24] = wFac * compTensor[4];
    prF32[25] = wFac * compTensor[5];
    prF32[26] = baroMode === BARO_MODE_PR ? 1.0 : 0.0;

    // thermo_baro defaults: vel_scale=1, iso_box_scale=1, inv_box_scale=1
    stateF32[108] = 1.0;
    stateF32[109] = 1.0;
    stateF32[110] = 1.0;

    stateU32[124] = 0; // step_lo
    stateU32[125] = 0; // step_hi
    stateU32[126] = 1; // rebuild_needed
    stateU32[127] = 0; // rebuild_count
    stateU32[128] = this.nlistCapacity;
    stateU32[129] = 0;
    stateU32[130] = 0;
    stateU32[131] = 0;

    const exclOffsets = payload.exclusions?.offsets ?? new Uint32Array(nAtoms + 1);
    const exclIndices = payload.exclusions?.indices ?? new Uint32Array(1);
    const exclCombined = new Uint32Array(nAtoms + 1 + Math.max(1, exclIndices.length));
    exclCombined.set(exclOffsets, 0);
    exclCombined.set(exclIndices, nAtoms + 1);

    const nAtomWg = ceilDiv(nAtoms, 128);
    const nSettleWg = ceilDiv(Math.max(1, this.nSettles), 128);
    const nShakeWg = ceilDiv(Math.max(1, this.nShakeClusters), 128);
    const maxRedWg = Math.max(nAtomWg, nSettleWg, nShakeWg, coulMode === COUL_MODE_PME ? pmeNGridWg128 : 1);
    const cellScanBlocks = ceilDiv(nCells, 512);
    const atomScanBlocks = ceilDiv(nAtoms, 512);

    const mkBuf = (label: string, size: number, usage: GPUBufferUsageFlags): GPUBuffer =>
      this.device.createBuffer({ label, size: Math.max(16, size), usage });

    const S = GPUBufferUsage.STORAGE;
    const DST = GPUBufferUsage.COPY_DST;
    const SRC = GPUBufferUsage.COPY_SRC;
    const UNI = GPUBufferUsage.UNIFORM;
    const IND = GPUBufferUsage.INDIRECT;

    const buffers: SystemBuffers = {
      uniforms: mkBuf('sim_uniforms', SIM_UNIFORMS_BYTES, UNI | DST),
      cellScanParams: mkBuf('cell_scan_params', SCAN_PARAMS_BYTES, UNI | DST),
      atomScanParams: mkBuf('atom_scan_params', SCAN_PARAMS_BYTES, UNI | DST),
      pos: mkBuf('pos_buf', posRaw.byteLength, S | DST | SRC),
      posOld: mkBuf('pos_old_buf', posRaw.byteLength, S | DST),
      velImg: mkBuf('vel_img_buf', velRaw.byteLength, S | DST | SRC),
      force: mkBuf('force_buf', nAtoms * 32, S | SRC),
      ref: mkBuf('ref_buf', nAtoms * 32, S | SRC | DST),
      nbPairParams: mkBuf('nb_pair_params', pairF32.byteLength, S | DST),
      simState: mkBuf('sim_state', SIM_STATE_BYTES, S | DST | SRC),
      extState: mkBuf('ext_state', EXT_STATE_BYTES, S | DST | SRC),
      diag: mkBuf('diag_buf', DIAG_BYTES, S | DST | SRC),
      indirectArgs: mkBuf('indirect_args', INDIRECT_ARGS_BYTES, S | IND | DST),
      cellCounts: mkBuf('cell_counts', nCells * 4, S | DST),
      cellCursor: mkBuf('cell_cursor', nCells * 4, S | DST),
      cellCsr: mkBuf('cell_csr', (nCells + 1 + nAtoms) * 4, S | DST),
      exclCsr: mkBuf('excl_csr', exclCombined.byteLength, S | DST),
      scanBlockSums: mkBuf('scan_block_sums', 512 * 4, S | DST),
      nlistCounts: mkBuf('nlist_counts', nAtoms * 4, S | DST),
      nlistOffsets: mkBuf('nlist_offsets', (nAtoms + 1) * 4, S | SRC | DST),
      nlistIndices: mkBuf('nlist_indices', this.nlistCapacity * 4, S),
      reduceScratch: mkBuf('reduce_scratch', maxRedWg * REDUCE_PARTIAL_BYTES, S),
      bondsCsr: mkBuf('bonds_csr', bondsCsrArr.byteLength, S | DST),
      bondsData: mkBuf('bonds_data', bondsRaw.byteLength, S | DST),
      anglesCsr: mkBuf('angles_csr', anglesCsrArr.byteLength, S | DST),
      anglesData: mkBuf('angles_data', anglesRaw.byteLength, S | DST),
      propDihCsr: mkBuf('prop_dih_csr', propCsrArr.byteLength, S | DST),
      propDihData: mkBuf('prop_dih_data', propRaw.byteLength, S | DST),
      impDihCsr: mkBuf('imp_dih_csr', impCsrArr.byteLength, S | DST),
      impDihData: mkBuf('imp_dih_data', impRaw.byteLength, S | DST),
      pairs14Csr: mkBuf('pairs14_csr', p14CsrArr.byteLength, S | DST),
      pairs14Data: mkBuf('pairs14_data', p14Raw.byteLength, S | DST),
      settleData: mkBuf('settle_data', settleRaw.byteLength, S | DST),
      shakeOffsets: mkBuf('shake_offsets', shakeOffsetsArr.byteLength, S | DST),
      shakeBonds: mkBuf('shake_bonds', shakeBondsRaw.byteLength, S | DST),
      molCsr: mkBuf('mol_csr', molCsrCombined.byteLength, S | DST),
      pmeUniforms: mkBuf('pme_uniforms', PME_UNIFORMS_BYTES, UNI | DST),
      pmeBmod: mkBuf('pme_bmod', pmeBmodArr.byteLength, S | DST),
      pmeGridI32: mkBuf('pme_grid_i32', pmeNGrid * 4, S | DST),
      fftBuf: mkBuf('fft_buf', pmeNGrid * 8, S | DST),
      fftCfgFwdX: mkBuf('fft_cfg_fwd_x', FFT_AXIS_CFG_BYTES, UNI | DST),
      fftCfgFwdY: mkBuf('fft_cfg_fwd_y', FFT_AXIS_CFG_BYTES, UNI | DST),
      fftCfgFwdZ: mkBuf('fft_cfg_fwd_z', FFT_AXIS_CFG_BYTES, UNI | DST),
      fftCfgBwdZ: mkBuf('fft_cfg_bwd_z', FFT_AXIS_CFG_BYTES, UNI | DST),
      fftCfgBwdY: mkBuf('fft_cfg_bwd_y', FFT_AXIS_CFG_BYTES, UNI | DST),
      fftCfgBwdX: mkBuf('fft_cfg_bwd_x', FFT_AXIS_CFG_BYTES, UNI | DST),
      lincsMeta: mkBuf('lincs_meta', lincsMetaArr.byteLength, S | DST),
      lincsWork: mkBuf('lincs_work', Math.max(1, shakeBondsList.length) * LINCS_WORK_SLOT_BYTES, S | DST),
      prState: mkBuf('pr_state', PR_STATE_BYTES, S | DST | SRC),
      redCfgExcl: mkBuf('red_cfg_excl', REDUCE_CFG_BYTES, UNI | DST),
      redCfgBond: mkBuf('red_cfg_bond', REDUCE_CFG_BYTES, UNI | DST),
      redCfgAngle: mkBuf('red_cfg_angle', REDUCE_CFG_BYTES, UNI | DST),
      redCfgProp: mkBuf('red_cfg_prop', REDUCE_CFG_BYTES, UNI | DST),
      redCfgImp: mkBuf('red_cfg_imp', REDUCE_CFG_BYTES, UNI | DST),
      redCfgPairs14: mkBuf('red_cfg_p14', REDUCE_CFG_BYTES, UNI | DST),
      redCfgCposSettle: mkBuf('red_cfg_cpos_settle', REDUCE_CFG_BYTES, UNI | DST),
      redCfgCposShake: mkBuf('red_cfg_cpos_shake', REDUCE_CFG_BYTES, UNI | DST),
      redCfgCvelSettle: mkBuf('red_cfg_cvel_settle', REDUCE_CFG_BYTES, UNI | DST),
      redCfgCvelShake: mkBuf('red_cfg_cvel_shake', REDUCE_CFG_BYTES, UNI | DST),
      simStateRead: mkBuf('sim_state_read', SIM_STATE_BYTES, DST | GPUBufferUsage.MAP_READ),
      extStateRead: mkBuf('ext_state_read', EXT_STATE_BYTES, DST | GPUBufferUsage.MAP_READ),
      diagRead: mkBuf('diag_read', DIAG_BYTES, DST | GPUBufferUsage.MAP_READ),
    };

    const q = this.device.queue;
    q.writeBuffer(buffers.uniforms, 0, uBuf);
    q.writeBuffer(buffers.cellScanParams, 0, new Uint32Array([nCells, cellScanBlocks, 0, 0]));
    q.writeBuffer(buffers.atomScanParams, 0, new Uint32Array([nAtoms, atomScanBlocks, 0, 0]));
    q.writeBuffer(buffers.pos, 0, posRaw);
    q.writeBuffer(buffers.posOld, 0, posRaw);
    q.writeBuffer(buffers.velImg, 0, velRaw);
    q.writeBuffer(buffers.nbPairParams, 0, pairF32);
    q.writeBuffer(buffers.simState, 0, stateRaw);
    q.writeBuffer(buffers.extState, 0, new Uint8Array(EXT_STATE_BYTES));
    q.writeBuffer(buffers.diag, 0, new Uint32Array(16));
    q.writeBuffer(buffers.exclCsr, 0, exclCombined);
    q.writeBuffer(buffers.bondsCsr, 0, bondsCsrArr);
    q.writeBuffer(buffers.bondsData, 0, bondsRaw);
    q.writeBuffer(buffers.anglesCsr, 0, anglesCsrArr);
    q.writeBuffer(buffers.anglesData, 0, anglesRaw);
    q.writeBuffer(buffers.propDihCsr, 0, propCsrArr);
    q.writeBuffer(buffers.propDihData, 0, propRaw);
    q.writeBuffer(buffers.impDihCsr, 0, impCsrArr);
    q.writeBuffer(buffers.impDihData, 0, impRaw);
    q.writeBuffer(buffers.pairs14Csr, 0, p14CsrArr);
    q.writeBuffer(buffers.pairs14Data, 0, p14Raw);
    q.writeBuffer(buffers.settleData, 0, settleRaw);
    q.writeBuffer(buffers.shakeOffsets, 0, shakeOffsetsArr);
    q.writeBuffer(buffers.shakeBonds, 0, shakeBondsRaw);
    q.writeBuffer(buffers.molCsr, 0, molCsrCombined);
    q.writeBuffer(buffers.pmeUniforms, 0, pmeUniformRaw);
    q.writeBuffer(buffers.pmeBmod, 0, pmeBmodArr);
    q.writeBuffer(buffers.fftCfgFwdX, 0, fftFwdX.bytes);
    q.writeBuffer(buffers.fftCfgFwdY, 0, fftFwdY.bytes);
    q.writeBuffer(buffers.fftCfgFwdZ, 0, fftFwdZ.bytes);
    q.writeBuffer(buffers.fftCfgBwdZ, 0, fftBwdZ.bytes);
    q.writeBuffer(buffers.fftCfgBwdY, 0, fftBwdY.bytes);
    q.writeBuffer(buffers.fftCfgBwdX, 0, fftBwdX.bytes);
    q.writeBuffer(buffers.lincsMeta, 0, lincsMetaArr);
    q.writeBuffer(buffers.prState, 0, prStateRaw);

    q.writeBuffer(buffers.redCfgExcl, 0, new Uint32Array([nAtomWg, 0, 0, 0]));
    q.writeBuffer(buffers.redCfgBond, 0, new Uint32Array([nAtomWg, 1, 0, 0]));
    q.writeBuffer(buffers.redCfgAngle, 0, new Uint32Array([nAtomWg, 2, 0, 0]));
    q.writeBuffer(buffers.redCfgProp, 0, new Uint32Array([nAtomWg, 3, 0, 0]));
    q.writeBuffer(buffers.redCfgImp, 0, new Uint32Array([nAtomWg, 4, 0, 0]));
    q.writeBuffer(buffers.redCfgPairs14, 0, new Uint32Array([nAtomWg, 5, 0, 0]));
    q.writeBuffer(buffers.redCfgCposSettle, 0, new Uint32Array([nSettleWg, 6, 0, 0]));
    q.writeBuffer(buffers.redCfgCposShake, 0, new Uint32Array([nShakeWg, this.nSettles > 0 ? 7 : 6, 0, 0]));
    q.writeBuffer(buffers.redCfgCvelSettle, 0, new Uint32Array([nSettleWg, 8, 0, 0]));
    q.writeBuffer(buffers.redCfgCvelShake, 0, new Uint32Array([nShakeWg, this.nSettles > 0 ? 9 : 8, 0, 0]));

    this.buffers = buffers;
    this.rebuildBindGroups();

    // If velocities were omitted (e.g. .gro without velocities), initialize deterministically via Philox MB
    if (payload.hasVelocities === false && (payload.genTempK ?? payload.targetTempK ?? 0) > 0) {
      const enc = this.device.createCommandEncoder({ label: 'init_vel_mb' });
      const pass = enc.beginComputePass();
      pass.setPipeline(this.pipelines.initVelMb);
      pass.setBindGroup(0, this.bg!.initVelMb);
      pass.dispatchWorkgroups(nAtomWg);
      if (this.nSettles > 0) {
        pass.setPipeline(this.pipelines.settleVel);
        pass.setBindGroup(0, this.bg!.settleVel);
        pass.dispatchWorkgroups(nSettleWg);
      }
      if (this.nShakeClusters > 0) {
        if (this.useLincs) {
          pass.setPipeline(this.pipelines.lincsVel);
          pass.setBindGroup(0, this.bg!.lincsVel);
        } else {
          pass.setPipeline(this.pipelines.rattleVel);
          pass.setBindGroup(0, this.bg!.rattleVel);
        }
        pass.dispatchWorkgroups(nShakeWg);
      }
      pass.end();
      this.device.queue.submit([enc.finish()]);
    }

    await this.evaluateStep0();
    return this.lastTelemetry!;
  }

  private rebuildBindGroups(): void {
    const b = this.buffers!;
    const p = this.pipelines;
    const mkBg = (
      label: string,
      pipe: GPUComputePipeline,
      entries: Array<[number, GPUBuffer]>,
    ): GPUBindGroup =>
      this.device.createBindGroup({
        label,
        layout: pipe.getBindGroupLayout(0),
        entries: entries.map(([binding, buffer]) => ({ binding, resource: { buffer } })),
      });

    const mkRedTerm = (label: string, cfgBuf: GPUBuffer) =>
      mkBg(label, p.reduceTermPass2, [
        [0, b.uniforms],
        [1, b.reduceScratch],
        [3, b.simState],
        [6, b.extState],
        [7, cfgBuf],
      ]);

    this.bg = {
      snapshotRef: mkBg('bg_snap', p.snapshotRef, [
        [0, b.uniforms],
        [1, b.pos],
        [2, b.ref],
        [3, b.simState],
      ]),
      cellZero: mkBg('bg_cell_zero', p.cellZero, [
        [0, b.uniforms],
        [2, b.simState],
        [3, b.cellCounts],
        [4, b.cellCursor],
      ]),
      cellCount: mkBg('bg_cell_count', p.cellCount, [
        [0, b.uniforms],
        [1, b.pos],
        [2, b.simState],
        [3, b.cellCounts],
        [5, b.diag],
      ]),
      cellScanBlocks: mkBg('bg_cell_scan_blocks', p.scanBlocks, [
        [0, b.cellScanParams],
        [1, b.cellCounts],
        [2, b.cellCsr],
        [3, b.scanBlockSums],
      ]),
      cellScanTop: mkBg('bg_cell_scan_top', p.scanTop, [
        [0, b.cellScanParams],
        [2, b.cellCsr],
        [3, b.scanBlockSums],
      ]),
      cellScanAdd: mkBg('bg_cell_scan_add', p.scanAdd, [
        [0, b.cellScanParams],
        [2, b.cellCsr],
        [3, b.scanBlockSums],
      ]),
      cellScatter: mkBg('bg_cell_scatter', p.cellScatter, [
        [0, b.uniforms],
        [1, b.pos],
        [2, b.simState],
        [3, b.cellCsr],
        [4, b.cellCursor],
        [5, b.diag],
      ]),
      cellSort: mkBg('bg_cell_sort', p.cellSort, [
        [0, b.uniforms],
        [2, b.simState],
        [3, b.cellCsr],
      ]),
      nlistCount: mkBg('bg_nlist_count', p.nlistCount, [
        [0, b.uniforms],
        [1, b.pos],
        [2, b.simState],
        [3, b.cellCsr],
        [4, b.exclCsr],
        [5, b.nlistCounts],
        [6, b.diag],
      ]),
      nlistScanBlocks: mkBg('bg_nlist_scan_blocks', p.scanBlocks, [
        [0, b.atomScanParams],
        [1, b.nlistCounts],
        [2, b.nlistOffsets],
        [3, b.scanBlockSums],
      ]),
      nlistScanTop: mkBg('bg_nlist_scan_top', p.scanTop, [
        [0, b.atomScanParams],
        [2, b.nlistOffsets],
        [3, b.scanBlockSums],
      ]),
      nlistScanAdd: mkBg('bg_nlist_scan_add', p.scanAdd, [
        [0, b.atomScanParams],
        [2, b.nlistOffsets],
        [3, b.scanBlockSums],
      ]),
      nlistCheckCap: mkBg('bg_nlist_check_cap', p.nlistCheckCap, [
        [0, b.uniforms],
        [2, b.nlistOffsets],
        [3, b.simState],
        [5, b.diag],
      ]),
      nlistFill: mkBg('bg_nlist_fill', p.nlistFill, [
        [0, b.uniforms],
        [1, b.pos],
        [2, b.simState],
        [3, b.cellCsr],
        [4, b.exclCsr],
        [5, b.nlistOffsets],
        [6, b.nlistIndices],
        [7, b.diag],
      ]),
      nlistSort: mkBg('bg_nlist_sort', p.nlistSort, [
        [0, b.uniforms],
        [2, b.simState],
        [5, b.nlistOffsets],
        [6, b.nlistIndices],
      ]),
      forceNb: mkBg('bg_force_nb', p.forceNb, [
        [0, b.uniforms],
        [1, b.pos],
        [2, b.simState],
        [3, b.nbPairParams],
        [4, b.nlistOffsets],
        [5, b.nlistIndices],
        [6, b.force],
        [7, b.reduceScratch],
        [8, b.diag],
      ]),
      forceExclCoul: mkBg('bg_force_excl_coul', p.forceExclCoul, [
        [0, b.uniforms],
        [1, b.pos],
        [2, b.simState],
        [3, b.exclCsr],
        [4, b.force],
        [5, b.reduceScratch],
        [6, b.diag],
      ]),
      forceBonds: mkBg('bg_force_bonds', p.forceBonds, [
        [0, b.uniforms],
        [1, b.pos],
        [2, b.simState],
        [3, b.bondsCsr],
        [4, b.bondsData],
        [5, b.force],
        [6, b.reduceScratch],
        [7, b.diag],
      ]),
      forceAngles: mkBg('bg_force_angles', p.forceAngles, [
        [0, b.uniforms],
        [1, b.pos],
        [2, b.simState],
        [3, b.anglesCsr],
        [4, b.anglesData],
        [5, b.force],
        [6, b.reduceScratch],
        [7, b.diag],
      ]),
      forceDihedralsProper: mkBg('bg_force_prop', p.forceDihedralsProper, [
        [0, b.uniforms],
        [1, b.pos],
        [2, b.simState],
        [3, b.propDihCsr],
        [4, b.propDihData],
        [5, b.force],
        [6, b.reduceScratch],
        [7, b.diag],
      ]),
      forceDihedralsImproper: mkBg('bg_force_imp', p.forceDihedralsImproper, [
        [0, b.uniforms],
        [1, b.pos],
        [2, b.simState],
        [3, b.impDihCsr],
        [4, b.impDihData],
        [5, b.force],
        [6, b.reduceScratch],
        [7, b.diag],
      ]),
      forcePairs14: mkBg('bg_force_p14', p.forcePairs14, [
        [0, b.uniforms],
        [1, b.pos],
        [2, b.simState],
        [3, b.pairs14Csr],
        [4, b.pairs14Data],
        [5, b.force],
        [6, b.reduceScratch],
        [7, b.diag],
      ]),
      settlePos: mkBg('bg_settle_pos', p.settlePos, [
        [0, b.uniforms],
        [1, b.pos],
        [2, b.posOld],
        [3, b.velImg],
        [4, b.simState],
        [5, b.settleData],
        [6, b.reduceScratch],
        [7, b.diag],
      ]),
      settleVel: mkBg('bg_settle_vel', p.settleVel, [
        [0, b.uniforms],
        [1, b.pos],
        [3, b.velImg],
        [4, b.simState],
        [5, b.settleData],
        [6, b.reduceScratch],
      ]),
      shakePos: mkBg('bg_shake_pos', p.shakePos, [
        [0, b.uniforms],
        [1, b.pos],
        [2, b.posOld],
        [3, b.velImg],
        [4, b.simState],
        [5, b.shakeOffsets],
        [6, b.shakeBonds],
        [7, b.reduceScratch],
        [8, b.diag],
      ]),
      rattleVel: mkBg('bg_rattle_vel', p.rattleVel, [
        [0, b.uniforms],
        [1, b.pos],
        [3, b.velImg],
        [4, b.simState],
        [5, b.shakeOffsets],
        [6, b.shakeBonds],
        [7, b.reduceScratch],
        [8, b.diag],
      ]),
      lincsPos: mkBg('bg_lincs_pos', p.lincsPos, [
        [0, b.uniforms],
        [1, b.pos],
        [2, b.posOld],
        [3, b.velImg],
        [4, b.simState],
        [5, b.lincsMeta],
        [6, b.lincsWork],
        [7, b.reduceScratch],
        [8, b.diag],
      ]),
      lincsVel: mkBg('bg_lincs_vel', p.lincsVel, [
        [0, b.uniforms],
        [1, b.pos],
        [3, b.velImg],
        [4, b.simState],
        [5, b.lincsMeta],
        [6, b.lincsWork],
        [7, b.reduceScratch],
        [8, b.diag],
      ]),
      pmeClearGrid: mkBg('bg_pme_clear', p.pmeClearGrid, [
        [1, b.pmeUniforms],
        [3, b.simState],
        [4, b.pmeGridI32],
      ]),
      pmeSpreadCharges: mkBg('bg_pme_spread', p.pmeSpreadCharges, [
        [0, b.uniforms],
        [1, b.pmeUniforms],
        [2, b.pos],
        [3, b.simState],
        [4, b.pmeGridI32],
        [10, b.diag],
      ]),
      pmeGridToComplex: mkBg('bg_pme_grid2cplx', p.pmeGridToComplex, [
        [1, b.pmeUniforms],
        [3, b.simState],
        [4, b.pmeGridI32],
        [5, b.fftBuf],
      ]),
      pmeRecipConv: mkBg('bg_pme_recip_conv', p.pmeRecipConv, [
        [0, b.uniforms],
        [1, b.pmeUniforms],
        [3, b.simState],
        [5, b.fftBuf],
        [6, b.pmeBmod],
        [8, b.reduceScratch],
      ]),
      pmeReducePass2: mkBg('bg_pme_reduce_p2', p.pmeReducePass2, [
        [0, b.uniforms],
        [1, b.pmeUniforms],
        [3, b.simState],
        [8, b.reduceScratch],
        [9, b.extState],
      ]),
      pmeGatherForces: mkBg('bg_pme_gather', p.pmeGatherForces, [
        [0, b.uniforms],
        [1, b.pmeUniforms],
        [2, b.pos],
        [3, b.simState],
        [5, b.fftBuf],
        [7, b.force],
        [10, b.diag],
      ]),
      fftFwdX: mkBg('bg_fft_fwd_x', p.stockhamFft1d, [
        [0, b.fftCfgFwdX],
        [1, b.fftBuf],
        [2, b.simState],
      ]),
      fftFwdY: mkBg('bg_fft_fwd_y', p.stockhamFft1d, [
        [0, b.fftCfgFwdY],
        [1, b.fftBuf],
        [2, b.simState],
      ]),
      fftFwdZ: mkBg('bg_fft_fwd_z', p.stockhamFft1d, [
        [0, b.fftCfgFwdZ],
        [1, b.fftBuf],
        [2, b.simState],
      ]),
      fftBwdZ: mkBg('bg_fft_bwd_z', p.stockhamFft1d, [
        [0, b.fftCfgBwdZ],
        [1, b.fftBuf],
        [2, b.simState],
      ]),
      fftBwdY: mkBg('bg_fft_bwd_y', p.stockhamFft1d, [
        [0, b.fftCfgBwdY],
        [1, b.fftBuf],
        [2, b.simState],
      ]),
      fftBwdX: mkBg('bg_fft_bwd_x', p.stockhamFft1d, [
        [0, b.fftCfgBwdX],
        [1, b.fftBuf],
        [2, b.simState],
      ]),
      baroPrCtrl: mkBg('bg_baro_pr_ctrl', p.baroPrCtrl, [
        [0, b.uniforms],
        [3, b.simState],
        [5, b.prState],
        [6, b.diag],
      ]),
      baroPrScaleMols: mkBg('bg_baro_pr_scale', p.baroPrScaleMols, [
        [0, b.uniforms],
        [1, b.pos],
        [2, b.velImg],
        [3, b.simState],
        [4, b.molCsr],
        [5, b.prState],
      ]),
      savePosOld: mkBg('bg_save_pos_old', p.savePosOld, [
        [0, b.uniforms],
        [1, b.pos],
        [2, b.posOld],
        [5, b.simState],
      ]),
      checkDispPass1: mkBg('bg_check_disp_pass1', p.checkDispPass1, [
        [0, b.uniforms],
        [1, b.pos],
        [4, b.ref],
        [5, b.simState],
        [7, b.reduceScratch],
      ]),
      thermoVrescaleCtrl: mkBg('bg_thermo_vrescale', p.thermoVrescaleCtrl, [
        [0, b.uniforms],
        [5, b.simState],
      ]),
      applyVelScale: mkBg('bg_apply_vel_scale', p.applyVelScale, [
        [0, b.uniforms],
        [3, b.velImg],
        [5, b.simState],
      ]),
      langevinOPre: mkBg('bg_langevin_pre', p.langevinOPre, [
        [0, b.uniforms],
        [3, b.velImg],
        [5, b.simState],
      ]),
      langevinOPost: mkBg('bg_langevin_post', p.langevinOPost, [
        [0, b.uniforms],
        [3, b.velImg],
        [5, b.simState],
      ]),
      baroCrescaleCtrl: mkBg('bg_baro_crescale', p.baroCrescaleCtrl, [
        [0, b.uniforms],
        [5, b.simState],
        [8, b.diag],
      ]),
      baroScaleMols: mkBg('bg_baro_scale_mols', p.baroScaleMols, [
        [0, b.uniforms],
        [1, b.pos],
        [3, b.velImg],
        [5, b.simState],
        [6, b.molCsr],
      ]),
      initVelMb: mkBg('bg_init_vel_mb', p.initVelMb, [
        [0, b.uniforms],
        [3, b.velImg],
      ]),
      vvStep1: mkBg('bg_vv_step1', p.vvStep1, [
        [0, b.uniforms],
        [1, b.pos],
        [2, b.velImg],
        [3, b.force],
        [4, b.ref],
        [5, b.simState],
        [6, b.reduceScratch],
        [7, b.diag],
      ]),
      vvStep2: mkBg('bg_vv_step2', p.vvStep2, [
        [0, b.uniforms],
        [2, b.velImg],
        [3, b.force],
        [5, b.simState],
        [6, b.reduceScratch],
        [7, b.diag],
      ]),
      evalKinOnly: mkBg('bg_eval_kin_only', p.evalKinOnly, [
        [0, b.uniforms],
        [2, b.velImg],
        [5, b.simState],
        [6, b.reduceScratch],
      ]),
      forceRebuildSetup: mkBg('bg_force_rebuild_setup', p.forceRebuildSetup, [
        [0, b.uniforms],
        [3, b.simState],
        [4, b.indirectArgs],
      ]),
      checkRebuildPass2: mkBg('bg_check_rebuild_pass2', p.checkRebuildPass2, [
        [0, b.uniforms],
        [1, b.reduceScratch],
        [3, b.simState],
        [4, b.indirectArgs],
      ]),
      reduceNbPass2: mkBg('bg_reduce_nb_pass2', p.reduceNbPass2, [
        [0, b.uniforms],
        [1, b.reduceScratch],
        [3, b.simState],
        [6, b.extState],
      ]),
      reduceExclPass2: mkRedTerm('bg_red_excl', b.redCfgExcl),
      reduceBondPass2: mkRedTerm('bg_red_bond', b.redCfgBond),
      reduceAnglePass2: mkRedTerm('bg_red_angle', b.redCfgAngle),
      reducePropPass2: mkRedTerm('bg_red_prop', b.redCfgProp),
      reduceImpPass2: mkRedTerm('bg_red_imp', b.redCfgImp),
      reducePairs14Pass2: mkRedTerm('bg_red_p14', b.redCfgPairs14),
      reduceCposSettlePass2: mkRedTerm('bg_red_cpos_settle', b.redCfgCposSettle),
      reduceCposShakePass2: mkRedTerm('bg_red_cpos_shake', b.redCfgCposShake),
      reduceCvelSettlePass2: mkRedTerm('bg_red_cvel_settle', b.redCfgCvelSettle),
      reduceCvelShakePass2: mkRedTerm('bg_red_cvel_shake', b.redCfgCvelShake),
      finalizeStepVirial: mkBg('bg_finalize_vir', p.finalizeStepVirial, [
        [0, b.uniforms],
        [3, b.simState],
        [6, b.extState],
      ]),
      reduceKinPass2: mkBg('bg_reduce_kin_pass2', p.reduceKinPass2, [
        [0, b.uniforms],
        [1, b.reduceScratch],
        [3, b.simState],
      ]),
      reduceKinPass2NoInc: mkBg('bg_reduce_kin_pass2_no_inc', p.reduceKinPass2NoInc, [
        [0, b.uniforms],
        [1, b.reduceScratch],
        [3, b.simState],
      ]),
    };
  }

  private encodeIndirectRebuild(pass: GPUComputePassEncoder, includeSnapshotRef = true): void {
    const p = this.pipelines;
    const bg = this.bg!;
    const ind = this.buffers!.indirectArgs;

    const runInd = (pipe: GPUComputePipeline, group: GPUBindGroup, offset: number) => {
      pass.setPipeline(pipe);
      pass.setBindGroup(0, group);
      pass.dispatchWorkgroupsIndirect(ind, offset);
    };

    if (includeSnapshotRef) {
      runInd(p.snapshotRef, bg.snapshotRef, IND_ATOMS_128);
    }
    runInd(p.cellZero, bg.cellZero, IND_CELLS_128);
    runInd(p.cellCount, bg.cellCount, IND_ATOMS_128);
    runInd(p.scanBlocks, bg.cellScanBlocks, IND_SCAN_CELL);
    runInd(p.scanTop, bg.cellScanTop, IND_SINGLE_WG);
    runInd(p.scanAdd, bg.cellScanAdd, IND_SCAN_CELL);
    runInd(p.cellScatter, bg.cellScatter, IND_ATOMS_128);
    runInd(p.cellSort, bg.cellSort, IND_CELLS_64);
    runInd(p.nlistCount, bg.nlistCount, IND_ATOMS_128);
    runInd(p.scanBlocks, bg.nlistScanBlocks, IND_SCAN_ATOM);
    runInd(p.scanTop, bg.nlistScanTop, IND_SINGLE_WG);
    runInd(p.scanAdd, bg.nlistScanAdd, IND_SCAN_ATOM);
    runInd(p.nlistCheckCap, bg.nlistCheckCap, IND_SINGLE_WG);
    runInd(p.nlistFill, bg.nlistFill, IND_ATOMS_128);
    runInd(p.nlistSort, bg.nlistSort, IND_ATOMS_64);
  }

  private encodeAllForces(pass: GPUComputePassEncoder): void {
    const p = this.pipelines;
    const bg = this.bg!;
    const atomWg128 = ceilDiv(this.nAtoms, 128);

    // 1. Non-bonded LJ + short-range Coulomb (resets force_buf & extState force accumulators)
    pass.setPipeline(p.forceNb);
    pass.setBindGroup(0, bg.forceNb);
    pass.dispatchWorkgroups(atomWg128);

    pass.setPipeline(p.reduceNbPass2);
    pass.setBindGroup(0, bg.reduceNbPass2);
    pass.dispatchWorkgroups(1);

    // 2. Excluded-pair & self Coulomb (GROMACS Reaction-Field / LAMMPS DSF / SPME -erf(beta*r)/r)
    if (
      this.coulMode === COUL_MODE_REACTION_FIELD ||
      this.coulMode === COUL_MODE_DSF ||
      this.coulMode === COUL_MODE_PME
    ) {
      pass.setPipeline(p.forceExclCoul);
      pass.setBindGroup(0, bg.forceExclCoul);
      pass.dispatchWorkgroups(atomWg128);
      pass.setPipeline(p.reduceTermPass2);
      pass.setBindGroup(0, bg.reduceExclPass2);
      pass.dispatchWorkgroups(1);
    }

    // 2b. SPME Reciprocal-Space Electrostatics (4th-order B-spline spread -> 3D Stockham FFT -> conv -> IFFT -> gather)
    if (this.coulMode === COUL_MODE_PME) {
      const nGrid = this.pmeGrid[0] * this.pmeGrid[1] * this.pmeGrid[2];
      const gridWg256 = ceilDiv(nGrid, 256);
      const gridWg128 = ceilDiv(nGrid, 128);

      pass.setPipeline(p.pmeClearGrid);
      pass.setBindGroup(0, bg.pmeClearGrid);
      pass.dispatchWorkgroups(gridWg256);

      pass.setPipeline(p.pmeSpreadCharges);
      pass.setBindGroup(0, bg.pmeSpreadCharges);
      pass.dispatchWorkgroups(atomWg128);

      pass.setPipeline(p.pmeGridToComplex);
      pass.setBindGroup(0, bg.pmeGridToComplex);
      pass.dispatchWorkgroups(gridWg256);

      // 3D Forward Stockham FFT (X -> Y -> Z)
      pass.setPipeline(p.stockhamFft1d);
      for (let d = 0; d < 3; d++) {
        const disp = this.pmeFftDispatches[d]!;
        pass.setBindGroup(0, bg[disp.bgKey]);
        pass.dispatchWorkgroups(disp.gx, disp.gy, 1);
      }

      // Reciprocal Green's function convolution + Pass-1/2 energy & virial + self & neutralizing background
      pass.setPipeline(p.pmeRecipConv);
      pass.setBindGroup(0, bg.pmeRecipConv);
      pass.dispatchWorkgroups(gridWg128);

      pass.setPipeline(p.pmeReducePass2);
      pass.setBindGroup(0, bg.pmeReducePass2);
      pass.dispatchWorkgroups(1);

      // 3D Inverse (Backward) Stockham FFT (Z -> Y -> X)
      pass.setPipeline(p.stockhamFft1d);
      for (let d = 3; d < 6; d++) {
        const disp = this.pmeFftDispatches[d]!;
        pass.setBindGroup(0, bg[disp.bgKey]);
        pass.dispatchWorkgroups(disp.gx, disp.gy, 1);
      }

      // Analytical B-spline derivative force gather F = -(H^-1)^T * (K * dE/du)
      pass.setPipeline(p.pmeGatherForces);
      pass.setBindGroup(0, bg.pmeGatherForces);
      pass.dispatchWorkgroups(atomWg128);
    }

    // 3. Atom-centric CSR bonded passes (only dispatched when term count > 0)
    if (this.nBonds > 0) {
      pass.setPipeline(p.forceBonds);
      pass.setBindGroup(0, bg.forceBonds);
      pass.dispatchWorkgroups(atomWg128);
      pass.setPipeline(p.reduceTermPass2);
      pass.setBindGroup(0, bg.reduceBondPass2);
      pass.dispatchWorkgroups(1);
    }
    if (this.nAngles > 0) {
      pass.setPipeline(p.forceAngles);
      pass.setBindGroup(0, bg.forceAngles);
      pass.dispatchWorkgroups(atomWg128);
      pass.setPipeline(p.reduceTermPass2);
      pass.setBindGroup(0, bg.reduceAnglePass2);
      pass.dispatchWorkgroups(1);
    }
    if (this.nPropDih > 0) {
      pass.setPipeline(p.forceDihedralsProper);
      pass.setBindGroup(0, bg.forceDihedralsProper);
      pass.dispatchWorkgroups(atomWg128);
      pass.setPipeline(p.reduceTermPass2);
      pass.setBindGroup(0, bg.reducePropPass2);
      pass.dispatchWorkgroups(1);
    }
    if (this.nImpDih > 0) {
      pass.setPipeline(p.forceDihedralsImproper);
      pass.setBindGroup(0, bg.forceDihedralsImproper);
      pass.dispatchWorkgroups(atomWg128);
      pass.setPipeline(p.reduceTermPass2);
      pass.setBindGroup(0, bg.reduceImpPass2);
      pass.dispatchWorkgroups(1);
    }
    if (this.nPairs14 > 0) {
      pass.setPipeline(p.forcePairs14);
      pass.setBindGroup(0, bg.forcePairs14);
      pass.dispatchWorkgroups(atomWg128);
      pass.setPipeline(p.reduceTermPass2);
      pass.setBindGroup(0, bg.reducePairs14Pass2);
      pass.dispatchWorkgroups(1);
    }
  }

  private encodePostForceVVStep2AndEnsemble(pass: GPUComputePassEncoder): void {
    const p = this.pipelines;
    const bg = this.bg!;
    const atomWg128 = ceilDiv(this.nAtoms, 128);
    const hasConstraints = this.nSettles > 0 || this.nShakeClusters > 0;
    const settleWg = ceilDiv(Math.max(1, this.nSettles), 128);
    const shakeWg = ceilDiv(Math.max(1, this.nShakeClusters), 128);

    // 5. Velocity Verlet Step 2 (second half-kick)
    pass.setPipeline(p.vvStep2);
    pass.setBindGroup(0, bg.vvStep2);
    pass.dispatchWorkgroups(atomWg128);

    // 6. Velocity constraints (SETTLE vel + RATTLE vel) + time-centered constraint virial
    if (hasConstraints) {
      if (this.nSettles > 0) {
        pass.setPipeline(p.settleVel);
        pass.setBindGroup(0, bg.settleVel);
        pass.dispatchWorkgroups(settleWg);
        pass.setPipeline(p.reduceTermPass2);
        pass.setBindGroup(0, bg.reduceCvelSettlePass2);
        pass.dispatchWorkgroups(1);
      }
      if (this.nShakeClusters > 0) {
        if (this.useLincs) {
          pass.setPipeline(p.lincsVel);
          pass.setBindGroup(0, bg.lincsVel);
        } else {
          pass.setPipeline(p.rattleVel);
          pass.setBindGroup(0, bg.rattleVel);
        }
        pass.dispatchWorkgroups(shakeWg);
        pass.setPipeline(p.reduceTermPass2);
        pass.setBindGroup(0, bg.reduceCvelShakePass2);
        pass.dispatchWorkgroups(1);
      }
      pass.setPipeline(p.finalizeStepVirial);
      pass.setBindGroup(0, bg.finalizeStepVirial);
      pass.dispatchWorkgroups(1);
    }

    // 7. Langevin second half-O step (OBABO) + velocity constraint projection
    if (this.thermoMode === THERMO_MODE_LANGEVIN) {
      pass.setPipeline(p.langevinOPost);
      pass.setBindGroup(0, bg.langevinOPost);
      pass.dispatchWorkgroups(atomWg128);
      if (this.nSettles > 0) {
        pass.setPipeline(p.settleVel);
        pass.setBindGroup(0, bg.settleVel);
        pass.dispatchWorkgroups(settleWg);
      }
      if (this.nShakeClusters > 0) {
        if (this.useLincs) {
          pass.setPipeline(p.lincsVel);
          pass.setBindGroup(0, bg.lincsVel);
        } else {
          pass.setPipeline(p.rattleVel);
          pass.setBindGroup(0, bg.rattleVel);
        }
        pass.dispatchWorkgroups(shakeWg);
      }
    }

    // 8. Re-evaluate kinetic tensor when velocities changed after vv_step2, then reduce & increment step
    if (hasConstraints || this.thermoMode === THERMO_MODE_LANGEVIN) {
      pass.setPipeline(p.evalKinOnly);
      pass.setBindGroup(0, bg.evalKinOnly);
      pass.dispatchWorkgroups(atomWg128);
    }
    pass.setPipeline(p.reduceKinPass2);
    pass.setBindGroup(0, bg.reduceKinPass2);
    pass.dispatchWorkgroups(1);

    // 9. GPU-side V-rescale thermostat (preserves velocity constraints identically).
    // Note: Barostat scaling runs in encodeOneVVStep prior to force evaluation so at every
    // complete-step boundary T, force_buf == F(pos(T), H(T)) identically (zero stale forces
    // and exact bitwise-identical mid-interval NPT checkpoint resume).
    if (this.thermoMode === THERMO_MODE_VRESCALE) {
      pass.setPipeline(p.thermoVrescaleCtrl);
      pass.setBindGroup(0, bg.thermoVrescaleCtrl);
      pass.dispatchWorkgroups(1);
      pass.setPipeline(p.applyVelScale);
      pass.setBindGroup(0, bg.applyVelScale);
      pass.dispatchWorkgroups(atomWg128);
      if (this.baroMode !== BARO_MODE_NONE) {
        // Re-reduce exact K(v_scaled) so next-step barostat P(T) is bitwise-identical across checkpoint resume.
        pass.setPipeline(p.evalKinOnly);
        pass.setBindGroup(0, bg.evalKinOnly);
        pass.dispatchWorkgroups(atomWg128);
        pass.setPipeline(p.reduceKinPass2NoInc);
        pass.setBindGroup(0, bg.reduceKinPass2NoInc);
        pass.dispatchWorkgroups(1);
      }
    }
  }

  private encodeOneVVStep(pass: GPUComputePassEncoder): void {
    const p = this.pipelines;
    const bg = this.bg!;
    const atomWg128 = ceilDiv(this.nAtoms, 128);
    const hasConstraints = this.nSettles > 0 || this.nShakeClusters > 0;
    const settleWg = ceilDiv(Math.max(1, this.nSettles), 128);
    const shakeWg = ceilDiv(Math.max(1, this.nShakeClusters), 128);

    // 0. OBABO Langevin first half-O step + velocity projection
    if (this.thermoMode === THERMO_MODE_LANGEVIN) {
      pass.setPipeline(p.langevinOPre);
      pass.setBindGroup(0, bg.langevinOPre);
      pass.dispatchWorkgroups(atomWg128);
      if (this.nSettles > 0) {
        pass.setPipeline(p.settleVel);
        pass.setBindGroup(0, bg.settleVel);
        pass.dispatchWorkgroups(settleWg);
      }
      if (this.nShakeClusters > 0) {
        if (this.useLincs) {
          pass.setPipeline(p.lincsVel);
          pass.setBindGroup(0, bg.lincsVel);
        } else {
          pass.setPipeline(p.rattleVel);
          pass.setBindGroup(0, bg.rattleVel);
        }
        pass.dispatchWorkgroups(shakeWg);
      }
    }

    // 1. Snapshot pos_old for SETTLE/SHAKE/LINCS if constrained, then Velocity Verlet Step 1
    if (hasConstraints) {
      pass.setPipeline(p.savePosOld);
      pass.setBindGroup(0, bg.savePosOld);
      pass.dispatchWorkgroups(atomWg128);
    }
    pass.setPipeline(p.vvStep1);
    pass.setBindGroup(0, bg.vvStep1);
    pass.dispatchWorkgroups(atomWg128);

    // 2. Position constraints (SETTLE pos + SHAKE/LINCS pos) + post-constraint MIC displacement check
    if (hasConstraints) {
      if (this.nSettles > 0) {
        pass.setPipeline(p.settlePos);
        pass.setBindGroup(0, bg.settlePos);
        pass.dispatchWorkgroups(settleWg);
        pass.setPipeline(p.reduceTermPass2);
        pass.setBindGroup(0, bg.reduceCposSettlePass2);
        pass.dispatchWorkgroups(1);
      }
      if (this.nShakeClusters > 0) {
        if (this.useLincs) {
          pass.setPipeline(p.lincsPos);
          pass.setBindGroup(0, bg.lincsPos);
        } else {
          pass.setPipeline(p.shakePos);
          pass.setBindGroup(0, bg.shakePos);
        }
        pass.dispatchWorkgroups(shakeWg);
        pass.setPipeline(p.reduceTermPass2);
        pass.setBindGroup(0, bg.reduceCposShakePass2);
        pass.dispatchWorkgroups(1);
      }
    }

    // 2b. GPU-side barostat (isotropic C-rescale or isotropic/anisotropic triclinic Parrinello-Rahman):
    //     Uses step-n pressure P(n) (still resident in sim_state) to deform H(n)->H(n+1) and scale
    //     molecule COMs rigidly BEFORE neighbor-list check & force evaluation at (pos(n+1), H(n+1)).
    if (this.baroMode === BARO_MODE_CRESCALE) {
      pass.setPipeline(p.baroCrescaleCtrl);
      pass.setBindGroup(0, bg.baroCrescaleCtrl);
      pass.dispatchWorkgroups(1);
      pass.setPipeline(p.baroScaleMols);
      pass.setBindGroup(0, bg.baroScaleMols);
      pass.dispatchWorkgroups(ceilDiv(this.nMolGroups, 128));
    } else if (this.baroMode === BARO_MODE_PR) {
      pass.setPipeline(p.baroPrCtrl);
      pass.setBindGroup(0, bg.baroPrCtrl);
      pass.dispatchWorkgroups(1);
      pass.setPipeline(p.baroPrScaleMols);
      pass.setBindGroup(0, bg.baroPrScaleMols);
      pass.dispatchWorkgroups(ceilDiv(this.nMolGroups, 128));
    }

    // Recompute MIC displacement Pass-1 whenever constraints or barostat moved atoms after vv_step1
    if (hasConstraints || this.baroMode !== BARO_MODE_NONE) {
      pass.setPipeline(p.checkDispPass1);
      pass.setBindGroup(0, bg.checkDispPass1);
      pass.dispatchWorkgroups(atomWg128);
    }

    // 3. Pass-2 max displacement + NPT box-change check & conditional indirect neighbor rebuild
    pass.setPipeline(p.checkRebuildPass2);
    pass.setBindGroup(0, bg.checkRebuildPass2);
    pass.dispatchWorkgroups(1);
    this.encodeIndirectRebuild(pass);

    // 4. Non-bonded + excluded Coulomb + atom-centric CSR bonded forces
    this.encodeAllForces(pass);

    // 5..10. VV Step 2 + velocity constraints + thermostat + barostat
    this.encodePostForceVVStep2AndEnsemble(pass);
  }

  private async growNeighborListAndClearAbort(requiredCap: number): Promise<void> {
    const b = this.buffers!;
    const newCap = Math.max(Math.ceil(requiredCap * 1.5), this.nlistCapacity * 2);
    const maxBytes = this.device.limits.maxStorageBufferBindingSize;
    if (newCap * 4 > maxBytes) {
      throw new Error(
        `Neighbor list growth to ${newCap} entries (${newCap * 4} B) exceeds device maxStorageBufferBindingSize (${maxBytes} B).`,
      );
    }

    b.nlistIndices.destroy();
    b.nlistIndices = this.device.createBuffer({
      label: 'nlist_indices',
      size: newCap * 4,
      usage: GPUBufferUsage.STORAGE,
    });
    this.nlistCapacity = newCap;

    this.device.queue.writeBuffer(b.simState, 126 * 4, new Uint32Array([1]));
    this.device.queue.writeBuffer(b.simState, 128 * 4, new Uint32Array([newCap]));
    this.device.queue.writeBuffer(b.simState, 131 * 4, new Uint32Array([0]));
    this.device.queue.writeBuffer(b.diag, 1 * 4, new Uint32Array([0]));
    this.rebuildBindGroups();
  }

  async evaluateStep0(): Promise<TelemetrySnapshot> {
    const p = this.pipelines;
    const atomWg128 = ceilDiv(this.nAtoms, 128);

    for (let attempt = 0; attempt < 4; attempt++) {
      const bg = this.bg!;
      const enc = this.device.createCommandEncoder({ label: 'step0_eval' });
      const pass = enc.beginComputePass();

      pass.setPipeline(p.forceRebuildSetup);
      pass.setBindGroup(0, bg.forceRebuildSetup);
      pass.dispatchWorkgroups(1);

      this.encodeIndirectRebuild(pass);
      this.encodeAllForces(pass);

      pass.setPipeline(p.evalKinOnly);
      pass.setBindGroup(0, bg.evalKinOnly);
      pass.dispatchWorkgroups(atomWg128);

      pass.setPipeline(p.reduceKinPass2NoInc);
      pass.setBindGroup(0, bg.reduceKinPass2NoInc);
      pass.dispatchWorkgroups(1);

      pass.end();
      this.device.queue.submit([enc.finish()]);

      const { telemetry, batchAborted } = await this.readTelemetryInternal(0);
      if (batchAborted && telemetry.watchdog.nlistOverflow > 0) {
        await this.growNeighborListAndClearAbort(telemetry.watchdog.requiredNlistCap);
        continue;
      }
      this.lastTelemetry = telemetry;
      this.renderStepBoundaryFrame();
      return telemetry;
    }
    throw new Error('Neighbor list overflow persisted after 4 buffer growths at step 0.');
  }

  async runSteps(
    totalSteps: number,
    sampleEvery = 0,
    fixedBatchSize?: number,
  ): Promise<{ samples: TelemetrySnapshot[]; finalTelemetry: TelemetrySnapshot; elapsedMs: number }> {
    if (!this.buffers || !this.bg) {
      throw new Error('No system loaded in WebGPUMDEngine.');
    }

    const samples: TelemetrySnapshot[] = [];
    const targetStep = this.currentStep + totalSteps;
    const tStart = performance.now();

    if (sampleEvery > 0 && this.lastTelemetry) {
      samples.push(this.lastTelemetry);
    }

    while (this.currentStep < targetStep) {
      const remaining = targetStep - this.currentStep;
      let batchSteps = fixedBatchSize
        ? Math.min(remaining, fixedBatchSize)
        : Math.min(remaining, this.currentBatchSize);

      if (sampleEvery > 0) {
        const nextSampleAt = Math.floor(this.currentStep / sampleEvery + 1) * sampleEvery;
        const stepsToSample = Math.max(1, nextSampleAt - this.currentStep);
        batchSteps = Math.min(batchSteps, stepsToSample);
      }

      const batchT0 = performance.now();
      const enc = this.device.createCommandEncoder({ label: `vv_batch_${batchSteps}` });
      const pass = enc.beginComputePass();
      for (let s = 0; s < batchSteps; s++) {
        this.encodeOneVVStep(pass);
      }
      pass.end();
      this.device.queue.submit([enc.finish()]);

      const { telemetry, batchAborted } = await this.readTelemetryInternal(0);
      const batchMs = performance.now() - batchT0;

      if (batchAborted && telemetry.watchdog.nlistOverflow > 0) {
        await this.growNeighborListAndClearAbort(telemetry.watchdog.requiredNlistCap);
        await this.finishInterruptedStep();
        continue;
      }

      this.currentStep = telemetry.step;
      const elapsedSec = Math.max(1e-6, (performance.now() - tStart) / 1000);
      const nsPerDay = ((this.currentStep * this.dtPs * 1e-3) / elapsedSec) * 86400;
      telemetry.nsPerDay = nsPerDay;
      telemetry.batchSize = batchSteps;
      this.lastTelemetry = telemetry;

      if (!fixedBatchSize) {
        if (batchMs < 12 && this.currentBatchSize < 64) {
          this.currentBatchSize = Math.min(64, Math.max(this.currentBatchSize + 1, Math.round(this.currentBatchSize * 1.5)));
        } else if (batchMs > 50 && this.currentBatchSize > 1) {
          this.currentBatchSize = Math.max(1, Math.floor(this.currentBatchSize * 0.6));
        }
      }

      if (sampleEvery > 0 && (this.currentStep % sampleEvery === 0 || this.currentStep === targetStep)) {
        samples.push(telemetry);
      }

      this.renderStepBoundaryFrame();

      if (
        telemetry.watchdog.nanInfDetected > 0 ||
        telemetry.watchdog.cellOverflow > 0 ||
        telemetry.watchdog.constraintNonconv > 0 ||
        telemetry.watchdog.pmeFixedOverflow > 0
      ) {
        throw new Error(
          `GPU watchdog triggered at step ${this.currentStep}: ${JSON.stringify(telemetry.watchdog)}`,
        );
      }
    }

    return {
      samples,
      finalTelemetry: this.lastTelemetry!,
      elapsedMs: performance.now() - tStart,
    };
  }

  private async finishInterruptedStep(): Promise<void> {
    const p = this.pipelines;
    const bg = this.bg!;
    const enc = this.device.createCommandEncoder({ label: 'recover_interrupted_step' });
    const pass = enc.beginComputePass();

    pass.setPipeline(p.forceRebuildSetup);
    pass.setBindGroup(0, bg.forceRebuildSetup);
    pass.dispatchWorkgroups(1);

    this.encodeIndirectRebuild(pass);
    this.encodeAllForces(pass);
    this.encodePostForceVVStep2AndEnsemble(pass);

    pass.end();
    this.device.queue.submit([enc.finish()]);
    const { telemetry, batchAborted } = await this.readTelemetryInternal(0);
    if (batchAborted) {
      throw new Error('Failed to recover interrupted step after neighbor list buffer growth.');
    }
    this.currentStep = telemetry.step;
    this.lastTelemetry = telemetry;
  }

  private async readTelemetryInternal(nsPerDay: number): Promise<{
    telemetry: TelemetrySnapshot;
    batchAborted: boolean;
  }> {
    const b = this.buffers!;
    const enc = this.device.createCommandEncoder({ label: 'read_telemetry' });
    enc.copyBufferToBuffer(b.simState, 0, b.simStateRead, 0, SIM_STATE_BYTES);
    enc.copyBufferToBuffer(b.extState, 0, b.extStateRead, 0, EXT_STATE_BYTES);
    enc.copyBufferToBuffer(b.diag, 0, b.diagRead, 0, DIAG_BYTES);
    this.device.queue.submit([enc.finish()]);

    await Promise.all([
      b.simStateRead.mapAsync(GPUMapMode.READ),
      b.extStateRead.mapAsync(GPUMapMode.READ),
      b.diagRead.mapAsync(GPUMapMode.READ),
    ]);

    const stateCopy = b.simStateRead.getMappedRange().slice(0);
    const extCopy = b.extStateRead.getMappedRange().slice(0);
    const diagCopy = b.diagRead.getMappedRange().slice(0);
    b.simStateRead.unmap();
    b.extStateRead.unmap();
    b.diagRead.unmap();

    const sf = new Float32Array(stateCopy);
    const su = new Uint32Array(stateCopy);
    const ef = new Float32Array(extCopy);
    const du = new Uint32Array(diagCopy);

    // Active dynamic upper-triangular box matrix H = [lx, ly, lz, xy, xz, yz] (nm)
    const lx = combineDFToF64(sf[0]!, sf[12]!);
    const ly = combineDFToF64(sf[5]!, sf[17]!);
    const lz = combineDFToF64(sf[10]!, sf[22]!);
    const xy = combineDFToF64(sf[4]!, sf[16]!);
    const xz = combineDFToF64(sf[8]!, sf[20]!);
    const yz = combineDFToF64(sf[9]!, sf[21]!);
    const boxHNm: [number, number, number, number, number, number] = [lx, ly, lz, xy, xz, yz];
    const volumeNm3 = lx * ly * lz;
    const densityKgM3 = (this.totalMassAmu * (PRESSURE_FAC_BAR_PER_KJ_MOL_NM3 / 10.0)) / volumeNm3;

    const eLj = combineDFToF64(sf[72]!, sf[73]!);
    const eCoulSr = combineDFToF64(sf[74]!, sf[75]!);
    const eBonded = combineDFToF64(sf[78]!, sf[79]!);
    const eKin = combineDFToF64(sf[80]!, sf[81]!);
    const ePot = combineDFToF64(sf[82]!, sf[83]!);
    const eTot = ePot + eKin;

    const readTensor6 = (arr: Float32Array, base: number): [number, number, number, number, number, number] => [
      combineDFToF64(arr[base + 0]!, arr[base + 4]!),
      combineDFToF64(arr[base + 1]!, arr[base + 5]!),
      combineDFToF64(arr[base + 2]!, arr[base + 6]!),
      combineDFToF64(arr[base + 3]!, arr[base + 7]!),
      combineDFToF64(arr[base + 8]!, arr[base + 9]!),
      combineDFToF64(arr[base + 10]!, arr[base + 11]!),
    ];

    const virialKjMol = readTensor6(sf, 84);
    const kineticTensorKjMol = readTensor6(sf, 96);

    const energyTerms: EnergyBreakdown = {
      ljSrKjMol: combineDFToF64(ef[0]!, ef[1]!),
      coulSrKjMol: combineDFToF64(ef[2]!, ef[3]!),
      bondKjMol: combineDFToF64(ef[4]!, ef[5]!),
      angleKjMol: combineDFToF64(ef[6]!, ef[7]!),
      dihedralProperKjMol: combineDFToF64(ef[8]!, ef[9]!),
      dihedralImproperKjMol: combineDFToF64(ef[10]!, ef[11]!),
      lj14KjMol: combineDFToF64(ef[12]!, ef[13]!),
      coul14KjMol: combineDFToF64(ef[14]!, ef[15]!),
      coulExclKjMol: combineDFToF64(ef[16]!, ef[17]!),
      coulLrKjMol: combineDFToF64(ef[18]!, ef[19]!),
    };
    const virialForceKjMol = readTensor6(ef, 20);
    const virialConstrPosKjMol = readTensor6(ef, 32);
    const virialConstrVelKjMol = readTensor6(ef, 44);

    const stepLo = su[124]!;
    const stepHi = su[125]!;
    const step = stepLo + stepHi * 4294967296;
    const rebuildCount = su[127]!;
    const nlistEntries = su[129]!;
    const batchAborted = su[131]! !== 0;

    const temperatureK = (2.0 * eKin) / (this.nDof * this.kbConst);
    const traceW = virialKjMol[0] + virialKjMol[1] + virialKjMol[2];
    const traceK = kineticTensorKjMol[0] + kineticTensorKjMol[1] + kineticTensorKjMol[2];
    const pScale = this.pressureFac / (3.0 * volumeNm3);
    const pTensorScale = this.pressureFac / volumeNm3;
    const pressureTensorBar: [number, number, number, number, number, number] = [
      pTensorScale * (2.0 * kineticTensorKjMol[0] + virialKjMol[0]),
      pTensorScale * (2.0 * kineticTensorKjMol[1] + virialKjMol[1]),
      pTensorScale * (2.0 * kineticTensorKjMol[2] + virialKjMol[2]),
      pTensorScale * (2.0 * kineticTensorKjMol[3] + virialKjMol[3]),
      pTensorScale * (2.0 * kineticTensorKjMol[4] + virialKjMol[4]),
      pTensorScale * (2.0 * kineticTensorKjMol[5] + virialKjMol[5]),
    ];
    const pressureKinBar = pScale * (2.0 * traceK);
    const pressureVirBar = pScale * traceW;
    const pressureBar = pressureKinBar + pressureVirBar;

    const watchdog: WatchdogFlags = {
      cellOverflow: du[0]!,
      nlistOverflow: du[1]!,
      pmeFixedOverflow: du[2]!,
      constraintNonconv: du[3]!,
      nanInfDetected: du[4]!,
      maxNlistDegree: du[5]!,
      requiredNlistCap: du[6]!,
    };

    const telemetry: TelemetrySnapshot = {
      step,
      timePs: step * this.dtPs,
      ePotKjMol: ePot,
      eLjKjMol: eLj,
      eCoulSrKjMol: eCoulSr,
      eBondedKjMol: eBonded,
      eKinKjMol: eKin,
      eTotKjMol: eTot,
      temperatureK,
      pressureBar,
      pressureKinBar,
      pressureVirBar,
      pressureTensorBar,
      boxLengthsNm: [lx, ly, lz],
      boxHNm,
      volumeNm3,
      densityKgM3,
      nDof: this.nDof,
      energyTerms,
      virialKjMol,
      virialForceKjMol,
      virialConstrPosKjMol,
      virialConstrVelKjMol,
      kineticTensorKjMol,
      rebuildCount,
      nlistEntries,
      batchSize: this.currentBatchSize,
      nsPerDay,
      watchdog,
    };

    if (!batchAborted) {
      const last = this.virialHistory[this.virialHistory.length - 1];
      if (!last || last.step !== step) {
        this.virialHistory.push({
          step,
          pressureBar,
          virialKjMol: [...virialKjMol],
        });
        if (this.virialHistory.length > WebGPUMDEngine.MAX_VIRIAL_HISTORY) {
          this.virialHistory.shift();
        }
      }
    }

    return { telemetry, batchAborted };
  }

  /**
   * Reads minimal adapter-independent GPU state needed to emit a `VMDCHK01` binary checkpoint:
   * pos_hi/lo, vel_hi/lo, img, r_ref_hi/lo, box H_hi/lo, box_ref H_ref_hi/lo, H^-1,
   * thermo/baro state, PR box velocities, virial/pressure history, step, rebuild_count, Philox counters.
   */
  async captureCheckpointRaw(): Promise<{ raw: CheckpointRawState; telemetry: TelemetrySnapshot }> {
    if (!this.buffers) {
      throw new Error('No system loaded.');
    }
    const b = this.buffers;
    const n = this.nAtoms;
    const posBytes = n * 32;
    const velBytes = n * 48;
    const refBytes = n * 32;
    const prVhBytes = 48; // vh0, vh1, vh2 (12 u32)

    const mkRead = (size: number) =>
      this.device.createBuffer({
        size,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });

    const posRead = mkRead(posBytes);
    const velRead = mkRead(velBytes);
    const refRead = mkRead(refBytes);
    const stateRead = mkRead(SIM_STATE_BYTES);
    const prRead = mkRead(prVhBytes);

    const enc = this.device.createCommandEncoder({ label: 'capture_checkpoint_raw' });
    enc.copyBufferToBuffer(b.pos, 0, posRead, 0, posBytes);
    enc.copyBufferToBuffer(b.velImg, 0, velRead, 0, velBytes);
    enc.copyBufferToBuffer(b.ref, 0, refRead, 0, refBytes);
    enc.copyBufferToBuffer(b.simState, 0, stateRead, 0, SIM_STATE_BYTES);
    enc.copyBufferToBuffer(b.prState, 0, prRead, 0, prVhBytes);
    this.device.queue.submit([enc.finish()]);

    const [{ telemetry }] = await Promise.all([
      this.readTelemetryInternal(this.lastTelemetry?.nsPerDay ?? 0),
      posRead.mapAsync(GPUMapMode.READ),
      velRead.mapAsync(GPUMapMode.READ),
      refRead.mapAsync(GPUMapMode.READ),
      stateRead.mapAsync(GPUMapMode.READ),
      prRead.mapAsync(GPUMapMode.READ),
    ]);

    const posU32 = new Uint32Array(posRead.getMappedRange().slice(0));
    const velSlice = velRead.getMappedRange().slice(0);
    const velU32 = new Uint32Array(velSlice);
    const velI32 = new Int32Array(velSlice);
    const refU32 = new Uint32Array(refRead.getMappedRange().slice(0));
    const su = new Uint32Array(stateRead.getMappedRange().slice(0));
    const prU32 = new Uint32Array(prRead.getMappedRange().slice(0));

    posRead.unmap();
    velRead.unmap();
    refRead.unmap();
    stateRead.unmap();
    prRead.unmap();
    posRead.destroy();
    velRead.destroy();
    refRead.destroy();
    stateRead.destroy();
    prRead.destroy();

    const posHiU32 = new Uint32Array(n * 3);
    const posLoU32 = new Uint32Array(n * 3);
    const velHiU32 = new Uint32Array(n * 3);
    const velLoU32 = new Uint32Array(n * 3);
    const imgI32 = new Int32Array(n * 3);
    const rRefHiU32 = new Uint32Array(n * 3);
    const rRefLoU32 = new Uint32Array(n * 3);

    for (let i = 0; i < n; i++) {
      const p = i * 8;
      posHiU32[i * 3 + 0] = posU32[p + 0]!;
      posHiU32[i * 3 + 1] = posU32[p + 1]!;
      posHiU32[i * 3 + 2] = posU32[p + 2]!;
      posLoU32[i * 3 + 0] = posU32[p + 4]!;
      posLoU32[i * 3 + 1] = posU32[p + 5]!;
      posLoU32[i * 3 + 2] = posU32[p + 6]!;

      const v = i * 12;
      velHiU32[i * 3 + 0] = velU32[v + 0]!;
      velHiU32[i * 3 + 1] = velU32[v + 1]!;
      velHiU32[i * 3 + 2] = velU32[v + 2]!;
      velLoU32[i * 3 + 0] = velU32[v + 4]!;
      velLoU32[i * 3 + 1] = velU32[v + 5]!;
      velLoU32[i * 3 + 2] = velU32[v + 6]!;
      imgI32[i * 3 + 0] = velI32[v + 8]!;
      imgI32[i * 3 + 1] = velI32[v + 9]!;
      imgI32[i * 3 + 2] = velI32[v + 10]!;

      const r = i * 8;
      rRefHiU32[i * 3 + 0] = refU32[r + 0]!;
      rRefHiU32[i * 3 + 1] = refU32[r + 1]!;
      rRefHiU32[i * 3 + 2] = refU32[r + 2]!;
      rRefLoU32[i * 3 + 0] = refU32[r + 4]!;
      rRefLoU32[i * 3 + 1] = refU32[r + 5]!;
      rRefLoU32[i * 3 + 2] = refU32[r + 6]!;
    }

    const extractMat9 = (base: number) =>
      Uint32Array.from([
        su[base + 0]!, su[base + 1]!, su[base + 2]!,
        su[base + 4]!, su[base + 5]!, su[base + 6]!,
        su[base + 8]!, su[base + 9]!, su[base + 10]!,
      ]);

    const hColHiBits = extractMat9(0);
    const hColLoBits = extractMat9(12);
    const hrefColHiBits = extractMat9(48);
    const hrefColLoBits = extractMat9(60);
    const thermoBaroBits = Uint32Array.from([su[108]!, su[109]!, su[110]!, su[111]!]);
    const hinvBits = Uint32Array.from([
      su[24]!, su[25]!, su[26]!, su[29]!, su[30]!, su[34]!,
      su[36]!, su[37]!, su[38]!, su[41]!, su[42]!, su[46]!,
      su[27]!, // ws_r2_bound
    ]);

    const stepLo = su[124]!;
    const stepHi = su[125]!;
    const step = stepLo + stepHi * 4294967296;
    const rebuildCount = su[127]!;

    const raw: CheckpointRawState = {
      version: 1,
      flags: this.simFlags,
      nAtoms: n,
      step,
      rebuildCount,
      prngSeed: [this.prngSeed[0], this.prngSeed[1]],
      prngStep: step,
      hColHiBits,
      hColLoBits,
      hrefColHiBits,
      hrefColLoBits,
      thermoBaroBits,
      posHiU32,
      posLoU32,
      velHiU32,
      velLoU32,
      imgI32,
      rRefHiU32,
      rRefLoU32,
      prVhBits: prU32.slice(0, 12),
      hinvBits,
      virialHistory: this.virialHistory.map((e) => ({
        step: e.step,
        pressureBar: e.pressureBar,
        virialKjMol: [...e.virialKjMol],
      })),
    };

    this.lastTelemetry = telemetry;
    return { raw, telemetry };
  }

  /**
   * Restores a SHA-256-verified checkpoint onto the active GPU device following the exact
   * reproducibility contract in ARCHITECTURE.md Section 5.1:
   *   1. Reconstructs the initial neighbor list FROM `(r_ref, box_ref)` (NOT from `pos(T)`!)
   *      sorted ascending by `neighbor_atom_id`, preserving exact rebuild timing & pair lists.
   *   2. Uploads exact `pos_hi/lo`, `vel_hi/lo`, `img`, `r_ref_hi/lo`, `H`, `H_ref`, `H^-1`,
   *      thermostat/barostat/PR state, step, rebuild counter, and Philox PRNG seed.
   *   3. Deterministically recomputes `F(T)` and energies prior to step `T+1`'s first half-kick.
   */
  async restoreCheckpointRaw(raw: CheckpointRawState): Promise<TelemetrySnapshot> {
    if (!this.buffers || !this.bg) {
      throw new Error('No system topology loaded; call loadSystem() before restoreCheckpointRaw().');
    }
    const n = this.nAtoms;
    if (raw.nAtoms !== n) {
      throw new Error(`Checkpoint nAtoms=${raw.nAtoms} does not match loaded system nAtoms=${n}.`);
    }

    const q = this.device.queue;
    const b = this.buffers;

    // Restore Philox seed in SimUniforms (byte offset 13*4 = 52)
    this.prngSeed = [raw.prngSeed[0] >>> 0, raw.prngSeed[1] >>> 0];
    q.writeBuffer(b.uniforms, 13 * 4, new Uint32Array([this.prngSeed[0], this.prngSeed[1]]));

    const u32ToF32 = (bits: number): number => {
      U32_SCRATCH_VIEW[0] = bits >>> 0;
      return F32_SCRATCH_VIEW[0]!;
    };
    const mat9ToBoxH6 = (hi: Uint32Array, lo: Uint32Array): [number, number, number, number, number, number] => [
      combineDFToF64(u32ToF32(hi[0]!), u32ToF32(lo[0]!)), // lx
      combineDFToF64(u32ToF32(hi[4]!), u32ToF32(lo[4]!)), // ly
      combineDFToF64(u32ToF32(hi[8]!), u32ToF32(lo[8]!)), // lz
      combineDFToF64(u32ToF32(hi[3]!), u32ToF32(lo[3]!)), // xy
      combineDFToF64(u32ToF32(hi[6]!), u32ToF32(lo[6]!)), // xz
      combineDFToF64(u32ToF32(hi[7]!), u32ToF32(lo[7]!)), // yz
    ];
    const writeMat9 = (dstU32: Uint32Array, base: number, src: Uint32Array) => {
      dstU32[base + 0] = src[0]!; dstU32[base + 1] = src[1]!; dstU32[base + 2] = src[2]!; dstU32[base + 3] = 0;
      dstU32[base + 4] = src[3]!; dstU32[base + 5] = src[4]!; dstU32[base + 6] = src[5]!; dstU32[base + 7] = 0;
      dstU32[base + 8] = src[6]!; dstU32[base + 9] = src[7]!; dstU32[base + 10] = src[8]!; dstU32[base + 11] = 0;
    };

    // Pack AtomPosDF with r_ref coordinates for Step-1 neighbor-list reconstruction
    const refAsPosRaw = new ArrayBuffer(n * 32);
    const refAsPosU32 = new Uint32Array(refAsPosRaw);
    const refAsPosF32 = new Float32Array(refAsPosRaw);
    for (let i = 0; i < n; i++) {
      const p = i * 8;
      refAsPosU32[p + 0] = raw.rRefHiU32[i * 3 + 0]!;
      refAsPosU32[p + 1] = raw.rRefHiU32[i * 3 + 1]!;
      refAsPosU32[p + 2] = raw.rRefHiU32[i * 3 + 2]!;
      refAsPosF32[p + 3] = this.topologyCharges[i]!;
      refAsPosU32[p + 4] = raw.rRefLoU32[i * 3 + 0]!;
      refAsPosU32[p + 5] = raw.rRefLoU32[i * 3 + 1]!;
      refAsPosU32[p + 6] = raw.rRefLoU32[i * 3 + 2]!;
      refAsPosU32[p + 7] = this.topologyAtomTypes[i]!;
    }

    // Build temporary SimState with H = H_ref and H^-1 = H_ref^-1 for neighbor-list build
    const hrefGeom = computeBoxGeometry(mat9ToBoxH6(raw.hrefColHiBits, raw.hrefColLoBits));
    const [ri00Hi, ri00Lo] = splitF64ToDF(hrefGeom.hInvRows[0][0]);
    const [ri01Hi, ri01Lo] = splitF64ToDF(hrefGeom.hInvRows[0][1]);
    const [ri02Hi, ri02Lo] = splitF64ToDF(hrefGeom.hInvRows[0][2]);
    const [ri11Hi, ri11Lo] = splitF64ToDF(hrefGeom.hInvRows[1][1]);
    const [ri12Hi, ri12Lo] = splitF64ToDF(hrefGeom.hInvRows[1][2]);
    const [ri22Hi, ri22Lo] = splitF64ToDF(hrefGeom.hInvRows[2][2]);

    const writeTempRefSimState = () => {
      const tmpRaw = new ArrayBuffer(SIM_STATE_BYTES);
      const tmpU32 = new Uint32Array(tmpRaw);
      const tmpF32 = new Float32Array(tmpRaw);
      writeMat9(tmpU32, 0, raw.hrefColHiBits);
      writeMat9(tmpU32, 12, raw.hrefColLoBits);
      tmpF32[24] = ri00Hi; tmpF32[25] = ri01Hi; tmpF32[26] = ri02Hi; tmpF32[27] = hrefGeom.wsR2Bound;
      tmpF32[29] = ri11Hi; tmpF32[30] = ri12Hi;
      tmpF32[34] = ri22Hi;
      tmpF32[36] = ri00Lo; tmpF32[37] = ri01Lo; tmpF32[38] = ri02Lo;
      tmpF32[41] = ri11Lo; tmpF32[42] = ri12Lo;
      tmpF32[46] = ri22Lo;
      writeMat9(tmpU32, 48, raw.hrefColHiBits);
      writeMat9(tmpU32, 60, raw.hrefColLoBits);
      tmpU32[126] = 1; // rebuild_needed = 1
      tmpU32[128] = this.nlistCapacity;
      q.writeBuffer(b.simState, 0, tmpRaw);
      q.writeBuffer(b.diag, 0, new Uint32Array(16));
    };

    q.writeBuffer(b.pos, 0, refAsPosRaw);
    writeTempRefSimState();

    // Step 1: Reconstruct sorted CSR neighbor list strictly from (r_ref, box_ref) without mutating ref_buf
    let reconstructedEntries = 0;
    let rebuiltOk = false;
    for (let attempt = 0; attempt < 4; attempt++) {
      const enc = this.device.createCommandEncoder({ label: 'resume_rebuild_from_ref' });
      const pass = enc.beginComputePass();
      pass.setPipeline(this.pipelines.forceRebuildSetup);
      pass.setBindGroup(0, this.bg.forceRebuildSetup);
      pass.dispatchWorkgroups(1);
      this.encodeIndirectRebuild(pass, /* includeSnapshotRef = */ false);
      pass.end();
      q.submit([enc.finish()]);

      const { telemetry, batchAborted } = await this.readTelemetryInternal(0);
      if (batchAborted && telemetry.watchdog.nlistOverflow > 0) {
        await this.growNeighborListAndClearAbort(telemetry.watchdog.requiredNlistCap);
        writeTempRefSimState();
        continue;
      }
      reconstructedEntries = telemetry.nlistEntries;
      rebuiltOk = true;
      break;
    }
    if (!rebuiltOk) {
      throw new Error('Failed to reconstruct neighbor list from checkpoint (r_ref, box_ref).');
    }

    // Step 2: Upload exact pos(T), vel_img(T), r_ref(T), PR box velocities, and SimState(T)
    const posRaw = new ArrayBuffer(n * 32);
    const posU32 = new Uint32Array(posRaw);
    const posF32 = new Float32Array(posRaw);
    const velRaw = new ArrayBuffer(n * 48);
    const velU32 = new Uint32Array(velRaw);
    const velF32 = new Float32Array(velRaw);
    const velI32 = new Int32Array(velRaw);
    const refRaw = new ArrayBuffer(n * 32);
    const refU32 = new Uint32Array(refRaw);

    for (let i = 0; i < n; i++) {
      const p = i * 8;
      posU32[p + 0] = raw.posHiU32[i * 3 + 0]!;
      posU32[p + 1] = raw.posHiU32[i * 3 + 1]!;
      posU32[p + 2] = raw.posHiU32[i * 3 + 2]!;
      posF32[p + 3] = this.topologyCharges[i]!;
      posU32[p + 4] = raw.posLoU32[i * 3 + 0]!;
      posU32[p + 5] = raw.posLoU32[i * 3 + 1]!;
      posU32[p + 6] = raw.posLoU32[i * 3 + 2]!;
      posU32[p + 7] = this.topologyAtomTypes[i]!;

      const v = i * 12;
      velU32[v + 0] = raw.velHiU32[i * 3 + 0]!;
      velU32[v + 1] = raw.velHiU32[i * 3 + 1]!;
      velU32[v + 2] = raw.velHiU32[i * 3 + 2]!;
      velF32[v + 3] = this.topologyInvMasses[i]!;
      velU32[v + 4] = raw.velLoU32[i * 3 + 0]!;
      velU32[v + 5] = raw.velLoU32[i * 3 + 1]!;
      velU32[v + 6] = raw.velLoU32[i * 3 + 2]!;
      velF32[v + 7] = this.topologyMasses[i]!;
      velI32[v + 8] = raw.imgI32[i * 3 + 0]!;
      velI32[v + 9] = raw.imgI32[i * 3 + 1]!;
      velI32[v + 10] = raw.imgI32[i * 3 + 2]!;
      velI32[v + 11] = this.topologyMolIds[i]!;

      const r = i * 8;
      refU32[r + 0] = raw.rRefHiU32[i * 3 + 0]!;
      refU32[r + 1] = raw.rRefHiU32[i * 3 + 1]!;
      refU32[r + 2] = raw.rRefHiU32[i * 3 + 2]!;
      refU32[r + 3] = 0;
      refU32[r + 4] = raw.rRefLoU32[i * 3 + 0]!;
      refU32[r + 5] = raw.rRefLoU32[i * 3 + 1]!;
      refU32[r + 6] = raw.rRefLoU32[i * 3 + 2]!;
      refU32[r + 7] = 0;
    }

    const stateRaw = new ArrayBuffer(SIM_STATE_BYTES);
    const stateU32 = new Uint32Array(stateRaw);
    const stateF32 = new Float32Array(stateRaw);
    writeMat9(stateU32, 0, raw.hColHiBits);
    writeMat9(stateU32, 12, raw.hColLoBits);
    if (raw.hinvBits.length >= 13 && raw.hinvBits[0]! !== 0) {
      stateU32[24] = raw.hinvBits[0]!; stateU32[25] = raw.hinvBits[1]!; stateU32[26] = raw.hinvBits[2]!;
      stateU32[29] = raw.hinvBits[3]!; stateU32[30] = raw.hinvBits[4]!;
      stateU32[34] = raw.hinvBits[5]!;
      stateU32[36] = raw.hinvBits[6]!; stateU32[37] = raw.hinvBits[7]!; stateU32[38] = raw.hinvBits[8]!;
      stateU32[41] = raw.hinvBits[9]!; stateU32[42] = raw.hinvBits[10]!;
      stateU32[46] = raw.hinvBits[11]!;
      stateU32[27] = raw.hinvBits[12]!; // ws_r2_bound
    } else {
      const hGeom = computeBoxGeometry(mat9ToBoxH6(raw.hColHiBits, raw.hColLoBits));
      const [i00Hi, i00Lo] = splitF64ToDF(hGeom.hInvRows[0][0]);
      const [i01Hi, i01Lo] = splitF64ToDF(hGeom.hInvRows[0][1]);
      const [i02Hi, i02Lo] = splitF64ToDF(hGeom.hInvRows[0][2]);
      const [i11Hi, i11Lo] = splitF64ToDF(hGeom.hInvRows[1][1]);
      const [i12Hi, i12Lo] = splitF64ToDF(hGeom.hInvRows[1][2]);
      const [i22Hi, i22Lo] = splitF64ToDF(hGeom.hInvRows[2][2]);
      stateF32[24] = i00Hi; stateF32[25] = i01Hi; stateF32[26] = i02Hi; stateF32[27] = hGeom.wsR2Bound;
      stateF32[29] = i11Hi; stateF32[30] = i12Hi;
      stateF32[34] = i22Hi;
      stateF32[36] = i00Lo; stateF32[37] = i01Lo; stateF32[38] = i02Lo;
      stateF32[41] = i11Lo; stateF32[42] = i12Lo;
      stateF32[46] = i22Lo;
    }
    writeMat9(stateU32, 48, raw.hrefColHiBits);
    writeMat9(stateU32, 60, raw.hrefColLoBits);
    stateU32[108] = raw.thermoBaroBits[0]!;
    stateU32[109] = raw.thermoBaroBits[1]!;
    stateU32[110] = raw.thermoBaroBits[2]!;
    stateU32[111] = raw.thermoBaroBits[3]!;

    const stepLo = raw.step >>> 0;
    const stepHi = Math.floor(raw.step / 4294967296) >>> 0;
    stateU32[124] = stepLo;
    stateU32[125] = stepHi;
    stateU32[126] = 0; // rebuild_needed = 0 (mid-interval neighbor list already reconstructed!)
    stateU32[127] = raw.rebuildCount >>> 0;
    stateU32[128] = this.nlistCapacity;
    stateU32[129] = reconstructedEntries >>> 0;
    stateU32[130] = 0;
    stateU32[131] = 0;

    q.writeBuffer(b.pos, 0, posRaw);
    q.writeBuffer(b.posOld, 0, posRaw);
    q.writeBuffer(b.velImg, 0, velRaw);
    q.writeBuffer(b.ref, 0, refRaw);
    q.writeBuffer(b.simState, 0, stateRaw);
    q.writeBuffer(b.extState, 0, new Uint8Array(EXT_STATE_BYTES));
    q.writeBuffer(b.diag, 0, new Uint32Array(16));
    if (raw.prVhBits.length >= 12) {
      const prArr = new Uint32Array(12);
      prArr.set(raw.prVhBits.subarray(0, 12));
      q.writeBuffer(b.prState, 0, prArr);
    }

    // Step 3: Deterministically recompute F(T) and energies prior to step T+1's first VV half-kick
    const atomWg128 = ceilDiv(n, 128);
    const enc = this.device.createCommandEncoder({ label: 'resume_recompute_forces_T' });
    const pass = enc.beginComputePass();
    this.encodeAllForces(pass);
    pass.setPipeline(this.pipelines.evalKinOnly);
    pass.setBindGroup(0, this.bg.evalKinOnly);
    pass.dispatchWorkgroups(atomWg128);
    pass.setPipeline(this.pipelines.reduceKinPass2NoInc);
    pass.setBindGroup(0, this.bg.reduceKinPass2NoInc);
    pass.dispatchWorkgroups(1);
    pass.end();
    q.submit([enc.finish()]);

    // Restore virial history ring buffer before reading telemetry
    this.virialHistory = raw.virialHistory.map((e) => ({
      step: e.step,
      pressureBar: e.pressureBar,
      virialKjMol: [...e.virialKjMol],
    }));

    const { telemetry } = await this.readTelemetryInternal(0);
    this.currentStep = raw.step;
    this.lastTelemetry = telemetry;
    this.renderStepBoundaryFrame();
    return telemetry;
  }

  /** Captures the current wrapped coordinates, image flags, and 3x3 box matrix H for VMDTRJ01 encoding. */
  async captureTrajectoryFrame(): Promise<TrajectoryFrameReadback> {
    const state = await this.readbackFullState();
    const n = this.nAtoms;
    const positionsNm = new Float32Array(n * 3);
    const imageFlags = new Int32Array(n * 3);
    const velI32 = new Int32Array(
      state.velImgRawU32.buffer,
      state.velImgRawU32.byteOffset,
      state.velImgRawU32.byteLength / 4,
    );
    for (let i = 0; i < n; i++) {
      positionsNm[i * 3 + 0] = state.positionsNm[i * 3 + 0]!;
      positionsNm[i * 3 + 1] = state.positionsNm[i * 3 + 1]!;
      positionsNm[i * 3 + 2] = state.positionsNm[i * 3 + 2]!;
      imageFlags[i * 3 + 0] = velI32[i * 12 + 8]!;
      imageFlags[i * 3 + 1] = velI32[i * 12 + 9]!;
      imageFlags[i * 3 + 2] = velI32[i * 12 + 10]!;
    }
    const [lx, ly, lz, xy, xz, yz] = state.telemetry.boxHNm;
    const boxH9 = new Float32Array([lx, 0, 0, xy, ly, 0, xz, yz, lz]);
    return {
      step: state.step,
      timePs: state.telemetry.timePs,
      boxH9,
      positionsNm,
      imageFlags,
    };
  }

  async readbackFullState(): Promise<FullStateReadback> {
    if (!this.buffers) {
      throw new Error('No system loaded.');
    }
    const b = this.buffers;
    const posBytes = this.nAtoms * 32;
    const velBytes = this.nAtoms * 48;
    const forceBytes = this.nAtoms * 32;

    const posRead = this.device.createBuffer({
      size: posBytes,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    const velRead = this.device.createBuffer({
      size: velBytes,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    const forceRead = this.device.createBuffer({
      size: forceBytes,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });

    const enc = this.device.createCommandEncoder({ label: 'full_readback' });
    enc.copyBufferToBuffer(b.pos, 0, posRead, 0, posBytes);
    enc.copyBufferToBuffer(b.velImg, 0, velRead, 0, velBytes);
    enc.copyBufferToBuffer(b.force, 0, forceRead, 0, forceBytes);
    this.device.queue.submit([enc.finish()]);

    const [{ telemetry }] = await Promise.all([
      this.readTelemetryInternal(this.lastTelemetry?.nsPerDay ?? 0),
      posRead.mapAsync(GPUMapMode.READ),
      velRead.mapAsync(GPUMapMode.READ),
      forceRead.mapAsync(GPUMapMode.READ),
    ]);

    const posSlice = posRead.getMappedRange().slice(0);
    const velSlice = velRead.getMappedRange().slice(0);
    const forceSlice = forceRead.getMappedRange().slice(0);

    posRead.unmap();
    velRead.unmap();
    forceRead.unmap();
    posRead.destroy();
    velRead.destroy();
    forceRead.destroy();

    const posF32 = new Float32Array(posSlice);
    const velF32 = new Float32Array(velSlice);
    const forceF32 = new Float32Array(forceSlice);

    const positionsNm = new Float64Array(this.nAtoms * 3);
    const velocitiesNmPs = new Float64Array(this.nAtoms * 3);
    const forcesKjMolNm = new Float64Array(this.nAtoms * 3);

    for (let i = 0; i < this.nAtoms; i++) {
      const p = i * 8;
      positionsNm[i * 3 + 0] = combineDFToF64(posF32[p + 0]!, posF32[p + 4]!);
      positionsNm[i * 3 + 1] = combineDFToF64(posF32[p + 1]!, posF32[p + 5]!);
      positionsNm[i * 3 + 2] = combineDFToF64(posF32[p + 2]!, posF32[p + 6]!);

      const v = i * 12;
      velocitiesNmPs[i * 3 + 0] = combineDFToF64(velF32[v + 0]!, velF32[v + 4]!);
      velocitiesNmPs[i * 3 + 1] = combineDFToF64(velF32[v + 1]!, velF32[v + 5]!);
      velocitiesNmPs[i * 3 + 2] = combineDFToF64(velF32[v + 2]!, velF32[v + 6]!);

      const f = i * 8;
      forcesKjMolNm[i * 3 + 0] = combineDFToF64(forceF32[f + 0]!, forceF32[f + 4]!);
      forcesKjMolNm[i * 3 + 1] = combineDFToF64(forceF32[f + 1]!, forceF32[f + 5]!);
      forcesKjMolNm[i * 3 + 2] = combineDFToF64(forceF32[f + 2]!, forceF32[f + 6]!);
    }

    this.lastTelemetry = telemetry;
    return {
      step: telemetry.step,
      posRawU32: new Uint32Array(posSlice),
      velImgRawU32: new Uint32Array(velSlice),
      positionsNm,
      velocitiesNmPs,
      forcesKjMolNm,
      telemetry,
    };
  }

  /** Zero-copy GPU storage buffer holding live `AtomPosDF` (`pos_hi` at offset 0 of each 32-byte atom). */
  getPosBuffer(): GPUBuffer | null {
    return this.buffers?.pos ?? null;
  }

  /** Zero-copy GPU storage buffer holding live `SimState` (`h_col_hi[0..2]` box vectors at bytes 0..48). */
  getSimStateBuffer(): GPUBuffer | null {
    return this.buffers?.simState ?? null;
  }

  getAtomCount(): number {
    return this.nAtoms;
  }

  getCurrentStep(): number {
    return this.currentStep;
  }

  getLastTelemetry(): TelemetrySnapshot | null {
    return this.lastTelemetry;
  }

  /**
   * Executes one complete-step GPU batch auto-tuned to `targetBatchMs` (default 8 ms for smooth 60+ FPS
   * Worker `rAF` rendering alongside active simulation, or ~25 ms when tab is backgrounded).
   * Guarantees every GPU queue submission ends at an exact Velocity Verlet complete-step boundary.
   */
  async stepInteractiveBatch(
    targetBatchMs = 8,
    maxBatchCap = 16,
  ): Promise<{ telemetry: TelemetrySnapshot; batchSteps: number; batchMs: number }> {
    if (!this.buffers || !this.bg) {
      throw new Error('No system loaded in WebGPUMDEngine.');
    }

    const batchSteps = Math.max(1, Math.min(maxBatchCap, this.currentBatchSize));
    const t0 = performance.now();
    const enc = this.device.createCommandEncoder({ label: `vv_interactive_${batchSteps}` });
    const pass = enc.beginComputePass();
    for (let s = 0; s < batchSteps; s++) {
      this.encodeOneVVStep(pass);
    }
    pass.end();
    this.device.queue.submit([enc.finish()]);

    let { telemetry, batchAborted } = await this.readTelemetryInternal(0);
    if (batchAborted && telemetry.watchdog.nlistOverflow > 0) {
      await this.growNeighborListAndClearAbort(telemetry.watchdog.requiredNlistCap);
      await this.finishInterruptedStep();
      ({ telemetry } = await this.readTelemetryInternal(0));
    }

    const batchMs = Math.max(0.05, performance.now() - t0);
    const stepsExecuted = Math.max(1, telemetry.step - this.currentStep);
    this.currentStep = telemetry.step;
    const instNsPerDay = ((stepsExecuted * this.dtPs * 1e-3) / (batchMs / 1000)) * 86400;
    const prevNs = this.lastTelemetry?.nsPerDay ?? instNsPerDay;
    telemetry.nsPerDay = prevNs > 0 ? 0.75 * prevNs + 0.25 * instNsPerDay : instNsPerDay;
    telemetry.batchSize = batchSteps;
    this.lastTelemetry = telemetry;

    // Auto-tune batch size smoothly around targetBatchMs
    if (batchMs < targetBatchMs * 0.55 && this.currentBatchSize < maxBatchCap) {
      this.currentBatchSize = Math.min(maxBatchCap, this.currentBatchSize + 1);
    } else if (batchMs > targetBatchMs * 1.25 && this.currentBatchSize > 1) {
      this.currentBatchSize = Math.max(1, Math.floor(this.currentBatchSize * 0.65));
    }

    if (
      telemetry.watchdog.nanInfDetected > 0 ||
      telemetry.watchdog.cellOverflow > 0 ||
      telemetry.watchdog.constraintNonconv > 0 ||
      telemetry.watchdog.pmeFixedOverflow > 0
    ) {
      throw new Error(
        `GPU watchdog triggered at step ${this.currentStep}: ${JSON.stringify(telemetry.watchdog)}`,
      );
    }

    return { telemetry, batchSteps: stepsExecuted, batchMs };
  }

  getDiagnostics(): GpuDiagnosticsBundle {
    const t = this.lastTelemetry;
    return {
      schemaVersion: 1,
      virialmdVersion: '0.1.0',
      timestampIso: new Date().toISOString(),
      userAgent: typeof navigator !== 'undefined' ? navigator.userAgent : '',
      adapter: this.adapterInfo,
      doubleFloatSelfTest: this.dfSelfTest,
      simulation: {
        nAtoms: this.nAtoms,
        step: this.currentStep,
        batchSize: this.currentBatchSize,
        rebuildCount: t?.rebuildCount ?? 0,
        nlistCapacity: this.nlistCapacity,
        nlistEntries: t?.nlistEntries ?? 0,
        maxDegree: t?.watchdog.maxNlistDegree ?? 0,
      },
      watchdog: t?.watchdog ?? {
        cellOverflow: 0,
        nlistOverflow: 0,
        pmeFixedOverflow: 0,
        constraintNonconv: 0,
        nanInfDetected: 0,
        maxNlistDegree: 0,
        requiredNlistCap: 0,
      },
    };
  }

  destroy(): void {
    this.destroySystemBuffers();
    this.device.destroy();
  }
}
