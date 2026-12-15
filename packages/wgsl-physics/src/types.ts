/**
 * Frozen Phase 1–4 public types for @virialmd/wgsl-physics and Worker <-> UI messaging.
 * Matches ARCHITECTURE.md Sections 4 & 7.
 */

export interface NbTypePair {
  typeI: number;
  typeJ: number;
  sigmaNm: number;
  epsilonKjMol: number;
  /** Optional explicit c6/c12 (overrides 4*eps*sigma^6 if supplied) */
  c6?: number;
  c12?: number;
}

export type VdwModifierKind = 'none' | 'potential_shift' | 'force_switch' | 'force_shift';
export type CoulombKind = 'none' | 'cutoff' | 'cutoff_shift' | 'reaction_field' | 'dsf' | 'pme';
export type ThermostatKind = 'none' | 'v_rescale' | 'langevin';
export type BarostatKind = 'none' | 'c_rescale' | 'parrinello_rahman';
export type ConstraintAlgorithmKind = 'shake' | 'lincs';
export type CommModeKind = 'none' | 'linear';
export type UnitModeKind = 'canonical' | 'reduced_lj';

export interface AtomTermCsrPayload {
  offsets: Uint32Array;
  packedRefs: Uint32Array;
}

export interface PlainCsrPayload {
  offsets: Uint32Array;
  indices: Uint32Array;
}

export interface BondTermPayload {
  i: number;
  j: number;
  r0Nm: number;
  kbKjMolNm2: number;
}

export interface AngleTermPayload {
  i: number;
  j: number;
  k: number;
  funct: number; // 1 = harmonic, 5 = Urey-Bradley
  theta0Rad: number;
  kThetaKjMolRad2: number;
  rUbNm: number;
  kUbKjMolNm2: number;
}

export interface ProperDihedralTermPayload {
  i: number;
  j: number;
  k: number;
  l: number;
  funct: number; // 1, 3 (RB), 9 (multi-term)
  mult: number;
  params: [number, number, number, number, number, number];
}

export interface ImproperDihedralTermPayload {
  i: number;
  j: number;
  k: number;
  l: number;
  funct: number; // 2 (harmonic), 4 (periodic)
  mult: number;
  xi0Rad: number;
  kXi: number;
}

export interface Pair14TermPayload {
  i: number;
  j: number;
  mode: number; // 0 = GROMACS bare, 1 = LAMMPS scaled NB
  c6: number;
  c12: number;
  fudgeQq: number;
}

export interface SettleGroupPayload {
  o: number;
  h1: number;
  h2: number;
  dOhNm: number;
  dHhNm: number;
}

export interface ConstraintBondPayload {
  i: number;
  j: number;
  d0Nm: number;
}

export interface BondedTopologyPayload {
  bonds?: BondTermPayload[];
  bondsCsr?: AtomTermCsrPayload;
  angles?: AngleTermPayload[];
  anglesCsr?: AtomTermCsrPayload;
  dihedralsProper?: ProperDihedralTermPayload[];
  dihedralsProperCsr?: AtomTermCsrPayload;
  dihedralsImproper?: ImproperDihedralTermPayload[];
  dihedralsImproperCsr?: AtomTermCsrPayload;
  pairs14?: Pair14TermPayload[];
  pairs14Csr?: AtomTermCsrPayload;
  settles?: SettleGroupPayload[];
  shakeClusterOffsets?: Uint32Array;
  shakeClusterBonds?: ConstraintBondPayload[];
  molGroupsCsr?: PlainCsrPayload;
}

export interface InitialSystemPayload {
  nAtoms: number;
  nTypes: number;
  /** Interleaved [x0, y0, z0, x1, y1, z1, ...] in canonical nm (full float64 precision) */
  positionsNm: Float64Array;
  /** Interleaved [vx0, vy0, vz0, ...] in canonical nm/ps (full float64 precision) */
  velocitiesNmPs: Float64Array;
  /** If false and genTempK > 0, engine initializes velocities via Philox Maxwell-Boltzmann */
  hasVelocities?: boolean;
  /** Per-atom masses in amu */
  massesAmu: Float64Array;
  /** Per-atom charges in e (all 0 in Phase 1 Argon) */
  chargesE?: Float64Array;
  /** Per-atom integer type IDs [0 .. nTypes - 1] */
  atomTypes: Uint32Array;
  /** Per-atom molecule IDs (optional; defaults to atom index) */
  molIds?: Int32Array;
  /** Optional periodic image flags interleaved [nx, ny, nz, ...] */
  imageFlags?: Int32Array;
  /** Orthorhombic box lengths [Lx, Ly, Lz] in nm */
  boxLengthsNm: [number, number, number];
  /** Optional full upper-triangular column-vector box H = [lx, ly, lz, xy, xz, yz] in nm (Phase 2b triclinic) */
  boxHNm?: [number, number, number, number, number, number];
  /** Flattened nTypes * nTypes Lennard-Jones table (or symmetric pairs) */
  nbPairs: NbTypePair[];
  /** Simulation parameters */
  dtPs: number;
  rSwitchNm: number;
  rcNm: number;
  rSkinNm: number;
  /** Optional PRNG seed (64-bit split into lo/hi) */
  prngSeed?: [number, number];
  /** Optional explicit exclusion list per atom (sorted ascending per atom) */
  exclusions?: PlainCsrPayload;

  // --- Phase 2a extensions (all optional for full Phase 1 backwards compatibility) ---
  unitMode?: UnitModeKind;
  vdwModifier?: VdwModifierKind;
  coulombType?: CoulombKind;
  epsilonR?: number;
  /** 0 denotes epsilon_rf = infinity (GROMACS convention). */
  epsilonRf?: number;
  dsfAlphaNmInv?: number;
  thermostat?: ThermostatKind;
  targetTempK?: number;
  tauTPs?: number;
  barostat?: BarostatKind;
  targetPressBar?: number;
  tauPPs?: number;
  compressibilityBarInv?: number;
  commMode?: CommModeKind;
  shakeTol?: number;
  /** Optional explicit degrees of freedom override (auto-computed if omitted) */
  nDof?: number;
  genTempK?: number;
  bonded?: BondedTopologyPayload;

  // --- Phase 2b extensions (SPME, LINCS, Triclinic Parrinello-Rahman) ---
  /** Explicit power-of-2 SPME FFT grid dimensions [Kx, Ky, Kz] (each in 4..512). Auto-sized if omitted/0. */
  pmeGrid?: [number, number, number];
  /** Target Fourier grid spacing in nm when pmeGrid is omitted/0 (default 0.12 nm). */
  fourierSpacingNm?: number;
  /** GROMACS ewald-rtol controlling erfc(beta * rc) = ewaldRtol (default 1e-5). */
  ewaldRtol?: number;
  /** Optional explicit Ewald splitting parameter beta (nm^-1); overrides ewaldRtol when > 0. */
  ewaldBetaNmInv?: number;
  /** When true under PME, applies GROMACS Potential-shift-Verlet direct-space shift (-erfc(beta*rc)/rc). */
  coulombShift?: boolean;
  /** Non-SETTLE constraint algorithm: 'shake' (SHAKE/RATTLE) or 'lincs' (LINCS). Default 'shake' if omitted. */
  constraintAlgorithm?: ConstraintAlgorithmKind;
  /** LINCS Neumann series expansion order (default 4). */
  lincsOrder?: number;
  /** LINCS rotational lengthening correction iterations (default 2). */
  lincsIter?: number;
  /** When true under Parrinello-Rahman, evolves all 6 upper-triangular box elements anisotropically. */
  prAnisotropic?: boolean;
  /** Optional symmetric target pressure tensor [Pxx, Pyy, Pzz, Pxy, Pxz, Pyz] in bar. */
  targetPressTensorBar?: [number, number, number, number, number, number];
  /** Optional symmetric compressibility tensor [bxx, byy, bzz, bxy, bxz, byz] in bar^-1. */
  compressibilityTensorBarInv?: [number, number, number, number, number, number];
}

export interface WatchdogFlags {
  cellOverflow: number;
  nlistOverflow: number;
  pmeFixedOverflow: number;
  constraintNonconv: number;
  nanInfDetected: number;
  maxNlistDegree: number;
  requiredNlistCap: number;
}

export interface AdapterLimitsSummary {
  maxStorageBufferBindingSize: number;
  maxBufferSize: number;
  maxStorageBuffersPerShaderStage: number;
  maxComputeWorkgroupStorageSize: number;
  maxComputeInvocationsPerWorkgroup: number;
  maxComputeWorkgroupSizeX: number;
  maxComputeWorkgroupSizeY: number;
  maxComputeWorkgroupSizeZ: number;
  maxComputeWorkgroupsPerDimension: number;
}

export interface AdapterInfoSummary {
  vendor: string;
  architecture: string;
  device: string;
  description: string;
  isFallbackAdapter: boolean;
  limits: AdapterLimitsSummary;
}

export interface DoubleFloatSelfTestResult {
  twoSumPassed: boolean;
  twoProdPassed: boolean;
  antisymmetryPassed: boolean;
  cumulativePassed: boolean;
  twoProdMethod: 'veltkamp';
  details: Array<{
    name: string;
    passed: boolean;
    expectedHi: number;
    expectedLo: number;
    actualHi: number;
    actualLo: number;
  }>;
}

export interface GpuDiagnosticsBundle {
  schemaVersion: 1;
  virialmdVersion: string;
  timestampIso: string;
  userAgent: string;
  adapter: AdapterInfoSummary;
  doubleFloatSelfTest: DoubleFloatSelfTestResult;
  simulation: {
    nAtoms: number;
    step: number;
    batchSize: number;
    rebuildCount: number;
    nlistCapacity: number;
    nlistEntries: number;
    maxDegree: number;
  };
  watchdog: WatchdogFlags;
}

export interface EnergyBreakdown {
  ljSrKjMol: number;
  coulSrKjMol: number;
  bondKjMol: number;
  angleKjMol: number;
  dihedralProperKjMol: number;
  dihedralImproperKjMol: number;
  lj14KjMol: number;
  coul14KjMol: number;
  coulExclKjMol: number;
  coulLrKjMol: number;
}

export interface TelemetrySnapshot {
  step: number;
  timePs: number;
  ePotKjMol: number;
  eLjKjMol: number;
  eCoulSrKjMol: number;
  eBondedKjMol: number;
  eKinKjMol: number;
  eTotKjMol: number;
  temperatureK: number;
  pressureBar: number;
  pressureKinBar: number;
  pressureVirBar: number;
  /** Full symmetric pressure tensor [Pxx, Pyy, Pzz, Pxy, Pxz, Pyz] in bar */
  pressureTensorBar: [number, number, number, number, number, number];
  boxLengthsNm: [number, number, number];
  /** Active upper-triangular column-vector box H = [lx, ly, lz, xy, xz, yz] in nm */
  boxHNm: [number, number, number, number, number, number];
  volumeNm3: number;
  densityKgM3: number;
  nDof: number;
  energyTerms: EnergyBreakdown;
  /** Full internal virial tensor [Wxx, Wyy, Wzz, Wxy, Wxz, Wyz] in kJ/mol (force + constraint) */
  virialKjMol: [number, number, number, number, number, number];
  /** Unconstrained force-only virial tensor [Wxx, Wyy, Wzz, Wxy, Wxz, Wyz] in kJ/mol */
  virialForceKjMol: [number, number, number, number, number, number];
  /** Position-constraint virial (2 * W_cpos from previous step -> current step) in kJ/mol */
  virialConstrPosKjMol: [number, number, number, number, number, number];
  /** Velocity-constraint virial (2 * W_cvel at current step) in kJ/mol */
  virialConstrVelKjMol: [number, number, number, number, number, number];
  /** Full kinetic tensor [Kxx, Kyy, Kzz, Kxy, Kxz, Kyz] in kJ/mol */
  kineticTensorKjMol: [number, number, number, number, number, number];
  rebuildCount: number;
  nlistEntries: number;
  batchSize: number;
  nsPerDay: number;
  watchdog: WatchdogFlags;
}

export interface VirialHistorySample {
  step: number;
  pressureBar: number;
  virialKjMol: [number, number, number, number, number, number];
}

export interface CheckpointRawState {
  version: number;
  flags: number;
  nAtoms: number;
  step: number;
  rebuildCount: number;
  prngSeed: [number, number];
  prngStep: number;
  /** Exact IEEE-754 f32 bits for H columns [a.xyz, b.xyz, c.xyz] (hi/lo) */
  hColHiBits: Uint32Array;
  hColLoBits: Uint32Array;
  /** Exact IEEE-754 f32 bits for H_ref columns [a.xyz, b.xyz, c.xyz] (hi/lo) */
  hrefColHiBits: Uint32Array;
  hrefColLoBits: Uint32Array;
  /** Exact IEEE-754 f32 bits for sim_state.thermo_baro (4 u32) */
  thermoBaroBits: Uint32Array;
  /** Exact per-atom IEEE-754 f32 bits (length = 3 * nAtoms each) */
  posHiU32: Uint32Array;
  posLoU32: Uint32Array;
  velHiU32: Uint32Array;
  velLoU32: Uint32Array;
  imgI32: Int32Array;
  rRefHiU32: Uint32Array;
  rRefLoU32: Uint32Array;
  /** Parrinello-Rahman box velocity vh0/vh1/vh2 bits (12 u32) */
  prVhBits: Uint32Array;
  /** H^-1 [i00,i01,i02,i11,i12,i22] hi/lo + ws_r2_bound bits (13 u32) */
  hinvBits: Uint32Array;
  virialHistory: VirialHistorySample[];
}

export interface TrajectoryFrameReadback {
  step: number;
  timePs: number;
  /** Column-major 3x3 H = [ax, ay, az, bx, by, bz, cx, cy, cz] in nm */
  boxH9: Float32Array;
  /** Wrapped f32 positions [x, y, z, ...] in nm */
  positionsNm: Float32Array;
  /** Periodic image flags [nx, ny, nz, ...] */
  imageFlags: Int32Array;
}

export interface FullStateReadback {
  step: number;
  /** Raw AtomPosDF Uint32 bytes (8 u32 per atom) for bitwise determinism assertions */
  posRawU32: Uint32Array;
  /** Raw AtomVelImgDF Uint32 bytes (12 u32 per atom) for bitwise determinism assertions */
  velImgRawU32: Uint32Array;
  /** Float64 positions [x, y, z, ...] in nm */
  positionsNm: Float64Array;
  /** Float64 velocities [vx, vy, vz, ...] in nm/ps */
  velocitiesNmPs: Float64Array;
  /** Float64 forces [fx, fy, fz, ...] in kJ/(mol*nm) */
  forcesKjMolNm: Float64Array;
  telemetry: TelemetrySnapshot;
}

export type MainToWorkerMsg =
  | {
      type: 'INIT';
      canvas?: OffscreenCanvas;
      preferFallback?: boolean;
      width?: number;
      height?: number;
      dpr?: number;
    }
  | { type: 'LOAD_SYSTEM'; payload: InitialSystemPayload }
  | { type: 'EVALUATE_FORCES' }
  | {
      type: 'RUN_STEPS';
      steps: number;
      sampleEvery?: number;
      fixedBatchSize?: number;
    }
  | { type: 'PLAY' }
  | { type: 'PAUSE' }
  | { type: 'STEP_ONCE' }
  | { type: 'READBACK_STATE' }
  | { type: 'CAPTURE_CHECKPOINT_RAW' }
  | { type: 'RESTORE_CHECKPOINT_RAW'; raw: CheckpointRawState }
  | { type: 'CAPTURE_TRAJECTORY_FRAME' }
  | { type: 'RUN_DF_SELFTEST' }
  | { type: 'RUN_FFT_SELFTEST' }
  | { type: 'RUN_TRICLINIC_MIC_SELFTEST' }
  | { type: 'REQUEST_DIAGNOSTICS' }
  | { type: 'DESTROY' };

export type WorkerToMainMsg =
  | { type: 'READY'; diagnostics: GpuDiagnosticsBundle }
  | { type: 'SYSTEM_LOADED'; telemetry: TelemetrySnapshot }
  | { type: 'FORCES_EVALUATED'; state: FullStateReadback }
  | {
      type: 'RUN_COMPLETE';
      state: FullStateReadback;
      samples: TelemetrySnapshot[];
      elapsedMs: number;
    }
  | { type: 'STATE_READBACK'; state: FullStateReadback }
  | { type: 'CHECKPOINT_RAW_READY'; raw: CheckpointRawState; telemetry: TelemetrySnapshot }
  | { type: 'CHECKPOINT_RESTORED'; telemetry: TelemetrySnapshot; state: FullStateReadback }
  | { type: 'TRAJECTORY_FRAME_READY'; frame: TrajectoryFrameReadback }
  | { type: 'DF_SELFTEST_RESULT'; result: DoubleFloatSelfTestResult }
  | {
      type: 'FFT_SELFTEST_RESULT';
      result: {
        passed: boolean;
        cases: Array<{
          dims: [number, number, number];
          fwdRelL2Err: number;
          roundTripRelL2Err: number;
          parsevalRelErr: number;
          passed: boolean;
        }>;
      };
    }
  | {
      type: 'TRICLINIC_MIC_SELFTEST_RESULT';
      result: {
        passed: boolean;
        totalPairs: number;
        naiveFailures: number;
        gpuMismatches: number;
        antisymmetryFailures: number;
        maxAbsErrNm: number;
      };
    }
  | { type: 'TELEMETRY'; snapshot: TelemetrySnapshot }
  | { type: 'DIAGNOSTICS'; bundle: GpuDiagnosticsBundle }
  | { type: 'WATCHDOG_ALERT'; flags: WatchdogFlags; message: string }
  | { type: 'DEVICE_LOST'; reason: string; recoverable: boolean }
  | { type: 'ERROR'; code: string; message: string };
