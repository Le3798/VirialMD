import initWasm, {
  decode_vmdchk01,
  decode_vmdtrj01_frame,
  encode_vmdchk01,
  encode_vmdtrj01_chunk,
  parse_gromacs_bundle_json,
  parse_lammps_bundle_json,
  parse_vmdtrj01_header_json,
  parse_vmdtrj01_index_json,
  sha256_hex_wasm,
} from '../pkg/virialmd_wasm_io.js';
import type {
  BarostatKind,
  CheckpointRawState,
  CommModeKind,
  ConstraintAlgorithmKind,
  CoulombKind,
  InitialSystemPayload,
  ThermostatKind,
  UnitModeKind,
  VdwModifierKind,
  VirialHistorySample,
} from '@virialmd/wgsl-physics';

export interface ParsedSystemJson {
  title: string;
  n_atoms: number;
  n_types: number;
  atom_type_names: string[];
  atom_names: string[];
  res_names: string[];
  res_ids: number[];
  positions_nm: number[];
  velocities_nm_ps: number[];
  has_velocities: boolean;
  masses_amu: number[];
  charges_e: number[];
  atom_types: number[];
  mol_ids: number[];
  image_flags: number[];
  box_h_nm: [number, number, number, number, number, number];
  nb_pairs: Array<{
    type_i: number;
    type_j: number;
    sigma_nm: number;
    epsilon_kj_mol: number;
    c6: number;
    c12: number;
  }>;
  bonds: Array<{ i: number; j: number; r0_nm: number; kb_kj_mol_nm2: number }>;
  angles: Array<{
    i: number;
    j: number;
    k: number;
    funct: number;
    theta0_rad: number;
    k_theta_kj_mol_rad2: number;
    r_ub_nm: number;
    k_ub_kj_mol_nm2: number;
  }>;
  dihedrals_proper: Array<{
    i: number;
    j: number;
    k: number;
    l: number;
    funct: number;
    mult: number;
    params: [number, number, number, number, number, number];
  }>;
  dihedrals_improper: Array<{
    i: number;
    j: number;
    k: number;
    l: number;
    funct: number;
    mult: number;
    xi0_rad: number;
    k_xi: number;
  }>;
  pairs_14: Array<{
    i: number;
    j: number;
    mode: number;
    c6: number;
    c12: number;
    fudge_qq: number;
  }>;
  settles: Array<{
    o: number;
    h1: number;
    h2: number;
    d_oh_nm: number;
    d_hh_nm: number;
  }>;
  constraint_bonds: Array<{ i: number; j: number; d0_nm: number }>;
  bonds_csr: { offsets: number[]; packed_refs: number[] };
  angles_csr: { offsets: number[]; packed_refs: number[] };
  dihedrals_proper_csr: { offsets: number[]; packed_refs: number[] };
  dihedrals_improper_csr: { offsets: number[]; packed_refs: number[] };
  pairs_14_csr: { offsets: number[]; packed_refs: number[] };
  exclusions_csr: { offsets: number[]; indices: number[] };
  shake_cluster_offsets: number[];
  shake_cluster_bonds: Array<{ i: number; j: number; d0_nm: number }>;
  mol_groups_csr: { offsets: number[]; indices: number[] };
  n_constraints: number;
  n_dof: number;
  params: {
    unit_mode: UnitModeKind;
    kb_const: number;
    coulomb_const: number;
    pressure_fac: number;
    dt_ps: number;
    nsteps: number;
    rc_nm: number;
    r_switch_nm: number;
    r_skin_nm: number;
    vdw_modifier: VdwModifierKind;
    coulomb_type: CoulombKind;
    epsilon_r: number;
    epsilon_rf: number;
    dsf_alpha_nm_inv: number;
    pme_grid: [number, number, number];
    fourier_spacing_nm: number;
    ewald_rtol: number;
    ewald_beta_nm_inv: number;
    coulomb_shift: boolean;
    thermostat: ThermostatKind;
    target_temp_k: number;
    tau_t_ps: number;
    barostat: BarostatKind;
    target_press_bar: number;
    tau_p_ps: number;
    compressibility_bar_inv: number;
    pr_anisotropic: boolean;
    target_press_tensor_bar: [number, number, number, number, number, number];
    compressibility_tensor_bar_inv: [number, number, number, number, number, number];
    comm_mode: CommModeKind;
    constraint_algorithm: ConstraintAlgorithmKind;
    lincs_order: number;
    lincs_iter: number;
    shake_tol: number;
    gen_vel: boolean;
    gen_temp_k: number;
    prng_seed: [number, number];
  };
}

let wasmInitPromise: Promise<unknown> | null = null;

/** Initializes the Rust/WASM `@virialmd/wasm-io` module (idempotent). */
export async function initWasmIo(wasmUrlOrBytes?: RequestInfo | URL | BufferSource): Promise<void> {
  if (!wasmInitPromise) {
    wasmInitPromise = wasmUrlOrBytes ? initWasm({ module_or_path: wasmUrlOrBytes }) : initWasm();
  }
  await wasmInitPromise;
}

export function parseGromacsBundle(
  files: Record<string, string>,
  groFile: string,
  topFile: string,
  mdpFile?: string,
  extraDefines?: string[],
): ParsedSystemJson {
  const raw = parse_gromacs_bundle_json(
    JSON.stringify(files),
    groFile,
    topFile,
    mdpFile ?? undefined,
    extraDefines ? JSON.stringify(extraDefines) : undefined,
  );
  return JSON.parse(raw) as ParsedSystemJson;
}

export function parseLammpsBundle(
  files: Record<string, string>,
  inFile: string,
  dataFile?: string,
): ParsedSystemJson {
  const raw = parse_lammps_bundle_json(JSON.stringify(files), inFile, dataFile ?? undefined);
  return JSON.parse(raw) as ParsedSystemJson;
}

/**
 * Converts a parsed Rust/WASM system into a typed `InitialSystemPayload` ready for `WebGPUMDEngine.loadSystem`.
 * Optional `overrideCoords` lets differential oracle harnesses inject full IEEE-754 float64 `.trr`
 * coordinates and velocities while still exercising the full Rust/WASM topology & CSR pipeline.
 */
export function parsedSystemToEnginePayload(
  sys: ParsedSystemJson,
  overrides?: {
    positionsNm?: Float64Array;
    velocitiesNmPs?: Float64Array;
    boxLengthsNm?: [number, number, number];
    boxHNm?: [number, number, number, number, number, number];
  },
): InitialSystemPayload {
  const p = sys.params;
  const boxHNm: [number, number, number, number, number, number] = overrides?.boxHNm
    ? overrides.boxHNm
    : overrides?.boxLengthsNm
      ? [
          overrides.boxLengthsNm[0],
          overrides.boxLengthsNm[1],
          overrides.boxLengthsNm[2],
          sys.box_h_nm[3],
          sys.box_h_nm[4],
          sys.box_h_nm[5],
        ]
      : sys.box_h_nm;
  return {
    nAtoms: sys.n_atoms,
    nTypes: sys.n_types,
    positionsNm: overrides?.positionsNm ?? Float64Array.from(sys.positions_nm),
    velocitiesNmPs: overrides?.velocitiesNmPs ?? Float64Array.from(sys.velocities_nm_ps),
    hasVelocities: overrides?.velocitiesNmPs ? true : sys.has_velocities,
    massesAmu: Float64Array.from(sys.masses_amu),
    chargesE: Float64Array.from(sys.charges_e),
    atomTypes: Uint32Array.from(sys.atom_types),
    molIds: Int32Array.from(sys.mol_ids),
    imageFlags: Int32Array.from(sys.image_flags),
    boxLengthsNm: [boxHNm[0], boxHNm[1], boxHNm[2]],
    boxHNm,
    nbPairs: sys.nb_pairs.map((nb) => ({
      typeI: nb.type_i,
      typeJ: nb.type_j,
      sigmaNm: nb.sigma_nm,
      epsilonKjMol: nb.epsilon_kj_mol,
      c6: nb.c6,
      c12: nb.c12,
    })),
    dtPs: p.dt_ps,
    rSwitchNm: p.r_switch_nm,
    rcNm: p.rc_nm,
    rSkinNm: p.r_skin_nm,
    prngSeed: p.prng_seed,
    exclusions: {
      offsets: Uint32Array.from(sys.exclusions_csr.offsets),
      indices: Uint32Array.from(sys.exclusions_csr.indices),
    },
    unitMode: p.unit_mode,
    vdwModifier: p.vdw_modifier,
    coulombType: p.coulomb_type,
    epsilonR: p.epsilon_r,
    epsilonRf: p.epsilon_rf,
    dsfAlphaNmInv: p.dsf_alpha_nm_inv,
    pmeGrid: p.pme_grid[0] > 0 && p.pme_grid[1] > 0 && p.pme_grid[2] > 0 ? p.pme_grid : undefined,
    fourierSpacingNm: p.fourier_spacing_nm,
    ewaldRtol: p.ewald_rtol,
    ewaldBetaNmInv: p.ewald_beta_nm_inv > 0 ? p.ewald_beta_nm_inv : undefined,
    coulombShift: p.coulomb_shift,
    thermostat: p.thermostat,
    targetTempK: p.target_temp_k,
    tauTPs: p.tau_t_ps,
    barostat: p.barostat,
    targetPressBar: p.target_press_bar,
    tauPPs: p.tau_p_ps,
    compressibilityBarInv: p.compressibility_bar_inv,
    prAnisotropic: p.pr_anisotropic,
    targetPressTensorBar: p.target_press_tensor_bar,
    compressibilityTensorBarInv: p.compressibility_tensor_bar_inv,
    commMode: p.comm_mode,
    constraintAlgorithm: p.constraint_algorithm,
    lincsOrder: p.lincs_order,
    lincsIter: p.lincs_iter,
    shakeTol: p.shake_tol,
    nDof: sys.n_dof,
    genTempK: p.gen_vel || !sys.has_velocities ? p.gen_temp_k : undefined,
    bonded: {
      bonds: sys.bonds.map((b) => ({
        i: b.i,
        j: b.j,
        r0Nm: b.r0_nm,
        kbKjMolNm2: b.kb_kj_mol_nm2,
      })),
      bondsCsr: {
        offsets: Uint32Array.from(sys.bonds_csr.offsets),
        packedRefs: Uint32Array.from(sys.bonds_csr.packed_refs),
      },
      angles: sys.angles.map((a) => ({
        i: a.i,
        j: a.j,
        k: a.k,
        funct: a.funct,
        theta0Rad: a.theta0_rad,
        kThetaKjMolRad2: a.k_theta_kj_mol_rad2,
        rUbNm: a.r_ub_nm,
        kUbKjMolNm2: a.k_ub_kj_mol_nm2,
      })),
      anglesCsr: {
        offsets: Uint32Array.from(sys.angles_csr.offsets),
        packedRefs: Uint32Array.from(sys.angles_csr.packed_refs),
      },
      dihedralsProper: sys.dihedrals_proper.map((d) => ({
        i: d.i,
        j: d.j,
        k: d.k,
        l: d.l,
        funct: d.funct,
        mult: d.mult,
        params: d.params,
      })),
      dihedralsProperCsr: {
        offsets: Uint32Array.from(sys.dihedrals_proper_csr.offsets),
        packedRefs: Uint32Array.from(sys.dihedrals_proper_csr.packed_refs),
      },
      dihedralsImproper: sys.dihedrals_improper.map((d) => ({
        i: d.i,
        j: d.j,
        k: d.k,
        l: d.l,
        funct: d.funct,
        mult: d.mult,
        xi0Rad: d.xi0_rad,
        kXi: d.k_xi,
      })),
      dihedralsImproperCsr: {
        offsets: Uint32Array.from(sys.dihedrals_improper_csr.offsets),
        packedRefs: Uint32Array.from(sys.dihedrals_improper_csr.packed_refs),
      },
      pairs14: sys.pairs_14.map((q) => ({
        i: q.i,
        j: q.j,
        mode: q.mode,
        c6: q.c6,
        c12: q.c12,
        fudgeQq: q.fudge_qq,
      })),
      pairs14Csr: {
        offsets: Uint32Array.from(sys.pairs_14_csr.offsets),
        packedRefs: Uint32Array.from(sys.pairs_14_csr.packed_refs),
      },
      settles: sys.settles.map((s) => ({
        o: s.o,
        h1: s.h1,
        h2: s.h2,
        dOhNm: s.d_oh_nm,
        dHhNm: s.d_hh_nm,
      })),
      shakeClusterOffsets: Uint32Array.from(sys.shake_cluster_offsets),
      shakeClusterBonds: sys.shake_cluster_bonds.map((cb) => ({
        i: cb.i,
        j: cb.j,
        d0Nm: cb.d0_nm,
      })),
      molGroupsCsr: {
        offsets: Uint32Array.from(sys.mol_groups_csr.offsets),
        indices: Uint32Array.from(sys.mol_groups_csr.indices),
      },
    },
  };
}

// ============================================================================
// Phase 3: VMDCHK01 Binary Checkpoint & VMDTRJ01 Quantized Trajectory Codecs
// ============================================================================

export interface VmdChk01HeaderJson {
  version: number;
  flags: number;
  n_atoms: number;
  step: number;
  rebuild_count: number;
  prng_seed: number;
  prng_step: number;
  h_col_hi_bits: number[];
  h_col_lo_bits: number[];
  href_col_hi_bits: number[];
  href_col_lo_bits: number[];
  thermo_baro_bits: number[];
}

export interface EncodedCheckpointResult {
  bytes: Uint8Array;
  sha256Hex: string;
}

export interface DecodedCheckpointResult {
  raw: CheckpointRawState;
  sha256Hex: string;
}

export function computeSha256Hex(data: Uint8Array): string {
  return sha256_hex_wasm(data);
}

function packU64FromU32Pair(lo: number, hi: number): number {
  return (lo >>> 0) + (hi >>> 0) * 4294967296;
}

function splitU64ToU32Pair(val: number): [number, number] {
  const lo = val >>> 0;
  const hi = Math.floor(val / 4294967296) >>> 0;
  return [lo, hi];
}

/**
 * Encodes a `CheckpointRawState` (read directly from WebGPU buffers) into a deterministic
 * little-endian `VMDCHK01` binary checkpoint with embedded SHA-256 integrity digest.
 */
export function encodeCheckpointVmdChk01(state: CheckpointRawState): EncodedCheckpointResult {
  // Use BigInt-safe JSON serialization for 64-bit prng_seed so all 64 bits survive JS number conversion!
  const seedU64 = (BigInt(state.prngSeed[1] >>> 0) << 32n) | BigInt(state.prngSeed[0] >>> 0);
  const headerJson = `{"version":1,"flags":${state.flags >>> 0},"n_atoms":${state.nAtoms >>> 0},"step":${BigInt(Math.trunc(state.step))},"rebuild_count":${BigInt(Math.trunc(state.rebuildCount))},"prng_seed":${seedU64},"prng_step":${BigInt(Math.trunc(state.prngStep))},"h_col_hi_bits":${JSON.stringify(Array.from(state.hColHiBits))},"h_col_lo_bits":${JSON.stringify(Array.from(state.hColLoBits))},"href_col_hi_bits":${JSON.stringify(Array.from(state.hrefColHiBits))},"href_col_lo_bits":${JSON.stringify(Array.from(state.hrefColLoBits))},"thermo_baro_bits":${JSON.stringify(Array.from(state.thermoBaroBits))}}`;

  const virialHistoryJson = JSON.stringify(
    state.virialHistory.map((e) => ({
      step: Math.trunc(e.step),
      pressure_bar: e.pressureBar,
      virial_kj_mol: Array.from(e.virialKjMol),
    })),
  );

  const enc = encode_vmdchk01(
    headerJson,
    state.posHiU32,
    state.posLoU32,
    state.velHiU32,
    state.velLoU32,
    state.imgI32,
    state.rRefHiU32,
    state.rRefLoU32,
    state.prVhBits,
    state.hinvBits,
    virialHistoryJson,
  );
  try {
    return {
      bytes: enc.bytes(),
      sha256Hex: enc.sha256_hex(),
    };
  } finally {
    enc.free();
  }
}

/**
 * Decodes and strictly SHA-256 verifies a `VMDCHK01` binary checkpoint prior to GPU buffer upload.
 * Preserves exact 64-bit `prng_seed` directly from little-endian header bytes [40..48] (zero f64 rounding).
 */
export function decodeCheckpointVmdChk01(bytes: Uint8Array): DecodedCheckpointResult {
  const dec = decode_vmdchk01(bytes);
  try {
    const hdr = JSON.parse(dec.header_json()) as VmdChk01HeaderJson;
    const histRaw = JSON.parse(dec.virial_history_json()) as Array<{
      step: number;
      pressure_bar: number;
      virial_kj_mol: [number, number, number, number, number, number];
    }>;
    // Read exact 64-bit prng_seed lo/hi directly from verified little-endian header offsets 40..48
    const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const prngSeedLo = dv.getUint32(40, true);
    const prngSeedHi = dv.getUint32(44, true);

    const virialHistory: VirialHistorySample[] = histRaw.map((h) => ({
      step: h.step,
      pressureBar: h.pressure_bar,
      virialKjMol: h.virial_kj_mol,
    }));

    const raw: CheckpointRawState = {
      version: hdr.version,
      flags: hdr.flags,
      nAtoms: hdr.n_atoms,
      step: hdr.step,
      rebuildCount: hdr.rebuild_count,
      prngSeed: [prngSeedLo, prngSeedHi],
      prngStep: hdr.prng_step,
      hColHiBits: Uint32Array.from(hdr.h_col_hi_bits),
      hColLoBits: Uint32Array.from(hdr.h_col_lo_bits),
      hrefColHiBits: Uint32Array.from(hdr.href_col_hi_bits),
      hrefColLoBits: Uint32Array.from(hdr.href_col_lo_bits),
      thermoBaroBits: Uint32Array.from(hdr.thermo_baro_bits),
      posHiU32: dec.pos_hi_u32(),
      posLoU32: dec.pos_lo_u32(),
      velHiU32: dec.vel_hi_u32(),
      velLoU32: dec.vel_lo_u32(),
      imgI32: dec.img_i32(),
      rRefHiU32: dec.r_ref_hi_u32(),
      rRefLoU32: dec.r_ref_lo_u32(),
      prVhBits: dec.pr_vh_u32(),
      hinvBits: dec.hinv_u32(),
      virialHistory,
    };
    return {
      raw,
      sha256Hex: dec.sha256_hex(),
    };
  } finally {
    dec.free();
  }
}

export interface TrajectoryChunkHeaderJson {
  version: number;
  flags: number;
  n_atoms: number;
  frame_count: number;
  precision_nm: number;
  index_stride: number;
  index_offset: number;
  start_step: number;
  end_step: number;
  chunk_bytes: number;
}

export interface TrajectoryFrameIndexEntryJson {
  step: number;
  time_ps: number;
  byte_offset: number;
  byte_length: number;
  frame_crc32: number;
}

export interface TrajectoryFrameEncodeInput {
  step: number;
  timePs: number;
  /** Column-major 3x3 H = [ax, ay, az, bx, by, bz, cx, cy, cz] in nm */
  boxH9: Float32Array | readonly number[];
  /** Interleaved wrapped positions [x, y, z, ...] in nm */
  positionsNm: Float32Array;
  /** Interleaved periodic image flags [nx, ny, nz, ...] */
  imageFlags: Int32Array;
}

export interface DecodedTrajectoryFrameData {
  step: number;
  timePs: number;
  boxH9: Float32Array;
  positionsNm: Float32Array;
  imageFlags: Int32Array;
  unwrappedPositionsNm: Float64Array;
}

export function encodeTrajectoryChunkVmdTrj01(
  nAtoms: number,
  frames: readonly TrajectoryFrameEncodeInput[],
  precisionNm = 0.001,
): {
  bytes: Uint8Array;
  header: TrajectoryChunkHeaderJson;
  index: TrajectoryFrameIndexEntryJson[];
} {
  const nFrames = frames.length;
  const steps = frames.map((f) => Math.trunc(f.step));
  const times = new Float64Array(nFrames);
  const boxes = new Float32Array(nFrames * 9);
  const pos = new Float32Array(nFrames * nAtoms * 3);
  const img = new Int32Array(nFrames * nAtoms * 3);

  for (let i = 0; i < nFrames; i++) {
    const f = frames[i]!;
    times[i] = f.timePs;
    boxes.set(f.boxH9, i * 9);
    pos.set(f.positionsNm, i * nAtoms * 3);
    img.set(f.imageFlags, i * nAtoms * 3);
  }

  const enc = encode_vmdtrj01_chunk(
    nAtoms,
    precisionNm,
    JSON.stringify(steps),
    times,
    boxes,
    pos,
    img,
  );
  try {
    return {
      bytes: enc.bytes(),
      header: JSON.parse(enc.header_json()) as TrajectoryChunkHeaderJson,
      index: JSON.parse(enc.index_json()) as TrajectoryFrameIndexEntryJson[],
    };
  } finally {
    enc.free();
  }
}

export function parseTrajectoryHeaderVmdTrj01(headerBytes: Uint8Array): TrajectoryChunkHeaderJson {
  return JSON.parse(parse_vmdtrj01_header_json(headerBytes)) as TrajectoryChunkHeaderJson;
}

export function parseTrajectoryIndexVmdTrj01(
  indexBytes: Uint8Array,
  frameCount: number,
): TrajectoryFrameIndexEntryJson[] {
  return JSON.parse(parse_vmdtrj01_index_json(indexBytes, frameCount)) as TrajectoryFrameIndexEntryJson[];
}

export function decodeTrajectoryFrameVmdTrj01(
  frameBytes: Uint8Array,
  nAtoms: number,
  precisionNm: number,
  expectedCrc32?: number,
): DecodedTrajectoryFrameData {
  const dec = decode_vmdtrj01_frame(frameBytes, nAtoms, precisionNm, expectedCrc32 ?? undefined);
  try {
    return {
      step: dec.step(),
      timePs: dec.time_ps(),
      boxH9: dec.box_h_9(),
      positionsNm: dec.positions_nm(),
      imageFlags: dec.image_flags(),
      unwrappedPositionsNm: dec.unwrapped_positions_nm(),
    };
  } finally {
    dec.free();
  }
}

export { packU64FromU32Pair, splitU64ToU32Pair };
