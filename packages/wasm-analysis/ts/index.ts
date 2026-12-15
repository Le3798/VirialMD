import initWasm, {
  analyze_thermodynamics_json,
  compute_hbonds_json,
  compute_msd_json,
  compute_rdf_json,
  compute_rg_json,
  compute_rmsd_rmsf_json,
  compute_sasa_json,
  fit_msd_diffusion_json,
  flyvbjerg_petersen_json,
  unwrap_trajectory_wasm,
} from '../pkg/virialmd_wasm_analysis.js';

export interface RdfResult {
  r_min_nm: number;
  r_max_nm: number;
  n_bins: number;
  bin_edges_nm: number[];
  bin_centers_nm: number[];
  g_r: number[];
  coord_number: number[];
  raw_counts: number[];
  avg_volume_nm3: number;
  n_frames: number;
  n_pairs_per_frame: number;
}

export interface DiffusionFitResult {
  fit_min_ps: number;
  fit_max_ps: number;
  slope_nm2_per_ps: number;
  intercept_nm2: number;
  diffusion_nm2_per_ps: number;
  diffusion_1e5_cm2_per_s: number;
  r_squared: number;
  n_points: number;
}

export interface MsdResult {
  lag_times_ps: number[];
  msd_nm2: number[];
  msd_x_nm2: number[];
  msd_y_nm2: number[];
  msd_z_nm2: number[];
  n_frames: number;
  n_selected: number;
  fit: DiffusionFitResult;
}

export interface ResidueRmsfEntry {
  res_id: number;
  mean_rmsf_nm: number;
  max_rmsf_nm: number;
  atom_count: number;
}

export interface RmsdRmsfResult {
  rmsd_nm: number[];
  rmsf_atom_nm: number[];
  residue_rmsf: ResidueRmsfEntry[];
  mean_aligned_coords_nm: number[];
  n_frames: number;
  n_selected: number;
}

export interface RgResult {
  rg_nm: number[];
  mean_rg_nm: number;
  std_rg_nm: number;
  n_frames: number;
  n_selected: number;
}

export interface HBondResult {
  counts_per_frame: number[];
  mean_count: number;
  std_count: number;
  total_hbonds: number;
  n_frames: number;
  da_cutoff_nm: number;
  dha_angle_deg: number;
}

export interface SasaResult {
  total_sasa_nm2: number[];
  mean_total_sasa_nm2: number;
  per_atom_mean_sasa_nm2: number[];
  probe_radius_nm: number;
  n_sphere_points: number;
  n_frames: number;
  n_selected: number;
}

export interface BlockLevel {
  level: number;
  block_size: number;
  n_blocks: number;
  standard_error: number;
  se_uncertainty: number;
}

export interface FlyvbjergPetersenResult {
  mean: number;
  sample_std: number;
  naive_se: number;
  recommended_se: number;
  recommended_se_uncertainty: number;
  plateau_level: number;
  plateau_detected: boolean;
  levels: BlockLevel[];
}

export interface EquilibrationResult {
  eq_index: number;
  eq_time_ps: number;
  eq_fraction: number;
  production_count: number;
  stat_inefficiency_g: number;
  effective_samples: number;
  mser_min: number;
  prod_mean: number;
  prod_fp: FlyvbjergPetersenResult;
}

export interface AnomalyEvent {
  index: number;
  time_ps: number;
  value: number;
  z_score: number;
}

export interface ThermoSeriesSummary {
  n_samples: number;
  equilibration: EquilibrationResult;
  prod_slope_per_ps: number;
  prod_secular_drift_rel: number;
  anomalies: AnomalyEvent[];
}

let wasmInitPromise: Promise<unknown> | null = null;

/** Initializes the Rust/WASM `@virialmd/wasm-analysis` module (idempotent). */
export async function initWasmAnalysis(
  wasmUrlOrBytes?: RequestInfo | URL | BufferSource,
): Promise<void> {
  if (!wasmInitPromise) {
    wasmInitPromise = wasmUrlOrBytes
      ? initWasm({ module_or_path: wasmUrlOrBytes })
      : initWasm();
  }
  await wasmInitPromise;
}

export function unwrapTrajectory(
  nFrames: number,
  nAtoms: number,
  positionsNm: Float64Array,
  boxesH9: Float64Array,
  imageFlags?: Int32Array,
): Float64Array {
  return unwrap_trajectory_wasm(nFrames, nAtoms, positionsNm, boxesH9, imageFlags);
}

export function computeRdf(params: {
  nFrames: number;
  nAtoms: number;
  positionsNm: Float64Array;
  boxesH9: Float64Array;
  selA: Uint32Array;
  selB: Uint32Array;
  rMinNm: number;
  rMaxNm: number;
  nBins: number;
  excludeSelf?: boolean;
}): RdfResult {
  const raw = compute_rdf_json(
    params.nFrames,
    params.nAtoms,
    params.positionsNm,
    params.boxesH9,
    params.selA,
    params.selB,
    params.rMinNm,
    params.rMaxNm,
    params.nBins,
    params.excludeSelf ?? true,
  );
  return JSON.parse(raw) as RdfResult;
}

export function computeMsd(params: {
  nFrames: number;
  nAtoms: number;
  positionsNm: Float64Array;
  boxesH9: Float64Array;
  imageFlags?: Int32Array;
  alreadyUnwrapped?: boolean;
  selIndices: Uint32Array;
  dtFramePs: number;
  fitMinPs?: number;
  fitMaxPs?: number;
}): MsdResult {
  const raw = compute_msd_json(
    params.nFrames,
    params.nAtoms,
    params.positionsNm,
    params.boxesH9,
    params.imageFlags,
    params.alreadyUnwrapped ?? false,
    params.selIndices,
    params.dtFramePs,
    params.fitMinPs,
    params.fitMaxPs,
  );
  return JSON.parse(raw) as MsdResult;
}

export function fitMsdDiffusion(
  lagTimesPs: Float64Array,
  msdNm2: Float64Array,
  fitMinPs: number,
  fitMaxPs: number,
): DiffusionFitResult {
  return JSON.parse(
    fit_msd_diffusion_json(lagTimesPs, msdNm2, fitMinPs, fitMaxPs),
  ) as DiffusionFitResult;
}

export function computeRmsdRmsf(params: {
  nFrames: number;
  nAtoms: number;
  positionsNm: Float64Array;
  boxesH9: Float64Array;
  imageFlags?: Int32Array;
  alreadyUnwrapped?: boolean;
  selIndices: Uint32Array;
  refFrame?: number;
  resIdsForSel?: Int32Array;
}): RmsdRmsfResult {
  const raw = compute_rmsd_rmsf_json(
    params.nFrames,
    params.nAtoms,
    params.positionsNm,
    params.boxesH9,
    params.imageFlags,
    params.alreadyUnwrapped ?? false,
    params.selIndices,
    params.refFrame ?? 0,
    params.resIdsForSel,
  );
  return JSON.parse(raw) as RmsdRmsfResult;
}

export function computeRg(params: {
  nFrames: number;
  nAtoms: number;
  positionsNm: Float64Array;
  boxesH9: Float64Array;
  imageFlags?: Int32Array;
  alreadyUnwrapped?: boolean;
  massesAmu: Float64Array;
  selIndices: Uint32Array;
}): RgResult {
  const raw = compute_rg_json(
    params.nFrames,
    params.nAtoms,
    params.positionsNm,
    params.boxesH9,
    params.imageFlags,
    params.alreadyUnwrapped ?? false,
    params.massesAmu,
    params.selIndices,
  );
  return JSON.parse(raw) as RgResult;
}

export function computeHBonds(params: {
  nFrames: number;
  nAtoms: number;
  positionsNm: Float64Array;
  boxesH9: Float64Array;
  donorHPairs: Uint32Array;
  acceptors: Uint32Array;
  daCutoffNm?: number;
  dhaAngleDeg?: number;
}): HBondResult {
  const raw = compute_hbonds_json(
    params.nFrames,
    params.nAtoms,
    params.positionsNm,
    params.boxesH9,
    params.donorHPairs,
    params.acceptors,
    params.daCutoffNm ?? 0.3,
    params.dhaAngleDeg ?? 150.0,
  );
  return JSON.parse(raw) as HBondResult;
}

export function computeSasa(params: {
  nFrames: number;
  nAtoms: number;
  positionsNm: Float64Array;
  boxesH9?: Float64Array;
  vdwRadiiNm: Float64Array;
  selIndices: Uint32Array;
  probeRadiusNm?: number;
  nSpherePoints?: number;
}): SasaResult {
  const raw = compute_sasa_json(
    params.nFrames,
    params.nAtoms,
    params.positionsNm,
    params.boxesH9,
    params.vdwRadiiNm,
    params.selIndices,
    params.probeRadiusNm ?? 0.14,
    params.nSpherePoints ?? 4096,
  );
  return JSON.parse(raw) as SasaResult;
}

export function computeFlyvbjergPetersen(values: Float64Array): FlyvbjergPetersenResult {
  return JSON.parse(flyvbjerg_petersen_json(values)) as FlyvbjergPetersenResult;
}

export function analyzeThermodynamics(
  timesPs: Float64Array,
  values: Float64Array,
  zThreshold = 3.2,
): ThermoSeriesSummary {
  return JSON.parse(
    analyze_thermodynamics_json(timesPs, values, zThreshold),
  ) as ThermoSeriesSummary;
}
