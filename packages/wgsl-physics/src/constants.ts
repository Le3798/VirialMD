/**
 * Frozen CODATA 2018 / GROMACS canonical physical constants and LAMMPS I/O boundary unit conversions.
 * Matches ARCHITECTURE.md Section 3.
 */

export const KB_KJ_MOL_K = 0.008314462618;
export const COULOMB_CONST_KJ_NM_MOL_E2 = 138.935457644;
export const PRESSURE_FAC_BAR_PER_KJ_MOL_NM3 = 16.6053906717;

export const LAMMPS_REAL_TO_CANONICAL = {
  lengthNmPerA: 0.1,
  timePsPerFs: 0.001,
  energyKjPerKcal: 4.184,
  forceKjNmPerKcalA: 41.84,
  velocityNmPsPerAFs: 100.0,
  pressureBarPerAtm: 1.01325,
} as const;

export const LAMMPS_METAL_TO_CANONICAL = {
  lengthNmPerA: 0.1,
  timePsPerPs: 1.0,
  energyKjPerEv: 96.4853321233,
  forceKjNmPerEvA: 964.853321233,
  velocityNmPsPerAPs: 0.1,
  pressureBarPerBar: 1.0,
} as const;

export const LAMMPS_LJ_REDUCED = {
  sigma0Nm: 1.0,
  epsilon0KjMol: 1.0,
  mass0Amu: 1.0,
  kb: 1.0,
  coulombConst: 1.0,
  pressureFac: 1.0,
  tauStarPs: 1.0,
} as const;

// SimUniforms.flags bitmask definitions (frozen across TS & WGSL)
export const SIM_FLAG_TRICLINIC = 1 << 0;
export const SIM_FLAG_LJ_FORCE_SWITCH = 1 << 1;
export const SIM_FLAG_REDUCED_LJ = 1 << 2;
export const SIM_FLAG_LJ_POTENTIAL_SHIFT = 1 << 3;
export const SIM_FLAG_LJ_FORCE_SHIFT = 1 << 4;

// Coulomb mode encoded in bits 5..7: (flags >> 5) & 7
export const COUL_MODE_SHIFT = 5;
export const COUL_MODE_NONE = 0;
export const COUL_MODE_CUTOFF = 1;
export const COUL_MODE_CUTOFF_SHIFT = 2;
export const COUL_MODE_REACTION_FIELD = 3;
export const COUL_MODE_DSF = 4;
export const COUL_MODE_PME = 5;

// Thermostat mode encoded in bits 8..9: (flags >> 8) & 3
export const THERMO_MODE_SHIFT = 8;
export const THERMO_MODE_NONE = 0;
export const THERMO_MODE_VRESCALE = 1;
export const THERMO_MODE_LANGEVIN = 2;

// Barostat mode encoded in bits 10..11: (flags >> 10) & 3
export const BARO_MODE_SHIFT = 10;
export const BARO_MODE_NONE = 0;
export const BARO_MODE_CRESCALE = 1;
export const BARO_MODE_PR = 2;

// Linear COM velocity removal flag
export const SIM_FLAG_COMM_LINEAR = 1 << 12;
// Direct-space Coulomb potential shift (e.g. GROMACS PME Potential-shift-Verlet)
export const SIM_FLAG_COUL_SHIFT = 1 << 13;
// Anisotropic Parrinello-Rahman barostat flag (all 6 upper-triangular H entries active)
export const SIM_FLAG_PR_ANISO = 1 << 14;

export interface ForceSwitchCoeffs {
  a6: number;
  b6: number;
  c6Shift: number;
  a12: number;
  b12: number;
  c12Shift: number;
}

/**
 * Exact analytical GROMACS `vdw-modifier = Force-switch` / LAMMPS `pair_style lj/gromacs`
 * spline coefficients for r^-p (p = 6, 12) on [rSwitch, rc].
 */
export function computeForceSwitchCoeffs(rSwitch: number, rc: number): ForceSwitchCoeffs {
  if (!(rSwitch >= 0 && rc > rSwitch)) {
    throw new Error(`Invalid Force-switch radii: rSwitch=${rSwitch}, rc=${rc}`);
  }
  const delta = rc - rSwitch;
  const delta2 = delta * delta;
  const delta3 = delta2 * delta;
  const delta4 = delta2 * delta2;

  const computeP = (p: number) => {
    const rcPowP = Math.pow(rc, p);
    const rcPowP2 = rcPowP * rc * rc;
    const a = (p * ((p + 1) * rSwitch - (p + 4) * rc)) / (rcPowP2 * delta2);
    const b = (p * ((p + 3) * rc - (p + 1) * rSwitch)) / (rcPowP2 * delta3);
    const cShift = 1.0 / rcPowP - (a / 3.0) * delta3 - (b / 4.0) * delta4;
    return { a, b, cShift };
  };

  const p6 = computeP(6);
  const p12 = computeP(12);
  return {
    a6: p6.a,
    b6: p6.b,
    c6Shift: p6.cShift,
    a12: p12.a,
    b12: p12.b,
    c12Shift: p12.cShift,
  };
}

/**
 * GROMACS-exact Reaction-Field coefficients (Tironi et al. 1995):
 * Note: `epsilonRf === 0` denotes infinite reaction-field dielectric (conducting boundary).
 */
export function computeReactionFieldCoeffs(
  rcNm: number,
  epsilonR = 1.0,
  epsilonRf = 0.0,
): { kRf: number; cRf: number } {
  const rc3 = rcNm * rcNm * rcNm;
  if (epsilonRf === 0 || !Number.isFinite(epsilonRf)) {
    return {
      kRf: 1.0 / (2.0 * rc3),
      cRf: 3.0 / (2.0 * rcNm),
    };
  }
  const denom = 2.0 * epsilonRf + epsilonR;
  const kRf = (epsilonRf - epsilonR) / (denom * rc3);
  const cRf = (3.0 * epsilonRf) / (denom * rcNm);
  return { kRf, cRf };
}

/** High-accuracy float64 complementary error function erfc(x) (Cody 1969 rational Chebyshev, < 1.5e-15). */
export function erfcF64(x: number): number {
  const ax = Math.abs(x);
  if (ax > 27.0) {
    return x >= 0 ? 0.0 : 2.0;
  }
  let res: number;
  if (ax <= 0.46875) {
    const z = ax * ax;
    const num =
      ((((1.85777706184603153e-1 * z + 3.16112374387056560e0) * z + 1.13864154151050156e2) * z +
        3.77485237685302021e2) *
        z +
        3.20937758913846947e3);
    const den =
      ((((1.0 * z + 2.36012909523441209e1) * z + 2.44024637934444173e2) * z +
        1.28261652607737228e3) *
        z +
        2.84423683343917062e3);
    const erfVal = (ax * num) / den;
    return x >= 0 ? 1.0 - erfVal : 1.0 + erfVal;
  } else if (ax <= 4.0) {
    const num =
      (((((((2.15311535474403846e-8 * ax + 5.64188496988670089e-1) * ax + 8.88314979438837594e0) *
        ax +
        6.61191906371416295e1) *
        ax +
        2.98635138197400131e2) *
        ax +
        8.81952221241769090e2) *
        ax +
        1.71204761263407058e3) *
        ax +
        2.05107837782607147e3) *
        ax +
      1.23033935479799725e3;
    const den =
      (((((((1.0 * ax + 1.57449261107098347e1) * ax + 1.17693950891312499e2) * ax +
        5.37181101862009858e2) *
        ax +
        1.62138957456669019e3) *
        ax +
        3.29079923573345963e3) *
        ax +
        4.36261909014324716e3) *
        ax +
        3.43936767414372164e3) *
        ax +
      1.23033935480374942e3;
    res = (num / den) * Math.exp(-ax * ax);
  } else {
    const z = 1.0 / (ax * ax);
    const num =
      ((((1.63153871373020978e-2 * z + 3.05326634961232344e-1) * z + 3.60344899949804439e-1) * z +
        1.25781726111229246e-1) *
        z +
        1.60837851487422766e-2) *
        z +
      6.58749161529837803e-4;
    const den =
      ((((1.0 * z + 2.56852019228982242e0) * z + 1.87295284992346047e0) * z +
        5.27905102951428412e-1) *
        z +
        6.05183413124413191e-2) *
        z +
      2.33520497626869185e-3;
    const corr = z * (num / den);
    res = ((1.0 / Math.sqrt(Math.PI) - corr) / ax) * Math.exp(-ax * ax);
  }
  return x >= 0 ? res : 2.0 - res;
}

/**
 * Fennell & Gezelter (2006) / LAMMPS `coul/dsf` Damped Shifted Force coefficients in canonical nm^-1.
 */
export function computeDsfCoeffs(
  rcNm: number,
  alphaNmInv: number,
): { aCut: number; bCut: number; eShift: number; selfPrefactor: number } {
  const ar = alphaNmInv * rcNm;
  const erfcAr = erfcF64(ar);
  const twoOverSqrtPi = 2.0 / Math.sqrt(Math.PI);
  const bCut = erfcAr / rcNm;
  const aCut = erfcAr / (rcNm * rcNm) + (twoOverSqrtPi * alphaNmInv * Math.exp(-ar * ar)) / rcNm;
  const eShift = bCut + aCut * rcNm;
  const selfPrefactor = -(0.5 * eShift + alphaNmInv / Math.sqrt(Math.PI));
  return { aCut, bCut, eShift, selfPrefactor };
}

/** Splits an IEEE-754 float64 into a (hi, lo) pair of float32 values. */
export function splitF64ToDF(x: number): [number, number] {
  const hi = Math.fround(x);
  const lo = Math.fround(x - hi);
  return [hi, lo];
}

/** Recombines a (hi, lo) float32 pair into an IEEE-754 float64. */
export function combineDFToF64(hi: number, lo: number): number {
  return hi + lo;
}

/**
 * Exact GROMACS Ewald splitting parameter beta (nm^-1) solving erfc(beta * rc) = ewaldRtol
 * via high-precision float64 bisection (matches GROMACS `calc_ewaldcoeff_q` to ~1e-13).
 */
export function computeEwaldBeta(rcNm: number, ewaldRtol = 1e-5): number {
  if (!(rcNm > 0) || !(ewaldRtol > 0 && ewaldRtol < 1)) {
    throw new Error(`Invalid Ewald parameters: rcNm=${rcNm}, ewaldRtol=${ewaldRtol}`);
  }
  let lo = 0.0;
  let hi = 1.0;
  while (erfcF64(hi * rcNm) > ewaldRtol) {
    hi *= 2.0;
  }
  for (let iter = 0; iter < 80; iter++) {
    const mid = 0.5 * (lo + hi);
    if (erfcF64(mid * rcNm) > ewaldRtol) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  return 0.5 * (lo + hi);
}

export interface TriclinicBoxGeometry {
  h: [number, number, number, number, number, number]; // [lx, ly, lz, xy, xz, yz]
  hInvRows: [
    [number, number, number],
    [number, number, number],
    [number, number, number],
  ];
  volumeNm3: number;
  hPerpNm: [number, number, number];
  wsR2Bound: number;
  isTriclinic: boolean;
}

/**
 * Computes exact float64 inverse H^-1, volume, perpendicular box heights h_perp_alpha = 1 / ||(H^-1)_row||,
 * and Wigner-Seitz inscribed sphere bound 0.249 * min(h_perp)^2 for upper-triangular column-vector H.
 */
export function computeBoxGeometry(
  h: [number, number, number, number, number, number],
): TriclinicBoxGeometry {
  const [lx, ly, lz, xy, xz, yz] = h;
  if (!(lx > 0 && ly > 0 && lz > 0)) {
    throw new Error(`Invalid box diagonals: [${lx}, ${ly}, ${lz}]`);
  }
  const i00 = 1.0 / lx;
  const i01 = -xy / (lx * ly);
  const i02 = (xy * yz - ly * xz) / (lx * ly * lz);
  const i11 = 1.0 / ly;
  const i12 = -yz / (ly * lz);
  const i22 = 1.0 / lz;

  const hPerpX = 1.0 / Math.hypot(i00, i01, i02);
  const hPerpY = 1.0 / Math.hypot(i11, i12);
  const hPerpZ = lz;
  const minHPerp = Math.min(hPerpX, hPerpY, hPerpZ);
  const isTriclinic = Math.abs(xy) > 1e-12 || Math.abs(xz) > 1e-12 || Math.abs(yz) > 1e-12;

  return {
    h,
    hInvRows: [
      [i00, i01, i02],
      [0.0, i11, i12],
      [0.0, 0.0, i22],
    ],
    volumeNm3: lx * ly * lz,
    hPerpNm: [hPerpX, hPerpY, hPerpZ],
    wsR2Bound: 0.249 * minHPerp * minHPerp,
    isTriclinic,
  };
}

/** Returns the smallest power of 2 >= max(4, n), capped at 512. */
export function nextPow2Grid(n: number): number {
  let p = 4;
  while (p < n && p < 512) {
    p <<= 1;
  }
  return p;
}

/** Validates that a number is a power of 2 in [4, 512]. */
export function isPow2Grid(n: number): boolean {
  return Number.isInteger(n) && n >= 4 && n <= 512 && (n & (n - 1)) === 0;
}

/**
 * Exact 4th-order cubic B-spline reciprocal modulus |b_alpha(k)|^2 = 1 / (2/3 + 1/3 cos(2*pi*k/K))^2
 * (Essmann et al. 1995, Eq. 4.4).
 */
export function computePmeBsplineModSq(kGrid: number): Float32Array<ArrayBuffer> {
  const out = new Float32Array(new ArrayBuffer(kGrid * 4));
  const twoPiOverK = (2.0 * Math.PI) / kGrid;
  for (let k = 0; k < kGrid; k++) {
    const d = 2.0 / 3.0 + (1.0 / 3.0) * Math.cos(twoPiOverK * k);
    out[k] = 1.0 / (d * d);
  }
  return out;
}
