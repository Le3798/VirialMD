/**
 * Built-In 3-Second "Aha!" Interactive Presets + GROMACS/LAMMPS Bundle Loader (`apps/web`).
 *
 * Presets:
 *   1. `argon_nve`       — Liquid Argon NVE (1,372 atoms, Force-switch LJ, 94.4 K)
 *   2. `spce_water_npt`  — Rigid SPC/E Water NPT (512 waters / 1,536 atoms, SETTLE + RF + V/C-rescale)
 *   3. `solvated_ala`    — Solvated Alanine Dipeptide (ACE-1/ALA-2/NME-3 + 300 SPC/E waters = 922 atoms)
 *   4. `argon_10k`       — 10,000-Atom Liquid Argon GPU Rendering Benchmark
 */

import {
  initWasmIo,
  parseGromacsBundle,
  parseLammpsBundle,
  parsedSystemToEnginePayload,
  type ParsedSystemJson,
} from '@virialmd/wasm-io';
import { getElementVisual, inferElement, isSolventResidueName } from '@virialmd/renderer';
import type { InitialSystemPayload } from '@virialmd/wgsl-physics';
import type { SimLoadBundle } from './worker-protocol.ts';

export type PresetId = 'argon_nve' | 'spce_water_npt' | 'solvated_ala' | 'argon_10k';

export interface PresetCardInfo {
  id: PresetId;
  title: string;
  subtitle: string;
  atomsLabel: string;
  ensemble: string;
  visibleInRail: boolean;
}

export const PRESET_CARDS: PresetCardInfo[] = [
  {
    id: 'argon_nve',
    title: 'Liquid Argon NVE',
    subtitle: 'Force-switch LJ • 94.4 K • Velocity Verlet',
    atomsLabel: '1,372 atoms',
    ensemble: 'NVE',
    visibleInRail: true,
  },
  {
    id: 'spce_water_npt',
    title: 'Rigid SPC/E Water NPT',
    subtitle: 'SETTLE • Reaction-Field • 300 K / 1 bar',
    atomsLabel: '1,536 atoms (512 H₂O)',
    ensemble: 'NPT',
    visibleInRail: true,
  },
  {
    id: 'solvated_ala',
    title: 'Solvated Alanine Dipeptide',
    subtitle: 'ACE–ALA–NME • Bonded + SHAKE + SETTLE',
    atomsLabel: '922 atoms (22 + 300 H₂O)',
    ensemble: 'NPT',
    visibleInRail: true,
  },
  {
    id: 'argon_10k',
    title: '10k-Atom Argon GPU Benchmark',
    subtitle: 'Force-switch LJ • Zero-Copy 3D Viewport Stress Test',
    atomsLabel: '10,000 atoms',
    ensemble: 'NVE',
    visibleInRail: false,
  },
];

// Deterministic PRNG (Mulberry32) for clean reproducible starting configurations
function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function randomRotationMatrix(rand: () => number): [number, number, number, number, number, number, number, number, number] {
  // Shoemake uniform SO(3) quaternion
  const u1 = rand();
  const u2 = 2 * Math.PI * rand();
  const u3 = 2 * Math.PI * rand();
  const sq1 = Math.sqrt(1 - u1);
  const sq2 = Math.sqrt(u1);
  const x = sq1 * Math.sin(u2);
  const y = sq1 * Math.cos(u2);
  const z = sq2 * Math.sin(u3);
  const w = sq2 * Math.cos(u3);
  return [
    1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
    2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
    2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
  ];
}

function rotateVec(
  m: readonly [number, number, number, number, number, number, number, number, number],
  v: readonly [number, number, number],
): [number, number, number] {
  return [
    m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
    m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
    m[6] * v[0] + m[7] * v[1] + m[8] * v[2],
  ];
}

const SPCE_DOH = 0.1;
const SPCE_DHH = 0.1632993161855452;
const SPCE_SIGMA_O = 0.316557;
const SPCE_EPS_O = 0.650194;
const SPCE_Q_O = -0.8476;
const SPCE_Q_H = 0.4238;
const SPCE_M_O = 15.9994;
const SPCE_M_H = 1.008;

const WATER_LOCAL: Array<[number, number, number]> = [
  [0, 0, 0],
  [-0.5 * SPCE_DHH, Math.sqrt(SPCE_DOH * SPCE_DOH - 0.25 * SPCE_DHH * SPCE_DHH), 0],
  [0.5 * SPCE_DHH, Math.sqrt(SPCE_DOH * SPCE_DOH - 0.25 * SPCE_DHH * SPCE_DHH), 0],
];

function formatGro(
  title: string,
  resIds: number[],
  resNames: string[],
  atomNames: string[],
  coords: number[],
  boxL: [number, number, number],
): string {
  const n = atomNames.length;
  const lines = [title, String(n).padStart(5, ' ')];
  for (let i = 0; i < n; i++) {
    const rid = String(resIds[i]! % 100000).padStart(5, ' ');
    const rnm = resNames[i]!.padEnd(5, ' ').slice(0, 5);
    const anm = atomNames[i]!.padStart(5, ' ').slice(0, 5);
    const aid = String((i + 1) % 100000).padStart(5, ' ');
    const x = coords[i * 3 + 0]!.toFixed(3).padStart(8, ' ');
    const y = coords[i * 3 + 1]!.toFixed(3).padStart(8, ' ');
    const z = coords[i * 3 + 2]!.toFixed(3).padStart(8, ' ');
    lines.push(`${rid}${rnm}${anm}${aid}${x}${y}${z}`);
  }
  lines.push(`${boxL[0].toFixed(5)} ${boxL[1].toFixed(5)} ${boxL[2].toFixed(5)}`);
  return lines.join('\n') + '\n';
}

function buildSpceItp(): string {
  return `[ moleculetype ]
SOL 2

[ atoms ]
1 OW 1 SOL OW  1 ${SPCE_Q_O.toFixed(6)} ${SPCE_M_O.toFixed(6)}
2 HW 1 SOL HW1 1 ${SPCE_Q_H.toFixed(6)} ${SPCE_M_H.toFixed(6)}
3 HW 1 SOL HW2 1 ${SPCE_Q_H.toFixed(6)} ${SPCE_M_H.toFixed(6)}

[ settles ]
1 1 ${SPCE_DOH.toFixed(10)} ${SPCE_DHH.toFixed(10)}

[ exclusions ]
1 2 3
2 1 3
3 1 2
`;
}

/** Builds Liquid Argon FCC system for either 1,372 atoms or 10,000 atoms. */
function buildArgonPreset(id: 'argon_nve' | 'argon_10k'): SimLoadBundle {
  const is10k = id === 'argon_10k';
  const nAtoms = is10k ? 10_000 : 1372;
  const nx = is10k ? 14 : 7;
  const ny = is10k ? 14 : 7;
  const nz = is10k ? 13 : 7;
  // Density 1.374 g/cm^3 -> number density n = 20.713 atoms/nm^3
  const boxL = Math.cbrt(nAtoms / 20.713);
  const ax = boxL / nx;
  const ay = boxL / ny;
  const az = boxL / nz;

  const basis: Array<[number, number, number]> = [
    [0.0, 0.0, 0.0],
    [0.5, 0.5, 0.0],
    [0.5, 0.0, 0.5],
    [0.0, 0.5, 0.5],
  ];

  const rand = mulberry32(is10k ? 202610000 : 202601372);
  const positionsNm = new Float64Array(nAtoms * 3);
  const velocitiesNmPs = new Float64Array(nAtoms * 3);
  const massesAmu = new Float64Array(nAtoms);
  const chargesE = new Float64Array(nAtoms);
  const atomTypes = new Uint32Array(nAtoms);
  const molIds = new Int32Array(nAtoms);
  const atomNames: string[] = new Array(nAtoms);
  const resNames: string[] = new Array(nAtoms);
  const resIds: number[] = new Array(nAtoms);
  const isSolvent = new Uint8Array(nAtoms); // Argon is the main fluid (solute = 0)
  const vdwRadiiNm: number[] = new Array(nAtoms);
  const rdfMsdIndices: number[] = [];

  let count = 0;
  outer: for (let ix = 0; ix < nx; ix++) {
    for (let iy = 0; iy < ny; iy++) {
      for (let iz = 0; iz < nz; iz++) {
        for (const [bx, by, bz] of basis) {
          if (count >= nAtoms) break outer;
          const jitter = 0.012;
          const x = ((ix + bx + 0.25) * ax + (rand() - 0.5) * jitter + boxL) % boxL;
          const y = ((iy + by + 0.25) * ay + (rand() - 0.5) * jitter + boxL) % boxL;
          const z = ((iz + bz + 0.25) * az + (rand() - 0.5) * jitter + boxL) % boxL;
          positionsNm[count * 3 + 0] = x;
          positionsNm[count * 3 + 1] = y;
          positionsNm[count * 3 + 2] = z;
          massesAmu[count] = 39.948;
          chargesE[count] = 0;
          atomTypes[count] = 0;
          molIds[count] = count;
          atomNames[count] = 'Ar';
          resNames[count] = 'ARG';
          resIds[count] = 1;
          isSolvent[count] = 0;
          vdwRadiiNm[count] = 0.188;
          if (count < 512) rdfMsdIndices.push(count);
          count++;
        }
      }
    }
  }

  const payload: InitialSystemPayload = {
    nAtoms,
    nTypes: 1,
    positionsNm,
    velocitiesNmPs,
    hasVelocities: false,
    genTempK: 94.4,
    massesAmu,
    chargesE,
    atomTypes,
    molIds,
    boxLengthsNm: [boxL, boxL, boxL],
    nbPairs: [
      {
        typeI: 0,
        typeJ: 0,
        sigmaNm: 0.3405,
        epsilonKjMol: 0.996075,
      },
    ],
    dtPs: 0.001,
    rSwitchNm: 0.9,
    rcNm: 1.0,
    rSkinNm: 0.2,
    vdwModifier: 'force_switch',
    coulombType: 'none',
    thermostat: 'none',
    barostat: 'none',
    commMode: 'linear',
    prngSeed: [0x56495241, is10k ? 0x00010000 : 0x00001372],
  };

  return {
    id,
    name: is10k ? 'Liquid Argon 10k Benchmark' : 'Liquid Argon NVE',
    ensembleLabel: 'NVE',
    payload,
    visualMeta: {
      nAtoms,
      atomNames,
      resNames,
      resIds,
      massesAmu,
      bondPairs: new Uint32Array(0),
      isSolvent,
    },
    donorHPairs: [],
    acceptors: [],
    vdwRadiiNm,
    soluteIndices: Array.from({ length: Math.min(256, nAtoms) }, (_, i) => i),
    rdfMsdIndices,
    soluteResidues: [
      {
        resId: 1,
        resName: 'ARG',
        atomIndices: Array.from({ length: Math.min(64, nAtoms) }, (_, i) => i),
      },
    ],
  };
}

/** Extracts visual bonds, H-bond donors/acceptors, vdW radii, and residue lists from a parsed WASM system. */
export function buildBundleFromParsedSystem(
  id: string,
  name: string,
  sys: ParsedSystemJson,
  sourceFiles?: Record<string, string>,
): SimLoadBundle {
  const payload = parsedSystemToEnginePayload(sys);
  const nAtoms = sys.n_atoms;

  // Combine harmonic bonds + constraint bonds + SETTLE O-H bonds for visual rendering
  const bondSet = new Set<string>();
  const bondArr: number[] = [];
  const addBond = (a: number, b: number) => {
    const lo = Math.min(a, b);
    const hi = Math.max(a, b);
    const k = `${lo}:${hi}`;
    if (!bondSet.has(k)) {
      bondSet.add(k);
      bondArr.push(lo, hi);
    }
  };
  for (const b of sys.bonds) addBond(b.i, b.j);
  for (const cb of sys.constraint_bonds) addBond(cb.i, cb.j);
  for (const s of sys.settles) {
    addBond(s.o, s.h1);
    addBond(s.o, s.h2);
  }

  const isSolvent = new Uint8Array(nAtoms);
  const vdwRadiiNm: number[] = new Array(nAtoms);
  const soluteIndices: number[] = [];
  const oxygenOrHeavyIndices: number[] = [];
  const acceptors: number[] = [];
  const residueMap = new Map<number, { resId: number; resName: string; atomIndices: number[] }>();

  for (let i = 0; i < nAtoms; i++) {
    const aname = sys.atom_names[i] ?? 'X';
    const rname = sys.res_names[i] ?? 'UNK';
    const rid = sys.res_ids[i] ?? 1;
    const mass = sys.masses_amu[i] ?? 12.0;
    const elem = inferElement(aname, mass);
    const solv = isSolventResidueName(rname) ? 1 : 0;
    isSolvent[i] = solv;
    vdwRadiiNm[i] = getElementVisual(elem).vdwRadiusNm;

    if (!solv) {
      soluteIndices.push(i);
      let entry = residueMap.get(rid);
      if (!entry) {
        entry = { resId: rid, resName: rname, atomIndices: [] };
        residueMap.set(rid, entry);
      }
      entry.atomIndices.push(i);
    }
    if (elem === 'O' || elem === 'N') {
      acceptors.push(i);
    }
    if (elem === 'O' || (soluteIndices.length === 0 && elem !== 'H')) {
      oxygenOrHeavyIndices.push(i);
    }
  }

  // Covalent donor-H pairs (O-H and N-H) from SETTLE + covalent bonds
  const donorHPairs: number[] = [];
  const dhSet = new Set<string>();
  const addDh = (d: number, h: number) => {
    const k = `${d}:${h}`;
    if (!dhSet.has(k)) {
      dhSet.add(k);
      donorHPairs.push(d, h);
    }
  };
  for (const s of sys.settles) {
    addDh(s.o, s.h1);
    addDh(s.o, s.h2);
  }
  for (let k = 0; k < bondArr.length; k += 2) {
    const a = bondArr[k]!;
    const b = bondArr[k + 1]!;
    const ea = inferElement(sys.atom_names[a] ?? '', sys.masses_amu[a] ?? 12);
    const eb = inferElement(sys.atom_names[b] ?? '', sys.masses_amu[b] ?? 12);
    if ((ea === 'O' || ea === 'N') && eb === 'H') addDh(a, b);
    else if ((eb === 'O' || eb === 'N') && ea === 'H') addDh(b, a);
  }

  const p = sys.params;
  const ensembleLabel =
    p.barostat !== 'none'
      ? `NPT (${p.barostat === 'parrinello_rahman' ? 'PR' : 'C-rescale'})`
      : p.thermostat !== 'none'
        ? `NVT (${p.thermostat === 'langevin' ? 'Langevin' : 'V-rescale'})`
        : 'NVE';

  const effSolute =
    soluteIndices.length > 0
      ? soluteIndices
      : oxygenOrHeavyIndices.slice(0, Math.min(64, oxygenOrHeavyIndices.length));

  const soluteResidues =
    residueMap.size > 0
      ? Array.from(residueMap.values()).sort((a, b) => a.resId - b.resId)
      : [{ resId: 1, resName: sys.res_names[0] ?? 'SOL', atomIndices: effSolute.slice(0, 12) }];

  return {
    id,
    name,
    ensembleLabel,
    payload,
    visualMeta: {
      nAtoms,
      atomNames: sys.atom_names,
      resNames: sys.res_names,
      resIds: sys.res_ids,
      massesAmu: payload.massesAmu,
      bondPairs: Uint32Array.from(bondArr),
      isSolvent,
    },
    sourceFiles,
    donorHPairs,
    acceptors,
    vdwRadiiNm,
    soluteIndices: effSolute,
    rdfMsdIndices:
      oxygenOrHeavyIndices.length > 0
        ? oxygenOrHeavyIndices
        : Array.from({ length: Math.min(256, nAtoms) }, (_, i) => i),
    soluteResidues,
  };
}

/** Preset 2: Rigid SPC/E Water NPT (512 waters = 1,536 atoms). */
async function buildSpceWaterPreset(): Promise<SimLoadBundle> {
  await initWasmIo();
  const nMol = 512;
  const grid = 8;
  const boxL = 2.65;
  const rand = mulberry32(20260512);

  const coords: number[] = [];
  const resIds: number[] = [];
  const resNames: string[] = [];
  const atomNames: string[] = [];
  let idx = 0;
  for (let ix = 0; ix < grid; ix++) {
    for (let iy = 0; iy < grid; iy++) {
      for (let iz = 0; iz < grid; iz++) {
        idx++;
        const cx = ((ix + 0.5) * boxL) / grid;
        const cy = ((iy + 0.5) * boxL) / grid;
        const cz = ((iz + 0.5) * boxL) / grid;
        const rot = randomRotationMatrix(rand);
        for (let a = 0; a < 3; a++) {
          const rv = rotateVec(rot, WATER_LOCAL[a]!);
          coords.push(cx + rv[0], cy + rv[1], cz + rv[2]);
        }
        resIds.push(idx, idx, idx);
        resNames.push('SOL', 'SOL', 'SOL');
        atomNames.push('OW', 'HW1', 'HW2');
      }
    }
  }

  const files: Record<string, string> = {
    'ff_water.itp': `[ defaults ]
1 2 yes 0.5 0.8333333333333334

[ atomtypes ]
OW ${SPCE_M_O.toFixed(6)} 0.0 A ${SPCE_SIGMA_O.toFixed(6)} ${SPCE_EPS_O.toFixed(6)}
HW ${SPCE_M_H.toFixed(6)} 0.0 A 0.0 0.0
`,
    'spce.itp': buildSpceItp(),
    'topol.top': `#include "ff_water.itp"
#include "spce.itp"

[ system ]
Rigid SPC/E Water NPT (512 molecules)

[ molecules ]
SOL ${nMol}
`,
    'init.gro': formatGro('Rigid SPC/E Water 512', resIds, resNames, atomNames, coords, [boxL, boxL, boxL]),
    'run.mdp': `integrator = md-vv
dt = 0.002
nsteps = 50000
cutoff-scheme = Verlet
rlist = 1.05
vdwtype = Cut-off
vdw-modifier = Potential-shift-Verlet
rvdw = 0.9
coulombtype = Reaction-Field
rcoulomb = 0.9
epsilon-r = 1.0
epsilon-rf = 0
tcoupl = V-rescale
ref-t = 300.0
tau-t = 0.5
pcoupl = C-rescale
ref-p = 1.0
tau-p = 1.0
compressibility = 4.5e-5
gen-vel = yes
gen-temp = 300.0
gen-seed = 20260512
comm-mode = Linear
`,
  };

  const parsed = parseGromacsBundle(files, 'init.gro', 'topol.top', 'run.mdp');
  return buildBundleFromParsedSystem('spce_water_npt', 'Rigid SPC/E Water NPT', parsed, files);
}

/** Preset 3: Solvated Alanine Dipeptide (ACE-1, ALA-2, NME-3 + 300 SPC/E waters = 922 atoms). */
async function buildSolvatedAlaPreset(): Promise<SimLoadBundle> {
  await initWasmIo();

  const atoms: Array<[number, string, string, string, number, number]> = [
    [1, 'ACE', 'HH31', 'HC', 0.1123, 1.008],
    [1, 'ACE', 'CH3', 'CT', -0.3662, 12.011],
    [1, 'ACE', 'HH32', 'HC', 0.1123, 1.008],
    [1, 'ACE', 'HH33', 'HC', 0.1123, 1.008],
    [1, 'ACE', 'C', 'C', 0.5972, 12.011],
    [1, 'ACE', 'O', 'O', -0.5679, 15.9994],
    [2, 'ALA', 'N', 'N', -0.4157, 14.007],
    [2, 'ALA', 'H', 'H', 0.2719, 1.008],
    [2, 'ALA', 'CA', 'CT', 0.0337, 12.011],
    [2, 'ALA', 'HA', 'H1', 0.0823, 1.008],
    [2, 'ALA', 'CB', 'CT', -0.1825, 12.011],
    [2, 'ALA', 'HB1', 'HC', 0.0603, 1.008],
    [2, 'ALA', 'HB2', 'HC', 0.0603, 1.008],
    [2, 'ALA', 'HB3', 'HC', 0.0603, 1.008],
    [2, 'ALA', 'C', 'C', 0.5973, 12.011],
    [2, 'ALA', 'O', 'O', -0.5679, 15.9994],
    [3, 'NME', 'N', 'N', -0.4157, 14.007],
    [3, 'NME', 'H', 'H', 0.2719, 1.008],
    [3, 'NME', 'CH3', 'CT', -0.149, 12.011],
    [3, 'NME', 'HH31', 'H1', 0.0976, 1.008],
    [3, 'NME', 'HH32', 'H1', 0.0976, 1.008],
    [3, 'NME', 'HH33', 'H1', 0.0976, 1.008],
  ];

  const bonds: Array<[number, number, number, number]> = [
    [2, 1, 0.109, 284512.0], [2, 3, 0.109, 284512.0], [2, 4, 0.109, 284512.0],
    [2, 5, 0.1522, 265265.6], [5, 6, 0.1229, 476976.0], [5, 7, 0.1335, 410032.0],
    [7, 8, 0.101, 363171.2], [7, 9, 0.1449, 282001.6], [9, 10, 0.109, 284512.0],
    [9, 11, 0.1526, 259408.0], [11, 12, 0.109, 284512.0], [11, 13, 0.109, 284512.0], [11, 14, 0.109, 284512.0],
    [9, 15, 0.1522, 265265.6], [15, 16, 0.1229, 476976.0], [15, 17, 0.1335, 410032.0],
    [17, 18, 0.101, 363171.2], [17, 19, 0.1449, 282001.6],
    [19, 20, 0.109, 284512.0], [19, 21, 0.109, 284512.0], [19, 22, 0.109, 284512.0],
  ];

  const adj = new Map<number, number[]>();
  for (let i = 1; i <= 22; i++) adj.set(i, []);
  for (const [i, j] of bonds) {
    adj.get(i)!.push(j);
    adj.get(j)!.push(i);
  }

  const angles: string[] = [];
  for (let j = 1; j <= 22; j++) {
    const nbrs = [...adj.get(j)!].sort((a, b) => a - b);
    for (let a = 0; a < nbrs.length; a++) {
      for (let b = a + 1; b < nbrs.length; b++) {
        const i = nbrs[a]!;
        const k = nbrs[b]!;
        const tj = atoms[j - 1]![3];
        if ((i === 5 && j === 7 && k === 9) || (i === 15 && j === 17 && k === 19)) {
          angles.push(`${i} ${j} ${k} 5 121.9 418.4 0.245 8368.0`);
        } else if (tj === 'C' || tj === 'N') {
          angles.push(`${i} ${j} ${k} 1 120.0 585.76`);
        } else {
          angles.push(`${i} ${j} ${k} 1 109.5 418.4`);
        }
      }
    }
  }

  const pairs14 = new Set<string>();
  const dihedrals: string[] = [];
  for (const [j, k] of bonds) {
    const nj = [...adj.get(j)!].sort((a, b) => a - b);
    const nk = [...adj.get(k)!].sort((a, b) => a - b);
    for (const i of nj) {
      if (i === k) continue;
      for (const l of nk) {
        if (l === j || l === i) continue;
        pairs14.add(`${Math.min(i, l)} ${Math.max(i, l)}`);
        if ((i === 5 && j === 7 && k === 9 && l === 15) || (i === 15 && j === 9 && k === 7 && l === 5)) {
          dihedrals.push(`${i} ${j} ${k} ${l} 9 0.0 1.13 1`);
          dihedrals.push(`${i} ${j} ${k} ${l} 9 180.0 0.84 2`);
          dihedrals.push(`${i} ${j} ${k} ${l} 9 0.0 1.67 3`);
        } else if ((i === 7 && j === 9 && k === 15 && l === 17) || (i === 17 && j === 15 && k === 9 && l === 7)) {
          dihedrals.push(`${i} ${j} ${k} ${l} 9 0.0 1.88 1`);
          dihedrals.push(`${i} ${j} ${k} ${l} 9 180.0 1.26 2`);
          dihedrals.push(`${i} ${j} ${k} ${l} 9 180.0 0.63 3`);
        } else if ((j === 5 && k === 7) || (j === 7 && k === 5) || (j === 15 && k === 17) || (j === 17 && k === 15)) {
          dihedrals.push(`${i} ${j} ${k} ${l} 9 180.0 10.46 2`);
          dihedrals.push(`${i} ${j} ${k} ${l} 9 0.0 1.20 1`);
        } else if (((j === 9 && k === 11) || (j === 11 && k === 9)) && i === 10) {
          dihedrals.push(`${i} ${j} ${k} ${l} 3 0.65 1.95 0.0 -2.60 0.0 0.0`);
        } else {
          dihedrals.push(`${i} ${j} ${k} ${l} 1 0.0 0.65 3`);
        }
      }
    }
  }
  dihedrals.push('2 7 5 6 4 180.0 43.932 2');
  dihedrals.push('9 17 15 16 4 180.0 43.932 2');
  dihedrals.push('5 9 7 8 2 0.0 167.36');
  dihedrals.push('15 19 17 18 2 0.0 167.36');

  const alaLines = ['[ moleculetype ]', 'ALADIP 3', '', '[ atoms ]'];
  atoms.forEach(([rnr, rnm, anm, aty, q, m], i) => {
    alaLines.push(`${i + 1} ${aty} ${rnr} ${rnm} ${anm} ${i + 1} ${q.toFixed(5)} ${m.toFixed(4)}`);
  });
  alaLines.push('', '[ bonds ]');
  for (const [i, j, r0, kb] of bonds) {
    alaLines.push(`${i} ${j} 1 ${r0.toFixed(5)} ${kb.toFixed(2)}`);
  }
  alaLines.push('', '[ pairs ]');
  for (const p of Array.from(pairs14).sort()) {
    alaLines.push(`${p} 1`);
  }
  alaLines.push('', '[ angles ]', ...angles, '', '[ dihedrals ]', ...dihedrals);

  // Starting 3D coordinates centered in a 2.30 nm cubic box
  const boxL = 2.30;
  const shift = boxL * 0.5 - 1.25;
  const alaXyz: Array<[number, number, number]> = [
    [0.86, 1.31, 1.18], [0.92, 1.22, 1.20], [0.90, 1.15, 1.12], [0.89, 1.18, 1.29],
    [1.07, 1.25, 1.20], [1.12, 1.36, 1.21], [1.15, 1.14, 1.19], [1.10, 1.05, 1.17],
    [1.29, 1.15, 1.20], [1.33, 1.06, 1.16], [1.34, 1.16, 1.34], [1.30, 1.25, 1.39],
    [1.45, 1.17, 1.35], [1.31, 1.08, 1.40], [1.35, 1.27, 1.12], [1.30, 1.38, 1.12],
    [1.46, 1.24, 1.05], [1.50, 1.15, 1.07], [1.53, 1.34, 0.96], [1.62, 1.30, 0.92],
    [1.55, 1.43, 1.01], [1.47, 1.36, 0.87],
  ].map(([x, y, z]) => [x! + shift, y! + shift, z! + shift]);

  const coords: number[] = [];
  const resIds: number[] = [];
  const resNames: string[] = [];
  const atomNames: string[] = [];
  for (let i = 0; i < atoms.length; i++) {
    coords.push(alaXyz[i]![0], alaXyz[i]![1], alaXyz[i]![2]);
    resIds.push(atoms[i]![0]);
    resNames.push(atoms[i]![1]);
    atomNames.push(atoms[i]![2]);
  }

  // Solvate with 300 rotated SPC/E waters on 7x7x7 grid avoiding solute by >= 0.30 nm
  const rand = mulberry32(20260300);
  const gridN = 7;
  const targetWaters = 300;
  let nWat = 0;
  outerWat: for (let ix = 0; ix < gridN; ix++) {
    for (let iy = 0; iy < gridN; iy++) {
      for (let iz = 0; iz < gridN; iz++) {
        if (nWat >= targetWaters) break outerWat;
        const cx = ((ix + 0.5) * boxL) / gridN;
        const cy = ((iy + 0.5) * boxL) / gridN;
        const cz = ((iz + 0.5) * boxL) / gridN;
        let clash = false;
        for (const [sx, sy, sz] of alaXyz) {
          if (Math.hypot(sx - cx, sy - cy, sz - cz) < 0.30) {
            clash = true;
            break;
          }
        }
        if (clash) continue;
        nWat++;
        const rot = randomRotationMatrix(rand);
        for (let a = 0; a < 3; a++) {
          const rv = rotateVec(rot, WATER_LOCAL[a]!);
          coords.push(cx + rv[0], cy + rv[1], cz + rv[2]);
        }
        const rid = 3 + nWat;
        resIds.push(rid, rid, rid);
        resNames.push('SOL', 'SOL', 'SOL');
        atomNames.push('OW', 'HW1', 'HW2');
      }
    }
  }

  const files: Record<string, string> = {
    'ff_ala.itp': `[ defaults ]
1 2 yes 0.5 0.8333333333333334

[ atomtypes ]
CT 12.0110 0.0 A 0.339967 0.457730
C  12.0110 0.0 A 0.339967 0.359824
N  14.0070 0.0 A 0.325000 0.711280
O  15.9994 0.0 A 0.295992 0.878640
H   1.0080 0.0 A 0.106908 0.065689
H1  1.0080 0.0 A 0.247135 0.065689
HC  1.0080 0.0 A 0.264953 0.065689
OW ${SPCE_M_O.toFixed(6)} 0.0 A ${SPCE_SIGMA_O.toFixed(6)} ${SPCE_EPS_O.toFixed(6)}
HW ${SPCE_M_H.toFixed(6)} 0.0 A 0.0 0.0

[ pairtypes ]
CT CT 1 0.320000 0.280000
O  H  1 0.210000 0.150000
`,
    'ala_dipeptide.itp': alaLines.join('\n') + '\n',
    'spce.itp': buildSpceItp(),
    'topol.top': `#include "ff_ala.itp"
#include "ala_dipeptide.itp"
#include "spce.itp"

[ system ]
Solvated Alanine Dipeptide (ACE-ALA-NME + ${nWat} SPC/E)

[ molecules ]
ALADIP 1
SOL ${nWat}
`,
    'init.gro': formatGro('Solvated Alanine Dipeptide', resIds, resNames, atomNames, coords, [boxL, boxL, boxL]),
    'run.mdp': `integrator = md-vv
dt = 0.002
nsteps = 50000
cutoff-scheme = Verlet
rlist = 1.00
vdwtype = Cut-off
vdw-modifier = Potential-shift-Verlet
rvdw = 0.85
coulombtype = Reaction-Field
rcoulomb = 0.85
epsilon-r = 1.0
epsilon-rf = 0
constraints = h-bonds
constraint-algorithm = SHAKE
shake-tol = 1e-6
tcoupl = V-rescale
ref-t = 300.0
tau-t = 0.5
pcoupl = C-rescale
ref-p = 1.0
tau-p = 1.0
compressibility = 4.5e-5
gen-vel = yes
gen-temp = 300.0
gen-seed = 20260300
comm-mode = Linear
`,
  };

  const parsed = parseGromacsBundle(files, 'init.gro', 'topol.top', 'run.mdp');
  return buildBundleFromParsedSystem('solvated_ala', 'Solvated Alanine Dipeptide', parsed, files);
}

export async function buildPresetBundle(id: PresetId): Promise<SimLoadBundle> {
  switch (id) {
    case 'argon_nve':
      return buildArgonPreset('argon_nve');
    case 'argon_10k':
      return buildArgonPreset('argon_10k');
    case 'spce_water_npt':
      return buildSpceWaterPreset();
    case 'solvated_ala':
      return buildSolvatedAlaPreset();
  }
}

/**
 * Parses an uploaded in-memory virtual file map (`.gro/.top/.itp/.mdp` or LAMMPS `.data/.in`)
 * via `@virialmd/wasm-io` with exact file:line diagnostics on malformed inputs.
 */
export async function parseUploadedBundle(files: Record<string, string>): Promise<SimLoadBundle> {
  await initWasmIo();
  const names = Object.keys(files);
  const groFile = names.find((f) => f.toLowerCase().endsWith('.gro'));
  const topFile = names.find((f) => f.toLowerCase().endsWith('.top'));
  const mdpFile = names.find((f) => f.toLowerCase().endsWith('.mdp'));

  if (groFile && topFile) {
    const parsed = parseGromacsBundle(files, groFile, topFile, mdpFile);
    return buildBundleFromParsedSystem(
      `upload_${Date.now()}`,
      parsed.title || groFile.replace(/\.gro$/i, ''),
      parsed,
      files,
    );
  }

  const inFile = names.find((f) => f.toLowerCase().endsWith('.in') || f.toLowerCase().startsWith('in.'));
  const dataFile = names.find((f) => f.toLowerCase().endsWith('.data') || f.toLowerCase().endsWith('.lmp'));
  if (inFile) {
    const parsed = parseLammpsBundle(files, inFile, dataFile);
    return buildBundleFromParsedSystem(
      `upload_${Date.now()}`,
      parsed.title || inFile,
      parsed,
      files,
    );
  }

  throw new Error(
    `Unsupported file bundle (${names.join(', ')}). Upload GROMACS (.gro + .top + optional .itp/.mdp) or LAMMPS (.in + .data).`,
  );
}
