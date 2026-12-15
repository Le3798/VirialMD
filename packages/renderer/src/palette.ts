/**
 * Refined Color-Blind-Safe CPK & Okabe-Ito Scientific Molecular Palette.
 * All RGB values are returned in linear-ish sRGB [0..1] for crisp rendering on both
 * Dark Lab (`#0B0E14`) and Light White Publication (`#FFFFFF`) canvases.
 */

export interface ElementVisualSpec {
  element: string;
  rgbDark: [number, number, number];
  rgbLight: [number, number, number];
  vdwRadiusNm: number;
}

const SOLVENT_RESNAMES = new Set(['SOL', 'WAT', 'HOH', 'TIP3', 'SPC', 'SPCE', 'TIP4', 'TIP4P']);

export function isSolventResidueName(resName: string): boolean {
  return SOLVENT_RESNAMES.has(resName.trim().toUpperCase());
}

/** Infers chemical element symbol cleanly from atom name & atomic mass (amu). */
export function inferElement(atomName: string, massAmu: number): string {
  const clean = atomName.trim().toUpperCase();
  if (clean.startsWith('AR') || (massAmu > 38.0 && massAmu < 41.0)) return 'Ar';
  if (clean.startsWith('CL') || (massAmu > 34.0 && massAmu < 37.0)) return 'Cl';
  if (clean.startsWith('NA') || (massAmu > 22.0 && massAmu < 24.0)) return 'Na';
  if (clean.startsWith('OW') || clean.startsWith('O') || (massAmu > 15.0 && massAmu < 17.0)) return 'O';
  if (clean.startsWith('HW') || clean.startsWith('H') || (massAmu > 0.5 && massAmu < 2.5)) return 'H';
  if (clean.startsWith('N') || (massAmu > 13.2 && massAmu < 15.0)) return 'N';
  if (clean.startsWith('S') || (massAmu > 31.0 && massAmu < 33.5)) return 'S';
  if (clean.startsWith('P') || (massAmu > 30.0 && massAmu < 31.5)) return 'P';
  if (clean.startsWith('C') || (massAmu > 11.0 && massAmu < 13.2)) return 'C';
  return 'X';
}

const PALETTE: Record<string, ElementVisualSpec> = {
  // Refined CPK harmonized with Okabe-Ito color-blind-safe contrast
  C: {
    element: 'C',
    rgbDark: [0.42, 0.48, 0.57],
    rgbLight: [0.24, 0.28, 0.35],
    vdwRadiusNm: 0.17,
  },
  H: {
    element: 'H',
    rgbDark: [0.87, 0.90, 0.95],
    rgbLight: [0.76, 0.80, 0.86],
    vdwRadiusNm: 0.11,
  },
  O: {
    element: 'O',
    rgbDark: [0.88, 0.34, 0.12], // Okabe-Ito vermilion
    rgbLight: [0.84, 0.28, 0.06],
    vdwRadiusNm: 0.152,
  },
  N: {
    element: 'N',
    rgbDark: [0.15, 0.52, 0.82], // Okabe-Ito blue
    rgbLight: [0.06, 0.42, 0.72],
    vdwRadiusNm: 0.155,
  },
  S: {
    element: 'S',
    rgbDark: [0.90, 0.65, 0.08], // Okabe-Ito orange/gold
    rgbLight: [0.82, 0.56, 0.02],
    vdwRadiusNm: 0.18,
  },
  P: {
    element: 'P',
    rgbDark: [0.92, 0.52, 0.14],
    rgbLight: [0.85, 0.45, 0.08],
    vdwRadiusNm: 0.18,
  },
  Ar: {
    element: 'Ar',
    rgbDark: [0.34, 0.71, 0.91], // Okabe-Ito sky blue
    rgbLight: [0.12, 0.53, 0.78],
    vdwRadiusNm: 0.188,
  },
  Na: {
    element: 'Na',
    rgbDark: [0.80, 0.47, 0.65], // Okabe-Ito reddish purple
    rgbLight: [0.72, 0.38, 0.58],
    vdwRadiusNm: 0.20,
  },
  Cl: {
    element: 'Cl',
    rgbDark: [0.0, 0.62, 0.45], // Okabe-Ito bluish green
    rgbLight: [0.0, 0.54, 0.38],
    vdwRadiusNm: 0.175,
  },
  X: {
    element: 'X',
    rgbDark: [0.62, 0.67, 0.75],
    rgbLight: [0.45, 0.50, 0.58],
    vdwRadiusNm: 0.16,
  },
};

export function getElementVisual(element: string): ElementVisualSpec {
  return PALETTE[element] ?? PALETTE.X!;
}

/** Okabe-Ito categorical plot palette (8 color-blind-safe hex colors). */
export const OKABE_ITO_HEX = [
  '#56B4E9', // Sky Blue
  '#E69F00', // Orange
  '#009E73', // Bluish Green
  '#CC79A7', // Reddish Purple
  '#D55E00', // Vermilion
  '#0072B2', // Blue
  '#F0E442', // Yellow
  '#94A3B8', // Neutral Slate
] as const;
