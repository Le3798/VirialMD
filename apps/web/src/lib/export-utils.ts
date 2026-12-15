/**
 * Force-field U(r) & F(r) analytical evaluator (matching WGSL kernels exactly)
 * and one-click CSV / JSON / .gro / PNG / clipboard export helpers.
 */

import {
  COULOMB_CONST_KJ_NM_MOL_E2,
  computeDsfCoeffs,
  computeForceSwitchCoeffs,
  computeReactionFieldCoeffs,
  erfcF64,
  type CoulombKind,
  type VdwModifierKind,
} from '@virialmd/wgsl-physics';

export interface PairPotentialCurve {
  rNm: number[];
  uLj: number[];
  fLj: number[];
  uCoul: number[];
  fCoul: number[];
  uTot: number[];
  fTot: number[];
}

export function evaluatePairPotentialCurves(params: {
  sigmaNm: number;
  epsilonKjMol: number;
  qI: number;
  qJ: number;
  rSwitchNm: number;
  rcNm: number;
  vdwModifier: VdwModifierKind;
  coulombType: CoulombKind;
  epsilonRf?: number;
  dsfAlphaNmInv?: number;
  nPoints?: number;
}): PairPotentialCurve {
  const {
    sigmaNm,
    epsilonKjMol,
    qI,
    qJ,
    rSwitchNm,
    rcNm,
    vdwModifier,
    coulombType,
    epsilonRf = 0,
    dsfAlphaNmInv = 2.0,
    nPoints = 180,
  } = params;

  const rMin = Math.max(0.18, sigmaNm * 0.84);
  const rMax = rcNm * 1.15;
  const c6 = 4.0 * epsilonKjMol * Math.pow(sigmaNm, 6);
  const c12 = 4.0 * epsilonKjMol * Math.pow(sigmaNm, 12);

  const fs =
    vdwModifier === 'force_switch' && rSwitchNm < rcNm
      ? computeForceSwitchCoeffs(rSwitchNm, rcNm)
      : null;
  const invRc6 = Math.pow(rcNm, -6);
  const invRc12 = invRc6 * invRc6;
  const rf = computeReactionFieldCoeffs(rcNm, 1.0, epsilonRf);
  const dsf = computeDsfCoeffs(rcNm, dsfAlphaNmInv);
  const fqq = COULOMB_CONST_KJ_NM_MOL_E2 * qI * qJ;

  const rNm: number[] = [];
  const uLj: number[] = [];
  const fLj: number[] = [];
  const uCoul: number[] = [];
  const fCoul: number[] = [];
  const uTot: number[] = [];
  const fTot: number[] = [];

  for (let k = 0; k < nPoints; k++) {
    const r = rMin + ((rMax - rMin) * k) / (nPoints - 1);
    rNm.push(r);

    let ul = 0;
    let fl = 0;
    if (r < rcNm && (c6 !== 0 || c12 !== 0)) {
      const ir = 1.0 / r;
      const ir6 = Math.pow(ir, 6);
      const ir12 = ir6 * ir6;
      if (vdwModifier === 'force_switch' && fs) {
        if (r <= rSwitchNm) {
          ul = c12 * (ir12 - fs.c12Shift) - c6 * (ir6 - fs.c6Shift);
          fl = (12.0 * c12 * ir12 - 6.0 * c6 * ir6) * ir;
        } else {
          const u = r - rSwitchNm;
          const u2 = u * u;
          const u3 = u2 * u;
          const u4 = u2 * u2;
          const phi6 = ir6 - (fs.a6 / 3.0) * u3 - (fs.b6 / 4.0) * u4 - fs.c6Shift;
          const phi12 = ir12 - (fs.a12 / 3.0) * u3 - (fs.b12 / 4.0) * u4 - fs.c12Shift;
          const psi6 = 6.0 * ir6 * ir + fs.a6 * u2 + fs.b6 * u3;
          const psi12 = 12.0 * ir12 * ir + fs.a12 * u2 + fs.b12 * u3;
          ul = c12 * phi12 - c6 * phi6;
          fl = c12 * psi12 - c6 * psi6;
        }
      } else if (vdwModifier === 'potential_shift') {
        ul = c12 * (ir12 - invRc12) - c6 * (ir6 - invRc6);
        fl = (12.0 * c12 * ir12 - 6.0 * c6 * ir6) * ir;
      } else if (vdwModifier === 'force_shift') {
        const fc = (12.0 * c12 * invRc12 - 6.0 * c6 * invRc6) / rcNm;
        ul = c12 * (ir12 - invRc12) - c6 * (ir6 - invRc6) + fc * (r - rcNm);
        fl = (12.0 * c12 * ir12 - 6.0 * c6 * ir6) * ir - fc;
      } else {
        ul = c12 * ir12 - c6 * ir6;
        fl = (12.0 * c12 * ir12 - 6.0 * c6 * ir6) * ir;
      }
    }

    let uc = 0;
    let fc = 0;
    if (r < rcNm && Math.abs(fqq) > 1e-12 && coulombType !== 'none') {
      const ir = 1.0 / r;
      if (coulombType === 'reaction_field') {
        uc = fqq * (ir + rf.kRf * r * r - rf.cRf);
        fc = fqq * (ir * ir - 2.0 * rf.kRf * r);
      } else if (coulombType === 'dsf') {
        const ar = dsfAlphaNmInv * r;
        const erfcAr = erfcF64(ar);
        const twoSqrtPi = 2.0 / Math.sqrt(Math.PI);
        uc = fqq * (erfcAr * ir - dsf.bCut + dsf.aCut * (r - rcNm));
        fc = fqq * (erfcAr * ir * ir + twoSqrtPi * dsfAlphaNmInv * Math.exp(-ar * ar) * ir - dsf.aCut);
      } else if (coulombType === 'cutoff_shift') {
        uc = fqq * (ir - 1.0 / rcNm);
        fc = fqq * ir * ir;
      } else {
        uc = fqq * ir;
        fc = fqq * ir * ir;
      }
    }

    uLj.push(ul);
    fLj.push(fl);
    uCoul.push(uc);
    fCoul.push(fc);
    uTot.push(ul + uc);
    fTot.push(fl + fc);
  }

  return { rNm, uLj, fLj, uCoul, fCoul, uTot, fTot };
}

export function downloadTextFile(filename: string, content: string, mime = 'text/plain;charset=utf-8'): void {
  const blob = new Blob([content], { type: mime });
  downloadBlob(filename, blob);
}

export function downloadBlob(filename: string, blob: Blob): void {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export async function copyTextToClipboard(text: string): Promise<boolean> {
  try {
    if (navigator.clipboard && typeof navigator.clipboard.writeText === 'function') {
      await navigator.clipboard.writeText(text);
      return true;
    }
  } catch {
    // Fallback below (e.g., unfocused headless context)
  }
  try {
    const ta = document.createElement('textarea');
    ta.value = text;
    ta.style.position = 'fixed';
    ta.style.opacity = '0';
    document.body.appendChild(ta);
    ta.select();
    const ok = document.execCommand('copy');
    ta.remove();
    return ok;
  } catch {
    return false;
  }
}

export function formatGroSnapshot(params: {
  title: string;
  resIds: number[];
  resNames: string[];
  atomNames: string[];
  positionsNm: Float32Array | Float64Array;
  boxH9: Float32Array | readonly number[];
}): string {
  const n = params.atomNames.length;
  const lines = [params.title, String(n).padStart(5, ' ')];
  for (let i = 0; i < n; i++) {
    const rid = String((params.resIds[i] ?? 1) % 100000).padStart(5, ' ');
    const rnm = (params.resNames[i] ?? 'UNK').slice(0, 5).padEnd(5, ' ');
    const anm = (params.atomNames[i] ?? 'X').slice(0, 5).padStart(5, ' ');
    const aid = String((i + 1) % 100000).padStart(5, ' ');
    const x = (params.positionsNm[i * 3 + 0] ?? 0).toFixed(3).padStart(8, ' ');
    const y = (params.positionsNm[i * 3 + 1] ?? 0).toFixed(3).padStart(8, ' ');
    const z = (params.positionsNm[i * 3 + 2] ?? 0).toFixed(3).padStart(8, ' ');
    lines.push(`${rid}${rnm}${anm}${aid}${x}${y}${z}`);
  }
  const h = params.boxH9;
  const lx = h[0] ?? 3;
  const ly = h[4] ?? 3;
  const lz = h[8] ?? 3;
  const xy = h[3] ?? 0;
  const xz = h[6] ?? 0;
  const yz = h[7] ?? 0;
  if (Math.abs(xy) > 1e-6 || Math.abs(xz) > 1e-6 || Math.abs(yz) > 1e-6) {
    lines.push(
      `${lx.toFixed(5)} ${ly.toFixed(5)} ${lz.toFixed(5)} 0.00000 0.00000 ${xy.toFixed(5)} 0.00000 ${xz.toFixed(5)} ${yz.toFixed(5)}`,
    );
  } else {
    lines.push(`${lx.toFixed(5)} ${ly.toFixed(5)} ${lz.toFixed(5)}`);
  }
  return lines.join('\n') + '\n';
}

export function buildCsvFromColumns(headers: string[], cols: Array<readonly (number | string)[]>): string {
  const nRows = cols[0]?.length ?? 0;
  const lines = [headers.join(',')];
  for (let r = 0; r < nRows; r++) {
    lines.push(cols.map((c) => String(c[r] ?? '')).join(','));
  }
  return lines.join('\n') + '\n';
}
