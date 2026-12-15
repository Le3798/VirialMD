/**
 * Summary-Level AI Interpretation Engine & Sanitization Guard (`apps/worker`).
 *
 * Strictly enforces:
 *   1. ZERO raw atomic coordinates, velocities, or raw trajectory buffers accepted.
 *   2. Deterministic structured mock mode when `AI_MOCK_MODE=1` / `true` (or no upstream key),
 *      emitting clickable frame & residue deep-link chips for the 3D workbench viewport.
 *   3. Clean upstream forwarding to `AI_API_URL` with `AI_API_KEY` when configured.
 */

export interface AiAnomalySummary {
  metric: string;
  frameIndex: number;
  timePs: number;
  value: number;
  zScore: number;
}

export interface AiResiduePeak {
  resId: number;
  resName: string;
  meanRmsfNm: number;
  maxRmsfNm: number;
}

export interface AiSummaryPayload {
  systemName: string;
  nAtoms: number;
  ensemble: string;
  totalSteps: number;
  elapsedPs: number;
  dtPs: number;
  nsPerDay?: number;
  question?: string;
  thermo?: {
    tempMeanK: number;
    tempSeK: number;
    pressMeanBar: number;
    pressSeBar: number;
    eTotMeanKjMol: number;
    eTotSeKjMol: number;
    secularDriftRel: number;
    eqIndex: number;
    eqTimePs: number;
    eqFraction: number;
    statInefficiencyG?: number;
  };
  msd?: {
    diffusionNm2Ps: number;
    diffusion1e5Cm2S: number;
    rSquared: number;
    fitMinPs: number;
    fitMaxPs: number;
  };
  rmsdRmsf?: {
    rmsdMeanNm: number;
    rmsdMaxNm: number;
    rmsdMaxFrameIndex: number;
    rmsdMaxTimePs: number;
    topResidues: AiResiduePeak[];
  };
  rg?: {
    meanNm: number;
    stdNm: number;
  };
  sasa?: {
    meanNm2: number;
  };
  hbonds?: {
    meanCount: number;
    stdCount: number;
  };
  anomalies?: AiAnomalySummary[];
  watchdog?: {
    cellOverflow: number;
    nlistOverflow: number;
    pmeFixedOverflow: number;
    constraintNonconv: number;
    nanInfDetected: number;
  };
}

export interface AiDeepLinkChip {
  id: string;
  kind: 'frame' | 'residue';
  label: string;
  frameIndex?: number;
  timePs?: number;
  residueId?: number;
  residueName?: string;
  reason: string;
}

export interface AiInterpretationSection {
  title: string;
  body: string;
  severity: 'nominal' | 'info' | 'warning';
}

export interface AiInterpretationResponse {
  mode: 'mock' | 'upstream';
  headline: string;
  convergenceStatus: 'converged' | 'equilibrating' | 'warning';
  sections: AiInterpretationSection[];
  interpretation: string;
  chips: AiDeepLinkChip[];
}

const FORBIDDEN_RAW_KEYS = new Set([
  'positions',
  'positionsnm',
  'positions_nm',
  'coordinates',
  'coords',
  'xyz',
  'velocities',
  'velocitiesnmps',
  'velocities_nm_ps',
  'posraw',
  'posrawu32',
  'velimgrawu32',
  'trajectoryframes',
  'rawframes',
  'forces',
  'forceskjmolnm',
]);

/**
 * Recursively checks a summary payload to guarantee no raw atomic coordinate/velocity arrays
 * or oversized numeric dumps (> 512 elements) are ever forwarded to an LLM endpoint.
 */
export function detectRawCoordinatesInPayload(value: unknown, path = 'summary'): string | null {
  if (value === null || value === undefined || typeof value !== 'object') {
    return null;
  }
  if (Array.isArray(value)) {
    if (value.length > 512) {
      return `Array at ${path} exceeds summary-statistics cap (${value.length} > 512)`;
    }
    for (let i = 0; i < value.length; i++) {
      const err = detectRawCoordinatesInPayload(value[i], `${path}[${i}]`);
      if (err) return err;
    }
    return null;
  }
  for (const [k, v] of Object.entries(value as Record<string, unknown>)) {
    if (FORBIDDEN_RAW_KEYS.has(k.toLowerCase())) {
      return `Forbidden raw coordinate/velocity key "${k}" at ${path}.${k}`;
    }
    const err = detectRawCoordinatesInPayload(v, `${path}.${k}`);
    if (err) return err;
  }
  return null;
}

export function isAiMockModeEnabled(flag?: string): boolean {
  if (!flag) return false;
  const norm = flag.trim().toLowerCase();
  return norm === '1' || norm === 'true' || norm === 'yes';
}

/**
 * Deterministic physics-aware mock interpreter for `AI_MOCK_MODE=1` and Local-First fallback.
 * Produces structured scientific diagnostics and clickable frame/residue deep-link chips.
 */
export function buildDeterministicInterpretation(
  summary: AiSummaryPayload,
): AiInterpretationResponse {
  const sections: AiInterpretationSection[] = [];
  const chips: AiDeepLinkChip[] = [];
  let convergenceStatus: 'converged' | 'equilibrating' | 'warning' = 'converged';

  // 1. Watchdog & Numerical Integrity
  const wd = summary.watchdog;
  const wdTripped =
    wd &&
    (wd.cellOverflow > 0 ||
      wd.nlistOverflow > 0 ||
      wd.pmeFixedOverflow > 0 ||
      wd.constraintNonconv > 0 ||
      wd.nanInfDetected > 0);
  if (wdTripped) {
    convergenceStatus = 'warning';
    sections.push({
      title: 'GPU Watchdog Alert',
      severity: 'warning',
      body: `Hardware diagnostics flagged non-zero counters (nanInf=${wd.nanInfDetected}, constraintNonconv=${wd.constraintNonconv}, nlistOverflow=${wd.nlistOverflow}). Reduce dt or verify initial overlap minimization.`,
    });
  } else {
    sections.push({
      title: 'Numerical & Watchdog Integrity',
      severity: 'nominal',
      body: `${summary.systemName} (${summary.nAtoms} atoms, ${summary.ensemble}) ran ${summary.totalSteps} steps (${summary.elapsedPs.toFixed(2)} ps, dt=${(summary.dtPs * 1000).toFixed(1)} fs) with zero GPU watchdog faults.`,
    });
  }

  // 2. Thermodynamics, Equilibration Exclusion & Secular Drift
  const th = summary.thermo;
  if (th) {
    const eqPct = (th.eqFraction * 100).toFixed(0);
    if (th.eqFraction > 0.35 && convergenceStatus !== 'warning') {
      convergenceStatus = 'equilibrating';
    }
    const driftOk = th.secularDriftRel < 1e-4;
    if (!driftOk) {
      convergenceStatus = 'warning';
    }
    sections.push({
      title: 'Thermodynamics & Equilibration',
      severity: driftOk ? 'nominal' : 'warning',
      body: `MSER excluded the initial ${eqPct}% transient (0–${th.eqTimePs.toFixed(2)} ps; statistical inefficiency g=${(th.statInefficiencyG ?? 1).toFixed(2)}). Production averages (Flyvbjerg–Petersen SE): T = ${th.tempMeanK.toFixed(2)} ± ${th.tempSeK.toFixed(2)} K, P = ${th.pressMeanBar.toFixed(1)} ± ${th.pressSeBar.toFixed(1)} bar, E_tot = ${th.eTotMeanKjMol.toFixed(1)} ± ${th.eTotSeKjMol.toFixed(2)} kJ/mol (rel. secular drift ${th.secularDriftRel.toExponential(2)}).`,
    });
    if (th.eqIndex > 0) {
      chips.push({
        id: `chip-eq-${th.eqIndex}`,
        kind: 'frame',
        label: `Jump to eq. end (${th.eqTimePs.toFixed(2)} ps)`,
        frameIndex: th.eqIndex,
        timePs: th.eqTimePs,
        reason: 'Boundary between discarded equilibration transient and production sampling.',
      });
    }
  }

  // 3. Transport & Diffusivity (MSD)
  if (summary.msd) {
    const m = summary.msd;
    const linLabel = m.rSquared >= 0.95 ? 'well-converged Fickian linear regime' : 'sub-diffusive / short-window regime';
    sections.push({
      title: 'Unwrapped MSD & Self-Diffusion',
      severity: m.rSquared >= 0.95 ? 'nominal' : 'info',
      body: `Einstein OLS fit on [${m.fitMinPs.toFixed(2)}, ${m.fitMaxPs.toFixed(2)}] ps yields D = ${m.diffusionNm2Ps.toExponential(3)} nm²/ps (${m.diffusion1e5Cm2S.toFixed(3)} × 10⁻⁵ cm²/s, R² = ${m.rSquared.toFixed(4)} — ${linLabel}).`,
    });
  }

  // 4. Conformational Dynamics (RMSD, RMSF, Rg, SASA, H-Bonds)
  if (summary.rmsdRmsf) {
    const r = summary.rmsdRmsf;
    const peakRes = r.topResidues[0];
    const peakText = peakRes
      ? ` Peak flexibility occurs at ${peakRes.resName}-${peakRes.resId} (mean RMSF ${(peakRes.meanRmsfNm * 10).toFixed(2)} Å / ${peakRes.meanRmsfNm.toFixed(4)} nm).`
      : '';
    sections.push({
      title: 'Structural Stability (RMSD & RMSF)',
      severity: 'info',
      body: `Kabsch-aligned RMSD averages ${r.rmsdMeanNm.toFixed(4)} nm and peaks at ${r.rmsdMaxNm.toFixed(4)} nm at ${r.rmsdMaxTimePs.toFixed(2)} ps.${peakText}`,
    });

    chips.push({
      id: `chip-rmsd-peak-${r.rmsdMaxFrameIndex}`,
      kind: 'frame',
      label: `Jump to ${r.rmsdMaxTimePs.toFixed(2)} ps`,
      frameIndex: r.rmsdMaxFrameIndex,
      timePs: r.rmsdMaxTimePs,
      reason: `Peak structural excursion (RMSD = ${r.rmsdMaxNm.toFixed(4)} nm).`,
    });

    for (const res of r.topResidues.slice(0, 2)) {
      chips.push({
        id: `chip-res-${res.resId}`,
        kind: 'residue',
        label: `Highlight ${res.resName}-${res.resId}`,
        residueId: res.resId,
        residueName: res.resName,
        reason: `Elevated RMSF (${res.meanRmsfNm.toFixed(4)} nm mean, ${res.maxRmsfNm.toFixed(4)} nm max).`,
      });
    }
  }

  // 5. Compactness, Solvation & Hydrogen Bonding
  const auxParts: string[] = [];
  if (summary.rg) {
    auxParts.push(`mass-weighted R_g = ${summary.rg.meanNm.toFixed(4)} ± ${summary.rg.stdNm.toFixed(4)} nm`);
  }
  if (summary.sasa) {
    auxParts.push(`Shrake–Rupley SASA = ${summary.sasa.meanNm2.toFixed(3)} nm²`);
  }
  if (summary.hbonds) {
    auxParts.push(`geometric H-bonds = ${summary.hbonds.meanCount.toFixed(2)} ± ${summary.hbonds.stdCount.toFixed(2)} / frame`);
  }
  if (auxParts.length > 0) {
    sections.push({
      title: 'Solvation & Conformational Observables',
      severity: 'info',
      body: `Computed ensemble observables: ${auxParts.join('; ')}.`,
    });
  }

  // 6. Anomaly Timestamps -> Clickable Frame Deep-Link Chips
  if (summary.anomalies && summary.anomalies.length > 0) {
    const topAnom = summary.anomalies.slice(0, 3);
    const listText = topAnom
      .map((a) => `${a.metric} (${a.zScore >= 0 ? '+' : ''}${a.zScore.toFixed(1)}σ at ${a.timePs.toFixed(2)} ps)`)
      .join(', ');
    sections.push({
      title: 'Detected Excursion Timestamps',
      severity: 'warning',
      body: `Statistically notable excursions identified at: ${listText}. Click a deep-link chip below to scrub the 3D viewport directly to the implicated frame.`,
    });
    for (const a of topAnom) {
      if (!chips.some((c) => c.kind === 'frame' && c.frameIndex === a.frameIndex)) {
        chips.push({
          id: `chip-anom-${a.metric}-${a.frameIndex}`,
          kind: 'frame',
          label: `Jump to ${a.timePs.toFixed(2)} ps`,
          frameIndex: a.frameIndex,
          timePs: a.timePs,
          reason: `${a.metric} excursion (${a.zScore.toFixed(2)}σ, value=${a.value.toFixed(3)}).`,
        });
      }
    }
  }

  const headline =
    convergenceStatus === 'converged'
      ? `${summary.systemName}: Stable production sampling (${summary.elapsedPs.toFixed(2)} ps)`
      : convergenceStatus === 'equilibrating'
        ? `${summary.systemName}: Extended equilibration transient detected`
        : `${summary.systemName}: Attention required on drift or watchdog telemetry`;

  const interpretation = sections.map((s) => `**${s.title}:** ${s.body}`).join('\n\n');

  return {
    mode: 'mock',
    headline,
    convergenceStatus,
    sections,
    interpretation,
    chips,
  };
}
