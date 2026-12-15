<script lang="ts">
  import uPlot from 'uplot';
  import type {
    HBondResult,
    MsdResult,
    RdfResult,
    RgResult,
    RmsdRmsfResult,
    SasaResult,
    ThermoSeriesSummary,
  } from '@virialmd/wasm-analysis';

  export interface ThermoHistory {
    steps: number[];
    timesPs: number[];
    eTot: number[];
    ePot: number[];
    eKin: number[];
    tempK: number[];
    pressBar: number[];
  }

  export interface TimelinePin {
    frameIdx: number;
    timePs: number;
    kind: 'checkpoint' | 'anomaly';
    label: string;
  }

  interface Props {
    open: boolean;
    thermoHistory: ThermoHistory;
    thermoSummary: ThermoSeriesSummary | null;
    tempSummary: ThermoSeriesSummary | null;
    pressSummary: ThermoSeriesSummary | null;
    frameCount: number;
    currentScrubFrame: number | null;
    frameTimesPs: number[];
    pins: TimelinePin[];
    rdfResult: RdfResult | null;
    msdResult: MsdResult | null;
    rmsdRmsfResult: RmsdRmsfResult | null;
    rgResult: RgResult | null;
    sasaResult: SasaResult | null;
    hbondResult: HBondResult | null;
    residueNamesById: Record<number, string>;
    highlightedResidueId: number | null;
    analysisBusy: boolean;
    onScrubFrame: (frameIdx: number) => void;
    onReturnToLive: () => void;
    onRunAnalysis: () => void;
    onUpdateMsdFitWindow: (fitMinPs: number, fitMaxPs: number) => void;
    onHighlightResidue: (resId: number) => void;
    onExportCsv: (tab: string) => void;
    onExportJson: () => void;
  }

  let {
    open,
    thermoHistory,
    thermoSummary,
    tempSummary,
    pressSummary,
    frameCount,
    currentScrubFrame,
    frameTimesPs,
    pins,
    rdfResult,
    msdResult,
    rmsdRmsfResult,
    rgResult,
    sasaResult,
    hbondResult,
    residueNamesById,
    highlightedResidueId,
    analysisBusy,
    onScrubFrame,
    onReturnToLive,
    onRunAnalysis,
    onUpdateMsdFitWindow,
    onHighlightResidue,
    onExportCsv,
    onExportJson,
  }: Props = $props();

  let activeTab = $state<'thermo' | 'rdf' | 'msd' | 'rmsd' | 'obs'>('thermo');
  let thermoMetric = $state<'energy' | 'temp_press'>('energy');

  let thermoChartEl: HTMLDivElement | undefined = $state();
  let rdfChartEl: HTMLDivElement | undefined = $state();
  let msdChartEl: HTMLDivElement | undefined = $state();
  let rmsdChartEl: HTMLDivElement | undefined = $state();

  let thermoPlot: uPlot | null = null;
  let rdfPlot: uPlot | null = null;
  let msdPlot: uPlot | null = null;
  let rmsdPlot: uPlot | null = null;

  // Draggable MSD OLS fit-window handles (in lag-time ps)
  let draggingHandle = $state<'none' | 'min' | 'max'>('none');
  let msdMinPs = $state(0.05);
  let msdMaxPs = $state(0.5);

  $effect(() => {
    if (msdResult) {
      msdMinPs = msdResult.fit.fit_min_ps;
      msdMaxPs = msdResult.fit.fit_max_ps;
    }
  });

  function nearestFrameForTime(timePs: number): number {
    if (frameTimesPs.length === 0) return 0;
    let best = 0;
    let bestD = Infinity;
    for (let i = 0; i < frameTimesPs.length; i++) {
      const d = Math.abs(frameTimesPs[i]! - timePs);
      if (d < bestD) {
        bestD = d;
        best = i;
      }
    }
    return best;
  }

  let eqPct = $derived.by(() => {
    if (!thermoSummary || thermoHistory.timesPs.length < 2) return 0;
    const t0 = thermoHistory.timesPs[0]!;
    const tEnd = thermoHistory.timesPs[thermoHistory.timesPs.length - 1]!;
    if (tEnd <= t0) return 0;
    return Math.max(0, Math.min(100, ((thermoSummary.equilibration.eq_time_ps - t0) / (tEnd - t0)) * 100));
  });

  // High-FPS uPlot Canvas Live Thermodynamics Chart with Equilibration Shading & Click-to-Scrub
  $effect(() => {
    if (!open || activeTab !== 'thermo' || !thermoChartEl) return;
    const times = thermoHistory.timesPs;
    if (times.length < 2) return;

    const eqTimePs = thermoSummary?.equilibration.eq_time_ps ?? times[0]!;
    const data: uPlot.AlignedData =
      thermoMetric === 'energy'
        ? [times, thermoHistory.eTot, thermoHistory.ePot, thermoHistory.eKin]
        : [times, thermoHistory.tempK, thermoHistory.pressBar];

    const width = Math.max(360, thermoChartEl.clientWidth - 4);
    const height = 148;

    const eqShadeHook = (u: uPlot) => {
      if (eqTimePs <= times[0]!) return;
      const x0 = u.valToPos(times[0]!, 'x', true);
      const xEq = u.valToPos(eqTimePs, 'x', true);
      if (xEq > x0) {
        u.ctx.save();
        u.ctx.fillStyle = 'rgba(230, 159, 0, 0.12)';
        u.ctx.fillRect(x0, u.bbox.top, xEq - x0, u.bbox.height);
        u.ctx.strokeStyle = 'rgba(230, 159, 0, 0.7)';
        u.ctx.setLineDash([4, 3]);
        u.ctx.beginPath();
        u.ctx.moveTo(xEq, u.bbox.top);
        u.ctx.lineTo(xEq, u.bbox.top + u.bbox.height);
        u.ctx.stroke();
        u.ctx.restore();
      }
    };

    const needsRecreate =
      !thermoPlot ||
      thermoPlot.series.length !== data.length ||
      Math.abs(thermoPlot.width - width) > 24;

    if (needsRecreate) {
      thermoPlot?.destroy();
      const series: uPlot.Series[] =
        thermoMetric === 'energy'
          ? [
              { label: 't (ps)' },
              { label: 'E_tot', stroke: '#56B4E9', width: 1.8 },
              { label: 'E_pot', stroke: '#E69F00', width: 1.5 },
              { label: 'E_kin', stroke: '#009E73', width: 1.4 },
            ]
          : [
              { label: 't (ps)' },
              { label: 'T (K)', stroke: '#E69F00', width: 1.8, scale: 'y' },
              { label: 'P (bar)', stroke: '#CC79A7', width: 1.4, scale: 'p' },
            ];
      const axes: uPlot.Axis[] =
        thermoMetric === 'energy'
          ? [
              { stroke: '#7B8CA6', grid: { stroke: '#1B2435' }, ticks: { stroke: '#25324A' } },
              { stroke: '#7B8CA6', grid: { stroke: '#1B2435' }, size: 64 },
            ]
          : [
              { stroke: '#7B8CA6', grid: { stroke: '#1B2435' } },
              { stroke: '#E69F00', grid: { stroke: '#1B2435' }, scale: 'y', size: 52 },
              { stroke: '#CC79A7', side: 1, scale: 'p', grid: { show: false }, size: 56 },
            ];

      thermoPlot = new uPlot(
        {
          width,
          height,
          scales: { x: { time: false } },
          series,
          axes,
          cursor: { drag: { x: false, y: false } },
          hooks: {
            drawClear: [eqShadeHook],
          },
        },
        data,
        thermoChartEl,
      );

      // Click anywhere on thermodynamic plot to scrub 3D viewport to that exact timestamp!
      thermoPlot.over.addEventListener('click', () => {
        const idx = thermoPlot?.cursor.idx;
        if (idx !== null && idx !== undefined && thermoHistory.timesPs[idx] !== undefined) {
          onScrubFrame(nearestFrameForTime(thermoHistory.timesPs[idx]!));
        }
      });
    } else {
      thermoPlot!.setData(data);
    }
  });

  // g(r) + Running Coordination Number uPlot
  $effect(() => {
    if (!open || activeTab !== 'rdf' || !rdfChartEl || !rdfResult) return;
    rdfPlot?.destroy();
    const width = Math.max(360, rdfChartEl.clientWidth - 4);
    rdfPlot = new uPlot(
      {
        width,
        height: 152,
        scales: { x: { time: false } },
        series: [
          { label: 'r (nm)' },
          { label: 'g(r)', stroke: '#56B4E9', width: 2 },
          { label: 'N_coord(r)', stroke: '#009E73', width: 1.5, scale: 'n' },
        ],
        axes: [
          { stroke: '#7B8CA6', grid: { stroke: '#1B2435' } },
          { stroke: '#56B4E9', grid: { stroke: '#1B2435' }, size: 46 },
          { stroke: '#009E73', side: 1, scale: 'n', grid: { show: false }, size: 46 },
        ],
      },
      [rdfResult.bin_centers_nm, rdfResult.g_r, rdfResult.coord_number],
      rdfChartEl,
    );
  });

  // Unwrapped MSD + Interactive OLS Fit Overlay uPlot
  $effect(() => {
    if (!open || activeTab !== 'msd' || !msdChartEl || !msdResult) return;
    msdPlot?.destroy();
    const width = Math.max(360, msdChartEl.clientWidth - 4);
    const { lag_times_ps, msd_nm2, fit } = msdResult;
    const fitLine: Array<number | null> = lag_times_ps.map((t) =>
      t >= fit.fit_min_ps - 1e-9 && t <= fit.fit_max_ps + 1e-9
        ? fit.slope_nm2_per_ps * t + fit.intercept_nm2
        : null,
    );

    const drawWindowHook = (u: uPlot) => {
      const x1 = u.valToPos(fit.fit_min_ps, 'x', true);
      const x2 = u.valToPos(fit.fit_max_ps, 'x', true);
      u.ctx.save();
      u.ctx.fillStyle = 'rgba(86, 180, 233, 0.12)';
      u.ctx.fillRect(x1, u.bbox.top, Math.max(1, x2 - x1), u.bbox.height);
      u.ctx.strokeStyle = '#E69F00';
      u.ctx.lineWidth = 1.5;
      u.ctx.beginPath();
      u.ctx.moveTo(x1, u.bbox.top);
      u.ctx.lineTo(x1, u.bbox.top + u.bbox.height);
      u.ctx.moveTo(x2, u.bbox.top);
      u.ctx.lineTo(x2, u.bbox.top + u.bbox.height);
      u.ctx.stroke();
      u.ctx.restore();
    };

    msdPlot = new uPlot(
      {
        width,
        height: 132,
        scales: { x: { time: false } },
        series: [
          { label: 'τ (ps)' },
          { label: 'MSD (nm²)', stroke: '#56B4E9', width: 2 },
          { label: 'OLS Fit', stroke: '#E69F00', width: 2, dash: [5, 3] },
        ],
        axes: [
          { stroke: '#7B8CA6', grid: { stroke: '#1B2435' } },
          { stroke: '#7B8CA6', grid: { stroke: '#1B2435' }, size: 54 },
        ],
        hooks: { drawClear: [drawWindowHook] },
      },
      [lag_times_ps, msd_nm2, fitLine],
      msdChartEl,
    );
  });

  // Aligned RMSD uPlot (click to scrub!)
  $effect(() => {
    if (!open || activeTab !== 'rmsd' || !rmsdChartEl || !rmsdRmsfResult) return;
    rmsdPlot?.destroy();
    const width = Math.max(240, rmsdChartEl.clientWidth - 4);
    const n = rmsdRmsfResult.rmsd_nm.length;
    const xs =
      frameTimesPs.length === n ? frameTimesPs : Array.from({ length: n }, (_, i) => i);
    rmsdPlot = new uPlot(
      {
        width,
        height: 146,
        scales: { x: { time: false } },
        series: [
          { label: 't (ps)' },
          { label: 'RMSD (nm)', stroke: '#CC79A7', width: 1.9 },
        ],
        axes: [
          { stroke: '#7B8CA6', grid: { stroke: '#1B2435' } },
          { stroke: '#CC79A7', grid: { stroke: '#1B2435' }, size: 52 },
        ],
      },
      [xs, rmsdRmsfResult.rmsd_nm],
      rmsdChartEl,
    );
    rmsdPlot.over.addEventListener('click', () => {
      const idx = rmsdPlot?.cursor.idx;
      if (idx !== null && idx !== undefined && idx >= 0 && idx < n) {
        onScrubFrame(idx);
      }
    });
  });

  // Interactive Draggable MSD OLS Fit-Window Track Pointer Handlers
  let msdTrackEl: HTMLDivElement | undefined = $state();
  function handleMsdTrackMove(ev: PointerEvent) {
    if (draggingHandle === 'none' || !msdTrackEl || !msdResult) return;
    const rect = msdTrackEl.getBoundingClientRect();
    const frac = Math.max(0, Math.min(1, (ev.clientX - rect.left) / Math.max(1, rect.width)));
    const maxLag = msdResult.lag_times_ps[msdResult.lag_times_ps.length - 1] ?? 1.0;
    const stepTau = msdResult.lag_times_ps[1] ?? 0.01;
    const val = frac * maxLag;
    if (draggingHandle === 'min') {
      const nextMin = Math.max(stepTau, Math.min(msdMaxPs - stepTau, val));
      msdMinPs = nextMin;
      onUpdateMsdFitWindow(nextMin, msdMaxPs);
    } else {
      const nextMax = Math.min(maxLag, Math.max(msdMinPs + stepTau, val));
      msdMaxPs = nextMax;
      onUpdateMsdFitWindow(msdMinPs, nextMax);
    }
  }

  let maxLagPs = $derived(
    msdResult ? Math.max(1e-6, msdResult.lag_times_ps[msdResult.lag_times_ps.length - 1] ?? 1) : 1,
  );
  let maxResidueRmsf = $derived(
    rmsdRmsfResult
      ? Math.max(1e-6, ...rmsdRmsfResult.residue_rmsf.map((r) => r.mean_rmsf_nm))
      : 1,
  );
</script>

{#if open}
  <section class="bottom-dock" data-testid="bottom-analysis-dock">
    <!-- Unified Live + Range-Streamed Trajectory Scrubber Bar -->
    <div class="scrubber-bar">
      <div class="scrub-mode">
        {#if currentScrubFrame !== null}
          <span class="pill-scrub tabular" data-testid="scrubber-frame-label">
            FRAME {currentScrubFrame} / {Math.max(0, frameCount - 1)}
            ({(frameTimesPs[currentScrubFrame] ?? 0).toFixed(3)} ps)
          </span>
          <button type="button" onclick={onReturnToLive}>Live</button>
        {:else}
          <span class="pill-live tabular">LIVE ({frameCount} frames buffered)</span>
        {/if}
      </div>

      <div class="timeline-track-wrap">
        {#if eqPct > 0}
          <div
            class="eq-shade"
            style={`width: ${eqPct.toFixed(1)}%`}
            title={`Auto-detected equilibration window (0 – ${thermoSummary?.equilibration.eq_time_ps.toFixed(2)} ps)`}
          ></div>
        {/if}

        <input
          type="range"
          class="timeline-slider"
          data-testid="trajectory-scrubber"
          min="0"
          max={Math.max(0, frameCount - 1)}
          value={currentScrubFrame ?? Math.max(0, frameCount - 1)}
          disabled={frameCount <= 1}
          oninput={(e) => onScrubFrame(Number((e.currentTarget as HTMLInputElement).value))}
        />

        {#each pins as pin}
          {@const leftPct = frameCount > 1 ? (pin.frameIdx / (frameCount - 1)) * 100 : 0}
          <button
            type="button"
            class="timeline-pin"
            class:pin-anom={pin.kind === 'anomaly'}
            style={`left: ${leftPct.toFixed(1)}%`}
            title={pin.label}
            data-testid={`timeline-pin-${pin.kind}-${pin.frameIdx}`}
            onclick={() => onScrubFrame(pin.frameIdx)}
          ></button>
        {/each}
      </div>

      <div class="dock-actions">
        <button
          type="button"
          class="primary"
          data-testid="btn-run-analysis"
          disabled={analysisBusy || frameCount < 2}
          onclick={onRunAnalysis}
        >
          {analysisBusy ? 'Computing...' : 'Compute Analysis'}
        </button>
        <button type="button" data-testid="btn-export-csv" onclick={() => onExportCsv(activeTab)}>
          CSV
        </button>
        <button type="button" data-testid="btn-export-json" onclick={onExportJson}>JSON</button>
      </div>
    </div>

    <!-- Dock Navigation Tabs -->
    <div class="dock-tabs">
      <button
        type="button"
        class:active={activeTab === 'thermo'}
        data-testid="tab-thermo"
        onclick={() => (activeTab = 'thermo')}
      >
        Live Thermodynamics
      </button>
      <button
        type="button"
        class:active={activeTab === 'rdf'}
        data-testid="tab-rdf"
        onclick={() => (activeTab = 'rdf')}
      >
        g(r) &amp; N(r)
      </button>
      <button
        type="button"
        class:active={activeTab === 'msd'}
        data-testid="tab-msd"
        onclick={() => (activeTab = 'msd')}
      >
        Unwrapped MSD &amp; D
      </button>
      <button
        type="button"
        class:active={activeTab === 'rmsd'}
        data-testid="tab-rmsd"
        onclick={() => (activeTab = 'rmsd')}
      >
        Aligned RMSD &amp; RMSF
      </button>
      <button
        type="button"
        class:active={activeTab === 'obs'}
        data-testid="tab-obs"
        onclick={() => (activeTab = 'obs')}
      >
        R_g • SASA • H-Bonds
      </button>

      {#if activeTab === 'thermo'}
        <div class="sub-switch">
          <button type="button" class:active={thermoMetric === 'energy'} onclick={() => (thermoMetric = 'energy')}>
            Energies
          </button>
          <button
            type="button"
            class:active={thermoMetric === 'temp_press'}
            onclick={() => (thermoMetric = 'temp_press')}
          >
            T &amp; P
          </button>
        </div>
      {/if}
    </div>

    <!-- Dock Content Area -->
    <div class="dock-content">
      {#if activeTab === 'thermo'}
        <div class="thermo-layout">
          <div class="chart-host" bind:this={thermoChartEl} data-testid="uplot-thermo-host"></div>
          <div class="fp-panel">
            <div class="fp-title">Flyvbjerg–Petersen Block Averages</div>
            <div class="fp-row tabular">
              <span>Eq. Cutoff</span>
              <strong>
                {thermoSummary
                  ? `${thermoSummary.equilibration.eq_time_ps.toFixed(2)} ps (${(thermoSummary.equilibration.eq_fraction * 100).toFixed(0)}%)`
                  : '—'}
              </strong>
            </div>
            <div class="fp-row tabular">
              <span>E_tot</span>
              <strong>
                {thermoSummary
                  ? `${thermoSummary.equilibration.prod_mean.toFixed(1)} ± ${thermoSummary.equilibration.prod_fp.recommended_se.toFixed(2)}`
                  : '—'}
              </strong>
            </div>
            <div class="fp-row tabular">
              <span>T (K)</span>
              <strong>
                {tempSummary
                  ? `${tempSummary.equilibration.prod_mean.toFixed(2)} ± ${tempSummary.equilibration.prod_fp.recommended_se.toFixed(2)}`
                  : '—'}
              </strong>
            </div>
            <div class="fp-row tabular">
              <span>P (bar)</span>
              <strong>
                {pressSummary
                  ? `${pressSummary.equilibration.prod_mean.toFixed(1)} ± ${pressSummary.equilibration.prod_fp.recommended_se.toFixed(1)}`
                  : '—'}
              </strong>
            </div>
            <div class="fp-hint">Click any chart timestamp to scrub 3D viewport.</div>
          </div>
        </div>
      {:else if activeTab === 'rdf'}
        {#if rdfResult}
          <div class="chart-host full" bind:this={rdfChartEl} data-testid="uplot-rdf-host"></div>
        {:else}
          <div class="empty-tab">
            Record at least 2 frames and click <strong>Compute Analysis</strong> to evaluate exact spherical-shell g(r) &amp; N(r).
          </div>
        {/if}
      {:else if activeTab === 'msd'}
        {#if msdResult}
          <div class="msd-layout">
            <div class="msd-left">
              <div class="chart-host" bind:this={msdChartEl} data-testid="uplot-msd-host"></div>
              <!-- Draggable OLS Fit Window Handles -->
              <div
                class="msd-window-track"
                role="group"
                aria-label="MSD OLS fit window handles"
                bind:this={msdTrackEl}
                data-testid="msd-fit-window-track"
                onpointermove={handleMsdTrackMove}
                onpointerup={() => (draggingHandle = 'none')}
              >
                <div
                  class="msd-window-bar"
                  style={`left:${((msdMinPs / maxLagPs) * 100).toFixed(1)}%; width:${(((msdMaxPs - msdMinPs) / maxLagPs) * 100).toFixed(1)}%`}
                ></div>
                <button
                  type="button"
                  class="msd-handle"
                  data-testid="msd-handle-min"
                  aria-label="MSD fit window start"
                  style={`left:${((msdMinPs / maxLagPs) * 100).toFixed(1)}%`}
                  onpointerdown={(e) => {
                    (e.currentTarget as HTMLElement).setPointerCapture(e.pointerId);
                    draggingHandle = 'min';
                  }}
                ></button>
                <button
                  type="button"
                  class="msd-handle"
                  data-testid="msd-handle-max"
                  aria-label="MSD fit window end"
                  style={`left:${((msdMaxPs / maxLagPs) * 100).toFixed(1)}%`}
                  onpointerdown={(e) => {
                    (e.currentTarget as HTMLElement).setPointerCapture(e.pointerId);
                    draggingHandle = 'max';
                  }}
                ></button>
              </div>
            </div>

            <div class="fp-panel">
              <div class="fp-title">Einstein OLS Diffusion Fit</div>
              <div class="fp-row tabular">
                <span>Window τ</span>
                <strong data-testid="msd-window-readout">
                  [{msdResult.fit.fit_min_ps.toFixed(3)}, {msdResult.fit.fit_max_ps.toFixed(3)}] ps
                </strong>
              </div>
              <div class="fp-row tabular">
                <span>D (nm²/ps)</span>
                <strong data-testid="msd-diffusion-readout">
                  {msdResult.fit.diffusion_nm2_per_ps.toExponential(3)}
                </strong>
              </div>
              <div class="fp-row tabular">
                <span>D (10⁻⁵ cm²/s)</span>
                <strong>{msdResult.fit.diffusion_1e5_cm2_per_s.toFixed(3)}</strong>
              </div>
              <div class="fp-row tabular">
                <span>Linear R²</span>
                <strong>{msdResult.fit.r_squared.toFixed(4)}</strong>
              </div>
              <div class="fp-hint">Drag amber handles to refit OLS diffusion window live.</div>
            </div>
          </div>
        {:else}
          <div class="empty-tab">Click <strong>Compute Analysis</strong> to evaluate PBC-unwrapped MSD &amp; self-diffusion D.</div>
        {/if}
      {:else if activeTab === 'rmsd'}
        {#if rmsdRmsfResult}
          <div class="rmsd-layout">
            <div class="chart-host" bind:this={rmsdChartEl} data-testid="uplot-rmsd-host"></div>
            <div class="rmsf-list">
              <div class="fp-title">Per-Residue RMSF (Click to Highlight in 3D)</div>
              {#each rmsdRmsfResult.residue_rmsf as entry}
                {@const rName = residueNamesById[entry.res_id] ?? 'RES'}
                {@const pct = Math.min(100, (entry.mean_rmsf_nm / maxResidueRmsf) * 100)}
                <button
                  type="button"
                  class="rmsf-row"
                  class:active={highlightedResidueId === entry.res_id}
                  data-testid={`rmsf-res-${entry.res_id}`}
                  onclick={() => onHighlightResidue(entry.res_id)}
                >
                  <span class="rmsf-lbl tabular">{rName}-{entry.res_id}</span>
                  <span class="rmsf-bar-bg">
                    <span class="rmsf-bar-fill" style={`width:${pct.toFixed(1)}%`}></span>
                  </span>
                  <span class="rmsf-val tabular">{entry.mean_rmsf_nm.toFixed(4)} nm</span>
                </button>
              {/each}
            </div>
          </div>
        {:else}
          <div class="empty-tab">Click <strong>Compute Analysis</strong> to evaluate Kabsch-aligned RMSD &amp; mean-reference RMSF.</div>
        {/if}
      {:else if activeTab === 'obs'}
        <div class="obs-grid">
          <div class="obs-card">
            <div class="obs-k">Mass-Weighted Radius of Gyration (R_g)</div>
            <div class="obs-v tabular" data-testid="obs-rg">
              {rgResult ? `${rgResult.mean_rg_nm.toFixed(4)} ± ${rgResult.std_rg_nm.toFixed(4)} nm` : '—'}
            </div>
            <div class="obs-sub">Evaluated on unwrapped solute coordinates</div>
          </div>
          <div class="obs-card">
            <div class="obs-k">Shrake–Rupley SASA (probe 0.14 nm)</div>
            <div class="obs-v tabular" data-testid="obs-sasa">
              {sasaResult ? `${sasaResult.mean_total_sasa_nm2.toFixed(3)} nm²` : '—'}
            </div>
            <div class="obs-sub">Golden-spiral quadrature ({sasaResult?.n_sphere_points ?? 4096} pts/atom)</div>
          </div>
          <div class="obs-card">
            <div class="obs-k">Geometric H-Bonds (d ≤ 0.30 nm, θ ≥ 150°)</div>
            <div class="obs-v tabular" data-testid="obs-hbonds">
              {hbondResult ? `${hbondResult.mean_count.toFixed(2)} ± ${hbondResult.std_count.toFixed(2)} / frame` : '—'}
            </div>
            <div class="obs-sub">Matches MDAnalysis HydrogenBondAnalysis</div>
          </div>
        </div>
      {/if}
    </div>
  </section>
{/if}

<style>
  .bottom-dock {
    height: 244px;
    flex-shrink: 0;
    background: var(--bg-panel);
    border-top: 1px solid var(--border-subtle);
    display: flex;
    flex-direction: column;
    overflow: hidden;
  }

  .scrubber-bar {
    height: 34px;
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 0 10px;
    border-bottom: 1px solid var(--border-subtle);
    background: var(--bg-panel-elev);
  }

  .scrub-mode {
    display: flex;
    align-items: center;
    gap: 6px;
    flex-shrink: 0;
  }

  .pill-live {
    font-size: 10.5px;
    padding: 2px 8px;
    border-radius: 999px;
    background: rgba(0, 158, 115, 0.18);
    color: #8ce5c9;
  }

  .pill-scrub {
    font-size: 10.5px;
    padding: 2px 8px;
    border-radius: 999px;
    background: rgba(86, 180, 233, 0.2);
    color: #d6f2ff;
  }

  .timeline-track-wrap {
    position: relative;
    flex: 1 1 auto;
    height: 20px;
    display: flex;
    align-items: center;
  }

  .eq-shade {
    position: absolute;
    left: 0;
    top: 3px;
    bottom: 3px;
    background: rgba(230, 159, 0, 0.2);
    border-right: 1px dashed rgba(230, 159, 0, 0.75);
    pointer-events: none;
    border-radius: 3px 0 0 3px;
  }

  .timeline-slider {
    width: 100%;
    position: relative;
    z-index: 2;
    margin: 0;
    padding: 0;
    accent-color: var(--accent-sky);
  }

  .timeline-pin {
    position: absolute;
    top: 1px;
    width: 8px;
    height: 8px;
    padding: 0;
    border-radius: 50%;
    transform: translateX(-50%);
    background: var(--accent-emerald);
    border: 1px solid #0b0e14;
    z-index: 4;
  }

  .timeline-pin.pin-anom {
    background: var(--accent-vermilion);
  }

  .dock-actions {
    display: flex;
    gap: 5px;
    flex-shrink: 0;
  }

  .dock-tabs {
    height: 30px;
    display: flex;
    align-items: center;
    gap: 4px;
    padding: 0 10px;
    border-bottom: 1px solid var(--border-subtle);
  }

  .dock-tabs button {
    font-size: 11px;
    padding: 3px 9px;
    border-color: transparent;
    background: transparent;
  }

  .dock-tabs button.active {
    background: rgba(86, 180, 233, 0.16);
    border-color: rgba(86, 180, 233, 0.55);
  }

  .sub-switch {
    margin-left: auto;
    display: flex;
    gap: 4px;
  }

  .dock-content {
    flex: 1 1 auto;
    min-height: 0;
    padding: 6px 10px;
    overflow: hidden;
  }

  .thermo-layout,
  .msd-layout,
  .rmsd-layout {
    display: grid;
    grid-template-columns: minmax(0, 1fr) 256px;
    gap: 10px;
    height: 100%;
  }

  .rmsd-layout {
    grid-template-columns: minmax(0, 1fr) 310px;
  }

  .chart-host {
    min-width: 0;
    height: 100%;
    overflow: hidden;
  }

  .chart-host.full {
    width: 100%;
  }

  .fp-panel {
    background: var(--bg-input);
    border: 1px solid var(--border-subtle);
    border-radius: 6px;
    padding: 7px 9px;
    display: flex;
    flex-direction: column;
    gap: 5px;
    overflow-y: auto;
  }

  .fp-title {
    font-size: 10.5px;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--accent-sky);
    font-weight: 600;
  }

  .fp-row {
    display: flex;
    justify-content: space-between;
    font-size: 11px;
    color: var(--text-secondary);
  }

  .fp-row strong {
    color: var(--text-primary);
  }

  .fp-hint {
    margin-top: auto;
    font-size: 10.5px;
    color: var(--text-muted);
  }

  .msd-left {
    display: flex;
    flex-direction: column;
    min-width: 0;
    height: 100%;
  }

  .msd-window-track {
    position: relative;
    height: 18px;
    margin: 2px 10px 0 54px;
    background: var(--bg-input);
    border: 1px solid var(--border-subtle);
    border-radius: 999px;
  }

  .msd-window-bar {
    position: absolute;
    top: 2px;
    bottom: 2px;
    background: rgba(230, 159, 0, 0.35);
    border-radius: 999px;
  }

  .msd-handle {
    position: absolute;
    top: 50%;
    width: 12px;
    height: 16px;
    padding: 0;
    transform: translate(-50%, -50%);
    background: var(--accent-amber);
    border: 1px solid #0b0e14;
    border-radius: 3px;
    cursor: ew-resize;
  }

  .rmsf-list {
    background: var(--bg-input);
    border: 1px solid var(--border-subtle);
    border-radius: 6px;
    padding: 7px 8px;
    display: flex;
    flex-direction: column;
    gap: 4px;
    overflow-y: auto;
  }

  .rmsf-row {
    width: 100%;
    display: grid;
    grid-template-columns: 64px 1fr 74px;
    align-items: center;
    gap: 6px;
    padding: 4px 6px;
    background: var(--bg-panel-elev);
    font-size: 11px;
  }

  .rmsf-bar-bg {
    height: 8px;
    background: var(--bg-canvas);
    border-radius: 4px;
    overflow: hidden;
  }

  .rmsf-bar-fill {
    display: block;
    height: 100%;
    background: var(--accent-amber);
    border-radius: 4px;
  }

  .rmsf-val {
    text-align: right;
    color: var(--text-secondary);
  }

  .obs-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 10px;
    height: 100%;
    align-items: center;
  }

  .obs-card {
    background: var(--bg-input);
    border: 1px solid var(--border-subtle);
    border-radius: 7px;
    padding: 12px;
    display: flex;
    flex-direction: column;
    gap: 4px;
  }

  .obs-k {
    font-size: 11px;
    color: var(--text-secondary);
  }

  .obs-v {
    font-size: 16px;
    font-weight: 700;
    color: var(--accent-sky);
  }

  .obs-sub {
    font-size: 10.5px;
    color: var(--text-muted);
  }

  .empty-tab {
    height: 100%;
    display: flex;
    align-items: center;
    justify-content: center;
    color: var(--text-muted);
  }
</style>
