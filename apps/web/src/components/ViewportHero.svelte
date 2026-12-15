<script lang="ts">
  import { onMount } from 'svelte';
  import type {
    CameraInputEvent,
    CameraSnapshot,
    RepresentationMode,
    ViewportVisOptions,
  } from '@virialmd/renderer';
  import type { GpuDiagnosticsBundle, TelemetrySnapshot } from '@virialmd/wgsl-physics';

  interface Props {
    telemetry: TelemetrySnapshot | null;
    diagnostics: GpuDiagnosticsBundle | null;
    visOptions: ViewportVisOptions;
    camera: CameraSnapshot | null;
    fps: number;
    scrubLabel: string | null;
    highlightedResidueLabel: string | null;
    recordingWebm: boolean;
    onCanvasReady: (canvas: HTMLCanvasElement, rect: DOMRect) => void;
    onResize: (width: number, height: number, dpr: number) => void;
    onCameraEvent: (event: CameraInputEvent) => void;
    onUpdateVis: (patch: Partial<ViewportVisOptions>) => void;
    onOpenDiagnostics: () => void;
    onExportPng: (opts: { scale4k: boolean; transparent: boolean; showScaleBar: boolean }) => void;
    onToggleWebm: () => void;
    onClearHighlight: () => void;
    onReturnToLive: () => void;
  }

  let {
    telemetry,
    diagnostics,
    visOptions,
    camera,
    fps,
    scrubLabel,
    highlightedResidueLabel,
    recordingWebm,
    onCanvasReady,
    onResize,
    onCameraEvent,
    onUpdateVis,
    onOpenDiagnostics,
    onExportPng,
    onToggleWebm,
    onClearHighlight,
    onReturnToLive,
  }: Props = $props();

  let containerEl: HTMLElement | undefined = $state();
  let canvasEl: HTMLCanvasElement | undefined = $state();
  let draggingMode: 'none' | 'orbit' | 'pan' = 'none';
  let lastPtrX = 0;
  let lastPtrY = 0;
  let showExportPopover = $state(false);
  let export4k = $state(true);
  let exportTransparent = $state(false);
  let exportScaleBar = $state(true);

  let watchdogHealthy = $derived.by(() => {
    const wd = telemetry?.watchdog ?? diagnostics?.watchdog;
    if (!wd) return true;
    return (
      wd.cellOverflow === 0 &&
      wd.nlistOverflow === 0 &&
      wd.pmeFixedOverflow === 0 &&
      wd.constraintNonconv === 0 &&
      wd.nanInfDetected === 0
    );
  });

  let adapterBadge = $derived.by(() => {
    const a = diagnostics?.adapter;
    if (!a) return 'Initializing WebGPU...';
    const label = [a.vendor, a.architecture].filter(Boolean).join(' / ') || 'WebGPU';
    return a.isFallbackAdapter ? `${label} (SW)` : label;
  });

  // Compute projected XYZ orientation gizmo endpoints from camera.basis3x3
  let gizmoAxes = $derived.by(() => {
    const b = camera?.basis3x3 ?? [1, 0, 0, 0, 1, 0, 0, 0, 1];
    // World X=(1,0,0), Y=(0,1,0), Z=(0,0,1) projected onto camera right (row 0) & up (row 1)
    const raw: Array<{
      id: '+x' | '+y' | '+z';
      label: string;
      color: string;
      sx: number;
      sy: number;
      sz: number;
    }> = [
      { id: '+x', label: 'X', color: '#E6614A', sx: b[0], sy: -b[3], sz: b[6] },
      { id: '+y', label: 'Y', color: '#2AC784', sx: b[1], sy: -b[4], sz: b[7] },
      { id: '+z', label: 'Z', color: '#56B4E9', sx: b[2], sy: -b[5], sz: b[8] },
    ];
    return raw.sort((a, c) => a.sz - c.sz);
  });

  onMount(() => {
    if (!canvasEl || !containerEl) return;
    const rect = containerEl.getBoundingClientRect();
    onCanvasReady(canvasEl, rect);

    const ro = new ResizeObserver((entries) => {
      const entry = entries[0];
      if (!entry) return;
      const w = Math.max(64, entry.contentRect.width);
      const h = Math.max(64, entry.contentRect.height);
      onResize(w, h, window.devicePixelRatio || 1);
    });
    ro.observe(containerEl);
    return () => ro.disconnect();
  });

  function onPointerDown(ev: PointerEvent) {
    if (!canvasEl) return;
    canvasEl.setPointerCapture(ev.pointerId);
    draggingMode = ev.button === 2 || ev.shiftKey ? 'pan' : 'orbit';
    lastPtrX = ev.clientX;
    lastPtrY = ev.clientY;
  }

  function onPointerMove(ev: PointerEvent) {
    if (draggingMode === 'none') return;
    const dx = ev.clientX - lastPtrX;
    const dy = ev.clientY - lastPtrY;
    lastPtrX = ev.clientX;
    lastPtrY = ev.clientY;
    if (Math.abs(dx) + Math.abs(dy) === 0) return;
    onCameraEvent(draggingMode === 'orbit' ? { kind: 'orbit', dx, dy } : { kind: 'pan', dx, dy });
  }

  function onPointerUp(ev: PointerEvent) {
    draggingMode = 'none';
    if (canvasEl && canvasEl.hasPointerCapture(ev.pointerId)) {
      canvasEl.releasePointerCapture(ev.pointerId);
    }
  }

  function onWheel(ev: WheelEvent) {
    ev.preventDefault();
    onCameraEvent({ kind: 'zoom', delta: ev.deltaY });
  }

  function setRep(mode: RepresentationMode) {
    onUpdateVis({ representation: mode });
  }
</script>

<section
  class="viewport-hero"
  class:pub-mode={visOptions.theme === 'publication'}
  bind:this={containerEl}
  data-testid="viewport-hero"
>
  <canvas
    bind:this={canvasEl}
    class="viewport-canvas"
    data-testid="webgpu-canvas"
    onpointerdown={onPointerDown}
    onpointermove={onPointerMove}
    onpointerup={onPointerUp}
    oncontextmenu={(e) => e.preventDefault()}
    onwheel={onWheel}
  ></canvas>

  <!-- Minimal Translucent Scientific Telemetry HUD (Top-Left) -->
  <div class="hud-top-left">
    <div class="hud-chip-row">
      <div class="hud-metric">
        <span class="k">T</span>
        <span class="v tabular" data-testid="hud-temp">
          {telemetry ? `${telemetry.temperatureK.toFixed(1)} K` : '—'}
        </span>
      </div>
      <div class="hud-metric">
        <span class="k">P</span>
        <span class="v tabular" data-testid="hud-press">
          {telemetry ? `${telemetry.pressureBar.toFixed(1)} bar` : '—'}
        </span>
      </div>
      <div class="hud-metric">
        <span class="k">E<sub>tot</sub></span>
        <span class="v tabular" data-testid="hud-etot">
          {telemetry ? `${telemetry.eTotKjMol.toFixed(1)} kJ/mol` : '—'}
        </span>
      </div>
      <div class="hud-metric">
        <span class="k">FPS</span>
        <span class="v tabular accent-sky" data-testid="hud-fps">
          {fps > 0 ? fps.toFixed(0) : '—'}
        </span>
      </div>
    </div>

    <div class="hud-status-row">
      <span class="adapter-badge tabular" data-testid="adapter-badge">{adapterBadge}</span>
      <button
        type="button"
        class="health-pill"
        class:alert={!watchdogHealthy}
        data-testid="gpu-health-pill"
        onclick={onOpenDiagnostics}
        title="Inspect WebGPU adapter limits, double-float self-test, and Copy GPU Diagnostics JSON"
      >
        <span class="health-dot"></span>
        <span>{watchdogHealthy ? 'GPU Nominal' : 'Watchdog Alert'}</span>
      </button>
    </div>

    {#if scrubLabel}
      <div class="banner-chip scrub-banner" data-testid="scrub-banner">
        <span class="tabular">Scrubbing: {scrubLabel}</span>
        <button type="button" onclick={onReturnToLive}>Return to Live</button>
      </div>
    {/if}

    {#if highlightedResidueLabel}
      <div class="banner-chip hl-banner" data-testid="highlight-banner">
        <span class="tabular">Highlighted: {highlightedResidueLabel}</span>
        <button type="button" onclick={onClearHighlight}>Clear</button>
      </div>
    {/if}
  </div>

  <!-- Floating Viewport Toolbar (Top-Right) -->
  <div class="hud-top-right">
    <div class="toolbar-group">
      <button
        type="button"
        class:active={visOptions.representation === 'spacefill'}
        data-testid="rep-spacefill"
        onclick={() => setRep('spacefill')}
      >
        Spacefill
      </button>
      <button
        type="button"
        class:active={visOptions.representation === 'ball_and_stick'}
        data-testid="rep-ball-stick"
        onclick={() => setRep('ball_and_stick')}
      >
        Ball &amp; Stick
      </button>
      <button
        type="button"
        class:active={visOptions.representation === 'licorice'}
        data-testid="rep-licorice"
        onclick={() => setRep('licorice')}
      >
        Licorice
      </button>
    </div>

    <div class="toolbar-group">
      <button
        type="button"
        class:active={visOptions.showPbcBox}
        data-testid="toggle-pbc-box"
        onclick={() => onUpdateVis({ showPbcBox: !visOptions.showPbcBox })}
        title="Toggle Orthorhombic / Triclinic PBC Unit-Cell Wireframe"
      >
        PBC Box
      </button>
      <button
        type="button"
        class:active={visOptions.solventOpacity <= 0.01}
        data-testid="toggle-solvent-hide"
        onclick={() => onUpdateVis({ solventOpacity: visOptions.solventOpacity > 0.01 ? 0.0 : 1.0 })}
        title="Hide / Show Solvent Molecules"
      >
        {visOptions.solventOpacity <= 0.01 ? 'Show Solvent' : 'Hide Solvent'}
      </button>
      <label class="opacity-slider" title="Solvent Opacity">
        <span>Solv</span>
        <input
          type="range"
          min="0"
          max="1"
          step="0.05"
          value={visOptions.solventOpacity}
          oninput={(e) => onUpdateVis({ solventOpacity: Number((e.currentTarget as HTMLInputElement).value) })}
        />
      </label>
    </div>

    <div class="toolbar-group">
      <button type="button" onclick={() => onCameraEvent({ kind: 'fit_box' })} title="Fit PBC Box to Viewport">
        Fit Box
      </button>
      <button
        type="button"
        data-testid="btn-center-solute"
        onclick={() => onCameraEvent({ kind: 'center_solute' })}
        title="Center Camera on Solute"
      >
        Center Solute
      </button>
      <button
        type="button"
        class:active={visOptions.theme === 'publication'}
        data-testid="toggle-publication-mode"
        onclick={() => onUpdateVis({ theme: visOptions.theme === 'dark' ? 'publication' : 'dark' })}
        title="Switch between Dark Lab (#0B0E14) and Light Publication Mode (#FFFFFF)"
      >
        {visOptions.theme === 'publication' ? 'Dark Lab' : 'Pub Mode'}
      </button>
      <button
        type="button"
        data-testid="btn-export-png-menu"
        onclick={() => (showExportPopover = !showExportPopover)}
        title="High-DPI PNG Export (up to 4K + Scale Bar)"
      >
        4K PNG
      </button>
      <button
        type="button"
        class:danger={recordingWebm}
        data-testid="btn-record-webm"
        onclick={onToggleWebm}
        title="Record Viewport Trajectory to WebM"
      >
        {recordingWebm ? '■ Stop WebM' : '● WebM'}
      </button>
    </div>

    {#if showExportPopover}
      <div class="export-popover" data-testid="png-export-popover">
        <div class="pop-title">Publication PNG Export</div>
        <label class="pop-check">
          <input type="checkbox" bind:checked={export4k} />
          <span>4K Ultra-HD (3840 × 2160)</span>
        </label>
        <label class="pop-check">
          <input type="checkbox" bind:checked={exportTransparent} />
          <span>Transparent Background</span>
        </label>
        <label class="pop-check">
          <input type="checkbox" bind:checked={exportScaleBar} />
          <span>Overlay Calibrated nm Scale Bar</span>
        </label>
        <div class="pop-actions">
          <button
            type="button"
            class="primary"
            data-testid="btn-confirm-export-png"
            onclick={() => {
              showExportPopover = false;
              onExportPng({
                scale4k: export4k,
                transparent: exportTransparent,
                showScaleBar: exportScaleBar,
              });
            }}
          >
            Render &amp; Download PNG
          </button>
        </div>
      </div>
    {/if}
  </div>

  <!-- Interactive XYZ Orientation Gizmo (Bottom-Left) -->
  <div class="xyz-gizmo" title="Click axis tip to snap camera orientation">
    <svg width="68" height="68" viewBox="-34 -34 68 68">
      <circle cx="0" cy="0" r="30" fill="rgba(13,18,28,0.62)" stroke="rgba(148,163,184,0.22)" stroke-width="1" />
      {#each gizmoAxes as ax}
        <line
          x1="0"
          y1="0"
          x2={ax.sx * 21}
          y2={ax.sy * 21}
          stroke={ax.color}
          stroke-width="2.1"
          stroke-linecap="round"
        />
        <g
          class="axis-tip"
          role="button"
          tabindex="0"
          onclick={() => onCameraEvent({ kind: 'snap_axis', axis: ax.id })}
          onkeydown={(e) => e.key === 'Enter' && onCameraEvent({ kind: 'snap_axis', axis: ax.id })}
        >
          <circle cx={ax.sx * 23} cy={ax.sy * 23} r="6.5" fill={ax.color} />
          <text
            x={ax.sx * 23}
            y={ax.sy * 23 + 3.1}
            text-anchor="middle"
            font-size="8.5"
            font-weight="700"
            fill="#0B0E14"
          >
            {ax.label}
          </text>
        </g>
      {/each}
    </svg>
  </div>
</section>

<style>
  .viewport-hero {
    position: relative;
    flex: 1 1 auto;
    min-width: 0;
    min-height: 0;
    background: #0b0e14;
    overflow: hidden;
  }

  .viewport-hero.pub-mode {
    background: #ffffff;
  }

  .viewport-canvas {
    width: 100%;
    height: 100%;
    display: block;
    cursor: grab;
    touch-action: none;
  }

  .viewport-canvas:active {
    cursor: grabbing;
  }

  .hud-top-left {
    position: absolute;
    top: 10px;
    left: 10px;
    display: flex;
    flex-direction: column;
    gap: 6px;
    pointer-events: none;
    z-index: 5;
  }

  .hud-chip-row,
  .hud-status-row {
    display: flex;
    align-items: center;
    gap: 6px;
    flex-wrap: wrap;
    pointer-events: auto;
  }

  .hud-metric {
    background: var(--bg-hud);
    backdrop-filter: blur(8px);
    border: 1px solid rgba(148, 163, 184, 0.22);
    border-radius: 5px;
    padding: 3px 8px;
    display: flex;
    align-items: baseline;
    gap: 5px;
    font-size: 11.5px;
  }

  .hud-metric .k {
    color: var(--text-muted);
    font-weight: 600;
    font-size: 10.5px;
  }

  .hud-metric .v {
    color: var(--text-primary);
    font-weight: 600;
  }

  .hud-metric .v.accent-sky {
    color: var(--accent-sky);
  }

  .adapter-badge {
    background: var(--bg-hud);
    backdrop-filter: blur(8px);
    border: 1px solid rgba(148, 163, 184, 0.2);
    border-radius: 999px;
    padding: 2px 9px;
    font-size: 10.5px;
    color: var(--text-secondary);
  }

  .health-pill {
    border-radius: 999px;
    padding: 2px 9px;
    font-size: 11px;
    background: rgba(0, 158, 115, 0.16);
    border: 1px solid rgba(0, 158, 115, 0.55);
    color: #9bf0d5;
    backdrop-filter: blur(8px);
  }

  .health-pill .health-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: var(--accent-emerald);
  }

  .health-pill.alert {
    background: rgba(213, 94, 0, 0.22);
    border-color: rgba(213, 94, 0, 0.8);
    color: #ffd0b0;
  }

  .health-pill.alert .health-dot {
    background: var(--accent-vermilion);
    box-shadow: 0 0 6px var(--accent-vermilion);
  }

  .banner-chip {
    pointer-events: auto;
    align-self: flex-start;
    display: flex;
    align-items: center;
    gap: 8px;
    padding: 4px 9px;
    border-radius: 5px;
    font-size: 11.5px;
    backdrop-filter: blur(8px);
  }

  .scrub-banner {
    background: rgba(0, 114, 178, 0.25);
    border: 1px solid rgba(86, 180, 233, 0.65);
    color: #dcf4ff;
  }

  .hl-banner {
    background: rgba(230, 159, 0, 0.22);
    border: 1px solid rgba(230, 159, 0, 0.72);
    color: #ffe8a3;
  }

  .hud-top-right {
    position: absolute;
    top: 10px;
    right: 10px;
    display: flex;
    flex-direction: column;
    align-items: flex-end;
    gap: 6px;
    z-index: 6;
  }

  .toolbar-group {
    display: flex;
    align-items: center;
    gap: 4px;
    background: var(--bg-hud);
    backdrop-filter: blur(8px);
    border: 1px solid rgba(148, 163, 184, 0.22);
    border-radius: 6px;
    padding: 3px;
  }

  .toolbar-group button {
    font-size: 11px;
    padding: 3px 7px;
    border-color: transparent;
    background: transparent;
  }

  .toolbar-group button:hover {
    background: rgba(255, 255, 255, 0.08);
  }

  .toolbar-group button.active {
    background: rgba(86, 180, 233, 0.22);
    border-color: rgba(86, 180, 233, 0.65);
  }

  .opacity-slider {
    display: flex;
    align-items: center;
    gap: 4px;
    padding: 0 5px;
    font-size: 10.5px;
    color: var(--text-secondary);
  }

  .opacity-slider input[type='range'] {
    width: 62px;
    padding: 0;
    accent-color: var(--accent-sky);
  }

  .export-popover {
    background: var(--bg-panel);
    border: 1px solid var(--border-strong);
    border-radius: 7px;
    padding: 10px 12px;
    width: 245px;
    box-shadow: 0 12px 30px rgba(0, 0, 0, 0.5);
    display: flex;
    flex-direction: column;
    gap: 7px;
  }

  .pop-title {
    font-weight: 600;
    font-size: 12px;
    color: var(--text-primary);
  }

  .pop-check {
    display: flex;
    align-items: center;
    gap: 7px;
    font-size: 11.5px;
    color: var(--text-secondary);
    cursor: pointer;
  }

  .pop-actions {
    display: flex;
    justify-content: flex-end;
    margin-top: 2px;
  }

  .xyz-gizmo {
    position: absolute;
    left: 10px;
    bottom: 10px;
    z-index: 5;
    user-select: none;
  }

  .axis-tip {
    cursor: pointer;
  }
</style>
