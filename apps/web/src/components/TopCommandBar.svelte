<script lang="ts">
  import { PRESET_CARDS, type PresetId } from '../lib/presets.ts';

  interface Props {
    systemName: string;
    activePresetId: string;
    playing: boolean;
    loading: boolean;
    step: number;
    timePs: number;
    nsPerDay: number;
    wakeLockActive: boolean;
    wakeLockSupported: boolean;
    syncMode: 'local' | 'cloud';
    syncLabel: string;
    leftOpen: boolean;
    bottomOpen: boolean;
    rightOpen: boolean;
    onSelectPreset: (id: PresetId) => void;
    onPlayPause: () => void;
    onStepOnce: () => void;
    onReset: () => void;
    onToggleLeft: () => void;
    onToggleBottom: () => void;
    onToggleRight: () => void;
    onOpenPalette: () => void;
    onOpenSyncModal: () => void;
  }

  let {
    systemName,
    activePresetId,
    playing,
    loading,
    step,
    timePs,
    nsPerDay,
    wakeLockActive,
    wakeLockSupported,
    syncMode,
    syncLabel,
    leftOpen,
    bottomOpen,
    rightOpen,
    onSelectPreset,
    onPlayPause,
    onStepOnce,
    onReset,
    onToggleLeft,
    onToggleBottom,
    onToggleRight,
    onOpenPalette,
    onOpenSyncModal,
  }: Props = $props();

  function handlePresetChange(ev: Event) {
    const val = (ev.currentTarget as HTMLSelectElement).value as PresetId;
    if (val) onSelectPreset(val);
  }
</script>

<header class="cmd-bar">
  <div class="cmd-left">
    <div class="brand">
      <img src="/virialmd-logo.jpeg" alt="VirialMD" class="brand-logo" />
      <span class="brand-name">VirialMD</span>
    </div>

    <select
      aria-label="System preset switcher"
      data-testid="preset-switcher"
      value={PRESET_CARDS.some((p) => p.id === activePresetId) ? activePresetId : ''}
      onchange={handlePresetChange}
      disabled={loading}
      class="preset-select"
    >
      {#each PRESET_CARDS.filter((p) => p.visibleInRail) as preset}
        <option value={preset.id}>{preset.title}</option>
      {/each}
      {#if !PRESET_CARDS.some((p) => p.visibleInRail && p.id === activePresetId)}
        <option value={activePresetId}>{systemName}</option>
      {/if}
    </select>

    <div class="transport">
      <button
        type="button"
        class={playing ? 'active' : 'primary'}
        data-testid="btn-play-pause"
        onclick={onPlayPause}
        disabled={loading}
        title="Play / Pause MD integration (Space)"
      >
        {playing ? '❚❚ Pause' : '▶ Play'}
      </button>
      <button
        type="button"
        data-testid="btn-step-once"
        onclick={onStepOnce}
        disabled={loading || playing}
        title="Advance one Velocity Verlet timestep"
      >
        ⏭ Step
      </button>
      <button
        type="button"
        data-testid="btn-reset"
        onclick={onReset}
        disabled={loading}
        title="Reload initial coordinates"
      >
        ↺ Reset
      </button>
    </div>
  </div>

  <div class="cmd-center">
    <div class="clock-readout" data-testid="live-clock">
      <span class="label">CLOCK</span>
      <span class="val tabular" data-testid="clock-ps">{timePs.toFixed(3)} ps</span>
      <span class="sep">|</span>
      <span class="val-dim tabular">step {step.toLocaleString()}</span>
    </div>
    <div class="clock-readout" data-testid="live-throughput">
      <span class="label">SPEED</span>
      <span class="val accent-sky tabular">{nsPerDay.toFixed(1)} ns/day</span>
    </div>
    <div
      class="wake-badge"
      class:wake-on={wakeLockActive}
      data-testid="wake-lock-badge"
      title={wakeLockSupported
        ? wakeLockActive
          ? 'Screen Wake Lock Active (re-acquires automatically on visibilitychange)'
          : 'Screen Wake Lock Standby (activates while running)'
        : 'Screen Wake Lock API unavailable in this browser'}
    >
      <span class="dot"></span>
      <span>{wakeLockActive ? 'Wake Lock Active' : 'Wake Lock Ready'}</span>
    </div>
  </div>

  <div class="cmd-right">
    <button
      type="button"
      class="sync-pill"
      class:synced={syncMode === 'cloud'}
      data-testid="cloud-sync-pill"
      onclick={onOpenSyncModal}
      title="Local-First storage & optional self-hosted cloud sync"
    >
      <span class="sync-dot"></span>
      <span class="tabular">{syncLabel}</span>
    </button>

    <button
      type="button"
      class="palette-btn"
      data-testid="btn-command-palette"
      onclick={onOpenPalette}
      title="Command Palette (Ctrl/Cmd + K)"
    >
      <span>⌘K</span>
    </button>

    <div class="panel-toggles">
      <button type="button" class:active={leftOpen} onclick={onToggleLeft} title="Toggle System Inspector">
        Left
      </button>
      <button type="button" class:active={bottomOpen} onclick={onToggleBottom} title="Toggle Analysis Dock">
        Dock
      </button>
      <button
        type="button"
        class:active={rightOpen}
        data-testid="btn-toggle-ai-drawer"
        onclick={onToggleRight}
        title="Toggle AI Copilot Summary Drawer"
      >
        AI Copilot
      </button>
    </div>
  </div>
</header>

<style>
  .cmd-bar {
    height: 44px;
    background: var(--bg-panel);
    border-bottom: 1px solid var(--border-subtle);
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0 10px;
    gap: 10px;
    flex-shrink: 0;
    user-select: none;
  }

  .cmd-left,
  .cmd-center,
  .cmd-right {
    display: flex;
    align-items: center;
    gap: 8px;
  }

  .brand {
    display: flex;
    align-items: center;
    gap: 7px;
    padding-right: 6px;
    border-right: 1px solid var(--border-subtle);
  }

  .brand-logo {
    width: 24px;
    height: 24px;
    border-radius: 4px;
    object-fit: cover;
    border: 1px solid var(--border-strong);
  }

  .brand-name {
    font-weight: 600;
    letter-spacing: 0.02em;
    color: var(--text-primary);
    font-size: 13px;
  }

  .preset-select {
    max-width: 210px;
    font-family: var(--font-sans);
    font-size: 12px;
    padding: 4px 8px;
  }

  .transport {
    display: flex;
    align-items: center;
    gap: 4px;
  }

  .clock-readout {
    display: flex;
    align-items: center;
    gap: 6px;
    background: var(--bg-input);
    border: 1px solid var(--border-subtle);
    border-radius: 5px;
    padding: 3px 9px;
    font-size: 11.5px;
  }

  .clock-readout .label {
    color: var(--text-muted);
    font-size: 10px;
    letter-spacing: 0.06em;
    font-weight: 600;
  }

  .clock-readout .val {
    color: var(--text-primary);
    font-weight: 600;
  }

  .clock-readout .val.accent-sky {
    color: var(--accent-sky);
  }

  .clock-readout .val-dim {
    color: var(--text-secondary);
  }

  .clock-readout .sep {
    color: var(--border-strong);
  }

  .wake-badge {
    display: flex;
    align-items: center;
    gap: 5px;
    padding: 3px 8px;
    border-radius: 999px;
    font-size: 11px;
    color: var(--text-muted);
    border: 1px solid var(--border-subtle);
    background: var(--bg-input);
  }

  .wake-badge .dot {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: var(--text-muted);
  }

  .wake-badge.wake-on {
    color: #8ce5c9;
    border-color: rgba(0, 158, 115, 0.55);
    background: rgba(0, 158, 115, 0.12);
  }

  .wake-badge.wake-on .dot {
    background: var(--accent-emerald);
    box-shadow: 0 0 6px var(--accent-emerald);
  }

  .sync-pill {
    border-radius: 999px;
    padding: 3px 10px;
    font-size: 11.5px;
    background: rgba(230, 159, 0, 0.08);
    border-color: rgba(230, 159, 0, 0.38);
    color: #f4d28b;
  }

  .sync-pill .sync-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: var(--accent-amber);
  }

  .sync-pill.synced {
    background: rgba(0, 158, 115, 0.14);
    border-color: rgba(0, 158, 115, 0.55);
    color: #9bf0d5;
  }

  .sync-pill.synced .sync-dot {
    background: var(--accent-emerald);
  }

  .palette-btn {
    font-family: var(--font-mono);
    font-size: 11px;
    color: var(--text-secondary);
    padding: 3px 8px;
  }

  .panel-toggles {
    display: flex;
    gap: 4px;
  }

  @media (max-width: 1120px) {
    .wake-badge {
      display: none;
    }
  }
</style>
