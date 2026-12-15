<script lang="ts">
  import type { AiDeepLinkChip, AiInterpretationResponse } from '../lib/ai-local.ts';

  interface Props {
    open: boolean;
    busy: boolean;
    useCloudProxy: boolean;
    response: AiInterpretationResponse | null;
    errorMsg: string;
    onRunInterpret: () => void;
    onClickChip: (chip: AiDeepLinkChip) => void;
    onClose: () => void;
  }

  let {
    open,
    busy,
    useCloudProxy,
    response,
    errorMsg,
    onRunInterpret,
    onClickChip,
    onClose,
  }: Props = $props();
</script>

{#if open}
  <aside class="ai-drawer" data-testid="ai-copilot-drawer">
    <div class="ai-head">
      <div>
        <h3>AI Copilot</h3>
        <div class="ai-privacy">
          Summary Stats Only • 0 Raw Coordinates • {useCloudProxy ? '/api/ai/interpret' : 'Local Mock Mode'}
        </div>
      </div>
      <button type="button" onclick={onClose}>✕</button>
    </div>

    <div class="ai-controls">
      <button
        type="button"
        class="primary run-btn"
        data-testid="btn-ai-interpret"
        disabled={busy}
        onclick={onRunInterpret}
      >
        {busy ? 'Analyzing Summaries...' : 'Interpret Simulation Summary'}
      </button>
    </div>

    <div class="ai-body">
      {#if errorMsg}
        <div class="ai-err">{errorMsg}</div>
      {/if}

      {#if response}
        <div class="ai-headline-card" class:warn={response.convergenceStatus === 'warning'}>
          <div class="ai-mode tabular">
            MODE: {response.mode.toUpperCase()} • {response.convergenceStatus.toUpperCase()}
          </div>
          <div class="ai-headline">{response.headline}</div>
        </div>

        {#if response.chips.length > 0}
          <div class="chip-section">
            <div class="chip-title">Deep-Link Actions (Click to Scrub / Highlight)</div>
            <div class="chip-wrap">
              {#each response.chips as chip}
                <button
                  type="button"
                  class="deep-chip"
                  class:chip-frame={chip.kind === 'frame'}
                  class:chip-res={chip.kind === 'residue'}
                  data-testid={`ai-chip-${chip.kind}-${chip.kind === 'frame' ? chip.frameIndex : chip.residueId}`}
                  title={chip.reason}
                  onclick={() => onClickChip(chip)}
                >
                  <span>{chip.kind === 'frame' ? '⏱' : '◎'}</span>
                  <span class="tabular">{chip.label}</span>
                </button>
              {/each}
            </div>
          </div>
        {/if}

        <div class="sec-list">
          {#each response.sections as sec}
            <div class="ai-sec" class:sev-warn={sec.severity === 'warning'}>
              <div class="sec-title">{sec.title}</div>
              <div class="sec-body">{sec.body}</div>
            </div>
          {/each}
        </div>
      {:else}
        <div class="ai-empty">
          Click <strong>Interpret Simulation Summary</strong> to inspect convergence checks,
          equilibration exclusion, MSD diffusion fit, RMSF spikes, and clickable frame/residue deep-link chips.
        </div>
      {/if}
    </div>
  </aside>
{/if}

<style>
  .ai-drawer {
    width: 318px;
    flex-shrink: 0;
    background: var(--bg-panel);
    border-left: 1px solid var(--border-subtle);
    display: flex;
    flex-direction: column;
    overflow: hidden;
  }

  .ai-head {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    padding: 9px 10px;
    border-bottom: 1px solid var(--border-subtle);
    background: var(--bg-panel-elev);
  }

  .ai-head h3 {
    margin: 0;
    font-size: 13px;
  }

  .ai-privacy {
    font-size: 10px;
    color: var(--accent-emerald);
    margin-top: 2px;
  }

  .ai-controls {
    padding: 8px 10px;
    border-bottom: 1px solid var(--border-subtle);
  }

  .run-btn {
    width: 100%;
    justify-content: center;
    padding: 6px 10px;
  }

  .ai-body {
    flex: 1 1 auto;
    overflow-y: auto;
    padding: 10px;
    display: flex;
    flex-direction: column;
    gap: 10px;
  }

  .ai-headline-card {
    background: rgba(0, 158, 115, 0.1);
    border: 1px solid rgba(0, 158, 115, 0.4);
    border-radius: 6px;
    padding: 8px 10px;
  }

  .ai-headline-card.warn {
    background: rgba(213, 94, 0, 0.14);
    border-color: rgba(213, 94, 0, 0.55);
  }

  .ai-mode {
    font-size: 10px;
    color: var(--text-secondary);
    letter-spacing: 0.05em;
  }

  .ai-headline {
    font-weight: 600;
    font-size: 12px;
    margin-top: 3px;
  }

  .chip-section {
    display: flex;
    flex-direction: column;
    gap: 6px;
  }

  .chip-title {
    font-size: 10.5px;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--text-muted);
    font-weight: 600;
  }

  .chip-wrap {
    display: flex;
    flex-wrap: wrap;
    gap: 5px;
  }

  .deep-chip {
    border-radius: 999px;
    padding: 4px 9px;
    font-size: 11px;
  }

  .chip-frame {
    background: rgba(86, 180, 233, 0.14);
    border-color: rgba(86, 180, 233, 0.55);
    color: #d8f2ff;
  }

  .chip-res {
    background: rgba(230, 159, 0, 0.15);
    border-color: rgba(230, 159, 0, 0.62);
    color: #ffe8a3;
  }

  .sec-list {
    display: flex;
    flex-direction: column;
    gap: 7px;
  }

  .ai-sec {
    background: var(--bg-input);
    border: 1px solid var(--border-subtle);
    border-radius: 6px;
    padding: 8px 9px;
  }

  .ai-sec.sev-warn {
    border-color: rgba(213, 94, 0, 0.5);
  }

  .sec-title {
    font-weight: 600;
    font-size: 11.5px;
    margin-bottom: 3px;
    color: var(--accent-sky);
  }

  .sec-body {
    font-size: 11.5px;
    line-height: 1.45;
    color: var(--text-secondary);
  }

  .ai-empty {
    color: var(--text-muted);
    line-height: 1.5;
    padding: 8px 2px;
  }

  .ai-err {
    color: #ff9c75;
    font-size: 11.5px;
  }
</style>
