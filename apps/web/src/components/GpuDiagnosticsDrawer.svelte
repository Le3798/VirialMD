<script lang="ts">
  import type { GpuDiagnosticsBundle } from '@virialmd/wgsl-physics';
  import { copyTextToClipboard } from '../lib/export-utils.ts';

  interface Props {
    open: boolean;
    bundle: GpuDiagnosticsBundle | null;
    onClose: () => void;
    onCopied?: (jsonText: string) => void;
  }

  let { open, bundle, onClose, onCopied }: Props = $props();
  let copiedMsg = $state('');

  let formattedJson = $derived(bundle ? JSON.stringify(bundle, null, 2) : '{}');

  async function handleCopy() {
    if (!bundle) return;
    const text = JSON.stringify(bundle, null, 2);
    onCopied?.(text);
    await copyTextToClipboard(text);
    copiedMsg = 'Copied JSON bundle!';
    setTimeout(() => (copiedMsg = ''), 2400);
  }
</script>

{#if open}
  <div
    class="diag-backdrop"
    role="dialog"
    aria-label="GPU Diagnostics Drawer"
    data-testid="gpu-diagnostics-drawer"
  >
    <div class="diag-card">
      <div class="diag-header">
        <div>
          <h3>WebGPU Adapter &amp; Watchdog Diagnostics</h3>
          <p>Paste directly into VirialMD GitHub bug reports.</p>
        </div>
        <div class="diag-actions">
          <button
            type="button"
            class="primary"
            data-testid="btn-copy-gpu-diagnostics"
            onclick={handleCopy}
          >
            {copiedMsg || 'Copy GPU Diagnostics'}
          </button>
          <button type="button" onclick={onClose}>Close</button>
        </div>
      </div>

      {#if bundle}
        <div class="diag-grid">
          <div class="stat-box">
            <div class="k">Adapter</div>
            <div class="v tabular">
              {bundle.adapter.vendor || 'unknown'} / {bundle.adapter.architecture || 'unknown'}
              {bundle.adapter.isFallbackAdapter ? ' (Fallback)' : ' (Hardware)'}
            </div>
          </div>
          <div class="stat-box">
            <div class="k">Double-Float Self-Test</div>
            <div class="v tabular">
              TwoSum={bundle.doubleFloatSelfTest.twoSumPassed ? 'PASS' : 'FAIL'} • TwoProd=
              {bundle.doubleFloatSelfTest.twoProdPassed ? 'PASS' : 'FAIL'} ({bundle.doubleFloatSelfTest.twoProdMethod})
            </div>
          </div>
          <div class="stat-box">
            <div class="k">Storage Limits</div>
            <div class="v tabular">
              {bundle.adapter.limits.maxStorageBuffersPerShaderStage} bufs/stage •
              {(bundle.adapter.limits.maxStorageBufferBindingSize / (1024 * 1024)).toFixed(0)} MiB max binding
            </div>
          </div>
          <div class="stat-box">
            <div class="k">Watchdog Flags</div>
            <div class="v tabular">
              cell={bundle.watchdog.cellOverflow} • nlist={bundle.watchdog.nlistOverflow} • pme=
              {bundle.watchdog.pmeFixedOverflow} • constr={bundle.watchdog.constraintNonconv} • nan=
              {bundle.watchdog.nanInfDetected}
            </div>
          </div>
        </div>
      {/if}

      <pre class="diag-json tabular" data-testid="gpu-diagnostics-json">{formattedJson}</pre>
    </div>
  </div>
{/if}

<style>
  .diag-backdrop {
    position: fixed;
    inset: 0;
    background: rgba(6, 9, 15, 0.72);
    backdrop-filter: blur(4px);
    display: flex;
    align-items: center;
    justify-content: center;
    z-index: 60;
  }

  .diag-card {
    width: min(720px, 92vw);
    max-height: 84vh;
    background: var(--bg-panel);
    border: 1px solid var(--border-strong);
    border-radius: 9px;
    padding: 14px 16px;
    display: flex;
    flex-direction: column;
    gap: 10px;
    box-shadow: 0 22px 60px rgba(0, 0, 0, 0.65);
  }

  .diag-header {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 12px;
  }

  .diag-header h3 {
    margin: 0;
    font-size: 14px;
  }

  .diag-header p {
    margin: 2px 0 0;
    color: var(--text-secondary);
    font-size: 11.5px;
  }

  .diag-actions {
    display: flex;
    gap: 6px;
  }

  .diag-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 8px;
  }

  .stat-box {
    background: var(--bg-input);
    border: 1px solid var(--border-subtle);
    border-radius: 6px;
    padding: 7px 9px;
  }

  .stat-box .k {
    font-size: 10.5px;
    color: var(--text-muted);
    margin-bottom: 2px;
  }

  .stat-box .v {
    font-size: 11.5px;
    color: var(--text-primary);
  }

  .diag-json {
    margin: 0;
    flex: 1 1 auto;
    overflow: auto;
    background: var(--bg-canvas);
    border: 1px solid var(--border-subtle);
    border-radius: 6px;
    padding: 10px;
    font-size: 11px;
    line-height: 1.45;
    color: #b7d7f0;
    max-height: 320px;
  }
</style>
