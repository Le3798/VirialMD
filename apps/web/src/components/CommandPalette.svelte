<script lang="ts">
  export interface PaletteAction {
    id: string;
    label: string;
    category: string;
    shortcut?: string;
    run: () => void;
  }

  interface Props {
    open: boolean;
    actions: PaletteAction[];
    onClose: () => void;
  }

  let { open, actions, onClose }: Props = $props();
  let query = $state('');
  let selectedIdx = $state(0);
  let inputEl: HTMLInputElement | undefined = $state();

  let filtered = $derived.by(() => {
    const q = query.trim().toLowerCase();
    if (!q) return actions;
    return actions.filter(
      (a) => a.label.toLowerCase().includes(q) || a.category.toLowerCase().includes(q),
    );
  });

  $effect(() => {
    if (open) {
      query = '';
      selectedIdx = 0;
      setTimeout(() => inputEl?.focus(), 0);
    }
  });

  function handleKeyDown(ev: KeyboardEvent) {
    if (ev.key === 'Escape') {
      ev.preventDefault();
      onClose();
    } else if (ev.key === 'ArrowDown') {
      ev.preventDefault();
      selectedIdx = filtered.length > 0 ? (selectedIdx + 1) % filtered.length : 0;
    } else if (ev.key === 'ArrowUp') {
      ev.preventDefault();
      selectedIdx = filtered.length > 0 ? (selectedIdx - 1 + filtered.length) % filtered.length : 0;
    } else if (ev.key === 'Enter') {
      ev.preventDefault();
      const item = filtered[selectedIdx];
      if (item) {
        onClose();
        item.run();
      }
    }
  }
</script>

{#if open}
  <div
    class="palette-overlay"
    role="dialog"
    aria-label="Command Palette"
    data-testid="command-palette"
    onclick={(e) => e.target === e.currentTarget && onClose()}
    onkeydown={handleKeyDown}
    tabindex="-1"
  >
    <div class="palette-box">
      <input
        bind:this={inputEl}
        bind:value={query}
        type="text"
        class="palette-input"
        data-testid="command-palette-input"
        placeholder="Type a command (Hide solvent, Publication Mode, 4K PNG, Copy GPU Diagnostics...)"
        oninput={() => (selectedIdx = 0)}
      />
      <div class="palette-list">
        {#each filtered as act, i}
          <button
            type="button"
            class="palette-item"
            class:selected={i === selectedIdx}
            data-testid={`palette-action-${act.id}`}
            onclick={() => {
              onClose();
              act.run();
            }}
          >
            <span class="cat">{act.category}</span>
            <span class="lbl">{act.label}</span>
            {#if act.shortcut}
              <span class="sc tabular">{act.shortcut}</span>
            {/if}
          </button>
        {/each}
        {#if filtered.length === 0}
          <div class="palette-empty">No matching commands.</div>
        {/if}
      </div>
    </div>
  </div>
{/if}

<style>
  .palette-overlay {
    position: fixed;
    inset: 0;
    background: rgba(6, 9, 15, 0.65);
    backdrop-filter: blur(4px);
    display: flex;
    align-items: flex-start;
    justify-content: center;
    padding-top: 12vh;
    z-index: 80;
  }

  .palette-box {
    width: min(560px, 92vw);
    background: var(--bg-panel);
    border: 1px solid var(--border-strong);
    border-radius: 9px;
    overflow: hidden;
    box-shadow: 0 24px 64px rgba(0, 0, 0, 0.72);
  }

  .palette-input {
    width: 100%;
    border: none;
    border-bottom: 1px solid var(--border-subtle);
    border-radius: 0;
    padding: 12px 14px;
    font-family: var(--font-sans);
    font-size: 13.5px;
    background: var(--bg-panel-elev);
  }

  .palette-list {
    max-height: 340px;
    overflow-y: auto;
    padding: 6px;
    display: flex;
    flex-direction: column;
    gap: 2px;
  }

  .palette-item {
    width: 100%;
    justify-content: flex-start;
    background: transparent;
    border-color: transparent;
    padding: 7px 10px;
    text-align: left;
  }

  .palette-item.selected,
  .palette-item:hover {
    background: rgba(86, 180, 233, 0.14);
    border-color: rgba(86, 180, 233, 0.45);
  }

  .palette-item .cat {
    font-size: 10px;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--accent-sky);
    min-width: 72px;
  }

  .palette-item .lbl {
    flex: 1 1 auto;
    color: var(--text-primary);
  }

  .palette-item .sc {
    font-size: 10.5px;
    color: var(--text-muted);
  }

  .palette-empty {
    padding: 18px;
    text-align: center;
    color: var(--text-muted);
  }
</style>
