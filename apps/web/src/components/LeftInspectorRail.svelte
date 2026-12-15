<script lang="ts">
  import { PRESET_CARDS, type PresetId } from '../lib/presets.ts';
  import { evaluatePairPotentialCurves } from '../lib/export-utils.ts';
  import type { SimLoadBundle } from '../lib/worker-protocol.ts';
  import type { BarostatKind, ThermostatKind, VdwModifierKind } from '@virialmd/wgsl-physics';

  interface Props {
    open: boolean;
    bundle: SimLoadBundle | null;
    activePresetId: string;
    loading: boolean;
    highlightedResidueId: number | null;
    solventOpacity: number;
    onSelectPreset: (id: PresetId) => void;
    onUploadFiles: (files: Record<string, string>) => Promise<void>;
    onHighlightResidue: (resId: number | null) => void;
    onToggleSolventHide: () => void;
    onApplyParams: (params: {
      dtPs: number;
      targetTempK: number;
      targetPressBar: number;
      rSwitchNm: number;
      rcNm: number;
      rSkinNm: number;
      thermostat: ThermostatKind;
      barostat: BarostatKind;
      vdwModifier: VdwModifierKind;
      prngSeedLo: number;
    }) => void;
  }

  let {
    open,
    bundle,
    activePresetId,
    loading,
    highlightedResidueId,
    solventOpacity,
    onSelectPreset,
    onUploadFiles,
    onHighlightResidue,
    onToggleSolventHide,
    onApplyParams,
  }: Props = $props();

  let activeTab = $state<'presets' | 'topology' | 'params' | 'ff'>('presets');
  let dragOver = $state(false);
  let uploadError = $state('');
  let uploadStatus = $state('');

  // Editable parameter state synced when a new system loads
  let dtFs = $state(1.0);
  let targetTempK = $state(300.0);
  let targetPressBar = $state(1.0);
  let rSwitchNm = $state(0.8);
  let rcNm = $state(0.9);
  let rSkinNm = $state(0.15);
  let thermostat = $state<ThermostatKind>('v_rescale');
  let barostat = $state<BarostatKind>('c_rescale');
  let vdwModifier = $state<VdwModifierKind>('potential_shift');
  let prngSeedLo = $state(20260300);

  // Force-field preview pair selector & canvas
  let selectedPairIdx = $state(0);
  let ffCanvas: HTMLCanvasElement | undefined = $state();

  $effect(() => {
    if (!bundle) return;
    const p = bundle.payload;
    dtFs = Number((p.dtPs * 1000).toFixed(2));
    targetTempK = p.targetTempK ?? p.genTempK ?? 300;
    targetPressBar = p.targetPressBar ?? 1.0;
    rSwitchNm = p.rSwitchNm;
    rcNm = p.rcNm;
    rSkinNm = p.rSkinNm;
    thermostat = p.thermostat ?? 'none';
    barostat = p.barostat ?? 'none';
    vdwModifier = p.vdwModifier ?? 'force_switch';
    prngSeedLo = p.prngSeed?.[0] ?? 20260300;
    selectedPairIdx = 0;
  });

  let paramValidationError = $derived.by(() => {
    if (!(dtFs >= 0.1 && dtFs <= 4.0)) return 'Timestep dt must be in [0.1, 4.0] fs.';
    if (!(rcNm >= 0.3 && rcNm <= 2.5)) return 'Cutoff r_c must be in [0.3, 2.5] nm.';
    if (vdwModifier === 'force_switch' && !(rSwitchNm > 0 && rSwitchNm < rcNm)) {
      return 'Force-switch requires 0 < r_switch < r_c.';
    }
    if (!(rSkinNm >= 0.05 && rSkinNm <= 0.6)) return 'Verlet skin must be in [0.05, 0.6] nm.';
    if (bundle) {
      const box = bundle.payload.boxLengthsNm;
      const minL = Math.min(box[0], box[1], box[2]);
      if (2 * rcNm >= minL) {
        return `2*r_c (${(2 * rcNm).toFixed(2)} nm) must be < min box length (${minL.toFixed(2)} nm).`;
      }
    }
    return '';
  });

  let nonZeroPairs = $derived.by(() => {
    if (!bundle) return [];
    const seen = new Set<string>();
    const out: Array<{ label: string; sigmaNm: number; epsilonKjMol: number }> = [];
    for (const pair of bundle.payload.nbPairs) {
      if (pair.epsilonKjMol <= 0 || pair.sigmaNm <= 0) continue;
      const lo = Math.min(pair.typeI, pair.typeJ);
      const hi = Math.max(pair.typeI, pair.typeJ);
      const key = `${lo}-${hi}`;
      if (seen.has(key)) continue;
      seen.add(key);
      out.push({
        label: `Type ${lo} – Type ${hi} (σ=${pair.sigmaNm.toFixed(3)} nm, ε=${pair.epsilonKjMol.toFixed(3)})`,
        sigmaNm: pair.sigmaNm,
        epsilonKjMol: pair.epsilonKjMol,
      });
    }
    if (out.length === 0) {
      out.push({ label: 'Argon (σ=0.341 nm, ε=0.996 kJ/mol)', sigmaNm: 0.3405, epsilonKjMol: 0.996075 });
    }
    return out;
  });

  // Render interactive U(r) & F(r) canvas with live r_switch & r_c overlays
  $effect(() => {
    if (!open || activeTab !== 'ff' || !ffCanvas) return;
    const pair = nonZeroPairs[Math.min(selectedPairIdx, nonZeroPairs.length - 1)] ?? {
      sigmaNm: 0.3405,
      epsilonKjMol: 0.996,
    };
    const safeSwitch = Math.min(rSwitchNm, Math.max(0.1, rcNm - 0.05));
    const curve = evaluatePairPotentialCurves({
      sigmaNm: pair.sigmaNm,
      epsilonKjMol: pair.epsilonKjMol,
      qI: 0,
      qJ: 0,
      rSwitchNm: safeSwitch,
      rcNm,
      vdwModifier,
      coulombType: 'none',
    });

    const dpr = window.devicePixelRatio || 1;
    const cssW = 266;
    const cssH = 210;
    ffCanvas.width = Math.round(cssW * dpr);
    ffCanvas.height = Math.round(cssH * dpr);
    const ctx = ffCanvas.getContext('2d');
    if (!ctx) return;
    ctx.scale(dpr, dpr);

    ctx.fillStyle = '#0B0E14';
    ctx.fillRect(0, 0, cssW, cssH);

    const padL = 36, padR = 12, padT = 18, padB = 26;
    const plotW = cssW - padL - padR;
    const plotH = cssH - padT - padB;
    const rMin = curve.rNm[0]!;
    const rMax = curve.rNm[curve.rNm.length - 1]!;
    const yMin = -Math.max(1.5, pair.epsilonKjMol * 1.4);
    const yMax = Math.max(3.5, pair.epsilonKjMol * 3.0);

    const xOf = (r: number) => padL + ((r - rMin) / Math.max(1e-6, rMax - rMin)) * plotW;
    const yOf = (v: number) => {
      const clamped = Math.max(yMin, Math.min(yMax, v));
      return padT + (1 - (clamped - yMin) / (yMax - yMin)) * plotH;
    };

    // Grid & zero axis
    ctx.strokeStyle = '#1E293B';
    ctx.lineWidth = 1;
    ctx.strokeRect(padL, padT, plotW, plotH);
    const y0 = yOf(0);
    ctx.strokeStyle = '#334155';
    ctx.beginPath();
    ctx.moveTo(padL, y0);
    ctx.lineTo(padL + plotW, y0);
    ctx.stroke();

    // r_switch vertical guide (amber dashed)
    if (vdwModifier === 'force_switch' && safeSwitch > rMin && safeSwitch < rMax) {
      const xs = xOf(safeSwitch);
      ctx.save();
      ctx.strokeStyle = '#E69F00';
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(xs, padT);
      ctx.lineTo(xs, padT + plotH);
      ctx.stroke();
      ctx.fillStyle = '#E69F00';
      ctx.font = '10px Consolas, monospace';
      ctx.fillText('r_sw', xs - 18, padT + 11);
      ctx.restore();
    }

    // r_c vertical guide (vermilion dashed)
    if (rcNm > rMin && rcNm < rMax) {
      const xc = xOf(rcNm);
      ctx.save();
      ctx.strokeStyle = '#D55E00';
      ctx.setLineDash([4, 2]);
      ctx.beginPath();
      ctx.moveTo(xc, padT);
      ctx.lineTo(xc, padT + plotH);
      ctx.stroke();
      ctx.fillStyle = '#D55E00';
      ctx.font = '10px Consolas, monospace';
      ctx.fillText('r_c', xc + 3, padT + 11);
      ctx.restore();
    }

    // U(r) curve (Okabe-Ito sky blue)
    ctx.strokeStyle = '#56B4E9';
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    for (let i = 0; i < curve.rNm.length; i++) {
      const x = xOf(curve.rNm[i]!);
      const y = yOf(curve.uLj[i]!);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();

    // F(r) scaled curve (Okabe-Ito emerald green)
    ctx.strokeStyle = '#009E73';
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    for (let i = 0; i < curve.rNm.length; i++) {
      const x = xOf(curve.rNm[i]!);
      const y = yOf(curve.fLj[i]! * 0.15); // scale kJ/(mol*nm) visually onto same panel
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();

    // Axis ticks & legend
    ctx.fillStyle = '#94A3B8';
    ctx.font = '10px Consolas, monospace';
    ctx.fillText(`${rMin.toFixed(2)}`, padL, cssH - 8);
    ctx.fillText(`r (nm)`, padL + plotW * 0.42, cssH - 8);
    ctx.fillText(`${rMax.toFixed(2)}`, padL + plotW - 24, cssH - 8);
    ctx.fillStyle = '#56B4E9';
    ctx.fillText('— U(r)', padL + 4, 12);
    ctx.fillStyle = '#009E73';
    ctx.fillText('— 0.15·F(r)', padL + 58, 12);
  });

  async function readFileMapFromFiles(fileList: FileList | File[]): Promise<Record<string, string>> {
    const map: Record<string, string> = {};
    for (const f of Array.from(fileList)) {
      const rel = (f as File & { webkitRelativePath?: string }).webkitRelativePath;
      const key = rel ? rel.split('/').slice(1).join('/') || f.name : f.name;
      map[key] = await f.text();
    }
    return map;
  }

  async function readDroppedEntries(items: DataTransferItemList): Promise<Record<string, string>> {
    const map: Record<string, string> = {};
    const walkEntry = async (entry: FileSystemEntry, prefix = ''): Promise<void> => {
      if (entry.isFile) {
        const file = await new Promise<File>((res, rej) => (entry as FileSystemFileEntry).file(res, rej));
        map[prefix ? `${prefix}/${entry.name}` : entry.name] = await file.text();
      } else if (entry.isDirectory) {
        const reader = (entry as FileSystemDirectoryEntry).createReader();
        const children = await new Promise<FileSystemEntry[]>((res, rej) => reader.readEntries(res, rej));
        for (const ch of children) {
          await walkEntry(ch, prefix ? `${prefix}/${entry.name}` : '');
        }
      }
    };
    for (const item of Array.from(items)) {
      const entry = (item as DataTransferItem & { webkitGetAsEntry?: () => FileSystemEntry | null }).webkitGetAsEntry?.();
      if (entry) {
        await walkEntry(entry);
      } else {
        const f = item.getAsFile();
        if (f) map[f.name] = await f.text();
      }
    }
    return map;
  }

  async function handleDrop(ev: DragEvent) {
    ev.preventDefault();
    dragOver = false;
    uploadError = '';
    uploadStatus = '';
    try {
      const files =
        ev.dataTransfer?.items && ev.dataTransfer.items.length > 0
          ? await readDroppedEntries(ev.dataTransfer.items)
          : ev.dataTransfer?.files
            ? await readFileMapFromFiles(ev.dataTransfer.files)
            : {};
      if (Object.keys(files).length === 0) return;
      uploadStatus = `Parsing ${Object.keys(files).length} file(s)...`;
      await onUploadFiles(files);
      uploadStatus = `Loaded ${Object.keys(files).length} file(s)`;
    } catch (e) {
      uploadStatus = '';
      uploadError = e instanceof Error ? e.message : String(e);
    }
  }

  async function handleFileInput(ev: Event) {
    const input = ev.currentTarget as HTMLInputElement;
    if (!input.files || input.files.length === 0) return;
    uploadError = '';
    uploadStatus = '';
    try {
      const map = await readFileMapFromFiles(input.files);
      uploadStatus = `Parsing ${Object.keys(map).length} file(s)...`;
      await onUploadFiles(map);
      uploadStatus = `Loaded ${Object.keys(map).length} file(s)`;
    } catch (e) {
      uploadStatus = '';
      uploadError = e instanceof Error ? e.message : String(e);
    } finally {
      input.value = '';
    }
  }
</script>

{#if open}
  <aside class="left-rail" data-testid="left-inspector-rail">
    <nav class="rail-tabs">
      <button type="button" class:active={activeTab === 'presets'} onclick={() => (activeTab = 'presets')}>
        Systems
      </button>
      <button type="button" class:active={activeTab === 'topology'} onclick={() => (activeTab = 'topology')}>
        Groups
      </button>
      <button type="button" class:active={activeTab === 'params'} onclick={() => (activeTab = 'params')}>
        Params
      </button>
      <button type="button" class:active={activeTab === 'ff'} onclick={() => (activeTab = 'ff')}>
        U(r)/F(r)
      </button>
    </nav>

    <div class="rail-body">
      {#if activeTab === 'presets'}
        <div class="sec-label">Built-In One-Click Presets</div>
        <div class="preset-list">
          {#each PRESET_CARDS.filter((p) => p.visibleInRail) as card}
            <button
              type="button"
              class="preset-card"
              class:selected={activePresetId === card.id}
              data-testid={`preset-card-${card.id}`}
              disabled={loading}
              onclick={() => onSelectPreset(card.id)}
            >
              <div class="pc-head">
                <span class="pc-title">{card.title}</span>
                <span class="pc-badge tabular">{card.ensemble}</span>
              </div>
              <div class="pc-sub">{card.subtitle}</div>
              <div class="pc-atoms tabular">{card.atomsLabel}</div>
            </button>
          {/each}
        </div>

        <div class="sec-label" style="margin-top: 12px;">Load GROMACS / LAMMPS Folder</div>
        <div
          class="drop-zone"
          class:drag-over={dragOver}
          role="region"
          aria-label="Drag and drop GROMACS or LAMMPS files"
          ondragover={(e) => {
            e.preventDefault();
            dragOver = true;
          }}
          ondragleave={() => (dragOver = false)}
          ondrop={handleDrop}
        >
          <div class="dz-title">Drop .gro/.top/.itp/.mdp or .data/.in</div>
          <div class="dz-sub">100% local Rust/WASM virtual-file-map parser</div>
          <label class="dz-btn">
            Browse Files
            <input
              type="file"
              multiple
              accept=".gro,.top,.itp,.mdp,.data,.in,.lmp"
              onchange={handleFileInput}
              hidden
            />
          </label>
        </div>
        {#if uploadStatus}
          <div class="msg-ok">{uploadStatus}</div>
        {/if}
        {#if uploadError}
          <div class="msg-err">{uploadError}</div>
        {/if}
      {:else if activeTab === 'topology'}
        {#if bundle}
          <div class="sec-label">Molecule &amp; Group Selector</div>
          <div class="group-card">
            <div class="gc-row">
              <span>Solute ({bundle.soluteIndices.length} atoms)</span>
              <span class="badge-ok">Visible</span>
            </div>
            <div class="gc-row">
              <span>Solvent ({bundle.payload.nAtoms - bundle.soluteIndices.length} atoms)</span>
              <button type="button" onclick={onToggleSolventHide}>
                {solventOpacity <= 0.01 ? 'Show' : 'Hide'}
              </button>
            </div>
          </div>

          <div class="sec-label" style="margin-top: 10px;">Solute Residues (Click to Highlight)</div>
          <div class="res-list">
            {#each bundle.soluteResidues as res}
              <button
                type="button"
                class="res-row"
                class:active={highlightedResidueId === res.resId}
                data-testid={`inspector-res-${res.resId}`}
                onclick={() => onHighlightResidue(highlightedResidueId === res.resId ? null : res.resId)}
              >
                <span class="tabular">{res.resName}-{res.resId}</span>
                <span class="muted tabular">{res.atomIndices.length} atoms</span>
              </button>
            {/each}
          </div>
        {:else}
          <div class="empty">Load a system to inspect residues and groups.</div>
        {/if}
      {:else if activeTab === 'params'}
        <div class="sec-label">Simulation Parameters (Validated)</div>
        <div class="param-grid">
          <label>
            <span>Thermostat</span>
            <select bind:value={thermostat}>
              <option value="none">None (NVE)</option>
              <option value="v_rescale">V-rescale (Bussi)</option>
              <option value="langevin">Langevin OBABO</option>
            </select>
          </label>
          <label>
            <span>Barostat</span>
            <select bind:value={barostat}>
              <option value="none">None</option>
              <option value="c_rescale">C-rescale (Iso)</option>
              <option value="parrinello_rahman">Parrinello–Rahman</option>
            </select>
          </label>
          <label>
            <span>Timestep Δt (fs)</span>
            <input type="number" step="0.25" min="0.1" max="4" bind:value={dtFs} />
          </label>
          <label>
            <span>Target T (K)</span>
            <input type="number" step="5" min="10" max="1500" bind:value={targetTempK} />
          </label>
          <label>
            <span>Target P (bar)</span>
            <input type="number" step="1" min="-1000" max="10000" bind:value={targetPressBar} />
          </label>
          <label>
            <span>LJ Modifier</span>
            <select bind:value={vdwModifier}>
              <option value="force_switch">Force-switch</option>
              <option value="potential_shift">Potential-shift</option>
              <option value="force_shift">Force-shift</option>
              <option value="none">Plain Cutoff</option>
            </select>
          </label>
          <label>
            <span>r_switch (nm)</span>
            <input type="number" step="0.05" min="0.2" max="2.0" bind:value={rSwitchNm} />
          </label>
          <label>
            <span>r_c (nm)</span>
            <input type="number" step="0.05" min="0.3" max="2.5" bind:value={rcNm} />
          </label>
          <label>
            <span>Verlet skin (nm)</span>
            <input type="number" step="0.02" min="0.05" max="0.6" bind:value={rSkinNm} />
          </label>
          <label>
            <span>Philox Seed</span>
            <input type="number" step="1" bind:value={prngSeedLo} />
          </label>
        </div>

        {#if paramValidationError}
          <div class="msg-err">{paramValidationError}</div>
        {/if}

        <button
          type="button"
          class="primary apply-btn"
          disabled={Boolean(paramValidationError) || loading || !bundle}
          onclick={() =>
            onApplyParams({
              dtPs: dtFs * 0.001,
              targetTempK,
              targetPressBar,
              rSwitchNm,
              rcNm,
              rSkinNm,
              thermostat,
              barostat,
              vdwModifier,
              prngSeedLo,
            })}
        >
          Apply &amp; Reload Engine
        </button>
      {:else if activeTab === 'ff'}
        <div class="sec-label">Interactive U(r) &amp; F(r) Cutoff Preview</div>
        <select bind:value={selectedPairIdx} style="width: 100%; margin-bottom: 8px;">
          {#each nonZeroPairs as p, idx}
            <option value={idx}>{p.label}</option>
          {/each}
        </select>

        <canvas bind:this={ffCanvas} class="ff-canvas" data-testid="ff-preview-canvas"></canvas>

        <div class="ff-controls">
          <label>
            <span>Modifier</span>
            <select bind:value={vdwModifier}>
              <option value="force_switch">Force-switch</option>
              <option value="potential_shift">Potential-shift</option>
              <option value="force_shift">Force-shift</option>
              <option value="none">Unmodified</option>
            </select>
          </label>
          <label>
            <span>r_switch = <strong class="tabular">{rSwitchNm.toFixed(2)} nm</strong></span>
            <input type="range" min="0.4" max={Math.max(0.45, rcNm - 0.05)} step="0.02" bind:value={rSwitchNm} />
          </label>
          <label>
            <span>r_c = <strong class="tabular">{rcNm.toFixed(2)} nm</strong></span>
            <input type="range" min="0.6" max="1.4" step="0.02" bind:value={rcNm} />
          </label>
        </div>
      {/if}
    </div>
  </aside>
{/if}

<style>
  .left-rail {
    width: 296px;
    flex-shrink: 0;
    background: var(--bg-panel);
    border-right: 1px solid var(--border-subtle);
    display: flex;
    flex-direction: column;
    overflow: hidden;
  }

  .rail-tabs {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 3px;
    padding: 6px;
    border-bottom: 1px solid var(--border-subtle);
    background: var(--bg-panel-elev);
  }

  .rail-tabs button {
    justify-content: center;
    padding: 4px 2px;
    font-size: 11px;
    border-color: transparent;
    background: transparent;
  }

  .rail-tabs button.active {
    background: rgba(86, 180, 233, 0.16);
    border-color: rgba(86, 180, 233, 0.55);
  }

  .rail-body {
    flex: 1 1 auto;
    overflow-y: auto;
    padding: 10px;
  }

  .sec-label {
    font-size: 10.5px;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--text-muted);
    font-weight: 600;
    margin-bottom: 7px;
  }

  .preset-list {
    display: flex;
    flex-direction: column;
    gap: 7px;
  }

  .preset-card {
    flex-direction: column;
    align-items: stretch;
    text-align: left;
    padding: 9px 10px;
    background: var(--bg-input);
    border: 1px solid var(--border-subtle);
    border-radius: 6px;
    gap: 3px;
  }

  .preset-card.selected {
    border-color: var(--accent-sky);
    background: rgba(86, 180, 233, 0.09);
  }

  .pc-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 6px;
  }

  .pc-title {
    font-weight: 600;
    font-size: 12.5px;
    color: var(--text-primary);
  }

  .pc-badge {
    font-size: 10px;
    padding: 1px 6px;
    border-radius: 999px;
    background: rgba(0, 158, 115, 0.18);
    color: #8ce5c9;
  }

  .pc-sub {
    font-size: 11px;
    color: var(--text-secondary);
  }

  .pc-atoms {
    font-size: 10.5px;
    color: var(--text-muted);
  }

  .drop-zone {
    border: 1px dashed var(--border-strong);
    border-radius: 7px;
    padding: 12px 10px;
    text-align: center;
    background: var(--bg-input);
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 5px;
  }

  .drop-zone.drag-over {
    border-color: var(--accent-sky);
    background: rgba(86, 180, 233, 0.1);
  }

  .dz-title {
    font-weight: 600;
    font-size: 11.5px;
  }

  .dz-sub {
    font-size: 10.5px;
    color: var(--text-muted);
  }

  .dz-btn {
    margin-top: 3px;
    padding: 4px 10px;
    border-radius: 5px;
    border: 1px solid var(--border-strong);
    background: var(--bg-panel-elev);
    cursor: pointer;
    font-size: 11.5px;
  }

  .group-card {
    background: var(--bg-input);
    border: 1px solid var(--border-subtle);
    border-radius: 6px;
    padding: 8px;
    display: flex;
    flex-direction: column;
    gap: 7px;
  }

  .gc-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 11.5px;
  }

  .badge-ok {
    color: #8ce5c9;
    font-size: 10.5px;
  }

  .res-list {
    display: flex;
    flex-direction: column;
    gap: 4px;
  }

  .res-row {
    justify-content: space-between;
    width: 100%;
    padding: 5px 8px;
    background: var(--bg-input);
  }

  .muted {
    color: var(--text-muted);
    font-size: 11px;
  }

  .param-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 7px;
  }

  .param-grid label {
    display: flex;
    flex-direction: column;
    gap: 3px;
    font-size: 11px;
    color: var(--text-secondary);
  }

  .param-grid input,
  .param-grid select {
    width: 100%;
  }

  .apply-btn {
    width: 100%;
    justify-content: center;
    margin-top: 10px;
    padding: 6px;
  }

  .ff-canvas {
    width: 266px;
    height: 210px;
    border-radius: 6px;
    border: 1px solid var(--border-subtle);
    display: block;
  }

  .ff-controls {
    display: flex;
    flex-direction: column;
    gap: 7px;
    margin-top: 8px;
  }

  .ff-controls label {
    display: flex;
    flex-direction: column;
    gap: 3px;
    font-size: 11px;
    color: var(--text-secondary);
  }

  .msg-ok {
    margin-top: 7px;
    font-size: 11px;
    color: #8ce5c9;
  }

  .msg-err {
    margin-top: 7px;
    font-size: 11px;
    color: #ff9c75;
  }

  .empty {
    color: var(--text-muted);
    padding: 12px 4px;
  }
</style>
