<script lang="ts">
  import { onDestroy, onMount } from 'svelte';
  import {
    encodeCheckpointVmdChk01,
    decodeCheckpointVmdChk01,
    initWasmIo,
  } from '@virialmd/wasm-io';
  import {
    analyzeThermodynamics,
    computeHBonds,
    computeMsd,
    computeRdf,
    computeRg,
    computeRmsdRmsf,
    computeSasa,
    fitMsdDiffusion,
    initWasmAnalysis,
    type HBondResult,
    type MsdResult,
    type RdfResult,
    type RgResult,
    type RmsdRmsfResult,
    type SasaResult,
    type ThermoSeriesSummary,
  } from '@virialmd/wasm-analysis';
  import type {
    CameraInputEvent,
    CameraSnapshot,
    PngExportOptions,
    RenderPerformanceStats,
    ViewportVisOptions,
  } from '@virialmd/renderer';
  import type {
    BarostatKind,
    CheckpointRawState,
    GpuDiagnosticsBundle,
    TelemetrySnapshot,
    ThermostatKind,
    TrajectoryFrameReadback,
    VdwModifierKind,
  } from '@virialmd/wgsl-physics';

  import TopCommandBar from './components/TopCommandBar.svelte';
  import ViewportHero from './components/ViewportHero.svelte';
  import LeftInspectorRail from './components/LeftInspectorRail.svelte';
  import BottomAnalysisDock, {
    type ThermoHistory,
    type TimelinePin,
  } from './components/BottomAnalysisDock.svelte';
  import AiCopilotDrawer from './components/AiCopilotDrawer.svelte';
  import CommandPalette, { type PaletteAction } from './components/CommandPalette.svelte';
  import GpuDiagnosticsDrawer from './components/GpuDiagnosticsDrawer.svelte';
  import CloudSyncModal from './components/CloudSyncModal.svelte';

  import { buildPresetBundle, parseUploadedBundle, type PresetId } from './lib/presets.ts';
  import { WakeLockController } from './lib/wake-lock.ts';
  import {
    buildCsvFromColumns,
    copyTextToClipboard,
    downloadBlob,
    downloadTextFile,
    formatGroSnapshot,
  } from './lib/export-utils.ts';
  import {
    requestAiInterpretation,
    type AiDeepLinkChip,
    type AiInterpretationResponse,
    type AiSummaryPayload,
  } from './lib/ai-local.ts';
  import type {
    SimLoadBundle,
    WorkerToWorkbenchMsg,
    WorkbenchToWorkerMsg,
  } from './lib/worker-protocol.ts';
  import {
    VirialCloudClient,
    VirialLocalStore,
    type AuthUser,
    type CloudSimulation,
  } from './persistence/index.ts';

  // Panel states (AI Copilot collapsed by default per Section 5!)
  let leftOpen = $state(true);
  let bottomOpen = $state(true);
  let rightOpen = $state(false);
  let paletteOpen = $state(false);
  let diagOpen = $state(false);
  let syncModalOpen = $state(false);

  // Worker & Canvas state
  let worker: Worker | null = null;
  let hostCanvas: HTMLCanvasElement | null = null;
  let workerReady = $state(false);
  let loading = $state(false);
  let playing = $state(false);
  let errorBanner = $state('');

  // Active system & telemetry
  let activeBundle = $state<SimLoadBundle | null>(null);
  let activePresetId = $state<string>('solvated_ala');
  let telemetry = $state<TelemetrySnapshot | null>(null);
  let diagnostics = $state<GpuDiagnosticsBundle | null>(null);
  let camera = $state<CameraSnapshot | null>(null);
  let fps = $state(0);
  let visOptions = $state<ViewportVisOptions>({
    representation: 'ball_and_stick',
    showPbcBox: true,
    solventOpacity: 1.0,
    theme: 'dark',
    highlightResidueId: null,
    atomScale: 1.0,
  });

  // Wake Lock & Local-First / Cloud Sync
  let wakeLockActive = $state(false);
  let wakeLockSupported = $state(false);
  let wakeController: WakeLockController | null = null;

  const localStore = new VirialLocalStore();
  const cloudClient = new VirialCloudClient('/api');
  let localSessionId = `local_${Date.now()}`;
  let localCheckpointsCount = $state(0);
  let syncMode = $state<'local' | 'cloud'>('local');
  let cloudUser = $state<AuthUser | null>(null);
  let activeCloudSim = $state<CloudSimulation | null>(null);
  let cloudSessionToken = $state<string | null>(null);
  let useCloudAiProxy = $state(false);
  let lastCopiedDiagnosticsJson = $state('');

  // Recorded trajectory frames & live thermodynamic history
  const MAX_THERMO_PTS = 1200;
  const MAX_FRAMES = 320;
  let thermoHistory = $state<ThermoHistory>({
    steps: [],
    timesPs: [],
    eTot: [],
    ePot: [],
    eKin: [],
    tempK: [],
    pressBar: [],
  });
  let frames: TrajectoryFrameReadback[] = [];
  let frameCount = $state(0);
  let frameTimesPs = $state<number[]>([]);
  let currentScrubFrame = $state<number | null>(null);
  let checkpointPins = $state<TimelinePin[]>([]);

  // WASM Analysis results
  let analysisBusy = $state(false);
  let thermoSummary = $state<ThermoSeriesSummary | null>(null);
  let tempSummary = $state<ThermoSeriesSummary | null>(null);
  let pressSummary = $state<ThermoSeriesSummary | null>(null);
  let rdfResult = $state<RdfResult | null>(null);
  let msdResult = $state<MsdResult | null>(null);
  let rmsdRmsfResult = $state<RmsdRmsfResult | null>(null);
  let rgResult = $state<RgResult | null>(null);
  let sasaResult = $state<SasaResult | null>(null);
  let hbondResult = $state<HBondResult | null>(null);

  // AI Copilot state
  let aiBusy = $state(false);
  let aiResponse = $state<AiInterpretationResponse | null>(null);
  let aiError = $state('');

  // WebM MediaRecorder
  let recordingWebm = $state(false);
  let mediaRecorder: MediaRecorder | null = null;
  let webmChunks: Blob[] = [];

  // Pending request-response map for Worker async RPCs
  let nextReqId = 1;
  const pendingReqs = new Map<number, { resolve: (v: unknown) => void; reject: (e: Error) => void }>();

  let residueNamesById = $derived.by(() => {
    const map: Record<number, string> = {};
    if (activeBundle) {
      for (const r of activeBundle.soluteResidues) {
        map[r.resId] = r.resName;
      }
    }
    return map;
  });

  let highlightedResidueLabel = $derived.by(() => {
    const rid = visOptions.highlightResidueId;
    if (rid === null) return null;
    const rName = residueNamesById[rid] ?? 'RES';
    return `${rName}-${rid}`;
  });

  let scrubLabel = $derived.by(() => {
    if (currentScrubFrame === null) return null;
    const t = frameTimesPs[currentScrubFrame] ?? 0;
    return `Frame ${currentScrubFrame} (${t.toFixed(3)} ps)`;
  });

  let syncLabel = $derived.by(() => {
    if (syncMode === 'cloud' && activeCloudSim) {
      return `Synced @ step ${Math.max(0, activeCloudSim.latest_step)}`;
    }
    return 'Local Only';
  });

  let allPins = $derived.by(() => {
    const pins: TimelinePin[] = [...checkpointPins];
    if (thermoSummary && frameTimesPs.length > 0) {
      for (const a of thermoSummary.anomalies.slice(0, 4)) {
        const fIdx = findNearestFrameIdx(a.time_ps);
        pins.push({
          frameIdx: fIdx,
          timePs: a.time_ps,
          kind: 'anomaly',
          label: `Energy excursion (${a.z_score.toFixed(1)}σ) at ${a.time_ps.toFixed(2)} ps`,
        });
      }
    }
    return pins;
  });

  function findNearestFrameIdx(timePs: number): number {
    if (frameTimesPs.length === 0) return 0;
    let best = 0;
    let bestDiff = Infinity;
    for (let i = 0; i < frameTimesPs.length; i++) {
      const d = Math.abs(frameTimesPs[i]! - timePs);
      if (d < bestDiff) {
        bestDiff = d;
        best = i;
      }
    }
    return best;
  }

  // Update browser tab title with live simulation progress (`[XX.X ps] VirialMD`)
  $effect(() => {
    if (typeof document === 'undefined') return;
    if (telemetry) {
      document.title = `[${telemetry.timePs.toFixed(2)} ps] VirialMD`;
    } else {
      document.title = 'VirialMD — WebGPU Molecular Dynamics';
    }
  });

  // Sync Wake Lock with simulation playback state
  $effect(() => {
    void wakeController?.setDesired(playing);
  });

  function postWorker(msg: WorkbenchToWorkerMsg, transfer?: Transferable[]) {
    if (!worker) return;
    if (transfer && transfer.length > 0) {
      worker.postMessage(msg, transfer);
    } else {
      worker.postMessage(msg);
    }
  }

  function rpcWorker<T>(build: (reqId: number) => WorkbenchToWorkerMsg, transfer?: Transferable[]): Promise<T> {
    const reqId = nextReqId++;
    return new Promise<T>((resolve, reject) => {
      pendingReqs.set(reqId, {
        resolve: resolve as (v: unknown) => void,
        reject,
      });
      postWorker(build(reqId), transfer);
    });
  }

  function pushTelemetrySample(snap: TelemetrySnapshot) {
    telemetry = snap;
    const h = thermoHistory;
    // Append cleanly without reallocating huge arrays unnecessarily
    const nextSteps = [...h.steps, snap.step];
    const nextTimes = [...h.timesPs, snap.timePs];
    const nextEtot = [...h.eTot, snap.eTotKjMol];
    const nextEpot = [...h.ePot, snap.ePotKjMol];
    const nextEkin = [...h.eKin, snap.eKinKjMol];
    const nextTemp = [...h.tempK, snap.temperatureK];
    const nextPress = [...h.pressBar, snap.pressureBar];
    if (nextSteps.length > MAX_THERMO_PTS) {
      nextSteps.shift();
      nextTimes.shift();
      nextEtot.shift();
      nextEpot.shift();
      nextEkin.shift();
      nextTemp.shift();
      nextPress.shift();
    }
    thermoHistory = {
      steps: nextSteps,
      timesPs: nextTimes,
      eTot: nextEtot,
      ePot: nextEpot,
      eKin: nextEkin,
      tempK: nextTemp,
      pressBar: nextPress,
    };
  }

  function appendCapturedFrame(frame: TrajectoryFrameReadback) {
    frames.push(frame);
    if (frames.length > MAX_FRAMES) {
      frames.shift();
    }
    frameCount = frames.length;
    frameTimesPs = frames.map((f) => f.timePs);
  }

  function handleWorkerMessage(ev: MessageEvent<WorkerToWorkbenchMsg>) {
    const msg = ev.data;
    switch (msg.type) {
      case 'READY': {
        diagnostics = msg.diagnostics;
        camera = msg.camera;
        workerReady = true;
        // Load initial preset (respecting URL `?preset=...` for quick launch or 10k benchmark)
        const params = new URLSearchParams(window.location.search);
        const urlPreset = (params.get('preset') as PresetId | null) ?? 'solvated_ala';
        const autoPlay = params.get('autostart') === '1';
        if (params.get('cloudAi') === '1') {
          useCloudAiProxy = true;
        }
        void loadPreset(urlPreset, autoPlay);
        break;
      }

      case 'SYSTEM_LOADED': {
        loading = false;
        playing = false;
        camera = msg.camera;
        visOptions = msg.visOptions;
        thermoHistory = { steps: [], timesPs: [], eTot: [], ePot: [], eKin: [], tempK: [], pressBar: [] };
        frames = [];
        checkpointPins = [];
        currentScrubFrame = null;
        thermoSummary = null;
        tempSummary = null;
        pressSummary = null;
        rdfResult = null;
        msdResult = null;
        rmsdRmsfResult = null;
        rgResult = null;
        sasaResult = null;
        hbondResult = null;
        aiResponse = null;

        pushTelemetrySample(msg.telemetry);
        appendCapturedFrame(msg.initialFrame);
        void refreshDiagnosticsSilent();
        break;
      }

      case 'TELEMETRY': {
        pushTelemetrySample(msg.snapshot);
        if (msg.renderStats.fps > 0) {
          fps = msg.renderStats.fps;
        }
        if (msg.capturedFrame) {
          appendCapturedFrame(msg.capturedFrame);
        }
        break;
      }

      case 'CAMERA_UPDATED': {
        camera = msg.camera;
        break;
      }

      case 'DIAGNOSTICS': {
        diagnostics = msg.bundle;
        pendingReqs.get(msg.requestId)?.resolve(msg.bundle);
        pendingReqs.delete(msg.requestId);
        break;
      }

      case 'RENDER_STATS': {
        fps = msg.stats.fps;
        pendingReqs.get(msg.requestId)?.resolve(msg.stats);
        pendingReqs.delete(msg.requestId);
        break;
      }

      case 'PNG_EXPORTED': {
        pendingReqs.get(msg.requestId)?.resolve(msg.pngBuffer);
        pendingReqs.delete(msg.requestId);
        break;
      }

      case 'CHECKPOINT_RAW_READY': {
        pendingReqs.get(msg.requestId)?.resolve({ raw: msg.raw, telemetry: msg.telemetry });
        pendingReqs.delete(msg.requestId);
        break;
      }

      case 'CHECKPOINT_RESTORED': {
        pushTelemetrySample(msg.telemetry);
        pendingReqs.get(msg.requestId)?.resolve(msg.telemetry);
        pendingReqs.delete(msg.requestId);
        break;
      }

      case 'TRAJECTORY_FRAME_READY': {
        pendingReqs.get(msg.requestId)?.resolve(msg.frame);
        pendingReqs.delete(msg.requestId);
        break;
      }

      case 'WATCHDOG_ALERT': {
        errorBanner = msg.message;
        void refreshDiagnosticsSilent();
        break;
      }

      case 'DEVICE_LOST': {
        playing = false;
        errorBanner = `WebGPU device lost (${msg.reason}). Reload or restore latest local checkpoint.`;
        break;
      }

      case 'ERROR': {
        loading = false;
        playing = false;
        errorBanner = `${msg.code}: ${msg.message}`;
        break;
      }
    }
  }

  async function refreshDiagnosticsSilent(): Promise<GpuDiagnosticsBundle | null> {
    if (!workerReady) return diagnostics;
    try {
      const b = await rpcWorker<GpuDiagnosticsBundle>((requestId) => ({
        type: 'REQUEST_DIAGNOSTICS',
        requestId,
      }));
      diagnostics = b;
      return b;
    } catch {
      return diagnostics;
    }
  }

  function handleCanvasReady(canvas: HTMLCanvasElement, rect: DOMRect) {
    hostCanvas = canvas;
    const offscreen = canvas.transferControlToOffscreen();
    worker = new Worker(new URL('./worker/sim-worker.ts', import.meta.url), { type: 'module' });
    worker.onmessage = handleWorkerMessage;
    worker.onerror = (ev) => {
      errorBanner = `Worker error: ${ev.message}`;
    };

    const params = new URLSearchParams(window.location.search);
    const preferFallback = params.get('fallback') === '1';
    postWorker(
      {
        type: 'INIT',
        canvas: offscreen,
        width: Math.max(320, rect.width),
        height: Math.max(240, rect.height),
        dpr: window.devicePixelRatio || 1,
        preferFallback,
      },
      [offscreen],
    );
  }

  async function loadSystemBundle(bundle: SimLoadBundle, autoPlay = false) {
    if (!workerReady) return;
    loading = true;
    errorBanner = '';
    activeBundle = bundle;
    activePresetId = bundle.id;
    localSessionId = `local_${bundle.id}_${Date.now()}`;

    const is10k = bundle.payload.nAtoms >= 5000;
    postWorker({
      type: 'LOAD_SYSTEM',
      payload: bundle.payload,
      visualMeta: bundle.visualMeta,
      recordStrideSteps: is10k ? 500 : 12,
      disableTrajectoryCapture: is10k,
    });

    // Save local-first session metadata to IndexedDB (zero cloud calls)
    try {
      await localStore.saveSession({
        id: localSessionId,
        name: bundle.name,
        source: bundle.id,
        config_json: JSON.stringify({
          nAtoms: bundle.payload.nAtoms,
          dtPs: bundle.payload.dtPs,
          ensemble: bundle.ensembleLabel,
        }),
        latest_step: 0,
        sync_mode: syncMode,
        updated_at: Date.now(),
      });
    } catch {
      // Ignore IDB errors in restricted contexts
    }

    if (autoPlay) {
      // Wait for SYSTEM_LOADED then begin playing
      const waitLoad = setInterval(() => {
        if (!loading && telemetry) {
          clearInterval(waitLoad);
          setPlaying(true);
        }
      }, 30);
    }
  }

  async function loadPreset(id: PresetId, autoPlay = false) {
    try {
      loading = true;
      errorBanner = '';
      const bundle = await buildPresetBundle(id);
      await loadSystemBundle(bundle, autoPlay);
    } catch (e) {
      loading = false;
      errorBanner = e instanceof Error ? e.message : String(e);
    }
  }

  async function handleUploadFiles(files: Record<string, string>) {
    const bundle = await parseUploadedBundle(files);
    await loadSystemBundle(bundle, false);
  }

  function handleApplyParams(p: {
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
  }) {
    if (!activeBundle) return;
    const updated: SimLoadBundle = {
      ...activeBundle,
      ensembleLabel:
        p.barostat !== 'none'
          ? `NPT (${p.barostat})`
          : p.thermostat !== 'none'
            ? `NVT (${p.thermostat})`
            : 'NVE',
      payload: {
        ...activeBundle.payload,
        dtPs: p.dtPs,
        targetTempK: p.targetTempK,
        genTempK: p.targetTempK,
        targetPressBar: p.targetPressBar,
        rSwitchNm: p.rSwitchNm,
        rcNm: p.rcNm,
        rSkinNm: p.rSkinNm,
        thermostat: p.thermostat,
        barostat: p.barostat,
        vdwModifier: p.vdwModifier,
        prngSeed: [p.prngSeedLo >>> 0, activeBundle.payload.prngSeed?.[1] ?? 0x4c4d4431],
      },
    };
    void loadSystemBundle(updated, false);
  }

  function setPlaying(next: boolean) {
    if (next) {
      currentScrubFrame = null;
      playing = true;
      postWorker({ type: 'PLAY' });
    } else {
      playing = false;
      postWorker({ type: 'PAUSE' });
    }
  }

  function handleUpdateVis(patch: Partial<ViewportVisOptions>) {
    visOptions = { ...visOptions, ...patch };
    postWorker({ type: 'SET_VIS_OPTIONS', options: patch });
  }

  function handleCameraEvent(event: CameraInputEvent) {
    if (event.kind === 'focus_residue') {
      visOptions = { ...visOptions, highlightResidueId: event.residueId };
    }
    postWorker({ type: 'CAMERA_EVENT', event });
  }

  function handleHighlightResidue(resId: number | null) {
    visOptions = { ...visOptions, highlightResidueId: resId };
    if (resId !== null) {
      postWorker({ type: 'CAMERA_EVENT', event: { kind: 'focus_residue', residueId: resId } });
    } else {
      postWorker({ type: 'SET_VIS_OPTIONS', options: { highlightResidueId: null } });
    }
  }

  function handleScrubFrame(frameIdx: number) {
    if (frames.length === 0) return;
    const clamped = Math.max(0, Math.min(frames.length - 1, Math.round(frameIdx)));
    const f = frames[clamped];
    if (!f) return;
    playing = false;
    currentScrubFrame = clamped;
    // Send copy so retained trajectory frame stays intact for analysis
    const posCopy = new Float32Array(f.positionsNm);
    const boxCopy = new Float32Array(f.boxH9);
    postWorker({ type: 'SCRUB_FRAME', positionsNm: posCopy, boxH9: boxCopy }, [
      posCopy.buffer,
      boxCopy.buffer,
    ]);
  }

  function handleReturnToLive() {
    currentScrubFrame = null;
    postWorker({ type: 'EXIT_SCRUB' });
  }

  async function runWasmAnalysisSuite() {
    if (!activeBundle || frames.length < 2) return;
    analysisBusy = true;
    errorBanner = '';
    try {
      await initWasmAnalysis();
      const nFrames = frames.length;
      const nAtoms = activeBundle.payload.nAtoms;

      // Thermodynamics Flyvbjerg-Petersen + MSER Equilibration Exclusion
      if (thermoHistory.timesPs.length >= 4) {
        const tArr = Float64Array.from(thermoHistory.timesPs);
        thermoSummary = analyzeThermodynamics(tArr, Float64Array.from(thermoHistory.eTot), 3.0);
        tempSummary = analyzeThermodynamics(tArr, Float64Array.from(thermoHistory.tempK), 3.0);
        pressSummary = analyzeThermodynamics(tArr, Float64Array.from(thermoHistory.pressBar), 3.0);
      }

      // Pack recorded frames into contiguous Float64Arrays for Rust/WASM
      const posAll = new Float64Array(nFrames * nAtoms * 3);
      const boxAll = new Float64Array(nFrames * 9);
      const imgAll = new Int32Array(nFrames * nAtoms * 3);
      for (let f = 0; f < nFrames; f++) {
        const fr = frames[f]!;
        const pOff = f * nAtoms * 3;
        for (let k = 0; k < nAtoms * 3; k++) {
          posAll[pOff + k] = fr.positionsNm[k]!;
          imgAll[pOff + k] = fr.imageFlags[k]!;
        }
        for (let k = 0; k < 9; k++) {
          boxAll[f * 9 + k] = fr.boxH9[k]!;
        }
      }

      const dtFramePs = Math.max(
        1e-4,
        nFrames > 1
          ? (frames[nFrames - 1]!.timePs - frames[0]!.timePs) / (nFrames - 1)
          : activeBundle.payload.dtPs,
      );

      const rdfSel = Uint32Array.from(activeBundle.rdfMsdIndices.slice(0, 256));
      const minBox = Math.min(
        activeBundle.payload.boxLengthsNm[0],
        activeBundle.payload.boxLengthsNm[1],
        activeBundle.payload.boxLengthsNm[2],
      );
      rdfResult = computeRdf({
        nFrames,
        nAtoms,
        positionsNm: posAll,
        boxesH9: boxAll,
        selA: rdfSel,
        selB: rdfSel,
        rMinNm: 0.0,
        rMaxNm: Math.min(1.0, minBox * 0.48),
        nBins: 60,
        excludeSelf: true,
      });

      msdResult = computeMsd({
        nFrames,
        nAtoms,
        positionsNm: posAll,
        boxesH9: boxAll,
        imageFlags: imgAll,
        selIndices: rdfSel,
        dtFramePs,
      });

      const solSel = Uint32Array.from(activeBundle.soluteIndices);
      const resIdsForSel = Int32Array.from(
        activeBundle.soluteIndices.map((idx) => activeBundle!.visualMeta.resIds[idx] ?? 1),
      );
      rmsdRmsfResult = computeRmsdRmsf({
        nFrames,
        nAtoms,
        positionsNm: posAll,
        boxesH9: boxAll,
        imageFlags: imgAll,
        selIndices: solSel,
        refFrame: 0,
        resIdsForSel,
      });

      rgResult = computeRg({
        nFrames,
        nAtoms,
        positionsNm: posAll,
        boxesH9: boxAll,
        imageFlags: imgAll,
        massesAmu: activeBundle.payload.massesAmu,
        selIndices: solSel,
      });

      // Evaluate Shrake-Rupley SASA on solute (use 512 points interactively for instant UI response)
      const sasaSel = Uint32Array.from(activeBundle.soluteIndices.slice(0, 64));
      sasaResult = computeSasa({
        nFrames: Math.min(nFrames, 32),
        nAtoms,
        positionsNm: posAll.subarray(0, Math.min(nFrames, 32) * nAtoms * 3),
        boxesH9: boxAll.subarray(0, Math.min(nFrames, 32) * 9),
        vdwRadiiNm: Float64Array.from(activeBundle.vdwRadiiNm),
        selIndices: sasaSel,
        probeRadiusNm: 0.14,
        nSpherePoints: 512,
      });

      if (activeBundle.donorHPairs.length >= 2 && activeBundle.acceptors.length >= 1) {
        hbondResult = computeHBonds({
          nFrames,
          nAtoms,
          positionsNm: posAll,
          boxesH9: boxAll,
          donorHPairs: Uint32Array.from(activeBundle.donorHPairs),
          acceptors: Uint32Array.from(activeBundle.acceptors),
          daCutoffNm: 0.3,
          dhaAngleDeg: 150.0,
        });
      } else {
        hbondResult = null;
      }
    } catch (e) {
      errorBanner = `Analysis error: ${e instanceof Error ? e.message : String(e)}`;
    } finally {
      analysisBusy = false;
    }
  }

  function handleUpdateMsdFitWindow(fitMinPs: number, fitMaxPs: number) {
    if (!msdResult) return;
    try {
      const nextFit = fitMsdDiffusion(
        Float64Array.from(msdResult.lag_times_ps),
        Float64Array.from(msdResult.msd_nm2),
        fitMinPs,
        fitMaxPs,
      );
      msdResult = { ...msdResult, fit: nextFit };
    } catch {
      // Ignore degenerate window while dragging
    }
  }

  async function handleRunAiInterpret() {
    if (!activeBundle || !telemetry) return;
    aiBusy = true;
    aiError = '';
    try {
      if (!rmsdRmsfResult && frames.length >= 2) {
        await runWasmAnalysisSuite();
      }
      const summary: AiSummaryPayload = {
        systemName: activeBundle.name,
        nAtoms: activeBundle.payload.nAtoms,
        ensemble: activeBundle.ensembleLabel,
        totalSteps: telemetry.step,
        elapsedPs: telemetry.timePs,
        dtPs: activeBundle.payload.dtPs,
        nsPerDay: telemetry.nsPerDay,
        thermo: thermoSummary
          ? {
              tempMeanK: tempSummary?.equilibration.prod_mean ?? telemetry.temperatureK,
              tempSeK: tempSummary?.equilibration.prod_fp.recommended_se ?? 0,
              pressMeanBar: pressSummary?.equilibration.prod_mean ?? telemetry.pressureBar,
              pressSeBar: pressSummary?.equilibration.prod_fp.recommended_se ?? 0,
              eTotMeanKjMol: thermoSummary.equilibration.prod_mean,
              eTotSeKjMol: thermoSummary.equilibration.prod_fp.recommended_se,
              secularDriftRel: thermoSummary.prod_secular_drift_rel,
              eqIndex: findNearestFrameIdx(thermoSummary.equilibration.eq_time_ps),
              eqTimePs: thermoSummary.equilibration.eq_time_ps,
              eqFraction: thermoSummary.equilibration.eq_fraction,
              statInefficiencyG: thermoSummary.equilibration.stat_inefficiency_g,
            }
          : {
              tempMeanK: telemetry.temperatureK,
              tempSeK: 0,
              pressMeanBar: telemetry.pressureBar,
              pressSeBar: 0,
              eTotMeanKjMol: telemetry.eTotKjMol,
              eTotSeKjMol: 0,
              secularDriftRel: 0,
              eqIndex: 0,
              eqTimePs: 0,
              eqFraction: 0,
            },
        msd: msdResult
          ? {
              diffusionNm2Ps: msdResult.fit.diffusion_nm2_per_ps,
              diffusion1e5Cm2S: msdResult.fit.diffusion_1e5_cm2_per_s,
              rSquared: msdResult.fit.r_squared,
              fitMinPs: msdResult.fit.fit_min_ps,
              fitMaxPs: msdResult.fit.fit_max_ps,
            }
          : undefined,
        rmsdRmsf: rmsdRmsfResult
          ? (() => {
              const vals = rmsdRmsfResult.rmsd_nm;
              let maxVal = 0;
              let maxIdx = 0;
              for (let i = 0; i < vals.length; i++) {
                if (vals[i]! >= maxVal) {
                  maxVal = vals[i]!;
                  maxIdx = i;
                }
              }
              const sortedRes = [...rmsdRmsfResult.residue_rmsf].sort(
                (a, b) => b.mean_rmsf_nm - a.mean_rmsf_nm,
              );
              return {
                rmsdMeanNm: vals.reduce((a, b) => a + b, 0) / Math.max(1, vals.length),
                rmsdMaxNm: maxVal,
                rmsdMaxFrameIndex: maxIdx,
                rmsdMaxTimePs: frameTimesPs[maxIdx] ?? 0,
                topResidues: sortedRes.slice(0, 3).map((r) => ({
                  resId: r.res_id,
                  resName: residueNamesById[r.res_id] ?? 'RES',
                  meanRmsfNm: r.mean_rmsf_nm,
                  maxRmsfNm: r.max_rmsf_nm,
                })),
              };
            })()
          : undefined,
        rg: rgResult ? { meanNm: rgResult.mean_rg_nm, stdNm: rgResult.std_rg_nm } : undefined,
        sasa: sasaResult ? { meanNm2: sasaResult.mean_total_sasa_nm2 } : undefined,
        hbonds: hbondResult
          ? { meanCount: hbondResult.mean_count, stdCount: hbondResult.std_count }
          : undefined,
        anomalies: thermoSummary
          ? thermoSummary.anomalies.slice(0, 4).map((a) => ({
              metric: 'E_tot',
              frameIndex: findNearestFrameIdx(a.time_ps),
              timePs: a.time_ps,
              value: a.value,
              zScore: a.z_score,
            }))
          : [],
        watchdog: {
          cellOverflow: telemetry.watchdog.cellOverflow,
          nlistOverflow: telemetry.watchdog.nlistOverflow,
          pmeFixedOverflow: telemetry.watchdog.pmeFixedOverflow,
          constraintNonconv: telemetry.watchdog.constraintNonconv,
          nanInfDetected: telemetry.watchdog.nanInfDetected,
        },
      };

      aiResponse = await requestAiInterpretation(summary, useCloudAiProxy || syncMode === 'cloud');
    } catch (e) {
      aiError = e instanceof Error ? e.message : String(e);
    } finally {
      aiBusy = false;
    }
  }

  function handleAiChipClick(chip: AiDeepLinkChip) {
    if (chip.kind === 'frame') {
      const target =
        chip.frameIndex !== undefined
          ? chip.frameIndex
          : chip.timePs !== undefined
            ? findNearestFrameIdx(chip.timePs)
            : 0;
      handleScrubFrame(target);
    } else if (chip.kind === 'residue' && chip.residueId !== undefined) {
      handleHighlightResidue(chip.residueId);
    }
  }

  async function handleExportPng(opts: { scale4k: boolean; transparent: boolean; showScaleBar: boolean }) {
    const pngOpts: PngExportOptions = {
      width: opts.scale4k ? 3840 : 1920,
      height: opts.scale4k ? 2160 : 1080,
      transparent: opts.transparent,
      showScaleBar: opts.showScaleBar,
      theme: visOptions.theme,
    };
    const buf = await rpcWorker<ArrayBuffer>((requestId) => ({
      type: 'EXPORT_PNG',
      requestId,
      options: pngOpts,
    }));
    const blob = new Blob([buf], { type: 'image/png' });
    downloadBlob(`virialmd_${activePresetId}_step${telemetry?.step ?? 0}.png`, blob);
  }

  function handleToggleWebm() {
    if (recordingWebm) {
      mediaRecorder?.stop();
      recordingWebm = false;
      return;
    }
    if (!hostCanvas || typeof hostCanvas.captureStream !== 'function' || typeof MediaRecorder === 'undefined') {
      errorBanner = 'WebM MediaRecorder capture is unavailable in this browser.';
      return;
    }
    webmChunks = [];
    const stream = hostCanvas.captureStream(30);
    const mime = MediaRecorder.isTypeSupported('video/webm;codecs=vp9')
      ? 'video/webm;codecs=vp9'
      : 'video/webm';
    mediaRecorder = new MediaRecorder(stream, { mimeType: mime });
    mediaRecorder.ondataavailable = (ev) => {
      if (ev.data.size > 0) webmChunks.push(ev.data);
    };
    mediaRecorder.onstop = () => {
      const blob = new Blob(webmChunks, { type: 'video/webm' });
      downloadBlob(`virialmd_${activePresetId}.webm`, blob);
    };
    mediaRecorder.start(250);
    recordingWebm = true;
  }

  async function handleSaveLocalCheckpoint() {
    await initWasmIo();
    const { raw, telemetry: snap } = await rpcWorker<{
      raw: CheckpointRawState;
      telemetry: TelemetrySnapshot;
    }>((requestId) => ({ type: 'CAPTURE_CHECKPOINT_RAW', requestId }));
    const enc = encodeCheckpointVmdChk01(raw);
    await localStore.saveCheckpoint({
      sessionId: localSessionId,
      step: snap.step,
      sha256: enc.sha256Hex,
      bytes: enc.bytes,
    });
    const list = await localStore.listCheckpoints(localSessionId);
    localCheckpointsCount = list.length;
    checkpointPins = [
      ...checkpointPins,
      {
        frameIdx: Math.max(0, frames.length - 1),
        timePs: snap.timePs,
        kind: 'checkpoint',
        label: `Local VMDCHK01 checkpoint @ step ${snap.step}`,
      },
    ];
  }

  async function handleCloudSyncNow() {
    if (!cloudUser || !activeBundle) return;
    await initWasmIo();
    if (!activeCloudSim || !cloudSessionToken) {
      const created = await cloudClient.createSimulation({
        name: activeBundle.name,
        configJson: JSON.stringify({ preset: activeBundle.id, nAtoms: activeBundle.payload.nAtoms }),
      });
      activeCloudSim = created.simulation;
      cloudSessionToken = created.session_token;
    }
    const { raw, telemetry: snap } = await rpcWorker<{
      raw: CheckpointRawState;
      telemetry: TelemetrySnapshot;
    }>((requestId) => ({ type: 'CAPTURE_CHECKPOINT_RAW', requestId }));
    const enc = encodeCheckpointVmdChk01(raw);
    const up = await cloudClient.uploadCheckpoint({
      simId: activeCloudSim.id,
      sessionToken: cloudSessionToken,
      step: snap.step,
      sha256: enc.sha256Hex,
      bytes: enc.bytes,
    });
    activeCloudSim = { ...activeCloudSim, latest_step: up.latestStep };
    syncMode = 'cloud';
  }

  async function handleTakeOverSession(simId: string) {
    await initWasmIo();
    const lock = await cloudClient.acquireLock(simId);
    cloudSessionToken = lock.session_token;
    const { simulation } = await cloudClient.getSimulation(simId);
    activeCloudSim = simulation;
    syncMode = 'cloud';
    if (lock.latest_step >= 0) {
      const dl = await cloudClient.downloadCheckpoint(simId, 'latest');
      const dec = decodeCheckpointVmdChk01(dl.bytes);
      await rpcWorker((requestId) => ({
        type: 'RESTORE_CHECKPOINT_RAW',
        requestId,
        raw: dec.raw,
      }));
    }
  }

  function handleExportCsv(tab: string) {
    if (tab === 'rdf' && rdfResult) {
      const csv = buildCsvFromColumns(
        ['r_nm', 'g_r', 'coord_number'],
        [rdfResult.bin_centers_nm, rdfResult.g_r, rdfResult.coord_number],
      );
      downloadTextFile(`virialmd_rdf_${activePresetId}.csv`, csv, 'text/csv');
    } else if (tab === 'msd' && msdResult) {
      const csv = buildCsvFromColumns(
        ['lag_ps', 'msd_nm2', 'msd_x_nm2', 'msd_y_nm2', 'msd_z_nm2'],
        [
          msdResult.lag_times_ps,
          msdResult.msd_nm2,
          msdResult.msd_x_nm2,
          msdResult.msd_y_nm2,
          msdResult.msd_z_nm2,
        ],
      );
      downloadTextFile(`virialmd_msd_${activePresetId}.csv`, csv, 'text/csv');
    } else if (tab === 'rmsd' && rmsdRmsfResult) {
      const csv = buildCsvFromColumns(
        ['frame', 'rmsd_nm'],
        [rmsdRmsfResult.rmsd_nm.map((_, i) => i), rmsdRmsfResult.rmsd_nm],
      );
      downloadTextFile(`virialmd_rmsd_${activePresetId}.csv`, csv, 'text/csv');
    } else {
      const csv = buildCsvFromColumns(
        ['step', 'time_ps', 'e_tot_kj_mol', 'e_pot_kj_mol', 'e_kin_kj_mol', 'temp_k', 'press_bar'],
        [
          thermoHistory.steps,
          thermoHistory.timesPs,
          thermoHistory.eTot,
          thermoHistory.ePot,
          thermoHistory.eKin,
          thermoHistory.tempK,
          thermoHistory.pressBar,
        ],
      );
      downloadTextFile(`virialmd_thermo_${activePresetId}.csv`, csv, 'text/csv');
    }
  }

  function handleExportJson() {
    const payload = {
      system: activeBundle?.name ?? '',
      step: telemetry?.step ?? 0,
      timePs: telemetry?.timePs ?? 0,
      thermoSummary,
      rdf: rdfResult,
      msd: msdResult,
      rmsdRmsf: rmsdRmsfResult,
      rg: rgResult,
      sasa: sasaResult,
      hbonds: hbondResult,
    };
    downloadTextFile(
      `virialmd_analysis_${activePresetId}.json`,
      JSON.stringify(payload, null, 2),
      'application/json',
    );
  }

  function handleDownloadGro() {
    if (!activeBundle) return;
    const f =
      currentScrubFrame !== null
        ? frames[currentScrubFrame]
        : frames[frames.length - 1];
    if (!f) return;
    const gro = formatGroSnapshot({
      title: `${activeBundle.name} t=${f.timePs.toFixed(3)} ps`,
      resIds: activeBundle.visualMeta.resIds,
      resNames: activeBundle.visualMeta.resNames,
      atomNames: activeBundle.visualMeta.atomNames,
      positionsNm: f.positionsNm,
      boxH9: f.boxH9,
    });
    downloadTextFile(`virialmd_${activePresetId}_step${f.step}.gro`, gro);
  }

  async function handleOpenDiagnostics() {
    await refreshDiagnosticsSilent();
    diagOpen = true;
  }

  let paletteActions = $derived<PaletteAction[]>([
    {
      id: 'toggle-solvent',
      label: visOptions.solventOpacity <= 0.01 ? 'Show solvent' : 'Hide solvent',
      category: 'Viewport',
      run: () => handleUpdateVis({ solventOpacity: visOptions.solventOpacity > 0.01 ? 0.0 : 1.0 }),
    },
    {
      id: 'center-solute',
      label: 'Center on solute',
      category: 'Camera',
      run: () => handleCameraEvent({ kind: 'center_solute' }),
    },
    {
      id: 'fit-box',
      label: 'Fit PBC box to viewport',
      category: 'Camera',
      run: () => handleCameraEvent({ kind: 'fit_box' }),
    },
    {
      id: 'toggle-pub-mode',
      label: 'Toggle Publication Mode (White / Dark Lab)',
      category: 'Viewport',
      run: () => handleUpdateVis({ theme: visOptions.theme === 'dark' ? 'publication' : 'dark' }),
    },
    {
      id: 'export-4k-png',
      label: 'Export 4K PNG with scale bar',
      category: 'Export',
      run: () => void handleExportPng({ scale4k: true, transparent: false, showScaleBar: true }),
    },
    {
      id: 'checkpoint-now',
      label: 'Checkpoint now (Local IndexedDB VMDCHK01)',
      category: 'Storage',
      run: () => void handleSaveLocalCheckpoint(),
    },
    {
      id: 'copy-gpu-diag',
      label: 'Copy GPU Diagnostics JSON',
      category: 'Diagnostics',
      run: async () => {
        const b = await refreshDiagnosticsSilent();
        if (b) {
          const txt = JSON.stringify(b, null, 2);
          await copyTextToClipboard(txt);
          lastCopiedDiagnosticsJson = txt;
        }
      },
    },
    {
      id: 'download-gro',
      label: 'Download current structure (.gro)',
      category: 'Export',
      run: handleDownloadGro,
    },
    {
      id: 'export-csv',
      label: 'Export Analysis CSV',
      category: 'Export',
      run: () => handleExportCsv('thermo'),
    },
    {
      id: 'toggle-ai',
      label: rightOpen ? 'Close AI Copilot Drawer' : 'Open AI Copilot Drawer',
      category: 'AI',
      run: () => (rightOpen = !rightOpen),
    },
    {
      id: 'preset-argon',
      label: 'Load Preset: Liquid Argon NVE',
      category: 'Preset',
      run: () => void loadPreset('argon_nve', false),
    },
    {
      id: 'preset-water',
      label: 'Load Preset: Rigid SPC/E Water NPT',
      category: 'Preset',
      run: () => void loadPreset('spce_water_npt', false),
    },
    {
      id: 'preset-ala',
      label: 'Load Preset: Solvated Alanine Dipeptide',
      category: 'Preset',
      run: () => void loadPreset('solvated_ala', false),
    },
    {
      id: 'preset-argon-10k',
      label: 'Load Benchmark: 10,000-Atom Liquid Argon',
      category: 'Benchmark',
      run: () => void loadPreset('argon_10k', false),
    },
  ]);

  onMount(() => {
    wakeController = new WakeLockController((active, supported) => {
      wakeLockActive = active;
      wakeLockSupported = supported;
    });
    wakeLockSupported = wakeController.isSupported;

    const onKeyDown = (ev: KeyboardEvent) => {
      if ((ev.metaKey || ev.ctrlKey) && ev.key.toLowerCase() === 'k') {
        ev.preventDefault();
        paletteOpen = !paletteOpen;
      } else if (
        ev.code === 'Space' &&
        !paletteOpen &&
        !(ev.target instanceof HTMLInputElement || ev.target instanceof HTMLTextAreaElement || ev.target instanceof HTMLSelectElement)
      ) {
        ev.preventDefault();
        setPlaying(!playing);
      }
    };
    const onVisChange = () => {
      postWorker({ type: 'SET_TAB_VISIBLE', visible: document.visibilityState === 'visible' });
    };
    window.addEventListener('keydown', onKeyDown);
    document.addEventListener('visibilitychange', onVisChange);

    // Expose clean read-only inspection & benchmark hooks for Playwright E2E gates
    (window as unknown as Record<string, unknown>).__VIRIALMD__ = {
      getState: () => ({
        workerReady,
        loading,
        playing,
        activePresetId,
        nAtoms: activeBundle?.payload.nAtoms ?? 0,
        step: telemetry?.step ?? 0,
        timePs: telemetry?.timePs ?? 0,
        nsPerDay: telemetry?.nsPerDay ?? 0,
        fps,
        frameCount,
        currentScrubFrame,
        highlightedResidueId: visOptions.highlightResidueId,
        visOptions,
        syncMode,
        wakeLockActive,
        wakeLockSupported,
        lastCopiedDiagnosticsJson,
        diagnostics,
        msdDiffusionNm2Ps: msdResult?.fit.diffusion_nm2_per_ps ?? null,
        aiResponse,
        errorBanner,
      }),
      loadPreset: (id: PresetId, autoPlay = false) => loadPreset(id, autoPlay),
      setPlaying: (next: boolean) => setPlaying(next),
      getWorkerRenderStats: (reset = false) =>
        rpcWorker<RenderPerformanceStats>((requestId) => ({
          type: 'GET_RENDER_STATS',
          requestId,
          reset,
        })),
      renderPngBytes: (opts: PngExportOptions) =>
        rpcWorker<ArrayBuffer>((requestId) => ({
          type: 'EXPORT_PNG',
          requestId,
          options: opts,
        })),
      setCloudAiProxy: (enabled: boolean) => {
        useCloudAiProxy = enabled;
      },
      runWasmAnalysis: () => runWasmAnalysisSuite(),
      wasmAnalysis: {
        initWasmAnalysis,
        computeRdf,
        computeMsd,
        fitMsdDiffusion,
        computeRmsdRmsf,
        computeRg,
        computeHBonds,
        computeSasa,
        analyzeThermodynamics,
      },
    };

    return () => {
      window.removeEventListener('keydown', onKeyDown);
      document.removeEventListener('visibilitychange', onVisChange);
    };
  });

  onDestroy(() => {
    wakeController?.destroy();
    if (worker) {
      postWorker({ type: 'DESTROY' });
      worker.terminate();
      worker = null;
    }
  });
</script>

<div class="workbench-root">
  <TopCommandBar
    systemName={activeBundle?.name ?? 'Loading...'}
    {activePresetId}
    {playing}
    {loading}
    step={telemetry?.step ?? 0}
    timePs={telemetry?.timePs ?? 0}
    nsPerDay={telemetry?.nsPerDay ?? 0}
    {wakeLockActive}
    {wakeLockSupported}
    {syncMode}
    {syncLabel}
    {leftOpen}
    {bottomOpen}
    {rightOpen}
    onSelectPreset={(id) => void loadPreset(id, false)}
    onPlayPause={() => setPlaying(!playing)}
    onStepOnce={() => postWorker({ type: 'STEP_ONCE' })}
    onReset={() => activeBundle && void loadSystemBundle(activeBundle, false)}
    onToggleLeft={() => (leftOpen = !leftOpen)}
    onToggleBottom={() => (bottomOpen = !bottomOpen)}
    onToggleRight={() => (rightOpen = !rightOpen)}
    onOpenPalette={() => (paletteOpen = true)}
    onOpenSyncModal={() => (syncModalOpen = true)}
  />

  {#if errorBanner}
    <div class="error-strip" data-testid="error-banner">
      <span>{errorBanner}</span>
      <button type="button" onclick={() => (errorBanner = '')}>Dismiss</button>
    </div>
  {/if}

  <div class="workbench-main">
    <LeftInspectorRail
      open={leftOpen}
      bundle={activeBundle}
      {activePresetId}
      {loading}
      highlightedResidueId={visOptions.highlightResidueId}
      solventOpacity={visOptions.solventOpacity}
      onSelectPreset={(id) => void loadPreset(id, false)}
      onUploadFiles={handleUploadFiles}
      onHighlightResidue={handleHighlightResidue}
      onToggleSolventHide={() =>
        handleUpdateVis({ solventOpacity: visOptions.solventOpacity > 0.01 ? 0.0 : 1.0 })}
      onApplyParams={handleApplyParams}
    />

    <div class="center-column">
      <ViewportHero
        {telemetry}
        {diagnostics}
        {visOptions}
        {camera}
        {fps}
        {scrubLabel}
        {highlightedResidueLabel}
        {recordingWebm}
        onCanvasReady={handleCanvasReady}
        onResize={(width, height, dpr) => postWorker({ type: 'VIEWPORT_RESIZE', width, height, dpr })}
        onCameraEvent={handleCameraEvent}
        onUpdateVis={handleUpdateVis}
        onOpenDiagnostics={() => void handleOpenDiagnostics()}
        onExportPng={(o) => void handleExportPng(o)}
        onToggleWebm={handleToggleWebm}
        onClearHighlight={() => handleHighlightResidue(null)}
        onReturnToLive={handleReturnToLive}
      />

      <BottomAnalysisDock
        open={bottomOpen}
        {thermoHistory}
        {thermoSummary}
        {tempSummary}
        {pressSummary}
        {frameCount}
        {currentScrubFrame}
        {frameTimesPs}
        pins={allPins}
        {rdfResult}
        {msdResult}
        {rmsdRmsfResult}
        {rgResult}
        {sasaResult}
        {hbondResult}
        {residueNamesById}
        highlightedResidueId={visOptions.highlightResidueId}
        {analysisBusy}
        onScrubFrame={handleScrubFrame}
        onReturnToLive={handleReturnToLive}
        onRunAnalysis={() => void runWasmAnalysisSuite()}
        onUpdateMsdFitWindow={handleUpdateMsdFitWindow}
        onHighlightResidue={(rid) => handleHighlightResidue(rid)}
        onExportCsv={handleExportCsv}
        onExportJson={handleExportJson}
      />
    </div>

    <AiCopilotDrawer
      open={rightOpen}
      busy={aiBusy}
      useCloudProxy={useCloudAiProxy || syncMode === 'cloud'}
      response={aiResponse}
      errorMsg={aiError}
      onRunInterpret={() => void handleRunAiInterpret()}
      onClickChip={handleAiChipClick}
      onClose={() => (rightOpen = false)}
    />
  </div>

  <GpuDiagnosticsDrawer
    open={diagOpen}
    bundle={diagnostics}
    onClose={() => (diagOpen = false)}
    onCopied={(txt) => (lastCopiedDiagnosticsJson = txt)}
  />

  <CommandPalette open={paletteOpen} actions={paletteActions} onClose={() => (paletteOpen = false)} />

  <CloudSyncModal
    open={syncModalOpen}
    {syncMode}
    {localCheckpointsCount}
    {cloudUser}
    {activeCloudSim}
    sessionToken={cloudSessionToken}
    onClose={() => (syncModalOpen = false)}
    onSaveLocalCheckpoint={handleSaveLocalCheckpoint}
    onCloudConnected={(u) => {
      cloudUser = u;
      syncMode = 'cloud';
    }}
    onCloudDisconnected={() => {
      cloudUser = null;
      activeCloudSim = null;
      cloudSessionToken = null;
      syncMode = 'local';
    }}
    onTakeOverSession={handleTakeOverSession}
    onSyncNow={handleCloudSyncNow}
  />
</div>

<style>
  .workbench-root {
    width: 100%;
    height: 100%;
    display: flex;
    flex-direction: column;
    overflow: hidden;
    background: var(--bg-canvas);
  }

  .error-strip {
    background: rgba(213, 94, 0, 0.2);
    border-bottom: 1px solid rgba(213, 94, 0, 0.7);
    color: #ffd7ba;
    padding: 4px 12px;
    font-size: 11.5px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-shrink: 0;
  }

  .workbench-main {
    flex: 1 1 auto;
    min-height: 0;
    display: flex;
    overflow: hidden;
  }

  .center-column {
    flex: 1 1 auto;
    min-width: 0;
    min-height: 0;
    display: flex;
    flex-direction: column;
    overflow: hidden;
  }
</style>
