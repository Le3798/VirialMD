/// <reference lib="webworker" />

/**
 * Unified Single-Device Zero-Copy Compute + 3D Render Web Worker (`apps/web`).
 *
 * - Owns the single `GPUDevice` via `WebGPUMDEngine` AND `WebGPURenderer` on the transferred `OffscreenCanvas`.
 * - Zero coordinate copies for rendering: `WebGPURenderer` reads live `engine.getPosBuffer()` (`AtomPosDF.hi`)
 *   and `engine.getSimStateBuffer()` (`h_col_hi`) directly on GPU at complete-step boundaries via Worker `rAF`.
 * - Decoupled compute stepping runs via `MessageChannel` (never driven by `rAF`), auto-tuning batch duration
 *   to ~7 ms when visible (preserving >= 60 FPS rendering on 10k-atom systems) and ~25 ms when hidden.
 * - Sends throttled ~12-15 Hz telemetry snapshots to the main thread so UI stays 100% responsive.
 */

import { WebGPUMDEngine } from '@virialmd/wgsl-physics';
import { WebGPURenderer } from '@virialmd/renderer';
import type { WorkerToWorkbenchMsg, WorkbenchToWorkerMsg } from '../lib/worker-protocol.ts';

declare const self: DedicatedWorkerGlobalScope;

let engine: WebGPUMDEngine | null = null;
let renderer: WebGPURenderer | null = null;

let playing = false;
let tabVisible = true;
let rafId: number | null = null;
let lastTelemetryMs = 0;
let lastRecordedStep = -1;
let recordStrideSteps = 20;
let disableTrajectoryCapture = false;
let stepInFlight = false;
let lastBatchMs = 2.0;
let lastRafMs = 0;
let lastRenderSubmitMs = 0;
let batchesSinceRaf = 0;
let waitingForRafSlot = false;
let loadingSystem = false;
let isFallbackAdapter = false;

function post(msg: WorkerToWorkbenchMsg, transfer?: Transferable[]): void {
  if (transfer && transfer.length > 0) {
    self.postMessage(msg, transfer);
  } else {
    self.postMessage(msg);
  }
}

/**
 * Continuous Worker `rAF` loop rendering strictly at complete-step boundaries.
 * Because WebGPU queues are FIFO and every compute command buffer encodes whole VV steps,
 * submitting the render pass here guarantees step-boundary consistency with zero coordinate copies.
 * Caps uncapped `--disable-frame-rate-limit` swapchain draws to ~150 FPS (>= 6.2 ms spacing) so
 * real 60–144 Hz monitors run at full native refresh without flooding D3D12 swapchain mailboxes.
 */
function ensureRenderLoop(): void {
  if (rafId !== null || !renderer || typeof self.requestAnimationFrame !== 'function') return;
  const tick = () => {
    rafId = null;
    if (!renderer) return;
    const now = performance.now();
    const minRenderSpacingMs = isFallbackAdapter ? 200 : 6.2;
    if (tabVisible && !loadingSystem && now - lastRenderSubmitMs >= minRenderSpacingMs) {
      lastRafMs = now;
      lastRenderSubmitMs = now;
      batchesSinceRaf = 0;
      renderer.renderFrame();
      if (waitingForRafSlot && playing) {
        waitingForRafSlot = false;
        stepChannel.port2.postMessage(null);
      }
    }
    rafId = self.requestAnimationFrame(tick);
  };
  rafId = self.requestAnimationFrame(tick);
}

// Decoupled continuous MD compute loop paced via MessageChannel (never driven by rAF when hidden)
const stepChannel = new MessageChannel();
stepChannel.port1.onmessage = async () => {
  if (!playing || !engine || stepInFlight) return;
  // Always execute at least 1 compute batch per frame slot (zero deadlock possible!).
  // If we already ran >= 1 batch since last rAF and another batch would overshoot the 16.6 ms
  // vsync window, yield briefly so the ~0.3 ms zero-copy rAF render pass runs right on time.
  if (tabVisible && batchesSinceRaf > 0 && lastRafMs > 0) {
    const elapsedSinceRaf = performance.now() - lastRafMs;
    if (elapsedSinceRaf + lastBatchMs > 12.5 && elapsedSinceRaf < 25) {
      waitingForRafSlot = true;
      return;
    }
  }
  stepInFlight = true;
  try {
    // Keep GPU compute batches short (~5 ms) while visible so 60+ FPS Worker rAF never drops frames;
    // expand to ~28 ms when backgrounded for peak throughput.
    const targetMs = tabVisible ? 5.0 : 28;
    const maxCap = tabVisible ? (engine.getAtomCount() >= 5000 ? 1 : 4) : 24;
    const { telemetry, batchMs } = await engine.stepInteractiveBatch(targetMs, maxCap);
    batchesSinceRaf++;
    lastBatchMs = 0.6 * lastBatchMs + 0.4 * batchMs;
    renderer?.updateLiveBoxH(telemetry.boxHNm);

    const now = performance.now();
    if (now - lastTelemetryMs >= 72) {
      // ~14 Hz throttled telemetry to main thread
      lastTelemetryMs = now;
      let capturedFrame: import('@virialmd/wgsl-physics').TrajectoryFrameReadback | undefined;
      const transfer: Transferable[] = [];
      if (
        !disableTrajectoryCapture &&
        telemetry.step - lastRecordedStep >= recordStrideSteps &&
        engine.getAtomCount() <= 4000
      ) {
        lastRecordedStep = telemetry.step;
        capturedFrame = await engine.captureTrajectoryFrame();
        transfer.push(
          capturedFrame.boxH9.buffer,
          capturedFrame.positionsNm.buffer,
          capturedFrame.imageFlags.buffer,
        );
      }

      const renderStats = renderer?.getPerfStats() ?? {
        fps: 0,
        frameCount: 0,
        avgFrameMs: 0,
        maxFrameMs: 0,
      };
      post({ type: 'TELEMETRY', snapshot: telemetry, renderStats, capturedFrame }, transfer);

      const wd = telemetry.watchdog;
      if (
        wd.cellOverflow > 0 ||
        wd.nlistOverflow > 0 ||
        wd.pmeFixedOverflow > 0 ||
        wd.constraintNonconv > 0 ||
        wd.nanInfDetected > 0
      ) {
        post({
          type: 'WATCHDOG_ALERT',
          flags: wd,
          message: `GPU diagnostics watchdog non-zero at step ${telemetry.step}`,
        });
      }
    }
  } catch (err) {
    playing = false;
    post({
      type: 'ERROR',
      code: 'STEP_LOOP_ERROR',
      message: err instanceof Error ? err.message : String(err),
    });
  } finally {
    stepInFlight = false;
    if (playing) {
      stepChannel.port2.postMessage(null);
    }
  }
};

self.onmessage = async (ev: MessageEvent<WorkbenchToWorkerMsg>) => {
  const msg = ev.data;
  try {
    switch (msg.type) {
      case 'INIT': {
        playing = false;
        if (rafId !== null && typeof self.cancelAnimationFrame === 'function') {
          self.cancelAnimationFrame(rafId);
          rafId = null;
        }
        renderer?.destroy();
        renderer = null;
        engine?.destroy();
        engine = null;

        // Create single shared GPUDevice in WebGPUMDEngine (without passing canvas to engine so renderer owns it cleanly)
        engine = await WebGPUMDEngine.create({
          preferFallback: msg.preferFallback,
          onDeviceLost: (reason) => {
            playing = false;
            post({ type: 'DEVICE_LOST', reason, recoverable: true });
          },
        });
        renderer = await WebGPURenderer.create({
          device: engine.device,
          canvas: msg.canvas,
          width: msg.width,
          height: msg.height,
          dpr: msg.dpr,
        });
        const diag = engine.getDiagnostics();
        isFallbackAdapter = Boolean(diag.adapter.isFallbackAdapter);
        ensureRenderLoop();
        post({
          type: 'READY',
          diagnostics: diag,
          camera: renderer.getCameraSnapshot(),
        });
        break;
      }

      case 'LOAD_SYSTEM': {
        if (!engine || !renderer) throw new Error('Worker GPU engine/renderer not initialized.');
        playing = false;
        loadingSystem = true;
        waitingForRafSlot = false;
        batchesSinceRaf = 0;
        lastBatchMs = 2.0;
        // Detach live GPU buffers BEFORE engine.loadSystem destroys old buffers (prevents Worker rAF race!)
        renderer.unbindLiveSystem();
        recordStrideSteps = msg.recordStrideSteps ?? 20;
        disableTrajectoryCapture = Boolean(msg.disableTrajectoryCapture);
        lastRecordedStep = 0;

        try {
          const telemetry = await engine.loadSystem(msg.payload);
          const posBuf = engine.getPosBuffer();
          const simStateBuf = engine.getSimStateBuffer();
          if (!posBuf || !simStateBuf) {
            throw new Error('Failed to bind live GPU buffers for zero-copy rendering.');
          }

          const [lx, ly, lz, xy, xz, yz] = telemetry.boxHNm;
          const boxH9 = new Float32Array([lx, 0, 0, xy, ly, 0, xz, yz, lz]);
          renderer.bindLiveSystem({
            posBuf,
            simStateBuf,
            meta: msg.visualMeta,
            boxH9,
            initialPositionsNm: msg.payload.positionsNm,
          });

          // Capture frame 0 for trajectory scrubber & analysis reference
          const initialFrame = await engine.captureTrajectoryFrame();
          post(
            {
              type: 'SYSTEM_LOADED',
              telemetry,
              camera: renderer.getCameraSnapshot(),
              visOptions: renderer.getVisOptions(),
              initialFrame,
            },
            [
              initialFrame.boxH9.buffer,
              initialFrame.positionsNm.buffer,
              initialFrame.imageFlags.buffer,
            ],
          );
        } finally {
          loadingSystem = false;
        }
        break;
      }

      case 'PLAY': {
        if (!engine) throw new Error('Engine not initialized.');
        renderer?.clearScrubFrame();
        if (!playing) {
          playing = true;
          ensureRenderLoop();
          stepChannel.port2.postMessage(null);
        }
        break;
      }

      case 'PAUSE': {
        playing = false;
        break;
      }

      case 'STEP_ONCE': {
        if (!engine || !renderer) throw new Error('Engine not initialized.');
        playing = false;
        renderer.clearScrubFrame();
        const res = await engine.runSteps(1, 0, 1);
        renderer.updateLiveBoxH(res.finalTelemetry.boxHNm);
        renderer.renderFrame();
        let capturedFrame: import('@virialmd/wgsl-physics').TrajectoryFrameReadback | undefined;
        const transfer: Transferable[] = [];
        if (!disableTrajectoryCapture && engine.getAtomCount() <= 4000) {
          capturedFrame = await engine.captureTrajectoryFrame();
          transfer.push(
            capturedFrame.boxH9.buffer,
            capturedFrame.positionsNm.buffer,
            capturedFrame.imageFlags.buffer,
          );
        }
        post(
          {
            type: 'TELEMETRY',
            snapshot: res.finalTelemetry,
            renderStats: renderer.getPerfStats(),
            capturedFrame,
          },
          transfer,
        );
        break;
      }

      case 'SET_VIS_OPTIONS': {
        renderer?.setVisOptions(msg.options);
        break;
      }

      case 'CAMERA_EVENT': {
        if (!renderer) break;
        const cam = renderer.handleCameraEvent(msg.event);
        post({ type: 'CAMERA_UPDATED', camera: cam });
        break;
      }

      case 'VIEWPORT_RESIZE': {
        renderer?.resize(msg.width, msg.height, msg.dpr);
        break;
      }

      case 'SET_TAB_VISIBLE': {
        tabVisible = msg.visible;
        break;
      }

      case 'SCRUB_FRAME': {
        playing = false;
        renderer?.setScrubFrame(msg.positionsNm, msg.boxH9);
        break;
      }

      case 'EXIT_SCRUB': {
        renderer?.clearScrubFrame();
        break;
      }

      case 'EXPORT_PNG': {
        if (!renderer) throw new Error('Renderer not initialized.');
        const blob = await renderer.exportPng(msg.options);
        const buf = await blob.arrayBuffer();
        post({ type: 'PNG_EXPORTED', requestId: msg.requestId, pngBuffer: buf }, [buf]);
        break;
      }

      case 'CAPTURE_CHECKPOINT_RAW': {
        if (!engine) throw new Error('Engine not initialized.');
        playing = false;
        const { raw, telemetry } = await engine.captureCheckpointRaw();
        post(
          { type: 'CHECKPOINT_RAW_READY', requestId: msg.requestId, raw, telemetry },
          [
            raw.posHiU32.buffer,
            raw.posLoU32.buffer,
            raw.velHiU32.buffer,
            raw.velLoU32.buffer,
            raw.imgI32.buffer,
            raw.rRefHiU32.buffer,
            raw.rRefLoU32.buffer,
          ],
        );
        break;
      }

      case 'RESTORE_CHECKPOINT_RAW': {
        if (!engine || !renderer) throw new Error('Engine not initialized.');
        playing = false;
        const telemetry = await engine.restoreCheckpointRaw(msg.raw);
        renderer.clearScrubFrame();
        renderer.updateLiveBoxH(telemetry.boxHNm);
        renderer.renderFrame();
        post({ type: 'CHECKPOINT_RESTORED', requestId: msg.requestId, telemetry });
        break;
      }

      case 'CAPTURE_TRAJECTORY_FRAME': {
        if (!engine) throw new Error('Engine not initialized.');
        const frame = await engine.captureTrajectoryFrame();
        post({ type: 'TRAJECTORY_FRAME_READY', requestId: msg.requestId, frame }, [
          frame.boxH9.buffer,
          frame.positionsNm.buffer,
          frame.imageFlags.buffer,
        ]);
        break;
      }

      case 'REQUEST_DIAGNOSTICS': {
        if (!engine) throw new Error('Engine not initialized.');
        post({
          type: 'DIAGNOSTICS',
          requestId: msg.requestId,
          bundle: engine.getDiagnostics(),
        });
        break;
      }

      case 'GET_RENDER_STATS': {
        if (!renderer) throw new Error('Renderer not initialized.');
        const stats = renderer.getPerfStats();
        if (msg.reset) renderer.resetPerfStats();
        post({ type: 'RENDER_STATS', requestId: msg.requestId, stats });
        break;
      }

      case 'DESTROY': {
        playing = false;
        if (rafId !== null && typeof self.cancelAnimationFrame === 'function') {
          self.cancelAnimationFrame(rafId);
          rafId = null;
        }
        renderer?.destroy();
        renderer = null;
        engine?.destroy();
        engine = null;
        break;
      }
    }
  } catch (err) {
    post({
      type: 'ERROR',
      code: msg.type,
      message: err instanceof Error ? err.message : String(err),
    });
  }
};
