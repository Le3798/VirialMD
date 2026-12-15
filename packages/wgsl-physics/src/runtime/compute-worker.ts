/// <reference lib="webworker" />

import { WebGPUMDEngine } from './webgpu-engine.ts';
import { runDoubleFloatSelfTest } from './df-selftest.ts';
import { runStockhamFftSelfTest } from './fft-selftest.ts';
import { runTriclinicMicSelfTest } from './triclinic-mic-selftest.ts';
import type { MainToWorkerMsg, WorkerToMainMsg } from '../types.ts';

declare const self: DedicatedWorkerGlobalScope;

let engine: WebGPUMDEngine | null = null;
let playing = false;
let rafId: number | null = null;
let lastTelemetryMs = 0;

function post(msg: WorkerToMainMsg, transfer?: Transferable[]): void {
  if (transfer && transfer.length > 0) {
    self.postMessage(msg, transfer);
  } else {
    self.postMessage(msg);
  }
}

function scheduleRenderLoop(): void {
  if (rafId !== null || typeof self.requestAnimationFrame !== 'function') return;
  const tick = () => {
    rafId = null;
    if (!engine) return;
    // Render strictly between completed compute batches (never mid-Velocity-Verlet).
    if (!playing) {
      engine.renderStepBoundaryFrame();
    }
    if (playing) {
      rafId = self.requestAnimationFrame(tick);
    }
  };
  rafId = self.requestAnimationFrame(tick);
}

// Decoupled continuous stepping loop paced by MessageChannel + onSubmittedWorkDone (never rAF).
const stepChannel = new MessageChannel();
stepChannel.port1.onmessage = async () => {
  if (!playing || !engine) return;
  try {
    const res = await engine.runSteps(4);
    const now = performance.now();
    if (now - lastTelemetryMs >= 66) {
      // ~15 Hz throttled UI telemetry
      lastTelemetryMs = now;
      post({ type: 'TELEMETRY', snapshot: res.finalTelemetry });
    }
    if (playing) {
      stepChannel.port2.postMessage(null);
    }
  } catch (err) {
    playing = false;
    post({
      type: 'ERROR',
      code: 'STEP_LOOP_ERROR',
      message: err instanceof Error ? err.message : String(err),
    });
  }
};

self.onmessage = async (ev: MessageEvent<MainToWorkerMsg>) => {
  const msg = ev.data;
  try {
    switch (msg.type) {
      case 'INIT': {
        if (engine) {
          engine.destroy();
          engine = null;
        }
        engine = await WebGPUMDEngine.create({
          canvas: msg.canvas,
          preferFallback: msg.preferFallback,
          onDeviceLost: (reason) => {
            playing = false;
            post({ type: 'DEVICE_LOST', reason, recoverable: true });
          },
        });
        post({ type: 'READY', diagnostics: engine.getDiagnostics() });
        break;
      }

      case 'LOAD_SYSTEM': {
        if (!engine) throw new Error('Engine not initialized.');
        playing = false;
        const telemetry = await engine.loadSystem(msg.payload);
        post({ type: 'SYSTEM_LOADED', telemetry });
        break;
      }

      case 'EVALUATE_FORCES': {
        if (!engine) throw new Error('Engine not initialized.');
        await engine.evaluateStep0();
        const state = await engine.readbackFullState();
        post({ type: 'FORCES_EVALUATED', state }, [
          state.posRawU32.buffer,
          state.velImgRawU32.buffer,
          state.positionsNm.buffer,
          state.velocitiesNmPs.buffer,
          state.forcesKjMolNm.buffer,
        ]);
        break;
      }

      case 'RUN_STEPS': {
        if (!engine) throw new Error('Engine not initialized.');
        playing = false;
        const { samples, elapsedMs } = await engine.runSteps(
          msg.steps,
          msg.sampleEvery ?? 0,
          msg.fixedBatchSize,
        );
        const state = await engine.readbackFullState();
        post({ type: 'RUN_COMPLETE', state, samples, elapsedMs }, [
          state.posRawU32.buffer,
          state.velImgRawU32.buffer,
          state.positionsNm.buffer,
          state.velocitiesNmPs.buffer,
          state.forcesKjMolNm.buffer,
        ]);
        break;
      }

      case 'PLAY': {
        if (!engine) throw new Error('Engine not initialized.');
        if (!playing) {
          playing = true;
          scheduleRenderLoop();
          stepChannel.port2.postMessage(null);
        }
        break;
      }

      case 'PAUSE': {
        playing = false;
        break;
      }

      case 'STEP_ONCE': {
        if (!engine) throw new Error('Engine not initialized.');
        playing = false;
        const res = await engine.runSteps(1, 0, 1);
        post({ type: 'TELEMETRY', snapshot: res.finalTelemetry });
        break;
      }

      case 'READBACK_STATE': {
        if (!engine) throw new Error('Engine not initialized.');
        const state = await engine.readbackFullState();
        post({ type: 'STATE_READBACK', state }, [
          state.posRawU32.buffer,
          state.velImgRawU32.buffer,
          state.positionsNm.buffer,
          state.velocitiesNmPs.buffer,
          state.forcesKjMolNm.buffer,
        ]);
        break;
      }

      case 'CAPTURE_CHECKPOINT_RAW': {
        if (!engine) throw new Error('Engine not initialized.');
        playing = false;
        const { raw, telemetry } = await engine.captureCheckpointRaw();
        post({ type: 'CHECKPOINT_RAW_READY', raw, telemetry }, [
          raw.posHiU32.buffer,
          raw.posLoU32.buffer,
          raw.velHiU32.buffer,
          raw.velLoU32.buffer,
          raw.imgI32.buffer,
          raw.rRefHiU32.buffer,
          raw.rRefLoU32.buffer,
        ]);
        break;
      }

      case 'RESTORE_CHECKPOINT_RAW': {
        if (!engine) throw new Error('Engine not initialized.');
        playing = false;
        const telemetry = await engine.restoreCheckpointRaw(msg.raw);
        const state = await engine.readbackFullState();
        post({ type: 'CHECKPOINT_RESTORED', telemetry, state }, [
          state.posRawU32.buffer,
          state.velImgRawU32.buffer,
          state.positionsNm.buffer,
          state.velocitiesNmPs.buffer,
          state.forcesKjMolNm.buffer,
        ]);
        break;
      }

      case 'CAPTURE_TRAJECTORY_FRAME': {
        if (!engine) throw new Error('Engine not initialized.');
        const frame = await engine.captureTrajectoryFrame();
        post({ type: 'TRAJECTORY_FRAME_READY', frame }, [
          frame.boxH9.buffer,
          frame.positionsNm.buffer,
          frame.imageFlags.buffer,
        ]);
        break;
      }

      case 'RUN_DF_SELFTEST': {
        if (!engine) throw new Error('Engine not initialized.');
        const result = await runDoubleFloatSelfTest(engine.device);
        post({ type: 'DF_SELFTEST_RESULT', result });
        break;
      }

      case 'RUN_FFT_SELFTEST': {
        if (!engine) throw new Error('Engine not initialized.');
        const result = await runStockhamFftSelfTest(engine.device);
        post({ type: 'FFT_SELFTEST_RESULT', result });
        break;
      }

      case 'RUN_TRICLINIC_MIC_SELFTEST': {
        if (!engine) throw new Error('Engine not initialized.');
        const result = await runTriclinicMicSelfTest(engine.device);
        post({ type: 'TRICLINIC_MIC_SELFTEST_RESULT', result });
        break;
      }

      case 'REQUEST_DIAGNOSTICS': {
        if (!engine) throw new Error('Engine not initialized.');
        post({ type: 'DIAGNOSTICS', bundle: engine.getDiagnostics() });
        break;
      }

      case 'DESTROY': {
        playing = false;
        if (engine) {
          engine.destroy();
          engine = null;
        }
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
