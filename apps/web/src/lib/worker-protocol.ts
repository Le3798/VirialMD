import type {
  GpuDiagnosticsBundle,
  InitialSystemPayload,
  TelemetrySnapshot,
  TrajectoryFrameReadback,
  WatchdogFlags,
} from '@virialmd/wgsl-physics';
import type {
  AtomVisualMetadata,
  CameraInputEvent,
  CameraSnapshot,
  PngExportOptions,
  RenderPerformanceStats,
  ViewportVisOptions,
} from '@virialmd/renderer';

export interface SimLoadBundle {
  id: string;
  name: string;
  ensembleLabel: string;
  payload: InitialSystemPayload;
  visualMeta: AtomVisualMetadata;
  /** Optional raw file bundle (for inspection / export / reloading with updated params) */
  sourceFiles?: Record<string, string>;
  /** Covalent donor-H pairs [d0, h0, ...] for geometric H-bond analysis */
  donorHPairs: number[];
  /** Acceptor atom indices for geometric H-bond analysis */
  acceptors: number[];
  /** Per-atom vdW radii in nm (for Shrake-Rupley SASA) */
  vdwRadiiNm: number[];
  /** Solute atom indices (for RMSD/RMSF/Rg/SASA default selections) */
  soluteIndices: number[];
  /** Heavy/oxygen indices (for RDF/MSD default selections) */
  rdfMsdIndices: number[];
  /** Distinct solute residues for inspector tree & RMSF highlight */
  soluteResidues: Array<{ resId: number; resName: string; atomIndices: number[] }>;
}

export type WorkbenchToWorkerMsg =
  | {
      type: 'INIT';
      canvas: OffscreenCanvas;
      width: number;
      height: number;
      dpr: number;
      preferFallback?: boolean;
    }
  | {
      type: 'LOAD_SYSTEM';
      payload: InitialSystemPayload;
      visualMeta: AtomVisualMetadata;
      recordStrideSteps?: number;
      disableTrajectoryCapture?: boolean;
    }
  | { type: 'PLAY' }
  | { type: 'PAUSE' }
  | { type: 'STEP_ONCE' }
  | { type: 'SET_VIS_OPTIONS'; options: Partial<ViewportVisOptions> }
  | { type: 'CAMERA_EVENT'; event: CameraInputEvent }
  | { type: 'VIEWPORT_RESIZE'; width: number; height: number; dpr: number }
  | { type: 'SET_TAB_VISIBLE'; visible: boolean }
  | { type: 'SCRUB_FRAME'; positionsNm: Float32Array; boxH9: Float32Array }
  | { type: 'EXIT_SCRUB' }
  | { type: 'EXPORT_PNG'; requestId: number; options: PngExportOptions }
  | { type: 'CAPTURE_CHECKPOINT_RAW'; requestId: number }
  | { type: 'RESTORE_CHECKPOINT_RAW'; requestId: number; raw: import('@virialmd/wgsl-physics').CheckpointRawState }
  | { type: 'CAPTURE_TRAJECTORY_FRAME'; requestId: number }
  | { type: 'REQUEST_DIAGNOSTICS'; requestId: number }
  | { type: 'GET_RENDER_STATS'; requestId: number; reset?: boolean }
  | { type: 'DESTROY' };

export type WorkerToWorkbenchMsg =
  | { type: 'READY'; diagnostics: GpuDiagnosticsBundle; camera: CameraSnapshot }
  | {
      type: 'SYSTEM_LOADED';
      telemetry: TelemetrySnapshot;
      camera: CameraSnapshot;
      visOptions: ViewportVisOptions;
      initialFrame: TrajectoryFrameReadback;
    }
  | {
      type: 'TELEMETRY';
      snapshot: TelemetrySnapshot;
      renderStats: RenderPerformanceStats;
      capturedFrame?: TrajectoryFrameReadback;
    }
  | { type: 'CAMERA_UPDATED'; camera: CameraSnapshot }
  | { type: 'DIAGNOSTICS'; requestId: number; bundle: GpuDiagnosticsBundle }
  | { type: 'RENDER_STATS'; requestId: number; stats: RenderPerformanceStats }
  | { type: 'PNG_EXPORTED'; requestId: number; pngBuffer: ArrayBuffer }
  | {
      type: 'CHECKPOINT_RAW_READY';
      requestId: number;
      raw: import('@virialmd/wgsl-physics').CheckpointRawState;
      telemetry: TelemetrySnapshot;
    }
  | { type: 'CHECKPOINT_RESTORED'; requestId: number; telemetry: TelemetrySnapshot }
  | { type: 'TRAJECTORY_FRAME_READY'; requestId: number; frame: TrajectoryFrameReadback }
  | { type: 'WATCHDOG_ALERT'; flags: WatchdogFlags; message: string }
  | { type: 'DEVICE_LOST'; reason: string; recoverable: boolean }
  | { type: 'ERROR'; code: string; message: string };
