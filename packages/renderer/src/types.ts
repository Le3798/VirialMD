export type RepresentationMode = 'spacefill' | 'ball_and_stick' | 'licorice';
export type ViewportTheme = 'dark' | 'publication';

export interface ViewportVisOptions {
  representation: RepresentationMode;
  showPbcBox: boolean;
  solventOpacity: number; // 0.0 (hidden) .. 1.0 (opaque)
  theme: ViewportTheme;
  highlightResidueId: number | null; // null = none
  highlightAtomIndices?: number[];
  atomScale: number; // multiplier around 1.0
}

export type CameraInputEvent =
  | { kind: 'orbit'; dx: number; dy: number }
  | { kind: 'pan'; dx: number; dy: number }
  | { kind: 'zoom'; delta: number }
  | { kind: 'fit_box' }
  | { kind: 'center_solute' }
  | { kind: 'focus_residue'; residueId: number }
  | { kind: 'snap_axis'; axis: '+x' | '-x' | '+y' | '-y' | '+z' | '-z' };

export interface AtomVisualMetadata {
  nAtoms: number;
  atomNames: string[];
  resNames: string[];
  resIds: number[];
  massesAmu: Float64Array | number[];
  /** Explicit bond pairs [a0, b0, a1, b1, ...] for Ball-and-Stick / Licorice rendering. */
  bondPairs: Uint32Array;
  /** Optional explicit per-atom solvent flag (1 = solvent, 0 = solute). Inferred from resName if omitted. */
  isSolvent?: Uint8Array;
}

export interface CameraSnapshot {
  yaw: number;
  pitch: number;
  distance: number;
  target: [number, number, number];
  /** Row-major 3x3 view basis [right, up, forward] for XYZ axis gizmo sync. */
  basis3x3: [number, number, number, number, number, number, number, number, number];
  /** World nanometers per CSS pixel at target plane (used for scale bar). */
  nmPerCssPixel: number;
}

export interface PngExportOptions {
  width: number;
  height: number;
  transparent?: boolean;
  showScaleBar?: boolean;
  theme?: ViewportTheme;
}

export interface RenderPerformanceStats {
  fps: number;
  frameCount: number;
  avgFrameMs: number;
  maxFrameMs: number;
}
