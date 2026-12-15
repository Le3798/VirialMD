/**
 * Zero-Copy WebGPU 3D Molecular Renderer (`@virialmd/renderer`).
 *
 * Shares the Compute Worker's single `GPUDevice` and reads live `pos_buf` (`AtomPosDF`)
 * and `sim_state_buf` (`h_col_hi[0..2]`) directly with ZERO coordinate copies to the main thread.
 */

import { OrbitCamera } from './camera.ts';
import { getElementVisual, inferElement, isSolventResidueName } from './palette.ts';
import { BOND_SHADER_WGSL, BOX_WIRE_SHADER_WGSL, SPHERE_SHADER_WGSL } from './shaders.ts';
import type {
  AtomVisualMetadata,
  CameraInputEvent,
  CameraSnapshot,
  PngExportOptions,
  RenderPerformanceStats,
  ViewportVisOptions,
} from './types.ts';

const RENDER_UNIFORM_BYTES = 176; // 2 * mat4 (128) + 3 * vec4 (48)

export class WebGPURenderer {
  readonly device: GPUDevice;
  readonly canvas: OffscreenCanvas;
  readonly ctx: GPUCanvasContext;
  readonly format: GPUTextureFormat;
  readonly camera = new OrbitCamera();

  private widthPx = 800;
  private heightPx = 600;
  private dpr = 1;

  private depthTex: GPUTexture | null = null;
  private uniformBuf: GPUBuffer;
  private uniformBufSolute: GPUBuffer;
  private uniformBufSolvent: GPUBuffer;

  private visualAtomBuf: GPUBuffer | null = null;
  private bondBuf: GPUBuffer | null = null;
  private scrubPosBuf: GPUBuffer | null = null;
  private scrubBoxBuf: GPUBuffer | null = null;

  private livePosBuf: GPUBuffer | null = null;
  private liveSimStateBuf: GPUBuffer | null = null;
  private nAtoms = 0;
  private nBonds = 0;
  private isScrubbing = false;
  private lastBoxH9 = new Float32Array([3, 0, 0, 0, 3, 0, 0, 0, 3]);
  private visualMeta: AtomVisualMetadata | null = null;
  private cachedPositionsForFocus: Float32Array | null = null;

  private sphereOpaquePipe!: GPURenderPipeline;
  private sphereBlendPipe!: GPURenderPipeline;
  private bondOpaquePipe!: GPURenderPipeline;
  private bondBlendPipe!: GPURenderPipeline;
  private boxWirePipe!: GPURenderPipeline;

  private sphereBgl!: GPUBindGroupLayout;
  private bondBgl!: GPUBindGroupLayout;
  private boxBgl!: GPUBindGroupLayout;

  private bgSphereLiveAll: GPUBindGroup | null = null;
  private bgSphereLiveSolute: GPUBindGroup | null = null;
  private bgSphereLiveSolvent: GPUBindGroup | null = null;
  private bgBondLiveAll: GPUBindGroup | null = null;
  private bgBondLiveSolute: GPUBindGroup | null = null;
  private bgBondLiveSolvent: GPUBindGroup | null = null;
  private bgBoxLive: GPUBindGroup | null = null;

  private bgSphereScrubAll: GPUBindGroup | null = null;
  private bgSphereScrubSolute: GPUBindGroup | null = null;
  private bgSphereScrubSolvent: GPUBindGroup | null = null;
  private bgBondScrubAll: GPUBindGroup | null = null;
  private bgBondScrubSolute: GPUBindGroup | null = null;
  private bgBondScrubSolvent: GPUBindGroup | null = null;
  private bgBoxScrub: GPUBindGroup | null = null;

  private visOptions: ViewportVisOptions = {
    representation: 'ball_and_stick',
    showPbcBox: true,
    solventOpacity: 1.0,
    theme: 'dark',
    highlightResidueId: null,
    atomScale: 1.0,
  };

  // Frame-rate instrumentation (tracked strictly inside Worker rAF)
  private frameTimesMs: number[] = [];
  private lastRenderTs = 0;
  private totalFramesRendered = 0;

  private constructor(
    device: GPUDevice,
    canvas: OffscreenCanvas,
    ctx: GPUCanvasContext,
    format: GPUTextureFormat,
    widthCss: number,
    heightCss: number,
    dpr: number,
  ) {
    this.device = device;
    this.canvas = canvas;
    this.ctx = ctx;
    this.format = format;
    this.dpr = Math.max(1, dpr);
    this.widthPx = Math.max(64, Math.round(widthCss * this.dpr));
    this.heightPx = Math.max(64, Math.round(heightCss * this.dpr));

    this.uniformBuf = device.createBuffer({
      label: 'render_uniforms_all',
      size: RENDER_UNIFORM_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.uniformBufSolute = device.createBuffer({
      label: 'render_uniforms_solute',
      size: RENDER_UNIFORM_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.uniformBufSolvent = device.createBuffer({
      label: 'render_uniforms_solvent',
      size: RENDER_UNIFORM_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.scrubBoxBuf = device.createBuffer({
      label: 'render_scrub_box',
      size: 64,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
  }

  static async create(options: {
    device: GPUDevice;
    canvas: OffscreenCanvas;
    width: number;
    height: number;
    dpr: number;
  }): Promise<WebGPURenderer> {
    const ctx = options.canvas.getContext('webgpu');
    if (!ctx) {
      throw new Error('Failed to obtain WebGPU context from OffscreenCanvas.');
    }
    const format = navigator.gpu.getPreferredCanvasFormat();
    const renderer = new WebGPURenderer(
      options.device,
      options.canvas,
      ctx,
      format,
      options.width,
      options.height,
      options.dpr,
    );
    renderer.canvas.width = renderer.widthPx;
    renderer.canvas.height = renderer.heightPx;
    ctx.configure({
      device: options.device,
      format,
      alphaMode: 'premultiplied',
    });
    renderer.recreateDepthTexture();
    await renderer.initPipelines();
    return renderer;
  }

  private async initPipelines(): Promise<void> {
    const d = this.device;
    const compileChecked = async (label: string, code: string) => {
      const mod = d.createShaderModule({ label, code });
      const info = await mod.getCompilationInfo();
      const errs = info.messages.filter((m) => m.type === 'error');
      if (errs.length > 0) {
        throw new Error(
          `Renderer WGSL error (${label}): ${errs.map((e) => `L${e.lineNum}:${e.linePos} ${e.message}`).join(' | ')}`,
        );
      }
      return mod;
    };

    const [modSphere, modBond, modBox] = await Promise.all([
      compileChecked('render_spheres', SPHERE_SHADER_WGSL),
      compileChecked('render_bonds', BOND_SHADER_WGSL),
      compileChecked('render_box_wire', BOX_WIRE_SHADER_WGSL),
    ]);

    this.sphereBgl = d.createBindGroupLayout({
      label: 'bgl_spheres',
      entries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
      ],
    });
    this.bondBgl = d.createBindGroupLayout({
      label: 'bgl_bonds',
      entries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
      ],
    });
    this.boxBgl = d.createBindGroupLayout({
      label: 'bgl_box',
      entries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
      ],
    });

    const alphaBlend: GPUBlendState = {
      color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' },
      alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
    };

    const sphereLayout = d.createPipelineLayout({ bindGroupLayouts: [this.sphereBgl] });
    this.sphereOpaquePipe = d.createRenderPipeline({
      label: 'pipe_sphere_opaque',
      layout: sphereLayout,
      vertex: { module: modSphere, entryPoint: 'vs_main' },
      fragment: {
        module: modSphere,
        entryPoint: 'fs_main',
        targets: [{ format: this.format }],
      },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' },
    });
    this.sphereBlendPipe = d.createRenderPipeline({
      label: 'pipe_sphere_blend',
      layout: sphereLayout,
      vertex: { module: modSphere, entryPoint: 'vs_main' },
      fragment: {
        module: modSphere,
        entryPoint: 'fs_main',
        targets: [{ format: this.format, blend: alphaBlend }],
      },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: { format: 'depth24plus', depthWriteEnabled: false, depthCompare: 'less' },
    });

    const bondLayout = d.createPipelineLayout({ bindGroupLayouts: [this.bondBgl] });
    this.bondOpaquePipe = d.createRenderPipeline({
      label: 'pipe_bond_opaque',
      layout: bondLayout,
      vertex: { module: modBond, entryPoint: 'vs_main' },
      fragment: {
        module: modBond,
        entryPoint: 'fs_main',
        targets: [{ format: this.format }],
      },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' },
    });
    this.bondBlendPipe = d.createRenderPipeline({
      label: 'pipe_bond_blend',
      layout: bondLayout,
      vertex: { module: modBond, entryPoint: 'vs_main' },
      fragment: {
        module: modBond,
        entryPoint: 'fs_main',
        targets: [{ format: this.format, blend: alphaBlend }],
      },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: { format: 'depth24plus', depthWriteEnabled: false, depthCompare: 'less' },
    });

    this.boxWirePipe = d.createRenderPipeline({
      label: 'pipe_box_wire',
      layout: d.createPipelineLayout({ bindGroupLayouts: [this.boxBgl] }),
      vertex: { module: modBox, entryPoint: 'vs_main' },
      fragment: {
        module: modBox,
        entryPoint: 'fs_main',
        targets: [{ format: this.format, blend: alphaBlend }],
      },
      primitive: { topology: 'line-list' },
      depthStencil: { format: 'depth24plus', depthWriteEnabled: false, depthCompare: 'less-equal' },
    });
  }

  private recreateDepthTexture(): void {
    this.depthTex?.destroy();
    this.depthTex = this.device.createTexture({
      label: 'render_depth',
      size: [this.widthPx, this.heightPx],
      format: 'depth24plus',
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });
  }

  resize(widthCss: number, heightCss: number, dpr: number): void {
    this.dpr = Math.max(1, dpr);
    const w = Math.max(64, Math.round(widthCss * this.dpr));
    const h = Math.max(64, Math.round(heightCss * this.dpr));
    if (w === this.widthPx && h === this.heightPx) return;
    this.widthPx = w;
    this.heightPx = h;
    this.canvas.width = w;
    this.canvas.height = h;
    this.ctx.configure({
      device: this.device,
      format: this.format,
      alphaMode: 'premultiplied',
    });
    this.recreateDepthTexture();
  }

  /** Unbinds live GPU compute buffers prior to system buffer teardown/reload so Worker rAF never touches destroyed buffers. */
  unbindLiveSystem(): void {
    this.nAtoms = 0;
    this.nBonds = 0;
    this.isScrubbing = false;
    this.livePosBuf = null;
    this.liveSimStateBuf = null;
    this.bgSphereLiveAll = null;
    this.bgSphereLiveSolute = null;
    this.bgSphereLiveSolvent = null;
    this.bgBondLiveAll = null;
    this.bgBondLiveSolute = null;
    this.bgBondLiveSolvent = null;
    this.bgBoxLive = null;
    this.bgSphereScrubAll = null;
    this.bgSphereScrubSolute = null;
    this.bgSphereScrubSolvent = null;
    this.bgBondScrubAll = null;
    this.bgBondScrubSolute = null;
    this.bgBondScrubSolvent = null;
    this.bgBoxScrub = null;
  }

  /**
   * Binds live GPU compute buffers (`pos_buf`, `sim_state_buf`) for zero-copy rendering
   * and uploads static per-atom visual metadata (`color`, `vdw_radius`, `res_id`, `bonds`).
   */
  bindLiveSystem(params: {
    posBuf: GPUBuffer;
    simStateBuf: GPUBuffer;
    meta: AtomVisualMetadata;
    boxH9: Float32Array | readonly number[];
    initialPositionsNm?: Float64Array | Float32Array;
  }): void {
    const { posBuf, simStateBuf, meta, boxH9, initialPositionsNm } = params;
    this.livePosBuf = posBuf;
    this.liveSimStateBuf = simStateBuf;
    this.nAtoms = meta.nAtoms;
    this.visualMeta = meta;
    this.isScrubbing = false;
    this.lastBoxH9.set(boxH9.slice(0, 9));

    if (initialPositionsNm) {
      this.cachedPositionsForFocus = Float32Array.from(initialPositionsNm);
    }

    // Track which atoms have covalent bonds (for Ball-and-Stick / Licorice sizing)
    const bondedMask = new Uint8Array(meta.nAtoms);
    const nBonds = Math.floor(meta.bondPairs.length / 2);
    for (let k = 0; k < nBonds; k++) {
      const a = meta.bondPairs[2 * k]!;
      const b = meta.bondPairs[2 * k + 1]!;
      if (a < meta.nAtoms) bondedMask[a] = 1;
      if (b < meta.nAtoms) bondedMask[b] = 1;
    }

    // Build VisualAtom buffer (48 bytes / atom = 3 * vec4)
    const visAb = new ArrayBuffer(Math.max(1, meta.nAtoms) * 48);
    const visF32 = new Float32Array(visAb);
    const visU32 = new Uint32Array(visAb);
    for (let i = 0; i < meta.nAtoms; i++) {
      const aname = meta.atomNames[i] ?? 'X';
      const rname = meta.resNames[i] ?? 'UNK';
      const mass = Number(meta.massesAmu[i] ?? 12.0);
      const elem = inferElement(aname, mass);
      const spec = getElementVisual(elem);
      const isSolv = meta.isSolvent ? meta.isSolvent[i]! : isSolventResidueName(rname) ? 1 : 0;

      const base = i * 12;
      visF32[base + 0] = spec.rgbDark[0];
      visF32[base + 1] = spec.rgbDark[1];
      visF32[base + 2] = spec.rgbDark[2];
      visF32[base + 3] = spec.vdwRadiusNm;

      visF32[base + 4] = spec.rgbLight[0];
      visF32[base + 5] = spec.rgbLight[1];
      visF32[base + 6] = spec.rgbLight[2];
      visF32[base + 7] = bondedMask[i]! ? 1.0 : 0.0;

      visU32[base + 8] = isSolv;
      visU32[base + 9] = Math.max(0, meta.resIds[i] ?? 0) >>> 0;
      visU32[base + 10] = 0; // flags
      visU32[base + 11] = 0;
    }

    this.visualAtomBuf?.destroy();
    this.visualAtomBuf = this.device.createBuffer({
      label: 'render_visual_atoms',
      size: visAb.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.device.queue.writeBuffer(this.visualAtomBuf, 0, visAb);

    // Build BondPair buffer (16 bytes / bond)
    this.nBonds = nBonds;
    const bondU32 = new Uint32Array(Math.max(1, nBonds) * 4);
    for (let k = 0; k < nBonds; k++) {
      const a = meta.bondPairs[2 * k]!;
      const b = meta.bondPairs[2 * k + 1]!;
      const isSolvA = meta.isSolvent ? meta.isSolvent[a]! : isSolventResidueName(meta.resNames[a] ?? '') ? 1 : 0;
      const isSolvB = meta.isSolvent ? meta.isSolvent[b]! : isSolventResidueName(meta.resNames[b] ?? '') ? 1 : 0;
      bondU32[k * 4 + 0] = a;
      bondU32[k * 4 + 1] = b;
      bondU32[k * 4 + 2] = isSolvA && isSolvB ? 1 : 0;
      bondU32[k * 4 + 3] = 0;
    }
    this.bondBuf?.destroy();
    this.bondBuf = this.device.createBuffer({
      label: 'render_bonds',
      size: bondU32.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.device.queue.writeBuffer(this.bondBuf, 0, bondU32);

    // Allocate scrub buffer matching exact AtomPosDF layout (32 bytes / atom)
    this.scrubPosBuf?.destroy();
    this.scrubPosBuf = this.device.createBuffer({
      label: 'render_scrub_pos',
      size: Math.max(1, meta.nAtoms) * 32,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });

    this.rebuildBindGroups();
    this.camera.fitBox(this.lastBoxH9);
    // If there are bonds, default nicely to Ball-and-Stick; monatomic fluids (e.g. Argon) look best in Spacefill
    if (nBonds === 0 && this.visOptions.representation === 'ball_and_stick') {
      this.visOptions.representation = 'spacefill';
    }
  }

  private rebuildBindGroups(): void {
    if (!this.livePosBuf || !this.liveSimStateBuf || !this.visualAtomBuf || !this.bondBuf || !this.scrubPosBuf || !this.scrubBoxBuf) {
      return;
    }
    const d = this.device;
    const makeSphereBg = (uBuf: GPUBuffer, pBuf: GPUBuffer) =>
      d.createBindGroup({
        layout: this.sphereBgl,
        entries: [
          { binding: 0, resource: { buffer: uBuf } },
          { binding: 1, resource: { buffer: pBuf } },
          { binding: 2, resource: { buffer: this.visualAtomBuf! } },
        ],
      });
    const makeBondBg = (uBuf: GPUBuffer, pBuf: GPUBuffer) =>
      d.createBindGroup({
        layout: this.bondBgl,
        entries: [
          { binding: 0, resource: { buffer: uBuf } },
          { binding: 1, resource: { buffer: pBuf } },
          { binding: 2, resource: { buffer: this.visualAtomBuf! } },
          { binding: 3, resource: { buffer: this.bondBuf! } },
        ],
      });

    this.bgSphereLiveAll = makeSphereBg(this.uniformBuf, this.livePosBuf);
    this.bgSphereLiveSolute = makeSphereBg(this.uniformBufSolute, this.livePosBuf);
    this.bgSphereLiveSolvent = makeSphereBg(this.uniformBufSolvent, this.livePosBuf);
    this.bgBondLiveAll = makeBondBg(this.uniformBuf, this.livePosBuf);
    this.bgBondLiveSolute = makeBondBg(this.uniformBufSolute, this.livePosBuf);
    this.bgBondLiveSolvent = makeBondBg(this.uniformBufSolvent, this.livePosBuf);
    this.bgBoxLive = d.createBindGroup({
      layout: this.boxBgl,
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuf } },
        { binding: 1, resource: { buffer: this.liveSimStateBuf, offset: 0, size: 48 } },
      ],
    });

    this.bgSphereScrubAll = makeSphereBg(this.uniformBuf, this.scrubPosBuf);
    this.bgSphereScrubSolute = makeSphereBg(this.uniformBufSolute, this.scrubPosBuf);
    this.bgSphereScrubSolvent = makeSphereBg(this.uniformBufSolvent, this.scrubPosBuf);
    this.bgBondScrubAll = makeBondBg(this.uniformBuf, this.scrubPosBuf);
    this.bgBondScrubSolute = makeBondBg(this.uniformBufSolute, this.scrubPosBuf);
    this.bgBondScrubSolvent = makeBondBg(this.uniformBufSolvent, this.scrubPosBuf);
    this.bgBoxScrub = d.createBindGroup({
      layout: this.boxBgl,
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuf } },
        { binding: 1, resource: { buffer: this.scrubBoxBuf, offset: 0, size: 48 } },
      ],
    });
  }

  /** Switches viewport into historical frame scrub mode without mutating live physics GPU state. */
  setScrubFrame(positionsNm: Float32Array, boxH9: Float32Array): void {
    if (!this.scrubPosBuf || !this.scrubBoxBuf || this.nAtoms === 0) return;
    const posDf = new Float32Array(this.nAtoms * 8);
    const nCopy = Math.min(this.nAtoms, Math.floor(positionsNm.length / 3));
    for (let i = 0; i < nCopy; i++) {
      posDf[i * 8 + 0] = positionsNm[i * 3 + 0]!;
      posDf[i * 8 + 1] = positionsNm[i * 3 + 1]!;
      posDf[i * 8 + 2] = positionsNm[i * 3 + 2]!;
    }
    this.device.queue.writeBuffer(this.scrubPosBuf, 0, posDf);

    const boxCols = new Float32Array(12);
    boxCols[0] = boxH9[0] ?? 3; boxCols[1] = boxH9[1] ?? 0; boxCols[2] = boxH9[2] ?? 0;
    boxCols[4] = boxH9[3] ?? 0; boxCols[5] = boxH9[4] ?? 3; boxCols[6] = boxH9[5] ?? 0;
    boxCols[8] = boxH9[6] ?? 0; boxCols[9] = boxH9[7] ?? 0; boxCols[10] = boxH9[8] ?? 3;
    this.device.queue.writeBuffer(this.scrubBoxBuf, 0, boxCols);

    this.lastBoxH9.set(boxH9.slice(0, 9));
    this.cachedPositionsForFocus = positionsNm.slice();
    this.isScrubbing = true;
  }

  /** Exits scrub mode and resumes direct zero-copy reading of live GPU `pos_buf`. */
  clearScrubFrame(): void {
    this.isScrubbing = false;
  }

  setVisOptions(patch: Partial<ViewportVisOptions>): void {
    this.visOptions = { ...this.visOptions, ...patch };
  }

  getVisOptions(): ViewportVisOptions {
    return { ...this.visOptions };
  }

  updateLiveBoxH(boxH6: readonly [number, number, number, number, number, number]): void {
    const [lx, ly, lz, xy, xz, yz] = boxH6;
    this.lastBoxH9[0] = lx; this.lastBoxH9[1] = 0; this.lastBoxH9[2] = 0;
    this.lastBoxH9[3] = xy; this.lastBoxH9[4] = ly; this.lastBoxH9[5] = 0;
    this.lastBoxH9[6] = xz; this.lastBoxH9[7] = yz; this.lastBoxH9[8] = lz;
  }

  handleCameraEvent(ev: CameraInputEvent): CameraSnapshot {
    const hCss = this.heightPx / this.dpr;
    switch (ev.kind) {
      case 'orbit':
        this.camera.orbit(ev.dx, ev.dy);
        break;
      case 'pan':
        this.camera.pan(ev.dx, ev.dy, hCss);
        break;
      case 'zoom':
        this.camera.zoom(ev.delta);
        break;
      case 'fit_box':
        this.camera.fitBox(this.lastBoxH9);
        break;
      case 'center_solute':
        this.focusOnSelection((i) => {
          if (!this.visualMeta) return false;
          return this.visualMeta.isSolvent
            ? this.visualMeta.isSolvent[i] === 0
            : !isSolventResidueName(this.visualMeta.resNames[i] ?? '');
        });
        break;
      case 'focus_residue':
        this.visOptions.highlightResidueId = ev.residueId;
        this.focusOnSelection((i) => this.visualMeta?.resIds[i] === ev.residueId);
        break;
      case 'snap_axis':
        this.camera.snapAxis(ev.axis);
        break;
    }
    return this.camera.getSnapshot(hCss);
  }

  private focusOnSelection(predicate: (atomIdx: number) => boolean): void {
    const pos = this.cachedPositionsForFocus;
    if (!pos || !this.visualMeta) {
      this.camera.fitBox(this.lastBoxH9);
      return;
    }
    let sx = 0, sy = 0, sz = 0, cnt = 0;
    for (let i = 0; i < this.nAtoms; i++) {
      if (predicate(i)) {
        sx += pos[i * 3 + 0]!;
        sy += pos[i * 3 + 1]!;
        sz += pos[i * 3 + 2]!;
        cnt++;
      }
    }
    if (cnt === 0) {
      this.camera.fitBox(this.lastBoxH9);
      return;
    }
    const cx = sx / cnt;
    const cy = sy / cnt;
    const cz = sz / cnt;
    let maxR = 0.25;
    for (let i = 0; i < this.nAtoms; i++) {
      if (predicate(i)) {
        const r = Math.hypot(pos[i * 3 + 0]! - cx, pos[i * 3 + 1]! - cy, pos[i * 3 + 2]! - cz);
        if (r > maxR) maxR = r;
      }
    }
    this.camera.focusPoint([cx, cy, cz], maxR);
  }

  getCameraSnapshot(): CameraSnapshot {
    return this.camera.getSnapshot(this.heightPx / this.dpr);
  }

  private writeUniforms(widthPx: number, heightPx: number, themeOverride?: 'dark' | 'publication'): void {
    const aspect = widthPx / Math.max(1, heightPx);
    const view = this.camera.getViewMatrix();
    const proj = this.camera.getProjMatrix(aspect);
    const repCode =
      this.visOptions.representation === 'spacefill'
        ? 0
        : this.visOptions.representation === 'ball_and_stick'
          ? 1
          : 2;
    const isLight = (themeOverride ?? this.visOptions.theme) === 'publication' ? 1.0 : 0.0;
    const hlRes = this.visOptions.highlightResidueId !== null ? this.visOptions.highlightResidueId : -1.0;
    const bg: [number, number, number, number] =
      isLight > 0.5 ? [1.0, 1.0, 1.0, 1.0] : [11 / 255, 14 / 255, 20 / 255, 1.0];

    const writeBuf = (buf: GPUBuffer, passMode: number) => {
      const data = new Float32Array(RENDER_UNIFORM_BYTES / 4);
      data.set(view, 0);
      data.set(proj, 16);
      data[32] = repCode;
      data[33] = this.visOptions.atomScale;
      data[34] = this.visOptions.solventOpacity;
      data[35] = passMode;
      data[36] = isLight;
      data[37] = hlRes;
      data[38] = performance.now() * 0.001;
      data[39] = 0;
      data[40] = bg[0];
      data[41] = bg[1];
      data[42] = bg[2];
      data[43] = bg[3];
      this.device.queue.writeBuffer(buf, 0, data);
    };

    writeBuf(this.uniformBuf, 0);
    writeBuf(this.uniformBufSolute, 1);
    writeBuf(this.uniformBufSolvent, 2);
  }

  private encodeScenePass(
    encoder: GPUCommandEncoder,
    colorView: GPUTextureView,
    depthView: GPUTextureView,
    clearColor: GPUColor,
  ): void {
    const pass = encoder.beginRenderPass({
      colorAttachments: [
        {
          view: colorView,
          loadOp: 'clear',
          storeOp: 'store',
          clearValue: clearColor,
        },
      ],
      depthStencilAttachment: {
        view: depthView,
        depthClearValue: 1.0,
        depthLoadOp: 'clear',
        depthStoreOp: 'store',
      },
    });

    if (this.nAtoms > 0 && this.bgSphereLiveAll && this.bgSphereScrubAll) {
      const useScrub = this.isScrubbing;
      const solvOp = this.visOptions.solventOpacity;
      const twoPassTranslucency = solvOp > 0.01 && solvOp < 0.99;

      if (!twoPassTranslucency) {
        // Single fast opaque pass (solvent either 100% opaque or culled at vertex stage)
        pass.setPipeline(this.sphereOpaquePipe);
        pass.setBindGroup(0, useScrub ? this.bgSphereScrubAll! : this.bgSphereLiveAll!);
        pass.draw(6, this.nAtoms, 0, 0);

        if (this.nBonds > 0 && this.visOptions.representation !== 'spacefill') {
          pass.setPipeline(this.bondOpaquePipe);
          pass.setBindGroup(0, useScrub ? this.bgBondScrubAll! : this.bgBondLiveAll!);
          pass.draw(120, this.nBonds, 0, 0);
        }
      } else {
        // Pass 1: Opaque solute
        pass.setPipeline(this.sphereOpaquePipe);
        pass.setBindGroup(0, useScrub ? this.bgSphereScrubSolute! : this.bgSphereLiveSolute!);
        pass.draw(6, this.nAtoms, 0, 0);

        if (this.nBonds > 0 && this.visOptions.representation !== 'spacefill') {
          pass.setPipeline(this.bondOpaquePipe);
          pass.setBindGroup(0, useScrub ? this.bgBondScrubSolute! : this.bgBondLiveSolute!);
          pass.draw(120, this.nBonds, 0, 0);
        }

        // Pass 2: Translucent solvent (depth test enabled, depth write disabled)
        pass.setPipeline(this.sphereBlendPipe);
        pass.setBindGroup(0, useScrub ? this.bgSphereScrubSolvent! : this.bgSphereLiveSolvent!);
        pass.draw(6, this.nAtoms, 0, 0);

        if (this.nBonds > 0 && this.visOptions.representation !== 'spacefill') {
          pass.setPipeline(this.bondBlendPipe);
          pass.setBindGroup(0, useScrub ? this.bgBondScrubSolvent! : this.bgBondLiveSolvent!);
          pass.draw(120, this.nBonds, 0, 0);
        }
      }

      if (this.visOptions.showPbcBox) {
        pass.setPipeline(this.boxWirePipe);
        pass.setBindGroup(0, useScrub ? this.bgBoxScrub! : this.bgBoxLive!);
        pass.draw(24, 1, 0, 0);
      }
    }

    pass.end();
  }

  /** Renders a complete-step boundary frame directly from live GPU `pos_buf` with zero copies. */
  renderFrame(): void {
    if (!this.depthTex) return;
    const now = performance.now();
    if (this.lastRenderTs > 0) {
      const dt = now - this.lastRenderTs;
      this.frameTimesMs.push(dt);
      if (this.frameTimesMs.length > 90) {
        this.frameTimesMs.shift();
      }
    }
    this.lastRenderTs = now;
    this.totalFramesRendered++;

    this.writeUniforms(this.widthPx, this.heightPx);
    const tex = this.ctx.getCurrentTexture();
    const isLight = this.visOptions.theme === 'publication';
    const clearColor: GPUColor = isLight
      ? { r: 1.0, g: 1.0, b: 1.0, a: 1.0 }
      : { r: 11 / 255, g: 14 / 255, b: 20 / 255, a: 1.0 };

    const enc = this.device.createCommandEncoder({ label: 'zero_copy_3d_render' });
    this.encodeScenePass(enc, tex.createView(), this.depthTex.createView(), clearColor);
    this.device.queue.submit([enc.finish()]);
  }

  resetPerfStats(): void {
    this.frameTimesMs = [];
    this.lastRenderTs = 0;
    this.totalFramesRendered = 0;
  }

  getPerfStats(): RenderPerformanceStats {
    if (this.frameTimesMs.length === 0) {
      return { fps: 0, frameCount: this.totalFramesRendered, avgFrameMs: 0, maxFrameMs: 0 };
    }
    const sum = this.frameTimesMs.reduce((a, b) => a + b, 0);
    const avg = sum / this.frameTimesMs.length;
    const max = Math.max(...this.frameTimesMs);
    return {
      fps: avg > 0 ? 1000 / avg : 0,
      frameCount: this.totalFramesRendered,
      avgFrameMs: avg,
      maxFrameMs: max,
    };
  }

  /**
   * Renders a high-DPI PNG (up to 4K `3840x2160`) offscreen on the shared GPUDevice,
   * optionally with transparent or white publication background and a calibrated nm scale bar.
   */
  async exportPng(opts: PngExportOptions): Promise<Blob> {
    const w = Math.max(64, Math.min(3840, Math.round(opts.width)));
    const h = Math.max(64, Math.min(2160, Math.round(opts.height)));
    const theme = opts.theme ?? this.visOptions.theme;
    const transparent = Boolean(opts.transparent);

    const colorTex = this.device.createTexture({
      label: 'export_png_color',
      size: [w, h],
      format: this.format,
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });
    const depthTex = this.device.createTexture({
      label: 'export_png_depth',
      size: [w, h],
      format: 'depth24plus',
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });

    const bytesPerRow = Math.ceil((w * 4) / 256) * 256;
    const readBuf = this.device.createBuffer({
      label: 'export_png_readback',
      size: bytesPerRow * h,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });

    try {
      this.writeUniforms(w, h, theme);
      const clearColor: GPUColor = transparent
        ? { r: 0, g: 0, b: 0, a: 0 }
        : theme === 'publication'
          ? { r: 1.0, g: 1.0, b: 1.0, a: 1.0 }
          : { r: 11 / 255, g: 14 / 255, b: 20 / 255, a: 1.0 };

      const enc = this.device.createCommandEncoder({ label: 'export_png_pass' });
      this.encodeScenePass(enc, colorTex.createView(), depthTex.createView(), clearColor);
      enc.copyTextureToBuffer({ texture: colorTex }, { buffer: readBuf, bytesPerRow }, [w, h]);
      this.device.queue.submit([enc.finish()]);

      await readBuf.mapAsync(GPUMapMode.READ);
      const mapped = new Uint8Array(readBuf.getMappedRange());
      const rgba = new Uint8ClampedArray(w * h * 4);
      const isBgra = this.format === 'bgra8unorm' || this.format === 'bgra8unorm-srgb';

      for (let y = 0; y < h; y++) {
        const srcRow = y * bytesPerRow;
        const dstRow = y * w * 4;
        for (let x = 0; x < w; x++) {
          const s = srcRow + x * 4;
          const d = dstRow + x * 4;
          if (isBgra) {
            rgba[d + 0] = mapped[s + 2]!;
            rgba[d + 1] = mapped[s + 1]!;
            rgba[d + 2] = mapped[s + 0]!;
            rgba[d + 3] = mapped[s + 3]!;
          } else {
            rgba[d + 0] = mapped[s + 0]!;
            rgba[d + 1] = mapped[s + 1]!;
            rgba[d + 2] = mapped[s + 2]!;
            rgba[d + 3] = mapped[s + 3]!;
          }
        }
      }
      readBuf.unmap();

      const off = new OffscreenCanvas(w, h);
      const ctx2d = off.getContext('2d');
      if (!ctx2d) {
        throw new Error('Failed to create 2D OffscreenCanvas for PNG export.');
      }
      ctx2d.putImageData(new ImageData(rgba, w, h), 0, 0);

      if (opts.showScaleBar) {
        this.drawScaleBar(ctx2d, w, h, theme);
      }

      return await off.convertToBlob({ type: 'image/png' });
    } finally {
      readBuf.destroy();
      colorTex.destroy();
      depthTex.destroy();
      // Restore live viewport uniforms
      this.writeUniforms(this.widthPx, this.heightPx);
    }
  }

  private drawScaleBar(
    ctx2d: OffscreenCanvasRenderingContext2D,
    w: number,
    h: number,
    theme: 'dark' | 'publication',
  ): void {
    const nmPerPx = this.camera.getNmPerCssPixel(h);
    const targetBarPx = Math.max(80, Math.round(w * 0.14));
    const rawNm = targetBarPx * nmPerPx;
    const niceSteps = [0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0];
    let niceNm = niceSteps[0]!;
    for (const s of niceSteps) {
      if (Math.abs(s - rawNm) < Math.abs(niceNm - rawNm)) niceNm = s;
    }
    const barPx = Math.max(40, Math.round(niceNm / Math.max(1e-6, nmPerPx)));
    const scale = Math.max(1, h / 720);
    const pad = Math.round(28 * scale);
    const barH = Math.max(4, Math.round(5 * scale));
    const x0 = w - pad - barPx;
    const y0 = h - pad - barH;

    const fg = theme === 'publication' ? '#0F172A' : '#F1F5F9';
    const bg = theme === 'publication' ? 'rgba(255,255,255,0.82)' : 'rgba(11,14,20,0.72)';

    ctx2d.fillStyle = bg;
    ctx2d.fillRect(x0 - 12 * scale, y0 - 26 * scale, barPx + 24 * scale, 38 * scale);
    ctx2d.fillStyle = fg;
    ctx2d.fillRect(x0, y0, barPx, barH);
    ctx2d.font = `600 ${Math.round(14 * scale)}px "JetBrains Mono", Consolas, monospace`;
    ctx2d.textAlign = 'center';
    ctx2d.fillText(`${niceNm} nm`, x0 + barPx * 0.5, y0 - 8 * scale);
  }

  destroy(): void {
    this.depthTex?.destroy();
    this.uniformBuf.destroy();
    this.uniformBufSolute.destroy();
    this.uniformBufSolvent.destroy();
    this.visualAtomBuf?.destroy();
    this.bondBuf?.destroy();
    this.scrubPosBuf?.destroy();
    this.scrubBoxBuf?.destroy();
  }
}
