<p align="center">
  <img src="./docs/assets/virialmd-logo.jpeg" alt="VirialMD Logo" width="420" />
</p>

<h1 align="center">VirialMD</h1>

<p align="center">
  <strong>Open-Source Browser-Based WebGPU Molecular Dynamics (MD) Simulation &amp; Analysis Platform</strong><br />
  Apache-2.0 &bull; 100% Local-First (Zero Cloud Keys Required) &bull; Clean-Room Scientific Implementation
</p>

---

## Overview

**VirialMD** runs deterministic, mixed-precision Molecular Dynamics directly on your local GPU inside the browser via **WebGPU (WGSL compute shaders)**, parses standard **GROMACS** (`.gro`/`.top`/`.itp`/`.mdp`) and **LAMMPS** (`.data`/`.in`) inputs in Rust/WASM, renders molecules at high frame rates via **true zero-copy GPU buffer sharing** (`OffscreenCanvas` inside a dedicated Compute Web Worker), analyzes trajectories in Rust/WASM matching **`MDAnalysis 2.9.0`** conventions, and optionally syncs SHA-256 verified binary checkpoints (`VMDCHK01`) and `Range`-streamed quantized trajectories (`VMDTRJ01`) to a self-hostable Cloudflare Worker + D1 + Backblaze B2 backend.

> **Clean-Room Scientific Policy:** VirialMD is written cleanly from published scientific literature and mathematical specifications under Apache-2.0. Zero source code is copied or translated from GROMACS (LGPL) or LAMMPS (GPL); local double-precision `gmx_d`, `lmp`, and `MDAnalysis 2.9.0` installations are used exclusively as black-box differential test oracles.

## Architecture

```mermaid
flowchart LR
  UI["apps/web\nViewport-First Svelte Workbench\n(Local-First IndexedDB/OPFS + uPlot)"]
  Worker["Compute + Render Web Worker\n(Single GPUDevice + OffscreenCanvas)"]
  Physics["packages/wgsl-physics\nDouble-Float WGSL Compute\nCell/CSR Verlet • Bonded • SETTLE/SHAKE/LINCS • SPME"]
  Render["packages/renderer\nZero-Copy 3D WebGPU Viewport\nSpacefill / Ball-and-Stick / Licorice / 4K PNG"]
  IO["packages/wasm-io\nRust/WASM GROMACS & LAMMPS\nParsers + VMDCHK01 / VMDTRJ01"]
  Analysis["packages/wasm-analysis\nMDAnalysis 2.9.0 Matched Observables\ng(r) • MSD/D • RMSD/RMSF • Rg • H-Bonds • SASA"]
  Cloud["apps/worker (Optional)\nCloudflare Worker + D1 + B2 + AI Summary Proxy"]

  UI -- "postMessage (Control / ~14 Hz Telemetry)" --> Worker
  Worker --> Physics
  Physics -- "Zero-copy pos_hi & sim_state GPUBuffers" --> Render
  UI --> IO
  UI --> Analysis
  UI -. "Optional opt-in same-origin /api/*" .-> Cloud
```

## Key Capabilities

- **Mixed-Precision Deterministic WebGPU Physics (`packages/wgsl-physics`):**
  - Emulated `hi/lo` double-float coordinates, velocities, Verlet references, force sums, and two-pass deterministic tree reductions guarded against shader compiler fast-math contraction (`TwoSum` + Veltkamp `TwoProd` runtime self-test).
  - Deterministic Cell List + Compact CSR Full Verlet Neighbor List (in-place Ciura Shell sort, dynamic capacity growth, minimum-image Verlet skin trigger, GPU diagnostics watchdog, strictly $\le 8$ storage buffers/stage and $\le 16\text{ KiB}$ shared memory).
  - Force-switch / Potential-shift / Force-shift LJ, Reaction-Field / Cutoff / DSF / **Power-of-2 Stockham 3D FFT SPME**, atom-centric CSR bonded terms (`funct` 1/2/3/4/5/9 + 1-4 pairs + exclusions), **SETTLE / SHAKE-RATTLE / LINCS** with explicit constraint virials, **V-rescale / Langevin OBABO** thermostats, and **Isotropic C-rescale / Anisotropic Triclinic Parrinello–Rahman** barostats.
- **Viewport-First 3D Workbench (`packages/renderer` + `apps/web`):**
  - Zero-copy instanced **Spacefill**, **Ball-and-Stick**, and **Licorice** rendering reading live `pos_hi` on the shared `GPUDevice` at complete-step boundaries via Worker `rAF`.
  - Orthorhombic & triclinic PBC unit-cell wireframe, solvent opacity/hide filter, residue highlight overlay, orbit/pan/zoom + XYZ axis gizmo, Dark Lab (`#0B0E14`) + Light White Publication Mode with up to **4K PNG (+ calibrated nm scale bar)** and **WebM** capture.
  - **3 Built-In One-Click Presets** (*Liquid Argon NVE*, *Rigid SPC/E Water NPT*, *Solvated Alanine Dipeptide*) + drag-and-drop folder/file uploader, interactive $U(r)/F(r)$ cutoff preview, high-FPS `uPlot` Canvas telemetry, Wake Lock management, live `[XX.XX ps] VirialMD` tab title, `Cmd/Ctrl + K` Command Palette, and GPU Health Pill with one-click **"Copy GPU Diagnostics"** JSON export.
- **Rust/WASM Trajectory Analysis Suite (`packages/wasm-analysis`):**
  - Exact spherical-shell $g(r)$ + running coordination number, PBC-unwrapped all-origin windowed MSD + draggable OLS self-diffusion $D$, Kabsch/Horn quaternion-aligned unweighted RMSD & mean-aligned-reference RMSF (click spikes to highlight residues in 3D), mass-weighted $R_g$, geometric H-bond counts, Shrake–Rupley SASA, Flyvbjerg–Petersen recursive block-averaging error bars, and automatic MSER equilibration-window exclusion.
- **100% Local-First Persistence + Optional Cloud Sync & Summary AI Copilot (`apps/worker`):**
  - Works offline out-of-the-box with zero cloud credentials (`Local Only` via IndexedDB `virialmd_local_v1` + automatic `> 32 MiB` OPFS spillover).
  - Optional self-hostable same-origin `/api/*` Cloudflare Worker + D1 + Backblaze B2 backend with Pure Web Crypto auth (`PBKDF2-SHA256` 100k iterations, `HMAC-SHA256` `HttpOnly; SameSite=Lax` JWTs, CSRF `Origin` checks), explicit `Take Over Session` lock takeover, two-phase immutable checkpoints (`409 Conflict` + orphan cleanup), multipart uploads (`ETag` CORS), zero-buffering `Range` trajectory streaming, and a summary-only `/api/ai/interpret` proxy (rejecting raw coordinates with HTTP `400`).

## Monorepo Layout (`@virialmd/*`)

- `packages/wgsl-physics` — WGSL compute shaders, double-float math, integrators, potentials, constraints, SPME, and `WebGPUMDEngine`.
- `packages/wasm-io` — Rust/WASM GROMACS & LAMMPS parsers (in-memory virtual file maps), `VMDCHK01` binary checkpoints, and `VMDTRJ01` quantized trajectory codecs.
- `packages/wasm-analysis` — Rust/WASM trajectory observables matching `MDAnalysis 2.9.0` conventions.
- `packages/renderer` — Zero-copy WebGPU 3D molecular viewport sharing the Compute Worker `GPUDevice`.
- `apps/web` — Svelte 5 + Vite Viewport-First Scientific Workbench UI and Local-First persistence.
- `apps/worker` — Optional self-hostable Cloudflare Worker + D1 + Backblaze B2 cloud sync and summary-level AI proxy.

## Quick Start (100% Local-First — Zero Cloud Keys Required)

**Prerequisites:** Node.js `>= 22`, `pnpm >= 10`, Rust (`rustup target add wasm32-unknown-unknown`), and [`wasm-pack`](https://rustwasm.github.io/wasm-pack/installer/).

```bash
pnpm install && pnpm dev
```

On the first run, `pnpm dev` automatically compiles missing Rust/WASM bundles (`@virialmd/wasm-io` and `@virialmd/wasm-analysis`) via `scripts/ensure-wasm.mjs` and starts the local Vite dev server with zero cloud credentials. Open `http://127.0.0.1:5173` in a WebGPU-capable Chromium/Chrome/Edge browser and click any of the 3 built-in presets (*Liquid Argon NVE*, *Rigid SPC/E Water NPT*, *Solvated Alanine Dipeptide*) to launch live GPU MD within seconds.

For explicit builds:

```bash
pnpm build:wasm                       # Compile Rust/WASM bundles only
pnpm build                            # Full workspace build (WASM + TypeScript + apps/web dist/)
```

### Verification Commands

```bash
pnpm typecheck      # TypeScript + svelte-check across all packages & E2E tests
pnpm test:phase1    # Double-float self-test, Argon 1,372 vs gmx_d & lmp, 10k-step NVE drift
pnpm test:phase2a   # Rust parsers, SPC/E water & Alanine Dipeptide SETTLE/SHAKE/RF, NVT/NPT 3σ
pnpm test:phase2b   # Stockham 3D FFT, SPME vs gmx_d & lmp, LINCS, Wigner-Seitz MIC, Triclinic PR NPT
pnpm test:phase3    # Local-First IDB/OPFS, Worker D1/S3 sync, bitwise & cross-adapter resume, Range scrubbing
pnpm test:phase4    # MDAnalysis 2.9.0 parity, 10k-atom >= 60 FPS GPU rendering, Local-First Workbench & AI proxy
```

## CI & Testing Scope

VirialMD uses a single unified codebase on `main` across local hardware, production deployments, and GitHub Actions. Because hosted `ubuntu-24.04` runners are CPU-only and execute without production secrets, CI (`CI=true`, `VIRIALMD_FORCE_FALLBACK=1`) applies intentional engineering trade-offs for runner hardware limits, setup speed, and hermetic service isolation while keeping core physics parity, WASM analysis parity, and bitwise determinism strictly enforced:

| Component / Aspect | Local / Production | GitHub Actions CI |
| :--- | :--- | :--- |
| **WebGPU Adapter** | Hardware GPU (`isFallbackAdapter: false`) | Linux Vulkan SwiftShader (`VIRIALMD_FORCE_FALLBACK=1`) on CPU-only `ubuntu-24.04` runners |
| **Render Loop Pacing** | Full interactive cadence (`6.2 ms` / ~160 FPS) | Auto-throttled to `200 ms` (~5 FPS) on fallback adapters to prevent CPU compute starvation |
| **Scientific Oracles** | Live double-precision `gmx_d`, `lmp`, and `MDAnalysis 2.9.0` | Identical live `gmx_d`, `lmp`, and `MDAnalysis 2.9.0` (stdlib `math.erfc` bisection avoids `scipy` install overhead) |
| **Differential Physics & FFT** | Full step-0/1/2 parity (`F/E/W`), quadrant-reduced Stockham 3D FFT, `1e-6` dihedrals | Identical single-step force/energy/virial & SPME parity; `propRb9`/`imp24` dihedral tolerance set to `1e-4` for SwiftShader `atan2` precision |
| **Long-Horizon & FPS Gates** | `1k`–`28k`-step trajectories, 3σ/3.5σ NVT/NPT ensembles, hardware-to-software resume, 10k-atom `>= 60 FPS` | Scaled step budgets (`8`–`200` steps) with identical conservation, constraint, and `0` bit-diff checks; 28k-step ensemble & 10k-atom FPS gates skipped for CI runtime budgets |
| **Cloud Sync & AI Services** | Local-First by default, or live Cloudflare Worker/D1, Backblaze B2, and upstream LLM via secrets | Hermetic `wrangler dev --local` + local D1, in-process SigV4 S3 server, and `AI_MOCK_MODE=1` to avoid external dependencies and secret exposure |

For the full gate-by-gate matrix, runner configuration details, and commands to reproduce either profile locally, see [`docs/ci-environment.md`](./docs/ci-environment.md).

## Optional Self-Hosting (Cloudflare Pages / Workers / D1 + Backblaze B2)

VirialMD runs 100% locally without any backend. If you want cross-machine checkpoint sync, `Range`-streamed cloud trajectories, or the summary-only AI Copilot proxy, deploy `apps/web` and `apps/worker` on the **same origin** (so `HttpOnly; Secure; SameSite=Lax` session cookies work cleanly without cross-site cookie issues):

1. **Create a Private Backblaze B2 Bucket + S3-Compatible App Key:**
   - Create a private bucket (e.g., `virialmd-data`) and an Application Key scoped strictly to that bucket.
   - Apply the **CORS** and **24-hour incomplete-multipart lifecycle** rules from [`apps/worker/b2-cors-lifecycle.json`](./apps/worker/b2-cors-lifecycle.json) (replacing `https://your-virialmd-domain.example` with your production origin):
     - **CORS (`PUT`, `HEAD`):** Allows browser direct presigned uploads with `AllowedHeaders: ["content-type", "content-md5", "x-amz-*"]` and critically **`ExposeHeaders: ["ETag"]`** so the browser can read part `ETag`s for Worker-orchestrated `CompleteMultipartUpload`.
     - **Lifecycle (`abort-incomplete-multipart-24h`):** Sets `AbortIncompleteMultipartUpload.DaysAfterInitiation = 1` (24 hours) so interrupted multi-part trajectory uploads never leak orphaned B2 storage.
   - Downloads (`GET`/`HEAD` with HTTP `Range`) stream with zero buffering through the Cloudflare Worker, keeping B2 keys private and benefiting from zero egress fees under the Cloudflare–Backblaze Bandwidth Alliance.

2. **Provision Cloudflare D1 & Apply SQL Migrations:**
   ```bash
   cd apps/worker
   wrangler d1 create virialmd
   # Copy the returned database_id into apps/worker/wrangler.toml
   wrangler d1 migrations apply virialmd --remote
   ```

3. **Configure Worker Secrets & Deploy (`apps/worker`):**
   Update `B2_REGION`, `B2_BUCKET`, and `AI_MOCK_MODE = "false"` (if enabling a live upstream LLM) in [`apps/worker/wrangler.toml`](./apps/worker/wrangler.toml), then set secrets via Wrangler:
   ```bash
   wrangler secret put JWT_SECRET            # >= 32 bytes CSPRNG hex/base64
   wrangler secret put B2_ENDPOINT           # e.g. https://s3.us-west-004.backblazeb2.com
   wrangler secret put B2_ACCESS_KEY_ID
   wrangler secret put B2_SECRET_ACCESS_KEY
   wrangler secret put ALLOWED_ORIGIN        # e.g. https://md.yourdomain.org
   # Optional: summary-only AI Copilot upstream (raw coordinates are always rejected with HTTP 400)
   wrangler secret put AI_API_URL
   wrangler secret put AI_API_KEY
   wrangler deploy
   ```

4. **Deploy Frontend on Cloudflare Pages (Same Origin):**
   - Build static assets with `pnpm install --frozen-lockfile && pnpm build:wasm && pnpm --filter @virialmd/web build` (output directory: `apps/web/dist`).
   - Attach the `virialmd-worker` route to `https://md.yourdomain.org/api/*` on the same domain serving Cloudflare Pages.
   - For local full-stack development, run `pnpm --filter @virialmd/worker dev` and start Vite with `VIRIALMD_API_PROXY_TARGET=http://127.0.0.1:8787 pnpm dev`.

## Measured Hardware GPU Benchmarks & Accuracy (NVIDIA GeForce RTX 3050 Laptop GPU)

All physics, accuracy, and rendering benchmarks below were measured on real hardware WebGPU (`nvidia/ampere`, Chromium WebGPU, `isFallbackAdapter: false`) with zero GPU watchdog flags:

| System & Ensemble | Atoms | Physics / Integrator | Measured Throughput | Verified Numerical / Rendering Gate |
| :--- | :---: | :--- | :---: | :--- |
| **Liquid Argon NVE** (`dt = 1 fs`) | 1,372 | `hi/lo` DF • Force-switch LJ • VV | **113.95 ns/day** | 10k-step secular drift **`1.73e-9`**, `F_L2 = 7.45e-7`, `E_pot = 7.20e-8`, `W_Frob = 4.86e-6` vs `gmx_d` |
| **Rigid SPC/E Water NPT** (`dt = 2 fs`) | 3,600 | Reaction-Field • SETTLE • V/C-rescale | **50.75 ns/day** | `F_L2 = 4.42e-7`, `W_post1 = 1.61e-6`, density `z = 1.70`, SETTLE `2.68e-9 nm` vs `gmx_d` |
| **Solvated Alanine Dipeptide** (`dt = 2 fs`) | 790 | SPME `32³` • LINCS `all-bonds` • SETTLE | **26.73 ns/day** | 5k-step LINCS **`4.71e-13 nm`** / **`1.11e-14 nm/ps`**, SPME `F_L2 = 9.56e-7`, `W_FD = 2.28e-6` |
| **Triclinic Anisotropic PR NPT** (`dt = 1.5 fs`) | 1,536 | SPME `32³` • Wigner-Seitz MIC • PR | **29.01 ns/day** | `T z = 1.22`, `P z = 0.37`, `ρ z = 2.03` vs `gmx_d`; Wigner-Seitz `0 / 4,096` errors |
| **10k-Atom Live 3D Rendering** (`dt = 1 fs`) | **10,000** | Zero-Copy Worker `rAF` + Active MD | **159.40 FPS** (`25.57 ns/day` active) | **`0` main-thread long tasks > 50 ms** (`maxLongTaskMs = 0 ms`, `6.27 ms/frame`) |
| **Trajectory Analysis (`wasm-analysis`)** | 132 (48 fr) | Rust/WASM vs. `MDAnalysis 2.9.0` | `< 50 ms` | `g(r) 2.76e-8`, `MSD 1.82e-8`, `D 5.38e-9`, `RMSD 1.16e-6`, `RMSF 3.71e-7`, `Rg 1.76e-7`, H-bonds **`245 == 245`** |

## Documentation

- [`ARCHITECTURE.md`](./ARCHITECTURE.md) — Frozen WGSL buffer layouts, physical constants, virial & triclinic box $\mathbf{H}$ conventions, D1 SQL schema, and validation gates.
- [`docs/ci-environment.md`](./docs/ci-environment.md) — CI execution scope, SwiftShader trade-offs, hermetic service mocks, and gate-by-gate comparison against local hardware-GPU runs.
- [`PROGRESS.md`](./PROGRESS.md) — Preflight tool versions, WebGPU adapter limits, exact measured gate metrics across Phases 1–4, and driver caveats.
- [`CONTRIBUTING.md`](./CONTRIBUTING.md) — Clean-Room contribution policy and contributor lanes.
- [`SECURITY.md`](./SECURITY.md) — Auth, CSRF, B2 presigning, and vulnerability disclosure policy.
- [`CITATION.cff`](./CITATION.cff) — BibTeX citation metadata.
