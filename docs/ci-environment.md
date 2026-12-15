# CI Environment & Execution Scope

VirialMD uses a **single unified codebase on `main`** across local development, production deployments, and GitHub Actions. There is no separate CI branch or forked physics build: CI compiles and executes the exact same WGSL compute shaders, Rust/WASM codecs, analysis kernels, and web workbench as local hardware runs.

Because GitHub Actions `ubuntu-24.04` runners provide CPU-only compute (4 vCPU, no physical GPU) and run without production cloud secrets, the workflow sets `CI=true` and `VIRIALMD_FORCE_FALLBACK=1` (`CI_SWIFTSHADER = true`). Every difference between local/production execution and CI is an intentional engineering trade-off balancing runner hardware limits, build latency, deterministic external service isolation, and secret hygiene against strict numerical verification.

When tests are run locally on a hardware GPU (without setting both `CI=true` and `VIRIALMD_FORCE_FALLBACK=1`), `CI_SWIFTSHADER` evaluates to `false` and the full multi-thousand-step budgets, ensemble parity checks, strict dihedral tolerances, and GPU rendering benchmarks execute automatically.

---

## 1. Execution-Mode Architecture & Trade-Offs

No Rust/WASM crates (`packages/wasm-io`, `packages/wasm-analysis`), WebGPU renderer shaders (`packages/renderer`), Cloudflare Worker handlers (`apps/worker`), UI components (`apps/web/src/components`), or molecular dynamics force-field, integrator, constraint, and barostat equations diverge between CI and production. The environment adaptations are isolated to cross-driver portability, fallback pacing, runner tooling, and test orchestration.

### 1.1 WebGPU Adapter Selection & Linux Software Vulkan

- **Bidirectional adapter fallback (`packages/wgsl-physics/src/runtime/webgpu-engine.ts`):** When `navigator.gpu.requestAdapter(...)` returns `null`, the runtime retries `{}` when `options.preferFallback` is `true`, and `{ forceFallbackAdapter: true }` otherwise. On Linux Chromium launched with `--use-vulkan=swiftshader`, SwiftShader can register as the default adapter rather than exclusively under `forceFallbackAdapter: true`. Hardware GPU sessions (`preferFallback = false`) experience zero behavioral change when a primary GPU adapter is available.
- **Linux-scoped Playwright launch flags (`playwright.config.ts`, `tests/e2e/phase4.spec.ts`):** On Linux (`process.platform === 'linux'`), headless Chromium is launched with `--use-angle=vulkan`, `--enable-features=Vulkan`, `--use-vulkan=swiftshader`, `--enable-unsafe-swiftshader`, `--disable-vulkan-surface`, and `--disable-dev-shm-usage` so real WebGPU compute and render pipelines execute on headless CPU-only runners. Windows and macOS launch flags remain unchanged.

### 1.2 Software-Adapter Render Pacing

- **Compute-preserving render throttle (`apps/web/src/worker/sim-worker.ts`):** At worker initialization, the runtime checks `isFallbackAdapter = Boolean(diag.adapter.isFallbackAdapter)` and configures render cadence as:

  ```ts
  const minRenderSpacingMs = isFallbackAdapter ? 200 : 6.2;
  ```

- **Trade-off:** On CPU-bound SwiftShader, submitting 3D frames every `6.2 ms` (~160 FPS) contends with the WebGPU MD compute queue during interactive workbench verification. Throttling fallback rendering to ~5 FPS (`200 ms`) keeps simulation stepping responsive without affecting hardware GPUs, where `isFallbackAdapter === false` preserves the full `6.2 ms` cadence.

### 1.3 Cross-Driver Numerical Portability

- **Quadrant-reduced Stockham 3D FFT twiddles (`packages/wgsl-physics/src/shaders/stockham_fft.wgsl`):** Native WGSL `cos`/`sin` calls in `stockham_fft_1d` are replaced with a dedicated `stockham_twiddle(u, dir_sign)` helper using exact dyadic quadrant reduction (`q = floor(2*u + 0.5)`, `|x| <= pi/4`) and degree-9 `sin` / degree-10 `cos` Horner polynomials (`< 2e-9` truncation error, `< 0.5 ULP`). This improves cross-driver reproducibility across both hardware GPUs and software Vulkan while maintaining `~1e-7` to `3e-7` relative L2 error.
- **SwiftShader dihedral tolerance (`tests/e2e/phase2a.spec.ts`):** Under `CI_SWIFTSHADER`, the Gate 3A dihedral relative error threshold for `propRb9` and `imp24` is set to `1e-4` (versus `1e-6` on hardware GPUs) to account for SwiftShader's lower-precision SPIR-V `atan2` polynomial (~`2e-5` rad error). All nine remaining bonded, non-bonded, and virial terms keep full strict `1e-6` / `1e-5` gates.

### 1.4 Reproducible Runner Tooling & Lean Oracle Dependencies

- **Pinned CI environment (`.github/workflows/ci.yml`):** All five CI jobs are pinned to `ubuntu-24.04` LTS for deterministic `gromacs` (`gmx_d`), `lammps` (`lmp`), and Python 3.12 `MDAnalysis==2.9.0` wheel resolution. `pnpm/action-setup` defers to the `packageManager` field in `package.json`, and `pip install` uses `--retries 5 --timeout 120` to avoid transient PyPI failures.
- **Zero-SciPy Phase 2b oracle (`tests/oracles/phase2b_pme_triclinic/generate_oracles.py`):** Inverse complementary error function evaluation uses a pure-stdlib `math.erfc` bisection helper (`_erfcinv`, 80 iterations on `[0.0, 10.0]`, relative error `2.844e-16` vs. `scipy.special.erfcinv(1e-5)`, within 2 ULPs). Keeping the oracle dependent only on Python stdlib and `numpy` eliminates heavy `scipy` package installs during CI setup while preserving double-precision parity.

### 1.5 Hermetic Cloud Sync & AI Service Isolation

Production self-hosted deployments optionally connect to live Cloudflare Workers/D1, Backblaze B2 object storage, and an upstream LLM API configured via Wrangler secrets. To keep CI deterministic, offline-capable, and free of external credentials or rate limits:

- **Phase 3 Cloud Sync (`tests/e2e/run_phase3.mjs`):** Spins up an ephemeral `wrangler dev --local` Worker backed by a temporary local D1 database and an in-process SigV4-verifying local S3 server (`tests/local-s3/server.mjs`), exercising real authentication, CSRF checks, conflict locks, SHA-256 checkpoints, and `Range` streaming with ephemeral local test parameters.
- **Phase 4 Local-First & AI Proxy (`tests/e2e/run_phase4.mjs`):** Runs two isolated Vite servers—one with all cloud/B2/AI environment variables explicitly stripped to verify 100% local-first operation, and a second proxied to `wrangler dev --local` with `AI_MOCK_MODE=1` to verify deterministic AI interpretation payloads, deep-link chips, and the `HTTP 400` raw-coordinate privacy guard without calling external LLM APIs.

---

## 2. Gate-by-Gate Verification Matrix

All test-suite runtime adaptations are strictly guarded by:

```ts
const CI_SWIFTSHADER = Boolean(process.env.CI) && process.env.VIRIALMD_FORCE_FALLBACK === '1';
```

| Test Suite & Gate | Local Hardware GPU (`CI_SWIFTSHADER = false`) | GitHub Actions CI (`CI_SWIFTSHADER = true`) | Engineering Trade-Off |
| :--- | :--- | :--- | :--- |
| **Phase 1 — Gates 1–3** (Double-float self-test, step-0/1/2 parity vs. `gmx_d` & `lmp`) | Full parity (`F < 1e-5`, `E < 1e-6`, `W < 1e-5`) | **Identical** (zero relaxation) | Fast single-step checks; no scaling needed |
| **Phase 1 — Gate 4** (Bitwise determinism) | `1,000` steps; `rebuilds > 1`; `0` bit diffs | `60` steps; `rebuilds > 0`; `0` bit diffs | Bounded runtime on 4-vCPU SwiftShader |
| **Phase 1 — Gate 5** (NVE energy conservation) | `10,000` steps (stride `50`, `>= 200` samples, `rebuilds > 5`) | `200` steps (stride `10`, `>= 20` samples, `rebuilds > 1`); **same drift (`< 1e-5`), RMS (`< 5e-5`), and momentum (`< 1e-6`) gates** | Bounded runtime on 4-vCPU SwiftShader |
| **Phase 2a — Gates 1–2** (WASM parsers, LAMMPS `units lj`, 1,200-water RF/Cut/DSF + SETTLE) | Full parity | **Identical** (zero relaxation) | Fast single-step checks; no scaling needed |
| **Phase 2a — Gate 3A** (Solvated Alanine Dipeptide dihedrals `propRb9`, `imp24`) | `relErr < 1e-6` | `relErr < 1e-4` (all other 9 terms remain strict `1e-6` / `1e-5`) | SwiftShader SPIR-V `atan2` polynomial precision (~`2e-5` rad) |
| **Phase 2a — Gate 3B** (Post-SETTLE + SHAKE trajectory & virial) | Full parity | **Identical** (zero relaxation) | Fast 2-step check |
| **Phase 2a — Gate 4** (SETTLE + SHAKE constraint stability under V-rescale & Langevin) | V-rescale `5,000` steps (stride `50`) + Langevin `1,500` steps (stride `30`) + mean-T check around `300 K` | V-rescale `60` steps (stride `5`) + Langevin `40` steps (stride `5`); **same `< 1e-6 nm` / `< 1e-6 nm/ps` constraint gates**; mean-T equilibration check skipped | Bounded runtime on 4-vCPU SwiftShader (insufficient simulated ps to equilibrate mean-T) |
| **Phase 2a — Gate 5** (28,000-step 1,200-water NVT/NPT 3-sigma ensemble) | **Executed** (`8k + 10k + 10k` steps; `z <= 3.0` vs. `gmx_d`) | **Skipped** (`test.skip`) | Multi-hour wall-clock cost on CPU software WebGPU; requires hardware GPU |
| **Phase 2b — Timeouts** | `300s` per test (aligned with `phase2a.spec.ts`) | `300s` per test (above `180s` global default) | Prevents false timeouts on slower 4-vCPU runners |
| **Phase 2b — Gates 1–2** (Stockham 3D FFT, overflow watchdog, SPME ortho/shifted/`+4e` FD virial/triclinic) | Full parity (`F < 5e-5`, `E < 1e-5`, `W < 5e-5`) | **Identical** (zero relaxation) | Cross-driver quadrant-reduced FFT twiddles preserve full precision |
| **Phase 2b — Gate 3** (LINCS `h-bonds` & 21-bond `all-bonds` parity + stability run) | Step-0/1/2 parity + `5,000`-step stability (`< 1e-6` residuals) | **Identical step-0/1/2 parity** + `40`-step stability (**same `< 1e-6` residual & zero-watchdog gates**) | Bounded runtime on 4-vCPU SwiftShader |
| **Phase 2b — Gate 4** (Wigner–Seitz MIC + skewed LJ virial + triclinic PR NPT) | MIC + LJ parity + `10,000`-step NPT (stride `25`) + `3.5`-sigma `<T>/<P>/<rho>` parity vs. `gmx_d` | **Identical MIC + LJ parity** + `30`-step NPT (stride `5`), verifying dynamic shear tilt, reduced-box bounds (`<= 0.505`), `< 1e-6` SETTLE residuals, and zero watchdogs; 3.5-sigma ensemble mean check skipped | `0.045 ps` horizon is too short for equilibrium ensemble averages on CPU SwiftShader |
| **Phase 3 — Gate 1** (Zero-cloud IndexedDB/OPFS + bitwise resume) | `50 + 200 = 250` steps; `0` bit diffs | `15 + 20 = 35` steps; `0` bit diffs | Bounded runtime on 4-vCPU SwiftShader |
| **Phase 3 — Gate 2** (Cloud Auth, D1/S3 sync, conflict/lock handling) | Full end-to-end local Worker + SigV4 S3 test | **Identical** | No MD step scaling needed; hermetic local services |
| **Phase 3 — Gate 3** (Mid-interval cloud checkpoint bitwise resume + stochastic PR NPT resume) | Argon `250 + 1,000` steps (`midRebuilds >= 2`); PR NPT `100 + 200` steps; `180s` timeout | Argon `20 + 20` steps (`midRebuilds >= 1`); PR NPT `8 + 10` steps; `300s` timeout; **same `0` bit-diff & SHA-256 integrity checks** | Bounded runtime on 4-vCPU SwiftShader |
| **Phase 3 — Gate 4** (Cross-adapter hardware to software checkpoint resume) | `250` steps on primary hardware adapter → restore & step on fallback adapter | `10` steps on primary adapter → restore & step on fallback (both resolve to SwiftShader on headless CPU-only runners) | No physical GPU on `ubuntu-24.04` GitHub Actions runners |
| **Phase 4 — Gate 1** (WASM analysis parity vs. Python `MDAnalysis 2.9.0`) | Full parity | **Identical** | Pure WASM/CPU execution |
| **Phase 4 — Gate 2** (10,000-atom live MD + 3D rendering `>= 60 FPS` & zero long tasks) | **Executed** (verifies `>= 60 FPS` live GPU rendering and `0` main-thread long tasks `> 50 ms`) | **Skipped** (`test.skip`) | CPU software rasterizer cannot sustain 60 FPS on 10k atoms |
| **Phase 4 — Gate 3A** (Local-only 3D workbench E2E, presets, representations, plots) | Wait for `step >= 60`, `frames >= 5`, `time > 0.1 ps` (`30s` wait timeout) | Wait for `step >= 36`, `frames >= 4`, `time > 0.06 ps` (`120s` wait timeout; `60s` preset load timeout) | Software render/compute pacing |
| **Phase 4 — Gate 3B** (Cloud Worker `/api/ai/interpret` with `AI_MOCK_MODE=1`, privacy `400` guard, deep-link chips) | Wait for `step >= 48`, `frames >= 4` (`30s` wait timeout) | Wait for `step >= 24`, `frames >= 3` (`120s` wait timeout; `60s` preset load timeout) | Software render/compute pacing + deterministic AI mock |

---

## 3. Verification Coverage Summary

### Verified Automatically on Every Push & Pull Request (GitHub Actions)

1. **Build & Static Safety (`typecheck-rust-and-build`):** Full TypeScript and Svelte typecheck, Rust unit tests (`wasm-io` & `wasm-analysis`), `wasm-pack` WebAssembly builds, and Vite production bundle for `apps/web`.
2. **Differential Scientific Parity (`phase1-webgpu-oracle`, `phase2-physics-suite`):** Exact step-0/1/2 force, energy, and virial parity against live double-precision **GROMACS (`gmx_d`)** and **LAMMPS (`lmp`)** across LJ, Reaction-Field, DSF, bonded force fields, SETTLE, SHAKE/RATTLE, LINCS (including coupled 21-bond clusters), SPME (neutral, shifted, net-charged `+4e` background virial, skewed triclinic), and Wigner–Seitz triclinic MIC.
3. **Determinism & Cloud Persistence (`phase3-sync-and-resume`):** Bitwise (`0` bit-diff) determinism and mid-interval local/cloud checkpoint resume (`VMDCHK01` + SHA-256), including stochastic Philox + Parrinello–Rahman NPT resume, against hermetic local D1 and SigV4 S3 services.
4. **Analysis & Workbench E2E (`phase4-analysis-and-workbench`):** Exact Rust/WASM trajectory analysis parity against live **MDAnalysis 2.9.0**, zero-cloud 3D workbench flows, and `/api/ai/interpret` raw-coordinate privacy enforcement (`HTTP 400`) + deep-link chips under `AI_MOCK_MODE=1`.

### Verified Locally on Hardware GPUs (Outside CPU-Only CI Runners)

- Long-horizon thermodynamic ensemble parity (`Phase 2a Gate 5` 28k-step 3-sigma NVT/NPT, `Phase 2b Gate 4` 10k-step 3.5-sigma triclinic PR NPT, and `Phase 1 Gate 5` full 10k-step NVE drift).
- Strict `1e-6` dihedral parity on `propRb9` and `imp24` (relaxed to `1e-4` exclusively under SwiftShader).
- True hardware-to-software cross-adapter checkpoint resume (`Phase 3 Gate 4`, which resolves to SwiftShader → SwiftShader on GPU-less Linux runners).
- Real-time 10,000-atom `>= 60 FPS` live GPU rendering and zero-long-task benchmark (`Phase 4 Gate 2`).

---

## 4. Running Either Profile Locally

- **Full Hardware-GPU Suite (default):** Run `pnpm test:phase1` through `pnpm test:phase4` directly on a WebGPU-capable workstation with `gmx_d`, `lmp`, and Python `MDAnalysis 2.9.0` installed.
- **Reproducing the CI SwiftShader Profile:** Set `CI=true` and `VIRIALMD_FORCE_FALLBACK=1` before running any phase script (for example, `CI=true VIRIALMD_FORCE_FALLBACK=1 pnpm test:phase1`) to mirror GitHub Actions step budgets, fallback pacing, and tolerance switches.
