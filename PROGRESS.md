# VirialMD Progress Log

> **Last Updated:** 2026-12-15  
> **Current Phase:** **Phase 4 COMPLETE** (Zero-Copy 3D WebGPU Renderer, Rust/WASM `MDAnalysis 2.9.0`-Matched Trajectory Analysis Suite, Svelte 5 + Vite Viewport-First Scientific Workbench, Summary-Only `/api/ai/interpret` Copilot Proxy, Open-Source GitHub Actions CI & Hardware Benchmark Documentation — All `cargo test`, `wasm-pack`, `pnpm typecheck`, `@virialmd/web build`, `pnpm test:phase1`, `pnpm test:phase2a`, `pnpm test:phase2b`, `pnpm test:phase3`, and `pnpm test:phase4` Gates Passed 100% Consecutively)  
> **Next Milestone:** **`v0.1.0` Open-Source Release Ready** — *Hardening audit complete; ready for user confirmation & GitHub publish*

---

## 1. Environment & Toolchain Inventory

**Host Machine:** Microsoft Windows 11 Pro 10.0.26300 (64-bit) | Intel Core i5-11400H (6C/12T) | 15.7 GB RAM  
**GPUs Present:** NVIDIA GeForce RTX 3050 Laptop GPU (driver `32.0.15.7657`), Intel(R) UHD Graphics (driver `30.0.101.2079`)

### 1.1 Toolchain & Oracle Inventory

| Tool / Dependency | Phase Needed | Status | Version / Path / Notes |
| :--- | :---: | :---: | :--- |
| **GROMACS `gmx_d` (double precision)** | Phase 1+ | **PASS** | `2023.3-Ubuntu_2023.3_1ubuntu3` (**Precision: double**, SSE4.1) via `wsl -d Ubuntu -- gmx_d` (`/usr/bin/gmx_d`) |
| **GROMACS `gmx` (mixed precision)** | Phase 1+ | **PASS** | `2023.3-Ubuntu_2023.3_1ubuntu3` (Precision: mixed) via `wsl -d Ubuntu -- gmx` (`/usr/bin/gmx`) |
| **LAMMPS `lmp`** | Phase 1+ | **PASS** | `7 Feb 2024 - Update 1` (`20240207`, includes `lj/gromacs`) via `wsl -d Ubuntu -- lmp` (`/usr/bin/lmp`) |
| **Node.js** | Phase 1+ | **PASS** | `v22.14.0` |
| **pnpm** | Phase 1+ | **PASS** | `10.28.0` |
| **Python + NumPy + MDAnalysis** | Phase 1 / 4 | **PASS** | Host Windows `python` (`Python 3.12.1`): `numpy 1.26.4`, `MDAnalysis 2.9.0`, `scipy 1.15.3` |
| **Playwright Chromium WebGPU** | Phase 1+ | **PASS** | `@playwright/test 1.66.0` + bundled Playwright Chromium `v1259` assigned to **NVIDIA RTX 3050** (`channel: 'chromium'`, `--enable-unsafe-webgpu --ignore-gpu-blocklist`) |
| **Rust (`rustc` / `cargo`) & `wasm-pack`** | Phase 2a+ | **PASS** | `rustc 1.100.1` (`20ddd0171 2026-11-25`), `cargo 1.100.1`, targets: `wasm32-unknown-unknown`, `x86_64-pc-windows-msvc`; `wasm-pack 0.15.1` |
| **Wrangler** | Phase 3 | **PASS** | `4.58.0` |
| **Docker** | Phase 3 (opt.) | MISSING | Optional for MinIO container. Phase 3 uses our SigV4-verifying local S3 server (`tests/local-s3/`) unless Docker Desktop is installed (`choco install docker-desktop`). |

### 1.2 Logged Playwright Chromium WebGPU Adapter Info & Limits

#### Active Primary Hardware Adapter (Playwright Bundled Chromium `v1259`, NVIDIA RTX 3050)
- **`adapter.info`:**
  - `vendor`: `"nvidia"`
  - `architecture`: `"ampere"`
  - `device`: `""`
  - `description`: `""`
  - `isFallbackAdapter`: `false`
  - `requestDevice()`: **Succeeded**
- **`adapter.limits`:**
  - `maxStorageBufferBindingSize`: `2,147,483,644` bytes (~2 GiB)
  - `maxBufferSize`: `2,147,483,648` bytes (2 GiB)
  - `maxStorageBuffersPerShaderStage`: `16`
  - `maxComputeWorkgroupStorageSize`: `32,768` bytes (32 KiB)
  - `maxComputeInvocationsPerWorkgroup`: `1024`
  - `maxComputeWorkgroupSizeX / Y / Z`: `1024 / 1024 / 64`
  - `maxComputeWorkgroupsPerDimension`: `65535`

#### Secondary Adapters Available on Host (For Phase 3 Cross-Adapter Verification)
- **Intel Integrated GPU (`channel: 'chrome'`, Chrome `158.0.8127.108`):** `vendor: "intel"`, `architecture: "gen-12lp"`, `isFallbackAdapter: false` (`maxStorageBuffersPerShaderStage: 16`, `maxComputeInvocationsPerWorkgroup: 1024`).
- **Software Fallback (`forceFallbackAdapter: true`):** `vendor: "google"`, `architecture: "swiftshader"`, `isFallbackAdapter: true` (`maxStorageBufferBindingSize: 1,073,741,824` B, `maxStorageBuffersPerShaderStage: 10`, `maxComputeWorkgroupStorageSize: 32,768` B, `maxComputeInvocationsPerWorkgroup: 256`).

---

## 2. Known Environment & Driver Caveats

1. **Host Download Interceptor on `.bin` / `application/octet-stream`:** On this Windows host, browser `fetch()` requests to `.bin` URLs with `Content-Type: application/octet-stream` are intercepted to HTTP `204 No Content` (0 bytes) by a host download monitor. The Phase 1 Playwright Vite harness serves the lossless IEEE-754 `f64` oracle bundle via `/__oracle/init-bundle.json` (base64-encoded inside JSON), and Phase 3 Worker/S3 checkpoint & trajectory routes use custom media types (`application/vnd.virialmd.checkpoint` / `.chk`, `application/vnd.virialmd.trajectory` / `.trj`) to avoid interception cleanly.
2. **GROMACS `.edr` Menu Order & Full-Precision Extraction:** `gmx_d energy` emits columns in internal `.edr` menu order (row-major `Vir-XX, Vir-XY, Vir-XZ, Vir-YY, Vir-YZ, Vir-ZZ`) rather than stdin order. Oracle scripts parse `@ sN legend "..."` dynamically with `gmx_d energy -dp`, and read binary double-precision `.trr` frames via an IEEE-754 big-endian XDR reader (`float64`, avoiding `MDAnalysis` `Timestep` `float32` downcasting).
3. **LAMMPS `nktv2p` Constant Difference:** LAMMPS `units real` uses 7-digit `nktv2p = 68568.415` vs. CODATA 2018 `16.6053906717`, yielding an expected `1.16e-7` relative virial difference between double-precision GROMACS `gmx_d` and LAMMPS `lmp` (while forces match to `1.33e-13` and potential energy to `4.83e-15`).
4. **WGSL Reserved Keywords, Integer Literals & Static Bindings:** `enable`, `meta`, and `active` are WGSL reserved keywords (avoided via `do_rebuild` in `reduce_ctrl.wgsl`, `kind_mult` in `common_types.wgsl`, and `is_active` in `stockham_fft.wgsl`). Dawn rejects `-2147483648i` (written `-2147483647i - 1i` in `pme_spme.wgsl`), and any shader invoking `df_add` / `no_opt` statically references `@binding(0)` (`SimUniforms.zero_u32`) and must bind `uniforms` at slot `0`.
5. **SwiftShader Resource Ceiling:** SwiftShader reports `maxStorageBuffersPerShaderStage: 10` and `maxComputeInvocationsPerWorkgroup: 256`; all Phase 1, Phase 2a, and Phase 2b shaders remain strictly within $\le 8$ storage buffers/stage, $\le 256$ invocations/workgroup, and $\le 16\text{ KiB}$ shared memory (`8.5 KiB` overall peak; Phase 2b shaders peak at `8.0 KiB` in `stockham_fft.wgsl`).
6. **GROMACS `md-vv` `continuation = yes` & Step-0 Pressure Conventions:** Under `integrator = md-vv`, setting `continuation = yes` shifts step-0 velocities by a half-step before output (`max |v(0) - v0| ~ 0.64 nm/ps`); single-step differential oracles omit `continuation = yes` and assert `max |trr[0].v - v0| < 1e-11`. Additionally, at step 0 without a prior half-step, GROMACS `md-vv` reports step-0 unconstrained `.edr` Pressure using $K(t_0 + \Delta t/2)$, whereas at step $\ge 1$ it uses exact full-step $K(t_n)$ and $\mathbf{W}(n) = \mathbf{W}_{\text{force}}(n) + 2\mathbf{W}_{\text{cpos}}(n \to n+1)$. Periodic impropers (`funct = 4`) are reported separately as `Per.-Imp.-Dih.` (`Per. Imp. Dih.`) in `gmx_d energy`.
7. **LAMMPS Default Translational DOF, `units lj` `norm yes` & `pair_modify table 0`:** LAMMPS `compute thermo_temp` subtracts 3 translational COM DOFs by default ($N_{\text{dof}} = 3N - N_c - 3$, handled in `lammps.rs` via `CommMode::Linear` for $N > 1$), and `units lj` defaults to `thermo_modify norm yes` (per-atom `pe`/`ke`). Default LAMMPS `lj/cut/coul/long` enables a 12-bit lookup table (`table 12`) that introduces quantization error in finite-difference virials; Phase 2b LAMMPS Ewald oracles set `pair_modify ... table 0`.
8. **Double-Float Precision for Cancellation-Prone Coulomb, Bonds & Rigid Constraints:** Unshifted `coul/cut` and `coul/dsf` over 1,200 waters cancel $\sim 30\times$, requiring 1-step double-float Newton `inv_r` refinement plus double-float Cody (1969) `erfc_cody_df` / `erf_cody_df` on short excluded bonds to prevent coherent GPU ULP bias. Storing `BondParam`, `SettleParam`, `ShakeBondParam`, and `LincsBond` target bond lengths in hi/lo double-float removes `f32` `r0` truncation error (Solvated Ala bond energy error `1.057e-7`, `W_post0` $< 5\times 10^{-6}$, SHAKE/LINCS position residuals $< 4\times 10^{-13}\text{ nm}$).
9. **Net-Charged (`Q_tot != 0`) Ewald Background Virial in GROMACS 2023.3 & LAMMPS:** Direct central finite-difference thermodynamic virial checks ($\mathbf{W}_{\alpha\beta} = -\partial E/\partial \varepsilon_{\alpha\beta}$) on both 1-ion and 1,540-atom $+4e$ systems verify the exact thermodynamic identity $\mathbf{W}_{\text{bg}} = +E_{\text{bg}}\mathbf{I}$ (matching $-\partial E_{\text{long}}/\partial \varepsilon$ to `1.56e-9` and Euler's theorem $\operatorname{Tr}(\mathbf{W}) = E_{\text{tot}}$ to `1e-8`). LAMMPS `ewald` omits $\mathbf{W}_{\text{bg}}$ (`0`), and GROMACS 2023.3 adds $(2/V)E_{\text{bg}}\mathbf{I}$ instead of $E_{\text{bg}}\mathbf{I}$ in `ewald_charge_correction`. VirialMD implements exact thermodynamic $\mathbf{W}_{\text{bg}} = +E_{\text{bg}}\mathbf{I}$ and validates directly against finite-difference $-\partial E_{\text{long}}/\partial \varepsilon$ (`2.61e-6`).
10. **Coupled 21-Bond LINCS Backbone Convergence & Leapfrog vs. `md-vv` Shadow Temperature:** On `all-bonds` Alanine Dipeptide, the 21-bond heavy-atom coupling matrix has spectral radius $\rho(A) = 0.664$, so single-pass `lincs-order = 8` leaves `~1.45e-3 nm/ps` velocity residual; VirialMD's multi-sweep `lincs_vel` converges to $\le 10^{-10}\text{ nm/ps}$ (`1.88e-11 nm/ps` after 5,000 steps) and the `gmx_d` oracle uses `lincs-order = 24, lincs-iter = 4` with tangent-projected `v0`. For anisotropic Parrinello–Rahman NPT, GROMACS requires leapfrog `md` (`+O(\Delta t^2)` half-step shadow temperature) whereas VirialMD integrates via `md-vv` (`-O(\Delta t^2)` full-step shadow temperature); $\Delta t = 1.5\text{ fs}$ keeps both within `2.0 sigma`.
11. **Pre-Force Barostat Ordering & NPT Kinetic Re-Reduction for Bitwise Mid-Interval Resume:** In `WebGpuEngine.encodeOneVVStep`, executing barostat box/COM scaling prior to neighbor displacement check + force evaluation (and re-reducing $K(v_{\text{scaled}})$ via `evalKinOnly` + `reduceKinPass2NoInc` after V-rescale when barostatting) guarantees `force_buf` and `sim_state.kin_*` at every checkpoint boundary $T$ match deterministic resume reconstruction to 0 bits—verified on both NVE (`T=250 -> 1250`) and stochastic V-rescale + anisotropic Parrinello–Rahman NPT (`T=100 -> 300`, `0` bit diffs).
12. **`aws4fetch` Query Presigning & Deterministic Phase 2a Oracle Seeding:** For Backblaze B2-compatible SigV4 presigned `PUT`/`UploadPart` URLs, `apps/worker/src/s3.ts` appends `X-Amz-Expires=900` and `X-Amz-Content-Sha256=UNSIGNED-PAYLOAD` explicitly before calling `aws.sign(url, { method: 'PUT', aws: { signQuery: true } })`, signing only `host` while preserving CORS `ETag` exposure. Phase 2a GROMACS `V-rescale` `.mdp` templates pin explicit `ld-seed` values (with `-ntomp 1` on equilibration) so oracle snapshots are fully deterministic across runs.
13. **Phase 4 `MDAnalysis 2.9.0` Normalization, SASA Quadrature & Host `59.94 Hz` Panel VSync:** `MDAnalysis 2.9.0` `InterRDF` normalizes NPT variable-box histograms by $V_{\text{avg}} = \frac{1}{F}\sum_f V_f$ (`rdf.rs` matches to `2.758e-8`), and without optional `tidynamics` installed `EinsteinMSD(..., fft=False)` executes exact direct all-origin windowed MSD (`msd.rs` matches to `1.815e-8`). Shrake–Rupley SASA defaults to `4096` golden-spiral Fibonacci points so overlapping symmetric/asymmetric dimers achieve `< 2.6e-4` relative error (`< 1e-3` gate). On this laptop's `59.94 Hz` built-in panel (`60000/1001 Hz`), default vsync caps Chromium `rAF` at `59.94 FPS` (0 dropped frames); `tests/e2e/phase4.spec.ts` launches Chromium with `--disable-frame-rate-limit --disable-gpu-vsync` while `apps/web/src/worker/sim-worker.ts` enforces a `>= 6.2 ms` (`~160 FPS`) swapchain pacing floor and exclusive Worker `rAF` ownership of `renderFrame()` + `ctx.configure()` on resize so D3D12 swapchains stay completely stable without mailbox saturation.

---

## 3. Phase 1 Measured Quantitative Gate Results (`pnpm test:phase1`)

**Adapter:** `nvidia / ampere` (RTX 3050 Laptop GPU, `isFallbackAdapter: false`)  
**Benchmark System:** Equilibrated liquid Argon ($N = 1372$, $T = 94.4\text{ K}$, $\rho = 1.374\text{ g/cm}^3$, $L = 4.046105\text{ nm} > 3 r_{\text{list}} = 3.6\text{ nm}$, $r_{\text{switch}} = 0.9\text{ nm}$, $r_c = 1.0\text{ nm}$, $r_{\text{skin}} = 0.2\text{ nm}$, Force-switch LJ, `DispCorr = no`, `comm-mode = None`)  
**Oracle Cross-Validation (`gmx_d` double vs. `lmp` `lj/gromacs`):** Force $L_2 = 1.277 \times 10^{-13}$, $E_{\text{pot}} = 8.885 \times 10^{-16}$, Virial Frobenius $= 1.162 \times 10^{-7}$.

| Phase 1 Gate | Required Threshold | Measured Value | Verdict |
| :--- | :--- | :--- | :---: |
| **Double-Float Contraction Self-Test** (`TwoSum`, Veltkamp `TwoProd`, bitwise `df_sub` antisymmetry, cumulative sum; 11 normal-`f32` vectors) | 100% pass, 0 bit errors | **11/11 PASS** (`veltkamp`) | **PASS** |
| **Small-Box Stencil Deduplication** ($n_\alpha = 1$, $L=2.2\text{ nm}$ & $n_\alpha = 2$, $L=2.6\text{ nm}$ vs. CPU `f64` $O(N^2)$) | $< 10^{-6}$ rel error | $n=1$: $F=3.23\times 10^{-7}, E=7.40\times 10^{-9}, W=2.80\times 10^{-8}$<br>$n=2$: $F=3.33\times 10^{-7}, E=1.96\times 10^{-9}, W=4.84\times 10^{-8}$ | **PASS** |
| **Dynamic CSR Neighbor Overflow Recovery** (init cap `4096` vs `204176` entries) | Auto-grow, 0 silent truncation, $E_{\text{pot}} < 10^{-6}$ | Grew `4096 -> 306264`, $E_{\text{pot}}$ err $= 7.134 \times 10^{-8}$, 0 overflow flags | **PASS** |
| **Single-Step Force Relative $L_2$ Error** (Step 0 vs. `gmx_d` & `lmp`) | $< 10^{-5}$ | **`6.964e-7`** (`gmx_d` & `lmp`); Step-1 VV: `7.407e-7` (`X`: `2.90e-12`, `V`: `4.04e-9`) | **PASS** |
| **Single-Step Potential Energy Relative Error** (Step 0 vs. `gmx_d` & `lmp`) | $< 10^{-6}$ | **`7.134e-8`** (`gmx_d` & `lmp`); Step-1 VV: `7.111e-8` | **PASS** |
| **Single-Step Virial Tensor Frobenius Error** ($\|\mathbf{W}-\mathbf{W}_{\text{ref}}\|_F/\|\mathbf{W}_{\text{ref}}\|_F$) | $< 10^{-5}$ | **`5.167e-6`** (`gmx_d`), **`5.123e-6`** (`lmp`); Step-1 VV: `5.784e-6` | **PASS** |
| **Determinism (Two 1,000-Step Runs, Same Adapter)** | 0 bit diffs in `pos_hi/lo` & `vel_hi/lo`, 0 watchdog flags | **0 / 10,976** pos words diff, **0 / 16,464** vel words diff, `rebuilds = 6 == 6`, 0 flags | **PASS** |
| **10,000-Step NVE Secular Energy Drift** ($|s \cdot T_{\text{run}} / E_0|$, $\Delta t = 1\text{ fs}$) | $< 10^{-5}$ | **`2.009e-8`** ($E_0 = -5502.05883$, $E_{10\text{k}} = -5502.05943\text{ kJ/mol}$) | **PASS** |
| **10,000-Step NVE RMS Energy Fluctuation** ($\sigma_E / |E_0|$) | $< 5 \times 10^{-5}$ | **`1.187e-7`** (momentum drift $= 2.23 \times 10^{-15}$, `56` rebuilds, `90.08 ns/day`) | **PASS** |
| **GPU Watchdog Flags** (`cell`, `nlist`, `pme`, `constraint`, `nan/inf`) | All `0` | **All `0`** across all 5 gates (max degree `163`) | **PASS** |

---

## 4. Phase 2a Measured Quantitative Gate Results (`pnpm test:phase2a`)

**Adapter:** `nvidia / ampere` (RTX 3050 Laptop GPU, `isFallbackAdapter: false`)  
**Regression Check (post-Phase 2a):** `pnpm typecheck` **PASS** (0 errors across all packages + tests); `pnpm test:phase1` **5/5 PASS** (`F_L2=6.892e-7`, `E_pot=7.375e-8`, `W_Frob=6.860e-6`, `0` bit diffs, NVE drift `3.243e-9`, `112.54 ns/day`).

### 4.1 Rust/WASM Parsers (`packages/wasm-io`, `cargo test` + `wasm-pack --target web`) & `units lj`

| Gate 1 Sub-Check | Required Threshold | Measured Value | Verdict |
| :--- | :--- | :--- | :---: |
| **Rust Unit Tests (`cargo test`)** | 100% pass, 0 warnings | **5/5 PASS** (`#include` virtual map, cyclic include rejection, file:line diagnostics, `comb-rule` 2 & 3, `gen-pairs`, `[ pairtypes ]`, `funct` 1/2/3/4/5/9, SHAKE clusters, LAMMPS `real`/`metal`/`lj`) | **PASS** |
| **WASM Bundle (`wasm-pack --target web`)** | Clean build + Playwright load | Built with `wasm-opt` (`4.13s`), loaded & validated inside Chromium Playwright | **PASS** |
| **LAMMPS `units lj` Reduced Liquid** ($N=256$, $L^*=6.8399$, $k_B=f=P_{\text{fac}}=1$ vs. `lmp`) | $F < 10^{-5}$, $E < 10^{-6}$, $T^* < 10^{-6}$, $W < 10^{-5}$ | $F_{L2} = \mathbf{6.230 \times 10^{-7}}$, $E_{\text{pot}}^* = \mathbf{1.478 \times 10^{-8}}$, $T^* = \mathbf{7.734 \times 10^{-16}}$, $W_F = \mathbf{2.597 \times 10^{-8}}$ | **PASS** |

### 4.2 Rigid SPC/E Water Box (1,200 Molecules, $N = 3,600$, $L = 3.30645\text{ nm} > 3 r_{\text{list}} = 3.24\text{ nm}$, Dense CSR `avgDeg = 522.5`, `maxDeg = 573`)

| Gate 2 Sub-Check | Required Threshold | Measured Value | Verdict |
| :--- | :--- | :--- | :---: |
| **Step-0 Unconstrained RF vs. `gmx_d`** ($r_c=0.9\text{ nm}$, $\varepsilon_{\text{rf}}=\infty$, `N_dof=7200`) | $F, W, P < 10^{-5}$; $E < 10^{-6}$ | $F_{L2}=\mathbf{4.345\times 10^{-7}}$, $E_{\text{LJ}}=\mathbf{1.256\times 10^{-7}}$, $E_{\text{CoulRF}}=\mathbf{1.329\times 10^{-7}}$, $E_{\text{pot}}=\mathbf{1.343\times 10^{-7}}$, $W_{\text{unc}}=\mathbf{9.057\times 10^{-8}}$, $P_{\text{norm}}=\mathbf{6.973\times 10^{-8}}$ | **PASS** |
| **Step-1 Post-SETTLE vs. `gmx_d md-vv`** (trajectory + separated constraint virial $2\mathbf{W}_{\text{cpos}}$ + raw `.edr` Pressure) | $X_1, E_1 < 10^{-6}$; $V_1, F_1, W, P < 10^{-5}$ | $X_1=\mathbf{1.263\times 10^{-9}}$, $V_1=\mathbf{1.177\times 10^{-6}}$, $F_1=\mathbf{4.437\times 10^{-7}}$, $E_1=\mathbf{1.297\times 10^{-7}}$, $W_{\text{post0}}=\mathbf{3.453\times 10^{-6}}$, $W_{\text{post1}}=\mathbf{1.730\times 10^{-6}}$, $P_{\text{post1}}=\mathbf{3.054\times 10^{-7}}$ | **PASS** |
| **Truncated Coulomb (`lj/cut/coul/cut`) vs. `lmp`** | $F, W < 10^{-5}$; $E < 10^{-6}$ | $F_{L2}=\mathbf{4.257\times 10^{-7}}$, $E_{\text{LJ}}=\mathbf{1.153\times 10^{-7}}$, $E_{\text{Coul}}=\mathbf{4.638\times 10^{-8}}$, $W_F=\mathbf{1.294\times 10^{-7}}$ | **PASS** |
| **Damped Shifted-Force (`coul/dsf`, $\alpha=0.2\text{ \AA}^{-1}$) vs. `lmp`** | $F, W < 10^{-5}$; $E < 10^{-6}$ | $F_{L2}=\mathbf{4.011\times 10^{-7}}$, $E_{\text{LJ}}=\mathbf{1.153\times 10^{-7}}$, $E_{\text{CoulDSF}}=\mathbf{4.684\times 10^{-9}}$, $W_F=\mathbf{3.646\times 10^{-8}}$ | **PASS** |

### 4.3 Solvated Alanine Dipeptide (`ACE-ALA-NME` + 500 SPC/E Waters, $N = 1,522$, `CA` Incident Bonded Degree = `72 > 32`)

| Gate 3 Sub-Check | Required Threshold | Measured Value | Verdict |
| :--- | :--- | :--- | :---: |
| **Unconstrained Per-Term Energies vs. `gmx_d`** (`funct` 1/2/3/4/5/9, `[pairtypes]`, `gen-pairs`) | Every term $< 10^{-6}$ | Bond=`7.060e-7`, Angle+UB=`2.432e-7`, Prop+RB+9=`1.191e-7`, Imp(2+4)=`9.275e-8`, LJ-14=`9.541e-8`, Coul-14=`9.598e-8`, LJ-SR=`1.266e-7`, Coul-SR=`5.669e-8`, $E_{\text{pot}}$=`5.028e-8` | **PASS** |
| **Unconstrained Forces & 3-/4-Body Relative-MIC Virial vs. `gmx_d`** | $< 10^{-5}$ | $F_{L2} = \mathbf{4.474 \times 10^{-7}}$, $W_{\text{unc}} = \mathbf{2.031 \times 10^{-7}}$ | **PASS** |
| **Simultaneous SETTLE (500) + Multi-Bond SHAKE/RATTLE (6 clusters, 12 bonds) vs. `gmx_d`** | $X_1, E_1 < 10^{-6}$; $V_1, F, W, P < 10^{-5}$ | $F_0=\mathbf{4.428\times 10^{-7}}$, $X_1=\mathbf{1.567\times 10^{-9}}$, $V_1=\mathbf{1.113\times 10^{-6}}$, $F_1=\mathbf{4.548\times 10^{-7}}$, $E_1=\mathbf{2.288\times 10^{-7}}$, $W_{\text{post0}}=\mathbf{4.874\times 10^{-6}}$, $W_{\text{post1}}=\mathbf{1.227\times 10^{-6}}$, $P_{\text{post1}}=\mathbf{2.335\times 10^{-7}}$ | **PASS** |

### 4.4 5,000-Step Constraint Residuals & $3\sigma$ NVT/NPT Ensemble Validation

| Gate 4 & 5 Check | Sampling Window / System | Required Threshold | Measured Value (GPU vs. `gmx_d`) | Verdict |
| :--- | :--- | :--- | :--- | :---: |
| **5,000-Step SETTLE + SHAKE/RATTLE (V-rescale)** | Solvated Ala ($N=1522$, 500 SETTLE + 12 SHAKE, 10 ps, $\Delta t=2\text{ fs}$) | Pos $< 10^{-6}\text{ nm}$, Vel $< 10^{-6}\text{ nm/ps}$, 0 watchdog flags | SETTLE: `2.57e-9 nm`, `4.15e-13 nm/ps`<br>SHAKE: `3.49e-14 nm`, `3.57e-11 nm/ps` (0 flags) | **PASS** |
| **1,500-Step SETTLE + SHAKE/RATTLE (Langevin OBABO)** | Solvated Ala ($N=1522$, 3 ps, $\Delta t=2\text{ fs}$) | Pos $< 10^{-6}\text{ nm}$, Vel $< 10^{-6}\text{ nm/ps}$, 0 watchdog flags | SETTLE: `2.35e-9 nm`, `1.65e-13 nm/ps`<br>SHAKE: `1.52e-14 nm`, `4.04e-11 nm/ps` (0 flags) | **PASS** |
| **NVT V-rescale Ensemble** ($T_0=300\text{ K}, \tau_T=0.5\text{ ps}$) | 1,200 SPC/E waters (16 ps total: 3.2 ps equil + 12.8 ps prod, 10 blocks vs. `gmx_d` 16 ps prod) | $|z| \le 3.0$, SETTLE $< 10^{-6}$ | $T$: `299.25 +/- 0.64 K` vs `301.34 +/- 0.98 K` (**$z=1.78$**)<br>$E_{\text{pot}}$: `-55784.0 +/- 27.3` vs `-55643.4 +/- 63.0 kJ/mol` (**$z=2.05$**)<br>SETTLE: `2.98e-9 nm`, `6.14e-13 nm/ps` | **PASS** |
| **NVT Langevin OBABO Ensemble** ($T_0=300\text{ K}, \tau_T=0.5\text{ ps}$) | 1,200 SPC/E waters (20 ps total: 4 ps equil + 16 ps prod, 10 blocks vs. `gmx_d` 16 ps prod) | $|z| \le 3.0$, SETTLE $< 10^{-6}$ | $T$: `301.45 +/- 0.78 K` (**$z=0.09$**)<br>$E_{\text{pot}}$: `-55577.7 +/- 62.1 kJ/mol` (**$z=0.74$**)<br>SETTLE: `2.98e-9 nm`, `2.11e-13 nm/ps` | **PASS** |
| **NPT V-rescale + Isotropic C-rescale COM Scaling** ($T_0=300\text{ K}, P_0=1\text{ bar}, \tau_P=1.0\text{ ps}$) | 1,200 SPC/E waters (20 ps total: 4 ps equil + 16 ps prod, 10 blocks vs. `gmx_d` 24 ps prod) | $|z| \le 3.0$, SETTLE $< 10^{-6}$, 0 watchdog flags | $T$: `300.51 +/- 0.60 K` vs `300.02 +/- 0.70 K` (**$z=0.54$**)<br>$P$: `15.7 +/- 34.1` vs `25.7 +/- 46.3 bar` (**$z=0.17$**)<br>$\rho$: `984.90 +/- 1.80` vs `985.84 +/- 2.27 kg/m^3` (**$z=0.32$**)<br>SETTLE: `3.16e-9 nm`, `6.51e-13 nm/ps` (`49.16 ns/day`) | **PASS** |

---

## 5. Phase 2b Measured Quantitative Gate Results (`pnpm test:phase2b`)

**Adapter:** `nvidia / ampere` (RTX 3050 Laptop GPU, `isFallbackAdapter: false`)  
**Full Clean Regression Suite (post-Phase 2b, single run):**
- `pnpm typecheck`: **PASS** (0 errors across all packages and tests)
- `pnpm test:phase1`: **5/5 PASS** (`F_L2=7.074e-7`, `E_pot=7.374e-8`, `W_Frob=3.367e-6` `gmx_d` / `3.393e-6` `lmp`, Step-1 VV `W=3.767e-6`, `0` bit diffs, 10k NVE secular drift `4.732e-9`, RMS fluct `1.298e-7`, momentum drift `5.970e-15`, `105.59 ns/day`, 0 flags)
- `pnpm test:phase2a`: **6/6 Rust tests + `wasm-pack` + 5/5 PASS** (`units lj` `T*=7.734e-16`, 1,200-water RF `F_L2=4.351e-7`, `W_unc=1.293e-7`, Post-SETTLE `W_post1=1.345e-6`, Ala all 9 per-term `<9.6e-7`, Post-SETTLE+SHAKE `W_post1=1.357e-6`, 5k residuals `2.46e-9 nm` / `3.10e-14 nm`, NPT `T z=0.83, P z=1.13, rho z=0.49`, `49.13 ns/day`, 0 flags)
- `pnpm test:phase2b`: **6/6 Rust tests + `wasm-pack` + 4/4 PASS** (all strict tolerances, 0 watchdog flags)

### 5.1 Gate 1 — Stockham 3D WGSL FFT & PME `i32` Fixed-Point Overflow Watchdog

| Gate 1 Sub-Check | Required Threshold | Measured Value | Verdict |
| :--- | :--- | :--- | :---: |
| **Stockham 3D FFT `8 x 16 x 4`** (2 storage bufs, WG 256, `8.0 KiB` shared mem vs. `f64` DFT) | `fwd, roundTrip, parseval < 1e-5` | `fwd = 1.195e-7`, `roundTrip = 1.802e-7`, `parseval = 8.909e-8` | **PASS** |
| **Stockham 3D FFT `16 x 32 x 8`** | `fwd, roundTrip, parseval < 1e-5` | `fwd = 1.943e-7`, `roundTrip = 3.106e-7`, `parseval = 2.205e-7` | **PASS** |
| **Stockham 3D FFT `32 x 32 x 32`** | `fwd, roundTrip, parseval < 1e-5` | `fwd = 2.736e-7`, `roundTrip = 4.608e-7`, `parseval = 3.641e-7` | **PASS** |
| **PME `i32` Fixed-Point (`2^24` counts/e) Overflow Watchdog** ($\pm 300e$ charge pair exceeding $\pm 128e$ node ceiling) | `pmeFixedOverflow > 0` logged to `diag` | **`pmeFixedOverflow = 2 > 0`** (deterministically detected & reported) | **PASS** |

### 5.2 Gate 2 — SPME Real + Reciprocal Electrostatics & Net-Charged Background Virial

**Systems:** Neutral solvated salt (512 SPC/E + 4 $\text{Na}^+$ + 4 $\text{Cl}^-$, $N=1,544$), Net-Charged $+4e$ (512 SPC/E + 4 $\text{Na}^+$, $N=1,540$, $E_{\text{bg}} = -16.1204\text{ kJ/mol}$), Heavily Skewed Reduced Triclinic Salt ($\mathbf{H} = [2.70, 2.60, 2.55]$, tilts $[1.02, -0.94, 0.90]\text{ nm}$). All SPME runs use `pme-order = 4`, `ewald-rtol = 1e-5`, `r_c = 0.9 nm`, `epsilon-surface = 0` (tinfoil), and exact `erf(beta*r)/r` exclusion subtraction.

| Gate 2 Sub-Check | Required Threshold | Measured Value | Verdict |
| :--- | :--- | :--- | :---: |
| **Neutral Ortho `32^3` vs. `gmx_d` SPME** (`coulomb-modifier=None`) | $F, W < 5\times 10^{-5}$; $E < 10^{-5}$ | $F_{L2}=\mathbf{9.721\times 10^{-7}}$, $E_{\text{coul}}=\mathbf{1.997\times 10^{-7}}$, $E_{\text{pot}}=\mathbf{2.522\times 10^{-7}}$, $W_F=\mathbf{8.318\times 10^{-7}}$ | **PASS** |
| **Neutral Ortho `64^3` vs. Converged LAMMPS `ewald(1e-8)`** | $F, W < 5\times 10^{-5}$; $E < 10^{-5}$ | $F_{L2}=\mathbf{1.136\times 10^{-5}}$, $E_{\text{coul}}=\mathbf{2.086\times 10^{-6}}$, $E_{\text{pot}}=\mathbf{2.441\times 10^{-6}}$, $W_F=\mathbf{2.920\times 10^{-6}}$ | **PASS** |
| **Neutral Ortho `32^3` (`Potential-shift-Verlet`) vs. `gmx_d`** | $E < 10^{-5}$ | $E_{\text{coul}}=\mathbf{1.997\times 10^{-7}}$, $E_{\text{pot}}=\mathbf{2.522\times 10^{-7}}$ | **PASS** |
| **Net-Charged $+4e$ `32^3` vs. `gmx_d` SPME** (+ exact $\mathbf{W}_{\text{bg}} = E_{\text{bg}}\mathbf{I}$) | $F, W < 5\times 10^{-5}$; $E < 10^{-5}$ | $F_{L2}=\mathbf{9.880\times 10^{-7}}$, $E_{\text{coul}}=\mathbf{2.197\times 10^{-7}}$, $E_{\text{pot}}=\mathbf{2.797\times 10^{-7}}$, $W_F=\mathbf{8.293\times 10^{-7}}$ | **PASS** |
| **Net-Charged $+4e$ `64^3` vs. LAMMPS `ewald(1e-8)`** (+ exact $\mathbf{W}_{\text{bg}}$) | $F, W < 5\times 10^{-5}$; $E < 10^{-5}$ | $F_{L2}=\mathbf{1.190\times 10^{-5}}$, $E_{\text{coul}}=\mathbf{2.291\times 10^{-6}}$, $E_{\text{pot}}=\mathbf{2.703\times 10^{-6}}$, $W_F=\mathbf{2.644\times 10^{-6}}$ | **PASS** |
| **Net-Charged Exact Finite-Difference Virial** ($\mathbf{W}_{\text{pair}} - \partial E_{\text{long}}/\partial \varepsilon$, FD self-err `1.556e-9`) | $W_{\text{GPU vs FD}} < 5\times 10^{-5}$ | **`2.613e-6`** (omitting $\mathbf{W}_{\text{bg}}$ fails at `8.170e-4`) | **PASS** |
| **Skewed Reduced Triclinic `32^3` vs. `gmx_d` SPME** | $F, W < 5\times 10^{-5}$; $E < 10^{-5}$ | $F_{L2}=\mathbf{9.584\times 10^{-7}}$, $E_{\text{coul}}=\mathbf{1.863\times 10^{-7}}$, $E_{\text{pot}}=\mathbf{2.408\times 10^{-7}}$, $W_F=\mathbf{6.295\times 10^{-7}}$ | **PASS** |

### 5.3 Gate 3 — LINCS Constraints & Constraint Virial Parity (Solvated Alanine Dipeptide, 22 Solute + 256 SPC/E Waters, $N=790$, SPME `32^3`)

| Gate 3 Sub-Check | Required Threshold | Measured Value | Verdict |
| :--- | :--- | :--- | :---: |
| **Step-1 LINCS `h-bonds` (`order=4, iter=2`) + SETTLE vs. `gmx_d md-vv`** | $X_1 < 10^{-6}$; $F_0, V_1, W < 5\times 10^{-5}$ | $F_0=\mathbf{9.186\times 10^{-7}}$, $X_1=\mathbf{1.908\times 10^{-9}}$, $V_1=\mathbf{1.161\times 10^{-6}}$, $W_{\text{post0}}=\mathbf{3.715\times 10^{-6}}$, $W_{\text{post1}}=\mathbf{1.933\times 10^{-6}}$ | **PASS** |
| **Step-1 LINCS `all-bonds` (21-bond coupled cluster, `order=24, iter=4`) + SETTLE vs. `gmx_d md-vv`** | $X_1 < 10^{-6}$; $V_1, W < 5\times 10^{-5}$ | $X_1=\mathbf{1.908\times 10^{-9}}$, $V_1=\mathbf{1.188\times 10^{-6}}$, $W_{\text{post0}}=\mathbf{2.898\times 10^{-6}}$, $W_{\text{post1}}=\mathbf{8.468\times 10^{-6}}$ | **PASS** |
| **5,000-Step (`10 ps`, $\Delta t=2\text{ fs}$) LINCS `all-bonds` + SETTLE + SPME + V-rescale** | Pos $< 10^{-6}\text{ nm}$, Vel $< 10^{-6}\text{ nm/ps}$, 0 flags | LINCS (21 bonds): **`3.486e-13 nm`**, **`2.158e-11 nm/ps`**<br>SETTLE (256 waters): **`2.415e-9 nm`**, **`4.306e-13 nm/ps`** (`26.23 ns/day`, 0 flags) | **PASS** |

### 5.4 Gate 4 — Triclinic Wigner-Seitz MIC, Skewed LJ Virial & Anisotropic Parrinello–Rahman NPT

| Gate 4 Sub-Check | Required Threshold | Measured Value | Verdict |
| :--- | :--- | :--- | :---: |
| **4A — Acute-Corner Wigner-Seitz GPU MIC** (4,096 pairs, `xy=1.44, xz=-1.38, yz=1.34 nm`; naive `ds - round(ds)` fails on `1,478 / 4,096`) | 0 mismatches, 0 antisym errs, max abs err $< 10^{-12}\text{ nm}$ | **0 / 4,096** mismatches, **0** antisymmetry failures, max abs err **`2.354e-14 nm`** | **PASS** |
| **4B — Skewed Reduced Triclinic Force-Switch LJ** ($N=512$, tilts `[1.472, -1.408, 1.395]` nm vs. `gmx_d`) | $F, W < 10^{-5}$; $E < 10^{-6}$ | $F_{L2}=\mathbf{6.904\times 10^{-7}}$, $E_{\text{pot}}=\mathbf{1.931\times 10^{-8}}$, $W_F=\mathbf{7.755\times 10^{-7}}$ | **PASS** |
| **4C — Triclinic Anisotropic Parrinello–Rahman NPT** (512 SPC/E waters, PME `32^3`, 300 K, 1 bar, 10,000 steps, $\Delta t=1.5\text{ fs}$ vs. `gmx_d` 45 ps `md`) | $|z| \le 3.0$, reduced box ratio $\le 0.5$, SETTLE $< 10^{-6}$, 0 flags | $T$: `297.58 +/- 1.61 K` vs `303.13 +/- 1.36 K` (**$z=2.56$**)<br>$P$: `-2.5 +/- 29.3` vs `-16.5 +/- 14.1 bar` (**$z=0.39$**)<br>$\rho$: `984.34 +/- 2.66` vs `980.39 +/- 2.59 kg/m^3` (**$z=0.83$**)<br>Shear: `H_init=[2.6093, 2.5097, 2.4101, 0.5477, -0.4482, 0.4980]` -> `H_final=[2.6719, 2.5267, 2.3442, 0.3566, -0.6168, 0.6249]` (`maxReducedRatio=0.2555 <= 0.5`)<br>SETTLE: `2.597e-9 nm`, `3.900e-13 nm/ps` (`28.24 ns/day`, 0 flags) | **PASS** |

---

## 6. Phase 3 Measured Quantitative Gate Results (`pnpm test:phase3`)

**Adapters Verified:** `nvidia / ampere` (RTX 3050 Laptop GPU, `isFallbackAdapter: false`) **AND** `google / swiftshader` (`isFallbackAdapter: true`)  
**Stack Verified:** Rust/WASM `VMDCHK01` & `VMDTRJ01` codecs (`packages/wasm-io`), Local-First IndexedDB `virialmd_local_v1` + OPFS spillover (`apps/web/src/persistence`), Cloudflare Worker (`apps/worker`) via `wrangler dev --local` + local D1 (`0001_initial.sql`, 10 SQL statements applied), and real SigV4-verifying local S3 server (`tests/local-s3/server.mjs`).

**Full Clean Unbroken Regression Sweep (post-Phase 3, single consecutive run):**
- `pnpm typecheck`: **PASS** (0 errors across all 6 workspace projects + `tsconfig.tests.json`)
- `pnpm test:phase1`: **5/5 PASS** (`F_L2=7.286e-7`, `E_pot=7.137e-8`, `W_Frob=3.651e-6` `gmx_d` / `3.583e-6` `lmp`, Step-1 VV `W=3.135e-6`, `0` bit diffs, 10k NVE secular drift `1.740e-8`, RMS fluct `1.303e-7`, momentum drift `1.296e-15`, `112.11 ns/day`, 0 watchdog flags)
- `pnpm test:phase2a`: **9/9 Rust tests + `wasm-pack` + 5/5 PASS** (`units lj` `T*=7.734e-16`, 1,200-water RF `F_L2=4.422e-7`, `W_unc=1.409e-7`, Post-SETTLE `W_post1=1.614e-6`, Solvated Ala all 9 per-term $\le 1.15\times 10^{-7}$ with `bond=1.057e-7`, Post-SETTLE+SHAKE `W_post1=1.277e-6`, 5k residuals SETTLE `2.535e-9 nm` / SHAKE `5.355e-14 nm`, NVT V-rescale `T z=0.80, E z=0.32`, NVT Langevin `T z=0.53, E z=1.99`, NPT C-rescale `T z=1.63, P z=0.92, rho z=1.70`, `50.91 ns/day`, 0 flags)
- `pnpm test:phase2b`: **9/9 Rust tests + `wasm-pack` + 4/4 PASS** (Stockham 3D FFT `<4.61e-7`, `pmeFixedOverflow=2`, Neutral Ortho `32^3` `F_L2=9.286e-7, W=7.683e-7`, `64^3` vs LAMMPS `ewald(1e-8)` `F_L2=1.098e-5, W=1.832e-6`, Net-charged `+4e` exact FD virial `1.421e-6`, Triclinic `32^3` `F_L2=9.238e-7, W=5.525e-7`, LINCS `all-bonds` 21-bond `W_post1=2.614e-6`, 5k residuals `2.048e-13 nm` / `1.876e-11 nm/ps`, `26.83 ns/day`, Wigner-Seitz `0/4096` errs, skewed LJ `W=4.676e-7`, Triclinic Anisotropic PR NPT `T z=1.98, P z=0.88, rho z=0.37`, `maxReducedRatio=0.2916`, `28.86 ns/day`, 0 flags)
- `pnpm test:phase3`: **9/9 Rust tests + `wasm-pack` + D1 migrations + `wrangler dev` + SigV4 Local S3 + 5/5 PASS** (all strict tolerances, 0 watchdog flags)

### 6.1 Gate 1 — Zero-Cloud Local-First Persistence (`virialmd_local_v1` IndexedDB + OPFS `> 32 MiB`)

| Gate 1 Sub-Check | Required Threshold | Measured Value | Verdict |
| :--- | :--- | :--- | :---: |
| **Zero Cloud/Worker Network Traffic** (no Worker/B2 env vars; all `/api/*` & `:8787`/`:9009` blocked) | `cloudRequestsAttempted == 0` | **`0`** cloud requests attempted (`syncMode: 'local'`) | **PASS** |
| **IndexedDB `VMDCHK01` Save/Reload & Bitwise Local Resume** (`N=1372`, step `50 -> 250`) | `0` pos/vel bit diffs, exact rebuilds & $E_{\text{tot}}$ | **`0` / `10,976`** pos diffs, **`0` / `16,464`** vel diffs, `rebuilds 2==2`, $E_{\text{tot}} = -5543.684782488046$ exact (`116,120 B`, `VMDCHK01`) | **PASS** |
| **SHA-256 Corrupt-Byte Tamper Rejection** (1-bit flip in `VMDCHK01` payload) | Throws explicit SHA-256 mismatch error | **`tamperRejected: true`** (`VMDCHK01 SHA-256 integrity verification FAILED`) | **PASS** |
| **Automatic OPFS Spillover (`> 32 MiB`)** (`33 MiB = 34,603,008 B` > `33,554,432 B` threshold) | `storedInOpfs == true`, IDB `blob` omitted, exact SHA-256 round-trip | **`storedInOpfs: true`**, `opfsIdbBlobOmitted: true`, path `virialmd_local_v1/checkpoints/local-opfs-spill-test_999.chk`, **`opfsShaMatch: true`** | **PASS** |

### 6.2 Gate 2 — Worker Web Crypto Auth, CSRF `Origin`, User Ownership, Lock Takeover, `409 Conflict` & Orphan Cleanup

| Gate 2 Sub-Check | Required Threshold | Measured Value | Verdict |
| :--- | :--- | :--- | :---: |
| **Pure Web Crypto Auth & Cookie Hardening** (`PBKDF2-SHA256` 100k iters, 16B salt, constant-time compare, `HMAC-SHA256` JWT `HttpOnly; SameSite=Lax`) | `HttpOnly` cookie invisible to JS, CSRF missing/evil `Origin` -> `403` | `cookieVisibleInJs: false`, `csrfMissingStatus: 403`, `csrfBadOriginStatus: 403` | **PASS** |
| **Strict `user_id` Ownership Enforcement** (User B probing User A's sim, lock, checkpoint, trajectory, metrics) | `404` on all cross-user endpoints | **`404`** on all 5 routes (`getSim`, `lockSim`, `downloadChk`, `listTraj`, `listMetrics`) | **PASS** |
| **`latest_step = -1` Sentinel & Monotonic Step Enforcement** | Initial `-1`, step `0` allowed, duplicate step `0` -> `409` | `initialLatestStep: -1`, `step0LatestStep: 0`, `dupStep0Status: 409` | **PASS** |
| **Two-Phase Lock Enforcement Before & After `POST /lock` + Best-Effort Orphan S3 `DELETE`** | Stale/bogus `/presign` & `/commit` -> `409` without mutating D1; orphan deleted on S3 | `bogusPresign: 409`, `bogusCommit: 409`, `staleCommitAfterLock: 409`, `stalePresignAfterLock: 409`, `finalLatestStep: 20`, **`orphanDeletedOnS3: true`**, `step20PresentOnS3: true` | **PASS** |
| **D1 Batch Metrics & Keyset Pagination** (125 rows, `<= 100` bound params/stmt, `limit=40`) | Exact keyset traversal without `OFFSET` | **`4` keyset pages** (`125` rows verified), `sigv4VerifiedCount: 6`, `sigv4RejectedCount: 0` | **PASS** |

### 6.3 Gate 3 — Mid-Interval Cloud Same-Adapter Bitwise-Identical Resume (`T -> T + 1000` on RTX 3050)

| Gate 3 Sub-Check | Required Threshold | Measured Value | Verdict |
| :--- | :--- | :--- | :---: |
| **NVE Mid-Interval Cloud Resume (`T=250 -> T+1000=1250`, Argon `N=1372`)**<br>Full wipe of IndexedDB/OPFS/state -> reload via Worker from S3 -> rebuild neighbor list strictly from `(r_ref, box_ref)` -> deterministically recompute `F(T)` | `max\|pos - r_ref\| > 0`, `localSessionsAfterWipe == 0`, `0` bit diffs in `pos_hi/lo` & `vel_hi/lo`, exact rebuilds & energies, 0 flags | `maxPosMinusRRefNm = 0.04553 nm`, `localSessionsAfterWipe = 0`, `checkpointBytes = 116,952 B`, `shaVerified = true`, **`0 / 10,976`** pos diffs, **`0 / 16,464`** vel diffs, `rebuilds 7 == 7`, $E_{\text{pot}} = -7147.710537699226$, $E_{\text{kin}} = 1604.0252039041661$, $E_{\text{tot}} = -5543.68533379506$ exact, 0 flags | **PASS** |
| **Bonus 3D — Stochastic V-rescale + Anisotropic Parrinello–Rahman NPT Mid-Interval Resume (`T=100 -> 300`, `N=1372`)** | `boxMoved == true`, `0` pos/vel bit diffs, exact `H_hi/lo`, exact rebuilds & Philox counters | `boxMoved: true`, `boxExactMatch: true`, **`0`** pos bit diffs, **`0`** vel bit diffs, `rebuilds 2 == 2`, `virialHistoryLen = 14` | **PASS** |

### 6.4 Gate 4 — Real Cross-Adapter Resume Verification (NVIDIA RTX 3050 -> Google SwiftShader)

| Gate 4 Sub-Check | Required Threshold | Measured Value | Verdict |
| :--- | :--- | :--- | :---: |
| **SHA-256 Verified Cross-Adapter `VMDCHK01` Round-Trip** (`nvidia/ampere` -> S3/Worker -> `google/swiftshader`) | `shaVerified == true`, `0` deserialization bit diffs | `shaVerified: true`, **`0` round-trip bit diffs** | **PASS** |
| **Step `T` Deterministic Force & Energy Reconstruction** (RTX 3050 vs. SwiftShader) | $F_{L2}, E_{\text{pot}}, E_{\text{tot}} < 10^{-6}$ | $F_{L2} = \mathbf{4.111 \times 10^{-7}}$, $E_{\text{pot}} = \mathbf{5.934 \times 10^{-10}}$, $E_{\text{tot}} = \mathbf{7.648 \times 10^{-10}}$ | **PASS** |
| **Step `T + 1` Single-Step VV Agreement** (RTX 3050 vs. SwiftShader) | $X_{L2}, V_{L2}, F_{L2}, E_{\text{pot}}, E_{\text{tot}} < 10^{-6}$, 0 watchdog flags | $X_{L2} = \mathbf{9.210 \times 10^{-14}}$, $V_{L2} = \mathbf{2.251 \times 10^{-9}}$, $F_{L2} = \mathbf{3.971 \times 10^{-7}}$, $E_{\text{pot}} = \mathbf{2.618 \times 10^{-9}}$, $E_{\text{tot}} = \mathbf{3.354 \times 10^{-9}}$, 0 flags | **PASS** |

### 6.5 Gate 5 — Worker-Orchestrated Multipart Upload, CORS `ETag`, Zero-Buffering `Range` Scrubbing (`VMDTRJ01`) & SigV4 Verification

| Gate 5 Sub-Check | Required Threshold | Measured Value | Verdict |
| :--- | :--- | :--- | :---: |
| **5 MiB Non-Final Part Rejection & `AbortMultipartUpload`** | `< 5 MiB` non-final part -> `400`, abort succeeds (`activeMultiparts == 0`) | `smallPartRejectedStatus: 400`, `abortedOk: true`, `activeMultiparts: 0` | **PASS** |
| **Worker-Orchestrated 2-Part Upload (`8.62 MiB`, `760` triclinic `VMDTRJ01` frames)** | Browser reads CORS-exposed `ETag` per part -> composite `-2` ETag on complete | `partCount: 2` (`"4bf87ebabed276766d174d9b35c4d260"`, `"c5e35d59f6bda5fff572af1ec57e7ae8"`), `completeEtag: "51424952cc44718b3caf7c10de05428c-2"` | **PASS** |
| **Zero-Buffering `HEAD` & 3-Range `206` Trajectory Frame Scrubbing** (`header + index + single frame`) | `HEAD 200` with `Accept-Ranges: bytes`; `206 Partial Content`; `< 5%` bytes transferred; quant error $\le 5.1\times 10^{-4}\text{ nm}$; `0` img/box/unwrap errors | `HEAD 200` (`9,039,074 B`, `Accept-Ranges: bytes`), 3 `206` responses fetching **`36,234 B` (`0.40%`)**, `maxQuantErrNm = 5.000e-4`, `imgMismatches = 0`, `maxBoxDiff = 0`, `unwrapErr0 = 0` | **PASS** |
| **Real SigV4 Signature Verification & Tamper Rejection** (header-signed & query-presigned `UNSIGNED-PAYLOAD`) | Valid requests accepted; tampered SigV4 signature -> `403` | `tamperedSigStatus: 403`, `sigv4Verified: 23`, `sigv4PresignedVerified: 7`, `sigv4Rejected: 1` | **PASS** |

---

## 7. Phase 4 Measured Quantitative Gate Results (`pnpm test:phase4`)

**Adapter:** `nvidia / ampere` (RTX 3050 Laptop GPU, `isFallbackAdapter: false`)  
**Stack Verified:** Zero-copy 3D WebGPU renderer (`packages/renderer`, $\le 3$ storage buffers/stage, Worker `rAF` sharing `WebGPUMDEngine`'s single `GPUDevice`), Rust/WASM analysis suite (`packages/wasm-analysis`, `cargo test` 6/6 + `wasm-pack --target web` `57.32 kB` gzipped), Svelte 5 + Vite Workbench (`apps/web`, `svelte-check` 0 errors/0 warnings, `vite build` `1.76 s`), Cloudflare Worker summary-only `/api/ai/interpret` proxy (`apps/worker`, `AI_MOCK_MODE=1`), and `.github/workflows/ci.yml`.

**Full Clean Unbroken Consecutive Regression Sweep (post-Phase 4, single run, `14m23s`, exit `0`):**
- `pnpm typecheck`: **PASS** (0 errors / 0 warnings across all 6 workspace projects + `svelte-check` + `tsconfig.tests.json`)
- `pnpm --filter @virialmd/web build`: **PASS** (`1.76 s`, `index.js 88.03 kB` gz, `wasm-analysis 57.32 kB` gz, `wasm-io 159.44 kB` gz)
- `pnpm test:phase1`: **5/5 PASS** (`F_L2=6.934e-7`, `E_pot=6.448e-8`, `W_Frob=2.062e-6` `gmx_d` / `2.023e-6` `lmp`, Step-1 VV `W=2.872e-6`, `0` bit diffs, 10k NVE secular drift `8.327e-10`, RMS fluct `1.070e-7`, momentum drift `2.907e-15`, `115.36 ns/day`, 0 watchdog flags)
- `pnpm test:phase2a`: **9/9 Rust tests + `wasm-pack` + 5/5 PASS** (`units lj` `T*=7.734e-16`, 1,200-water RF `F_L2=4.422e-7`, `W_unc=1.409e-7`, Post-SETTLE `W_post1=1.614e-6`, Solvated Ala all 9 per-term $\le 1.15\times 10^{-7}$, Post-SETTLE+SHAKE `W_post1=1.277e-6`, 5k residuals SETTLE `2.535e-9 nm` / SHAKE `5.355e-14 nm`, NVT V-rescale `T z=0.80, E z=0.32`, NVT Langevin `T z=0.53, E z=1.99`, NPT C-rescale `T z=1.63, P z=0.92, rho z=1.70`, `50.61 ns/day`, 0 flags)
- `pnpm test:phase2b`: **9/9 Rust tests + `wasm-pack` + 4/4 PASS** (Stockham 3D FFT `<4.61e-7`, `pmeFixedOverflow=2`, Neutral Ortho `32^3` `F_L2=9.084e-7, W=6.641e-7`, `64^3` vs LAMMPS `ewald(1e-8)` `F_L2=1.088e-5, W=2.730e-6`, Net-charged `+4e` exact FD virial `2.503e-6`, Triclinic `32^3` `F_L2=9.471e-7, W=8.151e-7`, LINCS `all-bonds` 21-bond `W_post1=6.633e-6`, 5k residuals `3.707e-13 nm` / `1.801e-11 nm/ps`, `26.59 ns/day`, Wigner-Seitz `0/4096` errs, skewed LJ `W=2.419e-7`, Triclinic Anisotropic PR NPT `T z=2.41, P z=0.05, rho z=1.97`, `maxReducedRatio=0.382`, `29.16 ns/day`, 0 flags)
- `pnpm test:phase3`: **9/9 Rust tests + `wasm-pack` + D1 migrations + `wrangler dev` + SigV4 Local S3 + 5/5 PASS** (Zero-Cloud IDB + 33 MiB OPFS `0` cloud reqs; Auth/CSRF `403`/Ownership `404`/Lock `409`/Orphan S3 cleanup; NVE `T=250 -> 1250` & stochastic aniso PR NPT cloud resume `0` bit diffs; RTX 3050 -> SwiftShader `<4.002e-7`; 8.61 MiB 2-part upload + 0.40% `206` Range scrubbing + SigV4 `403` tamper rejection)
- `pnpm test:phase4`: **6/6 `wasm-analysis` Rust tests + 9/9 `wasm-io` Rust tests + `wasm-pack` + real `MDAnalysis 2.9.0` oracle + Zero-Cloud & AI-mocked `wrangler dev` + 4/4 Playwright gates PASS** (`32.4 s`, 0 watchdog flags)

### 7.1 Gate 1 — Rust/WASM `@virialmd/wasm-analysis` vs. Real `MDAnalysis 2.9.0` & Analytical Shrake–Rupley SASA

| Gate 1 Observable / Check | Required Threshold | Measured Value | Verdict |
| :--- | :--- | :--- | :---: |
| **Rust Unit Tests (`cargo test`)** | 100% pass, 0 warnings | **6/6 PASS** (spherical-shell NPT `g(r)`, PBC-unwrapped direct & FFT MSD, Kabsch/Horn RMSD & mean-aligned RMSF, mass-weighted $R_g$, PBC geometric H-bonds, analytical SASA, MSER + Flyvbjerg–Petersen) | **PASS** |
| **Spherical-Shell $g(r)$ & Running Coordination Number** (48 NPT frames vs. `MDAnalysis 2.9.0` `InterRDF`) | $< 10^{-4}$ rel error | $g(r)$ rel err $= \mathbf{2.758 \times 10^{-8}}$, $n(r)$ rel err $= \mathbf{0.000}$ | **PASS** |
| **PBC-Unwrapped Windowed MSD & OLS Self-Diffusion $D$** (explicit lag window vs. `MDAnalysis 2.9.0` `EinsteinMSD`) | $< 10^{-4}$ rel error | $\text{MSD}$ rel err $= \mathbf{1.815 \times 10^{-8}}$, $D$ rel err $= \mathbf{5.377 \times 10^{-9}}$ | **PASS** |
| **Kabsch/Horn Aligned Unweighted RMSD & Mean-Aligned RMSF** (vs. `MDAnalysis 2.9.0` `RMSD` / `AlignTraj` + `RMSF`) | $< 10^{-4}$ rel error | $\text{RMSD}$ rel err $= \mathbf{1.162 \times 10^{-6}}$, $\text{RMSF}$ rel err $= \mathbf{3.710 \times 10^{-7}}$ | **PASS** |
| **Mass-Weighted Radius of Gyration $R_g$** (vs. `MDAnalysis 2.9.0` `radius_of_gyration`) | $< 10^{-4}$ rel error | $R_g$ rel err $= \mathbf{1.763 \times 10^{-7}}$ | **PASS** |
| **Geometric Hydrogen-Bond Counts** (vs. `MDAnalysis 2.9.0` `HBondAnalysis`, $d_{DA} \le 0.30\text{ nm}$, $\theta_{DHA} \ge 150^\circ$) | Exact integer match per frame | **`245 == 245`** total across 48 frames (**`0`** per-frame mismatches) | **PASS** |
| **Shrake–Rupley SASA** (isolated sphere, symmetric & asymmetric overlapping dimers vs. exact analytical formulas) | $< 10^{-3}$ rel error | Isolated $= \mathbf{0.000}$, Symmetric dimer $= \mathbf{2.591 \times 10^{-4}}$, Asymmetric dimer $= \mathbf{1.770 \times 10^{-4}}$ | **PASS** |
| **MSER Equilibration Exclusion & Flyvbjerg–Petersen Blocking** | Accurate transient detection & correlated SE | `eqIndexDetected = 81`, `fpProdMean = -249.969` (true `-250.0`), SE `0.0237 -> 0.0263` | **PASS** |

### 7.2 Gate 2 — Real 10,000-Atom Active GPU MD + Zero-Copy 3D Viewport Rendering (NVIDIA RTX 3050)

| Gate 2 Rendering & Responsiveness Metric | Required Threshold | Measured Value | Verdict |
| :--- | :--- | :--- | :---: |
| **Hardware WebGPU Adapter** | Hardware GPU (`isFallbackAdapter: false`) | `nvidia/ampere` (`isFallbackAdapter: false`) | **PASS** |
| **Zero-Copy Worker `rAF` Frame Rate During Active 10,000-Atom MD** | $\ge 60\text{ FPS}$ while stepping | **`159.52 FPS`** (`399` frames in `2.5 s`, `6.27 ms/frame` avg; `658` MD steps advanced, **`23.98 ns/day`** active) | **PASS** |
| **Main-Thread Responsiveness (`PerformanceObserver` `longtask`)** | `0` main-thread long tasks $> 50\text{ ms}$ | **`0`** long tasks $> 50\text{ ms}$ (`maxLongTaskMs = 0 ms`, `mainRafFrames = 175`, `mainMaxGapMs = 19 ms`) | **PASS** |
| **Dark Lab (`#0B0E14`) & Light White Publication Mode PNG Capture** | Valid high-DPI PNG payloads (`\x89PNG`) | Dark PNG `199,526 B` (magic OK), Publication PNG `195,560 B` (magic OK) | **PASS** |
| **GPU Watchdog Flags** (`cell`, `nlist`, `pme`, `constraint`, `nan/inf`) | All `0` | **All `0`** (`maxNlistDegree = 159`) | **PASS** |

### 7.3 Gate 3A & 3B — Zero-Cloud Local-First Workbench E2E & Summary-Only `/api/ai/interpret` (`AI_MOCK_MODE=1`)

| Gate 3 Sub-Check | Required Threshold | Measured Value | Verdict |
| :--- | :--- | :--- | :---: |
| **3A — Zero-Cloud Local-First Operation** (no Cloudflare/B2/AI env vars) | `cloudRequestsAttempted == 0`, live preset runs GPU MD | **`0`** cloud requests attempted; live tab title **`[0.12 ps] VirialMD`**; `Local Only` pill active | **PASS** |
| **3A — Interactive Cross-Linked Analysis Lab** (uPlot, MSD draggable OLS handles, RMSF-to-3D, scrub, Palette) | Dragging MSD window updates $D$; RMSF click highlights 3D residue; deep-link scrubs frame; `Cmd/Ctrl+K` switches theme | MSD window dragged **`[0.030, 0.072] -> [0.030, 0.110] ps`**; RMSF click highlighted **`ALA-2`** (`id=2`); deep-link scrubbed frame `1`; `Cmd/Ctrl+K` toggled **`publication`** theme | **PASS** |
| **3A — One-Click "Copy GPU Diagnostics" JSON Bundle** | Valid JSON with `adapter.info`, `adapter.limits`, watchdog flags | **`diagnosticsSchemaValid: true`** (`adapter: "nvidia/ampere"`, all limits + zero watchdog flags verified) | **PASS** |
| **3B — `/api/ai/interpret` Raw Coordinate Rejection** | HTTP `400` on payloads containing raw coordinates | **`rawCoordinatesRejectedStatus = 400`** (`raw_coordinates_rejected`) | **PASS** |
| **3B — `/api/ai/interpret` (`AI_MOCK_MODE=1`) Deep-Link Chips** | HTTP `200`, structured summary + clickable chips drive 3D viewport | HTTP **`200`** (`mode: "mock"`), `5` chips (`Jump to eq. end (0.02 ps)`, `Jump to 0.11 ps`, `Highlight ACE-1`, `Highlight ALA-2`, `Jump to 0.00 ps`); chip click scrubbed frame `1` & highlighted **`ACE-1`** (`id=1`) | **PASS** |

---

## 8. Phase Gate Tracker

| Phase | Scope | Status | Gate Summary |
| :--- | :--- | :---: | :--- |
| **Preflight** | Environment check, `ARCHITECTURE.md`, `PROGRESS.md` | **DONE** | All Phase 1–4 tools verified; NVIDIA RTX 3050 + Intel + SwiftShader adapters logged |
| **Phase 1** | OSS scaffold, Worker/WebGPU core, DF math, CSR neighbor list, Force-switch LJ, Argon oracle (`pnpm test:phase1`) | **DONE** | 5/5 Playwright gates passed on NVIDIA RTX 3050 (`F_L2=6.93e-7`, `E_pot=6.45e-8`, `W_Frob=2.06e-6`, NVE drift `8.33e-10`, `115.36 ns/day`, 0 bit diffs) |
| **Phase 2a** | Rust/WASM parsers, bonded CSR, Reaction-Field & Cut/DSF, SETTLE/SHAKE/RATTLE, V-rescale/Langevin/C-rescale (`pnpm test:phase2a`) | **DONE** | 9/9 Rust tests + `wasm-pack` + 5/5 Playwright gates passed on RTX 3050 (`units lj` $T^*=7.7\times 10^{-16}$, 1,200-water RF/Cut/DSF & Ala all 9 per-term $\le 1.15\times 10^{-7}$, post-SETTLE/SHAKE virial $<5.6\times 10^{-6}$, 5k-step residuals $\le 2.54\times 10^{-9}\text{ nm}$, NPT $\rho$ $z=1.70$, `50.61 ns/day`) |
| **Phase 2b** | Stockham 3D FFT SPME, LINCS, triclinic PBC, Parrinello–Rahman (`pnpm test:phase2b`) | **DONE** | 9/9 Rust tests + `wasm-pack` + 4/4 Playwright gates passed on RTX 3050 (Stockham 3D FFT `<4.61e-7`, SPME neutral/net-charged/triclinic $F<1.16\times 10^{-5}$, $E<2.31\times 10^{-6}$, $W_{\text{FD}}=2.50\times 10^{-6}$, LINCS 21-bond `3.71e-13 nm` / `1.80e-11 nm/ps` + virial `<6.63e-6`, acute-corner Wigner-Seitz `0/4096` errs, skewed LJ $W=2.42\times 10^{-7}$, triclinic PR NPT $\rho$ $z=1.97$, `29.16 ns/day`) |
| **Phase 3** | Local-First IndexedDB/OPFS, CF Worker + D1 + B2 sync, two-phase lock, bitwise & cross-adapter resume (`pnpm test:phase3`) | **DONE** | 9/9 Rust tests + `wasm-pack` + D1 migrations + `wrangler dev` + SigV4 Local S3 + 5/5 Playwright gates passed (Zero-Cloud IDB + 33 MiB OPFS `0` cloud reqs; Web Crypto Auth/CSRF/Ownership/Lock `409`/Orphan cleanup; NVE `T+1000` & stochastic aniso PR NPT cloud resume `0` bit diffs on RTX 3050; RTX 3050 -> SwiftShader resume `<4.00e-7`; 8.61 MiB 2-part upload + 0.40% `206` Range scrubbing + SigV4 `403` tamper rejection) |
| **Phase 4** | Viewport-First 3D Workbench, `wasm-analysis` (`MDAnalysis` parity), AI Copilot, CI (`pnpm test:phase4`) | **DONE** | 6/6 `wasm-analysis` + 9/9 `wasm-io` Rust tests + `wasm-pack` + real `MDAnalysis 2.9.0` oracle + 4/4 Playwright gates passed (`g(r) 2.76e-8`, `MSD 1.82e-8`, `D 5.38e-9`, `RMSD 1.16e-6`, `RMSF 3.71e-7`, `R_g 1.76e-7`, exact `245==245` H-bonds, analytical SASA $\le 2.59\times 10^{-4}$; 10k-atom live 3D **`159.52 FPS`** / `23.98 ns/day` with **`0`** main-thread long tasks $> 50\text{ ms}$; Zero-Cloud E2E + `AI_MOCK_MODE=1` `400` raw-coord rejection & deep-link chips) |
| **v0.1.0 Audit** | Privacy/path hygiene, Apache-2.0 verbatim `LICENSE`, CI hardening, turnkey `pnpm dev`, self-hosting README, full regression & 3-preset smoke test | **DONE** | `0` local paths/secrets in tracked files; internal prompt/preflight files untracked via `.gitignore`; `pnpm install --frozen-lockfile`, `cargo test` (`9/9` + `6/6`), `pnpm typecheck`, `@virialmd/web build`, unbroken `test:phase1`..`test:phase4` (`14m25s`, `0` watchdog flags), and live zero-cloud 3-preset browser smoke test (60 FPS on `intel/gen-12lp`) all passed |
