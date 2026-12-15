# VirialMD Architecture & Frozen Invariants

> **Status:** Approved baseline design (pre-Phase 1).  
> **License:** Apache-2.0 (Clean-Room implementation from published scientific literature; never copy or translate GROMACS LGPL or LAMMPS GPL source code).  
> **Scope Discipline:** This document freezes cross-phase data layouts, physical constants, sign conventions, wire protocols, and schemas so fresh sessions load invariants without re-deriving them. Phase 1 implementation remains strictly minimal and limited to clearing Phase 1 validation gates.

---

## 1. Monorepo Structure (`@virialmd/*`) & Open-Source Governance

Repository root: `VirialMD/` (`pnpm` workspaces + strict TypeScript + Rust/WASM + Cloudflare Worker).

```text
VirialMD/
├── LICENSE                            # Apache-2.0
├── README.md                          # Logo, architecture diagram, quickstart, GPU ns/day benchmarks
├── CONTRIBUTING.md                    # Clean-Room Contribution Policy (literature refs + oracle tests)
├── CODE_OF_CONDUCT.md
├── SECURITY.md                        # Worker auth, CSRF, B2 presigning, secret isolation
├── CITATION.cff                       # GitHub native BibTeX citation
├── ARCHITECTURE.md                    # This document (frozen invariants)
├── PROGRESS.md                        # Environment info, adapter limits, phase gates, caveats
├── package.json                       # Root scripts: dev, build, lint, typecheck, test:phase1..4
├── pnpm-workspace.yaml
├── tsconfig.base.json
├── docs/
│   └── assets/
│       └── virialmd-logo.jpeg         # Relocated from root `VirialMD logo.jpeg` during Phase 1 scaffold
├── .github/
│   ├── ISSUE_TEMPLATE/
│   │   ├── bug_report.yml             # Includes field for one-click "Copy GPU Diagnostics" JSON bundle
│   │   └── feature_request.yml
│   └── workflows/
│       └── ci.yml                     # cargo test, TS lint/typecheck, D1/S3 sync, Playwright WebGPU
├── packages/
│   ├── wgsl-physics/                  # @virialmd/wgsl-physics: WGSL compute kernels & Worker engine
│   │   ├── src/
│   │   │   ├── shaders/               # df_math.wgsl, philox.wgsl, cell_list.wgsl, nlist_csr.wgsl,
│   │   │   │                          # force_nb.wgsl, force_bonded.wgsl, constraints.wgsl,
│   │   │   │                          # spme_fft.wgsl, integrate_vv.wgsl, reduce.wgsl
│   │   │   ├── runtime/               # ComputeWorker, OffscreenCanvas coordinator, batched stepping,
│   │   │   │                          # buffer sizing/growth, watchdog, checkpoint encode/decode hook
│   │   │   └── constants.ts           # Frozen CODATA/GROMACS physical constants & unit conversions
│   ├── wasm-io/                       # @virialmd/wasm-io (Phase 2a+): Rust/WASM parsers & codecs
│   │   └── src/                       # GROMACS (.gro/.top/.itp virtual map/.mdp), LAMMPS (.data/.in),
│   │                                  # VMDCHK01 binary checkpoints, VMDTRJ01 quantized trajectories
│   ├── wasm-analysis/                 # @virialmd/wasm-analysis (Phase 4): Rust/WASM + GPU observables
│   │   └── src/                       # g(r), unwrapped MSD/D, aligned RMSD/RMSF, Rg, SASA, H-bonds,
│   │                                  # Flyvbjerg-Petersen blocking, equilibration detection
│   └── renderer/                      # @virialmd/renderer (Phase 4): Zero-copy WebGPU 3D viewport
│       └── src/                       # Instanced Spacefill/Ball-and-Stick/Licorice reading pos_hi,
│                                      # PBC wireframe, solvent filter, dark/publication themes, PNG/WebM
├── apps/
│   ├── web/                           # @virialmd/web: Svelte + Vite Viewport-First Scientific Workbench
│   │   ├── static/
│   │   │   └── virialmd-logo.jpeg     # Copied from root `VirialMD logo.jpeg` during Phase 1 scaffold
│   │   └── src/                       # Command Bar + 4 Workbench Zones, IndexedDB/OPFS local-first
│   │                                  # store, 3 built-in presets, uPlot Canvas telemetry, AI drawer
│   └── worker/                        # @virialmd/worker (Phase 3+): Optional self-hostable CF Worker
│       ├── wrangler.toml              # Same-origin /api/* routes, D1 binding, B2 & AI env vars
│       ├── migrations/                # Versioned D1 SQL migrations (0001_initial.sql, ...)
│       └── src/                       # Pure Web Crypto auth, CSRF, D1 metadata, B2 aws4fetch, AI proxy
└── tests/
    ├── oracles/                       # GROMACS (gmx_d/gmx) & LAMMPS oracle generators + MDAnalysis scripts
    ├── local-s3/                      # SigV4-verifying local S3 server (Phase 3 non-Docker fallback)
    └── e2e/                           # Playwright WebGPU specs: phase1..phase4.spec.ts
```

### Root Verification Scripts (`package.json`)
- `pnpm test:phase1` — Double-float shader contraction unit test, small-box stencil test, determinism check, GROMACS (`gmx_d`) / LAMMPS Argon single-step parity, 10,000-step NVE energy conservation.
- `pnpm test:phase2a` — Rust/WASM parser unit tests (`cargo test`), SPC/E rigid water & solvated alanine dipeptide bonded/Reaction-Field/SETTLE/SHAKE/RATTLE force/virial parity, 5,000-step constraint residuals, NVT/NPT $3\sigma$ ensemble validation.
- `pnpm test:phase2b` — Stockham 3D FFT unit tests, SPME single-step force/energy/virial parity vs. GROMACS SPME, LINCS residuals, triclinic acute-corner Wigner-Seitz MIC & Parrinello-Rahman virial tests.
- `pnpm test:phase3` — Local-First IndexedDB persistence test, `wrangler dev` + local S3/MinIO auth/CSRF/lock-takeover/two-phase commit/multipart/`Range` streaming tests, same-adapter bitwise checkpoint resume, cross-adapter single-step parity.
- `pnpm test:phase4` — `MDAnalysis` observable parity ($g(r)$, MSD/$D$, RMSD/RMSF, $R_g$, H-bonds, analytical SASA), 10k-atom rendering FPS & zero main-thread blocking check, Local-First workbench E2E + AI mock deep-link checks.

---

## 2. Single-Device Worker & Decoupled Execution Architecture

- **Single `GPUDevice` Ownership:** The main thread transfers an `OffscreenCanvas` once to the dedicated Compute Web Worker. Both WGSL compute pipelines and 60 FPS 3D render pipelines share that single `GPUDevice`, reading `pos_buf` (`pos_hi`) with **true zero-copy** (no `mapAsync` or `postMessage` coordinate copies for rendering).
- **Decoupled Batched Stepping Loop:**
  - MD integration runs in an independent async loop paced via `queue.onSubmittedWorkDone()` / `MessageChannel` (never driven by `requestAnimationFrame`), so background tabs do not throttle simulation throughput.
  - Each `GPUCommandEncoder` batches $M$ timesteps dynamically auto-tuned to target **16–50 ms** wall time per `queue.submit()` (preventing per-step sync stalls and Windows WDDM ~2 s GPU TDR timeouts on 100k-atom systems).
  - Neighbor-list rebuilds inside a batch are triggered on-GPU via **`dispatchWorkgroupsIndirect()`** (core WebGPU 1.0) using a 1-thread `check_rebuild` kernel, requiring **zero per-step CPU readbacks**.
  - Thermostat/barostat scaling factors (V-rescale, C-rescale, Parrinello-Rahman) are computed in a 1-thread WGSL control kernel directly from deterministic Pass-2 reduced buffers.
- **Consistent Snapshot Rendering:** Worker `requestAnimationFrame` renders `pos_buf` strictly **between complete-step batches** (never mid-Velocity-Verlet) when the document is visible.
- **Scale Envelope & Portable Resource Caps:**
  - Target system size: **1,000–100,000 atoms**.
  - Request elevated `requiredLimits` up to `adapter.limits` (`maxStorageBufferBindingSize`, `maxBufferSize`, `maxStorageBuffersPerShaderStage`) while enforcing hard portable shader bounds across every pipeline:
    - Storage buffer bindings per shader stage: **$\le 8$** (verified per kernel in Section 4.4)
    - Compute workgroup size: **$\le 256$** invocations (default `128` for reductions/forces, `256` for linear scans)
    - Workgroup shared memory: **$\le 16\text{ KiB}$** (`16,384` bytes; current peak = `10.0 KiB`)
- **Main-Thread Browser Resilience:** Screen Wake Lock (`navigator.wakeLock`, re-acquired on `visibilitychange`), pointer/wheel/resize camera forwarding, throttled ~10–15 Hz telemetry snapshots to UI, and graceful `device.lost` recovery from latest local/cloud checkpoint.

---

## 3. Canonical Units, Frozen Physical Constants & Mathematical Conventions

### 3.1 Canonical Internal Units (GROMACS Standard)
All GPU buffers, WGSL shaders, and binary checkpoints strictly use canonical GROMACS units:

| Quantity | Canonical Unit | Exact Relation |
| :--- | :--- | :--- |
| Length | $\text{nm}$ | $1\text{ nm} = 10^{-9}\text{ m}$ |
| Time | $\text{ps}$ | $1\text{ ps} = 10^{-12}\text{ s}$ |
| Mass | $\text{amu}$ ($\text{g/mol}$) | $1\text{ amu} = 10^{-3}\text{ kg/mol}$ |
| Energy | $\text{kJ/mol}$ | $K = \frac{1}{2}\sum_i m_i v_i^2$ (factor $= 1$) |
| Force | $\text{kJ}\cdot\text{mol}^{-1}\cdot\text{nm}^{-1}$ | $\mathbf{a} = \mathbf{F}/m$ in $\text{nm/ps}^2$ (factor $= 1$) |
| Velocity | $\text{nm/ps}$ | $1\text{ nm/ps} = 10^3\text{ m/s}$ |
| Charge | $e$ | Elementary charge |
| Temperature | $\text{K}$ | $T = 2 E_{\text{kin}} / (N_{\text{dof}} k_B)$ |
| Pressure | $\text{bar}$ | $1\text{ bar} = 10^5\text{ Pa}$ |

### 3.2 Frozen Physical Constants & LAMMPS Boundary Conversions
- Boltzmann constant: $k_B = 0.008314462618\text{ kJ}\cdot\text{mol}^{-1}\cdot\text{K}^{-1}$
- Coulomb constant (`ONE_4PI_EPS0`): $f = \frac{1}{4\pi\varepsilon_0} = 138.935457644\text{ kJ}\cdot\text{nm}\cdot\text{mol}^{-1}\cdot e^{-2}$
- Pressure conversion factor: $P_{\text{fac}} = 10^{22}/N_A = 16.6053906717\text{ bar}/(\text{kJ}\cdot\text{mol}^{-1}\cdot\text{nm}^{-3})$
- **LAMMPS `units real` $\to$ Canonical:**
  - Length: $1\text{ \AA} = 0.1\text{ nm}$
  - Time: $1\text{ fs} = 0.001\text{ ps}$
  - Energy: $1\text{ kcal/mol} = 4.184\text{ kJ/mol}$
  - Force: $1\text{ kcal}\cdot\text{mol}^{-1}\cdot\text{\AA}^{-1} = 41.84\text{ kJ}\cdot\text{mol}^{-1}\cdot\text{nm}^{-1}$
  - Velocity: $1\text{ \AA/fs} = 100.0\text{ nm/ps}$
  - Pressure: $1\text{ atm} = 1.01325\text{ bar}$
- **LAMMPS `units metal` $\to$ Canonical:**
  - Length: $1\text{ \AA} = 0.1\text{ nm}$; Time: $1\text{ ps} = 1.0\text{ ps}$; Velocity: $1\text{ \AA/ps} = 0.1\text{ nm/ps}$
  - Energy: $1\text{ eV} = 96.4853321233\text{ kJ/mol}$; Force: $1\text{ eV/\AA} = 964.853321233\text{ kJ}\cdot\text{mol}^{-1}\cdot\text{nm}^{-1}$
  - Pressure: $1\text{ bar} = 1.0\text{ bar}$
- **LAMMPS `units lj` (Dimensionless Reduced Mode):**
  - Explicit mode flag (`SIM_FLAG_REDUCED_LJ`): $\sigma_0 = 1\text{ nm}$, $\epsilon_0 = 1\text{ kJ/mol}$, $m_0 = 1\text{ amu}$, $k_B = 1.0$, $f = 1.0$, $P_{\text{fac}} = 1.0$, $\tau^* = 1\text{ ps}$.

### 3.3 Upper-Triangular Column-Vector Triclinic Box Matrix $\mathbf{H}$
Every stage (PBC wrap, MIC, fractional cell lists, SPME B-splines, barostats, checkpoints, analysis) uses the **upper-triangular column-vector box matrix** $\mathbf{H} = [\mathbf{a}, \mathbf{b}, \mathbf{c}]$:

$$\mathbf{H} = \begin{pmatrix} l_x & xy & xz \\ 0 & l_y & yz \\ 0 & 0 & l_z \end{pmatrix}, \qquad \mathbf{H}^{-1} = \begin{pmatrix} 1/l_x & -xy/(l_x l_y) & (xy\cdot yz - l_y\cdot xz)/(l_x l_y l_z) \\ 0 & 1/l_y & -yz/(l_y l_z) \\ 0 & 0 & 1/l_z \end{pmatrix}$$

- Column vectors: $\mathbf{a} = (l_x, 0, 0)^T$, $\mathbf{b} = (xy, l_y, 0)^T$, $\mathbf{c} = (xz, yz, l_z)^T$, volume $V = l_x l_y l_z$.
- **GROMACS mapping** (GROMACS stores lower-triangular row vectors $\mathbf{v}_1, \mathbf{v}_2, \mathbf{v}_3$): $\mathbf{H} = \mathbf{B}_{\text{GMX}}^T$, i.e., $l_x = v_{1x}, l_y = v_{2y}, l_z = v_{3z}, xy = v_{2x}, xz = v_{3x}, yz = v_{3y}$.
- **LAMMPS mapping:** $l_\alpha = \alpha_{\text{hi}} - \alpha_{\text{lo}}$ and tilt factors $(xy, xz, yz)$ directly (after unit scaling).
- **Fractional & Reciprocal Relations:** $\mathbf{r} = \mathbf{H}\mathbf{s}$, $\mathbf{s} = \mathbf{H}^{-1}\mathbf{r}$, reciprocal wavevector $\mathbf{m} = (\mathbf{H}^{-1})^T \mathbf{k}$ so $\mathbf{m}\cdot\mathbf{r} = \mathbf{k}\cdot\mathbf{s}$ with zero transpose ambiguity.
- **Triclinic Correctness Guards:**
  1. **Perpendicular-height cell sizing:** $h_{\perp,\alpha} = 1 / \|(\mathbf{H}^{-1})_{\text{row }\alpha}\|_2$. Choose $n_\alpha = \max(1, \lfloor h_{\perp,\alpha} / r_{\text{list}} \rfloor)$ so the $3\times 3\times 3$ fractional stencil with explicit lattice shift $\mathbf{n} \in \{-1, 0, +1\}^3$ (deduplicated when $n_\alpha < 3$) captures every image within $r_{\text{list}}$.
  2. **Exact Reduced-Box MIC (Phase 2b):** Maintain reduced tilt bounds ($|xy| \le l_x/2$, $|xz| \le l_x/2$, $|yz| \le l_y/2$). Perform back-substitution ($z \to y \to x$ shift) followed by testing adjacent lattice shift candidates $\delta\mathbf{n} \in \{-1, 0, +1\}^3$ whenever $|\Delta\mathbf{r}|^2$ could fall outside the Wigner-Seitz Voronoi cell near acute corners.

### 3.4 Virial Tensor & Pressure Sign Convention
With minimum-image displacement $\mathbf{r}_{ij} = \mathbf{r}_i - \mathbf{r}_j$ (vector from $j$ to $i$) and $\mathbf{F}_{ij}$ the force acting on $i$ due to $j$:
- Full-neighbor-list internal virial (positive for repulsive forces):
  $$\mathbf{W} = \frac{1}{2} \sum_i \sum_{j \ne i} \mathbf{r}_{ij} \otimes \mathbf{F}_{ij}$$
- Kinetic tensor: $\mathbf{K} = \frac{1}{2} \sum_i m_i (\mathbf{v}_i \otimes \mathbf{v}_i)$.
- Instantaneous pressure tensor: $\mathbf{P} = \frac{P_{\text{fac}}}{V}(2\mathbf{K} + \mathbf{W})$, scalar pressure $P = \frac{1}{3}\text{Tr}(\mathbf{P})$.
- **GROMACS `.edr` Oracle Mapping:** GROMACS reports $\boldsymbol{\Xi}_{\text{GMX}} = -\frac{1}{2}\mathbf{W}$, so oracle comparisons apply $\mathbf{W}_{\text{ref}} = -2\boldsymbol{\Xi}_{\text{GMX}}$.
- **Bonded & Constraint Virials:** Never accumulate $\mathbf{r}_i \otimes \mathbf{F}_i$ from wrapped coordinates.
  - 3-body angle ($i\text{-}j\text{-}k$): $\mathbf{r}_{ij}\otimes\mathbf{F}_i + \mathbf{r}_{kj}\otimes\mathbf{F}_k$ (MIC vectors relative to central atom $j$).
  - 4-body dihedral ($i\text{-}j\text{-}k\text{-}l$): $\mathbf{r}_{ij}\otimes\mathbf{F}_i + \mathbf{r}_{kj}\otimes\mathbf{F}_k + (\mathbf{r}_{lk} + \mathbf{r}_{kj})\otimes\mathbf{F}_l$.
  - Constraints (SETTLE via intra-molecular vectors from O/COM, SHAKE/RATTLE, LINCS): explicit $\sum_{\text{pairs}} \mathbf{r}_{ab} \otimes \mathbf{F}_{ab}^{\text{constr}}$.
  - PME neutralizing background (Phase 2b): include volume-derivative virial whenever $Q_{\text{tot}} \ne 0$.

### 3.5 Matched Force-Continuous Lennard-Jones Potential (`Force-switch` / `lj/gromacs`)
For $p \in \{6, 12\}$ with switch onset $r_1 = r_{\text{switch}}$ and cutoff $r_c$ ($\Delta = r_c - r_1 > 0$), precompute per-$p$ spline constants in `f64` on CPU (identical for all LJ pairs; scaled by $C_{12} = 4\epsilon\sigma^{12}, C_6 = 4\epsilon\sigma^6$):

$$A_p = \frac{p\big((p+1)r_1 - (p+4)r_c\big)}{r_c^{p+2}\Delta^2}, \qquad B_p = \frac{p\big((p+3)r_c - (p+1)r_1\big)}{r_c^{p+2}\Delta^3}, \qquad C_p = \frac{1}{r_c^p} - \frac{A_p}{3}\Delta^3 - \frac{B_p}{4}\Delta^4$$

For $r < r_c$ (guarded strictly by `if (r2 < rc2)`):
- $r \le r_1$: $\Phi_p(r) = r^{-p} - C_p$, $\quad \psi_p(r) = p\,r^{-(p+1)}$
- $r_1 < r < r_c$: $u = r - r_1$, $\quad \Phi_p(r) = r^{-p} - \frac{A_p}{3}u^3 - \frac{B_p}{4}u^4 - C_p$, $\quad \psi_p(r) = p\,r^{-(p+1)} + A_p u^2 + B_p u^3$
- Potential & force: $V_{\text{LJ}}(r) = C_{12}\Phi_{12}(r) - C_6\Phi_6(r)$, $\quad \mathbf{F}_{ij} = \big(C_{12}\psi_{12}(r) - C_6\psi_6(r)\big)\frac{\mathbf{r}_{ij}}{r}$.
- Matches GROMACS `vdw-modifier = Force-switch` and LAMMPS `pair_style lj/gromacs` analytically (`DispCorr = no`).

---

## 4. WGSL Precision, Buffer Layouts & Pipeline Resource Budget

### 4.1 Double-Float (`df = vec2<f32>`) Arithmetic & Contraction Guard
- **Uniform-Backed Bitwise Algebraic Barrier:**
  ```wgsl
  // u.zero_u32 is always 0u in SimUniforms; completely opaque to fast-math reassociation & fma contraction.
  fn no_opt(x: f32) -> f32 {
    return bitcast<f32>(bitcast<u32>(x) ^ u.zero_u32);
  }
  ```
- **`TwoSum(a, b)`:** Computes exact `(s, e)` with every intermediate subtraction guarded by `no_opt()`.
- **`TwoProd(a, b)`:** Portable **Veltkamp splitting** ($C = 4097.0 = 2^{12} + 1$) with `no_opt()` guarding `c = no_opt(4097.0 * a); a_hi = no_opt(c - no_opt(c - a)); a_lo = no_opt(a - a_hi)` (never relying on unguaranteed WGSL `fma()` single-rounding).
- **Antisymmetric Pairwise Separation:** Both `pos_i - pos_j` AND PBC minimum-image wrapping execute in `hi/lo` double-float precision before narrowing `(dx, dy, dz)` to `f32` for force evaluation, guaranteeing exact `df_sub(a, b) == -df_sub(b, a)` $\implies \mathbf{F}_{ij} = -\mathbf{F}_{ji}$ and machine-precision linear momentum conservation.
- **Compensated Accumulation:** Per-atom force sums accumulate in `df` registers (`TwoSum`). Positions (`pos_hi/lo`), velocities (`vel_hi/lo`), Verlet references (`r_ref_hi/lo`), box matrices ($\mathbf{H}, \mathbf{H}_{\text{ref}}$), and global reductions stay in `hi/lo` double-float.
- **Stateless PRNG:** Counter-based **Philox4x32-10** seeded with `(global_seed_lo, global_seed_hi, step_lo, stream_or_atom_id)` for deterministic Maxwell-Boltzmann initialization, V-rescale, Langevin, and C-rescale stochastic terms.

### 4.2 Frozen WGSL Struct & Storage Buffer Layouts (16-Byte Aligned)

```wgsl
// Binding 0 (Group 0) — Uniform Buffer (does NOT count toward 8 storage-buffer limit)
struct SimUniforms {
  n_atoms: u32,           n_types: u32,         n_cells: u32,          flags: u32,
  dt: f32,                half_dt: f32,         rc: f32,               rc2: f32,
  r_switch: f32,          r_list: f32,          r_list2: f32,          half_skin2: f32,
  zero_u32: u32,          prng_seed_lo: u32,    prng_seed_hi: u32,     cell_atoms_base: u32,
  cell_nx: u32,           cell_ny: u32,         cell_nz: u32,          excl_data_base: u32,
  a6: f32,                b6: f32,              c6_shift: f32,         pad0: f32,
  a12: f32,               b12: f32,             c12_shift: f32,        pad1: f32,
  rf_krf: f32,            rf_crf: f32,          coulomb_const: f32,    kb_const: f32,
  p_fac: f32,             ewald_beta: f32,      n_dof: f32,            target_temp: f32,
  target_press: f32,      tau_t: f32,           tau_p: f32,            compressibility: f32,
}; // 160 bytes (10 × vec4)

// Storage Buffer: pos_buf (32 bytes/atom — compact L1 cache stride + direct zero-copy render input)
struct AtomPosDF {
  hi: vec4<f32>,          // xyz = pos_hi (nm), w = charge (e)
  lo: vec4<f32>,          // xyz = pos_lo (nm), w = bitcast<f32>(atom_type_id: u32)
};

// Storage Buffer: vel_img_buf (48 bytes/atom)
struct AtomVelImgDF {
  vel_hi: vec4<f32>,      // xyz = vel_hi (nm/ps), w = inv_mass (1/amu; 0.0 = frozen)
  vel_lo: vec4<f32>,      // xyz = vel_lo (nm/ps), w = mass (amu)
  img:    vec4<i32>,      // xyz = periodic image flags (nx, ny, nz), w = mol_id (i32)
};

// Storage Buffer: force_buf (32 bytes/atom)
struct AtomForceDF {
  hi: vec4<f32>,          // xyz = force_hi (kJ/(mol*nm)), w = e_pot_atom_hi (kJ/mol)
  lo: vec4<f32>,          // xyz = force_lo (kJ/(mol*nm)), w = e_pot_atom_lo (kJ/mol)
};

// Storage Buffer: ref_buf (32 bytes/atom — Verlet skin reference coordinates)
struct AtomRefDF {
  r_ref_hi: vec4<f32>,    // xyz = r_ref_hi (nm), w = 0.0
  r_ref_lo: vec4<f32>,    // xyz = r_ref_lo (nm), w = 0.0
};

// Storage Buffer: nb_pair_params (16 bytes per (type_i, type_j) pair; size = n_types * n_types)
struct NbPairParam {
  c6: f32,                // 4 * eps * sigma^6
  c12: f32,               // 4 * eps * sigma^12
  sigma: f32,             // preserved for diagnostics / linear-shift styles
  eps: f32,
};

// Storage Buffer: sim_state_buf (single GPU-resident dynamic state, 16-byte aligned)
struct SimState {
  // Active box H (columns a,b,c) and inverse H^-1 in hi/lo double-float
  h_col_hi:     array<vec4<f32>, 3>,  // [0]=a_hi, [1]=b_hi, [2]=c_hi
  h_col_lo:     array<vec4<f32>, 3>,
  hinv_row_hi:  array<vec4<f32>, 3>,  // rows of H^-1 for fast s = H^-1 r and m = (H^-1)^T k
  hinv_row_lo:  array<vec4<f32>, 3>,
  // Reference box H_ref at last neighbor-list rebuild (persisted in checkpoints!)
  href_col_hi:  array<vec4<f32>, 3>,
  href_col_lo:  array<vec4<f32>, 3>,
  // Deterministic reduced observables (each vec2<f32> = df(hi, lo), paired into vec4)
  e_lj_coul:    vec4<f32>,            // xy = e_lj_df,       zw = e_coul_sr_df
  e_lr_bonded:  vec4<f32>,            // xy = e_coul_lr_df,  zw = e_bonded_df
  e_kin_tot:    vec4<f32>,            // xy = e_kin_df,      zw = e_pot_total_df
  vir_diag_hi:  vec4<f32>,            // xyz = W_xx, W_yy, W_zz (hi), w = W_xy (hi)
  vir_diag_lo:  vec4<f32>,            // xyz = W_xx, W_yy, W_zz (lo), w = W_xy (lo)
  vir_off_df:   vec4<f32>,            // xy = W_xz_df,       zw = W_yz_df
  kin_diag_hi:  vec4<f32>,            // xyz = K_xx, K_yy, K_zz (hi), w = K_xy (hi)
  kin_diag_lo:  vec4<f32>,            // xyz = K_xx, K_yy, K_zz (lo), w = K_xy (lo)
  kin_off_df:   vec4<f32>,            // xy = K_xz_df,       zw = K_yz_df
  // Thermostat / barostat state (Phase 2a/2b GPU-side control)
  thermo_baro:  vec4<f32>,            // x = vel_scale, y = iso_box_scale, z = pr_state0, w = pr_state1
  baro_tensor:  array<vec4<f32>, 3>,  // anisotropic Parrinello-Rahman box velocity/scale (Phase 2b)
  // Step counters & Verlet rebuild state
  step_lo: u32,           step_hi: u32,        rebuild_needed: u32,   rebuild_count: u32,
  nlist_capacity: u32,    nlist_entries: u32,  max_disp2_u32: u32,    batch_aborted: u32,
};

// Storage Buffer: diag_buf (64 bytes — GPU diagnostics watchdog)
struct GpuDiagnostics {
  cell_overflow:      atomic<u32>,
  nlist_overflow:     atomic<u32>,
  pme_fixed_overflow: atomic<u32>,
  constraint_nonconv: atomic<u32>,
  nan_inf_detected:   atomic<u32>,
  max_nlist_degree:   atomic<u32>,
  required_nlist_cap: atomic<u32>,
  reserved:           array<atomic<u32>, 9>,
};

// Storage Buffer: reduce_scratch_buf (80 bytes per workgroup = 10 double-floats)
struct ReducePartial {
  e0: vec2<f32>, e1: vec2<f32>,       // e.g. (E_lj, E_coul) or (E_kin, max_disp2)
  t0: vec2<f32>, t1: vec2<f32>, t2: vec2<f32>, // xx, yy, zz
  t3: vec2<f32>, t4: vec2<f32>, t5: vec2<f32>, // xy, xz, yz
  extra0: vec2<f32>, extra1: vec2<f32>,        // per-term energy / momentum check
}; // 80 bytes; WG_SIZE=128 => 10,240 B shared memory (< 16 KiB limit)
```

### 4.3 Deterministic Cell List, Compact CSR Verlet Neighbor List & Extensible Bonded/Exclusion CSR Layouts
- **Combined Cell CSR (`cell_csr_buf: array<u32>`):** `[ cell_offsets (n_cells + 1 u32) | cell_atoms (n_atoms u32) ]` (`u.cell_atoms_base = n_cells + 1`).
  - Built deterministically: `cell_count` $\to$ deterministic exclusive prefix sum $\to$ `cell_scatter` $\to$ `cell_sort` (1 thread/cell, in-place Ciura Shell sort by ascending `atom_id`).
  - Handles small boxes ($n_\alpha < 3$) safely by clamping/deduplicating stencil neighbor cell indices so no pair is ever double-counted.
- **Combined Exclusion CSR (`excl_csr_buf: array<u32>`):** `[ excl_offsets (n_atoms + 1 u32) | excluded_atom_ids (M_excl u32) ]` (`u.excl_data_base = n_atoms + 1`), sorted ascending per atom for $O(\log d)$ binary search during neighbor-list construction AND reused directly in Phase 2b SPME to subtract reciprocal-space $-\frac{f q_i q_j}{r}\text{erf}(\beta r)$ leakage for 1-2/1-3/1-4 exclusions. (Phase 1 binds a 2-element dummy `[0u, 0u]` buffer.)
- **Compact CSR Full Verlet Neighbor List (`nlist_offsets: array<u32>`, `nlist_indices: array<u32>`):**
  - 3-pass deterministic build: `nlist_count` (counts $r^2 < r_{\text{list}}^2$ excluding self & exclusions) $\to$ deterministic exclusive prefix sum $\to$ check `total <= nlist_capacity` (on overflow: set `diag.nlist_overflow = 1`, `diag.required_nlist_cap = total`, `sim_state.batch_aborted = 1`; never truncate silently!) $\to$ `nlist_fill` $\to$ `nlist_sort`.
  - **Per-Atom Neighbor Sort (`nlist_sort`):** 1 thread per atom sorts `nlist_indices[start..end]` **in-place in storage memory** by ascending `neighbor_atom_id` using the **Ciura Shell sort gap sequence** `[701, 301, 132, 57, 23, 10, 4, 1]` ($O(K^{1.3})$, zero large thread-private arrays, no register spilling on 750+ water neighbors).
  - **Verlet Skin & Minimum-Image Trigger:** Displacement $\Delta\mathbf{r}_i = \text{MIC}(\mathbf{r}_i - \mathbf{r}_{\text{ref},i})$ is computed in `hi/lo` double-float so PBC box crossings never trigger false rebuilds; rebuild fires via `dispatchWorkgroupsIndirect` whenever $\max_i |\Delta\mathbf{r}_i|^2 \ge (r_{\text{skin}}/2)^2$.
  - **Cutoff Guard:** Force accumulation enforces `if (r2 < u.rc2)` strictly so skin entries contribute exact zero.
- **Extensible Atom-Centric Bonded CSR Layouts (Phase 2a–2b):**
  - Separate read-only CSR gather buffers per interaction type (`bonds`, `angles`, `dihedrals_proper` `funct` 1/3/9, `dihedrals_improper` `funct` 2/4, `pairs_14`), each storing `[ atom_offsets (N+1 u32) | packed_term_ref (term_idx << 2 | atom_role) ]` in ascending `term_idx` order + flat `term_params` array. Each atom thread computes only its own force contribution (zero float atomics, unbounded incident valence > 32).
- **Extensible Constraint & SPME Layouts (Phase 2a–2b):**
  - Constraints: 1 thread per SETTLE water molecule (analytical position + analytical velocity pass + intra-molecular constraint virial) and 1 thread per connected SHAKE/RATTLE/LINCS constraint cluster (or graph-colored batch) — zero float atomics.
  - SPME (Phase 2b): power-of-2 radix-2 Stockham 3D WGSL FFT; 4th-order cubic B-spline charge spreading in fractional coordinates $\mathbf{s} = \mathbf{H}^{-1}\mathbf{r}$ using scaled `i32` fixed-point atomics ($2^{24}$ counts/$e$, $\pm 128\,e$ headroom/node, signed-overflow checked on `atomicAdd` return value into `diag.pme_fixed_overflow`); tinfoil boundaries ($\epsilon_{\text{surface}} = \infty$), self-energy + neutralizing background (and virial when $Q_{\text{tot}} \ne 0$).

### 4.4 Storage Buffer Binding Budget Audit (Hard Cap: $\le 8$ Per Stage)

| Compute / Render Stage | Storage Buffers Bound | Count ($\le 8$) | Workgroup Size | Shared Mem ($\le 16\text{ KiB}$) |
| :--- | :--- | :---: | :---: | :---: |
| `cell_count` | `pos`, `sim_state`, `cell_csr`, `diag` | **4** | 128 | 0 B |
| `prefix_sum` (2-level Blelloch) | `in`, `out`, `block_sums` | **3** | 256 | 2 KiB |
| `cell_scatter` | `pos`, `sim_state`, `cell_csr`, `cell_cursor`, `diag` | **5** | 128 | 0 B |
| `cell_sort` | `cell_csr` | **1** | 64 | 0 B |
| `nlist_count` | `pos`, `sim_state`, `cell_csr`, `excl_csr`, `nlist_counts`, `diag` | **6** | 128 | 0 B |
| `nlist_fill` | `pos`, `sim_state`, `cell_csr`, `excl_csr`, `nlist_offsets`, `nlist_indices`, `diag` | **7** | 128 | 0 B |
| `nlist_sort` (in-place Ciura Shell) | `nlist_offsets`, `nlist_indices` | **2** | 64 | 0 B |
| `force_nb` (+ Pass-1 reduction) | `pos`, `sim_state`, `nb_pair_params`, `nlist_offsets`, `nlist_indices`, `force`, `reduce_scratch`, `diag` | **8** | 128 | 10 KiB |
| `force_bonded_*` / `force_excl_pme` | `pos`, `sim_state`, `term_csr`, `term_data`, `force`, `reduce_scratch`, `diag` | **7** | 128 | 10 KiB |
| `vv_step1` (+ MIC disp Pass-1) | `pos`, `vel_img`, `force`, `ref`, `sim_state`, `reduce_scratch`, `diag` | **7** | 128 | 1 KiB |
| `vv_step2` (+ $K$ tensor Pass-1) | `vel_img`, `force`, `sim_state`, `reduce_scratch`, `diag` | **5** | 128 | 10 KiB |
| `reduce_pass2` + `ensemble_ctrl` | `reduce_scratch`, `sim_state`, `indirect_args`, `diag` | **4** | 128 | 10 KiB |
| `render_atoms` (zero-copy 3D) | `pos`, `visual_atom_buf` | **2** | vertex/frag | N/A |

Every single pipeline stays strictly within **$\le 8$ storage buffers**, **$\le 256$ workgroup invocations**, and **$\le 16\text{ KiB}$ workgroup shared memory** (compatible with both hardware Intel/NVIDIA/Apple/AMD GPUs and SwiftShader's 10-buffer / 256-invocation limits).

---

## 5. Persistence, Checkpoints, Trajectory Codec & Cloud Backend

### 5.1 Binary Checkpoint Format (`VMDCHK01`) & Reproducibility Contract
- Little-endian binary blob with SHA-256 checksum verified **before** uploading buffers to GPU.
- **Fixed Header (256 bytes):** Magic `"VMDCHK01"` (8B), `version: u32 = 1`, `flags: u32`, `n_atoms: u32`, `step: u64`, `rebuild_count: u64`, `prng_seed: u64`, `prng_step: u64`, exact `f32` `hi/lo` bit patterns for active box $\mathbf{H}$ and reference box $\mathbf{H}_{\text{ref}}$ (36 `f32` = 144B), thermostat/barostat state (16B), `payload_bytes: u64`, `sha256: [u8; 32]`.
- **Payload (zero adapter-specific state):** `pos_hi/lo`, `vel_hi/lo`, `img_xyz`, `r_ref_hi/lo`, virial/pressure history ring buffer.
- **Resume Invariant:** Reloading reconstructs the initial neighbor list **from `(r_ref, box_ref)`** (sorted ascending per atom) and deterministically recomputes $\mathbf{F}(T)$ prior to step $T+1$'s first Velocity Verlet half-kick.
  - **Same Adapter:** Bitwise-identical positions (`hi/lo`), velocities (`hi/lo`), and energies.
  - **Cross-Vendor / Cross-Adapter:** Exact endian-independent deserialization, single-step force/position/energy agreement within $10^{-6}$ relative error, and statistically indistinguishable ensemble averages.

### 5.2 Quantized Trajectory Chunk Format (`VMDTRJ01`)
- Header + fixed-stride byte-offset frame index table (`{ step: u64, time_ps: f64, byte_offset: u64, byte_length: u32 }`) supporting HTTP `Range` scrubbing.
- Each frame encodes full box matrix $\mathbf{H}$ (`9 × f32`), periodic image flags (or unwrapped reference), and `.xtc`-inspired fixed-precision quantized coordinates (default `0.001 nm`).

### 5.3 Local-First Mode (IndexedDB + OPFS — Zero Cloud Keys Required)
- Default runtime requires zero Cloudflare, Backblaze B2, or AI credentials (`sync_mode = 'local'`).
- IndexedDB database `virialmd_local_v1`:
  - `sessions`: `{ id, name, source, config_json, latest_step, sync_mode, cloud_sim_id?, updated_at }`
  - `checkpoints`: `{ key: "${session_id}:${step}", session_id, step, sha256, byte_length, blob | opfs_path, created_at }`
  - `trajectory_chunks`: `{ key: "${session_id}:${chunk_idx}", session_id, chunk_idx, start_step, end_step, frame_count, blob | opfs_path }`
  - `metrics`: `{ key: "${session_id}:${step}", session_id, step, time_ps, e_tot, e_pot, e_kin, temp_k, press_bar }`
- Payloads $> 32\text{ MiB}$ spill seamlessly to Origin Private File System (OPFS) while IndexedDB stores metadata pointers.

### 5.4 Optional Self-Hostable Cloudflare D1 SQL Schema & Same-Origin `/api/*` Contract
- **Same-Origin Deployment:** Serve `apps/web` and `/api/*` from the **same origin** (Cloudflare Pages Functions / Worker Route on one domain; Vite dev proxy locally) so `SameSite=Lax` session cookies are never blocked by Public Suffix List boundaries.
- **Auth & CSRF (Pure Web Crypto):** `PBKDF2-SHA256` pinned to **`100_000` iterations** with 16-byte CSPRNG salt + constant-time verify; `HMAC-SHA256` JWT (`sub`, `iat`, `exp`) in `HttpOnly; Secure; SameSite=Lax; Path=/` cookie (`Secure` relaxed strictly on `http://localhost`); verify `Origin` header on `POST`/`PUT`/`DELETE`; enforce `user_id` ownership on every query.
- **D1 Limits Compliance:** Every row `< 64 KB` (hard cap `< 2 MB`), query results `< 50 MB`, statements `< 100` bound params (chunked `db.batch()`), keyset pagination (`WHERE id > ? ORDER BY id LIMIT ?`).

```sql
-- apps/worker/migrations/0001_initial.sql
CREATE TABLE users (
  id            TEXT PRIMARY KEY,
  email         TEXT NOT NULL UNIQUE,
  password_hash TEXT NOT NULL,
  password_salt TEXT NOT NULL,
  created_at    INTEGER NOT NULL
);

CREATE TABLE simulations (
  id                    TEXT PRIMARY KEY,
  user_id               TEXT NOT NULL REFERENCES users(id),
  name                  TEXT NOT NULL,
  engine_version        TEXT NOT NULL,
  config_json           TEXT NOT NULL,              -- capped <= 32 KiB
  input_bundle_key      TEXT,
  session_token         TEXT,
  session_locked_at     INTEGER,
  latest_step           INTEGER NOT NULL DEFAULT -1, -- -1 so step 0 commits cleanly
  latest_checkpoint_key TEXT,
  status                TEXT NOT NULL DEFAULT 'idle',
  created_at            INTEGER NOT NULL,
  updated_at            INTEGER NOT NULL
);
CREATE INDEX idx_simulations_user ON simulations(user_id, updated_at DESC);

CREATE TABLE checkpoints (
  id          INTEGER PRIMARY KEY AUTOINCREMENT,
  sim_id      TEXT NOT NULL REFERENCES simulations(id),
  user_id     TEXT NOT NULL,
  step        INTEGER NOT NULL,
  b2_key      TEXT NOT NULL UNIQUE,                 -- checkpoints/{sim_id}/step_{step}_{nonce}.chk
  sha256      TEXT NOT NULL,
  byte_length INTEGER NOT NULL,
  created_at  INTEGER NOT NULL,
  UNIQUE(sim_id, step)
);
CREATE INDEX idx_checkpoints_sim_id ON checkpoints(sim_id, id);

CREATE TABLE trajectory_chunks (
  id          INTEGER PRIMARY KEY AUTOINCREMENT,
  sim_id      TEXT NOT NULL REFERENCES simulations(id),
  user_id     TEXT NOT NULL,
  chunk_index INTEGER NOT NULL,
  start_step  INTEGER NOT NULL,
  end_step    INTEGER NOT NULL,
  frame_count INTEGER NOT NULL,
  b2_key      TEXT NOT NULL UNIQUE,
  byte_length INTEGER NOT NULL,
  created_at  INTEGER NOT NULL,
  UNIQUE(sim_id, chunk_index)
);
CREATE INDEX idx_traj_sim_id ON trajectory_chunks(sim_id, id);

CREATE TABLE metric_samples (
  id        INTEGER PRIMARY KEY AUTOINCREMENT,
  sim_id    TEXT NOT NULL REFERENCES simulations(id),
  user_id   TEXT NOT NULL,
  step      INTEGER NOT NULL,
  time_ps   REAL NOT NULL,
  e_tot     REAL NOT NULL,
  e_pot     REAL NOT NULL,
  e_kin     REAL NOT NULL,
  temp_k    REAL NOT NULL,
  press_bar REAL NOT NULL
);
CREATE INDEX idx_metrics_sim_id ON metric_samples(sim_id, id);
```

- **Same-Origin `/api/*` Route Table:**
  - `POST /api/auth/register`, `POST /api/auth/login`, `POST /api/auth/logout`, `GET /api/auth/me`
  - `GET /api/simulations`, `POST /api/simulations`, `GET /api/simulations/:id`
  - `POST /api/simulations/:id/lock` — Explicit lock takeover: mints fresh CSPRNG `session_token`, revoking prior owner.
  - `POST /api/simulations/:id/checkpoints/presign` — Verifies `session_token` & `new_step > latest_step`; mints `aws4fetch` (`signQuery: true`, `X-Amz-Content-Sha256=UNSIGNED-PAYLOAD`) presigned `PUT` URL for immutable `checkpoints/{sim_id}/step_{step}_{nonce}.chk`.
  - `POST /api/simulations/:id/checkpoints/commit` — Atomic D1 conditional `UPDATE simulations SET latest_step = ?, latest_checkpoint_key = ?, updated_at = ? WHERE id = ? AND user_id = ? AND session_token = ? AND latest_step < ?`. Rejects stale token/step with `409 Conflict` without mutating D1 + best-effort B2 `DELETE` of orphaned object.
  - `GET|HEAD /api/simulations/:id/checkpoints/:step` — Worker-signed S3 stream (`new Response(b2Res.body, ...)`), zero buffering.
  - `POST /api/simulations/:id/multipart/{create,presign-part,complete,abort}` — For objects $> 100\text{ MiB}$ (B2 5 MiB min non-final part size; B2 S3 CORS `allowedHeaders: ["content-type", "content-md5", "x-amz-*"]`, `exposeHeaders: ["ETag"]`; 24h incomplete-multipart lifecycle rule).
  - `GET /api/simulations/:id/trajectories` (keyset pagination) & `GET|HEAD /api/simulations/:id/trajectories/:chunkId/stream` (forwards `Range`, returns `Content-Range`, `Accept-Ranges`, `Content-Length`, `Content-Type`, `ETag`, zero buffering).
  - `POST|GET /api/simulations/:id/metrics` (batched writes `< 100` params; keyset-paginated reads).
  - `POST /api/ai/interpret` — Proxy to `AI_API_URL`/`AI_API_KEY` accepting summary statistics only; deterministic mock/stub mode when `AI_MOCK_MODE=true`.

---

## 6. Frozen `MDAnalysis` Trajectory Analysis Conventions (`packages/wasm-analysis`)

1. **Radial Distribution Function $g(r)$ & Coordination Number:** Exact spherical-shell volume $V_{\text{shell}}(k) = \frac{4}{3}\pi(r_{\text{hi},k}^3 - r_{\text{lo},k}^3)$ (never $4\pi r_{\text{mid}}^2 \Delta r$), normalized by $\rho_B = N_B / V$ (using per-frame volume in NPT), excluding self-pairs when $A = B$.
2. **MSD & Self-Diffusion $D$:** Mandatory PBC unwrapping using per-frame $\mathbf{H}$ + image flags before MSD; all-origin windowed lag averages matching `MDAnalysis.analysis.msd.EinsteinMSD`; $D = \text{slope}/6$ via OLS linear regression over explicit lag window $[\tau_{\min}, \tau_{\max}]$.
3. **RMSD & RMSF:** Unweighted Kabsch/quaternion optimal rigid-body superposition onto reference structure; RMSF computed around the **time-averaged aligned coordinates** $\langle \mathbf{r}_i \rangle$ (never frame 0).
4. **Radius of Gyration ($R_g$):** Mass-weighted $R_g = \sqrt{\sum_i m_i \|\mathbf{r}_i - \mathbf{r}_{\text{com}}\|^2 / \sum_i m_i}$.
5. **SASA:** Shrake-Rupley golden-spiral sphere quadrature (default probe `0.14 nm`), validated against analytical isolated & overlapping-dimer sphere surface areas.
6. **Geometric H-Bonds:** Donor–acceptor distance $d_{DA} \le 0.30\text{ nm}$ and angle $\angle(D\text{-}H\text{-}A) \ge 150^\circ$ (matching `HydrogenBondAnalysis`).
7. **Statistical Safeguards:** Flyvbjerg-Petersen recursive block averaging for error bars + automatic equilibration window exclusion from equilibrium averages.

---

## 7. Viewport-First Scientific Workbench UI/UX Contract (`apps/web` + `packages/renderer`)

### 7.1 Spatial Layout (Command Bar + 4 Workbench Zones)
1. **Top Command Bar:** VirialMD logo, preset/file switcher, Play / Pause / Single-Step, live clock (`ps`) & throughput (`ns/day`), `Wake Lock Active` badge, live browser tab title (`[42.1 ps] VirialMD`), Cloud Sync Pill (`Local Only` $\to$ `Synced @ step N` / `Take Over Session` modal).
2. **Center Hero (70–75% area): Live Zero-Copy 3D WebGPU Viewport:** Dark lab default (`#0B0E14`) + crisp Light/White Publication Mode (4K PNG transparent/white + scale bar + WebM capture), translucent floating HUD ($T, P, E_{\text{tot}}$, adapter badge, GPU Health Pill opening diagnostics drawer), floating viewport toolbar (Spacefill / Ball-and-Stick / Licorice, PBC unit-cell wireframe, solvent opacity/hide slider, XYZ orientation gizmo, fit/center).
3. **Left Collapsible Rail (280–320 px):** 3 one-click built-in presets (*Liquid Argon NVE*, *Rigid SPC/E Water NPT*, *Solvated Alanine Dipeptide*) + folder drag-and-drop uploader, molecule/group tree, validated parameter drawer, interactive $U(r)$ & $F(r)$ cutoff/mixing curve preview.
4. **Bottom Collapsible Dock:** Unified live / `Range`-streamed timeline scrubber with equilibration shading & anomaly/checkpoint pins, HTML5 Canvas (`uPlot`) real-time telemetry with Flyvbjerg-Petersen error readouts, cross-linked analysis tabs ($g(r)$, unwrapped MSD with draggable OLS window handles, aligned RMSD/RMSF clicking spikes to highlight residues in 3D, $R_g$, SASA, H-bonds, CSV/JSON export).
5. **Right Collapsible Drawer (AI Copilot — collapsed by default):** Consumes computed summary metrics only; emits clickable frame & residue deep-link chips (`Jump to 4.21 ps`, `Highlight ALA-2`).
- **Ergonomics:** `font-variant-numeric: tabular-nums` on all numeric readouts, color-blind-safe CPK + Okabe-Ito/Viridis palettes, `Cmd/Ctrl + K` Command Palette.

### 7.2 Worker $\leftrightarrow$ Main-Thread Message Schema
```ts
export type MainToWorkerMsg =
  | { type: 'INIT'; canvas?: OffscreenCanvas; preferFallback?: boolean; dpr: number; width: number; height: number }
  | { type: 'LOAD_SYSTEM'; payload: InitialSystemPayload }
  | { type: 'PLAY' } | { type: 'PAUSE' } | { type: 'STEP_ONCE' } | { type: 'RESET' }
  | { type: 'UPDATE_PARAMS'; params: Partial<SimRuntimeParams> }
  | { type: 'CAMERA_EVENT'; event: CameraInputEvent }
  | { type: 'VIEWPORT_RESIZE'; width: number; height: number; dpr: number }
  | { type: 'SET_VIS_OPTIONS'; options: Partial<ViewportVisOptions> }
  | { type: 'REQUEST_CHECKPOINT' }
  | { type: 'LOAD_CHECKPOINT'; buffer: ArrayBuffer }
  | { type: 'SCRUB_FRAME'; positions: Float32Array; boxH: Float32Array }
  | { type: 'REQUEST_DIAGNOSTICS' };

export type WorkerToMainMsg =
  | { type: 'READY'; diagnostics: GpuDiagnosticsBundle }
  | { type: 'TELEMETRY'; snapshot: TelemetrySnapshot } // throttled 10–15 Hz; never raw coords
  | { type: 'CHECKPOINT_READY'; step: number; buffer: ArrayBuffer; sha256: string }
  | { type: 'DIAGNOSTICS'; bundle: GpuDiagnosticsBundle }
  | { type: 'WATCHDOG_ALERT'; flags: WatchdogFlags; message: string }
  | { type: 'DEVICE_LOST'; reason: string; recoverable: boolean }
  | { type: 'ERROR'; code: string; message: string };
```

### 7.3 GPU Diagnostics JSON Schema ("Copy GPU Diagnostics")
```json
{
  "schemaVersion": 1,
  "virialmdVersion": "0.1.0",
  "timestampIso": "2026-12-14T22:00:00Z",
  "userAgent": "...",
  "adapter": {
    "vendor": "intel",
    "architecture": "gen-12lp",
    "device": "",
    "description": "",
    "isFallbackAdapter": false,
    "limits": {
      "maxStorageBufferBindingSize": 2147483644,
      "maxBufferSize": 2147483648,
      "maxStorageBuffersPerShaderStage": 16,
      "maxComputeWorkgroupStorageSize": 32768,
      "maxComputeInvocationsPerWorkgroup": 1024
    }
  },
  "doubleFloatSelfTest": { "twoSumPassed": true, "twoProdPassed": true, "twoProdMethod": "veltkamp" },
  "simulation": { "nAtoms": 1372, "step": 10000, "batchSize": 8, "rebuildCount": 312, "nlistCapacity": 1200000, "maxDegree": 48 },
  "watchdog": { "cellOverflow": 0, "nlistOverflow": 0, "pmeFixedOverflow": 0, "constraintNonconv": 0, "nanInfDetected": 0 }
}
```

---

## 8. Phase 1 Differential Validation & Test Plan

### 8.1 Equilibrated Liquid Argon Benchmark System
- **Lennard-Jones Parameters (Argon):** $\sigma = 0.3405\text{ nm}$, $\epsilon = 0.996075\text{ kJ/mol}$ ($\epsilon/k_B = 119.8\text{ K}$), $m = 39.948\text{ amu}$.
- **State Point (well away from $E_0 = 0$):** $T = 94.4\text{ K}$, $\rho = 1.374\text{ g/cm}^3$ ($n = 20.713\text{ atoms/nm}^3$).
- **System Size & Box:** $N = 1372$ atoms ($7\times 7\times 7$ FCC lattice melted & equilibrated at $94.4\text{ K}$), cubic box $L = 4.046\text{ nm} > 3 r_{\text{list}} = 3.6\text{ nm}$ ($n_x = n_y = n_z = 3$ cells).
- **Cutoffs & Potential:** $r_{\text{switch}} = 0.9\text{ nm}$, $r_c = 1.0\text{ nm}$, $r_{\text{skin}} = 0.2\text{ nm}$ ($r_{\text{list}} = 1.2\text{ nm}$), force-continuous GROMACS `Force-switch` / LAMMPS `lj/gromacs`, `DispCorr = no`.

### 8.2 Differential Oracle Scripts (`gmx_d` Double Precision + Optional LAMMPS)
- **Primary Local Oracle:** `wsl -d Ubuntu -- gmx_d` (GROMACS 2023.3 **double precision**).
- **Precision Hygiene:**
  1. Generate melted/equilibrated liquid Argon snapshot `argon_1372_eq.trr` in full IEEE-754 double precision; feed identical `f64` positions, velocities, and box to both VirialMD (`hi/lo` split) and `gmx_d grompp -t argon_1372_eq.trr` (never 3-decimal `.gro`).
  2. Exact `.mdp` parameters: `integrator = md-vv`, `dt = 0.001`, `comm-mode = None`, `cutoff-scheme = Verlet`, `verlet-buffer-tolerance = -1`, `rlist = 1.2`, `vdwtype = Cut-off`, `vdw-modifier = Force-switch`, `rvdw-switch = 0.9`, `rvdw = 1.0`, `DispCorr = no`, `nstxout = 1`, `nstvout = 1`, `nstfout = 1`, `nstenergy = 1`.
  3. Extract double-precision forces/positions/velocities directly from binary `.trr` via Windows `python` (`MDAnalysis 2.9.0` `TRRReader`), and exact energies + virial tensor via `gmx_d energy -dp -xvg none` (mapping $\mathbf{W}_{\text{ref}} = -2\boldsymbol{\Xi}_{\text{GMX}}$).
- **Secondary LAMMPS Script:** Checked-in `pair_style lj/gromacs 9.0 10.0` (`units real`, `dump custom ... format float %.15g`, `fix 1 all nve`, no `pair_modify tail yes`) for optional local/CI cross-validation.

### 8.3 Normal-Float `TwoSum` & Veltkamp `TwoProd` Contraction Test Vectors
All vectors strictly use **normal `f32` values** (zero subnormals) and assert exact bit-level recovery on the live GPU adapter:
- **`TwoSum`:** `(1.0, 2^-24 + 2^-25)` $\to$ `e = -2^-25`; `(1024.0, 1/3)` $\to$ recovers low mantissa bits; `(1e6, 3.1415927e-2)`; cancellation `(1.0000001, -1.0)` & antisymmetry `df_sub(a, b) == -df_sub(b, a)`; cumulative `1.0 + 10000 * 2^-25` vs. stalled `f32`.
- **`TwoProd` (Veltkamp $C=4097.0$ + `no_opt`):** `(1 + 2^-12, 1 + 2^-12)` $\to$ exact `p_hi = 1 + 2^-11, p_lo = 2^-24`; `(1 + 2^-13 + 2^-23, 1 + 2^-14 + 2^-22)`; `(1.3333334, 0.75000006)`; `(-3.1415927, 2.7182817)` asserting `f64(p_hi) + f64(p_lo) === f64(a) * f64(b)` to 0 ULP.

### 8.4 Playwright Phase 1 Quantitative Gates (`pnpm test:phase1`)
1. **Adapter Logging:** Launch Playwright Chromium (`--headless=new`, `--enable-unsafe-webgpu`, `--ignore-gpu-blocklist`; `channel: 'chromium'` with `channel: 'chrome'` fallback), log `adapter.info` + `adapter.limits` + fallback status.
2. **Double-Float Contraction Gate:** Pass all `TwoSum` and Veltkamp `TwoProd` normal-float vectors with 0 errors.
3. **Small-Box Stencil Gate ($n_\alpha < 3$):** Verify deduplicated cell stencil matches CPU `f64` $O(N^2)$ forces/energy/virial to $< 10^{-6}$ relative error.
4. **Single-Step Differential Oracle Gate (Argon 1372):**
   - Force relative $L_2$ error $< 10^{-5}$
   - Potential energy relative error $< 10^{-6}$
   - Virial tensor Frobenius relative error $\|\mathbf{W} - \mathbf{W}_{\text{ref}}\|_F / \|\mathbf{W}_{\text{ref}}\|_F < 10^{-5}$
   - Zero GPU diagnostics watchdog flags
5. **Determinism Gate:** Two independent 1,000-step runs on the same adapter produce **bitwise-identical** `pos_hi/lo` and `vel_hi/lo` raw bytes, with zero watchdog flags.
6. **10,000-Step NVE Energy Conservation Gate ($\Delta t = 1\text{ fs}$, force-continuous cutoff):**
   - Linear-regression secular drift $|s \cdot T_{\text{run}} / E_0| < 10^{-5}$
   - RMS energy fluctuation $\sigma_E / |E_0| < 5 \times 10^{-5}$
   - Linear momentum conservation & `rebuild_count > 0` with zero watchdog flags.
