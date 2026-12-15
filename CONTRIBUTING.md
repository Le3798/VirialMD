# Contributing to VirialMD

Thank you for contributing to **VirialMD**! VirialMD is an Apache-2.0 open-source, browser-based WebGPU Molecular Dynamics platform structured into clean contributor lanes so computational physicists, Rust/WASM developers, graphics engineers, and web engineers can submit focused pull requests independently.

---

## 1. Strict Clean-Room Contribution Policy (Mandatory)

VirialMD is licensed under **Apache-2.0**. To preserve clean licensing and scientific integrity:

1. **Never copy, adapt, or port source code** from GROMACS (LGPL), LAMMPS (GPL), AMBER, CHARMM, NAMD, or any other copyleft or proprietary MD engine.
2. **Implement strictly from published scientific literature and mathematical specifications** (e.g., Verlet 1967, Swope et al. 1982, Miyamoto & Kollman 1992, Essmann et al. 1995, Bussi et al. 2007, Bernetti & Bussi 2020, Dekker 1971 / Shewchuk 1997, Salmon et al. 2011). Cite the relevant paper and equations in code comments and PR descriptions.
3. **Use local GROMACS / LAMMPS binaries strictly as black-box differential test oracles** to verify numerical parity of forces, energies, virials, and ensemble statistics.
4. **Never mock WebGPU shaders, buffers, or MD oracle outputs** in validation suites.

---

## 2. Contributor Lanes (`@virialmd/*`)

| Package | Responsibility | Primary Stack |
| :--- | :--- | :--- |
| `packages/wgsl-physics` | WGSL compute kernels, double-float math, CSR neighbor/bonded lists, integrators, potentials, constraints, SPME, Web Worker runtime | WGSL, TypeScript |
| `packages/wasm-io` | GROMACS & LAMMPS parsers (virtual file map), `VMDCHK01` checkpoints, `VMDTRJ01` trajectory codecs | Rust, `wasm-pack` |
| `packages/wasm-analysis` | `MDAnalysis`-compatible trajectory observables ($g(r)$, MSD/$D$, RMSD/RMSF, $R_g$, SASA, H-bonds, block averaging) | Rust, WGSL, TypeScript |
| `packages/renderer` | Zero-copy WebGPU 3D molecular viewport sharing the compute Worker's `GPUDevice` | WGSL, TypeScript |
| `apps/web` | Viewport-First Scientific Workbench UI, Local-First IndexedDB/OPFS store | Svelte, Vite, TypeScript |
| `apps/worker` | Optional self-hostable Cloudflare Worker + D1 + Backblaze B2 sync & AI proxy | TypeScript, Wrangler, SQL |

---

## 3. Architectural Guardrails for PRs

Before opening a pull request, read [`ARCHITECTURE.md`](./ARCHITECTURE.md) and confirm your changes obey:

- **Portable WebGPU Limits:** $\le 8$ storage buffer bindings per shader stage, workgroup size $\le 256$ invocations, workgroup shared memory $\le 16\text{ KiB}$.
- **Zero Float Atomics & Deterministic Accumulation:** All reductions use deterministic two-pass tree reductions; per-atom neighbor slices stay sorted ascending by `neighbor_atom_id`; bonded terms use atom-centric CSR gather lists.
- **Canonical Units & Conventions:** Internal calculations strictly use GROMACS canonical units ($\text{nm}, \text{ps}, \text{amu}, \text{kJ/mol}, e, \text{bar}, \text{K}$), upper-triangular column-vector triclinic box $\mathbf{H} = [\mathbf{a}, \mathbf{b}, \mathbf{c}]$, and virial sign $\mathbf{W} = \frac{1}{2}\sum_i\sum_{j \ne i}\mathbf{r}_{ij}\otimes\mathbf{F}_{ij}$.
- **Double-Float Contraction Safety:** Guard all `TwoSum` / Veltkamp `TwoProd` error terms with the uniform-backed `no_opt()` bitwise XOR barrier and verify with normal `f32` test vectors.
- **Local-First Guarantee:** `apps/web` must remain 100% functional with zero Cloudflare, Backblaze B2, or AI API keys configured.

---

## 4. Verification Workflow

```bash
pnpm install
pnpm typecheck
pnpm test:phase1
```

All PRs touching physics kernels must pass the corresponding phase differential gate(s) with exact measured metrics included in the PR description.
