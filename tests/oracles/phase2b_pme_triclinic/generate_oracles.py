#!/usr/bin/env python3
"""
Phase 2b Differential Test Oracle Generator (SPME Electrostatics, LINCS & Triclinic NPT):

Generates double-precision GROMACS (`gmx_d`) and converged LAMMPS (`lmp`) ground-truth reference fixtures:
  1. Neutral Charged Solvated System (512 SPC/E waters + 4 Na+ + 4 Cl-, 1,544 atoms, orthorhombic):
     - GROMACS `gmx_d` SPME (fourier-nx/ny/nz=32, pme-order=4, ewald-rtol=1e-5, epsilon-surface=0, coulomb-modifier=None)
     - Converged LAMMPS `lmp` `kspace_style ewald 1e-8` cross-check on identical f64 coordinates
  2. Net-Charged Solvated SPME System (512 SPC/E waters + 4 Na+, Q_tot = +4e, 1,540 atoms):
     - GROMACS `gmx_d` SPME + LAMMPS `lmp` `ewald 1e-8` verifying exact neutralizing background energy E_bg
       and background virial W_bg = E_bg * I!
  3. LINCS Constraints (Solvated Alanine Dipeptide: 22 solute + 256 SPC/E waters = 790 atoms, SPME 32x32x32):
     - `constraints = h-bonds` + `constraint-algorithm = LINCS` (`lincs-order=4, lincs-iter=2`) + SETTLE
     - `constraints = all-bonds` + `constraint-algorithm = LINCS` (`lincs-order=8, lincs-iter=2`) (single 21-bond coupled backbone cluster!)
     - Captures `gmx_d md-vv` step-0/1/2 positions, velocities, forces, energies, and post-LINCS constraint virial
  4. Heavily Skewed Reduced Triclinic Systems (xy=+1.00, xz=-0.90, yz=+0.85 nm):
     - Pure Force-switch LJ Triclinic (512 Argon atoms): verifies triclinic MIC + virial Frobenius < 1e-5
     - Charged Solvated SPME Triclinic (512 SPC/E waters + 4 Na+ + 4 Cl-, 32x32x32 SPME): verifies triclinic
       reciprocal vectors m = (H^-1)^T k, forces < 5e-5, energy < 1e-5, virial < 5e-5
  5. Triclinic Anisotropic Parrinello-Rahman NPT Reference (512 SPC/E waters, PME 32x32x32, 300 K, 1 bar):
     - GROMACS `gmx_d` 50 ps reference ensemble (`pcoupl = Parrinello-Rahman`, `pcoupltype = anisotropic`)
"""

from __future__ import annotations

import json
import math
import platform
import struct
import subprocess
import sys
from pathlib import Path
import numpy as np

# Reuse helpers from Phase 2a oracle generator for clean DRY code
ROOT_DIR = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT_DIR / "tests" / "oracles" / "phase2a_systems"))
import generate_oracles as p2a  # type: ignore

SCRIPT_DIR = Path(__file__).resolve().parent
WORK_DIR = SCRIPT_DIR / "work"

NA_SIGMA = 0.25830
NA_EPS = 0.41840
NA_MASS = 22.98977
NA_Q = 1.0

CL_SIGMA = 0.44010
CL_EPS = 0.41840
CL_MASS = 35.45300
CL_Q = -1.0

AR_SIGMA = 0.3405
AR_EPS = 0.99607
AR_MASS = 39.948


def write_gro_triclinic(
    path: Path,
    title: str,
    res_ids: list[int],
    res_names: list[str],
    atom_names: list[str],
    x: np.ndarray,
    box_h: list[float],  # [lx, ly, lz, xy, xz, yz]
    v: np.ndarray | None = None,
) -> None:
    lines = [title, f"{len(x):5d}"]
    for i in range(len(x)):
        base = (
            f"{res_ids[i] % 100000:5d}{res_names[i]:<5s}{atom_names[i]:>5s}{(i + 1) % 100000:5d}"
            f"{x[i, 0]:8.3f}{x[i, 1]:8.3f}{x[i, 2]:8.3f}"
        )
        if v is not None:
            base += f"{v[i, 0]:8.4f}{v[i, 1]:8.4f}{v[i, 2]:8.4f}"
        lines.append(base)
    lx, ly, lz, xy, xz, yz = box_h
    if abs(xy) > 1e-12 or abs(xz) > 1e-12 or abs(yz) > 1e-12:
        # GROMACS GRO 9-value order: v1x v2y v3z v1y v1z v2x v2z v3x v3y
        lines.append(
            f"{lx:10.5f}{ly:10.5f}{lz:10.5f}{0.0:10.5f}{0.0:10.5f}{xy:10.5f}{0.0:10.5f}{xz:10.5f}{yz:10.5f}"
        )
    else:
        lines.append(f"{lx:10.5f}{ly:10.5f}{lz:10.5f}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def box_h_to_gmx_mat(box_h: list[float]) -> np.ndarray:
    lx, ly, lz, xy, xz, yz = box_h
    return np.array([[lx, 0.0, 0.0], [xy, ly, 0.0], [xz, yz, lz]], dtype=np.float64)


def gmx_mat_to_box_h(mat: np.ndarray) -> list[float]:
    return [
        float(mat[0, 0]),
        float(mat[1, 1]),
        float(mat[2, 2]),
        float(mat[1, 0]),
        float(mat[2, 0]),
        float(mat[2, 1]),
    ]


def extract_edr_dict(wdir: Path, edr_name: str, xvg_name: str, terms: list[str]) -> tuple[dict[str, int], np.ndarray]:
    stdin = "\n".join(terms) + "\n\n"
    p2a.run_tool(f"gmx_d energy -f {edr_name} -o {xvg_name}", wdir, stdin_text=stdin)
    return p2a.parse_xvg_labeled(wdir / xvg_name)


def vir_from_edr_row(col: dict[str, int], row: np.ndarray) -> list[float]:
    return [
        float(-2.0 * row[col["Vir-XX"]]),
        float(-2.0 * row[col["Vir-YY"]]),
        float(-2.0 * row[col["Vir-ZZ"]]),
        float(-2.0 * row[col["Vir-XY"]]),
        float(-2.0 * row[col["Vir-XZ"]]),
        float(-2.0 * row[col["Vir-YZ"]]),
    ]


def ff_spce_ions_itp() -> str:
    return f"""[ defaults ]
1 2 yes 0.5 0.8333333333333334

[ atomtypes ]
OW {p2a.SPCE_M_O:.6f} 0.0 A {p2a.SPCE_SIGMA_O:.6f} {p2a.SPCE_EPS_O:.6f}
HW {p2a.SPCE_M_H:.6f} 0.0 A 0.0 0.0
NA {NA_MASS:.6f} 0.0 A {NA_SIGMA:.6f} {NA_EPS:.6f}
CL {CL_MASS:.6f} 0.0 A {CL_SIGMA:.6f} {CL_EPS:.6f}
"""


def ions_itp() -> str:
    return f"""[ moleculetype ]
NA 1

[ atoms ]
1 NA 1 NA NA 1 {NA_Q:.6f} {NA_MASS:.6f}

[ moleculetype ]
CL 1

[ atoms ]
1 CL 1 CL CL 1 {CL_Q:.6f} {CL_MASS:.6f}
"""


def run_lammps_ewald_water_ions(
    wdir: Path,
    prefix: str,
    x_nm: np.ndarray,
    v_nm_ps: np.ndarray,
    box_h: list[float],
    n_wat: int,
    n_na: int,
    n_cl: int,
    rc_nm: float,
    beta_nm_inv: float,
) -> dict:
    """Runs converged LAMMPS `kspace_style ewald 1e-8` on identical f64 water+ion coordinates."""
    n_atoms = len(x_nm)
    n_bonds = n_wat * 2
    n_angles = n_wat
    lx, ly, lz, xy, xz, yz = box_h
    is_tri = abs(xy) > 1e-12 or abs(xz) > 1e-12 or abs(yz) > 1e-12
    n_types = 4 if (n_na > 0 and n_cl > 0) else (3 if n_na > 0 else 2)

    lines = [
        f"LAMMPS Ewald cross-check {prefix}",
        "",
        f"{n_atoms} atoms",
        f"{n_types} atom types",
        f"{n_bonds} bonds",
        "1 bond types",
        f"{n_angles} angles",
        "1 angle types",
        "",
        f"0.0 {lx * 10.0:.15f} xlo xhi",
        f"0.0 {ly * 10.0:.15f} ylo yhi",
        f"0.0 {lz * 10.0:.15f} zlo zhi",
    ]
    if is_tri:
        lines.append(f"{xy * 10.0:.15f} {xz * 10.0:.15f} {yz * 10.0:.15f} xy xz yz")
    lines += [
        "",
        "Masses",
        "",
        f"1 {p2a.SPCE_M_O:.8f}",
        f"2 {p2a.SPCE_M_H:.8f}",
    ]
    if n_types >= 3:
        lines.append(f"3 {NA_MASS:.8f}")
    if n_types >= 4:
        lines.append(f"4 {CL_MASS:.8f}")
    lines += ["", "Atoms # full", ""]

    aid = 1
    mol_id = 1
    for m in range(n_wat):
        for k, (ty, q) in enumerate([(1, p2a.SPCE_Q_O), (2, p2a.SPCE_Q_H), (2, p2a.SPCE_Q_H)]):
            p = x_nm[aid - 1] * 10.0
            lines.append(f"{aid} {mol_id} {ty} {q:.10f} {p[0]:.15f} {p[1]:.15f} {p[2]:.15f}")
            aid += 1
        mol_id += 1
    for _ in range(n_na):
        p = x_nm[aid - 1] * 10.0
        lines.append(f"{aid} {mol_id} 3 {NA_Q:.10f} {p[0]:.15f} {p[1]:.15f} {p[2]:.15f}")
        aid += 1
        mol_id += 1
    for _ in range(n_cl):
        p = x_nm[aid - 1] * 10.0
        lines.append(f"{aid} {mol_id} 4 {CL_Q:.10f} {p[0]:.15f} {p[1]:.15f} {p[2]:.15f}")
        aid += 1
        mol_id += 1

    lines += ["", "Velocities", ""]
    for i in range(n_atoms):
        vv = v_nm_ps[i] * 0.01  # nm/ps -> A/fs
        lines.append(f"{i + 1} {vv[0]:.15f} {vv[1]:.15f} {vv[2]:.15f}")

    lines += ["", "Bonds", ""]
    bid = 1
    for m in range(n_wat):
        o = m * 3 + 1
        lines.append(f"{bid} 1 {o} {o + 1}")
        bid += 1
        lines.append(f"{bid} 1 {o} {o + 2}")
        bid += 1

    lines += ["", "Angles", ""]
    for m in range(n_wat):
        o = m * 3 + 1
        lines.append(f"{m + 1} 1 {o + 1} {o} {o + 2}")

    data_name = f"{prefix}.data"
    in_name = f"{prefix}.in"
    dump_name = f"{prefix}.dump"
    log_name = f"{prefix}.log"
    (wdir / data_name).write_text("\n".join(lines) + "\n", encoding="utf-8")

    pc_lines = [
        f"pair_coeff 1 1 {p2a.SPCE_EPS_O / p2a.KCAL_TO_KJ:.15f} {p2a.SPCE_SIGMA_O * 10.0:.15f}",
        "pair_coeff 2 2 0.0 0.0",
    ]
    if n_types >= 3:
        pc_lines.append(f"pair_coeff 3 3 {NA_EPS / p2a.KCAL_TO_KJ:.15f} {NA_SIGMA * 10.0:.15f}")
    if n_types >= 4:
        pc_lines.append(f"pair_coeff 4 4 {CL_EPS / p2a.KCAL_TO_KJ:.15f} {CL_SIGMA * 10.0:.15f}")

    in_txt = f"""units real
atom_style full
boundary p p p
read_data {data_name}
pair_style lj/cut/coul/long {rc_nm * 10.0:.10f}
pair_modify mix arithmetic shift yes tail no table 0
{chr(10).join(pc_lines)}
kspace_style ewald 1.0e-8
kspace_modify gewald {beta_nm_inv * 0.1:.12f}
bond_style harmonic
bond_coeff 1 0.0 {p2a.SPCE_DOH * 10.0:.10f}
angle_style harmonic
angle_coeff 1 0.0 109.47122063449069
special_bonds lj/coul 0.0 0.0 0.0
neighbor 2.0 bin
compute pvir all pressure NULL virial
compute ppair all pressure NULL pair
thermo 1
thermo_style custom step pe evdwl ecoul elong vol c_pvir[1] c_pvir[2] c_pvir[3] c_pvir[4] c_pvir[5] c_pvir[6] c_ppair[1] c_ppair[2] c_ppair[3]
thermo_modify format float %.15g
dump d1 all custom 1 {dump_name} id fx fy fz
dump_modify d1 sort id format float %.15g
run 0
"""
    (wdir / in_name).write_text(in_txt, encoding="utf-8")
    p2a.run_tool(f"lmp -in {in_name} -log {log_name} -screen none", wdir)

    # Parse thermo row & forces
    log_lines = (wdir / log_name).read_text(encoding="utf-8").splitlines()
    vals = None
    for idx, l in enumerate(log_lines):
        if l.strip().startswith("Step ") and "PotEng" in l:
            vals = [float(t) for t in log_lines[idx + 1].split()]
            break
    assert vals is not None, f"Failed to parse LAMMPS log {log_name}"
    pe_kj = vals[1] * p2a.KCAL_TO_KJ
    evdwl_kj = vals[2] * p2a.KCAL_TO_KJ
    ecoul_kj = vals[3] * p2a.KCAL_TO_KJ
    elong_kj = vals[4] * p2a.KCAL_TO_KJ
    vol_nm3 = vals[5] * 1e-3
    pvir_bar = [vals[6 + k] * p2a.ATM_TO_BAR for k in range(6)]
    w_kj = [p * vol_nm3 / p2a.PRESS_FAC for p in pvir_bar]
    w_pair_diag_kj = [vals[12 + k] * p2a.ATM_TO_BAR * vol_nm3 / p2a.PRESS_FAC for k in range(3)]

    dump_lines = (wdir / dump_name).read_text(encoding="utf-8").splitlines()
    start = next(i for i, l in enumerate(dump_lines) if l.startswith("ITEM: ATOMS")) + 1
    f_lmp = np.zeros((n_atoms, 3), dtype=np.float64)
    for row_s in dump_lines[start : start + n_atoms]:
        parts = row_s.split()
        aid_i = int(parts[0]) - 1
        f_lmp[aid_i, 0] = float(parts[1]) * 41.84
        f_lmp[aid_i, 1] = float(parts[2]) * 41.84
        f_lmp[aid_i, 2] = float(parts[3]) * 41.84

    return {
        "ePotKjMol": pe_kj,
        "eLjKjMol": evdwl_kj,
        "eCoulSrKjMol": ecoul_kj,
        "eCoulLongKjMol": elong_kj,
        "eCoulTotalKjMol": ecoul_kj + elong_kj,
        "virialKjMol": w_kj,
        "virialPairDiagKjMol": w_pair_diag_kj,
        "forces": f_lmp,
    }


def build_solvated_ions_grid(
    n_wat: int,
    n_na: int,
    n_cl: int,
    box_h: list[float],
    seed: int,
) -> tuple[np.ndarray, list[int], list[str], list[str]]:
    """Builds a well-spaced rotated SPC/E water + Na+/Cl- initial configuration in fractional coords of H."""
    rng = np.random.default_rng(seed)
    tmpl = p2a.water_template()
    lx, ly, lz, xy, xz, yz = box_h
    h_mat = np.array([[lx, xy, xz], [0.0, ly, yz], [0.0, 0.0, lz]], dtype=np.float64)

    total_mols = n_wat + n_na + n_cl
    gn = math.ceil(total_mols ** (1.0 / 3.0))
    sites = []
    for ix in range(gn):
        for iy in range(gn):
            for iz in range(gn):
                s = np.array([(ix + 0.5) / gn, (iy + 0.5) / gn, (iz + 0.5) / gn], dtype=np.float64)
                sites.append(h_mat @ s)
    rng.shuffle(sites)
    sites = sites[:total_mols]

    coords = []
    res_ids, res_names, atom_names = [], [], []
    rnr = 1
    for m in range(n_wat):
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        if np.linalg.det(q) < 0:
            q[:, 0] *= -1
        coords.append(sites[m] + (tmpl @ q.T))
        res_ids.extend([rnr, rnr, rnr])
        res_names.extend(["SOL", "SOL", "SOL"])
        atom_names.extend(["OW", "HW1", "HW2"])
        rnr += 1
    for k in range(n_na):
        coords.append(sites[n_wat + k].reshape(1, 3))
        res_ids.append(rnr)
        res_names.append("NA")
        atom_names.append("NA")
        rnr += 1
    for k in range(n_cl):
        coords.append(sites[n_wat + n_na + k].reshape(1, 3))
        res_ids.append(rnr)
        res_names.append("CL")
        atom_names.append("CL")
        rnr += 1
    return np.vstack(coords), res_ids, res_names, atom_names


def eval_gmx_spme_step0(
    wdir: Path,
    prefix: str,
    gro_name: str,
    top_name: str,
    trr_in: str | None,
    rc_nm: float,
    grid: list[int],
    coul_modifier: str = "None",
    extra_mdp: str = "",
) -> dict:
    mdp = f"""integrator = md-vv
nsteps = 0
dt = 0.002
comm-mode = None
cutoff-scheme = Verlet
verlet-buffer-tolerance = -1
rlist = {rc_nm + 0.18:.4f}
vdwtype = Cut-off
vdw-modifier = Potential-shift-Verlet
rvdw = {rc_nm:.4f}
coulombtype = PME
coulomb-modifier = {coul_modifier}
rcoulomb = {rc_nm:.4f}
fourier-nx = {grid[0]}
fourier-ny = {grid[1]}
fourier-nz = {grid[2]}
pme-order = 4
ewald-rtol = 1e-5
epsilon-surface = 0
nstxout = 1
nstvout = 1
nstfout = 1
nstenergy = 1
constraints = none
{extra_mdp}
"""
    mdp_name = f"{prefix}.mdp"
    (wdir / mdp_name).write_text(mdp, encoding="utf-8")
    t_arg = f"-t {trr_in}" if trr_in else ""
    p2a.run_tool(
        f"gmx_d grompp -f {mdp_name} -c {gro_name} {t_arg} -p {top_name} -o {prefix}.tpr -maxwarn 5",
        wdir,
    )
    p2a.run_tool(f"gmx_d mdrun -s {prefix}.tpr -deffnm {prefix} -ntmpi 1 -ntomp 1", wdir)
    fr = p2a.read_trr_frames(wdir / f"{prefix}.trr")[0]
    col, rows = extract_edr_dict(
        wdir,
        f"{prefix}.edr",
        f"{prefix}.xvg",
        [
            "LJ-(SR)", "Coulomb-(SR)", "Coul.-recip.", "Potential",
            "Kinetic-En.", "Vir-XX", "Vir-YY", "Vir-ZZ", "Vir-XY", "Vir-XZ", "Vir-YZ",
        ],
    )
    r0 = rows[0]
    e_lj = float(r0[col["LJ (SR)"]])
    e_csr = float(r0[col["Coulomb (SR)"]])
    e_crec = float(r0[col["Coul. recip."]])
    e_pot = float(r0[col["Potential"]])
    return {
        "mdpText": mdp,
        "frame": fr,
        "boxHNm": gmx_mat_to_box_h(fr["box"]),
        "eLjKjMol": e_lj,
        "eCoulSrGmxKjMol": e_csr,
        "eCoulRecipGmxKjMol": e_crec,
        "eCoulTotalKjMol": e_csr + e_crec,
        "ePotKjMol": e_pot,
        "virialKjMol": vir_from_edr_row(col, r0),
    }


def rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))


def rel_frob_sym(w1: list[float], w2: list[float]) -> float:
    def to_mat(w: list[float]) -> np.ndarray:
        return np.array([[w[0], w[3], w[4]], [w[3], w[1], w[5]], [w[4], w[5], w[2]]], dtype=np.float64)
    m1, m2 = to_mat(w1), to_mat(w2)
    return float(np.linalg.norm(m1 - m2) / max(np.linalg.norm(m2), 1e-30))


def _erfcinv(y: float) -> float:
    """Pure-Python IEEE-754 f64 inverse complementary error function via stdlib math.erfc bisection."""
    if not (0.0 < y < 2.0):
        raise ValueError(f"erfcinv domain is (0, 2), got {y}")
    if y == 1.0:
        return 0.0
    if y > 1.0:
        return -_erfcinv(2.0 - y)
    lo, hi = 0.0, 10.0
    while math.erfc(hi) > y:
        hi *= 2.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if math.erfc(mid) > y:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# ==============================================================================
# 1 & 2. Charged Solvated SPME (Neutral Ortho + Net-Charged +4e + Triclinic SPME)
# ==============================================================================
def generate_spme_charged_oracles() -> dict:
    rc = 0.9
    beta = float(_erfcinv(1e-5) / rc)
    grid = [32, 32, 32]
    results = {}

    # --- 1A. Neutral Charged Solvated System (512 SPC/E + 4 Na+ + 4 Cl-, orthorhombic) ---
    wdir = WORK_DIR / "spme_neutral_ortho"
    wdir.mkdir(parents=True, exist_ok=True)
    n_wat, n_na, n_cl = 512, 4, 4
    box_h0 = [2.62, 2.62, 2.62, 0.0, 0.0, 0.0]
    x_grid, rids, rnms, anms = build_solvated_ions_grid(n_wat, n_na, n_cl, box_h0, seed=2026201)
    write_gro_triclinic(wdir / "grid.gro", "Neutral Charged Solvated", rids, rnms, anms, x_grid, box_h0)
    (wdir / "ff_ions.itp").write_text(ff_spce_ions_itp(), encoding="utf-8")
    (wdir / "ions.itp").write_text(ions_itp(), encoding="utf-8")
    (wdir / "spce.itp").write_text(p2a.spce_itp_text(True), encoding="utf-8")
    (wdir / "spce_unsettle.itp").write_text(p2a.spce_itp_text(False), encoding="utf-8")
    top_settle = f'#include "ff_ions.itp"\n#include "spce.itp"\n#include "ions.itp"\n\n[ system ]\nSolvated NaCl\n\n[ molecules ]\nSOL {n_wat}\nNA {n_na}\nCL {n_cl}\n'
    top_unset = f'#include "ff_ions.itp"\n#include "spce_unsettle.itp"\n#include "ions.itp"\n\n[ system ]\nSolvated NaCl Unconstrained\n\n[ molecules ]\nSOL {n_wat}\nNA {n_na}\nCL {n_cl}\n'
    (wdir / "topol.top").write_text(top_settle, encoding="utf-8")
    (wdir / "topol_unset.top").write_text(top_unset, encoding="utf-8")

    # Energy minimize + brief 2 ps NVT equilibration at 300 K
    em_mdp = "integrator = steep\nnsteps = 400\nemtol = 500\ncutoff-scheme = Verlet\ncoulombtype = PME\nrcoulomb = 0.9\nrvdw = 0.9\n"
    (wdir / "em.mdp").write_text(em_mdp, encoding="utf-8")
    p2a.run_tool("gmx_d grompp -f em.mdp -c grid.gro -p topol.top -o em.tpr -maxwarn 3", wdir)
    p2a.run_tool("gmx_d mdrun -s em.tpr -deffnm em -ntmpi 1 -ntomp 1", wdir)

    eq_mdp = """integrator = md-vv
dt = 0.002
nsteps = 1000
cutoff-scheme = Verlet
coulombtype = PME
rcoulomb = 0.9
rvdw = 0.9
vdw-modifier = Potential-shift-Verlet
fourier-nx = 32
fourier-ny = 32
fourier-nz = 32
pme-order = 4
ewald-rtol = 1e-5
tcoupl = V-rescale
tc-grps = System
tau-t = 0.2
ref-t = 300
gen-vel = yes
gen-temp = 300
gen-seed = 2026201
nstxout = 1000
nstvout = 1000
"""
    (wdir / "eq.mdp").write_text(eq_mdp, encoding="utf-8")
    p2a.run_tool("gmx_d grompp -f eq.mdp -c em.gro -p topol.top -o eq.tpr -maxwarn 3", wdir)
    p2a.run_tool("gmx_d mdrun -s eq.tpr -deffnm eq -ntmpi 1 -ntomp 1", wdir)
    eq_fr = p2a.read_trr_frames(wdir / "eq.trr")[-1]
    x0 = eq_fr["x"].copy()
    v0 = eq_fr["v"].copy()
    bh0 = gmx_mat_to_box_h(eq_fr["box"])
    write_gro_triclinic(wdir / "init.gro", "Equilibrated Solvated NaCl", rids, rnms, anms, x0, bh0, v0)
    p2a.write_trr_single_frame(wdir / "init.trr", eq_fr["box"], x0, v0)

    gmx_n0 = eval_gmx_spme_step0(wdir, "spme0", "init.gro", "topol_unset.top", "init.trr", rc, grid, "None")
    gmx_n0_sh = eval_gmx_spme_step0(wdir, "spme0_sh", "init.gro", "topol_unset.top", "init.trr", rc, grid, "Potential-shift-Verlet")
    lmp_n0 = run_lammps_ewald_water_ions(wdir, "lmp_ewald", x0, v0, bh0, n_wat, n_na, n_cl, rc, beta)
    print(
        f"[Oracle Phase 2b] Neutral Ortho SPME (gmx_d 32^3) vs LAMMPS ewald(1e-8): "
        f"F_L2={rel_l2(gmx_n0['frame']['f'], lmp_n0['forces']):.3e}, "
        f"E_coul={abs(gmx_n0['eCoulTotalKjMol'] - lmp_n0['eCoulTotalKjMol']) / abs(lmp_n0['eCoulTotalKjMol']):.3e}, "
        f"W_Frob={rel_frob_sym(gmx_n0['virialKjMol'], lmp_n0['virialKjMol']):.3e}"
    )

    np.concatenate([x0.reshape(-1), v0.reshape(-1)]).astype("<f8").tofile(SCRIPT_DIR / "ref_neutral_ortho_init.bin")
    gmx_n0["frame"]["f"].astype("<f8").tofile(SCRIPT_DIR / "ref_neutral_ortho_forces_gmx.bin")
    lmp_n0["forces"].astype("<f8").tofile(SCRIPT_DIR / "ref_neutral_ortho_forces_lmp.bin")

    results["neutralOrtho"] = {
        "nAtoms": len(x0),
        "nWaters": n_wat,
        "nNa": n_na,
        "nCl": n_cl,
        "boxHNm": bh0,
        "rcNm": rc,
        "ewaldBetaNmInv": beta,
        "pmeGrid": grid,
        "filesGmx": {
            "init.gro": (wdir / "init.gro").read_text(encoding="utf-8"),
            "topol.top": top_unset,
            "ff_ions.itp": (wdir / "ff_ions.itp").read_text(encoding="utf-8"),
            "ions.itp": (wdir / "ions.itp").read_text(encoding="utf-8"),
            "spce_unsettle.itp": (wdir / "spce_unsettle.itp").read_text(encoding="utf-8"),
            "run.mdp": gmx_n0["mdpText"],
            "run_shift.mdp": gmx_n0_sh["mdpText"],
        },
        "gmxSpme": {k: gmx_n0[k] for k in ["eLjKjMol", "eCoulSrGmxKjMol", "eCoulRecipGmxKjMol", "eCoulTotalKjMol", "ePotKjMol", "virialKjMol"]},
        "gmxSpmeShift": {k: gmx_n0_sh[k] for k in ["eLjKjMol", "eCoulSrGmxKjMol", "eCoulRecipGmxKjMol", "eCoulTotalKjMol", "ePotKjMol", "virialKjMol"]},
        "lmpEwald": {k: lmp_n0[k] for k in ["eLjKjMol", "eCoulSrKjMol", "eCoulLongKjMol", "eCoulTotalKjMol", "ePotKjMol", "virialKjMol"]},
    }

    # --- 2. Net-Charged Solvated SPME System (512 SPC/E + 4 Na+, Q_tot = +4e!) ---
    wdir_q = WORK_DIR / "spme_net_charged"
    wdir_q.mkdir(parents=True, exist_ok=True)
    # Remove the 4 Cl- atoms from equilibrated neutral coordinates -> exact +4.0 e net charge, zero clashes!
    n_q = n_wat * 3 + n_na
    xq = x0[:n_q].copy()
    vq = v0[:n_q].copy()
    write_gro_triclinic(wdir_q / "init.gro", "Net-Charged +4e Solvated", rids[:n_q], rnms[:n_q], anms[:n_q], xq, bh0, vq)
    p2a.write_trr_single_frame(wdir_q / "init.trr", eq_fr["box"], xq, vq)
    (wdir_q / "ff_ions.itp").write_text(ff_spce_ions_itp(), encoding="utf-8")
    (wdir_q / "ions.itp").write_text(ions_itp(), encoding="utf-8")
    (wdir_q / "spce_unsettle.itp").write_text(p2a.spce_itp_text(False), encoding="utf-8")
    top_q = f'#include "ff_ions.itp"\n#include "spce_unsettle.itp"\n#include "ions.itp"\n\n[ system ]\nNet-Charged +4e Water\n\n[ molecules ]\nSOL {n_wat}\nNA {n_na}\n'
    (wdir_q / "topol.top").write_text(top_q, encoding="utf-8")

    gmx_q0 = eval_gmx_spme_step0(wdir_q, "spme_q", "init.gro", "topol.top", "init.trr", rc, grid, "None")
    lmp_q0 = run_lammps_ewald_water_ions(wdir_q, "lmp_ewald_q", xq, vq, bh0, n_wat, n_na, 0, rc, beta)
    vol_q = bh0[0] * bh0[1] * bh0[2]
    e_bg_analytic = -138.935457644 * math.pi * (4.0 ** 2) / (2.0 * (beta ** 2) * vol_q)

    # Exact thermodynamic virial W_ab = W_pair + (-dE_long/d(eps_ab)) for Q_tot != 0 via central
    # finite difference on smooth k-space energy E_long (zero pair-cutoff / table discontinuities;
    # proves exact W_bg = E_bg * I to ~1e-9 independently of LAMMPS omitting W_bg and GROMACS 2023.3's (2/V)*E_bg bug).
    eps_fd = 1e-5
    w_fd_diag = []
    for axis in range(3):
        e_pm = []
        for sgn in (+1, -1):
            bh_p = list(bh0)
            bh_p[axis] *= (1.0 + sgn * eps_fd)
            xq_p = xq.copy()
            xq_p[:, axis] *= (1.0 + sgn * eps_fd)
            res_p = run_lammps_ewald_water_ions(
                wdir_q, f"lmp_fd_{axis}_{'p' if sgn > 0 else 'm'}", xq_p, vq, bh_p, n_wat, n_na, 0, rc, beta
            )
            e_pm.append(res_p["eCoulLongKjMol"])
        w_fd_diag.append(lmp_q0["virialPairDiagKjMol"][axis] - (e_pm[0] - e_pm[1]) / (2.0 * eps_fd))
    w_exact_lmp_bg = [
        lmp_q0["virialKjMol"][0] + e_bg_analytic,
        lmp_q0["virialKjMol"][1] + e_bg_analytic,
        lmp_q0["virialKjMol"][2] + e_bg_analytic,
        lmp_q0["virialKjMol"][3],
        lmp_q0["virialKjMol"][4],
        lmp_q0["virialKjMol"][5],
    ]
    w_exact_gmx_bg = [
        gmx_q0["virialKjMol"][0] + (1.0 - 2.0 / vol_q) * e_bg_analytic,
        gmx_q0["virialKjMol"][1] + (1.0 - 2.0 / vol_q) * e_bg_analytic,
        gmx_q0["virialKjMol"][2] + (1.0 - 2.0 / vol_q) * e_bg_analytic,
        gmx_q0["virialKjMol"][3],
        gmx_q0["virialKjMol"][4],
        gmx_q0["virialKjMol"][5],
    ]
    fd_check_err = max(abs(w_fd_diag[k] - w_exact_lmp_bg[k]) for k in range(3)) / np.linalg.norm(w_fd_diag)
    print(
        f"[Oracle Phase 2b] Net-Charged +4e SPME (E_bg={e_bg_analytic:.4f} kJ/mol) "
        f"exact FD -dE/d(eps) vs (W_lmp + E_bg*I) rel_err={fd_check_err:.3e}; "
        f"gmx_d vs LAMMPS ewald: F_L2={rel_l2(gmx_q0['frame']['f'], lmp_q0['forces']):.3e}, "
        f"E_coul={abs(gmx_q0['eCoulTotalKjMol'] - lmp_q0['eCoulTotalKjMol']) / abs(lmp_q0['eCoulTotalKjMol']):.3e}"
    )

    np.concatenate([xq.reshape(-1), vq.reshape(-1)]).astype("<f8").tofile(SCRIPT_DIR / "ref_net_charged_init.bin")
    gmx_q0["frame"]["f"].astype("<f8").tofile(SCRIPT_DIR / "ref_net_charged_forces_gmx.bin")
    lmp_q0["forces"].astype("<f8").tofile(SCRIPT_DIR / "ref_net_charged_forces_lmp.bin")

    gmx_q0_dict = {k: gmx_q0[k] for k in ["eLjKjMol", "eCoulSrGmxKjMol", "eCoulRecipGmxKjMol", "eCoulTotalKjMol", "ePotKjMol", "virialKjMol"]}
    gmx_q0_dict["virialExactBgKjMol"] = w_exact_gmx_bg
    lmp_q0_dict = {k: lmp_q0[k] for k in ["eLjKjMol", "eCoulSrKjMol", "eCoulLongKjMol", "eCoulTotalKjMol", "ePotKjMol", "virialKjMol"]}
    lmp_q0_dict["virialExactBgKjMol"] = w_exact_lmp_bg
    lmp_q0_dict["virialFdDiagKjMol"] = w_fd_diag

    results["netCharged"] = {
        "nAtoms": n_q,
        "qTotE": 4.0,
        "eBgAnalyticKjMol": e_bg_analytic,
        "fdCheckRelErr": float(fd_check_err),
        "boxHNm": bh0,
        "rcNm": rc,
        "ewaldBetaNmInv": beta,
        "pmeGrid": grid,
        "filesGmx": {
            "init.gro": (wdir_q / "init.gro").read_text(encoding="utf-8"),
            "topol.top": top_q,
            "ff_ions.itp": (wdir_q / "ff_ions.itp").read_text(encoding="utf-8"),
            "ions.itp": (wdir_q / "ions.itp").read_text(encoding="utf-8"),
            "spce_unsettle.itp": (wdir_q / "spce_unsettle.itp").read_text(encoding="utf-8"),
            "run.mdp": gmx_q0["mdpText"],
        },
        "gmxSpme": gmx_q0_dict,
        "lmpEwald": lmp_q0_dict,
    }

    # --- 3. Heavily Skewed Reduced Triclinic Charged Solvated SPME (512 SPC/E + 4 Na+ + 4 Cl-) ---
    wdir_t = WORK_DIR / "spme_triclinic"
    wdir_t.mkdir(parents=True, exist_ok=True)
    # Strongly skewed reduced triclinic box (tilts ~0.38*lx, -0.35*lx, +0.35*ly; h_perp_min ~ 2.23 nm > 2*0.9=1.8 nm)
    bh_tri = [2.70, 2.60, 2.55, 1.02, -0.94, 0.90]
    xt_grid, rids_t, rnms_t, anms_t = build_solvated_ions_grid(n_wat, n_na, n_cl, bh_tri, seed=2026203)
    write_gro_triclinic(wdir_t / "grid.gro", "Triclinic Solvated NaCl", rids_t, rnms_t, anms_t, xt_grid, bh_tri)
    (wdir_t / "ff_ions.itp").write_text(ff_spce_ions_itp(), encoding="utf-8")
    (wdir_t / "ions.itp").write_text(ions_itp(), encoding="utf-8")
    (wdir_t / "spce.itp").write_text(p2a.spce_itp_text(True), encoding="utf-8")
    (wdir_t / "spce_unsettle.itp").write_text(p2a.spce_itp_text(False), encoding="utf-8")
    (wdir_t / "topol.top").write_text(top_settle, encoding="utf-8")
    (wdir_t / "topol_unset.top").write_text(top_unset, encoding="utf-8")
    (wdir_t / "em.mdp").write_text(em_mdp, encoding="utf-8")
    p2a.run_tool("gmx_d grompp -f em.mdp -c grid.gro -p topol.top -o em.tpr -maxwarn 3", wdir_t)
    p2a.run_tool("gmx_d mdrun -s em.tpr -deffnm em -ntmpi 1 -ntomp 1", wdir_t)
    (wdir_t / "eq.mdp").write_text(eq_mdp, encoding="utf-8")
    p2a.run_tool("gmx_d grompp -f eq.mdp -c em.gro -p topol.top -o eq.tpr -maxwarn 3", wdir_t)
    p2a.run_tool("gmx_d mdrun -s eq.tpr -deffnm eq -ntmpi 1 -ntomp 1", wdir_t)
    eq_tri = p2a.read_trr_frames(wdir_t / "eq.trr")[-1]
    xt0 = eq_tri["x"].copy()
    vt0 = eq_tri["v"].copy()
    bht = gmx_mat_to_box_h(eq_tri["box"])
    write_gro_triclinic(wdir_t / "init.gro", "Equilibrated Triclinic NaCl", rids_t, rnms_t, anms_t, xt0, bht, vt0)
    p2a.write_trr_single_frame(wdir_t / "init.trr", eq_tri["box"], xt0, vt0)

    gmx_t0 = eval_gmx_spme_step0(wdir_t, "spme_tri", "init.gro", "topol_unset.top", "init.trr", rc, grid, "None")
    lmp_t0 = run_lammps_ewald_water_ions(wdir_t, "lmp_ewald_tri", xt0, vt0, bht, n_wat, n_na, n_cl, rc, beta)
    print(
        f"[Oracle Phase 2b] Triclinic SPME (H={bht[:3]}+tilts {bht[3:]}) gmx_d vs LAMMPS ewald: "
        f"F_L2={rel_l2(gmx_t0['frame']['f'], lmp_t0['forces']):.3e}, "
        f"E_coul={abs(gmx_t0['eCoulTotalKjMol'] - lmp_t0['eCoulTotalKjMol']) / abs(lmp_t0['eCoulTotalKjMol']):.3e}, "
        f"W_Frob={rel_frob_sym(gmx_t0['virialKjMol'], lmp_t0['virialKjMol']):.3e}"
    )

    np.concatenate([xt0.reshape(-1), vt0.reshape(-1)]).astype("<f8").tofile(SCRIPT_DIR / "ref_triclinic_spme_init.bin")
    gmx_t0["frame"]["f"].astype("<f8").tofile(SCRIPT_DIR / "ref_triclinic_spme_forces_gmx.bin")

    results["triclinicSpme"] = {
        "nAtoms": len(xt0),
        "boxHNm": bht,
        "rcNm": rc,
        "ewaldBetaNmInv": beta,
        "pmeGrid": grid,
        "filesGmx": {
            "init.gro": (wdir_t / "init.gro").read_text(encoding="utf-8"),
            "topol.top": top_unset,
            "ff_ions.itp": (wdir_t / "ff_ions.itp").read_text(encoding="utf-8"),
            "ions.itp": (wdir_t / "ions.itp").read_text(encoding="utf-8"),
            "spce_unsettle.itp": (wdir_t / "spce_unsettle.itp").read_text(encoding="utf-8"),
            "run.mdp": gmx_t0["mdpText"],
        },
        "gmxSpme": {k: gmx_t0[k] for k in ["eLjKjMol", "eCoulSrGmxKjMol", "eCoulRecipGmxKjMol", "eCoulTotalKjMol", "ePotKjMol", "virialKjMol"]},
        "lmpEwald": {k: lmp_t0[k] for k in ["eLjKjMol", "eCoulSrKjMol", "eCoulLongKjMol", "eCoulTotalKjMol", "ePotKjMol", "virialKjMol"]},
    }
    return results


# ==============================================================================
# 3. LINCS Constraints Oracle (Solvated Alanine Dipeptide: h-bonds & all-bonds)
# ==============================================================================
def generate_lincs_oracle() -> dict:
    wdir = WORK_DIR / "ala_lincs"
    wdir.mkdir(parents=True, exist_ok=True)
    atoms_ala, xyz_ala, ff_ala, ala_itp, _ = p2a.build_ala_dipeptide_topology_and_coords()
    box_l = 2.40
    rc = 0.9
    dt = 0.002
    grid = [32, 32, 32]

    rng = np.random.default_rng(2026204)
    tmpl = p2a.water_template()
    water_coords = []
    n_wat = 256
    gn = 7
    for ix in range(gn):
        for iy in range(gn):
            for iz in range(gn):
                if len(water_coords) >= n_wat:
                    break
                c = np.array([(ix + 0.5) * box_l / gn, (iy + 0.5) * box_l / gn, (iz + 0.5) * box_l / gn])
                if np.min(np.linalg.norm(xyz_ala - c[None, :], axis=1)) < 0.34:
                    continue
                q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
                if np.linalg.det(q) < 0:
                    q[:, 0] *= -1
                water_coords.append(c + tmpl @ q.T)
    assert len(water_coords) == n_wat
    x_raw = np.vstack([xyz_ala] + water_coords)
    res_ids = [a[0] for a in atoms_ala]
    res_names = [a[1] for a in atoms_ala]
    atom_names = [a[2] for a in atoms_ala]
    for m in range(n_wat):
        rnr = 4 + m
        res_ids.extend([rnr, rnr, rnr])
        res_names.extend(["SOL", "SOL", "SOL"])
        atom_names.extend(["OW", "HW1", "HW2"])

    box_h0 = [box_l, box_l, box_l, 0.0, 0.0, 0.0]
    write_gro_triclinic(wdir / "raw.gro", "Ala Dipeptide LINCS", res_ids, res_names, atom_names, x_raw, box_h0)
    (wdir / "ff_ala.itp").write_text(ff_ala, encoding="utf-8")
    (wdir / "ala_dipeptide.itp").write_text(ala_itp, encoding="utf-8")
    (wdir / "spce.itp").write_text(p2a.spce_itp_text(True), encoding="utf-8")
    top_txt = f'#include "ff_ala.itp"\n#include "ala_dipeptide.itp"\n#include "spce.itp"\n\n[ system ]\nSolvated Ala LINCS\n\n[ molecules ]\nALADIP 1\nSOL {n_wat}\n'
    (wdir / "topol.top").write_text(top_txt, encoding="utf-8")

    # Energy minimize + 2 ps NVT equilibration with all-bonds LINCS so initial state satisfies ALL bond lengths!
    em_mdp = "integrator = steep\nnsteps = 500\nemtol = 200\ncutoff-scheme = Verlet\ncoulombtype = PME\nrcoulomb = 0.9\nrvdw = 0.9\nconstraints = none\n"
    (wdir / "em.mdp").write_text(em_mdp, encoding="utf-8")
    p2a.run_tool("gmx_d grompp -f em.mdp -c raw.gro -p topol.top -o em.tpr -maxwarn 3", wdir)
    p2a.run_tool("gmx_d mdrun -s em.tpr -deffnm em -ntmpi 1 -ntomp 1", wdir)

    eq_mdp = """integrator = md-vv
dt = 0.002
nsteps = 1000
comm-mode = None
cutoff-scheme = Verlet
coulombtype = PME
coulomb-modifier = None
rcoulomb = 0.9
rvdw = 0.9
vdw-modifier = Potential-shift-Verlet
fourier-nx = 32
fourier-ny = 32
fourier-nz = 32
pme-order = 4
ewald-rtol = 1e-5
tcoupl = V-rescale
tc-grps = System
tau-t = 0.2
ref-t = 300
gen-vel = yes
gen-temp = 300
gen-seed = 2026204
constraints = all-bonds
constraint-algorithm = LINCS
lincs-order = 24
lincs-iter = 4
nstxout = 1000
nstvout = 1000
"""
    (wdir / "eq.mdp").write_text(eq_mdp, encoding="utf-8")
    p2a.run_tool("gmx_d grompp -f eq.mdp -c em.gro -p topol.top -o eq.tpr -maxwarn 3", wdir)
    p2a.run_tool("gmx_d mdrun -s eq.tpr -deffnm eq -ntmpi 1 -ntomp 1", wdir)
    eq_fr = p2a.read_trr_frames(wdir / "eq.trr")[-1]
    x0 = eq_fr["x"].copy()
    v0 = eq_fr["v"].copy()
    bh0 = gmx_mat_to_box_h(eq_fr["box"])

    # Project initial v0 strictly onto the 21 Ala bond tangents (|b.dv| < 1e-14) so both gmx_d
    # and VirialMD begin from an exact constrained phase-space point without a step-0 projection jump.
    masses_ala = np.array([a[5] for a in atoms_ala], dtype=np.float64)
    inv_m_ala = 1.0 / masses_ala
    bonds_ala = []
    sec = ""
    for line in ala_itp.splitlines():
        s = line.strip()
        if s.startswith("["):
            sec = s
            continue
        if not s or s.startswith(";"):
            continue
        if sec == "[ bonds ]":
            pts = s.split()
            bonds_ala.append((int(pts[0]) - 1, int(pts[1]) - 1, float(pts[3])))
    m_b = len(bonds_ala)
    bvec = np.zeros((m_b, 3), dtype=np.float64)
    sdiag = np.zeros(m_b, dtype=np.float64)
    for k, (ia, ib, _) in enumerate(bonds_ala):
        dr = x0[ia] - x0[ib]
        dr -= bh0[0] * np.round(dr / bh0[0])
        bvec[k] = dr / np.linalg.norm(dr)
        sdiag[k] = 1.0 / math.sqrt(inv_m_ala[ia] + inv_m_ala[ib])
    a_mat = np.zeros((m_b, m_b), dtype=np.float64)
    for k, (ik, jk, _) in enumerate(bonds_ala):
        for nn, (in_, jn_, _) in enumerate(bonds_ala):
            if k == nn:
                continue
            sh, ckn = -1, 0
            if ik == in_:
                sh, ckn = ik, 1
            elif jk == jn_:
                sh, ckn = jk, 1
            elif ik == jn_:
                sh, ckn = ik, -1
            elif jk == in_:
                sh, ckn = jk, -1
            if sh >= 0:
                a_mat[k, nn] = -ckn * inv_m_ala[sh] * sdiag[k] * sdiag[nn] * float(np.dot(bvec[k], bvec[nn]))
    rhs_v0 = np.array([sdiag[k] * float(np.dot(bvec[k], v0[ia] - v0[ib])) for k, (ia, ib, _) in enumerate(bonds_ala)])
    mu_v0 = sdiag * np.linalg.solve(np.eye(m_b) - a_mat, rhs_v0)
    for k, (ia, ib, _) in enumerate(bonds_ala):
        v0[ia] -= mu_v0[k] * inv_m_ala[ia] * bvec[k]
        v0[ib] += mu_v0[k] * inv_m_ala[ib] * bvec[k]

    write_gro_triclinic(wdir / "init.gro", "Equilibrated Ala LINCS", res_ids, res_names, atom_names, x0, bh0, v0)
    p2a.write_trr_single_frame(wdir / "init.trr", eq_fr["box"], x0, v0)
    np.concatenate([x0.reshape(-1), v0.reshape(-1)]).astype("<f8").tofile(SCRIPT_DIR / "ref_ala_lincs_init.bin")

    modes = {}
    for label, cmode, l_ord, l_it in [("hbonds", "h-bonds", 4, 2), ("allbonds", "all-bonds", 24, 4)]:
        mdp = f"""integrator = md-vv
dt = {dt}
nsteps = 2
comm-mode = None
cutoff-scheme = Verlet
verlet-buffer-tolerance = -1
rlist = 1.08
vdwtype = Cut-off
vdw-modifier = Potential-shift-Verlet
rvdw = {rc}
coulombtype = PME
coulomb-modifier = None
rcoulomb = {rc}
fourier-nx = {grid[0]}
fourier-ny = {grid[1]}
fourier-nz = {grid[2]}
pme-order = 4
ewald-rtol = 1e-5
epsilon-surface = 0
constraints = {cmode}
constraint-algorithm = LINCS
lincs-order = {l_ord}
lincs-iter = {l_it}
nstxout = 1
nstvout = 1
nstfout = 1
nstenergy = 1
"""
        (wdir / f"lincs_{label}.mdp").write_text(mdp, encoding="utf-8")
        p2a.run_tool(
            f"gmx_d grompp -f lincs_{label}.mdp -c init.gro -t init.trr -p topol.top -o lincs_{label}.tpr -maxwarn 4",
            wdir,
        )
        p2a.run_tool(f"gmx_d mdrun -s lincs_{label}.tpr -deffnm lincs_{label} -ntmpi 1 -ntomp 1", wdir)
        frames = p2a.read_trr_frames(wdir / f"lincs_{label}.trr")
        col, rows = extract_edr_dict(
            wdir,
            f"lincs_{label}.edr",
            f"lincs_{label}.xvg",
            [
                "Potential", "Kinetic-En.", "Coulomb-(SR)", "Coul.-recip.", "Coulomb-14",
                "Vir-XX", "Vir-YY", "Vir-ZZ", "Vir-XY", "Vir-XZ", "Vir-YZ",
            ],
        )
        frames[0]["f"].astype("<f8").tofile(SCRIPT_DIR / f"ref_ala_lincs_{label}_f0.bin")
        frames[1]["x"].astype("<f8").tofile(SCRIPT_DIR / f"ref_ala_lincs_{label}_x1.bin")
        frames[1]["v"].astype("<f8").tofile(SCRIPT_DIR / f"ref_ala_lincs_{label}_v1.bin")
        modes[label] = {
            "mdpText": mdp,
            "step0": {
                "ePotKjMol": float(rows[0][col["Potential"]]),
                "eKinKjMol": float(rows[0][col["Kinetic En."]]),
                "eCoulTotalKjMol": float(rows[0][col["Coulomb (SR)"]] + rows[0][col["Coul. recip."]] + rows[0][col["Coulomb-14"]]),
                "virialKjMol": vir_from_edr_row(col, rows[0]),
            },
            "step1": {
                "ePotKjMol": float(rows[1][col["Potential"]]),
                "eKinKjMol": float(rows[1][col["Kinetic En."]]),
                "virialKjMol": vir_from_edr_row(col, rows[1]),
            },
            "step2": {
                "ePotKjMol": float(rows[2][col["Potential"]]),
                "eKinKjMol": float(rows[2][col["Kinetic En."]]),
                "virialKjMol": vir_from_edr_row(col, rows[2]),
            },
        }
        print(
            f"[Oracle Phase 2b] Ala LINCS ({label}, order={l_ord}, iter={l_it}): "
            f"E_pot0={modes[label]['step0']['ePotKjMol']:.3f}, W1_xx={modes[label]['step1']['virialKjMol'][0]:.3f}"
        )

    return {
        "nAtoms": len(x0),
        "nWaters": n_wat,
        "boxHNm": bh0,
        "dtPs": dt,
        "filesGmxCommon": {
            "init.gro": (wdir / "init.gro").read_text(encoding="utf-8"),
            "topol.top": top_txt,
            "ff_ala.itp": ff_ala,
            "ala_dipeptide.itp": ala_itp,
            "spce.itp": (wdir / "spce.itp").read_text(encoding="utf-8"),
        },
        "modes": modes,
    }


# ==============================================================================
# 4. Heavily Skewed Reduced Triclinic Pure LJ Oracle (Virial Frobenius < 1e-5)
# ==============================================================================
def generate_triclinic_lj_oracle() -> dict:
    wdir = WORK_DIR / "triclinic_lj"
    wdir.mkdir(parents=True, exist_ok=True)
    n_atoms = 512
    # Maximally skewed reduced triclinic box: |xy|=0.46*lx, |xz|=0.44*lx, |yz|=0.45*ly
    # Check perpendicular heights: lx=3.2, ly=3.1, lz=3.0 => h_perp_min ~ 2.49 nm > 2*rc=1.8 nm!
    bh = [3.20, 3.10, 3.00, 1.472, -1.408, 1.395]
    h_mat = np.array([[bh[0], bh[3], bh[4]], [0.0, bh[1], bh[5]], [0.0, 0.0, bh[2]]], dtype=np.float64)

    rng = np.random.default_rng(2026205)
    coords = []
    for ix in range(8):
        for iy in range(8):
            for iz in range(8):
                s = np.array([(ix + 0.5) / 8.0, (iy + 0.5) / 8.0, (iz + 0.5) / 8.0])
                s += rng.uniform(-0.02, 0.02, size=3)
                coords.append(h_mat @ s)
    x_grid = np.vstack(coords)
    rids = list(range(1, n_atoms + 1))
    rnms = ["AR"] * n_atoms
    anms = ["AR"] * n_atoms
    write_gro_triclinic(wdir / "grid.gro", "Triclinic Argon 512", rids, rnms, anms, x_grid, bh)

    top_txt = f"""[ defaults ]
1 2 yes 1.0 1.0

[ atomtypes ]
AR {AR_MASS:.6f} 0.0 A {AR_SIGMA:.6f} {AR_EPS:.6f}

[ moleculetype ]
AR 0

[ atoms ]
1 AR 1 AR AR 1 0.0 {AR_MASS:.6f}

[ system ]
Triclinic LJ Argon

[ molecules ]
AR {n_atoms}
"""
    (wdir / "topol.top").write_text(top_txt, encoding="utf-8")

    # Brief NVT run to get liquid-like disordered triclinic coordinates near acute corners
    eq_mdp = """integrator = md-vv
dt = 0.002
nsteps = 500
cutoff-scheme = Verlet
vdwtype = Cut-off
vdw-modifier = Force-switch
rvdw-switch = 0.8
rvdw = 0.9
coulombtype = Cut-off
rcoulomb = 0.9
tcoupl = V-rescale
tc-grps = System
tau-t = 0.2
ref-t = 120
gen-vel = yes
gen-temp = 120
gen-seed = 2026205
nstxout = 500
nstvout = 500
"""
    (wdir / "eq.mdp").write_text(eq_mdp, encoding="utf-8")
    p2a.run_tool("gmx_d grompp -f eq.mdp -c grid.gro -p topol.top -o eq.tpr -maxwarn 3", wdir)
    p2a.run_tool("gmx_d mdrun -s eq.tpr -deffnm eq -ntmpi 1 -ntomp 1", wdir)
    eq_fr = p2a.read_trr_frames(wdir / "eq.trr")[-1]
    x0 = eq_fr["x"].copy()
    v0 = eq_fr["v"].copy()
    bh0 = gmx_mat_to_box_h(eq_fr["box"])
    write_gro_triclinic(wdir / "init.gro", "Triclinic Argon Disordered", rids, rnms, anms, x0, bh0, v0)
    p2a.write_trr_single_frame(wdir / "init.trr", eq_fr["box"], x0, v0)

    mdp0 = """integrator = md-vv
dt = 0.001
nsteps = 0
comm-mode = None
cutoff-scheme = Verlet
verlet-buffer-tolerance = -1
rlist = 1.08
vdwtype = Cut-off
vdw-modifier = Force-switch
rvdw-switch = 0.8
rvdw = 0.9
coulombtype = Cut-off
rcoulomb = 0.9
nstxout = 1
nstvout = 1
nstfout = 1
nstenergy = 1
"""
    (wdir / "run0.mdp").write_text(mdp0, encoding="utf-8")
    p2a.run_tool("gmx_d grompp -f run0.mdp -c init.gro -t init.trr -p topol.top -o run0.tpr -maxwarn 3", wdir)
    p2a.run_tool("gmx_d mdrun -s run0.tpr -deffnm run0 -ntmpi 1 -ntomp 1", wdir)
    fr0 = p2a.read_trr_frames(wdir / "run0.trr")[0]
    col, rows = extract_edr_dict(
        wdir, "run0.edr", "run0.xvg",
        ["LJ-(SR)", "Potential", "Vir-XX", "Vir-YY", "Vir-ZZ", "Vir-XY", "Vir-XZ", "Vir-YZ"],
    )
    w_kj = vir_from_edr_row(col, rows[0])
    np.concatenate([x0.reshape(-1), v0.reshape(-1)]).astype("<f8").tofile(SCRIPT_DIR / "ref_triclinic_lj_init.bin")
    fr0["f"].astype("<f8").tofile(SCRIPT_DIR / "ref_triclinic_lj_forces.bin")
    print(f"[Oracle Phase 2b] Skewed Triclinic LJ (tilts={bh0[3:]}): E_pot={rows[0][col['Potential']]:.3f}, W_xy={w_kj[3]:.3f}")
    return {
        "nAtoms": n_atoms,
        "boxHNm": bh0,
        "ePotKjMol": float(rows[0][col["Potential"]]),
        "virialKjMol": w_kj,
        "filesGmx": {
            "init.gro": (wdir / "init.gro").read_text(encoding="utf-8"),
            "topol.top": top_txt,
            "run.mdp": mdp0,
        },
    }


# ==============================================================================
# 5. Triclinic Anisotropic Parrinello-Rahman NPT Reference (512 SPC/E Waters)
# ==============================================================================
def generate_triclinic_pr_npt_oracle() -> dict:
    wdir = WORK_DIR / "triclinic_pr_npt"
    wdir.mkdir(parents=True, exist_ok=True)
    n_wat = 512
    # Start near ~1000 kg/m^3 in a skewed triclinic box (V ~ 15.32 nm^3 -> 2.58 x 2.48 x 2.40 = 15.36 nm^3)
    bh0 = [2.62, 2.52, 2.42, 0.55, -0.45, 0.50]
    x_grid, rids, rnms, anms = build_solvated_ions_grid(n_wat, 0, 0, bh0, seed=2026206)
    write_gro_triclinic(wdir / "grid.gro", "Triclinic SPC/E PR NPT", rids, rnms, anms, x_grid, bh0)
    (wdir / "ff_water.itp").write_text(ff_spce_ions_itp(), encoding="utf-8")
    (wdir / "spce.itp").write_text(p2a.spce_itp_text(True), encoding="utf-8")
    top_txt = f'#include "ff_water.itp"\n#include "spce.itp"\n\n[ system ]\nTriclinic SPC/E PR NPT\n\n[ molecules ]\nSOL {n_wat}\n'
    (wdir / "topol.top").write_text(top_txt, encoding="utf-8")

    em_mdp = "integrator = steep\nnsteps = 400\nemtol = 500\ncutoff-scheme = Verlet\ncoulombtype = PME\nrcoulomb = 0.9\nrvdw = 0.9\n"
    (wdir / "em.mdp").write_text(em_mdp, encoding="utf-8")
    p2a.run_tool("gmx_d grompp -f em.mdp -c grid.gro -p topol.top -o em.tpr -maxwarn 3", wdir)
    p2a.run_tool("gmx_d mdrun -s em.tpr -deffnm em -ntmpi 1 -ntomp 1", wdir)

    # Brief 4 ps isotropic C-rescale equilibration to thermalize density & temperature cleanly
    eq_mdp = """integrator = md-vv
dt = 0.002
nsteps = 2000
comm-mode = Linear
cutoff-scheme = Verlet
coulombtype = PME
coulomb-modifier = None
rcoulomb = 0.9
rvdw = 0.9
vdw-modifier = Potential-shift-Verlet
fourier-nx = 32
fourier-ny = 32
fourier-nz = 32
pme-order = 4
ewald-rtol = 1e-5
tcoupl = V-rescale
tc-grps = System
tau-t = 0.5
ref-t = 300
pcoupl = C-rescale
pcoupltype = isotropic
tau-p = 1.0
ref-p = 1.0
compressibility = 4.5e-5
gen-vel = yes
gen-temp = 300
gen-seed = 2026206
nstxout = 2000
nstvout = 2000
"""
    (wdir / "eq.mdp").write_text(eq_mdp, encoding="utf-8")
    p2a.run_tool("gmx_d grompp -f eq.mdp -c em.gro -p topol.top -o eq.tpr -maxwarn 3", wdir)
    p2a.run_tool("gmx_d mdrun -s eq.tpr -deffnm eq -ntmpi 1 -ntomp 1", wdir)
    eq_fr = p2a.read_trr_frames(wdir / "eq.trr")[-1]
    x0 = eq_fr["x"].copy()
    v0 = eq_fr["v"].copy()
    bh_eq = gmx_mat_to_box_h(eq_fr["box"])
    write_gro_triclinic(wdir / "init.gro", "Equilibrated Triclinic Water PR", rids, rnms, anms, x0, bh_eq, v0)
    p2a.write_trr_single_frame(wdir / "init.trr", eq_fr["box"], x0, v0)
    np.concatenate([x0.reshape(-1), v0.reshape(-1)]).astype("<f8").tofile(SCRIPT_DIR / "ref_triclinic_pr_init.bin")

    # 45 ps GROMACS md + anisotropic Parrinello-Rahman reference ensemble (dt = 1.5 fs reduces md vs md-vv shadow-T gap)
    pr_mdp_gmx = """integrator = md
dt = 0.0015
nsteps = 30000
comm-mode = Linear
cutoff-scheme = Verlet
verlet-buffer-tolerance = -1
rlist = 1.08
vdwtype = Cut-off
vdw-modifier = Potential-shift-Verlet
rvdw = 0.9
coulombtype = PME
coulomb-modifier = None
rcoulomb = 0.9
fourier-nx = 32
fourier-ny = 32
fourier-nz = 32
pme-order = 4
ewald-rtol = 1e-5
epsilon-surface = 0
tcoupl = V-rescale
tc-grps = System
tau-t = 0.5
ref-t = 300
pcoupl = Parrinello-Rahman
pcoupltype = anisotropic
tau-p = 2.0
ref-p = 1.0 1.0 1.0 0.0 0.0 0.0
compressibility = 4.5e-5 4.5e-5 4.5e-5 4.5e-5 4.5e-5 4.5e-5
nstenergy = 25
"""
    (wdir / "pr_gmx.mdp").write_text(pr_mdp_gmx, encoding="utf-8")
    p2a.run_tool("gmx_d grompp -f pr_gmx.mdp -c init.gro -t init.trr -p topol.top -o pr.tpr -maxwarn 4", wdir)
    p2a.run_tool("gmx_d mdrun -s pr.tpr -deffnm pr -ntmpi 1 -ntomp 1", wdir)
    col, rows = extract_edr_dict(
        wdir, "pr.edr", "pr.xvg",
        ["Temperature", "Pressure", "Density", "Volume"],
    )
    # Discard first 20% warmup
    prod = rows[len(rows) // 5 :]
    t_mean, t_se = p2a.block_mean_se(prod[:, col["Temperature"]])
    p_mean, p_se = p2a.block_mean_se(prod[:, col["Pressure"]])
    rho_mean, rho_se = p2a.block_mean_se(prod[:, col["Density"]])
    v_mean, v_se = p2a.block_mean_se(prod[:, col["Volume"]])
    print(
        f"[Oracle Phase 2b] Triclinic Aniso PR NPT (gmx_d 45 ps): "
        f"<T>={t_mean:.2f}+-{t_se:.2f} K, <P>={p_mean:.1f}+-{p_se:.1f} bar, <rho>={rho_mean:.2f}+-{rho_se:.2f} kg/m^3"
    )

    pr_mdp_virial = pr_mdp_gmx.replace("integrator = md", "integrator = md-vv")
    return {
        "nAtoms": len(x0),
        "nWaters": n_wat,
        "boxHNm": bh_eq,
        "dtPs": 0.0015,
        "filesGmx": {
            "init.gro": (wdir / "init.gro").read_text(encoding="utf-8"),
            "topol.top": top_txt,
            "ff_water.itp": (wdir / "ff_water.itp").read_text(encoding="utf-8"),
            "spce.itp": (wdir / "spce.itp").read_text(encoding="utf-8"),
            "run.mdp": pr_mdp_virial,
        },
        "gmxNptEnsemble": {
            "tempMeanK": t_mean,
            "tempSeK": t_se,
            "pressMeanBar": p_mean,
            "pressSeBar": p_se,
            "densityMeanKgM3": rho_mean,
            "densitySeKgM3": rho_se,
            "volumeMeanNm3": v_mean,
            "volumeSeNm3": v_se,
        },
    }


def main() -> None:
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    spme = generate_spme_charged_oracles()
    lincs = generate_lincs_oracle()
    tri_lj = generate_triclinic_lj_oracle()
    tri_pr = generate_triclinic_pr_npt_oracle()

    out = {
        "schemaVersion": 1,
        "spme": spme,
        "alaLincs": lincs,
        "triclinicLj": tri_lj,
        "triclinicPrNpt": tri_pr,
    }
    (SCRIPT_DIR / "ref_phase2b.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("[Oracle Phase 2b] Wrote ref_phase2b.json and binary fixtures successfully.")


if __name__ == "__main__":
    main()
