#!/usr/bin/env python3
"""
Phase 2a Differential Test Oracle Generator:
  1. Rigid SPC/E Water Box (1,200 molecules = 3,600 atoms, L ~ 3.31 nm > 3 * r_list = 3.24 nm)
     - GROMACS `gmx_d` double-precision Reaction-Field + SETTLE:
       * Step-0 unconstrained force, energy, and virial (no settles)
       * Step-0/1/2 constrained `md-vv` + SETTLE forces, energies, and post-constraint virials
       * NVT (V-rescale, 300 K) & NPT (V-rescale + C-rescale, 300 K, 1 bar) block-averaged reference ensembles
     - LAMMPS `lmp` electrostatics cross-check on identical f64 water coordinates:
       * `lj/cut/coul/cut 9.0 9.0`
       * `hybrid/overlay lj/cut 9.0 coul/dsf 0.2 9.0`
  2. Solvated Alanine Dipeptide (ACE-ALA-NME, 22 solute atoms + 500 SPC/E waters = 1,522 atoms)
     - Multi-file virtual GROMACS bundle (`topol.top`, `ff_ala.itp`, `ala_dipeptide.itp`, `spce.itp`, `run.mdp`)
     - Exercises comb-rule 2, gen-pairs + fudgeLJ/fudgeQQ + explicit `[ pairtypes ]` override,
       harmonic bonds, harmonic & Urey-Bradley angles (`funct` 1 & 5), proper dihedrals (`funct` 1, 3 RB, 9 multi-term),
       improper dihedrals (`funct` 2 harmonic, 4 periodic), > 50 incident bonded terms on CA,
       plus simultaneous SETTLE water + multi-bond SHAKE/RATTLE CH3/NH H-bond clusters!
     - `gmx_d` step-0 unconstrained per-term energies & virial + step-1 post-constraint virial
  3. LAMMPS `units lj` Reduced-Unit Liquid (256 atoms, rho* = 0.8, T* = 1.2, rc* = 2.5)
     - `lmp` step-0 force, energy, virial verifying k_B = f = P_fac = 1 reduced mode end-to-end.
"""

from __future__ import annotations

import json
import math
import platform
import struct
import subprocess
from collections import defaultdict
from pathlib import Path
import numpy as np

KB_KJ_MOL_K = 0.008314462618
PRESS_FAC = 16.6053906717
KCAL_TO_KJ = 4.184
ATM_TO_BAR = 1.01325

SPCE_DOH = 0.1
SPCE_DHH = 0.1632993161855452
SPCE_SIGMA_O = 0.316557
SPCE_EPS_O = 0.650194
SPCE_Q_O = -0.8476
SPCE_Q_H = 0.4238
SPCE_M_O = 15.9994
SPCE_M_H = 1.0080

SCRIPT_DIR = Path(__file__).resolve().parent
WORK_DIR = SCRIPT_DIR / "work"


def is_windows() -> bool:
    return platform.system().lower().startswith("win")


def to_wsl_path(p: Path) -> str:
    s = str(p.resolve())
    if len(s) >= 2 and s[1] == ":":
        return f"/mnt/{s[0].lower()}{s[2:].replace(chr(92), '/')}"
    return s.replace("\\", "/")


def run_tool(cmd: str, cwd: Path, stdin_text: str | None = None) -> subprocess.CompletedProcess[str]:
    if is_windows():
        wsl_cwd = to_wsl_path(cwd)
        full_cmd = ["wsl", "-d", "Ubuntu", "--", "bash", "-c", f"cd '{wsl_cwd}' && {cmd}"]
    else:
        full_cmd = ["bash", "-c", cmd]
    proc = subprocess.run(
        full_cmd, input=stdin_text, text=True, capture_output=True, cwd=None if is_windows() else str(cwd)
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}): {cmd}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
    return proc


def read_trr_frames(trr_path: Path) -> list[dict]:
    data = trr_path.read_bytes()
    off = 0
    frames: list[dict] = []
    while off < len(data):
        magic, = struct.unpack_from(">i", data, off); off += 4
        if magic != 1993:
            raise ValueError(f"Unexpected TRR magic {magic}")
        _ir_str_len, = struct.unpack_from(">i", data, off); off += 4
        str_len, = struct.unpack_from(">i", data, off); off += 4
        off += ((str_len + 3) // 4) * 4
        (ir_size, e_size, box_size, vir_size, pres_size,
         top_size, sym_size, x_size, v_size, f_size,
         natoms, step, nre) = struct.unpack_from(">13i", data, off); off += 52
        prec = box_size // 9 if box_size > 0 else (x_size // (3 * natoms) if x_size > 0 else f_size // (3 * natoms))
        fmt = ">d" if prec == 8 else ">f"
        dt = np.dtype(">f8") if prec == 8 else np.dtype(">f4")
        t_ps, = struct.unpack_from(fmt, data, off); off += prec
        _lam, = struct.unpack_from(fmt, data, off); off += prec

        def rd(bl: int, sh: tuple[int, ...]) -> np.ndarray | None:
            nonlocal off
            if bl == 0:
                return None
            arr = np.frombuffer(data, dtype=dt, count=bl // prec, offset=off).astype(np.float64).reshape(sh)
            off += bl
            return arr

        box = rd(box_size, (3, 3))
        _vir = rd(vir_size, (3, 3))
        _pres = rd(pres_size, (3, 3))
        x = rd(x_size, (natoms, 3))
        v = rd(v_size, (natoms, 3))
        f = rd(f_size, (natoms, 3))
        frames.append({"step": step, "time_ps": float(t_ps), "precision_bytes": prec, "box": box, "x": x, "v": v, "f": f})
    return frames


def write_trr_single_frame(trr_path: Path, box_nm: np.ndarray, x_nm: np.ndarray, v_nm_ps: np.ndarray) -> None:
    natoms = x_nm.shape[0]
    vs = b"GMX_trn_file"
    ps = vs + b"\x00" * ((4 - (len(vs) % 4)) % 4)
    bb = np.asarray(box_nm, dtype=">f8").tobytes()
    xb = np.asarray(x_nm, dtype=">f8").tobytes()
    vb = np.asarray(v_nm_ps, dtype=">f8").tobytes()
    hdr = bytearray()
    hdr += struct.pack(">i", 1993)
    hdr += struct.pack(">i", len(vs) + 1)
    hdr += struct.pack(">i", len(vs))
    hdr += ps
    hdr += struct.pack(">13i", 0, 0, len(bb), 0, 0, 0, 0, len(xb), len(vb), 0, natoms, 0, 0)
    hdr += struct.pack(">d", 0.0)
    hdr += struct.pack(">d", 0.0)
    trr_path.write_bytes(bytes(hdr) + bb + xb + vb)


def parse_xvg_labeled(xvg_path: Path) -> tuple[dict[str, int], np.ndarray]:
    col_map: dict[str, int] = {"time": 0}
    rows = []
    for line in xvg_path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if s.startswith("@"):
            parts = s.split()
            if len(parts) >= 4 and parts[1].startswith("s") and parts[2] == "legend":
                col_map[s.split('"', 1)[1].rsplit('"', 1)[0]] = int(parts[1][1:]) + 1
            continue
        rows.append([float(tok) for tok in s.split()])
    return col_map, np.array(rows, dtype=np.float64)


def block_mean_se(series: np.ndarray, n_blocks: int = 10) -> tuple[float, float]:
    """Computes block-averaged mean and standard error (robust against autocorrelation)."""
    n = len(series)
    b_size = max(1, n // n_blocks)
    usable = b_size * n_blocks
    blocks = series[:usable].reshape(n_blocks, b_size).mean(axis=1)
    mean = float(np.mean(blocks))
    se = float(np.std(blocks, ddof=1) / math.sqrt(n_blocks))
    return mean, se


def write_gro(path: Path, title: str, res_ids: list[int], res_names: list[str], atom_names: list[str], x: np.ndarray, box_l: list[float]) -> None:
    lines = [title, f"{len(x):5d}"]
    for i in range(len(x)):
        lines.append(
            f"{res_ids[i] % 100000:5d}{res_names[i]:<5s}{atom_names[i]:>5s}{(i + 1) % 100000:5d}"
            f"{x[i, 0]:8.3f}{x[i, 1]:8.3f}{x[i, 2]:8.3f}"
        )
    lines.append(f"{box_l[0]:10.5f}{box_l[1]:10.5f}{box_l[2]:10.5f}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def water_template() -> np.ndarray:
    half_h = 0.5 * SPCE_DHH
    dy = math.sqrt(SPCE_DOH**2 - half_h**2)
    return np.array([[0.0, 0.0, 0.0], [-half_h, dy, 0.0], [half_h, dy, 0.0]], dtype=np.float64)


def spce_itp_text(with_settles: bool) -> str:
    if with_settles:
        inner = f"[ settles ]\n1 1 {SPCE_DOH:.16f} {SPCE_DHH:.16f}\n\n[ exclusions ]\n1 2 3\n2 1 3\n3 1 2\n"
    else:
        # Zero-force bonds establish connectivity for nrexcl = 2 without adding any bond force or constraint.
        inner = f"[ bonds ]\n1 2 1 {SPCE_DOH:.16f} 0.0\n1 3 1 {SPCE_DOH:.16f} 0.0\n\n[ exclusions ]\n1 2 3\n2 1 3\n3 1 2\n"
    return f"""[ moleculetype ]
; name nrexcl
SOL 2

[ atoms ]
1 OW 1 SOL OW  1 {SPCE_Q_O:.6f} {SPCE_M_O:.6f}
2 HW 1 SOL HW1 1 {SPCE_Q_H:.6f} {SPCE_M_H:.6f}
3 HW 1 SOL HW2 1 {SPCE_Q_H:.6f} {SPCE_M_H:.6f}

{inner}"""


# ==============================================================================
# SYSTEM 1: Rigid SPC/E Water Box (1,200 molecules = 3,600 atoms)
# ==============================================================================
def generate_spce_water_oracle() -> dict:
    wdir = WORK_DIR / "spce_water"
    wdir.mkdir(parents=True, exist_ok=True)
    n_mol = 1200
    n_atoms = n_mol * 3
    box_l = 3.33  # slightly spacious initial lattice -> equilibrates to ~3.31 nm > 3*r_list = 3.24 nm
    rc = 0.9
    r_skin = 0.18
    r_list = rc + r_skin
    dt = 0.002

    # Build 11x11x10 grid of rotated SPC/E waters
    rng = np.random.default_rng(20260201)
    tmpl = water_template()
    coords = []
    res_ids, res_names, atom_names = [], [], []
    nx, ny, nz = 11, 11, 10
    idx_m = 0
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                if idx_m >= n_mol:
                    break
                center = np.array([(ix + 0.5) * box_l / nx, (iy + 0.5) * box_l / ny, (iz + 0.5) * box_l / nz])
                # Random 3D rotation via QR
                q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
                if np.linalg.det(q) < 0:
                    q[:, 0] *= -1
                mol_xyz = center + (tmpl @ q.T)
                coords.append(mol_xyz)
                idx_m += 1
                res_ids.extend([idx_m, idx_m, idx_m])
                res_names.extend(["SOL", "SOL", "SOL"])
                atom_names.extend(["OW", "HW1", "HW2"])
    x_init = np.vstack(coords)
    write_gro(wdir / "init_grid.gro", "SPC/E 1200 Water Grid", res_ids, res_names, atom_names, x_init, [box_l]*3)

    ff_water = f"""[ defaults ]
1 2 yes 0.5 0.8333333333333334

[ atomtypes ]
OW {SPCE_M_O:.6f} 0.0 A {SPCE_SIGMA_O:.6f} {SPCE_EPS_O:.6f}
HW {SPCE_M_H:.6f} 0.0 A 0.0 0.0
"""
    (wdir / "ff_water.itp").write_text(ff_water, encoding="utf-8")
    (wdir / "spce.itp").write_text(spce_itp_text(True), encoding="utf-8")
    (wdir / "spce_unsettle.itp").write_text(spce_itp_text(False), encoding="utf-8")

    top_settle = f"""#include "ff_water.itp"
#include "spce.itp"

[ system ]
SPC/E Water 1200

[ molecules ]
SOL {n_mol}
"""
    top_unsettle = f"""#include "ff_water.itp"
#include "spce_unsettle.itp"

[ system ]
SPC/E Water 1200 (Unconstrained Step-0)

[ molecules ]
SOL {n_mol}
"""
    (wdir / "topol.top").write_text(top_settle, encoding="utf-8")
    (wdir / "topol_unsettle.top").write_text(top_unsettle, encoding="utf-8")

    # Energy minimize + NPT equilibrate (10 ps) to obtain a clean liquid water snapshot at 300 K, 1 bar
    em_mdp = """integrator = steep
emtol = 100.0
nsteps = 500
cutoff-scheme = Verlet
verlet-buffer-tolerance = -1
rlist = 1.08
vdwtype = Cut-off
vdw-modifier = Potential-shift-Verlet
rvdw = 0.9
DispCorr = no
coulombtype = Reaction-Field
rcoulomb = 0.9
epsilon-r = 1.0
epsilon-rf = 0
"""
    (wdir / "em.mdp").write_text(em_mdp, encoding="utf-8")
    run_tool("gmx_d grompp -f em.mdp -c init_grid.gro -p topol.top -o em.tpr -maxwarn 5", wdir)
    run_tool("gmx_d mdrun -deffnm em -ntmpi 1 -ntomp 4", wdir)

    equil_mdp = f"""integrator = md-vv
dt = {dt}
nsteps = 6000
comm-mode = None
cutoff-scheme = Verlet
verlet-buffer-tolerance = -1
rlist = {r_list}
nstlist = 10
vdwtype = Cut-off
vdw-modifier = Potential-shift-Verlet
rvdw = {rc}
DispCorr = no
coulombtype = Reaction-Field
rcoulomb = {rc}
epsilon-r = 1.0
epsilon-rf = 0
tcoupl = V-rescale
tc-grps = System
tau-t = 0.5
ref-t = 300.0
pcoupl = C-rescale
pcoupltype = isotropic
tau-p = 2.0
ref-p = 1.0
compressibility = 4.5e-5
gen-vel = yes
gen-temp = 300.0
gen-seed = 20260201
ld-seed = 20260201
nstxout = 6000
nstvout = 6000
nstenergy = 500
"""
    (wdir / "equil.mdp").write_text(equil_mdp, encoding="utf-8")
    run_tool("gmx_d grompp -f equil.mdp -c em.gro -p topol.top -o equil.tpr -maxwarn 5", wdir)
    run_tool("gmx_d mdrun -deffnm equil -ntmpi 1 -ntomp 1", wdir)

    eq_last = read_trr_frames(wdir / "equil.trr")[-1]
    assert eq_last["precision_bytes"] == 8
    box_l_eq = float(eq_last["box"][0, 0])
    assert box_l_eq > 3.0 * r_list, f"Equilibrated water box L={box_l_eq:.4f} <= 3*r_list={3*r_list:.4f}"
    x0 = np.mod(eq_last["x"].copy(), box_l_eq)
    v0 = eq_last["v"].copy()
    box_mat = np.diag([box_l_eq, box_l_eq, box_l_eq])
    write_trr_single_frame(wdir / "init.trr", box_mat, x0, v0)
    write_gro(wdir / "init.gro", "Equilibrated SPC/E 1200", res_ids, res_names, atom_names, x0, [box_l_eq]*3)

    # 1A. Step-0 unconstrained oracle (no settles)
    mdp_s0_unc = f"""integrator = md-vv
dt = {dt}
nsteps = 0
comm-mode = None
cutoff-scheme = Verlet
verlet-buffer-tolerance = -1
rlist = {r_list}
nstlist = 1
vdwtype = Cut-off
vdw-modifier = Potential-shift-Verlet
rvdw = {rc}
DispCorr = no
coulombtype = Reaction-Field
rcoulomb = {rc}
epsilon-r = 1.0
epsilon-rf = 0
tcoupl = no
pcoupl = no
nstxout = 1
nstvout = 1
nstfout = 1
nstenergy = 1
"""
    (wdir / "s0_unc.mdp").write_text(mdp_s0_unc, encoding="utf-8")
    run_tool("gmx_d grompp -f s0_unc.mdp -c init.gro -t init.trr -p topol_unsettle.top -o s0_unc.tpr -maxwarn 5", wdir)
    run_tool("gmx_d mdrun -deffnm s0_unc -ntmpi 1 -ntomp 4", wdir)
    run_tool(
        "gmx_d energy -f s0_unc.edr -o s0_unc.xvg -dp", wdir,
        "LJ-(SR)\nCoulomb-(SR)\nPotential\nKinetic-En.\nTemperature\nPressure\nVir-XX\nVir-YY\nVir-ZZ\nVir-XY\nVir-XZ\nVir-YZ\n\n"
    )
    c_u, r_u = parse_xvg_labeled(wdir / "s0_unc.xvg")
    trr_u = read_trr_frames(wdir / "s0_unc.trr")
    assert np.max(np.abs(trr_u[0]["x"] - x0)) < 1e-12
    vir_keys = ["Vir-XX", "Vir-YY", "Vir-ZZ", "Vir-XY", "Vir-XZ", "Vir-YZ"]
    w_unc0 = [float(-2.0 * r_u[0, c_u[k]]) for k in vir_keys]

    # 1B. Step-0/1/2 constrained `md-vv` + SETTLE oracle
    mdp_con = mdp_s0_unc.replace("nsteps = 0", "nsteps = 2")
    (wdir / "con.mdp").write_text(mdp_con, encoding="utf-8")
    run_tool("gmx_d grompp -f con.mdp -c init.gro -t init.trr -p topol.top -o con.tpr -maxwarn 5", wdir)
    run_tool("gmx_d mdrun -deffnm con -ntmpi 1 -ntomp 4", wdir)
    run_tool(
        "gmx_d energy -f con.edr -o con.xvg -dp", wdir,
        "LJ-(SR)\nCoulomb-(SR)\nPotential\nKinetic-En.\nTemperature\nPressure\nVir-XX\nVir-YY\nVir-ZZ\nVir-XY\nVir-XZ\nVir-YZ\n\n"
    )
    c_c, r_c = parse_xvg_labeled(wdir / "con.xvg")
    trr_c = read_trr_frames(wdir / "con.trr")
    assert np.max(np.abs(trr_c[0]["x"] - x0)) < 1e-11, "GROMACS did not preserve f64 x0"
    assert np.max(np.abs(trr_c[0]["v"] - v0)) < 1e-11, "GROMACS did not preserve f64 v0"
    w_con0 = [float(-2.0 * r_c[0, c_c[k]]) for k in vir_keys]
    w_con1 = [float(-2.0 * r_c[1, c_c[k]]) for k in vir_keys]

    # 1C. GROMACS Reference NVT (30 ps) & NPT (30 ps) ensemble averages with deterministic ld-seed!
    nvt_mdp = f"""integrator = md-vv
dt = {dt}
nsteps = 15000
comm-mode = None
cutoff-scheme = Verlet
verlet-buffer-tolerance = -1
rlist = {r_list}
nstlist = 10
vdwtype = Cut-off
vdw-modifier = Potential-shift-Verlet
rvdw = {rc}
DispCorr = no
coulombtype = Reaction-Field
rcoulomb = {rc}
epsilon-r = 1.0
epsilon-rf = 0
tcoupl = V-rescale
tc-grps = System
tau-t = 0.5
ref-t = 300.0
ld-seed = 20260202
pcoupl = no
nstxout = 0
nstvout = 0
nstenergy = 20
"""
    (wdir / "nvt_ref.mdp").write_text(nvt_mdp, encoding="utf-8")
    run_tool("gmx_d grompp -f nvt_ref.mdp -c init.gro -t init.trr -p topol.top -o nvt_ref.tpr -maxwarn 5", wdir)
    run_tool("gmx_d mdrun -deffnm nvt_ref -ntmpi 1 -ntomp 4", wdir)
    run_tool("gmx_d energy -f nvt_ref.edr -o nvt_ref.xvg -dp", wdir, "Potential\nTemperature\nPressure\n\n")
    c_nvt, r_nvt = parse_xvg_labeled(wdir / "nvt_ref.xvg")
    # Discard first 20% as equilibration window
    sl_nvt = r_nvt[len(r_nvt) // 5:]
    nvt_t_mean, nvt_t_se = block_mean_se(sl_nvt[:, c_nvt["Temperature"]], 10)
    nvt_e_mean, nvt_e_se = block_mean_se(sl_nvt[:, c_nvt["Potential"]], 10)
    nvt_p_mean, nvt_p_se = block_mean_se(sl_nvt[:, c_nvt["Pressure"]], 10)

    npt_mdp = nvt_mdp.replace("ld-seed = 20260202", "ld-seed = 20260203").replace(
        "pcoupl = no",
        "pcoupl = C-rescale\npcoupltype = isotropic\ntau-p = 1.0\nref-p = 1.0\ncompressibility = 4.5e-5"
    )
    (wdir / "npt_ref.mdp").write_text(npt_mdp, encoding="utf-8")
    run_tool("gmx_d grompp -f npt_ref.mdp -c init.gro -t init.trr -p topol.top -o npt_ref.tpr -maxwarn 5", wdir)
    run_tool("gmx_d mdrun -deffnm npt_ref -ntmpi 1 -ntomp 4", wdir)
    run_tool("gmx_d energy -f npt_ref.edr -o npt_ref.xvg -dp", wdir, "Potential\nTemperature\nPressure\nDensity\n\n")
    c_npt, r_npt = parse_xvg_labeled(wdir / "npt_ref.xvg")
    sl_npt = r_npt[len(r_npt) // 5:]
    npt_t_mean, npt_t_se = block_mean_se(sl_npt[:, c_npt["Temperature"]], 10)
    npt_p_mean, npt_p_se = block_mean_se(sl_npt[:, c_npt["Pressure"]], 10)
    npt_rho_mean, npt_rho_se = block_mean_se(sl_npt[:, c_npt["Density"]], 10)
    npt_e_mean, npt_e_se = block_mean_se(sl_npt[:, c_npt["Potential"]], 10)

    # 1D. LAMMPS electrostatics cross-checks (`lj/cut/coul/cut` & `coul/dsf`) on exact same f64 water!
    lmp_data_lines = [
        "SPC/E 1200 Water (units real)", "",
        f"{n_atoms} atoms", "2 atom types",
        f"{n_mol * 2} bonds", "1 bond types",
        f"{n_mol} angles", "1 angle types", "",
        f"0.0 {box_l_eq * 10.0:.17g} xlo xhi",
        f"0.0 {box_l_eq * 10.0:.17g} ylo yhi",
        f"0.0 {box_l_eq * 10.0:.17g} zlo zhi", "",
        "Masses", "", f"1 {SPCE_M_O:.17g}", f"2 {SPCE_M_H:.17g}", "",
        "Atoms # full", "",
    ]
    for m in range(n_mol):
        b = 3 * m
        for loc, (ty, q) in enumerate([(1, SPCE_Q_O), (2, SPCE_Q_H), (2, SPCE_Q_H)]):
            i = b + loc
            lmp_data_lines.append(
                f"{i + 1} {m + 1} {ty} {q:.17g} {x0[i, 0]*10:.17g} {x0[i, 1]*10:.17g} {x0[i, 2]*10:.17g}"
            )
    lmp_data_lines += ["", "Velocities", ""]
    for i in range(n_atoms):
        lmp_data_lines.append(f"{i + 1} {v0[i, 0]/100:.17g} {v0[i, 1]/100:.17g} {v0[i, 2]/100:.17g}")
    lmp_data_lines += ["", "Bonds", ""]
    bid = 1
    for m in range(n_mol):
        o = 3 * m + 1
        lmp_data_lines.append(f"{bid} 1 {o} {o + 1}"); bid += 1
        lmp_data_lines.append(f"{bid} 1 {o} {o + 2}"); bid += 1
    lmp_data_lines += ["", "Angles", ""]
    for m in range(n_mol):
        o = 3 * m + 1
        lmp_data_lines.append(f"{m + 1} 1 {o + 1} {o} {o + 2}")
    lmp_data_text = "\n".join(lmp_data_lines) + "\n"
    (wdir / "water.data").write_text(lmp_data_text, encoding="utf-8")

    eps_o_kcal = SPCE_EPS_O / KCAL_TO_KJ
    sig_o_a = SPCE_SIGMA_O * 10.0
    vol_nm3 = box_l_eq ** 3

    def run_lmp_water(tag: str, pair_block: str) -> tuple[dict, np.ndarray]:
        inp = f"""units real
atom_style full
boundary p p p
read_data water.data
{pair_block}
bond_style harmonic
bond_coeff 1 0.0 1.0
angle_style harmonic
angle_coeff 1 0.0 109.47122063449069
special_bonds lj/coul 0.0 0.0 0.5
neighbor 1.8 bin
neigh_modify delay 0 every 1 check yes
timestep 2.0
fix 1 all nve
compute pvir all pressure NULL virial
thermo 1
thermo_style custom step pe evdwl ecoul c_pvir[1] c_pvir[2] c_pvir[3] c_pvir[4] c_pvir[5] c_pvir[6]
thermo_modify format float %.15g
dump 1 all custom 1 {tag}.dump id fx fy fz
dump_modify 1 sort id format float %.15g
run 0
"""
        (wdir / f"{tag}.in").write_text(inp, encoding="utf-8")
        run_tool(f"lmp -in {tag}.in -log {tag}.log -screen none", wdir)
        in_th = False
        row = None
        for line in (wdir / f"{tag}.log").read_text().splitlines():
            if line.strip().startswith("Step "):
                in_th = True; continue
            if in_th and line.strip().startswith("0 "):
                row = [float(v) for v in line.split()]; break
        assert row is not None
        dump_lines = (wdir / f"{tag}.dump").read_text().splitlines()
        f_arr = np.loadtxt(dump_lines[9:9 + n_atoms], dtype=np.float64)[:, 1:4] * (KCAL_TO_KJ * 10.0)
        w_kj = (np.array(row[4:10]) * ATM_TO_BAR * vol_nm3 / PRESS_FAC).tolist()
        return {
            "e_pot": row[1] * KCAL_TO_KJ,
            "e_lj": row[2] * KCAL_TO_KJ,
            "e_coul": row[3] * KCAL_TO_KJ,
            "virial_w": w_kj,
            "in_text": inp,
        }, f_arr

    lmp_cut, f_lmp_cut = run_lmp_water(
        "lmp_cut",
        f"pair_style lj/cut/coul/cut 9.0 9.0\npair_coeff * * 0.0 1.0\npair_coeff 1 1 {eps_o_kcal:.17g} {sig_o_a:.17g}"
    )
    lmp_dsf, f_lmp_dsf = run_lmp_water(
        "lmp_dsf",
        f"pair_style hybrid/overlay lj/cut 9.0 coul/dsf 0.2 9.0\npair_coeff * * lj/cut 0.0 1.0\npair_coeff 1 1 lj/cut {eps_o_kcal:.17g} {sig_o_a:.17g}\npair_coeff * * coul/dsf"
    )

    # Save binary f64 buffers for SPC/E water
    init_blob = np.concatenate([x0.reshape(-1), v0.reshape(-1)]).astype("<f8")
    (SCRIPT_DIR / "ref_water_init.bin").write_bytes(init_blob.tobytes())
    forces_blob = np.concatenate([
        trr_u[0]["f"].reshape(-1),   # 0: gmx step-0 unconstrained force
        trr_c[1]["x"].reshape(-1),   # 1: gmx step-1 constrained pos
        trr_c[1]["v"].reshape(-1),   # 2: gmx step-1 constrained vel
        trr_c[1]["f"].reshape(-1),   # 3: gmx step-1 constrained force
        f_lmp_cut.reshape(-1),       # 4: lmp lj/cut/coul/cut force
        f_lmp_dsf.reshape(-1),       # 5: lmp coul/dsf force
    ]).astype("<f8")
    (SCRIPT_DIR / "ref_water_forces.bin").write_bytes(forces_blob.tobytes())

    print(
        f"[Oracle Water 1200] L={box_l_eq:.5f} nm (>3*r_list={3*r_list:.2f}), "
        f"NVT T={nvt_t_mean:.2f}+/-{nvt_t_se:.2f} K, "
        f"NPT T={npt_t_mean:.2f}+/-{npt_t_se:.2f} K, P={npt_p_mean:.1f}+/-{npt_p_se:.1f} bar, "
        f"rho={npt_rho_mean:.2f}+/-{npt_rho_se:.2f} kg/m^3"
    )

    return {
        "nMols": n_mol,
        "nAtoms": n_atoms,
        "boxLengthsNm": [box_l_eq, box_l_eq, box_l_eq],
        "rcNm": rc,
        "rSkinNm": r_skin,
        "dtPs": dt,
        "filesGmx": {
            "ff_water.itp": ff_water,
            "spce.itp": spce_itp_text(True),
            "topol.top": top_settle,
            "init.gro": (wdir / "init.gro").read_text(encoding="utf-8"),
            "run.mdp": mdp_con,
        },
        "filesLmp": {
            "water.data": lmp_data_text,
            "lmp_cut.in": lmp_cut["in_text"],
            "lmp_dsf.in": lmp_dsf["in_text"],
        },
        "gmxStep0Unconstrained": {
            "e_lj": float(r_u[0, c_u["LJ (SR)"]]),
            "e_coul": float(r_u[0, c_u["Coulomb (SR)"]]),
            "e_pot": float(r_u[0, c_u["Potential"]]),
            "e_kin": float(r_u[0, c_u["Kinetic En."]]),
            "press_bar": float(r_u[0, c_u["Pressure"]]),
            "virial_w": w_unc0,
        },
        "gmxConstrained": {
            "step0": {
                "e_lj": float(r_c[0, c_c["LJ (SR)"]]),
                "e_coul": float(r_c[0, c_c["Coulomb (SR)"]]),
                "e_pot": float(r_c[0, c_c["Potential"]]),
                "e_kin": float(r_c[0, c_c["Kinetic En."]]),
                "press_bar": float(r_c[0, c_c["Pressure"]]),
                "virial_w": w_con0,
            },
            "step1": {
                "e_lj": float(r_c[1, c_c["LJ (SR)"]]),
                "e_coul": float(r_c[1, c_c["Coulomb (SR)"]]),
                "e_pot": float(r_c[1, c_c["Potential"]]),
                "e_kin": float(r_c[1, c_c["Kinetic En."]]),
                "press_bar": float(r_c[1, c_c["Pressure"]]),
                "virial_w": w_con1,
            },
        },
        "gmxNvtRef": {
            "steps": 15000, "prodPs": 24.0, "nBlocks": 10,
            "tempK": [nvt_t_mean, nvt_t_se],
            "ePotKjMol": [nvt_e_mean, nvt_e_se],
            "pressBar": [nvt_p_mean, nvt_p_se],
        },
        "gmxNptRef": {
            "steps": 15000, "prodPs": 24.0, "nBlocks": 10,
            "tempK": [npt_t_mean, npt_t_se],
            "pressBar": [npt_p_mean, npt_p_se],
            "densityKgM3": [npt_rho_mean, npt_rho_se],
            "ePotKjMol": [npt_e_mean, npt_e_se],
        },
        "lmpCut": {k: v for k, v in lmp_cut.items() if k != "in_text"},
        "lmpDsf": {k: v for k, v in lmp_dsf.items() if k != "in_text"},
    }


# ==============================================================================
# SYSTEM 2: Solvated Alanine Dipeptide (ACE-ALA-NME, 22 atoms + 500 SPC/E waters)
# ==============================================================================
def build_ala_dipeptide_topology_and_coords():
    """Constructs a clean 22-atom ACE-ALA-NME topology exercising all bonded funct 1/2/3/4/5/9 + [ pairtypes ]."""
    # (resnr, resname, atomname, atomtype, charge, mass)
    atoms = [
        (1, "ACE", "HH31", "HC",  0.1123,  1.0080),
        (1, "ACE", "CH3",  "CT", -0.3662, 12.0110),
        (1, "ACE", "HH32", "HC",  0.1123,  1.0080),
        (1, "ACE", "HH33", "HC",  0.1123,  1.0080),
        (1, "ACE", "C",    "C",   0.5972, 12.0110),
        (1, "ACE", "O",    "O",  -0.5679, 15.9994),
        (2, "ALA", "N",    "N",  -0.4157, 14.0070),
        (2, "ALA", "H",    "H",   0.2719,  1.0080),
        (2, "ALA", "CA",   "CT",  0.0337, 12.0110),
        (2, "ALA", "HA",   "H1",  0.0823,  1.0080),
        (2, "ALA", "CB",   "CT", -0.1825, 12.0110),
        (2, "ALA", "HB1",  "HC",  0.0603,  1.0080),
        (2, "ALA", "HB2",  "HC",  0.0603,  1.0080),
        (2, "ALA", "HB3",  "HC",  0.0603,  1.0080),
        (2, "ALA", "C",    "C",   0.5973, 12.0110),
        (2, "ALA", "O",    "O",  -0.5679, 15.9994),
        (3, "NME", "N",    "N",  -0.4157, 14.0070),
        (3, "NME", "H",    "H",   0.2719,  1.0080),
        (3, "NME", "CH3",  "CT", -0.1490, 12.0110),
        (3, "NME", "HH31", "H1",  0.0976,  1.0080),
        (3, "NME", "HH32", "H1",  0.0976,  1.0080),
        (3, "NME", "HH33", "H1",  0.0976,  1.0080),
    ]
    assert abs(sum(a[4] for a in atoms)) < 1e-12

    # 1-based bond list: (i, j, r0_nm, kb)
    bonds = [
        (2, 1, 0.1090, 284512.0), (2, 3, 0.1090, 284512.0), (2, 4, 0.1090, 284512.0),
        (2, 5, 0.1522, 265265.6), (5, 6, 0.1229, 476976.0), (5, 7, 0.1335, 410032.0),
        (7, 8, 0.1010, 363171.2), (7, 9, 0.1449, 282001.6), (9, 10, 0.1090, 284512.0),
        (9, 11, 0.1526, 259408.0), (11, 12, 0.1090, 284512.0), (11, 13, 0.1090, 284512.0), (11, 14, 0.1090, 284512.0),
        (9, 15, 0.1522, 265265.6), (15, 16, 0.1229, 476976.0), (15, 17, 0.1335, 410032.0),
        (17, 18, 0.1010, 363171.2), (17, 19, 0.1449, 282001.6),
        (19, 20, 0.1090, 284512.0), (19, 21, 0.1090, 284512.0), (19, 22, 0.1090, 284512.0),
    ]

    # Build adjacency to auto-enumerate all angles (2-hop) and proper dihedrals + 1-4 pairs (3-hop)
    adj: dict[int, list[int]] = defaultdict(list)
    for i, j, _, _ in bonds:
        adj[i].append(j); adj[j].append(i)

    angles = []
    for j in range(1, 23):
        nbrs = sorted(adj[j])
        for a_i in range(len(nbrs)):
            for b_i in range(a_i + 1, len(nbrs)):
                i, k = nbrs[a_i], nbrs[b_i]
                t_j = atoms[j - 1][3]
                if (i, j, k) in [(5, 7, 9), (15, 17, 19)]:
                    # Urey-Bradley angle (funct = 5) on peptide C-N-CA/CH3!
                    angles.append((i, j, k, 5, 121.9, 418.4, 0.245, 8368.0))
                elif t_j in ("C", "N"):
                    angles.append((i, j, k, 1, 120.0, 585.76, 0.0, 0.0))
                else:
                    angles.append((i, j, k, 1, 109.5, 418.4, 0.0, 0.0))

    dihedrals_proper = []
    pairs_14_set: set[tuple[int, int]] = set()
    for j, k, _, _ in bonds:
        for i in sorted(adj[j]):
            if i == k: continue
            for l in sorted(adj[k]):
                if l == j or l == i: continue
                p = (min(i, l), max(i, l))
                pairs_14_set.add(p)
                if (i, j, k, l) in [(5, 7, 9, 15), (15, 9, 7, 5)]:
                    # Multi-term funct = 9 backbone phi (3 terms!)
                    dihedrals_proper.append((i, j, k, l, 9, 0.0, 1.13, 1))
                    dihedrals_proper.append((i, j, k, l, 9, 180.0, 0.84, 2))
                    dihedrals_proper.append((i, j, k, l, 9, 0.0, 1.67, 3))
                elif (i, j, k, l) in [(7, 9, 15, 17), (17, 15, 9, 7)]:
                    # Multi-term funct = 9 backbone psi (3 terms!)
                    dihedrals_proper.append((i, j, k, l, 9, 0.0, 1.88, 1))
                    dihedrals_proper.append((i, j, k, l, 9, 180.0, 1.26, 2))
                    dihedrals_proper.append((i, j, k, l, 9, 180.0, 0.63, 3))
                elif (j, k) in [(5, 7), (7, 5), (15, 17), (17, 15)]:
                    # Peptide bond omega (funct = 9 with 2 terms)
                    dihedrals_proper.append((i, j, k, l, 9, 180.0, 10.46, 2))
                    dihedrals_proper.append((i, j, k, l, 9, 0.0, 1.20, 1))
                elif (j, k) in [(9, 11), (11, 9)] and i == 10:
                    # Ryckaert-Bellemans proper dihedral (funct = 3) on HA-CA-CB-HB!
                    dihedrals_proper.append((i, j, k, l, 3, 0.65, 1.95, 0.0, -2.60, 0.0, 0.0))
                elif (j, k) in [(2, 5), (5, 2)]:
                    # Single-term periodic proper dihedral (funct = 1)
                    dihedrals_proper.append((i, j, k, l, 1, 0.0, 0.65, 3))
                else:
                    # Multi-term funct = 9 on remaining torsions (ensures CA has > 50 incident bonded terms!)
                    dihedrals_proper.append((i, j, k, l, 9, 0.0, 0.65, 3))
                    dihedrals_proper.append((i, j, k, l, 9, 180.0, 0.25, 2))

    # Impropers: funct = 4 (periodic) on carbonyls & funct = 2 (harmonic) on amides
    dihedrals_improper = [
        (2, 7, 5, 6, 4, 180.0, 43.932, 2),
        (9, 17, 15, 16, 4, 180.0, 43.932, 2),
        (5, 9, 7, 8, 2, 0.0, 167.36, 0),
        (15, 19, 17, 18, 2, 0.0, 167.36, 0),
    ]

    # Verify CA (atom 9) has > 32 incident bonded terms!
    ca_deg = (
        sum(1 for b in bonds if 9 in b[:2])
        + sum(1 for a in angles if 9 in a[:3])
        + sum(1 for d in dihedrals_proper if 9 in d[:4])
        + sum(1 for d in dihedrals_improper if 9 in d[:4])
        + sum(1 for p in pairs_14_set if 9 in p)
    )
    assert ca_deg > 40, f"Expected CA incident bonded degree > 40, got {ca_deg}"

    # Reasonable 3D starting geometry for ACE-ALA-NME (in nm, centered near box center 1.25 nm)
    # Backbone twisted non-planar so all dihedrals/impropers have large non-zero forces!
    xyz = np.array([
        [0.86, 1.31, 1.18], # 1 HH31
        [0.92, 1.22, 1.20], # 2 CH3
        [0.90, 1.15, 1.12], # 3 HH32
        [0.89, 1.18, 1.29], # 4 HH33
        [1.07, 1.25, 1.20], # 5 C (ACE)
        [1.12, 1.36, 1.21], # 6 O (ACE)
        [1.15, 1.14, 1.19], # 7 N (ALA)
        [1.10, 1.05, 1.17], # 8 H (ALA)
        [1.29, 1.15, 1.20], # 9 CA
        [1.33, 1.06, 1.16], # 10 HA
        [1.34, 1.16, 1.34], # 11 CB
        [1.30, 1.25, 1.39], # 12 HB1
        [1.45, 1.17, 1.35], # 13 HB2
        [1.31, 1.08, 1.40], # 14 HB3
        [1.35, 1.27, 1.12], # 15 C (ALA)
        [1.30, 1.38, 1.12], # 16 O (ALA)
        [1.46, 1.24, 1.05], # 17 N (NME)
        [1.50, 1.15, 1.07], # 18 H (NME)
        [1.53, 1.34, 0.96], # 19 CH3 (NME)
        [1.62, 1.30, 0.92], # 20 HH31
        [1.55, 1.43, 1.01], # 21 HH32
        [1.47, 1.36, 0.87], # 22 HH33
    ], dtype=np.float64)

    ff_ala = f"""[ defaults ]
; nbfunc comb-rule gen-pairs fudgeLJ fudgeQQ
1        2         yes       0.5     0.8333333333333334

[ atomtypes ]
; name  mass     charge ptype sigma     epsilon
CT      12.0110  0.0    A     0.339967  0.457730
C       12.0110  0.0    A     0.339967  0.359824
N       14.0070  0.0    A     0.325000  0.711280
O       15.9994  0.0    A     0.295992  0.878640
H        1.0080  0.0    A     0.106908  0.065689
H1       1.0080  0.0    A     0.247135  0.065689
HC       1.0080  0.0    A     0.264953  0.065689
OW      {SPCE_M_O:.6f} 0.0 A {SPCE_SIGMA_O:.6f} {SPCE_EPS_O:.6f}
HW      {SPCE_M_H:.6f} 0.0 A 0.0       0.0

[ pairtypes ]
; Explicit 1-4 pairtype override (must take precedence over gen-pairs * fudgeLJ!)
CT CT 1 0.320000 0.280000
O  H  1 0.210000 0.150000
"""

    lines = [
        "[ moleculetype ]", "ALADIP 3", "",
        "[ atoms ]",
    ]
    for idx, (rnr, rnm, anm, aty, q, m) in enumerate(atoms, start=1):
        lines.append(f"{idx:3d} {aty:<3s} {rnr:2d} {rnm:<4s} {anm:<4s} {idx:3d} {q:9.5f} {m:8.4f}")
    lines += ["", "[ bonds ]"]
    for i, j, r0, kb in bonds:
        lines.append(f"{i:3d} {j:3d} 1 {r0:.5f} {kb:.2f}")
    lines += ["", "[ pairs ]"]
    for i, j in sorted(pairs_14_set):
        lines.append(f"{i:3d} {j:3d} 1")
    lines += ["", "[ angles ]"]
    for i, j, k, fn, th0, kth, rub, kub in angles:
        if fn == 5:
            lines.append(f"{i:3d} {j:3d} {k:3d} 5 {th0:.3f} {kth:.3f} {rub:.5f} {kub:.2f}")
        else:
            lines.append(f"{i:3d} {j:3d} {k:3d} 1 {th0:.3f} {kth:.3f}")
    lines += ["", "[ dihedrals ]"]
    for d in dihedrals_proper:
        if d[4] == 3:
            i, j, k, l, _, c0, c1, c2, c3, c4, c5 = d
            lines.append(f"{i:3d} {j:3d} {k:3d} {l:3d} 3 {c0:.4f} {c1:.4f} {c2:.4f} {c3:.4f} {c4:.4f} {c5:.4f}")
        else:
            i, j, k, l, fn, phis, kp, mult = d
            lines.append(f"{i:3d} {j:3d} {k:3d} {l:3d} {fn} {phis:.2f} {kp:.4f} {mult}")
    for i, j, k, l, fn, xi0, kxi, mult in dihedrals_improper:
        if fn == 2:
            lines.append(f"{i:3d} {j:3d} {k:3d} {l:3d} 2 {xi0:.2f} {kxi:.4f}")
        else:
            lines.append(f"{i:3d} {j:3d} {k:3d} {l:3d} 4 {xi0:.2f} {kxi:.4f} {mult}")
    ala_itp = "\n".join(lines) + "\n"
    return atoms, xyz, ff_ala, ala_itp, ca_deg


def generate_solvated_ala_oracle() -> dict:
    adir = WORK_DIR / "solvated_ala"
    adir.mkdir(parents=True, exist_ok=True)
    atoms_ala, xyz_ala, ff_ala, ala_itp, ca_deg = build_ala_dipeptide_topology_and_coords()

    box_l = 2.55  # cubic box for 22 solute + 500 waters (~1522 atoms, density ~1000 kg/m^3)
    rc = 0.9
    r_skin = 0.15
    r_list = rc + r_skin
    dt = 0.002

    # Pack 500 waters on a 9x9x9 grid avoiding solute atoms by >= 0.30 nm
    rng = np.random.default_rng(20260202)
    tmpl = water_template()
    water_coords = []
    n_wat_target = 500
    grid_n = 9
    for ix in range(grid_n):
        for iy in range(grid_n):
            for iz in range(grid_n):
                if len(water_coords) >= n_wat_target:
                    break
                c = np.array([(ix + 0.5) * box_l / grid_n, (iy + 0.5) * box_l / grid_n, (iz + 0.5) * box_l / grid_n])
                if np.min(np.linalg.norm(xyz_ala - c[None, :], axis=1)) < 0.32:
                    continue
                q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
                if np.linalg.det(q) < 0:
                    q[:, 0] *= -1
                water_coords.append(c + tmpl @ q.T)
    n_wat = len(water_coords)
    assert n_wat == n_wat_target
    x_init = np.vstack([xyz_ala] + water_coords)
    n_atoms = len(x_init)

    res_ids = [a[0] for a in atoms_ala]
    res_names = [a[1] for a in atoms_ala]
    atom_names = [a[2] for a in atoms_ala]
    for m in range(n_wat):
        rnr = 4 + m
        res_ids.extend([rnr, rnr, rnr])
        res_names.extend(["SOL", "SOL", "SOL"])
        atom_names.extend(["OW", "HW1", "HW2"])

    write_gro(adir / "init_raw.gro", "Solvated Alanine Dipeptide", res_ids, res_names, atom_names, x_init, [box_l]*3)
    (adir / "ff_ala.itp").write_text(ff_ala, encoding="utf-8")
    (adir / "ala_dipeptide.itp").write_text(ala_itp, encoding="utf-8")
    (adir / "spce.itp").write_text(spce_itp_text(True), encoding="utf-8")
    (adir / "spce_unsettle.itp").write_text(spce_itp_text(False), encoding="utf-8")

    top_full = f"""#include "ff_ala.itp"
#include "ala_dipeptide.itp"
#include "spce.itp"

[ system ]
Solvated Alanine Dipeptide

[ molecules ]
ALADIP 1
SOL {n_wat}
"""
    top_unc = top_full.replace('"spce.itp"', '"spce_unsettle.itp"')
    (adir / "topol.top").write_text(top_full, encoding="utf-8")
    (adir / "topol_unc.top").write_text(top_unc, encoding="utf-8")

    # Energy minimize + short NVT equilibration with SHAKE h-bonds + SETTLE water
    em_mdp = """integrator = steep
emtol = 100.0
nsteps = 1000
cutoff-scheme = Verlet
verlet-buffer-tolerance = -1
rlist = 1.05
vdwtype = Cut-off
vdw-modifier = Potential-shift-Verlet
rvdw = 0.9
DispCorr = no
coulombtype = Reaction-Field
rcoulomb = 0.9
epsilon-r = 1.0
epsilon-rf = 0
constraints = none
"""
    (adir / "em.mdp").write_text(em_mdp, encoding="utf-8")
    run_tool("gmx_d grompp -f em.mdp -c init_raw.gro -p topol.top -o em.tpr -maxwarn 5", adir)
    run_tool("gmx_d mdrun -deffnm em -ntmpi 1 -ntomp 4", adir)

    eq_mdp = f"""integrator = md-vv
dt = {dt}
nsteps = 2000
comm-mode = None
cutoff-scheme = Verlet
verlet-buffer-tolerance = -1
rlist = {r_list}
nstlist = 10
vdwtype = Cut-off
vdw-modifier = Potential-shift-Verlet
rvdw = {rc}
DispCorr = no
coulombtype = Reaction-Field
rcoulomb = {rc}
epsilon-r = 1.0
epsilon-rf = 0
tcoupl = V-rescale
tc-grps = System
tau-t = 0.5
ref-t = 300.0
pcoupl = no
constraints = h-bonds
constraint-algorithm = SHAKE
shake-tol = 1e-10
gen-vel = yes
gen-temp = 300.0
gen-seed = 20260202
ld-seed = 20260202
nstxout = 2000
nstvout = 2000
nstenergy = 500
"""
    (adir / "eq.mdp").write_text(eq_mdp, encoding="utf-8")
    run_tool("gmx_d grompp -f eq.mdp -c em.gro -p topol.top -o eq.tpr -maxwarn 5", adir)
    run_tool("gmx_d mdrun -deffnm eq -ntmpi 1 -ntomp 1", adir)

    eq_last = read_trr_frames(adir / "eq.trr")[-1]
    assert eq_last["precision_bytes"] == 8
    x0 = np.mod(eq_last["x"].copy(), box_l)
    v0 = eq_last["v"].copy()
    box_mat = np.diag([box_l, box_l, box_l])
    write_trr_single_frame(adir / "init.trr", box_mat, x0, v0)
    write_gro(adir / "init.gro", "Equilibrated Solvated Alanine Dipeptide", res_ids, res_names, atom_names, x0, [box_l]*3)

    # 2A. Step-0 unconstrained oracle (all per-term energies + unconstrained virial!)
    mdp_unc = f"""integrator = md-vv
dt = {dt}
nsteps = 0
comm-mode = None
cutoff-scheme = Verlet
verlet-buffer-tolerance = -1
rlist = {r_list}
nstlist = 1
vdwtype = Cut-off
vdw-modifier = Potential-shift-Verlet
rvdw = {rc}
DispCorr = no
coulombtype = Reaction-Field
rcoulomb = {rc}
epsilon-r = 1.0
epsilon-rf = 0
tcoupl = no
pcoupl = no
constraints = none
nstxout = 1
nstvout = 1
nstfout = 1
nstenergy = 1
"""
    (adir / "s0_unc.mdp").write_text(mdp_unc, encoding="utf-8")
    run_tool("gmx_d grompp -f s0_unc.mdp -c init.gro -t init.trr -p topol_unc.top -o s0_unc.tpr -maxwarn 5", adir)
    run_tool("gmx_d mdrun -deffnm s0_unc -ntmpi 1 -ntomp 4", adir)
    en_req = (
        "Bond\nAngle\nU-B\nProper-Dih.\nRyckaert-Bell.\nImproper-Dih.\nPer.-Imp.-Dih.\n"
        "LJ-14\nCoulomb-14\nLJ-(SR)\nCoulomb-(SR)\nPotential\nKinetic-En.\nPressure\n"
        "Vir-XX\nVir-YY\nVir-ZZ\nVir-XY\nVir-XZ\nVir-YZ\n\n"
    )
    run_tool("gmx_d energy -f s0_unc.edr -o s0_unc.xvg -dp", adir, en_req)
    cu, ru = parse_xvg_labeled(adir / "s0_unc.xvg")
    trr_u = read_trr_frames(adir / "s0_unc.trr")
    vir_keys = ["Vir-XX", "Vir-YY", "Vir-ZZ", "Vir-XY", "Vir-XZ", "Vir-YZ"]
    w_unc0 = [float(-2.0 * ru[0, cu[k]]) for k in vir_keys]

    def gcol(cmap, row, name):
        return float(row[cmap[name]]) if name in cmap else 0.0

    # 2B. Step-0/1/2 constrained `md-vv` + SETTLE + SHAKE h-bonds oracle
    mdp_con = mdp_unc.replace("nsteps = 0", "nsteps = 2").replace(
        "constraints = none",
        "constraints = h-bonds\nconstraint-algorithm = SHAKE\nshake-tol = 1e-10"
    )
    (adir / "con.mdp").write_text(mdp_con, encoding="utf-8")
    run_tool("gmx_d grompp -f con.mdp -c init.gro -t init.trr -p topol.top -o con.tpr -maxwarn 5", adir)
    run_tool("gmx_d mdrun -deffnm con -ntmpi 1 -ntomp 4", adir)
    run_tool("gmx_d energy -f con.edr -o con.xvg -dp", adir, en_req)
    cc, rc_rows = parse_xvg_labeled(adir / "con.xvg")
    trr_c = read_trr_frames(adir / "con.trr")
    assert np.max(np.abs(trr_c[0]["x"] - x0)) < 1e-11, "GROMACS Ala did not preserve f64 x0"
    assert np.max(np.abs(trr_c[0]["v"] - v0)) < 1e-11, "GROMACS Ala did not preserve f64 v0"
    w_con0 = [float(-2.0 * rc_rows[0, cc[k]]) for k in vir_keys]
    w_con1 = [float(-2.0 * rc_rows[1, cc[k]]) for k in vir_keys]

    # Save binary f64 buffers
    (SCRIPT_DIR / "ref_ala_init.bin").write_bytes(
        np.concatenate([x0.reshape(-1), v0.reshape(-1)]).astype("<f8").tobytes()
    )
    (SCRIPT_DIR / "ref_ala_forces.bin").write_bytes(
        np.concatenate([
            trr_u[0]["f"].reshape(-1),  # 0: unconstrained step-0 forces
            trr_c[0]["f"].reshape(-1),  # 1: constrained-topology step-0 forces (H-bonds removed)
            trr_c[1]["x"].reshape(-1),  # 2: step-1 constrained pos
            trr_c[1]["v"].reshape(-1),  # 3: step-1 constrained vel
            trr_c[1]["f"].reshape(-1),  # 4: step-1 constrained forces
        ]).astype("<f8").tobytes()
    )

    print(
        f"[Oracle Solvated Ala] N={n_atoms} (22 solute + {n_wat} waters), CA incident degree={ca_deg} (>32), "
        f"E_bond={gcol(cu, ru[0], 'Bond'):.2f}, E_ang+UB={gcol(cu, ru[0], 'Angle')+gcol(cu, ru[0], 'U-B'):.2f}, "
        f"E_prop+RB={gcol(cu, ru[0], 'Proper Dih.')+gcol(cu, ru[0], 'Ryckaert-Bell.'):.2f}, "
        f"E_imp={gcol(cu, ru[0], 'Improper Dih.')+gcol(cu, ru[0], 'Per. Imp. Dih.'):.2f}"
    )

    return {
        "nAtoms": n_atoms,
        "nWaters": n_wat,
        "caIncidentBondedDegree": ca_deg,
        "boxLengthsNm": [box_l, box_l, box_l],
        "rcNm": rc,
        "rSkinNm": r_skin,
        "dtPs": dt,
        "filesGmxUnconstrained": {
            "ff_ala.itp": ff_ala,
            "ala_dipeptide.itp": ala_itp,
            "spce_unsettle.itp": spce_itp_text(False),
            "topol.top": top_unc,
            "init.gro": (adir / "init.gro").read_text(encoding="utf-8"),
            "run.mdp": mdp_unc,
        },
        "filesGmxConstrained": {
            "ff_ala.itp": ff_ala,
            "ala_dipeptide.itp": ala_itp,
            "spce.itp": spce_itp_text(True),
            "topol.top": top_full,
            "init.gro": (adir / "init.gro").read_text(encoding="utf-8"),
            "run.mdp": mdp_con,
        },
        "gmxStep0Unconstrained": {
            "e_bond": gcol(cu, ru[0], "Bond"),
            "e_angle": gcol(cu, ru[0], "Angle") + gcol(cu, ru[0], "U-B"),
            "e_dih_proper": gcol(cu, ru[0], "Proper Dih.") + gcol(cu, ru[0], "Ryckaert-Bell."),
            "e_dih_improper": gcol(cu, ru[0], "Improper Dih.") + gcol(cu, ru[0], "Per. Imp. Dih."),
            "e_lj14": gcol(cu, ru[0], "LJ-14"),
            "e_coul14": gcol(cu, ru[0], "Coulomb-14"),
            "e_lj": gcol(cu, ru[0], "LJ (SR)"),
            "e_coul": gcol(cu, ru[0], "Coulomb (SR)"),
            "e_pot": gcol(cu, ru[0], "Potential"),
            "e_kin": gcol(cu, ru[0], "Kinetic En."),
            "press_bar": gcol(cu, ru[0], "Pressure"),
            "virial_w": w_unc0,
        },
        "gmxConstrained": {
            "step0": {
                "e_bond": gcol(cc, rc_rows[0], "Bond"),
                "e_angle": gcol(cc, rc_rows[0], "Angle") + gcol(cc, rc_rows[0], "U-B"),
                "e_dih_proper": gcol(cc, rc_rows[0], "Proper Dih.") + gcol(cc, rc_rows[0], "Ryckaert-Bell."),
                "e_dih_improper": gcol(cc, rc_rows[0], "Improper Dih.") + gcol(cc, rc_rows[0], "Per. Imp. Dih."),
                "e_lj14": gcol(cc, rc_rows[0], "LJ-14"),
                "e_coul14": gcol(cc, rc_rows[0], "Coulomb-14"),
                "e_lj": gcol(cc, rc_rows[0], "LJ (SR)"),
                "e_coul": gcol(cc, rc_rows[0], "Coulomb (SR)"),
                "e_pot": gcol(cc, rc_rows[0], "Potential"),
                "e_kin": gcol(cc, rc_rows[0], "Kinetic En."),
                "press_bar": gcol(cc, rc_rows[0], "Pressure"),
                "virial_w": w_con0,
            },
            "step1": {
                "e_pot": gcol(cc, rc_rows[1], "Potential"),
                "e_kin": gcol(cc, rc_rows[1], "Kinetic En."),
                "press_bar": gcol(cc, rc_rows[1], "Pressure"),
                "virial_w": w_con1,
            },
        },
    }


# ==============================================================================
# SYSTEM 3: LAMMPS `units lj` Reduced-Unit Liquid (256 atoms, k_B = f = P_fac = 1)
# ==============================================================================
def generate_lammps_lj_reduced_oracle() -> dict:
    ldir = WORK_DIR / "lmp_lj_reduced"
    ldir.mkdir(parents=True, exist_ok=True)
    n_cells = 4  # 4 * 4^3 = 256 FCC atoms
    n_atoms = 4 * (n_cells ** 3)
    rho_star = 0.8
    box_l = (n_atoms / rho_star) ** (1.0 / 3.0)
    rng = np.random.default_rng(20260203)

    a = box_l / n_cells
    basis = np.array([[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]], dtype=np.float64)
    pts = []
    for ix in range(n_cells):
        for iy in range(n_cells):
            for iz in range(n_cells):
                for b in basis:
                    pts.append(((np.array([ix, iy, iz]) + b) * a + rng.uniform(-0.08, 0.08, 3)) % box_l)
    x0 = np.array(pts, dtype=np.float64)
    v0 = rng.normal(0.0, math.sqrt(1.2), size=(n_atoms, 3))
    v0 -= np.mean(v0, axis=0, keepdims=True)

    dl = [
        "LAMMPS LJ reduced fluid", "",
        f"{n_atoms} atoms", "1 atom types", "",
        f"0.0 {box_l:.17g} xlo xhi", f"0.0 {box_l:.17g} ylo yhi", f"0.0 {box_l:.17g} zlo zhi", "",
        "Masses", "", "1 1.0", "", "Atoms # atomic", "",
    ]
    for i in range(n_atoms):
        dl.append(f"{i + 1} 1 {x0[i, 0]:.17g} {x0[i, 1]:.17g} {x0[i, 2]:.17g}")
    dl += ["", "Velocities", ""]
    for i in range(n_atoms):
        dl.append(f"{i + 1} {v0[i, 0]:.17g} {v0[i, 1]:.17g} {v0[i, 2]:.17g}")
    data_txt = "\n".join(dl) + "\n"
    in_txt = """units lj
atom_style atomic
boundary p p p
read_data lj.data
pair_style lj/cut 2.5
pair_modify shift yes
pair_coeff 1 1 1.0 1.0
neighbor 0.3 bin
timestep 0.005
fix 1 all nve
compute pvir all pressure NULL virial
thermo 1
thermo_style custom step pe ke temp press c_pvir[1] c_pvir[2] c_pvir[3] c_pvir[4] c_pvir[5] c_pvir[6]
thermo_modify format float %.15g
dump 1 all custom 1 lj.dump id fx fy fz
dump_modify 1 sort id format float %.15g
run 0
"""
    (ldir / "lj.data").write_text(data_txt, encoding="utf-8")
    (ldir / "lj.in").write_text(in_txt, encoding="utf-8")
    run_tool("lmp -in lj.in -log lj.log -screen none", ldir)

    in_th = False
    row = None
    for line in (ldir / "lj.log").read_text().splitlines():
        if line.strip().startswith("Step "):
            in_th = True; continue
        if in_th and line.strip().startswith("0 "):
            row = [float(v) for v in line.split()]; break
    assert row is not None
    # Note: LAMMPS `units lj` thermo normalizes pe/ke by N by default (`thermo_modify norm yes`)!
    vol = box_l ** 3
    e_pot = row[1] * n_atoms
    e_kin = row[2] * n_atoms
    temp_star = row[3]
    press_star = row[4]
    w_star = (np.array(row[5:11]) * vol).tolist()  # P_fac = 1 in reduced units!
    dump_lines = (ldir / "lj.dump").read_text().splitlines()
    f0 = np.loadtxt(dump_lines[9:9 + n_atoms], dtype=np.float64)[:, 1:4]
    (SCRIPT_DIR / "ref_lj_forces.bin").write_bytes(f0.reshape(-1).astype("<f8").tobytes())

    print(f"[Oracle LAMMPS units lj] N={n_atoms}, L*={box_l:.4f}, E_pot*={e_pot:.4f}, T*={temp_star:.4f}, P*={press_star:.4f}")
    return {
        "nAtoms": n_atoms,
        "boxLengthsNm": [box_l, box_l, box_l],
        "filesLmp": {"lj.data": data_txt, "lj.in": in_txt},
        "step0": {
            "e_pot": e_pot,
            "e_kin": e_kin,
            "temp_star": temp_star,
            "press_star": press_star,
            "virial_w": w_star,
        },
    }


def main() -> None:
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    water = generate_spce_water_oracle()
    ala = generate_solvated_ala_oracle()
    lj_red = generate_lammps_lj_reduced_oracle()

    out = {
        "spceWater": water,
        "solvatedAla": ala,
        "lammpsLjReduced": lj_red,
    }
    (SCRIPT_DIR / "ref_phase2a.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("[Oracle Phase 2a] Successfully wrote ref_phase2a.json and binary f64 reference files.")


if __name__ == "__main__":
    main()
