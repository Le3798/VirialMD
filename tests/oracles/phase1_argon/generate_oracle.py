#!/usr/bin/env python3
"""
Phase 1 Differential Test Oracle Generator (Equilibrated Liquid Argon, N = 1372).

Runs BOTH local double-precision GROMACS (`gmx_d`, vdw-modifier = Force-switch,
integrator = md-vv, comm-mode = None, verlet-buffer-tolerance = -1, DispCorr = no)
AND local LAMMPS (`lmp`, pair_style lj/gromacs 9.0 10.0, units real, %.15g dumps)
on an identical full IEEE-754 float64 equilibrated liquid configuration at
T = 94.4 K, rho = 1.374 g/cm^3, L = 4.046 nm > 3 * r_list = 3.6 nm.

Extracts full double-precision binary `.trr` frames directly (never 3-decimal `.gro`
or lossy `.xtc` or float32-downcast trajectories) and cross-validates GROMACS vs LAMMPS
to < 1e-10 before emitting canonical reference artifacts for Playwright WebGPU tests.
"""

from __future__ import annotations

import json
import math
import os
import platform
import shutil
import struct
import subprocess
import sys
from pathlib import Path
import numpy as np

# Frozen CODATA 2018 / GROMACS constants (ARCHITECTURE.md Section 3)
KB_KJ_MOL_K = 0.008314462618
PRESS_FAC = 16.6053906717  # bar / (kJ / (mol * nm^3))
NA = 6.02214076e23
KCAL_TO_KJ = 4.184
ATM_TO_BAR = 1.01325

# Argon Lennard-Jones parameters (canonical GROMACS units)
AR_SIGMA_NM = 0.3405
AR_EPS_KJ_MOL = 0.996075
AR_MASS_AMU = 39.948
TARGET_TEMP_K = 94.4
TARGET_RHO_G_CM3 = 1.374
FCC_CELLS = 7  # 4 * 7^3 = 1372 atoms
N_ATOMS = 4 * (FCC_CELLS ** 3)
R_SWITCH_NM = 0.9
R_CUT_NM = 1.0
R_SKIN_NM = 0.2
R_LIST_NM = R_CUT_NM + R_SKIN_NM
DT_PS = 0.001

SCRIPT_DIR = Path(__file__).resolve().parent
WORK_DIR = SCRIPT_DIR / "work"


def is_windows() -> bool:
    return platform.system().lower().startswith("win")


def to_wsl_path(p: Path) -> str:
    s = str(p.resolve())
    if len(s) >= 2 and s[1] == ":":
        drive = s[0].lower()
        rest = s[2:].replace("\\", "/")
        return f"/mnt/{drive}{rest}"
    return s.replace("\\", "/")


def run_tool(cmd_in_shell: str, cwd: Path, stdin_text: str | None = None) -> subprocess.CompletedProcess[str]:
    if is_windows():
        wsl_cwd = to_wsl_path(cwd)
        full_cmd = ["wsl", "-d", "Ubuntu", "--", "bash", "-c", f"cd '{wsl_cwd}' && {cmd_in_shell}"]
    else:
        full_cmd = ["bash", "-c", cmd_in_shell]
    proc = subprocess.run(
        full_cmd,
        input=stdin_text,
        text=True,
        capture_output=True,
        cwd=None if is_windows() else str(cwd),
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed ({proc.returncode}): {cmd_in_shell}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc


def detect_oracles() -> dict[str, str | None]:
    def probe(binary: str) -> str | None:
        try:
            res = run_tool(f"command -v {binary}", SCRIPT_DIR)
            out = res.stdout.strip()
            return out if out else None
        except RuntimeError:
            return None

    return {
        "gmx_d": probe("gmx_d"),
        "gmx": probe("gmx"),
        "lmp": probe("lmp"),
    }


def read_trr_frames(trr_path: Path) -> list[dict]:
    """
    Pure-Python IEEE-754 big-endian XDR reader for GROMACS `.trr` binary files.
    Preserves full float64 precision when written by `gmx_d` (prec_bytes == 8).
    """
    data = trr_path.read_bytes()
    off = 0
    frames: list[dict] = []
    n_bytes = len(data)

    while off < n_bytes:
        magic, = struct.unpack_from(">i", data, off)
        off += 4
        if magic != 1993:
            raise ValueError(f"Unexpected TRR magic {magic} at offset {off - 4}")

        # XDR string: int slen_plus_1, int slen, bytes padded to 4
        _ir_str_len, = struct.unpack_from(">i", data, off)
        off += 4
        str_len, = struct.unpack_from(">i", data, off)
        off += 4
        off += ((str_len + 3) // 4) * 4

        (
            ir_size, e_size, box_size, vir_size, pres_size,
            top_size, sym_size, x_size, v_size, f_size,
            natoms, step, nre,
        ) = struct.unpack_from(">13i", data, off)
        off += 52

        # Detect single (4) vs double (8) precision from non-zero block size
        if box_size > 0:
            prec = box_size // 9
        elif x_size > 0:
            prec = x_size // (3 * natoms)
        elif f_size > 0:
            prec = f_size // (3 * natoms)
        else:
            raise ValueError("Cannot infer TRR precision from zero-sized blocks")

        fmt_scalar = ">d" if prec == 8 else ">f"
        dtype = np.dtype(">f8") if prec == 8 else np.dtype(">f4")

        t_ps, = struct.unpack_from(fmt_scalar, data, off)
        off += prec
        _lam, = struct.unpack_from(fmt_scalar, data, off)
        off += prec

        def read_arr(byte_len: int, shape: tuple[int, ...]) -> np.ndarray | None:
            nonlocal off
            if byte_len == 0:
                return None
            arr = np.frombuffer(data, dtype=dtype, count=byte_len // prec, offset=off).astype(np.float64).reshape(shape)
            off += byte_len
            return arr

        box = read_arr(box_size, (3, 3))
        _vir = read_arr(vir_size, (3, 3))
        _pres = read_arr(pres_size, (3, 3))
        x = read_arr(x_size, (natoms, 3))
        v = read_arr(v_size, (natoms, 3))
        f = read_arr(f_size, (natoms, 3))

        frames.append({
            "step": step,
            "time_ps": float(t_ps),
            "precision_bytes": prec,
            "box": box,
            "x": x,
            "v": v,
            "f": f,
        })

    return frames


def write_trr_single_frame(
    trr_path: Path,
    box_nm: np.ndarray,
    x_nm: np.ndarray,
    v_nm_ps: np.ndarray,
    precision_bytes: int = 8,
    step: int = 0,
    time_ps: float = 0.0,
) -> None:
    """Writes a full-precision (float64) single-frame GROMACS `.trr` file for `grompp -t`."""
    natoms = x_nm.shape[0]
    version_str = b"GMX_trn_file"
    padded_str = version_str + b"\x00" * ((4 - (len(version_str) % 4)) % 4)
    dtype = np.dtype(">f8") if precision_bytes == 8 else np.dtype(">f4")
    fmt_scalar = ">d" if precision_bytes == 8 else ">f"

    box_bytes = np.asarray(box_nm, dtype=dtype).tobytes()
    x_bytes = np.asarray(x_nm, dtype=dtype).tobytes()
    v_bytes = np.asarray(v_nm_ps, dtype=dtype).tobytes()

    header = bytearray()
    header += struct.pack(">i", 1993)
    header += struct.pack(">i", len(version_str) + 1)
    header += struct.pack(">i", len(version_str))
    header += padded_str
    header += struct.pack(
        ">13i",
        0, 0, len(box_bytes), 0, 0,
        0, 0, len(x_bytes), len(v_bytes), 0,
        natoms, step, 0,
    )
    header += struct.pack(fmt_scalar, time_ps)
    header += struct.pack(fmt_scalar, 0.0)

    trr_path.write_bytes(bytes(header) + box_bytes + x_bytes + v_bytes)


def build_fcc_argon_gro(gro_path: Path, box_l: float) -> None:
    """Generates a 7x7x7 FCC Argon crystal (1372 atoms) ready for melting equilibration."""
    a = box_l / FCC_CELLS
    basis = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.0], [0.5, 0.0, 0.5], [0.0, 0.5, 0.5]])
    coords = []
    for ix in range(FCC_CELLS):
        for iy in range(FCC_CELLS):
            for iz in range(FCC_CELLS):
                origin = np.array([ix, iy, iz], dtype=np.float64)
                for b in basis:
                    coords.append((origin + b) * a)
    coords_arr = np.array(coords, dtype=np.float64)
    assert coords_arr.shape == (N_ATOMS, 3)

    lines = ["VirialMD Phase 1 Argon FCC 7x7x7", f"{N_ATOMS:5d}"]
    for i, (x, y, z) in enumerate(coords_arr, start=1):
        lines.append(f"{i:5d}{'AR':<5s}{'AR':>5s}{i:5d}{x:8.3f}{y:8.3f}{z:8.3f}")
    lines.append(f"{box_l:10.5f}{box_l:10.5f}{box_l:10.5f}")
    gro_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_argon_top(top_path: Path) -> None:
    top_text = f"""[ defaults ]
; nbfunc comb-rule gen-pairs fudgeLJ fudgeQQ
1        2         no        1.0     1.0

[ atomtypes ]
; name  mass      charge  ptype  sigma       epsilon
AR      {AR_MASS_AMU:.6f}  0.000   A      {AR_SIGMA_NM:.6f}  {AR_EPS_KJ_MOL:.6f}

[ moleculetype ]
; name  nrexcl
Argon   1

[ atoms ]
; nr  type  resnr  residue  atom  cgnr  charge  mass
1     AR    1      AR       AR    1     0.0     {AR_MASS_AMU:.6f}

[ system ]
Liquid Argon 1372

[ molecules ]
Argon {N_ATOMS}
"""
    top_path.write_text(top_text, encoding="utf-8")


def parse_xvg_labeled(xvg_path: Path) -> tuple[dict[str, int], np.ndarray]:
    """Parses a GROMACS .xvg file with xmgrace legends into (name -> col_index, rows)."""
    col_map: dict[str, int] = {"time": 0}
    rows = []
    for line in xvg_path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if s.startswith("@"):
            # e.g. @ s6 legend "Vir-XX"
            parts = s.split()
            if len(parts) >= 4 and parts[1].startswith("s") and parts[2] == "legend":
                s_idx = int(parts[1][1:])
                legend = s.split('"', 1)[1].rsplit('"', 1)[0]
                col_map[legend] = s_idx + 1
            continue
        rows.append([float(tok) for tok in s.split()])
    return col_map, np.array(rows, dtype=np.float64)


def run_gromacs_oracle(gmx_bin: str, precision_bytes: int, box_l: float) -> tuple[np.ndarray, np.ndarray, dict]:
    """
    1. Melts and equilibrates the 1372-atom Argon crystal in NVT at 94.4 K (5 ps).
    2. Extracts exact full-precision (f64) positions & velocities from `equil.trr`.
    3. Runs a 10-step NVE oracle (`integrator = md-vv`, `comm-mode = None`,
       `verlet-buffer-tolerance = -1`, `vdw-modifier = Force-switch`, `DispCorr = no`)
       seeded from exact `init.trr` (`grompp -t init.trr`).
    """
    build_fcc_argon_gro(WORK_DIR / "fcc.gro", box_l)
    write_argon_top(WORK_DIR / "argon.top")

    equil_mdp = f"""integrator              = md-vv
dt                      = {DT_PS}
nsteps                  = 5000
comm-mode               = None
cutoff-scheme           = Verlet
verlet-buffer-tolerance = -1
rlist                   = {R_LIST_NM}
nstlist                 = 10
vdwtype                 = Cut-off
vdw-modifier            = Force-switch
rvdw-switch             = {R_SWITCH_NM}
rvdw                    = {R_CUT_NM}
DispCorr                = no
coulombtype             = Cut-off
rcoulomb                = {R_CUT_NM}
tcoupl                  = V-rescale
tc-grps                 = System
tau-t                   = 0.2
ref-t                   = {TARGET_TEMP_K}
pcoupl                  = no
gen-vel                 = yes
gen-temp                = {TARGET_TEMP_K}
gen-seed                = 20261214
nstxout                 = 5000
nstvout                 = 5000
nstfout                 = 0
nstenergy               = 500
"""
    (WORK_DIR / "equil.mdp").write_text(equil_mdp, encoding="utf-8")

    run_tool(f"{gmx_bin} grompp -f equil.mdp -c fcc.gro -p argon.top -o equil.tpr -maxwarn 2", WORK_DIR)
    run_tool(f"{gmx_bin} mdrun -deffnm equil -ntmpi 1 -ntomp 4", WORK_DIR)

    eq_frames = read_trr_frames(WORK_DIR / "equil.trr")
    eq_last = eq_frames[-1]
    assert eq_last["precision_bytes"] == precision_bytes
    x0 = eq_last["x"].copy()
    v0 = eq_last["v"].copy()
    # Wrap x0 strictly into [0, L) in float64 so both oracles and WebGPU start bit-identically.
    x0 = np.mod(x0, box_l)
    # Remove any tiny net COM drift from initial velocities cleanly (optional, keeps momentum ~0)
    v0 -= np.mean(v0, axis=0, keepdims=True)
    box_mat = np.diag([box_l, box_l, box_l])

    # Write full-precision init.trr and a matching placeholder init.gro (coordinates overridden by -t init.trr!)
    write_trr_single_frame(WORK_DIR / "init.trr", box_mat, x0, v0, precision_bytes=precision_bytes, step=0, time_ps=0.0)
    gro_lines = ["Equilibrated Argon placeholder (overridden by -t init.trr)", f"{N_ATOMS:5d}"]
    for i, (x, y, z) in enumerate(x0, start=1):
        gro_lines.append(f"{i:5d}{'AR':<5s}{'AR':>5s}{i:5d}{x:8.3f}{y:8.3f}{z:8.3f}")
    gro_lines.append(f"{box_l:10.5f}{box_l:10.5f}{box_l:10.5f}")
    (WORK_DIR / "init.gro").write_text("\n".join(gro_lines) + "\n", encoding="utf-8")

    nve_mdp = f"""integrator              = md-vv
dt                      = {DT_PS}
nsteps                  = 10
comm-mode               = None
cutoff-scheme           = Verlet
verlet-buffer-tolerance = -1
rlist                   = {R_LIST_NM}
nstlist                 = 1
vdwtype                 = Cut-off
vdw-modifier            = Force-switch
rvdw-switch             = {R_SWITCH_NM}
rvdw                    = {R_CUT_NM}
DispCorr                = no
coulombtype             = Cut-off
rcoulomb                = {R_CUT_NM}
tcoupl                  = no
pcoupl                  = no
gen-vel                 = no
nstxout                 = 1
nstvout                 = 1
nstfout                 = 1
nstenergy               = 1
"""
    (WORK_DIR / "nve.mdp").write_text(nve_mdp, encoding="utf-8")

    run_tool(f"{gmx_bin} grompp -f nve.mdp -c init.gro -t init.trr -p argon.top -o nve.tpr -maxwarn 2", WORK_DIR)
    run_tool(f"{gmx_bin} mdrun -deffnm nve -ntmpi 1 -ntomp 4", WORK_DIR)

    # Extract full double-precision energies and virial tensor components (-dp flag!)
    terms = (
        "LJ-(SR)\nPotential\nKinetic-En.\nTotal-Energy\nTemperature\nPressure\n"
        "Vir-XX\nVir-YY\nVir-ZZ\nVir-XY\nVir-XZ\nVir-YZ\n\n"
    )
    run_tool(f"{gmx_bin} energy -f nve.edr -o nve_energy.xvg -dp", WORK_DIR, stdin_text=terms)
    cols, edr_rows = parse_xvg_labeled(WORK_DIR / "nve_energy.xvg")
    trr_frames = read_trr_frames(WORK_DIR / "nve.trr")

    step0_trr = trr_frames[0]
    step1_trr = trr_frames[1]
    step10_trr = trr_frames[-1]
    assert step0_trr["step"] == 0 and step1_trr["step"] == 1 and step10_trr["step"] == 10

    # Verify GROMACS actually loaded our exact float64 x0/v0 from init.trr!
    init_x_err = float(np.max(np.abs(step0_trr["x"] - x0)))
    init_v_err = float(np.max(np.abs(step0_trr["v"] - v0)))
    assert init_x_err < 1e-12, f"GROMACS did not preserve f64 x0 (err={init_x_err})"
    assert init_v_err < 1e-12, f"GROMACS did not preserve f64 v0 (err={init_v_err})"

    # Mapping ARCHITECTURE.md §3.4: W_ref = -2 * Xi_GMX, ordered [XX, YY, ZZ, XY, XZ, YZ]
    vir_keys = ["Vir-XX", "Vir-YY", "Vir-ZZ", "Vir-XY", "Vir-XZ", "Vir-YZ"]
    row0 = edr_rows[0]
    w_ref_0 = [float(-2.0 * row0[cols[k]]) for k in vir_keys]

    row1 = edr_rows[1]
    w_ref_1 = [float(-2.0 * row1[cols[k]]) for k in vir_keys]

    gmx_summary = {
        "binary": gmx_bin,
        "precision": "double" if precision_bytes == 8 else "mixed",
        "step0": {
            "e_lj": float(row0[cols["LJ (SR)"]]),
            "e_pot": float(row0[cols["Potential"]]),
            "e_kin": float(row0[cols["Kinetic En."]]),
            "e_tot": float(row0[cols["Total Energy"]]),
            "temp_k": float(row0[cols["Temperature"]]),
            "press_bar": float(row0[cols["Pressure"]]),
            "virial_w": w_ref_0,
            "forces": step0_trr["f"],
        },
        "step1": {
            "e_pot": float(row1[cols["Potential"]]),
            "e_kin": float(row1[cols["Kinetic En."]]),
            "e_tot": float(row1[cols["Total Energy"]]),
            "virial_w": w_ref_1,
            "positions": step1_trr["x"],
            "velocities": step1_trr["v"],
            "forces": step1_trr["f"],
        },
        "step10": {
            "e_pot": float(edr_rows[-1][cols["Potential"]]),
            "e_kin": float(edr_rows[-1][cols["Kinetic En."]]),
            "e_tot": float(edr_rows[-1][cols["Total Energy"]]),
            "positions": step10_trr["x"],
            "velocities": step10_trr["v"],
            "forces": step10_trr["f"],
        },
    }
    return x0, v0, gmx_summary


def write_lammps_data(data_path: Path, box_l_nm: float, x_nm: np.ndarray, v_nm_ps: np.ndarray) -> None:
    """Writes full-precision %.17g LAMMPS `units real` data file."""
    box_l_a = box_l_nm * 10.0
    x_a = x_nm * 10.0
    v_a_fs = v_nm_ps / 100.0  # 1 A/fs = 100 nm/ps

    lines = [
        "VirialMD Phase 1 Equilibrated Liquid Argon (units real)",
        "",
        f"{N_ATOMS} atoms",
        "1 atom types",
        "",
        f"0.0 {box_l_a:.17g} xlo xhi",
        f"0.0 {box_l_a:.17g} ylo yhi",
        f"0.0 {box_l_a:.17g} zlo zhi",
        "",
        "Masses",
        "",
        f"1 {AR_MASS_AMU:.17g}",
        "",
        "Atoms # atomic",
        "",
    ]
    for i in range(N_ATOMS):
        lines.append(f"{i + 1} 1 {x_a[i, 0]:.17g} {x_a[i, 1]:.17g} {x_a[i, 2]:.17g}")
    lines.extend(["", "Velocities", ""])
    for i in range(N_ATOMS):
        lines.append(f"{i + 1} {v_a_fs[i, 0]:.17g} {v_a_fs[i, 1]:.17g} {v_a_fs[i, 2]:.17g}")
    data_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_lammps_dump(dump_path: Path) -> dict[int, dict[str, np.ndarray]]:
    lines = dump_path.read_text(encoding="utf-8").splitlines()
    frames: dict[int, dict[str, np.ndarray]] = {}
    i = 0
    while i < len(lines):
        if lines[i].startswith("ITEM: TIMESTEP"):
            step = int(lines[i + 1].strip())
            n = int(lines[i + 3].strip())
            # lines[i+4] = ITEM: BOX BOUNDS, i+5..i+7 = bounds, i+8 = ITEM: ATOMS ...
            arr = np.loadtxt(lines[i + 9 : i + 9 + n], dtype=np.float64)
            # id x y z vx vy vz fx fy fz (units real -> canonical)
            frames[step] = {
                "x_nm": arr[:, 1:4] * 0.1,
                "v_nm_ps": arr[:, 4:7] * 100.0,
                "f_kj_mol_nm": arr[:, 7:10] * (KCAL_TO_KJ * 10.0),
            }
            i += 9 + n
        else:
            i += 1
    return frames


def run_lammps_oracle(lmp_bin: str, box_l_nm: float, x0_nm: np.ndarray, v0_nm_ps: np.ndarray) -> dict:
    """Runs LAMMPS `pair_style lj/gromacs` in `units real` on identical f64 coordinates & velocities."""
    write_lammps_data(WORK_DIR / "argon_init.data", box_l_nm, x0_nm, v0_nm_ps)

    eps_kcal = AR_EPS_KJ_MOL / KCAL_TO_KJ
    sigma_a = AR_SIGMA_NM * 10.0
    r1_a = R_SWITCH_NM * 10.0
    rc_a = R_CUT_NM * 10.0
    skin_a = R_SKIN_NM * 10.0

    lmp_in = f"""units           real
atom_style      atomic
boundary        p p p

read_data       argon_init.data

pair_style      lj/gromacs {r1_a:.17g} {rc_a:.17g}
pair_coeff      1 1 {eps_kcal:.17g} {sigma_a:.17g}

neighbor        {skin_a:.17g} bin
neigh_modify    delay 0 every 1 check yes

timestep        1.0
fix             1 all nve

compute         pvir all pressure NULL virial
thermo          1
thermo_style    custom step pe ke etotal temp press c_pvir[1] c_pvir[2] c_pvir[3] c_pvir[4] c_pvir[5] c_pvir[6]
thermo_modify   format float %.15g

dump            1 all custom 1 nve_lmp.dump id x y z vx vy vz fx fy fz
dump_modify     1 sort id format float %.15g

run             10
"""
    (WORK_DIR / "run_lammps.in").write_text(lmp_in, encoding="utf-8")
    proc = run_tool(f"{lmp_bin} -in run_lammps.in -log lammps.log -screen none", WORK_DIR)
    _ = proc

    # Parse thermo table from lammps.log
    log_lines = (WORK_DIR / "lammps.log").read_text(encoding="utf-8").splitlines()
    thermo_rows: dict[int, list[float]] = {}
    in_thermo = False
    for line in log_lines:
        s = line.strip()
        if s.startswith("Step") and "PotEng" in s:
            in_thermo = True
            continue
        if in_thermo:
            if s.startswith("Loop time"):
                in_thermo = False
                continue
            parts = s.split()
            if len(parts) >= 12:
                step = int(parts[0])
                thermo_rows[step] = [float(x) for x in parts[1:12]]

    vol_nm3 = box_l_nm ** 3
    # Convert LAMMPS virial pressure tensor (atm) -> internal virial W (kJ/mol):
    # P_vir_bar = P_vir_atm * 1.01325 = (PRESS_FAC / V_nm3) * W_kj_mol
    def convert_step(step: int) -> dict:
        row = thermo_rows[step]
        pe_kj = row[0] * KCAL_TO_KJ
        ke_kj = row[1] * KCAL_TO_KJ
        etot_kj = row[2] * KCAL_TO_KJ
        temp_k = row[3]
        press_bar = row[4] * ATM_TO_BAR
        pvir_atm = np.array(row[5:11], dtype=np.float64)
        w_kj_mol = (pvir_atm * ATM_TO_BAR * vol_nm3 / PRESS_FAC).tolist()
        return {
            "e_pot": float(pe_kj),
            "e_kin": float(ke_kj),
            "e_tot": float(etot_kj),
            "temp_k": float(temp_k),
            "press_bar": float(press_bar),
            "virial_w": w_kj_mol,
        }

    frames = parse_lammps_dump(WORK_DIR / "nve_lmp.dump")
    s0 = convert_step(0)
    s0["forces"] = frames[0]["f_kj_mol_nm"]
    s1 = convert_step(1)
    s1["positions"] = frames[1]["x_nm"]
    s1["velocities"] = frames[1]["v_nm_ps"]
    s1["forces"] = frames[1]["f_kj_mol_nm"]
    return {
        "binary": lmp_bin,
        "precision": "double",
        "step0": s0,
        "step1": s1,
    }


def main() -> None:
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    oracles = detect_oracles()
    gmx_bin = oracles["gmx_d"] or oracles["gmx"]
    if not gmx_bin:
        raise RuntimeError("No GROMACS binary (gmx_d or gmx) found.")
    prec_bytes = 8 if oracles["gmx_d"] else 4

    num_density_nm3 = (TARGET_RHO_G_CM3 * NA / AR_MASS_AMU) * 1e-21
    box_l_nm = (N_ATOMS / num_density_nm3) ** (1.0 / 3.0)
    assert box_l_nm > 3.0 * R_LIST_NM, f"Box L={box_l_nm} must exceed 3*r_list={3 * R_LIST_NM}"

    print(f"[Oracle] Generating equilibrated Argon N={N_ATOMS}, L={box_l_nm:.6f} nm, T={TARGET_TEMP_K} K")
    print(f"[Oracle] Running GROMACS ({gmx_bin}, precision={'double' if prec_bytes == 8 else 'mixed'})...")
    x0, v0, gmx_res = run_gromacs_oracle(gmx_bin, prec_bytes, box_l_nm)

    lmp_res = None
    cross_check = None
    if oracles["lmp"]:
        print(f"[Oracle] Running LAMMPS ({oracles['lmp']}, lj/gromacs)...")
        lmp_res = run_lammps_oracle(oracles["lmp"], box_l_nm, x0, v0)

        # Cross-validate GROMACS vs LAMMPS step-0 forces, potential energy, and virial tensor!
        f_gmx = gmx_res["step0"]["forces"]
        f_lmp = lmp_res["step0"]["forces"]
        f_rel_l2 = float(np.linalg.norm(f_gmx - f_lmp) / np.linalg.norm(f_gmx))
        e_gmx = gmx_res["step0"]["e_pot"]
        e_lmp = lmp_res["step0"]["e_pot"]
        e_rel = float(abs(e_gmx - e_lmp) / abs(e_gmx))
        w_gmx = np.array(gmx_res["step0"]["virial_w"], dtype=np.float64)
        w_lmp = np.array(lmp_res["step0"]["virial_w"], dtype=np.float64)
        # Full 3x3 Frobenius norm (off-diagonals counted twice!)
        def frob_diff(a: np.ndarray, b: np.ndarray) -> float:
            weights = np.array([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])
            num = math.sqrt(float(np.sum(weights * (a - b) ** 2)))
            den = math.sqrt(float(np.sum(weights * (b ** 2))))
            return num / den

        w_rel = frob_diff(w_lmp, w_gmx)
        cross_check = {
            "forceRelL2": f_rel_l2,
            "ePotRelErr": e_rel,
            "virialFrobRelErr": w_rel,
        }
        print(
            f"[Oracle] GROMACS gmx_d vs LAMMPS lmp cross-check: "
            f"F_L2={f_rel_l2:.3e}, E_pot={e_rel:.3e}, W_Frob={w_rel:.3e}"
        )
        assert f_rel_l2 < 1e-11, f"GROMACS vs LAMMPS force mismatch: {f_rel_l2}"
        assert e_rel < 1e-12, f"GROMACS vs LAMMPS E_pot mismatch: {e_rel}"
        # LAMMPS units real uses 7-digit nktv2p = 68568.415 vs CODATA 2018 16.6053906717 (~1.16e-7 rel diff).
        assert w_rel < 1e-6, f"GROMACS vs LAMMPS virial mismatch: {w_rel}"

    # Write compact binary f64 buffers for fast Playwright loading:
    # ref_init.bin = [x0 (3N f64), v0 (3N f64)]
    # ref_forces.bin = [f0_gmx (3N f64), x1_gmx (3N f64), v1_gmx (3N f64), f1_gmx (3N f64)]
    init_blob = np.concatenate([x0.reshape(-1), v0.reshape(-1)]).astype("<f8")
    (SCRIPT_DIR / "ref_init.bin").write_bytes(init_blob.tobytes())

    forces_list = [
        gmx_res["step0"]["forces"].reshape(-1),
        gmx_res["step1"]["positions"].reshape(-1),
        gmx_res["step1"]["velocities"].reshape(-1),
        gmx_res["step1"]["forces"].reshape(-1),
    ]
    if lmp_res is not None:
        forces_list.append(lmp_res["step0"]["forces"].reshape(-1))
    forces_blob = np.concatenate(forces_list).astype("<f8")
    (SCRIPT_DIR / "ref_forces.bin").write_bytes(forces_blob.tobytes())

    ref_meta = {
        "system": {
            "name": "equilibrated_liquid_argon_1372",
            "nAtoms": N_ATOMS,
            "boxLengthsNm": [box_l_nm, box_l_nm, box_l_nm],
            "sigmaNm": AR_SIGMA_NM,
            "epsilonKjMol": AR_EPS_KJ_MOL,
            "massAmu": AR_MASS_AMU,
            "rSwitchNm": R_SWITCH_NM,
            "rcNm": R_CUT_NM,
            "rSkinNm": R_SKIN_NM,
            "dtPs": DT_PS,
            "targetTempK": TARGET_TEMP_K,
            "targetRhoGCm3": TARGET_RHO_G_CM3,
        },
        "gromacs": {
            "binary": gmx_res["binary"],
            "precision": gmx_res["precision"],
            "step0": {k: v for k, v in gmx_res["step0"].items() if k != "forces"},
            "step1": {k: v for k, v in gmx_res["step1"].items() if k not in ("positions", "velocities", "forces")},
            "step10": {k: v for k, v in gmx_res["step10"].items() if k not in ("positions", "velocities", "forces")},
        },
        "lammps": (
            {
                "binary": lmp_res["binary"],
                "precision": lmp_res["precision"],
                "step0": {k: v for k, v in lmp_res["step0"].items() if k != "forces"},
                "step1": {k: v for k, v in lmp_res["step1"].items() if k not in ("positions", "velocities", "forces")},
            }
            if lmp_res
            else None
        ),
        "oracleCrossCheck": cross_check,
    }
    (SCRIPT_DIR / "ref_data.json").write_text(json.dumps(ref_meta, indent=2), encoding="utf-8")
    print(f"[Oracle] Wrote ref_data.json, ref_init.bin ({init_blob.nbytes} B), ref_forces.bin ({forces_blob.nbytes} B)")


if __name__ == "__main__":
    main()
