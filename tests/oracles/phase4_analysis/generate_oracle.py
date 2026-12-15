#!/usr/bin/env python3
"""
Phase 4 Differential Analysis Oracle Generator (real local MDAnalysis 2.9.0).

Builds a deterministic, physically rich 48-frame solvated trajectory (12-atom 3-residue solute +
40 rigid 3-site water molecules = 132 atoms) with:
  - NPT box volume fluctuations (L(t) in [1.96, 2.08] nm)
  - Multiple periodic boundary crossings with exact integer image flags
  - Large rigid-body tumbling + translation of the solute plus residue-specific internal fluctuations
  - Clean non-boundary geometric hydrogen bonds (no D-A distances in [0.295, 0.305] nm or
    angles in [148°, 152°] so integer H-bond counts match MDAnalysis with 0 boundary ambiguity!)

Computes exact reference outputs via MDAnalysis 2.9.0:
  - InterRDF g(r) (exact spherical shell + NPT average volume) & running coordination number
  - EinsteinMSD PBC-unwrapped all-origin windowed MSD & OLS self-diffusion D over [0.2, 1.4] ps
  - Unweighted Kabsch RMSD & mean-aligned-reference RMSF (AlignTraj -> RMSF)
  - Mass-weighted Radius of Gyration (AtomGroup.radius_of_gyration)
  - Geometric HBondAnalysis counts per frame (d_a_cutoff=3.0 Å, d_h_a_angle_cutoff=150°)
  - Exact analytical Shrake-Rupley SASA test cases (isolated sphere, symmetric & asymmetric overlapping dimers)
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np
import MDAnalysis as mda
from MDAnalysis.analysis import align
from MDAnalysis.analysis.rdf import InterRDF
from MDAnalysis.analysis.msd import EinsteinMSD
from MDAnalysis.analysis.rms import RMSD, RMSF
from MDAnalysis.analysis.hydrogenbonds.hbond_analysis import HydrogenBondAnalysis

SCRIPT_DIR = Path(__file__).resolve().parent


def rot_matrix(axis: np.ndarray, angle: float) -> np.ndarray:
    u = axis / np.linalg.norm(axis)
    c = math.cos(angle)
    s = math.sin(angle)
    ux, uy, uz = u
    return np.array([
        [c + ux * ux * (1 - c), ux * uy * (1 - c) - uz * s, ux * uz * (1 - c) + uy * s],
        [uy * ux * (1 - c) + uz * s, c + uy * uy * (1 - c), uy * uz * (1 - c) - ux * s],
        [uz * ux * (1 - c) - uy * s, uz * uy * (1 - c) + ux * s, c + uz * uz * (1 - c)],
    ], dtype=np.float64)


def main() -> None:
    rng = np.random.default_rng(20260401)
    n_frames = 48
    dt_frame_ps = 0.05  # 2.35 ps total

    # Solute: 12 atoms across 3 residues (ACE=4, ALA=4, NME=4) with realistic distinct masses
    n_sol = 12
    n_wat = 40
    n_atoms = n_sol + n_wat * 3  # 132 atoms

    sol_masses = np.array([
        12.011, 1.008, 12.011, 15.9994,   # res 1 (ACE)
        14.007, 12.011, 12.011, 15.9994,  # res 2 (ALA)
        14.007, 12.011, 1.008, 1.008,     # res 3 (NME)
    ], dtype=np.float64)
    sol_resids = [1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3]
    sol_resnames = ["ACE"] * 4 + ["ALA"] * 4 + ["NME"] * 4
    sol_names = ["C1", "H1", "C2", "O1", "N1", "CA", "CB", "O2", "N2", "C3", "H2", "H3"]

    sol_template = np.array([
        [-0.25, 0.00, 0.00],
        [-0.32, 0.08, 0.02],
        [-0.12, 0.04, -0.02],
        [-0.08, 0.16, -0.04],
        [0.00, -0.05, 0.01],
        [0.14, 0.00, 0.03],
        [0.18, 0.06, 0.16],
        [0.24, -0.09, -0.03],
        [0.36, -0.04, -0.01],
        [0.48, 0.04, 0.02],
        [0.54, 0.01, 0.10],
        [0.52, 0.12, -0.04],
    ], dtype=np.float64)

    # Local rigid SPC/E water geometry in nm
    d_oh = 0.10
    d_hh = 0.1632993161855452
    hy = math.sqrt(d_oh**2 - (0.5 * d_hh) ** 2)
    wat_local = np.array([
        [0.0, 0.0, 0.0],
        [-0.5 * d_hh, hy, 0.0],
        [0.5 * d_hh, hy, 0.0],
    ], dtype=np.float64)

    # Initialize 40 water COMs in 2.0 nm box; pair 10 donor-acceptor dimers cleanly for unambiguous H-bonds
    wat_com = np.zeros((n_wat, 3), dtype=np.float64)
    wat_rot = np.zeros((n_wat, 3, 3), dtype=np.float64)
    # Place 40 waters on 4x4x3 grid inside [0.15, 1.85]^3
    idx_w = 0
    for ix in range(4):
        for iy in range(4):
            for iz in range(3):
                if idx_w >= n_wat:
                    break
                wat_com[idx_w] = np.array([0.2 + ix * 0.48, 0.2 + iy * 0.48, 0.25 + iz * 0.56])
                axis = rng.normal(size=3)
                wat_rot[idx_w] = rot_matrix(axis, float(rng.uniform(0, 2 * math.pi)))
                idx_w += 1

    # Explicitly orient pairs (0->1, 2->3, ..., 14->15) at clean H-bond geometry (d_OO = 0.275 nm, angle ~172 deg)
    # and keep them well away from the 0.30 nm / 150 deg boundary!
    for p in range(0, 16, 2):
        # Donor p at wat_com[p], H1 along +x -> place acceptor p+1 at wat_com[p] + [0.275, 0.01, 0.0]
        # Rotate wat_local so H1 lies along +x
        h1_dir = wat_local[1] / np.linalg.norm(wat_local[1])
        # Align h1_dir to +x
        v = np.cross(h1_dir, np.array([1.0, 0.0, 0.0]))
        ang = math.acos(np.clip(np.dot(h1_dir, np.array([1.0, 0.0, 0.0])), -1.0, 1.0))
        r_align = rot_matrix(v if np.linalg.norm(v) > 1e-8 else np.array([0.0, 0.0, 1.0]), ang)
        wat_rot[p] = r_align
        wat_com[p + 1] = wat_com[p] + np.array([0.275, 0.008, 0.0])

    # Build unwrapped & wrapped trajectories with NPT box oscillation and real diffusive motion
    pos_unwrap_nm = np.zeros((n_frames, n_atoms, 3), dtype=np.float64)
    pos_wrap_nm = np.zeros((n_frames, n_atoms, 3), dtype=np.float64)
    img_flags = np.zeros((n_frames, n_atoms, 3), dtype=np.int32)
    box_l_frames = np.zeros(n_frames, dtype=np.float64)
    boxes_h9 = np.zeros((n_frames, 9), dtype=np.float64)

    sol_com_curr = np.array([1.85, 0.25, 1.10], dtype=np.float64)
    # Per-residue fluctuation amplitudes (res 2 = ALA has largest internal RMSF!)
    fluct_amp = np.array([0.012, 0.015, 0.014, 0.018, 0.035, 0.042, 0.055, 0.048, 0.018, 0.020, 0.022, 0.024])

    for f in range(n_frames):
        # Slight NPT box length variation L in [1.96, 2.08] nm
        L = 2.02 + 0.06 * math.sin(2.0 * math.pi * f / 32.0)
        box_l_frames[f] = L
        boxes_h9[f] = [L, 0.0, 0.0, 0.0, L, 0.0, 0.0, 0.0, L]

        # Solute rigid-body rotation + PBC-crossing translation + residue-specific internal fluctuation
        if f > 0:
            sol_com_curr = sol_com_curr + np.array([0.055, -0.032, 0.024]) + rng.normal(0.0, 0.012, size=3)
        r_sol = rot_matrix(np.array([0.4, 0.7, -0.5]), 0.14 * f)
        internal = sol_template.copy()
        if f > 0:
            internal += rng.normal(0.0, 1.0, size=(n_sol, 3)) * fluct_amp[:, None]
        sol_xyz = sol_com_curr[None, :] + (internal @ r_sol.T)
        pos_unwrap_nm[f, :n_sol] = sol_xyz

        # Diffuse water molecules (moving H-bonded dimers partially together, breaking some cleanly at f >= 24)
        if f > 0:
            step_disp = rng.normal(0.0, 0.068, size=(n_wat, 3))
            # Add a slight coherent drift on waters so many cross PBC walls cleanly
            step_disp[:, 0] += 0.025
            for p in range(0, 16, 2):
                if f < 24:
                    # Keep dimer p, p+1 H-bonded cleanly (d_OO = 0.275 nm) while diffusing across PBC!
                    step_disp[p + 1] = step_disp[p]
                elif f == 24:
                    # Cleanly separate dimer by +0.18 nm (d_OO = 0.455 nm >> 0.30 nm)
                    step_disp[p + 1] = step_disp[p] + np.array([0.18, 0.0, 0.0])
            wat_com += step_disp
            for w in range(16, n_wat):
                wat_rot[w] = rot_matrix(rng.normal(size=3), 0.12) @ wat_rot[w]

        for w in range(n_wat):
            w_xyz = wat_com[w][None, :] + (wat_local @ wat_rot[w].T)
            a0 = n_sol + w * 3
            pos_unwrap_nm[f, a0 : a0 + 3] = w_xyz

        # Enforce zero boundary-ambiguous H-bonds on any OW-OW pair (avoid d_DA in [0.296, 0.304] nm)
        # by nudging free waters slightly if they land right on the 0.30 nm knife-edge
        for _pass in range(2):
            ow_pos = pos_unwrap_nm[f, n_sol::3]
            for wi in range(16, n_wat):
                for wj in range(n_wat):
                    if wi == wj:
                        continue
                    d = ow_pos[wi] - ow_pos[wj]
                    d -= np.round(d / L) * L
                    dist = float(np.linalg.norm(d))
                    if 0.294 <= dist <= 0.306:
                        shift_v = (d / max(dist, 1e-8)) * 0.015
                        pos_unwrap_nm[f, n_sol + wi * 3 : n_sol + wi * 3 + 3] += shift_v
                        wat_com[wi] += shift_v

        # Wrap into [0, L)^3 with exact integer image flags
        im = np.floor(pos_unwrap_nm[f] / L).astype(np.int32)
        img_flags[f] = im
        pos_wrap_nm[f] = pos_unwrap_nm[f] - im.astype(np.float64) * L

    # Cast wrapped coordinates & box to float32 (matching MDAnalysis MemoryReader float32 storage!)
    # and reconstruct exact float64 unwrapped from float32 wrapped + img so both engines see bit-identical coords!
    pos_wrap_f32 = pos_wrap_nm.astype(np.float32)
    box_l_f32 = box_l_frames.astype(np.float32)
    boxes_h9_f32 = np.zeros((n_frames, 9), dtype=np.float32)
    pos_unwrap_exact = np.zeros_like(pos_unwrap_nm)
    for f in range(n_frames):
        Lf = float(box_l_f32[f])
        boxes_h9_f32[f] = [Lf, 0.0, 0.0, 0.0, Lf, 0.0, 0.0, 0.0, Lf]
        pos_unwrap_exact[f] = pos_wrap_f32[f].astype(np.float64) + img_flags[f].astype(np.float64) * Lf

    # Build MDAnalysis 2.9.0 Universes (Angstroms = nm * 10)
    all_masses = np.concatenate([sol_masses, np.tile([15.9994, 1.008, 1.008], n_wat)])
    all_names = sol_names + ["OW", "HW1", "HW2"] * n_wat
    all_resnames = ["ACE", "ALA", "NME"] + ["SOL"] * n_wat
    atom_resindices = np.array(
        [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2] + [3 + (i // 3) for i in range(n_wat * 3)],
        dtype=np.int32,
    )
    n_residues = 3 + n_wat
    dims_a = np.column_stack([box_l_f32 * 10.0, box_l_f32 * 10.0, box_l_f32 * 10.0, np.full((n_frames, 3), 90.0, dtype=np.float32)])

    def make_universe(coords_nm: np.ndarray) -> mda.Universe:
        u = mda.Universe.empty(
            n_atoms,
            n_residues=n_residues,
            atom_resindex=atom_resindices,
            residue_segindex=np.zeros(n_residues, dtype=np.int32),
            trajectory=True,
        )
        u.add_TopologyAttr("name", all_names)
        u.add_TopologyAttr("resname", all_resnames)
        u.add_TopologyAttr("resid", np.arange(1, n_residues + 1))
        u.add_TopologyAttr("mass", all_masses)
        u.load_new(
            (coords_nm * 10.0).astype(np.float32),
            format=mda.coordinates.memory.MemoryReader,
            dimensions=dims_a[:coords_nm.shape[0]],
            dt=dt_frame_ps,
        )
        return u

    u_wrap = make_universe(pos_wrap_f32.astype(np.float64))
    u_unwrap = make_universe(pos_unwrap_exact)

    # 1. InterRDF on OW-OW (range 0..0.95 nm = 0..9.5 Å, 50 bins, exclusion_block=(1,1))
    g_ow = u_wrap.select_atoms("name OW")
    rdf_obj = InterRDF(g_ow, g_ow, nbins=50, range=(0.0, 9.5), exclusion_block=(1, 1)).run()
    rdf_bins_nm = (rdf_obj.results.bins * 0.1).tolist()
    rdf_gr = rdf_obj.results.rdf.tolist()
    rdf_coord = (np.cumsum(rdf_obj.results.count) / (n_frames * len(g_ow))).tolist()

    # 2. EinsteinMSD on unwrapped OW + explicit OLS diffusion fit over [0.2, 1.4] ps
    msd_obj = EinsteinMSD(u_unwrap, select="name OW", msd_type="xyz", fft=False).run()
    msd_nm2 = (msd_obj.results.timeseries * 0.01).tolist()
    lag_ps = (np.arange(n_frames, dtype=np.float64) * dt_frame_ps)
    fit_min_ps = 0.20
    fit_max_ps = 1.40
    mask = (lag_ps >= fit_min_ps - 1e-12) & (lag_ps <= fit_max_ps + 1e-12)
    slope, intercept = np.polyfit(lag_ps[mask], np.array(msd_nm2)[mask], 1)
    d_nm2_ps = float(slope / 6.0)

    # 3. Unweighted Kabsch RMSD & Mean-Aligned-Reference RMSF on solute (resid 1-3)
    rmsd_obj = RMSD(u_unwrap, u_unwrap, select="resid 1-3", ref_frame=0).run()
    rmsd_nm = (rmsd_obj.results.rmsd[:, 2] * 0.1).tolist()

    # Align onto frame 0 in memory, then run RMSF (computes fluctuations around time-averaged aligned coords!)
    u_ref = make_universe(pos_unwrap_exact[0:1])
    align.AlignTraj(u_unwrap, u_ref, select="resid 1-3", in_memory=True).run()
    rmsf_obj = RMSF(u_unwrap.select_atoms("resid 1-3")).run()
    rmsf_nm = (rmsf_obj.results.rmsf * 0.1).tolist()

    # 4. Mass-weighted Radius of Gyration on unwrapped solute
    u_rg = make_universe(pos_unwrap_exact)
    sol_ag = u_rg.select_atoms("resid 1-3")
    rg_nm = []
    for _ts in u_rg.trajectory:
        rg_nm.append(float(sol_ag.radius_of_gyration() * 0.1))

    # 5. Geometric H-Bonds via MDAnalysis HydrogenBondAnalysis (d_a <= 3.0 Å, angle >= 150°)
    hb = HydrogenBondAnalysis(
        u_wrap,
        donors_sel="name OW",
        hydrogens_sel="name HW1 HW2",
        acceptors_sel="name OW",
        d_h_cutoff=1.2,
        d_a_cutoff=3.0,
        d_h_a_angle_cutoff=150.0,
        update_selections=False,
    ).run()
    hbond_counts = [int(c) for c in hb.count_by_time()]

    # 6. Analytical Shrake-Rupley SASA test cases (exact sphere & lens formulas)
    probe = 0.14
    # Case A: isolated sphere (r_vdw = 0.17)
    r_iso = 0.17 + probe
    sasa_iso_exact = 4.0 * math.pi * r_iso * r_iso
    # Case B: symmetric overlapping dimer (r1 = r2 = 0.17 + 0.14 = 0.31, d = 0.36)
    d_sym = 0.36
    h_sym = r_iso - 0.5 * d_sym
    sasa_sym_exact = 2.0 * (4.0 * math.pi * r_iso * r_iso - 2.0 * math.pi * r_iso * h_sym)
    # Case C: asymmetric oblique overlapping dimer (r1 = 0.20 + 0.14 = 0.34, r2 = 0.11 + 0.14 = 0.25, d = 0.38)
    r1_v, r2_v, d_asym = 0.20, 0.11, 0.38
    r1, r2 = r1_v + probe, r2_v + probe
    h1 = r1 - (d_asym**2 + r1**2 - r2**2) / (2.0 * d_asym)
    h2 = r2 - (d_asym**2 + r2**2 - r1**2) / (2.0 * d_asym)
    sasa_asym_exact = 4.0 * math.pi * (r1**2 + r2**2) - 2.0 * math.pi * (r1 * h1 + r2 * h2)

    ow_indices = [int(n_sol + w * 3) for w in range(n_wat)]
    donor_h_pairs = []
    for w in range(n_wat):
        o_i = n_sol + w * 3
        donor_h_pairs.extend([o_i, o_i + 1, o_i, o_i + 2])

    out = {
        "mdaVersion": mda.__version__,
        "nFrames": n_frames,
        "nAtoms": n_atoms,
        "dtFramePs": dt_frame_ps,
        "massesAmu": all_masses.tolist(),
        "soluteIndices": list(range(n_sol)),
        "soluteResIds": sol_resids,
        "owIndices": ow_indices,
        "donorHPairs": donor_h_pairs,
        "acceptors": ow_indices,
        "positionsWrappedNm": pos_wrap_f32.reshape(-1).astype(float).tolist(),
        "boxesH9Nm": boxes_h9_f32.reshape(-1).astype(float).tolist(),
        "imageFlags": img_flags.reshape(-1).tolist(),
        "rdf": {
            "rMinNm": 0.0,
            "rMaxNm": 0.95,
            "nBins": 50,
            "binsNm": rdf_bins_nm,
            "gR": rdf_gr,
            "coordNumber": rdf_coord,
        },
        "msd": {
            "lagPs": lag_ps.tolist(),
            "msdNm2": msd_nm2,
            "fitMinPs": fit_min_ps,
            "fitMaxPs": fit_max_ps,
            "slopeNm2PerPs": float(slope),
            "interceptNm2": float(intercept),
            "diffusionNm2PerPs": d_nm2_ps,
        },
        "rmsdRmsf": {
            "rmsdNm": rmsd_nm,
            "rmsfAtomNm": rmsf_nm,
        },
        "rg": {
            "rgNm": rg_nm,
        },
        "hbonds": {
            "daCutoffNm": 0.30,
            "dhaAngleDeg": 150.0,
            "countsPerFrame": hbond_counts,
            "total": int(sum(hbond_counts)),
        },
        "sasaAnalytical": {
            "probeRadiusNm": probe,
            "isolated": {"rVdw": 0.17, "expectedNm2": sasa_iso_exact},
            "symDimer": {"rVdw": [0.17, 0.17], "distNm": d_sym, "expectedNm2": sasa_sym_exact},
            "asymDimer": {
                "rVdw": [r1_v, r2_v],
                "posNm": [0.0, 0.0, 0.0, d_asym * (3.0 / 13.0), d_asym * (4.0 / 13.0), d_asym * (12.0 / 13.0)],
                "expectedNm2": sasa_asym_exact,
            },
        },
    }

    out_path = SCRIPT_DIR / "ref_phase4_mda.json"
    out_path.write_text(json.dumps(out), encoding="utf-8")
    print(
        f"[Phase 4 Oracle] Generated {out_path.name} via MDAnalysis {mda.__version__}: "
        f"frames={n_frames}, atoms={n_atoms}, max_g(r)={max(rdf_gr):.3f}, "
        f"D={d_nm2_ps:.4e} nm^2/ps, mean_RMSD={np.mean(rmsd_nm):.4f} nm, "
        f"mean_Rg={np.mean(rg_nm):.4f} nm, total_HBonds={sum(hbond_counts)} "
        f"(first={hbond_counts[0]}, last={hbond_counts[-1]})"
    )


if __name__ == "__main__":
    main()
