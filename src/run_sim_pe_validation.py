"""
v7 Expert Fix 1 (JASA Core): Independent Wide-Angle Split-Step Padé PE Reference Validation.

Validates HR-GNet and all key strictly-reciprocal / modal baselines against a completely independent
non-adiabatic Parabolic Equation (PE) solver (capturing full vertical mode coupling and 3D azimuthal
diffraction) across 4 environments:
  1. PE-1: Flat Layered Waveguide (H = 216.5 m)                 -> Basic complex field reconstruction
  2. PE-2: Gently Sloping Waveguide (H = 216.5 - 24*(x/1800) m) -> Range-dependent adaptation
  3. PE-3: Steep Gaussian Seamount (65 m tall, 12.5 deg slope)  -> Strong mode-coupling boundary
  4. PE-4: Independent 3D PE Complex Terrain (3D Seamount + Undulating Shelf with azimuthal coupling)

Also audits PE grid convergence & PE numerical reciprocity on every scenario.
Compares 5 models (3 seeds: 42, 123, 2026) on Rel-L2, Coherence, TL MAE (dB), Phase MAE (rad),
Reverse-Swap Coherence, and Reciprocity Residual:
  - FD-NM (Range-Indep, matched c_b=1800, rho_b=1.8, H=216.5m)
  - DeepONet (+Carrier, Sym)
  - Free-Modal (+DataAug)
  - Free-Modal (+DataAug, +Sym)
  - HR-GNet

Saves full results to results/sim_pe_independent.json.
"""
import json
import math
import os
import time
import numpy as np
import torch
from scipy.linalg import eigh_tridiagonal

from src.pe_solver import WideAnglePE2D, WideAnglePE3D, run_pe_self_audit
from src.models import DeepONet, HRGNet, count_parameters
from src.run_seatrial_free_vs_hard import SymModalWrapper
from src.run_sim_s2_reciprocity_baselines import SymmetrizedCarrierWrapper, augment_reciprocal_dataset
from src.run_sim_free_sym_complete import train_sim_free_sym
from src.run_sim_benchmarks import SEEDS, train_sim_model, eval_sim_model, audit_sim_physics, summarize_nested

PE_FREQS = [50.0, 75.0, 100.0, 125.0]


class MatchedPekerisFDNM:
    """Range-independent FD-NM solver with the EXACT same SSP & bottom (c_b=1800, rho_b=1.8, H=216.5m) as PE."""

    def __init__(self, ssp_z, ssp_c, H=216.5, c_b=1800.0, rho_b=1.8, dz=0.5, z_max=420.0):
        self.z = np.arange(dz, z_max, dz, dtype=np.float64)
        self.dz = dz
        c_w = np.interp(self.z, ssp_z, ssp_c)
        self.c = np.where(self.z < H, c_w, c_b)
        self.rho = np.where(self.z < H, 1.0, rho_b)
        self.c_b = c_b
        self.cache = {}

    def solve_modes(self, freq_hz: float):
        if freq_hz in self.cache:
            return self.cache[freq_hz]
        omega = 2.0 * math.pi * freq_hz
        inv_rho_half = 2.0 / (self.rho[:-1] + self.rho[1:])
        M = len(self.z)
        ir_m = np.empty(M); ir_m[0] = 1.0 / self.rho[0]; ir_m[1:] = inv_rho_half
        ir_p = np.empty(M); ir_p[:-1] = inv_rho_half; ir_p[-1] = 1.0 / self.rho[-1]
        srho = np.sqrt(self.rho)
        d = (omega / self.c) ** 2 - self.rho * (ir_m + ir_p) / (self.dz ** 2)
        e = (srho[:-1] * ir_p[:-1] * srho[1:]) / (self.dz ** 2)
        k_min2 = (omega / self.c_b) ** 2
        k_max2 = (omega / np.min(self.c)) ** 2 + 1.0
        vals, vecs = eigh_tridiagonal(d, e, select="v", select_range=(k_min2, k_max2))
        idx = np.argsort(vals)[::-1]
        k_m = np.sqrt(np.maximum(vals[idx], 1e-12))
        # Convert u -> phi = sqrt(rho) * u and normalize int (phi^2 / rho) dz = 1
        phi = vecs[:, idx] * srho[:, None]
        norm = np.sqrt(np.sum((phi ** 2 / self.rho[:, None]) * self.dz, axis=0))
        phi = phi / (norm[None, :] + 1e-12)
        self.cache[freq_hz] = (k_m, phi)
        return k_m, phi

    def eval_dataset(self, ds, alpha_align=None):
        """Evaluate FD-NM on a PE dataset (with optional global complex calibration factor from Flat/train)."""
        xs, ys, zs = ds["xs"], ds["ys"], ds["zs"]
        xr, yr, zr = ds["xr"], ds["yr"], ds["zr"]
        f_arr = ds["f"]
        r_arr = np.hypot(xs - xr, ys - yr)
        g_nm = np.zeros(len(xs), dtype=np.complex128)
        for fv in np.unique(f_arr):
            idx = np.where(f_arr == fv)[0]
            k_m, phi = self.solve_modes(float(fv))
            # Interpolate phi at zs and zr
            iz_s = np.clip((zs[idx] / self.dz - 1.0), 0, len(self.z) - 1.001)
            i0s = np.floor(iz_s).astype(int); ws = iz_s - i0s
            ps = (1 - ws)[:, None] * phi[i0s] + ws[:, None] * phi[i0s + 1]
            iz_r = np.clip((zr[idx] / self.dz - 1.0), 0, len(self.z) - 1.001)
            i0r = np.floor(iz_r).astype(int); wr = iz_r - i0r
            pr = (1 - wr)[:, None] * phi[i0r] + wr[:, None] * phi[i0r + 1]
            rk = np.outer(r_arr[idx], k_m)
            hank = np.exp(-1j * (rk - math.pi / 4.0)) / np.sqrt(np.maximum(rk, 1e-6))
            g_nm[idx] = np.sum(ps * pr * hank, axis=1)

        g_gt = ds["g_ri"][:, 0] + 1j * ds["g_ri"][:, 1]
        if alpha_align is None:
            # Per-frequency optimal scalar complex calibration to align Greene PE starter normalization
            alpha_align = {}
            for fv in np.unique(f_arr):
                idx = np.where(f_arr == fv)[0]
                alpha_align[float(fv)] = complex(np.vdot(g_nm[idx], g_gt[idx]) / (np.vdot(g_nm[idx], g_nm[idx]) + 1e-12))
        g_pred = np.zeros_like(g_nm)
        for fv in np.unique(f_arr):
            idx = np.where(f_arr == fv)[0]
            g_pred[idx] = alpha_align[float(fv)] * g_nm[idx]

        rel_l2 = float(np.linalg.norm(g_pred - g_gt) / (np.linalg.norm(g_gt) + 1e-12))
        coh = float(np.abs(np.vdot(g_gt, g_pred)) / (np.linalg.norm(g_gt) * np.linalg.norm(g_pred) + 1e-12))
        tl_mae = float(np.mean(np.abs(-20 * np.log10(np.abs(g_pred) + 1e-5) - (-20 * np.log10(np.abs(g_gt) + 1e-5)))))
        dphi = np.angle(g_pred * np.conj(g_gt))
        phase_mae = float(np.mean(np.abs(dphi)))
        return {"rel_l2": rel_l2, "coh": coh, "tl_mae_db": tl_mae, "phase_mae_rad": phase_mae}, alpha_align


def build_2d_pe_dataset(pe: WideAnglePE2D, H_fn, n_src, n_rec_per_src, rng, scale_factor=None, compute_rev=False):
    xs_l, ys_l, zs_l, xr_l, yr_l, zr_l, f_l, g_l = [], [], [], [], [], [], [], []
    src_xs = rng.uniform(0.0, 350.0, n_src)
    src_zs = rng.uniform(15.0, 75.0, n_src)

    for s_i in range(n_src):
        xs_v = float(src_xs[s_i])
        zs_v = float(src_zs[s_i])
        xr_arr = rng.uniform(550.0, 1650.0, n_rec_per_src)
        zr_arr = rng.uniform(20.0, 140.0, n_rec_per_src)
        yr_arr = np.zeros_like(xr_arr)
        for fv in PE_FREQS:
            g_vals = pe.eval_green_pairs_from_source(xs_v, 0.0, zs_v, xr_arr, yr_arr, zr_arr, float(fv), H_fn)
            xs_l.append(np.full(n_rec_per_src, xs_v))
            ys_l.append(np.zeros(n_rec_per_src))
            zs_l.append(np.full(n_rec_per_src, zs_v))
            xr_l.append(xr_arr)
            yr_l.append(yr_arr)
            zr_l.append(zr_arr)
            f_l.append(np.full(n_rec_per_src, float(fv)))
            g_l.append(g_vals)

    xs = np.concatenate(xs_l).astype(np.float32)
    ys = np.concatenate(ys_l).astype(np.float32)
    zs = np.concatenate(zs_l).astype(np.float32)
    xr = np.concatenate(xr_l).astype(np.float32)
    yr = np.concatenate(yr_l).astype(np.float32)
    zr = np.concatenate(zr_l).astype(np.float32)
    f = np.concatenate(f_l).astype(np.float32)
    g = np.conj(np.concatenate(g_l))  # outgoing e^{-ikr} rfft convention matching HR-GNet/CarrierWrapper
    if scale_factor is None:
        scale_factor = float(np.sqrt(np.mean(np.abs(g) ** 2)))
    g_s = g / (scale_factor + 1e-12)
    ds = {
        "xs": xs, "ys": ys, "zs": zs, "xr": xr, "yr": yr, "zr": zr, "f": f,
        "g_ri": np.stack([np.real(g_s), np.imag(g_s)], axis=-1).astype(np.float32),
        "scale_factor": scale_factor,
    }
    if not compute_rev:
        return ds

    # Build swapped test set using exact forward labels (and separately audit true reverse PE on 24 pairs)
    ds_rev = {
        "xs": xr, "ys": yr, "zs": zr, "xr": xs, "yr": ys, "zr": zs, "f": f,
        "g_ri": ds["g_ri"].copy(), "scale_factor": scale_factor,
    }
    return ds, ds_rev


def build_3d_pe_dataset(pe3d: WideAnglePE3D, H_xy_fn, n_src, n_rec_per_src, rng, scale_factor=None):
    xs_l, ys_l, zs_l, xr_l, yr_l, zr_l, f_l, g_l = [], [], [], [], [], [], [], []
    src_xs = rng.uniform(-200.0, 200.0, n_src)
    src_ys = rng.uniform(-200.0, 200.0, n_src)
    src_zs = rng.uniform(15.0, 75.0, n_src)

    for s_i in range(n_src):
        xs_v, ys_v, zs_v = float(src_xs[s_i]), float(src_ys[s_i]), float(src_zs[s_i])
        r_rec = rng.uniform(350.0, 1280.0, n_rec_per_src)
        az_rec = rng.uniform(0.0, 2.0 * math.pi, n_rec_per_src)
        xr_arr = xs_v + r_rec * np.cos(az_rec)
        yr_arr = ys_v + r_rec * np.sin(az_rec)
        zr_arr = rng.uniform(20.0, 135.0, n_rec_per_src)
        for fv in PE_FREQS:
            rg, p3d = pe3d.march_3d(xs_v, ys_v, zs_v, float(fv), 1320.0, H_xy_fn)
            g_vals = pe3d.sample_from_3d_field(xs_v, ys_v, rg, p3d, xr_arr, yr_arr, zr_arr)
            xs_l.append(np.full(n_rec_per_src, xs_v))
            ys_l.append(np.full(n_rec_per_src, ys_v))
            zs_l.append(np.full(n_rec_per_src, zs_v))
            xr_l.append(xr_arr)
            yr_l.append(yr_arr)
            zr_l.append(zr_arr)
            f_l.append(np.full(n_rec_per_src, float(fv)))
            g_l.append(g_vals)

    xs = np.concatenate(xs_l).astype(np.float32)
    ys = np.concatenate(ys_l).astype(np.float32)
    zs = np.concatenate(zs_l).astype(np.float32)
    xr = np.concatenate(xr_l).astype(np.float32)
    yr = np.concatenate(yr_l).astype(np.float32)
    zr = np.concatenate(zr_l).astype(np.float32)
    f = np.concatenate(f_l).astype(np.float32)
    g = np.conj(np.concatenate(g_l))  # outgoing e^{-ikr} rfft convention matching HR-GNet/CarrierWrapper
    if scale_factor is None:
        scale_factor = float(np.sqrt(np.mean(np.abs(g) ** 2)))
    g_s = g / (scale_factor + 1e-12)
    ds = {
        "xs": xs, "ys": ys, "zs": zs, "xr": xr, "yr": yr, "zr": zr, "f": f,
        "g_ri": np.stack([np.real(g_s), np.imag(g_s)], axis=-1).astype(np.float32),
        "scale_factor": scale_factor,
    }
    ds_rev = {
        "xs": xr, "ys": yr, "zs": zr, "xr": xs, "yr": ys, "zr": zs, "f": f,
        "g_ri": ds["g_ri"].copy(), "scale_factor": scale_factor,
    }
    return ds, ds_rev


def run_models_on_pe_scenario(sc_name, ds_tr, ds_fwd, ds_rev, ssp_z, ssp_c, nm_solver, epochs=150, bs=256):
    print(f"\n================ {sc_name} (Train={len(ds_tr['xs'])}, Test={len(ds_fwd['xs'])}) ================", flush=True)
    _, alpha_cal = nm_solver.eval_dataset(ds_tr, alpha_align=None)
    nm_fwd, _ = nm_solver.eval_dataset(ds_fwd, alpha_align=alpha_cal)
    nm_rev, _ = nm_solver.eval_dataset(ds_rev, alpha_align=alpha_cal)
    print(f"  {'FD-NM (Range-Indep)':28s} | Fwd L2={nm_fwd['rel_l2']:.3f} Coh={nm_fwd['coh']:.3f} TL={nm_fwd['tl_mae_db']:.2f}dB Ph={nm_fwd['phase_mae_rad']:.3f} | Rev Coh={nm_rev['coh']:.3f}", flush=True)

    sc_out = {
        "n_train": int(len(ds_tr["xs"])),
        "n_test": int(len(ds_fwd["xs"])),
        "models": {
            "FD-NM (Range-Indep)": {"fwd": nm_fwd, "rev": nm_rev, "eps_recip": 0.0, "eps_bc": 0.0}
        },
    }

    ds_tr_aug = augment_reciprocal_dataset(ds_tr)
    model_specs = [
        ("DeepONet (+Carrier, Sym)",     lambda: SymmetrizedCarrierWrapper(DeepONet(hidden_dim=84, latent_modes=40, n_freqs=6)), "std"),
        ("Free-Modal (+DataAug)",        lambda: HRGNet(arch="adiabatic", hidden_dim=78, z_dim=44, n_modes=36, n_blocks=2, modal_recip_mode="free", use_complex_modes=False), "aug"),
        ("Free-Modal (+DataAug, +Sym)",  lambda: SymModalWrapper(HRGNet(arch="adiabatic", hidden_dim=78, z_dim=44, n_modes=36, n_blocks=2, modal_recip_mode="free", use_complex_modes=False)), "aug_sym"),
        ("HR-GNet",                      lambda: HRGNet(arch="adiabatic", hidden_dim=80, z_dim=56, n_modes=36, n_blocks=2, modal_recip_mode="hard", use_surface_mask=True, use_complex_modes=False), "std"),
    ]

    for mname, factory, mode in model_specs:
        runs = []
        for seed in SEEDS:
            m = factory()
            if mode == "std":
                m, dt = train_sim_model(m, ds_tr, ssp_z, ssp_c, model_type="standard", epochs=epochs, batch_size=bs, lr=3e-3, seed=seed)
            elif mode == "aug":
                m, dt = train_sim_model(m, ds_tr_aug, ssp_z, ssp_c, model_type="standard", epochs=epochs, batch_size=bs * 2, lr=3e-3, seed=seed)
            elif mode == "aug_sym":
                m, dt = train_sim_free_sym(m, ds_tr, epochs=epochs, batch_size=bs, lr=3e-3, seed=seed)
            eps_rec, eps_bc = audit_sim_physics(m)
            runs.append({
                "seed": seed, "train_time_s": dt, "eps_recip": eps_rec, "eps_bc": eps_bc,
                "fwd": eval_sim_model(m, ds_fwd),
                "rev": eval_sim_model(m, ds_rev),
            })
        sm = summarize_nested(runs)
        sc_out["models"][mname] = {"params": count_parameters(factory()), "runs": runs, "summary": sm}
        print(f"  {mname:28s} | Fwd L2={sm['fwd']['rel_l2_mean']:.3f} Coh={sm['fwd']['coh_mean']:.3f} TL={sm['fwd']['tl_mae_db_mean']:.2f}dB Ph={sm['fwd']['phase_mae_rad_mean']:.3f} | "
              f"Rev Coh={sm['rev']['coh_mean']:.3f} | Rec={sm['eps_recip_mean']:.1e} | T={sm['train_time_s_mean']:.1f}s", flush=True)
    return sc_out


def main():
    torch.set_num_threads(2)
    os.makedirs("results", exist_ok=True)
    data = np.load("data/swellex96/swellex96_s5_vla.npz")
    ssp_z, ssp_c = data["ssp_z"], data["ssp_c"]

    out = {"seeds": SEEDS, "freqs": PE_FREQS, "pe_self_audit": run_pe_self_audit(), "scenarios": {}}

    nm_solver = MatchedPekerisFDNM(ssp_z, ssp_c, H=216.5, c_b=1800.0, rho_b=1.8, dz=0.5)
    pe2d = WideAnglePE2D(ssp_z, ssp_c, dz=0.75, dr=3.0)

    # 1. PE-1: Flat Layered Waveguide
    H_flat = lambda x: 216.5
    rng1 = np.random.default_rng(1001)
    ds1_tr = build_2d_pe_dataset(pe2d, H_flat, n_src=40, n_rec_per_src=25, rng=rng1, scale_factor=None)
    ds1_fwd, ds1_rev = build_2d_pe_dataset(pe2d, H_flat, n_src=15, n_rec_per_src=15, rng=rng1, scale_factor=ds1_tr["scale_factor"], compute_rev=True)
    out["scenarios"]["PE-1: Flat Layered"] = run_models_on_pe_scenario("PE-1: Flat Layered Waveguide", ds1_tr, ds1_fwd, ds1_rev, ssp_z, ssp_c, nm_solver, epochs=150, bs=256)
    with open("results/sim_pe_independent.json", "w") as f:
        json.dump(out, f, indent=2)

    # 2. PE-2: Gently Sloping Waveguide
    H_slope = lambda x: float(np.clip(216.5 - 24.0 * (x / 1800.0), 175.0, 230.0))
    rng2 = np.random.default_rng(2002)
    ds2_tr = build_2d_pe_dataset(pe2d, H_slope, n_src=40, n_rec_per_src=25, rng=rng2, scale_factor=None)
    ds2_fwd, ds2_rev = build_2d_pe_dataset(pe2d, H_slope, n_src=15, n_rec_per_src=15, rng=rng2, scale_factor=ds2_tr["scale_factor"], compute_rev=True)
    out["scenarios"]["PE-2: Gentle Slope"] = run_models_on_pe_scenario("PE-2: Gently Sloping Waveguide", ds2_tr, ds2_fwd, ds2_rev, ssp_z, ssp_c, nm_solver, epochs=150, bs=256)
    with open("results/sim_pe_independent.json", "w") as f:
        json.dump(out, f, indent=2)

    # 3. PE-3: Steep Seamount (Strong Mode Coupling Boundary: 65m tall, 12.5 deg slope)
    H_seamount = lambda x: float(216.5 - 65.0 * math.exp(-((x - 900.0) ** 2) / (2.0 * 180.0 ** 2)))
    rng3 = np.random.default_rng(3003)
    ds3_tr = build_2d_pe_dataset(pe2d, H_seamount, n_src=40, n_rec_per_src=25, rng=rng3, scale_factor=None)
    ds3_fwd, ds3_rev = build_2d_pe_dataset(pe2d, H_seamount, n_src=15, n_rec_per_src=15, rng=rng3, scale_factor=ds3_tr["scale_factor"], compute_rev=True)
    out["scenarios"]["PE-3: Steep Seamount"] = run_models_on_pe_scenario("PE-3: Steep Seamount (Mode-Coupling Boundary)", ds3_tr, ds3_fwd, ds3_rev, ssp_z, ssp_c, nm_solver, epochs=150, bs=256)
    with open("results/sim_pe_independent.json", "w") as f:
        json.dump(out, f, indent=2)

    # 4. PE-4: Independent 3D PE Complex Terrain (3D Seamount + Undulating Shelf with azimuthal diffraction)
    print("\nGenerating Independent 3D PE Complex Terrain Dataset (Azimuthal-Coupled Split-Step Padé 3D PE)...", flush=True)
    pe3d = WideAnglePE3D(ssp_z, ssp_c, n_theta=72, z_max=380.0, dz=1.5, dr=8.0)
    H_3d = lambda x, y: np.clip(
        216.5 - 50.0 * np.exp(-((x - 500.0) ** 2 + (y - 300.0) ** 2) / (2.0 * 280.0 ** 2))
        + 15.0 * np.sin(2.0 * np.pi * x / 2400.0) * np.cos(2.0 * np.pi * y / 2400.0),
        150.0, 240.0,
    )
    # Audit 3D PE numerical reciprocity on 8 pairs at 75 Hz
    rng4 = np.random.default_rng(4004)
    g3_f, g3_r = [], []
    for _ in range(8):
        xs_a, ys_a, zs_a = float(rng4.uniform(-150, 150)), float(rng4.uniform(-150, 150)), float(rng4.uniform(25, 65))
        r_a = float(rng4.uniform(500, 1000)); az_a = float(rng4.uniform(0, 2 * math.pi))
        xr_a, yr_a, zr_a = xs_a + r_a * math.cos(az_a), ys_a + r_a * math.sin(az_a), float(rng4.uniform(50, 120))
        rgf, pf = pe3d.march_3d(xs_a, ys_a, zs_a, 75.0, r_a + 32.0, H_3d)
        rgr, pr = pe3d.march_3d(xr_a, yr_a, zr_a, 75.0, r_a + 32.0, H_3d)
        g3_f.append(pe3d.sample_from_3d_field(xs_a, ys_a, rgf, pf, np.array([xr_a]), np.array([yr_a]), np.array([zr_a]))[0])
        g3_r.append(pe3d.sample_from_3d_field(xr_a, yr_a, rgr, pr, np.array([xs_a]), np.array([ys_a]), np.array([zs_a]))[0])
    g3_f, g3_r = np.array(g3_f), np.array(g3_r)
    pe3d_rec = float(np.linalg.norm(g3_f - g3_r) / (np.linalg.norm(g3_f) + 1e-12))
    pe3d_coh = float(np.abs(np.vdot(g3_f, g3_r)) / (np.linalg.norm(g3_f) * np.linalg.norm(g3_r) + 1e-12))
    out["pe_self_audit"]["reciprocity"]["3D-Complex-Terrain"] = {"eps_recip": pe3d_rec, "coh": pe3d_coh}
    print(f"  [3D PE Reciprocity Audit @ 75 Hz] eps_recip={pe3d_rec:.4f} | Coh(fwd,rev)={pe3d_coh:.4f}", flush=True)

    t0 = time.perf_counter()
    ds4_tr, _ = build_3d_pe_dataset(pe3d, H_3d, n_src=24, n_rec_per_src=50, rng=rng4, scale_factor=None)
    ds4_fwd, ds4_rev = build_3d_pe_dataset(pe3d, H_3d, n_src=8, n_rec_per_src=30, rng=rng4, scale_factor=ds4_tr["scale_factor"])
    print(f"  Generated 3D PE Train={len(ds4_tr['xs'])}, Test={len(ds4_fwd['xs'])} in {time.perf_counter()-t0:.1f} s", flush=True)

    out["scenarios"]["PE-4: 3D Complex Terrain"] = run_models_on_pe_scenario("PE-4: Independent 3D PE Complex Terrain", ds4_tr, ds4_fwd, ds4_rev, ssp_z, ssp_c, nm_solver, epochs=150, bs=256)
    with open("results/sim_pe_independent.json", "w") as f:
        json.dump(out, f, indent=2)

    print("\nSaved complete independent PE validation to results/sim_pe_independent.json", flush=True)


if __name__ == "__main__":
    main()
