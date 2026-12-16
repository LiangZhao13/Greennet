"""
Phase 2 Controlled Synthetic Simulation Benchmarks (Experiments S2 & S3):
  - Experiment S2: 3D Range-Dependent Waveguide — Forward-ID vs Reverse-Link Swap (s <-> r)
    & Near-Surface Boundary Extrapolation (z in [0.5, 5.0] m) across 1 Physical + 8 Neural models (3 seeds).
  - Experiment S3: Broadband Unseen-Frequency Interpolation (7 interleaved unseen frequencies)
    & Sample-Efficiency Scaling (20% / 50% / 100% training data) across key models (3 seeds).

All neural models use the EXACT same v3 architectures (parameter-matched 44.9K-52.8K),
identical complex Green's function training loss, identical optimizer/schedule, and 3 seeds (42, 123, 2026).
"""
import json
import os
import time
import numpy as np
import torch

from src.sim_waveguide import Adiabatic3DWaveguide
from src.physics_normal_mode import SwellEx96NormalModeSolver
from src.models import FourierMLP, SIRENNet, DeepONet, HRGNet, count_parameters
from src.losses import soft_reciprocity_and_bc_loss, helmholtz_pde_and_bc_loss

SEEDS = [42, 123, 2026]
TRAIN_FREQS = [50.0, 70.0, 90.0, 110.0, 130.0, 150.0, 170.0, 190.0]
UNSEEN_FREQS = [60.0, 80.0, 100.0, 120.0, 140.0, 160.0, 180.0]


def sample_3d_pairs(rng, n_samples, zs_range, zr_range, freqs):
    """Sample 3D source-receiver pairs with r_sr in [500, 3500] m inside [-1500, 1500] x [-2000, 2000] m."""
    xs = rng.uniform(-1400.0, 1400.0, n_samples)
    ys = rng.uniform(-1800.0, 1800.0, n_samples)
    # Generate receiver at controlled horizontal range [500, 3200] m
    r = rng.uniform(500.0, 3200.0, n_samples)
    ang = rng.uniform(0.0, 2.0 * np.pi, n_samples)
    xr = np.clip(xs + r * np.cos(ang), -1500.0, 1500.0)
    yr = np.clip(ys + r * np.sin(ang), -2000.0, 2000.0)
    # Enforce minimum horizontal separation >= 300 m
    too_close = np.hypot(xs - xr, ys - yr) < 300.0
    if np.any(too_close):
        xr[too_close] = xs[too_close] + 600.0 * np.where(xs[too_close] <= 0, 1.0, -1.0)
    zs = rng.uniform(zs_range[0], zs_range[1], n_samples)
    zr = rng.uniform(zr_range[0], zr_range[1], n_samples)
    f = rng.choice(freqs, size=n_samples)
    return xs, ys, zs, xr, yr, zr, f


def eval_ground_truth_dataset(wg: Adiabatic3DWaveguide, xs, ys, zs, xr, yr, zr, f, scale_factor=None):
    """Evaluate exact 3D adiabatic Green's function (e^{-i k r} outgoing convention)."""
    g = np.zeros(len(xs), dtype=np.complex128)
    for fv in np.unique(f):
        idx = np.where(f == fv)[0]
        # Conjugate to e^{-i k r} outgoing convention matching HR-GNet carrier & SWellEx-96 rfft
        g[idx] = np.conj(wg.green_function(xs[idx], ys[idx], zs[idx], xr[idx], yr[idx], zr[idx], float(fv)))
    if scale_factor is None:
        scale_factor = float(np.sqrt(np.mean(np.abs(g) ** 2)))
    g_scaled = g / (scale_factor + 1e-12)
    return {
        "xs": xs.astype(np.float32), "ys": ys.astype(np.float32), "zs": zs.astype(np.float32),
        "xr": xr.astype(np.float32), "yr": yr.astype(np.float32), "zr": zr.astype(np.float32),
        "f": f.astype(np.float32),
        "g_ri": np.stack([np.real(g_scaled), np.imag(g_scaled)], axis=-1).astype(np.float32),
        "scale_factor": scale_factor,
    }


def eval_fd_nm_range_indep(dataset, ssp_z, ssp_c, water_depth=216.5, dz=0.5):
    """Evaluate range-independent FD-NM baseline (constant H=216.5m) on the 3D range-dependent dataset."""
    solver = SwellEx96NormalModeSolver(ssp_z, ssp_c, water_depth=water_depth, dz=dz, z_max=420.0)
    r = np.hypot(dataset["xs"] - dataset["xr"], dataset["ys"] - dataset["yr"])
    g_pred = np.zeros(len(r), dtype=np.complex128)
    for fv in np.unique(dataset["f"]):
        idx = np.where(dataset["f"] == fv)[0]
        g_pred[idx] = np.conj(solver.green_function(r[idx], dataset["zs"][idx], dataset["zr"][idx], float(fv)))
    g_pred = g_pred / (dataset["scale_factor"] + 1e-12)
    pred_ri = np.stack([np.real(g_pred), np.imag(g_pred)], axis=-1).astype(np.float32)
    return compute_complex_metrics(pred_ri, dataset["g_ri"])


def compute_complex_metrics(pred_ri: np.ndarray, true_ri: np.ndarray):
    """Exact complex Green's function error metrics: Rel-L2, Coherence, TL MAE (dB), Phase MAE (rad)."""
    diff = pred_ri - true_ri
    rel_l2 = float(np.linalg.norm(diff) / (np.linalg.norm(true_ri) + 1e-12))

    pc = pred_ri[:, 0] + 1j * pred_ri[:, 1]
    tc = true_ri[:, 0] + 1j * true_ri[:, 1]
    # Global complex correlation magnitude |<p, t>| / (||p|| ||t||)
    coh = float(np.abs(np.vdot(pc, tc)) / (np.linalg.norm(pc) * np.linalg.norm(tc) + 1e-12))

    amp_p = np.abs(pc)
    amp_t = np.abs(tc)
    tl_p = -20.0 * np.log10(np.maximum(amp_p, 1e-4))
    tl_t = -20.0 * np.log10(np.maximum(amp_t, 1e-4))
    tl_mae_db = float(np.mean(np.abs(tl_p - tl_t)))

    # Amplitude-weighted phase error (avoids meaningless phase at zero nulls)
    mask = amp_t > 0.15 * np.median(amp_t)
    dphi = np.angle(pc[mask] * np.conj(tc[mask]))
    phase_mae_rad = float(np.mean(np.abs(dphi)))
    return {
        "rel_l2": rel_l2,
        "coh": coh,
        "tl_mae_db": tl_mae_db,
        "phase_mae_rad": phase_mae_rad,
    }


def train_sim_model(
    model,
    train_ds,
    ssp_z,
    ssp_c,
    model_type: str = "standard",
    epochs: int = 200,
    batch_size: int = 256,
    lr: float = 3e-3,
    seed: int = 42,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model.train()

    xs = torch.tensor(train_ds["xs"])
    ys = torch.tensor(train_ds["ys"])
    zs = torch.tensor(train_ds["zs"])
    xr = torch.tensor(train_ds["xr"])
    yr = torch.tensor(train_ds["yr"])
    zr = torch.tensor(train_ds["zr"])
    f = torch.tensor(train_ds["f"])
    y = torch.tensor(train_ds["g_ri"])
    ssp_z_t = torch.tensor(ssp_z, dtype=torch.float32)
    ssp_c_t = torch.tensor(ssp_c, dtype=torch.float32)

    N = len(xs)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.02)

    t0 = time.perf_counter()
    step = 0
    for ep in range(epochs):
        perm = torch.randperm(N)
        for i in range(0, N, batch_size):
            idx = perm[i:i + batch_size]
            pred = model(xs[idx], ys[idx], zs[idx], xr[idx], yr[idx], zr[idx], f[idx])
            # Exact complex MSE + light TL magnitude loss
            loss_mse = torch.mean((pred - y[idx]) ** 2)
            ap = torch.sqrt(pred[:, 0] ** 2 + pred[:, 1] ** 2 + 1e-6)
            at = torch.sqrt(y[idx, 0] ** 2 + y[idx, 1] ** 2 + 1e-6)
            loss_tl = torch.mean(torch.abs(torch.log(ap + 1e-3) - torch.log(at + 1e-3)))
            loss = loss_mse + 0.05 * loss_tl

            if model_type == "soft_recip":
                l_rec, l_bc = soft_reciprocity_and_bc_loss(model, n_colloc=128, include_bc=True)
                loss = loss + 0.25 * l_rec + 0.25 * l_bc
            elif model_type == "soft_modal":
                l_rec, _ = soft_reciprocity_and_bc_loss(model, n_colloc=128, include_bc=False)
                loss = loss + 0.25 * l_rec
            elif model_type == "ocean_pinn" and (step % 4 == 0):
                l_pde, l_bc = helmholtz_pde_and_bc_loss(model, ssp_z_t, ssp_c_t, n_colloc=24)
                loss = loss + 0.05 * l_pde + 0.25 * l_bc

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            step += 1
        sched.step()
    return model, time.perf_counter() - t0


@torch.no_grad()
def eval_sim_model(model, ds):
    model.eval()
    xs = torch.tensor(ds["xs"])
    ys = torch.tensor(ds["ys"])
    zs = torch.tensor(ds["zs"])
    xr = torch.tensor(ds["xr"])
    yr = torch.tensor(ds["yr"])
    zr = torch.tensor(ds["zr"])
    f = torch.tensor(ds["f"])
    pred = model(xs, ys, zs, xr, yr, zr, f).numpy()
    return compute_complex_metrics(pred, ds["g_ri"])


@torch.no_grad()
def audit_sim_physics(model):
    model.eval()
    rng = np.random.default_rng(2026)
    N = 2000
    xs = torch.tensor(rng.uniform(-1500, 1500, N), dtype=torch.float32)
    ys = torch.tensor(rng.uniform(-2000, 2000, N), dtype=torch.float32)
    zs = torch.tensor(rng.uniform(2, 180, N), dtype=torch.float32)
    xr = torch.tensor(rng.uniform(-1500, 1500, N), dtype=torch.float32)
    yr = torch.tensor(rng.uniform(-2000, 2000, N), dtype=torch.float32)
    zr = torch.tensor(rng.uniform(2, 180, N), dtype=torch.float32)
    f = torch.tensor(rng.uniform(50, 190, N), dtype=torch.float32)
    g_sr = model(xs, ys, zs, xr, yr, zr, f)
    g_rs = model(xr, yr, zr, xs, ys, zs, f)
    eps_rec = float((g_sr - g_rs).norm() / (g_sr.norm() + 1e-12))
    z0 = torch.zeros_like(zs)
    g_s0 = model(xs, ys, z0, xr, yr, zr, f)
    g_r0 = model(xs, ys, zs, xr, yr, z0, f)
    rms = float(torch.sqrt(torch.mean(g_sr ** 2)) + 1e-12)
    eps_bc = float(max(g_s0.abs().max().item(), g_r0.abs().max().item()) / rms)
    return eps_rec, eps_bc


def summarize_nested(runs):
    out = {}
    for k, v in runs[0].items():
        if isinstance(v, dict):
            out[k] = {
                f"{sk}_mean": float(np.mean([r[k][sk] for r in runs]))
                for sk in v
            }
            out[k].update({
                f"{sk}_std": float(np.std([r[k][sk] for r in runs]))
                for sk in v
            })
        elif isinstance(v, (int, float)):
            out[f"{k}_mean"] = float(np.mean([r[k] for r in runs]))
            out[f"{k}_std"] = float(np.std([r[k] for r in runs]))
    return out


def main():
    torch.set_num_threads(2)
    os.makedirs("results", exist_ok=True)
    all_freqs = sorted(TRAIN_FREQS + UNSEEN_FREQS)
    print(f"Building 3D Range-Dependent Adiabatic Waveguide ({len(all_freqs)} freqs, H in [186.5, 246.5] m)...", flush=True)
    t0 = time.perf_counter()
    wg = Adiabatic3DWaveguide(all_freqs, dz=0.5)
    print(f"Waveguide modal tables built in {time.perf_counter() - t0:.2f} s", flush=True)

    rng = np.random.default_rng(12345)
    # Training set: 3,200 Forward-Link samples (z_s in [10, 75] m -> z_r in [105, 175] m) on TRAIN_FREQS
    tr_raw = sample_3d_pairs(rng, 3200, (10.0, 75.0), (105.0, 175.0), TRAIN_FREQS)
    ds_train = eval_ground_truth_dataset(wg, *tr_raw, scale_factor=None)
    sf = ds_train["scale_factor"]

    # Test Set 1: Fwd-ID (1,000 unseen 3D pairs, same depth asymmetry & TRAIN_FREQS)
    fwd_raw = sample_3d_pairs(rng, 1000, (10.0, 75.0), (105.0, 175.0), TRAIN_FREQS)
    ds_fwd = eval_ground_truth_dataset(wg, *fwd_raw, scale_factor=sf)

    # Test Set 2: Rev-Swap (Exact s <-> r swap of Fwd-ID! z_s in [105, 175] m -> z_r in [10, 75] m)
    ds_rev = eval_ground_truth_dataset(
        wg, fwd_raw[3], fwd_raw[4], fwd_raw[5], fwd_raw[0], fwd_raw[1], fwd_raw[2], fwd_raw[6], scale_factor=sf
    )

    # Test Set 3: Near-Surface BC Extrapolation (z_s in [0.5, 5.0] m -> z_r in [105, 175] m)
    surf_raw = sample_3d_pairs(rng, 500, (0.5, 5.0), (105.0, 175.0), TRAIN_FREQS)
    ds_surf = eval_ground_truth_dataset(wg, *surf_raw, scale_factor=sf)

    # Test Set 4 & 5 (Experiment S3): Broadband Unseen-Frequency Interpolation (UNSEEN_FREQS)
    uf_raw = sample_3d_pairs(rng, 1000, (10.0, 75.0), (105.0, 175.0), UNSEEN_FREQS)
    ds_uf_fwd = eval_ground_truth_dataset(wg, *uf_raw, scale_factor=sf)
    ds_uf_rev = eval_ground_truth_dataset(
        wg, uf_raw[3], uf_raw[4], uf_raw[5], uf_raw[0], uf_raw[1], uf_raw[2], uf_raw[6], scale_factor=sf
    )

    # Physical Baseline: Range-Independent FD-NM (H=216.5m)
    print("\n================ EXPERIMENT S2: 3D RANGE-DEPENDENT WAVEGUIDE & RECIPROCITY SWAP ================", flush=True)
    nm_fwd = eval_fd_nm_range_indep(ds_fwd, wg.ssp_z, wg.ssp_c)
    nm_rev = eval_fd_nm_range_indep(ds_rev, wg.ssp_z, wg.ssp_c)
    nm_surf = eval_fd_nm_range_indep(ds_surf, wg.ssp_z, wg.ssp_c)
    nm_uf_fwd = eval_fd_nm_range_indep(ds_uf_fwd, wg.ssp_z, wg.ssp_c)
    nm_uf_rev = eval_fd_nm_range_indep(ds_uf_rev, wg.ssp_z, wg.ssp_c)
    print(f"{'FD-NM (Range-Indep)':20s} | Fwd L2={nm_fwd['rel_l2']:.3f} Coh={nm_fwd['coh']:.3f} TL={nm_fwd['tl_mae_db']:.2f}dB | "
          f"Rev L2={nm_rev['rel_l2']:.3f} Coh={nm_rev['coh']:.3f} TL={nm_rev['tl_mae_db']:.2f}dB | "
          f"Surf L2={nm_surf['rel_l2']:.3f} | UnseenF Coh={nm_uf_fwd['coh']:.3f}", flush=True)

    configs = [
        ("Fourier-MLP",    lambda: FourierMLP(hidden_dim=92, n_blocks=2, n_freqs=8, max_freq_pow=5.5), "standard"),
        ("SIREN",          lambda: SIRENNet(hidden_dim=120, n_layers=4, omega_0=10.0), "standard"),
        ("Soft-Recip Net", lambda: FourierMLP(hidden_dim=92, n_blocks=2, n_freqs=8, max_freq_pow=5.5), "soft_recip"),
        ("Cond-OceanPINN", lambda: FourierMLP(hidden_dim=92, n_blocks=2, n_freqs=8, max_freq_pow=5.5), "ocean_pinn"),
        ("DeepONet",       lambda: DeepONet(hidden_dim=84, latent_modes=40, n_freqs=6), "standard"),
        ("Free-Modal",     lambda: HRGNet(arch="adiabatic", hidden_dim=78, z_dim=44, n_modes=36, n_blocks=2, modal_recip_mode="free", use_complex_modes=False), "standard"),
        ("Soft-Modal",     lambda: HRGNet(arch="adiabatic", hidden_dim=78, z_dim=44, n_modes=36, n_blocks=2, modal_recip_mode="soft", use_complex_modes=False), "soft_modal"),
        ("HR-GNet",        lambda: HRGNet(arch="adiabatic", hidden_dim=80, z_dim=56, n_modes=36, n_blocks=2, modal_recip_mode="hard", use_complex_modes=False), "standard"),
    ]

    s2_out = {
        "seeds": SEEDS,
        "train_samples": len(ds_train["xs"]),
        "train_freqs": TRAIN_FREQS,
        "unseen_freqs": UNSEEN_FREQS,
        "physical_baseline": {
            "FD-NM (Range-Indep)": {
                "fwd": nm_fwd, "rev": nm_rev, "surf": nm_surf,
                "unseen_fwd": nm_uf_fwd, "unseen_rev": nm_uf_rev,
                "eps_recip": 0.0, "eps_bc": 0.0,
            }
        },
        "models": {},
    }

    for name, factory, mtype in configs:
        runs = []
        n_params = count_parameters(factory())
        for seed in SEEDS:
            model = factory()
            model, dt = train_sim_model(model, ds_train, wg.ssp_z, wg.ssp_c, model_type=mtype, epochs=180, batch_size=256, lr=3e-3, seed=seed)
            eps_rec, eps_bc = audit_sim_physics(model)
            r = {
                "seed": seed,
                "train_time_s": dt,
                "eps_recip": eps_rec,
                "eps_bc": eps_bc,
                "fwd": eval_sim_model(model, ds_fwd),
                "rev": eval_sim_model(model, ds_rev),
                "surf": eval_sim_model(model, ds_surf),
                "unseen_fwd": eval_sim_model(model, ds_uf_fwd),
                "unseen_rev": eval_sim_model(model, ds_uf_rev),
            }
            runs.append(r)
        summ = summarize_nested(runs)
        s2_out["models"][name] = {"params": n_params, "runs": runs, "summary": summ}
        print(f"{name:20s} | Fwd L2={summ['fwd']['rel_l2_mean']:.3f} Coh={summ['fwd']['coh_mean']:.3f} TL={summ['fwd']['tl_mae_db_mean']:.2f}dB | "
              f"Rev L2={summ['rev']['rel_l2_mean']:.3f} Coh={summ['rev']['coh_mean']:.3f} TL={summ['rev']['tl_mae_db_mean']:.2f}dB | "
              f"Surf L2={summ['surf']['rel_l2_mean']:.3f} | UnseenF(F/R)={summ['unseen_fwd']['coh_mean']:.3f}/{summ['unseen_rev']['coh_mean']:.3f} | "
              f"Rec={summ['eps_recip_mean']:.1e} BC={summ['eps_bc_mean']:.1e}", flush=True)
        with open("results/sim_s2_reciprocity_swap.json", "w") as f:
            json.dump(s2_out, f, indent=2)

    # =========================================================================
    # EXPERIMENT S3: Sample-Efficiency Scaling (20% = 640, 50% = 1600, 100% = 3200)
    # =========================================================================
    print("\n================ EXPERIMENT S3: SAMPLE-EFFICIENCY SCALING (20% / 50% / 100%) ================", flush=True)
    scale_models = [c for c in configs if c[0] in ("Fourier-MLP", "DeepONet", "Free-Modal", "Soft-Modal", "HR-GNet")]
    s3_out = {"seeds": SEEDS, "fractions": [0.2, 0.5, 1.0], "results": {}}

    for frac in [0.2, 0.5, 1.0]:
        f_key = f"{int(frac*100)}pct"
        n_sub = int(len(ds_train["xs"]) * frac)
        s3_out["results"][f_key] = {}
        print(f"\n--- Data Budget: {f_key} ({n_sub} samples) ---", flush=True)
        if frac == 1.0:
            for name, _, _ in scale_models:
                s3_out["results"][f_key][name] = s2_out["models"][name]["summary"]
                sm = s3_out["results"][f_key][name]
                print(f"  {name:16s} | Fwd Coh={sm['fwd']['coh_mean']:.3f} (L2={sm['fwd']['rel_l2_mean']:.3f}) | "
                      f"Rev Coh={sm['rev']['coh_mean']:.3f} | UnseenF Coh={sm['unseen_fwd']['coh_mean']:.3f}", flush=True)
            continue

        ds_sub = {k: (v[:n_sub] if isinstance(v, np.ndarray) else v) for k, v in ds_train.items()}
        for name, factory, mtype in scale_models:
            runs = []
            for seed in SEEDS:
                model = factory()
                model, dt = train_sim_model(model, ds_sub, wg.ssp_z, wg.ssp_c, model_type=mtype, epochs=180, batch_size=min(256, n_sub), lr=3e-3, seed=seed)
                eps_rec, eps_bc = audit_sim_physics(model)
                runs.append({
                    "seed": seed, "eps_recip": eps_rec, "eps_bc": eps_bc,
                    "fwd": eval_sim_model(model, ds_fwd),
                    "rev": eval_sim_model(model, ds_rev),
                    "surf": eval_sim_model(model, ds_surf),
                    "unseen_fwd": eval_sim_model(model, ds_uf_fwd),
                    "unseen_rev": eval_sim_model(model, ds_uf_rev),
                })
            sm = summarize_nested(runs)
            s3_out["results"][f_key][name] = sm
            print(f"  {name:16s} | Fwd Coh={sm['fwd']['coh_mean']:.3f} (L2={sm['fwd']['rel_l2_mean']:.3f}) | "
                  f"Rev Coh={sm['rev']['coh_mean']:.3f} | UnseenF Coh={sm['unseen_fwd']['coh_mean']:.3f}", flush=True)
        with open("results/sim_s3_broadband_scaling.json", "w") as f:
            json.dump(s3_out, f, indent=2)

    with open("results/sim_s3_broadband_scaling.json", "w") as f:
        json.dump(s3_out, f, indent=2)
    print("\nSaved results/sim_s2_reciprocity_swap.json and results/sim_s3_broadband_scaling.json", flush=True)


if __name__ == "__main__":
    main()
