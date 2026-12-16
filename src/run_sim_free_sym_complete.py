"""
v7 Expert Fix 2: Complete Simulation Comparison with Strongest Strictly-Reciprocal Baseline
`Free-Modal (+DataAug, +Sym)` on BOTH:
  - Experiment S2 (2D Sloping Waveguide, N=5,000, 3 seeds)
  - Experiment S3 (3D Undulating Bathymetry, N=2,000 / 5,000 / 10,000, 3 seeds)
Also benchmarks repeated-timing inference speed and wall-clock training cost across all 5 key models:
  FD-NM, DeepONet (+Carrier, Sym), Free-Modal (+DataAug), Free-Modal (+DataAug, +Sym), HR-GNet.

Merges results cleanly into results/sim_s2_2d_sloping.json and results/sim_s3_3d_undulating.json,
and saves a consolidated summary in results/sim_free_sym_summary.json.
"""
import json
import os
import time
import numpy as np
import torch

from src.models import DeepONet, HRGNet, count_parameters
from src.run_seatrial_free_vs_hard import SymModalWrapper
from src.run_sim_2d_sloping import Sloping2DWaveguide, sample_2d_pairs, eval_gt, TRAIN_FREQS_2D, UNSEEN_FREQS_2D
from src.run_sim_s3_3d_undulating import Undulating3DWaveguide, sample_3d_deployment, eval_gt_3d, TRAIN_FREQS_3D, UNSEEN_FREQS_3D
from src.run_sim_s2_reciprocity_baselines import SymmetrizedCarrierWrapper
from src.run_sim_benchmarks import SEEDS, eval_sim_model, audit_sim_physics, summarize_nested


def train_sim_free_sym(model: SymModalWrapper, ds_train, epochs=160, batch_size=256, lr=3e-3, seed=42):
    """
    Train Free-Modal (+DataAug, +Sym) on pointwise complex Green's function targets with
    exact joint Sym + DataAug objective:
      L = 0.5 * L(G_sym(s,r), G) + 0.25 * L(g(s,r), G) + 0.25 * L(g(r,s), G)
    Matches the exact epoch count and gradient-step budget of S2 / S3-v5.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    base = model.base

    xs = torch.tensor(ds_train["xs"])
    ys = torch.tensor(ds_train["ys"])
    zs = torch.tensor(ds_train["zs"])
    xr = torch.tensor(ds_train["xr"])
    yr = torch.tensor(ds_train["yr"])
    zr = torch.tensor(ds_train["zr"])
    f = torch.tensor(ds_train["f"])
    g_gt = torch.tensor(ds_train["g_ri"])
    N = len(xs)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.02)

    t0 = time.perf_counter()
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(N)
        for i in range(0, N, batch_size):
            idx = perm[i:i + batch_size]
            g_fwd = base(xs[idx], ys[idx], zs[idx], xr[idx], yr[idx], zr[idx], f[idx])
            g_rev = base(xr[idx], yr[idx], zr[idx], xs[idx], ys[idx], zs[idx], f[idx])
            g_sym = 0.5 * (g_fwd + g_rev)
            tgt = g_gt[idx]

            def cplx_loss(pred, target):
                mse = torch.mean((pred - target) ** 2)
                amp_p = torch.sqrt(pred[:, 0] ** 2 + pred[:, 1] ** 2 + 1e-6)
                amp_t = torch.sqrt(target[:, 0] ** 2 + target[:, 1] ** 2 + 1e-6)
                return mse + 0.1 * torch.mean((torch.log(amp_p + 0.05) - torch.log(amp_t + 0.05)) ** 2)

            loss = 0.5 * cplx_loss(g_sym, tgt) + 0.25 * cplx_loss(g_fwd, tgt) + 0.25 * cplx_loss(g_rev, tgt)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
    return model, time.perf_counter() - t0


def make_free_sym():
    base = HRGNet(
        arch="adiabatic", hidden_dim=78, z_dim=44, n_modes=36, n_blocks=2,
        modal_recip_mode="free", use_complex_modes=False,
    )
    return SymModalWrapper(base)


def benchmark_all_sim_speeds():
    """Repeated-timing speed benchmark (224x50x21 @ 112 Hz, 25 repeats, 5 warmups, 2 CPU threads)."""
    data = np.load("data/swellex96/swellex96_s5_vla.npz")
    x_t = torch.tensor(data["x_s_m"].astype(np.float32))
    y_t = torch.tensor(data["y_s_m"].astype(np.float32))
    z_full = torch.linspace(2.0, 200.0, 50)
    zr = torch.tensor(data["vla_depths"].astype(np.float32))

    models = {
        "Free-Modal (+DataAug)": HRGNet(arch="adiabatic", hidden_dim=78, z_dim=44, n_modes=36, n_blocks=2, modal_recip_mode="free", use_complex_modes=False).eval(),
        "Free-Modal (+DataAug, +Sym)": make_free_sym().eval(),
        "HR-GNet": HRGNet(arch="adiabatic", hidden_dim=80, z_dim=56, n_modes=36, n_blocks=2, modal_recip_mode="hard", use_surface_mask=True, use_complex_modes=False).eval(),
    }

    out = {}
    for name, m in models.items():
        with torch.no_grad():
            for _ in range(5):
                _ = m.predict_vla_grid_fast(x_t, y_t, z_full, zr, 112.0)
            ts = []
            for _ in range(25):
                t0 = time.perf_counter()
                _ = m.predict_vla_grid_fast(x_t, y_t, z_full, zr, 112.0)
                ts.append((time.perf_counter() - t0) * 1000.0)
        arr = np.array(ts)
        out[name] = {
            "params": count_parameters(m),
            "median_ms": float(np.median(arr)),
            "mean_ms": float(np.mean(arr)),
            "std_ms": float(np.std(arr)),
            "p95_ms": float(np.percentile(arr, 95)),
        }
        print(f"[Speed] {name:28s} | params={out[name]['params']} | median={out[name]['median_ms']:.2f} ms (mean={out[name]['mean_ms']:.2f}±{out[name]['std_ms']:.2f} ms)", flush=True)
    return out


def main():
    torch.set_num_threads(2)
    summary_all = {"speed_224x50x21_112hz": benchmark_all_sim_speeds(), "s2": {}, "s3": {}}

    # ==================== 1. S2: 2D SLOPING WAVEGUIDE ====================
    print("\n================ S2: Free-Modal (+DataAug, +Sym) on 2D Sloping (N=5,000, 3 Seeds) ================", flush=True)
    all_f2 = sorted(TRAIN_FREQS_2D + UNSEEN_FREQS_2D)
    wg2 = Sloping2DWaveguide(all_f2, dz=0.5)
    rng2 = np.random.default_rng(2026)
    tr2 = sample_2d_pairs(rng2, 5000, (400.0, 1600.0), (-100.0, 100.0), (12.0, 72.0), (105.0, 175.0), TRAIN_FREQS_2D)
    ds2_tr = eval_gt(wg2, *tr2, scale_factor=None)
    sf2 = ds2_tr["scale_factor"]
    fwd2 = sample_2d_pairs(rng2, 1000, (400.0, 1600.0), (-100.0, 100.0), (12.0, 72.0), (105.0, 175.0), TRAIN_FREQS_2D)
    ds2_fwd = eval_gt(wg2, *fwd2, scale_factor=sf2)
    ds2_rev = eval_gt(wg2, fwd2[3], fwd2[4], fwd2[5], fwd2[0], fwd2[1], fwd2[2], fwd2[6], scale_factor=sf2)
    surf2 = sample_2d_pairs(rng2, 500, (400.0, 1600.0), (-100.0, 100.0), (0.5, 5.0), (105.0, 175.0), TRAIN_FREQS_2D)
    ds2_surf = eval_gt(wg2, *surf2, scale_factor=sf2)
    uf2 = sample_2d_pairs(rng2, 1000, (400.0, 1600.0), (-100.0, 100.0), (12.0, 72.0), (105.0, 175.0), UNSEEN_FREQS_2D)
    ds2_uf_fwd = eval_gt(wg2, *uf2, scale_factor=sf2)
    ds2_uf_rev = eval_gt(wg2, uf2[3], uf2[4], uf2[5], uf2[0], uf2[1], uf2[2], uf2[6], scale_factor=sf2)

    s2_runs = []
    for seed in SEEDS:
        m = make_free_sym()
        m, dt = train_sim_free_sym(m, ds2_tr, epochs=220, batch_size=256, lr=3e-3, seed=seed)
        eps_rec, eps_bc = audit_sim_physics(m)
        s2_runs.append({
            "seed": seed, "train_time_s": dt, "eps_recip": eps_rec, "eps_bc": eps_bc,
            "fwd": eval_sim_model(m, ds2_fwd),
            "rev": eval_sim_model(m, ds2_rev),
            "surf": eval_sim_model(m, ds2_surf),
            "unseen_fwd": eval_sim_model(m, ds2_uf_fwd),
            "unseen_rev": eval_sim_model(m, ds2_uf_rev),
        })
    s2_sm = summarize_nested(s2_runs)
    s2_entry = {"params": count_parameters(make_free_sym()), "runs": s2_runs, "summary": s2_sm}
    summary_all["s2"]["Free-Modal (+DataAug, +Sym)"] = s2_entry
    print(f"  Free-Modal (+DataAug, +Sym) | Fwd L2={s2_sm['fwd']['rel_l2_mean']:.3f} Coh={s2_sm['fwd']['coh_mean']:.3f} TL={s2_sm['fwd']['tl_mae_db_mean']:.2f}dB Ph={s2_sm['fwd']['phase_mae_rad_mean']:.3f} | "
          f"Rev Coh={s2_sm['rev']['coh_mean']:.3f} | Surf L2={s2_sm['surf']['rel_l2_mean']:.3f} | "
          f"UnseenF(F/R)={s2_sm['unseen_fwd']['coh_mean']:.3f}/{s2_sm['unseen_rev']['coh_mean']:.3f} | "
          f"Rec={s2_sm['eps_recip_mean']:.1e} BC={s2_sm['eps_bc_mean']:.1e} | T={s2_sm['train_time_s_mean']:.1f}s", flush=True)

    with open("results/sim_s2_2d_sloping.json") as f:
        s2_json = json.load(f)
    s2_json["models"]["Free-Modal (+DataAug, +Sym)"] = s2_entry
    with open("results/sim_s2_2d_sloping.json", "w") as f:
        json.dump(s2_json, f, indent=2)

    # ==================== 2. S3: 3D UNDULATING BATHYMETRY ====================
    print("\n================ S3: Free-Modal (+DataAug, +Sym) on 3D Undulating (N=2k/5k/10k, 3 Seeds) ================", flush=True)
    all_f3 = sorted(TRAIN_FREQS_3D + UNSEEN_FREQS_3D)
    wg3 = Undulating3DWaveguide(all_f3, dz=0.5)
    rng3 = np.random.default_rng(7777)
    tr3 = sample_3d_deployment(rng3, 10000, TRAIN_FREQS_3D)
    ds3_tr10k = eval_gt_3d(wg3, *tr3, scale_factor=None)
    sf3 = ds3_tr10k["scale_factor"]
    fwd3 = sample_3d_deployment(rng3, 1000, TRAIN_FREQS_3D)
    ds3_fwd = eval_gt_3d(wg3, *fwd3, scale_factor=sf3)
    ds3_rev = eval_gt_3d(wg3, fwd3[3], fwd3[4], fwd3[5], fwd3[0], fwd3[1], fwd3[2], fwd3[6], scale_factor=sf3)
    uf3 = sample_3d_deployment(rng3, 1000, UNSEEN_FREQS_3D)
    ds3_uf_fwd = eval_gt_3d(wg3, *uf3, scale_factor=sf3)
    ds3_uf_rev = eval_gt_3d(wg3, uf3[3], uf3[4], uf3[5], uf3[0], uf3[1], uf3[2], uf3[6], scale_factor=sf3)

    with open("results/sim_s3_3d_undulating.json") as f:
        s3_json = json.load(f)

    for n_budget, bs_base, epochs in [(2000, 128, 160), (5000, 256, 160), (10000, 512, 160)]:
        b_key = f"{n_budget}"
        ds_sub = {k: (v[:n_budget] if isinstance(v, np.ndarray) else v) for k, v in ds3_tr10k.items()}
        runs = []
        for seed in SEEDS:
            m = make_free_sym()
            m, dt = train_sim_free_sym(m, ds_sub, epochs=epochs, batch_size=bs_base, lr=3e-3, seed=seed)
            eps_rec, eps_bc = audit_sim_physics(m)
            runs.append({
                "seed": seed, "train_time_s": dt, "eps_recip": eps_rec, "eps_bc": eps_bc,
                "fwd": eval_sim_model(m, ds3_fwd),
                "rev": eval_sim_model(m, ds3_rev),
                "unseen_fwd": eval_sim_model(m, ds3_uf_fwd),
                "unseen_rev": eval_sim_model(m, ds3_uf_rev),
            })
        sm = summarize_nested(runs)
        entry = {"params": count_parameters(make_free_sym()), "runs": runs, "summary": sm}
        s3_json["budgets_results"][b_key]["Free-Modal (+DataAug, +Sym)"] = entry
        summary_all["s3"][b_key] = entry
        print(f"  [N={n_budget:5d}] Free-Modal (+DataAug, +Sym) | Fwd L2={sm['fwd']['rel_l2_mean']:.3f} Coh={sm['fwd']['coh_mean']:.3f} "
              f"TL={sm['fwd']['tl_mae_db_mean']:.2f}dB Ph={sm['fwd']['phase_mae_rad_mean']:.3f} | "
              f"Rev Coh={sm['rev']['coh_mean']:.3f} | UnseenF(F/R)={sm['unseen_fwd']['coh_mean']:.3f}/{sm['unseen_rev']['coh_mean']:.3f} | "
              f"Rec={sm['eps_recip_mean']:.1e} | T={sm['train_time_s_mean']:.1f}s", flush=True)
        with open("results/sim_s3_3d_undulating.json", "w") as f:
            json.dump(s3_json, f, indent=2)

    # Print training time comparison from S3-v5 JSON
    print("\n--- S3 Training Time Comparison (N=10,000, mean s/seed) ---")
    for mname, md in s3_json["budgets_results"]["10000"].items():
        print(f"  {mname:28s} | train_time = {md['summary']['train_time_s_mean']:.1f} s/seed")

    with open("results/sim_free_sym_summary.json", "w") as f:
        json.dump(summary_all, f, indent=2)
    print("\nSaved results/sim_free_sym_summary.json and merged into S2/S3 JSONs.", flush=True)


if __name__ == "__main__":
    main()
