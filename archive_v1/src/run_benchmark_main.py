"""
Fair 3-Seed SWellEx-96 Real Sea-Trial Benchmark Runner.
Supports --mode in {"lro", "lro_sparse30", "lfo"}.

Compares:
  - Classic Physical Baseline : Normal-Mode (KRAKEN-equivalent Sturm-Liouville solver)
  - Baseline 1                : Fourier-MLP (Tancik et al., NeurIPS 2020)
  - Baseline 2                : SIREN (Sitzmann et al., NeurIPS 2020)
  - Baseline 3                : Soft-Recip Net (Versa 2025 / JASA 2026 soft reciprocity + BC paradigm)
  - Baseline 4                : Cond-OceanPINN (Helmholtz PDE + soft BC PINN paradigm)
  - Baseline 5                : DeepONet (Lu et al., Nature Machine Intelligence 2021)
  - Proposed                  : HR-GNet (Hard-Reciprocity Adiabatic Modal GreenNet)
"""
import argparse
import json
import os
import time
import numpy as np
import torch

from src.physics_normal_mode import SwellEx96NormalModeSolver
from src.models import FourierMLP, SIRENNet, DeepONet, HRGNet, count_parameters
from src.dataset_and_eval import build_swellex96_split, train_model, evaluate_model

SEEDS = [42, 123, 2026]


def eval_normal_mode(split_data, eval_mfp: bool = True):
    solver = SwellEx96NormalModeSolver(
        split_data["ssp_z"], split_data["ssp_c"], water_depth=216.5, dz=1.0, z_max=420.0
    )
    te = split_data["test"]
    vla_depths = split_data["vla_depths"]
    all_freqs = split_data["all_freqs"]
    x_grid, y_grid, r_grid = split_data["x_s_m"], split_data["y_s_m"], split_data["ranges_m"]
    t_grid = split_data["t_min"]
    csd, snr_db, test_wins = split_data["csd"], split_data["snr_db"], split_data["test_win_indices"]

    N = len(te["r"])
    cohs = np.zeros(N, dtype=np.float64)
    tl_prof = np.zeros(N, dtype=np.float64)
    for fi in np.unique(te["f_idx"]):
        idx = np.where(te["f_idx"] == fi)[0]
        rep = solver.replica_grid(te["r"][idx], np.array([float(te["z_s"][idx[0]])]), vla_depths, float(all_freqs[fi]))[:, 0, :].conj()
        rn = rep / (np.linalg.norm(rep, axis=1, keepdims=True) + 1e-12)
        for k, ii in enumerate(idx):
            R = te["R_real"][ii] + 1j * te["R_imag"][ii]
            cohs[ii] = float(np.real(rn[k].conj() @ R @ rn[k]))
            ap = -20.0 * np.log10(np.abs(rep[k]) + 1e-12)
            ao = -20.0 * np.log10(np.hypot(te["p_obs_ri"][ii, :, 0], te["p_obs_ri"][ii, :, 1]) + 1e-12)
            tl_prof[ii] = float(np.mean(np.abs((ap - ap.mean()) - (ao - ao.mean()))))

    is_d = te["z_s"] > 30.0
    res = {
        "params": 0,
        "train_time_s": 0.0,
        "coh_all": float(np.mean(cohs)),
        "coh_deep": float(np.mean(cohs[is_d])),
        "coh_shallow": float(np.mean(cohs[~is_d])),
        "tl_prof_mae_db": float(np.mean(tl_prof)),
        "eps_recip": 0.0,
        "eps_bc": 0.0,
    }

    if eval_mfp:
        solver._mode_cache.clear()
        t0 = time.perf_counter()
        reps = {}
        for fi, f_hz in enumerate(all_freqs):
            P = solver.replica_grid(r_grid, np.array([9.0, 54.0]), vla_depths, float(f_hz)).conj()
            P = P / (np.linalg.norm(P, axis=-1, keepdims=True) + 1e-12)
            reps[fi] = P
        lat_22f = (time.perf_counter() - t0) * 1000.0

        solver._mode_cache.clear()
        z_full = np.linspace(2.0, 200.0, 50)
        t1 = time.perf_counter()
        _ = solver.replica_grid(r_grid, z_full, vla_depths, 112.0)
        lat_fg = (time.perf_counter() - t1) * 1000.0

        pos_d, zd, msl_d, tr_d = [], [], [], []
        pos_s, zs, msl_s, tr_s = [], [], [], []
        for w in test_wins:
            vd = [fi for fi in range(13) if snr_db[w, fi] > 6.0]
            if len(vd) >= 5:
                amb = sum(np.real(np.einsum("tze,ef,tzf->tz", reps[fi].conj(), csd[w, fi] / (np.real(np.trace(csd[w, fi])) + 1e-12), reps[fi])) for fi in vd) / len(vd)
                it, iz = np.unravel_index(np.argmax(amb), amb.shape)
                pe = float(np.hypot(x_grid[it] - x_grid[w], y_grid[it] - y_grid[w]))
                pos_d.append(pe)
                zd.append(1.0 if iz == 1 else 0.0)
                prof = amb[:, iz]
                sl = float(np.max(prof[np.hypot(x_grid - x_grid[it], y_grid - y_grid[it]) > 250.0])) + 1e-12
                msl_d.append(10.0 * np.log10(max(float(prof[it]) / sl, 1e-6)))
                tr_d.append((float(t_grid[w]), float(r_grid[w]), float(r_grid[it]), pe, float(prof[it])))

            vs = [fi for fi in range(13, 22) if snr_db[w, fi] > 6.0]
            if len(vs) >= 4:
                amb = sum(np.real(np.einsum("tze,ef,tzf->tz", reps[fi].conj(), csd[w, fi] / (np.real(np.trace(csd[w, fi])) + 1e-12), reps[fi])) for fi in vs) / len(vs)
                it, iz = np.unravel_index(np.argmax(amb), amb.shape)
                pe = float(np.hypot(x_grid[it] - x_grid[w], y_grid[it] - y_grid[w]))
                pos_s.append(pe)
                zs.append(1.0 if iz == 0 else 0.0)
                prof = amb[:, iz]
                sl = float(np.max(prof[np.hypot(x_grid - x_grid[it], y_grid - y_grid[it]) > 250.0])) + 1e-12
                msl_s.append(10.0 * np.log10(max(float(prof[it]) / sl, 1e-6)))
                tr_s.append((float(t_grid[w]), float(r_grid[w]), float(r_grid[it]), pe, float(prof[it])))

        pos_d, pos_s = np.array(pos_d), np.array(pos_s)
        pos_all = np.concatenate([pos_d, pos_s])
        res.update({
            "mfp_deep_pos_mae": float(np.mean(pos_d)),
            "mfp_deep_pos_rmse": float(np.sqrt(np.mean(pos_d ** 2))),
            "mfp_deep_succ200": float(100.0 * np.mean(pos_d < 200.0)),
            "mfp_deep_succ100": float(100.0 * np.mean(pos_d < 100.0)),
            "mfp_deep_z_acc": float(100.0 * np.mean(zd)),
            "mfp_deep_msl_db": float(np.mean(msl_d)),
            "mfp_shallow_pos_mae": float(np.mean(pos_s)),
            "mfp_shallow_pos_rmse": float(np.sqrt(np.mean(pos_s ** 2))),
            "mfp_shallow_succ200": float(100.0 * np.mean(pos_s < 200.0)),
            "mfp_shallow_succ100": float(100.0 * np.mean(pos_s < 100.0)),
            "mfp_shallow_z_acc": float(100.0 * np.mean(zs)),
            "mfp_shallow_msl_db": float(np.mean(msl_s)),
            "mfp_overall_pos_mae": float(np.mean(pos_all)),
            "mfp_overall_succ200": float(100.0 * np.mean(pos_all < 200.0)),
            "lat_22f_ms": lat_22f,
            "lat_fullgrid_1f_ms": lat_fg,
            "track_deep": tr_d,
            "track_shallow": tr_s,
        })
    return res


def summarize_seeds(seed_runs):
    keys = [k for k in seed_runs[0].keys() if not k.startswith("track_")]
    summary = {}
    for k in keys:
        vals = [r[k] for r in seed_runs if isinstance(r[k], (int, float)) and not np.isnan(r[k])]
        if vals:
            summary[k + "_mean"] = float(np.mean(vals))
            summary[k + "_std"] = float(np.std(vals))
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, required=True, choices=["lro", "lro_sparse30", "lfo"])
    parser.add_argument("--epochs", type=int, default=110)
    args = parser.parse_args()

    torch.set_num_threads(2)
    os.makedirs("results", exist_ok=True)
    npz_path = "data/swellex96/swellex96_s5_vla.npz"
    split = build_swellex96_split(npz_path, mode=args.mode, snr_thresh=6.0)
    eval_mfp = (args.mode != "lfo")

    print(f"\n================ SWellEx-96 {args.mode.upper()} 3-SEED BENCHMARK ================", flush=True)
    print(f"Train={len(split['train']['r'])}, Test={len(split['test']['r'])}, TestWins={len(split['test_win_indices'])}", flush=True)

    out_json = f"results/bench_{args.mode}.json"
    if os.path.exists(out_json):
        with open(out_json, "r") as f:
            results = json.load(f)
    else:
        results = {"mode": args.mode, "seeds": SEEDS, "models": {}}
    tracks_path = "results/mfp_tracks_lro.json"
    if eval_mfp and args.mode == "lro" and os.path.exists(tracks_path):
        with open(tracks_path, "r") as f:
            tracks_saved = json.load(f)
    else:
        tracks_saved = {}

    nm = eval_normal_mode(split, eval_mfp=eval_mfp)
    if eval_mfp:
        tracks_saved["Normal-Mode"] = {"deep": nm.pop("track_deep"), "shallow": nm.pop("track_shallow")}
    results["models"]["Normal-Mode"] = {"runs": [nm], "summary": summarize_seeds([nm])}
    print(f"{'Normal-Mode':15s} | Coh={nm['coh_all']:.4f} (D:{nm['coh_deep']:.4f}/S:{nm['coh_shallow']:.4f}) | TL_p={nm['tl_prof_mae_db']:.2f}dB | Rec=0.0e+00 | BC=0.0e+00"
          + (f" | MFP_D={nm['mfp_deep_pos_mae']:.0f}m(S200={nm['mfp_deep_succ200']:.1f}%) | MFP_S={nm['mfp_shallow_pos_mae']:.0f}m(S200={nm['mfp_shallow_succ200']:.1f}%) | FG={nm['lat_fullgrid_1f_ms']:.1f}ms" if eval_mfp else ""), flush=True)

    configs = [
        ("Fourier-MLP",    lambda: FourierMLP(hidden_dim=92, n_blocks=2, n_freqs=8, max_freq_pow=5.5), "standard"),
        ("SIREN",          lambda: SIRENNet(hidden_dim=120, n_layers=4, omega_0=10.0), "standard"),
        ("Soft-Recip Net", lambda: FourierMLP(hidden_dim=92, n_blocks=2, n_freqs=8, max_freq_pow=5.5), "soft_recip"),
        ("Cond-OceanPINN", lambda: FourierMLP(hidden_dim=92, n_blocks=2, n_freqs=8, max_freq_pow=5.5), "ocean_pinn"),
        ("DeepONet",       lambda: DeepONet(hidden_dim=84, latent_modes=40, n_freqs=6), "standard"),
        ("HR-GNet",        lambda: HRGNet(arch="adiabatic", hidden_dim=80, z_dim=56, n_modes=36, n_blocks=2), "standard"),
    ]

    for name, factory, mtype in configs:
        if name in results["models"] and len(results["models"][name]["runs"]) == len(SEEDS):
            print(f"{name:15s} | [cached]", flush=True)
            continue
        seed_runs = []
        for s_idx, seed in enumerate(SEEDS):
            torch.manual_seed(seed)
            model = factory()
            n_p = count_parameters(model)
            model, tr_s = train_model(
                model, split, model_type=mtype, epochs=args.epochs, batch_size=128,
                lr=2.5e-3, weight_decay=5e-4,
                use_freq_curriculum=(name == "HR-GNet"), seed=seed,
            )
            m = evaluate_model(model, split, eval_mfp=eval_mfp, return_mfp_tracks=(eval_mfp and s_idx == 0))
            m["params"] = n_p
            m["train_time_s"] = tr_s
            if eval_mfp and s_idx == 0:
                tracks_saved[name] = {"deep": m.pop("track_deep"), "shallow": m.pop("track_shallow")}
            seed_runs.append(m)

        summ = summarize_seeds(seed_runs)
        results["models"][name] = {"runs": seed_runs, "summary": summ}
        msg = (f"{name:15s} | p={seed_runs[0]['params']:5d} | Coh={summ['coh_all_mean']:.4f}±{summ['coh_all_std']:.4f} "
               f"(D:{summ['coh_deep_mean']:.4f}/S:{summ['coh_shallow_mean']:.4f}) | TL_p={summ['tl_prof_mae_db_mean']:.2f}dB | "
               f"Rec={summ['eps_recip_mean']:.1e} | BC={summ['eps_bc_mean']:.1e}")
        if eval_mfp:
            msg += (f" | MFP_D={summ['mfp_deep_pos_mae_mean']:.0f}m(S200={summ['mfp_deep_succ200_mean']:.1f}%,MSL={summ['mfp_deep_msl_db_mean']:.2f}dB) "
                    f"| MFP_S={summ['mfp_shallow_pos_mae_mean']:.0f}m(S200={summ['mfp_shallow_succ200_mean']:.1f}%) "
                    f"| FG={summ['lat_fullgrid_1f_ms_mean']:.1f}ms")
        print(msg, flush=True)
        with open(out_json, "w") as f:
            json.dump(results, f, indent=2)
        if eval_mfp and args.mode == "lro":
            with open(tracks_path, "w") as f:
                json.dump(tracks_saved, f, indent=2)
    print(f"All models saved to {out_json}", flush=True)

    if eval_mfp and args.mode == "lro":
        with open("results/mfp_tracks_lro.json", "w") as f:
            json.dump(tracks_saved, f, indent=2)
        print("Saved results/mfp_tracks_lro.json", flush=True)


if __name__ == "__main__":
    main()
