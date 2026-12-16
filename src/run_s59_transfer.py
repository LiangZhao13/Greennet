"""
P1-3: Independent Sea-Trial Event S59 Validation (SWellEx-96 Event S59: Loud Interferer + Turning Loop).
Evaluates ALL models across 3 seeds (42, 123, 2026) under two strict protocols:
  1. Zero-Shot (S5 -> S59): Freeze S5-trained models (and S5-calibrated FD-NM), test directly on S59 (0% S59 data).
  2. Few-Shot  (S5 -> S59): Equal ~14.4% S59 calibration budget (28 windows, 20s guard buffers on both sides,
     110 strictly disjoint blind test windows including the last 25-min turning loop, 50 fine-tuning epochs).

Saves full results to results/bench_s59.json.
"""
import json
import os
import time
import numpy as np
import torch

from src.physics_normal_mode import SwellEx96NormalModeSolver, apply_tow_layback
from src.models import FourierMLP, SIRENNet, DeepONet, HRGNet, count_parameters
from src.dataset_and_eval import build_swellex96_split, train_model, evaluate_model
from src.run_nm_baselines import eval_fd_nm_config
from src.run_benchmark_v2 import safe_name, summarize_seeds

SEEDS = [42, 123, 2026]


def main():
    torch.set_num_threads(2)
    os.makedirs("results", exist_ok=True)
    s59_npz = "data/swellex96/swellex96_s59_vla.npz"

    split_zs = build_swellex96_split(s59_npz, mode="s59_zeroshot", snr_thresh=6.0)
    split_fs = build_swellex96_split(s59_npz, mode="s59_fewshot", snr_thresh=6.0)
    print(f"S59 Zero-Shot: Test={len(split_zs['test']['r'])}, TestWins={len(split_zs['test_win_indices'])}", flush=True)
    print(f"S59 Few-Shot : CalibTrain={len(split_fs['train']['r'])} ({len(np.unique(split_fs['train']['w_idx']))} wins), "
          f"BlindTest={len(split_fs['test']['r'])} ({len(split_fs['test_win_indices'])} wins)", flush=True)

    with open("results/nm_baselines.json") as f:
        nm_s5_cal = json.load(f)["baselines"]["NM-Calibrated (dz=0.5m)"]

    out = {"seeds": SEEDS, "zero_shot": {}, "few_shot": {}}

    # Physical FD-NM baselines on S59 (Zero-Shot: Nominal & S5-Calibrated)
    print("\n================ S59 ZERO-SHOT (FROZEN S5 MODELS -> S59) ================", flush=True)
    nm_nom_zs = eval_fd_nm_config(split_zs, water_depth=216.5, dz=0.5, eval_split="test", eval_mfp=True)
    nm_nom_zs.pop("track_deep", None); nm_nom_zs.pop("track_shallow", None)
    out["zero_shot"]["NM-Nominal (dz=0.5m)"] = {"runs": [nm_nom_zs], "summary": summarize_seeds([nm_nom_zs])}

    nm_cal_zs = eval_fd_nm_config(
        split_zs, water_depth=nm_s5_cal["water_depth"], dz=0.5, dc_sed=nm_s5_cal["dc_sed"],
        tilt_x_deg=nm_s5_cal["tilt_x_deg"], tilt_y_deg=nm_s5_cal["tilt_y_deg"],
        tow_deep_m=nm_s5_cal["tow_deep_m"], tow_shallow_m=nm_s5_cal["tow_shallow_m"],
        eval_split="test", eval_mfp=True,
    )
    nm_cal_zs.pop("track_deep", None); nm_cal_zs.pop("track_shallow", None)
    out["zero_shot"]["NM-Calibrated (S5->S59)"] = {"runs": [nm_cal_zs], "summary": summarize_seeds([nm_cal_zs])}

    for label, r in [("NM-Nominal (dz=0.5m)", nm_nom_zs), ("NM-Calibrated (S5->S59)", nm_cal_zs)]:
        print(f"{label:24s} | Coh={r['coh_all']:.4f} (D:{r['coh_deep']:.4f}/S:{r['coh_shallow']:.4f}) | "
              f"D: med={r['mfp_deep_pos_median']:4.0f}m S200={r['mfp_deep_succ200']:5.1f}% >1k={r['mfp_deep_gt1km']:4.1f}% | "
              f"S: med={r['mfp_shallow_pos_median']:4.0f}m S200={r['mfp_shallow_succ200']:5.1f}% >1k={r['mfp_shallow_gt1km']:4.1f}%", flush=True)

    # Same NM baselines evaluated on the Few-Shot blind test subset for apples-to-apples comparison
    nm_cal_fs_ref = eval_fd_nm_config(
        split_fs, water_depth=nm_s5_cal["water_depth"], dz=0.5, dc_sed=nm_s5_cal["dc_sed"],
        tilt_x_deg=nm_s5_cal["tilt_x_deg"], tilt_y_deg=nm_s5_cal["tilt_y_deg"],
        tow_deep_m=nm_s5_cal["tow_deep_m"], tow_shallow_m=nm_s5_cal["tow_shallow_m"],
        eval_split="test", eval_mfp=True,
    )
    nm_cal_fs_ref.pop("track_deep", None); nm_cal_fs_ref.pop("track_shallow", None)
    out["few_shot"]["NM-Calibrated (S5->S59)"] = {"runs": [nm_cal_fs_ref], "summary": summarize_seeds([nm_cal_fs_ref])}

    configs = [
        ("Fourier-MLP",    lambda: FourierMLP(hidden_dim=92, n_blocks=2, n_freqs=8, max_freq_pow=5.5), "standard"),
        ("SIREN",          lambda: SIRENNet(hidden_dim=120, n_layers=4, omega_0=10.0), "standard"),
        ("Soft-Recip Net", lambda: FourierMLP(hidden_dim=92, n_blocks=2, n_freqs=8, max_freq_pow=5.5), "soft_recip"),
        ("Cond-OceanPINN", lambda: FourierMLP(hidden_dim=92, n_blocks=2, n_freqs=8, max_freq_pow=5.5), "ocean_pinn"),
        ("DeepONet",       lambda: DeepONet(hidden_dim=84, latent_modes=40, n_freqs=6), "standard"),
        ("HR-GNet",        lambda: HRGNet(arch="adiabatic", hidden_dim=80, z_dim=56, n_modes=36, n_blocks=2, modal_recip_mode="hard", use_complex_modes=False), "standard"),
    ]

    # 1. Zero-Shot evaluation of all 6 neural models (3 seeds)
    for name, factory, mtype in configs:
        zs_runs = []
        for seed in SEEDS:
            model = factory()
            ckpt = f"checkpoints/s5_{safe_name(name)}_seed{seed}.pt"
            model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
            m = evaluate_model(model, split_zs, eval_mfp=True, return_mfp_tracks=False)
            m["seed"] = seed
            zs_runs.append(m)
        summ = summarize_seeds(zs_runs)
        out["zero_shot"][name] = {"runs": zs_runs, "summary": summ}
        print(f"{name:24s} | Coh={summ['coh_all_mean']:.4f}±{summ['coh_all_std']:.4f} "
              f"(D:{summ['coh_deep_mean']:.4f}/S:{summ['coh_shallow_mean']:.4f}) | "
              f"D: med={summ['mfp_deep_pos_median_mean']:4.0f}m S200={summ['mfp_deep_succ200_mean']:5.1f}% >1k={summ['mfp_deep_gt1km_mean']:4.1f}% | "
              f"S: med={summ['mfp_shallow_pos_median_mean']:4.0f}m S200={summ['mfp_shallow_succ200_mean']:5.1f}% >1k={summ['mfp_shallow_gt1km_mean']:4.1f}%", flush=True)

    # 2. Few-Shot fine-tuning (equal budget: 28 S59 calib windows, 50 epochs, lr=1.5e-3)
    print("\n================ S59 FEW-SHOT (14.4% S59 CALIB -> 110 BLIND WINS) ================", flush=True)
    print(f"{'NM-Calibrated (S5->S59)':24s} | Coh={nm_cal_fs_ref['coh_all']:.4f} (D:{nm_cal_fs_ref['coh_deep']:.4f}/S:{nm_cal_fs_ref['coh_shallow']:.4f}) | "
          f"D: med={nm_cal_fs_ref['mfp_deep_pos_median']:4.0f}m S200={nm_cal_fs_ref['mfp_deep_succ200']:5.1f}% >1k={nm_cal_fs_ref['mfp_deep_gt1km']:4.1f}% | "
          f"S: med={nm_cal_fs_ref['mfp_shallow_pos_median']:4.0f}m S200={nm_cal_fs_ref['mfp_shallow_succ200']:5.1f}% >1k={nm_cal_fs_ref['mfp_shallow_gt1km']:4.1f}%", flush=True)

    for name, factory, mtype in configs:
        fs_runs = []
        for seed in SEEDS:
            model = factory()
            ckpt = f"checkpoints/s5_{safe_name(name)}_seed{seed}.pt"
            model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
            model, dt = train_model(
                model, split_fs, model_type=mtype, epochs=50, batch_size=128,
                lr=1.5e-3, weight_decay=5e-4, w_sl=0.0, use_freq_curriculum=False, seed=seed,
            )
            m = evaluate_model(model, split_fs, eval_mfp=True, return_mfp_tracks=True)
            # Compute turning-loop (t_min >= 40 min) subset metrics
            td = m.pop("track_deep")
            ts = m.pop("track_shallow")
            td_turn = np.array([r[4] for r in td if r[1] >= 40.0])
            ts_turn = np.array([r[4] for r in ts if r[1] >= 40.0])
            m["turn_deep_s200"] = float(100.0 * np.mean(td_turn < 200.0)) if len(td_turn) else float("nan")
            m["turn_deep_med"] = float(np.median(td_turn)) if len(td_turn) else float("nan")
            m["turn_shallow_s200"] = float(100.0 * np.mean(ts_turn < 200.0)) if len(ts_turn) else float("nan")
            m["turn_shallow_med"] = float(np.median(ts_turn)) if len(ts_turn) else float("nan")
            m["seed"] = seed
            m["ft_time_s"] = dt
            fs_runs.append(m)
        summ = summarize_seeds(fs_runs)
        out["few_shot"][name] = {"runs": fs_runs, "summary": summ}
        print(f"{name:24s} | Coh={summ['coh_all_mean']:.4f}±{summ['coh_all_std']:.4f} "
              f"(D:{summ['coh_deep_mean']:.4f}/S:{summ['coh_shallow_mean']:.4f}) | "
              f"D: med={summ['mfp_deep_pos_median_mean']:4.0f}m S200={summ['mfp_deep_succ200_mean']:5.1f}% >1k={summ['mfp_deep_gt1km_mean']:4.1f}% (Turn:{summ['turn_deep_s200_mean']:4.1f}%) | "
              f"S: med={summ['mfp_shallow_pos_median_mean']:4.0f}m S200={summ['mfp_shallow_succ200_mean']:5.1f}% >1k={summ['mfp_shallow_gt1km_mean']:4.1f}% | "
              f"Rec={summ['eps_recip_mean']:.1e}", flush=True)

        with open("results/bench_s59.json", "w") as f:
            json.dump(out, f, indent=2)

    print("Saved results/bench_s59.json", flush=True)


if __name__ == "__main__":
    main()
