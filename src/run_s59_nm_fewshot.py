"""
Round 3 Fix 3:
  1. Fair Physical Baseline on S59 Few-Shot: NM-Calibrated-S59-FewShot
     Calibrates FD-NM (H_eff, dc_sed, tilt_x, tilt_y, tow_deep, tow_shallow) strictly
     on the EXACT same 28 S59 calibration windows (split_fs["train"]) as neural models,
     then evaluates blindly on the EXACT same 111 disjoint S59 blind test windows
     (including turning-segment t >= 40 min metrics) at dz=0.5m and dz=0.25m.
  2. True Unseen Turning-Track Extrapolation Audit:
     Uses 28 calibration windows strictly from the straight leg (t < 38 min) and evaluates
     on the 100% unseen turning loop (t >= 40 min) for NM-Calibrated, DeepONet (+Curr),
     and HR-GNet (+Curr) across 3 seeds, clearly contrasting sparse-calibrated turning
     reconstruction vs completely unseen turning-track extrapolation.

Saves results to results/s59_nm_fewshot.json.
"""
import json
import os
import numpy as np
import torch

from src.models import DeepONet, HRGNet
from src.dataset_and_eval import build_swellex96_split, train_model, evaluate_model
from src.run_nm_baselines import calibrate_nm_on_train, eval_fd_nm_config
from src.run_benchmark_v2 import summarize_seeds

SEEDS = [42, 123, 2026]

def unpack_cal(res_tuple):
    vals, best_coh = res_tuple
    return {
        "water_depth": float(vals[0]),
        "dc_sed": float(vals[1]),
        "tilt_x_deg": float(vals[2]),
        "tilt_y_deg": float(vals[3]),
        "tow_deep_m": float(vals[4]),
        "tow_shallow_m": float(vals[5]),
        "train_coh": float(best_coh),
    }



def add_nm_turn_metrics(res):
    td = res.pop("track_deep", [])
    ts = res.pop("track_shallow", [])
    # eval_fd_nm_config track tuple: (t_min, r_true, r_pred, pos_err, coh)
    td_turn = np.array([r[3] for r in td if r[0] >= 40.0])
    ts_turn = np.array([r[3] for r in ts if r[0] >= 40.0])
    res["turn_deep_s200"] = float(100.0 * np.mean(td_turn < 200.0)) if len(td_turn) else float("nan")
    res["turn_deep_med"] = float(np.median(td_turn)) if len(td_turn) else float("nan")
    res["turn_deep_gt1km"] = float(100.0 * np.mean(td_turn > 1000.0)) if len(td_turn) else float("nan")
    res["turn_shallow_s200"] = float(100.0 * np.mean(ts_turn < 200.0)) if len(ts_turn) else float("nan")
    res["turn_shallow_med"] = float(np.median(ts_turn)) if len(ts_turn) else float("nan")
    res["turn_shallow_gt1km"] = float(100.0 * np.mean(ts_turn > 1000.0)) if len(ts_turn) else float("nan")
    res["n_turn_deep"] = int(len(td_turn))
    res["n_turn_shallow"] = int(len(ts_turn))
    return res


def build_straight_to_turn_split(npz_path: str, snr_thresh: float = 6.0):
    """
    28 calibration windows strictly from the straight leg (t_min < 38.0 min),
    tested blindly on 100% unseen turning-loop windows (t_min >= 40.0 min).
    """
    base = build_swellex96_split(npz_path, mode="s59_zeroshot", snr_thresh=snr_thresh)
    data = np.load(npz_path)
    t_min = data["t_min"]
    snr_db = data["snr_db"]
    n_win, n_freq = snr_db.shape

    straight_wins = np.where(t_min < 38.0)[0]
    # Pick 28 evenly spaced windows strictly inside t < 38 min
    calib_idx = np.linspace(0, len(straight_wins) - 1, 28, dtype=int)
    train_wins = set(int(straight_wins[i]) for i in calib_idx)
    test_wins = set(int(w) for w in np.where(t_min >= 40.0)[0])

    valid_snr = snr_db > snr_thresh
    train_mask = np.zeros((n_win, n_freq), dtype=bool)
    test_mask = np.zeros((n_win, n_freq), dtype=bool)
    for w in train_wins:
        train_mask[w, :] = valid_snr[w, :]
    for w in test_wins:
        test_mask[w, :] = valid_snr[w, :]

    all_freqs = data["all_freqs"]
    source_depths = data["source_depths"]
    ranges_m = data["ranges_m"]
    x_s_m = data["x_s_m"]
    y_s_m = data["y_s_m"]
    csd = data["csd"]
    def pack(mask):
        ws, fs = np.where(mask)
        R = csd[ws, fs]
        tr = np.real(np.trace(R, axis1=1, axis2=2))[:, None, None] + 1e-12
        R_norm = R / tr
        eigvals, eigvecs = np.linalg.eigh(R)
        lam_max = np.maximum(eigvals[:, -1], 0.0)
        p_obs = eigvecs[:, :, -1] * np.sqrt(lam_max)[:, None]
        return {
            "w_idx": ws.astype(np.int64),
            "f_idx": fs.astype(np.int64),
            "x_s": x_s_m[ws].astype(np.float32),
            "y_s": y_s_m[ws].astype(np.float32),
            "r": ranges_m[ws].astype(np.float32),
            "z_s": source_depths[fs].astype(np.float32),
            "f": all_freqs[fs].astype(np.float32),
            "t_min": t_min[ws].astype(np.float32),
            "R_real": np.real(R_norm).astype(np.float32),
            "R_imag": np.imag(R_norm).astype(np.float32),
            "p_obs_ri": np.stack([np.real(p_obs), np.imag(p_obs)], axis=-1).astype(np.float32),
            "snr_db": snr_db[ws, fs].astype(np.float32),
        }

    return {
        "train": pack(train_mask),
        "test": pack(test_mask),
        "vla_depths": base["vla_depths"],
        "ssp_z": base["ssp_z"],
        "ssp_c": base["ssp_c"],
        "all_freqs": base["all_freqs"],
        "ranges_m": base["ranges_m"],
        "x_s_m": base["x_s_m"],
        "y_s_m": base["y_s_m"],
        "t_min": base["t_min"],
        "csd": base["csd"],
        "snr_db": base["snr_db"],
        "test_win_indices": np.unique(np.where(test_mask)[0]),
    }


def main():
    torch.set_num_threads(2)
    os.makedirs("results", exist_ok=True)
    s59_npz = "data/swellex96/swellex96_s59_vla.npz"

    # =========================================================================
    # PART 1: NM-Calibrated-S59-FewShot (exact same 28 calib -> 111 blind wins)
    # =========================================================================
    split_fs = build_swellex96_split(s59_npz, mode="s59_fewshot", snr_thresh=6.0)
    print(f"=== PART 1: NM-Calibrated-S59-FewShot (Calib={len(np.unique(split_fs['train']['w_idx']))} wins -> Blind={len(split_fs['test_win_indices'])} wins) ===", flush=True)

    # Check how many calib windows fall inside t >= 40 min turning segment
    calib_wins = np.unique(split_fs["train"]["w_idx"])
    n_calib_turn = int(np.sum(split_fs["t_min"][calib_wins] >= 40.0))
    print(f"  Uniform Few-Shot calib windows in turning loop (t>=40m): {n_calib_turn}/{len(calib_wins)}", flush=True)

    cal_params = unpack_cal(calibrate_nm_on_train(split_fs, dz=0.5))
    print(f"  Calibrated S59 Few-Shot params: {cal_params}", flush=True)

    nm_fs_05 = eval_fd_nm_config(
        split_fs,
        water_depth=cal_params["water_depth"], dz=0.5, dc_sed=cal_params["dc_sed"],
        tilt_x_deg=cal_params["tilt_x_deg"], tilt_y_deg=cal_params["tilt_y_deg"],
        tow_deep_m=cal_params["tow_deep_m"], tow_shallow_m=cal_params["tow_shallow_m"],
        eval_split="test", eval_mfp=True,
    )
    add_nm_turn_metrics(nm_fs_05)

    nm_fs_025 = eval_fd_nm_config(
        split_fs,
        water_depth=cal_params["water_depth"], dz=0.25, dc_sed=cal_params["dc_sed"],
        tilt_x_deg=cal_params["tilt_x_deg"], tilt_y_deg=cal_params["tilt_y_deg"],
        tow_deep_m=cal_params["tow_deep_m"], tow_shallow_m=cal_params["tow_shallow_m"],
        eval_split="test", eval_mfp=True,
    )
    add_nm_turn_metrics(nm_fs_025)

    for label, r in [("NM-Cal-S59-FewShot (dz=0.5m)", nm_fs_05), ("NM-Cal-S59-FewShot (dz=0.25m)", nm_fs_025)]:
        print(f"  {label:30s} | Coh={r['coh_all']:.4f} (D:{r['coh_deep']:.4f}/S:{r['coh_shallow']:.4f}) | "
              f"D: med={r['mfp_deep_pos_median']:4.0f}m S200={r['mfp_deep_succ200']:5.1f}% >1k={r['mfp_deep_gt1km']:4.1f}% (Turn:{r['turn_deep_s200']:4.1f}%) | "
              f"S: med={r['mfp_shallow_pos_median']:4.0f}m S200={r['mfp_shallow_succ200']:5.1f}% >1k={r['mfp_shallow_gt1km']:4.1f}%", flush=True)

    # Also compute turning-segment metrics for NM-Calibrated (S5->S59) on split_fs for completeness
    with open("results/nm_baselines.json") as f:
        nm_s5_cal = json.load(f)["baselines"]["NM-Calibrated (dz=0.5m)"]
    nm_s5_on_fs = eval_fd_nm_config(
        split_fs,
        water_depth=nm_s5_cal["water_depth"], dz=0.5, dc_sed=nm_s5_cal["dc_sed"],
        tilt_x_deg=nm_s5_cal["tilt_x_deg"], tilt_y_deg=nm_s5_cal["tilt_y_deg"],
        tow_deep_m=nm_s5_cal["tow_deep_m"], tow_shallow_m=nm_s5_cal["tow_shallow_m"],
        eval_split="test", eval_mfp=True,
    )
    add_nm_turn_metrics(nm_s5_on_fs)
    print(f"  {'NM-Cal (S5->S59 ref, dz=0.5m)':30s} | Coh={nm_s5_on_fs['coh_all']:.4f} (D:{nm_s5_on_fs['coh_deep']:.4f}/S:{nm_s5_on_fs['coh_shallow']:.4f}) | "
          f"D: med={nm_s5_on_fs['mfp_deep_pos_median']:4.0f}m S200={nm_s5_on_fs['mfp_deep_succ200']:5.1f}% >1k={nm_s5_on_fs['mfp_deep_gt1km']:4.1f}% (Turn:{nm_s5_on_fs['turn_deep_s200']:4.1f}%) | "
          f"S: med={nm_s5_on_fs['mfp_shallow_pos_median']:4.0f}m S200={nm_s5_on_fs['mfp_shallow_succ200']:5.1f}% >1k={nm_s5_on_fs['mfp_shallow_gt1km']:4.1f}%", flush=True)

    # =========================================================================
    # PART 2: Unseen Turning-Track Extrapolation (Straight t<38m -> Unseen Turn t>=40m)
    # =========================================================================
    split_extrap = build_straight_to_turn_split(s59_npz, snr_thresh=6.0)
    print(f"\n=== PART 2: Unseen Turning-Track Extrapolation (28 straight calib t<38m -> {len(split_extrap['test_win_indices'])} unseen turn wins t>=40m) ===", flush=True)

    cal_straight = unpack_cal(calibrate_nm_on_train(split_extrap, dz=0.5))
    nm_extrap = eval_fd_nm_config(
        split_extrap,
        water_depth=cal_straight["water_depth"], dz=0.5, dc_sed=cal_straight["dc_sed"],
        tilt_x_deg=cal_straight["tilt_x_deg"], tilt_y_deg=cal_straight["tilt_y_deg"],
        tow_deep_m=cal_straight["tow_deep_m"], tow_shallow_m=cal_straight["tow_shallow_m"],
        eval_split="test", eval_mfp=True,
    )
    add_nm_turn_metrics(nm_extrap)
    print(f"  {'NM-Cal (Straight->Turn)':26s} | Coh={nm_extrap['coh_all']:.4f} (D:{nm_extrap['coh_deep']:.4f}/S:{nm_extrap['coh_shallow']:.4f}) | "
          f"D: med={nm_extrap['mfp_deep_pos_median']:4.0f}m S200={nm_extrap['mfp_deep_succ200']:5.1f}% >1k={nm_extrap['mfp_deep_gt1km']:4.1f}% | "
          f"S: med={nm_extrap['mfp_shallow_pos_median']:4.0f}m S200={nm_extrap['mfp_shallow_succ200']:5.1f}%", flush=True)

    extrap_models = {}
    for mname, ckpt_prefix, factory in [
        ("DeepONet (+Curr)", "checkpoints/s5_deeponet_curr", lambda: DeepONet(hidden_dim=84, latent_modes=40, n_freqs=6)),
        ("HR-GNet (+Curr)", "checkpoints/s5_hr_gnet", lambda: HRGNet(arch="adiabatic", hidden_dim=80, z_dim=56, n_modes=36, n_blocks=2, modal_recip_mode="hard", use_complex_modes=False)),
    ]:
        runs = []
        for seed in SEEDS:
            model = factory()
            model.load_state_dict(torch.load(f"{ckpt_prefix}_seed{seed}.pt", map_location="cpu", weights_only=True))
            model, _ = train_model(
                model, split_extrap, model_type="standard", epochs=50, batch_size=128,
                lr=1.5e-3, weight_decay=5e-4, w_sl=0.0, use_freq_curriculum=False, seed=seed,
            )
            m = evaluate_model(model, split_extrap, eval_mfp=True, return_mfp_tracks=False)
            m["seed"] = seed
            runs.append(m)
        summ = summarize_seeds(runs)
        extrap_models[mname] = {"runs": runs, "summary": summ}
        print(f"  {mname:26s} | Coh={summ['coh_all_mean']:.4f}±{summ['coh_all_std']:.4f} (D:{summ['coh_deep_mean']:.4f}/S:{summ['coh_shallow_mean']:.4f}) | "
              f"D: med={summ['mfp_deep_pos_median_mean']:4.0f}m S200={summ['mfp_deep_succ200_mean']:5.1f}% >1k={summ['mfp_deep_gt1km_mean']:4.1f}% | "
              f"S: med={summ['mfp_shallow_pos_median_mean']:4.0f}m S200={summ['mfp_shallow_succ200_mean']:5.1f}%", flush=True)

    out = {
        "n_calib_windows_total": int(len(calib_wins)),
        "n_calib_windows_in_turn": n_calib_turn,
        "n_blind_test_windows": int(len(split_fs["test_win_indices"])),
        "s59_fewshot_nm": {
            "cal_params": cal_params,
            "NM-Calibrated (S5->S59)": nm_s5_on_fs,
            "NM-Calibrated-S59-FewShot (dz=0.5m)": nm_fs_05,
            "NM-Calibrated-S59-FewShot (dz=0.25m)": nm_fs_025,
        },
        "unseen_turn_extrapolation": {
            "n_straight_calib_windows": 28,
            "n_unseen_turn_test_windows": int(len(split_extrap["test_win_indices"])),
            "cal_params_straight": cal_straight,
            "NM-Calibrated (Straight->Turn)": nm_extrap,
            "neural_models": extrap_models,
        },
    }
    with open("results/s59_nm_fewshot.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nSaved results/s59_nm_fewshot.json", flush=True)


if __name__ == "__main__":
    main()
