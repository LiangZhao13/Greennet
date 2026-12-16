"""
Round 3 Fix 2: Frequency Curriculum Learning Fairness Audit (3 seeds: 42, 123, 2026).
Evaluates on S5 LRO, S5 -> S59 Zero-Shot, and S5 -> S59 Few-Shot (28 calib -> 111 blind):
  1. DeepONet (+ Curriculum)
  2. HR-GNet (w/o Curriculum)
  3. Free-Modal (+ Curriculum)
  4. Soft-Modal (+ Curriculum)
And merges reference results for DeepONet (w/o Curriculum) and HR-GNet (+ Curriculum)
from results/bench_lro_v2.json and results/bench_s59.json.
"""
import json
import os
import numpy as np
import torch

from src.models import DeepONet, HRGNet, count_parameters
from src.dataset_and_eval import build_swellex96_split, train_model, evaluate_model
from src.run_benchmark_v2 import summarize_seeds

SEEDS = [42, 123, 2026]


def add_turn_metrics(m):
    td = m.pop("track_deep")
    ts = m.pop("track_shallow")
    td_turn = np.array([r[4] for r in td if r[1] >= 40.0])
    ts_turn = np.array([r[4] for r in ts if r[1] >= 40.0])
    m["turn_deep_s200"] = float(100.0 * np.mean(td_turn < 200.0)) if len(td_turn) else float("nan")
    m["turn_deep_med"] = float(np.median(td_turn)) if len(td_turn) else float("nan")
    m["turn_shallow_s200"] = float(100.0 * np.mean(ts_turn < 200.0)) if len(ts_turn) else float("nan")
    m["turn_shallow_med"] = float(np.median(ts_turn)) if len(ts_turn) else float("nan")
    return m


def main():
    torch.set_num_threads(2)
    os.makedirs("results", exist_ok=True)
    os.makedirs("checkpoints", exist_ok=True)

    s5_npz = "data/swellex96/swellex96_s5_vla.npz"
    s59_npz = "data/swellex96/swellex96_s59_vla.npz"
    split_s5 = build_swellex96_split(s5_npz, mode="lro", snr_thresh=6.0)
    split_zs = build_swellex96_split(s59_npz, mode="s59_zeroshot", snr_thresh=6.0)
    split_fs = build_swellex96_split(s59_npz, mode="s59_fewshot", snr_thresh=6.0)

    configs = [
        (
            "DeepONet (+Curr)",
            "deeponet_curr",
            lambda: DeepONet(hidden_dim=84, latent_modes=40, n_freqs=6),
            "standard",
            True,
        ),
        (
            "HR-GNet (w/o Curr)",
            "hr_gnet_nocurr",
            lambda: HRGNet(arch="adiabatic", hidden_dim=80, z_dim=56, n_modes=36, n_blocks=2, modal_recip_mode="hard", use_complex_modes=False),
            "standard",
            False,
        ),
        (
            "Free-Modal (+Curr)",
            "free_modal_curr",
            lambda: HRGNet(arch="adiabatic", hidden_dim=78, z_dim=44, n_modes=36, n_blocks=2, modal_recip_mode="free", use_complex_modes=False),
            "standard",
            True,
        ),
        (
            "Soft-Modal (+Curr)",
            "soft_modal_curr",
            lambda: HRGNet(arch="adiabatic", hidden_dim=78, z_dim=44, n_modes=36, n_blocks=2, modal_recip_mode="soft", use_complex_modes=False),
            "soft_modal",
            True,
        ),
    ]

    out = {"seeds": SEEDS, "s5_lro": {}, "s59_zero_shot": {}, "s59_few_shot": {}}

    # Pull reference baselines from v2 benchmarks for complete side-by-side table
    with open("results/bench_lro_v2.json") as f:
        b_s5 = json.load(f)
    with open("results/bench_s59.json") as f:
        b_s59 = json.load(f)
    out["s5_lro"]["DeepONet (w/o Curr)"] = b_s5["models"]["DeepONet"]
    out["s5_lro"]["HR-GNet (+Curr)"] = b_s5["models"]["HR-GNet"]
    out["s59_zero_shot"]["DeepONet (w/o Curr)"] = b_s59["zero_shot"]["DeepONet"]
    out["s59_zero_shot"]["HR-GNet (+Curr)"] = b_s59["zero_shot"]["HR-GNet"]
    out["s59_few_shot"]["DeepONet (w/o Curr)"] = b_s59["few_shot"]["DeepONet"]
    out["s59_few_shot"]["HR-GNet (+Curr)"] = b_s59["few_shot"]["HR-GNet"]

    for name, tag, factory, mtype, use_curr in configs:
        print(f"\n--- Running {name} (use_freq_curriculum={use_curr}) ---", flush=True)
        s5_runs, zs_runs, fs_runs = [], [], []
        n_params = count_parameters(factory())

        for seed in SEEDS:
            # 1. Train on S5 LRO
            model = factory()
            model, dt_s5 = train_model(
                model, split_s5, model_type=mtype, epochs=110, batch_size=128,
                lr=2.5e-3, weight_decay=5e-4, w_sl=0.15,
                use_freq_curriculum=use_curr, seed=seed,
            )
            ckpt = f"checkpoints/s5_{tag}_seed{seed}.pt"
            torch.save(model.state_dict(), ckpt)

            m_s5 = evaluate_model(model, split_s5, eval_mfp=True, return_mfp_tracks=False)
            m_s5["seed"] = seed
            m_s5["train_time_s"] = dt_s5
            s5_runs.append(m_s5)

            # 2. Zero-Shot on S59
            m_zs = evaluate_model(model, split_zs, eval_mfp=True, return_mfp_tracks=False)
            m_zs["seed"] = seed
            zs_runs.append(m_zs)

            # 3. Few-Shot on S59 (exact same protocol: 28 calib wins, 50 epochs, lr=1.5e-3)
            model_fs = factory()
            model_fs.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
            model_fs, dt_fs = train_model(
                model_fs, split_fs, model_type=mtype, epochs=50, batch_size=128,
                lr=1.5e-3, weight_decay=5e-4, w_sl=0.0,
                use_freq_curriculum=False, seed=seed,
            )
            m_fs = evaluate_model(model_fs, split_fs, eval_mfp=True, return_mfp_tracks=True)
            add_turn_metrics(m_fs)
            m_fs["seed"] = seed
            m_fs["ft_time_s"] = dt_fs
            fs_runs.append(m_fs)

        s5_sum = summarize_seeds(s5_runs)
        zs_sum = summarize_seeds(zs_runs)
        fs_sum = summarize_seeds(fs_runs)
        out["s5_lro"][name] = {"params": n_params, "runs": s5_runs, "summary": s5_sum}
        out["s59_zero_shot"][name] = {"params": n_params, "runs": zs_runs, "summary": zs_sum}
        out["s59_few_shot"][name] = {"params": n_params, "runs": fs_runs, "summary": fs_sum}

        print(f"  S5 LRO      | Coh={s5_sum['coh_all_mean']:.4f}±{s5_sum['coh_all_std']:.4f} | "
              f"D: S200={s5_sum['mfp_deep_succ200_mean']:5.1f}% med={s5_sum['mfp_deep_pos_median_mean']:4.0f}m >1k={s5_sum['mfp_deep_gt1km_mean']:4.1f}% | "
              f"S: S200={s5_sum['mfp_shallow_succ200_mean']:5.1f}%", flush=True)
        print(f"  S59 ZeroShot| Coh={zs_sum['coh_all_mean']:.4f}±{zs_sum['coh_all_std']:.4f} | "
              f"D: S200={zs_sum['mfp_deep_succ200_mean']:5.1f}% med={zs_sum['mfp_deep_pos_median_mean']:4.0f}m | "
              f"S: S200={zs_sum['mfp_shallow_succ200_mean']:5.1f}%", flush=True)
        print(f"  S59 FewShot | Coh={fs_sum['coh_all_mean']:.4f}±{fs_sum['coh_all_std']:.4f} | "
              f"D: S200={fs_sum['mfp_deep_succ200_mean']:5.1f}% Turn={fs_sum['turn_deep_s200_mean']:5.1f}% med={fs_sum['mfp_deep_pos_median_mean']:4.0f}m | "
              f"S: S200={fs_sum['mfp_shallow_succ200_mean']:5.1f}%", flush=True)

        with open("results/curriculum_audit.json", "w") as f:
            json.dump(out, f, indent=2)

    print("\n================ SUMMARY: CURRICULUM FAIRNESS AUDIT (3 SEEDS) ================")
    for stage_key, stage_name in [("s5_lro", "S5 LRO"), ("s59_zero_shot", "S59 Zero-Shot"), ("s59_few_shot", "S59 Few-Shot")]:
        print(f"\n[{stage_name}]")
        for mname in ["DeepONet (w/o Curr)", "DeepONet (+Curr)", "HR-GNet (w/o Curr)", "HR-GNet (+Curr)", "Free-Modal (+Curr)", "Soft-Modal (+Curr)"]:
            s = out[stage_key][mname]["summary"]
            extra = f" Turn={s['turn_deep_s200_mean']:4.1f}%" if "turn_deep_s200_mean" in s else ""
            print(f"  {mname:20s} | Coh={s['coh_all_mean']:.4f}±{s['coh_all_std']:.4f} | "
                  f"D_S200={s['mfp_deep_succ200_mean']:5.1f}% D_med={s['mfp_deep_pos_median_mean']:4.0f}m{extra} | "
                  f"S_S200={s['mfp_shallow_succ200_mean']:5.1f}% | Rec={s['eps_recip_mean']:.1e}")

    print("\nSaved results/curriculum_audit.json", flush=True)


if __name__ == "__main__":
    main()
