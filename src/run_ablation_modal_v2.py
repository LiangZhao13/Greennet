"""
P0-2: Unconfounded, Parameter-Matched Modal Reciprocity Ablation Matrix (3 Seeds).

All 4 models share the EXACT same adiabatic modal factorization, modal count (K=36),
path network architecture, cylindrical carrier demodulation, training objective,
and fast factorized grid inference (~3-4 ms):
  1. Free-Modal        : Unshared u_m^(s), u_m^(r) + directed path, no recip loss, with surface mask (51,745 params)
  2. Soft-Modal        : Identical to Free-Modal + soft reciprocity penalty (51,745 params)
  3. Hard-Modal        : Shared u_m(z,f) + symmetric path -> exact eps_recip===0, with surface mask (51,549 params)
  4. Hard-Modal w/o BC : Identical to Hard-Modal without sea-surface pressure-release mask (51,549 params)

Supports --mode in {"lro", "lro_sparse30"} and saves all 3 seeds' per-window MFP tracks
for 20,000-iteration paired block-bootstrap statistical inference.
"""
import argparse
import json
import os
import numpy as np
import torch

from src.models import HRGNet, count_parameters
from src.dataset_and_eval import build_swellex96_split, train_model, evaluate_model

SEEDS = [42, 123, 2026]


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
    parser.add_argument("--mode", type=str, default="lro", choices=["lro", "lro_sparse30"])
    parser.add_argument("--epochs", type=int, default=110)
    args = parser.parse_args()

    torch.set_num_threads(2)
    os.makedirs("results", exist_ok=True)
    split = build_swellex96_split("data/swellex96/swellex96_s5_vla.npz", mode=args.mode, snr_thresh=6.0)

    out_json = f"results/ablation_modal_{args.mode}_v2.json"
    if os.path.exists(out_json):
        with open(out_json) as f:
            results = json.load(f)
    else:
        results = {"mode": args.mode, "seeds": SEEDS, "models": {}}

    configs = [
        ("Free-Modal",        lambda: HRGNet(arch="adiabatic", hidden_dim=80, z_dim=36, n_modes=36, n_blocks=2, modal_recip_mode="free", use_complex_modes=False, use_surface_mask=True),  "standard"),
        ("Soft-Modal",        lambda: HRGNet(arch="adiabatic", hidden_dim=80, z_dim=36, n_modes=36, n_blocks=2, modal_recip_mode="soft", use_complex_modes=False, use_surface_mask=True),  "soft_modal"),
        ("Hard-Modal",        lambda: HRGNet(arch="adiabatic", hidden_dim=80, z_dim=56, n_modes=36, n_blocks=2, modal_recip_mode="hard", use_complex_modes=False, use_surface_mask=True),  "standard"),
        ("Hard-Modal w/o BC", lambda: HRGNet(arch="adiabatic", hidden_dim=80, z_dim=56, n_modes=36, n_blocks=2, modal_recip_mode="hard", use_complex_modes=False, use_surface_mask=False), "standard"),
    ]

    print(f"\n================ P0-2 UNCONFOUNDED MODAL ABLATION ({args.mode.upper()}, 3 SEEDS) ================", flush=True)
    for name, factory, mtype in configs:
        if name in results["models"] and len(results["models"][name]["runs"]) == len(SEEDS):
            print(f"{name:18s} | [cached]", flush=True)
            continue
        seed_runs = []
        for seed in SEEDS:
            torch.manual_seed(seed)
            model = factory()
            n_p = count_parameters(model)
            model, dt = train_model(
                model, split, model_type=mtype, epochs=args.epochs, batch_size=128,
                lr=2.5e-3, weight_decay=5e-4, w_sl=0.0, use_freq_curriculum=True, seed=seed,
            )
            m = evaluate_model(model, split, eval_mfp=True, return_mfp_tracks=True)
            m["seed"] = seed
            m["params"] = n_p
            m["train_time_s"] = dt
            seed_runs.append(m)

        summ = summarize_seeds(seed_runs)
        results["models"][name] = {"runs": seed_runs, "summary": summ}
        print(
            f"{name:18s} | p={seed_runs[0]['params']:5d} | Coh={summ['coh_all_mean']:.4f}±{summ['coh_all_std']:.4f} "
            f"(D:{summ['coh_deep_mean']:.4f}/S:{summ['coh_shallow_mean']:.4f}) | "
            f"Rec={summ['eps_recip_mean']:.1e} BC={summ['eps_bc_mean']:.1e} | "
            f"D: med={summ['mfp_deep_pos_median_mean']:4.0f}m S200={summ['mfp_deep_succ200_mean']:5.1f}% >1k={summ['mfp_deep_gt1km_mean']:4.1f}% | "
            f"S: med={summ['mfp_shallow_pos_median_mean']:4.0f}m S200={summ['mfp_shallow_succ200_mean']:5.1f}% >1k={summ['mfp_shallow_gt1km_mean']:4.1f}% | "
            f"FG={summ['lat_fullgrid_1f_ms_mean']:.1f}ms",
            flush=True,
        )
        with open(out_json, "w") as f:
            json.dump(results, f, indent=2)
    print(f"Saved {out_json}", flush=True)


if __name__ == "__main__":
    main()
