"""
P1-2: Full 3-Seed Paired Block-Bootstrap Statistical Inference (B = 20,000 resamples).

Resamples contiguous blind test blocks (each 2-window ~100 m block w // 8 is a single
independent block unit) with replacement B = 20,000 times, pairing models on identical
(block, seed) draws to compute 95% percentile bootstrap confidence intervals for:
  - Delta S200 (percentage points)
  - Delta >1 km outlier rate (percentage points)
  - Delta Mean / Median localization error (m)

Evaluates:
  1. HR-GNet vs. DeepONet / SIREN / Fourier-MLP / Soft-Recip Net / Cond-OceanPINN / NM-Nominal / NM-Calibrated
  2. Unconfounded Modal Ablation (P0-2): Hard-Modal vs. Free-Modal / Soft-Modal
"""
import json
import os
import numpy as np

SEEDS = ["42", "123", "2026"]
B_BOOT = 20000


def extract_block_arrays(tracks_by_seed, source_key: str):
    """
    Returns aligned arrays of shape (n_seeds, n_wins) for position errors (m)
    and block_ids of shape (n_wins,) where block_id = w_idx // 8.
    """
    seed_errs = []
    win_ids_ref = None
    for s in SEEDS:
        rows = tracks_by_seed[s][source_key]
        # Each row is (w_idx, t_min, r_true, r_est, pos_err, coh_peak) or (t_min, r_true, r_est, pos_err, coh_peak) for NM
        if len(rows[0]) == 6:
            wids = [int(r[0]) for r in rows]
            errs = [float(r[4]) for r in rows]
        else:
            # NM tracks have 5 elements (t_min, r_true, r_est, pos_err, coh_peak); align by order
            wids = list(range(len(rows)))
            errs = [float(r[3]) for r in rows]
        if win_ids_ref is None:
            win_ids_ref = wids
        seed_errs.append(errs)
    arr = np.asarray(seed_errs, dtype=np.float64)  # (3, W)
    # Use w_idx // 8 as contiguous blind block ID (each blind block has 2 adjacent windows mod 3, 4)
    block_ids = np.array([w // 8 for w in win_ids_ref], dtype=int) if len(tracks_by_seed[SEEDS[0]][source_key][0]) == 6 else None
    return arr, block_ids


def paired_block_bootstrap(err_a: np.ndarray, err_b: np.ndarray, block_ids: np.ndarray, n_boot: int = B_BOOT, seed: int = 2026):
    """
    err_a, err_b: shape (n_seeds, n_wins)
    block_ids: shape (n_wins,) identifying contiguous ~100 m blind test blocks.
    Returns dict of point estimates and 95% CIs for (A - B).
    """
    rng = np.random.default_rng(seed)
    uniq_blocks = np.unique(block_ids)
    n_blocks = len(uniq_blocks)
    block_to_idx = [np.where(block_ids == b)[0] for b in uniq_blocks]

    # Point estimates pooled across all 3 seeds
    s200_a = 100.0 * np.mean(err_a < 200.0)
    s200_b = 100.0 * np.mean(err_b < 200.0)
    gt1k_a = 100.0 * np.mean(err_a > 1000.0)
    gt1k_b = 100.0 * np.mean(err_b > 1000.0)
    mae_a = float(np.mean(err_a))
    mae_b = float(np.mean(err_b))

    # Pre-aggregate per-block sums & counts for ultra-fast vectorized 20,000-iter bootstrap!
    n_seeds = err_a.shape[0]
    blk_cnt = np.array([len(idx) * n_seeds for idx in block_to_idx], dtype=np.float64)
    blk_s200_diff = np.array([100.0 * (np.sum(err_a[:, idx] < 200.0) - np.sum(err_b[:, idx] < 200.0)) for idx in block_to_idx], dtype=np.float64)
    blk_gt1k_diff = np.array([100.0 * (np.sum(err_a[:, idx] > 1000.0) - np.sum(err_b[:, idx] > 1000.0)) for idx in block_to_idx], dtype=np.float64)
    blk_mae_diff = np.array([np.sum(err_a[:, idx] - err_b[:, idx]) for idx in block_to_idx], dtype=np.float64)

    # Sample block indices: (n_boot, n_blocks)
    draws = rng.integers(0, n_blocks, size=(n_boot, n_blocks))
    denom = np.sum(blk_cnt[draws], axis=1)
    d_s200 = np.sum(blk_s200_diff[draws], axis=1) / denom
    d_gt1k = np.sum(blk_gt1k_diff[draws], axis=1) / denom
    d_mae = np.sum(blk_mae_diff[draws], axis=1) / denom

    def ci95(x):
        return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]

    return {
        "n_seeds": int(n_seeds),
        "n_windows": int(err_a.shape[1]),
        "n_blocks": int(n_blocks),
        "delta_s200_pp": float(s200_a - s200_b),
        "delta_s200_ci95": ci95(d_s200),
        "p_s200_gt_0": float(np.mean(d_s200 > 0.0)),
        "delta_gt1km_pp": float(gt1k_a - gt1k_b),
        "delta_gt1km_ci95": ci95(d_gt1k),
        "delta_mae_m": float(mae_a - mae_b),
        "delta_mae_ci95": ci95(d_mae),
    }


def main():
    with open("results/mfp_tracks_lro_v2.json") as f:
        tracks = json.load(f)
    with open("results/ablation_modal_lro_v2.json") as f:
        abl = json.load(f)["models"]

    # Build aligned block_ids from HR-GNet
    _, blk_deep = extract_block_arrays(tracks["HR-GNet"], "deep")
    _, blk_shallow = extract_block_arrays(tracks["HR-GNet"], "shallow")

    comparisons = [
        ("HR-GNet", "DeepONet"),
        ("HR-GNet", "SIREN"),
        ("HR-GNet", "Fourier-MLP"),
        ("HR-GNet", "Soft-Recip Net"),
        ("HR-GNet", "Cond-OceanPINN"),
        ("HR-GNet", "NM-Nominal (dz=1.0m)"),
        ("HR-GNet", "NM-Calibrated (dz=0.25m)"),
    ]

    out = {"n_boot": B_BOOT, "seeds": SEEDS, "main_comparisons": {}, "modal_ablation_comparisons": {}}
    print(f"================ P1-2: 3-SEED PAIRED BLOCK-BOOTSTRAP (B={B_BOOT}) ================")
    for a, b in comparisons:
        out["main_comparisons"][f"{a} vs {b}"] = {}
        for src, blks in [("deep", blk_deep), ("shallow", blk_shallow)]:
            ea, _ = extract_block_arrays(tracks[a], src)
            eb, _ = extract_block_arrays(tracks[b], src)
            res = paired_block_bootstrap(ea, eb, blks)
            out["main_comparisons"][f"{a} vs {b}"][src] = res
            print(
                f"{a:16s} vs {b:24s} | {src:7s} | dS200={res['delta_s200_pp']:+5.1f} pp "
                f"[{res['delta_s200_ci95'][0]:+5.1f}, {res['delta_s200_ci95'][1]:+5.1f}] "
                f"| d>1km={res['delta_gt1km_pp']:+5.1f} pp [{res['delta_gt1km_ci95'][0]:+5.1f}, {res['delta_gt1km_ci95'][1]:+5.1f}]"
            )

    # Also bootstrap unconfounded modal ablation (Hard-Modal vs Free-Modal / Soft-Modal)
    def abl_tracks(name):
        return {str(r["seed"]): {"deep": r["track_deep"], "shallow": r["track_shallow"]} for r in abl[name]["runs"]}

    print("\n--- Unconfounded Modal Ablation (LRO, 3 Seeds) ---")
    for a, b in [("Hard-Modal", "Free-Modal"), ("Hard-Modal", "Soft-Modal")]:
        out["modal_ablation_comparisons"][f"{a} vs {b}"] = {}
        ta, tb = abl_tracks(a), abl_tracks(b)
        for src, blks in [("deep", blk_deep), ("shallow", blk_shallow)]:
            ea, _ = extract_block_arrays(ta, src)
            eb, _ = extract_block_arrays(tb, src)
            res = paired_block_bootstrap(ea, eb, blks)
            out["modal_ablation_comparisons"][f"{a} vs {b}"][src] = res
            print(
                f"{a:16s} vs {b:24s} | {src:7s} | dS200={res['delta_s200_pp']:+5.1f} pp "
                f"[{res['delta_s200_ci95'][0]:+5.1f}, {res['delta_s200_ci95'][1]:+5.1f}] "
                f"| d>1km={res['delta_gt1km_pp']:+5.1f} pp [{res['delta_gt1km_ci95'][0]:+5.1f}, {res['delta_gt1km_ci95'][1]:+5.1f}]"
            )

    with open("results/bootstrap_ci_v2.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nSaved results/bootstrap_ci_v2.json")


if __name__ == "__main__":
    main()
