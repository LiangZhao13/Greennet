"""
SWellEx-96 Event S5 LRO 3-Seed Benchmark v2:
  - Saves FULL 3-seed per-window MFP tracks (results/mfp_tracks_lro_v2.json) for 20,000-iter block-bootstrap
  - Reports mean error, median error, S200, S100, >1 km outlier rate, Reciprocity, Surface BC, and Latency
  - Saves trained S5 checkpoints (checkpoints/s5_<name>_seed<seed>.pt) for S5 -> S59 Zero-Shot & Few-Shot
  - Compares:
      [Tier 1: Physical FD-NM] NM-Nominal, NM-Converged, NM-Calibrated (loaded from results/nm_baselines.json)
      [Tier 2: Pure Neural]    Fourier-MLP, SIREN, Soft-Recip Net, Cond-OceanPINN, DeepONet, HR-GNet
"""
import argparse
import json
import os
import time
import numpy as np
import torch
import torch.nn as nn

from src.physics_normal_mode import SwellEx96NormalModeSolver, apply_tow_layback
from src.models import FourierMLP, SIRENNet, DeepONet, HRGNet, count_parameters
from src.losses import data_fit_loss, complex_bartlett_coherence
from src.dataset_and_eval import build_swellex96_split, train_model, evaluate_model, predict_array_batch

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


def safe_name(name: str) -> str:
    return name.lower().replace(" ", "_").replace("-", "_").replace("*", "x")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=str, default="all", help="Comma-separated model names or 'all'")
    parser.add_argument("--epochs", type=int, default=110)
    args = parser.parse_args()

    torch.set_num_threads(2)
    os.makedirs("results", exist_ok=True)
    os.makedirs("checkpoints", exist_ok=True)
    split = build_swellex96_split("data/swellex96/swellex96_s5_vla.npz", mode="lro", snr_thresh=6.0)

    out_json = "results/bench_lro_v2.json"
    tracks_json = "results/mfp_tracks_lro_v2.json"
    results = json.load(open(out_json)) if os.path.exists(out_json) else {"mode": "lro", "seeds": SEEDS, "models": {}}
    tracks = json.load(open(tracks_json)) if os.path.exists(tracks_json) else {}

    # Copy P0-1 NM baselines into results & tracks
    with open("results/nm_baselines.json") as f:
        nm_all = json.load(f)["baselines"]
    for nm_name in ["NM-Nominal (dz=1.0m)", "NM-Converged (dz=0.25m)", "NM-Calibrated (dz=0.25m)"]:
        entry = dict(nm_all[nm_name])
        td, ts = entry.pop("track_deep"), entry.pop("track_shallow")
        tracks[nm_name] = {"42": {"deep": td, "shallow": ts}, "123": {"deep": td, "shallow": ts}, "2026": {"deep": td, "shallow": ts}}
        results["models"][nm_name] = {"runs": [entry], "summary": summarize_seeds([entry])}

    pure_configs = [
        ("Fourier-MLP",    lambda: FourierMLP(hidden_dim=92, n_blocks=2, n_freqs=8, max_freq_pow=5.5), "standard"),
        ("SIREN",          lambda: SIRENNet(hidden_dim=120, n_layers=4, omega_0=10.0), "standard"),
        ("Soft-Recip Net", lambda: FourierMLP(hidden_dim=92, n_blocks=2, n_freqs=8, max_freq_pow=5.5), "soft_recip"),
        ("Cond-OceanPINN", lambda: FourierMLP(hidden_dim=92, n_blocks=2, n_freqs=8, max_freq_pow=5.5), "ocean_pinn"),
        ("DeepONet",       lambda: DeepONet(hidden_dim=84, latent_modes=40, n_freqs=6), "standard"),
        ("HR-GNet",        lambda: HRGNet(arch="adiabatic", hidden_dim=80, z_dim=56, n_modes=36, n_blocks=2, modal_recip_mode="hard", use_complex_modes=False), "standard"),
    ]
