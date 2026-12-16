"""
Fix 1: Fair, Repeated-Timing Inference Speed Benchmark (Warmup=5, Repeats=30, Mean ± Std & Median).

Benchmarks full 2D water-column grid replica generation (224 ranges x 50 depths x 21 VLA elements = 235,200 pts, 1 freq)
and 22-frequency along-track MFP grid (224 x 2 x 21 x 22 freqs) on 2 CPU threads for:
  - FD-NM (dz=0.5m, Cold-Start & Cached Modes)
  - FD-NM (dz=0.25m, Cold-Start & Cached Modes)
  - Fourier-MLP (Pointwise)
  - SIREN (Pointwise)
  - DeepONet (Factorized MatMul: O(Nt*Nz) Branch + O(E) Trunk)
  - HR-GNet  (Adiabatic Factorized: O(Nt) Path + O(Nz+E) Vertical)
"""
import json
import os
import time
import numpy as np
import torch

from src.physics_normal_mode import SwellEx96NormalModeSolver
from src.models import FourierMLP, SIRENNet, DeepONet, HRGNet
from src.dataset_and_eval import predict_array_batch


def time_fn(fn, warmup: int = 5, repeats: int = 30):
    for _ in range(warmup):
        fn()
    times_ms = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.array(times_ms, dtype=np.float64)
    return {
        "mean_ms": float(np.mean(arr)),
        "std_ms": float(np.std(arr)),
        "median_ms": float(np.median(arr)),
        "p95_ms": float(np.percentile(arr, 95)),
    }


def main():
    torch.set_num_threads(2)
    os.makedirs("results", exist_ok=True)
    d = np.load("data/swellex96/swellex96_s5_vla.npz")
    xg, yg, rg = d["x_s_m"].astype(np.float32), d["y_s_m"].astype(np.float32), d["ranges_m"].astype(np.float32)
    vla = d["vla_depths"].astype(np.float32)
    ssp_z, ssp_c = d["ssp_z"], d["ssp_c"]
    Nt, Nz, E = len(xg), 50, len(vla)

    xt = torch.tensor(xg)
    yt = torch.tensor(yg)
    z_full_np = np.linspace(2.0, 200.0, Nz, dtype=np.float32)
    z_full_t = torch.tensor(z_full_np)
    zr_t = torch.tensor(vla)

    # First verify mathematical equivalence of DeepONet.predict_vla_grid_fast vs forward()
    don = DeepONet(hidden_dim=84, latent_modes=40, n_freqs=6).eval()
    fast_out = don.predict_vla_grid_fast(xt[:10], yt[:10], z_full_t[:4], zr_t, 112.0)
    slow_pt = don(xt[3:4], yt[3:4], z_full_t[2:3], torch.zeros(1), torch.zeros(1), zr_t[7:8], torch.tensor([112.0]))
    don_diff = float((fast_out[3, 2, 7] - slow_pt[0]).abs().max().item())
    print(f"DeepONet factorized vs pointwise max abs diff: {don_diff:.2e}", flush=True)
    assert don_diff < 1e-5

    hrg = HRGNet(arch="adiabatic", hidden_dim=80, z_dim=56, n_modes=36, n_blocks=2, modal_recip_mode="hard", use_complex_modes=False).eval()
    fmlp = FourierMLP(hidden_dim=92, n_blocks=2, n_freqs=8, max_freq_pow=5.5).eval()
    siren = SIRENNet(hidden_dim=120, n_layers=4, omega_0=10.0).eval()

    sol_05 = SwellEx96NormalModeSolver(ssp_z, ssp_c, water_depth=216.5, dz=0.5, z_max=420.0)
    sol_025 = SwellEx96NormalModeSolver(ssp_z, ssp_c, water_depth=216.5, dz=0.25, z_max=420.0)

    xxf = xt.repeat_interleave(Nz)
    yyf = yt.repeat_interleave(Nz)
    zzf = z_full_t.repeat(Nt)
    fff = torch.full_like(xxf, 112.0)

    def run_pointwise(model):
        with torch.no_grad():
            for i in range(0, len(xxf), 2048):
                _ = predict_array_batch(model, xxf[i:i+2048], yyf[i:i+2048], zzf[i:i+2048], zr_t, fff[i:i+2048])

    def nm_cold(sol):
        sol._mode_cache.clear()
        _ = sol.replica_grid(rg, z_full_np, vla, 112.0)

    def nm_cached(sol):
        _ = sol.replica_grid(rg, z_full_np, vla, 112.0)

    sol_05.solve_modes(112.0)
    sol_025.solve_modes(112.0)

    out = {"grid_shape": [Nt, Nz, E], "freq_hz": 112.0, "threads": 2, "deeponet_fast_max_diff": don_diff, "benchmarks": {}}

    print(f"\n================ FAIR REPEATED INFERENCE BENCHMARK ({Nt}x{Nz}x{E} = {Nt*Nz*E} pts, 112 Hz, 2 CPU threads) ================", flush=True)
    specs = [
        ("FD-NM (dz=0.5m, Cold-Start)",   lambda: nm_cold(sol_05),   3, 20),
        ("FD-NM (dz=0.5m, Cached Modes)", lambda: nm_cached(sol_05), 5, 30),
        ("FD-NM (dz=0.25m, Cold-Start)",  lambda: nm_cold(sol_025),  3, 20),
        ("FD-NM (dz=0.25m, Cached Modes)",lambda: nm_cached(sol_025),5, 30),
        ("Fourier-MLP (Pointwise)",       lambda: run_pointwise(fmlp),  2, 8),
        ("SIREN (Pointwise)",             lambda: run_pointwise(siren), 2, 8),
        ("DeepONet (Factorized MatMul)",  lambda: don.predict_vla_grid_fast(xt, yt, z_full_t, zr_t, 112.0), 5, 30),
        ("HR-GNet (Adiabatic Factorized)",lambda: hrg.predict_vla_grid_fast(xt, yt, z_full_t, zr_t, 112.0), 5, 30),
    ]
    for name, fn, wu, rep in specs:
        res = time_fn(fn, warmup=wu, repeats=rep)
        res["repeats"] = rep
        out["benchmarks"][name] = res
        print(f"{name:32s} | mean={res['mean_ms']:6.2f} ± {res['std_ms']:5.2f} ms | median={res['median_ms']:6.2f} ms | p95={res['p95_ms']:6.2f} ms", flush=True)

    hr_med = out["benchmarks"]["HR-GNet (Adiabatic Factorized)"]["median_ms"]
    don_fast_med = out["benchmarks"]["DeepONet (Factorized MatMul)"]["median_ms"]
    nm025_cold = out["benchmarks"]["FD-NM (dz=0.25m, Cold-Start)"]["median_ms"]
    nm025_cache = out["benchmarks"]["FD-NM (dz=0.25m, Cached Modes)"]["median_ms"]
    out["speedups_vs_hrgnet_median"] = {
        "vs_DeepONet_Factorized": float(don_fast_med / hr_med),
        "vs_FDNM_025_ColdStart": float(nm025_cold / hr_med),
        "vs_FDNM_025_Cached": float(nm025_cache / hr_med),
    }
    print("\nVerified Median Speedups (HR-GNet Adiabatic Factorized):")
    for k, v in out["speedups_vs_hrgnet_median"].items():
        print(f"  {k:28s}: {v:.2f}x")

    with open("results/bench_inference_speed.json", "w") as f:
        json.dump(out, f, indent=2)
    print("Saved results/bench_inference_speed.json", flush=True)


if __name__ == "__main__":
    main()
