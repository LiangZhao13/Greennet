"""
v5 Expert Fix 1: Avoid circularity in Experiment S2 (2D Sloping Waveguide) by adding
explicit reciprocity-exploiting baselines on the EXACT SAME 5,000-sample dataset & 3 seeds:
  1. DeepONet (+Carrier, Sym)     : Explicit symmetrization G_sym(s,r) = 0.5*(g(s,r) + g(r,s))
  2. DeepONet (+Carrier, DataAug) : Reciprocity data augmentation (s,r,G) -> (r,s,G)
  3. Free-Modal (+DataAug)        : Same adiabatic modal skeleton + reciprocity data augmentation
Also benchmarks repeated-timing inference latency of DeepONet (+Carrier, Sym) vs HR-GNet.

Merges results directly into results/sim_s2_2d_sloping.json.
"""
import json
import math
import time
import numpy as np
import torch
import torch.nn as nn

from src.run_sim_2d_sloping import Sloping2DWaveguide, sample_2d_pairs, eval_gt, TRAIN_FREQS_2D, UNSEEN_FREQS_2D
from src.models import DeepONet, HRGNet, count_parameters
from src.run_sim_benchmarks import SEEDS, train_sim_model, eval_sim_model, audit_sim_physics, summarize_nested


class CarrierWrapper(nn.Module):
    """Wraps a neural baseline with the exact same cylindrical carrier as HR-GNet."""
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.c_ref = 1500.0
        self.r_ref = 1000.0

    def forward(self, xs, ys, zs, xr, yr, zr, f):
        out = self.base(xs, ys, zs, xr, yr, zr, f)
        r = torch.sqrt((xs - xr) ** 2 + (ys - yr) ** 2 + 1.0)
        amp = 1.0 / torch.sqrt(r / self.r_ref + 0.1)
        phi = -2.0 * math.pi * f * r / self.c_ref
        c_re, c_im = amp * torch.cos(phi), amp * torch.sin(phi)
        re = out[:, 0] * c_re - out[:, 1] * c_im
        im = out[:, 0] * c_im + out[:, 1] * c_re
        return torch.stack([re, im], dim=-1)


class SymmetrizedCarrierWrapper(nn.Module):
    """
    Explicit reciprocity symmetrization:
        G_sym(s, r; f) = 0.5 * (g_theta(s, r; f) + g_theta(r, s; f)) * carrier(r_sr, f)
    Guarantees eps_recip == 0 identically, at the cost of 2x forward evaluations.
    """
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.c_ref = 1500.0
        self.r_ref = 1000.0

    def forward(self, xs, ys, zs, xr, yr, zr, f):
        out_sr = self.base(xs, ys, zs, xr, yr, zr, f)
        out_rs = self.base(xr, yr, zr, xs, ys, zs, f)
        out = 0.5 * (out_sr + out_rs)
        r = torch.sqrt((xs - xr) ** 2 + (ys - yr) ** 2 + 1.0)
        amp = 1.0 / torch.sqrt(r / self.r_ref + 0.1)
        phi = -2.0 * math.pi * f * r / self.c_ref
        c_re, c_im = amp * torch.cos(phi), amp * torch.sin(phi)
        re = out[:, 0] * c_re - out[:, 1] * c_im
        im = out[:, 0] * c_im + out[:, 1] * c_re
        return torch.stack([re, im], dim=-1)

    @torch.no_grad()
    def predict_vla_grid_fast(self, x_grid, y_grid, z_cands, zr_arr, freq_hz: float):
        """
        Factorized MatMul evaluation for Symmetrized DeepONet on (Nt, Nz, E):
          - Forward term g(s, r): Branch on (Nt*Nz) sources, Trunk on (E) receivers.
          - Reverse term g(r, s): Branch on (E) receivers (as sources), Trunk on (Nt*Nz) sources (as receivers)!
        Both terms factorize cleanly via MatMul, costing ~2x single DeepONet Factorized MatMul!
        """
        Nt, Nz, E = len(x_grid), len(z_cands), len(zr_arr)
        dev = x_grid.device
        xs = x_grid.repeat_interleave(Nz)
        ys = y_grid.repeat_interleave(Nz)
        zs = z_cands.repeat(Nt)
        f_s = torch.full_like(xs, float(freq_hz))
        xr_0 = torch.zeros(E, device=dev)
        yr_0 = torch.zeros(E, device=dev)
        f_r = torch.full((E,), float(freq_hz), device=dev)

        # Forward g(s, r): Branch(s) @ Trunk(r)
        in_b_s = self.base._branch_input(xs, ys, zs, f_s)
        B_s = self.base.branch(in_b_s).reshape(Nt * Nz, 2, self.base.latent_modes)
        T_r = self.base.trunk(self.base._trunk_input(xr_0, yr_0, zr_arr))
        g_sr = torch.einsum("ncl,el->nec", B_s, T_r) + self.base.bias.view(1, 1, 2)

        # Reverse g(r, s): Branch(r) @ Trunk(s)
        in_b_r = self.base._branch_input(xr_0, yr_0, zr_arr, f_r)
        B_r = self.base.branch(in_b_r).reshape(E, 2, self.base.latent_modes)
        T_s = self.base.trunk(self.base._trunk_input(xs, ys, zs))
        g_rs = torch.einsum("ecl,nl->nec", B_r, T_s) + self.base.bias.view(1, 1, 2)

        out = 0.5 * (g_sr + g_rs).reshape(Nt, Nz, E, 2)
        r = torch.sqrt(x_grid ** 2 + y_grid ** 2 + 1.0).view(Nt, 1, 1)
        amp = 1.0 / torch.sqrt(r / self.r_ref + 0.1)
        phi = -2.0 * math.pi * float(freq_hz) * r / self.c_ref
        c_re, c_im = amp * torch.cos(phi), amp * torch.sin(phi)
        re = out[..., 0] * c_re - out[..., 1] * c_im
        im = out[..., 0] * c_im + out[..., 1] * c_re
        return torch.stack([re, im], dim=-1)


def augment_reciprocal_dataset(ds):
    """Reciprocity data augmentation: (s, r, G) -> {(s, r, G), (r, s, G)} (zero new observations)."""
    return {
        "xs": np.concatenate([ds["xs"], ds["xr"]]),
        "ys": np.concatenate([ds["ys"], ds["yr"]]),
        "zs": np.concatenate([ds["zs"], ds["zr"]]),
        "xr": np.concatenate([ds["xr"], ds["xs"]]),
        "yr": np.concatenate([ds["yr"], ds["ys"]]),
        "zr": np.concatenate([ds["zr"], ds["zs"]]),
        "f": np.concatenate([ds["f"], ds["f"]]),
        "g_ri": np.concatenate([ds["g_ri"], ds["g_ri"]], axis=0),
        "scale_factor": ds["scale_factor"],
    }


def benchmark_sym_deeponet_speed():
    """Repeated-timing speed check (224x50x21 @ 112 Hz, 2 CPU threads) matching bench_inference_speed.py."""
    data = np.load("data/swellex96/swellex96_s5_vla.npz")
    x_t = torch.tensor(data["x_s_m"].astype(np.float32))
    y_t = torch.tensor(data["y_s_m"].astype(np.float32))
    z_full = torch.linspace(2.0, 200.0, 50)
    zr = torch.tensor(data["vla_depths"].astype(np.float32))

    sym_dn = SymmetrizedCarrierWrapper(DeepONet(hidden_dim=84, latent_modes=40, n_freqs=6)).eval()
    hrg = HRGNet(arch="adiabatic", hidden_dim=80, z_dim=56, n_modes=36, n_blocks=2, modal_recip_mode="hard", use_complex_modes=False).eval()

    # Verify numerical equivalence of SymmetrizedCarrierWrapper fast vs pointwise
    with torch.no_grad():
        g_fast = sym_dn.predict_vla_grid_fast(x_t[:8], y_t[:8], z_full[:5], zr, 112.0)
        xs_e = x_t[:8].repeat_interleave(5 * len(zr))
        ys_e = y_t[:8].repeat_interleave(5 * len(zr))
        zs_e = z_full[:5].repeat(8).repeat_interleave(len(zr))
        xr_e = torch.zeros_like(xs_e)
        yr_e = torch.zeros_like(ys_e)
        zr_e = zr.repeat(8 * 5)
        f_e = torch.full_like(xs_e, 112.0)
        g_pw = sym_dn(xs_e, ys_e, zs_e, xr_e, yr_e, zr_e, f_e).reshape(8, 5, len(zr), 2)
        diff = float((g_fast - g_pw).abs().max().item())

    def time_fn(fn, warmup=5, repeats=25):
        for _ in range(warmup):
            fn()
        ts = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            fn()
            ts.append((time.perf_counter() - t0) * 1000.0)
        arr = np.array(ts)
        return {"mean_ms": float(np.mean(arr)), "std_ms": float(np.std(arr)), "median_ms": float(np.median(arr)), "p95_ms": float(np.percentile(arr, 95))}

    t_sym = time_fn(lambda: sym_dn.predict_vla_grid_fast(x_t, y_t, z_full, zr, 112.0))
    t_hrg = time_fn(lambda: hrg.predict_vla_grid_fast(x_t, y_t, z_full, zr, 112.0))
    return {
        "max_abs_diff": diff,
        "DeepONet_Carrier_Sym_Factorized": t_sym,
        "HRGNet_Adiabatic_Factorized": t_hrg,
        "speedup_hrg_vs_sym_deeponet": float(t_sym["median_ms"] / t_hrg["median_ms"]),
    }


def main():
    torch.set_num_threads(2)
    with open("results/sim_s2_2d_sloping.json") as f:
        out = json.load(f)

    all_freqs = sorted(TRAIN_FREQS_2D + UNSEEN_FREQS_2D)
    wg = Sloping2DWaveguide(all_freqs, dz=0.5)
    rng = np.random.default_rng(2026)
    tr_raw = sample_2d_pairs(rng, 5000, (400.0, 1600.0), (-100.0, 100.0), (12.0, 72.0), (105.0, 175.0), TRAIN_FREQS_2D)
    ds_train = eval_gt(wg, *tr_raw, scale_factor=None)
    ds_train_aug = augment_reciprocal_dataset(ds_train)
    sf = ds_train["scale_factor"]

    fwd_raw = sample_2d_pairs(rng, 1000, (400.0, 1600.0), (-100.0, 100.0), (12.0, 72.0), (105.0, 175.0), TRAIN_FREQS_2D)
    ds_fwd = eval_gt(wg, *fwd_raw, scale_factor=sf)
    ds_rev = eval_gt(wg, fwd_raw[3], fwd_raw[4], fwd_raw[5], fwd_raw[0], fwd_raw[1], fwd_raw[2], fwd_raw[6], scale_factor=sf)
    surf_raw = sample_2d_pairs(rng, 500, (400.0, 1600.0), (-100.0, 100.0), (0.5, 5.0), (105.0, 175.0), TRAIN_FREQS_2D)
    ds_surf = eval_gt(wg, *surf_raw, scale_factor=sf)
    uf_raw = sample_2d_pairs(rng, 1000, (400.0, 1600.0), (-100.0, 100.0), (12.0, 72.0), (105.0, 175.0), UNSEEN_FREQS_2D)
    ds_uf_fwd = eval_gt(wg, *uf_raw, scale_factor=sf)
    ds_uf_rev = eval_gt(wg, uf_raw[3], uf_raw[4], uf_raw[5], uf_raw[0], uf_raw[1], uf_raw[2], uf_raw[6], scale_factor=sf)

    # Note: DataAug doubles dataset size (10,000), so use batch_size=512 (same gradient steps/epoch = 20 as 5000/256!)
    # for 100% fair optimizer step budget!
    new_configs = [
        ("DeepONet (+Carrier, Sym)",     lambda: SymmetrizedCarrierWrapper(DeepONet(hidden_dim=84, latent_modes=40, n_freqs=6)), ds_train,     256),
        ("DeepONet (+Carrier, DataAug)", lambda: CarrierWrapper(DeepONet(hidden_dim=84, latent_modes=40, n_freqs=6)),            ds_train_aug, 512),
        ("Free-Modal (+DataAug)",        lambda: HRGNet(arch="adiabatic", hidden_dim=78, z_dim=44, n_modes=36, n_blocks=2, modal_recip_mode="free", use_complex_modes=False), ds_train_aug, 512),
    ]

    for name, factory, train_ds, bs in new_configs:
        print(f"\n--- Running {name} (N={len(train_ds['xs'])}, bs={bs}) ---", flush=True)
        runs = []
        n_params = count_parameters(factory())
        for seed in SEEDS:
            model = factory()
            model, dt = train_sim_model(model, train_ds, wg.ssp_z, wg.ssp_c, model_type="standard", epochs=220, batch_size=bs, lr=3e-3, seed=seed)
            eps_rec, eps_bc = audit_sim_physics(model)
            runs.append({
                "seed": seed, "train_time_s": dt, "eps_recip": eps_rec, "eps_bc": eps_bc,
                "fwd": eval_sim_model(model, ds_fwd),
                "rev": eval_sim_model(model, ds_rev),
                "surf": eval_sim_model(model, ds_surf),
                "unseen_fwd": eval_sim_model(model, ds_uf_fwd),
                "unseen_rev": eval_sim_model(model, ds_uf_rev),
            })
            print(f"  seed={seed} ({dt:.1f}s) | Fwd L2={runs[-1]['fwd']['rel_l2']:.3f} Coh={runs[-1]['fwd']['coh']:.3f} | "
                  f"Rev L2={runs[-1]['rev']['rel_l2']:.3f} Coh={runs[-1]['rev']['coh']:.3f} | Surf L2={runs[-1]['surf']['rel_l2']:.3f} | Rec={eps_rec:.1e}", flush=True)
        out["models"][name] = {"params": n_params, "runs": runs, "summary": summarize_nested(runs)}
        with open("results/sim_s2_2d_sloping.json", "w") as f:
            json.dump(out, f, indent=2)

    speed = benchmark_sym_deeponet_speed()
    out["sym_deeponet_speed"] = speed
    with open("results/sim_s2_2d_sloping.json", "w") as f:
        json.dump(out, f, indent=2)

    print("\n================ UPDATED EXP S2: RECIPROCITY-AWARE BASELINES COMPARISON (3 SEEDS) ================")
    for name in ["DeepONet (+Carrier)", "DeepONet (+Carrier, Sym)", "DeepONet (+Carrier, DataAug)", "Free-Modal", "Free-Modal (+DataAug)", "Soft-Modal", "HR-GNet w/o BC", "HR-GNet"]:
        sm = out["models"][name]["summary"]
        print(f"{name:28s} | Fwd L2={sm['fwd']['rel_l2_mean']:.3f} Coh={sm['fwd']['coh_mean']:.3f} TL={sm['fwd']['tl_mae_db_mean']:.2f}dB | "
              f"Rev L2={sm['rev']['rel_l2_mean']:.3f} Coh={sm['rev']['coh_mean']:.3f} TL={sm['rev']['tl_mae_db_mean']:.2f}dB | "
              f"Surf L2={sm['surf']['rel_l2_mean']:.3f} | UnseenF(F/R)={sm['unseen_fwd']['coh_mean']:.3f}/{sm['unseen_rev']['coh_mean']:.3f} | "
              f"Rec={sm['eps_recip_mean']:.1e} BC={sm['eps_bc_mean']:.1e}")
    print(f"\nRepeated Inference Speed (224x50x21 @ 112Hz): Sym-DeepONet={speed['DeepONet_Carrier_Sym_Factorized']['median_ms']:.2f} ms vs "
          f"HR-GNet={speed['HRGNet_Adiabatic_Factorized']['median_ms']:.2f} ms -> Speedup = {speed['speedup_hrg_vs_sym_deeponet']:.2f}x (diff={speed['max_abs_diff']:.2e})")


if __name__ == "__main__":
    main()
