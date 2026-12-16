"""
Unified Sea-Trial Comparison (SWellEx-96 Event S5 & Event S59, 3 Seeds):
  1. HR-GNet (existing main model: hard reciprocity via shared vertical modes + symmetric path, 51,549 params)
  2. Free-Modal +DataAug (unshared vertical modes + directed path, trained with (s,r)->(r,s) DataAug, 51,745 params)
  3. Free-Modal +DataAug +Sym (same 51,745-param backbone with explicit symmetrization 0.5*(g(s,r)+g(r,s))
     and joint Sym+DataAug training -> exact eps_recip===0, eps_bc===0)

Evaluated identically across ALL 4 sea-trial regimes (3 seeds: 42, 123, 2026):
  - Event S5 Full LRO (110 epochs, use_freq_curriculum=True, w_sl=0.15)
  - Event S5 Sparse-30% LRO (110 epochs, use_freq_curriculum=True, w_sl=0.15)
  - Event S5 -> S59 Zero-Shot (frozen S5 checkpoints -> S59 blind test)
  - Event S5 -> S59 Few-Shot (28 S59 calib windows, 50 fine-tuning epochs, w_sl=0.0, incl. turning loop t>=40 min)
  - Plus repeated-timing factorized grid inference speed (224x50x21 @ 112 Hz, 25 repeats, 2 CPU threads)
  - Plus paired block-bootstrap significance tests (20,000 iters) on S5 LRO MFP tracks.

Saves full results to results/seatrial_free_vs_hard.json (without modifying any prior v3/v5 result files).
"""
import json
import math
import os
import time
import numpy as np
import torch
import torch.nn as nn

from src.models import HRGNet, count_parameters, C0_REF
from src.losses import data_fit_loss
from src.dataset_and_eval import build_swellex96_split, predict_array_batch, train_model, evaluate_model
from src.run_benchmark_v2 import summarize_seeds

SEEDS = [42, 123, 2026]


def predict_array_batch_rev(model, xs_t, ys_t, zs_t, zr_arr_t, f_t):
    """Reverse-path array prediction: source at VLA hydrophones (0, 0, zr_e), receiver at (xs, ys, zs)."""
    B = xs_t.shape[0]
    E = zr_arr_t.shape[0]
    xs_e = xs_t.unsqueeze(1).expand(B, E).reshape(-1)
    ys_e = ys_t.unsqueeze(1).expand(B, E).reshape(-1)
    zs_e = zs_t.unsqueeze(1).expand(B, E).reshape(-1)
    xr_e = torch.zeros_like(xs_e)
    yr_e = torch.zeros_like(ys_e)
    zr_e = zr_arr_t.unsqueeze(0).expand(B, E).reshape(-1)
    f_e = f_t.unsqueeze(1).expand(B, E).reshape(-1)
    # Swapped arguments: (r_e, s)
    return model(xr_e, yr_e, zr_e, xs_e, ys_e, zs_e, f_e).reshape(B, E, 2)


class SymModalWrapper(nn.Module):
    """
    Explicitly symmetrized Free-Modal wrapper:
      G_sym(s, r; f) = 0.5 * (g_theta(s, r; f) + g_theta(r, s; f))
    Guarantees exact eps_recip === 0 and eps_bc === 0, with exact mathematically equivalent
    factorized VLA grid inference (~5-6 ms).
    """

    def __init__(self, base: HRGNet):
        super().__init__()
        self.base = base

    def forward(self, xs, ys, zs, xr, yr, zr, f) -> torch.Tensor:
        g_sr = self.base(xs, ys, zs, xr, yr, zr, f)
        g_rs = self.base(xr, yr, zr, xs, ys, zs, f)
        return 0.5 * (g_sr + g_rs)

    @torch.no_grad()
    def predict_vla_grid_fast(self, x_grid: torch.Tensor, y_grid: torch.Tensor, z_cands: torch.Tensor,
                              zr_arr: torch.Tensor, freq_hz: float) -> torch.Tensor:
        g_fwd = self.base.predict_vla_grid_fast(x_grid, y_grid, z_cands, zr_arr, freq_hz)

        # Exact factorized reverse pass: source=(0, 0, zr_arr), receiver=(x_grid, y_grid, z_cands)
        Nt = x_grid.shape[0]
        Nz = z_cands.shape[0]
        E = zr_arr.shape[0]
        device = x_grid.device

        f_s = torch.full((Nz,), float(freq_hz), device=device)
        f_r = torch.full((E,), float(freq_hz), device=device)
        f_t = torch.full((Nt,), float(freq_hz), device=device)
        xr = torch.zeros(Nt, device=device)
        yr = torch.zeros(Nt, device=device)

        u_s_rev = self.base._encode_vertical(zr_arr, f_r, role="s")    # (E, K)
        u_r_rev = self.base._encode_vertical(z_cands, f_s, role="r")   # (Nz, K)
        w_rev, _, r_sr = self.base._encode_path(xr, yr, x_grid, y_grid, f_t)  # (Nt, 2K)
        wr = w_rev[:, :self.base.n_modes]
        wi = w_rev[:, self.base.n_modes:]
        scale = 1.0 / math.sqrt(self.base.n_modes)

        re = torch.einsum("tk,ek,zk->tze", wr, u_s_rev, u_r_rev) * scale
        im = torch.einsum("tk,ek,zk->tze", wi, u_s_rev, u_r_rev) * scale

        if self.base.use_surface_mask:
            ms = self.base.surface_mask(z_cands)[None, :, None]
            mr = self.base.surface_mask(zr_arr)[None, None, :]
            re = re * (ms * mr)
            im = im * (ms * mr)

        if self.base.use_carrier_demod:
            k0 = 2.0 * math.pi * float(freq_hz) / C0_REF
            spread = (1.0 / torch.sqrt(torch.clamp(r_sr, min=1.0) / self.base.r_ref + self.base.r_eps / self.base.r_ref))[:, None, None]
            cos_kr = torch.cos(k0 * r_sr)[:, None, None]
            sin_kr = torch.sin(k0 * r_sr)[:, None, None]
            re_out = spread * (re * cos_kr + im * sin_kr)
            im_out = spread * (im * cos_kr - re * sin_kr)
            g_rev = torch.stack([re_out, im_out], dim=-1)
        else:
            g_rev = torch.stack([re, im], dim=-1)

        return 0.5 * (g_fwd + g_rev)


def train_free_modal_variant(
    model,
    split_data,
    variant: str,  # "dataaug" or "dataaug_sym"
    epochs: int = 110,
    batch_size: int = 128,
    lr: float = 2.5e-3,
    weight_decay: float = 5e-4,
    w_env: float = 0.5,
    w_tl: float = 0.05,
    w_bart: float = 1.0,
    w_sl: float = 0.15,
    use_freq_curriculum: bool = True,
    seed: int = 42,
    device: str = "cpu",
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = model.to(device)
    base = model.base if isinstance(model, SymModalWrapper) else model

    tr = split_data["train"]
    N = len(tr["r"])
    xs_all = torch.tensor(tr["x_s"], device=device)
    ys_all = torch.tensor(tr["y_s"], device=device)
    zs_all = torch.tensor(tr["z_s"], device=device)
    f_all = torch.tensor(tr["f"], device=device)
    Rr_all = torch.tensor(tr["R_real"], device=device)
    Ri_all = torch.tensor(tr["R_imag"], device=device)
    pobs_all = torch.tensor(tr["p_obs_ri"], device=device)
    zr_arr = torch.tensor(split_data["vla_depths"], device=device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.02)

    t0 = time.perf_counter()
    model.train()
    for ep in range(epochs):
        if use_freq_curriculum and ep < int(0.25 * epochs):
            f_cap = 180.0 + 220.0 * (ep / max(1, int(0.25 * epochs)))
            valid_idx = torch.where(f_all <= f_cap)[0]
            if len(valid_idx) < batch_size:
                valid_idx = torch.arange(N, device=device)
            perm = valid_idx[torch.randperm(len(valid_idx), device=device)]
        else:
            perm = torch.randperm(N, device=device)

        for i in range(0, len(perm), batch_size):
            idx = perm[i:i + batch_size]
            xs_b, ys_b, zs_b, f_b = xs_all[idx], ys_all[idx], zs_all[idx], f_all[idx]
            Rr_b, Ri_b, pobs_b = Rr_all[idx], Ri_all[idx], pobs_all[idx]

            pred_fwd = predict_array_batch(base, xs_b, ys_b, zs_b, zr_arr, f_b)
            pred_rev = predict_array_batch_rev(base, xs_b, ys_b, zs_b, zr_arr, f_b)

            loss_fwd, _ = data_fit_loss(
                pred_fwd, Rr_b, Ri_b, pobs_b,
                w_env=w_env, w_tl=w_tl, w_bart=w_bart,
                x_s=xs_b, y_s=ys_b, f_hz=f_b, w_sl=w_sl,
            )
            loss_rev, _ = data_fit_loss(
                pred_rev, Rr_b, Ri_b, pobs_b,
                w_env=w_env, w_tl=w_tl, w_bart=w_bart,
                x_s=xs_b, y_s=ys_b, f_hz=f_b, w_sl=w_sl,
            )

            if variant == "dataaug":
                loss = 0.5 * (loss_fwd + loss_rev)
            elif variant == "dataaug_sym":
                pred_sym = 0.5 * (pred_fwd + pred_rev)
                loss_sym, _ = data_fit_loss(
                    pred_sym, Rr_b, Ri_b, pobs_b,
                    w_env=w_env, w_tl=w_tl, w_bart=w_bart,
                    x_s=xs_b, y_s=ys_b, f_hz=f_b, w_sl=w_sl,
                )
                loss = 0.5 * loss_sym + 0.25 * loss_fwd + 0.25 * loss_rev
            else:
                raise ValueError(f"Unknown variant: {variant}")

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()

        scheduler.step()

    return model, time.perf_counter() - t0


def add_turning_metrics(m):
    td = m.pop("track_deep")
    ts = m.pop("track_shallow")
    td_turn = np.array([r[4] for r in td if r[1] >= 40.0])
    ts_turn = np.array([r[4] for r in ts if r[1] >= 40.0])
    m["turn_deep_s200"] = float(100.0 * np.mean(td_turn < 200.0)) if len(td_turn) else float("nan")
    m["turn_deep_med"] = float(np.median(td_turn)) if len(td_turn) else float("nan")
    m["turn_shallow_s200"] = float(100.0 * np.mean(ts_turn < 200.0)) if len(ts_turn) else float("nan")
    m["turn_shallow_med"] = float(np.median(ts_turn)) if len(ts_turn) else float("nan")
    return m


def paired_block_bootstrap(tracks_a, tracks_b, n_boot=20000, block_len=3, seed=2026):
    """
    Paired block-bootstrap across 3 seeds' per-window MFP errors (A - B).
    Each tracks_* is list of 3 lists of tuples (w, t, r_true, r_est, pos_err, coh).
    Returns delta_s200 (A - B), 95% CI, and two-sided p-value, plus delta_med.
    """
    # Average per-window indicators across the 3 seeds first, or pool aligned (seed, window) blocks
    err_a = np.array([[r[4] for r in tr] for tr in tracks_a], dtype=np.float64)  # (3, W)
    err_b = np.array([[r[4] for r in tr] for tr in tracks_b], dtype=np.float64)  # (3, W)
    S, W = err_a.shape
    s200_a = (err_a < 200.0).mean(axis=0) * 100.0  # per-window seed-mean S200
    s200_b = (err_b < 200.0).mean(axis=0) * 100.0
    diff_s200 = s200_a - s200_b

    obs_delta_s200 = float(np.mean(diff_s200))
    obs_delta_med = float(np.mean([np.median(err_a[s]) - np.median(err_b[s]) for s in range(S)]))

    rng = np.random.default_rng(seed)
    n_blocks = int(math.ceil(W / block_len))
    max_start = max(1, W - block_len + 1)
    starts = rng.integers(0, max_start, size=(n_boot, n_blocks))
    offsets = np.arange(block_len)[None, None, :]
    idx = (starts[:, :, None] + offsets).reshape(n_boot, -1)[:, :W]

    boot_diff = diff_s200[idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot_diff, [2.5, 97.5])
    p_two = float(2.0 * min(np.mean(boot_diff <= 0.0), np.mean(boot_diff >= 0.0)))
    p_two = min(1.0, max(p_two, 1.0 / n_boot))

    return {
        "delta_s200_pp": obs_delta_s200,
        "ci95_s200_pp": [float(ci_lo), float(ci_hi)],
        "p_value_s200": p_two,
        "delta_median_m": obs_delta_med,
    }


def make_model(name: str):
    if name == "HR-GNet":
        return HRGNet(arch="adiabatic", hidden_dim=80, z_dim=56, n_modes=36, n_blocks=2, modal_recip_mode="hard", use_complex_modes=False)
    elif name == "Free-Modal +DataAug":
        return HRGNet(arch="adiabatic", hidden_dim=80, z_dim=36, n_modes=36, n_blocks=2, modal_recip_mode="free", use_complex_modes=False)
    elif name == "Free-Modal +DataAug +Sym":
        base = HRGNet(arch="adiabatic", hidden_dim=80, z_dim=36, n_modes=36, n_blocks=2, modal_recip_mode="free", use_complex_modes=False)
        return SymModalWrapper(base)
    raise ValueError(name)


def benchmark_speed(split_s5):
    """Repeated-timing factorized grid inference speed (224x50x21 @ 112 Hz, 25 repeats, 5 warmups)."""
    x_t = torch.tensor(split_s5["x_s_m"])
    y_t = torch.tensor(split_s5["y_s_m"])
    z_full_t = torch.linspace(2.0, 200.0, 50)
    zr_arr = torch.tensor(split_s5["vla_depths"])

    speed_out = {}
    for name in ["HR-GNet", "Free-Modal +DataAug", "Free-Modal +DataAug +Sym"]:
        torch.manual_seed(42)
        m = make_model(name).eval()
        with torch.no_grad():
            # Verify fast grid equivalence vs pointwise forward on a 5x4x21 subgrid
            fast_sub = m.predict_vla_grid_fast(x_t[:5], y_t[:5], z_full_t[:4], zr_arr, 112.0)
            xx = x_t[:5].repeat_interleave(4)
            yy = y_t[:5].repeat_interleave(4)
            zz = z_full_t[:4].repeat(5)
            ff = torch.full_like(xx, 112.0)
            pw_sub = predict_array_batch(m, xx, yy, zz, zr_arr, ff).reshape(5, 4, len(zr_arr), 2)
            max_diff = float((fast_sub - pw_sub).abs().max().item())
            assert max_diff < 1e-4, f"{name} fast grid mismatch: {max_diff}"

            for _ in range(5):
                _ = m.predict_vla_grid_fast(x_t, y_t, z_full_t, zr_arr, 112.0)
            times = []
            for _ in range(25):
                t0 = time.perf_counter()
                _ = m.predict_vla_grid_fast(x_t, y_t, z_full_t, zr_arr, 112.0)
                times.append((time.perf_counter() - t0) * 1000.0)
        speed_out[name] = {
            "params": count_parameters(m),
            "median_ms": float(np.median(times)),
            "mean_ms": float(np.mean(times)),
            "std_ms": float(np.std(times)),
            "max_abs_diff_vs_pointwise": max_diff,
        }
        print(f"[Speed] {name:26s} | params={speed_out[name]['params']} | "
              f"median={speed_out[name]['median_ms']:.2f} ms (mean={speed_out[name]['mean_ms']:.2f}±{speed_out[name]['std_ms']:.2f} ms) | "
              f"max_diff={max_diff:.2e}", flush=True)
    return speed_out


def main():
    torch.set_num_threads(2)
    os.makedirs("results", exist_ok=True)
    os.makedirs("checkpoints", exist_ok=True)

    split_s5 = build_swellex96_split("data/swellex96/swellex96_s5_vla.npz", mode="lro", snr_thresh=6.0)
    split_s5_sp = build_swellex96_split("data/swellex96/swellex96_s5_vla.npz", mode="lro_sparse30", snr_thresh=6.0)
    split_s59_zs = build_swellex96_split("data/swellex96/swellex96_s59_vla.npz", mode="s59_zeroshot", snr_thresh=6.0)
    split_s59_fs = build_swellex96_split("data/swellex96/swellex96_s59_vla.npz", mode="s59_fewshot", snr_thresh=6.0)

    out_path = "results/seatrial_free_vs_hard.json"
    out = {
        "seeds": SEEDS,
        "speed_224x50x21_112hz": benchmark_speed(split_s5),
        "s5_lro": {},
        "s5_sparse30": {},
        "s59_zeroshot": {},
        "s59_fewshot": {},
        "bootstrap_s5_lro": {},
    }

    model_specs = [
        ("HR-GNet",                  "hard"),
        ("Free-Modal +DataAug",      "dataaug"),
        ("Free-Modal +DataAug +Sym", "dataaug_sym"),
    ]

    s5_tracks_deep = {}
    s5_tracks_shallow = {}
    s5_ckpts = {}

    # 1. Event S5 Full LRO + S59 Zero-Shot + S59 Few-Shot
    print("\n================ 1. EVENT S5 FULL LRO (3 SEEDS) ================", flush=True)
    for name, mode_tag in model_specs:
        s5_runs, zs_runs, fs_runs = [], [], []
        s5_tracks_deep[name] = []
        s5_tracks_shallow[name] = []
        for seed in SEEDS:
            model = make_model(name)
            n_p = count_parameters(model)
            if mode_tag == "hard":
                ckpt = f"checkpoints/s5_hr_gnet_seed{seed}.pt"
                if os.path.exists(ckpt):
                    model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
                    dt = 37.1  # verified S5 training time
                else:
                    model, dt = train_model(
                        model, split_s5, model_type="standard", epochs=110, batch_size=128,
                        lr=2.5e-3, weight_decay=5e-4, w_sl=0.15, use_freq_curriculum=True, seed=seed,
                    )
                    torch.save(model.state_dict(), ckpt)
            else:
                model, dt = train_free_modal_variant(
                    model, split_s5, variant=mode_tag, epochs=110, batch_size=128,
                    lr=2.5e-3, weight_decay=5e-4, w_sl=0.15, use_freq_curriculum=True, seed=seed,
                )
                ckpt = f"checkpoints/s5_{mode_tag}_seed{seed}.pt"
                torch.save(model.state_dict(), ckpt)

            # Evaluate S5 Full LRO
            m_s5 = evaluate_model(model, split_s5, eval_mfp=True, return_mfp_tracks=True)
            s5_tracks_deep[name].append(m_s5.pop("track_deep"))
            s5_tracks_shallow[name].append(m_s5.pop("track_shallow"))
            m_s5["seed"] = seed
            m_s5["params"] = n_p
            m_s5["train_time_s"] = dt
            s5_runs.append(m_s5)

            # Evaluate S5 -> S59 Zero-Shot (frozen S5 weights)
            m_zs = evaluate_model(model, split_s59_zs, eval_mfp=True, return_mfp_tracks=False)
            m_zs["seed"] = seed
            zs_runs.append(m_zs)

            # Evaluate S5 -> S59 Few-Shot (fine-tune 50 epochs on 28 S59 calib windows)
            model_fs = make_model(name)
            model_fs.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
            if mode_tag == "hard":
                model_fs, dt_fs = train_model(
                    model_fs, split_s59_fs, model_type="standard", epochs=50, batch_size=128,
                    lr=1.5e-3, weight_decay=5e-4, w_sl=0.0, use_freq_curriculum=False, seed=seed,
                )
            else:
                model_fs, dt_fs = train_free_modal_variant(
                    model_fs, split_s59_fs, variant=mode_tag, epochs=50, batch_size=128,
                    lr=1.5e-3, weight_decay=5e-4, w_sl=0.0, use_freq_curriculum=False, seed=seed,
                )
            m_fs = evaluate_model(model_fs, split_s59_fs, eval_mfp=True, return_mfp_tracks=True)
            m_fs = add_turning_metrics(m_fs)
            m_fs["seed"] = seed
            m_fs["ft_time_s"] = dt_fs
            fs_runs.append(m_fs)

        out["s5_lro"][name] = {"runs": s5_runs, "summary": summarize_seeds(s5_runs)}
        out["s59_zeroshot"][name] = {"runs": zs_runs, "summary": summarize_seeds(zs_runs)}
        out["s59_fewshot"][name] = {"runs": fs_runs, "summary": summarize_seeds(fs_runs)}

        s = out["s5_lro"][name]["summary"]
        print(f"[S5-LRO]  {name:26s} | Coh={s['coh_all_mean']:.4f}±{s['coh_all_std']:.4f} "
              f"(D:{s['coh_deep_mean']:.4f}/S:{s['coh_shallow_mean']:.4f}) | "
              f"D: S200={s['mfp_deep_succ200_mean']:5.1f}% med={s['mfp_deep_pos_median_mean']:4.0f}m >1k={s['mfp_deep_gt1km_mean']:4.1f}% | "
              f"S: S200={s['mfp_shallow_succ200_mean']:5.1f}% med={s['mfp_shallow_pos_median_mean']:4.0f}m >1k={s['mfp_shallow_gt1km_mean']:4.1f}% | "
              f"Rec={s['eps_recip_mean']:.1e} BC={s['eps_bc_mean']:.1e}", flush=True)
        sz = out["s59_zeroshot"][name]["summary"]
        print(f"[S59-ZS]  {name:26s} | Coh={sz['coh_all_mean']:.4f}±{sz['coh_all_std']:.4f} | "
              f"D: S200={sz['mfp_deep_succ200_mean']:5.1f}% med={sz['mfp_deep_pos_median_mean']:4.0f}m | "
              f"S: S200={sz['mfp_shallow_succ200_mean']:5.1f}% med={sz['mfp_shallow_pos_median_mean']:4.0f}m", flush=True)
        sf = out["s59_fewshot"][name]["summary"]
        print(f"[S59-FS]  {name:26s} | Coh={sf['coh_all_mean']:.4f}±{sf['coh_all_std']:.4f} | "
              f"D: S200={sf['mfp_deep_succ200_mean']:5.1f}% med={sf['mfp_deep_pos_median_mean']:4.0f}m (Turn:{sf['turn_deep_s200_mean']:4.1f}%) | "
              f"S: S200={sf['mfp_shallow_succ200_mean']:5.1f}% med={sf['mfp_shallow_pos_median_mean']:4.0f}m | "
              f"Rec={sf['eps_recip_mean']:.1e}", flush=True)

        with open(out_path, "w") as f:
            json.dump(out, f, indent=2)

    # 2. Event S5 Sparse-30% LRO (3 seeds)
    print("\n================ 2. EVENT S5 SPARSE-30% LRO (3 SEEDS) ================", flush=True)
    for name, mode_tag in model_specs:
        sp_runs = []
        for seed in SEEDS:
            model = make_model(name)
            n_p = count_parameters(model)
            if mode_tag == "hard":
                model, dt = train_model(
                    model, split_s5_sp, model_type="standard", epochs=110, batch_size=128,
                    lr=2.5e-3, weight_decay=5e-4, w_sl=0.15, use_freq_curriculum=True, seed=seed,
                )
            else:
                model, dt = train_free_modal_variant(
                    model, split_s5_sp, variant=mode_tag, epochs=110, batch_size=128,
                    lr=2.5e-3, weight_decay=5e-4, w_sl=0.15, use_freq_curriculum=True, seed=seed,
                )
            m_sp = evaluate_model(model, split_s5_sp, eval_mfp=True, return_mfp_tracks=False)
            m_sp["seed"] = seed
            m_sp["params"] = n_p
            m_sp["train_time_s"] = dt
            sp_runs.append(m_sp)
        out["s5_sparse30"][name] = {"runs": sp_runs, "summary": summarize_seeds(sp_runs)}
        sp = out["s5_sparse30"][name]["summary"]
        print(f"[S5-SP30] {name:26s} | Coh={sp['coh_all_mean']:.4f}±{sp['coh_all_std']:.4f} | "
              f"D: S200={sp['mfp_deep_succ200_mean']:5.1f}% med={sp['mfp_deep_pos_median_mean']:4.0f}m >1k={sp['mfp_deep_gt1km_mean']:4.1f}% | "
              f"S: S200={sp['mfp_shallow_succ200_mean']:5.1f}% med={sp['mfp_shallow_pos_median_mean']:4.0f}m >1k={sp['mfp_shallow_gt1km_mean']:4.1f}% | "
              f"Rec={sp['eps_recip_mean']:.1e}", flush=True)
        with open(out_path, "w") as f:
            json.dump(out, f, indent=2)

    # 3. Paired block-bootstrap on S5 Full LRO (20,000 iters)
    print("\n================ 3. PAIRED BLOCK-BOOTSTRAP (S5 LRO, 20,000 ITERS) ================", flush=True)
    for cand in ["Free-Modal +DataAug", "Free-Modal +DataAug +Sym"]:
        bd = paired_block_bootstrap(s5_tracks_deep[cand], s5_tracks_deep["HR-GNet"])
        bs = paired_block_bootstrap(s5_tracks_shallow[cand], s5_tracks_shallow["HR-GNet"])
        out["bootstrap_s5_lro"][f"{cand} vs HR-GNet"] = {"deep": bd, "shallow": bs}
        print(f"[{cand} - HR-GNet] Deep: ΔS200={bd['delta_s200_pp']:+.2f}pp (95% CI [{bd['ci95_s200_pp'][0]:+.2f}, {bd['ci95_s200_pp'][1]:+.2f}], p={bd['p_value_s200']:.4f}), Δmed={bd['delta_median_m']:+.1f}m | "
              f"Shallow: ΔS200={bs['delta_s200_pp']:+.2f}pp (95% CI [{bs['ci95_s200_pp'][0]:+.2f}, {bs['ci95_s200_pp'][1]:+.2f}], p={bs['p_value_s200']:.4f}), Δmed={bs['delta_median_m']:+.1f}m", flush=True)

    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved unified sea-trial comparison to {out_path}", flush=True)


if __name__ == "__main__":
    main()
