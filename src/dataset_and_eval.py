"""
SWellEx-96 Sea-Trial Dataset Splits (Full 3D GPS Coordinates), Training Loop, and Unified Evaluation Harness.

Supports:
  - Event S5 splits: "lro", "lro_sparse30", "lfo"
  - Event S59 cross-event splits: "s59_zeroshot", "s59_fewshot"
  - Unified fair training loop with optional in-batch sidelobe-suppression loss (w_sl)
    and soft_recip / soft_modal / ocean_pinn penalties.
  - Complete MFP metrics: mean error, median error, RMSE, S200, S100, >1 km outlier rate,
    depth accuracy, MSL, latency, plus per-window tracks for all seeds!
"""
import time
import numpy as np
import torch

from src.losses import data_fit_loss, complex_bartlett_coherence, soft_reciprocity_and_bc_loss, helmholtz_pde_and_bc_loss

LFO_TEST_FREQS = {79.0, 148.0, 235.0, 145.0, 232.0}


def build_swellex96_split(npz_path: str, mode: str = "lro", snr_thresh: float = 6.0):
    d = np.load(npz_path)
    t_min = d["t_min"]
    ranges_m = d["ranges_m"]
    x_s_m = d["x_s_m"]
    y_s_m = d["y_s_m"]
    vla_depths = d["vla_depths"]
    all_freqs = d["all_freqs"]
    source_depths = d["source_depths"]
    csd = d["csd"]
    u1 = d["u1"]
    lam1 = d["lam1"]
    snr_db = d["snr_db"]
    ssp_z = d["ssp_z"]
    ssp_c = d["ssp_c"]

    W, F_all, E = u1.shape
    train_mask = np.zeros((W, F_all), dtype=bool)
    test_mask = np.zeros((W, F_all), dtype=bool)

    if mode in ("lro", "lro_sparse30"):
        win_is_test = np.zeros(W, dtype=bool)
        win_is_train = np.zeros(W, dtype=bool)
        for w in range(W):
            mod = w % 8
            if mod in (3, 4):
                win_is_test[w] = True
            elif mod in (0, 1, 6, 7):
                win_is_train[w] = True
        if mode == "lro_sparse30":
            tr_idx = np.where(win_is_train)[0]
            win_is_train[:] = False
            win_is_train[tr_idx[::3]] = True
        train_mask[win_is_train, :] = True
        test_mask[win_is_test, :] = True
    elif mode == "lfo":
        for fi, freq in enumerate(all_freqs):
            if float(freq) in LFO_TEST_FREQS:
                test_mask[:, fi] = True
            else:
                train_mask[:, fi] = True
    elif mode == "s59_zeroshot":
        # All valid windows in S59 are blind test windows
        test_mask[:, :] = True
    elif mode == "s59_fewshot":
        # ~15% calibration windows evenly spaced across S59 (1 window every 7, with 1-window guard buffer on both sides)
        win_is_train = np.zeros(W, dtype=bool)
        win_is_test = np.zeros(W, dtype=bool)
        for w in range(W):
            mod = w % 7
            if mod == 0:
                win_is_train[w] = True
            elif mod in (2, 3, 4, 5):
                win_is_test[w] = True
            # mod 1 and 6 are 20s guard buffers -> 0% waveform overlap!
        train_mask[win_is_train, :] = True
        test_mask[win_is_test, :] = True
    else:
        raise ValueError(f"Unknown split mode: {mode}")

    valid = snr_db > snr_thresh
    train_mask &= valid
    test_mask &= valid

    amp_raw = np.sqrt(np.maximum(lam1, 1e-12))
    freq_scale = np.ones(F_all, dtype=np.float64)
    known_f, known_s = [], []
    ref_mask = train_mask if np.any(train_mask) else test_mask
    for fi in range(F_all):
        m = ref_mask[:, fi]
        if np.any(m):
            s_val = float(np.median(amp_raw[m, fi] * np.sqrt(ranges_m[m] / 1000.0)))
            freq_scale[fi] = max(s_val, 1e-8)
            known_f.append(float(all_freqs[fi]))
            known_s.append(freq_scale[fi])
    for fi in range(F_all):
        if not np.any(ref_mask[:, fi]):
            idx_near = int(np.argmin(np.abs(np.array(known_f) - all_freqs[fi])))
            freq_scale[fi] = known_s[idx_near]

    def pack(mask):
        ws, fs = np.where(mask)
        if len(ws) == 0:
            return {
                "w_idx": ws, "f_idx": fs,
                "x_s": np.zeros(0, np.float32), "y_s": np.zeros(0, np.float32),
                "r": np.zeros(0, np.float32), "z_s": np.zeros(0, np.float32),
                "f": np.zeros(0, np.float32), "t_min": np.zeros(0, np.float32),
                "R_real": np.zeros((0, E, E), np.float32), "R_imag": np.zeros((0, E, E), np.float32),
                "p_obs_ri": np.zeros((0, E, 2), np.float32), "snr_db": np.zeros(0, np.float32),
            }
        R_sub = csd[ws, fs]
        tr = np.real(np.trace(R_sub, axis1=-2, axis2=-1))[:, None, None] + 1e-12
        R_norm = (R_sub / tr).astype(np.complex64)
        amp_norm = (amp_raw[ws, fs] / freq_scale[fs]).astype(np.float32)
        p_obs = (amp_norm[:, None] * u1[ws, fs]).astype(np.complex64)
        return {
            "w_idx": ws,
            "f_idx": fs,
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
        "vla_depths": vla_depths.astype(np.float32),
        "ssp_z": ssp_z.astype(np.float32),
        "ssp_c": ssp_c.astype(np.float32),
        "all_freqs": all_freqs.astype(np.float32),
        "ranges_m": ranges_m.astype(np.float32),
        "x_s_m": x_s_m.astype(np.float32),
        "y_s_m": y_s_m.astype(np.float32),
        "t_min": t_min.astype(np.float32),
        "csd": csd,
        "snr_db": snr_db,
        "test_win_indices": np.unique(np.where(test_mask)[0]),
    }


def predict_array_batch(model, xs_t, ys_t, zs_t, zr_arr_t, f_t):
    B = xs_t.shape[0]
    E = zr_arr_t.shape[0]
    xs_e = xs_t.unsqueeze(1).expand(B, E).reshape(-1)
    ys_e = ys_t.unsqueeze(1).expand(B, E).reshape(-1)
    zs_e = zs_t.unsqueeze(1).expand(B, E).reshape(-1)
    xr_e = torch.zeros_like(xs_e)
    yr_e = torch.zeros_like(ys_e)
    zr_e = zr_arr_t.unsqueeze(0).expand(B, E).reshape(-1)
    f_e = f_t.unsqueeze(1).expand(B, E).reshape(-1)
    return model(xs_e, ys_e, zs_e, xr_e, yr_e, zr_e, f_e).reshape(B, E, 2)


def train_model(
    model,
    split_data,
    model_type: str = "standard",
    epochs: int = 110,
    batch_size: int = 128,
    lr: float = 2.5e-3,
    weight_decay: float = 5e-4,
    w_env: float = 0.5,
    w_tl: float = 0.05,
    w_bart: float = 1.0,
    w_sl: float = 0.15,
    use_freq_curriculum: bool = False,
    seed: int = 42,
    device: str = "cpu",
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = model.to(device)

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
    ssp_z_t = torch.tensor(split_data["ssp_z"], device=device)
    ssp_c_t = torch.tensor(split_data["ssp_c"], device=device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.02)

    t0 = time.perf_counter()
    model.train()
    step = 0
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
            pred = predict_array_batch(model, xs_all[idx], ys_all[idx], zs_all[idx], zr_arr, f_all[idx])
            loss, _ = data_fit_loss(
                pred, Rr_all[idx], Ri_all[idx], pobs_all[idx],
                w_env=w_env, w_tl=w_tl, w_bart=w_bart,
                x_s=xs_all[idx], y_s=ys_all[idx], f_hz=f_all[idx], w_sl=w_sl,
            )

            if model_type == "soft_recip":
                l_rec, l_bc = soft_reciprocity_and_bc_loss(model, n_colloc=128, device=device, include_bc=True)
                loss = loss + 0.5 * l_rec + 0.5 * l_bc
            elif model_type == "soft_modal":
                # Soft-Modal already has hard surface mask; only soft reciprocity penalty applies
                l_rec, _ = soft_reciprocity_and_bc_loss(model, n_colloc=128, device=device, include_bc=False)
                loss = loss + 0.5 * l_rec
            elif model_type == "ocean_pinn" and (step % 4 == 0):
                l_pde, l_bc = helmholtz_pde_and_bc_loss(model, ssp_z_t, ssp_c_t, n_colloc=24, device=device)
                loss = loss + 0.1 * l_pde + 0.5 * l_bc

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            step += 1

        scheduler.step()

    return model, time.perf_counter() - t0


@torch.no_grad()
def evaluate_model(model, split_data, device: str = "cpu", eval_mfp: bool = True, return_mfp_tracks: bool = False):
    model.eval()
    te = split_data["test"]
    zr_arr = torch.tensor(split_data["vla_depths"], device=device)

    xs_t = torch.tensor(te["x_s"], device=device)
    ys_t = torch.tensor(te["y_s"], device=device)
    zs_t = torch.tensor(te["z_s"], device=device)
    f_t = torch.tensor(te["f"], device=device)
    Rr_t = torch.tensor(te["R_real"], device=device)
    Ri_t = torch.tensor(te["R_imag"], device=device)
    pobs_t = torch.tensor(te["p_obs_ri"], device=device)

    preds = []
    for i in range(0, len(xs_t), 256):
        preds.append(predict_array_batch(model, xs_t[i:i+256], ys_t[i:i+256], zs_t[i:i+256], zr_arr, f_t[i:i+256]))
    pred_all = torch.cat(preds, dim=0)

    coh = complex_bartlett_coherence(pred_all, Rr_t, Ri_t).cpu().numpy()
    is_deep = te["z_s"] > 30.0
    is_shallow = ~is_deep

    pred_amp = torch.sqrt(pred_all[..., 0] ** 2 + pred_all[..., 1] ** 2 + 1e-12)
    obs_amp = torch.sqrt(pobs_t[..., 0] ** 2 + pobs_t[..., 1] ** 2 + 1e-12)
    tl_pred = (-20.0 * torch.log10(pred_amp.clamp(min=1e-5))).cpu().numpy()
    tl_obs = (-20.0 * torch.log10(obs_amp.clamp(min=1e-5))).cpu().numpy()
    tl_mae_db = float(np.mean(np.abs(tl_pred - tl_obs)))
    tl_prof_mae_db = float(np.mean(np.abs((tl_pred - tl_pred.mean(axis=1, keepdims=True)) -
                                          (tl_obs - tl_obs.mean(axis=1, keepdims=True)))))

    # Physical consistency audit on 2000 random 3D waveguide coordinate pairs
    rng = np.random.default_rng(2026)
    xs_p = torch.tensor(rng.uniform(-1100.0, 1500.0, 2000), dtype=torch.float32, device=device)
    ys_p = torch.tensor(rng.uniform(-8600.0, 2100.0, 2000), dtype=torch.float32, device=device)
    zs_p = torch.tensor(rng.uniform(2.0, 214.0, 2000), dtype=torch.float32, device=device)
    xr_p = torch.tensor(rng.uniform(-1100.0, 1500.0, 2000), dtype=torch.float32, device=device)
    yr_p = torch.tensor(rng.uniform(-8600.0, 2100.0, 2000), dtype=torch.float32, device=device)
    zr_p = torch.tensor(rng.uniform(2.0, 214.0, 2000), dtype=torch.float32, device=device)
    f_p = torch.tensor(rng.uniform(49.0, 388.0, 2000), dtype=torch.float32, device=device)

    g_sr = model(xs_p, ys_p, zs_p, xr_p, yr_p, zr_p, f_p)
    g_rs = model(xr_p, yr_p, zr_p, xs_p, ys_p, zs_p, f_p)
    eps_recip = float((g_sr - g_rs).norm() / (g_sr.norm() + 1e-12))

    z0 = torch.zeros_like(zs_p)
    g_s0 = model(xs_p, ys_p, z0, xr_p, yr_p, zr_p, f_p)
    g_r0 = model(xs_p, ys_p, zs_p, xr_p, yr_p, z0, f_p)
    rms_g = float(torch.sqrt(torch.mean(g_sr ** 2)) + 1e-12)
    eps_bc = float(max(g_s0.abs().max().item(), g_r0.abs().max().item()) / rms_g)

    metrics = {
        "coh_all": float(np.mean(coh)),
        "coh_deep": float(np.mean(coh[is_deep])) if np.any(is_deep) else float("nan"),
        "coh_shallow": float(np.mean(coh[is_shallow])) if np.any(is_shallow) else float("nan"),
        "tl_mae_db": tl_mae_db,
        "tl_prof_mae_db": tl_prof_mae_db,
        "eps_recip": eps_recip,
        "eps_bc": eps_bc,
    }
    if eval_mfp:
        mfp = evaluate_mfp_along_track(model, split_data, device=device, return_tracks=return_mfp_tracks)
        metrics.update(mfp)
    return metrics


@torch.no_grad()
def evaluate_mfp_along_track(model, split_data, device: str = "cpu", return_tracks: bool = False):
    model.eval()
    zr_arr = torch.tensor(split_data["vla_depths"], device=device)
    all_freqs = split_data["all_freqs"]
    x_grid = split_data["x_s_m"]
    y_grid = split_data["y_s_m"]
    r_grid = split_data["ranges_m"]
    t_grid = split_data["t_min"]
    csd = split_data["csd"]
    snr_db = split_data["snr_db"]
    test_wins = split_data["test_win_indices"]

    z_cands = np.array([9.0, 54.0], dtype=np.float32)
    Nt = len(x_grid)
    Nz = len(z_cands)
    E = len(zr_arr)

    use_fast = (
        hasattr(model, "predict_vla_grid_fast")
        and (getattr(model, "arch", "") == "adiabatic" or not hasattr(model, "arch"))
        and not getattr(model, "use_antisym_diag", False)
    )

    x_t = torch.tensor(x_grid, device=device)
    y_t = torch.tensor(y_grid, device=device)
    zc_t = torch.tensor(z_cands, device=device)
    xx_t = torch.tensor(np.repeat(x_grid, Nz), device=device)
    yy_t = torch.tensor(np.repeat(y_grid, Nz), device=device)
    zz_t = torch.tensor(np.tile(z_cands, Nt), device=device)

    reps = {}
    t0 = time.perf_counter()
    for fi, f_hz in enumerate(all_freqs):
        if use_fast:
            out = model.predict_vla_grid_fast(x_t, y_t, zc_t, zr_arr, float(f_hz)).cpu().numpy()
        else:
            ff_t = torch.full_like(xx_t, float(f_hz))
            out = predict_array_batch(model, xx_t, yy_t, zz_t, zr_arr, ff_t).cpu().numpy().reshape(Nt, Nz, E, 2)
        P = out[..., 0] + 1j * out[..., 1]
        P = P / (np.linalg.norm(P, axis=-1, keepdims=True) + 1e-12)
        reps[fi] = P
    lat_22f_ms = (time.perf_counter() - t0) * 1000.0

    # Full 2D water-column grid latency: Nt ranges x 50 depths (1 freq)
    z_full_t = torch.linspace(2.0, 200.0, 50, device=device)
    t1 = time.perf_counter()
    if use_fast:
        _ = model.predict_vla_grid_fast(x_t, y_t, z_full_t, zr_arr, 112.0)
    else:
        xxf = x_t.repeat_interleave(50)
        yyf = y_t.repeat_interleave(50)
        zzf = z_full_t.repeat(Nt)
        fff = torch.full_like(xxf, 112.0)
        for i in range(0, len(xxf), 2048):
            _ = predict_array_batch(model, xxf[i:i+2048], yyf[i:i+2048], zzf[i:i+2048], zr_arr, fff[i:i+2048])
    lat_fullgrid_1f_ms = (time.perf_counter() - t1) * 1000.0

    pos_errs_d, z_ok_d, msl_d, track_d = [], [], [], []
    pos_errs_s, z_ok_s, msl_s, track_s = [], [], [], []

    for w in test_wins:
        valid_d = [fi for fi in range(13) if snr_db[w, fi] > 6.0]
        if len(valid_d) >= 5:
            amb = np.zeros((Nt, Nz), dtype=np.float64)
            for fi in valid_d:
                R = csd[w, fi] / (np.real(np.trace(csd[w, fi])) + 1e-12)
                P = reps[fi]
                amb += np.real(np.einsum("tze,ef,tzf->tz", P.conj(), R, P, optimize=True))
            amb /= len(valid_d)
            it, iz = np.unravel_index(np.argmax(amb), amb.shape)
            pos_e = float(np.hypot(x_grid[it] - x_grid[w], y_grid[it] - y_grid[w]))
            pos_errs_d.append(pos_e)
            z_ok_d.append(1.0 if iz == 1 else 0.0)
            prof = amb[:, iz]
            dists = np.hypot(x_grid - x_grid[it], y_grid - y_grid[it])
            sl_max = float(np.max(prof[dists > 250.0])) + 1e-12
            msl_d.append(10.0 * np.log10(max(float(prof[it]) / sl_max, 1e-6)))
            track_d.append((int(w), float(t_grid[w]), float(r_grid[w]), float(r_grid[it]), float(pos_e), float(prof[it])))

        valid_s = [fi for fi in range(13, 22) if snr_db[w, fi] > 6.0]
        if len(valid_s) >= 4:
            amb = np.zeros((Nt, Nz), dtype=np.float64)
            for fi in valid_s:
                R = csd[w, fi] / (np.real(np.trace(csd[w, fi])) + 1e-12)
                P = reps[fi]
                amb += np.real(np.einsum("tze,ef,tzf->tz", P.conj(), R, P, optimize=True))
            amb /= len(valid_s)
            it, iz = np.unravel_index(np.argmax(amb), amb.shape)
            pos_e = float(np.hypot(x_grid[it] - x_grid[w], y_grid[it] - y_grid[w]))
            pos_errs_s.append(pos_e)
            z_ok_s.append(1.0 if iz == 0 else 0.0)
            prof = amb[:, iz]
            dists = np.hypot(x_grid - x_grid[it], y_grid - y_grid[it])
            sl_max = float(np.max(prof[dists > 250.0])) + 1e-12
            msl_s.append(10.0 * np.log10(max(float(prof[it]) / sl_max, 1e-6)))
            track_s.append((int(w), float(t_grid[w]), float(r_grid[w]), float(r_grid[it]), float(pos_e), float(prof[it])))

    pos_d = np.array(pos_errs_d) if pos_errs_d else np.array([np.nan])
    pos_s = np.array(pos_errs_s) if pos_errs_s else np.array([np.nan])
    pos_all = np.concatenate([pos_d, pos_s])

    out = {
        "mfp_deep_pos_mae": float(np.mean(pos_d)),
        "mfp_deep_pos_median": float(np.median(pos_d)),
        "mfp_deep_pos_rmse": float(np.sqrt(np.mean(pos_d ** 2))),
        "mfp_deep_succ200": float(100.0 * np.mean(pos_d < 200.0)),
        "mfp_deep_succ100": float(100.0 * np.mean(pos_d < 100.0)),
        "mfp_deep_gt1km": float(100.0 * np.mean(pos_d > 1000.0)),
        "mfp_deep_z_acc": float(100.0 * np.mean(z_ok_d)) if z_ok_d else float("nan"),
        "mfp_deep_msl_db": float(np.mean(msl_d)) if msl_d else float("nan"),
        "mfp_shallow_pos_mae": float(np.mean(pos_s)),
        "mfp_shallow_pos_median": float(np.median(pos_s)),
        "mfp_shallow_pos_rmse": float(np.sqrt(np.mean(pos_s ** 2))),
        "mfp_shallow_succ200": float(100.0 * np.mean(pos_s < 200.0)),
        "mfp_shallow_succ100": float(100.0 * np.mean(pos_s < 100.0)),
        "mfp_shallow_gt1km": float(100.0 * np.mean(pos_s > 1000.0)),
        "mfp_shallow_z_acc": float(100.0 * np.mean(z_ok_s)) if z_ok_s else float("nan"),
        "mfp_shallow_msl_db": float(np.mean(msl_s)) if msl_s else float("nan"),
        "mfp_overall_pos_mae": float(np.mean(pos_all)),
        "mfp_overall_pos_median": float(np.median(pos_all)),
        "mfp_overall_succ200": float(100.0 * np.mean(pos_all < 200.0)),
        "mfp_overall_gt1km": float(100.0 * np.mean(pos_all > 1000.0)),
        "lat_22f_ms": lat_22f_ms,
        "lat_fullgrid_1f_ms": lat_fullgrid_1f_ms,
    }
    if return_tracks:
        out["track_deep"] = track_d
        out["track_shallow"] = track_s
    return out
