"""
P0-1: Comprehensive Classic Physical Baselines (FD-NM) on SWellEx-96 Event S5 LRO:
  1. NM-Nominal    : Fixed official environment, vertical VLA, dz = 1.0 m
  2. NM-Converged  : Vertical grid convergence study at dz = 1.0, 0.5, 0.25 m
                     (verifying wavenumber convergence up to 388 Hz where lambda ~ 3.9 m)
  3. NM-Calibrated : Strictly calibrated ONLY on the LRO training split for:
                     - effective water depth H_eff
                     - sediment/mudstone sound speed offset dc_sed
                     - 3D VLA tilt (tilt_x_deg, tilt_y_deg) -> azimuth-dependent apparent tilt
                     - tow-cable horizontal layback (tow_deep_m, tow_shallow_m)
                     Then evaluated blindly on the disjoint LRO test split.

Outputs results/nm_baselines.json with full per-window MFP tracks for paired bootstrap.
"""
import json
import os
import time
import numpy as np
from scipy.optimize import minimize

from src.physics_normal_mode import SwellEx96NormalModeSolver, apply_tow_layback
from src.dataset_and_eval import build_swellex96_split


def eval_fd_nm_config(
    split_data,
    water_depth: float = 216.5,
    dz: float = 1.0,
    dc_water: float = 0.0,
    dc_sed: float = 0.0,
    tilt_x_deg: float = 0.0,
    tilt_y_deg: float = 0.0,
    tow_deep_m: float = 0.0,
    tow_shallow_m: float = 0.0,
    eval_split: str = "test",
    eval_mfp: bool = True,
):
    solver = SwellEx96NormalModeSolver(
        split_data["ssp_z"],
        split_data["ssp_c"],
        water_depth=water_depth,
        dz=dz,
        z_max=420.0,
        dc_water=dc_water,
        dc_sed=dc_sed,
    )
    sub = split_data[eval_split]
    vla_depths = split_data["vla_depths"]
    all_freqs = split_data["all_freqs"]
    x_grid, y_grid, r_grid = split_data["x_s_m"], split_data["y_s_m"], split_data["ranges_m"]
    t_grid = split_data["t_min"]
    csd, snr_db, test_wins = split_data["csd"], split_data["snr_db"], split_data["test_win_indices"]

    # Apply tow layback along ship track
    xd_track, yd_track = apply_tow_layback(x_grid, y_grid, tow_deep_m)
    xs_track, ys_track = apply_tow_layback(x_grid, y_grid, tow_shallow_m)

    N = len(sub["r"])
    cohs = np.zeros(N, dtype=np.float64)
    tl_prof = np.zeros(N, dtype=np.float64)

    for fi in np.unique(sub["f_idx"]):
        idx = np.where(sub["f_idx"] == fi)[0]
        ws = sub["w_idx"][idx]
        z_s_val = float(sub["z_s"][idx[0]])
        if z_s_val > 30.0:
            x_q, y_q = xd_track[ws], yd_track[ws]
        else:
            x_q, y_q = xs_track[ws], ys_track[ws]
        rep = solver.replica_3d_vla(
            x_q, y_q, np.array([z_s_val]), vla_depths, float(all_freqs[fi]),
            tilt_x_deg=tilt_x_deg, tilt_y_deg=tilt_y_deg, outgoing_rfft=True
        )[:, 0, :]  # (K, 21)
        rn = rep / (np.linalg.norm(rep, axis=1, keepdims=True) + 1e-12)
        for k, ii in enumerate(idx):
            R = sub["R_real"][ii] + 1j * sub["R_imag"][ii]
            cohs[ii] = float(np.real(rn[k].conj() @ R @ rn[k]))
            ap = -20.0 * np.log10(np.abs(rep[k]) + 1e-12)
            ao = -20.0 * np.log10(np.hypot(sub["p_obs_ri"][ii, :, 0], sub["p_obs_ri"][ii, :, 1]) + 1e-12)
            tl_prof[ii] = float(np.mean(np.abs((ap - ap.mean()) - (ao - ao.mean()))))

    is_d = sub["z_s"] > 30.0
    res = {
        "water_depth": water_depth,
        "dz": dz,
        "dc_water": dc_water,
        "dc_sed": dc_sed,
        "tilt_x_deg": tilt_x_deg,
        "tilt_y_deg": tilt_y_deg,
        "tow_deep_m": tow_deep_m,
        "tow_shallow_m": tow_shallow_m,
        "coh_all": float(np.mean(cohs)),
        "coh_deep": float(np.mean(cohs[is_d])),
        "coh_shallow": float(np.mean(cohs[~is_d])),
        "tl_prof_mae_db": float(np.mean(tl_prof)),
        "eps_recip": 0.0,
        "eps_bc": 0.0,
    }

    if eval_mfp:
        solver._mode_cache.clear()
        t0 = time.perf_counter()
        reps_d, reps_s = {}, {}
        for fi, f_hz in enumerate(all_freqs):
            if fi < 13:
                P = solver.replica_3d_vla(
                    xd_track, yd_track, np.array([9.0, 54.0]), vla_depths, float(f_hz),
                    tilt_x_deg=tilt_x_deg, tilt_y_deg=tilt_y_deg, outgoing_rfft=True
                )
                P = P / (np.linalg.norm(P, axis=-1, keepdims=True) + 1e-12)
                reps_d[fi] = P
            else:
                P = solver.replica_3d_vla(
                    xs_track, ys_track, np.array([9.0, 54.0]), vla_depths, float(f_hz),
                    tilt_x_deg=tilt_x_deg, tilt_y_deg=tilt_y_deg, outgoing_rfft=True
                )
                P = P / (np.linalg.norm(P, axis=-1, keepdims=True) + 1e-12)
                reps_s[fi] = P
        lat_22f = (time.perf_counter() - t0) * 1000.0

        solver._mode_cache.clear()
        z_full = np.linspace(2.0, 200.0, 50)
        t1 = time.perf_counter()
        _ = solver.replica_3d_vla(
            xd_track, yd_track, z_full, vla_depths, 112.0,
            tilt_x_deg=tilt_x_deg, tilt_y_deg=tilt_y_deg, outgoing_rfft=True
        )
        lat_fg = (time.perf_counter() - t1) * 1000.0

        pos_d, zd, msl_d, tr_d = [], [], [], []
        pos_s, zs, msl_s, tr_s = [], [], [], []
        for w in test_wins:
            vd = [fi for fi in range(13) if snr_db[w, fi] > 6.0]
            if len(vd) >= 5:
                amb = sum(
                    np.real(np.einsum("tze,ef,tzf->tz", reps_d[fi].conj(), csd[w, fi] / (np.real(np.trace(csd[w, fi])) + 1e-12), reps_d[fi]))
                    for fi in vd
                ) / len(vd)
                it, iz = np.unravel_index(np.argmax(amb), amb.shape)
                pe = float(np.hypot(x_grid[it] - x_grid[w], y_grid[it] - y_grid[w]))
                pos_d.append(pe)
                zd.append(1.0 if iz == 1 else 0.0)
                prof = amb[:, iz]
                sl = float(np.max(prof[np.hypot(x_grid - x_grid[it], y_grid - y_grid[it]) > 250.0])) + 1e-12
                msl_d.append(10.0 * np.log10(max(float(prof[it]) / sl, 1e-6)))
                tr_d.append((float(t_grid[w]), float(r_grid[w]), float(r_grid[it]), pe, float(prof[it])))

            vs = [fi for fi in range(13, 22) if snr_db[w, fi] > 6.0]
            if len(vs) >= 4:
                amb = sum(
                    np.real(np.einsum("tze,ef,tzf->tz", reps_s[fi].conj(), csd[w, fi] / (np.real(np.trace(csd[w, fi])) + 1e-12), reps_s[fi]))
                    for fi in vs
                ) / len(vs)
                it, iz = np.unravel_index(np.argmax(amb), amb.shape)
                pe = float(np.hypot(x_grid[it] - x_grid[w], y_grid[it] - y_grid[w]))
                pos_s.append(pe)
                zs.append(1.0 if iz == 0 else 0.0)
                prof = amb[:, iz]
                sl = float(np.max(prof[np.hypot(x_grid - x_grid[it], y_grid - y_grid[it]) > 250.0])) + 1e-12
                msl_s.append(10.0 * np.log10(max(float(prof[it]) / sl, 1e-6)))
                tr_s.append((float(t_grid[w]), float(r_grid[w]), float(r_grid[it]), pe, float(prof[it])))

        pos_d, pos_s = np.array(pos_d), np.array(pos_s)
        pos_all = np.concatenate([pos_d, pos_s])
        res.update({
            "mfp_deep_pos_mae": float(np.mean(pos_d)),
            "mfp_deep_pos_median": float(np.median(pos_d)),
            "mfp_deep_pos_rmse": float(np.sqrt(np.mean(pos_d ** 2))),
            "mfp_deep_succ200": float(100.0 * np.mean(pos_d < 200.0)),
            "mfp_deep_succ100": float(100.0 * np.mean(pos_d < 100.0)),
            "mfp_deep_gt1km": float(100.0 * np.mean(pos_d > 1000.0)),
            "mfp_deep_z_acc": float(100.0 * np.mean(zd)),
            "mfp_deep_msl_db": float(np.mean(msl_d)),
            "mfp_shallow_pos_mae": float(np.mean(pos_s)),
            "mfp_shallow_pos_median": float(np.median(pos_s)),
            "mfp_shallow_pos_rmse": float(np.sqrt(np.mean(pos_s ** 2))),
            "mfp_shallow_succ200": float(100.0 * np.mean(pos_s < 200.0)),
            "mfp_shallow_succ100": float(100.0 * np.mean(pos_s < 100.0)),
            "mfp_shallow_gt1km": float(100.0 * np.mean(pos_s > 1000.0)),
            "mfp_shallow_z_acc": float(100.0 * np.mean(zs)),
            "mfp_shallow_msl_db": float(np.mean(msl_s)),
            "mfp_overall_pos_mae": float(np.mean(pos_all)),
            "mfp_overall_pos_median": float(np.median(pos_all)),
            "mfp_overall_succ200": float(100.0 * np.mean(pos_all < 200.0)),
            "mfp_overall_gt1km": float(100.0 * np.mean(pos_all > 1000.0)),
            "lat_22f_ms": lat_22f,
            "lat_fullgrid_1f_ms": lat_fg,
            "track_deep": tr_d,
            "track_shallow": tr_s,
        })
    return res


def check_wavenumber_convergence(split_data):
    """Verify horizontal wavenumber k_n convergence at dz = 1.0, 0.5, 0.25 m for 49, 166, 388 Hz."""
    freqs = [49.0, 166.0, 388.0]
    solvers = {
        dz: SwellEx96NormalModeSolver(split_data["ssp_z"], split_data["ssp_c"], water_depth=216.5, dz=dz, z_max=420.0)
        for dz in [1.0, 0.5, 0.25]
    }
    conv = {}
    for f in freqs:
        k_ref, _ = solvers[0.25].solve_modes(f)
        conv[str(int(f))] = {"n_modes_025": int(len(k_ref))}
        for dz in [1.0, 0.5]:
            k_cur, _ = solvers[dz].solve_modes(f)
            m = min(len(k_ref), len(k_cur))
            dk = np.abs(np.real(k_cur[:m]) - np.real(k_ref[:m]))
            # Phase error accumulated over 5 km
            dphi_5km_rad = dk * 5000.0
            conv[str(int(f))][f"dz_{dz}"] = {
                "n_modes": int(len(k_cur)),
                "mode1_rel_dk": float(dk[0] / np.real(k_ref[0])),
                "max_rel_dk": float(np.max(dk / np.real(k_ref[:m]))),
                "mode1_phase_err_5km_rad": float(dphi_5km_rad[0]),
                "median_phase_err_5km_rad": float(np.median(dphi_5km_rad)),
            }
    return conv


def calibrate_nm_on_train(split_data, dz: float = 0.5):
    """
    Calibrate physical FD-NM parameters strictly on the LRO training split:
      Stage 1: Grid search over 3D VLA tilt (tilt_x, tilt_y) + water_depth using fast fixed modes.
      Stage 2: Powell continuous optimization over (water_depth, dc_sed, tilt_x, tilt_y, tow_deep, tow_shallow).
    """
    print("\n--- Stage 1: Coarse Grid Search on LRO Training Split (3D VLA Tilt & Depth) ---", flush=True)
    # First find best tilt with nominal water depth (fast: modes solved once!)
    base_solver = SwellEx96NormalModeSolver(split_data["ssp_z"], split_data["ssp_c"], water_depth=216.5, dz=dz, z_max=420.0)
    tr = split_data["train"]
    vla_depths = split_data["vla_depths"]
    all_freqs = split_data["all_freqs"]
    x_grid, y_grid = split_data["x_s_m"], split_data["y_s_m"]

    # Pre-solve all 22 frequencies for base_solver
    for f in all_freqs:
        base_solver.solve_modes(float(f))

    def fast_train_coh_geom(solver, tilt_x, tilt_y, tow_d, tow_s):
        xd, yd = apply_tow_layback(x_grid, y_grid, tow_d)
        xs, ys = apply_tow_layback(x_grid, y_grid, tow_s)
        cohs = np.zeros(len(tr["r"]), dtype=np.float64)
        for fi in np.unique(tr["f_idx"]):
            idx = np.where(tr["f_idx"] == fi)[0]
            ws = tr["w_idx"][idx]
            zv = float(tr["z_s"][idx[0]])
            xq, yq = (xd[ws], yd[ws]) if zv > 30.0 else (xs[ws], ys[ws])
            rep = solver.replica_3d_vla(xq, yq, np.array([zv]), vla_depths, float(all_freqs[fi]), tilt_x, tilt_y, outgoing_rfft=True)[:, 0, :]
            rn = rep / (np.linalg.norm(rep, axis=1, keepdims=True) + 1e-12)
            R = tr["R_real"][idx] + 1j * tr["R_imag"][idx]
            cohs[idx] = np.real(np.einsum("ki,kij,kj->k", rn.conj(), R, rn))
        return float(np.mean(cohs))

    best_g = (-1.0, 0.0, 0.0)
    for tx in [-4.0, -2.5, -1.0, 0.0, 1.0, 2.5, 4.0]:
        for ty in [-4.0, -2.5, -1.0, 0.0, 1.0, 2.5, 4.0]:
            c = fast_train_coh_geom(base_solver, tx, ty, 0.0, 0.0)
            if c > best_g[0]:
                best_g = (c, tx, ty)
    print(f"Best coarse 3D tilt: tx={best_g[1]:+.1f} deg, ty={best_g[2]:+.1f} deg -> Train Coh={best_g[0]:.4f}", flush=True)

    # Coarse grid over tow layback (deep & shallow)
    best_tow = (best_g[0], 0.0, 0.0)
    for td in [0.0, 40.0, 80.0, 120.0, 160.0]:
        for ts in [0.0, 30.0, 60.0, 100.0]:
            c = fast_train_coh_geom(base_solver, best_g[1], best_g[2], td, ts)
            if c > best_tow[0]:
                best_tow = (c, td, ts)
    print(f"Best coarse tow layback: deep={best_tow[1]:.0f} m, shallow={best_tow[2]:.0f} m -> Train Coh={best_tow[0]:.4f}", flush=True)

    # Stage 2: Joint Powell optimization of (water_depth, dc_sed, tilt_x, tilt_y, tow_d, tow_s) on LRO train
    print("--- Stage 2: Continuous Joint Calibration on LRO Training Split ---", flush=True)
    eval_cnt = [0]
    best_state = {"coh": -1.0, "params": None}

    def obj(x):
        h_eff, dc_sed, tx, ty, td, ts = x
        if not (210.0 <= h_eff <= 224.0 and -80.0 <= dc_sed <= 80.0 and -8.0 <= tx <= 8.0 and -8.0 <= ty <= 8.0 and -50.0 <= td <= 250.0 and -50.0 <= ts <= 200.0):
            return 1.0
        sol = SwellEx96NormalModeSolver(split_data["ssp_z"], split_data["ssp_c"], water_depth=h_eff, dz=dz, z_max=420.0, dc_sed=dc_sed)
        c = fast_train_coh_geom(sol, tx, ty, td, ts)
        eval_cnt[0] += 1
        if c > best_state["coh"]:
            best_state["coh"] = c
            best_state["params"] = [float(v) for v in x]
            print(f"  [eval {eval_cnt[0]:3d}] Train Coh={c:.4f} | H={h_eff:.2f}m, dc_sed={dc_sed:+.1f}m/s, tilt=({tx:+.2f},{ty:+.2f})deg, tow=({td:.1f},{ts:.1f})m", flush=True)
        return -c

    x0 = np.array([216.5, 0.0, best_g[1], best_g[2], best_tow[1], best_tow[2]], dtype=np.float64)
    steps = np.array([2.0, 20.0, 1.5, 1.5, 40.0, 30.0], dtype=np.float64)
    simplex = np.vstack([x0] + [x0 + np.eye(len(x0))[i] * steps[i] for i in range(len(x0))])
    minimize(obj, x0, method="Nelder-Mead", options={"initial_simplex": simplex, "maxiter": 90, "xatol": 0.2, "fatol": 2e-4})
    return best_state["params"], best_state["coh"]


def main():
    os.makedirs("results", exist_ok=True)
    split = build_swellex96_split("data/swellex96/swellex96_s5_vla.npz", mode="lro", snr_thresh=6.0)
    print("================ P0-1: FD-NM Convergence & Calibration Baselines ================", flush=True)

    # 1. Wavenumber numerical convergence check
    conv = check_wavenumber_convergence(split)
    print("\n[1] Wavenumber Grid Convergence vs dz=0.25 m:", flush=True)
    for f_str, info in conv.items():
        d1 = info["dz_1.0"]
        d05 = info["dz_0.5"]
        print(f"  f={f_str:3s} Hz (M={info['n_modes_025']:2d}) | dz=1.0m: rel_dk_max={d1['max_rel_dk']:.2e}, med_dphi@5km={d1['median_phase_err_5km_rad']:.3f} rad "
              f"| dz=0.5m: rel_dk_max={d05['max_rel_dk']:.2e}, med_dphi@5km={d05['median_phase_err_5km_rad']:.3f} rad", flush=True)

    # 2. Evaluate NM-Nominal (dz=1.0m) & NM-Converged (dz=0.5m, dz=0.25m) on blind LRO test
    out = {"wavenumber_convergence": conv, "baselines": {}}
    for label, dz in [("NM-Nominal (dz=1.0m)", 1.0), ("NM-Converged (dz=0.5m)", 0.5), ("NM-Converged (dz=0.25m)", 0.25)]:
        res = eval_fd_nm_config(split, water_depth=216.5, dz=dz, eval_split="test", eval_mfp=True)
        out["baselines"][label] = res
        print(f"\n{label:25s} | Coh={res['coh_all']:.4f} (D:{res['coh_deep']:.4f}/S:{res['coh_shallow']:.4f}) | "
              f"MFP_D: mean={res['mfp_deep_pos_mae']:.0f}m, med={res['mfp_deep_pos_median']:.0f}m, S200={res['mfp_deep_succ200']:.1f}%, >1km={res['mfp_deep_gt1km']:.1f}% | "
              f"MFP_S: mean={res['mfp_shallow_pos_mae']:.0f}m, med={res['mfp_shallow_pos_median']:.0f}m, S200={res['mfp_shallow_succ200']:.1f}%, >1km={res['mfp_shallow_gt1km']:.1f}% | "
              f"FG={res['lat_fullgrid_1f_ms']:.1f}ms", flush=True)

    # 3. Calibrate NM-Calibrated strictly on LRO training split (dz=0.5m), then verify on dz=0.25m on blind LRO test
    best_p, tr_coh = calibrate_nm_on_train(split, dz=0.5)
    h_eff, dc_sed, tx, ty, td, ts = best_p
    res_cal_05 = eval_fd_nm_config(
        split, water_depth=h_eff, dz=0.5, dc_sed=dc_sed,
        tilt_x_deg=tx, tilt_y_deg=ty, tow_deep_m=td, tow_shallow_m=ts,
        eval_split="test", eval_mfp=True,
    )
    res_cal_05["train_coh_calibrated"] = tr_coh
    out["baselines"]["NM-Calibrated (dz=0.5m)"] = res_cal_05
    print(f"\n{'NM-Calibrated (dz=0.5m)':25s} | Coh={res_cal_05['coh_all']:.4f} (D:{res_cal_05['coh_deep']:.4f}/S:{res_cal_05['coh_shallow']:.4f}) | "
          f"MFP_D: mean={res_cal_05['mfp_deep_pos_mae']:.0f}m, med={res_cal_05['mfp_deep_pos_median']:.0f}m, S200={res_cal_05['mfp_deep_succ200']:.1f}%, >1km={res_cal_05['mfp_deep_gt1km']:.1f}% | "
          f"MFP_S: mean={res_cal_05['mfp_shallow_pos_mae']:.0f}m, med={res_cal_05['mfp_shallow_pos_median']:.0f}m, S200={res_cal_05['mfp_shallow_succ200']:.1f}%, >1km={res_cal_05['mfp_shallow_gt1km']:.1f}% | "
          f"FG={res_cal_05['lat_fullgrid_1f_ms']:.1f}ms", flush=True)

    # Also verify calibrated params at dz=0.25m
    res_cal_025 = eval_fd_nm_config(
        split, water_depth=h_eff, dz=0.25, dc_sed=dc_sed,
        tilt_x_deg=tx, tilt_y_deg=ty, tow_deep_m=td, tow_shallow_m=ts,
        eval_split="test", eval_mfp=True,
    )
    res_cal_025["train_coh_calibrated"] = tr_coh
    out["baselines"]["NM-Calibrated (dz=0.25m)"] = res_cal_025
    print(f"{'NM-Calibrated (dz=0.25m)':25s} | Coh={res_cal_025['coh_all']:.4f} (D:{res_cal_025['coh_deep']:.4f}/S:{res_cal_025['coh_shallow']:.4f}) | "
          f"MFP_D: mean={res_cal_025['mfp_deep_pos_mae']:.0f}m, med={res_cal_025['mfp_deep_pos_median']:.0f}m, S200={res_cal_025['mfp_deep_succ200']:.1f}%, >1km={res_cal_025['mfp_deep_gt1km']:.1f}% | "
          f"MFP_S: mean={res_cal_025['mfp_shallow_pos_mae']:.0f}m, med={res_cal_025['mfp_shallow_pos_median']:.0f}m, S200={res_cal_025['mfp_shallow_succ200']:.1f}%, >1km={res_cal_025['mfp_shallow_gt1km']:.1f}% | "
          f"FG={res_cal_025['lat_fullgrid_1f_ms']:.1f}ms", flush=True)

    with open("results/nm_baselines.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nSaved results/nm_baselines.json", flush=True)


if __name__ == "__main__":
    main()
