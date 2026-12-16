"""
Generate 4 publication-quality figures for HR-GNet Round 2 (Expert Review Upgrade):
  1. figures/fig1_nm_convergence_and_calibration.png (P0-1: FD-NM grid convergence & train-calibrated baseline)
  2. figures/fig2_unconfounded_modal_ablation.png    (P0-2: Parameter-matched Free/Soft/Hard/w/o BC modal ablation)
  3. figures/fig3_bootstrap_ci_and_outliers.png      (P1-2: 20,000-iter 3-seed paired block-bootstrap 95% CIs & >1km outliers)
  4. figures/fig4_s59_transfer.png                   (P1-3: S5 vs S59 2D ENU track & Zero-Shot / Few-Shot transfer)
"""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 8.5,
    "figure.dpi": 180,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def fig1_nm_convergence():
    with open("results/nm_baselines.json") as f:
        nm = json.load(f)
    with open("results/bench_lro_v2.json") as f:
        b2 = json.load(f)["models"]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))

    # Left: Phase error at 5 km vs frequency for dz=1.0m vs dz=0.5m (ref dz=0.25m)
    ax = axes[0]
    freqs = ["49", "166", "388"]
    x = np.arange(len(freqs))
    w = 0.34
    e10 = [nm["wavenumber_convergence"][f]["dz_1.0"]["median_phase_err_5km_rad"] for f in freqs]
    e05 = [nm["wavenumber_convergence"][f]["dz_0.5"]["median_phase_err_5km_rad"] for f in freqs]
    b_10 = ax.bar(x - w/2, e10, w, label="dz = 1.0 m (vs. 0.25 m)", color="#d62728", alpha=0.85)
    b_05 = ax.bar(x + w/2, e05, w, label="dz = 0.5 m (vs. 0.25 m)", color="#1f77b4", alpha=0.85)
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{f} Hz\n(M={nm['wavenumber_convergence'][f]['n_modes_025']})" for f in freqs])
    ax.set_ylabel("Median Modal Phase Error @ 5 km (rad)")
    ax.set_title("(a) FD-NM Vertical Grid Convergence (49–388 Hz)")
    ax.legend(frameon=False)
    for bars in [b_10, b_05]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, h * 1.15, f"{h:.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_ylim(0.03, 90)
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    # Right: Physical vs Neural vs Hybrid on Coherence, Deep S200, Shallow S200
    ax = axes[1]
    labels = ["NM-Nom\n(1.0m)", "NM-Conv\n(0.25m)", "NM-Cal\n(0.25m)", "DeepONet", "HR-GNet"]
    keys = ["NM-Nominal (dz=1.0m)", "NM-Converged (dz=0.25m)", "NM-Calibrated (dz=0.25m)", "DeepONet", "HR-GNet"]
    coh = [b2[k]["summary"]["coh_all_mean"] * 100.0 for k in keys]
    d200 = [b2[k]["summary"]["mfp_deep_succ200_mean"] for k in keys]
    s200 = [b2[k]["summary"]["mfp_shallow_succ200_mean"] for k in keys]

    x = np.arange(len(labels))
    w = 0.26
    ax.bar(x - w, coh, w, label="Bartlett Coh (×100)", color="#2ca02c", alpha=0.85)
    ax.bar(x, d200, w, label="Deep S200 (%)", color="#1f77b4", alpha=0.90)
    ax.bar(x + w, s200, w, label="Shallow S200 (%)", color="#ff7f0e", alpha=0.90)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("Score (% / ×100)")
    ax.set_title("(b) SWellEx-96 S5 LRO: Physical vs. Neural")
    ax.set_ylim(0, 75)
    ax.legend(frameon=False, ncol=3, loc="upper left", fontsize=8)
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    plt.tight_layout()
    plt.savefig("figures/fig1_nm_convergence_and_calibration.png", bbox_inches="tight")
    plt.close()


def fig2_modal_ablation():
    with open("results/ablation_modal_lro_v2.json") as f:
        a_lro = json.load(f)["models"]
    with open("results/ablation_modal_lro_sparse30_v2.json") as f:
        a_sp = json.load(f)["models"]

    names = ["Free-Modal", "Soft-Modal", "Hard-Modal", "Hard-Modal\nw/o BC"]
    keys = ["Free-Modal", "Soft-Modal", "Hard-Modal", "Hard-Modal w/o BC"]
    x = np.arange(len(names))
    w = 0.35

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.0))

    # (a) Coherence (LRO vs Sparse-LRO)
    ax = axes[0]
    c_lro = [a_lro[k]["summary"]["coh_all_mean"] for k in keys]
    c_lro_s = [a_lro[k]["summary"]["coh_all_std"] for k in keys]
    c_sp = [a_sp[k]["summary"]["coh_all_mean"] for k in keys]
    c_sp_s = [a_sp[k]["summary"]["coh_all_std"] for k in keys]
    ax.bar(x - w/2, c_lro, w, yerr=c_lro_s, capsize=3, label="LRO (100% Train)", color="#1f77b4", alpha=0.9)
    ax.bar(x + w/2, c_sp, w, yerr=c_sp_s, capsize=3, label="Sparse-LRO (33% Train)", color="#ff7f0e", alpha=0.9)
    ax.set_xticks(x); ax.set_xticklabels(names, fontsize=8.5)
    ax.set_ylabel("Mean Bartlett Coherence")
    ax.set_ylim(0.18, 0.40)
    ax.set_title("(a) Field Coherence (Param-Matched ~51.6K)")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    # (b) Deep S200 (LRO vs Sparse-LRO)
    ax = axes[1]
    d_lro = [a_lro[k]["summary"]["mfp_deep_succ200_mean"] for k in keys]
    d_sp = [a_sp[k]["summary"]["mfp_deep_succ200_mean"] for k in keys]
    ax.bar(x - w/2, d_lro, w, label="LRO (100% Train)", color="#1f77b4", alpha=0.9)
    ax.bar(x + w/2, d_sp, w, label="Sparse-LRO (33% Train)", color="#ff7f0e", alpha=0.9)
    for i, (v1, v2) in enumerate(zip(d_lro, d_sp)):
        ax.text(i - w/2, v1 + 1.0, f"{v1:.1f}%", ha="center", va="bottom", fontsize=7.5)
        ax.text(i + w/2, v2 + 1.0, f"{v2:.1f}%", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x); ax.set_xticklabels(names, fontsize=8.5)
    ax.set_ylabel("Deep Source S200 (%)")
    ax.set_ylim(0, 76)
    ax.set_title("(b) Deep MFP Localization Success (<200 m)")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    # (c) Physical Violations (Reciprocity & Surface BC on LRO)
    ax = axes[2]
    rec = [max(a_lro[k]["summary"]["eps_recip_mean"], 1e-16) for k in keys]
    bc = [max(a_lro[k]["summary"]["eps_bc_mean"], 1e-16) for k in keys]
    ax.bar(x - w/2, rec, w, label="Reciprocity Error $\\epsilon_{\\mathrm{recip}}$", color="#d62728", alpha=0.85)
    ax.bar(x + w/2, bc, w, label="Surface BC Error $\\epsilon_{\\mathrm{bc}}$", color="#9467bd", alpha=0.85)
    ax.set_yscale("log")
    ax.set_ylim(1e-17, 1e3)
    ax.set_xticks(x); ax.set_xticklabels(names, fontsize=8.5)
    ax.set_ylabel("Relative Violation (log scale, $10^{-16}$ = exact 0)")
    ax.set_title("(c) Exact Physical Consistency Audit")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    plt.tight_layout()
    plt.savefig("figures/fig2_unconfounded_modal_ablation.png", bbox_inches="tight")
    plt.close()


def fig3_bootstrap_and_outliers():
    with open("results/bootstrap_ci_v2.json") as f:
        bs = json.load(f)["main_comparisons"]
    with open("results/bench_lro_v2.json") as f:
        b2 = json.load(f)["models"]

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4))

    # Left: Paired block-bootstrap 95% CIs for HR-GNet vs Baselines
    ax = axes[0]
    pairs = [
        ("HR-GNet vs DeepONet", "vs. DeepONet"),
        ("HR-GNet vs SIREN", "vs. SIREN"),
        ("HR-GNet vs Cond-OceanPINN", "vs. Cond-OceanPINN"),
        ("HR-GNet vs Soft-Recip Net", "vs. Soft-Recip Net"),
        ("HR-GNet vs Fourier-MLP", "vs. Fourier-MLP"),
        ("HR-GNet vs NM-Calibrated (dz=0.25m)", "vs. NM-Calibrated"),
    ]
    y = np.arange(len(pairs))
    for i, (k, lbl) in enumerate(pairs):
        d = bs[k]["deep"]
        s = bs[k]["shallow"]
        ax.errorbar(d["delta_s200_pp"], i + 0.16,
                    xerr=[[d["delta_s200_pp"] - d["delta_s200_ci95"][0]], [d["delta_s200_ci95"][1] - d["delta_s200_pp"]]],
                    fmt="o", color="#1f77b4", capsize=3.5, label="Deep Source (54 m)" if i == 0 else "")
        ax.errorbar(s["delta_s200_pp"], i - 0.16,
                    xerr=[[s["delta_s200_pp"] - s["delta_s200_ci95"][0]], [s["delta_s200_ci95"][1] - s["delta_s200_pp"]]],
                    fmt="s", color="#ff7f0e", capsize=3.5, label="Shallow Source (9 m)" if i == 0 else "")
    ax.axvline(0.0, color="black", linestyle="--", linewidth=1.0, alpha=0.7)
    ax.set_yticks(y)
    ax.set_yticklabels([p[1] for p in pairs], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("$\\Delta$ S200 (percentage points, 95% Block-Bootstrap CI, B=20,000)")
    ax.set_title("(a) 3-Seed Paired Block-Bootstrap 95% CIs")
    ax.legend(frameon=False, loc="lower right")
    ax.grid(axis="x", alpha=0.25, linestyle="--")

    # Right: >1 km Outlier Rate (%) across models
    ax = axes[1]
    m_keys = ["NM-Nominal (dz=1.0m)", "NM-Calibrated (dz=0.25m)", "Fourier-MLP", "SIREN", "DeepONet", "HR-GNet"]
    m_lbls = ["NM-Nom", "NM-Cal", "F-MLP", "SIREN", "DeepONet", "HR-GNet"]
    x = np.arange(len(m_keys))
    w = 0.35
    gt_d = [b2[k]["summary"]["mfp_deep_gt1km_mean"] for k in m_keys]
    gt_s = [b2[k]["summary"]["mfp_shallow_gt1km_mean"] for k in m_keys]
    ax.bar(x - w/2, gt_d, w, label="Deep >1 km Outliers (%)", color="#1f77b4", alpha=0.88)
    ax.bar(x + w/2, gt_s, w, label="Shallow >1 km Outliers (%)", color="#d62728", alpha=0.82)
    ax.set_xticks(x); ax.set_xticklabels(m_lbls, fontsize=8.2)
    ax.set_ylabel("Error > 1 km Rate (%)  [Lower is Better]")
    ax.set_ylim(0, 95)
    ax.set_title("(b) Kilometer-Scale Outlier Rate (3-Seed Mean)")
    ax.legend(frameon=False, loc="upper right")
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    plt.tight_layout()
    plt.savefig("figures/fig3_bootstrap_ci_and_outliers.png", bbox_inches="tight")
    plt.close()


def fig4_s59_transfer():
    d5 = np.load("data/swellex96/swellex96_s5_vla.npz")
    d59 = np.load("data/swellex96/swellex96_s59_vla.npz")
    with open("results/bench_s59.json") as f:
        s59 = json.load(f)

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.3))

    # Left: 2D ENU Tracks of S5 vs S59
    ax = axes[0]
    ax.plot(d5["x_s_m"]/1000.0, d5["y_s_m"]/1000.0, color="#1f77b4", lw=2.0, label="Event S5 (Train, 75 min)")
    turn = d59["t_min"] >= 40.0
    ax.plot(d59["x_s_m"][~turn]/1000.0, d59["y_s_m"][~turn]/1000.0, color="#ff7f0e", lw=2.0, label="Event S59 Straight (0–40 min)")
    ax.plot(d59["x_s_m"][turn]/1000.0, d59["y_s_m"][turn]/1000.0, color="#d62728", lw=2.3, linestyle="--", label="Event S59 Turning Loop (40–65 min)")
    ax.scatter([0], [0], marker="^", s=110, color="black", zorder=5, label="21-el VLA (0, 0)")
    ax.set_xlabel("East of VLA (km)")
    ax.set_ylabel("North of VLA (km)")
    ax.set_title("(a) SWellEx-96 2D ENU Trajectories: S5 vs. S59")
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    ax.grid(alpha=0.25, linestyle="--")

    # Right: S5 -> S59 Zero-Shot vs Few-Shot Coherence
    ax = axes[1]
    keys = ["NM-Calibrated (S5->S59)", "SIREN", "Soft-Recip Net", "Fourier-MLP", "Cond-OceanPINN", "DeepONet", "HR-GNet"]
    lbls = ["NM-Cal\n(S5)", "SIREN", "Soft-\nRecip", "Fourier-\nMLP", "Cond-\nPINN", "DeepONet", "HR-GNet"]
    x = np.arange(len(keys))
    w = 0.36
    zs_c = [s59["zero_shot"][k]["summary"]["coh_all_mean"] for k in keys]
    fs_c = [s59["few_shot"][k]["summary"]["coh_all_mean"] for k in keys]
    zs_s = [s59["zero_shot"][k]["summary"].get("coh_all_std", 0.0) for k in keys]
    fs_s = [s59["few_shot"][k]["summary"].get("coh_all_std", 0.0) for k in keys]
    ax.bar(x - w/2, zs_c, w, yerr=zs_s, capsize=2.5, label="Zero-Shot (0% S59 data)", color="#7f7f7f", alpha=0.85)
    ax.bar(x + w/2, fs_c, w, yerr=fs_s, capsize=2.5, label="Few-Shot (14.4% S59 calib)", color="#1f77b4", alpha=0.92)
    ax.set_xticks(x); ax.set_xticklabels(lbls, fontsize=8.2)
    ax.set_ylabel("Mean Bartlett Coherence on S59")
    ax.set_ylim(0.0, 0.41)
    ax.set_title("(b) Cross-Event Transfer (S5 $\\rightarrow$ S59, 3 Seeds)")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    plt.tight_layout()
    plt.savefig("figures/fig4_s59_transfer.png", bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    os.makedirs("figures", exist_ok=True)
    fig1_nm_convergence()
    fig2_modal_ablation()
    fig3_bootstrap_and_outliers()
    fig4_s59_transfer()
    print("Generated all 4 Round-2 publication figures in figures/")
