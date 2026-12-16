"""
Generate publication-grade Phase 2 Simulation Figures (v5):
  - figures/fig5_sim_pekeris_and_swap.png:
      (a) Analytical Pekeris vs FD-NM grid convergence (log-log)
      (b) 2D Sloping Waveguide: Forward-ID vs Reverse-Link Swap (including Sym-DeepONet & DataAug baselines)
      (c) Near-Surface Pressure-Release Extrapolation (z_s in [0.5, 5] m) Rel-L2 Error
  - figures/fig6_sim_3d_scaling.png:
      (a) Exp. S3-v5: 3D Undulating Bathymetry Scaling (2k / 5k / 10k) — Rel-L2 Error vs FD-NM (0.963)
      (b) Exp. S3-v5: 3D Undulating Bathymetry Scaling (2k / 5k / 10k) — Coherence & Unseen-Freq Coherence
"""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def make_fig5():
    s1 = json.load(open("results/sim_s1_pekeris_validation.json"))
    s2 = json.load(open("results/sim_s2_2d_sloping.json"))

    fig, axes = plt.subplots(1, 3, figsize=(16.2, 4.7), dpi=220)

    # (a) Analytical Pekeris vs FD-NM convergence
    ax = axes[0]
    dzs = [1.0, 0.5, 0.25, 0.125]
    colors = {"50": "#1f77b4", "100": "#ff7f0e", "200": "#2ca02c"}
    markers = {"50": "o", "100": "s", "200": "^"}
    for f_str in ["50", "100", "200"]:
        med_err = [s1["frequencies"][f_str]["dz_sweep"][str(dz)]["median_rel_err"] for dz in dzs]
        m1_err = [s1["frequencies"][f_str]["dz_sweep"][str(dz)]["mode1_rel_err"] for dz in dzs]
        ax.loglog(dzs, med_err, marker=markers[f_str], lw=2.0, color=colors[f_str], label=f"{f_str} Hz (Med)")
        ax.loglog(dzs, m1_err, marker=markers[f_str], lw=1.3, ls="--", alpha=0.75, color=colors[f_str], label=f"{f_str} Hz (M1)")
    ax.invert_xaxis()
    ax.set_ylim(5e-8, 1.2e-3)
    ax.set_xlabel("Vertical Grid Spacing dz (m)")
    ax.set_ylabel("Relative Wavenumber Error |Δk|/k")
    ax.set_title("(a) Exp. S1: Analytical Pekeris vs. FD-NM")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(ncol=2, frameon=True, framealpha=0.92, fontsize=7.2, loc="lower left")

    # (b) 2D Sloping Waveguide: Fwd-ID vs Rev-Swap (including Sym & DataAug baselines)
    ax = axes[1]
    nm = s2["physical_baseline"]["FD-NM (Range-Indep)"]
    models = ["FD-NM\n(1D)", "DeepONet\n(+Car)", "DeepONet\n(+Sym)", "DeepONet\n(+Aug)", "Free-Mod\n(+Aug)", "HR-GNet\n(Ours)"]
    keys = [None, "DeepONet (+Carrier)", "DeepONet (+Carrier, Sym)", "DeepONet (+Carrier, DataAug)", "Free-Modal (+DataAug)", "HR-GNet"]
    fwd_vals, rev_vals = [], []
    for k in keys:
        if k is None:
            fwd_vals.append(nm["fwd"]["coh"])
            rev_vals.append(nm["rev"]["coh"])
        else:
            fwd_vals.append(s2["models"][k]["summary"]["fwd"]["coh_mean"])
            rev_vals.append(s2["models"][k]["summary"]["rev"]["coh_mean"])

    x = np.arange(len(models))
    w = 0.36
    b1 = ax.bar(x - w/2, fwd_vals, w, label="Forward-ID (s → r)", color="#3b82f6", edgecolor="#1e3a8a", lw=0.7)
    b2 = ax.bar(x + w/2, rev_vals, w, label="Reverse-Swap (r → s)", color="#ef4444", edgecolor="#7f1d1d", lw=0.7)
    for rect in b1:
        h = rect.get_height()
        ax.text(rect.get_x() + rect.get_width()/2 - 0.02, h + 0.018, f"{h:.2f}", ha="center", va="bottom", fontsize=6.8, fontweight="bold")
    for rect in b2:
        h = rect.get_height()
        ax.text(rect.get_x() + rect.get_width()/2 + 0.02, h + 0.018, f"{h:.2f}", ha="center", va="bottom", fontsize=6.8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=7.8)
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("Complex Field Coherence ↑")
    ax.set_title("(b) Exp. S2: Reciprocity-Aware Baselines (s ↔ r)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.8)

    # (c) Near-Surface Extrapolation Rel-L2 Error
    ax = axes[2]
    surf_models = ["FD-NM\n(1D)", "DeepONet\n(+Sym)", "DeepONet\n(+Aug)", "HR-GNet\nw/o BC", "HR-GNet\n(Ours)"]
    surf_keys = [None, "DeepONet (+Carrier, Sym)", "DeepONet (+Carrier, DataAug)", "HR-GNet w/o BC", "HR-GNet"]
    surf_vals = [nm["surf"]["rel_l2"] if k is None else s2["models"][k]["summary"]["surf"]["rel_l2_mean"] for k in surf_keys]
    bar_cols = ["#64748b", "#f59e0b", "#fb923c", "#ef4444", "#10b981"]
    bars = ax.bar(np.arange(len(surf_models)), surf_vals, width=0.55, color=bar_cols, edgecolor="#1e293b", lw=0.8)
    for rect in bars:
        h = rect.get_height()
        ax.text(rect.get_x() + rect.get_width()/2, h + 0.04, f"{h:.2f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    ax.set_xticks(np.arange(len(surf_models)))
    ax.set_xticklabels(surf_models, fontsize=8.0)
    ax.set_ylim(0.0, 2.3)
    ax.set_ylabel("Near-Surface Rel-L2 Error ↓ (z ∈ [0.5, 5] m)")
    ax.set_title("(c) Exp. S2: Pressure-Release BC Extrapolation")
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    os.makedirs("figures", exist_ok=True)
    plt.savefig("figures/fig5_sim_pekeris_and_swap.png", dpi=220, bbox_inches="tight")
    plt.close()
    print("Saved figures/fig5_sim_pekeris_and_swap.png")


def make_fig6():
    s3 = json.load(open("results/sim_s3_3d_undulating.json"))
    nm = s3["physical_baseline"]["FD-NM (Range-Indep)"]
    budgets = ["2000", "5000", "10000"]
    x_n = [2000, 5000, 10000]

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.6), dpi=220)

    style = {
        "HR-GNet": ("#10b981", "o", "-", 2.4),
        "Free-Modal (+DataAug)": ("#3b82f6", "^", "--", 2.0),
        "DeepONet (+Carrier, Sym)": ("#f59e0b", "s", "-.", 2.0),
    }

    # (a) 3D Undulating Bathymetry: Rel-L2 Error vs Training Budget
    ax = axes[0]
    ax.axhline(nm["fwd"]["rel_l2"], color="#64748b", ls=":", lw=2.0, label=f"FD-NM Range-Indep ({nm['fwd']['rel_l2']:.3f})")
    ax.axhline(1.0, color="#ef4444", ls="--", lw=1.1, alpha=0.6, label="Zero-Prediction Baseline (1.000)")
    for m, (col, mk, ls, lw) in style.items():
        ys = [s3["budgets_results"][b][m]["summary"]["fwd"]["rel_l2_mean"] for b in budgets]
        es = [s3["budgets_results"][b][m]["summary"]["fwd"]["rel_l2_std"] for b in budgets]
        ax.errorbar(x_n, ys, yerr=es, marker=mk, ls=ls, lw=lw, color=col, capsize=3, label=m)
    ax.set_xticks(x_n)
    ax.set_xticklabels(["2,000", "5,000", "10,000"])
    ax.set_xlabel("3D Undulating Waveguide Training Samples")
    ax.set_ylabel("Complex Field Relative L2 Error ↓")
    ax.set_title("(a) Exp. S3-v5: 3D Complex Rel-L2 Scaling")
    ax.set_ylim(0.60, 1.06)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=8.0)

    # (b) 3D Undulating Bathymetry: Forward & Unseen-Freq Coherence
    ax = axes[1]
    ax.axhline(nm["fwd"]["coh"], color="#64748b", ls=":", lw=2.0, label=f"FD-NM Range-Indep Fwd ({nm['fwd']['coh']:.3f})")
    for m, (col, mk, ls, lw) in style.items():
        y_fwd = [s3["budgets_results"][b][m]["summary"]["fwd"]["coh_mean"] for b in budgets]
        y_uf = [s3["budgets_results"][b][m]["summary"]["unseen_fwd"]["coh_mean"] for b in budgets]
        ax.plot(x_n, y_fwd, marker=mk, ls=ls, lw=lw, color=col, label=f"{m} (Fwd)")
        ax.plot(x_n, y_uf, marker=mk, ls=":", lw=1.4, alpha=0.75, color=col, label=f"{m} (UnseenF)")
    ax.set_xticks(x_n)
    ax.set_xticklabels(["2,000", "5,000", "10,000"])
    ax.set_xlabel("3D Undulating Waveguide Training Samples")
    ax.set_ylabel("Complex Field Coherence ↑")
    ax.set_title("(b) Exp. S3-v5: 3D Coherence & Broadband Scaling")
    ax.set_ylim(0.28, 0.84)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower right", ncol=2, frameon=True, framealpha=0.92, fontsize=7.0)

    plt.tight_layout()
    plt.savefig("figures/fig6_sim_3d_scaling.png", dpi=220, bbox_inches="tight")
    plt.close()
    print("Saved figures/fig6_sim_3d_scaling.png")


if __name__ == "__main__":
    make_fig5()
    make_fig6()
