"""Generate publication-quality Figure 7 for v7:
  (a) Independent Wide-Angle PE 4-Scenario Validation (PE-1 Flat -> PE-2 Gentle Slope -> PE-3 Steep Seamount -> PE-4 3D PE)
  (b) S3 3D Undulating Scaling with Strongest Strictly-Reciprocal Baseline Free-Modal (+DataAug, +Sym) + Speed/Cost Trade-off.
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    pe = json.load(open("results/sim_pe_independent.json"))
    s3 = json.load(open("results/sim_s3_3d_undulating.json"))

    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.0,
        "figure.dpi": 220,
    })

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.7), constrained_layout=True)

    # ---------- Panel (a): Independent PE 4-Scenario Coherence ----------
    ax = axes[0]
    sc_keys = [
        ("PE-1: Flat Layered", "PE-1\nFlat"),
        ("PE-2: Gentle Slope", "PE-2\nGentle Slope"),
        ("PE-3: Steep Seamount", "PE-3\nSteep Seamount\n(Mode Coupling)"),
        ("PE-4: 3D Complex Terrain", "PE-4\n3D PE\nComplex Terrain"),
    ]
    models_pe = [
        ("FD-NM (Range-Indep)", "#7f7f7f", "FD-NM (Range-Indep)"),
        ("DeepONet (+Carrier, Sym)", "#ff7f0e", "DeepONet (+Carrier, Sym)"),
        ("HR-GNet", "#1f77b4", "HR-GNet (Ours, 1x cost)"),
        ("Free-Modal (+DataAug, +Sym)", "#2ca02c", "Free-Modal (+Aug, +Sym, 2x cost)"),
    ]
    x = np.arange(len(sc_keys))
    w = 0.19
    for mi, (mkey, col, label) in enumerate(models_pe):
        vals = []
        for sk, _ in sc_keys:
            md = pe["scenarios"][sk]["models"][mkey]
            vals.append(md["summary"]["fwd"]["coh_mean"] if "summary" in md else md["fwd"]["coh"])
        bars = ax.bar(x + (mi - 1.5) * w, vals, width=w, color=col, alpha=0.9, label=label, edgecolor="white", linewidth=0.6)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7.2)

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in sc_keys])
    ax.set_ylim(0.0, 1.06)
    ax.set_ylabel("Complex Field Coherence (↑)")
    ax.set_title("(a) Independent Wide-Angle PE Validation (3 Seeds)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92)
    ax.annotate("Mode-coupling\nboundary", xy=(2.09, 0.56), xytext=(1.55, 0.80),
                arrowprops=dict(arrowstyle="->", color="#444", lw=1.0),
                fontsize=7.8, ha="center", color="#333",
                bbox=dict(boxstyle="round,pad=0.25", fc="#fff8e7", ec="#d6b656", lw=0.8))

    # ---------- Panel (b): S3 3D Undulating Scaling (Rel-L2) ----------
    ax = axes[1]
    budgets = [2000, 5000, 10000]
    b_strs = ["2000", "5000", "10000"]

    nm_l2 = s3["physical_baseline"]["FD-NM (Range-Indep)"]["fwd"]["rel_l2"]
    ax.axhline(nm_l2, color="#7f7f7f", linestyle="--", linewidth=1.6, label=f"FD-NM Range-Indep (L2={nm_l2:.3f})")
    ax.axhline(1.0, color="#c0392b", linestyle=":", linewidth=1.2, label="Zero-Prediction Threshold (L2=1.00)")

    curve_specs = [
        ("DeepONet (+Carrier, Sym)", "#ff7f0e", "s", "DeepONet (+Carrier, Sym) [27.8 ms]"),
        ("HR-GNet", "#1f77b4", "o", "HR-GNet (Ours) [3.2 ms, 23.3 s]"),
        ("Free-Modal (+DataAug)", "#9467bd", "^", "Free-Modal (+DataAug, Rec=0.48) [3.2 ms]"),
        ("Free-Modal (+DataAug, +Sym)", "#2ca02c", "D", "Free-Modal (+Aug, +Sym, Rec=0) [6.5 ms, 47.4 s]"),
    ]
    for mkey, col, mk, label in curve_specs:
        ys = [s3["budgets_results"][bs][mkey]["summary"]["fwd"]["rel_l2_mean"] for bs in b_strs]
        ax.plot(budgets, ys, color=col, marker=mk, linewidth=2.1, markersize=6.5, label=label)
        for bx, by in zip(budgets, ys):
            offset = 0.015 if mkey in ("DeepONet (+Carrier, Sym)", "HR-GNet", "Free-Modal (+DataAug)") else -0.024
            ax.text(bx, by + offset, f"{by:.3f}", ha="center", va="center", fontsize=7.5, color=col, fontweight="bold")

    ax.set_xticks(budgets)
    ax.set_xticklabels(["2,000", "5,000", "10,000"])
    ax.set_xlabel("3D Training Samples (N)")
    ax.set_ylabel("Complex Pressure Relative L2 Error (↓)")
    ax.set_ylim(0.58, 1.07)
    ax.set_xlim(1400, 10800)
    ax.set_title("(b) 3D Undulating Bathymetry Scaling & Strictly-Reciprocal Baselines")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=7.4)

    fig.savefig("figures/fig7_pe_independent_validation.png", dpi=220)
    print("Saved figures/fig7_pe_independent_validation.png")


if __name__ == "__main__":
    main()
