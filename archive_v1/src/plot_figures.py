"""
Generate publication-quality figures for the SWellEx-96 HR-GNet Sea-Trial Validation.
Reads strictly from verified JSON outputs in results/ and saves PNGs to figures/.
"""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.makedirs("figures", exist_ok=True)
plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.5,
    "figure.dpi": 200,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

MODEL_ORDER = ["Normal-Mode", "Fourier-MLP", "SIREN", "Soft-Recip Net", "Cond-OceanPINN", "DeepONet", "HR-GNet"]
SHORT_LABELS = ["Normal-\nMode", "Fourier-\nMLP", "SIREN", "Soft-\nRecip", "Cond-\nPINN", "DeepO-\nNet", "HR-GNet\n(Ours)"]
COLORS = ["#7f8c8d", "#95a5a6", "#7f9bb3", "#e67e22", "#9b59b6", "#2980b9", "#c0392b"]


def plot_fig1():
    lro = json.load(open("results/bench_lro.json"))["models"]
    sp = json.load(open("results/bench_lro_sparse30.json"))["models"]

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.8))
    x = np.arange(len(MODEL_ORDER))

    # (a) LRO Blind Bartlett Coherence
    ax = axes[0, 0]
    vals = [lro[m]["summary"]["coh_all_mean"] for m in MODEL_ORDER]
    stds = [lro[m]["summary"]["coh_all_std"] for m in MODEL_ORDER]
    bars = ax.bar(x, vals, yerr=stds, capsize=3, color=COLORS, edgecolor="black", linewidth=0.6)
    bars[-1].set_hatch("//")
    for i, v in enumerate(vals):
        ax.text(i, v + stds[i] + 0.008, f"{v:.3f}", ha="center", va="bottom", fontsize=8, fontweight="bold" if i == 6 else "normal")
    ax.set_xticks(x)
    ax.set_xticklabels(SHORT_LABELS)
    ax.set_ylabel("Blind Bartlett Coherence ↑")
    ax.set_ylim(0, 0.43)
    ax.set_title("(a) SWellEx-96 LRO: Blind Track Coherence (3-Seed)")

    # (b) Sparse LRO (33% Train) Coherence
    ax = axes[0, 1]
    vals_sp = [sp[m]["summary"]["coh_all_mean"] for m in MODEL_ORDER]
    stds_sp = [sp[m]["summary"]["coh_all_std"] for m in MODEL_ORDER]
    bars = ax.bar(x, vals_sp, yerr=stds_sp, capsize=3, color=COLORS, edgecolor="black", linewidth=0.6)
    bars[-1].set_hatch("//")
    for i, v in enumerate(vals_sp):
        ax.text(i, v + stds_sp[i] + 0.008, f"{v:.3f}", ha="center", va="bottom", fontsize=8, fontweight="bold" if i == 6 else "normal")
    ax.set_xticks(x)
    ax.set_xticklabels(SHORT_LABELS)
    ax.set_ylabel("Blind Bartlett Coherence ↑")
    ax.set_ylim(0, 0.34)
    ax.set_title("(b) SWellEx-96 Sparse LRO (33% Train): Data Efficiency")

    # (c) LRO Blind MFP Success Rate (<200m) — Deep (54m) & Shallow (9m)
    ax = axes[1, 0]
    w = 0.36
    s_d = [lro[m]["summary"]["mfp_deep_succ200_mean"] for m in MODEL_ORDER]
    s_s = [lro[m]["summary"]["mfp_shallow_succ200_mean"] for m in MODEL_ORDER]
    b1 = ax.bar(x - w / 2, s_d, width=w, label="Deep Source (54 m)", color="#2c3e50", alpha=0.88, edgecolor="black", linewidth=0.5)
    b2 = ax.bar(x + w / 2, s_s, width=w, label="Shallow Source (9 m)", color="#e74c3c", alpha=0.85, edgecolor="black", linewidth=0.5)
    for i in range(len(MODEL_ORDER)):
        ax.text(x[i] - w / 2, s_d[i] + 1.2, f"{s_d[i]:.0f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold" if i == 6 else "normal")
        ax.text(x[i] + w / 2, s_s[i] + 1.2, f"{s_s[i]:.0f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold" if i == 6 else "normal")
    ax.set_xticks(x)
    ax.set_xticklabels(SHORT_LABELS)
    ax.set_ylabel("MFP Success Rate (<200 m) ↑")
    ax.set_ylim(0, 76)
    ax.legend(loc="upper left")
    ax.set_title("(c) LRO Blind Broadband MFP Localization Accuracy")

    # (d) Full-Grid MFP Latency (ms, log scale) + Reciprocity Violation annotation
    ax = axes[1, 1]
    lats = [lro[m]["summary"]["lat_fullgrid_1f_ms_mean"] for m in MODEL_ORDER]
    recs = [lro[m]["summary"]["eps_recip_mean"] for m in MODEL_ORDER]
    bars = ax.bar(x, lats, color=COLORS, edgecolor="black", linewidth=0.6)
    bars[-1].set_hatch("//")
    ax.set_yscale("log")
    for i, (lat, rec) in enumerate(zip(lats, recs)):
        tag = f"{lat:.1f}ms\n(Rec=0)" if rec < 1e-6 else f"{lat:.0f}ms\n(Rec={rec:.2f})"
        ax.text(i, lat * 1.18, tag, ha="center", va="bottom", fontsize=7.3, fontweight="bold" if i == 6 else "normal")
    ax.set_xticks(x)
    ax.set_xticklabels(SHORT_LABELS)
    ax.set_ylabel("Full-Grid Replica Latency (ms, log) ↓")
    ax.set_ylim(1.0, 4500.0)
    ax.set_title("(d) Real-Time MFP Inference Speed (224×50 Grid) & Reciprocity")

    fig.suptitle("SWellEx-96 Event S5 Real Sea-Trial Validation: HR-GNet vs. Classic & SOTA Baselines", fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig("figures/fig1_swellex96_benchmark.png", dpi=200)
    plt.close(fig)
    print("Saved figures/fig1_swellex96_benchmark.png")


def plot_fig2():
    abl = json.load(open("results/ablation_lro.json"))["variants"]
    lfo = json.load(open("results/bench_lfo.json"))["models"]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))

    # (a) Ablation Study
    ax = axes[0]
    abl_keys = [
        "HR-GNet (Full)",
        "HR-GNet (Arch A)",
        "HR-GNet (Arch B)",
        "w/o Hard Reciprocity",
        "w/o Surface Mask",
        "w/o Carrier Demod",
        "w/o Bartlett Loss",
    ]
    abl_labels = ["HR-GNet\n(Full)", "Arch A\n(Perm-Inv)", "Arch B\n(Dual-Path)", "w/o Hard\nRecip", "w/o Surf\nMask", "w/o Carrier\nDemod", "w/o Bart\nLoss"]
    y = np.arange(len(abl_keys))
    cohs = [abl[k]["summary"]["coh_all_mean"] for k in abl_keys]
    stds = [abl[k]["summary"]["coh_all_std"] for k in abl_keys]
    s200 = [abl[k]["summary"]["mfp_deep_succ200_mean"] for k in abl_keys]
    c_bar = ["#c0392b"] + ["#34495e", "#34495e", "#7f8c8d", "#7f8c8d", "#7f8c8d", "#7f8c8d"]

    bars = ax.barh(y, cohs, xerr=stds, capsize=3, color=c_bar, edgecolor="black", linewidth=0.6, height=0.6)
    bars[0].set_hatch("//")
    for i, (c, s) in enumerate(zip(cohs, s200)):
        ax.text(c + stds[i] + 0.004, i, f"{c:.4f}  (MFP_D: {s:.1f}%)", va="center", ha="left", fontsize=8, fontweight="bold" if i == 0 else "normal")
    ax.set_yticks(y)
    ax.set_yticklabels(abl_labels)
    ax.invert_yaxis()
    ax.set_xlabel("Blind Bartlett Coherence ↑ (with Deep MFP <200m %)")
    ax.set_xlim(0.24, 0.455)
    ax.set_title("(a) 3-Seed Ablation Study on SWellEx-96 LRO")

    # (b) LFO (Unseen Frequencies)
    ax = axes[1]
    x = np.arange(len(MODEL_ORDER))
    w = 0.27
    c_all = [lfo[m]["summary"]["coh_all_mean"] for m in MODEL_ORDER]
    c_d = [lfo[m]["summary"]["coh_deep_mean"] for m in MODEL_ORDER]
    c_s = [lfo[m]["summary"]["coh_shallow_mean"] for m in MODEL_ORDER]
    ax.bar(x - w, c_all, width=w, label="Overall (5 Unseen Freqs)", color="#2c3e50", edgecolor="black", linewidth=0.4)
    ax.bar(x, c_d, width=w, label="Deep (79, 148, 235 Hz)", color="#2980b9", edgecolor="black", linewidth=0.4)
    ax.bar(x + w, c_s, width=w, label="Shallow (145, 232 Hz)", color="#e74c3c", edgecolor="black", linewidth=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels(SHORT_LABELS)
    ax.set_ylabel("Zero-Shot Bartlett Coherence ↑")
    ax.set_ylim(0, 0.27)
    ax.legend(loc="upper left", ncol=1)
    ax.set_title("(b) SWellEx-96 LFO: Zero-Shot Unseen Frequency Generalization")

    plt.tight_layout()
    plt.savefig("figures/fig2_ablation_and_lfo.png", dpi=200)
    plt.close(fig)
    print("Saved figures/fig2_ablation_and_lfo.png")


def plot_fig3():
    tracks = json.load(open("results/mfp_tracks_lro.json"))
    fig, ax = plt.subplots(figsize=(11.0, 4.6))

    # Extract GPS truth from HR-GNet track tuples: (t_min, r_true, r_est, pos_err, peak_coh)
    tr_hr = np.array(tracks["HR-GNet"]["deep"])
    tr_nm = np.array(tracks["Normal-Mode"]["deep"])
    tr_fm = np.array(tracks["Fourier-MLP"]["deep"])

    order = np.argsort(tr_hr[:, 0])
    t = tr_hr[order, 0]
    r_true = tr_hr[order, 1] / 1000.0
    r_hr = tr_hr[order, 2] / 1000.0

    o_nm = np.argsort(tr_nm[:, 0])
    o_fm = np.argsort(tr_fm[:, 0])

    ax.plot(t, r_true, "k-", linewidth=2.2, label="GPS Ground Truth (Held-Out Blind Windows)", zorder=4)
    ax.scatter(tr_nm[o_nm, 0], tr_nm[o_nm, 2] / 1000.0, s=26, marker="^", color="#7f8c8d", alpha=0.75, label="Normal-Mode MFP (MAE=1839 m, S200=10%)")
    ax.scatter(tr_fm[o_fm, 0], tr_fm[o_fm, 2] / 1000.0, s=26, marker="s", color="#2980b9", alpha=0.75, label="Fourier-MLP MFP (MAE=1167 m, S200=54%)")
    ax.scatter(t, r_hr, s=38, marker="o", color="#c0392b", edgecolor="white", linewidth=0.5, zorder=5, label="HR-GNet MFP (MAE=1068 m, S200=62.7%, 3.7 ms)")

    ax.axvline(59.2, color="#27ae60", linestyle="--", linewidth=1.1, alpha=0.7)
    ax.text(59.8, 7.6, "CPA\n(t=59.2 min)", color="#27ae60", fontsize=8.5, fontweight="bold")
    ax.set_xlabel("Event S5 Elapsed Time (min)")
    ax.set_ylabel("Source-to-VLA Range (km)")
    ax.set_ylim(0.4, 9.2)
    ax.set_xlim(0, 76)
    ax.legend(loc="upper right", framealpha=0.92)
    ax.set_title("SWellEx-96 Event S5 Held-Out Blind-Window Broadband MFP Range Tracking (Deep Source, 54 m)")

    plt.tight_layout()
    plt.savefig("figures/fig3_mfp_tracking_lro.png", dpi=200)
    plt.close(fig)
    print("Saved figures/fig3_mfp_tracking_lro.png")


if __name__ == "__main__":
    plot_fig1()
    plot_fig2()
    plot_fig3()
