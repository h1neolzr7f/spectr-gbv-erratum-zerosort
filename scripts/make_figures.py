#!/usr/bin/env python3
"""Generate publication-grade vector PDF figures for spectr-gbv-erratum-zerosort.

Reads verified metrics directly from `reports/verification_report.json` (single source of truth)
and produces two vector PDF figures in `paper/figures/`:
  - fig1_large_vocab_scaling.pdf: V=1,000 Zipfian K={2,4,8} distortion scaling (TV & Chi2)
  - fig2_l4_cuda_latency.pdf: NVIDIA L4 24GB isolated CUDA verifier latency (B=1 & B=8)
"""
from __future__ import annotations

import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VERIF_PATH = os.path.join(REPO_ROOT, "reports", "verification_report.json")
L4_BENCH_PATH = os.path.join(REPO_ROOT, "data", "gpu_equal_work_v2.json")
FIG_DIR = os.path.join(REPO_ROOT, "paper", "figures")


def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9.2,
        "axes.titlesize": 10.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.2,
        "xtick.labelsize": 8.6,
        "ytick.labelsize": 8.6,
        "legend.fontsize": 8.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def make_fig1(verif: dict) -> str:
    lv = verif["large_vocab_zipf_chi2"]
    ks = [2, 4, 8]
    gbv_tv = [lv["k_sweep"][f"K={k}"]["spectr_gbv_tv"] * 100.0 for k in ks]
    got_tv = [lv["k_sweep"][f"K={k}"]["greedy_ot_tv"] * 100.0 for k in ks]
    ar_tv = lv["oracle_ar"]["tv"] * 100.0

    gbv_chi2 = [lv["k_sweep"][f"K={k}"]["spectr_gbv_chi2_df19"] for k in ks]
    got_chi2 = [lv["k_sweep"][f"K={k}"]["greedy_ot_chi2_df19"] for k in ks]
    ar_chi2 = lv["oracle_ar"]["chi2_df19"]
    crit_chi2 = lv["chi2_crit_0p999"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.85), dpi=300)
    x = np.arange(len(ks))

    # Panel A: Total Variation (%)
    ax1.plot(x, gbv_tv, marker="o", linewidth=2.2, markersize=6.2, color="#C0392B",
             label="SpecTr-GBV Alg. 1 (arXiv:2604.25925)")
    ax1.plot(x, got_tv, marker="s", linewidth=2.2, markersize=5.8, color="#1F77B4",
             label="Repaired Greedy-OT (Ours)")
    ax1.axhline(ar_tv, linestyle=":", linewidth=1.6, color="#2E7D32",
                label=f"Oracle AR MC floor ({ar_tv:.2f}%)")
    for xi, yv in zip(x, gbv_tv):
        ax1.annotate(f"{yv:.2f}%", (xi, yv), textcoords="offset points", xytext=(0, 7),
                     ha="center", fontsize=8.2, fontweight="bold", color="#C0392B")
    for xi, yv in zip(x, got_tv):
        ax1.annotate(f"{yv:.2f}%", (xi, yv), textcoords="offset points", xytext=(0, 8),
                     ha="center", fontsize=7.9, color="#1F77B4")
    ax1.set_xticks(x, [f"K = {k}" for k in ks])
    ax1.set_xlim(-0.35, 2.35)
    ax1.set_ylabel("Empirical Total Variation (%)")
    ax1.set_ylim(0, 27.5)
    ax1.set_title("(a) TV Distortion Scales Up with K", pad=8)
    ax1.legend(loc="center right", bbox_to_anchor=(0.99, 0.38), frameon=True,
               framealpha=0.95, edgecolor="#CCCCCC", fontsize=7.4)

    # Panel B: Pearson Chi-Square (log scale)
    width = 0.34
    b1 = ax2.bar(x - width / 2, gbv_chi2, width, color="#C0392B", alpha=0.90, label="SpecTr-GBV Alg. 1")
    b2 = ax2.bar(x + width / 2, got_chi2, width, color="#1F77B4", alpha=0.92, label="Repaired Greedy-OT")
    ax2.axhline(crit_chi2, linestyle="--", linewidth=1.4, color="#D35400",
                label=r"$\chi^2_{0.999}(19)=43.82$ reject")
    ax2.axhline(ar_chi2, linestyle=":", linewidth=1.4, color="#2E7D32",
                label=f"Oracle AR ({ar_chi2:.2f})")
    ax2.set_yscale("log")
    ax2.set_ylim(3, 5e5)
    for bar, val in zip(b1, gbv_chi2):
        ax2.text(bar.get_x() + bar.get_width() / 2, val * 1.25, f"{val:,.0f}",
                 ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#922B21")
    for bar, val in zip(b2, got_chi2):
        ax2.text(bar.get_x() + bar.get_width() / 2, val * 1.25, f"{val:.1f}",
                 ha="center", va="bottom", fontsize=7.6, color="#154360")
    ax2.set_xticks(x, [f"K = {k}" for k in ks])
    ax2.set_ylabel(r"Pearson $\chi^2(19)$ (log scale)")
    ax2.set_title(r"(b) Goodness-of-Fit ($V=1{,}000$, $N=100\text{k}$)", pad=8)
    ax2.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.95,
               edgecolor="#CCCCCC", fontsize=6.9, columnspacing=0.8, handlelength=1.4)

    fig.subplots_adjust(wspace=0.28)
    out = os.path.join(FIG_DIR, "fig1_large_vocab_scaling.pdf")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def make_fig2(gpu: dict) -> str:
    b1c = gpu["B1"]["complete_verifier_equal_work"]
    b8c = gpu["B8"]["complete_verifier_equal_work"]
    b1v = gpu["B1"]["verify_only_zerosync_equal_positions"]["zerosync_verify_only"]["median_ms"]
    b8v = gpu["B8"]["verify_only_zerosync_equal_positions"]["zerosync_verify_only"]["median_ms"]

    labels = ["Sort-GBV\n(L=4)", "Lazy GOT\n(L=4)", "ZeroSync\n(Full L=4)", "ZeroSync\n(Verify)"]
    b1_ms = [b1c["sort_gbv_block"]["median_ms"], b1c["lazy_zerosort_block"]["median_ms"],
             b1c["zerosync_got_block"]["median_ms"], b1v]
    b8_ms = [b8c["sort_gbv_block"]["median_ms"], b8c["lazy_zerosort_block"]["median_ms"],
             b8c["zerosync_got_block"]["median_ms"], b8v]
    colors = ["#7F8C8D", "#2E86C1", "#1B8A5A", "#117A65"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.68), dpi=300)
    x = np.arange(len(labels))

    bars1 = ax1.bar(x, b1_ms, width=0.54, color=colors, alpha=0.92)
    ax1.set_xticks(x, labels, fontsize=7.5)
    ax1.set_ylabel("Median Latency (ms / L=4 block)")
    ax1.set_ylim(0, max(b1_ms) * 1.32)
    ax1.set_title(f"(a) Equal-Work B=1, L=4 ({gpu['gpu_name']})", pad=8)
    for bar, v in zip(bars1, b1_ms):
        tag = f"{b1_ms[0]/v:.2f}×"
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.08, f"{v:.2f} ms\n({tag})",
                 ha="center", va="bottom", fontsize=7.4, fontweight="bold" if v == min(b1_ms) else "normal")

    bars2 = ax2.bar(x, b8_ms, width=0.54, color=colors, alpha=0.92)
    ax2.set_xticks(x, labels, fontsize=7.5)
    ax2.set_ylabel("Median Batch Latency (ms / B=8, L=4)")
    ax2.set_ylim(0, max(b8_ms) * 1.25)
    ax2.set_title(f"(b) Equal-Work B=8, L=4 (V=151,936)", pad=8)
    for bar, v in zip(bars2, b8_ms):
        tag = f"{b8_ms[0]/v:.2f}×"
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.40, f"{v:.2f} ms\n({tag})",
                 ha="center", va="bottom", fontsize=7.4, fontweight="bold" if v == min(b8_ms) else "normal")

    fig.subplots_adjust(wspace=0.28)
    out = os.path.join(FIG_DIR, "fig2_l4_cuda_latency.pdf")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    os.makedirs(FIG_DIR, exist_ok=True)
    setup_style()
    with open(VERIF_PATH, encoding="utf-8") as f:
        verif = json.load(f)
    with open(L4_BENCH_PATH, encoding="utf-8") as f:
        l4 = json.load(f)
    f1 = make_fig1(verif)
    f2 = make_fig2(l4)
    print(f"Generated: {f1}\nGenerated: {f2}")


if __name__ == "__main__":
    main()
