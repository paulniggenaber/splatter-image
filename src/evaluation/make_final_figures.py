# entirely new code file from Taya
"""
Figures of the report, rebuilt from results/final_numbers (tables) and results/raw (per-view scores).
Runs on a laptop after make_all_tables.py:

  fig_tradeoff  Fig. 3   PSNR vs computed disk per object: pruning only, AnyBudget, Sym+AnyBudget, twins off
  fig_budget    Fig. B1  PSNR vs % kept Gaussians on the released model, training-free rules + learned head
  fig_angles    Fig. F1  ΔPSNR vs the released full model per input-target angle bin, 10 % kept

    python -m src.evaluation.make_final_figures
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.evaluation import analyze_level1 as A  # noqa: E402

N = 16384
FLOATS = {"plain": 23, "symmetric": 27}
FULL_MB = N * FLOATS["plain"] * 4 / 1e6
BINS = list(range(0, 181, 30))
BIN_LABELS = ["30-60", "60-90", "90-120", "120-150", "150-180"]

TEXT, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"



def gz(path):
    """Use the compressed copy (path + '.gz') if only that one exists (results/raw stores .csv.gz)."""
    return path if os.path.exists(path) or not os.path.exists(path + ".gz") else path + ".gz"


def globgz(pattern):
    """glob that also finds the compressed copies (*.csv.gz) of *.csv files."""
    return sorted(glob.glob(pattern) + glob.glob(pattern + ".gz"))

def style(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def fig_tradeoff(a):
    """Report Fig. 3: PSNR vs computed disk per object (MB, log x), markers at 5/10/20/25/100 % kept.
    Grey: released model pruned with hybrid (no training); purple: AnyBudget; red: Sym+AnyBudget
    (27 floats per stored Gaussian); dashed: the same Sym+AnyBudget model with its twins switched off (23 floats)."""
    t3 = pd.read_csv(os.path.join(a.tables, "03_level1.csv"))
    t8 = pd.read_csv(os.path.join(a.tables, "08_symmetry_x_budget.csv"))
    t10 = pd.read_csv(os.path.join(a.tables, "10_ablations.csv"))
    pick = lambda t: t[(t.criterion.isin(["hybrid", "full"])) & (t.budget >= 0.05)]
    series = [  # label, rows, floats per Gaussian, colour, line style, marker
        ("pruning only", pick(t3[t3.model == "original"]), FLOATS["plain"], "#8a8984", "-", "o"),
        ("+ budget fine-tune", pick(t8[t8.model == "AnyBudget"]), FLOATS["plain"], "#6250d6", "-", "s"),
        ("+ budget fine-tune + twins", pick(t8[t8.model == "Sym+AnyBudget"]), FLOATS["symmetric"], "#d62a2a", "-", "D"),
        ("same model, twins switched off", pick(t10[t10.ablation == "twins switched off"]), FLOATS["plain"], "#d62a2a", "--", "D"),
    ]
    full_psnr = t3[(t3.model == "original") & (t3.criterion == "full")].psnr.iloc[0]
    fig, ax = plt.subplots(figsize=(4.8, 3.4))
    ax.axhline(full_psnr, color=MUTED, lw=1, ls=":", zorder=1, label="released model (100 % kept)")
    for lab, t, floats, col, ls, mk in series:
        t = t.sort_values("budget")
        mb = (t.budget * N).round() * floats * 4 / 1e6
        dashed = ls == "--"
        ax.plot(mb, t.psnr, color=col, ls=ls, marker=mk, ms=5, lw=1.8, label=lab,
                mfc="white" if dashed else col, mec=col if dashed else "white", mew=1.0 if dashed else 0.8)
    ax.set_xscale("log")
    xt = [0.1, 0.2, 0.5, 1, 1.5]
    ax.set_xticks(xt)
    ax.set_xticklabels([f"{x:g}" for x in xt])
    ax.minorticks_off()
    top = ax.secondary_xaxis("top")   # "x less disk" relative to the full 32-bit model
    top.set_xticks([FULL_MB / 17, FULL_MB / 8.5, FULL_MB / 4.3])
    top.set_xticklabels(["17×", "8.5×", "4.3× less disk"], fontsize=7, color=MUTED)
    top.minorticks_off()
    ax.set_xlabel("Disk per object (MB, computed, log scale)", fontsize=8, color=TEXT)
    ax.set_ylabel("PSNR (dB) ↑", fontsize=8, color=TEXT)
    style(ax)
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(a.out, f"fig_tradeoff.{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def load_views(res, prefix, model):
    fs = globgz(os.path.join(res, f"{prefix}*_views.csv"))
    if not fs:
        return None
    v = pd.concat([pd.read_csv(f) for f in fs]).drop_duplicates(["object_idx", "criterion", "budget", "view_id"])
    return v.assign(model=model)


def fig_angles(a):
    runs = [("Original, hybrid", "budget_full_part", "#e87ba4", "v"),
            ("Fine-tuned for 10 %", "test_ft10_hybrid", "#1baf7a", "D"),
            ("Fine-tuned for 10 % + symmetry", "test_sym_ft10", "#008300", "X")]
    orig = load_views(a.results, "budget_full_part", "orig")
    full = orig[orig.criterion == "full"]
    med = full.groupby("object_idx").psnr_masked.median()
    blank = med[med > 30].index
    f0 = full[~full.object_idx.isin(blank)][["object_idx", "view_id", "psnr", "angle_deg"]].rename(columns={"psnr": "p0"})
    fig, ax = plt.subplots(figsize=(3.6, 3.1))
    ax.axhline(0, color=MUTED, lw=1)
    for lab, prefix, col, mk in runs:
        v = load_views(a.results, prefix, lab)
        if v is None:
            print("missing:", prefix)
            continue
        v = v[(v.criterion == "hybrid") & np.isclose(v.budget, 0.10)]
        w = v.merge(f0, on=["object_idx", "view_id"], suffixes=("", "_0"))
        w["d"] = w.psnr - w.p0
        w["bin"] = A.bin_angles(w.angle_deg_0.astype(float), BINS)
        per_obj = w.groupby(["bin", "object_idx"]).d.mean().reset_index()
        g = per_obj.groupby("bin").d.agg(["mean", A.ci95]).reindex(BIN_LABELS)
        x = [45, 75, 105, 135, 165]
        ax.errorbar(x, g["mean"], yerr=g["ci95"], color=col, marker=mk, ms=5, mec="white", mew=0.8, lw=1.6,
                    capsize=2, label=lab)
    ax.set_xticks([45, 75, 105, 135, 165])
    ax.set_xlabel("Angle between input and target camera (°)", fontsize=8, color=TEXT)
    ax.set_ylabel("ΔPSNR vs original full model (dB), 10 % stored", fontsize=8, color=TEXT)
    style(ax)
    ax.legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=1)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(a.out, f"fig_angles.{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tables", default="results/final_numbers")
    p.add_argument("--results", default="results/raw")
    p.add_argument("--out", default="results/final_figures")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    fig_tradeoff(a)
    fig_angles(a)
    lv1 = pd.read_csv(os.path.join(a.tables, "03_level1.csv"))
    lv1 = lv1[lv1.model == "original"] if "model" in lv1 else lv1
    f2 = os.path.join(a.tables, "04_level2.csv")
    if os.path.exists(f2):   # learned head (Level 2, head_A): 10 / 5 / 1 %
        lv2 = pd.read_csv(f2)
        lv1 = pd.concat([lv1, lv2[(lv2.model == "head_A") & (lv2.criterion == "learned")]], ignore_index=True)
    A.fig_budget(lv1, os.path.join(a.out, "fig_budget"))
    print("figures in", a.out)
