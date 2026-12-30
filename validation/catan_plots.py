"""
catan_validation_plots.py
=========================
Plot the CSV outputs produced by catan_validation.run_all_validations(...).

Designed to tell the efficacy story of your trained Models A + B:
    Stage 1 — Ranking validation:
        * Precision@k bar chart      (does the model rank the winner's node high?)
        * Rank distribution          (how often is the winner in top-1, top-3...)
        * ROC curves                 (per-candidate discrimination)
        * Score separation           (winner-node score vs non-winner scores)

    Stage 2 — In-game evaluation (ML vs Control):
        * Win-rate bar with Wilson CIs and Fisher p-value annotation
        * Victory-point distribution overlay

    Stage 3 — Tiered ablation:
        * Win rate per arm across opponent strength tiers (THE money plot)
        * Marginal lift of Model A vs Model B vs combined, by tier

    Stage 4 — Head-to-head vs AlphaBeta:
        * Per-seat win rate with baseline
        * VP differential histogram

Usage from a notebook:
    from catan_validation_plots import plot_all_validations
    plot_all_validations(
        validation_dir = RESULTS_DIR / "validation",
        model_tag      = "xgb_run01",          # or None to auto-detect
        save_dir       = RESULTS_DIR / "validation" / "plots",
        show           = True,                 # also display inline
    )

The script is defensive: if a stage's CSV is missing it just skips
that figure instead of crashing.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# ════════════════════════════════════════════════════════════════════════════
# Styling
# ════════════════════════════════════════════════════════════════════════════
# A clean, paper-quality look without depending on seaborn.
plt.rcParams.update({
    "figure.dpi":         110,
    "savefig.dpi":        180,
    "savefig.bbox":       "tight",
    "axes.spines.top":    False,
    "axes.spines.right":  False,
    "axes.titlesize":     12,
    "axes.titleweight":   "bold",
    "axes.labelsize":     10.5,
    "xtick.labelsize":    9.5,
    "ytick.labelsize":    9.5,
    "legend.frameon":     False,
    "legend.fontsize":    9.5,
    "axes.grid":          True,
    "grid.alpha":         0.25,
    "grid.linestyle":     "--",
})

# Consistent palette — used across every figure
COLOR_A         = "#1f77b4"    # Model A
COLOR_B         = "#d62728"    # Model B
COLOR_BOTH      = "#2ca02c"    # BOTH arm
COLOR_CONTROL   = "#7f7f7f"    # Control / baseline
COLOR_ML        = "#1f77b4"    # ML player
COLOR_OPP       = "#d62728"    # Opponent

ARM_COLORS = {
    "BOTH":    "#2ca02c",
    "A_ONLY":  "#1f77b4",
    "B_ONLY":  "#ff7f0e",
    "CONTROL": "#7f7f7f",
}
TIER_PRETTY = {
    "R":  "Random",
    "W":  "WeightedRandom",
    "S":  "Simple",
    "VP": "VictoryPoint",
    "F":  "ValueFunction",
    "AB": "AlphaBeta",
}


# ════════════════════════════════════════════════════════════════════════════
# Helpers
# ════════════════════════════════════════════════════════════════════════════
def _wilson_ci(p: float, n: int, z: float = 1.96) -> Tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    denom  = 1 + z*z/n
    center = (p + z*z/(2*n)) / denom
    half   = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def _detect_tag(validation_dir: Path) -> Optional[str]:
    """Auto-detect a model tag by scanning for any `<tag>__manifest.json`."""
    for p in validation_dir.glob("*__manifest.json"):
        return p.name.replace("__manifest.json", "")
    # fallback: look for any tagged CSV
    for p in validation_dir.glob("*__*.csv"):
        m = re.match(r"^(.+?)__", p.name)
        if m:
            return m.group(1)
    return None


def _read_csv_safe(path: Path) -> Optional[pd.DataFrame]:
    if not path.exists():
        return None
    try:
        return pd.read_csv(path)
    except Exception as e:
        print(f"[warn] failed to read {path.name}: {e}")
        return None


def _save_or_show(fig, save_dir: Optional[Path], name: str, show: bool):
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        out = save_dir / f"{name}.png"
        fig.savefig(out)
        print(f"  saved {out.name}")
    if show:
        plt.show()
    else:
        plt.close(fig)


def _bar_with_value(ax, x, values, color, fmt="{:.1%}", offset=0.01, fontsize=9):
    """Place values above bars."""
    for xi, v in zip(x, values):
        ax.text(xi, v + offset, fmt.format(v), ha="center", va="bottom",
                fontsize=fontsize, color="#333")


# ════════════════════════════════════════════════════════════════════════════
# STAGE 1 — Ranking validation plots
# ════════════════════════════════════════════════════════════════════════════
def plot_ranking(
    results_csv: Path, nodes_csv: Path,
    tag: str,
    save_dir: Optional[Path] = None, show: bool = True,
):
    """Four-panel figure for ranking validation."""
    df_res = _read_csv_safe(results_csv)
    df_nod = _read_csv_safe(nodes_csv)
    if df_res is None:
        print(f"[skip] no ranking_results.csv for tag '{tag}'")
        return

    # Detect which Precision@k columns are present
    k_vals = []
    for c in df_res.columns:
        m = re.match(r"model_a_p@(\d+)$", c)
        if m:
            k_vals.append(int(m.group(1)))
    k_vals = sorted(k_vals) or [1]

    n_games = len(df_res)

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9))
    fig.suptitle(f"Ranking Validation — Model {tag}   "
                 f"(n = {n_games} simulated games)",
                 fontsize=13.5, fontweight="bold", y=1.00)

    # ── (1) Precision@k bars ─────────────────────────────────────────────
    ax = axes[0, 0]
    width = 0.36
    x = np.arange(len(k_vals))

    p_a   = [df_res[f"model_a_p@{k}"].mean() for k in k_vals]
    p_b   = [df_res[f"model_b_p@{k}"].mean() for k in k_vals]
    # Random baseline = k / avg_candidates  (best estimate of chance-level top-k)
    avg_c_a = df_res["model_a_num_candidates"].mean()
    avg_c_b = df_res["model_b_num_candidates"].mean()
    base_a  = [min(1.0, k / avg_c_a) for k in k_vals]
    base_b  = [min(1.0, k / avg_c_b) for k in k_vals]
    base    = [(a + b) / 2 for a, b in zip(base_a, base_b)]  # ~equal candidate counts

    ax.bar(x - width/2, p_a, width, label="Model A (1st settlement)", color=COLOR_A)
    ax.bar(x + width/2, p_b, width, label="Model B (2nd settlement)", color=COLOR_B)
    # Random baseline line
    for xi, bv in zip(x, base):
        ax.hlines(bv, xi - width, xi + width, colors="black",
                   linestyles=":", linewidth=1.4)
    _bar_with_value(ax, x - width/2, p_a, COLOR_A)
    _bar_with_value(ax, x + width/2, p_b, COLOR_B)
    ax.set_xticks(x)
    ax.set_xticklabels([f"Top-{k}" for k in k_vals])
    ax.set_ylabel("Precision@k")
    ax.set_title("How often is the winner's node ranked in top-k?")
    ax.set_ylim(0, max(max(p_a + p_b) * 1.20, max(base) * 1.5))
    # Add legend entry for baseline
    handles, labels = ax.get_legend_handles_labels()
    handles.append(Line2D([0], [0], color="black", linestyle=":", lw=1.4))
    labels.append("Random baseline (≈ k / |candidates|)")
    ax.legend(handles, labels, loc="upper left")

    # ── (2) Rank distribution (CDF) ──────────────────────────────────────
    ax = axes[0, 1]
    max_rank = int(max(df_res["model_a_winner_rank"].max(),
                       df_res["model_b_winner_rank"].max()))
    rs = np.arange(1, max_rank + 1)
    cdf_a = [(df_res["model_a_winner_rank"] <= r).mean() for r in rs]
    cdf_b = [(df_res["model_b_winner_rank"] <= r).mean() for r in rs]
    ax.plot(rs, cdf_a, marker="o", color=COLOR_A, label=f"Model A (mean rank = {df_res['model_a_winner_rank'].mean():.2f})")
    ax.plot(rs, cdf_b, marker="s", color=COLOR_B, label=f"Model B (mean rank = {df_res['model_b_winner_rank'].mean():.2f})")
    ax.axhline(0.5, color="#aaa", linestyle="--", linewidth=1)
    ax.set_xlabel("Rank threshold (winner's node ≤ rank)")
    ax.set_ylabel("Cumulative fraction of games")
    ax.set_title("CDF of winner-node rank (steeper = better)")
    ax.set_ylim(0, 1.02)
    ax.legend(loc="lower right")

    # ── (3) ROC curves (per-node) ────────────────────────────────────────
    ax = axes[1, 0]
    drew_any = False
    if df_nod is not None and {"model", "is_winner", "score"} <= set(df_nod.columns):
        for tag_, color, label in [("A", COLOR_A, "Model A"),
                                    ("B", COLOR_B, "Model B")]:
            sub = df_nod[df_nod["model"] == tag_]
            if sub.empty or sub["is_winner"].nunique() < 2:
                continue
            try:
                from sklearn.metrics import roc_curve, roc_auc_score
                fpr, tpr, _ = roc_curve(sub["is_winner"], sub["score"])
                auc = roc_auc_score(sub["is_winner"], sub["score"])
                ax.plot(fpr, tpr, color=color, lw=2,
                        label=f"{label}  (AUC = {auc:.3f})")
                drew_any = True
            except Exception as e:
                print(f"[warn] ROC for {label} failed: {e}")
    if drew_any:
        ax.plot([0, 1], [0, 1], color="#999", linestyle="--", lw=1)
        ax.set_xlabel("False positive rate")
        ax.set_ylabel("True positive rate")
        ax.set_title("ROC — separating winner's node from rest")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
        ax.legend(loc="lower right")
    else:
        ax.text(0.5, 0.5, "Per-node CSV not available\nor missing class variety",
                ha="center", va="center", transform=ax.transAxes,
                color="#888", fontstyle="italic")
        ax.set_axis_off()

    # ── (4) Score separation ─────────────────────────────────────────────
    ax = axes[1, 1]
    if df_nod is not None and {"model", "is_winner", "score"} <= set(df_nod.columns):
        positions = [1, 2, 4, 5]
        data, labels, colors = [], [], []
        for tag_, color in [("A", COLOR_A), ("B", COLOR_B)]:
            sub = df_nod[df_nod["model"] == tag_]
            if sub.empty:
                continue
            non_win = sub[sub["is_winner"] == 0]["score"].values
            win     = sub[sub["is_winner"] == 1]["score"].values
            data += [non_win, win]
            labels += [f"M{tag_}\nothers", f"M{tag_}\nwinner"]
            colors += ["#cfcfcf", color]
        if data:
            bp = ax.boxplot(data, positions=positions[:len(data)],
                            widths=0.7, patch_artist=True, showfliers=False)
            for patch, c in zip(bp["boxes"], colors):
                patch.set_facecolor(c); patch.set_alpha(0.7)
            for median in bp["medians"]:
                median.set_color("black")
            ax.set_xticks(positions[:len(data)])
            ax.set_xticklabels(labels[:len(data)])
            ax.set_ylabel("Model score (predicted win-prob)")
            ax.set_title("Score for winner's node vs other candidates")
        else:
            ax.set_axis_off()
    else:
        ax.text(0.5, 0.5, "Per-node CSV not available",
                ha="center", va="center", transform=ax.transAxes,
                color="#888", fontstyle="italic")
        ax.set_axis_off()

    fig.tight_layout()
    _save_or_show(fig, save_dir, f"{tag}__01_ranking", show)


# ════════════════════════════════════════════════════════════════════════════
# STAGE 2 — In-game evaluation plots
# ════════════════════════════════════════════════════════════════════════════
def plot_ingame(
    ml_csv: Path, control_csv: Optional[Path],
    tag: str,
    num_players: int = 4,
    save_dir: Optional[Path] = None, show: bool = True,
):
    df_ml = _read_csv_safe(ml_csv)
    if df_ml is None:
        print(f"[skip] no ingame_results_ml.csv for tag '{tag}'")
        return
    df_ctrl = _read_csv_safe(control_csv) if control_csv else None

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5))
    fig.suptitle(f"In-Game Evaluation — Model {tag}   "
                 f"(n = {len(df_ml)} games)",
                 fontsize=13.5, fontweight="bold", y=1.02)

    # ── (1) Win rate comparison with Wilson CIs ──────────────────────────
    ax = axes[0]
    labels, rates, errs, colors = [], [], [], []
    n_ml = len(df_ml)
    wr_ml = df_ml["focal_won"].mean()
    lo_ml, hi_ml = _wilson_ci(wr_ml, n_ml)
    labels.append("ML\n(A + B)")
    rates.append(wr_ml)
    errs.append([[wr_ml - lo_ml], [hi_ml - wr_ml]])
    colors.append(COLOR_BOTH)

    if df_ctrl is not None:
        n_c = len(df_ctrl)
        wr_c = df_ctrl["focal_won"].mean()
        lo_c, hi_c = _wilson_ci(wr_c, n_c)
        labels.append("Control\n(random openings)")
        rates.append(wr_c)
        errs.append([[wr_c - lo_c], [hi_c - wr_c]])
        colors.append(COLOR_CONTROL)

    x = np.arange(len(labels))
    for xi, r, e, c in zip(x, rates, errs, colors):
        ax.bar(xi, r, color=c, width=0.55, edgecolor="black", linewidth=0.6)
        ax.errorbar(xi, r, yerr=np.array(e), fmt="none",
                    ecolor="black", capsize=4, lw=1.2)
    for xi, r in zip(x, rates):
        ax.text(xi, r + 0.012, f"{r:.1%}", ha="center", va="bottom",
                 fontsize=10, fontweight="bold")
    ax.axhline(1.0 / num_players, color="black", linestyle=":", lw=1.2,
               label=f"Chance baseline (1/{num_players} = {1/num_players:.0%})")
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel("Focal-player win rate")
    ax.set_ylim(0, max(0.5, max(rates) * 1.35))
    ax.set_title("ML opening vs random opening (same opponents)")
    ax.legend(loc="upper right")

    # Annotate with Fisher p-value if scipy is available
    if df_ctrl is not None:
        try:
            from scipy.stats import fisher_exact
            ml_w, c_w = df_ml["focal_won"].sum(), df_ctrl["focal_won"].sum()
            _, p = fisher_exact([[ml_w, n_ml - ml_w],
                                  [c_w,  len(df_ctrl) - c_w]])
            sig = " (p < 0.05)" if p < 0.05 else " (n.s.)"
            # Place annotation between the two bars, below the legend
            ax.text(0.5, 0.80, f"Fisher exact p = {p:.4f}{sig}",
                    ha="center", va="top", transform=ax.transAxes,
                    fontsize=10,
                    bbox=dict(boxstyle="round,pad=0.3",
                              facecolor="white", edgecolor="#999"))
        except ImportError:
            pass

    # ── (2) Victory point distribution ───────────────────────────────────
    ax = axes[1]
    if "focal_vp" in df_ml.columns:
        bins = np.arange(0, max(df_ml["focal_vp"].max() + 2,
                                 (df_ctrl["focal_vp"].max() + 2) if df_ctrl is not None else 0))
        ax.hist(df_ml["focal_vp"], bins=bins, alpha=0.65, color=COLOR_BOTH,
                label=f"ML  (mean = {df_ml['focal_vp'].mean():.2f})",
                edgecolor="black", linewidth=0.5)
        if df_ctrl is not None and "focal_vp" in df_ctrl.columns:
            ax.hist(df_ctrl["focal_vp"], bins=bins, alpha=0.55,
                    color=COLOR_CONTROL,
                    label=f"Control  (mean = {df_ctrl['focal_vp'].mean():.2f})",
                    edgecolor="black", linewidth=0.5)
        ax.axvline(10, color="green", linestyle="--", lw=1.2,
                   label="Win threshold (10 VP)")
        ax.set_xlabel("Final victory points")
        ax.set_ylabel("Game count")
        ax.set_title("VP distribution — focal player")
        ax.legend(loc="upper left")
    else:
        ax.set_axis_off()

    fig.tight_layout()
    _save_or_show(fig, save_dir, f"{tag}__02_ingame", show)


# ════════════════════════════════════════════════════════════════════════════
# STAGE 3 — Tiered ablation plots
# ════════════════════════════════════════════════════════════════════════════
def plot_tiered(
    stats_csv: Path,
    tag: str,
    save_dir: Optional[Path] = None, show: bool = True,
):
    """Cross-tier win rate by arm + marginal-lift plot."""
    df = _read_csv_safe(stats_csv)
    if df is None or df.empty:
        print(f"[skip] no tiered_all_tiers_stats.csv for tag '{tag}'")
        return

    arms_present  = [a for a in ["BOTH", "A_ONLY", "B_ONLY", "CONTROL"]
                     if a in df["arm"].unique()]
    tiers_present = list(df["tier_bot"].unique())

    if not arms_present or not tiers_present:
        print("[skip] tiered CSV has no recognised arms / tiers")
        return

    # Order tiers by an estimated weakness (CONTROL win rate descending
    # ≈ baseline easier with random opening when opponents are weak)
    ordering = {b: df[(df["tier_bot"] == b) & (df["arm"] == "CONTROL")]
                ["win_rate"].mean() for b in tiers_present}
    tiers_present.sort(key=lambda b: -ordering.get(b, 0.25))

    pretty = [TIER_PRETTY.get(b, b) for b in tiers_present]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.5))
    fig.suptitle(f"Tiered Ablation — Model {tag}   "
                 f"(arms × opponent strength)",
                 fontsize=13.5, fontweight="bold", y=1.02)

    # ── (1) Grouped bars: win rate per arm per tier ──────────────────────
    ax = axes[0]
    width = 0.8 / len(arms_present)
    x = np.arange(len(tiers_present))

    for ai, arm in enumerate(arms_present):
        sub  = df[df["arm"] == arm].set_index("tier_bot").reindex(tiers_present)
        wr   = sub["win_rate"].values
        ci_l = sub["ci_low"].values
        ci_h = sub["ci_high"].values
        offset = (ai - (len(arms_present) - 1) / 2) * width
        bars = ax.bar(x + offset, wr, width=width * 0.95,
                       color=ARM_COLORS.get(arm, "#888"),
                       label=arm, edgecolor="black", linewidth=0.4)
        # Asymmetric errorbars from Wilson CI
        yerr = np.vstack([wr - ci_l, ci_h - wr])
        ax.errorbar(x + offset, wr, yerr=yerr, fmt="none",
                     ecolor="black", capsize=2.5, lw=0.8)

    ax.axhline(0.25, color="black", linestyle=":", lw=1.2,
               label="Chance (25%)")
    ax.set_xticks(x); ax.set_xticklabels(pretty, rotation=20, ha="right")
    ax.set_ylabel("Focal-player win rate")
    ax.set_title("Win rate by ablation arm across opponent tiers\n(weakest → strongest)")
    ax.set_ylim(0, max(0.55, df["win_rate"].max() * 1.18))
    ax.legend(loc="upper right", ncol=2)

    # ── (2) Marginal lift over CONTROL ───────────────────────────────────
    ax = axes[1]
    # Each non-control arm: lift = arm.win_rate − CONTROL.win_rate at same tier
    if "CONTROL" in arms_present:
        ctrl_by_tier = df[df["arm"] == "CONTROL"].set_index("tier_bot")["win_rate"]
        for arm in [a for a in ["A_ONLY", "B_ONLY", "BOTH"] if a in arms_present]:
            sub = df[df["arm"] == arm].set_index("tier_bot").reindex(tiers_present)
            lifts = (sub["win_rate"] - ctrl_by_tier.reindex(tiers_present)) * 100
            ax.plot(range(len(tiers_present)), lifts.values,
                    marker="o", lw=2,
                    color=ARM_COLORS[arm], label=arm)
        ax.axhline(0, color="black", lw=1)
        ax.set_xticks(range(len(tiers_present)))
        ax.set_xticklabels(pretty, rotation=20, ha="right")
        ax.set_ylabel("Win-rate lift over CONTROL  (pp)")
        ax.set_title("Marginal contribution of each model by opponent strength")
        ax.legend(loc="best")
        # Annotate the BOTH curve points
        if "BOTH" in arms_present:
            sub = df[df["arm"] == "BOTH"].set_index("tier_bot").reindex(tiers_present)
            lifts = (sub["win_rate"] - ctrl_by_tier.reindex(tiers_present)) * 100
            for i, v in enumerate(lifts.values):
                ax.text(i, v + 0.5, f"{v:+.1f}", ha="center", va="bottom",
                        fontsize=8.5, color=ARM_COLORS["BOTH"])
    else:
        ax.text(0.5, 0.5, "No CONTROL arm present — can't compute lift",
                ha="center", va="center", transform=ax.transAxes,
                color="#888", fontstyle="italic")
        ax.set_axis_off()

    fig.tight_layout()
    _save_or_show(fig, save_dir, f"{tag}__03_tiered", show)


# ════════════════════════════════════════════════════════════════════════════
# STAGE 4 — Head-to-head vs AlphaBeta plots
# ════════════════════════════════════════════════════════════════════════════
def plot_headtohead(
    h2h_csv: Path,
    tag: str,
    save_dir: Optional[Path] = None, show: bool = True,
):
    df = _read_csv_safe(h2h_csv)
    if df is None or df.empty:
        print(f"[skip] no headtohead_results.csv for tag '{tag}'")
        return

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5))
    fig.suptitle(f"Head-to-Head: ML vs 3× AlphaBeta — Model {tag}   "
                 f"(n = {len(df)} games)",
                 fontsize=13.5, fontweight="bold", y=1.02)

    # ── (1) Per-seat win rate ────────────────────────────────────────────
    ax = axes[0]
    seats = sorted(df["ml_seat"].unique())
    rates, errs = [], []
    for s in seats:
        sub = df[df["ml_seat"] == s]
        wins, n = int(sub["ml_won"].sum()), len(sub)
        wr = wins / n if n else 0
        lo, hi = _wilson_ci(wr, n)
        rates.append(wr)
        errs.append([wr - lo, hi - wr])
    errs_arr = np.array(errs).T

    x = np.arange(len(seats))
    ax.bar(x, rates, color=COLOR_ML, edgecolor="black", linewidth=0.6, width=0.6,
           label="ML player")
    ax.errorbar(x, rates, yerr=errs_arr, fmt="none",
                ecolor="black", capsize=4, lw=1.2)
    for xi, r in zip(x, rates):
        ax.text(xi, r + 0.012, f"{r:.0%}", ha="center", va="bottom",
                fontsize=10, fontweight="bold")
    ax.axhline(0.25, color="black", linestyle=":", lw=1.2,
               label="Chance (25%)")
    overall_wr = df["ml_won"].mean()
    lo, hi = _wilson_ci(overall_wr, len(df))
    ax.axhline(overall_wr, color=COLOR_ML, linestyle="--", lw=1.5,
               label=f"Overall = {overall_wr:.1%}  [CI {lo:.1%}–{hi:.1%}]")
    ax.set_xticks(x); ax.set_xticklabels([f"Seat {s}" for s in seats])
    ax.set_ylabel("Win rate")
    ax.set_ylim(0, max(0.5, max(rates) * 1.3 if rates else 0.5))
    ax.set_title("ML win rate by seat\n(rotation controls for turn-order effects)")
    ax.legend(loc="upper right")

    # ── (2) VP differential histogram ────────────────────────────────────
    ax = axes[1]
    if "vp_diff" in df.columns:
        # Use ACTUAL VP differential if available (more accurate)
        diff_col = "vp_diff"
        # Build histogram bins covering the data symmetrically around 0
        m = max(abs(df[diff_col].min()), abs(df[diff_col].max())) + 1
        bins = np.arange(-m - 0.5, m + 1.5, 1)
        wins  = df[df["ml_won"] == 1][diff_col]
        loses = df[df["ml_won"] == 0][diff_col]
        ax.hist(loses, bins=bins, alpha=0.65, color=COLOR_OPP,
                label=f"ML lost ({len(loses)})", edgecolor="black", linewidth=0.5)
        ax.hist(wins,  bins=bins, alpha=0.85, color=COLOR_ML,
                label=f"ML won ({len(wins)})",  edgecolor="black", linewidth=0.5)
        ax.axvline(0, color="black", lw=1)
        mean_diff = df[diff_col].mean()
        ax.axvline(mean_diff, color="green", linestyle="--", lw=1.4,
                   label=f"Mean diff = {mean_diff:+.2f}")
        ax.set_xlabel("ML VP  −  best opponent VP")
        ax.set_ylabel("Game count")
        ax.set_title("VP differential vs strongest opponent\n(positive = ML ahead)")
        ax.legend(loc="upper right")
    else:
        ax.set_axis_off()

    fig.tight_layout()
    _save_or_show(fig, save_dir, f"{tag}__04_headtohead", show)


# ════════════════════════════════════════════════════════════════════════════
# Public entry point
# ════════════════════════════════════════════════════════════════════════════
def plot_all_validations(
    validation_dir: str | Path,
    model_tag: Optional[str] = None,
    save_dir: Optional[str | Path] = None,
    show: bool = True,
    num_players: int = 4,
) -> Dict[str, Path]:
    """
    Generate every available efficacy plot for a single model run.

    Parameters
    ----------
    validation_dir : str | Path
        Directory where the validation CSVs live (matches the `output_dir`
        you passed to run_all_validations).
    model_tag : str | None
        Prefix used by run_all_validations (e.g. "xgb_run01"). If None,
        auto-detected from the manifest.
    save_dir : str | Path | None
        Where to save PNGs. If None, plots are only shown (when show=True).
    show : bool
        Display figures inline (true in Jupyter).
    num_players : int
        Used for chance-baseline lines. Should match what you trained on.

    Returns
    -------
    dict mapping stage name → the CSV path that drove that stage's plot.
    """
    validation_dir = Path(validation_dir)
    if not validation_dir.exists():
        raise FileNotFoundError(f"{validation_dir} does not exist")
    save_dir = Path(save_dir) if save_dir else None

    if model_tag is None:
        model_tag = _detect_tag(validation_dir)
        if model_tag is None:
            raise FileNotFoundError(
                f"Could not auto-detect a model_tag in {validation_dir}. "
                "Pass `model_tag=` explicitly."
            )
        print(f"[info] auto-detected model_tag = '{model_tag}'")

    print(f"\nGenerating efficacy plots for tag '{model_tag}'")
    print(f"  Source dir : {validation_dir}")
    print(f"  Save dir   : {save_dir or '(not saved)'}\n")

    # Expected CSV layout — matches catan_validation.py's writers
    paths = {
        "ranking_results":  validation_dir / f"{model_tag}__ranking_results.csv",
        "ranking_nodes":    validation_dir / f"{model_tag}__ranking_per_node_scores.csv",
        "ingame_ml":        validation_dir / f"{model_tag}__ingame_results_ml.csv",
        "ingame_control":   validation_dir / f"{model_tag}__ingame_results_control.csv",
        "tiered_stats":     validation_dir / f"{model_tag}__tiered" /
                            f"{model_tag}__tiered_all_tiers_stats.csv",
        "headtohead":       validation_dir / f"{model_tag}__headtohead_results.csv",
    }
    # Fallback: tiered_stats was originally written one level shallower
    if not paths["tiered_stats"].exists():
        alt = validation_dir / f"{model_tag}__tiered_all_tiers_stats.csv"
        if alt.exists():
            paths["tiered_stats"] = alt

    # ── Run each plot ────────────────────────────────────────────────────
    print("── Stage 1: Ranking ───────────────────────────────────────")
    plot_ranking(paths["ranking_results"], paths["ranking_nodes"],
                 tag=model_tag, save_dir=save_dir, show=show)

    print("\n── Stage 2: In-game ────────────────────────────────────────")
    plot_ingame(paths["ingame_ml"],
                paths["ingame_control"] if paths["ingame_control"].exists() else None,
                tag=model_tag, num_players=num_players,
                save_dir=save_dir, show=show)

    print("\n── Stage 3: Tiered ablation ────────────────────────────────")
    plot_tiered(paths["tiered_stats"], tag=model_tag,
                save_dir=save_dir, show=show)

    print("\n── Stage 4: Head-to-head ───────────────────────────────────")
    plot_headtohead(paths["headtohead"], tag=model_tag,
                    save_dir=save_dir, show=show)

    if save_dir:
        print(f"\nAll figures saved to {save_dir}/")
    return paths


# ════════════════════════════════════════════════════════════════════════════
# CLI fallback
# ════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="Plot Catan validation CSVs.")
    p.add_argument("validation_dir")
    p.add_argument("--tag",        default=None)
    p.add_argument("--save-dir",   default=None)
    p.add_argument("--no-show",    action="store_true")
    p.add_argument("--players",    type=int, default=4)
    args = p.parse_args()
    plot_all_validations(
        validation_dir = args.validation_dir,
        model_tag      = args.tag,
        save_dir       = args.save_dir,
        show           = not args.no_show,
        num_players    = args.players,
    )
