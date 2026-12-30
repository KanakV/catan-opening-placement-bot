"""
catan_keep_validation.py
========================
Validates claims from Peter Keep's PDF "Settlers of Catan Analysis" (2010)
against your parsed game corpus.

Eight metrics, all restricted to WINNER rows (matching the paper's methodology):
  1. Primary Resources   (normalised per hex)
  2. Secondary Resources (normalised per hex)
  3. Starting Empty Resources (fraction of winner games)
  4. Primary Numbers     (normalised per chit)
  5. Secondary Numbers   (normalised per chit)
  6. Absolute Resource Choice Tracker (First 2 Placements)
  7. City Upgrade Placement Tracker (Absolute Counts)
  8. Average Cities Per Hex (Normalised Importance)

Public entry points
-------------------
- run_keep_validation(input_dir, results_dir=..., make_plot=True)
      Heavy: parses every JSON in input_dir, saves the two CSVs and the
      combined PNG, returns (df_resources, df_numbers, raw_counts).

- plot_keep_validation(df_resources, df_numbers, save_path=...)
      Light: re-renders the figure from already-computed CSVs (or in-memory
      DataFrames) without re-parsing.

Usage in main_comb.ipynb
------------------------
    from catan_keep_validation import run_keep_validation

    df_res, df_num, raw = run_keep_validation(
        input_dir   = INPUT_DIR,
        results_dir = RESULTS_DIR,
    )
"""

from __future__ import annotations

import json
import sys
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

warnings.filterwarnings("ignore")


# ════════════════════════════════════════════════════════════════════════════
# Constants
# ════════════════════════════════════════════════════════════════════════════
RES_RENAME = {
    "Lumber": "Wood",
    "Wool":   "Sheep",
    "Grain":  "Wheat",
    "Brick":  "Brick",
    "Ore":    "Ore",
}
RESOURCES = ["Wood", "Sheep", "Wheat", "Brick", "Ore"]

# Standard 4-player Catan: 18 resource hexes
HEX_COUNTS  = {"Wood": 4, "Sheep": 4, "Wheat": 4, "Brick": 3, "Ore": 3}
# Standard chits: 2 each for 3–6 and 8–11, 1 each for 2 and 12
CHIT_COUNTS = {2: 1, 3: 2, 4: 2, 5: 2, 6: 2, 8: 2, 9: 2, 10: 2, 11: 2, 12: 1}
NUMBERS     = [2, 3, 4, 5, 6, 8, 9, 10, 11, 12]

# Reference values from Keep (2010)
PDF_PRIMARY_RES   = {"Wood": 0.2950, "Sheep": 0.3100, "Wheat": 0.3675,
                     "Brick": 0.3233, "Ore": 0.3233}
PDF_SECONDARY_RES = {"Wood": 0.3100, "Sheep": 0.2275, "Wheat": 0.3525,
                     "Brick": 0.2467, "Ore": 0.3433}
PDF_START_EMPTY   = {"Wood": 0.03, "Sheep": 0.17, "Wheat": 0.07,
                     "Brick": 0.27, "Ore": 0.17}
PDF_PRIMARY_NUM   = {2: 0.09, 3: 0.265, 4: 0.355, 5: 0.395, 6: 0.41,
                     8: 0.425, 9: 0.425, 10: 0.395, 11: 0.175, 12: 0.09}
PDF_SECONDARY_NUM = {2: 0.41, 3: 0.29, 4: 0.31, 5: 0.32, 6: 0.28,
                     8: 0.32, 9: 0.38, 10: 0.38, 11: 0.25, 12: 0.29}

# Plot palette
_CATAN_TAN  = "#C8902A"
_CATAN_BLUE = "#2C5F8A"
_PAPER_GRAY = "#888888"


# ════════════════════════════════════════════════════════════════════════════
# Lazy parser imports — keeps the module importable without the deps,
# and lets the user override search paths via sys.path.insert before calling.
# ════════════════════════════════════════════════════════════════════════════
def _import_parser_engine():
    try:
        from core.catan_parser import CatanParser
        from core.catan_engine  import GameEngine
        return CatanParser, GameEngine
    except ImportError as e:
        raise ImportError(
            "catan_keep_validation needs `catan_parser` and `catan_engine` "
            "on sys.path. From your notebook, importing once before "
            "calling run_keep_validation() is enough."
        ) from e


# ════════════════════════════════════════════════════════════════════════════
# Single-game extraction
# ════════════════════════════════════════════════════════════════════════════
def _node_resources(board, nid):
    """Resources at a node (Desert hexes excluded, names normalised)."""
    node = board.nodes[nid]
    return [
        RES_RENAME[board.hexes[hid].resource]
        for hid in node.hex_ids
        if board.hexes[hid].resource != "Desert"
    ]


def _node_numbers(board, nid):
    """Chit numbers at a node (Desert / unnumbered hexes excluded)."""
    node = board.nodes[nid]
    return [
        board.hexes[hid].number
        for hid in node.hex_ids
        if board.hexes[hid].resource != "Desert"
           and board.hexes[hid].number > 0
    ]


def _extract_from_game(data, CatanParser, GameEngine) -> Optional[dict]:
    """
    Return a per-game dict of winner-only counts, or None if the game
    should be skipped (bot game, no winner, fewer than 2 placements).
    """
    # Skip bot games
    if data.get("data", {}).get("eventHistory", {}).get("botUserNames", []):
        return None

    parser = CatanParser(debug=False)
    board  = parser.parse(data)
    engine = GameEngine(board)

    for event in data["data"]["eventHistory"]["events"]:
        engine.apply_event(event)

    winner_pid = board.winning_player
    if winner_pid is None:
        return None

    winner_placements = [(i, nid)
                         for i, (pid, nid) in enumerate(board.placement_log)
                         if pid == winner_pid]
    if len(winner_placements) < 2:
        return None

    out = {
        "primary_res":   defaultdict(int),
        "secondary_res": defaultdict(int),
        "primary_num":   defaultdict(int),
        "secondary_num": defaultdict(int),
        "city_res":      defaultdict(int),
        "start_empty":   defaultdict(int),
    }

    # Primary settlements: the winner's own 1st and 2nd placements
    primary_nodes = [nid for _, nid in winner_placements[:2]]
    primary_res_set = set()
    for nid in primary_nodes:
        for res in _node_resources(board, nid):
            out["primary_res"][res] += 1
            primary_res_set.add(res)
        for num in _node_numbers(board, nid):
            out["primary_num"][num] += 1

    # Starting empty resources: ones the winner didn't touch in their first 2
    for res in RESOURCES:
        if res not in primary_res_set:
            out["start_empty"][res] += 1

    # Secondary settlements: all winner placements from index 2 onward
    secondary_nodes = [nid for _, nid in winner_placements[2:]]
    for nid in secondary_nodes:
        for res in _node_resources(board, nid):
            out["secondary_res"][res] += 1
        for num in _node_numbers(board, nid):
            out["secondary_num"][num] += 1

    # Winner's final cities (independent of placement_log)
    winner_cities = [nid for nid, node in board.nodes.items()
                     if node.owner == winner_pid and node.structure == "city"]
    for nid in winner_cities:
        for res in _node_resources(board, nid):
            out["city_res"][res] += 1

    return out


# ════════════════════════════════════════════════════════════════════════════
# Main entry point
# ════════════════════════════════════════════════════════════════════════════
def run_keep_validation(
    input_dir,
    results_dir = None,
    make_plot: bool = True,
    verbose: bool = True,
    plot_filename: str = "catan_validation.png",
    res_csv_filename: str = "catan_resource_metrics.csv",
    num_csv_filename: str = "catan_number_metrics.csv",
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict]:
    """
    Parse every .json file in `input_dir`, accumulate winner-only counts,
    compute the eight metrics, save two CSVs (and optionally the comparison
    figure), and return everything.

    Parameters
    ----------
    input_dir : str | Path
        Folder of game JSON files (your data_clean / test_many path).
    results_dir : str | Path | None
        Where to write CSVs and the PNG. Defaults to cwd.
    make_plot : bool
        Generate and save the multi-panel comparison figure.
    verbose : bool
        Print per-batch progress and final tables.

    Returns
    -------
    df_resources : DataFrame  (one row per resource)
    df_numbers   : DataFrame  (one row per chit number)
    raw          : dict with the raw count + normalised dicts, useful for
                   downstream analyses without re-parsing.
    """
    input_dir   = Path(input_dir)
    results_dir = Path(results_dir) if results_dir is not None else Path.cwd()
    results_dir.mkdir(parents=True, exist_ok=True)

    CatanParser, GameEngine = _import_parser_engine()

    primary_res_counts   = defaultdict(int)
    secondary_res_counts = defaultdict(int)
    start_empty_counts   = defaultdict(int)
    primary_num_counts   = defaultdict(int)
    secondary_num_counts = defaultdict(int)
    city_res_counts      = defaultdict(int)
    total_games = 0
    skip_count  = 0

    json_files = sorted(input_dir.glob("*.json"))
    if verbose:
        print(f"Processing {len(json_files)} games from {input_dir} …")

    for idx, jf in enumerate(json_files):
        try:
            with open(jf, "r", encoding="utf-8") as f:
                data = json.load(f)
            game = _extract_from_game(data, CatanParser, GameEngine)
        except Exception:
            game = None

        if game is None:
            skip_count += 1
        else:
            total_games += 1
            for k, target in [("primary_res",   primary_res_counts),
                              ("secondary_res", secondary_res_counts),
                              ("start_empty",   start_empty_counts),
                              ("primary_num",   primary_num_counts),
                              ("secondary_num", secondary_num_counts),
                              ("city_res",      city_res_counts)]:
                for key, val in game[k].items():
                    target[key] += val

        if verbose and ((idx + 1) % 200 == 0 or idx == len(json_files) - 1):
            print(f"  [{idx+1:>5}/{len(json_files)}]  "
                  f"valid={total_games}  skip={skip_count}")

    if verbose:
        print(f"\nDone. Total valid games: {total_games}  |  "
              f"Skipped: {skip_count}")

    if total_games == 0:
        raise RuntimeError(
            f"No valid games found in {input_dir}. "
            f"Skipped {skip_count} files — check that they contain non-bot "
            "games with a winner and ≥2 placements."
        )

    # ── Normalisation ────────────────────────────────────────────────────────
    primary_norm   = {r: primary_res_counts[r]   / (total_games * HEX_COUNTS[r])
                      for r in RESOURCES}
    secondary_norm = {r: secondary_res_counts[r] / (total_games * HEX_COUNTS[r])
                      for r in RESOURCES}
    start_empty_frac = {r: start_empty_counts[r] / total_games
                        for r in RESOURCES}
    city_norm      = {r: city_res_counts[r]      / (total_games * HEX_COUNTS[r])
                      for r in RESOURCES}
    primary_num_norm   = {n: primary_num_counts.get(n, 0)
                              / (total_games * CHIT_COUNTS[n])
                          for n in NUMBERS}
    secondary_num_norm = {n: secondary_num_counts.get(n, 0)
                              / (total_games * CHIT_COUNTS[n])
                          for n in NUMBERS}

    # ── Build the two output DataFrames ──────────────────────────────────────
    df_resources = pd.DataFrame({
        "Resource":                    RESOURCES,
        "Primary_Norm":                [primary_norm[r]      for r in RESOURCES],
        "Secondary_Norm":              [secondary_norm[r]    for r in RESOURCES],
        "Start_Empty_Frac":            [start_empty_frac[r]  for r in RESOURCES],
        "First_2_Settlements_Counts":  [primary_res_counts[r] for r in RESOURCES],
        "City_Upgrades_Counts":        [city_res_counts[r]   for r in RESOURCES],
        "City_Norm":                   [city_norm[r]         for r in RESOURCES],
        "PDF_Primary_Norm":            [PDF_PRIMARY_RES[r]   for r in RESOURCES],
        "PDF_Secondary_Norm":          [PDF_SECONDARY_RES[r] for r in RESOURCES],
        "PDF_Start_Empty_Frac":        [PDF_START_EMPTY[r]   for r in RESOURCES],
    })
    df_numbers = pd.DataFrame({
        "Number":             NUMBERS,
        "Primary_Num_Norm":   [primary_num_norm[n]   for n in NUMBERS],
        "Secondary_Num_Norm": [secondary_num_norm[n] for n in NUMBERS],
        "PDF_Primary_Num":    [PDF_PRIMARY_NUM[n]    for n in NUMBERS],
        "PDF_Secondary_Num":  [PDF_SECONDARY_NUM[n]  for n in NUMBERS],
    })

    res_path = results_dir / res_csv_filename
    num_path = results_dir / num_csv_filename
    df_resources.to_csv(res_path, index=False)
    df_numbers.to_csv(num_path, index=False)
    if verbose:
        print(f"\nData saved:\n  → {res_path}\n  → {num_path}")

    raw = {
        "total_games":          total_games,
        "skipped":              skip_count,
        "primary_res_counts":   dict(primary_res_counts),
        "secondary_res_counts": dict(secondary_res_counts),
        "start_empty_counts":   dict(start_empty_counts),
        "primary_num_counts":   dict(primary_num_counts),
        "secondary_num_counts": dict(secondary_num_counts),
        "city_res_counts":      dict(city_res_counts),
        "primary_norm":         primary_norm,
        "secondary_norm":       secondary_norm,
        "start_empty_frac":     start_empty_frac,
        "city_norm":            city_norm,
        "primary_num_norm":     primary_num_norm,
        "secondary_num_norm":   secondary_num_norm,
    }

    if verbose:
        _print_comparison_tables(raw)

    if make_plot:
        plot_path = results_dir / plot_filename
        plot_keep_validation(df_resources, df_numbers, save_path=plot_path)
        if verbose:
            print(f"\nPlot saved → {plot_path}")

    return df_resources, df_numbers, raw


# ════════════════════════════════════════════════════════════════════════════
# Table printing
# ════════════════════════════════════════════════════════════════════════════
def _print_table(label, computed, pdf_ref=None, keys=None, is_int=False):
    keys = keys or list(computed.keys())
    print(f"\n{'─' * 60}")
    print(f"  {label}")
    print(f"{'─' * 60}")
    if pdf_ref:
        print(f"  {'Key':<10}  {'Computed':>10}  {'PDF (2010)':>12}  {'Δ':>8}")
        for k in keys:
            c = computed.get(k, 0)
            p = pdf_ref.get(k)
            delta = f"{c - p:+.4f}" if p is not None else "  n/a"
            p_str = f"{p:>12.4f}" if p is not None else f"{'':>12}"
            print(f"  {str(k):<10}  {c:>10.4f}  {p_str}  {delta:>8}")
    else:
        print(f"  {'Key':<10}  {'Computed':>10}")
        for k in keys:
            fmt = ">10d" if is_int else ">10.4f"
            print(f"  {str(k):<10}  {computed[k]:{fmt}}")


def _print_comparison_tables(raw):
    _print_table("1. Primary Resources Importance (normalised per hex)",
                 raw["primary_norm"],   PDF_PRIMARY_RES,   RESOURCES)
    _print_table("2. Secondary Resources Importance (normalised per hex)",
                 raw["secondary_norm"], PDF_SECONDARY_RES, RESOURCES)
    _print_table("3. Starting Empty Resources (fraction of games)",
                 raw["start_empty_frac"], PDF_START_EMPTY, RESOURCES)
    _print_table("4. Primary Numbers (normalised per chit)",
                 raw["primary_num_norm"], PDF_PRIMARY_NUM, keys=NUMBERS)
    _print_table("5. Secondary Numbers (normalised per chit)",
                 raw["secondary_num_norm"], PDF_SECONDARY_NUM, keys=NUMBERS)


# ════════════════════════════════════════════════════════════════════════════
# Plot
# ════════════════════════════════════════════════════════════════════════════
def plot_keep_validation(
    df_resources: pd.DataFrame,
    df_numbers:   pd.DataFrame,
    save_path = None,
    show: bool = True,
):
    """
    Render the 8-panel comparison figure from the two DataFrames produced by
    run_keep_validation (or loaded from the saved CSVs).
    """
    # Re-derive the dicts the plotting code expects
    primary_norm   = dict(zip(df_resources["Resource"], df_resources["Primary_Norm"]))
    secondary_norm = dict(zip(df_resources["Resource"], df_resources["Secondary_Norm"]))
    start_empty    = dict(zip(df_resources["Resource"], df_resources["Start_Empty_Frac"]))
    primary_counts = dict(zip(df_resources["Resource"], df_resources["First_2_Settlements_Counts"]))
    city_counts    = dict(zip(df_resources["Resource"], df_resources["City_Upgrades_Counts"]))
    city_norm      = dict(zip(df_resources["Resource"], df_resources["City_Norm"]))

    primary_num   = dict(zip(df_numbers["Number"], df_numbers["Primary_Num_Norm"]))
    secondary_num = dict(zip(df_numbers["Number"], df_numbers["Secondary_Num_Norm"]))

    fig = plt.figure(figsize=(18, 15))
    fig.suptitle("Catan Analysis — Computed vs PDF (Keep 2010)",
                 fontsize=15, fontweight="bold", y=0.99)
    gs = gridspec.GridSpec(3, 2, figure=fig, hspace=0.5, wspace=0.35)

    def _res_bar(ax, computed, pdf_ref, title, ylabel="Value per hex"):
        x = np.arange(len(RESOURCES))
        w = 0.35
        c_v = [computed[r]       for r in RESOURCES]
        p_v = [pdf_ref.get(r, 0) for r in RESOURCES]
        ax.bar(x - w/2, c_v, w, label="Computed (our data)",
               color=_CATAN_TAN, edgecolor="black")
        ax.bar(x + w/2, p_v, w, label="PDF (Keep 2010)",
               color=_CATAN_BLUE, edgecolor="black", alpha=0.7)
        for i, (cv, pv) in enumerate(zip(c_v, p_v)):
            ax.text(i - w/2, cv + 0.003, f"{cv:.3f}", ha="center", fontsize=7)
            ax.text(i + w/2, pv + 0.003, f"{pv:.3f}", ha="center",
                    fontsize=7, color=_PAPER_GRAY)
        ax.set_xticks(x); ax.set_xticklabels(RESOURCES)
        ax.set_title(title, fontweight="bold"); ax.set_ylabel(ylabel)
        ax.legend(fontsize=8)
        ax.set_ylim(0, max(max(c_v), max(p_v)) * 1.25)

    # (1) Primary resources
    ax1 = fig.add_subplot(gs[0, 0])
    _res_bar(ax1, primary_norm,   PDF_PRIMARY_RES,   "1. Primary Resources (per hex)")

    # (2) Secondary resources
    ax2 = fig.add_subplot(gs[0, 1])
    _res_bar(ax2, secondary_norm, PDF_SECONDARY_RES, "2. Secondary Resources (per hex)")

    # (3) Starting empty
    ax3 = fig.add_subplot(gs[1, 0])
    x = np.arange(len(RESOURCES)); w = 0.35
    c_v = [start_empty[r]      for r in RESOURCES]
    p_v = [PDF_START_EMPTY[r]  for r in RESOURCES]
    ax3.bar(x - w/2, c_v, w, label="Computed",
            color=_CATAN_TAN, edgecolor="black")
    ax3.bar(x + w/2, p_v, w, label="PDF",
            color=_CATAN_BLUE, edgecolor="black", alpha=0.7)
    for i, (cv, pv) in enumerate(zip(c_v, p_v)):
        ax3.text(i - w/2, cv + 0.003, f"{cv:.3f}", ha="center", fontsize=7)
        ax3.text(i + w/2, pv + 0.003, f"{pv:.3f}", ha="center",
                 fontsize=7, color=_PAPER_GRAY)
    ax3.set_xticks(x); ax3.set_xticklabels(RESOURCES)
    ax3.set_title("3. Starting Empty Resources (fraction of games)",
                  fontweight="bold")
    ax3.set_ylabel("Fraction"); ax3.legend(fontsize=8)
    ax3.set_ylim(0, max(max(c_v), max(p_v)) * 1.35)

    # (4) Primary numbers
    ax4 = fig.add_subplot(gs[1, 1])
    xn = np.arange(len(NUMBERS)); wn = 0.35
    c_v = [primary_num[n]      for n in NUMBERS]
    p_v = [PDF_PRIMARY_NUM[n]  for n in NUMBERS]
    ax4.bar(xn - wn/2, c_v, wn, label="Computed",
            color=_CATAN_TAN, edgecolor="black")
    ax4.bar(xn + wn/2, p_v, wn, label="PDF (Keep 2010)",
            color=_CATAN_BLUE, edgecolor="black", alpha=0.7)
    for i, (cv, pv) in enumerate(zip(c_v, p_v)):
        ax4.text(i - wn/2, cv + 0.005, f"{cv:.2f}", ha="center", fontsize=7)
        ax4.text(i + wn/2, pv + 0.005, f"{pv:.2f}", ha="center",
                 fontsize=7, color=_PAPER_GRAY)
    ax4.set_xticks(xn); ax4.set_xticklabels(NUMBERS)
    ax4.set_title("4. Primary Numbers (per chit)", fontweight="bold")
    ax4.set_ylabel("Avg settlements per chit")
    ax4.legend(fontsize=8)
    ax4.set_ylim(0, max(max(c_v), max(p_v)) * 1.25)

    # (5) Secondary numbers
    ax5 = fig.add_subplot(gs[2, 0])
    c_v = [secondary_num[n]      for n in NUMBERS]
    p_v = [PDF_SECONDARY_NUM[n]  for n in NUMBERS]
    ax5.bar(xn - wn/2, c_v, wn, label="Computed",
            color=_CATAN_TAN, edgecolor="black")
    ax5.bar(xn + wn/2, p_v, wn, label="PDF (Keep 2010)",
            color=_CATAN_BLUE, edgecolor="black", alpha=0.7)
    for i, (cv, pv) in enumerate(zip(c_v, p_v)):
        ax5.text(i - wn/2, cv + 0.005, f"{cv:.2f}", ha="center", fontsize=7)
        ax5.text(i + wn/2, pv + 0.005, f"{pv:.2f}", ha="center",
                 fontsize=7, color=_PAPER_GRAY)
    ax5.set_xticks(xn); ax5.set_xticklabels(NUMBERS)
    ax5.set_title("5. Secondary Numbers (per chit)", fontweight="bold")
    ax5.set_ylabel("Avg settlements per chit")
    ax5.legend(fontsize=8)
    ax5.set_ylim(0, max(max(c_v), max(p_v)) * 1.25)

    # Rankings table
    ax6 = fig.add_subplot(gs[2, 1])
    ax6.axis("off")
    rank_data = [
        ["Metric",        "Our ranking (↑ = better)",
                          "PDF ranking (↑ = better)"],
        ["Primary Res",   " > ".join(sorted(RESOURCES,
                                            key=lambda r: -primary_norm[r])),
                          "Wheat > Ore=Brick > Sheep > Wood"],
        ["Secondary Res", " > ".join(sorted(RESOURCES,
                                            key=lambda r: -secondary_norm[r])),
                          "Wheat > Ore > Wood > Brick > Sheep"],
        ["Empty (worst)", " > ".join(sorted(RESOURCES,
                                            key=lambda r: -start_empty[r])),
                          "Brick > Sheep > Ore > Wheat > Wood"],
    ]
    tbl = ax6.table(cellText=rank_data[1:], colLabels=rank_data[0],
                    loc="center", cellLoc="left")
    tbl.auto_set_font_size(False); tbl.set_fontsize(8.5)
    tbl.scale(1, 2.2)
    ax6.set_title("Rankings at a glance", fontweight="bold", pad=10)

    if save_path is not None:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


# ════════════════════════════════════════════════════════════════════════════
# CLI fallback (so it's also runnable as a script)
# ════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="Validate Keep (2010) claims.")
    p.add_argument("input_dir",   help="Folder of game JSON files")
    p.add_argument("--results-dir", default=".", help="Where CSVs/PNG land")
    p.add_argument("--no-plot",   action="store_true")
    p.add_argument("--quiet",     action="store_true")
    args = p.parse_args()

    run_keep_validation(
        input_dir   = args.input_dir,
        results_dir = args.results_dir,
        make_plot   = not args.no_plot,
        verbose     = not args.quiet,
    )