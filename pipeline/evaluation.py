"""
pipeline.evaluation
===================

Ranking-style metrics and a reusable per-fold reporter.

These helpers used to be inline in cell 6 of main_comb.ipynb.  They are
written to operate on pandas frames that carry a ``game_id`` column so
that train/test splitting by game (via :class:`GroupKFold`) is preserved
all the way through to scoring.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Mapping

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, roc_auc_score


# ── Per-game ranking metrics ────────────────────────────────────────────
def precision_at_k(
    df_eval: pd.DataFrame,
    proba_col: str = "pred_proba",
    k: int = 3,
) -> float:
    """Fraction of games where the winner's node sits in the top-k by ``proba_col``."""
    hits = 0
    for _, g in df_eval.groupby("game_id"):
        top_k = g.nlargest(k, proba_col)["node_id"].values
        winner = g.loc[g["is_winner"] == 1, "node_id"].values
        if len(winner) > 0 and winner[0] in top_k:
            hits += 1
    return hits / df_eval["game_id"].nunique()


def mean_winner_rank(
    df_eval: pd.DataFrame,
    proba_col: str = "pred_proba",
) -> float:
    """Mean rank assigned to the winner's node (1 = perfect)."""
    ranks: List[int] = []
    for _, g in df_eval.groupby("game_id"):
        sg = g.sort_values(proba_col, ascending=False).reset_index(drop=True)
        wr = sg[sg["is_winner"] == 1]
        if len(wr):
            ranks.append(wr.index[0] + 1)
    return float(np.mean(ranks)) if ranks else float("nan")


# ── Fold-level evaluation ───────────────────────────────────────────────
def evaluate_fold(
    model,
    X_val: np.ndarray,
    y_val: np.ndarray,
    df_val: pd.DataFrame,
    *,
    verbose: bool = False,
) -> Dict[str, float]:
    """Score a fitted classifier on a validation fold.

    Returns a dict with ROC-AUC, precision@{1,3,5}, and mean winner rank.
    If ``verbose`` is true, also prints a sklearn classification report.
    """
    proba = model.predict_proba(X_val)[:, 1]
    pred = model.predict(X_val)

    df_e = df_val.copy().reset_index(drop=True)
    df_e["pred_proba"] = proba
    df_e["pred_label"] = pred

    metrics = {
        "roc_auc":     float(roc_auc_score(y_val, proba)),
        "precision_1": precision_at_k(df_e, k=1),
        "precision_3": precision_at_k(df_e, k=3),
        "precision_5": precision_at_k(df_e, k=5),
        "mean_rank":   mean_winner_rank(df_e),
    }

    if verbose:
        print(classification_report(y_val, pred, target_names=["Not chosen", "Chosen"]))
        for key, label in [
            ("roc_auc", "ROC-AUC"),
            ("precision_1", "Precision@1"),
            ("precision_3", "Precision@3"),
            ("mean_rank", "Mean rank"),
        ]:
            print(f"  {label:<14}: {metrics[key]:.4f}")

    return metrics


def print_cv_summary(
    cv_results: Mapping[str, Iterable[float]],
    label: str,
    n_splits: int,
) -> None:
    """Pretty-print averaged out-of-fold metrics."""
    print(f"\n{'=' * 50}")
    print(f"  {label}  —  OOF metrics ({n_splits} folds)")
    print(f"{'=' * 50}")
    for key, disp in [
        ("roc_auc",     "ROC-AUC"),
        ("precision_1", "Precision@1"),
        ("precision_3", "Precision@3"),
        ("precision_5", "Precision@5"),
        ("mean_rank",   "Mean Rank"),
    ]:
        print(f"  {disp:<14}: {np.mean(list(cv_results[key])):.4f}")
