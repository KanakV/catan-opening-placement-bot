"""
pipeline.analysis
=================

Feature-importance and SHAP analysis utilities.

Replaces the inline plotting code that used to live in cells 18, 20, 21,
and the broken cell 34 of main_comb.ipynb.  Each function:

  * accepts pre-fitted estimators (no training side-effects),
  * writes a clearly-named PNG into ``cfg.run_dir`` if ``save`` is true,
  * returns the underlying pandas object so the notebook can inspect it.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from .config import RunConfig


# ── Gini / pip importance ───────────────────────────────────────────────
def gini_pip_importance(
    rf,
    feature_cols: Sequence[str],
    model_target: str,
    cfg: RunConfig,
    *,
    save: bool = True,
    show: bool = True,
) -> pd.Series:
    """Bar plot of relative Gini importance restricted to ``*_pips`` columns.

    Returns the percentage-share series so callers can log it.
    """
    pip_cols = [c for c in feature_cols if c.endswith("_pips")]
    if not pip_cols:
        raise ValueError("No '*_pips' columns found in feature_cols")

    fi_rf   = pd.Series(rf.feature_importances_, index=list(feature_cols))
    fi_pips = fi_rf[pip_cols].sort_values(ascending=False)
    fi_pct  = fi_pips / fi_pips.sum() * 100

    fig, ax = plt.subplots(figsize=(9, 4))
    fi_pct.plot(kind="barh", ax=ax, color="coral", edgecolor="black")
    ax.set_title(
        f"Model {model_target} — Relative Gini importance of resource pip features"
    )
    ax.set_xlabel("Share among pip features (%)")
    ax.invert_yaxis()
    plt.tight_layout()

    if save:
        path = cfg.run_dir / f"resource_pips_importance_model{model_target}.png"
        plt.savefig(path, dpi=150)
    if show:
        plt.show()
    else:
        plt.close(fig)

    return fi_pct


# ── SHAP ────────────────────────────────────────────────────────────────
def shap_analysis(
    xgb_model,
    X_test: np.ndarray,
    feature_cols: Sequence[str],
    model_target: str,
    cfg: RunConfig,
    *,
    top_n_print: int = 15,
    save: bool = True,
    show: bool = True,
    include_bar: bool = True,
) -> pd.Series:
    """Run TreeExplainer on ``X_test``, save summary (and bar) plots.

    Returns the mean |SHAP| series sorted descending — used by the §6.4
    pruning step.
    """
    explainer   = shap.TreeExplainer(xgb_model)
    shap_values = explainer.shap_values(X_test)

    # Beeswarm summary
    plt.figure()
    shap.summary_plot(
        shap_values, X_test, feature_names=list(feature_cols), show=False,
    )
    plt.tight_layout()
    if save:
        plt.savefig(
            cfg.run_dir / f"shap_summary_model{model_target}.png",
            dpi=150, bbox_inches="tight",
        )
    if show:
        plt.show()
    else:
        plt.close()

    # Bar plot (mean |SHAP|)
    if include_bar:
        plt.figure()
        shap.summary_plot(
            shap_values, X_test, feature_names=list(feature_cols),
            plot_type="bar", show=False,
        )
        plt.tight_layout()
        if save:
            plt.savefig(
                cfg.run_dir / f"shap_bar_model{model_target}.png",
                dpi=150, bbox_inches="tight",
            )
        if show:
            plt.show()
        else:
            plt.close()

    mean_abs_shap = pd.Series(
        np.abs(shap_values).mean(axis=0), index=list(feature_cols),
    ).sort_values(ascending=False)

    if top_n_print:
        print(f"\nTop {top_n_print} features by mean |SHAP|  (Model {model_target}):")
        print(mean_abs_shap.head(top_n_print).to_string())

    return mean_abs_shap
