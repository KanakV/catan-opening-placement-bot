"""
pipeline.training
=================

Loading the dataset, splitting by game, and training Random Forest +
XGBoost classifiers — both cross-validated and on the full training
fold.  Replaces cells 12 / 14 / 16 / 18 of main_comb.ipynb.

The functions are intentionally small so the notebook can pick and
choose: e.g. you can ``load_dataset`` once, then re-run
``cross_validate_models`` with different ``n_splits``.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

from .config import RunConfig, SEED
from .evaluation import evaluate_fold, print_cv_summary


META_COLS  = ["game_id", "node_id", "owner", "is_winner"]
TRASH_COLS = ["safe_spots_0_roads_away"]


# Model-B-only flag substrings, used purely for the informational print.
_B_ONLY_TAGS = (
    "pip_delta", "is_new_resource", "gap_fill", "overlap_resource",
    "combined_", "first_pip_fraction", "dist_to_own_first",
    "_port_matches_", "combined_port",
)


# ── Containers ──────────────────────────────────────────────────────────
@dataclass
class Dataset:
    """One model's feature matrix + metadata."""

    model_target: str          # "A" or "B"
    df: pd.DataFrame
    feature_cols: List[str]
    X: np.ndarray
    y: np.ndarray
    groups: np.ndarray

    @property
    def n_games(self) -> int:
        return int(self.df["game_id"].nunique())


@dataclass
class TrainTestSplit:
    X_train: np.ndarray
    X_test:  np.ndarray
    y_train: np.ndarray
    y_test:  np.ndarray
    groups_train: np.ndarray
    df_test: pd.DataFrame


@dataclass
class FullModels:
    rf: RandomForestClassifier
    xgb: xgb.XGBClassifier
    spw: float = field(default=1.0)


# ── Dataset loading ─────────────────────────────────────────────────────
def load_dataset(
    cfg: RunConfig,
    model_target: str,
    *,
    verbose: bool = True,
) -> Dataset:
    """Read the CSV for Model A or B and split into X / y / groups."""
    csv_path = cfg.csv_for_target(model_target)
    df = pd.read_csv(csv_path)

    feature_cols = [c for c in df.columns if c not in META_COLS + TRASH_COLS]
    X = df[feature_cols].values
    y = df["is_winner"].values
    groups = df["game_id"].values

    if verbose:
        print(f"Model {model_target} — {csv_path.name}")
        print(f"Shape  : {df.shape}")
        print(f"Games  : {df['game_id'].nunique()}")
        print(f"Labels :\n{df['is_winner'].value_counts().to_string()}")
        print(f"Avg candidates/game: {len(df) / df['game_id'].nunique():.1f}")
        print(f"\n{len(feature_cols)} feature columns")
        if model_target == "B":
            b_only = [c for c in feature_cols if any(t in c for t in _B_ONLY_TAGS)]
            print(f"  of which {len(b_only)} are Model-B-specific complementarity features")

    return Dataset(model_target, df, feature_cols, X, y, groups)


# ── Splitting ───────────────────────────────────────────────────────────
def split_train_test(
    ds: Dataset,
    *,
    test_size: float = 0.2,
    seed: int = SEED,
    verbose: bool = True,
) -> TrainTestSplit:
    """Hold out ``test_size`` of *games* (not rows) for evaluation."""
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_idx, test_idx = next(gss.split(ds.X, ds.y, ds.groups))

    split = TrainTestSplit(
        X_train      = ds.X[train_idx],
        X_test       = ds.X[test_idx],
        y_train      = ds.y[train_idx],
        y_test       = ds.y[test_idx],
        groups_train = ds.groups[train_idx],
        df_test      = ds.df.iloc[test_idx].reset_index(drop=True),
    )

    if verbose:
        n_train_games = len(np.unique(split.groups_train))
        n_test_games  = split.df_test["game_id"].nunique()
        print(f"Train: {n_train_games} games | {split.X_train.shape[0]} rows")
        print(f"Test : {n_test_games} games | {split.X_test.shape[0]} rows")

    return split


# ── Cross-validation ────────────────────────────────────────────────────
def _make_rf(*, random_state: int = SEED) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=300, max_depth=None, min_samples_leaf=5,
        class_weight="balanced", n_jobs=-1, random_state=random_state,
    )


def _make_xgb(*, scale_pos_weight: float, random_state: int = SEED) -> xgb.XGBClassifier:
    return xgb.XGBClassifier(
        n_estimators=400, max_depth=7, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss", random_state=random_state, n_jobs=-1,
    )


def cross_validate_models(
    ds: Dataset,
    *,
    n_splits: int = 5,
    seed: int = SEED,
    verbose: bool = True,
) -> Tuple[Dict[str, List[float]], Dict[str, List[float]]]:
    """Run grouped k-fold CV for RF and XGBoost; return per-metric lists."""
    gkf = GroupKFold(n_splits=n_splits)
    rf_cv:  Dict[str, List[float]] = defaultdict(list)
    xgb_cv: Dict[str, List[float]] = defaultdict(list)

    if verbose:
        print(f"Model {ds.model_target} — {n_splits}-fold Group CV\n")

    for fold, (tr_idx, val_idx) in enumerate(gkf.split(ds.X, ds.y, ds.groups)):
        X_tr, X_val = ds.X[tr_idx], ds.X[val_idx]
        y_tr, y_val = ds.y[tr_idx], ds.y[val_idx]
        df_val_f = ds.df.iloc[val_idx]

        neg, pos = (y_tr == 0).sum(), (y_tr == 1).sum()
        spw = neg / pos if pos else 1.0

        if verbose:
            print(
                f"  Fold {fold + 1}/{n_splits}  "
                f"train={len(y_tr)}  val={len(y_val)}  spw={spw:.1f}"
            )

        rf_fold = _make_rf(random_state=seed)
        rf_fold.fit(X_tr, y_tr)
        for k, v in evaluate_fold(rf_fold, X_val, y_val, df_val_f).items():
            rf_cv[k].append(v)

        xgb_fold = _make_xgb(scale_pos_weight=spw, random_state=seed)
        xgb_fold.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
        for k, v in evaluate_fold(xgb_fold, X_val, y_val, df_val_f).items():
            xgb_cv[k].append(v)

    if verbose:
        print_cv_summary(rf_cv,  f"Random Forest  (Model {ds.model_target})", n_splits)
        print_cv_summary(xgb_cv, f"XGBoost        (Model {ds.model_target})", n_splits)

    return dict(rf_cv), dict(xgb_cv)


# ── Full-data retrain ───────────────────────────────────────────────────
def train_full_models(
    split: TrainTestSplit,
    *,
    seed: int = SEED,
    verbose: bool = True,
) -> FullModels:
    """Fit RF and XGBoost on the full training fold; return both models."""
    y_train = split.y_train
    neg_full, pos_full = (y_train == 0).sum(), (y_train == 1).sum()
    spw_full = neg_full / pos_full if pos_full else 1.0

    rf = _make_rf(random_state=seed)
    rf.fit(split.X_train, y_train)

    xgb_model = _make_xgb(scale_pos_weight=spw_full, random_state=seed)
    xgb_model.fit(split.X_train, y_train)

    if verbose:
        print("Full-data models trained.")

    return FullModels(rf=rf, xgb=xgb_model, spw=spw_full)


# ── Pruned-model retrain (§6.4) ─────────────────────────────────────────
def train_pruned_models(
    split: TrainTestSplit,
    feature_cols: Sequence[str],
    top_features: Sequence[str],
    full: FullModels,
    *,
    seed: int = SEED,
    verbose: bool = True,
) -> Tuple[FullModels, np.ndarray, np.ndarray]:
    """Re-fit RF and XGBoost on a SHAP-pruned feature subset.

    Returns the new models plus the pruned ``(X_train_p, X_test_p)`` so the
    notebook can keep evaluating against them.
    """
    feat_idx = [list(feature_cols).index(f) for f in top_features]
    X_train_p = split.X_train[:, feat_idx]
    X_test_p  = split.X_test[:, feat_idx]

    rf_pruned = _make_rf(random_state=seed)
    rf_pruned.fit(X_train_p, split.y_train)

    xgb_pruned = _make_xgb(scale_pos_weight=full.spw, random_state=seed)
    xgb_pruned.fit(X_train_p, split.y_train)

    if verbose:
        print(f"Pruned models trained on top {len(top_features)} features.")

    return FullModels(rf=rf_pruned, xgb=xgb_pruned, spw=full.spw), X_train_p, X_test_p
