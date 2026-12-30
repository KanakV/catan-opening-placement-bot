"""
pipeline.persistence
====================

Save and reload fitted models with descriptive filenames that record the
hyperparameters used.  Replaces:

  * the ``_model_filename`` helper + save block of cell 25
  * the "load if not in memory" prelude of cells 20 and 21
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import joblib

from .config import RunConfig
from .training import FullModels


_PARAM_ABBR = {
    "n_estimators":     "ne",
    "max_depth":        "md",
    "min_samples_leaf": "msl",
    "learning_rate":    "lr",
    "subsample":        "sub",
    "colsample_bytree": "cbt",
    "scale_pos_weight": "spw",
    "class_weight":     "cw",
}


def _model_filename(prefix: str, params: Mapping[str, Any]) -> str:
    """Build ``prefix_p1-v1_p2-v2....pkl`` using the abbreviations above."""
    parts = [prefix]
    for k, v in params.items():
        v_str = str(v if v is not None else "none").replace(".", "p")
        parts.append(f"{_PARAM_ABBR.get(k, k)}-{v_str}")
    return "_".join(parts) + ".pkl"


# ── Save ────────────────────────────────────────────────────────────────
def save_models(
    full: FullModels,
    feature_cols: List[str],
    model_target: str,
    cfg: RunConfig,
    *,
    verbose: bool = True,
) -> Dict[str, Path]:
    """Persist RF, XGBoost, and the feature-column list.

    Returns a dict of the absolute paths actually written.
    """
    cfg.ensure_dirs()
    suffix = f"_m{model_target}"

    rf_name = _model_filename(f"rf_full{suffix}", {
        "n_estimators":     full.rf.n_estimators,
        "max_depth":        full.rf.max_depth or "none",
        "min_samples_leaf": full.rf.min_samples_leaf,
        "class_weight":     full.rf.class_weight,
    })
    xgb_name = _model_filename(f"xgb_full{suffix}", {
        "n_estimators":     full.xgb.n_estimators,
        "max_depth":        full.xgb.max_depth,
        "learning_rate":    full.xgb.learning_rate,
        "subsample":        full.xgb.subsample,
        "colsample_bytree": full.xgb.colsample_bytree,
        "scale_pos_weight": round(full.xgb.scale_pos_weight, 1),
    })

    rf_path  = cfg.model_dir / rf_name
    xgb_path = cfg.model_dir / xgb_name
    feat_path = cfg.model_dir / f"feature_cols_m{model_target}.json"

    joblib.dump(full.rf,  rf_path)
    joblib.dump(full.xgb, xgb_path)
    with open(feat_path, "w") as fh:
        json.dump(list(feature_cols), fh, indent=2)

    if verbose:
        print(f"Saved to {cfg.model_dir}/")
        print(f"  {rf_name}")
        print(f"  {xgb_name}")
        print(f"  feature_cols_m{model_target}.json  ({len(feature_cols)} features)")

    return {"rf": rf_path, "xgb": xgb_path, "feature_cols": feat_path}


# ── Load helpers ────────────────────────────────────────────────────────
def _glob_one(model_dir: Path, pattern: str) -> Optional[Path]:
    return next(model_dir.glob(pattern), None)


def load_rf(
    model_target: str,
    cfg: RunConfig,
    *,
    verbose: bool = True,
):
    """Return the most recently-trained RF for the given target."""
    path = _glob_one(cfg.model_dir, f"rf_full_m{model_target}*.pkl")
    if path is None:
        raise FileNotFoundError(
            f"No saved RF for Model {model_target} in {cfg.model_dir}. "
            f"Run training + save_models first."
        )
    model = joblib.load(path)
    if verbose:
        print(f"Loaded {path.name}")
    return model


def load_xgb(
    model_target: str,
    cfg: RunConfig,
    feature_cols: Optional[List[str]] = None,
    *,
    verbose: bool = True,
) -> Tuple[Any, List[str]]:
    """Return (xgb_model, feature_cols_aligned_to_saved_order).

    If ``feature_cols`` is provided and disagrees with the saved list, we
    return the saved list so downstream code can realign — matching the
    behaviour of the original cell 21.
    """
    path = _glob_one(cfg.model_dir, f"xgb_full_m{model_target}*.pkl")
    if path is None:
        raise FileNotFoundError(
            f"No saved XGBoost for Model {model_target} in {cfg.model_dir}. "
            f"Run training + save_models first."
        )
    model = joblib.load(path)
    if verbose:
        print(f"Loaded {path.name}")

    feat_path = cfg.model_dir / f"feature_cols_m{model_target}.json"
    aligned   = list(feature_cols) if feature_cols is not None else []
    if feat_path.exists():
        with open(feat_path) as fh:
            saved = json.load(fh)
        if feature_cols is not None and saved != list(feature_cols):
            if verbose:
                print(
                    f"  Note: realigning feature_cols to saved order "
                    f"({len(saved)} cols)."
                )
        aligned = saved

    return model, aligned


def load_feature_cols(model_target: str, cfg: RunConfig) -> List[str]:
    """Load the saved feature-name list for a given target."""
    feat_path = cfg.model_dir / f"feature_cols_m{model_target}.json"
    with open(feat_path) as fh:
        return json.load(fh)
