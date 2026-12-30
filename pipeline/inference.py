"""
pipeline.inference
==================

End-to-end recommender: given raw game JSON, predict the top-k first and
second settlements using a Model-A / Model-B pair.

Replaces ``recommend_placements`` (cell 27 of main_comb.ipynb) plus its
demo wrapper.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd

from core.catan_features import FeatureExtractor
from core.catan_parser import CatanParser

from .config import RunConfig
from .persistence import load_feature_cols


Recommendation = Tuple[str, float]  # (node_id, score)


def recommend_placements(
    board_data: Dict[str, Any],
    model_a,
    features_a: Sequence[str],
    model_b,
    features_b: Sequence[str],
    *,
    top_k: int = 3,
) -> Dict[str, List[Recommendation]]:
    """Top-k first and second settlements for a single game JSON.

    Parameters
    ----------
    board_data
        Raw dict loaded from a game JSON.
    model_a, model_b
        Fitted classifiers exposing ``predict_proba``.
    features_a, features_b
        Feature column names in the order each model was trained on.
    top_k
        Number of candidates to return per placement.

    Returns
    -------
    dict
        ``{"first": [(node, score), ...], "second": [(node, score), ...]}``.
    """
    board     = CatanParser(debug=False).parse(board_data)
    extractor = FeatureExtractor(board)
    all_nodes = list(board.nodes.keys())

    # ── Model A: first settlement on a blank board ─────────────────────
    rows_a = [
        extractor.extract_node_features(nid, opponents_placed=[])
        for nid in all_nodes
    ]
    df_a   = pd.DataFrame(rows_a).reindex(columns=list(features_a), fill_value=0)
    prob_a = model_a.predict_proba(df_a.values)[:, 1]

    top_a      = np.argsort(prob_a)[::-1][:top_k]
    first_recs = [(all_nodes[i], float(prob_a[i])) for i in top_a]
    first_node = first_recs[0][0]

    # ── Model B: second settlement, conditioned on the best first ──────
    cands_b = board.get_valid_placement_nodes(exclude_occupied=[first_node])
    rows_b = [
        extractor.extract_node_features_second(
            nid, first_node_id=first_node, opponents_placed_all=[],
        )
        for nid in cands_b
    ]
    df_b   = pd.DataFrame(rows_b).reindex(columns=list(features_b), fill_value=0)
    prob_b = model_b.predict_proba(df_b.values)[:, 1]

    top_b       = np.argsort(prob_b)[::-1][:top_k]
    second_recs = [(cands_b[i], float(prob_b[i])) for i in top_b]

    return {"first": first_recs, "second": second_recs}


# ── Convenience driver used by the §7 demo cell ─────────────────────────
def recommend_from_saved(
    cfg: RunConfig,
    input_file: Optional[Path] = None,
    *,
    model_glob: str = "rf_full",  # or "xgb_full"
    top_k: int = 3,
    verbose: bool = True,
) -> Optional[Dict[str, List[Recommendation]]]:
    """Run :func:`recommend_placements` using the most recently-saved models.

    Looks up ``<model_glob>_mA*.pkl`` and ``<model_glob>_mB*.pkl`` in
    ``cfg.model_dir`` plus the matching ``feature_cols_m*.json`` lists.
    Returns ``None`` (and prints a clear message) if any are missing.
    """
    input_file = input_file or cfg.input_file
    model_a_path = next(cfg.model_dir.glob(f"{model_glob}_mA*.pkl"), None)
    model_b_path = next(cfg.model_dir.glob(f"{model_glob}_mB*.pkl"), None)
    feat_a_path  = cfg.model_dir / "feature_cols_mA.json"
    feat_b_path  = cfg.model_dir / "feature_cols_mB.json"

    if not (model_a_path and model_b_path and feat_a_path.exists() and feat_b_path.exists()):
        print("Train both Model A and Model B first (set MODEL_TARGET and run training).")
        if not model_a_path:   print(f"  Missing: {model_glob}_mA*.pkl")
        if not model_b_path:   print(f"  Missing: {model_glob}_mB*.pkl")
        if not feat_a_path.exists(): print("  Missing: feature_cols_mA.json")
        if not feat_b_path.exists(): print("  Missing: feature_cols_mB.json")
        return None

    with open(input_file, "r", encoding="utf-8") as f:
        demo_data = json.load(f)

    recs = recommend_placements(
        demo_data,
        model_a    = joblib.load(model_a_path),
        features_a = load_feature_cols("A", cfg),
        model_b    = joblib.load(model_b_path),
        features_b = load_feature_cols("B", cfg),
        top_k      = top_k,
    )

    if verbose:
        print("=== Recommended First Settlements ===")
        for rank, (nid, score) in enumerate(recs["first"], 1):
            print(f"  #{rank}  Node {nid:>3}  score={score:.4f}")
        print("\n=== Recommended Second Settlements ===")
        for rank, (nid, score) in enumerate(recs["second"], 1):
            print(f"  #{rank}  Node {nid:>3}  score={score:.4f}")

    return recs
