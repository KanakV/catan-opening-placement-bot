"""
pipeline — orchestration layer for the Catan opening-placement predictor.

Each submodule encapsulates one phase of the workflow that used to live
inline in main_comb.ipynb:

    config      — paths, run identity, constants
    evaluation  — ranking metrics + per-fold reporter
    dataset     — JSON → feature CSV (Model A and Model B in one pass)
    training    — load CSV, split, cross-validate, full-data retrain
    analysis    — Gini importance, SHAP summary + bar plots
    persistence — model + feature-list save/load with descriptive filenames
    inference   — recommend top-k first and second settlements for a game
    demo        — single-game replay used to sanity-check the pipeline

Submodules are imported lazily so a missing optional dependency (e.g.
``shap``) doesn't break unrelated parts of the pipeline.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

_SUBMODULES = (
    "analysis",
    "config",
    "dataset",
    "demo",
    "evaluation",
    "inference",
    "persistence",
    "training",
)

__all__ = list(_SUBMODULES)


def __getattr__(name: str):
    if name in _SUBMODULES:
        mod = importlib.import_module(f"{__name__}.{name}")
        globals()[name] = mod
        return mod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


if TYPE_CHECKING:  # purely for IDE autocomplete; never executed
    from . import (  # noqa: F401
        analysis,
        config,
        dataset,
        demo,
        evaluation,
        inference,
        persistence,
        training,
    )
