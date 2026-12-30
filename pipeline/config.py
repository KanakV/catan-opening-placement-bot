"""
pipeline.config
===============

Run identity, directory layout, and dataset paths.

Replaces the ad-hoc constants that used to be declared in cell 4 of
main_comb.ipynb.  Everything else in the pipeline accepts a `RunConfig`
object so that switching runs is a one-line change in the notebook.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np

SEED: int = 42


def seed_everything(seed: int = SEED) -> None:
    """Seed numpy.  Kept as a function so callers can re-seed mid-notebook."""
    np.random.seed(seed)


@dataclass
class RunConfig:
    """Bundle of paths derived from a run name.

    Parameters
    ----------
    run_num
        Run identifier used in every output filename, e.g. ``"run_02"``.
    base_dir
        Project root.  Defaults to the current working directory so the
        notebook keeps its existing layout.
    input_subdir
        Where the raw game JSONs live, relative to ``base_dir``.
    demo_relpath
        Path to a single JSON used for the §4 sanity-check demo.
    visualize
        Whether the demo cell should pop up the matplotlib visualizer.
    """

    run_num: str = "run_02"
    base_dir: Path = field(default_factory=Path.cwd)
    input_subdir: str = "data_clean"
    demo_relpath: str = "test_single/184230337.json"
    visualize: bool = False

    # ── Derived paths (filled in __post_init__) ─────────────────────────
    run_dir: Path = field(init=False)
    model_dir: Path = field(init=False)
    dataset_dir: Path = field(init=False)
    results_dir: Path = field(init=False)
    input_dir: Path = field(init=False)
    input_file: Path = field(init=False)
    csv_path_a: Path = field(init=False)
    csv_path_b: Path = field(init=False)

    def __post_init__(self) -> None:
        self.results_dir = self.base_dir / "results"
        self.run_dir = self.results_dir / self.run_num
        self.model_dir = self.run_dir / "model"
        self.dataset_dir = self.base_dir / "dataset"
        self.input_dir = self.base_dir / self.input_subdir
        self.input_file = self.base_dir / self.demo_relpath

        self.csv_path_a = self.dataset_dir / f"dataset_features_first_{self.run_num}.csv"
        self.csv_path_b = self.dataset_dir / f"dataset_features_second_{self.run_num}.csv"

    def ensure_dirs(self, extra: Iterable[Path] = ()) -> None:
        """Create the standard output directories (plus any extras)."""
        for d in (self.run_dir, self.model_dir, self.dataset_dir, *extra):
            d.mkdir(parents=True, exist_ok=True)

    def skipped_csv(self, which: str) -> Path:
        """Path for the skip-reasons CSV.  `which` is ``"first"`` or ``"second"``."""
        if which not in ("first", "second"):
            raise ValueError(f"which must be 'first' or 'second', got {which!r}")
        return self.dataset_dir / f"skipped_{which}_{self.run_num}.csv"

    def csv_for_target(self, model_target: str) -> Path:
        """CSV path corresponding to ``MODEL_TARGET`` ('A' or 'B')."""
        if model_target == "A":
            return self.csv_path_a
        if model_target == "B":
            return self.csv_path_b
        raise ValueError(f"model_target must be 'A' or 'B', got {model_target!r}")
