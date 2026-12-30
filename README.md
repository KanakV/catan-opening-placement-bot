# Catan Opening Placement Predictor

A machine learning pipeline that predicts optimal first and second settlement placements in Settlers of Catan, trained on 43,947 anonymized online games.

![Opening Placement Prediction](assets/opening_placement.gif)

## Overview

Two XGBoost/Random Forest classifiers are trained to rank candidate board nodes by win probability:

- **Model A** — scores every legal node for the *first* settlement
- **Model B** — scores every legal node for the *second* settlement, conditioned on the first placement

Predictions are validated against actual winner behaviour across simulated and real games, and benchmarked against the statistical claims in Keep (2010).

## Project Structure

```
catan/
├── main.ipynb               # Main pipeline: data extraction → training → validation
├── core/                    # Backbone modules
│   ├── catan_constants.py   # Resource enums, pip counts, color maps
│   ├── catan_models.py      # CatanBoard, Node, Edge, Hex dataclasses
│   ├── catan_parser.py      # Parses raw game JSON into CatanBoard
│   ├── catan_engine.py      # Applies game events to board state
│   ├── catan_features.py    # FeatureExtractor — node-level ML features
│   ├── catan_visualizer.py  # Board rendering (matplotlib + TkAgg)
│   └── catanatron_bridge.py # Converts catanatron Board → CatanBoard
├── pipeline/                # Modular pipeline stages
│   ├── config.py            # RunConfig, paths, and seeding
│   ├── dataset.py           # Feature extraction to CSV
│   ├── training.py          # Cross-validation, retraining, SHAP pruning
│   ├── evaluation.py        # Ranking and simulation metrics
│   ├── inference.py         # End-to-end placement recommendations
│   ├── analysis.py          # Feature importance and plots
│   ├── persistence.py       # Model/feature serialization
│   └── demo.py              # Single-game parse sanity check
├── validation/              # Validation and evaluation modules
│   ├── catan_validation.py  # Simulation-based model validation (catanatron)
│   ├── catan_keep_validation.py  # Replicates Keep (2010) statistical claims
│   └── catan_plots.py       # Validation result plots
├── test_many/               # Sample game JSONs for demos and testing
├── assets/                  # Media assets for README
├── data_clean/              # Input: cleaned game JSON files (gitignored)
├── dataset/                 # Output: extracted CSV datasets (gitignored)
├── results/                 # Output: trained models, metrics, validation plots
│   └── run_XX/
│       └── model/           # Saved .pkl models (gitignored) + feature_cols JSON
└── requirements.txt
```

## Setup

**1. System dependency (tkinter, required for visualiser):**

```bash
# Fedora / RHEL
sudo dnf install python3-tkinter

# Debian / Ubuntu
sudo apt install python3-tk
```

**2. Create and activate a virtual environment:**

```bash
python -m venv .catan
source .catan/bin/activate
```

**3. Install Python dependencies:**

```bash
pip install -r requirements.txt
```

## Usage

Open and run `main.ipynb` in order. The notebook is divided into stages:

| Section | Description |
|---------|-------------|
| 2 — Configuration | Set `RUN_NUM`, input/output directories |
| 4 — Single-game demo | Load one JSON file to verify the parse pipeline |
| 5 — Dataset extraction | Build Model A and B training CSVs from all game files |
| 6 — Model training | Cross-validation, full retrain, SHAP pruning, model save |
| 7 — End-to-end inference | `recommend_placements()` on raw game JSON |
| 8 — Keep (2010) validation | Replicate statistical claims from the paper |
| — Model validation | Simulation-based Precision@k, Mean Rank, ROC-AUC |

Before running section 5, set `INPUT_DIR` in the config cell to point at your game JSON directory (default: `data_clean/`).

## Data Format

Game files are JSON with one file per game (43,947 anonymized 4-player online Catan games). Sample files are included in `test_many/`.

## Output

After a full run, `results/run_XX/` contains:

- `model/` — trained `.pkl` files and `feature_cols_mA.json` / `feature_cols_mB.json`
- `validation/` — `validation_results.csv`, `per_node_scores.csv`, `validation_summary.txt`
- `validation/plots/` — saved validation figures

## Dependencies

| Package | Purpose |
|---------|---------|
| `xgboost`, `scikit-learn` | Model training |
| `shap` | Feature importance and pruning |
| `catanatron` | Game simulation for model validation |
| `pandas`, `numpy` | Data processing |
| `matplotlib` | Board visualisation and plots |
| `joblib` | Model serialisation |
| `flask` | Optional ML inference server (`ml_server.py`) |

## References

Keep, J. (2010). *Hexagonal Tile Placement in Settlers of Catan*. Used as a statistical baseline for opening placement validation.
