"""
catan_validation.py
===================
Combined validation & benchmarking runner for the Catan opening-placement
ML models. Wraps four previously-separate scripts into one importable module:

    1. ranking_validation()   — what validate.py did
         Simulate N games with WeightedRandomPlayer for everyone, score every
         candidate node with Models A/B, and check the winner's rank.

    2. ingame_evaluation()    — what evaluate_model.py did
         Plug Models A+B into a focal player. Play vs WeightedRandom (or
         ValueFunction) opponents. Compare win rate to a random-opening
         control on the same baseline opponents.

    3. tiered_evaluation()    — what evaluate_full.py did
         Same as (2), but across multiple opponent strength tiers AND with
         four ablation arms (BOTH / A_ONLY / B_ONLY / CONTROL).

    4. headtohead_ab()        — what ab_benchmark.py did
         1 MLPlayer (Models A+B + AlphaBeta mid-game) vs 3 AlphaBetaPlayers,
         with seat rotation.

Public entry point:
    run_all_validations(...)
        → runs all four stages and saves CSVs/summaries tagged with the
          model identifier, so RF and XGB results never collide.

CSV naming convention (per stage)
---------------------------------
All output files are prefixed with `<model_tag>__` where `model_tag` is
derived from the model filename glob (e.g. `xgb_full_mA*.pkl`
→ tag = `xgb_run01` when MODEL_DIR is `results/run_01/model`).
You can also override the tag explicitly via the `model_tag` arg.

Example
-------
    from catan_validation import run_all_validations

    run_all_validations(
        model_dir       = "results/run_02/model",
        model_a_glob    = "xgb_full_mA*.pkl",
        model_b_glob    = "xgb_full_mB*.pkl",
        output_dir      = "validation_runs",
        num_games_rank  = 100,
        num_games_eval  = 100,
        num_games_tier  = 200,
        num_games_h2h   = 100,
        stages          = ("ranking", "ingame", "tiered", "headtohead"),
    )
"""

# ════════════════════════════════════════════════════════════════════════════
# Imports
# ════════════════════════════════════════════════════════════════════════════
from __future__ import annotations

import json
import math
import random
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ── catanatron ──────────────────────────────────────────────────────────────
from catanatron.game import Game
from catanatron.models.enums import ActionType
from catanatron.models.player import Color, Player
from catanatron.players.weighted_random import WeightedRandomPlayer

# AlphaBetaPlayer lives in catanatron.players.minimax in newer installs;
# the head-to-head benchmark needs it.
try:
    from catanatron.players.minimax import AlphaBetaPlayer as _AB_BUILTIN
except Exception:
    _AB_BUILTIN = None

# Optional metrics
try:
    from sklearn.metrics import roc_auc_score
except Exception:
    roc_auc_score = None

# ── project modules ─────────────────────────────────────────────────────────
from core.catan_features import FeatureExtractor
from core.catanatron_bridge import board_from_catanatron, _color_to_int


# ════════════════════════════════════════════════════════════════════════════
# Model loading + naming
# ════════════════════════════════════════════════════════════════════════════
def _load_model_and_features(
    model_dir: Path, glob: str, feat_key: str
) -> Tuple[object, List[str], Path]:
    """Load a .pkl model and its matching feature_cols_<key>.json."""
    model_path = next(model_dir.glob(glob), None)
    feat_path  = model_dir / f"feature_cols_{feat_key}.json"
    if model_path is None:
        raise FileNotFoundError(
            f"No model file matching '{model_dir / glob}'. "
            f"Train Model {feat_key[-1].upper()} first."
        )
    if not feat_path.exists():
        raise FileNotFoundError(f"Feature list not found: {feat_path}")
    model = joblib.load(model_path)
    with open(feat_path) as fh:
        features = json.load(fh)
    print(f"  Loaded {model_path.name}  ({len(features)} features)")
    return model, features, model_path


def _infer_model_tag(
    model_dir: Path,
    model_a_glob: str,
    explicit_tag: Optional[str],
) -> str:
    """
    Build a short identifier used to prefix every output file.

    Logic (in priority order):
      1. If explicit_tag was given, use it (after sanitising).
      2. Otherwise combine the algorithm token from the glob (xgb / rf / ...)
         with the run folder name (e.g. 'run_01' → 'run01').
    """
    if explicit_tag:
        return _sanitize(explicit_tag)

    # Algorithm token: the first '_'-segment of the glob ("xgb_full_mA*.pkl" → "xgb")
    algo = model_a_glob.split("_", 1)[0].split("*", 1)[0].strip().lower() or "model"

    # Run token: parent folder under results/, with underscores stripped
    run_token = "run"
    for part in reversed(model_dir.resolve().parts):
        if part.lower().startswith("run"):
            run_token = part.replace("_", "")
            break

    return _sanitize(f"{algo}_{run_token}")


def _sanitize(s: str) -> str:
    """Make a string safe for filenames."""
    keep = []
    for ch in s:
        if ch.isalnum() or ch in ("-", "_", "."):
            keep.append(ch)
        else:
            keep.append("_")
    return "".join(keep)


# ════════════════════════════════════════════════════════════════════════════
# Stats helpers (shared)
# ════════════════════════════════════════════════════════════════════════════
def _wilson_ci(p: float, n: int, z: float = 1.96) -> Tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    denom  = 1 + z*z/n
    center = (p + z*z/(2*n)) / denom
    half   = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def _get_vp(game, color):
    """Final public/actual VP via catanatron helper, with a fallback."""
    try:
        from catanatron.state_functions import get_actual_victory_points
        return get_actual_victory_points(game.state, color)
    except Exception:
        b = game.state.board
        total = 0
        for nid, (c, t) in b.buildings.items():
            if c != color:
                continue
            name = (t.name if hasattr(t, "name") else str(t)).upper()
            total += 1 if "SETTLEMENT" in name else 2 if "CITY" in name else 0
        return total


# ════════════════════════════════════════════════════════════════════════════
# ████████████████████████████████████████████████████████████████████████████
# STAGE 1 — Ranking validation (validate.py)
# ████████████████████████████████████████████████████████████████████████████
# ════════════════════════════════════════════════════════════════════════════
def _get_playable_actions(game: Game):
    """Version-tolerant accessor: catanatron has moved this around between releases."""
    # newer: game.state.playable_actions  (was the original validate.py assumption)
    pa = getattr(game.state, "playable_actions", None)
    if pa is not None:
        return pa
    # alternate: game.playable_actions
    pa = getattr(game, "playable_actions", None)
    if pa is not None:
        return pa
    # last resort: regenerate via the actions module
    try:
        from catanatron.state_functions import generate_playable_actions
        return generate_playable_actions(game.state)
    except Exception:
        pass
    try:
        from catanatron.models.actions import generate_playable_actions
        return generate_playable_actions(game.state)
    except Exception:
        pass
    raise AttributeError(
        "Could not locate playable_actions on Game or State. "
        "Check catanatron version compatibility."
    )


def _get_current_color(game: Game):
    """current_color() also moved between versions."""
    fn = getattr(game.state, "current_color", None)
    if callable(fn):
        return fn()
    fn = getattr(game, "current_color", None)
    if callable(fn):
        return fn()
    # Fallback: derive from current_player_index + colors tuple
    idx = getattr(game.state, "current_player_index", None)
    colors = getattr(game.state, "colors", None)
    if idx is not None and colors is not None:
        return colors[idx]
    raise AttributeError("Could not determine current color from Game/State.")


def _run_opening_phase(game: Game) -> Dict:
    """Step through opening phase, recording (color, node_id) per settlement."""
    placements = []
    state = game.state
    while state.is_initial_build_phase:
        color    = _get_current_color(game)
        acts     = _get_playable_actions(game)
        settle_a = [a for a in acts if a.action_type == ActionType.BUILD_SETTLEMENT]
        if settle_a:
            chosen = random.choice(settle_a)
            placements.append((color, chosen.value))
            game.execute(chosen)
        else:
            game.execute(acts[0])
    return {"placements": placements, "board_snap": game.state.board}


def _winner_rank(proba: np.ndarray, candidates: List[str], winner_node: str) -> int:
    order = np.argsort(proba)[::-1]
    for rank, idx in enumerate(order, 1):
        if candidates[idx] == winner_node:
            return rank
    return len(candidates) + 1


def _precision_at_k(proba: np.ndarray, candidates: List[str],
                    winner_node: str, k: int) -> int:
    top_k = [candidates[i] for i in np.argsort(proba)[::-1][:k]]
    return int(winner_node in top_k)


def _score_candidates(extractor, candidates, model, feature_cols, extract_fn, **kwargs):
    rows = [extract_fn(extractor, nid, **kwargs) for nid in candidates]
    df   = pd.DataFrame(rows).reindex(columns=feature_cols, fill_value=0)
    proba = model.predict_proba(df.values)[:, 1]
    return proba, candidates


def _validate_game_rank(
    game_idx, model_a, feat_a, model_b, feat_b,
    player_colors, k_values,
) -> Tuple[Optional[Dict], List[Dict]]:
    players = [WeightedRandomPlayer(c) for c in player_colors]
    game    = Game(players)

    opening = _run_opening_phase(game)
    placements = opening["placements"]
    ct_board   = opening["board_snap"]

    game.play()
    winner_color = game.winning_color()
    if winner_color is None:
        return None, []

    winner_placements = [(c, n) for c, n in placements if c == winner_color]
    if len(winner_placements) < 2:
        return None, []

    winner_first_node  = str(winner_placements[0][1])
    winner_second_node = str(winner_placements[1][1])

    opp_before_first = []
    for color, nid in placements:
        if color == winner_color:
            break
        opp_before_first.append(nid)

    first_turn_idx = next(
        i for i, (c, _) in enumerate(placements) if c == winner_color
    )
    second_turn_idx = next(
        i for i, (c, _) in enumerate(placements[first_turn_idx + 1:], first_turn_idx + 1)
        if c == winner_color
    )
    opp_before_second = [
        nid for color, nid in placements[:second_turn_idx]
        if color != winner_color
    ]

    my_board  = board_from_catanatron(ct_board)
    extractor = FeatureExtractor(my_board)

    # ── Model A ──
    opp_first_str  = [str(n) for n in opp_before_first]
    candidates_a   = my_board.get_valid_placement_nodes(exclude_occupied=opp_first_str)
    if winner_first_node not in candidates_a:
        return None, []

    def _extract_a(ext, nid, **kw):
        return ext.extract_node_features(nid, opponents_placed=kw["opponents"])

    proba_a, cands_a = _score_candidates(
        extractor, candidates_a, model_a, feat_a, _extract_a,
        opponents=opp_first_str,
    )
    rank_a   = _winner_rank(proba_a, cands_a, winner_first_node)
    top1_a   = cands_a[np.argmax(proba_a)]
    winner_score_a = float(proba_a[cands_a.index(winner_first_node)])

    # ── Model B ──
    opp_second_str = [str(n) for n in opp_before_second]
    all_occupied   = opp_second_str + [winner_first_node]
    candidates_b   = my_board.get_valid_placement_nodes(exclude_occupied=all_occupied)
    if winner_second_node not in candidates_b:
        return None, []

    def _extract_b(ext, nid, **kw):
        return ext.extract_node_features_second(
            node_id=nid,
            first_node_id=kw["first_node"],
            opponents_placed_all=kw["opponents"],
        )

    proba_b, cands_b = _score_candidates(
        extractor, candidates_b, model_b, feat_b, _extract_b,
        first_node=winner_first_node,
        opponents=opp_second_str,
    )
    rank_b   = _winner_rank(proba_b, cands_b, winner_second_node)
    top1_b   = cands_b[np.argmax(proba_b)]
    winner_score_b = float(proba_b[cands_b.index(winner_second_node)])

    summary = {
        "game_idx":               game_idx,
        "winner_color":           str(winner_color),
        "num_players":            len(player_colors),
        "game_turns":             game.state.num_turns,
        "model_a_winner_node":    winner_first_node,
        "model_a_top1_node":      top1_a,
        "model_a_winner_score":   round(winner_score_a, 6),
        "model_a_winner_rank":    rank_a,
        "model_a_num_candidates": len(cands_a),
        "model_b_winner_node":    winner_second_node,
        "model_b_top1_node":      top1_b,
        "model_b_winner_score":   round(winner_score_b, 6),
        "model_b_winner_rank":    rank_b,
        "model_b_num_candidates": len(cands_b),
    }
    for k in k_values:
        summary[f"model_a_p@{k}"] = _precision_at_k(proba_a, cands_a, winner_first_node, k)
        summary[f"model_b_p@{k}"] = _precision_at_k(proba_b, cands_b, winner_second_node, k)

    node_rows = []
    for i, nid in enumerate(cands_a):
        node_rows.append({
            "game_idx":  game_idx, "model": "A", "node_id": nid,
            "score":     round(float(proba_a[i]), 6),
            "rank":      int(np.argsort(proba_a)[::-1].tolist().index(i)) + 1,
            "is_winner": int(nid == winner_first_node),
        })
    for i, nid in enumerate(cands_b):
        node_rows.append({
            "game_idx":  game_idx, "model": "B", "node_id": nid,
            "score":     round(float(proba_b[i]), 6),
            "rank":      int(np.argsort(proba_b)[::-1].tolist().index(i)) + 1,
            "is_winner": int(nid == winner_second_node),
        })
    return summary, node_rows


def _rank_summary_text(df_results: pd.DataFrame, df_nodes: pd.DataFrame,
                       num_players: int, k_values) -> str:
    lines = ["=" * 60,
             f"  RANKING VALIDATION SUMMARY",
             f"  {len(df_results)} games  |  {num_players} players each",
             "=" * 60]

    for tag, label in [("a", "Model A — First Settlement"),
                       ("b", "Model B — Second Settlement")]:
        lines.append(f"\n  {label}")
        lines.append("  " + "-" * 46)
        rank_col = f"model_{tag}_winner_rank"
        lines.append(f"  {'Mean Rank':<24}: {df_results[rank_col].mean():.3f}")
        for k in k_values:
            col = f"model_{tag}_p@{k}"
            p   = df_results[col].mean()
            lines.append(f"  {'Precision@' + str(k):<24}: {p:.4f}  ({p*100:.1f}%)")
        sub = df_nodes[df_nodes["model"] == tag.upper()]
        if roc_auc_score is not None and sub["is_winner"].nunique() == 2:
            auc = roc_auc_score(sub["is_winner"], sub["score"])
            lines.append(f"  {'ROC-AUC':<24}: {auc:.4f}")
        rank_dist = df_results[rank_col].value_counts().sort_index()
        lines.append(f"\n  Rank distribution (rank → count):")
        for shown, (rank, count) in enumerate(rank_dist.items(), 1):
            pct = count / len(df_results) * 100
            lines.append(f"    Rank {rank:>3}: {count:>4}  ({pct:.1f}%)")
            if shown >= 10:
                break

    lines.append(f"\n  Avg game length: {df_results['game_turns'].mean():.1f} turns")
    lines.append("=" * 60)
    return "\n".join(lines)


def ranking_validation(
    model_a, feat_a, model_b, feat_b,
    out_dir: Path, tag: str,
    num_games: int = 100,
    num_players: int = 4,
    k_values: Sequence[int] = (1, 3, 5),
    seed: int = 42,
    verbose: bool = True,
) -> Dict:
    """Stage 1 — rank-based validation (no in-game decision making)."""
    random.seed(seed)
    np.random.seed(seed)

    out_dir.mkdir(parents=True, exist_ok=True)
    all_colors = [Color.RED, Color.BLUE, Color.ORANGE, Color.WHITE]
    if num_players > len(all_colors):
        raise ValueError(f"max {len(all_colors)} players")
    player_colors = all_colors[:num_players]

    print(f"\n{'═' * 70}\n  STAGE 1 — Ranking validation  ({num_games} games)\n{'═' * 70}")
    summaries, node_rows, skipped = [], [], 0
    t0 = time.time()

    if verbose:
        print(f"  {'Game':>5}  {'Skip':>5}  {'A_Rank':>7}  {'B_Rank':>7}  "
              f"{'A_P@1':>6}  {'B_P@1':>6}  {'Turns':>6}  {'Elapsed':>8}")
        print("  " + "-" * 64)

    for i in range(num_games):
        s, nrows = _validate_game_rank(
            i + 1, model_a, feat_a, model_b, feat_b,
            player_colors, k_values,
        )
        if s is None:
            skipped += 1
        else:
            summaries.append(s)
            node_rows.extend(nrows)
        if verbose:
            if s:
                el = time.time() - t0
                print(f"  {i+1:>5}  {skipped:>5}  {s['model_a_winner_rank']:>7}  "
                      f"{s['model_b_winner_rank']:>7}  "
                      f"{s['model_a_p@1']:>6}  {s['model_b_p@1']:>6}  "
                      f"{s['game_turns']:>6}  {el:>7.1f}s")
            else:
                print(f"  {i+1:>5}  {skipped:>5}  {'SKIP':>7}  {'SKIP':>7}")

    total = time.time() - t0
    print(f"\n  Completed in {total:.1f}s  Valid: {len(summaries)}  Skipped: {skipped}")

    if not summaries:
        print("[ERROR] No valid games — check models.")
        return {"results": None, "nodes": None}

    df_results = pd.DataFrame(summaries)
    df_nodes   = pd.DataFrame(node_rows)

    res_path   = out_dir / f"{tag}__ranking_results.csv"
    nodes_path = out_dir / f"{tag}__ranking_per_node_scores.csv"
    summ_path  = out_dir / f"{tag}__ranking_summary.txt"
    df_results.to_csv(res_path, index=False)
    df_nodes.to_csv(nodes_path, index=False)
    summ_text = _rank_summary_text(df_results, df_nodes, num_players, k_values)
    print("\n" + summ_text)
    summ_path.write_text(summ_text + f"\n\nNum games: {num_games}\nSeed: {seed}\n"
                                     f"Runtime: {total:.1f}s\n")
    print(f"\nSaved:\n  {res_path.name}\n  {nodes_path.name}\n  {summ_path.name}")
    return {"results": df_results, "nodes": df_nodes, "summary": summ_text}


# ════════════════════════════════════════════════════════════════════════════
# ████████████████████████████████████████████████████████████████████████████
# STAGE 2 — In-game evaluation (evaluate_model.py)
# ████████████████████████████████████████████████████████████████████████████
# ════════════════════════════════════════════════════════════════════════════
def _make_fallback_simple(color, fallback_bot: str):
    if fallback_bot == "value_function":
        try:
            from catanatron.players.value import ValueFunctionPlayer
            return ValueFunctionPlayer(color)
        except Exception:
            pass
    return WeightedRandomPlayer(color)


class _MLOpeningPlayer(Player):
    is_bot = True

    def __init__(self, color, model_a, feat_a, model_b, feat_b, fallback_bot: str):
        super().__init__(color)
        self.model_a, self.feat_a = model_a, feat_a
        self.model_b, self.feat_b = model_b, feat_b
        self.fallback = _make_fallback_simple(color, fallback_bot)
        self._settlements_placed = 0
        self.opening_log = []

    def reset_state(self):
        self._settlements_placed = 0
        self.opening_log = []

    def decide(self, game, playable_actions):
        if game.state.is_initial_build_phase:
            settle = [a for a in playable_actions
                      if a.action_type == ActionType.BUILD_SETTLEMENT]
            if settle:
                return self._pick(game, settle)
            return random.choice(playable_actions)
        return self.fallback.decide(game, playable_actions)

    def _pick(self, game, settle_actions):
        ct_board  = game.state.board
        my_board  = board_from_catanatron(ct_board)
        extractor = FeatureExtractor(my_board)
        opp_nodes = [str(nid) for nid, (color, _) in ct_board.buildings.items()
                     if color != self.color]
        candidates = [str(a.value) for a in settle_actions]

        if self._settlements_placed == 0:
            rows = [extractor.extract_node_features(nid, opponents_placed=opp_nodes)
                    for nid in candidates]
            df = pd.DataFrame(rows).drop(columns=["node_id"], errors="ignore")
            df = df.reindex(columns=self.feat_a, fill_value=0)
            proba = self.model_a.predict_proba(df.values)[:, 1]
        else:
            my_first = next((str(nid) for nid, (color, _) in ct_board.buildings.items()
                             if color == self.color), None)
            if my_first is None:
                return random.choice(settle_actions)
            rows = [extractor.extract_node_features_second(
                        node_id=nid,
                        first_node_id=my_first,
                        opponents_placed_all=opp_nodes,
                    ) for nid in candidates]
            df = pd.DataFrame(rows).drop(columns=["node_id"], errors="ignore")
            df = df.reindex(columns=self.feat_b, fill_value=0)
            proba = self.model_b.predict_proba(df.values)[:, 1]

        best = int(np.argmax(proba))
        self.opening_log.append({
            "turn": self._settlements_placed + 1,
            "chosen_node":  candidates[best],
            "chosen_score": float(proba[best]),
            "num_candidates": len(candidates),
        })
        self._settlements_placed += 1
        return settle_actions[best]


class _RandomOpeningPlayer(Player):
    is_bot = True

    def __init__(self, color, fallback_bot: str):
        super().__init__(color)
        self.fallback = _make_fallback_simple(color, fallback_bot)

    def decide(self, game, playable_actions):
        if game.state.is_initial_build_phase:
            settle = [a for a in playable_actions
                      if a.action_type == ActionType.BUILD_SETTLEMENT]
            if settle:
                return random.choice(settle)
            return random.choice(playable_actions)
        return self.fallback.decide(game, playable_actions)


def _run_eval_game(game_idx, focal_factory, focal_color, player_colors, fallback_bot):
    players, focal_player = [], None
    for c in player_colors:
        if c == focal_color:
            p = focal_factory(c)
            focal_player = p
        else:
            p = _make_fallback_simple(c, fallback_bot)
        players.append(p)

    game = Game(players)
    try:
        game.play()
    except Exception as e:
        return {"game_idx": game_idx, "error": str(e),
                "focal_won": False, "winner": None, "turns": 0, "focal_vp": 0}

    winner = game.winning_color()
    row = {
        "game_idx":  game_idx,
        "winner":    str(winner) if winner else "None",
        "focal_won": winner == focal_color,
        "turns":     game.state.num_turns,
        "focal_vp":  _get_vp(game, focal_color),
    }
    if isinstance(focal_player, _MLOpeningPlayer) and focal_player.opening_log:
        for i, entry in enumerate(focal_player.opening_log, 1):
            row[f"open{i}_node"]   = entry["chosen_node"]
            row[f"open{i}_score"]  = round(entry["chosen_score"], 4)
            row[f"open{i}_ncands"] = entry["num_candidates"]
        focal_player.reset_state()
    return row


def _eval_summary(df, label, num_players):
    n = len(df)
    n_valid  = (df["winner"] != "None").sum()
    win_rate = df["focal_won"].mean()
    baseline = 1.0 / num_players
    ci_lo, ci_hi = _wilson_ci(win_rate, n)
    lines = [
        "=" * 60, f"  {label}", "=" * 60,
        f"  Games           : {n}  (valid: {n_valid})",
        f"  Players         : {num_players}",
        f"  Baseline (1/N)  : {baseline:.4f}  ({baseline*100:.1f}%)",
        f"  Focal win rate  : {win_rate:.4f}  ({win_rate*100:.1f}%)",
        f"  95% Wilson CI   : [{ci_lo*100:.1f}%, {ci_hi*100:.1f}%]",
        f"  Lift over base  : {(win_rate - baseline)*100:+.1f} pp",
        f"  Avg focal VP    : {df['focal_vp'].mean():.2f}",
        f"  Avg game turns  : {df['turns'].mean():.1f}",
    ]
    return "\n".join(lines)


def ingame_evaluation(
    model_a, feat_a, model_b, feat_b,
    out_dir: Path, tag: str,
    num_games: int = 100,
    num_players: int = 4,
    fallback_bot: str = "weighted_random",
    run_control: bool = True,
    seed: int = 42,
    ml_color: Color = Color.RED,
) -> Dict:
    """Stage 2 — focal-player win-rate evaluation with optional control."""
    random.seed(seed)
    np.random.seed(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_colors = [Color.RED, Color.BLUE, Color.ORANGE, Color.WHITE]
    player_colors = all_colors[:num_players]

    print(f"\n{'═' * 70}\n  STAGE 2 — In-game evaluation  "
          f"({num_games} ML games{', + control' if run_control else ''})\n{'═' * 70}")

    # ── ML run ──
    ml_factory = lambda c: _MLOpeningPlayer(c, model_a, feat_a, model_b, feat_b, fallback_bot)
    rows_ml, t0 = [], time.time()
    for i in range(num_games):
        rows_ml.append(_run_eval_game(i + 1, ml_factory, ml_color, player_colors, fallback_bot))
        if (i + 1) % max(1, num_games // 10) == 0:
            wr = np.mean([r["focal_won"] for r in rows_ml])
            print(f"  ML  game {i+1:>4}/{num_games}  wr={wr:.3f}  "
                  f"elapsed={time.time()-t0:.1f}s")
    df_ml = pd.DataFrame(rows_ml)
    ml_path = out_dir / f"{tag}__ingame_results_ml.csv"
    df_ml.to_csv(ml_path, index=False)

    # ── Control ──
    df_ctrl = None
    ctrl_summary_text = None
    if run_control:
        ctrl_factory = lambda c: _RandomOpeningPlayer(c, fallback_bot)
        rows_ctrl, t0 = [], time.time()
        for i in range(num_games):
            rows_ctrl.append(_run_eval_game(i + 1, ctrl_factory, ml_color, player_colors, fallback_bot))
            if (i + 1) % max(1, num_games // 10) == 0:
                wr = np.mean([r["focal_won"] for r in rows_ctrl])
                print(f"  CTL game {i+1:>4}/{num_games}  wr={wr:.3f}  "
                      f"elapsed={time.time()-t0:.1f}s")
        df_ctrl = pd.DataFrame(rows_ctrl)
        ctrl_path = out_dir / f"{tag}__ingame_results_control.csv"
        df_ctrl.to_csv(ctrl_path, index=False)

    # ── Summary ──
    ml_summary = _eval_summary(df_ml, "ML OPENING PLAYER (Model A + Model B)", num_players)
    print("\n" + ml_summary)
    extra_lines = []
    if df_ctrl is not None:
        ctrl_summary_text = _eval_summary(df_ctrl, "CONTROL — RANDOM OPENINGS", num_players)
        print("\n" + ctrl_summary_text)
        try:
            from scipy.stats import fisher_exact
            ml_w, ctrl_w = df_ml["focal_won"].sum(), df_ctrl["focal_won"].sum()
            _, p = fisher_exact([[ml_w, num_games - ml_w],
                                  [ctrl_w, num_games - ctrl_w]])
            diff = df_ml["focal_won"].mean() - df_ctrl["focal_won"].mean()
            extra_lines.append("\n" + "=" * 60)
            extra_lines.append("  ML vs CONTROL")
            extra_lines.append("=" * 60)
            extra_lines.append(f"  Win-rate difference : {diff*100:+.2f} pp")
            extra_lines.append(f"  Fisher exact p-value: {p:.4f}")
            extra_lines.append("  Result              : "
                               + ("SIGNIFICANT (p<0.05)" if p < 0.05 else "not significant"))
            print("\n".join(extra_lines))
        except ImportError:
            extra_lines.append("\n[warn] scipy not installed — no Fisher test.")

    summ_path = out_dir / f"{tag}__ingame_summary.txt"
    with open(summ_path, "w") as fh:
        fh.write(ml_summary + "\n")
        if ctrl_summary_text:
            fh.write("\n" + ctrl_summary_text + "\n")
        for ln in extra_lines:
            fh.write(ln + "\n")

    print(f"\nSaved:\n  {ml_path.name}"
          + (f"\n  {ml_path.with_name(tag + '__ingame_results_control.csv').name}" if df_ctrl is not None else "")
          + f"\n  {summ_path.name}")
    return {"ml": df_ml, "control": df_ctrl, "summary": ml_summary}


# ════════════════════════════════════════════════════════════════════════════
# ████████████████████████████████████████████████████████████████████████████
# STAGE 3 — Tiered evaluation (evaluate_full.py)
# ████████████████████████████████████████████████████████████████████████████
# ════════════════════════════════════════════════════════════════════════════
def _try_import(modpath, classname):
    try:
        mod = __import__(modpath, fromlist=[classname])
        return getattr(mod, classname)
    except Exception:
        return None


_BOT_REGISTRY_LAZY = None
_BOT_PRETTY = {
    "R":  "RandomPlayer",
    "W":  "WeightedRandomPlayer",
    "S":  "SimplePlayer",
    "VP": "VictoryPointPlayer",
    "F":  "ValueFunctionPlayer",
    "AB": "AlphaBetaPlayer",
}


def _bot_registry():
    """Lazily build registry — avoids unnecessary imports at module load."""
    global _BOT_REGISTRY_LAZY
    if _BOT_REGISTRY_LAZY is not None:
        return _BOT_REGISTRY_LAZY
    reg = {
        "R":  _try_import("catanatron.models.player", "RandomPlayer"),
        "W":  WeightedRandomPlayer,
        "S":  _try_import("catanatron.models.player", "SimplePlayer"),
        "VP": (_try_import("catanatron.players.search",   "VictoryPointPlayer")
               or _try_import("catanatron.players.playouts", "VictoryPointPlayer")),
        "F":  (_try_import("catanatron_experimental.machine_learning.players.value",
                           "ValueFunctionPlayer")
               or _try_import("catanatron_experimental.value", "ValueFunctionPlayer")
               or _try_import("catanatron.players.value",  "ValueFunctionPlayer")),
        "AB": (_try_import("catanatron_experimental.machine_learning.players.minimax",
                           "AlphaBetaPlayer")
               or _try_import("catanatron_experimental.minimax", "AlphaBetaPlayer")
               or _try_import("catanatron.players.minimax", "AlphaBetaPlayer")),
    }
    _BOT_REGISTRY_LAZY = reg
    return reg


def _make_bot(code: str, color):
    cls = _bot_registry().get(code)
    if cls is None:
        return WeightedRandomPlayer(color)
    try:
        return cls(color)
    except TypeError:
        return cls(color, 2)


class _FocalPlayer(Player):
    is_bot = True

    def __init__(self, color, model_a, feat_a, model_b, feat_b,
                 use_a: bool, use_b: bool, fallback_code: str):
        super().__init__(color)
        self.model_a, self.feat_a = model_a, feat_a
        self.model_b, self.feat_b = model_b, feat_b
        self.use_a, self.use_b = use_a, use_b
        self.fallback = _make_bot(fallback_code, color)
        self._settlements_placed = 0
        self.opening_log = []

    def decide(self, game, playable_actions):
        if game.state.is_initial_build_phase:
            settle = [a for a in playable_actions
                      if a.action_type == ActionType.BUILD_SETTLEMENT]
            if settle:
                if self._settlements_placed == 0:
                    chosen = self._pick_first(game, settle) if self.use_a \
                             else random.choice(settle)
                else:
                    chosen = self._pick_second(game, settle) if self.use_b \
                             else random.choice(settle)
                self._settlements_placed += 1
                return chosen
            return random.choice(playable_actions)
        return self.fallback.decide(game, playable_actions)

    def _pick_first(self, game, settle_actions):
        ct_board = game.state.board
        my_board = board_from_catanatron(ct_board)
        extractor = FeatureExtractor(my_board)
        opp_nodes = [str(nid) for nid, (color, _) in ct_board.buildings.items()
                     if color != self.color]
        candidates = [str(a.value) for a in settle_actions]
        rows = [extractor.extract_node_features(nid, opponents_placed=opp_nodes)
                for nid in candidates]
        df = pd.DataFrame(rows).drop(columns=["node_id"], errors="ignore")
        df = df.reindex(columns=self.feat_a, fill_value=0)
        proba = self.model_a.predict_proba(df.values)[:, 1]
        best = int(np.argmax(proba))
        self.opening_log.append({"turn": 1, "node": candidates[best],
                                 "score": float(proba[best]),
                                 "ncands": len(candidates)})
        return settle_actions[best]

    def _pick_second(self, game, settle_actions):
        ct_board = game.state.board
        my_board = board_from_catanatron(ct_board)
        extractor = FeatureExtractor(my_board)
        opp_nodes = [str(nid) for nid, (color, _) in ct_board.buildings.items()
                     if color != self.color]
        my_first = next((str(nid) for nid, (color, _) in ct_board.buildings.items()
                         if color == self.color), None)
        if my_first is None:
            return random.choice(settle_actions)
        candidates = [str(a.value) for a in settle_actions]
        rows = [extractor.extract_node_features_second(
                    node_id=nid,
                    first_node_id=my_first,
                    opponents_placed_all=opp_nodes,
                ) for nid in candidates]
        df = pd.DataFrame(rows).drop(columns=["node_id"], errors="ignore")
        df = df.reindex(columns=self.feat_b, fill_value=0)
        proba = self.model_b.predict_proba(df.values)[:, 1]
        best = int(np.argmax(proba))
        self.opening_log.append({"turn": 2, "node": candidates[best],
                                 "score": float(proba[best]),
                                 "ncands": len(candidates)})
        return settle_actions[best]


_ABLATION_FLAGS = {
    "BOTH":    (True,  True),
    "A_ONLY":  (True,  False),
    "B_ONLY":  (False, True),
    "CONTROL": (False, False),
}
_ARM_ORDER = ["BOTH", "A_ONLY", "B_ONLY", "CONTROL"]


def _run_tier_game(game_idx, arm_label, tier_bot_code, models,
                   player_colors, rng: random.Random):
    model_a, feat_a, model_b, feat_b = models
    focal_color = rng.choice(player_colors)
    use_a, use_b = _ABLATION_FLAGS[arm_label]
    focal = _FocalPlayer(focal_color, model_a, feat_a, model_b, feat_b,
                         use_a=use_a, use_b=use_b, fallback_code=tier_bot_code)

    players = []
    for c in player_colors:
        if c == focal_color:
            players.append(focal)
        else:
            players.append(_make_bot(tier_bot_code, c))

    game = Game(players)
    try:
        game.play()
    except Exception as e:
        return {"arm": arm_label, "tier_bot": tier_bot_code, "game_idx": game_idx,
                "error": str(e), "focal_won": False,
                "focal_color": str(focal_color), "winner": "ERROR",
                "turns": 0, "focal_vp": 0}

    winner = game.winning_color()
    row = {
        "arm":         arm_label,
        "tier_bot":    tier_bot_code,
        "game_idx":    game_idx,
        "focal_color": str(focal_color).replace("Color.", ""),
        "focal_seat":  player_colors.index(focal_color) + 1,
        "winner":      str(winner).replace("Color.", "") if winner else "None",
        "focal_won":   winner == focal_color,
        "turns":       game.state.num_turns,
        "focal_vp":    _get_vp(game, focal_color),
    }
    for i, entry in enumerate(focal.opening_log, 1):
        row[f"open{i}_node"]   = entry["node"]
        row[f"open{i}_score"]  = round(entry["score"], 4)
        row[f"open{i}_ncands"] = entry["ncands"]
    return row


def _summarize_arm(df, arm_label, tier_bot, num_players):
    n = len(df)
    n_valid = (df["winner"] != "ERROR").sum()
    wr = df["focal_won"].mean()
    lo, hi = _wilson_ci(wr, n)
    return {
        "tier_bot":     tier_bot,
        "arm":          arm_label,
        "n_games":      n,
        "n_valid":      int(n_valid),
        "win_rate":     wr,
        "ci_low":       lo,
        "ci_high":      hi,
        "lift_vs_base": wr - (1.0 / num_players),
        "avg_vp":       df["focal_vp"].mean(),
        "avg_turns":    df["turns"].mean(),
    }


def _render_tier_summary(tier_label, tier_bot, arm_stats, comparisons,
                         num_games, num_players):
    lines = ["=" * 70,
             f"  TIER: {tier_label}   ({_BOT_PRETTY.get(tier_bot, tier_bot)})",
             f"  {num_games} games per arm | seat randomised | "
             f"opponents & fallback = {tier_bot}",
             "=" * 70, "",
             f"  {'Arm':<10} {'WinRate':>9} {'95% CI':>18} "
             f"{'Lift':>8} {'AvgVP':>7} {'AvgTurns':>9}",
             "  " + "-" * 64]
    for s in arm_stats:
        ci_str = f"[{s['ci_low']*100:>4.1f}, {s['ci_high']*100:>4.1f}]"
        lines.append(f"  {s['arm']:<10} {s['win_rate']*100:>8.1f}% "
                     f"{ci_str:>18} {s['lift_vs_base']*100:>+7.1f} "
                     f"{s['avg_vp']:>7.2f} {s['avg_turns']:>9.1f}")
    lines.append("")
    lines.append(f"  {'Pairwise comparison':<25} {'Diff (pp)':>10} "
                 f"{'p-value':>10}  {'Verdict':>15}")
    lines.append("  " + "-" * 64)
    for name, info in comparisons.items():
        verdict = "SIG (p<0.05)" if info["p"] < 0.05 else "n.s."
        lines.append(f"  {name:<25} {info['diff']*100:>+9.1f}  "
                     f"{info['p']:>9.4f}  {verdict:>15}")
    by_arm = {s["arm"]: s for s in arm_stats}
    a_lift   = by_arm["A_ONLY"]["win_rate"]  - by_arm["CONTROL"]["win_rate"]
    b_lift   = by_arm["B_ONLY"]["win_rate"]  - by_arm["CONTROL"]["win_rate"]
    both_lift= by_arm["BOTH"]["win_rate"]    - by_arm["CONTROL"]["win_rate"]
    lines.append("")
    lines.append(f"  Model A marginal lift : {a_lift*100:+.1f} pp")
    lines.append(f"  Model B marginal lift : {b_lift*100:+.1f} pp")
    lines.append(f"  Combined (BOTH) lift  : {both_lift*100:+.1f} pp")
    lines.append(f"  Synergy (BOTH − A−B)  : {(both_lift - a_lift - b_lift)*100:+.1f} pp")
    return "\n".join(lines)


def tiered_evaluation(
    model_a, feat_a, model_b, feat_b,
    out_dir: Path, tag: str,
    num_games: int = 200,
    num_players: int = 4,
    tiers: Sequence[Tuple[str, str]] = (
        ("T1_random",          "R"),
        ("T2_weighted_random", "W"),
        ("T3_victory_point",   "VP"),
        ("T4_value_function",  "F"),
        ("T5_alphabeta",       "AB"),
    ),
    seed: int = 42,
) -> Dict:
    """Stage 3 — multi-tier ablation. CSVs per tier per arm + cross-tier table."""
    random.seed(seed)
    np.random.seed(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_colors = [Color.RED, Color.BLUE, Color.ORANGE, Color.WHITE]
    player_colors = all_colors[:num_players]
    models = (model_a, feat_a, model_b, feat_b)

    reg = _bot_registry()
    active_tiers   = [(l, c) for l, c in tiers if reg.get(c) is not None]
    skipped_tiers  = [(l, c) for l, c in tiers if reg.get(c) is None]

    print(f"\n{'═' * 70}\n  STAGE 3 — Tiered evaluation  "
          f"({num_games}/arm × {len(_ARM_ORDER)} arms × {len(active_tiers)} tiers)\n{'═' * 70}")
    print(f"  Tiers active : "
          + ", ".join(f"{l}({c})" for l, c in active_tiers))
    if skipped_tiers:
        print(f"  Tiers skipped (bot missing): "
              + ", ".join(f"{l}({c})" for l, c in skipped_tiers))

    try:
        from scipy.stats import fisher_exact
        def _fisher(df_a, df_b):
            wa, na = df_a["focal_won"].sum(), len(df_a)
            wb, nb = df_b["focal_won"].sum(), len(df_b)
            _, p = fisher_exact([[wa, na - wa], [wb, nb - wb]])
            return p
    except ImportError:
        print("[warn] scipy not installed — p-values will be NaN.")
        _fisher = lambda a, b: float("nan")

    all_stats, all_summaries = [], []

    for tier_label, tier_bot in active_tiers:
        print("\n" + "█" * 70)
        print(f"█  TIER: {tier_label}  ({_BOT_PRETTY.get(tier_bot, tier_bot)})")
        print("█" * 70)
        tier_dir = out_dir / tier_label
        tier_dir.mkdir(parents=True, exist_ok=True)

        tier_results = {}
        for arm in _ARM_ORDER:
            print(f"\n  Arm: {arm}")
            rng = random.Random(seed)
            rows, t0 = [], time.time()
            for i in range(num_games):
                rows.append(_run_tier_game(i + 1, arm, tier_bot, models, player_colors, rng))
                if (i + 1) % max(1, num_games // 5) == 0:
                    wr = np.mean([r["focal_won"] for r in rows])
                    print(f"    [{arm}] Game {i+1:>4}/{num_games}  "
                          f"win_rate={wr:.3f}  elapsed={time.time()-t0:.1f}s")
            df = pd.DataFrame(rows)
            csv_path = tier_dir / f"{tag}__tiered_{tier_label}_{arm}.csv"
            df.to_csv(csv_path, index=False)
            tier_results[arm] = df
            print(f"    Saved {csv_path.name} ({len(df)} rows, {time.time()-t0:.1f}s)")

        arm_stats = [_summarize_arm(tier_results[a], a, tier_bot, num_players)
                     for a in _ARM_ORDER]
        comparisons = {}
        for name, x, y in [("BOTH vs CONTROL",   "BOTH",   "CONTROL"),
                           ("A_ONLY vs CONTROL", "A_ONLY", "CONTROL"),
                           ("B_ONLY vs CONTROL", "B_ONLY", "CONTROL"),
                           ("A_ONLY vs B_ONLY",  "A_ONLY", "B_ONLY")]:
            diff = tier_results[x]["focal_won"].mean() - tier_results[y]["focal_won"].mean()
            p    = _fisher(tier_results[x], tier_results[y])
            comparisons[name] = {"diff": diff, "p": p}

        tier_text = _render_tier_summary(tier_label, tier_bot, arm_stats,
                                          comparisons, num_games, num_players)
        print("\n" + tier_text)
        (tier_dir / f"{tag}__tiered_{tier_label}_summary.txt").write_text(tier_text + "\n")
        all_stats.extend(arm_stats)
        all_summaries.append(tier_text)

    # Cross-tier
    lines = ["=" * 78,
             "  CROSS-TIER COMPARISON — focal player win rate (%)",
             "=" * 78, ""]
    if all_stats:
        df_stats = pd.DataFrame(all_stats)
        pivot_wr = df_stats.pivot(index="tier_bot", columns="arm", values="win_rate")
        pivot_wr = pivot_wr.reindex(index=[c for _, c in active_tiers], columns=_ARM_ORDER)
        header = f"  {'Tier (opponents)':<24}" + "".join(f"{a:>10}" for a in _ARM_ORDER)
        lines.append(header)
        lines.append("  " + "-" * 64)
        for code in pivot_wr.index:
            row = f"  {_BOT_PRETTY.get(code, code):<24}"
            for arm in _ARM_ORDER:
                v = pivot_wr.loc[code, arm]
                row += f"{v*100:>9.1f}%"
            lines.append(row)
        lines.append("")
        lines.append(f"  Chance baseline = {100/num_players:.1f}%  (1 / {num_players} players)")
    cross_text = "\n".join(lines)
    print("\n\n" + cross_text)

    cross_summ = out_dir / f"{tag}__tiered_all_tiers_summary.txt"
    with open(cross_summ, "w") as fh:
        for t in all_summaries:
            fh.write(t + "\n\n")
        fh.write(cross_text + "\n")

    stats_csv = out_dir / f"{tag}__tiered_all_tiers_stats.csv"
    pd.DataFrame(all_stats).to_csv(stats_csv, index=False)
    print(f"\nSaved:\n  {cross_summ.name}\n  {stats_csv.name}")
    return {"stats": pd.DataFrame(all_stats),
            "summary": cross_text,
            "tier_summaries": all_summaries}


# ════════════════════════════════════════════════════════════════════════════
# ████████████████████████████████████████████████████████████████████████████
# STAGE 4 — Head-to-head vs AlphaBeta (ab_benchmark.py)
# ████████████████████████████████████████████████████████████████████████████
# ════════════════════════════════════════════════════════════════════════════
class _MLPlayerH2H(Player):
    """ML opening + AlphaBeta mid-game (matches ab_benchmark.py exactly)."""

    def __init__(self, color, model_a, feat_a, model_b, feat_b,
                 ab_depth: int, ab_value_fn: str):
        super().__init__(color)
        self.model_a, self.feat_a = model_a, feat_a
        self.model_b, self.feat_b = model_b, feat_b
        if _AB_BUILTIN is None:
            raise RuntimeError(
                "AlphaBetaPlayer unavailable; head-to-head stage needs catanatron's minimax.")
        self._fallback = _AB_BUILTIN(
            color, depth=ab_depth, prunning=True,
            value_fn_builder_name=ab_value_fn,
        )
        self._my_settlements_placed = 0

    def reset_state(self):
        self._my_settlements_placed = 0

    def decide(self, game: Game, playable_actions: Iterable):
        actions = list(playable_actions)
        settle_actions = [a for a in actions
                          if a.action_type == ActionType.BUILD_SETTLEMENT]
        if (not settle_actions
                or not game.state.is_initial_build_phase
                or self._my_settlements_placed >= 2):
            return self._fallback.decide(game, actions)

        try:
            my_board  = board_from_catanatron(game.state.board)
            extractor = FeatureExtractor(my_board)
        except Exception:
            return self._fallback.decide(game, actions)

        cand_node_ids = [str(a.value) for a in settle_actions]
        my_color_int = _color_to_int(self.color)
        opp_placed = [
            nid for nid, node in my_board.nodes.items()
            if node.owner is not None and node.owner != my_color_int
        ]

        if self._my_settlements_placed == 0:
            rows = [extractor.extract_node_features(nid, opponents_placed=opp_placed)
                    for nid in cand_node_ids]
            df = pd.DataFrame(rows).reindex(columns=self.feat_a, fill_value=0)
            proba = self.model_a.predict_proba(df.values)[:, 1]
        else:
            our_nodes = [nid for nid, node in my_board.nodes.items()
                         if node.owner == my_color_int]
            if len(our_nodes) != 1:
                return self._fallback.decide(game, actions)
            first_node = our_nodes[0]
            rows = [extractor.extract_node_features_second(
                        node_id=nid,
                        first_node_id=first_node,
                        opponents_placed_all=opp_placed,
                    ) for nid in cand_node_ids]
            df = pd.DataFrame(rows).reindex(columns=self.feat_b, fill_value=0)
            proba = self.model_b.predict_proba(df.values)[:, 1]

        best_idx = int(np.argmax(proba))
        self._my_settlements_placed += 1
        return settle_actions[best_idx]


def headtohead_ab(
    model_a, feat_a, model_b, feat_b,
    out_dir: Path, tag: str,
    num_games: int = 100,
    ab_depth: int = 2,
    ab_value_fn: str = "base_fn",
    seed: int = 42,
    verbose: bool = True,
) -> Dict:
    """Stage 4 — 1× ML vs 3× AlphaBeta, seat rotated. CSVs prefixed with tag."""
    if _AB_BUILTIN is None:
        print("[skip] Stage 4: catanatron.players.minimax.AlphaBetaPlayer not importable.")
        return {"results": None, "summary": "skipped — no AlphaBetaPlayer"}

    random.seed(seed)
    np.random.seed(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_colors = [Color.RED, Color.BLUE, Color.ORANGE, Color.WHITE]
    print(f"\n{'═' * 70}\n  STAGE 4 — Head-to-head: ML vs 3× AlphaBeta  "
          f"(depth={ab_depth}, {num_games} games)\n{'═' * 70}")
    if verbose:
        print(f"  {'Game':>5}  {'Seat':>5}  {'Winner':>9}  {'ML VP':>6}  "
              f"{'BestOpp':>8}  {'Turns':>6}  {'Time':>7}  {'Elapsed':>8}")
        print("  " + "-" * 70)

    results, t_start = [], time.time()
    for game_idx in range(1, num_games + 1):
        ml_seat = (game_idx - 1) % 4
        ml_color = all_colors[ml_seat]
        players = []
        for i, c in enumerate(all_colors):
            if i == ml_seat:
                players.append(_MLPlayerH2H(c, model_a, feat_a, model_b, feat_b,
                                             ab_depth, ab_value_fn))
            else:
                players.append(_AB_BUILTIN(c, depth=ab_depth, prunning=True,
                                            value_fn_builder_name=ab_value_fn))
        game = Game(players)
        t_game = time.time()
        try:
            game.play()
        except Exception as e:
            print(f"  [warn] game {game_idx} crashed: {e}; skipping")
            continue
        dt = time.time() - t_game

        winner_color = game.winning_color()
        ml_won = (winner_color == ml_color)
        ps = game.state.player_state
        seating = list(game.state.colors)

        def _vp(color, key="VICTORY_POINTS"):
            seat = seating.index(color)
            return ps.get(f"P{seat}_{key}", 0)

        ml_vp    = _vp(ml_color)
        opp_vps  = [_vp(c) for c in seating if c != ml_color]
        best_opp = max(opp_vps) if opp_vps else 0
        ml_actual_vp = _vp(ml_color, "ACTUAL_VICTORY_POINTS")
        opp_actual_vps = [_vp(c, "ACTUAL_VICTORY_POINTS") for c in seating if c != ml_color]
        best_opp_actual = max(opp_actual_vps) if opp_actual_vps else 0

        row = {
            "game_idx":        game_idx,
            "ml_seat":         ml_seat,
            "ml_color":        ml_color.name,
            "winner_color":    winner_color.name if winner_color else "NONE",
            "ml_won":          int(ml_won),
            "ml_vp":           ml_vp,
            "best_opp_vp":     best_opp,
            "vp_diff":         ml_vp - best_opp,
            "ml_actual_vp":    ml_actual_vp,
            "best_opp_actual": best_opp_actual,
            "num_turns":       game.state.num_turns,
            "game_time_s":     round(dt, 2),
        }
        results.append(row)

        if verbose:
            elapsed = time.time() - t_start
            mark = "WIN " if ml_won else "    "
            wname = winner_color.name if winner_color else "-"
            print(f"  {game_idx:>5}  {ml_seat:>5}  {mark + wname:>9}  "
                  f"{ml_vp:>6}  {best_opp:>8}  {game.state.num_turns:>6}  "
                  f"{dt:>6.1f}s  {elapsed:>7.1f}s")

    total_time = time.time() - t_start
    if not results:
        print("[ERROR] No games recorded.")
        return {"results": None, "summary": "no games"}

    df = pd.DataFrame(results)
    res_path = out_dir / f"{tag}__headtohead_results.csv"
    df.to_csv(res_path, index=False)

    # Summary
    n        = len(df)
    wins     = int(df["ml_won"].sum())
    win_rate = wins / n
    ci_lo, ci_hi = _wilson_ci(win_rate, n)
    truncated = int((df["winner_color"] == "NONE").sum())
    decisive  = n - truncated
    if decisive > 0:
        d_wins = int(df[df["winner_color"] != "NONE"]["ml_won"].sum())
        d_rate = d_wins / decisive
        d_lo, d_hi = _wilson_ci(d_rate, decisive)
    else:
        d_wins, d_rate, d_lo, d_hi = 0, 0.0, 0.0, 0.0

    lines = ["=" * 60,
             "  HEAD-TO-HEAD SUMMARY  (ML vs 3× AlphaBeta)",
             "=" * 60,
             f"  Games played          : {n}",
             f"  Games decisive        : {decisive}  ({decisive/n*100:.0f}%)",
             f"  Games turn-truncated  : {truncated}  ({truncated/n*100:.0f}%, counted as losses)",
             "",
             f"  ML wins (all games)   : {wins}",
             f"  Win rate (all)        : {win_rate:.3f}  ({win_rate*100:.1f}%)",
             f"  Wilson 95% CI (all)   : [{ci_lo:.3f}, {ci_hi:.3f}]",
             "",
             f"  Win rate (decisive)   : {d_rate:.3f}  ({d_rate*100:.1f}%)",
             f"  Wilson 95% CI (dec.)  : [{d_lo:.3f}, {d_hi:.3f}]",
             f"  Random baseline       : 0.250  (4-player uniform)",
             "",
             f"  ML public VP  (mean ± std)  : {df['ml_vp'].mean():.2f} ± {df['ml_vp'].std():.2f}",
             f"  ML actual VP  (mean ± std)  : {df['ml_actual_vp'].mean():.2f} ± {df['ml_actual_vp'].std():.2f}",
             f"  Best opp public VP (mean)   : {df['best_opp_vp'].mean():.2f}",
             f"  Best opp actual VP (mean)   : {df['best_opp_actual'].mean():.2f}",
             f"  Mean VP differential        : {df['vp_diff'].mean():+.2f}",
             f"  Mean game length            : {df['num_turns'].mean():.1f} turns",
             f"  Mean game time              : {df['game_time_s'].mean():.1f} s",
             "",
             "  Per-seat win rate:"]
    for seat in sorted(df["ml_seat"].unique()):
        sub = df[df["ml_seat"] == seat]
        sw, sn = int(sub["ml_won"].sum()), len(sub)
        lines.append(f"    Seat {seat}: {sw}/{sn}  ({sw/sn*100:.1f}%)")
    lines.append("=" * 60)
    summ_text = "\n".join(lines)
    print("\n" + summ_text)

    summ_path = out_dir / f"{tag}__headtohead_summary.txt"
    summ_path.write_text(summ_text + f"\n\nSeed: {seed}\nRuntime: {total_time:.1f}s\n"
                                     f"AB depth: {ab_depth}\nAB value fn: {ab_value_fn}\n")
    print(f"\nSaved:\n  {res_path.name}\n  {summ_path.name}")
    return {"results": df, "summary": summ_text}


# ════════════════════════════════════════════════════════════════════════════
# ████████████████████████████████████████████████████████████████████████████
# Public entry point — call from notebook
# ████████████████████████████████████████████████████████████████████████████
# ════════════════════════════════════════════════════════════════════════════
def run_all_validations(
    model_dir: str | Path,
    model_a_glob: str = "xgb_full_mA*.pkl",
    model_b_glob: str = "xgb_full_mB*.pkl",
    output_dir: str | Path = "validation_runs",
    model_tag: Optional[str] = None,
    *,
    # Stage toggles + sizes
    stages: Sequence[str] = ("ranking", "ingame", "tiered", "headtohead"),
    num_games_rank: int = 100,
    num_games_eval: int = 100,
    num_games_tier: int = 200,
    num_games_h2h:  int = 100,
    # Shared options
    num_players: int = 4,
    seed: int = 42,
    # Stage-specific knobs
    k_values_rank: Sequence[int] = (1, 3, 5),
    eval_fallback_bot: str = "weighted_random",
    eval_run_control: bool = True,
    tier_list: Sequence[Tuple[str, str]] = (
        ("T1_random",          "R"),
        ("T2_weighted_random", "W"),
        ("T3_victory_point",   "VP"),
        ("T4_value_function",  "F"),
        ("T5_alphabeta",       "AB"),
    ),
    h2h_ab_depth: int = 2,
    h2h_ab_value_fn: str = "base_fn",
    verbose: bool = True,
) -> Dict:
    """
    Run all (or a subset of) validation stages for one pair of models.

    Parameters
    ----------
    model_dir : str | Path
        Directory containing the trained .pkl + feature_cols_*.json files.
    model_a_glob, model_b_glob : str
        Glob patterns picking the Model A / Model B file.
    output_dir : str | Path
        Where to drop all CSVs and summaries.
    model_tag : str | None
        Optional override for the output-filename prefix.
        Default derives from the glob + run folder, e.g. "xgb_run01".
    stages : sequence of str
        Subset of {"ranking", "ingame", "tiered", "headtohead"}.
    num_games_*: int
        Game counts per stage. The tiered stage runs this many games PER
        ABLATION ARM (4) PER TIER, so the total game count for that stage
        is num_games_tier × 4 × len(active_tiers).
    Other args mirror the original four scripts.

    Returns
    -------
    dict with one key per stage that was run. Each value is the dict
    returned by that stage's function.
    """
    # ── Resolve paths and tag ──
    model_dir = Path(model_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tag = _infer_model_tag(model_dir, model_a_glob, model_tag)

    stages = tuple(s.lower() for s in stages)
    bad = [s for s in stages if s not in {"ranking", "ingame", "tiered", "headtohead"}]
    if bad:
        raise ValueError(f"Unknown stage(s): {bad}")

    # ── Banner ──
    print("\n" + "▒" * 72)
    print(f"▒ Catan ML Validation Suite — tag = '{tag}'")
    print(f"▒ Model dir : {model_dir.resolve()}")
    print(f"▒ Output dir: {output_dir.resolve()}")
    print(f"▒ Stages    : {', '.join(stages)}")
    print("▒" * 72)

    # ── Load models once ──
    print("\nLoading models...")
    model_a, feat_a, ma_path = _load_model_and_features(model_dir, model_a_glob, "mA")
    model_b, feat_b, mb_path = _load_model_and_features(model_dir, model_b_glob, "mB")

    # Manifest so you can later identify which CSVs came from which models
    manifest = {
        "tag":          tag,
        "model_dir":    str(model_dir.resolve()),
        "model_a_file": ma_path.name,
        "model_b_file": mb_path.name,
        "num_features_a": len(feat_a),
        "num_features_b": len(feat_b),
        "stages_run":   list(stages),
        "seed":         seed,
        "num_players":  num_players,
    }
    (output_dir / f"{tag}__manifest.json").write_text(json.dumps(manifest, indent=2))

    results: Dict[str, Dict] = {}
    t_total = time.time()

    # ── Stage 1: ranking ──
    if "ranking" in stages:
        results["ranking"] = ranking_validation(
            model_a, feat_a, model_b, feat_b,
            out_dir     = output_dir,
            tag         = tag,
            num_games   = num_games_rank,
            num_players = num_players,
            k_values    = k_values_rank,
            seed        = seed,
            verbose     = verbose,
        )

    # ── Stage 2: in-game ──
    if "ingame" in stages:
        results["ingame"] = ingame_evaluation(
            model_a, feat_a, model_b, feat_b,
            out_dir       = output_dir,
            tag           = tag,
            num_games     = num_games_eval,
            num_players   = num_players,
            fallback_bot  = eval_fallback_bot,
            run_control   = eval_run_control,
            seed          = seed,
        )

    # ── Stage 3: tiered ──
    if "tiered" in stages:
        results["tiered"] = tiered_evaluation(
            model_a, feat_a, model_b, feat_b,
            out_dir     = output_dir / f"{tag}__tiered",
            tag         = tag,
            num_games   = num_games_tier,
            num_players = num_players,
            tiers       = tier_list,
            seed        = seed,
        )

    # ── Stage 4: head-to-head ──
    if "headtohead" in stages:
        results["headtohead"] = headtohead_ab(
            model_a, feat_a, model_b, feat_b,
            out_dir      = output_dir,
            tag          = tag,
            num_games    = num_games_h2h,
            ab_depth     = h2h_ab_depth,
            ab_value_fn  = h2h_ab_value_fn,
            seed         = seed,
            verbose      = verbose,
        )

    # ── Final banner ──
    total = time.time() - t_total
    print("\n" + "▒" * 72)
    print(f"▒ All stages complete in {total/60:.1f} min "
          f"(tag = '{tag}')")
    print(f"▒ Files saved with prefix '{tag}__' under {output_dir}/")
    print("▒" * 72 + "\n")
    return results


# ════════════════════════════════════════════════════════════════════════════
# CLI fallback (so it's also runnable as a script)
# ════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="Run all Catan ML validations.")
    p.add_argument("--model-dir",  default="results/run_01/model")
    p.add_argument("--model-a",    default="xgb_full_mA*.pkl")
    p.add_argument("--model-b",    default="xgb_full_mB*.pkl")
    p.add_argument("--output-dir", default="validation_runs")
    p.add_argument("--tag",        default=None)
    p.add_argument("--stages",     nargs="+",
                   default=["ranking", "ingame", "tiered", "headtohead"])
    p.add_argument("--n-rank", type=int, default=100)
    p.add_argument("--n-eval", type=int, default=100)
    p.add_argument("--n-tier", type=int, default=200)
    p.add_argument("--n-h2h",  type=int, default=100)
    p.add_argument("--seed",   type=int, default=42)
    args = p.parse_args()

    run_all_validations(
        model_dir       = args.model_dir,
        model_a_glob    = args.model_a,
        model_b_glob    = args.model_b,
        output_dir      = args.output_dir,
        model_tag       = args.tag,
        stages          = args.stages,
        num_games_rank  = args.n_rank,
        num_games_eval  = args.n_eval,
        num_games_tier  = args.n_tier,
        num_games_h2h   = args.n_h2h,
        seed            = args.seed,
    )
