"""
pipeline.dataset
================

Build the Model-A and Model-B feature CSVs from raw game JSONs.

The original notebook (cell 10) walked every JSON in a single ~150-line
``for`` loop with deeply nested error handling.  We split that into:

    - :func:`_process_one_game`     extract rows from a single file
    - :func:`extract_dataset`       drive the loop over a directory
    - :func:`replay_opening_phase`  legacy helper used by the §4 demo
    - :func:`_print_skip_summary`   tabulate skip reasons at the end

Both A and B rows still come from one pass over each game: the
``FeatureExtractor`` is built once per game and reused, exactly like the
original code, so we keep the same speed characteristics.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, DefaultDict, Dict, List, Mapping, Optional, Tuple

import pandas as pd

from core.catan_engine import GameEngine
from core.catan_features import FeatureExtractor
from core.catan_parser import CatanParser

from .config import RunConfig


# ── Skip-row helper ─────────────────────────────────────────────────────
def _skip(
    counts: DefaultDict[str, int],
    reasons: List[Dict[str, str]],
    reason: str,
    json_file: Path,
    detail: str = "",
) -> None:
    """Record one skip for both the counter and the human-readable log."""
    counts[reason] += 1
    reasons.append({"file": json_file.name, "reason": reason, "detail": detail})


# ── Legacy helper used by the §4 demo cell ──────────────────────────────
def replay_opening_phase(
    engine: GameEngine,
    events: List[Dict[str, Any]],
    num_players: int,
    *,
    visualizer=None,
    sleep_s: float = 0.0,
) -> int:
    """Replay exactly ``num_players * 4`` map-mutating events.

    The notebook's demo cell defined a local version of this; the engine
    itself also has ``GameEngine.replay_opening_phase`` for the
    production loop.  Both behave identically except this one supports a
    live :class:`CatanVisualizer` for visual sanity-checks.
    """
    import time

    target = num_players * 4
    map_events_seen = 0
    for event in events:
        ms = event.get("stateChange", {}).get("mapState", {})
        if "tileCornerStates" in ms or "tileEdgeStates" in ms:
            engine.apply_event(event)
            if visualizer is not None:
                visualizer.draw(engine.board)
                if sleep_s:
                    time.sleep(sleep_s)
            map_events_seen += 1
            if map_events_seen == target:
                break
    return map_events_seen


# ── Single-game extraction ──────────────────────────────────────────────
def _extract_model_a_rows(
    board, json_file: Path, skip_a, reasons_a
) -> Tuple[Optional[List[Dict[str, Any]]], Optional[FeatureExtractor]]:
    """Return (rows, extractor) for Model A — first-settlement features.

    ``extractor`` is returned so Model-B can reuse it for the same game.
    A return of ``(None, extractor_or_None)`` means we skipped Model A
    for this game; the caller still tries Model B independently.
    """
    winner_pid = board.winning_player
    winner_first_node = board.get_first_placement(winner_pid)

    if winner_first_node is None:
        _skip(
            skip_a, reasons_a, "no_first_node", json_file,
            detail=f"winner_pid={winner_pid} log={board.placement_log[:8]}",
        )
        return None, None

    occupied_before = board.get_opponents_placed_before_first(winner_pid)
    candidates = board.get_valid_placement_nodes(exclude_occupied=occupied_before)

    if winner_first_node not in candidates:
        _skip(
            skip_a, reasons_a, "node_not_in_candidates", json_file,
            detail=f"winner_node={winner_first_node}",
        )
        return None, None

    extractor = FeatureExtractor(board)
    ownership = board.get_node_ownership_map()

    rows: List[Dict[str, Any]] = []
    for nid in candidates:
        feat = extractor.extract_node_features(node_id=nid, opponents_placed=occupied_before)
        feat["game_id"]   = json_file.stem
        feat["node_id"]   = nid
        feat["is_winner"] = int(nid == winner_first_node)
        feat["owner"]     = ownership[nid]
        rows.append(feat)

    if sum(r["is_winner"] for r in rows) != 1:
        _skip(skip_a, reasons_a, "multiple_positive_labels", json_file)
        # Don't reuse this extractor — the game is broken.
        return None, None

    return rows, extractor


def _extract_model_b_rows(
    board,
    json_file: Path,
    extractor: Optional[FeatureExtractor],
    skip_b,
    reasons_b,
) -> Optional[List[Dict[str, Any]]]:
    """Return Model-B rows for this game, or None if the game is skipped."""
    second_node, first_node, opp_before_second, candidates = \
        board.get_second_placement_context(board.winning_player)

    if second_node is None:
        _skip(
            skip_b, reasons_b, "no_second_node", json_file,
            detail=f"log={board.placement_log}",
        )
        return None

    if second_node not in candidates:
        _skip(
            skip_b, reasons_b, "node_not_in_candidates", json_file,
            detail=f"second_node={second_node}",
        )
        return None

    # Reuse extractor from Model A when possible; otherwise build a fresh one.
    if extractor is None:
        extractor = FeatureExtractor(board)
    ownership = board.get_node_ownership_map()

    rows: List[Dict[str, Any]] = []
    for nid in candidates:
        feat = extractor.extract_node_features_second(
            node_id=nid,
            first_node_id=first_node,
            opponents_placed_all=opp_before_second,
        )
        feat["game_id"]   = json_file.stem
        feat["node_id"]   = nid
        feat["is_winner"] = int(nid == second_node)
        feat["owner"]     = ownership[nid]
        rows.append(feat)

    if sum(r["is_winner"] for r in rows) != 1:
        _skip(skip_b, reasons_b, "multiple_positive_labels", json_file)
        return None

    return rows


def _process_one_game(
    json_file: Path,
    skip_a, skip_b,
    reasons_a, reasons_b,
) -> Tuple[Optional[List[Dict[str, Any]]], Optional[List[Dict[str, Any]]]]:
    """Extract A and B rows for one JSON file.

    Returns a pair ``(rows_a, rows_b)`` where each side is None if that
    model was skipped for this game.  Counter dicts and reason lists are
    mutated in place.
    """
    try:
        with open(json_file, "r", encoding="utf-8") as f:
            board_data = json.load(f)

        # Skip bot-only games up front.
        bot_users = (
            board_data.get("data", {})
                      .get("eventHistory", {})
                      .get("botUserNames", [])
        )
        if bot_users:
            for counts, reasons in ((skip_a, reasons_a), (skip_b, reasons_b)):
                _skip(counts, reasons, "bot_game", json_file, detail=f"bots={bot_users}")
            return None, None

        board       = CatanParser(debug=False).parse(board_data)
        engine      = GameEngine(board)
        events      = board_data["data"]["eventHistory"]["events"]
        num_players = len(board_data["data"]["playOrder"])

        # Replay opening phase, tolerating disconnect/reconnect events.
        seen = engine.replay_opening_phase(events, num_players)
        if seen < num_players * 4:
            detail = f"map_events_seen={seen} expected={num_players * 4}"
            for counts, reasons in ((skip_a, reasons_a), (skip_b, reasons_b)):
                _skip(counts, reasons, "incomplete_opening", json_file, detail=detail)
            return None, None

        if board.winning_player is None:
            for counts, reasons in ((skip_a, reasons_a), (skip_b, reasons_b)):
                _skip(counts, reasons, "no_winner", json_file)
            return None, None

        rows_a, extractor = _extract_model_a_rows(board, json_file, skip_a, reasons_a)
        rows_b = _extract_model_b_rows(board, json_file, extractor, skip_b, reasons_b)
        return rows_a, rows_b

    except Exception as e:  # noqa: BLE001  — bucket every parse failure
        for counts, reasons in ((skip_a, reasons_a), (skip_b, reasons_b)):
            _skip(counts, reasons, "exception", json_file, detail=str(e))
        return None, None


# ── Output helpers ──────────────────────────────────────────────────────
def _append_rows(rows: List[Dict[str, Any]], csv_path: Path, header_written: bool) -> bool:
    """Append rows to ``csv_path`` and return the new ``header_written`` flag."""
    pd.DataFrame(rows).to_csv(csv_path, mode="a", header=not header_written, index=False)
    return True


def _print_skip_summary(label: str, counts: Mapping[str, int], total: int) -> None:
    skipped = sum(counts.values())
    print(f"\n{'─' * 46}")
    print(f"  {label}")
    print(
        f"  Total: {total}   Processed: {total - skipped}   Skipped: {skipped}"
    )
    for reason, n in counts.items():
        pct = (100 * n / total) if total else 0.0
        print(f"    {reason:<32} {n:>4}  ({pct:.1f}%)")


# ── Public entry point ──────────────────────────────────────────────────
def extract_dataset(
    cfg: RunConfig,
    *,
    progress_every: int = 100,
) -> Dict[str, Any]:
    """Build the Model-A and Model-B feature CSVs for one run.

    Parameters
    ----------
    cfg
        :class:`RunConfig` providing input / output paths and the run name.
    progress_every
        Emit a progress line every N games.  Set to 0 to silence.

    Returns
    -------
    dict
        Summary with keys ``skip_a``, ``skip_b``, ``csv_a``, ``csv_b``,
        ``total``, suitable for logging or asserting in tests.
    """
    cfg.ensure_dirs()

    # Wipe stale outputs so the append loop starts clean.
    for p in (
        cfg.csv_path_a,
        cfg.csv_path_b,
        cfg.skipped_csv("first"),
        cfg.skipped_csv("second"),
    ):
        if p.exists():
            p.unlink()

    json_files = sorted(cfg.input_dir.glob("*.json"))
    print(f"Found {len(json_files)} JSON files\n")

    skip_a: DefaultDict[str, int] = defaultdict(int)
    skip_b: DefaultDict[str, int] = defaultdict(int)
    reasons_a: List[Dict[str, str]] = []
    reasons_b: List[Dict[str, str]] = []
    header_a = header_b = False

    for idx, json_file in enumerate(json_files):
        rows_a, rows_b = _process_one_game(
            json_file, skip_a, skip_b, reasons_a, reasons_b
        )

        if rows_a is not None:
            header_a = _append_rows(rows_a, cfg.csv_path_a, header_a)
        if rows_b is not None:
            header_b = _append_rows(rows_b, cfg.csv_path_b, header_b)

        if progress_every and (
            (idx + 1) % progress_every == 0 or idx == len(json_files) - 1
        ):
            print(
                f"[{idx + 1:>5}/{len(json_files)}] processed | "
                f"A-skips: {sum(skip_a.values())}  "
                f"B-skips: {sum(skip_b.values())}"
            )

    # Persist skip logs for offline inspection.
    for reasons, path in (
        (reasons_a, cfg.skipped_csv("first")),
        (reasons_b, cfg.skipped_csv("second")),
    ):
        if reasons:
            pd.DataFrame(reasons).to_csv(path, index=False)

    _print_skip_summary("Model A — first settlement", skip_a, len(json_files))
    _print_skip_summary("Model B — second settlement", skip_b, len(json_files))
    print(f"\nCSV A → {cfg.csv_path_a}")
    print(f"CSV B → {cfg.csv_path_b}")

    return {
        "total":  len(json_files),
        "skip_a": dict(skip_a),
        "skip_b": dict(skip_b),
        "csv_a":  cfg.csv_path_a,
        "csv_b":  cfg.csv_path_b,
    }
