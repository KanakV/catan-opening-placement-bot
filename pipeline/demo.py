"""
pipeline.demo
=============

Single-game replay used to sanity-check the pipeline end-to-end.

Replaces the inline code in cell 8 of main_comb.ipynb.  This is purely a
diagnostic tool; nothing in the training or inference path imports it.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

from core.catan_engine import GameEngine
from core.catan_parser import CatanParser

from .dataset import replay_opening_phase


def replay_single_game(
    input_file: Path,
    *,
    visualize: bool = False,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Parse a single JSON, replay its opening, print a summary.

    Returns the populated :class:`CatanBoard` plus a few derived fields so
    callers can poke at the result programmatically.
    """
    with open(input_file, "r", encoding="utf-8") as f:
        demo_data = json.load(f)

    board  = CatanParser(debug=False).parse(demo_data)
    engine = GameEngine(board)

    events      = demo_data["data"]["eventHistory"]["events"]
    num_players = len(demo_data["data"]["playOrder"])

    visualizer = None
    if visualize:
        # Imported lazily so headless training runs don't need matplotlib UI.
        from core.catan_visualizer import CatanVisualizer

        visualizer = CatanVisualizer()
        visualizer.draw(board)

    replay_opening_phase(
        engine, events, num_players,
        visualizer=visualizer, sleep_s=0.1 if visualize else 0.0,
    )

    if verbose:
        board.summary()
        print("\nPlacement log (all settlements in chronological order):")
        for i, (pid, nid) in enumerate(board.placement_log):
            print(f"  [{i}] player={pid}  node={nid}")
        print(f"Player Ranks: {board.player_ranks}")
        print(f"Winning player: {board.winning_player}")
        print(f"Play Order: {board.play_order}")
        print(f"play_order_colors: {board.play_order_colors}")
        print(f"player_colors: {board.player_colors}")
        # Node 30 is a common debug pick; only print if present.
        node = board.nodes.get("30")
        if node is not None:
            print(node)

    return {
        "board": board,
        "engine": engine,
        "num_players": num_players,
        "demo_data": demo_data,
    }
