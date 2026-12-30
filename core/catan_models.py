from collections import defaultdict
from dataclasses import dataclass, field
from typing import Optional, Tuple, Dict, List

@dataclass
class Node:
    node_id:   str
    pos:       Tuple[int, int, int]
    owner:     Optional[int]   = None
    structure: Optional[str]   = None
    port_id:   Optional[str]   = None
    port:      Optional[Tuple] = None
    hex_ids:   List[str] = field(default_factory=list)

@dataclass
class Edge:
    edge_id:   str
    pos:       Tuple[int, int, int]
    endpoint1: Optional[str] = None
    endpoint2: Optional[str] = None
    owner:     Optional[int] = None

@dataclass
class Hex:
    hex_id:    str
    resource:  str
    number:    int
    pos:       Tuple[int, int]
    node_ids:  List[str] = field(default_factory=list)
    edge_ids:  List[str] = field(default_factory=list)
    has_robber: bool = False

# --- Victory Point Breakdown Tracked by Player Order ---
@dataclass
class VPBreakdown:
    settlements: int = 0
    cities: int = 0
    longest_road: int = 0
    largest_army: int = 0
    dev_cards: int = 0

    @property
    def total(self) -> int:
        return (self.settlements + self.cities*2 + 
                self.longest_road*2 + self.largest_army*2 + self.dev_cards)

class CatanBoard:
    def __init__(self):
        self.nodes: Dict[str, Node] = {}
        self.edges: Dict[str, Edge] = {}
        self.hexes: Dict[str, Hex]  = {}

        # ALL player dicts keyed by raw color ID (int) — same value used in
        # playOrder, event owner fields, and endGameState.players[n]["color"]
        self.player_nodes:  Dict[int, List[str]]    = defaultdict(list)
        self.player_edges:  Dict[int, List[str]]    = defaultdict(list)
        self.player_ranks:  Dict[int, int]          = {}
        self.player_vps:    Dict[int, VPBreakdown]  = defaultdict(VPBreakdown)
        self.player_colors: Dict[int, str]          = {}  # color_id → name string

        self.winning_player: Optional[int] = None   # raw color ID

        # Turn-order references
        self.play_order:        List[int] = []   # raw color IDs in seat order e.g. [2,4,1,5]
        self.play_order_colors: List[str] = []   # e.g. ["Red","Brown","Blue","White"]
        # Derived: color_id → 1-based seat position (populated by parser)
        self.color_to_order: Dict[int, int] = {} # e.g. {2:1, 4:2, 1:3, 5:4}

        # Chronological log: (color_id, node_id) — color_id matches event owner values
        self.placement_log: List[Tuple[int, str]] = []
        self.city_log: List[Tuple[int, str]] = []   # (color_id, node_id) for every city upgrade

    # ------------------------------------------------------------------
    # Helper: adjacency (node → set of neighbouring node_ids)
    # ------------------------------------------------------------------
    def get_adjacent_nodes(self, node_id: str) -> List[str]:
        """Returns all node_ids directly connected to node_id by an edge."""
        neighbours = []
        for edge in self.edges.values():
            if edge.endpoint1 == node_id and edge.endpoint2:
                neighbours.append(edge.endpoint2)
            elif edge.endpoint2 == node_id and edge.endpoint1:
                neighbours.append(edge.endpoint1)
        return neighbours

    # ------------------------------------------------------------------
    # Helper: first placement node for a given player
    # ------------------------------------------------------------------
    def get_first_placement(self, player_id: int) -> Optional[str]:
        """
        Returns the node_id of the first settlement placed by player_id,
        or None if they have no placements logged.
        """
        for pid, nid in self.placement_log:
            if pid == player_id:
                return nid
        return None

    # ------------------------------------------------------------------
    # Helper: nodes placed by OTHER players BEFORE player_id's first turn
    # ------------------------------------------------------------------
    def get_opponents_placed_before_first(self, player_id: int) -> List[str]:
        """
        Scans placement_log in order and collects every node placed by
        opponents that appears BEFORE player_id's first entry.
        Returns a list of node_ids (may be empty if winner played first).
        """
        opponents_nodes = []
        for pid, nid in self.placement_log:
            if pid == player_id:
                break   # stop as soon as we hit the winner's own first placement
            opponents_nodes.append(nid)
        return opponents_nodes

    # ------------------------------------------------------------------
    # Helper: second-placement context for a given player
    # ------------------------------------------------------------------
    def get_second_placement_context(self, player_id: int):
        """
        Returns the context needed to build Model B training rows.

        Snake-order recap (4-player example):
          Round 1: P1 P2 P3 P4   (indices 0-3)
          Round 2: P4 P3 P2 P1   (indices 4-7)

        Returns
        -------
        second_node : str | None
            The player's second settlement node_id.
        first_node : str | None
            The player's first settlement node_id.
        opp_before_second : list[str]
            Opponent nodes placed BEFORE this player's second turn
            (does NOT include the player's own first settlement).
        candidates : list[str]
            Valid nodes the player could have chosen for second placement
            (respects distance rule; excludes all placements so far).
        """
        log = self.placement_log      # [(player_id, node_id), ...]

        first_log_idx  = None
        second_log_idx = None
        winner_count   = 0

        for idx, (pid, nid) in enumerate(log):
            if pid == player_id:
                winner_count += 1
                if winner_count == 1:
                    first_log_idx = idx
                elif winner_count == 2:
                    second_log_idx = idx
                    break

        if first_log_idx is None or second_log_idx is None:
            return None, None, None, None

        first_node  = log[first_log_idx][1]
        second_node = log[second_log_idx][1]

        # All placements strictly before the second turn (incl. own first)
        occupied_before_second = [nid for _, nid in log[:second_log_idx]]

        # Opponents only (exclude the player's own first settlement)
        opp_before_second = [
            nid for pid, nid in log[:second_log_idx]
            if pid != player_id
        ]

        candidates = self.get_valid_placement_nodes(
            exclude_occupied=occupied_before_second
        )

        return second_node, first_node, opp_before_second, candidates

    def get_cities_for_player(self, player_id: int) -> List[str]:
        """Returns a list of node_ids where player_id has cities."""
        return [nid for pid, nid in self.city_log if pid == player_id]
    
    def get_city_upgrades_before(self, player_id: int, node_id: str) -> List[str]:
        """Returns a list of node_ids where player_id upgraded to city before upgrading node_id."""
        upgrades_before = []
        for pid, nid in self.city_log:
            if pid == player_id:
                if nid == node_id:
                    break
                upgrades_before.append(nid)
        return upgrades_before
    
    # ------------------------------------------------------------------
    # Helper: valid candidate nodes given a set of already-occupied nodes
    # ------------------------------------------------------------------
    def get_valid_placement_nodes(self, exclude_occupied: List[str]) -> List[str]:
        """
        Returns all node_ids that are legal to place on, i.e.:
          - not already occupied
          - not adjacent to any occupied node  (Catan distance rule)
        """
        occupied_set = set(exclude_occupied)

        # All nodes adjacent to any occupied node are also forbidden
        forbidden = set(occupied_set)
        for nid in occupied_set:
            for adj in self.get_adjacent_nodes(nid):
                forbidden.add(adj)

        return [nid for nid in self.nodes if nid not in forbidden]

    def get_node_ownership_map(self) -> dict:
        """
        Returns {node_id: placement_order} for every node.
        0 = free, 1 = placed by 1st player, 2 = placed by 2nd player, etc.
        """
        owned = {
            node_id: idx + 1
            for idx, (_, node_id) in enumerate(self.placement_log)
        }
        return {nid: owned.get(nid, 0) for nid in self.nodes}

    # ------------------------------------------------------------------
    # Debug helpers 
    # ------------------------------------------------------------------
    def summary(self):
        print(f"Board: {len(self.hexes)} hexes | "
              f"{len(self.nodes)} nodes | "
              f"{len(self.edges)} edges"
              f"\Player Order: {self.play_order} | ") 
        if self.play_order_colors:
            print(f"Turn Order: {' -> '.join(self.play_order_colors)}")
    
    def print_victory_points(self):
        print("\n=== END GAME VICTORY POINTS ===")
        # Sort by seat order so output is readable
        for color_id in sorted(self.player_vps.keys(),
                            key=lambda c: self.color_to_order.get(c, 99)):
            vp    = self.player_vps[color_id]
            name  = self.player_colors.get(color_id, f"color_{color_id}")
            rank  = self.player_ranks.get(color_id, "?")
            seat  = self.color_to_order.get(color_id, "?")
            tag   = "  <-- WINNER" if color_id == self.winning_player else ""
            print(f"  Seat {seat} {name} (color_id={color_id}): {vp.total} VP "
                f"[S:{vp.settlements} C:{vp.cities} LR:{vp.longest_road} "
                f"LA:{vp.largest_army} Dev:{vp.dev_cards}]  rank={rank}{tag}")

    def print_hexes(self):
        print("\n=== HEXES ===")
        for hid, h in sorted(self.hexes.items(), key=lambda x: int(x[0])):
            robber = "  <- ROBBER" if h.has_robber else ""
            print(f"  Hex {hid:>2}: {h.resource:<12} roll={h.number:>2}{robber}")
            print(f"           corners: {h.node_ids}")
            print(f"           edges  : {h.edge_ids}")

    def print_nodes(self):
        print("\n=== NODES (corners) ===")
        for nid, n in sorted(self.nodes.items()):
            parts = [f"Node {nid}"]
            if n.port: parts.append(f"port={n.port}")
            if n.owner is not None: parts.append(f"owner={n.owner} ({n.structure})")
            print("  " + "  ".join(parts))

    def print_edges(self):
        print("\n=== EDGES ===")
        for eid, e in sorted(self.edges.items()):
            ep = f"  ({e.endpoint1} -- {e.endpoint2})" if e.endpoint1 else ""
            owner = f"  owner={e.owner}" if e.owner is not None else ""
            print(f"  Edge {eid}{ep}{owner}")
