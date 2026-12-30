from collections import defaultdict
from typing import List

from .catan_models import CatanBoard
from .catan_constants import PIP_COUNT

# Nodes whose total pip count is >= this threshold are considered "high value".
# 4 pips = rolling a 6 or 8 (most common non-7 rolls).
HIGH_VALUE_PIP_THRESHOLD = 4

class FeatureExtractor:
    def __init__(self, board: CatanBoard):
        self.board = board
        self._adj_list = None

        # Pre-compute all port distances ONCE when the class is initialized.
        self.port_distances_map = {}
        self._precompute_port_distances()
        self._precompute_board_state()

    # ===========================================================
    # ADJACENCY
    # ===========================================================
    def _get_adjacency_list(self) -> dict:
        """Builds and caches a node-to-node adjacency list."""
        if self._adj_list is None:
            self._adj_list = defaultdict(dict)
            for edge in self.board.edges.values():
                if edge.endpoint1 and edge.endpoint2:
                    self._adj_list[edge.endpoint1][edge.endpoint2] = edge.edge_id
                    self._adj_list[edge.endpoint2][edge.endpoint1] = edge.edge_id
        return self._adj_list

    # ===========================================================
    # PRE-COMPUTATION (runs once at init)
    # ===========================================================
    def _precompute_board_state(self):
        """Calculates global resource scarcity, clustering, and port synergy."""

        # 1. Total pips per resource across the whole board
        self.board_scarcity = {
            "board_total_Brick_pips":  0, "board_total_Lumber_pips": 0,
            "board_total_Wool_pips":   0, "board_total_Grain_pips":  0,
            "board_total_Ore_pips":    0,
        }
        resource_hexes = defaultdict(list)

        for h in self.board.hexes.values():
            if h.resource != "Desert":
                self.board_scarcity[f"board_total_{h.resource}_pips"] += PIP_COUNT.get(h.number, 0)
                resource_hexes[h.resource].append(h.pos)

        # 2. Average axial distance between hexes of the same resource (clustering)
        self.board_clustering = {}
        for res in ["Brick", "Lumber", "Wool", "Grain", "Ore"]:
            positions = resource_hexes.get(res, [])
            if len(positions) > 1:
                total_dist, pairs = 0, 0
                for i in range(len(positions)):
                    for j in range(i + 1, len(positions)):
                        q1, s1 = positions[i]
                        q2, s2 = positions[j]
                        dist = (abs(q1-q2) + abs(s1-s2) + abs((q1+s1)-(q2+s2))) / 2.0
                        total_dist += dist
                        pairs += 1
                self.board_clustering[f"{res}_clustering_avg_dist"] = total_dist / pairs
            else:
                self.board_clustering[f"{res}_clustering_avg_dist"] = 0.0

        # 3. Global port synergy (how well high-pip hexes align with matching ports)
        self.board_port_synergy = {}
        for res in ["Brick", "Lumber", "Wool", "Grain", "Ore"]:
            port_key = f"dist_to_{res}_port"
            total_weighted_synergy = 0
            for h in self.board.hexes.values():
                if h.resource != res: continue
                pips = PIP_COUNT.get(h.number, 0)
                if pips == 0: continue
                distances = [
                    self.port_distances_map[nid].get(port_key, -1)
                    for nid in h.node_ids
                    if self.port_distances_map[nid].get(port_key, -1) != -1
                ]
                if distances:
                    total_weighted_synergy += pips / (min(distances) + 1)
            self.board_port_synergy[f"board_{res}_port_alignment"] = round(total_weighted_synergy, 3)

        # 4. Pre-compute pip totals per resource for EVERY node (used by opponent overlap)
        #    self._node_resource_pips[node_id][resource] = pip count
        self._node_resource_pips: dict = defaultdict(lambda: defaultdict(int))
        self._node_total_pips: dict = {}

        for node_id, node in self.board.nodes.items():
            total = 0
            for hex_id in node.hex_ids:
                h = self.board.hexes[hex_id]
                if h.resource == "Desert": continue
                pips = PIP_COUNT.get(h.number, 0)
                self._node_resource_pips[node_id][h.resource] += pips
                total += pips
            self._node_total_pips[node_id] = total

    def _precompute_port_distances(self):
        """BFS from every port to every node — runs once at init."""
        for nid in self.board.nodes:
            self.port_distances_map[nid] = {
                "dist_to_3_to_1_port": -1, "dist_to_Brick_port": -1,
                "dist_to_Wool_port":   -1, "dist_to_Grain_port": -1,
                "dist_to_Ore_port":    -1, "dist_to_Lumber_port": -1,
            }

        port_nodes = defaultdict(list)
        for nid, node in self.board.nodes.items():
            if node.port:
                port_type, ratio = node.port
                p_key = "3_to_1" if ratio == 3 else port_type
                port_nodes[p_key].append(nid)

        adj_list = self._get_adjacency_list()
        for p_key in ["3_to_1", "Brick", "Wool", "Grain", "Ore", "Lumber"]:
            queue   = [(nid, 0) for nid in port_nodes.get(p_key, [])]
            visited = set(port_nodes.get(p_key, []))
            map_key = f"dist_to_{p_key}_port"
            while queue:
                curr, dist = queue.pop(0)
                self.port_distances_map[curr][map_key] = dist
                for neighbor in adj_list[curr]:
                    if neighbor not in visited:
                        visited.add(neighbor)
                        queue.append((neighbor, dist + 1))

    # ===========================================================
    # PUBLIC ENTRY POINT — Model A (first settlement, blank board)
    # ===========================================================
    def extract_node_features(self, node_id: str,
                               opponents_placed: List[str] = None) -> dict:
        """
        Extracts all features for a single candidate node.

        Parameters
        ----------
        node_id : str
            The node to evaluate.
        opponents_placed : list of str, optional
            Node IDs already occupied by opponents at the moment this
            player is choosing.  Pass an empty list (or omit) when
            evaluating a blank board (winner plays first).
        """
        if opponents_placed is None:
            opponents_placed = []

        features = {"node_id": node_id}

        # --- Global board context (same for every node in the game) ---
        features.update(self.board_scarcity)
        features.update(self.board_clustering)
        features.update(self.board_port_synergy)

        # --- Node-level features ---
        prod_features = self._extract_resources_and_production(node_id)
        features.update(prod_features)

        features.update(self._extract_positioning(node_id))
        features.update(self._extract_competition(node_id))
        features.update(self._extract_trading(node_id, prod_features))
        features.update(self._extract_synergy(node_id))

        # --- New: opponent-aware features ---
        features.update(self._extract_opponent_resource_overlap(node_id, opponents_placed))
        features.update(self._extract_reachable_expansion(node_id, opponents_placed))
        features.update(self._extract_board_control(node_id, opponents_placed))

        return features

    # ===========================================================
    # 1. RESOURCES & PRODUCTION
    # ===========================================================
    def _extract_resources_and_production(self, node_id: str) -> dict:
        total_pips     = 0
        unique_numbers = set()
        unique_resources = set()
        production = {"Brick_pips": 0, "Wool_pips": 0, "Grain_pips": 0,
                      "Ore_pips": 0, "Lumber_pips": 0}

        node = self.board.nodes[node_id]
        for hex_id in node.hex_ids:
            h = self.board.hexes[hex_id]
            if h.resource == "Desert" or h.has_robber: continue
            pips = PIP_COUNT.get(h.number, 0)
            total_pips += pips
            unique_numbers.add(h.number)
            unique_resources.add(h.resource)
            prod_key = f"{h.resource}_pips"
            if prod_key in production:
                production[prod_key] += pips

        return {
            "total_pip_count":    total_pips,
            "number_diversity":   len(unique_numbers),
            "resource_diversity": len(unique_resources),
            **production,
        }

    # ===========================================================
    # 2. POSITIONING
    # ===========================================================
    def _extract_positioning(self, node_id: str) -> dict:
        node = self.board.nodes[node_id]
        touching_desert_count = sum(
            1 for hex_id in node.hex_ids
            if self.board.hexes[hex_id].resource == "Desert"
        )

        if not hasattr(self, '_center_nodes'):
            avg_q = sum(h.pos[0] for h in self.board.hexes.values()) / len(self.board.hexes)
            avg_s = sum(h.pos[1] for h in self.board.hexes.values()) / len(self.board.hexes)
            center_hex = min(
                self.board.hexes.values(),
                key=lambda h: abs(h.pos[0] - avg_q) + abs(h.pos[1] - avg_s)
            )
            self._center_nodes = set(center_hex.node_ids)

        adj_list = self._get_adjacency_list()
        queue    = [(node_id, 0)]
        visited  = {node_id}
        min_dist_to_center = -1

        while queue:
            curr, dist = queue.pop(0)
            if curr in self._center_nodes:
                min_dist_to_center = dist
                break
            for neighbor in adj_list[curr]:
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append((neighbor, dist + 1))

        return {
            "min_dist_to_center":    min_dist_to_center,
            "touching_desert_count": touching_desert_count,
        }

    # ===========================================================
    # 3. COMPETITION  (raw distances — opponent-aware expansion is below)
    # ===========================================================
    def _extract_competition(self, node_id: str) -> dict:
        adj_list = self._get_adjacency_list()

        # A. Distance to nearest occupied settlements
        queue    = [(node_id, 0)]
        visited  = {node_id}
        opp_distances = []

        while queue:
            curr, dist = queue.pop(0)
            curr_node  = self.board.nodes[curr]
            if curr != node_id and curr_node.owner is not None:
                opp_distances.append(dist)
                continue
            for neighbor in adj_list[curr]:
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append((neighbor, dist + 1))

        while len(opp_distances) < 3:
            opp_distances.append(99)
        opp_distances = sorted(opp_distances)[:3]

        # B. Safe spots (unoccupied, no adjacent owner) within 0-3 roads
        safe_spots = {0: 0, 1: 0, 2: 0, 3: 0}
        queue   = [(node_id, 0)]
        visited = {node_id}

        while queue:
            curr, dist = queue.pop(0)
            if 0 <= dist <= 3:
                pot_node = self.board.nodes[curr]
                if pot_node.owner is None:
                    is_valid = all(
                        self.board.nodes[adj].owner is None and adj != node_id
                        for adj in adj_list[curr]
                    )
                    if is_valid:
                        safe_spots[dist] += 1
            if dist < 3:
                curr_node = self.board.nodes[curr]
                if curr != node_id and curr_node.owner is not None:
                    continue
                for neighbor in adj_list[curr]:
                    if neighbor not in visited:
                        visited.add(neighbor)
                        queue.append((neighbor, dist + 1))

        return {
            "dist_to_opp_1":          opp_distances[0],
            "dist_to_opp_2":          opp_distances[1],
            "dist_to_opp_3":          opp_distances[2],
            "safe_spots_0_roads_away": safe_spots[0],
            "safe_spots_1_road_away":  safe_spots[1],
            "safe_spots_2_roads_away": safe_spots[2],
            "safe_spots_3_roads_away": safe_spots[3],
        }

    # ===========================================================
    # 4. TRADING
    # ===========================================================
    def _extract_trading(self, node_id: str, prod_features: dict) -> dict:
        distances = self.port_distances_map.get(node_id, {})
        result = {
            "dist_to_3_to_1_port": distances.get("dist_to_3_to_1_port", 99),
            "dist_to_Brick_port":  distances.get("dist_to_Brick_port",  99),
            "dist_to_Wool_port":   distances.get("dist_to_Wool_port",   99),
            "dist_to_Grain_port":  distances.get("dist_to_Grain_port",  99),
            "dist_to_Ore_port":    distances.get("dist_to_Ore_port",    99),
            "dist_to_Lumber_port": distances.get("dist_to_Lumber_port", 99),
            "port_match_score":    0.0,
        }
        node = self.board.nodes[node_id]
        if node.port:
            port_type, ratio = node.port
            if ratio == 3:
                result["port_match_score"] = prod_features.get("total_pip_count", 0) * 0.5
            elif ratio == 2:
                result["port_match_score"] = prod_features.get(f"{port_type}_pips", 0) * 2.0
        return result

    # ===========================================================
    # 5. SYNERGY & PAIRING
    # ===========================================================
    def _extract_synergy(self, node_id: str) -> dict:
        node = self.board.nodes[node_id]
        resources_on_node = {
            self.board.hexes[hex_id].resource
            for hex_id in node.hex_ids
            if self.board.hexes[hex_id].resource != "Desert"
        }
        return {
            "lumber_brick_node":  int("Lumber" in resources_on_node and "Brick" in resources_on_node),
            "grain_ore_node":     int("Grain"  in resources_on_node and "Ore"   in resources_on_node),
            "grain_wool_ore_node": int({"Grain", "Wool", "Ore"}.issubset(resources_on_node)),
        }

    # ===========================================================
    # 6. OPPONENT RESOURCE OVERLAP  (NEW)
    # ===========================================================
    def _extract_opponent_resource_overlap(self, node_id: str,
                                            opponents_placed: List[str]) -> dict:
        """
        For each resource, measures:
          - How much of the board's total pips opponents have already claimed
          - What share of the REMAINING unclaimed pips this node captures

        A node with Lumber_pips=5 is far more valuable when opponents have
        already absorbed most other Lumber — this feature captures that.
        """
        features = {}
        for res in ["Brick", "Lumber", "Wool", "Grain", "Ore"]:
            board_total = self.board_scarcity.get(f"board_total_{res}_pips", 0)

            # Sum of pips in this resource at every opponent node
            opp_pips = sum(
                self._node_resource_pips[nid].get(res, 0)
                for nid in opponents_placed
            )

            # Pips this candidate node provides in this resource
            this_node_pips = self._node_resource_pips[node_id].get(res, 0)

            remaining = max(board_total - opp_pips, 0)

            features[f"{res}_opp_claimed_frac"] = (
                opp_pips / board_total if board_total > 0 else 0.0
            )
            features[f"{res}_node_share_of_remaining"] = (
                this_node_pips / remaining if remaining > 0 else 0.0
            )

        return features

    # ===========================================================
    # 7. REACHABLE EXPANSION SPOTS  (NEW — replaces safe_spots_*)
    # ===========================================================
    def _extract_reachable_expansion(self, node_id: str,
                                      opponents_placed: List[str],
                                      max_roads: int = 3) -> dict:
        """
        BFS from node_id along the road graph, counting corners that are
        still valid to settle on AND reachable without crossing an opponent.

        Unlike safe_spots_*, expansion paths are CUT at opponent settlements —
        you cannot build roads through them.
        """
        adj_list = self._get_adjacency_list()

        # Build the set of nodes forbidden by the distance rule
        occupied_set = set(opponents_placed)
        forbidden = set(occupied_set)
        for opp_nid in occupied_set:
            for adj in adj_list[opp_nid]:
                forbidden.add(adj)

        reachable = {1: 0, 2: 0, 3: 0}
        visited   = {node_id}
        frontier  = [(node_id, 0)]

        while frontier:
            curr, depth = frontier.pop(0)
            if depth >= max_roads:
                continue

            for neighbour in adj_list[curr]:
                if neighbour in visited:
                    continue
                visited.add(neighbour)

                # An opponent settlement BLOCKS the path — don't expand through it
                if neighbour in occupied_set:
                    continue

                next_depth = depth + 1

                # Count this neighbour if it's a valid settlement spot
                if neighbour not in forbidden:
                    reachable[next_depth] = reachable.get(next_depth, 0) + 1

                # Keep exploring beyond it (unless it's forbidden due to distance rule)
                if next_depth < max_roads and neighbour not in forbidden:
                    frontier.append((neighbour, next_depth))

        return {
            "reachable_spots_1_road":  reachable[1],
            "reachable_spots_2_roads": reachable[2],
            "reachable_spots_3_roads": reachable[3],
        }

    # ===========================================================
    # 8. BOARD CONTROL  (NEW)
    # ===========================================================
    def _extract_board_control(self, node_id: str,
                                opponents_placed: List[str]) -> dict:
        """
        A global snapshot of how much valuable board real estate is still free.

          - board_high_value_nodes_total    : total corners with pips >= threshold
          - board_high_value_nodes_claimed_frac : fraction already taken by opponents
          - board_high_value_nodes_remaining : how many high-value spots are still free
          - node_is_high_value              : 1 if THIS node meets the threshold
        """
        all_node_ids = list(self.board.nodes.keys())

        high_value_nodes = [
            nid for nid in all_node_ids
            if self._node_total_pips.get(nid, 0) >= HIGH_VALUE_PIP_THRESHOLD
        ]

        opponent_high_value = [
            nid for nid in high_value_nodes
            if nid in set(opponents_placed)
        ]

        total      = len(high_value_nodes)
        claimed    = len(opponent_high_value)
        remaining  = total - claimed

        return {
            "board_high_value_nodes_total":        total,
            "board_high_value_nodes_claimed_frac": claimed / total if total > 0 else 0.0,
            "board_high_value_nodes_remaining":    remaining,
            "node_is_high_value":                  int(
                self._node_total_pips.get(node_id, 0) >= HIGH_VALUE_PIP_THRESHOLD
            ),
        }

    # ===========================================================
    # PUBLIC ENTRY POINT — Model B (second settlement, conditioned
    #                               on the winner's first placement)
    # ===========================================================
    def extract_node_features_second(
        self,
        node_id: str,
        first_node_id: str,
        opponents_placed_all: List[str] = None,
    ) -> dict:
        """
        Extracts features for a candidate second-settlement node.

        Parameters
        ----------
        node_id : str
            Candidate node for the second settlement.
        first_node_id : str
            The winner's first settlement node (already placed).
        opponents_placed_all : list of str
            ALL opponent nodes placed so far (both first AND second
            placements that have happened before this player's second turn).
        """
        if opponents_placed_all is None:
            opponents_placed_all = []

        # All occupied nodes = opponents + the winner's own first settlement
        all_occupied = opponents_placed_all + [first_node_id]

        features = {"node_id": node_id}

        # ── Global board context (same for every node in the game) ──
        features.update(self.board_scarcity)
        features.update(self.board_clustering)
        features.update(self.board_port_synergy)

        # ── Standard node-level features (opponent-aware) ──
        prod_features = self._extract_resources_and_production(node_id)
        features.update(prod_features)
        features.update(self._extract_positioning(node_id))
        features.update(self._extract_competition(node_id))
        features.update(self._extract_trading(node_id, prod_features))
        features.update(self._extract_synergy(node_id))
        features.update(self._extract_opponent_resource_overlap(node_id, opponents_placed_all))
        features.update(self._extract_reachable_expansion(node_id, all_occupied))
        features.update(self._extract_board_control(node_id, opponents_placed_all))

        # ── Model-B-specific: complementarity with first settlement ──
        features.update(self._extract_complementarity(node_id, first_node_id))
        features.update(self._extract_combined_portfolio(node_id, first_node_id))
        features.update(self._extract_settlement_distance(node_id, first_node_id))
        features.update(self._extract_port_synergy_with_first(node_id, first_node_id))

        return features

    # ===========================================================
    # B-1. COMPLEMENTARITY  (fills gaps left by first settlement)
    # ===========================================================
    def _extract_complementarity(self, node_id: str, first_node_id: str) -> dict:
        """
        For each resource, computes how many new pips this candidate adds
        beyond what the first settlement already provides.

        A "gap-filling" score rewards nodes that provide resources the first
        settlement lacks, and penalises pure duplication.

        Features
        --------
        {res}_pip_delta       : candidate_pips - first_pips  (can be negative)
        {res}_is_new_resource : 1 if first has 0 pips of this resource and candidate > 0
        resource_gap_fill_score : sum of new-resource pip additions (duplication ignored)
        overlap_resource_count  : number of resources shared between both nodes
        """
        features = {}
        gap_fill_score = 0
        overlap_count  = 0

        for res in ["Brick", "Lumber", "Wool", "Grain", "Ore"]:
            first_pips     = self._node_resource_pips[first_node_id].get(res, 0)
            candidate_pips = self._node_resource_pips[node_id].get(res, 0)
            delta          = candidate_pips - first_pips
            is_new         = int(first_pips == 0 and candidate_pips > 0)

            features[f"{res}_pip_delta"]       = delta
            features[f"{res}_is_new_resource"] = is_new

            if is_new:
                gap_fill_score += candidate_pips
            if first_pips > 0 and candidate_pips > 0:
                overlap_count += 1

        features["resource_gap_fill_score"] = gap_fill_score
        features["overlap_resource_count"]  = overlap_count
        return features

    # ===========================================================
    # B-2. COMBINED TWO-SETTLEMENT PORTFOLIO
    # ===========================================================
    def _extract_combined_portfolio(self, node_id: str, first_node_id: str) -> dict:
        """
        Aggregate stats across both settlements as a single economic unit.

        Features
        --------
        combined_total_pips          : sum of pips across both nodes
        combined_resource_diversity  : unique resources across both nodes
        combined_number_diversity    : unique dice numbers across both nodes
        combined_has_road_resources  : 1 if the pair has both Lumber and Brick
        combined_has_city_resources  : 1 if the pair has both Grain and Ore
        combined_is_complete_hand    : 1 if pair covers all 5 resource types
        first_pip_fraction           : first_pips / combined_pips (balance check)
        """
        first_node  = self.board.nodes[first_node_id]
        second_node = self.board.nodes[node_id]

        combined_resources = set()
        combined_numbers   = set()
        combined_pips      = 0
        per_resource_pips  = defaultdict(int)

        for hex_id in first_node.hex_ids + second_node.hex_ids:
            h = self.board.hexes[hex_id]
            if h.resource == "Desert":
                continue
            pips = PIP_COUNT.get(h.number, 0)
            combined_pips += pips
            combined_resources.add(h.resource)
            combined_numbers.add(h.number)
            per_resource_pips[h.resource] += pips

        first_pips = self._node_total_pips.get(first_node_id, 0)

        return {
            "combined_total_pips":         combined_pips,
            "combined_resource_diversity": len(combined_resources),
            "combined_number_diversity":   len(combined_numbers),
            "combined_has_road_resources": int(
                "Lumber" in combined_resources and "Brick" in combined_resources
            ),
            "combined_has_city_resources": int(
                "Grain" in combined_resources and "Ore" in combined_resources
            ),
            "combined_is_complete_hand":   int(len(combined_resources) == 5),
            "first_pip_fraction": (
                first_pips / combined_pips if combined_pips > 0 else 0.5
            ),
        }

    # ===========================================================
    # B-3. DISTANCE BETWEEN OWN TWO SETTLEMENTS
    # ===========================================================
    def _extract_settlement_distance(self, node_id: str, first_node_id: str) -> dict:
        """
        Road-graph BFS distance between the candidate and the first settlement.

        Too close (1-2) → road corridor wasted, settlements compete for space.
        Too far  (7+)   → difficult to connect; empire splits in two.
        Sweet spot is typically 3-5 roads apart.

        Features
        --------
        dist_to_own_first    : BFS edge-hops between the two nodes
        dist_to_own_first_sq : squared distance (captures non-linearity)
        """
        adj_list = self._get_adjacency_list()
        queue    = [(first_node_id, 0)]
        visited  = {first_node_id}

        while queue:
            curr, dist = queue.pop(0)
            if curr == node_id:
                dist_sq = dist * dist
                return {
                    "dist_to_own_first":    dist,
                    "dist_to_own_first_sq": dist_sq,
                }
            for neighbour in adj_list[curr]:
                if neighbour not in visited:
                    visited.add(neighbour)
                    queue.append((neighbour, dist + 1))

        # Unreachable (shouldn't happen on a valid board)
        return {"dist_to_own_first": 99, "dist_to_own_first_sq": 9801}

    # ===========================================================
    # B-4. PORT SYNERGY WITH FIRST SETTLEMENT
    # ===========================================================
    def _extract_port_synergy_with_first(
        self, node_id: str, first_node_id: str
    ) -> dict:
        """
        Checks whether the candidate node's port matches the first settlement's
        strongest resource, and vice-versa.

        Features
        --------
        candidate_port_matches_first_strength : 1 if candidate sits on a port
            whose resource is the first settlement's top-pip resource
        first_port_matches_candidate_strength : 1 if first settlement sits on a
            port whose resource is the candidate's top-pip resource
        combined_port_count : number of distinct ports across both nodes
        """
        first_pips = dict(self._node_resource_pips[first_node_id])
        cand_pips  = dict(self._node_resource_pips[node_id])

        first_top = max(first_pips, key=first_pips.get) if first_pips else None
        cand_top  = max(cand_pips,  key=cand_pips.get)  if cand_pips  else None

        first_node = self.board.nodes[first_node_id]
        cand_node  = self.board.nodes[node_id]

        def _port_resource(node) -> str:
            """Returns the port's resource string, or '' if no port / 3:1 port."""
            if node.port is None:
                return ""
            port_type, ratio = node.port
            return port_type if ratio == 2 else ""

        cand_port_res  = _port_resource(cand_node)
        first_port_res = _port_resource(first_node)

        combined_ports = int(cand_node.port is not None) + int(first_node.port is not None)

        return {
            "candidate_port_matches_first_strength": int(
                bool(cand_port_res) and cand_port_res == first_top
            ),
            "first_port_matches_candidate_strength": int(
                bool(first_port_res) and first_port_res == cand_top
            ),
            "combined_port_count": combined_ports,
        }

