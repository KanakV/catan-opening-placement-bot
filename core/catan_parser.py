from typing import Dict, Any, List, Tuple
from .catan_models import CatanBoard, Node, Edge, Hex
# from .catan_constants import TILE_TYPE_TO_RESOURCE, PORT_TYPE_TO_INFO, CornerKey, EdgeKey
from .catan_constants import TILE_TYPE_TO_RESOURCE, PORT_TYPE_TO_INFO, CornerKey, EdgeKey, COLOR_MAP

class CatanParser:
    def __init__(self, debug: bool = False):
        self.debug = debug

    @staticmethod
    def _corners_of_hex(q: int, s: int) -> List[CornerKey]:
        return [
            (q, s, 0), (q + 1, s - 1, 1), (q, s + 1, 0),
            (q, s, 1), (q - 1, s + 1, 0), (q, s - 1, 1),
        ]

    @staticmethod
    def _edges_of_hex(q: int, s: int) -> List[EdgeKey]:
        return [
            (q + 1, s - 1, 2), (q + 1, s, 1), (q, s + 1, 0),
            (q, s, 2), (q, s, 1), (q, s, 0),
        ]

    @staticmethod
    def _endpoints_of_edge(q: int, s: int, z: int) -> Tuple[CornerKey, CornerKey]:
        if z == 0:
            return ((q, s, 0), (q, s - 1, 1))
        elif z == 1:
            return ((q, s - 1, 1), (q - 1, s + 1, 0))
        else:
            return ((q - 1, s + 1, 0), (q, s, 1))

    def parse(self, data: Dict[str, Any]) -> CatanBoard:
        game_data = data.get("data", {})
        map_state = game_data["eventHistory"]["initialState"]["mapState"]
        board = self._parse_map_state(map_state)

        # play_order: list of raw color IDs in seat order e.g. [2, 4, 1, 5]
        play_order_list = game_data.get("playOrder", [])
        board.play_order        = play_order_list
        board.color_to_order    = {c: i + 1 for i, c in enumerate(play_order_list)}
        board.play_order_colors = [COLOR_MAP.get(c, str(c)) for c in play_order_list]

        end_game_state = game_data.get("eventHistory", {}).get("endGameState", {})
        players_data   = end_game_state.get("players", {})

        for pid_str, p_data in players_data.items():
            # color_id is the universal key — matches playOrder values and event owner fields
            # pid_str (outer key) == p_data["color"] in practice, but we read color explicitly
            color_id = p_data.get("color")

            board.player_colors[color_id] = COLOR_MAP.get(color_id, f"Unknown({color_id})")
            board.player_ranks[color_id]  = p_data.get("rank")

            if p_data.get("winningPlayer") is True:
                board.winning_player = color_id

            vp = p_data.get("victoryPoints", {})
            board.player_vps[color_id].settlements  = vp.get("0", 0)
            board.player_vps[color_id].cities       = vp.get("1", 0)
            board.player_vps[color_id].dev_cards    = vp.get("2", 0)
            board.player_vps[color_id].largest_army = vp.get("3", 0)
            board.player_vps[color_id].longest_road = vp.get("4", 0)

        if self.debug:
            board.summary()
            print(f"color_to_order : {board.color_to_order}")
            print(f"player_colors  : {board.player_colors}")
            print(f"player_ranks   : {board.player_ranks}")
            print(f"winning_player : {board.winning_player} "
                f"({COLOR_MAP.get(board.winning_player, '?')})")

        return board

    def _parse_map_state(self, map_state: Dict[str, Any]) -> CatanBoard:
        """
        Internal method to construct the nodes, edges, and hexes from the map state.
        """
        board = CatanBoard()
        tile_hex_states = map_state.get("tileHexStates", {})
        port_edge_states = map_state.get("portEdgeStates", {})
        tile_edge_states = map_state.get("tileEdgeStates", {})
        tile_corner_states = map_state.get("tileCornerStates", {})

        corner_pos_to_id: Dict[CornerKey, str] = {}
        edge_pos_to_id: Dict[EdgeKey, str] = {}

        # Parse Corners
        for node_id, c in tile_corner_states.items():
            pos = (c["x"], c["y"], c["z"])
            if node_id not in board.nodes:
                board.nodes[node_id] = Node(node_id=node_id, pos=pos)
            corner_pos_to_id[pos] = node_id

        # Closures to handle stateful node/edge registration during map generation
        def _ensure_node_from_pos(pos: CornerKey) -> str:
            if pos in corner_pos_to_id:
                return corner_pos_to_id[pos]
            fallback_id = str(pos)
            if fallback_id not in board.nodes:
                board.nodes[fallback_id] = Node(node_id=fallback_id, pos=pos)
            corner_pos_to_id[pos] = fallback_id
            return fallback_id

        def _register_edge(edge_id, q: int, s: int, z: int):
            pos = (q, s, z)
            if edge_id in board.edges: return
            ep1_pos, ep2_pos = self._endpoints_of_edge(q, s, z)
            ep1_id = _ensure_node_from_pos(ep1_pos)
            ep2_id = _ensure_node_from_pos(ep2_pos)
            board.edges[edge_id] = Edge(edge_id=edge_id, pos=pos, endpoint1=ep1_id, endpoint2=ep2_id)
            edge_pos_to_id[pos] = edge_id

        # Parse Edges
        for edge_id, e in tile_edge_states.items():
            _register_edge(edge_id, e["x"], e["y"], e["z"])
        for edge_id, e in port_edge_states.items():
            _register_edge(edge_id, e["x"], e["y"], e["z"])

        # Parse Hexes
        for hex_id, h in tile_hex_states.items():
            q, s = h["x"], h["y"]
            resource = TILE_TYPE_TO_RESOURCE.get(h["type"], f"type_{h['type']}")
            number = h["diceNumber"]
            
            node_ids = [_ensure_node_from_pos(pos) for pos in self._corners_of_hex(q, s)]
            
            for nid in node_ids:
                if hex_id not in board.nodes[nid].hex_ids:
                    board.nodes[nid].hex_ids.append(hex_id)

            edge_ids = []
            for pos in self._edges_of_hex(q, s):
                if pos not in edge_pos_to_id:
                    _register_edge(str(pos), pos[0], pos[1], pos[2])
                edge_ids.append(edge_pos_to_id[pos])

            board.hexes[hex_id] = Hex(
                hex_id=hex_id, resource=resource, number=number, pos=(q, s),
                node_ids=node_ids, edge_ids=edge_ids, has_robber=(resource == "Desert")
            )

        # Parse Ports onto Nodes
        for pe_id, pe in port_edge_states.items():
            q, s, z = pe["x"], pe["y"], pe["z"]
            port_info = PORT_TYPE_TO_INFO.get(pe["type"], ("unknown", 3))
            ep1_pos, ep2_pos = self._endpoints_of_edge(q, s, z)
            
            for node_id in [_ensure_node_from_pos(ep1_pos), _ensure_node_from_pos(ep2_pos)]:
                board.nodes[node_id].port = port_info
                board.nodes[node_id].port_id = pe_id
                
        return board

