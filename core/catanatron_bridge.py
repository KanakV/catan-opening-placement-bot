"""
catanatron_bridge.py
====================
Converts a catanatron Board snapshot into our CatanBoard so FeatureExtractor
can score candidate nodes on a simulated game.

Based on catanatron's public API (confirmed by introspection):
  m.land_tiles : dict {coord: LandTile}     — LandTile has .resource, .number, .nodes, .edges
  m.port_nodes : dict {resource_or_None: set(node_id)}   OR  {node_id: (resource, ratio)}
                  (we handle both shapes defensively below)
  tile.nodes   : {NodeRef: int}             — global integer node ids
  tile.edges   : {EdgeRef: (int, int)}      — endpoint node ids
  board.buildings : {node_id: (Color, "SETTLEMENT" | "CITY")}
"""

from .catan_models import CatanBoard, Node, Edge, Hex


# ────────────────────────────────────────────────────────────────────────────
# Color mapping: catanatron Color enum  →  integer color IDs your CatanBoard uses
# (matching catan_constants.COLOR_MAP)
# ────────────────────────────────────────────────────────────────────────────
_COLOR_NAME_TO_INT = {
    "BLUE":   1,
    "RED":    2,
    "ORANGE": 3,
    "BROWN":  4,    # catanatron doesn't use BROWN but kept for parity
    "WHITE":  5,
}

def _color_to_int(color) -> int:
    """Convert catanatron Color enum → integer color id used in CatanBoard."""
    return _COLOR_NAME_TO_INT[color.name]


# ────────────────────────────────────────────────────────────────────────────
# Resource mapping: catanatron strings  →  your strings
# ────────────────────────────────────────────────────────────────────────────
_RESOURCE_MAP = {
    "WOOD":   "Lumber",
    "BRICK":  "Brick",
    "SHEEP":  "Wool",
    "WHEAT":  "Grain",
    "ORE":    "Ore",
    None:     "Desert",
}

_PORT_RATIO = {  # for the 3:1 generic vs 2:1 specific port
    None: 3,
}


# ────────────────────────────────────────────────────────────────────────────
# Main converter
# ────────────────────────────────────────────────────────────────────────────
def board_from_catanatron(ct_board) -> CatanBoard:
    """
    Build a CatanBoard from a catanatron Board snapshot.

    Captures:
      - All hexes (with resource + dice number)
      - All nodes (with hex membership and port info)
      - All edges (with endpoints)
      - Any settlements/cities already placed → placement_log + node.owner
    """
    board = CatanBoard()
    m = ct_board.map

    # ── 1. HEXES + NODES ─────────────────────────────────────────────────────
    # m.land_tiles is a clean dict of just the resource-bearing tiles.
    for coord, tile in m.land_tiles.items():
        hex_id = str(coord)
        resource = _RESOURCE_MAP.get(tile.resource, "Desert")
        number = tile.number if tile.number is not None else 0

        # Tile.nodes is {NodeRef: int}; values are global node IDs
        node_ids = [str(nid) for nid in tile.nodes.values()]

        # Tile.edges is {EdgeRef: (int, int)}; values are endpoint tuples.
        # We invent edge IDs from sorted endpoint tuples so they're stable
        # across hexes that share an edge.
        edge_ids = []
        for endpoints in tile.edges.values():
            ep1, ep2 = sorted(endpoints)
            eid = f"{ep1}-{ep2}"
            edge_ids.append(eid)

        board.hexes[hex_id] = Hex(
            hex_id=hex_id,
            resource=resource,
            number=number,
            pos=(coord[0], coord[1]),
            node_ids=node_ids,
            edge_ids=edge_ids,
            has_robber=(coord == ct_board.robber_coordinate),
        )

        # Register nodes (idempotent)
        for nid in node_ids:
            if nid not in board.nodes:
                board.nodes[nid] = Node(node_id=nid, pos=(0, 0, 0))
            if hex_id not in board.nodes[nid].hex_ids:
                board.nodes[nid].hex_ids.append(hex_id)

    # ── 2. EDGES ─────────────────────────────────────────────────────────────
    # Walk all land tiles again to register edges with their endpoints.
    # Using a set to dedupe shared edges between adjacent hexes.
    seen_edges = set()
    for tile in m.land_tiles.values():
        for endpoints in tile.edges.values():
            ep1, ep2 = sorted(endpoints)
            eid = f"{ep1}-{ep2}"
            if eid in seen_edges:
                continue
            seen_edges.add(eid)
            board.edges[eid] = Edge(
                edge_id=eid,
                pos=(0, 0, 0),
                endpoint1=str(ep1),
                endpoint2=str(ep2),
            )

    # ── 3. PORTS ─────────────────────────────────────────────────────────────
    # m.port_nodes shape varies across catanatron versions. We handle both:
    #   (a) dict {resource_or_None: set(node_id)}   — newer
    #   (b) dict {node_id: (resource, ratio)}       — older
    port_nodes = getattr(m, "port_nodes", {})

    if port_nodes:
        first_key = next(iter(port_nodes))
        first_val = port_nodes[first_key]

        if isinstance(first_val, (set, list, tuple)) and not isinstance(first_val, str):
            # Shape (a): {resource_or_None: set(node_ids)}
            for resource, node_set in port_nodes.items():
                port_resource = _RESOURCE_MAP.get(resource, "any") if resource else "any"
                port_ratio = 3 if resource is None else 2
                for nid in node_set:
                    nid_str = str(nid)
                    if nid_str in board.nodes:
                        board.nodes[nid_str].port = (port_resource, port_ratio)
                        board.nodes[nid_str].port_id = f"port_{port_resource}_{nid_str}"
        else:
            # Shape (b): {node_id: (resource, ratio)} or similar
            for nid, info in port_nodes.items():
                if isinstance(info, tuple) and len(info) >= 2:
                    resource, ratio = info[0], info[1]
                else:
                    resource, ratio = info, 3
                port_resource = _RESOURCE_MAP.get(resource, "any") if resource else "any"
                nid_str = str(nid)
                if nid_str in board.nodes:
                    board.nodes[nid_str].port = (port_resource, ratio)
                    board.nodes[nid_str].port_id = f"port_{port_resource}_{nid_str}"

    # ── 4. EXISTING BUILDINGS ────────────────────────────────────────────────
    # ct_board.buildings = {node_id: (Color, "SETTLEMENT" | "CITY")}
    # We log them in placement_log so FeatureExtractor sees current occupancy.
    # Note: this isn't chronological — validate.py builds its own chronological
    # log from intercepted opening-phase actions. This is just for occupancy.
    buildings = getattr(ct_board, "buildings", {})
    for nid, info in buildings.items():
        color, btype = info
        color_id = _color_to_int(color)
        nid_str = str(nid)
        if nid_str not in board.nodes:
            continue
        board.nodes[nid_str].owner = color_id
        # btype may be a string "SETTLEMENT"/"CITY" or an enum — normalize
        btype_name = btype.name if hasattr(btype, "name") else str(btype)
        board.nodes[nid_str].structure = "city" if "CITY" in btype_name.upper() else "settlement"

        if nid_str not in board.player_nodes[color_id]:
            board.player_nodes[color_id].append(nid_str)
        board.placement_log.append((color_id, nid_str))

    return board
