from typing import Dict, Tuple

# --- Type Aliases ---
CornerKey = Tuple[int, int, int]
EdgeKey   = Tuple[int, int, int]

# --- Game Logic Mappings ---
TILE_TYPE_TO_RESOURCE: Dict[int, str] = {
    0: "Desert", 1: "Brick", 2: "Wool",
    3: "Grain", 4: "Ore", 5: "Lumber",
}

PORT_TYPE_TO_INFO: Dict[int, Tuple[str, int]] = {
    1: ("any", 3), 2: ("Brick", 2), 3: ("Wool", 2),
    4: ("Grain", 2), 5: ("Ore", 2), 6: ("Lumber", 2),
}

CORNER_STATE_TO_STRUCTURE: Dict[int, str] = {
    1: "settlement", 2: "city",
}

PIP_COUNT: Dict[int, int] = {
    2: 1, 3: 2, 4: 3, 5: 4, 6: 5, 
    8: 5, 9: 4, 10: 3, 11: 2, 12: 1
}

# --- Visualizer Constants ---
RESOURCE_COLORS: Dict[str, str] = {
    "Desert": "#E8D8A8", "Brick":  "#C96A3D", "Wool":   "#9AD97A",
    "Grain":  "#F4D35E", "Ore":    "#9E9E9E", "Lumber": "#4CAF50",
}

RED_NUMBERS = {6, 8}

PLAYER_COLORS: Dict[int, str] = {
    1: "blue", 
    2: "red", 
    3: "orange", 
    4: "brown", 
    5: "white"
}

COLOR_MAP: Dict[int, str] = {
    1: "Blue",
    2: "Red", 
    3: "Orange",
    4: "Brown",
    5: "White",
    9: "Black",
}