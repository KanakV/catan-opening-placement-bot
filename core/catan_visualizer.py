import math
import matplotlib.pyplot as plt
from matplotlib.patches import RegularPolygon, Circle
from collections import defaultdict
import matplotlib

# Import visual parameters
from .catan_constants import RESOURCE_COLORS, RED_NUMBERS, PLAYER_COLORS

matplotlib.use("TkAgg")

class CatanVisualizer:
    def __init__(self, hex_size=1.0, figsize=(14, 11)):
        self.hex_size = hex_size
        plt.ion()
        self.fig, self.ax = plt.subplots(figsize=figsize)
        plt.show(block=False)
        self.fig.canvas.mpl_connect('close_event', self._on_close)
        self._closed = False

    def draw(self, board):
        self.ax.cla()
        self._draw_hexes(board)
        self._draw_numbers(board)
        self._draw_ports(board)
        self._draw_edges_and_roads(board)
        self._draw_nodes_and_settlements(board)
        self.ax.set_aspect("equal")
        self.ax.axis("off")
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()

    def close(self):
        self._closed = True
        plt.close(self.fig)
        
    def _hex_to_pixel(self, q, s):
        x = self.hex_size * math.sqrt(3) * (q + s / 2)
        y = self.hex_size * 1.5 * s
        return x, y

    def _corner_to_pixel(self, q, s, z):
        cx, cy = self._hex_to_pixel(q, s)
        return (cx, cy - self.hex_size) if z == 0 else (cx, cy + self.hex_size)

    def _draw_hexes(self, board):
        for hex_obj in board.hexes.values():
            x, y = self._hex_to_pixel(*hex_obj.pos)
            color = RESOURCE_COLORS.get(hex_obj.resource, "#DDDDDD")
            patch = RegularPolygon((x, y), numVertices=6, radius=self.hex_size,
                                   orientation=0, edgecolor="black", facecolor=color, linewidth=2)
            self.ax.add_patch(patch)

    def _draw_numbers(self, board):
        for hex_obj in board.hexes.values():
            x, y = self._hex_to_pixel(*hex_obj.pos)
            if hex_obj.resource != "Desert":
                color = "red" if hex_obj.number in RED_NUMBERS else "black"
                self.ax.text(x, y, str(hex_obj.number), ha="center", va="center",
                             fontsize=15, fontweight="bold", color=color,
                             bbox=dict(boxstyle="circle,pad=0.38", facecolor="white", edgecolor="black"))
            if hex_obj.has_robber:
                self.ax.add_patch(Circle((x, y - 0.42), radius=0.18, color="black", alpha=0.85))

    def _draw_ports(self, board):
        port_groups = defaultdict(list)
        for node in board.nodes.values():
            if node.port_id is not None:
                port_groups[node.port_id].append(node)

        for nodes in port_groups.values():
            port_type, ratio = nodes[0].port
            coords = [self._corner_to_pixel(*n.pos) for n in nodes]
            avg_x = sum(c[0] for c in coords) / len(coords)
            avg_y = sum(c[1] for c in coords) / len(coords)
            length = math.sqrt(avg_x**2 + avg_y**2)
            dx, dy = (avg_x / length, avg_y / length) if length else (0, 1)

            cx = avg_x + dx * (self.hex_size * 0.85)
            cy = avg_y + dy * (self.hex_size * 0.85)

            for x, y in coords:
                self.ax.plot([x, cx], [y, cy], linewidth=2, color="navy", zorder=5)

            self.ax.add_patch(Circle((cx, cy), radius=0.28 * self.hex_size,
                                     facecolor="white", edgecolor="navy", linewidth=2, zorder=6))
            label = f"{ratio}:1" if port_type == "any" else f"{port_type}\n{ratio}:1"
            self.ax.text(cx, cy, label, fontsize=7, ha="center", va="center", color="black", zorder=7)

    def _draw_edges_and_roads(self, board):
        for edge in board.edges.values():
            n1 = board.nodes[edge.endpoint1]
            n2 = board.nodes[edge.endpoint2]
            x1, y1 = self._corner_to_pixel(*n1.pos)
            x2, y2 = self._corner_to_pixel(*n2.pos)
            color = PLAYER_COLORS.get(edge.owner, "black") if edge.owner is not None else "black"
            width = 4 if edge.owner is not None else 1.5
            self.ax.plot([x1, x2], [y1, y2], linewidth=width, color=color)

    def _draw_nodes_and_settlements(self, board):
        for node in board.nodes.values():
            x, y = self._corner_to_pixel(*node.pos)
            
            # Defaults for empty nodes
            color = "white"
            size = 40
            marker_shape = "o" # Circle
            
            if node.owner is not None:
                # Get the player's color
                color = PLAYER_COLORS.get(node.owner, "gray")
                
                if node.structure == "city":
                    size = 250
                    marker_shape = "p" # Pentagon (looks like a house/city)
                else:
                    # Settlement
                    size = 150
                    marker_shape = "s" # Bigger square
                    
            self.ax.scatter(
                x, y, 
                s=size, 
                c=color, 
                edgecolors="black", 
                marker=marker_shape, 
                zorder=10
            )
    
    def _on_close(self, event):
        self._closed = True

    def is_closed(self):
        return self._closed

