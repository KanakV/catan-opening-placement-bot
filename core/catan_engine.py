class GameEngine:
    def __init__(self, board):
        self.board = board

    def apply_event(self, event):
        state_change = event.get("stateChange", {})
        self.apply_map_state(state_change.get("mapState", {}))

    def apply_map_state(self, map_state):
        self.apply_corners(map_state.get("tileCornerStates", {}))
        self.apply_edges(map_state.get("tileEdgeStates", {}))

    def apply_corners(self, corner_updates):
        for node_id, update in corner_updates.items():
            node_id = node_id.strip('"')
            if node_id not in self.board.nodes: continue

            node = self.board.nodes[node_id]
            old_owner = node.owner
            new_owner = update.get("owner")
            building  = update.get("buildingType")

            # Apply update
            node.owner     = new_owner
            node.structure = "settlement" if building == 1 else "city" if building == 2 else None

            # Maintain fast-lookup cache safely
            if old_owner != new_owner:
                if old_owner is not None and node_id in self.board.player_nodes[old_owner]:
                    self.board.player_nodes[old_owner].remove(node_id)

                if new_owner is not None and node_id not in self.board.player_nodes[new_owner]:
                    self.board.player_nodes[new_owner].append(node_id)

            # ----------------------------------------------------------------
            # Log every NEW settlement placement in chronological order.
            # We only log when:
            #   - a real player (new_owner is not None) claims a node
            #   - the structure is a settlement (buildingType == 1)
            #   - it was previously unowned (old_owner is None)
            #     → this excludes city upgrades and ownership transfers
            # ----------------------------------------------------------------
            if (new_owner is not None
                    and building == 1
                    and old_owner is None):
                self.board.placement_log.append((new_owner, node_id))
            
            if (new_owner is not None
                    and building == 2):
                self.board.city_log.append((new_owner, node_id))

    def apply_edges(self, edge_updates):
        for edge_id, update in edge_updates.items():
            edge_id = edge_id.strip('"')
            if edge_id not in self.board.edges: continue

            edge = self.board.edges[edge_id]
            old_owner = edge.owner
            new_owner = update.get("owner")

            edge.owner = new_owner

            if old_owner != new_owner:
                if old_owner is not None and edge_id in self.board.player_edges[old_owner]:
                    self.board.player_edges[old_owner].remove(edge_id)

                if new_owner is not None and edge_id not in self.board.player_edges[new_owner]:
                    self.board.player_edges[new_owner].append(edge_id)

    # In catan_engine.py, add to GameEngine:
    def replay_opening_phase(self, events, num_players):
        """Replay the opening snake-draft, skipping non-map events."""
        map_events_seen = 0
        target = num_players * 4
        for event in events:
            ms = event.get("stateChange", {}).get("mapState", {})
            if "tileCornerStates" in ms or "tileEdgeStates" in ms:
                self.apply_event(event)
                map_events_seen += 1
                if map_events_seen == target:
                    break
        return map_events_seen  # return count so caller can validate
