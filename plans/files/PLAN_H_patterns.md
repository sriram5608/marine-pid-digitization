## STATUS
Current: NOT STARTED
Started: —
Completed: —

## Files Created by This Plan
(none yet)

## Task Checklist
- [ ] Step H.1: Define pattern templates in config/patterns.yaml
- [ ] Step H.2: Define class hierarchy in config/class_hierarchy.yaml
- [ ] Step H.3: Implement graph substructure matching
- [ ] Step H.4: Detect tank-to-tank transfer pattern
- [ ] Step H.5: Detect pump recirculation pattern
- [ ] Step H.6: Detect pressure relief pattern
- [ ] Step H.7: Store matches in database
- [ ] Step H.8: Validate pattern detection accuracy

---

# PLAN H — Pattern Recognition & Template Matching

## Goal

Define reusable pipeline patterns (tank-to-tank transfer, pump recirculation, pressure relief systems) and automatically detect them in the component graph. Store matched patterns in the database for instant querying.

## Dependencies

- Plan F completed (graph builder)
- Plan G completed (database)

## Files to Create

1. `configs/patterns.yaml`
2. `configs/class_hierarchy.yaml`
3. `src/patterns/matcher.py`

---

## Step H.1: Pattern Definitions

Create `configs/patterns.yaml`:

```yaml
# Pipeline Pattern Definitions
# Each pattern defines a sequence of component types that form a recognizable configuration.
# The matcher walks the graph looking for paths that match these sequences.

patterns:
  tank_to_tank_transfer:
    description: "Standard transfer between two storage tanks with isolation valves and pump"
    sequence: ["tank", "valve", "pump", "valve", "tank"]
    min_confidence: 0.5
    tags:
      - transfer
      - pumping

  pump_recirculation:
    description: "Pump with recirculation loop back to source tank"
    sequence: ["tank", "valve", "pump", "valve"]
    constraints:
      loop: true   # source and final component are the same or connected
    tags:
      - recirculation
      - pump

  pressure_relief_system:
    description: "Vessel with pressure relief valve and pressure instrument"
    sequence: ["vessel", "relief_valve", "instrument"]
    tags:
      - safety
      - pressure

  heat_exchange_loop:
    description: "Heat exchanger with inlet and outlet isolation valves"
    sequence: ["valve", "heat_exchanger", "valve"]
    tags:
      - heat_transfer

  metering_station:
    description: "Flow measurement station with isolation valves"
    sequence: ["valve", "instrument", "valve"]
    tags:
      - measurement
      - flow

  tank_level_control:
    description: "Tank with level indicator controlling an outlet valve"
    sequence: ["tank", "instrument", "valve"]
    tags:
      - control
      - level

  pump_with_strainer:
    description: "Pump protected by an upstream strainer/filter"
    sequence: ["valve", "fitting", "pump", "valve"]
    tags:
      - pump
      - protection

  simple_pipe_run:
    description: "Direct pipe between two vessels with isolation"
    sequence: ["vessel", "valve", "valve", "vessel"]
    tags:
      - simple
      - isolation
```

---

## Step H.2: Class Hierarchy

Create `configs/class_hierarchy.yaml`:

```yaml
# Class Hierarchy for Flexible Pattern Matching
# Patterns defined with generic types (e.g., "valve") will match any specific subtype.
# This allows "valve" in a pattern to match gate_valve, ball_valve, check_valve, etc.

hierarchy:
  valve:
    - gate_valve
    - ball_valve
    - check_valve
    - butterfly_valve
    - control_valve
    - relief_valve
    - valve        # also matches the generic class itself

  pump:
    - centrifugal_pump
    - positive_displacement_pump
    - pump

  vessel:
    - tank
    - vessel

  tank:
    - tank

  instrument:
    - flow_meter
    - pressure_gauge
    - temperature_sensor
    - level_indicator
    - instrument

  fitting:
    - reducer
    - tee_junction
    - elbow
    - flange
    - fitting

  heat_exchanger:
    - heat_exchanger

  compressor:
    - compressor

  relief_valve:
    - relief_valve
```

---

## Step H.3: Pattern Matcher

Create `src/patterns/matcher.py`:

```python
"""
Pipeline Pattern Matcher
=========================
Walks the component graph and finds paths matching predefined patterns.

Uses DFS to explore all paths from every node, comparing each path's
component-type sequence against known patterns using the class hierarchy
for flexible matching.

Usage:
    from src.patterns.matcher import PatternMatcher
    matcher = PatternMatcher("configs/patterns.yaml", "configs/class_hierarchy.yaml")
    matches = matcher.find_patterns(pipeline_graph)
"""
import yaml
import networkx as nx
from typing import Optional


class PatternMatcher:
    def __init__(
        self,
        patterns_path: str = "configs/patterns.yaml",
        hierarchy_path: str = "configs/class_hierarchy.yaml",
    ):
        with open(patterns_path, "r") as f:
            self.patterns = yaml.safe_load(f)["patterns"]
        
        with open(hierarchy_path, "r") as f:
            self.hierarchy = yaml.safe_load(f)["hierarchy"]

    def find_patterns(self, graph) -> list[dict]:
        """
        Find all pattern matches in a PipelineGraph.
        
        Args:
            graph: PipelineGraph instance (from src.connections.graph_builder)
        
        Returns:
            List of match dicts: {
                'pattern_name': str,
                'pattern_description': str,
                'component_ids': [int, ...],
                'component_types': [str, ...],
                'component_labels': [str, ...],
                'confidence': float,
            }
        """
        G = graph.G
        all_matches = []
        seen_matches = set()  # avoid duplicates

        for pattern_name, pattern_def in self.patterns.items():
            sequence = pattern_def["sequence"]
            min_conf = pattern_def.get("min_confidence", 0.5)

            for node in G.nodes():
                matches = self._match_from_node(G, node, sequence, 0, [])
                for match_path in matches:
                    # Create a hashable key to avoid duplicates
                    key = (pattern_name, tuple(match_path))
                    if key in seen_matches:
                        continue
                    seen_matches.add(key)

                    # Calculate match confidence (average component confidence)
                    confidences = [
                        G.nodes[n].get("confidence", 1.0) for n in match_path
                    ]
                    avg_conf = sum(confidences) / len(confidences) if confidences else 0

                    if avg_conf >= min_conf:
                        all_matches.append({
                            "pattern_name": pattern_name,
                            "pattern_description": pattern_def.get("description", ""),
                            "component_ids": match_path,
                            "component_types": [
                                G.nodes[n].get("type", "unknown") for n in match_path
                            ],
                            "component_labels": [
                                G.nodes[n].get("label", "") for n in match_path
                            ],
                            "confidence": round(avg_conf, 4),
                            "tags": pattern_def.get("tags", []),
                        })

        return all_matches

    def _match_from_node(
        self, G: nx.DiGraph, current: int,
        sequence: list[str], idx: int, path: list[int],
    ) -> list[list[int]]:
        """
        Recursively walk the graph trying to match a pattern sequence.
        Uses class hierarchy for flexible type matching.
        """
        node_type = G.nodes[current].get("type", "")
        target_type = sequence[idx]

        if not self._type_matches(node_type, target_type):
            return []

        new_path = path + [current]

        # Pattern complete
        if idx == len(sequence) - 1:
            return [new_path]

        # Continue to neighbors
        results = []
        for neighbor in G.neighbors(current):
            if neighbor not in new_path:  # avoid cycles
                results.extend(
                    self._match_from_node(G, neighbor, sequence, idx + 1, new_path)
                )
        return results

    def _type_matches(self, actual_type: str, pattern_type: str) -> bool:
        """
        Check if actual component type matches pattern type using hierarchy.
        'valve' in pattern matches 'gate_valve', 'ball_valve', etc.
        """
        if actual_type == pattern_type:
            return True
        
        allowed = self.hierarchy.get(pattern_type, [])
        return actual_type in allowed

    def get_pattern_names(self) -> list[str]:
        """List all defined pattern names."""
        return list(self.patterns.keys())

    def get_pattern_info(self, name: str) -> Optional[dict]:
        """Get details of a specific pattern."""
        return self.patterns.get(name)
```

---

## Deliverables Checklist

After completing Plan H:

- [ ] `configs/patterns.yaml` — 8+ pipeline patterns defined
- [ ] `configs/class_hierarchy.yaml` — type hierarchy for flexible matching
- [ ] `src/patterns/matcher.py` — pattern matching engine
- [ ] Can find "tank_to_tank_transfer" in a graph with tank→valve→pump→valve→tank path
- [ ] Flexible matching: "valve" in pattern matches gate_valve, ball_valve, etc.
- [ ] Deduplication: same path is not reported twice
- [ ] Confidence filtering: low-confidence matches are excluded

## Next Step

→ Proceed to **PLAN I** (Orchestrator Pipeline)
