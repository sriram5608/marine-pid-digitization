## STATUS
Current: NOT STARTED
Started: —
Completed: —

## Files Created by This Plan
(none yet)

## Task Checklist
- [ ] Step F.1: Detect pipe lines using OpenCV (Hough transform / contours)
- [ ] Step F.2: Link pipe endpoints to component bounding boxes
- [ ] Step F.3: Determine flow direction
- [ ] Step F.4: Build NetworkX directed graph
- [ ] Step F.5: Handle T-junctions and crossings
- [ ] Step F.6: Export graph for database ingestion
- [ ] Step F.7: Visualise graph overlay on image

---

# PLAN F — Connection Detection & Graph Building

## Goal

Detect pipes/lines between components using OpenCV and build a NetworkX directed graph representing the flow network. This graph enables path queries ("what's between Tank A and Tank B?") and pattern matching.

## Dependencies

- Plan D completed (YOLOv8 model trained — component detections available)
- Plan A completed (OpenCV, NetworkX installed)

## Files to Create

1. `src/connections/line_detector.py`
2. `src/connections/graph_builder.py`

---

## Step F.1: Line Detection

Create `src/connections/line_detector.py`:

```python
"""
Pipe/Line Detection for Pipeline Drawings
==========================================
Detects lines connecting components using:
1. Canny edge detection
2. Morphological operations to clean up
3. Hough Line Transform to find straight lines
4. Spatial proximity to determine which components each line connects

Usage:
    from src.connections.line_detector import LineDetector
    detector = LineDetector()
    connections = detector.find_connections("drawing.png", components)
"""
import cv2
import numpy as np
from typing import Optional


class LineDetector:
    def __init__(
        self,
        canny_low: int = 50,
        canny_high: int = 150,
        hough_threshold: int = 80,
        min_line_length: int = 50,
        max_line_gap: int = 20,
        component_proximity: int = 30,
    ):
        """
        Args:
            canny_low: Lower threshold for Canny edge detection
            canny_high: Upper threshold for Canny edge detection
            hough_threshold: Minimum votes for Hough line detection
            min_line_length: Minimum length of detected lines (pixels)
            max_line_gap: Maximum gap between line segments to merge
            component_proximity: Max pixel distance from line endpoint to component
        """
        self.canny_low = canny_low
        self.canny_high = canny_high
        self.hough_threshold = hough_threshold
        self.min_line_length = min_line_length
        self.max_line_gap = max_line_gap
        self.component_proximity = component_proximity

    def detect_lines(self, image_path: str) -> list:
        """
        Detect all straight lines in a drawing.
        
        Returns:
            List of lines, each as [x1, y1, x2, y2]
        """
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f"Cannot read: {image_path}")
        
        # Edge detection
        edges = cv2.Canny(img, self.canny_low, self.canny_high, apertureSize=3)
        
        # Dilate to connect nearby broken line segments
        kernel = np.ones((3, 3), np.uint8)
        edges = cv2.dilate(edges, kernel, iterations=1)
        
        # Morphological closing to fill small gaps
        edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
        
        # Probabilistic Hough Line Transform
        lines = cv2.HoughLinesP(
            edges,
            rho=1,
            theta=np.pi / 180,
            threshold=self.hough_threshold,
            minLineLength=self.min_line_length,
            maxLineGap=self.max_line_gap,
        )
        
        if lines is None:
            return []
        
        return [line[0].tolist() for line in lines]

    def find_connections(
        self,
        image_path: str,
        components: list[dict],
    ) -> list[dict]:
        """
        Find which components are connected by lines.
        
        Args:
            image_path: Path to the drawing image
            components: List of detected components, each with:
                       'id', 'class_name', 'bbox' [x1,y1,x2,y2], 'center' [cx,cy]
        
        Returns:
            List of connection dicts: {
                'source_id': int,
                'target_id': int,
                'source_class': str,
                'target_class': str,
                'connection_type': 'pipe',
                'line_coords': [x1,y1,x2,y2],
            }
        """
        lines = self.detect_lines(image_path)
        
        connections = []
        seen_pairs = set()
        
        for line in lines:
            x1, y1, x2, y2 = line
            start = np.array([x1, y1])
            end = np.array([x2, y2])
            
            # Find nearest component to each line endpoint
            start_comp = self._find_nearest_component(start, components)
            end_comp = self._find_nearest_component(end, components)
            
            if (start_comp is not None and end_comp is not None 
                and start_comp["id"] != end_comp["id"]):
                
                # Deduplicate (A→B and B→A are the same connection)
                pair = tuple(sorted([start_comp["id"], end_comp["id"]]))
                if pair not in seen_pairs:
                    seen_pairs.add(pair)
                    connections.append({
                        "source_id": start_comp["id"],
                        "target_id": end_comp["id"],
                        "source_class": start_comp["class_name"],
                        "target_class": end_comp["class_name"],
                        "connection_type": "pipe",
                        "line_coords": line,
                    })
        
        return connections

    def _find_nearest_component(
        self,
        point: np.ndarray,
        components: list[dict],
    ) -> Optional[dict]:
        """Find the nearest component to a point within proximity threshold."""
        best = None
        best_dist = self.component_proximity
        
        for comp in components:
            # Check distance to component bounding box (not just center)
            dist = self._point_to_bbox_distance(point, comp["bbox"])
            if dist < best_dist:
                best_dist = dist
                best = comp
        
        return best

    def _point_to_bbox_distance(self, point: np.ndarray, bbox: list) -> float:
        """
        Calculate minimum distance from a point to a bounding box.
        Returns 0 if point is inside the box.
        """
        x, y = point
        x1, y1, x2, y2 = bbox
        
        # Clamp point to bbox
        cx = max(x1, min(x, x2))
        cy = max(y1, min(y, y2))
        
        return np.sqrt((x - cx) ** 2 + (y - cy) ** 2)

    def visualize_connections(
        self,
        image_path: str,
        components: list[dict],
        connections: list[dict],
        output_path: str,
    ):
        """Draw detected connections on the image for debugging."""
        img = cv2.imread(image_path)
        
        # Draw component bounding boxes
        for comp in components:
            x1, y1, x2, y2 = [int(v) for v in comp["bbox"]]
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            label = f"{comp.get('tag_label', comp['class_name'])}"
            cv2.putText(img, label, (x1, y1 - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        
        # Draw connections as colored lines
        for conn in connections:
            # Find component centers
            src = next(c for c in components if c["id"] == conn["source_id"])
            tgt = next(c for c in components if c["id"] == conn["target_id"])
            sc = [int(v) for v in src["center"]]
            tc = [int(v) for v in tgt["center"]]
            cv2.arrowedLine(img, tuple(sc), tuple(tc), (255, 0, 0), 2, tipLength=0.03)
        
        cv2.imwrite(output_path, img)
        return output_path
```

---

## Step F.2: Graph Builder

Create `src/connections/graph_builder.py`:

```python
"""
Pipeline Graph Builder
======================
Builds a NetworkX directed graph from detected components and connections.
Enables: path queries, flow analysis, pattern matching, export.

Usage:
    from src.connections.graph_builder import PipelineGraph
    graph = PipelineGraph()
    graph.add_components(components)
    graph.add_connections(connections)
    paths = graph.get_flow_path("T-101", "T-205")
"""
import networkx as nx
import json
from typing import Optional


class PipelineGraph:
    def __init__(self):
        self.G = nx.DiGraph()

    def add_component(
        self, comp_id: int, comp_type: str,
        label: str = "", bbox: list = None, confidence: float = 0.0,
    ):
        """Add a component as a node in the graph."""
        self.G.add_node(
            comp_id,
            type=comp_type,
            label=label,
            bbox=bbox or [],
            confidence=confidence,
        )

    def add_components(self, components: list[dict]):
        """Bulk add components."""
        for comp in components:
            self.add_component(
                comp_id=comp["id"],
                comp_type=comp["class_name"],
                label=comp.get("tag_label", ""),
                bbox=comp.get("bbox", []),
                confidence=comp.get("confidence", 0),
            )

    def add_connection(
        self, source_id: int, target_id: int,
        conn_type: str = "pipe", bidirectional: bool = True,
    ):
        """Add a connection (edge) between two components."""
        self.G.add_edge(source_id, target_id, type=conn_type)
        if bidirectional:
            self.G.add_edge(target_id, source_id, type=conn_type)

    def add_connections(self, connections: list[dict]):
        """Bulk add connections."""
        for conn in connections:
            self.add_connection(
                source_id=conn["source_id"],
                target_id=conn["target_id"],
                conn_type=conn.get("connection_type", "pipe"),
            )

    def get_flow_path(self, start_label: str, end_label: str) -> list[list]:
        """
        Find all flow paths between two labeled components.
        Labels are tag numbers like 'T-101', 'V-205'.
        """
        start_id = self._find_node_by_label(start_label)
        end_id = self._find_node_by_label(end_label)
        
        if start_id is None or end_id is None:
            return []
        
        try:
            paths = list(nx.all_simple_paths(self.G, start_id, end_id, cutoff=15))
            return paths
        except nx.NetworkXNoPath:
            return []

    def get_path_description(self, path: list) -> list[dict]:
        """Convert a path (list of node IDs) to human-readable description."""
        description = []
        for node_id in path:
            data = self.G.nodes[node_id]
            description.append({
                "id": node_id,
                "type": data.get("type", "unknown"),
                "label": data.get("label", ""),
            })
        return description

    def get_neighbors(self, comp_id: int) -> list[dict]:
        """Get all components connected to a given component."""
        neighbors = []
        for n in self.G.neighbors(comp_id):
            data = self.G.nodes[n]
            neighbors.append({"id": n, **data})
        return neighbors

    def get_components_by_type(self, comp_type: str) -> list[dict]:
        """Get all components of a given type."""
        results = []
        for node_id, data in self.G.nodes(data=True):
            if data.get("type") == comp_type:
                results.append({"id": node_id, **data})
        return results

    def get_subgraph_between(self, start_id: int, end_id: int) -> "PipelineGraph":
        """Extract the subgraph containing all paths between two nodes."""
        all_nodes = set()
        try:
            for path in nx.all_simple_paths(self.G, start_id, end_id, cutoff=15):
                all_nodes.update(path)
        except nx.NetworkXNoPath:
            pass
        
        sub = PipelineGraph()
        sub.G = self.G.subgraph(all_nodes).copy()
        return sub

    def summary(self) -> dict:
        """Get graph statistics."""
        from collections import Counter
        type_counts = Counter(
            data.get("type", "unknown") for _, data in self.G.nodes(data=True)
        )
        return {
            "total_nodes": self.G.number_of_nodes(),
            "total_edges": self.G.number_of_edges(),
            "component_types": dict(type_counts),
            "is_connected": nx.is_weakly_connected(self.G) if self.G.number_of_nodes() > 0 else False,
            "connected_components": nx.number_weakly_connected_components(self.G),
        }

    def export_json(self, filepath: str):
        """Export graph as JSON (for visualization or storage)."""
        data = nx.node_link_data(self.G)
        with open(filepath, "w") as f:
            json.dump(data, f, indent=2, default=str)

    def import_json(self, filepath: str):
        """Import graph from JSON."""
        with open(filepath, "r") as f:
            data = json.load(f)
        self.G = nx.node_link_graph(data)

    def _find_node_by_label(self, label: str) -> Optional[int]:
        """Find a node by its tag label."""
        for node_id, data in self.G.nodes(data=True):
            if data.get("label", "").upper() == label.upper():
                return node_id
        return None
```

---

## Deliverables Checklist

After completing Plan F:

- [ ] `src/connections/line_detector.py` — Hough-based pipe line detection
- [ ] `src/connections/graph_builder.py` — NetworkX graph with query capabilities
- [ ] Can detect lines in a pipeline drawing
- [ ] Can determine which components each line connects
- [ ] Can build a directed graph from components + connections
- [ ] Can query paths between any two labeled components
- [ ] Can export/import graph as JSON
- [ ] Debug visualization shows connections drawn on the image

## Next Step

→ Proceed to **PLAN G** (Database Design & Storage)
