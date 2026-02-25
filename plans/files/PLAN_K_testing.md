## STATUS
Current: NOT STARTED
Started: —
Completed: —

## Files Created by This Plan
(none yet)

## Task Checklist
- [ ] Step K.1: Set up pytest configuration
- [ ] Step K.2: Write unit tests for preprocessing (Plan B)
- [ ] Step K.3: Write unit tests for OCR module (Plan E)
- [ ] Step K.4: Write unit tests for connection detection (Plan F)
- [ ] Step K.5: Write unit tests for database layer (Plan G)
- [ ] Step K.6: Write unit tests for pattern matching (Plan H)
- [ ] Step K.7: Write unit tests for API endpoints (Plan J)
- [ ] Step K.8: Write end-to-end integration test
- [ ] Step K.9: Achieve >80% test coverage

---

# PLAN K — Testing & Validation

## Goal

Create a comprehensive test suite to validate each module independently and the full pipeline end-to-end. Use pytest (free). Tests should verify correctness without requiring GPU or the full trained model (mock where needed).

## Dependencies

- All previous plans (A through J) completed
- `pytest` and `httpx` installed

## Files to Create

One test file per module, plus fixtures.

---

## Step K.1: Test Fixtures

Create `tests/conftest.py`:

```python
"""
Shared test fixtures for the pipeline detection test suite.
"""
import os
import sys
import pytest
import tempfile
import shutil
import numpy as np
import cv2
import json

# Add project root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@pytest.fixture
def tmp_dir():
    """Provide a temporary directory that is cleaned up after each test."""
    d = tempfile.mkdtemp()
    yield d
    shutil.rmtree(d)


@pytest.fixture
def sample_image(tmp_dir):
    """Create a simple test image (white background with black shapes)."""
    img = np.ones((1000, 1500, 3), dtype=np.uint8) * 255
    # Draw some rectangles to simulate components
    cv2.rectangle(img, (100, 100), (200, 180), (0, 0, 0), 2)  # "tank"
    cv2.rectangle(img, (400, 100), (480, 160), (0, 0, 0), 2)  # "valve"
    cv2.rectangle(img, (700, 100), (800, 180), (0, 0, 0), 2)  # "pump"
    # Draw lines connecting them
    cv2.line(img, (200, 140), (400, 130), (0, 0, 0), 2)
    cv2.line(img, (480, 130), (700, 140), (0, 0, 0), 2)
    # Add text
    cv2.putText(img, "T-101", (110, 220), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
    cv2.putText(img, "V-201", (410, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
    cv2.putText(img, "P-301", (710, 220), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
    
    path = os.path.join(tmp_dir, "test_drawing.png")
    cv2.imwrite(path, img)
    return path


@pytest.fixture
def large_image(tmp_dir):
    """Create a large test image that requires tiling (5000x3000)."""
    img = np.ones((3000, 5000, 3), dtype=np.uint8) * 255
    # Scatter some shapes
    for x in range(200, 4800, 600):
        for y in range(200, 2800, 500):
            cv2.rectangle(img, (x, y), (x+60, y+40), (0, 0, 0), 2)
    path = os.path.join(tmp_dir, "large_drawing.png")
    cv2.imwrite(path, img)
    return path


@pytest.fixture
def sample_yolo_labels(tmp_dir):
    """Create sample YOLO format label file."""
    labels = "0 0.1333 0.1400 0.0667 0.0800\n1 0.2933 0.1300 0.0533 0.0600\n2 0.5000 0.1400 0.0667 0.0800\n"
    path = os.path.join(tmp_dir, "test_drawing.txt")
    with open(path, "w") as f:
        f.write(labels)
    return path


@pytest.fixture
def sample_components():
    """Sample detected components for testing."""
    return [
        {"id": 0, "class_name": "tank", "class_id": 0, "confidence": 0.92,
         "bbox": [100, 100, 200, 180], "center": [150, 140], "tag_label": "T-101"},
        {"id": 1, "class_name": "valve", "class_id": 1, "confidence": 0.88,
         "bbox": [400, 100, 480, 160], "center": [440, 130]},
        {"id": 2, "class_name": "pump", "class_id": 2, "confidence": 0.95,
         "bbox": [700, 100, 800, 180], "center": [750, 140]},
        {"id": 3, "class_name": "valve", "class_id": 1, "confidence": 0.85,
         "bbox": [1000, 100, 1080, 160], "center": [1040, 130]},
        {"id": 4, "class_name": "tank", "class_id": 0, "confidence": 0.91,
         "bbox": [1300, 100, 1400, 180], "center": [1350, 140], "tag_label": "T-102"},
    ]


@pytest.fixture
def sample_connections():
    """Sample connections between components."""
    return [
        {"source_id": 0, "target_id": 1, "connection_type": "pipe"},
        {"source_id": 1, "target_id": 2, "connection_type": "pipe"},
        {"source_id": 2, "target_id": 3, "connection_type": "pipe"},
        {"source_id": 3, "target_id": 4, "connection_type": "pipe"},
    ]


@pytest.fixture
def test_db(tmp_dir):
    """Create a temporary test database."""
    from src.database.db_manager import DatabaseManager
    db_path = os.path.join(tmp_dir, "test.db")
    db = DatabaseManager(db_path)
    db.init_db()
    return db
```

---

## Step K.2: Test Files

Create each test file in the `tests/` directory:

### `tests/test_image_enhancer.py`
```python
"""Tests for image enhancement module."""
import cv2
from src.preprocessing.image_enhancer import ImageEnhancer


def test_enhance_creates_output(sample_image, tmp_dir):
    enhancer = ImageEnhancer()
    output = enhancer.enhance(sample_image, f"{tmp_dir}/enhanced.png")
    assert os.path.exists(output)


def test_enhanced_image_is_3_channel(sample_image, tmp_dir):
    enhancer = ImageEnhancer()
    output = enhancer.enhance(sample_image, f"{tmp_dir}/enhanced.png")
    img = cv2.imread(output)
    assert img.shape[2] == 3, "Enhanced image must be 3-channel for YOLO"


def test_enhanced_image_same_dimensions(sample_image, tmp_dir):
    enhancer = ImageEnhancer()
    original = cv2.imread(sample_image)
    output = enhancer.enhance(sample_image, f"{tmp_dir}/enhanced.png")
    enhanced = cv2.imread(output)
    assert original.shape[:2] == enhanced.shape[:2]


def test_image_info(sample_image):
    enhancer = ImageEnhancer()
    info = enhancer.get_image_info(sample_image)
    assert info["width"] == 1500
    assert info["height"] == 1000
    assert info["channels"] == 3
    assert info["is_large"] is False
```

### `tests/test_tiler.py`
```python
"""Tests for image tiling module."""
import os
from src.preprocessing.tiler import ImageTiler, remap_detections_to_original


def test_slice_image_creates_tiles(large_image, tmp_dir):
    tiler = ImageTiler(tile_size=640, overlap=0.2)
    tiles = tiler.slice_image(large_image, tmp_dir)
    assert len(tiles) > 0
    for tile in tiles:
        assert os.path.exists(os.path.join(tmp_dir, tile.filename))


def test_tile_size_is_correct(large_image, tmp_dir):
    tiler = ImageTiler(tile_size=640)
    tiles = tiler.slice_image(large_image, tmp_dir)
    import cv2
    for tile in tiles[:3]:
        img = cv2.imread(os.path.join(tmp_dir, tile.filename))
        assert img.shape[0] == 640
        assert img.shape[1] == 640


def test_remap_detections():
    from src.preprocessing.tiler import Tile
    tile = Tile(filename="t.png", x_offset=500, y_offset=300,
                width=640, height=640, tile_size=640)
    detections = [{"bbox": [10, 20, 50, 60], "class": "valve"}]
    remapped = remap_detections_to_original(detections, tile)
    assert remapped[0]["bbox"] == [510, 320, 550, 360]


def test_overlap_creates_more_tiles(large_image, tmp_dir):
    tiler_low = ImageTiler(tile_size=640, overlap=0.1)
    tiler_high = ImageTiler(tile_size=640, overlap=0.4)
    tiles_low = tiler_low.slice_image(large_image, f"{tmp_dir}/low", save_tiles=False)
    tiles_high = tiler_high.slice_image(large_image, f"{tmp_dir}/high", save_tiles=False)
    assert len(tiles_high) > len(tiles_low)
```

### `tests/test_tag_patterns.py`
```python
"""Tests for tag pattern recognition."""
from src.ocr.tag_patterns import classify_tag, filter_tags


def test_tank_tag():
    result = classify_tag("T-101")
    assert result is not None
    assert result["type"] == "tank"
    assert result["tag"] == "T-101"


def test_valve_tag():
    assert classify_tag("V-205")["type"] == "valve"
    assert classify_tag("PSV-101")["type"] == "valve"


def test_pump_tag():
    assert classify_tag("P-301")["type"] == "pump"


def test_instrument_tag():
    assert classify_tag("FI-101")["type"] == "instrument"
    assert classify_tag("PI-201")["type"] == "instrument"
    assert classify_tag("TI-301")["type"] == "instrument"


def test_non_tag_text():
    assert classify_tag("HELLO") is None
    assert classify_tag("123") is None
    assert classify_tag("NOTE:") is None


def test_filter_tags():
    texts = [
        {"text": "T-101", "confidence": 0.9, "center": [100, 100], "bbox": [90,90,110,110]},
        {"text": "NOTES", "confidence": 0.8, "center": [200, 200], "bbox": [190,190,210,210]},
        {"text": "V-205", "confidence": 0.95, "center": [300, 300], "bbox": [290,290,310,310]},
    ]
    tagged = filter_tags(texts)
    assert len(tagged) == 2
    assert tagged[0]["text"] == "T-101"
    assert tagged[1]["text"] == "V-205"
```

### `tests/test_label_matcher.py`
```python
"""Tests for label-to-component matching."""
from src.ocr.label_matcher import LabelMatcher


def test_matches_nearest_component(sample_components):
    texts = [
        {"text": "V-201", "confidence": 0.9, "center": [445, 190],
         "bbox": [410, 180, 480, 200]},
    ]
    matcher = LabelMatcher(max_distance=200)
    assignments = matcher.match(texts, sample_components)
    assert len(assignments) == 1
    assert assignments[0]["component_id"] == 1  # nearest valve


def test_respects_max_distance(sample_components):
    texts = [
        {"text": "V-999", "confidence": 0.9, "center": [5000, 5000],
         "bbox": [4990, 4990, 5010, 5010]},
    ]
    matcher = LabelMatcher(max_distance=100)
    assignments = matcher.match(texts, sample_components)
    assert len(assignments) == 0  # too far from any component
```

### `tests/test_graph.py`
```python
"""Tests for graph builder."""
from src.connections.graph_builder import PipelineGraph


def test_add_components_and_connections(sample_components, sample_connections):
    graph = PipelineGraph()
    graph.add_components(sample_components)
    graph.add_connections(sample_connections)
    summary = graph.summary()
    assert summary["total_nodes"] == 5
    assert summary["total_edges"] >= 4


def test_flow_path(sample_components, sample_connections):
    graph = PipelineGraph()
    graph.add_components(sample_components)
    graph.add_connections(sample_connections)
    paths = graph.get_flow_path("T-101", "T-102")
    assert len(paths) >= 1
    assert len(paths[0]) == 5  # tank → valve → pump → valve → tank


def test_export_import_json(sample_components, sample_connections, tmp_dir):
    graph = PipelineGraph()
    graph.add_components(sample_components)
    graph.add_connections(sample_connections)
    
    path = f"{tmp_dir}/graph.json"
    graph.export_json(path)
    
    graph2 = PipelineGraph()
    graph2.import_json(path)
    assert graph2.summary()["total_nodes"] == 5
```

### `tests/test_database.py`
```python
"""Tests for database operations."""
import json


def test_create_project(test_db):
    pid = test_db.create_project("TestProject", "A test project")
    assert pid > 0
    projects = test_db.get_projects()
    assert len(projects) == 1
    assert projects[0]["name"] == "TestProject"


def test_duplicate_project_returns_same_id(test_db):
    pid1 = test_db.create_project("TestProject")
    pid2 = test_db.create_project("TestProject")
    assert pid1 == pid2


def test_store_and_retrieve_drawing(test_db):
    pid = test_db.create_project("TestProject")
    did = test_db.store_drawing(pid, "drawing.pdf", page_number=1)
    drawing = test_db.get_drawing(did)
    assert drawing["filename"] == "drawing.pdf"
    assert drawing["status"] == "processing"


def test_is_already_analyzed(test_db):
    pid = test_db.create_project("TestProject")
    assert test_db.is_already_analyzed("drawing.pdf") is False
    did = test_db.store_drawing(pid, "drawing.pdf")
    test_db.update_drawing_status(did, "completed")
    assert test_db.is_already_analyzed("drawing.pdf") is True


def test_store_and_search_components(test_db, sample_components):
    pid = test_db.create_project("TestProject")
    did = test_db.store_drawing(pid, "drawing.pdf")
    ids = test_db.store_components(did, sample_components)
    assert len(ids) == 5
    
    # Search by tag
    results = test_db.search_by_tag("T-101")
    assert len(results) >= 1
    assert results[0]["tag_label"] == "T-101"
    
    # Search by class
    valves = test_db.search_by_class("valve")
    assert len(valves) == 2


def test_project_summary(test_db, sample_components):
    pid = test_db.create_project("TestProject")
    did = test_db.store_drawing(pid, "drawing.pdf")
    test_db.store_components(did, sample_components)
    
    summary = test_db.get_project_summary(pid)
    assert summary["drawing_count"] == 1
    assert summary["component_counts"]["tank"] == 2
    assert summary["component_counts"]["valve"] == 2
    assert summary["component_counts"]["pump"] == 1
```

### `tests/test_patterns.py`
```python
"""Tests for pattern matching."""
import os
import yaml
from src.connections.graph_builder import PipelineGraph
from src.patterns.matcher import PatternMatcher


def test_detects_tank_to_tank_transfer(sample_components, sample_connections, tmp_dir):
    # Build graph: tank → valve → pump → valve → tank
    graph = PipelineGraph()
    graph.add_components(sample_components)
    graph.add_connections(sample_connections)
    
    # Create minimal pattern config
    patterns = {"patterns": {
        "tank_to_tank_transfer": {
            "description": "Tank to tank transfer",
            "sequence": ["tank", "valve", "pump", "valve", "tank"],
            "min_confidence": 0.0,
        }
    }}
    hierarchy = {"hierarchy": {
        "tank": ["tank"], "valve": ["valve"],
        "pump": ["pump"], "vessel": ["tank", "vessel"],
        "instrument": ["instrument"],
    }}
    
    patterns_path = os.path.join(tmp_dir, "patterns.yaml")
    hierarchy_path = os.path.join(tmp_dir, "hierarchy.yaml")
    with open(patterns_path, "w") as f:
        yaml.dump(patterns, f)
    with open(hierarchy_path, "w") as f:
        yaml.dump(hierarchy, f)
    
    matcher = PatternMatcher(patterns_path, hierarchy_path)
    matches = matcher.find_patterns(graph)
    
    assert len(matches) >= 1
    assert matches[0]["pattern_name"] == "tank_to_tank_transfer"
    assert len(matches[0]["component_ids"]) == 5
```

### `tests/test_api.py`
```python
"""Tests for the FastAPI endpoints."""
import pytest
from fastapi.testclient import TestClient
from src.api.main import app

client = TestClient(app)


def test_health_check():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_list_projects():
    response = client.get("/projects")
    assert response.status_code == 200
    assert isinstance(response.json(), list)


def test_list_patterns():
    response = client.get("/patterns")
    assert response.status_code == 200


def test_search_tag_not_found():
    response = client.get("/search/tag/NONEXISTENT-999")
    assert response.status_code == 200
    assert response.json()["count"] == 0


def test_drawing_not_found():
    response = client.get("/drawings/99999")
    assert response.status_code == 404
```

---

## Step K.3: Run Tests

```bash
# Run all tests
pytest tests/ -v

# Run specific test file
pytest tests/test_database.py -v

# Run with coverage report
pip install pytest-cov
pytest tests/ -v --cov=src --cov-report=term-missing

# Run only fast tests (skip integration tests that need model)
pytest tests/ -v -k "not test_detection and not test_pipeline"
```

---

## Deliverables Checklist

After completing Plan K:

- [ ] `tests/conftest.py` — shared fixtures
- [ ] `tests/test_image_enhancer.py` — image enhancement tests
- [ ] `tests/test_tiler.py` — tiling and coordinate remapping tests
- [ ] `tests/test_tag_patterns.py` — tag classification tests
- [ ] `tests/test_label_matcher.py` — label-to-component matching tests
- [ ] `tests/test_graph.py` — graph building and path query tests
- [ ] `tests/test_database.py` — all CRUD and search operations
- [ ] `tests/test_patterns.py` — pattern detection tests
- [ ] `tests/test_api.py` — API endpoint tests
- [ ] `pytest tests/ -v` passes all tests
- [ ] No test requires GPU or real trained model

## Project Complete! 🎉

After all 11 plans are implemented, you have a fully working system:

```bash
# Process drawings
python src/pipeline.py --input drawings/ --project MyProject --batch

# Query results
uvicorn src.api.main:app --port 8000
curl http://localhost:8000/search/tag/T-101
```
