## STATUS
Current: NOT STARTED
Started: —
Completed: —

## Files Created by This Plan
(none yet)

## Task Checklist
- [ ] Step J.1: Set up FastAPI app structure in src/api/
- [ ] Step J.2: Implement component search endpoints (by tag, by type)
- [ ] Step J.3: Implement pattern query endpoints
- [ ] Step J.4: Implement flow path endpoints
- [ ] Step J.5: Implement trigger-analysis endpoint
- [ ] Step J.6: Add OpenAPI docs (automatic with FastAPI)
- [ ] Step J.7: Test all endpoints with sample data

---

# PLAN J — API & Query Interface

## Goal

Build a FastAPI REST interface to query the database, search components by tag/type, retrieve patterns, find flow paths, and trigger new analyses — all without re-processing drawings.

## Dependencies

- Plan I completed (orchestrator pipeline)
- FastAPI and uvicorn installed

## Files to Create

1. `src/api/main.py`

---

## Step J.1: FastAPI Application

Create `src/api/main.py`:

```python
"""
Pipeline Detection System — REST API
=====================================
Query and interact with the pipeline detection database.

Start the server:
    uvicorn src.api.main:app --reload --port 8000

API docs (auto-generated):
    http://localhost:8000/docs      (Swagger UI)
    http://localhost:8000/redoc     (ReDoc)

Example queries:
    GET  /projects
    GET  /projects/1/summary
    GET  /drawings?project_id=1
    GET  /drawings/1/components
    GET  /drawings/1/connections
    GET  /drawings/1/graph
    GET  /search/tag/T-101
    GET  /search/class/valve
    GET  /search/class/valve?project_id=1
    GET  /patterns
    GET  /patterns/tank_to_tank_transfer/instances
    GET  /query/path?from_tag=T-101&to_tag=T-205&drawing_id=1
    POST /analyze  (upload file)
"""
import os
import sys
import json
import tempfile
import shutil
from typing import Optional

from fastapi import FastAPI, UploadFile, File, Query, HTTPException
from fastapi.responses import JSONResponse

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

from src.database.db_manager import DatabaseManager
from src.connections.graph_builder import PipelineGraph

app = FastAPI(
    title="Pipeline Drawing Identification System",
    description="Query detected pipeline components, connections, and patterns",
    version="1.0.0",
)

# Initialize database
db = DatabaseManager("database/pipeline.db")
db.init_db()


# ===================== PROJECTS =====================

@app.get("/projects", tags=["Projects"])
def list_projects():
    """List all projects."""
    return db.get_projects()


@app.get("/projects/{project_id}/summary", tags=["Projects"])
def project_summary(project_id: int):
    """Get summary statistics for a project (component counts, pattern counts)."""
    return db.get_project_summary(project_id)


# ===================== DRAWINGS =====================

@app.get("/drawings", tags=["Drawings"])
def list_drawings(project_id: Optional[int] = None):
    """List all analyzed drawings, optionally filtered by project."""
    if project_id:
        return db.get_drawings_by_project(project_id)
    # Get all drawings across all projects
    projects = db.get_projects()
    all_drawings = []
    for p in projects:
        all_drawings.extend(db.get_drawings_by_project(p["id"]))
    return all_drawings


@app.get("/drawings/{drawing_id}", tags=["Drawings"])
def get_drawing(drawing_id: int):
    """Get details of a specific drawing."""
    drawing = db.get_drawing(drawing_id)
    if not drawing:
        raise HTTPException(status_code=404, detail="Drawing not found")
    return drawing


@app.get("/drawings/{drawing_id}/components", tags=["Drawings"])
def get_drawing_components(drawing_id: int):
    """Get all detected components in a drawing."""
    components = db.get_drawing_components(drawing_id)
    return {"drawing_id": drawing_id, "count": len(components), "components": components}


@app.get("/drawings/{drawing_id}/connections", tags=["Drawings"])
def get_drawing_connections(drawing_id: int):
    """Get all connections between components in a drawing."""
    connections = db.get_drawing_connections(drawing_id)
    return {"drawing_id": drawing_id, "count": len(connections), "connections": connections}


@app.get("/drawings/{drawing_id}/graph", tags=["Drawings"])
def get_drawing_graph(drawing_id: int):
    """Get the full component graph for a drawing as JSON."""
    graph_path = f"outputs/graphs/graph_{drawing_id}.json"
    if os.path.exists(graph_path):
        with open(graph_path, "r") as f:
            return json.load(f)
    
    # Rebuild graph from database
    components = db.get_drawing_components(drawing_id)
    connections = db.get_drawing_connections(drawing_id)
    
    graph = PipelineGraph()
    for comp in components:
        graph.add_component(
            comp["id"], comp["class_name"],
            label=comp.get("tag_label", ""),
        )
    for conn in connections:
        graph.add_connection(conn["source_component_id"], conn["target_component_id"])
    
    return graph.summary()


# ===================== SEARCH =====================

@app.get("/search/tag/{tag}", tags=["Search"])
def search_by_tag(tag: str):
    """Search for components by tag label (e.g., T-101, V-205)."""
    results = db.search_by_tag(tag)
    return {"query": tag, "count": len(results), "results": results}


@app.get("/search/class/{class_name}", tags=["Search"])
def search_by_class(class_name: str, project_id: Optional[int] = None):
    """Search for all components of a given type (e.g., valve, pump, tank)."""
    results = db.search_by_class(class_name, project_id)
    return {"query": class_name, "count": len(results), "results": results}


# ===================== PATTERNS =====================

@app.get("/patterns", tags=["Patterns"])
def list_patterns():
    """List all defined pipeline patterns."""
    conn = db._connect()
    rows = conn.execute("SELECT * FROM patterns ORDER BY name").fetchall()
    conn.close()
    patterns = []
    for r in rows:
        d = dict(r)
        d["component_sequence"] = json.loads(d["component_sequence"])
        patterns.append(d)
    return patterns


@app.get("/patterns/{pattern_name}/instances", tags=["Patterns"])
def get_pattern_instances(pattern_name: str):
    """Get all instances of a pattern across all drawings."""
    instances = db.get_pattern_instances(pattern_name)
    for inst in instances:
        if isinstance(inst.get("component_ids"), str):
            inst["component_ids"] = json.loads(inst["component_ids"])
    return {
        "pattern": pattern_name,
        "count": len(instances),
        "instances": instances,
    }


# ===================== FLOW QUERIES =====================

@app.get("/query/path", tags=["Query"])
def find_flow_path(
    from_tag: str = Query(..., description="Source component tag (e.g., T-101)"),
    to_tag: str = Query(..., description="Target component tag (e.g., T-205)"),
    drawing_id: int = Query(..., description="Drawing ID to search within"),
):
    """Find flow paths between two tagged components in a drawing."""
    # Load graph
    graph_path = f"outputs/graphs/graph_{drawing_id}.json"
    graph = PipelineGraph()
    
    if os.path.exists(graph_path):
        graph.import_json(graph_path)
    else:
        # Rebuild from database
        components = db.get_drawing_components(drawing_id)
        connections = db.get_drawing_connections(drawing_id)
        for comp in components:
            graph.add_component(comp["id"], comp["class_name"],
                              label=comp.get("tag_label", ""))
        for conn in connections:
            graph.add_connection(conn["source_component_id"],
                               conn["target_component_id"])
    
    paths = graph.get_flow_path(from_tag, to_tag)
    
    described_paths = []
    for path in paths:
        described_paths.append(graph.get_path_description(path))
    
    return {
        "from": from_tag,
        "to": to_tag,
        "drawing_id": drawing_id,
        "path_count": len(paths),
        "paths": described_paths,
    }


# ===================== ANALYSIS =====================

@app.post("/analyze", tags=["Analysis"])
async def analyze_drawing(
    file: UploadFile = File(...),
    project: str = Query("default", description="Project name"),
):
    """Upload and analyze a new pipeline drawing."""
    # Save uploaded file
    upload_dir = "data/raw"
    os.makedirs(upload_dir, exist_ok=True)
    file_path = os.path.join(upload_dir, file.filename)
    
    with open(file_path, "wb") as f:
        shutil.copyfileobj(file.file, f)
    
    # Process (import here to avoid circular imports at module load)
    from src.pipeline import PipelineProcessor
    processor = PipelineProcessor()
    result = processor.process_single(file_path, project)
    
    return result


# ===================== HEALTH CHECK =====================

@app.get("/health", tags=["System"])
def health_check():
    """Check if the system is running and database is accessible."""
    try:
        projects = db.get_projects()
        return {
            "status": "healthy",
            "database": "connected",
            "project_count": len(projects),
        }
    except Exception as e:
        return {"status": "unhealthy", "error": str(e)}
```

---

## Step J.2: Run the API

```bash
# Start development server
uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000

# Production server
uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --workers 4
```

Open http://localhost:8000/docs for interactive API documentation.

---

## API Endpoint Summary

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/projects` | List all projects |
| GET | `/projects/{id}/summary` | Project statistics |
| GET | `/drawings` | List all drawings |
| GET | `/drawings/{id}/components` | Components in a drawing |
| GET | `/drawings/{id}/connections` | Connections in a drawing |
| GET | `/drawings/{id}/graph` | Component graph as JSON |
| GET | `/search/tag/{tag}` | Find component by tag |
| GET | `/search/class/{class_name}` | Find all of a type |
| GET | `/patterns` | List all patterns |
| GET | `/patterns/{name}/instances` | Pattern instances |
| GET | `/query/path?from_tag=..&to_tag=..&drawing_id=..` | Flow path query |
| POST | `/analyze` | Upload and analyze new drawing |
| GET | `/health` | System health check |

---

## Deliverables Checklist

After completing Plan J:

- [ ] `src/api/main.py` — complete FastAPI application
- [ ] Server starts with `uvicorn src.api.main:app --reload --port 8000`
- [ ] Swagger docs accessible at `/docs`
- [ ] All 12 endpoints return correct data
- [ ] `/analyze` endpoint accepts file upload and triggers pipeline
- [ ] `/search/tag/T-101` returns matching components across all drawings
- [ ] `/query/path` returns flow paths between components

## Next Step

→ Proceed to **PLAN K** (Testing & Validation)
