## STATUS
Current: NOT STARTED
Started: —
Completed: —

## Files Created by This Plan
(none yet)

## Task Checklist
- [ ] Step G.1: Design SQLite schema (components, connections, tags, patterns)
- [ ] Step G.2: Create migration scripts
- [ ] Step G.3: Implement drawing hash / dedup check
- [ ] Step G.4: Write insert/query functions in src/database/
- [ ] Step G.5: Add Neo4j import for graph queries
- [ ] Step G.6: Test round-trip (insert → query → verify)

---

# PLAN G — Database Design & Storage

## Goal

Design and implement a SQLite database to store all detection results, connections, text labels, and pattern matches. The key optimization: check if a drawing was already analyzed and skip re-processing.

## Dependencies

- Plan A completed (sqlite3 is built into Python)

## Files to Create

1. `src/database/schema.sql`
2. `src/database/db_manager.py`

---

## Step G.1: Database Schema

Create `src/database/schema.sql`:

```sql
-- Pipeline Drawing Identification System — Database Schema
-- SQLite (free, zero-config, single-file database)

-- Projects group related drawings together
CREATE TABLE IF NOT EXISTS projects (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE,
    description TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Each analyzed drawing is recorded here
CREATE TABLE IF NOT EXISTS drawings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id INTEGER REFERENCES projects(id) ON DELETE CASCADE,
    filename TEXT NOT NULL,
    original_path TEXT,
    drawing_type TEXT DEFAULT 'P&ID',       -- 'P&ID', 'isometric', 'layout', 'unknown'
    page_number INTEGER DEFAULT 1,
    image_width INTEGER,
    image_height INTEGER,
    image_path TEXT,                          -- path to processed image
    model_version TEXT,                      -- which YOLO model was used
    component_count INTEGER DEFAULT 0,
    connection_count INTEGER DEFAULT 0,
    analyzed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    status TEXT DEFAULT 'completed',          -- 'pending', 'processing', 'completed', 'failed'
    error_message TEXT,
    UNIQUE(filename, page_number)             -- prevent duplicate analysis
);

-- Detected components (valves, pumps, tanks, etc.)
CREATE TABLE IF NOT EXISTS components (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    drawing_id INTEGER NOT NULL REFERENCES drawings(id) ON DELETE CASCADE,
    class_name TEXT NOT NULL,                 -- 'valve', 'pump', 'tank', etc.
    class_id INTEGER,                        -- numeric class from YOLO
    tag_label TEXT,                           -- OCR tag: 'T-101', 'V-205'
    confidence REAL,
    x_min REAL NOT NULL,
    y_min REAL NOT NULL,
    x_max REAL NOT NULL,
    y_max REAL NOT NULL,
    center_x REAL,
    center_y REAL,
    properties TEXT DEFAULT '{}'              -- JSON: extra metadata
);

-- Connections between components (pipes, signal lines)
CREATE TABLE IF NOT EXISTS connections (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    drawing_id INTEGER NOT NULL REFERENCES drawings(id) ON DELETE CASCADE,
    source_component_id INTEGER NOT NULL REFERENCES components(id) ON DELETE CASCADE,
    target_component_id INTEGER NOT NULL REFERENCES components(id) ON DELETE CASCADE,
    connection_type TEXT DEFAULT 'pipe',       -- 'pipe', 'signal', 'electrical'
    flow_direction TEXT DEFAULT 'bidirectional', -- 'forward', 'reverse', 'bidirectional'
    line_coords TEXT                           -- JSON: [x1,y1,x2,y2]
);

-- Raw OCR text results (all text found, not just tags)
CREATE TABLE IF NOT EXISTS text_labels (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    drawing_id INTEGER NOT NULL REFERENCES drawings(id) ON DELETE CASCADE,
    component_id INTEGER REFERENCES components(id) ON DELETE SET NULL,
    text TEXT NOT NULL,
    confidence REAL,
    x_min REAL, y_min REAL, x_max REAL, y_max REAL,
    is_tag BOOLEAN DEFAULT 0,                 -- true if matches a tag pattern
    tag_type TEXT                              -- 'tank', 'valve', etc. if is_tag
);

-- Predefined pipeline patterns
CREATE TABLE IF NOT EXISTS patterns (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE,                -- 'tank_to_tank_transfer'
    description TEXT,
    component_sequence TEXT NOT NULL,          -- JSON: ['tank','valve','pump','valve','tank']
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Instances where a pattern was detected in a drawing
CREATE TABLE IF NOT EXISTS pattern_instances (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    pattern_id INTEGER NOT NULL REFERENCES patterns(id) ON DELETE CASCADE,
    drawing_id INTEGER NOT NULL REFERENCES drawings(id) ON DELETE CASCADE,
    component_ids TEXT NOT NULL,               -- JSON array of component IDs in order
    confidence REAL,
    detected_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Performance indexes
CREATE INDEX IF NOT EXISTS idx_drawings_project ON drawings(project_id);
CREATE INDEX IF NOT EXISTS idx_drawings_filename ON drawings(filename);
CREATE INDEX IF NOT EXISTS idx_drawings_status ON drawings(status);
CREATE INDEX IF NOT EXISTS idx_components_drawing ON components(drawing_id);
CREATE INDEX IF NOT EXISTS idx_components_class ON components(class_name);
CREATE INDEX IF NOT EXISTS idx_components_tag ON components(tag_label);
CREATE INDEX IF NOT EXISTS idx_connections_drawing ON connections(drawing_id);
CREATE INDEX IF NOT EXISTS idx_connections_source ON connections(source_component_id);
CREATE INDEX IF NOT EXISTS idx_connections_target ON connections(target_component_id);
CREATE INDEX IF NOT EXISTS idx_text_labels_drawing ON text_labels(drawing_id);
CREATE INDEX IF NOT EXISTS idx_text_labels_component ON text_labels(component_id);
CREATE INDEX IF NOT EXISTS idx_pattern_instances_pattern ON pattern_instances(pattern_id);
CREATE INDEX IF NOT EXISTS idx_pattern_instances_drawing ON pattern_instances(drawing_id);
```

---

## Step G.2: Database Manager

Create `src/database/db_manager.py`:

```python
"""
Database Manager for Pipeline Detection System
===============================================
Provides all CRUD operations for storing and querying pipeline analysis results.
Uses SQLite — free, zero-config, single-file database.

Usage:
    from src.database.db_manager import DatabaseManager
    db = DatabaseManager("database/pipeline.db")
    db.init_db()
    project_id = db.create_project("RefineryA", "Main refinery drawings")
"""
import sqlite3
import json
import os
from pathlib import Path
from typing import Optional
from datetime import datetime


class DatabaseManager:
    def __init__(self, db_path: str = "database/pipeline.db"):
        self.db_path = db_path
        os.makedirs(os.path.dirname(db_path), exist_ok=True)

    def _connect(self) -> sqlite3.Connection:
        """Get a database connection with row_factory for dict-like access."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA journal_mode = WAL")  # better concurrent access
        return conn

    def init_db(self, schema_path: str = "src/database/schema.sql"):
        """Initialize database tables from schema file."""
        with open(schema_path, "r") as f:
            schema = f.read()
        conn = self._connect()
        conn.executescript(schema)
        conn.commit()
        conn.close()

    # ===================== PROJECT OPERATIONS =====================

    def create_project(self, name: str, description: str = "") -> int:
        """Create a new project. Returns project ID."""
        conn = self._connect()
        cursor = conn.execute(
            "INSERT OR IGNORE INTO projects (name, description) VALUES (?, ?)",
            (name, description)
        )
        if cursor.rowcount == 0:
            # Already exists, get existing ID
            row = conn.execute("SELECT id FROM projects WHERE name = ?", (name,)).fetchone()
            project_id = row["id"]
        else:
            project_id = cursor.lastrowid
        conn.commit()
        conn.close()
        return project_id

    def get_projects(self) -> list[dict]:
        """List all projects."""
        conn = self._connect()
        rows = conn.execute("SELECT * FROM projects ORDER BY created_at DESC").fetchall()
        conn.close()
        return [dict(r) for r in rows]

    # ===================== DRAWING OPERATIONS =====================

    def is_already_analyzed(self, filename: str, page_number: int = 1) -> bool:
        """
        Check if a drawing has already been analyzed.
        THIS IS THE KEY OPTIMIZATION — skip re-processing.
        """
        conn = self._connect()
        row = conn.execute(
            "SELECT id FROM drawings WHERE filename = ? AND page_number = ? AND status = 'completed'",
            (filename, page_number)
        ).fetchone()
        conn.close()
        return row is not None

    def store_drawing(
        self, project_id: int, filename: str, page_number: int = 1,
        drawing_type: str = "P&ID", image_width: int = 0, image_height: int = 0,
        image_path: str = "", model_version: str = "",
    ) -> int:
        """Store a drawing record. Returns drawing ID."""
        conn = self._connect()
        cursor = conn.execute(
            """INSERT INTO drawings 
               (project_id, filename, page_number, drawing_type, 
                image_width, image_height, image_path, model_version, status)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'processing')""",
            (project_id, filename, page_number, drawing_type,
             image_width, image_height, image_path, model_version)
        )
        drawing_id = cursor.lastrowid
        conn.commit()
        conn.close()
        return drawing_id

    def update_drawing_status(
        self, drawing_id: int, status: str,
        component_count: int = 0, connection_count: int = 0,
        error_message: str = None,
    ):
        """Update drawing analysis status."""
        conn = self._connect()
        conn.execute(
            """UPDATE drawings 
               SET status = ?, component_count = ?, connection_count = ?, 
                   error_message = ?, analyzed_at = CURRENT_TIMESTAMP
               WHERE id = ?""",
            (status, component_count, connection_count, error_message, drawing_id)
        )
        conn.commit()
        conn.close()

    def get_drawing(self, drawing_id: int) -> Optional[dict]:
        """Get drawing by ID."""
        conn = self._connect()
        row = conn.execute("SELECT * FROM drawings WHERE id = ?", (drawing_id,)).fetchone()
        conn.close()
        return dict(row) if row else None

    def get_drawings_by_project(self, project_id: int) -> list[dict]:
        """Get all drawings in a project."""
        conn = self._connect()
        rows = conn.execute(
            "SELECT * FROM drawings WHERE project_id = ? ORDER BY analyzed_at DESC",
            (project_id,)
        ).fetchall()
        conn.close()
        return [dict(r) for r in rows]

    # ===================== COMPONENT OPERATIONS =====================

    def store_components(self, drawing_id: int, components: list[dict]) -> list[int]:
        """
        Bulk store detected components.
        
        Each component dict should have:
            class_name, class_id, confidence, bbox [x1,y1,x2,y2]
        Optional: tag_label, properties
        
        Returns: list of component IDs
        """
        conn = self._connect()
        ids = []
        for comp in components:
            bbox = comp["bbox"]
            cx = (bbox[0] + bbox[2]) / 2
            cy = (bbox[1] + bbox[3]) / 2
            cursor = conn.execute(
                """INSERT INTO components 
                   (drawing_id, class_name, class_id, tag_label, confidence,
                    x_min, y_min, x_max, y_max, center_x, center_y, properties)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (drawing_id, comp["class_name"], comp.get("class_id"),
                 comp.get("tag_label"), comp.get("confidence"),
                 bbox[0], bbox[1], bbox[2], bbox[3], cx, cy,
                 json.dumps(comp.get("properties", {})))
            )
            ids.append(cursor.lastrowid)
        conn.commit()
        conn.close()
        return ids

    def get_drawing_components(self, drawing_id: int) -> list[dict]:
        """Get all components for a drawing."""
        conn = self._connect()
        rows = conn.execute(
            "SELECT * FROM components WHERE drawing_id = ? ORDER BY id",
            (drawing_id,)
        ).fetchall()
        conn.close()
        return [dict(r) for r in rows]

    def search_by_tag(self, tag_label: str) -> list[dict]:
        """Search for components by tag label (e.g., 'T-101')."""
        conn = self._connect()
        rows = conn.execute(
            """SELECT c.*, d.filename, d.project_id, p.name as project_name
               FROM components c
               JOIN drawings d ON c.drawing_id = d.id
               JOIN projects p ON d.project_id = p.id
               WHERE c.tag_label LIKE ?
               ORDER BY c.tag_label""",
            (f"%{tag_label}%",)
        ).fetchall()
        conn.close()
        return [dict(r) for r in rows]

    def search_by_class(self, class_name: str, project_id: int = None) -> list[dict]:
        """Search for all components of a given type."""
        conn = self._connect()
        if project_id:
            rows = conn.execute(
                """SELECT c.*, d.filename FROM components c
                   JOIN drawings d ON c.drawing_id = d.id
                   WHERE c.class_name = ? AND d.project_id = ?""",
                (class_name, project_id)
            ).fetchall()
        else:
            rows = conn.execute(
                """SELECT c.*, d.filename FROM components c
                   JOIN drawings d ON c.drawing_id = d.id
                   WHERE c.class_name = ?""",
                (class_name,)
            ).fetchall()
        conn.close()
        return [dict(r) for r in rows]

    # ===================== CONNECTION OPERATIONS =====================

    def store_connections(self, drawing_id: int, connections: list[dict]):
        """Bulk store connections between components."""
        conn = self._connect()
        for c in connections:
            conn.execute(
                """INSERT INTO connections 
                   (drawing_id, source_component_id, target_component_id,
                    connection_type, flow_direction, line_coords)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (drawing_id, c["source_id"], c["target_id"],
                 c.get("connection_type", "pipe"),
                 c.get("flow_direction", "bidirectional"),
                 json.dumps(c.get("line_coords")))
            )
        conn.commit()
        conn.close()

    def get_drawing_connections(self, drawing_id: int) -> list[dict]:
        """Get all connections for a drawing."""
        conn = self._connect()
        rows = conn.execute(
            """SELECT conn.*, 
                      sc.class_name as source_class, sc.tag_label as source_tag,
                      tc.class_name as target_class, tc.tag_label as target_tag
               FROM connections conn
               JOIN components sc ON conn.source_component_id = sc.id
               JOIN components tc ON conn.target_component_id = tc.id
               WHERE conn.drawing_id = ?""",
            (drawing_id,)
        ).fetchall()
        conn.close()
        return [dict(r) for r in rows]

    # ===================== TEXT LABEL OPERATIONS =====================

    def store_text_labels(self, drawing_id: int, labels: list[dict]):
        """Bulk store OCR text results."""
        conn = self._connect()
        for lbl in labels:
            conn.execute(
                """INSERT INTO text_labels
                   (drawing_id, component_id, text, confidence,
                    x_min, y_min, x_max, y_max, is_tag, tag_type)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (drawing_id, lbl.get("component_id"), lbl["text"],
                 lbl.get("confidence"), lbl.get("x_min"), lbl.get("y_min"),
                 lbl.get("x_max"), lbl.get("y_max"),
                 lbl.get("is_tag", False), lbl.get("tag_type"))
            )
        conn.commit()
        conn.close()

    # ===================== PATTERN OPERATIONS =====================

    def create_pattern(self, name: str, description: str, sequence: list[str]) -> int:
        """Define a new pipeline pattern."""
        conn = self._connect()
        cursor = conn.execute(
            "INSERT OR IGNORE INTO patterns (name, description, component_sequence) VALUES (?, ?, ?)",
            (name, description, json.dumps(sequence))
        )
        if cursor.rowcount == 0:
            row = conn.execute("SELECT id FROM patterns WHERE name = ?", (name,)).fetchone()
            pattern_id = row["id"]
        else:
            pattern_id = cursor.lastrowid
        conn.commit()
        conn.close()
        return pattern_id

    def store_pattern_instance(
        self, pattern_id: int, drawing_id: int,
        component_ids: list[int], confidence: float = 1.0,
    ):
        """Record a detected pattern instance."""
        conn = self._connect()
        conn.execute(
            """INSERT INTO pattern_instances 
               (pattern_id, drawing_id, component_ids, confidence)
               VALUES (?, ?, ?, ?)""",
            (pattern_id, drawing_id, json.dumps(component_ids), confidence)
        )
        conn.commit()
        conn.close()

    def get_pattern_instances(self, pattern_name: str) -> list[dict]:
        """Get all instances of a named pattern across all drawings."""
        conn = self._connect()
        rows = conn.execute(
            """SELECT pi.*, p.name as pattern_name, p.description,
                      d.filename, d.project_id
               FROM pattern_instances pi
               JOIN patterns p ON pi.pattern_id = p.id
               JOIN drawings d ON pi.drawing_id = d.id
               WHERE p.name = ?""",
            (pattern_name,)
        ).fetchall()
        conn.close()
        return [dict(r) for r in rows]

    # ===================== SUMMARY OPERATIONS =====================

    def get_project_summary(self, project_id: int) -> dict:
        """Get summary statistics for a project."""
        conn = self._connect()
        drawing_count = conn.execute(
            "SELECT COUNT(*) as cnt FROM drawings WHERE project_id = ?", (project_id,)
        ).fetchone()["cnt"]
        
        comp_counts = conn.execute(
            """SELECT c.class_name, COUNT(*) as cnt
               FROM components c JOIN drawings d ON c.drawing_id = d.id
               WHERE d.project_id = ?
               GROUP BY c.class_name ORDER BY cnt DESC""",
            (project_id,)
        ).fetchall()
        
        pattern_counts = conn.execute(
            """SELECT p.name, COUNT(*) as cnt
               FROM pattern_instances pi
               JOIN patterns p ON pi.pattern_id = p.id
               JOIN drawings d ON pi.drawing_id = d.id
               WHERE d.project_id = ?
               GROUP BY p.name""",
            (project_id,)
        ).fetchall()
        
        conn.close()
        return {
            "drawing_count": drawing_count,
            "component_counts": {r["class_name"]: r["cnt"] for r in comp_counts},
            "pattern_counts": {r["name"]: r["cnt"] for r in pattern_counts},
        }
```

---

## Deliverables Checklist

After completing Plan G:

- [ ] `src/database/schema.sql` — complete database schema
- [ ] `src/database/db_manager.py` — full CRUD operations
- [ ] `db.init_db()` creates all tables
- [ ] `db.is_already_analyzed()` correctly skips processed drawings
- [ ] `db.search_by_tag("T-101")` returns results across all drawings
- [ ] `db.get_project_summary()` returns correct counts

## Next Step

→ Proceed to **PLAN H** (Pattern Recognition)
