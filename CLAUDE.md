# Marine P&ID Digitization — Project Guide

## Project Overview

This project converts marine Piping & Instrumentation Diagrams (P&IDs) from PDF into a queryable graph database. The pipeline runs: PDF → high-res tiles → YOLOv8 symbol detection → PaddleOCR tag extraction → connection detection → SQLite + Neo4j storage → FastAPI query interface.

---

## Where Things Live

| What | Where |
|------|-------|
| Master status | `plans/GRAND_PLAN.md` |
| Architecture reference | `plans/files/00_MASTER_PLAN.md` |
| Sub-plans (A–K) | `plans/files/PLAN_*.md` |
| Production code | `src/` (Python packages) |
| Utility scripts | `scripts/` |
| Source PDF | `data/raw/Piping-diagram-engine-room.pdf` |
| Processed images | `data/processed/` |
| Tiles | `data/tiles/images/` and `data/tiles/labels/` |
| Raw annotations | `data/annotated/` |
| Model weights | `models/weights/` |
| SQLite database | `database/` |
| Neo4j queries | `graph/queries.cypher` |
| Config files | `config/` |
| Tests | `tests/` |

---

## Quick Start

```bash
# Activate environment
source venv/bin/activate   # or: .venv/bin/activate

# Run full pipeline
python src/orchestrator.py --input data/raw/Piping-diagram-engine-room.pdf

# Run tests
pytest tests/

# Start API
uvicorn src.api.main:app --reload
```

---

## Rules: Maintaining Plans

These rules apply whenever working on any plan file.

1. **Starting a sub-plan** → Mark it `IN PROGRESS` in `plans/GRAND_PLAN.md` and set `Started:` date in the plan file's STATUS block.
2. **Completing a task** → Check off the item (`- [x]`) in the plan file's Task Checklist.
3. **Creating a file** → Log it under `## Files Created by This Plan` in that plan file.
4. **Finishing a sub-plan** → Mark it `DONE` in `plans/GRAND_PLAN.md` and set `Completed:` date in the plan file.
5. **Blocked** → Mark `BLOCKED` in GRAND_PLAN.md and add a note explaining why.

---

## Key Config

| Setting | Value |
|---------|-------|
| Python | 3.10+ |
| Virtual env | `venv/` (project root) |
| PDF source | `data/raw/Piping-diagram-engine-room.pdf` |
| Classes | `config/classes.txt` (25 marine symbol classes) |
| Dataset config | `config/data.yaml` |
| Detection model | YOLOv8 |
| OCR engine | PaddleOCR |
| Graph DB | Neo4j |
| Relational DB | SQLite (`database/`) |
