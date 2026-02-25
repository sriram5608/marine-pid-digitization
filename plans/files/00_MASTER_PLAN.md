# PIPELINE DRAWING IDENTIFICATION SYSTEM — MASTER PLAN

## Project Summary

Build an end-to-end system that takes pipeline engineering drawings (P&IDs, isometrics, piping layouts) as input, detects all components, extracts text labels, infers connections, matches known pipeline patterns, and stores everything in a queryable database so drawings never need to be re-analyzed.

**All tools are FREE and open-source.**

---

## System Architecture

```
INPUT (PDF/Image)
    │
    ▼
┌──────────────────────┐
│ PLAN B: Preprocessing │
│ - PDF → Image (300dpi)│
│ - Enhancement (CLAHE) │
│ - Tiling/Slicing      │
└──────────┬───────────┘
           │
     ┌─────┴──────┐
     ▼            ▼
┌─────────┐  ┌─────────┐
│ PLAN D  │  │ PLAN E  │
│ YOLOv8  │  │ PaddleOCR│
│Detection│  │ Text    │
└────┬────┘  └────┬────┘
     │            │
     ▼            ▼
┌─────────────────────┐
│ PLAN F: Connections  │
│ - Line detection     │
│ - Graph building     │
│ - Label assignment   │
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│ PLAN G: Database     │
│ - SQLite storage     │
│ - Skip re-analysis   │
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│ PLAN H: Patterns     │
│ - Tank-to-tank       │
│ - Pump recirculation │
│ - Custom patterns    │
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│ PLAN I: Orchestrator │
│ - Single entry point │
│ - Batch processing   │
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│ PLAN J: FastAPI      │
│ - REST query API     │
│ - Search & retrieve  │
└─────────────────────┘
```

---

## All Free Packages

| Package | Purpose | License | Install |
|---------|---------|---------|---------|
| ultralytics | YOLOv8 object detection | AGPL-3.0 | `pip install ultralytics` |
| paddlepaddle + paddleocr | Text/label extraction | Apache 2.0 | `pip install paddlepaddle paddleocr` |
| opencv-python | Image processing | Apache 2.0 | `pip install opencv-python` |
| pdf2image | PDF to image conversion | MIT | `pip install pdf2image` |
| Pillow | Image manipulation | MIT-like | `pip install Pillow` |
| sahi | Sliced inference for large images | MIT | `pip install sahi` |
| networkx | Graph-based connection analysis | BSD | `pip install networkx` |
| sqlite3 | Database | Public Domain | Built into Python |
| fastapi + uvicorn | REST API | MIT | `pip install fastapi uvicorn` |
| labelImg | Image annotation tool | MIT | `pip install labelImg` |
| numpy | Numerical operations | BSD | `pip install numpy` |
| scikit-image | Advanced image processing | BSD | `pip install scikit-image` |
| matplotlib | Visualization & debugging | PSF | `pip install matplotlib` |
| pytest | Testing framework | MIT | `pip install pytest` |

---

## Plan Execution Order

Execute in this order. Each plan depends on the ones before it.

| Order | Plan | File | Depends On | Effort |
|-------|------|------|------------|--------|
| 1 | Environment Setup | `PLAN_A_environment_setup.md` | None | 30 min |
| 2 | PDF/Image Processing | `PLAN_B_image_processing.md` | A | 2-3 hrs |
| 3 | Annotation & Labeling | `PLAN_C_annotation.md` | B | 1-3 days |
| 4 | YOLOv8 Training | `PLAN_D_training.md` | C | 2-8 hrs |
| 5 | OCR Text Extraction | `PLAN_E_ocr.md` | A | 1-2 hrs |
| 6 | Connection Detection | `PLAN_F_connections.md` | D | 2-3 hrs |
| 7 | Database Design | `PLAN_G_database.md` | A | 2-3 hrs |
| 8 | Pattern Recognition | `PLAN_H_patterns.md` | F + G | 3-4 hrs |
| 9 | Orchestrator Pipeline | `PLAN_I_orchestrator.md` | All above | 3-4 hrs |
| 10 | API Interface | `PLAN_J_api.md` | I | 2-3 hrs |
| 11 | Testing | `PLAN_K_testing.md` | All above | 3-4 hrs |

### Dependency Graph

```
PLAN A (Setup)
  │
  ├──► PLAN B (Image) ──► PLAN C (Annotate) ──► PLAN D (Train)
  │                                                      │
  ├──► PLAN E (OCR) ─────────────────────────────────────┤
  │                                                      │
  ├──► PLAN G (Database) ────────────────────────────────┤
  │                                                      │
  │    PLAN D + E + G ──► PLAN F (Connections) ──► PLAN H (Patterns)
  │                                                      │
  │         ALL ABOVE ──► PLAN I (Orchestrator) ──► PLAN J (API)
  │                                                      │
  └──────────────────────────────────────────────► PLAN K (Tests)
```

Plans A, E, G can run in parallel. Plans B→C→D are sequential.

---

## Project Directory Structure

```
pipeline_detector/
├── configs/
│   ├── pipeline_config.yaml      # Master configuration
│   ├── dataset.yaml              # YOLO training data config
│   ├── classes.yaml              # Component class definitions
│   ├── class_hierarchy.yaml      # Parent-child class mapping
│   └── patterns.yaml             # Pipeline pattern definitions
├── data/
│   ├── raw/                      # Original PDFs/images
│   ├── processed/                # Converted & enhanced images
│   ├── tiles/                    # Sliced tiles for training
│   ├── annotated/                # Images + YOLO .txt labels
│   └── splits/
│       ├── train/images/
│       ├── train/labels/
│       ├── val/images/
│       └── val/labels/
├── database/
│   ├── pipeline.db               # SQLite database file
│   └── schema.sql                # Schema definition
├── models/
│   └── pipeline_v1/weights/      # Trained model weights
├── src/
│   ├── __init__.py
│   ├── preprocessing/
│   │   ├── __init__.py
│   │   ├── pdf_converter.py
│   │   ├── image_enhancer.py
│   │   ├── tiler.py
│   │   └── split_dataset.py
│   ├── training/
│   │   ├── __init__.py
│   │   ├── train.py
│   │   └── validate.py
│   ├── ocr/
│   │   ├── __init__.py
│   │   ├── text_extractor.py
│   │   └── label_matcher.py
│   ├── connections/
│   │   ├── __init__.py
│   │   ├── line_detector.py
│   │   └── graph_builder.py
│   ├── patterns/
│   │   ├── __init__.py
│   │   └── matcher.py
│   ├── database/
│   │   ├── __init__.py
│   │   └── db_manager.py
│   ├── api/
│   │   ├── __init__.py
│   │   └── main.py
│   └── pipeline.py               # Main orchestrator
├── tests/
│   ├── test_pdf_converter.py
│   ├── test_tiler.py
│   ├── test_enhancer.py
│   ├── test_detection.py
│   ├── test_ocr.py
│   ├── test_label_matcher.py
│   ├── test_connections.py
│   ├── test_graph.py
│   ├── test_patterns.py
│   ├── test_database.py
│   ├── test_pipeline.py
│   └── test_api.py
├── requirements.txt
└── README.md
```

---

## Quick Start (After All Plans Implemented)

```bash
# Analyze a single drawing
python src/pipeline.py --input drawing.pdf --project RefineryA

# Batch analyze a folder of drawings
python src/pipeline.py --input ./drawings/ --project RefineryA

# Start the query API
uvicorn src.api.main:app --port 8000

# Query examples
curl http://localhost:8000/search/tag/T-101
curl http://localhost:8000/patterns/tank_to_tank_transfer/instances
curl "http://localhost:8000/query/path?from=T-101&to=T-205"
```
