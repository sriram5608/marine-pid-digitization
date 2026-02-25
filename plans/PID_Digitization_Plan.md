# Marine P&ID Digitization Tool — Implementation Plan

## 1. Project Objective

Convert legacy PDF/image-based Piping & Instrumentation Diagrams (P&IDs) into a queryable **Digital Twin** (Graph Database) that answers:

- **Pathfinding**: *"How do I line up from Tank A to Tank B?"*
- **Redundancy**: *"Pump X has failed — what is the alternative route?"*

---

## 2. Technical Architecture

The tool is a **4-stage pipeline** — pixels go in, structured logic comes out.

```
PDF Pages
   │
   ▼
[Stage 1] Symbol Detection     ← YOLOv8 (finds valves, pumps, tanks)
   │
   ▼
[Stage 2] Text Recognition     ← OCR (reads valve tags: F001V, pipe specs)
   │
   ▼
[Stage 3] Line Tracing         ← Computer Vision (Hough Transforms — connects symbols via pipes)
   │
   ▼
[Stage 4] Graph Construction   ← Neo4j (every component = Node, every pipe = Edge)
   │
   ▼
Queryable Digital Twin
```

---

## 3. AI Engine: YOLOv8

**What it does**: Scans diagrams and places bounding boxes around every recognized symbol.

- **Library**: [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- **Install**: `pip install ultralytics`
- **Cost**: Free / Open Source (AGPL license). Cloud GPU costs apply if training on AWS/GCP.

### Training Script

```python
from ultralytics import YOLO

# Load pre-trained base model
model = YOLO('yolov8n.pt')

# Fine-tune on your custom P&ID data
model.train(data='your_custom_data.yaml', epochs=100, imgsz=640)

# Export trained model
model.export(format='onnx')
```

---

## 4. Data Preparation

### Why Tiling Is Required

A typical P&ID is ~10,000 × 7,000 pixels. YOLOv8 operates at 640–1280px. Feeding a full page shrinks valves to undetectable blurs.

**Solution**: Slice each page into 1000×1000px tiles with 20% overlap (so symbols on tile edges appear fully in at least one tile).

### Tiling Script (`tile_generator.py`)

```python
import os
from PIL import Image

def slice_p_and_id(image_path, output_folder, tile_size=1000, overlap=200):
    """
    Slices a large P&ID into smaller tiles for AI labeling.
    tile_size: Width/height of each square tile in pixels.
    overlap:   Overlap in pixels to avoid cutting symbols at seam edges.
    """
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    img = Image.open(image_path)
    img_width, img_height = img.size
    base_name = os.path.splitext(os.path.basename(image_path))[0]

    count = 0
    y = 0
    while y < img_height:
        x = 0
        while x < img_width:
            right = min(x + tile_size, img_width)
            bottom = min(y + tile_size, img_height)

            tile = img.crop((x, y, right, bottom))
            tile_name = f"{base_name}_tile_{count}.jpg"
            tile.save(os.path.join(output_folder, tile_name))

            count += 1
            if right == img_width:
                break
            x += (tile_size - overlap)

        if bottom == img_height:
            break
        y += (tile_size - overlap)

    print(f"Finished! Created {count} tiles in '{output_folder}'")

# Usage: change filename to your actual P&ID export
slice_p_and_id('large_p_and_id.jpg', 'training_tiles')
```

**Install dependency**: `pip install Pillow`

### Required Folder Structure

YOLOv8 expects this exact layout — getting it wrong causes immediate training failure:

```
ship_project/
├── classes.txt
├── images/
│   ├── train/           ← 80% of tiles
│   │   ├── page1_tile1.jpg
│   │   └── page1_tile2.jpg
│   └── val/             ← 20% for validation
│       └── page2_tile1.jpg
└── labels/
    ├── train/           ← LabelImg saves .txt files here
    │   ├── page1_tile1.txt
    │   └── page1_tile2.txt
    └── val/
        └── page2_tile1.txt
```

> **Rule**: The `.jpg` filename and its `.txt` label file must match exactly (e.g., `valve_01.jpg` → `valve_01.txt`).

---

## 5. Labeling Tool: LabelImg

### Installation

```bash
pip install labelImg
labelImg
```

> If on Mac with a newer chip and the above fails: `pip install labelImg-pyqt5`

> **Python version note**: LabelImg requires Python ≤ 3.11. If you're on 3.12+, the `distutils` module is missing. Create a virtual environment with Python 3.11:

```bash
pyenv install 3.11.0
pyenv local 3.11.0
python -m venv venv
source venv/bin/activate
pip install labelImg
labelImg
```

### Essential Configuration (Do This First)

1. **Format**: Click `PascalVOC` on the left toolbar until it reads `YOLO`
2. **Open Dir**: Point to your `training_tiles/` folder
3. **Change Save Dir**: Create a `labels/` folder and point here
4. **Classes file**: Create `classes.txt` in your project root (see below)
5. **Auto-Save**: Enable via `View → Auto Save Mode`

### Keyboard Shortcuts

| Key | Action |
|-----|--------|
| `W` | Draw a new bounding box |
| `D` | Save and next image |
| `A` | Previous image |
| `Ctrl + Scroll` | Zoom in/out |
| `Ctrl + S` | Manual save |

### Labeling Tips

- **Consistency**: Pick a class and stick with it (e.g., always `Check_Valve`, never sometimes `check valve`)
- **Tight boxes**: Crop close to symbol edges; don't include the extending pipe lines
- **Difficult flag**: Check "Difficult" in LabelImg for blurry/overlapping symbols — tells the model not to over-fit on messy examples
- **Skip empty tiles**: Don't waste time labeling tiles that are blank or only contain straight pipes

---

## 6. Symbol Classes (`classes.txt`)

Save this as `classes.txt` in your project root:

```text
Butterfly_Valve
Stop_Valve
Glove_Valve
Check_Valve
Gate_Valve
Quick_Closing_Valve
Safety_Relief_Valve
Control_Valve
Piston_Valve
3_Way_Valve
Magnetic_Solenoid_Valve
Steam_Trap
Pump_Centrifugal
Pump_Gear
Pump_Hand
Pump_Piston
Filter_Strainer
Tank_Reservoir
Level_Gauge
Flow_Meter
Pressure_Reducing_Valve
Pipe_Fitting_Reducer
Pipe_Fitting_Elbow
Flexible_Joint
Blind_Flange
```

> **Strategy**: Group similar-looking symbols into parent classes (e.g., all gate valve variants → `Gate_Valve`). Let OCR handle the specific tag names (F001V, F033V).

---

## 7. OCR: Reading Valve Tags

Use **Tesseract** or **PaddleOCR** to extract text strings (valve IDs, pipe specs, line references) from each tile.

- **Tesseract**: `pip install pytesseract` + system install of Tesseract binary
- **PaddleOCR**: `pip install paddleocr` (better accuracy on technical drawings)
- **Cost**: Both are free and open source

---

## 8. Graph Database: Neo4j

Once symbols are detected and tagged, store the network in Neo4j where:
- **Nodes** = components (tanks, valves, pumps)
- **Edges** = pipe connections

### Sample Query — Line-up Pathfinding

```cypher
MATCH p = shortestPath(
  (t:Tank {name: "HFO Bunker 1"})-[*]->(s:Tank {name: "HFO Settling"})
)
RETURN p
```

### Sample Query — Pump Failure (Redundancy)

```cypher
MATCH p = shortestPath(
  (t:Tank {name: "HFO Bunker 1"})-[*]->(s:Tank {name: "HFO Settling"})
)
WHERE NONE(n IN nodes(p) WHERE n.id = "PUMP_F0015")
RETURN p
```

---

## 9. Data Structure (Backend JSON)

Each digitized component is stored as:

```json
{
  "id": "VALVE_F033V",
  "type": "STOP_VALVE",
  "status": "NORMALLY_CLOSED",
  "upstream": "LINE_FA001",
  "downstream": "PUMP_F0015",
  "drawing_ref": "200M241001MB",
  "coordinates": [1450, 2200]
}
```

And for a pump:

```json
{
  "component_id": "F0015",
  "type": "Pump",
  "label": "H.F.O. TRANS. P/P",
  "connections": [
    { "to": "F021V", "direction": "Inlet",  "line_spec": "FA001-SABAX-150A" },
    { "to": "F031V", "direction": "Outlet", "line_spec": "FA013-SABAX-65A" }
  ],
  "coordinates": { "x": 1240, "y": 850 }
}
```

---

## 10. Software & Cost Summary

| Tool | Purpose | Cost |
|------|---------|------|
| YOLOv8 (Ultralytics) | Symbol detection engine | **Free** (open source, AGPL) |
| LabelImg | Manual annotation / bounding boxes | **Free** (open source) |
| CVAT | Team-scale annotation (alternative to LabelImg) | Free self-hosted / Paid cloud |
| Tesseract / PaddleOCR | Reading valve tags and text | **Free** |
| Roboflow | Training platform & dataset management | **Paid** for private data (free tier makes data public) |
| Neo4j Community | Graph database for pathfinding | **Free** (Community Edition) |
| Google Colab / AWS | GPU for training (optional speedup) | Paid (pay-per-use) |

> **Privacy note**: Since ship P&IDs are proprietary, avoid Roboflow's free tier (public data). Use LabelImg locally or self-hosted CVAT.

---

## 11. Implementation Roadmap

### Phase 1 — Data Preparation (Weeks 1–3)
- [ ] Export 20–30 representative P&ID pages as high-res JPGs (300 DPI minimum)
- [ ] Run `tile_generator.py` to slice pages into 1000px tiles
- [ ] Set up LabelImg with Python 3.11 virtual environment
- [ ] Load `classes.txt` into LabelImg
- [ ] Label symbols in the first 20–30 pages (skip empty/pipe-only tiles)
- [ ] Organize into `images/train/`, `images/val/`, `labels/train/`, `labels/val/`

### Phase 2 — AI Training (Weeks 4–6)
- [ ] Write `data.yaml` config file pointing to train/val folders
- [ ] Fine-tune YOLOv8n on your labeled dataset (100 epochs)
- [ ] Evaluate detection accuracy on held-out val tiles
- [ ] Integrate PaddleOCR to extract text near detected symbols
- [ ] Map OCR output to symbol bounding boxes (e.g., `F001V` → `Gate_Valve` at coordinates [x, y])

### Phase 3 — Coordinate Re-stitching (Weeks 5–7, overlaps Phase 2)
- [ ] Track which tile originated from which page and at what offset
- [ ] Transform tile-local coordinates back to full-page coordinates
- [ ] Build a per-page component map (JSON)

### Phase 4 — Logic & Pathfinding (Weeks 7–10)
- [ ] Develop line-tracing algorithm (Hough Transforms) to connect nearby symbol endpoints
- [ ] Import component maps into Neo4j
- [ ] Write pathfinding queries (shortest path, alternative path excluding failed pump)
- [ ] Build a simple query interface (CLI or web UI)

---

## 12. Pro Tips

- **SAHI library**: When running inference on new pages, use [SAHI (Slicing Aided Hyper Inference)](https://github.com/obss/sahi) — it automatically tiles images during detection so tiny valves aren't missed.
- **Start small**: Label one dense H.F.O. system page first. Validate the model works before scaling to 600 pages.
- **Tile coordinate log**: Keep a CSV log of `(tile_name, source_page, x_offset, y_offset)` so you can re-stitch coordinates later.
- **imgsz=1280**: When training, use `imgsz=1280` instead of 640 if your GPU supports it — better for small symbols.
