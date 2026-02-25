## STATUS
Current: DONE
Started: 2026-02-25
Completed: 2026-02-25

## Files Created by This Plan
- `venv/` — Python 3.11.14 virtual environment
- `requirements.txt` — full package list (pinned to Python 3.11)
- `requirements.lock` — exact frozen versions (98 packages)
- `scripts/verify_install.py` — dependency verification script
- `config/pipeline_config.yaml` — master pipeline configuration
- `.python-version` — pyenv local version pin (3.11.14)

## Task Checklist
- [x] Step A.1: Create virtual environment
- [x] Step A.2: Install core packages (YOLOv8, OpenCV, PaddleOCR)
- [x] Step A.3: Install graph/database packages (Neo4j, SQLite)
- [x] Step A.4: Install API packages (FastAPI, uvicorn)
- [x] Step A.5: Verify all imports succeed (17/17 passed)
- [x] Step A.6: Freeze requirements.txt → requirements.lock

---

# PLAN A — Environment Setup & Dependencies

## Goal

Create a reproducible Python environment with all free packages installed and verified. This is the foundation — every other plan depends on this.

## Prerequisites

- Python 3.10 or higher
- pip package manager
- Linux/macOS/Windows (Linux recommended)
- Optional: NVIDIA GPU with CUDA 11.7+ for faster training

---

## Step A.1: Create Project Directory Structure

Create the entire project skeleton:

```bash
mkdir -p pipeline_detector/{configs,data/{raw,processed,tiles,annotated,splits/{train/{images,labels},val/{images,labels}}},models,src/{preprocessing,training,ocr,connections,patterns,database,api},database,tests,scripts,outputs}
```

Then create all `__init__.py` files so Python treats directories as packages:

```bash
touch pipeline_detector/src/__init__.py
touch pipeline_detector/src/preprocessing/__init__.py
touch pipeline_detector/src/training/__init__.py
touch pipeline_detector/src/ocr/__init__.py
touch pipeline_detector/src/connections/__init__.py
touch pipeline_detector/src/patterns/__init__.py
touch pipeline_detector/src/database/__init__.py
touch pipeline_detector/src/api/__init__.py
touch pipeline_detector/tests/__init__.py
```

---

## Step A.2: Create Virtual Environment

```bash
cd pipeline_detector
python -m venv venv
source venv/bin/activate   # Linux/macOS
# OR
venv\Scripts\activate      # Windows
```

---

## Step A.3: Create requirements.txt

Create file at `pipeline_detector/requirements.txt`:

```txt
# Core Detection
ultralytics>=8.0.0

# OCR
paddlepaddle>=2.5.0
paddleocr>=2.7.0

# Image Processing
opencv-python>=4.8.0
pdf2image>=1.16.0
Pillow>=10.0.0
scikit-image>=0.21.0

# Tiled/Sliced Inference
sahi>=0.11.0

# Graph Analysis
networkx>=3.0

# API
fastapi>=0.100.0
uvicorn>=0.23.0
python-multipart>=0.0.6

# Utilities
numpy>=1.24.0
matplotlib>=3.7.0
pyyaml>=6.0
tqdm>=4.65.0

# Annotation Tool (optional, for local labeling)
labelImg>=1.8.0

# Testing
pytest>=7.4.0
httpx>=0.24.0
```

Install everything:

```bash
pip install -r requirements.txt
```

---

## Step A.4: Install System Dependencies

These are OS-level packages needed by pdf2image and OpenCV:

### Ubuntu/Debian:
```bash
sudo apt-get update
sudo apt-get install -y poppler-utils libgl1-mesa-glx libglib2.0-0
```

### macOS:
```bash
brew install poppler
```

### Windows:
- Download poppler from: https://github.com/oschwartz10612/poppler-windows/releases
- Add the `bin/` folder to your system PATH

**What these do:**
- `poppler-utils` — provides `pdftoppm` command used by `pdf2image` to convert PDF pages to images
- `libgl1-mesa-glx` — OpenGL library needed by OpenCV's `cv2.imread()`

---

## Step A.5: GPU Setup (Optional but Recommended for Training)

If you have an NVIDIA GPU:

```bash
# Replace paddlepaddle with GPU version
pip uninstall paddlepaddle
pip install paddlepaddle-gpu

# Verify CUDA is available for PyTorch (used by ultralytics)
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
python -c "import torch; print(f'GPU: {torch.cuda.get_device_name(0)}')" 
```

If no GPU: everything still works on CPU, just slower for training. Inference speed is acceptable on CPU.

---

## Step A.6: Create Verification Script

Create file at `pipeline_detector/scripts/verify_install.py`:

```python
"""
Verify all dependencies are installed correctly.
Run: python scripts/verify_install.py
"""
import sys

def check(name, import_cmd):
    try:
        exec(import_cmd)
        print(f"  ✓ {name}")
        return True
    except Exception as e:
        print(f"  ✗ {name} — {e}")
        return False

print("=" * 50)
print("DEPENDENCY VERIFICATION")
print("=" * 50)

results = []
results.append(check("ultralytics (YOLOv8)", "import ultralytics"))
results.append(check("OpenCV", "import cv2"))
results.append(check("PaddleOCR", "from paddleocr import PaddleOCR"))
results.append(check("pdf2image", "from pdf2image import convert_from_path"))
results.append(check("Pillow", "from PIL import Image"))
results.append(check("SAHI", "from sahi import AutoDetectionModel"))
results.append(check("NetworkX", "import networkx"))
results.append(check("SQLite3", "import sqlite3"))
results.append(check("FastAPI", "import fastapi"))
results.append(check("NumPy", "import numpy"))
results.append(check("scikit-image", "import skimage"))
results.append(check("Matplotlib", "import matplotlib"))
results.append(check("PyYAML", "import yaml"))
results.append(check("tqdm", "from tqdm import tqdm"))

print("=" * 50)
passed = sum(results)
total = len(results)
print(f"Result: {passed}/{total} passed")

if passed == total:
    print("ALL DEPENDENCIES OK — Ready to proceed!")
else:
    print("SOME DEPENDENCIES MISSING — Fix errors above before continuing.")
    sys.exit(1)

# Check GPU availability
print("\n--- GPU Status ---")
try:
    import torch
    if torch.cuda.is_available():
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  CUDA: {torch.version.cuda}")
    else:
        print("  No GPU detected. CPU mode will be used.")
        print("  (Training will be slower, inference is fine.)")
except:
    print("  PyTorch not available for GPU check.")

# Check poppler
print("\n--- System Tools ---")
import shutil
if shutil.which("pdftoppm"):
    print("  ✓ poppler-utils (pdftoppm)")
else:
    print("  ✗ poppler-utils NOT FOUND — install with: sudo apt-get install poppler-utils")
```

Run it:

```bash
python scripts/verify_install.py
```

---

## Step A.7: Create Base Configuration

Create file at `pipeline_detector/configs/pipeline_config.yaml`:

```yaml
# Master configuration for the pipeline detection system
# All paths are relative to the project root (pipeline_detector/)

project:
  name: "Pipeline Drawing Identification System"
  version: "1.0.0"

paths:
  raw_data: "data/raw"
  processed_data: "data/processed"
  tiles: "data/tiles"
  annotated: "data/annotated"
  splits: "data/splits"
  models: "models"
  database: "database/pipeline.db"
  outputs: "outputs"

preprocessing:
  pdf_dpi: 300
  enhance: true
  clahe_clip_limit: 2.0
  clahe_grid_size: [8, 8]
  denoise_strength: 10

tiling:
  tile_size: 640
  overlap: 0.2
  padding_color: 255   # white padding for edge tiles
  min_tile_content: 0.1  # skip tiles that are >90% empty

detection:
  model_path: "models/pipeline_v1/weights/best.pt"
  confidence_threshold: 0.3
  iou_threshold: 0.45
  use_sahi: true
  sahi_slice_size: 640
  sahi_overlap_ratio: 0.2
  device: ""   # empty = auto (GPU if available, else CPU)

ocr:
  engine: "paddleocr"
  language: "en"
  use_angle_cls: true
  use_gpu: false
  label_max_distance: 150  # max pixel distance to associate label with component

connections:
  line_detection_method: "hough"
  canny_threshold_low: 50
  canny_threshold_high: 150
  hough_threshold: 80
  min_line_length: 50
  max_line_gap: 20
  component_proximity: 30

patterns:
  config_path: "configs/patterns.yaml"
  class_hierarchy_path: "configs/class_hierarchy.yaml"
  min_confidence: 0.5

api:
  host: "0.0.0.0"
  port: 8000
  reload: true
```

---

## Deliverables Checklist

After completing Plan A, you should have:

- [ ] Project directory structure created with all folders
- [ ] Virtual environment created and activated
- [ ] All Python packages installed from requirements.txt
- [ ] System dependencies installed (poppler-utils, libgl1)
- [ ] `verify_install.py` passes all checks
- [ ] `pipeline_config.yaml` created with default settings
- [ ] All `__init__.py` files in place

## Next Step

→ Proceed to **PLAN B** (PDF/Image Processing & Tiling)
