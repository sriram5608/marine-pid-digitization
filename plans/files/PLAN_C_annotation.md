## STATUS
Current: PAUSED — trying Option C first
Started: —
Completed: —

## Decision Note (2026-02-25)
Skipping manual annotation for now. Trying Option C: use a pre-trained general
model as a starting point. If accuracy is insufficient, return here and follow
Option A (manual annotation of ~200 seed tiles + model-assisted annotation).

Recommended class set when resuming:
  valve, quick_closing_valve, pump, strainer, level_gauge,
  steam_trap, air_vent, sounding, fitting, instrument

## Files Created by This Plan
(none yet — paused)

## Task Checklist
- [ ] Step C.1: Set up annotation tool (labelImg or CVAT)
- [ ] Step C.2: Annotate tiles with bounding boxes
- [ ] Step C.3: Export labels in YOLO format
- [ ] Step C.4: Split into train/val (80/20)
- [ ] Step C.5: Save to data/tiles/labels/train/ and val/
- [ ] Step C.6: Update config/data.yaml with class counts
- [ ] Step C.7: Validate dataset integrity

---

# PLAN C — Dataset Annotation & Labeling

## Goal

Create a properly labeled dataset of pipeline drawing components in YOLO format for training. This is the most important step — model quality depends entirely on annotation quality.

## Dependencies

- Plan B completed (images processed and tiled)
- Annotation tool installed (labelImg, CVAT, or Roboflow)

## Files to Create

1. `configs/classes.yaml`
2. `configs/dataset.yaml`
3. `src/preprocessing/split_dataset.py`
4. `scripts/prepare_training_data.py`

---

## Step C.1: Define Component Classes

Create `configs/classes.yaml`:

```yaml
# Pipeline Drawing Component Classes
# Start with fewer classes and expand as you get more data.

# STARTER SET (recommended for first model — 8 classes)
starter_classes:
  0: valve
  1: pump
  2: tank
  3: vessel
  4: heat_exchanger
  5: instrument
  6: fitting
  7: compressor

# EXPANDED SET (use after 500+ images annotated — 20 classes)
expanded_classes:
  0: gate_valve
  1: ball_valve
  2: check_valve
  3: butterfly_valve
  4: control_valve
  5: relief_valve
  6: centrifugal_pump
  7: positive_displacement_pump
  8: tank
  9: vessel
  10: heat_exchanger
  11: compressor
  12: flow_meter
  13: pressure_gauge
  14: temperature_sensor
  15: level_indicator
  16: reducer
  17: tee_junction
  18: elbow
  19: flange
```

**Important:** Start with the **starter set** (8 classes). Merge valve types into "valve", pump types into "pump", etc. Only expand to 20 classes once you have 200+ annotations per class.

---

## Step C.2: Choose Annotation Tool

You have three free options. Pick one:

### Option A: LabelImg (Local, Simple, Fully Free)

```bash
pip install labelImg
```

**Create predefined class list** at `configs/predefined_classes.txt`:
```
valve
pump
tank
vessel
heat_exchanger
instrument
fitting
compressor
```

**Launch:**
```bash
labelImg data/tiles/ configs/predefined_classes.txt
```

**LabelImg workflow:**
1. Open directory → select `data/tiles/`
2. Change save format → click "PascalVOC" button until it shows "YOLO"
3. Set save directory → `data/annotated/`
4. For each image:
   - Press `W` to create a bounding box
   - Draw tight box around each symbol
   - Select class from dropdown
   - Press `D` to go to next image
   - Press `Ctrl+S` to save

**Output:** For each `image.png`, creates `image.txt` in YOLO format:
```
0 0.4531 0.3217 0.0823 0.0651
1 0.7102 0.5543 0.0912 0.1034
```
Format: `class_id x_center y_center width height` (all normalized 0-1)

### Option B: CVAT (Web-based, More Features, Self-Hosted)

```bash
# Requires Docker
docker-compose -f docker-compose.yml up -d
# Open http://localhost:8080
```

Or use the free cloud version at https://app.cvat.ai

**CVAT workflow:**
1. Create project → set labels (valve, pump, tank, etc.)
2. Create task → upload tile images
3. Annotate using the bounding box tool
4. Export → YOLO 1.1 format → download zip
5. Extract to `data/annotated/`

### Option C: Roboflow (Cloud, Easiest UI, Free Tier)

Go to https://app.roboflow.com (free tier = 10,000 images, 3 projects)

**Roboflow workflow:**
1. Create project → "Object Detection"
2. Upload tile images
3. Annotate in the browser UI
4. Apply preprocessing + augmentations
5. Generate → Export → YOLOv8 format
6. Download and place in `data/annotated/`

**Roboflow advantage:** Automatically applies augmentations (rotation, flip, brightness) and handles train/val split for you.

---

## Step C.3: Annotation Best Practices

Follow these rules strictly — they directly impact model accuracy:

| Rule | Details |
|------|---------|
| **Tight bounding boxes** | Draw boxes as tight as possible around each symbol. No extra whitespace padding around the symbol. |
| **Label EVERY instance** | Do not skip any visible instance of a class. Even partially visible symbols on tile edges must be labeled. |
| **Consistent class assignment** | If you're unsure whether something is a gate_valve or ball_valve, use the generic "valve" class. |
| **Minimum annotations per class** | Aim for at least 100 annotations per class. 200-500 is much better. |
| **Include negative tiles** | Include 10-15% of tiles that have NO objects. Save them with empty .txt label files. This teaches the model to say "nothing here." |
| **Verify quality** | After annotating, randomly review 10% of your labels for errors before training. |
| **Handle occlusion** | If a symbol is partially hidden behind text or another symbol, still label the visible portion. |
| **Ignore text** | Do NOT label text/numbers. OCR handles that separately (Plan E). |

### Common Annotation Mistakes to Avoid

- ❌ Labeling pipes/lines as objects (they're connections, handled by Plan F)
- ❌ Making boxes too large with lots of whitespace
- ❌ Skipping small or unclear symbols
- ❌ Mixing up class assignments (inconsistent labeling)
- ❌ Forgetting to save before moving to next image in labelImg

---

## Step C.4: Train/Validation Split

Create `src/preprocessing/split_dataset.py`:

```python
"""
Dataset Splitter
================
Splits annotated data into train/val sets.
Ensures corresponding image+label pairs stay together.

Usage:
    python src/preprocessing/split_dataset.py \
        --images data/annotated/ \
        --output data/splits/ \
        --val-ratio 0.2

Output structure:
    data/splits/
    ├── train/
    │   ├── images/
    │   └── labels/
    └── val/
        ├── images/
        └── labels/
"""
import os
import shutil
import random
import argparse
from pathlib import Path
from collections import Counter


def split_dataset(
    source_dir: str,
    output_dir: str,
    val_ratio: float = 0.2,
    seed: int = 42,
):
    """
    Split annotated dataset into train and validation sets.
    
    Args:
        source_dir: Directory containing images AND labels
                    (images: .png/.jpg, labels: .txt in YOLO format)
        output_dir: Output directory for train/val splits
        val_ratio: Fraction of data for validation (0.2 = 20%)
        seed: Random seed for reproducibility
    """
    random.seed(seed)
    
    # Find all image files that have corresponding label files
    image_extensions = {".png", ".jpg", ".jpeg"}
    source_path = Path(source_dir)
    
    pairs = []
    for img_path in sorted(source_path.iterdir()):
        if img_path.suffix.lower() in image_extensions:
            label_path = source_path / f"{img_path.stem}.txt"
            pairs.append({
                "image": img_path,
                "label": label_path if label_path.exists() else None,
            })
    
    if not pairs:
        raise ValueError(f"No images found in {source_dir}")
    
    # Shuffle and split
    random.shuffle(pairs)
    split_idx = int(len(pairs) * (1 - val_ratio))
    train_pairs = pairs[:split_idx]
    val_pairs = pairs[split_idx:]
    
    # Create output directories
    for split in ["train", "val"]:
        for subdir in ["images", "labels"]:
            os.makedirs(os.path.join(output_dir, split, subdir), exist_ok=True)
    
    # Copy files
    for split_name, split_pairs in [("train", train_pairs), ("val", val_pairs)]:
        for pair in split_pairs:
            # Copy image
            dst_image = os.path.join(output_dir, split_name, "images", pair["image"].name)
            shutil.copy2(pair["image"], dst_image)
            
            # Copy label (or create empty file for negatives)
            label_name = f"{pair['image'].stem}.txt"
            dst_label = os.path.join(output_dir, split_name, "labels", label_name)
            if pair["label"] and pair["label"].exists():
                shutil.copy2(pair["label"], dst_label)
            else:
                # Empty label file = no objects in this image
                open(dst_label, "w").close()
    
    # Print statistics
    print(f"Dataset split complete:")
    print(f"  Total: {len(pairs)} images")
    print(f"  Train: {len(train_pairs)} images")
    print(f"  Val:   {len(val_pairs)} images")
    
    # Class distribution
    print(f"\nClass distribution (train):")
    _print_class_stats(train_pairs)
    print(f"\nClass distribution (val):")
    _print_class_stats(val_pairs)


def _print_class_stats(pairs):
    """Print class distribution statistics."""
    counter = Counter()
    for pair in pairs:
        if pair["label"] and pair["label"].exists():
            with open(pair["label"]) as f:
                for line in f:
                    parts = line.strip().split()
                    if parts:
                        counter[int(parts[0])] += 1
    for cls_id, count in sorted(counter.items()):
        print(f"    Class {cls_id}: {count} instances")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Split dataset into train/val")
    parser.add_argument("--images", required=True, help="Source directory with images and labels")
    parser.add_argument("--output", default="data/splits", help="Output directory")
    parser.add_argument("--val-ratio", type=float, default=0.2, help="Validation ratio")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()
    
    split_dataset(args.images, args.output, args.val_ratio, args.seed)
```

---

## Step C.5: Create YOLO Dataset Config

Create `configs/dataset.yaml`:

```yaml
# YOLOv8 Dataset Configuration
# This file tells ultralytics where to find training data

path: ./data/splits        # dataset root dir (relative to project root)
train: train/images        # train images (relative to 'path')
val: val/images            # val images (relative to 'path')

# Number of classes
nc: 8

# Class names (must match your annotation labels exactly)
names:
  0: valve
  1: pump
  2: tank
  3: vessel
  4: heat_exchanger
  5: instrument
  6: fitting
  7: compressor
```

**Critical:** The class IDs and names here MUST match exactly what you used during annotation. If labelImg assigned "valve" as class 0, then `names[0]` must be "valve".

---

## Step C.6: Full Training Data Preparation Script

Create `scripts/prepare_training_data.py`:

```python
"""
End-to-end training data preparation.
Run this after annotation is complete.

Usage:
    python scripts/prepare_training_data.py \
        --raw-dir data/raw/ \
        --annotated-dir data/annotated/ \
        --output-dir data/splits/

Steps:
    1. Process raw PDFs/images → enhanced images
    2. Tile large images (with label adjustment)
    3. Split into train/val
    4. Print dataset statistics
"""
import argparse
import os
from pathlib import Path

# Add project root to path
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.preprocessing.pdf_converter import convert_pdf_to_images, is_pdf
from src.preprocessing.image_enhancer import ImageEnhancer
from src.preprocessing.tiler import ImageTiler
from src.preprocessing.split_dataset import split_dataset
from src.preprocessing.utils import get_input_files, needs_tiling


def prepare(raw_dir, annotated_dir, output_dir, tile_size=640, dpi=300):
    enhancer = ImageEnhancer()
    tiler = ImageTiler(tile_size=tile_size, overlap=0.2)
    
    # Step 1: Process any raw PDFs that haven't been converted yet
    raw_files = get_input_files(raw_dir)
    print(f"Found {len(raw_files)} raw files")
    
    for f in raw_files:
        if is_pdf(f):
            print(f"  Converting PDF: {f}")
            convert_pdf_to_images(f, "data/processed", dpi=dpi)
    
    # Step 2: If annotated images are large, tile them with label adjustment
    annotated_path = Path(annotated_dir)
    image_files = list(annotated_path.glob("*.png")) + list(annotated_path.glob("*.jpg"))
    
    tiled_count = 0
    for img_path in image_files:
        if needs_tiling(str(img_path)):
            label_path = annotated_path / f"{img_path.stem}.txt"
            if label_path.exists():
                tiler.slice_with_labels(
                    str(img_path), str(label_path),
                    "data/tiles/images", "data/tiles/labels"
                )
                tiled_count += 1
    
    if tiled_count > 0:
        print(f"  Tiled {tiled_count} large images")
        # Use tiles as the source for splitting
        source_dir = "data/tiles"
    else:
        source_dir = annotated_dir
    
    # Step 3: Split into train/val
    split_dataset(source_dir, output_dir, val_ratio=0.2)
    print(f"\nDataset ready at: {output_dir}")
    print(f"Now proceed to PLAN D (Training)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", default="data/raw")
    parser.add_argument("--annotated-dir", default="data/annotated")
    parser.add_argument("--output-dir", default="data/splits")
    parser.add_argument("--tile-size", type=int, default=640)
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()
    
    prepare(args.raw_dir, args.annotated_dir, args.output_dir, args.tile_size, args.dpi)
```

---

## Annotation Volume Guide

| Dataset Size | Annotations per Class | Expected mAP50 | Use Case |
|-------------|----------------------|-----------------|----------|
| Tiny (<100 images) | 50-100 | 0.40-0.55 | Quick prototype, proof of concept |
| Small (100-500) | 100-300 | 0.55-0.70 | Initial working model |
| Medium (500-2000) | 300-1000 | 0.70-0.85 | Production-ready |
| Large (2000+) | 1000+ | 0.85+ | High-accuracy deployment |

**Recommendation:** Start with 200-300 annotated tiles to get a working model. Then iteratively add more data where the model makes mistakes.

---

## Deliverables Checklist

After completing Plan C, you should have:

- [ ] `configs/classes.yaml` with class definitions
- [ ] `configs/dataset.yaml` for YOLOv8
- [ ] `configs/predefined_classes.txt` for labelImg
- [ ] Annotated images with YOLO format `.txt` labels in `data/annotated/`
- [ ] At least 100 annotations per class (starter set)
- [ ] `src/preprocessing/split_dataset.py` working
- [ ] `data/splits/train/` and `data/splits/val/` populated
- [ ] Class distribution is reasonably balanced across train/val
- [ ] 10-15% of images are negatives (no objects)

## Next Step

→ Proceed to **PLAN D** (YOLOv8 Model Training)
