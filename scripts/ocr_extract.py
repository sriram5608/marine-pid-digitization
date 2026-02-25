"""
ocr_extract.py
--------------
Runs YOLOv8 detection on P&ID tiles and uses PaddleOCR to read
valve tags / text near each detected symbol.

Outputs a JSON component map per source page to data/exports/component_maps/.

Prerequisites:
    pip install ultralytics paddlepaddle paddleocr

Usage:
    python scripts/ocr_extract.py --image data/raw/hfo_system.jpg
    python scripts/ocr_extract.py --tiles data/tiles/images/train/ --page hfo_system
"""

import argparse
import json
import csv
from pathlib import Path


# ── Configuration ──────────────────────────────────────────────────────────────
WEIGHTS_PATH  = "models/weights/pid_detector_best.pt"
CONF_THRESHOLD = 0.4        # Detection confidence threshold (0–1)
OCR_REGION_PAD = 40         # Pixels to expand bounding box for OCR context
OUTPUT_DIR     = "data/exports/component_maps"
COORD_LOG      = "data/exports/tile_coordinate_log.csv"
# ───────────────────────────────────────────────────────────────────────────────


def load_coord_log(log_path: Path) -> dict:
    """Load tile → source page coordinate offsets from the CSV log."""
    mapping = {}
    if not log_path.exists():
        return mapping
    with open(log_path) as f:
        for row in csv.DictReader(f):
            mapping[row["tile_name"]] = {
                "source_image": row["source_image"],
                "x_offset": int(row["x_offset"]),
                "y_offset": int(row["y_offset"]),
            }
    return mapping


def detect_and_extract(image_path: Path, model, ocr, coord_log: dict, classes: list[str]) -> list[dict]:
    """Run YOLO detection + OCR on a single tile image. Returns component dicts."""
    from PIL import Image as PILImage
    import numpy as np

    results = model(str(image_path), conf=CONF_THRESHOLD, verbose=False)
    tile_name = image_path.name
    offset = coord_log.get(tile_name, {"source_image": tile_name, "x_offset": 0, "y_offset": 0})

    img = PILImage.open(image_path)
    components = []

    for box in results[0].boxes:
        cls_id = int(box.cls[0])
        conf   = float(box.conf[0])
        x1, y1, x2, y2 = [int(v) for v in box.xyxy[0]]

        # Expand region for OCR to capture nearby tag text
        ocr_x1 = max(0, x1 - OCR_REGION_PAD)
        ocr_y1 = max(0, y1 - OCR_REGION_PAD)
        ocr_x2 = min(img.width,  x2 + OCR_REGION_PAD)
        ocr_y2 = min(img.height, y2 + OCR_REGION_PAD)

        region_img = img.crop((ocr_x1, ocr_y1, ocr_x2, ocr_y2))
        region_arr = np.array(region_img)

        ocr_result = ocr.ocr(region_arr, cls=False)
        tag_texts  = []
        if ocr_result and ocr_result[0]:
            tag_texts = [line[1][0] for line in ocr_result[0] if line[1][1] > 0.6]

        # Translate tile-local coordinates back to full-page coordinates
        page_x = x1 + offset["x_offset"]
        page_y = y1 + offset["y_offset"]

        components.append({
            "id":           f"{classes[cls_id]}_{len(components):04d}",
            "type":         classes[cls_id],
            "confidence":   round(conf, 3),
            "tags":         tag_texts,
            "tile_coords":  [x1, y1, x2, y2],
            "page_coords":  [page_x, page_y, page_x + (x2 - x1), page_y + (y2 - y1)],
            "source_tile":  tile_name,
            "source_page":  offset["source_image"],
        })

    return components


def main():
    parser = argparse.ArgumentParser(description="Detect symbols and extract tags from P&ID tiles.")
    parser.add_argument("--tiles", help="Folder of tiles to process")
    parser.add_argument("--image", help="Single image to process (will be tiled on the fly)")
    parser.add_argument("--page",  help="Page name used for the output JSON filename")
    args = parser.parse_args()

    project_root = Path(__file__).parent.parent

    try:
        from ultralytics import YOLO
        from paddleocr import PaddleOCR
    except ImportError as e:
        print(f"Missing dependency: {e}")
        print("Run: pip install ultralytics paddlepaddle paddleocr")
        return

    weights_path = project_root / WEIGHTS_PATH
    if not weights_path.exists():
        print(f"Model weights not found at {weights_path}. Run train_yolo.py first.")
        return

    # Load classes
    classes_file = project_root / "config" / "classes.txt"
    classes = [line.strip() for line in classes_file.read_text().splitlines() if line.strip()]

    model = YOLO(str(weights_path))
    ocr   = PaddleOCR(use_angle_cls=False, lang="en", show_log=False)
    coord_log = load_coord_log(project_root / COORD_LOG)

    # Collect tiles
    image_extensions = {".jpg", ".jpeg", ".png"}
    if args.tiles:
        tiles = [p for p in Path(args.tiles).iterdir() if p.suffix.lower() in image_extensions]
        page_name = args.page or Path(args.tiles).stem
    elif args.image:
        tiles = [Path(args.image)]
        page_name = args.page or Path(args.image).stem
    else:
        print("Provide --tiles or --image.")
        return

    print(f"Processing {len(tiles)} tile(s)...")
    all_components = []
    for tile in sorted(tiles):
        components = detect_and_extract(tile, model, ocr, coord_log, classes)
        all_components.extend(components)
        print(f"  {tile.name}: {len(components)} components found")

    # Save component map
    output_dir  = project_root / OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / f"{page_name}_components.json"

    with open(output_file, "w") as f:
        json.dump(all_components, f, indent=2)

    print(f"\nComponent map saved → {output_file}")
    print(f"Total components: {len(all_components)}")
    print("Next step: run graph_import.py to load into Neo4j.")


if __name__ == "__main__":
    main()
