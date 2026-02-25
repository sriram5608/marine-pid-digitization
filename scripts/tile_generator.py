"""
tile_generator.py
-----------------
Slices large P&ID images into overlapping tiles for YOLOv8 training.

Usage:
    python scripts/tile_generator.py --input data/raw/hfo_system.jpg
    python scripts/tile_generator.py --input data/raw/ --all

Output tiles are saved to data/tiles/images/train/ by default.
Use --split to automatically split into train/val (80/20).
"""

import os
import argparse
import random
import csv
from pathlib import Path
from PIL import Image


# ── Configuration ──────────────────────────────────────────────────────────────
TILE_SIZE = 1000    # Width and height of each square tile in pixels
OVERLAP   = 200     # Pixel overlap between adjacent tiles (prevents symbol cuts)
TRAIN_DIR = "data/tiles/images/train"
VAL_DIR   = "data/tiles/images/val"
LOG_FILE  = "data/exports/tile_coordinate_log.csv"  # For re-stitching later
# ───────────────────────────────────────────────────────────────────────────────


def slice_image(image_path: Path, output_dir: Path, tile_size: int, overlap: int) -> list[dict]:
    """
    Slice a single image into overlapping tiles.
    Returns a list of dicts with tile metadata for the coordinate log.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    img = Image.open(image_path)
    img_width, img_height = img.size
    base_name = image_path.stem

    tiles_meta = []
    count = 0
    y = 0

    while y < img_height:
        x = 0
        while x < img_width:
            right  = min(x + tile_size, img_width)
            bottom = min(y + tile_size, img_height)

            tile = img.crop((x, y, right, bottom))
            tile_name = f"{base_name}_tile_{count:04d}.jpg"
            tile_path = output_dir / tile_name
            tile.save(tile_path, quality=95)

            tiles_meta.append({
                "tile_name":    tile_name,
                "source_image": image_path.name,
                "x_offset":     x,
                "y_offset":     y,
                "tile_width":   right - x,
                "tile_height":  bottom - y,
            })

            count += 1
            if right == img_width:
                break
            x += (tile_size - overlap)

        if bottom == img_height:
            break
        y += (tile_size - overlap)

    print(f"  [{image_path.name}] → {count} tiles saved to {output_dir}")
    return tiles_meta


def write_coordinate_log(all_meta: list[dict], log_path: Path):
    """Save tile coordinate metadata to CSV for later coordinate re-stitching."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=all_meta[0].keys())
        writer.writeheader()
        writer.writerows(all_meta)
    print(f"\nCoordinate log saved → {log_path}")


def main():
    parser = argparse.ArgumentParser(description="Slice P&ID images into training tiles.")
    parser.add_argument("--input",  required=True, help="Path to an image file or folder of images")
    parser.add_argument("--all",    action="store_true", help="Process all images in the input folder")
    parser.add_argument("--split",  action="store_true", help="Auto split output into train/val (80/20)")
    parser.add_argument("--size",   type=int, default=TILE_SIZE, help=f"Tile size in pixels (default: {TILE_SIZE})")
    parser.add_argument("--overlap",type=int, default=OVERLAP,   help=f"Overlap in pixels (default: {OVERLAP})")
    args = parser.parse_args()

    project_root = Path(__file__).parent.parent
    input_path   = Path(args.input)

    # Collect images to process
    image_extensions = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
    if input_path.is_dir():
        images = [p for p in input_path.iterdir() if p.suffix.lower() in image_extensions]
    else:
        images = [input_path]

    if not images:
        print("No images found. Check your --input path.")
        return

    print(f"Found {len(images)} image(s) to process.\n")

    all_meta = []

    if args.split:
        # Shuffle and split 80/20
        random.shuffle(images)
        split_idx   = int(len(images) * 0.8)
        train_images = images[:split_idx]
        val_images   = images[split_idx:]

        for img_path in train_images:
            meta = slice_image(img_path, project_root / TRAIN_DIR, args.size, args.overlap)
            all_meta.extend(meta)

        for img_path in val_images:
            meta = slice_image(img_path, project_root / VAL_DIR, args.size, args.overlap)
            all_meta.extend(meta)
    else:
        # Default: all tiles go to train/
        for img_path in images:
            meta = slice_image(img_path, project_root / TRAIN_DIR, args.size, args.overlap)
            all_meta.extend(meta)

    # Write coordinate log
    if all_meta:
        write_coordinate_log(all_meta, project_root / LOG_FILE)

    print(f"\nDone. Total tiles created: {len(all_meta)}")
    print("Next step: open LabelImg and set Open Dir to data/tiles/images/train/")


if __name__ == "__main__":
    main()
