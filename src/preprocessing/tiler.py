"""
Image Tiler for Large Pipeline Drawings
========================================
Pipeline drawings are often very large (5000x3000+ pixels).
Small symbols (valves, instruments) get lost when resized to 640x640 for YOLO.

Solution: Slice the image into overlapping tiles, process each tile separately,
then merge results back to original coordinates.

Two modes:
1. TRAINING MODE: Slice images AND adjust YOLO label coordinates for each tile
2. INFERENCE MODE: Use SAHI library which handles tiling + NMS merging automatically

Usage:
    from src.preprocessing.tiler import ImageTiler
    tiler = ImageTiler(tile_size=640, overlap=0.2)
    tiles = tiler.slice_image("large_drawing.png", "data/tiles/images/train/")

    # For training, also slice labels:
    tiler.slice_with_labels(
        "image.png", "label.txt",
        "data/tiles/images/train/", "data/tiles/labels/train/"
    )
"""
import cv2
import numpy as np
import os
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Tile:
    """Represents a single tile from a sliced image."""
    filename: str
    x_offset: int       # top-left x in original image
    y_offset: int       # top-left y in original image
    width: int          # tile width (before padding)
    height: int         # tile height (before padding)
    tile_size: int      # padded tile size (always square)
    image: Optional[np.ndarray] = field(default=None, repr=False)


class ImageTiler:
    def __init__(
        self,
        tile_size: int = 640,
        overlap: float = 0.2,
        padding_color: int = 255,
        min_content_ratio: float = 0.1,
    ):
        """
        Args:
            tile_size: Output tile size in pixels (square). Must match YOLO imgsz.
            overlap: Overlap ratio between tiles (0.2 = 20% overlap).
            padding_color: Color for edge tile padding (255=white, 0=black).
            min_content_ratio: Skip tiles with less content than this (0.1 = 10%).
        """
        self.tile_size = tile_size
        self.overlap = overlap
        self.stride = int(tile_size * (1 - overlap))
        self.padding_color = padding_color
        self.min_content_ratio = min_content_ratio

    def slice_image(
        self,
        image_path: str,
        output_dir: str,
        save_tiles: bool = True,
    ) -> list[Tile]:
        """
        Slice a large image into overlapping tiles.

        Args:
            image_path: Path to the large image
            output_dir: Directory to save tile images
            save_tiles: Whether to save tiles to disk

        Returns:
            List of Tile objects with metadata
        """
        img = cv2.imread(image_path)
        if img is None:
            raise FileNotFoundError(f"Cannot read image: {image_path}")

        h, w = img.shape[:2]
        stem = Path(image_path).stem

        if save_tiles:
            os.makedirs(output_dir, exist_ok=True)

        tiles = []
        tile_idx = 0

        for y in range(0, h, self.stride):
            for x in range(0, w, self.stride):
                x_end = min(x + self.tile_size, w)
                y_end = min(y + self.tile_size, h)
                tile_img = img[y:y_end, x:x_end]

                # Skip mostly empty tiles
                if self._is_empty(tile_img):
                    continue

                # Pad tile to exact tile_size if on edges
                if tile_img.shape[0] < self.tile_size or tile_img.shape[1] < self.tile_size:
                    padded = np.full(
                        (self.tile_size, self.tile_size, 3),
                        self.padding_color, dtype=np.uint8
                    )
                    padded[:tile_img.shape[0], :tile_img.shape[1]] = tile_img
                    tile_img = padded

                filename = f"{stem}_tile_{tile_idx:04d}_{y}_{x}.png"

                if save_tiles:
                    cv2.imwrite(os.path.join(output_dir, filename), tile_img)

                tiles.append(Tile(
                    filename=filename,
                    x_offset=x,
                    y_offset=y,
                    width=x_end - x,
                    height=y_end - y,
                    tile_size=self.tile_size,
                    image=tile_img if not save_tiles else None,
                ))
                tile_idx += 1

        return tiles

    def slice_with_labels(
        self,
        image_path: str,
        label_path: str,
        tiles_image_dir: str,
        tiles_label_dir: str,
    ) -> list[Tile]:
        """
        Slice both image and YOLO labels for training data preparation.

        Each tile gets its own label file with adjusted coordinates.
        Only labels whose center falls within the tile are included.
        Labels clipped to <50% of original area are discarded.

        Args:
            image_path: Path to the full image
            label_path: Path to the YOLO label file (.txt)
            tiles_image_dir: Output directory for tile images
            tiles_label_dir: Output directory for tile labels

        Returns:
            List of Tile objects
        """
        img = cv2.imread(image_path)
        h, w = img.shape[:2]

        # Read YOLO labels (normalized format) → pixel coordinates
        labels = self._read_yolo_labels(label_path, w, h)

        # Slice image
        tiles = self.slice_image(image_path, tiles_image_dir, save_tiles=True)

        os.makedirs(tiles_label_dir, exist_ok=True)

        for tile in tiles:
            tile_labels = []

            for label in labels:
                cls_id, cx, cy, bw, bh = label

                # Include label if its center falls within this tile
                if (tile.x_offset <= cx <= tile.x_offset + self.tile_size and
                        tile.y_offset <= cy <= tile.y_offset + self.tile_size):

                    # Convert to tile-local pixel coordinates
                    local_cx = cx - tile.x_offset
                    local_cy = cy - tile.y_offset

                    # Clip box to tile boundaries
                    local_x_min = max(0, local_cx - bw / 2)
                    local_y_min = max(0, local_cy - bh / 2)
                    local_x_max = min(self.tile_size, local_cx + bw / 2)
                    local_y_max = min(self.tile_size, local_cy + bh / 2)

                    new_bw = local_x_max - local_x_min
                    new_bh = local_y_max - local_y_min

                    # Discard if clipped to less than 50% of original area
                    if new_bw * new_bh < 0.5 * bw * bh:
                        continue

                    new_cx = (local_x_min + local_x_max) / 2
                    new_cy = (local_y_min + local_y_max) / 2

                    # Normalize to 0–1 range for YOLO format
                    tile_labels.append([
                        int(cls_id),
                        new_cx / self.tile_size,
                        new_cy / self.tile_size,
                        new_bw / self.tile_size,
                        new_bh / self.tile_size,
                    ])

            # Write tile label file (empty file = no objects in this tile, still valid)
            label_filename = Path(tile.filename).stem + ".txt"
            with open(os.path.join(tiles_label_dir, label_filename), "w") as f:
                for lbl in tile_labels:
                    f.write(f"{lbl[0]} {lbl[1]:.6f} {lbl[2]:.6f} {lbl[3]:.6f} {lbl[4]:.6f}\n")

        return tiles

    def _read_yolo_labels(self, label_path: str, img_w: int, img_h: int) -> list:
        """Read YOLO labels and convert from normalized to pixel coordinates."""
        labels = []
        if not os.path.exists(label_path):
            return labels

        with open(label_path) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) == 5:
                    cls_id = int(parts[0])
                    cx = float(parts[1]) * img_w
                    cy = float(parts[2]) * img_h
                    bw = float(parts[3]) * img_w
                    bh = float(parts[4]) * img_h
                    labels.append([cls_id, cx, cy, bw, bh])
        return labels

    def _is_empty(self, tile: np.ndarray) -> bool:
        """Check if a tile is mostly empty (white/blank)."""
        gray = cv2.cvtColor(tile, cv2.COLOR_BGR2GRAY)
        content_pixels = np.sum(gray < 240)
        total_pixels = gray.shape[0] * gray.shape[1]
        return (content_pixels / total_pixels) < self.min_content_ratio


def remap_detections_to_original(detections: list[dict], tile: Tile) -> list[dict]:
    """
    Convert tile-local bounding box coordinates back to full-image coordinates.

    Call this after running detection on a tile to get coordinates
    relative to the original full-size image.

    Args:
        detections: List of dicts with 'bbox' key [x_min, y_min, x_max, y_max]
        tile: The Tile object with offset information

    Returns:
        Same detections with adjusted bbox coordinates
    """
    remapped = []
    for det in detections:
        new_det = det.copy()
        new_det["bbox"] = [
            det["bbox"][0] + tile.x_offset,
            det["bbox"][1] + tile.y_offset,
            det["bbox"][2] + tile.x_offset,
            det["bbox"][3] + tile.y_offset,
        ]
        remapped.append(new_det)
    return remapped
