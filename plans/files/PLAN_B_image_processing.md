## STATUS
Current: DONE
Started: 2026-02-25
Completed: 2026-02-25

## Files Created by This Plan
- `src/preprocessing/pdf_converter.py` — PDF → PNG (300 DPI, per-page)
- `src/preprocessing/image_enhancer.py` — CLAHE, denoise, deskew, binarize
- `src/preprocessing/tiler.py` — overlapping tiles + label coordinate remapping
- `src/preprocessing/utils.py` — file discovery, needs_tiling helper
- `data/processed/` — 62 pages converted from PDF (+ enhanced variants)
- `data/tiles/images/train/` — 8 tiles from page 1 (all 640×640)

## Task Checklist
- [x] Step B.1: PDF → high-resolution images (62 pages at 300 DPI)
- [x] Step B.2: Image enhancement (CLAHE + denoise, deskew optional)
- [x] Step B.3: Implement tiling with overlap (20% overlap, 512px stride)
- [x] Step B.4: Save tiles to data/tiles/images/ (all 640×640, empty tiles skipped)
- [x] Step B.5: Log tile coordinates for reconstruction (x_offset/y_offset in Tile dataclass)
- [x] Step B.6: Validate tile coverage (verified all tiles exactly 640×640)

---

# PLAN B — PDF/Image Processing & Tiling Pipeline

## Goal

Convert PDF pipeline drawings to high-resolution images, enhance them for detection, and slice large images into overlapping tiles so that small symbols (valves, instruments) are detectable by YOLOv8.

## Dependencies

- Plan A completed (environment set up)
- System package: `poppler-utils` installed

## Files to Create

1. `src/preprocessing/pdf_converter.py`
2. `src/preprocessing/image_enhancer.py`
3. `src/preprocessing/tiler.py`
4. `src/preprocessing/utils.py`

---

## Step B.1: PDF to Image Converter

Create `src/preprocessing/pdf_converter.py`:

```python
"""
PDF to Image Converter
======================
Converts each page of a PDF to a high-resolution PNG image.
Uses pdf2image library (poppler backend).

Usage:
    from src.preprocessing.pdf_converter import convert_pdf_to_images
    paths = convert_pdf_to_images("drawing.pdf", "data/processed", dpi=300)

Input: PDF file path
Output: List of PNG file paths (one per page)
"""
import os
from pathlib import Path
from pdf2image import convert_from_path
from typing import Optional


def convert_pdf_to_images(
    pdf_path: str,
    output_dir: str,
    dpi: int = 300,
    fmt: str = "png",
    first_page: Optional[int] = None,
    last_page: Optional[int] = None,
) -> list[str]:
    """
    Convert PDF pages to high-resolution images.
    
    Args:
        pdf_path: Path to the PDF file
        output_dir: Directory to save output images
        dpi: Resolution. 300 = standard, 400-600 = for tiny symbols/text
        fmt: Output format ('png' recommended for lossless)
        first_page: Optional first page to convert (1-indexed)
        last_page: Optional last page to convert (1-indexed)
    
    Returns:
        List of output image file paths
    """
    os.makedirs(output_dir, exist_ok=True)
    stem = Path(pdf_path).stem
    
    kwargs = {"dpi": dpi, "fmt": fmt}
    if first_page is not None:
        kwargs["first_page"] = first_page
    if last_page is not None:
        kwargs["last_page"] = last_page
    
    images = convert_from_path(pdf_path, **kwargs)
    
    output_paths = []
    for i, img in enumerate(images):
        page_num = (first_page or 1) + i
        out_path = os.path.join(output_dir, f"{stem}_page_{page_num}.{fmt}")
        img.save(out_path)
        output_paths.append(out_path)
    
    return output_paths


def get_pdf_page_count(pdf_path: str) -> int:
    """Get the number of pages in a PDF without converting."""
    from pdf2image import pdfinfo_from_path
    info = pdfinfo_from_path(pdf_path)
    return info["Pages"]


def is_pdf(file_path: str) -> bool:
    """Check if file is a PDF by extension."""
    return Path(file_path).suffix.lower() == ".pdf"
```

### Key decisions:
- **DPI 300** is the default — good balance of quality and file size
- Use **DPI 400-600** for drawings with very tiny valve symbols or small text
- **PNG format** is lossless — never use JPEG for engineering drawings (compression artifacts hurt detection)

---

## Step B.2: Image Enhancer

Create `src/preprocessing/image_enhancer.py`:

```python
"""
Image Enhancement for Pipeline Drawings
========================================
Preprocesses images to improve detection accuracy:
- Grayscale conversion (3-channel for YOLO compatibility)
- CLAHE contrast enhancement
- Denoising
- Optional deskewing
- Optional binarization

Usage:
    from src.preprocessing.image_enhancer import ImageEnhancer
    enhancer = ImageEnhancer()
    output_path = enhancer.enhance("input.png", "output.png")
"""
import cv2
import numpy as np
from pathlib import Path


class ImageEnhancer:
    def __init__(
        self,
        clahe_clip_limit: float = 2.0,
        clahe_grid_size: tuple = (8, 8),
        denoise_strength: int = 10,
    ):
        self.clahe_clip_limit = clahe_clip_limit
        self.clahe_grid_size = clahe_grid_size
        self.denoise_strength = denoise_strength
    
    def enhance(
        self,
        image_path: str,
        output_path: str,
        apply_clahe: bool = True,
        apply_denoise: bool = True,
        apply_deskew: bool = False,
        apply_binarize: bool = False,
    ) -> str:
        """
        Apply enhancement pipeline to a drawing image.
        
        Args:
            image_path: Input image path
            output_path: Where to save enhanced image
            apply_clahe: Apply contrast enhancement
            apply_denoise: Apply denoising
            apply_deskew: Correct rotation/skew
            apply_binarize: Convert to black/white
        
        Returns:
            Path to the enhanced image
        """
        img = cv2.imread(image_path)
        if img is None:
            raise FileNotFoundError(f"Cannot read image: {image_path}")
        
        # Convert to grayscale for processing
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Deskew (straighten rotated drawings)
        if apply_deskew:
            gray = self._deskew(gray)
        
        # CLAHE contrast enhancement
        if apply_clahe:
            clahe = cv2.createCLAHE(
                clipLimit=self.clahe_clip_limit,
                tileGridSize=self.clahe_grid_size
            )
            gray = clahe.apply(gray)
        
        # Denoise
        if apply_denoise:
            gray = cv2.fastNlMeansDenoising(gray, h=self.denoise_strength)
        
        # Binarize (optional — useful for very noisy scanned drawings)
        if apply_binarize:
            gray = cv2.adaptiveThreshold(
                gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY, 11, 2
            )
        
        # Convert back to 3-channel BGR for YOLO compatibility
        # YOLO expects 3-channel images even for grayscale content
        result = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(output_path, result)
        return output_path
    
    def _deskew(self, image: np.ndarray) -> np.ndarray:
        """
        Detect and correct image skew/rotation.
        Uses Hough lines to find dominant angle.
        """
        edges = cv2.Canny(image, 50, 150, apertureSize=3)
        lines = cv2.HoughLines(edges, 1, np.pi / 180, 200)
        
        if lines is None:
            return image
        
        # Find dominant angle
        angles = []
        for rho, theta in lines[:, 0]:
            angle = np.degrees(theta) - 90
            if -45 < angle < 45:  # Only consider reasonable skew
                angles.append(angle)
        
        if not angles:
            return image
        
        median_angle = np.median(angles)
        
        # Only correct if skew is significant
        if abs(median_angle) < 0.5:
            return image
        
        # Rotate to correct
        h, w = image.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, median_angle, 1.0)
        rotated = cv2.warpAffine(
            image, M, (w, h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE
        )
        return rotated
    
    def get_image_info(self, image_path: str) -> dict:
        """Get basic image information."""
        img = cv2.imread(image_path)
        if img is None:
            raise FileNotFoundError(f"Cannot read image: {image_path}")
        h, w, c = img.shape
        return {
            "width": w,
            "height": h,
            "channels": c,
            "megapixels": round(w * h / 1e6, 2),
            "is_large": w > 3000 or h > 3000,  # needs tiling
        }
```

### When to use each option:
- **CLAHE**: Always on. Improves contrast for faded or poorly scanned drawings.
- **Denoise**: On for scanned drawings. Off for clean CAD exports.
- **Deskew**: On if drawings are from a scanner and may be rotated.
- **Binarize**: Only for very noisy scanned drawings. Don't use on clean images — it removes useful gray information.

---

## Step B.3: Image Tiler

Create `src/preprocessing/tiler.py`:

```python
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
    tiles = tiler.slice_image("large_drawing.png", "data/tiles/")
    
    # For training, also slice labels:
    tiler.slice_with_labels("image.png", "label.txt", "data/tiles/", "data/tiles_labels/")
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
    x_offset: int          # top-left x in original image
    y_offset: int          # top-left y in original image
    width: int             # tile width (before padding)
    height: int            # tile height (before padding)
    tile_size: int         # padded tile size (always square)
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
                # Extract tile region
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
        Only labels that fall within the tile (>50% overlap) are included.
        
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
        
        # Read YOLO labels (normalized format)
        labels = self._read_yolo_labels(label_path, w, h)
        
        # Slice image
        tiles = self.slice_image(image_path, tiles_image_dir, save_tiles=True)
        
        os.makedirs(tiles_label_dir, exist_ok=True)
        
        for tile in tiles:
            tile_labels = []
            
            for label in labels:
                cls_id, cx, cy, bw, bh = label
                
                # Check if label center falls within this tile
                if (tile.x_offset <= cx <= tile.x_offset + self.tile_size and
                    tile.y_offset <= cy <= tile.y_offset + self.tile_size):
                    
                    # Convert to tile-local coordinates
                    local_cx = cx - tile.x_offset
                    local_cy = cy - tile.y_offset
                    
                    # Clip box to tile boundaries
                    local_x_min = max(0, local_cx - bw / 2)
                    local_y_min = max(0, local_cy - bh / 2)
                    local_x_max = min(self.tile_size, local_cx + bw / 2)
                    local_y_max = min(self.tile_size, local_cy + bh / 2)
                    
                    # Recalculate clipped box
                    new_cx = (local_x_min + local_x_max) / 2
                    new_cy = (local_y_min + local_y_max) / 2
                    new_bw = local_x_max - local_x_min
                    new_bh = local_y_max - local_y_min
                    
                    # Skip if clipped box is too small (<50% of original)
                    if new_bw * new_bh < 0.5 * bw * bh:
                        continue
                    
                    # Normalize to 0-1 range for YOLO format
                    tile_labels.append([
                        int(cls_id),
                        new_cx / self.tile_size,
                        new_cy / self.tile_size,
                        new_bw / self.tile_size,
                        new_bh / self.tile_size,
                    ])
            
            # Write tile label file
            label_filename = Path(tile.filename).stem + ".txt"
            label_path_out = os.path.join(tiles_label_dir, label_filename)
            with open(label_path_out, "w") as f:
                for lbl in tile_labels:
                    f.write(f"{lbl[0]} {lbl[1]:.6f} {lbl[2]:.6f} {lbl[3]:.6f} {lbl[4]:.6f}\n")
        
        return tiles
    
    def _read_yolo_labels(self, label_path: str, img_w: int, img_h: int) -> list:
        """Read YOLO labels and convert from normalized to pixel coordinates."""
        labels = []
        if not os.path.exists(label_path):
            return labels
        
        with open(label_path, "r") as f:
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
        # Count non-white pixels
        content_pixels = np.sum(gray < 240)
        total_pixels = gray.shape[0] * gray.shape[1]
        content_ratio = content_pixels / total_pixels
        return content_ratio < self.min_content_ratio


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
```

---

## Step B.4: Preprocessing Utilities

Create `src/preprocessing/utils.py`:

```python
"""
Shared utility functions for preprocessing.
"""
import os
from pathlib import Path
from typing import Union


SUPPORTED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tiff", ".tif", ".bmp"}
SUPPORTED_PDF_EXTENSIONS = {".pdf"}


def get_input_files(input_path: str) -> list[str]:
    """
    Get list of processable files from a path.
    Handles both single files and directories.
    """
    path = Path(input_path)
    
    if path.is_file():
        if path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS | SUPPORTED_PDF_EXTENSIONS:
            return [str(path)]
        else:
            raise ValueError(f"Unsupported file type: {path.suffix}")
    
    elif path.is_dir():
        files = []
        for ext in SUPPORTED_IMAGE_EXTENSIONS | SUPPORTED_PDF_EXTENSIONS:
            files.extend([str(f) for f in path.glob(f"*{ext}")])
            files.extend([str(f) for f in path.glob(f"*{ext.upper()}")])
        return sorted(set(files))
    
    else:
        raise FileNotFoundError(f"Path not found: {input_path}")


def needs_tiling(image_path: str, threshold: int = 3000) -> bool:
    """Check if image is large enough to need tiling."""
    import cv2
    img = cv2.imread(image_path)
    h, w = img.shape[:2]
    return w > threshold or h > threshold
```

---

## Configuration Parameters Reference

| Parameter | Default | Description | When to Change |
|-----------|---------|-------------|----------------|
| `tile_size` | 640 | Tile dimensions in pixels | Increase to 1280 for large symbols |
| `overlap` | 0.2 | Overlap ratio between tiles | Increase to 0.3 if objects on tile edges are missed |
| `padding_color` | 255 (white) | Fill color for edge tiles | Use 0 for white-on-black drawings |
| `min_content_ratio` | 0.1 | Skip tiles below this content % | Lower to 0.05 for sparse drawings |
| `dpi` | 300 | PDF conversion resolution | Increase to 400-600 for tiny symbols |
| `clahe_clip_limit` | 2.0 | Contrast enhancement strength | Increase for very faded drawings |

---

## Deliverables Checklist

After completing Plan B, you should have:

- [ ] `src/preprocessing/pdf_converter.py` — converts PDF to PNG images
- [ ] `src/preprocessing/image_enhancer.py` — CLAHE, denoise, deskew
- [ ] `src/preprocessing/tiler.py` — slicing + label coordinate adjustment
- [ ] `src/preprocessing/utils.py` — shared utilities
- [ ] Can convert a PDF to images at 300 DPI
- [ ] Can enhance an image with CLAHE and denoising
- [ ] Can slice a 5000x3000 image into ~50 overlapping 640x640 tiles
- [ ] Tile labels are correctly remapped to tile-local coordinates

## Next Step

→ Proceed to **PLAN C** (Dataset Annotation & Labeling)
