"""
Shared utility functions for preprocessing.
"""
from pathlib import Path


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
        raise ValueError(f"Unsupported file type: {path.suffix}")

    elif path.is_dir():
        files = []
        for ext in SUPPORTED_IMAGE_EXTENSIONS | SUPPORTED_PDF_EXTENSIONS:
            files.extend(str(f) for f in path.glob(f"*{ext}"))
            files.extend(str(f) for f in path.glob(f"*{ext.upper()}"))
        return sorted(set(files))

    raise FileNotFoundError(f"Path not found: {input_path}")


def needs_tiling(image_path: str, threshold: int = 3000) -> bool:
    """Check if image is large enough to need tiling."""
    import cv2
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")
    h, w = img.shape[:2]
    return w > threshold or h > threshold
