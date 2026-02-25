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
            "is_large": w > 3000 or h > 3000,
        }
