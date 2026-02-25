## STATUS
Current: NOT STARTED
Started: —
Completed: —

## Files Created by This Plan
(none yet)

## Task Checklist
- [ ] Step E.1: Set up PaddleOCR pipeline
- [ ] Step E.2: Run OCR on processed images
- [ ] Step E.3: Extract tag numbers and equipment names
- [ ] Step E.4: Associate text with nearest detected component
- [ ] Step E.5: Handle multi-line and rotated text
- [ ] Step E.6: Save OCR results to database
- [ ] Step E.7: Validate tag extraction accuracy

---

# PLAN E — OCR Text Extraction (PaddleOCR)

## Goal

Extract text labels from pipeline drawings (tag numbers like T-101, V-205, equipment names, line numbers) using PaddleOCR and associate each text label with its nearest detected component.

## Dependencies

- Plan A completed (PaddleOCR installed)
- Plan D completed (YOLOv8 model trained — needed for label-to-component matching)

## Files to Create

1. `src/ocr/text_extractor.py`
2. `src/ocr/label_matcher.py`
3. `src/ocr/tag_patterns.py`

---

## Step E.1: OCR Text Extractor

Create `src/ocr/text_extractor.py`:

```python
"""
PaddleOCR-based Text Extraction for Pipeline Drawings
======================================================
Extracts all text with bounding box positions from engineering drawings.
Handles rotated text, small text, and noisy scanned drawings.

Usage:
    from src.ocr.text_extractor import PipelineOCR
    ocr = PipelineOCR()
    texts = ocr.extract_text("drawing.png")
    # Returns: [{"text": "T-101", "confidence": 0.95, "bbox": [x1,y1,x2,y2], "center": [cx,cy]}, ...]
"""
from paddleocr import PaddleOCR
import numpy as np
from typing import Optional


class PipelineOCR:
    def __init__(
        self,
        lang: str = "en",
        use_gpu: bool = False,
        use_angle_cls: bool = True,
        det_db_thresh: float = 0.3,
        rec_batch_num: int = 6,
    ):
        """
        Initialize PaddleOCR engine.
        
        Args:
            lang: Language for recognition ('en' for English)
            use_gpu: Use GPU acceleration (requires paddlepaddle-gpu)
            use_angle_cls: Enable angle classification for rotated text
            det_db_thresh: Detection confidence threshold (lower = more text detected)
            rec_batch_num: Batch size for recognition (higher = faster but more memory)
        """
        self.ocr = PaddleOCR(
            use_angle_cls=use_angle_cls,
            lang=lang,
            show_log=False,
            use_gpu=use_gpu,
            det_db_thresh=det_db_thresh,
            rec_batch_num=rec_batch_num,
        )
    
    def extract_text(
        self,
        image_path: str,
        min_confidence: float = 0.5,
    ) -> list[dict]:
        """
        Extract all text with positions from an image.
        
        Args:
            image_path: Path to the image file
            min_confidence: Minimum OCR confidence to include a result
        
        Returns:
            List of dicts with keys: text, confidence, bbox, center, polygon
        """
        result = self.ocr.ocr(image_path, cls=True)
        
        if result is None or result[0] is None:
            return []
        
        texts = []
        for line in result[0]:
            # line[0] = polygon points [[x1,y1],[x2,y2],[x3,y3],[x4,y4]]
            # line[1] = (text_string, confidence)
            bbox_points = line[0]
            text = line[1][0]
            confidence = line[1][1]
            
            if confidence < min_confidence:
                continue
            
            # Convert polygon to axis-aligned bounding box
            x_min = min(p[0] for p in bbox_points)
            y_min = min(p[1] for p in bbox_points)
            x_max = max(p[0] for p in bbox_points)
            y_max = max(p[1] for p in bbox_points)
            
            texts.append({
                "text": text.strip(),
                "confidence": round(confidence, 4),
                "bbox": [x_min, y_min, x_max, y_max],
                "center": [(x_min + x_max) / 2, (y_min + y_max) / 2],
                "polygon": bbox_points,  # original 4-point polygon
                "width": x_max - x_min,
                "height": y_max - y_min,
            })
        
        return texts
    
    def extract_text_from_region(
        self,
        image_path: str,
        bbox: list[float],
        padding: int = 20,
    ) -> list[dict]:
        """
        Extract text from a specific region of an image.
        Useful for reading text near a specific detected component.
        
        Args:
            image_path: Path to the image
            bbox: Region [x_min, y_min, x_max, y_max]
            padding: Extra pixels around the region
        """
        import cv2
        img = cv2.imread(image_path)
        h, w = img.shape[:2]
        
        x1 = max(0, int(bbox[0]) - padding)
        y1 = max(0, int(bbox[1]) - padding)
        x2 = min(w, int(bbox[2]) + padding)
        y2 = min(h, int(bbox[3]) + padding)
        
        crop = img[y1:y2, x1:x2]
        
        # Save temp crop and OCR it
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
            cv2.imwrite(f.name, crop)
            texts = self.extract_text(f.name)
        
        # Adjust coordinates back to original image
        for t in texts:
            t["bbox"][0] += x1
            t["bbox"][1] += y1
            t["bbox"][2] += x1
            t["bbox"][3] += y1
            t["center"][0] += x1
            t["center"][1] += y1
        
        import os
        os.unlink(f.name)
        return texts
```

---

## Step E.2: Tag Pattern Recognition

Create `src/ocr/tag_patterns.py`:

```python
"""
Pipeline Tag Number Pattern Recognition
========================================
Identifies and classifies extracted text as tag numbers, line numbers,
equipment names, etc. based on industry-standard naming conventions.

Common patterns:
    T-101, T-102     = Tanks
    V-201, V-202     = Valves
    P-301, P-302     = Pumps
    E-401            = Heat Exchangers
    C-501            = Compressors
    FI-101, PI-201   = Instruments (Flow Indicator, Pressure Indicator)
    2"-AB-001        = Line numbers
"""
import re
from typing import Optional


# Tag number patterns mapped to component types
TAG_PATTERNS = {
    "tank": [
        r"T[-/]?\d{2,4}[A-Z]?",           # T-101, T101, T-101A
        r"TK[-/]?\d{2,4}",                 # TK-101
    ],
    "valve": [
        r"V[-/]?\d{2,4}[A-Z]?",           # V-201, V201
        r"(XV|CV|BV|GV)[-/]?\d{2,4}",     # XV-201 (control), BV (ball), GV (gate)
        r"PSV[-/]?\d{2,4}",               # PSV-101 (pressure safety valve)
    ],
    "pump": [
        r"P[-/]?\d{2,4}[A-Z]?",           # P-301, P-301A/B
    ],
    "heat_exchanger": [
        r"E[-/]?\d{2,4}[A-Z]?",           # E-401
        r"HX[-/]?\d{2,4}",                # HX-401
    ],
    "compressor": [
        r"C[-/]?\d{2,4}[A-Z]?",           # C-501
        r"K[-/]?\d{2,4}",                 # K-501 (alternative)
    ],
    "instrument": [
        r"(FI|FT|FC|FV)[-/]?\d{2,4}",     # Flow instruments
        r"(PI|PT|PC|PV)[-/]?\d{2,4}",     # Pressure instruments
        r"(TI|TT|TC|TV)[-/]?\d{2,4}",     # Temperature instruments
        r"(LI|LT|LC|LV)[-/]?\d{2,4}",     # Level instruments
        r"(AI|AT|AC|AV)[-/]?\d{2,4}",     # Analytical instruments
    ],
    "line_number": [
        r'\d{1,2}["\']-[A-Z]+-\d+',       # 2"-AB-001
        r"[A-Z]{2,4}-\d{3,5}",            # AB-001, PROC-12345
    ],
}


def classify_tag(text: str) -> Optional[dict]:
    """
    Classify a text string as a pipeline tag number.
    
    Args:
        text: OCR-extracted text string
    
    Returns:
        dict with 'type' and 'tag' if matched, None otherwise
    """
    text_clean = text.strip().upper()
    
    for component_type, patterns in TAG_PATTERNS.items():
        for pattern in patterns:
            match = re.search(pattern, text_clean)
            if match:
                return {
                    "type": component_type,
                    "tag": match.group(0),
                    "full_text": text_clean,
                }
    
    return None


def filter_tags(texts: list[dict]) -> list[dict]:
    """
    Filter OCR results to only include recognized tag numbers.
    Adds 'tag_info' field to matching text items.
    
    Args:
        texts: List of OCR result dicts from PipelineOCR.extract_text()
    
    Returns:
        Filtered list with only tag-matching texts, enriched with tag_info
    """
    tagged = []
    for t in texts:
        tag_info = classify_tag(t["text"])
        if tag_info:
            t["tag_info"] = tag_info
            tagged.append(t)
    return tagged
```

---

## Step E.3: Label-to-Component Matcher

Create `src/ocr/label_matcher.py`:

```python
"""
Label-to-Component Matcher
===========================
Associates OCR-extracted text labels with their nearest detected components
using spatial proximity (nearest center-to-center distance).

Usage:
    from src.ocr.label_matcher import LabelMatcher
    matcher = LabelMatcher(max_distance=150)
    assignments = matcher.match(texts, components)
"""
import numpy as np
from typing import Optional


class LabelMatcher:
    def __init__(self, max_distance: float = 150.0):
        """
        Args:
            max_distance: Maximum pixel distance between text center and 
                         component center to be considered a match.
                         Increase for drawings with labels far from components.
        """
        self.max_distance = max_distance
    
    def match(
        self,
        texts: list[dict],
        components: list[dict],
    ) -> list[dict]:
        """
        Match each text label to its nearest detected component.
        
        Args:
            texts: OCR results, each with 'center' key [x, y]
            components: Detection results, each with 'center' key [x, y] and 'id'
        
        Returns:
            List of assignment dicts: {
                'component_id': int,
                'component_class': str,
                'label_text': str,
                'label_confidence': float,
                'distance': float,
                'text_bbox': [x1,y1,x2,y2],
            }
        """
        if not texts or not components:
            return []
        
        # Build component center array for vectorized distance calculation
        comp_centers = np.array([c["center"] for c in components])
        
        assignments = []
        used_components = set()  # track assigned components for 1-to-1 matching
        
        # Sort texts by confidence (high confidence first gets priority)
        sorted_texts = sorted(texts, key=lambda t: t.get("confidence", 0), reverse=True)
        
        for text_item in sorted_texts:
            tc = np.array(text_item["center"])
            
            # Calculate distances to all components
            distances = np.linalg.norm(comp_centers - tc, axis=1)
            
            # Find nearest component that hasn't been assigned yet
            sorted_indices = np.argsort(distances)
            
            for idx in sorted_indices:
                dist = distances[idx]
                
                if dist > self.max_distance:
                    break  # all remaining are too far
                
                comp = components[idx]
                comp_id = comp.get("id", idx)
                
                if comp_id in used_components:
                    continue  # already assigned, try next nearest
                
                # Validate type compatibility if tag_info is available
                if "tag_info" in text_item:
                    tag_type = text_item["tag_info"]["type"]
                    comp_class = comp.get("class_name", "")
                    if not self._types_compatible(tag_type, comp_class):
                        continue  # type mismatch, try next
                
                assignments.append({
                    "component_id": comp_id,
                    "component_class": comp.get("class_name", "unknown"),
                    "label_text": text_item["text"],
                    "label_confidence": text_item.get("confidence", 0),
                    "distance": round(float(dist), 2),
                    "text_bbox": text_item["bbox"],
                })
                used_components.add(comp_id)
                break
        
        return assignments
    
    def _types_compatible(self, tag_type: str, comp_class: str) -> bool:
        """
        Check if a tag type is compatible with a component class.
        Uses loose matching — 'valve' tag matches gate_valve, ball_valve, etc.
        """
        compatibility = {
            "tank": ["tank", "vessel"],
            "valve": ["valve", "gate_valve", "ball_valve", "check_valve", 
                     "butterfly_valve", "control_valve", "relief_valve"],
            "pump": ["pump", "centrifugal_pump", "positive_displacement_pump"],
            "heat_exchanger": ["heat_exchanger"],
            "compressor": ["compressor"],
            "instrument": ["instrument", "flow_meter", "pressure_gauge",
                         "temperature_sensor", "level_indicator"],
        }
        
        allowed = compatibility.get(tag_type, [])
        if not allowed:
            return True  # unknown tag type, allow any match
        
        return comp_class.lower() in allowed


def match_labels_to_components(
    texts: list[dict],
    components: list[dict],
    max_distance: float = 150.0,
) -> list[dict]:
    """
    Convenience function for one-shot label matching.
    """
    matcher = LabelMatcher(max_distance=max_distance)
    return matcher.match(texts, components)
```

---

## Deliverables Checklist

After completing Plan E:

- [ ] `src/ocr/text_extractor.py` — PaddleOCR wrapper for pipeline drawings
- [ ] `src/ocr/tag_patterns.py` — tag number classification (T-101, V-205, etc.)
- [ ] `src/ocr/label_matcher.py` — spatial matching of labels to components
- [ ] Can extract text from a pipeline drawing image
- [ ] Can classify extracted text as tank tag, valve tag, instrument tag, etc.
- [ ] Can match text labels to their nearest detected components
- [ ] Type compatibility check prevents mismatches (tank tag → pump component)

## Next Step

→ Proceed to **PLAN F** (Connection Detection & Graph Building)
