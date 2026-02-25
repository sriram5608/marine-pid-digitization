## STATUS
Current: NOT STARTED
Started: —
Completed: —

## Files Created by This Plan
(none yet)

## Task Checklist
- [ ] Step I.1: Design orchestrator interface (CLI args)
- [ ] Step I.2: Implement single-file processing flow
- [ ] Step I.3: Implement batch processing
- [ ] Step I.4: Add dedup check (skip already-analyzed drawings)
- [ ] Step I.5: Add progress reporting / logging
- [ ] Step I.6: Error handling and partial failure recovery
- [ ] Step I.7: End-to-end test with sample PDF

---

# PLAN I — Complete Processing Pipeline (Orchestrator)

## Goal

Create a single entry-point script that orchestrates the entire pipeline: PDF input → detection → OCR → connections → patterns → database storage. Supports single file and batch processing. Skips already-analyzed drawings.

## Dependencies

- ALL previous plans (A through H) completed

## Files to Create

1. `src/pipeline.py` — main orchestrator

---

## Step I.1: Main Pipeline Orchestrator

Create `src/pipeline.py`:

```python
"""
MAIN PIPELINE ORCHESTRATOR
===========================
Single entry point for the entire pipeline detection system.

Usage:
    # Analyze a single file
    python src/pipeline.py --input drawing.pdf --project RefineryA

    # Analyze a directory of files
    python src/pipeline.py --input ./drawings/ --project RefineryA --batch

    # Force re-analysis of already processed files
    python src/pipeline.py --input drawing.pdf --project RefineryA --force

    # Use custom config
    python src/pipeline.py --input drawing.pdf --project RefineryA --config configs/custom.yaml

Pipeline Steps:
    1. Check if drawing already analyzed (skip if yes, unless --force)
    2. Convert PDF to images (if input is PDF)
    3. Enhance image quality (CLAHE, denoise)
    4. Run YOLOv8 detection (with SAHI tiling for large images)
    5. Run PaddleOCR text extraction
    6. Classify extracted text as tags (T-101, V-205, etc.)
    7. Match OCR labels to detected components
    8. Detect pipe line connections (Hough lines)
    9. Build component graph (NetworkX)
    10. Match known pipeline patterns
    11. Store everything in SQLite database
    12. Print summary report
"""
import argparse
import os
import sys
import yaml
import json
import time
from pathlib import Path
from typing import Optional
from datetime import datetime

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from ultralytics import YOLO
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction

from src.preprocessing.pdf_converter import convert_pdf_to_images, is_pdf, get_pdf_page_count
from src.preprocessing.image_enhancer import ImageEnhancer
from src.preprocessing.utils import get_input_files, needs_tiling
from src.ocr.text_extractor import PipelineOCR
from src.ocr.tag_patterns import classify_tag, filter_tags
from src.ocr.label_matcher import LabelMatcher
from src.connections.line_detector import LineDetector
from src.connections.graph_builder import PipelineGraph
from src.patterns.matcher import PatternMatcher
from src.database.db_manager import DatabaseManager


class PipelineProcessor:
    """Main orchestrator for the pipeline detection system."""

    def __init__(self, config_path: str = "configs/pipeline_config.yaml"):
        """
        Initialize all modules from configuration.
        
        Args:
            config_path: Path to master configuration YAML
        """
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)

        # Initialize modules
        self.db = DatabaseManager(self.config["paths"]["database"])
        self.db.init_db()

        self.enhancer = ImageEnhancer(
            clahe_clip_limit=self.config["preprocessing"]["clahe_clip_limit"],
        )

        self.model_path = self.config["detection"]["model_path"]
        self.yolo_model = YOLO(self.model_path)

        self.ocr = PipelineOCR(
            lang=self.config["ocr"]["language"],
            use_gpu=self.config["ocr"]["use_gpu"],
        )

        self.label_matcher = LabelMatcher(
            max_distance=self.config["ocr"]["label_max_distance"],
        )

        self.line_detector = LineDetector(
            canny_low=self.config["connections"]["canny_threshold_low"],
            canny_high=self.config["connections"]["canny_threshold_high"],
            hough_threshold=self.config["connections"]["hough_threshold"],
            min_line_length=self.config["connections"]["min_line_length"],
            max_line_gap=self.config["connections"]["max_line_gap"],
            component_proximity=self.config["connections"]["component_proximity"],
        )

        self.pattern_matcher = PatternMatcher(
            patterns_path=self.config["patterns"]["config_path"],
            hierarchy_path=self.config["patterns"]["class_hierarchy_path"],
        )

        self.use_sahi = self.config["detection"]["use_sahi"]
        self.conf_threshold = self.config["detection"]["confidence_threshold"]

    def process_single(
        self, input_path: str, project_name: str,
        force: bool = False,
    ) -> dict:
        """
        Process a single drawing file (PDF or image).
        
        Args:
            input_path: Path to PDF or image file
            project_name: Project to associate results with
            force: If True, re-analyze even if already processed
        
        Returns:
            Summary dict with counts and status
        """
        filename = os.path.basename(input_path)
        start_time = time.time()

        # Step 0: Check if already analyzed
        if not force and self.db.is_already_analyzed(filename):
            print(f"  SKIP: {filename} (already analyzed)")
            return {"status": "skipped", "filename": filename}

        print(f"  Processing: {filename}")
        project_id = self.db.create_project(project_name)

        try:
            # Step 1: Convert PDF to images if needed
            if is_pdf(input_path):
                image_paths = convert_pdf_to_images(
                    input_path,
                    self.config["paths"]["processed_data"],
                    dpi=self.config["preprocessing"]["pdf_dpi"],
                )
            else:
                image_paths = [input_path]

            all_results = []
            for page_num, image_path in enumerate(image_paths, 1):
                result = self._process_image(
                    image_path, project_id, filename, page_num
                )
                all_results.append(result)

            elapsed = time.time() - start_time
            total_components = sum(r.get("component_count", 0) for r in all_results)
            total_connections = sum(r.get("connection_count", 0) for r in all_results)
            total_patterns = sum(r.get("pattern_count", 0) for r in all_results)

            print(f"    ✓ Done: {total_components} components, "
                  f"{total_connections} connections, "
                  f"{total_patterns} patterns ({elapsed:.1f}s)")

            return {
                "status": "completed",
                "filename": filename,
                "pages": len(image_paths),
                "components": total_components,
                "connections": total_connections,
                "patterns": total_patterns,
                "elapsed_seconds": round(elapsed, 1),
            }

        except Exception as e:
            print(f"    ✗ FAILED: {e}")
            return {"status": "failed", "filename": filename, "error": str(e)}

    def _process_image(
        self, image_path: str, project_id: int,
        filename: str, page_number: int,
    ) -> dict:
        """Process a single image through all pipeline stages."""

        # Step 2: Enhance image
        enhanced_dir = self.config["paths"]["processed_data"]
        os.makedirs(enhanced_dir, exist_ok=True)
        enhanced_path = os.path.join(
            enhanced_dir, f"enhanced_{Path(image_path).name}"
        )
        self.enhancer.enhance(image_path, enhanced_path)

        # Get image dimensions
        import cv2
        img = cv2.imread(enhanced_path)
        img_h, img_w = img.shape[:2]

        # Store drawing record
        drawing_id = self.db.store_drawing(
            project_id=project_id,
            filename=filename,
            page_number=page_number,
            image_width=img_w,
            image_height=img_h,
            image_path=enhanced_path,
            model_version=self.model_path,
        )

        # Step 3: Detect components
        components = self._detect_components(enhanced_path)

        # Add IDs to components
        for i, comp in enumerate(components):
            comp["id"] = i

        # Step 4: Extract text via OCR
        texts = self.ocr.extract_text(enhanced_path)
        tagged_texts = filter_tags(texts)

        # Step 5: Match labels to components
        label_assignments = self.label_matcher.match(tagged_texts, components)
        for assignment in label_assignments:
            comp_id = assignment["component_id"]
            components[comp_id]["tag_label"] = assignment["label_text"]

        # Step 6: Store components and get database IDs
        db_comp_ids = self.db.store_components(drawing_id, components)

        # Map local IDs to database IDs
        id_map = {i: db_id for i, db_id in enumerate(db_comp_ids)}

        # Step 7: Detect connections
        connections = self.line_detector.find_connections(enhanced_path, components)

        # Remap connection IDs to database IDs
        for conn in connections:
            conn["source_id"] = id_map.get(conn["source_id"], conn["source_id"])
            conn["target_id"] = id_map.get(conn["target_id"], conn["target_id"])

        self.db.store_connections(drawing_id, connections)

        # Step 8: Build graph
        graph = PipelineGraph()
        for comp in components:
            db_id = id_map[comp["id"]]
            graph.add_component(
                db_id, comp["class_name"],
                label=comp.get("tag_label", ""),
                bbox=comp.get("bbox"),
                confidence=comp.get("confidence", 0),
            )
        for conn in connections:
            graph.add_connection(conn["source_id"], conn["target_id"])

        # Save graph JSON
        graph_dir = os.path.join(self.config["paths"]["outputs"], "graphs")
        os.makedirs(graph_dir, exist_ok=True)
        graph.export_json(os.path.join(
            graph_dir, f"graph_{drawing_id}.json"
        ))

        # Step 9: Match patterns
        pattern_matches = self.pattern_matcher.find_patterns(graph)
        for match in pattern_matches:
            pattern_id = self.db.create_pattern(
                match["pattern_name"],
                match["pattern_description"],
                match["component_types"],
            )
            self.db.store_pattern_instance(
                pattern_id, drawing_id,
                match["component_ids"],
                match["confidence"],
            )

        # Step 10: Store text labels
        text_label_records = []
        for t in texts:
            tag_info = classify_tag(t["text"])
            record = {
                "text": t["text"],
                "confidence": t["confidence"],
                "x_min": t["bbox"][0],
                "y_min": t["bbox"][1],
                "x_max": t["bbox"][2],
                "y_max": t["bbox"][3],
                "is_tag": tag_info is not None,
                "tag_type": tag_info["type"] if tag_info else None,
            }
            text_label_records.append(record)
        self.db.store_text_labels(drawing_id, text_label_records)

        # Update drawing status
        self.db.update_drawing_status(
            drawing_id, "completed",
            component_count=len(components),
            connection_count=len(connections),
        )

        return {
            "drawing_id": drawing_id,
            "component_count": len(components),
            "connection_count": len(connections),
            "pattern_count": len(pattern_matches),
            "text_count": len(texts),
        }

    def _detect_components(self, image_path: str) -> list[dict]:
        """Run YOLOv8 detection, using SAHI for large images."""
        if self.use_sahi and needs_tiling(image_path):
            sahi_model = AutoDetectionModel.from_pretrained(
                model_type="yolov8",
                model_path=self.model_path,
                confidence_threshold=self.conf_threshold,
                device=self.config["detection"].get("device", ""),
            )
            result = get_sliced_prediction(
                image_path,
                detection_model=sahi_model,
                slice_height=self.config["detection"]["sahi_slice_size"],
                slice_width=self.config["detection"]["sahi_slice_size"],
                overlap_height_ratio=self.config["detection"]["sahi_overlap_ratio"],
                overlap_width_ratio=self.config["detection"]["sahi_overlap_ratio"],
            )
            components = []
            for pred in result.object_prediction_list:
                bbox = pred.bbox.to_xyxy()
                components.append({
                    "class_name": pred.category.name,
                    "class_id": pred.category.id,
                    "confidence": pred.score.value,
                    "bbox": [bbox[0], bbox[1], bbox[2], bbox[3]],
                    "center": [(bbox[0]+bbox[2])/2, (bbox[1]+bbox[3])/2],
                })
            return components
        else:
            results = self.yolo_model(image_path, conf=self.conf_threshold)
            components = []
            for box in results[0].boxes:
                bbox = box.xyxy[0].tolist()
                components.append({
                    "class_name": self.yolo_model.names[int(box.cls[0])],
                    "class_id": int(box.cls[0]),
                    "confidence": float(box.conf[0]),
                    "bbox": bbox,
                    "center": [(bbox[0]+bbox[2])/2, (bbox[1]+bbox[3])/2],
                })
            return components

    def process_batch(
        self, input_dir: str, project_name: str, force: bool = False,
    ) -> dict:
        """Process all drawings in a directory."""
        files = get_input_files(input_dir)
        print(f"Found {len(files)} files to process")

        results = {"processed": 0, "skipped": 0, "failed": 0}
        for f in files:
            r = self.process_single(f, project_name, force=force)
            results[r["status"]] = results.get(r["status"], 0) + 1

        print(f"\nBatch complete: {results}")
        return results


def main():
    parser = argparse.ArgumentParser(
        description="Pipeline Drawing Identification System"
    )
    parser.add_argument("--input", required=True,
                       help="Path to PDF/image file or directory")
    parser.add_argument("--project", required=True,
                       help="Project name to group results under")
    parser.add_argument("--config", default="configs/pipeline_config.yaml",
                       help="Path to configuration file")
    parser.add_argument("--force", action="store_true",
                       help="Force re-analysis of already processed drawings")
    parser.add_argument("--batch", action="store_true",
                       help="Process all files in the input directory")
    args = parser.parse_args()

    processor = PipelineProcessor(config_path=args.config)

    if args.batch or os.path.isdir(args.input):
        processor.process_batch(args.input, args.project, force=args.force)
    else:
        processor.process_single(args.input, args.project, force=args.force)


if __name__ == "__main__":
    main()
```

---

## Deliverables Checklist

After completing Plan I:

- [ ] `src/pipeline.py` — complete orchestrator
- [ ] Single command processes PDF → database
- [ ] Batch mode processes entire directories
- [ ] Skip logic works (already analyzed drawings are skipped)
- [ ] `--force` flag overrides skip logic
- [ ] All 10 pipeline stages execute in order
- [ ] Graph JSON exported to `outputs/graphs/`
- [ ] Summary printed after each file

## Next Step

→ Proceed to **PLAN J** (API Interface)
