## STATUS
Current: NOT STARTED
Started: —
Completed: —

## Files Created by This Plan
(none yet)

## Task Checklist
- [ ] Step D.1: Configure training hyperparameters
- [ ] Step D.2: Load pretrained YOLOv8 COCO weights
- [ ] Step D.3: Fine-tune on annotated dataset
- [ ] Step D.4: Monitor training metrics (mAP, loss)
- [ ] Step D.5: Evaluate on validation set
- [ ] Step D.6: Save best weights to models/weights/
- [ ] Step D.7: Export model for inference

---

# PLAN D — YOLOv8 Model Training

## Goal

Train a YOLOv8 model on the annotated pipeline drawing dataset to detect components (valves, pumps, tanks, instruments, etc.) with high accuracy. Use transfer learning from pretrained COCO weights.

## Dependencies

- Plan C completed (annotated + split dataset ready at `data/splits/`)
- `configs/dataset.yaml` correctly configured

## Files to Create

1. `src/training/train.py`
2. `src/training/validate.py`
3. `src/training/export_model.py`
4. `configs/training_config.yaml`

---

## Step D.1: Training Configuration

Create `configs/training_config.yaml`:

```yaml
# YOLOv8 Training Configuration for Pipeline Drawings

# Model selection guide:
#   yolov8n.pt = nano    (3.2M params)  — fastest, least accurate, for prototyping
#   yolov8s.pt = small   (11.2M params) — good balance, RECOMMENDED starting point
#   yolov8m.pt = medium  (25.9M params) — better accuracy, needs more data
#   yolov8l.pt = large   (43.7M params) — high accuracy, needs GPU + large dataset
#   yolov8x.pt = xlarge  (68.2M params) — maximum accuracy, very slow

model:
  base_weights: "yolov8s.pt"    # start with small model
  
training:
  data_yaml: "configs/dataset.yaml"
  epochs: 150
  imgsz: 640                    # must match tile_size from Plan B
  batch: 16                     # reduce to 8 if GPU runs out of memory
  patience: 30                  # early stopping after 30 epochs without improvement
  project: "models"
  name: "pipeline_v1"
  save: true
  save_period: 10               # save checkpoint every 10 epochs
  device: ""                    # empty = auto (GPU if available, else CPU)
  workers: 8                    # data loading workers

# Augmentation settings optimized for B&W engineering drawings
augmentation:
  augment: true
  mosaic: 1.0                   # mosaic augmentation — very effective
  mixup: 0.1                    # slight mixup for regularization
  degrees: 15.0                 # rotation — symbols appear at various angles
  translate: 0.1                # small translation
  scale: 0.5                    # scale variation
  flipud: 0.5                   # vertical flip
  fliplr: 0.5                   # horizontal flip
  hsv_h: 0.0                   # NO hue shift — drawings are B&W
  hsv_s: 0.0                   # NO saturation shift — drawings are B&W
  hsv_v: 0.2                   # slight brightness variation only
  erasing: 0.1                 # random erasing for robustness

# Hyperparameters (advanced — usually don't need to change)
optimizer:
  lr0: 0.01                    # initial learning rate
  lrf: 0.01                    # final learning rate (lr0 * lrf)
  momentum: 0.937
  weight_decay: 0.0005
  warmup_epochs: 3.0
  warmup_momentum: 0.8
```

---

## Step D.2: Training Script

Create `src/training/train.py`:

```python
"""
YOLOv8 Training Script for Pipeline Component Detection
========================================================
Uses transfer learning from pretrained COCO weights.

Usage:
    # Default training with configs/training_config.yaml
    python src/training/train.py

    # Custom parameters
    python src/training/train.py --model yolov8m.pt --epochs 200 --batch 8

    # Resume interrupted training
    python src/training/train.py --resume models/pipeline_v1/weights/last.pt
"""
import argparse
import yaml
import os
import sys

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from ultralytics import YOLO


def load_config(config_path: str = "configs/training_config.yaml") -> dict:
    """Load training configuration from YAML file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def train_model(
    data_yaml: str = "configs/dataset.yaml",
    model_size: str = "yolov8s.pt",
    epochs: int = 150,
    imgsz: int = 640,
    batch: int = 16,
    project: str = "models",
    name: str = "pipeline_v1",
    patience: int = 30,
    device: str = "",
    resume: str = None,
):
    """
    Train YOLOv8 model for pipeline component detection.
    
    Args:
        data_yaml: Path to dataset.yaml
        model_size: Pretrained model to start from
        epochs: Maximum training epochs
        imgsz: Input image size (should match tile_size)
        batch: Batch size (reduce if OOM)
        project: Output directory for training runs
        name: Run name
        patience: Early stopping patience (epochs)
        device: Device to train on ("" = auto, "0" = GPU 0, "cpu" = CPU)
        resume: Path to checkpoint to resume training from
    
    Returns:
        Training results object
    """
    if resume:
        # Resume from checkpoint
        model = YOLO(resume)
        results = model.train(resume=True)
    else:
        # Fresh training with transfer learning
        model = YOLO(model_size)
        results = model.train(
            data=data_yaml,
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            project=project,
            name=name,
            patience=patience,
            device=device,
            save=True,
            save_period=10,
            
            # Augmentation optimized for B&W drawings
            augment=True,
            mosaic=1.0,
            mixup=0.1,
            degrees=15.0,
            translate=0.1,
            scale=0.5,
            flipud=0.5,
            fliplr=0.5,
            hsv_h=0.0,       # No hue shift for B&W
            hsv_s=0.0,       # No saturation shift for B&W
            hsv_v=0.2,       # Slight brightness variation
            erasing=0.1,
            
            # Optimizer
            lr0=0.01,
            lrf=0.01,
            momentum=0.937,
            weight_decay=0.0005,
            warmup_epochs=3.0,
            
            # Output
            plots=True,       # Generate training plots
            verbose=True,
        )
    
    # Print final results
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)
    print(f"Best model saved at: {project}/{name}/weights/best.pt")
    print(f"Last model saved at: {project}/{name}/weights/last.pt")
    print(f"Training plots at:   {project}/{name}/")
    
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train YOLOv8 for pipeline detection")
    parser.add_argument("--data", default="configs/dataset.yaml", help="Dataset YAML")
    parser.add_argument("--model", default="yolov8s.pt", help="Base model")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--project", default="models")
    parser.add_argument("--name", default="pipeline_v1")
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--device", default="")
    parser.add_argument("--resume", default=None, help="Path to checkpoint to resume")
    args = parser.parse_args()
    
    train_model(
        data_yaml=args.data,
        model_size=args.model,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project=args.project,
        name=args.name,
        patience=args.patience,
        device=args.device,
        resume=args.resume,
    )
```

---

## Step D.3: Validation Script

Create `src/training/validate.py`:

```python
"""
Model Validation & Evaluation
==============================
Run validation on the trained model and print detailed metrics.

Usage:
    python src/training/validate.py
    python src/training/validate.py --model models/pipeline_v1/weights/best.pt
"""
import argparse
from ultralytics import YOLO


def validate_model(
    model_path: str = "models/pipeline_v1/weights/best.pt",
    data_yaml: str = "configs/dataset.yaml",
    imgsz: int = 640,
    conf: float = 0.25,
    iou: float = 0.45,
):
    """Validate model and print metrics."""
    model = YOLO(model_path)
    metrics = model.val(
        data=data_yaml,
        imgsz=imgsz,
        conf=conf,
        iou=iou,
        plots=True,
        save_json=True,
    )
    
    print("\n" + "=" * 60)
    print("VALIDATION RESULTS")
    print("=" * 60)
    print(f"mAP50:      {metrics.box.map50:.4f}")
    print(f"mAP50-95:   {metrics.box.map:.4f}")
    print(f"Precision:  {metrics.box.mp:.4f}")
    print(f"Recall:     {metrics.box.mr:.4f}")
    
    print("\nPer-class AP50:")
    for i, name in enumerate(model.names.values()):
        if i < len(metrics.box.ap50):
            print(f"  {name:25s} {metrics.box.ap50[i]:.4f}")
    
    # Quality assessment
    print("\n" + "-" * 40)
    map50 = metrics.box.map50
    if map50 >= 0.85:
        print("✓ EXCELLENT — Model is production-ready")
    elif map50 >= 0.70:
        print("✓ GOOD — Model is usable, consider more training data for weak classes")
    elif map50 >= 0.50:
        print("△ FAIR — Model needs more data or tuning")
    else:
        print("✗ POOR — Significantly more data or different approach needed")
    
    return metrics


def test_on_images(
    model_path: str,
    image_dir: str,
    output_dir: str = "outputs/test_results",
    conf: float = 0.3,
):
    """Run inference on test images and save annotated results."""
    model = YOLO(model_path)
    results = model.predict(
        source=image_dir,
        conf=conf,
        save=True,
        save_txt=True,
        project=output_dir,
        name="predictions",
    )
    print(f"Results saved to: {output_dir}/predictions/")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models/pipeline_v1/weights/best.pt")
    parser.add_argument("--data", default="configs/dataset.yaml")
    parser.add_argument("--test-images", default=None, help="Optional test image directory")
    args = parser.parse_args()
    
    validate_model(args.model, args.data)
    
    if args.test_images:
        test_on_images(args.model, args.test_images)
```

---

## Step D.4: Model Export Script

Create `src/training/export_model.py`:

```python
"""
Export trained model to optimized formats for deployment.

Usage:
    python src/training/export_model.py --format onnx
"""
import argparse
from ultralytics import YOLO


EXPORT_FORMATS = {
    "onnx": {"description": "Open Neural Network Exchange — best for CPU deployment"},
    "torchscript": {"description": "PyTorch TorchScript — for PyTorch ecosystem"},
    "openvino": {"description": "Intel OpenVINO — optimized for Intel CPUs"},
    "tflite": {"description": "TensorFlow Lite — for mobile/edge devices"},
    "engine": {"description": "TensorRT — fastest on NVIDIA GPUs (needs TensorRT installed)"},
}


def export_model(
    model_path: str = "models/pipeline_v1/weights/best.pt",
    format: str = "onnx",
    imgsz: int = 640,
):
    """Export model to deployment format."""
    if format not in EXPORT_FORMATS:
        print(f"Unknown format: {format}")
        print(f"Available: {list(EXPORT_FORMATS.keys())}")
        return
    
    model = YOLO(model_path)
    exported_path = model.export(format=format, imgsz=imgsz)
    
    print(f"\nModel exported to: {exported_path}")
    print(f"Format: {format} — {EXPORT_FORMATS[format]['description']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models/pipeline_v1/weights/best.pt")
    parser.add_argument("--format", default="onnx", choices=list(EXPORT_FORMATS.keys()))
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()
    
    export_model(args.model, args.format, args.imgsz)
```

---

## Training Parameter Guide

| Scenario | model | epochs | batch | imgsz | Notes |
|----------|-------|--------|-------|-------|-------|
| Quick prototype (<100 images) | yolov8n.pt | 200 | 8 | 640 | Fast but lower accuracy |
| Standard training (100-500 images) | yolov8s.pt | 150 | 16 | 640 | **Recommended start** |
| Better accuracy (500-2000 images) | yolov8m.pt | 100 | 16 | 640 | Needs GPU |
| Large symbols only | yolov8s.pt | 150 | 16 | 640 | Standard settings work |
| Tiny symbols (instruments) | yolov8s.pt | 200 | 8 | 1280 | Use larger imgsz |
| Maximum accuracy (2000+ images) | yolov8l.pt | 100 | 8 | 1280 | Needs good GPU |

### Troubleshooting

| Problem | Solution |
|---------|----------|
| GPU out of memory | Reduce batch size: `--batch 8` or `--batch 4` |
| Training too slow on CPU | Use `yolov8n.pt` and `--imgsz 480` |
| Low mAP after training | Add more annotations, check label quality |
| One class has very low AP | That class needs more training examples |
| Model overfits (train good, val bad) | Add more data, increase augmentation, use smaller model |

---

## Deliverables Checklist

After completing Plan D:

- [ ] `src/training/train.py` — training script
- [ ] `src/training/validate.py` — validation and testing
- [ ] `src/training/export_model.py` — model export
- [ ] `configs/training_config.yaml` — training configuration
- [ ] Model trained: `models/pipeline_v1/weights/best.pt` exists
- [ ] mAP50 > 0.50 (minimum viable), ideally > 0.70
- [ ] Training plots reviewed (loss curves, confusion matrix)
- [ ] Model exported to ONNX: `models/pipeline_v1/weights/best.onnx`

## Next Step

→ Proceed to **PLAN E** (OCR Text Extraction)
