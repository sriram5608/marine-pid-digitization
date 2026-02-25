"""
train_yolo.py
-------------
Fine-tunes YOLOv8 on labeled P&ID tiles.

Prerequisites:
    pip install ultralytics

Usage:
    python scripts/train_yolo.py
    python scripts/train_yolo.py --model yolov8s.pt --epochs 150 --imgsz 1280
"""

import argparse
from pathlib import Path


# ── Configuration ──────────────────────────────────────────────────────────────
DEFAULT_MODEL  = "yolov8n.pt"   # yolov8n (nano) = fastest; use yolov8s/m for better accuracy
DEFAULT_EPOCHS = 100
DEFAULT_IMGSZ  = 1280           # 1280 recommended for small symbols; use 640 if GPU is limited
DEFAULT_BATCH  = 8              # Reduce if you get CUDA out-of-memory errors
PROJECT_DIR    = "models"
RUN_NAME       = "pid_detector_v1"
# ───────────────────────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(description="Train YOLOv8 on P&ID tiles.")
    parser.add_argument("--model",  default=DEFAULT_MODEL,  help="Base model weights (e.g. yolov8n.pt)")
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--imgsz",  type=int, default=DEFAULT_IMGSZ)
    parser.add_argument("--batch",  type=int, default=DEFAULT_BATCH)
    args = parser.parse_args()

    # Import here so the script can be opened/read without ultralytics installed
    try:
        from ultralytics import YOLO
    except ImportError:
        print("ultralytics not installed. Run: pip install ultralytics")
        return

    project_root = Path(__file__).parent.parent
    data_yaml    = project_root / "config" / "data.yaml"

    if not data_yaml.exists():
        print(f"data.yaml not found at {data_yaml}. Check config/data.yaml.")
        return

    print(f"Loading base model: {args.model}")
    model = YOLO(args.model)

    print(f"Starting training — {args.epochs} epochs @ {args.imgsz}px")
    model.train(
        data    = str(data_yaml),
        epochs  = args.epochs,
        imgsz   = args.imgsz,
        batch   = args.batch,
        project = str(project_root / PROJECT_DIR),
        name    = RUN_NAME,
        exist_ok= True,
    )

    # Export best weights to models/weights/
    weights_src = project_root / PROJECT_DIR / RUN_NAME / "weights" / "best.pt"
    weights_dst = project_root / "models" / "weights" / "pid_detector_best.pt"
    weights_dst.parent.mkdir(parents=True, exist_ok=True)

    if weights_src.exists():
        import shutil
        shutil.copy(weights_src, weights_dst)
        print(f"\nBest weights saved → {weights_dst}")

    print("\nTraining complete. Run ocr_extract.py next.")


if __name__ == "__main__":
    main()
