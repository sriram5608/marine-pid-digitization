"""
Verify all dependencies are installed correctly.
Run: python scripts/verify_install.py
"""
import sys
import shutil


def check(name, import_cmd):
    try:
        exec(import_cmd)
        print(f"  OK  {name}")
        return True
    except Exception as e:
        print(f"  FAIL {name} -- {e}")
        return False


print("=" * 50)
print("DEPENDENCY VERIFICATION")
print("=" * 50)

results = []
results.append(check("ultralytics (YOLOv8)", "import ultralytics"))
results.append(check("OpenCV", "import cv2"))
results.append(check("PaddleOCR", "from paddleocr import PaddleOCR"))
results.append(check("pdf2image", "from pdf2image import convert_from_path"))
results.append(check("Pillow", "from PIL import Image"))
results.append(check("SAHI", "from sahi import AutoDetectionModel"))
results.append(check("NetworkX", "import networkx"))
results.append(check("SQLite3", "import sqlite3"))
results.append(check("FastAPI", "import fastapi"))
results.append(check("NumPy", "import numpy"))
results.append(check("scikit-image", "import skimage"))
results.append(check("Matplotlib", "import matplotlib"))
results.append(check("PyYAML", "import yaml"))
results.append(check("tqdm", "from tqdm import tqdm"))
results.append(check("neo4j", "import neo4j"))
results.append(check("pytest", "import pytest"))
results.append(check("httpx", "import httpx"))

print("=" * 50)
passed = sum(results)
total = len(results)
print(f"Result: {passed}/{total} passed")

if passed == total:
    print("ALL DEPENDENCIES OK -- Ready to proceed to Plan B!")
else:
    print("SOME DEPENDENCIES MISSING -- Fix errors above before continuing.")
    sys.exit(1)

# GPU status
print("\n--- GPU Status ---")
try:
    import torch
    if torch.cuda.is_available():
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  CUDA: {torch.version.cuda}")
    else:
        print("  No GPU. CPU mode (training slower, inference fine).")
except Exception:
    print("  Could not check GPU status.")

# System tools
print("\n--- System Tools ---")
if shutil.which("pdftoppm"):
    print("  OK  poppler-utils (pdftoppm)")
else:
    print("  FAIL poppler-utils NOT FOUND")
    print("       macOS:  brew install poppler")
    print("       Ubuntu: sudo apt-get install poppler-utils")
