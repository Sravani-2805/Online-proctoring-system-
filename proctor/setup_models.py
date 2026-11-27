"""Download the OpenCV face models and the YOLOv8 weights (needs internet once)."""
import urllib.request

from .config import Config
from .vision import SFACE, YUNET

BASE = "https://github.com/opencv/opencv_zoo/raw/main/models"
URLS = {
    YUNET: f"{BASE}/face_detection_yunet/{YUNET}",
    SFACE: f"{BASE}/face_recognition_sface/{SFACE}",
}


def download_models(cfg=None):
    cfg = (cfg or Config()).ensure_dirs()
    for name, url in URLS.items():
        dest = cfg.models_dir / name
        if dest.exists() and dest.stat().st_size > 0:
            print(f"[ok] {name} already present")
            continue
        print(f"[..] downloading {name}")
        urllib.request.urlretrieve(url, dest)
        print(f"[ok] saved {dest}")
    try:
        from ultralytics import YOLO
        YOLO(cfg.yolo_weights)  # triggers the weights download if missing
        print(f"[ok] YOLO weights ready: {cfg.yolo_weights}")
    except Exception as e:
        print(f"[!!] could not prepare YOLO weights: {e}")
