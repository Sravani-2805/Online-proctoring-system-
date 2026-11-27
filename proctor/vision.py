"""Computer-vision engines: OpenCV face detection / verification and YOLOv8 object detection.

Heavy libraries are imported lazily so the rest of the project (rules, storage, reports,
tests) works without a GPU or even without ultralytics installed.
"""
import logging
from pathlib import Path

import numpy as np

from .rules import Analysis

log = logging.getLogger("proctor.vision")

YUNET = "face_detection_yunet_2023mar.onnx"
SFACE = "face_recognition_sface_2021dec.onnx"


class FaceEngine:
    """Face detection (YuNet) + verification (SFace), both shipped with OpenCV.

    If the ONNX models are missing it falls back to the Haar cascade bundled with OpenCV
    (detection only, identity verification disabled). Run `python main.py setup` to fetch them.
    """

    def __init__(self, cfg):
        import cv2
        self.cv2 = cv2
        self.cfg = cfg
        self.detector = None
        self.recognizer = None
        self.haar = None
        yunet, sface = Path(cfg.models_dir) / YUNET, Path(cfg.models_dir) / SFACE
        if yunet.exists():
            self.detector = cv2.FaceDetectorYN.create(str(yunet), "", (320, 320), cfg.face_score_thr, 0.3, 5000)
        else:
            log.warning("YuNet model not found, using Haar cascade (run `python main.py setup`)")
            self.haar = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
            if self.haar.empty():
                raise RuntimeError("No face detector available. Run: python main.py setup")
        if sface.exists():
            self.recognizer = cv2.FaceRecognizerSF.create(str(sface), "")
        else:
            log.warning("SFace model not found: identity verification disabled")

    @property
    def can_verify(self):
        return self.detector is not None and self.recognizer is not None

    def detect(self, frame):
        """Return list of face rows (YuNet format: x,y,w,h,5 landmarks,score) or (x,y,w,h) from Haar."""
        cv2 = self.cv2
        h, w = frame.shape[:2]
        if self.detector is not None:
            self.detector.setInputSize((w, h))
            _, faces = self.detector.detect(frame)
            return [] if faces is None else list(faces)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        found = self.haar.detectMultiScale(gray, 1.2, 5, minSize=(60, 60))
        return [np.array(f, dtype=np.float32) for f in found]

    def embed(self, frame, face_row):
        if self.recognizer is None or len(face_row) < 15:
            return None
        aligned = self.recognizer.alignCrop(frame, face_row)
        return self.recognizer.feature(aligned)

    def similarity(self, f1, f2):
        return float(self.recognizer.match(f1, f2, getattr(self.cv2, "FaceRecognizerSF_FR_COSINE", 0)))

    @staticmethod
    def largest(faces):
        return max(faces, key=lambda f: f[2] * f[3]) if faces else None


class ObjectEngine:
    """YOLOv8 object detector (people, phones, books, laptops...)."""

    def __init__(self, cfg):
        from ultralytics import YOLO  # lazy: heavy import
        self.cfg = cfg
        self.model = YOLO(cfg.yolo_weights)

    def detect(self, frame):
        res = self.model.predict(frame, conf=self.cfg.yolo_conf, verbose=False)[0]
        names = res.names
        out = []
        for b in res.boxes:
            out.append((names[int(b.cls[0])], float(b.conf[0]), tuple(int(v) for v in b.xyxy[0].tolist())))
        return out


class Analyzer:
    """Combines the face and object engines into one `Analysis` per frame."""

    def __init__(self, cfg, enrolled=None, faces=None, objects=None):
        self.cfg = cfg
        self.faces = faces if faces is not None else FaceEngine(cfg)
        self.objects = objects if objects is not None else ObjectEngine(cfg)
        self.enrolled = enrolled   # feature vector of the enrolled candidate, or None
        self.last_boxes = {"faces": [], "objects": []}

    def analyze(self, frame) -> Analysis:
        faces = self.faces.detect(frame)
        objs = self.objects.detect(frame)
        sim = None
        if self.enrolled is not None and self.faces.can_verify and faces:
            feat = self.faces.embed(frame, self.faces.largest(faces))
            if feat is not None:
                sim = self.faces.similarity(self.enrolled, feat)
        self.last_boxes = {"faces": faces, "objects": objs}
        return Analysis(faces=len(faces), similarity=sim, objects=objs)

    def draw(self, frame, status_text=""):
        cv2 = self.faces.cv2
        for f in self.last_boxes["faces"]:
            x, y, w, h = [int(v) for v in f[:4]]
            cv2.rectangle(frame, (x, y), (x + w, y + h), (80, 200, 120), 2)
        for label, conf, (x1, y1, x2, y2) in self.last_boxes["objects"]:
            cv2.rectangle(frame, (x1, y1), (x2, y2), (60, 120, 255), 2)
            cv2.putText(frame, f"{label} {conf:.2f}", (x1, max(y1 - 6, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (60, 120, 255), 1, cv2.LINE_AA)
        if status_text:
            cv2.putText(frame, status_text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        return frame
