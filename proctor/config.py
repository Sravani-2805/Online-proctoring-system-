"""Central configuration. Everything can be overridden with environment variables."""
import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _env(name, default):
    return os.environ.get(name, default)


@dataclass
class Config:
    # ---- paths ----
    data_dir: Path = field(default_factory=lambda: Path(_env("PROCTOR_DATA", ROOT / "data")))
    models_dir: Path = field(default_factory=lambda: Path(_env("PROCTOR_MODELS", ROOT / "models")))

    # ---- Ollama (local LLM, no API key needed) ----
    ollama_url: str = _env("OLLAMA_URL", "http://localhost:11434")
    ollama_model: str = _env("OLLAMA_MODEL", "llama3.2")
    ollama_timeout: int = int(_env("OLLAMA_TIMEOUT", "120"))

    # ---- vision models ----
    yolo_weights: str = _env("YOLO_WEIGHTS", "yolov8n.pt")
    yolo_conf: float = float(_env("YOLO_CONF", "0.45"))
    face_score_thr: float = 0.8          # YuNet detection confidence
    face_match_thr: float = 0.363        # SFace cosine threshold (OpenCV docs)

    # ---- analysis cadence ----
    analyze_every_sec: float = 0.5       # run models twice per second

    # ---- rules: how long a condition must persist before it is logged (seconds) ----
    hold_seconds: dict = field(default_factory=lambda: {
        "NO_FACE": 4.0,
        "MULTIPLE_FACES": 2.0,
        "IDENTITY_MISMATCH": 3.0,
        "PHONE_DETECTED": 1.5,
        "PROHIBITED_OBJECT": 2.0,
        "EXTRA_PERSON": 2.0,
    })
    cooldown_seconds: float = 20.0       # min gap between two events of the same kind

    # ---- severity weights used for the risk score ----
    severity: dict = field(default_factory=lambda: {
        "NO_FACE": 2,
        "MULTIPLE_FACES": 4,
        "IDENTITY_MISMATCH": 5,
        "PHONE_DETECTED": 5,
        "PROHIBITED_OBJECT": 3,
        "EXTRA_PERSON": 4,
    })

    prohibited_objects: tuple = ("book", "laptop", "remote", "keyboard", "tv")
    phone_labels: tuple = ("cell phone",)

    @property
    def db_path(self):
        return self.data_dir / "proctor.db"

    @property
    def snapshots_dir(self):
        return self.data_dir / "snapshots"

    @property
    def enroll_dir(self):
        return self.data_dir / "enrollments"

    @property
    def reports_dir(self):
        return self.data_dir / "reports"

    def ensure_dirs(self):
        for p in (self.data_dir, self.models_dir, self.snapshots_dir, self.enroll_dir, self.reports_dir):
            p.mkdir(parents=True, exist_ok=True)
        return self
