"""Pure-Python rule engine: turns per-frame analysis into timestamped violation events.

A condition must stay true for `hold_seconds[kind]` before an event is logged, and the same
kind of event is not repeated within `cooldown_seconds`. This keeps the log clean (no spam
from one-frame glitches) and makes the logic easy to unit-test without any camera or model.
"""
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class Analysis:
    """What the vision models saw in one frame."""
    faces: int = 0
    similarity: Optional[float] = None     # primary face vs enrolled face (None = not enrolled / unavailable)
    objects: List[tuple] = field(default_factory=list)  # (label, confidence, (x1, y1, x2, y2))


@dataclass
class Event:
    kind: str
    severity: int
    offset_sec: float
    detail: str


class RuleEngine:
    def __init__(self, cfg):
        self.cfg = cfg
        self._since = {}        # kind -> offset when the condition first became true
        self._last_emit = {}    # kind -> offset of the last emitted event

    def _conditions(self, a: Analysis):
        cfg = self.cfg
        labels = [o[0] for o in a.objects]
        conds = {
            "NO_FACE": (a.faces == 0, "No face visible in the camera frame"),
            "MULTIPLE_FACES": (a.faces > 1, f"{a.faces} faces visible in the frame"),
            "IDENTITY_MISMATCH": (
                a.similarity is not None and a.faces >= 1 and a.similarity < cfg.face_match_thr,
                f"Face does not match the enrolled candidate (similarity {a.similarity:.2f})"
                if a.similarity is not None else ""),
            "PHONE_DETECTED": (any(l in cfg.phone_labels for l in labels), "Mobile phone detected"),
            "PROHIBITED_OBJECT": (
                any(l in cfg.prohibited_objects for l in labels),
                "Prohibited object(s): " + ", ".join(sorted({l for l in labels if l in cfg.prohibited_objects}))),
            "EXTRA_PERSON": (labels.count("person") > 1, f"{labels.count('person')} people detected"),
        }
        return conds

    def evaluate(self, offset_sec: float, a: Analysis) -> List[Event]:
        out = []
        for kind, (active, detail) in self._conditions(a).items():
            if not active:
                self._since.pop(kind, None)
                continue
            start = self._since.setdefault(kind, offset_sec)
            held = offset_sec - start
            last = self._last_emit.get(kind)
            if held >= self.cfg.hold_seconds.get(kind, 2.0) and (
                    last is None or offset_sec - last >= self.cfg.cooldown_seconds):
                self._last_emit[kind] = offset_sec
                out.append(Event(kind, self.cfg.severity.get(kind, 1), offset_sec, detail))
        return out


def risk_score(events, cfg=None):
    """0-100 score from the events logged (diminishing returns so one long session is not capped instantly)."""
    total = sum(e["severity"] if isinstance(e, dict) else e.severity for e in events)
    return int(round(100 * (1 - 0.93 ** total))) if total else 0


def risk_label(score):
    return "LOW" if score < 25 else "MEDIUM" if score < 55 else "HIGH"
