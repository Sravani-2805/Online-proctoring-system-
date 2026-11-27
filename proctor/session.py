"""Live monitoring loop: camera/video -> analysis -> rule engine -> stored events + snapshots."""
import logging
import time

from .rules import Analysis, RuleEngine, risk_score

log = logging.getLogger("proctor.session")


class ProctorSession:
    def __init__(self, cfg, store, candidate, exam="", source=0, analyzer=None):
        self.cfg, self.store = cfg, store
        self.candidate, self.exam, self.source = candidate, exam, source
        self.analyzer = analyzer
        self.rules = RuleEngine(cfg)
        self.sid = store.start_session(candidate, exam, source)
        self.snap_dir = cfg.snapshots_dir / str(self.sid)
        self.events = []

    # ---- core step (also used directly by tests) ----
    def handle(self, offset_sec, analysis: Analysis, frame=None):
        new = self.rules.evaluate(offset_sec, analysis)
        for ev in new:
            snap = self._save_snapshot(frame, offset_sec, ev.kind) if frame is not None else None
            self.store.add_event(self.sid, time.time(), offset_sec, ev.kind, ev.severity, ev.detail, snap)
            self.events.append(ev)
            log.warning("[%s] %s at %.1fs: %s", self.candidate, ev.kind, offset_sec, ev.detail)
        return new

    def _save_snapshot(self, frame, offset_sec, kind):
        import cv2
        self.snap_dir.mkdir(parents=True, exist_ok=True)
        name = f"{int(offset_sec):06d}_{kind}.jpg"
        cv2.imwrite(str(self.snap_dir / name), frame)
        return f"{self.sid}/{name}"

    def finish(self):
        score = risk_score(self.events)
        self.store.end_session(self.sid, score)
        return score

    # ---- capture loop ----
    def run(self, display=True, max_seconds=None):
        import cv2
        src = int(self.source) if str(self.source).isdigit() else str(self.source)
        cap = cv2.VideoCapture(src)
        if not cap.isOpened():
            self.store.end_session(self.sid, 0)
            raise RuntimeError(f"Cannot open video source: {self.source}")
        is_file = isinstance(src, str)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        t0, frame_idx, last_analysis_t = time.time(), 0, -1e9
        status = "Monitoring"
        log.info("Session %s started for %s (source=%s)", self.sid, self.candidate, self.source)
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                # video files use the video clock so reports match the recording timeline
                offset = frame_idx / fps if is_file else time.time() - t0
                frame_idx += 1
                if max_seconds and offset > max_seconds:
                    break
                if offset - last_analysis_t >= self.cfg.analyze_every_sec:
                    last_analysis_t = offset
                    analysis = self.analyzer.analyze(frame)
                    new = self.handle(offset, analysis, frame)
                    if new:
                        status = "ALERT: " + new[-1].kind.replace("_", " ")
                if display:
                    shown = self.analyzer.draw(frame.copy(), f"{self.candidate} | {int(offset)}s | {status} | events: {len(self.events)}")
                    cv2.imshow(f"Proctoring - {self.candidate}", shown)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
        finally:
            cap.release()
            if display:
                cv2.destroyAllWindows()
        score = self.finish()
        log.info("Session %s finished. Events=%d risk=%d", self.sid, len(self.events), score)
        return self.sid, score
