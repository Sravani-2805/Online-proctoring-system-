"""Run with:  python -m unittest discover -s tests -v   (no camera, GPU or Ollama needed)"""
import json
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from proctor.config import Config
from proctor.insights import OllamaClient, build_prompt, fallback_summary, generate_insight
from proctor.report import write_report
from proctor.rules import Analysis, RuleEngine, risk_label, risk_score
from proctor.session import ProctorSession
from proctor.store import Store


def make_cfg(tmp):
    return Config(data_dir=Path(tmp) / "data", models_dir=Path(tmp) / "models").ensure_dirs()


class FakeOllama(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert body["messages"][-1]["role"] == "user"
        out = json.dumps({"message": {"role": "assistant", "content": "LOCAL LLM SUMMARY"}}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(out)

    def do_GET(self):
        out = json.dumps({"models": [{"name": "llama3.2:latest"}]}).encode()
        self.send_response(200)
        self.end_headers()
        self.wfile.write(out)


class RuleTests(unittest.TestCase):
    def setUp(self):
        self.cfg = Config()
        self.eng = RuleEngine(self.cfg)

    def run_for(self, analysis, seconds, step=0.5, start=0.0):
        evs, t = [], start
        while t <= start + seconds:
            evs += self.eng.evaluate(t, analysis)
            t += step
        return evs

    def test_clean_session_has_no_events(self):
        self.assertEqual(self.run_for(Analysis(faces=1, similarity=0.9), 60), [])

    def test_brief_glitch_ignored(self):
        evs = self.run_for(Analysis(faces=0), 2)       # shorter than the 4 s hold
        self.assertEqual(evs, [])

    def test_no_face_logged_once_then_cooldown(self):
        evs = self.run_for(Analysis(faces=0), 15)
        self.assertEqual([e.kind for e in evs], ["NO_FACE"])
        evs2 = self.run_for(Analysis(faces=0), 30, start=15.5)
        self.assertTrue(len(evs2) >= 1)                 # repeats after the 20 s cooldown

    def test_phone_and_multiple_faces(self):
        a = Analysis(faces=2, similarity=0.8, objects=[("cell phone", 0.9, (0, 0, 1, 1)), ("person", .9, (0, 0, 1, 1))])
        kinds = {e.kind for e in self.run_for(a, 5)}
        self.assertEqual(kinds, {"PHONE_DETECTED", "MULTIPLE_FACES"})

    def test_identity_mismatch_and_extra_person(self):
        a = Analysis(faces=1, similarity=0.10, objects=[("person", .9, (0, 0, 1, 1)), ("person", .8, (0, 0, 1, 1))])
        kinds = {e.kind for e in self.run_for(a, 6)}
        self.assertEqual(kinds, {"IDENTITY_MISMATCH", "EXTRA_PERSON"})

    def test_not_enrolled_never_mismatches(self):
        kinds = {e.kind for e in self.run_for(Analysis(faces=1, similarity=None), 30)}
        self.assertNotIn("IDENTITY_MISMATCH", kinds)

    def test_prohibited_object(self):
        evs = self.run_for(Analysis(faces=1, objects=[("book", .8, (0, 0, 1, 1))]), 5)
        self.assertEqual(evs[0].kind, "PROHIBITED_OBJECT")
        self.assertIn("book", evs[0].detail)

    def test_risk_score(self):
        self.assertEqual(risk_score([]), 0)
        s = risk_score([{"severity": 5}, {"severity": 5}])
        self.assertTrue(0 < s < 100)
        self.assertEqual(risk_label(0), "LOW")
        self.assertEqual(risk_label(90), "HIGH")


class PipelineTests(unittest.TestCase):
    def test_session_store_report_and_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = make_cfg(tmp)
            store = Store(cfg.db_path)
            sess = ProctorSession(cfg, store, "tester", "Demo Exam", source="x")
            frame = np.zeros((120, 160, 3), dtype=np.uint8)
            a = Analysis(faces=1, objects=[("cell phone", .9, (0, 0, 5, 5))])
            for i in range(20):
                sess.handle(i * 0.5, a, frame)
            score = sess.finish()
            ev = store.events(sess.sid)
            self.assertEqual(len(ev), 1)
            self.assertTrue((cfg.snapshots_dir / ev[0]["snapshot"]).exists())
            self.assertGreater(score, 0)
            text, src = generate_insight(OllamaClient("http://127.0.0.1:9", "llama3.2", 2), store.get_session(sess.sid), ev)
            self.assertEqual(src, "rules")
            self.assertIn("phone", text.lower())
            path = write_report(cfg, store, sess.sid, text, src)
            self.assertIn("Demo Exam", path.read_text())

    def test_two_sessions_independent(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = make_cfg(tmp)
            store = Store(cfg.db_path)
            s1 = ProctorSession(cfg, store, "a")
            s2 = ProctorSession(cfg, store, "b")
            s1.handle(0, Analysis(faces=2), None)
            s1.handle(3, Analysis(faces=2), None)
            self.assertEqual(len(store.events(s1.sid)), 1)
            self.assertEqual(len(store.events(s2.sid)), 0)
            self.assertEqual(len(store.list_sessions()), 2)

    def test_ollama_client_against_mock_server(self):
        srv = HTTPServer(("127.0.0.1", 0), FakeOllama)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            client = OllamaClient(f"http://127.0.0.1:{srv.server_port}", "llama3.2", 5)
            self.assertTrue(client.available())
            session = {"id": 1, "candidate": "x", "exam": "", "started": 0, "ended": 600}
            events = [{"offset_sec": 65, "kind": "PHONE_DETECTED", "severity": 5, "detail": "Mobile phone detected"}]
            self.assertIn("PHONE_DETECTED", build_prompt(session, events))
            text, src = generate_insight(client, session, events)
            self.assertEqual((text, src), ("LOCAL LLM SUMMARY", "ollama"))
        finally:
            srv.shutdown()

    def test_video_file_loop_with_fake_analyzer(self):
        import cv2
        with tempfile.TemporaryDirectory() as tmp:
            cfg = make_cfg(tmp)
            vid = str(Path(tmp) / "clip.avi")
            w = cv2.VideoWriter(vid, cv2.VideoWriter_fourcc(*"MJPG"), 10, (160, 120))
            for _ in range(120):                      # 12 s clip
                w.write(np.zeros((120, 160, 3), dtype=np.uint8))
            w.release()

            class Fake:
                last_boxes = {"faces": [], "objects": []}

                def analyze(self, frame):
                    return Analysis(faces=0)          # candidate never visible

                def draw(self, f, t=""):
                    return f

            store = Store(cfg.db_path)
            sess = ProctorSession(cfg, store, "clip", source=vid, analyzer=Fake())
            sid, score = sess.run(display=False)
            kinds = [e["kind"] for e in store.events(sid)]
            self.assertIn("NO_FACE", kinds)
            self.assertGreater(score, 0)

    def test_face_engine_haar_fallback_runs(self):
        from proctor.vision import FaceEngine
        with tempfile.TemporaryDirectory() as tmp:
            try:
                fe = FaceEngine(make_cfg(tmp))
            except RuntimeError:
                self.skipTest("OpenCV build has no Haar cascade data and models are not downloaded")
            self.assertFalse(fe.can_verify)
            self.assertEqual(fe.detect(np.zeros((240, 320, 3), dtype=np.uint8)), [])

    def test_dashboard(self):
        from proctor.web import create_app
        with tempfile.TemporaryDirectory() as tmp:
            cfg = make_cfg(tmp)
            store = Store(cfg.db_path)
            sess = ProctorSession(cfg, store, "<b>x</b>")
            sess.handle(0, Analysis(faces=2), None)
            sess.handle(3, Analysis(faces=2), None)
            sess.finish()
            c = create_app(cfg).test_client()
            self.assertEqual(c.get("/").status_code, 200)
            r = c.get(f"/session/{sess.sid}")
            self.assertEqual(r.status_code, 200)
            self.assertIn(b"MULTIPLE_FACES", r.data)
            self.assertNotIn(b"<b>x</b>", r.data)     # escaped
            self.assertEqual(c.post(f"/session/{sess.sid}/insight").status_code, 302)
            self.assertEqual(c.get("/session/999").status_code, 404)


if __name__ == "__main__":
    unittest.main()
