#!/usr/bin/env python3
"""Online Proctoring System command line.

  python main.py setup                         download face + YOLO models (once)
  python main.py enroll --candidate sravani --image me.jpg      (or --camera 0)
  python main.py run --candidate sravani --exam "DBMS Midterm" --source 0
  python main.py run --candidate sravani --source recording.mp4 --no-display
  python main.py sessions                      list sessions
  python main.py report --session 1            write HTML report (Ollama insight)
  python main.py serve                         web dashboard on http://127.0.0.1:5000
"""
import argparse
import logging
import sys

from proctor.config import Config


def main(argv=None):
    p = argparse.ArgumentParser(description="Online Proctoring System")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("setup", help="download models")

    e = sub.add_parser("enroll", help="enroll a candidate's reference face")
    e.add_argument("--candidate", required=True)
    e.add_argument("--image", help="photo file; omit to capture from the webcam")
    e.add_argument("--camera", type=int, default=0)

    r = sub.add_parser("run", help="monitor an exam session")
    r.add_argument("--candidate", required=True)
    r.add_argument("--exam", default="")
    r.add_argument("--source", default="0", help="camera index or video file")
    r.add_argument("--no-display", action="store_true")
    r.add_argument("--max-seconds", type=float)
    r.add_argument("--no-insight", action="store_true", help="skip the Ollama report at the end")

    sub.add_parser("sessions", help="list sessions")

    rp = sub.add_parser("report", help="generate report + AI insight")
    rp.add_argument("--session", type=int, required=True)

    s = sub.add_parser("serve", help="run the dashboard")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=5000)

    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = Config().ensure_dirs()

    if a.cmd == "setup":
        from proctor.setup_models import download_models
        download_models(cfg)

    elif a.cmd == "enroll":
        from proctor.enroll import enroll_from_image, enroll_from_webcam
        from proctor.vision import FaceEngine
        fe = FaceEngine(cfg)
        if not fe.can_verify:
            sys.exit("Face models missing. Run: python main.py setup")
        path = (enroll_from_image(cfg, fe, a.candidate, a.image) if a.image
                else enroll_from_webcam(cfg, fe, a.candidate, a.camera))
        print(f"Enrolled {a.candidate}: {path}")

    elif a.cmd == "run":
        from proctor.enroll import load_enrollment
        from proctor.report import write_report
        from proctor.insights import generate_insight
        from proctor.session import ProctorSession
        from proctor.store import Store
        from proctor.vision import Analyzer
        enrolled = load_enrollment(cfg, a.candidate)
        if enrolled is None:
            print("Note: candidate not enrolled, identity verification is OFF "
                  "(run `python main.py enroll` first to enable it).")
        store = Store(cfg.db_path)
        sess = ProctorSession(cfg, store, a.candidate, a.exam, a.source, Analyzer(cfg, enrolled))
        sid, score = sess.run(display=not a.no_display, max_seconds=a.max_seconds)
        print(f"Session {sid} finished. Events: {len(sess.events)}  Risk: {score}/100")
        if not a.no_insight:
            text, src = generate_insight(cfg, store.get_session(sid), store.events(sid))
            store.set_insight(sid, f"[{src}] {text}", score)
            print(f"\nInsight ({src}):\n{text}\n")
            print("Report:", write_report(cfg, store, sid, text, src))

    elif a.cmd == "sessions":
        from proctor.store import Store
        for s in Store(cfg.db_path).list_sessions():
            print(f"#{s['id']:<4} {s['candidate']:<20} events={s['n_events']:<3} risk={s['risk_score']}")

    elif a.cmd == "report":
        from proctor.insights import generate_insight
        from proctor.report import write_report
        from proctor.rules import risk_score
        from proctor.store import Store
        store = Store(cfg.db_path)
        s = store.get_session(a.session)
        if not s:
            sys.exit(f"No such session: {a.session}")
        ev = store.events(a.session)
        text, src = generate_insight(cfg, s, ev)
        store.set_insight(a.session, f"[{src}] {text}", risk_score(ev))
        print(text)
        print("Report:", write_report(cfg, store, a.session, text, src))

    elif a.cmd == "serve":
        from proctor.web import create_app
        create_app(cfg).run(host=a.host, port=a.port)


if __name__ == "__main__":
    main()
