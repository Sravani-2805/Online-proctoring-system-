"""Small Flask dashboard to review sessions and generate Ollama insights."""
import html

from flask import Flask, abort, redirect, render_template_string, send_from_directory, url_for

from .config import Config
from .insights import OllamaClient, generate_insight
from .report import fmt
from .rules import risk_label, risk_score
from .store import Store

PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>Proctoring dashboard</title>
<style>
:root{--ink:#0b1f3a;--blue:#1e4e8c;--line:#cbd5e1;--bg:#eef2f7}
body{font-family:system-ui,Segoe UI,Arial,sans-serif;margin:0;background:var(--bg);color:var(--ink)}
header{background:var(--ink);color:#fff;padding:16px 32px}header a{color:#fff;text-decoration:none;font-weight:700;font-size:20px}
main{max-width:1000px;margin:24px auto;padding:0 16px}
table{border-collapse:collapse;width:100%;background:#fff;border-radius:8px;overflow:hidden}
th,td{padding:10px;border-bottom:1px solid var(--line);text-align:left;font-size:14px}th{background:#e3e9f1}
.badge{display:inline-block;padding:3px 10px;border-radius:99px;color:#fff;font-weight:600;font-size:12px}
.LOW{background:#2e9e6b}.MEDIUM{background:#d9920b}.HIGH{background:#c8372d}
.card{background:#fff;border-radius:8px;padding:16px;margin-bottom:16px}
.insight{background:#f8fafc;border-left:4px solid var(--blue);padding:12px 16px;white-space:pre-wrap}
button{background:var(--blue);color:#fff;border:0;padding:8px 16px;border-radius:6px;cursor:pointer;font-size:14px}
img{max-width:200px;border-radius:6px;border:1px solid var(--line)} a{color:var(--blue)}
</style></head><body><header><a href="/">Online Proctoring System</a></header><main>{{ body|safe }}</main></body></html>"""


def create_app(cfg=None):
    cfg = cfg or Config()
    cfg.ensure_dirs()
    store = Store(cfg.db_path)
    app = Flask(__name__)

    def page(body):
        return render_template_string(PAGE, body=body)

    @app.route("/")
    def index():
        rows = []
        for s in store.list_sessions():
            score = s["risk_score"] if s["risk_score"] is not None else 0
            lab = risk_label(score)
            rows.append(f"<tr><td><a href='/session/{s['id']}'>#{s['id']}</a></td><td>{html.escape(s['candidate'])}</td>"
                        f"<td>{html.escape(s['exam'] or '')}</td><td>{s['n_events']}</td>"
                        f"<td><span class='badge {lab}'>{score} {lab}</span></td></tr>")
        body = ("<h2>Exam sessions</h2><table><tr><th>ID</th><th>Candidate</th><th>Exam</th><th>Events</th><th>Risk</th></tr>"
                + ("".join(rows) or "<tr><td colspan=5>No sessions yet. Run <code>python main.py run</code>.</td></tr>")
                + "</table>")
        return page(body)

    @app.route("/session/<int:sid>")
    def session_view(sid):
        s = store.get_session(sid)
        if not s:
            abort(404)
        ev = store.events(sid)
        score = s["risk_score"] if s["risk_score"] is not None else risk_score(ev)
        lab = risk_label(score)
        rows = ""
        for e in ev:
            img = ""
            if e["snapshot"]:
                img = '<img src="/snapshots/' + html.escape(e["snapshot"]) + '">'
            rows += ("<tr><td>" + fmt(e["offset_sec"]) + "</td><td>" + html.escape(e["kind"]) + "</td><td>"
                     + str(e["severity"]) + "</td><td>" + html.escape(e["detail"] or "") + "</td><td>" + img + "</td></tr>")
        rows = rows or "<tr><td colspan=5>No violations logged.</td></tr>"
        insight = html.escape(s["insight"] or "Not generated yet.")
        body = (f"<div class='card'><h2>Session #{sid}: {html.escape(s['candidate'])}</h2>"
                f"<p>Risk: <span class='badge {lab}'>{score}/100 {lab}</span></p>"
                f"<form method='post' action='/session/{sid}/insight'><button>Generate insight with Ollama</button></form>"
                f"<h3>AI insight</h3><div class='insight'>{insight}</div></div>"
                f"<table><tr><th>Time</th><th>Event</th><th>Sev.</th><th>Detail</th><th>Snapshot</th></tr>{rows}</table>")
        return page(body)

    @app.route("/session/<int:sid>/insight", methods=["POST"])
    def make_insight(sid):
        s = store.get_session(sid)
        if not s:
            abort(404)
        ev = store.events(sid)
        text, src = generate_insight(OllamaClient(cfg.ollama_url, cfg.ollama_model, cfg.ollama_timeout), s, ev)
        store.set_insight(sid, f"[{src}] {text}", risk_score(ev))
        return redirect(url_for("session_view", sid=sid))

    @app.route("/snapshots/<path:name>")
    def snapshot(name):
        return send_from_directory(cfg.snapshots_dir, name)

    return app
