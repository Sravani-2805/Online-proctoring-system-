"""Standalone HTML report for one session (timeline + snapshots + AI insight)."""
import html
from pathlib import Path

from .rules import risk_label, risk_score

CSS = """body{font-family:system-ui,Segoe UI,Arial,sans-serif;max-width:900px;margin:32px auto;padding:0 16px;color:#0b1f3a}
h1{margin-bottom:4px}.sub{color:#52627a;margin-top:0}.badge{display:inline-block;padding:4px 12px;border-radius:99px;color:#fff;font-weight:600}
.LOW{background:#2e9e6b}.MEDIUM{background:#d9920b}.HIGH{background:#c8372d}
table{border-collapse:collapse;width:100%;margin:16px 0}th,td{border-bottom:1px solid #cbd5e1;padding:8px;text-align:left;font-size:14px}
th{background:#eef2f7}.insight{background:#f8fafc;border-left:4px solid #1e4e8c;padding:12px 16px;white-space:pre-wrap}
img{max-width:220px;border-radius:6px;border:1px solid #cbd5e1}"""


def fmt(sec):
    return f"{int(sec//60):02d}:{int(sec%60):02d}"


def build_html(session, events, insight, insight_source, snapshots_rel="../snapshots"):
    score = session.get("risk_score")
    if score is None:
        score = risk_score(events)
    label = risk_label(score)
    rows = []
    for e in events:
        img = f'<img src="{snapshots_rel}/{html.escape(e["snapshot"])}">' if e.get("snapshot") else ""
        rows.append(f"<tr><td>{fmt(e['offset_sec'])}</td><td>{html.escape(e['kind'])}</td>"
                    f"<td>{e['severity']}</td><td>{html.escape(e['detail'] or '')}</td><td>{img}</td></tr>")
    body = "".join(rows) or '<tr><td colspan="5">No violations logged.</td></tr>'
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>Proctoring report #{session['id']}</title>
<style>{CSS}</style></head><body>
<h1>Proctoring report #{session['id']}</h1>
<p class="sub">Candidate: <b>{html.escape(session['candidate'])}</b>{' | Exam: ' + html.escape(session['exam']) if session.get('exam') else ''}</p>
<p>Risk score: <span class="badge {label}">{score}/100 {label}</span></p>
<h2>AI insight <small>({html.escape(insight_source)})</small></h2>
<div class="insight">{html.escape(insight or 'Not generated yet.')}</div>
<h2>Event timeline</h2>
<table><tr><th>Time</th><th>Event</th><th>Severity</th><th>Detail</th><th>Snapshot</th></tr>{body}</table>
<p class="sub">Automated detections can be wrong. A human reviewer should confirm before any decision.</p>
</body></html>"""


def write_report(cfg, store, sid, insight=None, source="rules"):
    session = store.get_session(sid)
    if session is None:
        raise KeyError(f"No such session: {sid}")
    events = store.events(sid)
    cfg.reports_dir.mkdir(parents=True, exist_ok=True)
    path = Path(cfg.reports_dir) / f"session_{sid}.html"
    path.write_text(build_html(session, events, insight or session.get("insight"), source), encoding="utf-8")
    return path
