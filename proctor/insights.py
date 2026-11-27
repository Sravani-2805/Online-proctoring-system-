"""AI-driven insights from a LOCAL Ollama model (no API keys, nothing leaves the machine).

If Ollama is not running, a deterministic rule-based summary is produced instead so the
report is always available.
"""
import json
import urllib.error
import urllib.request
from collections import Counter

from .rules import risk_label, risk_score

SYSTEM_PROMPT = (
    "You are an assistant that helps a human exam invigilator review automated proctoring logs. "
    "Be factual and neutral. Automated detections can be wrong, so never accuse the candidate of cheating; "
    "describe what was detected and recommend what a human should verify. Keep it under 200 words."
)


class OllamaError(RuntimeError):
    pass


class OllamaClient:
    def __init__(self, url="http://localhost:11434", model="llama3.2", timeout=120):
        self.url = url.rstrip("/")
        self.model = model
        self.timeout = timeout

    def _post(self, path, payload, timeout=None):
        req = urllib.request.Request(self.url + path, data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.timeout) as r:
                return json.loads(r.read().decode())
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
            raise OllamaError(f"Ollama not reachable at {self.url}: {e}") from e

    def available(self):
        try:
            with urllib.request.urlopen(self.url + "/api/tags", timeout=3) as r:
                tags = json.loads(r.read().decode())
            names = [m.get("name", "") for m in tags.get("models", [])]
            return any(n == self.model or n.split(":")[0] == self.model.split(":")[0] for n in names)
        except Exception:
            return False

    def chat(self, user_prompt, system=SYSTEM_PROMPT):
        data = self._post("/api/chat", {
            "model": self.model,
            "stream": False,
            "options": {"temperature": 0.2},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user_prompt}],
        })
        try:
            return data["message"]["content"].strip()
        except (KeyError, TypeError) as e:
            raise OllamaError(f"Unexpected Ollama response: {data}") from e


def build_prompt(session, events):
    dur = (session.get("ended") or session["started"]) - session["started"]
    counts = Counter(e["kind"] for e in events)
    lines = [f"- {int(e['offset_sec']//60):02d}:{int(e['offset_sec']%60):02d}  {e['kind']}  {e['detail']}" for e in events[:60]]
    score = risk_score(events)
    return (
        f"Exam session for candidate '{session['candidate']}'"
        f"{' (' + session['exam'] + ')' if session.get('exam') else ''}, duration {dur/60:.1f} minutes.\n"
        f"Automated risk score: {score}/100 ({risk_label(score)}).\n"
        f"Event counts: {dict(counts) or 'none'}.\n"
        f"Timeline (mm:ss):\n" + ("\n".join(lines) if lines else "- no events") +
        "\n\nWrite: 1) a two-sentence summary, 2) the most notable moments, "
        "3) what the invigilator should manually verify. Do not make accusations."
    )


def fallback_summary(session, events):
    """Rule-based summary used when Ollama is unavailable."""
    score = risk_score(events)
    if not events:
        return (f"No violations were logged for {session['candidate']}. "
                f"Risk score {score}/100 ({risk_label(score)}). No action needed.")
    counts = Counter(e["kind"] for e in events)
    top = ", ".join(f"{k.replace('_', ' ').lower()} x{v}" for k, v in counts.most_common())
    first, last = events[0], events[-1]
    return (
        f"{len(events)} event(s) were logged for {session['candidate']}: {top}. "
        f"Risk score {score}/100 ({risk_label(score)}). "
        f"First event at {int(first['offset_sec']//60):02d}:{int(first['offset_sec']%60):02d}, "
        f"last at {int(last['offset_sec']//60):02d}:{int(last['offset_sec']%60):02d}. "
        "Automated detections can be wrong, so please review the snapshots and timeline before any decision."
    )


def generate_insight(cfg_or_client, session, events):
    """Return (text, source) where source is 'ollama' or 'rules'."""
    client = cfg_or_client if isinstance(cfg_or_client, OllamaClient) else OllamaClient(
        cfg_or_client.ollama_url, cfg_or_client.ollama_model, cfg_or_client.ollama_timeout)
    try:
        return client.chat(build_prompt(session, events)), "ollama"
    except OllamaError:
        return fallback_summary(session, events), "rules"
