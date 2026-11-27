# Online Proctoring System

AI-based exam proctoring: real-time **face verification** and **object detection** across multiple exam
sessions, **timestamp-based session monitoring**, and **AI-written insights from a local Ollama model**
(no API keys, nothing leaves your machine).

**Stack:** YOLOv8 · PyTorch · OpenCV · Ollama · Flask · SQLite

## What it does
| Feature | How |
|---|---|
| Face detection and identity verification | OpenCV YuNet + SFace (candidate enrolled once from a photo or webcam) |
| Object detection | YOLOv8 finds phones, books, laptops and extra people |
| Violations | NO_FACE, MULTIPLE_FACES, IDENTITY_MISMATCH, PHONE_DETECTED, PROHIBITED_OBJECT, EXTRA_PERSON |
| Timestamp monitoring | Each event stores its time offset, severity and a snapshot image |
| Multiple sessions | Every run is a separate session in SQLite; run several at once from several terminals |
| AI insights | Ollama (default `llama3.2`) summarises the timeline; falls back to a rule-based summary if Ollama is off |
| Review | HTML report per session and a web dashboard |

Events need to persist for a few seconds and have a cooldown (see `proctor/config.py`), so a one-frame glitch does not trigger an alert.

## Setup
```bash
python -m venv venv
venv\Scripts\activate            # Windows   (Linux/Mac: source venv/bin/activate)
pip install -r requirements.txt
python main.py setup             # downloads face models + YOLOv8 weights (internet, once)
```

### Ollama (local LLM)
1. Install from https://ollama.com
2. `ollama pull llama3.2`  (any model works: `set OLLAMA_MODEL=mistral`)
3. Make sure it is running (`ollama serve`; the desktop app does this automatically)

## Usage
```bash
# 1. enroll the candidate (photo, or omit --image to use the webcam: SPACE to capture)
python main.py enroll --candidate sravani --image me.jpg

# 2. start monitoring (webcam 0 or a recorded video); press Q in the window to end
python main.py run --candidate sravani --exam "DBMS Midterm" --source 0
python main.py run --candidate sravani --source exam_recording.mp4 --no-display

# 3. review
python main.py sessions
python main.py report --session 1        # HTML report in data/reports/ + Ollama insight
python main.py serve                     # dashboard at http://127.0.0.1:5000
```
Without enrollment the system still runs, but identity verification is off.

## Configuration
Environment variables: `OLLAMA_URL` (default http://localhost:11434), `OLLAMA_MODEL`, `YOLO_WEIGHTS`
(e.g. `yolov8s.pt` for higher accuracy), `YOLO_CONF`, `PROCTOR_DATA`. Thresholds, hold times and
severity weights are in `proctor/config.py`.

## Project layout
```
main.py                 CLI
proctor/config.py       settings and thresholds
proctor/vision.py       OpenCV face engine + YOLOv8 object engine
proctor/rules.py        rule engine, risk score
proctor/session.py      live monitoring loop
proctor/store.py        SQLite sessions and events
proctor/insights.py     Ollama client + fallback summary
proctor/report.py       HTML report
proctor/web.py          Flask dashboard
tests/test_core.py      unit tests (python -m unittest discover -s tests -v)
```

## Notes
- Detections are automated and can be wrong. The reports are meant for a human invigilator to review, not to decide on their own.
- Get the candidate's consent and follow your institution's privacy rules when recording exams.
