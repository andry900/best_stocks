#!/usr/bin/env python3
"""
Web UI per lo scanner ipervenduto S&P500.

Avvio:
    best_stocks/.venv/bin/python best_stocks/app.py
poi apri http://127.0.0.1:5000

- Mostra l'ultima classifica salvata (results.json).
- Pulsante "Riesegui analisi" -> avvia la scansione in un thread di background.
- La UI mostra l'avanzamento 0-100% (polling su /api/progress).
"""

from __future__ import annotations

import json
import threading
import time
from datetime import datetime
from pathlib import Path

from flask import Flask, jsonify, render_template, request

import scanner

BASE_DIR = Path(__file__).resolve().parent
RESULTS_FILE = BASE_DIR / "results.json"

app = Flask(__name__)

# Stato condiviso della scansione (protetto da lock).
_lock = threading.Lock()
_cancel_event: threading.Event | None = None
STATE = {
    "running": False,
    "cancelled": False,
    "progress": 0,
    "message": "In attesa.",
    "error": None,
    "started_at": None,
    "finished_at": None,
}


def _set(**kw):
    with _lock:
        STATE.update(kw)


def _progress_cb(pct, msg):
    _set(progress=pct, message=msg)


def _load_results():
    if RESULTS_FILE.exists():
        try:
            return json.loads(RESULTS_FILE.read_text())
        except Exception:
            return None
    return None


def _save_results(payload):
    RESULTS_FILE.write_text(json.dumps(payload, indent=2))


def _run(timeframes, weights, limit, markets):
    global _cancel_event
    _cancel_event = threading.Event()
    ev = _cancel_event
    _set(running=True, cancelled=False, progress=0, message="Avvio ...", error=None,
         started_at=datetime.now().isoformat(timespec="seconds"), finished_at=None)
    try:
        df = scanner.run_scan(timeframes, weights, limit, progress_cb=_progress_cb,
                              markets=markets, cancel_event=ev)
        # NaN -> None per JSON valido
        records = json.loads(df.to_json(orient="records"))
        payload = {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "timeframes": timeframes,
            "markets": markets,
            "count": len(records),
            "rows": records,
        }
        _save_results(payload)
        _set(finished_at=datetime.now().isoformat(timespec="seconds"))
    except scanner.ScanCancelled:
        _set(cancelled=True, message="Analisi interrotta dall'utente.", progress=0)
    except Exception as e:
        _set(error=f"{type(e).__name__}: {e}")
    finally:
        _set(running=False)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/progress")
def api_progress():
    with _lock:
        return jsonify(dict(STATE))


@app.route("/api/results")
def api_results():
    data = _load_results()
    return jsonify(data or {"rows": [], "timeframes": [], "markets": [], "generated_at": None, "count": 0})


@app.route("/api/stop", methods=["POST"])
def api_stop():
    global _cancel_event
    with _lock:
        if not STATE["running"]:
            return jsonify({"ok": False, "error": "Nessuna analisi in corso."}), 400
    if _cancel_event:
        _cancel_event.set()
    return jsonify({"ok": True})


@app.route("/api/markets")
def api_markets():
    return jsonify({k: {"label": v["label"], "region": v["region"]}
                    for k, v in scanner.MARKETS.items()})


@app.route("/api/run", methods=["POST"])
def api_run():
    with _lock:
        if STATE["running"]:
            return jsonify({"ok": False, "error": "Analisi gia' in corso."}), 409

    body = request.get_json(silent=True) or {}
    timeframes = body.get("timeframes") or ["1d", "1wk", "1mo"]
    allowed_tf = {"1d", "1wk", "1mo"}
    timeframes = [t for t in timeframes if t in allowed_tf] or ["1d", "1wk", "1mo"]
    weights = {tf: 1.0 for tf in timeframes}

    markets = body.get("markets") or ["sp500"]
    allowed_mk = set(scanner.MARKETS.keys())
    markets = [m for m in markets if m in allowed_mk] or ["sp500"]

    try:
        limit = int(body.get("limit") or 0)
    except (TypeError, ValueError):
        limit = 0

    threading.Thread(target=_run, args=(timeframes, weights, limit, markets), daemon=True).start()
    time.sleep(0.1)
    return jsonify({"ok": True})


if __name__ == "__main__":
    import argparse
    import os

    ap = argparse.ArgumentParser(description="Web UI scanner S&P500")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", 5000)),
                    help="Porta (default 5000, o variabile PORT). Su macOS 5000 puo' collidere con AirPlay.")
    a = ap.parse_args()
    print(f"Apri http://{a.host}:{a.port}")
    app.run(host=a.host, port=a.port, debug=False)
