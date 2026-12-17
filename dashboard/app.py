import logging
import os
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from flask import Flask, jsonify, render_template

from src.logger import connect, data_logger, read_status

app = Flask(__name__)
log = logging.getLogger("neuse.dashboard")

# make sure the table exists without touching saved detections
data_logger()


def fetch_telemetry(limit=15):
    # rows for the page, counts and the latest status
    try:
        with closing(connect()) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute("""
                select id, timestamp, latitude, longitude, confidence, thermal_peak, bbox, detector, latency_ms
                from detections
                order by id desc limit ?
            """, (limit,)).fetchall()
            total = conn.execute("select count(*) from detections").fetchone()[0]
            queued = conn.execute(
                "select count(*) from detections where synced_at is null and sync_error is null").fetchone()[0]
            refused = conn.execute(
                "select count(*) from detections where synced_at is null and sync_error is not null").fetchone()[0]
        status = read_status()
    except sqlite3.Error as err:
        # a locked or broken database shows as empty instead of crashing the page
        log.warning("could not read detections, %s", err)
        return [], 0, 0, 0, None

    return [dict(r) for r in rows], total, queued, refused, status


@app.after_request
def harden(response):
    # stops the page being framed by another site or its replies being cached or read as another type
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Cache-Control"] = "no-store"
    return response


def debug_problem(host, debug):
    # flask's debugger runs any code it is sent, so it must never answer other computers
    if debug and host not in ("127.0.0.1", "localhost", "::1"):
        return "NEUSE_DEBUG=1 is only allowed with NEUSE_HOST=127.0.0.1, the debugger would let anyone run code"
    return None


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/telemetry")
def telemetry():
    logs, total, queued, refused, status = fetch_telemetry()
    status = status or {}
    average = status.get("avg_latency_ms")
    return jsonify({
        "status": "online",
        "detector": status.get("detector") or (logs[0]["detector"] if logs else None),
        "total": total,
        # detections the command center has not confirmed yet, they stay safe here until it does
        "queued": queued,
        "refused": refused,
        "count": len(logs),
        # per frame mean, averaging over detections would count busy frames many times and empty ones never
        "avg_latency_ms": round(average, 2) if average is not None else None,
        "data": logs
    })


if __name__ == "__main__":
    # NEUSE_HOST=0.0.0.0 opens it to the network, NEUSE_DEBUG=1 only on a trusted machine
    host = os.environ.get("NEUSE_HOST", "127.0.0.1")
    debug = os.environ.get("NEUSE_DEBUG") == "1"
    problem = debug_problem(host, debug)
    if problem:
        raise SystemExit(problem)
    app.run(host=host, port=int(os.environ.get("NEUSE_PORT", "5000")), debug=debug)
