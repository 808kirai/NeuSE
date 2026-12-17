import gzip
import os
import socket
import sqlite3
import subprocess
import sys
import threading
from datetime import datetime

import cv2
import numpy as np
import pytest
from werkzeug.serving import make_server

from command_center import store
from command_center.app import create_app, unzip
from src import sync
from src.config import config
from src.logger import data_logger, prune
from src.pipeline import thermal_pipeline


def log_hits(count, start=0):
    # saves count made up detections in one go, their ids follow the order of the boxes
    data_logger().log_events([{"bbox": [i, i, 10, 12], "confidence": 0.9, "thermal_peak": 200, "detector": "test"}
                              for i in range(start, start + count)], 5.0)


def rows(db):
    with sqlite3.connect(db) as conn:
        conn.row_factory = sqlite3.Row
        return [dict(r) for r in conn.execute("select * from detections order by id")]


@pytest.fixture
def center(tmp_path):
    # a command center on its own database, reached through flask's test client
    app = create_app(tmp_path / "center.db", token="")
    client = app.test_client()

    def send(detections):
        reply = client.post("/api/v1/detections", json={"detections": detections})
        if reply.status_code != 200:
            raise sync.send_error(f"answered {reply.status_code}")
        return reply.get_json()

    send.client = client
    send.db = tmp_path / "center.db"
    return send


def offline(detections):
    raise sync.send_error("no link")


# logging

def test_each_detection_gets_an_id_and_unit(isolated_db, monkeypatch):
    monkeypatch.setattr(config, "unit_id", "unit-7")
    log_hits(3)
    saved = rows(isolated_db)
    assert len({r["uid"] for r in saved}) == 3
    assert all(len(r["uid"]) == 32 and r["unit_id"] == "unit-7" and r["synced_at"] is None for r in saved)


def test_old_database_rows_get_ids_and_can_be_sent(isolated_db, center):
    with sqlite3.connect(isolated_db) as conn:
        conn.execute("""create table detections (id integer primary key autoincrement, timestamp text,
                        latitude real, longitude real, confidence real, thermal_peak real, bbox text)""")
        conn.executemany("insert into detections (timestamp, latitude, longitude, bbox) values (?, 1, 2, '[1, 2, 3, 4]')",
                         [("2026-11-01T10:00:00+02:00",), ("2026-11-01T10:00:01+02:00",)])
    data_logger()
    saved = rows(isolated_db)
    assert all(r["uid"] and r["unit_id"] == config.unit_id for r in saved)
    assert sync.sync_once(center)["synced"] == 2


# sending

def test_everything_queued_is_sent_and_marked(isolated_db, center):
    log_hits(5)
    result = sync.sync_once(center)
    assert result == {"synced": 5, "refused": 0, "pending": 0, "error": None}
    assert all(r["synced_at"] for r in rows(isolated_db))
    assert store.count(center.db) == 5


def test_nothing_is_lost_while_the_link_is_down(isolated_db, center):
    log_hits(4)
    result = sync.sync_once(offline)
    assert result["synced"] == 0 and result["pending"] == 4 and result["error"]
    # the unit keeps detecting while offline
    log_hits(3, start=4)
    assert sync.sync_once(center)["synced"] == 7
    assert store.count(center.db) == 7


def test_resending_after_a_lost_reply_does_not_duplicate(isolated_db, center):
    log_hits(3)

    def reply_lost(detections):
        # the command center stores the batch but the answer never reaches the unit
        center(detections)
        raise sync.send_error("reply lost")

    assert sync.sync_once(reply_lost)["pending"] == 3
    assert sync.sync_once(center)["synced"] == 3
    assert store.count(center.db) == 3


def test_batches_lead_with_the_newest_and_keep_room_for_the_oldest(isolated_db):
    log_hits(250)
    batches = []

    def record(detections):
        batches.append([d["bbox"][0] for d in detections])
        return {"accepted": [d["uid"] for d in detections]}

    assert sync.sync_once(record, batch=100)["synced"] == 250
    assert [len(b) for b in batches] == [100, 100, 50]
    # 90 newest first, then the 10 oldest
    assert batches[0][:90] == list(range(249, 159, -1)) and batches[0][90:] == list(range(10))
    # every detection went exactly once
    assert sorted(uid for batch in batches for uid in batch) == list(range(250))


def test_old_sightings_still_get_out_when_new_ones_keep_coming(isolated_db):
    # a busy unit on a weak link, 100 new detections each round and time for one batch before the link drops
    # newest first alone would only ever send the new ones and leave the first 300 waiting for ever
    log_hits(300)
    sent = []

    def one_batch_then_drop(detections):
        if one_batch_then_drop.used:
            raise sync.send_error("link dropped")
        one_batch_then_drop.used = True
        sent.extend(d["bbox"][0] for d in detections)
        return {"accepted": [d["uid"] for d in detections]}

    for round_number in range(5):
        log_hits(100, start=300 + 100 * round_number)
        one_batch_then_drop.used = False
        sync.sync_once(one_batch_then_drop, batch=100)

    # ten of the oldest went out in every batch, so the 50 oldest are through after five rounds
    assert set(range(50)) <= set(sent)
    assert len(sent) == len(set(sent)) == 500


def test_a_batch_of_one_is_the_newest(isolated_db):
    log_hits(3)
    assert sync.pending(1)[0]["bbox"][0] == 2


def test_boxes_are_sent_as_lists(isolated_db):
    log_hits(1)
    assert sync.pending(10)[0]["bbox"] == [0, 0, 10, 12]


def test_only_confirmed_detections_are_marked(isolated_db):
    log_hits(4)

    def take_half(detections):
        return {"accepted": [d["uid"] for d in detections[:2]]}

    result = sync.sync_once(take_half, batch=4)
    # two taken, then the next batch only takes two more
    assert result["synced"] == 4 and result["pending"] == 0


def test_a_command_center_that_takes_nothing_does_not_loop(isolated_db):
    log_hits(2)
    result = sync.sync_once(lambda detections: {"accepted": []})
    assert result["synced"] == 0 and result["pending"] == 2 and result["error"]


def test_duplicate_acknowledgements_count_each_detection_once(isolated_db):
    log_hits(2)

    def repeated(detections):
        uid = detections[0]["uid"]
        return {"accepted": [uid, uid, "unknown", [uid]], "rejected": {uid: "bad box"}}

    assert sync.sync_once(repeated) == {"synced": 2, "refused": 0, "pending": 0, "error": None}
    assert all(r["synced_at"] and r["sync_error"] is None for r in rows(isolated_db))


def test_refused_detections_are_held_counted_and_not_resent(isolated_db):
    log_hits(2)
    calls = []

    def refuse_one(detections):
        calls.append(len(detections))
        return {"accepted": [detections[0]["uid"]], "rejected": {detections[1]["uid"]: "bad box"}}

    first = sync.sync_once(refuse_one)
    assert first["synced"] == 1 and first["refused"] == 1 and first["pending"] == 0
    # the refused one is not confirmed, it is held with its reason and left out of the queue
    assert sync.refused_count() == 1 and sync.refused_reasons() == [("bad box", 1)]
    held = [r for r in rows(isolated_db) if r["sync_error"]]
    assert len(held) == 1 and held[0]["synced_at"] is None
    assert sync.sync_once(refuse_one)["synced"] == 0
    assert calls == [2]


def test_refused_detections_can_be_retried_once_the_cause_is_fixed(isolated_db, center):
    log_hits(3)
    sync.sync_once(lambda detections: {"accepted": [], "rejected": {d["uid"]: "full" for d in detections}})
    assert sync.refused_count() == 3 and store.count(center.db) == 0

    assert sync.retry_refused() == 3
    assert sync.sync_once(center)["synced"] == 3
    assert sync.refused_count() == 0 and store.count(center.db) == 3


def test_a_unit_name_the_command_center_would_refuse_stops_the_unit_starting(isolated_db, monkeypatch):
    # before this check such a unit logged normally, then every detection was refused when sent
    monkeypatch.setattr(config, "unit_id", "unit 1")
    with pytest.raises(ValueError, match="unit id"):
        data_logger()


@pytest.mark.parametrize("reply", [None, [], "ok", {"accepted": "all"}, {"accepted": [["x"]]}, {"rejected": ["x"]}])
def test_strange_replies_leave_the_queue_alone(isolated_db, reply):
    log_hits(2)
    result = sync.sync_once(lambda detections: reply)
    assert result["pending"] == 2 and result["error"]


# retry timing

def test_waits_double_after_failures_and_reset_after_success(isolated_db, center):
    log_hits(1)
    outcomes = iter([False, False, False, True, False])
    waits = []

    def flaky(detections):
        if not next(outcomes):
            raise sync.send_error("no link")
        return center(detections)

    def sleep(seconds):
        waits.append(seconds)
        # new detections arrive each round so every round has something to send
        log_hits(1, start=len(waits))

    sync.run(flaky, interval=5, max_wait=15, stop=lambda: len(waits) >= 5, sleep=sleep, jitter=lambda: 1.0)
    assert waits == [10, 15, 15, 5, 10]


def test_retry_wait_never_overflows_however_long_the_outage():
    # the wait used to be worked out as interval times 2 to the number of failures
    # which overflowed after 1024 failures in a row, a few days offline, and stopped sync for good
    for failures in (1, 16, 1024, 5000, 10 ** 6):
        assert 0 < sync.retry_wait(failures, 5.0, 300.0, 1.0) <= 300.0
    assert sync.retry_wait(1, 5.0, 300.0, 1.0) == 10.0


@pytest.mark.parametrize("channel", ["status", "coverage", "coverage_reply"])
def test_auxiliary_failures_back_off_and_recover_without_detections(isolated_db, channel):
    data_logger()
    waits = []
    outcomes = iter([False, False, True, False])

    def flaky(payload):
        if not next(outcomes):
            if channel == "coverage_reply":
                return {"saved": 0}
            raise sync.send_error("no link")
        return {"saved": len(payload)}

    def queue_coverage():
        with sqlite3.connect(isolated_db) as conn:
            conn.execute("insert or replace into coverage (cell_row, cell_col, last_seen, frames, synced) "
                         "values (1, 2, '2026-11-14T10:00:00+00:00', 1, 0)")

    def sleep(seconds):
        waits.append(seconds)
        if channel != "status":
            assert bool(sync.pending_coverage()) == (len(waits) != 3)
            queue_coverage()

    if channel != "status":
        queue_coverage()
    kwargs = {"send_status" if channel == "status" else "send_coverage": flaky}
    sync.run(offline, interval=5, max_wait=15, stop=lambda: len(waits) >= 4,
             sleep=sleep, jitter=lambda: 1.0, **kwargs)
    assert waits == [10, 15, 5, 10]


def test_sync_keeps_going_through_a_very_long_outage(isolated_db, monkeypatch):
    log_hits(1)
    # skip the database work so two thousand rounds run in a moment
    monkeypatch.setattr(sync, "sync_once", lambda send: {"synced": 0, "refused": 0, "pending": 1, "error": "no link"})
    waits = []
    sync.run(offline, interval=5, max_wait=300, stop=lambda: len(waits) >= 2000, sleep=waits.append,
             jitter=lambda: 1.0)
    assert len(waits) == 2000 and max(waits) == 300.0


def test_batches_carry_the_units_clock(monkeypatch):
    sent = []
    monkeypatch.setattr(sync, "poster", lambda *args: sent.append)
    sync.http_sender("http://127.0.0.1:1")([{"uid": "x"}])
    assert sent[0]["detections"] == [{"uid": "x"}]
    assert datetime.fromisoformat(sent[0]["sent_at"]).tzinfo is not None


def test_token_is_not_sent_over_plain_http_to_another_computer():
    with pytest.raises(ValueError, match="plain http"):
        sync.http_sender("http://command.example.org", token="secret")
    # fine over https, to this computer, with no token, or when the operator allows it
    sync.http_sender("https://command.example.org", token="secret")
    sync.http_sender("http://127.0.0.1:8000", token="secret")
    sync.http_sender("http://command.example.org")
    sync.http_sender("http://command.example.org", token="secret", insecure=True)
    with pytest.raises(ValueError):
        sync.http_sender("ftp://command.example.org")


def test_old_confirmed_detections_can_be_pruned(isolated_db, center):
    log_hits(4)

    def first_batch_only(detections):
        # two confirmed and one refused, then nothing more is taken
        if len(detections) < 4:
            return {"accepted": []}
        return {"accepted": [detections[0]["uid"], detections[1]["uid"]], "rejected": {detections[2]["uid"]: "bad"}}

    sync.sync_once(first_batch_only)
    # pretend the two confirmed ones were confirmed 40 days ago
    with sqlite3.connect(isolated_db) as conn:
        conn.execute("update detections set synced_at = '2020-01-01T00:00:00+00:00' where synced_at is not null")
    assert prune(0) == 0
    assert prune(30) == 2
    # the waiting one and the refused one are never removed
    assert sync.pending_count() == 1 and sync.refused_count() == 1


@pytest.mark.parametrize("mode", ["success", "detections", "status", "coverage", "refused", "held"])
@pytest.mark.parametrize("flag", ["--once", "--retry-refused"])
def test_one_shot_reports_failures(isolated_db, monkeypatch, capsys, mode, flag):
    log_hits(1)
    if mode == "held":
        sync.sync_once(lambda detections: {"rejected": {d["uid"]: "bad box" for d in detections}})

    def send(detections):
        if mode == "detections":
            raise sync.send_error("no link")
        if mode in ("refused", "held"):
            return {"rejected": {d["uid"]: "bad box" for d in detections}}
        return {"accepted": [d["uid"] for d in detections]}

    monkeypatch.setattr(sys, "argv", ["sync", "--url", "http://localhost:8000", flag])
    monkeypatch.setattr(sync, "http_sender", lambda *args: send)
    monkeypatch.setattr(sync, "http_status_sender", lambda *args: offline if mode == "status" else lambda note: {})
    monkeypatch.setattr(sync, "http_coverage_sender", lambda *args: lambda cells: {})
    monkeypatch.setattr(sync, "sync_coverage", lambda sender: None if mode == "coverage" else 0)

    assert sync.main() == (0 if mode == "success" else 1)
    output = capsys.readouterr().out
    if mode in ("status", "coverage"):
        assert f"{mode} sync failed" in output
    if mode == "detections":
        assert "no link" in output and "still queued 1" in output


def test_one_shot_process_exits_nonzero_when_offline(isolated_db):
    result = subprocess.run(
        [sys.executable, "-m", "src.sync", "--once", "--url", f"http://127.0.0.1:{free_port()}"],
        env={**os.environ, "NEUSE_DB": str(isolated_db)}, capture_output=True, text=True, timeout=30)
    assert result.returncode == 1
    assert "status sync failed" in result.stdout


# command center

def test_command_center_checks_each_detection(center):
    good = {"uid": "a" * 32, "unit_id": "unit-1", "timestamp": "2026-11-13T10:00:00+02:00",
            "latitude": -1.28, "longitude": 36.8, "confidence": 0.9, "thermal_peak": 200,
            "bbox": [1, 2, 3, 4], "detector": "x", "latency_ms": 3.0}
    bad = [
        {**good, "uid": "b" * 32, "timestamp": "2026-11-13T10:00:00"},
        {**good, "uid": "c" * 32, "latitude": 95},
        {**good, "uid": "d" * 32, "confidence": 1.5},
        {**good, "uid": "e" * 32, "bbox": [1, 2, 3]},
        {**good, "uid": "f" * 32, "unit_id": "unit 1; drop table"},
        {**good, "uid": "1" * 32, "latitude": True},
        {**good, "uid": "nothex"},
        "not a detection",
    ]
    reply = center([good, *bad])
    assert reply["accepted"] == [good["uid"]]
    assert set(reply["rejected"]) == {"b" * 32, "c" * 32, "d" * 32, "e" * 32, "f" * 32, "1" * 32, "nothex"}
    assert store.count(center.db) == 1


def test_command_center_summarises_units(isolated_db, center, monkeypatch):
    for unit, count in (("unit-a", 2), ("unit-b", 3)):
        monkeypatch.setattr(config, "unit_id", unit)
        log_hits(count)
    sync.sync_once(center)
    body = center.client.get("/api/v1/units").get_json()
    assert body["detections"] == 5
    assert {u["unit_id"]: u["detections"] for u in body["units"]} == {"unit-a": 2, "unit-b": 3}
    assert body["units"][0]["latitude"] == config.default_lat


def test_command_center_needs_the_token_when_set(tmp_path):
    client = create_app(tmp_path / "c.db", token="secret").test_client()
    assert client.post("/api/v1/detections", json={"detections": []}).status_code == 401
    assert client.get("/api/v1/units").status_code == 401
    wrong = {"Authorization": "Bearer nope"}
    assert client.post("/api/v1/detections", json={"detections": []}, headers=wrong).status_code == 401
    right = {"Authorization": "Bearer secret"}
    assert client.post("/api/v1/detections", json={"detections": []}, headers=right).status_code == 200
    assert client.get("/api/v1/health").status_code == 200


def test_command_center_refuses_bad_requests(center):
    client = center.client
    assert client.post("/api/v1/detections", data="not json").status_code == 400
    assert client.post("/api/v1/detections", json={"detections": "x"}).status_code == 400
    assert client.post("/api/v1/detections", json=[1]).status_code == 400
    assert client.post("/api/v1/detections", json={"detections": [{}] * 501}).status_code == 413
    zipped = {"Content-Encoding": "gzip"}
    assert client.post("/api/v1/detections", data=b"not gzip", headers=zipped).status_code == 400


def test_unzip_stops_oversized_bodies():
    with pytest.raises(ValueError):
        unzip(gzip.compress(b"0" * (17 * 1024 * 1024)))


# over real http

def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def live_center(tmp_path):
    # the command center on a real port, so the unit's http sender is tested end to end
    server = make_server("127.0.0.1", 0, create_app(tmp_path / "live.db", token="secret"))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}", tmp_path / "live.db"
    server.shutdown()


def test_pipeline_detections_reach_the_command_center_over_http(isolated_db, live_center, monkeypatch):
    url, center_db = live_center
    monkeypatch.setattr(config, "unit_id", "unit-field-1")
    frame = np.zeros((480, 640), dtype=np.uint8)
    cv2.rectangle(frame, (200, 150), (260, 250), 255, -1)
    thermal_pipeline().process_frames(thermal_frame=frame)

    result = sync.sync_once(sync.http_sender(url, token="secret"))
    assert result == {"synced": 1, "refused": 0, "pending": 0, "error": None}
    assert store.units(center_db)[0]["unit_id"] == "unit-field-1"


def test_wrong_token_over_http_keeps_the_queue(isolated_db, live_center):
    url, _ = live_center
    log_hits(2)
    result = sync.sync_once(sync.http_sender(url, token="wrong"))
    assert result["pending"] == 2 and "401" in result["error"]


def test_unreachable_command_center_keeps_the_queue(isolated_db):
    log_hits(2)
    result = sync.sync_once(sync.http_sender(f"http://127.0.0.1:{free_port()}", timeout=2))
    assert result["pending"] == 2 and "could not reach" in result["error"]


def test_refusals_from_the_first_version_show_up_after_upgrading(isolated_db):
    # the first version marked a refused detection as sent with the reason next to it, so it was hidden for good
    with sqlite3.connect(isolated_db) as conn:
        conn.execute("""create table detections (id integer primary key autoincrement, timestamp text, latitude real,
                        longitude real, confidence real, thermal_peak real, bbox text, detector text, latency_ms real,
                        uid text, unit_id text, synced_at text, sync_error text)""")
        conn.execute("""insert into detections (timestamp, latitude, longitude, bbox, uid, unit_id, synced_at, sync_error)
                        values ('2026-11-12T10:00:00+03:00', 1, 2, '[1, 2, 3, 4]', 'a', 'unit-1',
                                '2026-11-12T10:01:00+03:00', 'bad unit name')""")
        conn.execute("""insert into detections (timestamp, latitude, longitude, bbox, uid, unit_id, synced_at)
                        values ('2026-11-12T10:00:00+03:00', 1, 2, '[1, 2, 3, 4]', 'b', 'unit-1',
                                '2026-11-12T10:01:00+03:00')""")
    data_logger()
    # the refused one is counted and can be retried, the one that really was sent stays sent
    assert sync.refused_count() == 1 and sync.pending_count() == 0
    assert sync.retry_refused() == 1 and sync.pending_count() == 1
