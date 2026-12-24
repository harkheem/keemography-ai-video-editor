"""Resumable uploads, projects that start by themselves, recent videos, alerts."""
import json
import os
import threading
import time
import uuid

import pytest

from uploads import UploadError, UploadStore

PART = 256 * 1024
ME = "phone-1"


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("JOBS_DIR", str(tmp_path / "jobs"))
    monkeypatch.setenv("PUSH_DIR", str(tmp_path / "push"))
    monkeypatch.setenv("ANALYSIS_CACHE_DIR", str(tmp_path / "cache"))
    from fastapi.testclient import TestClient
    import backend.main as m
    monkeypatch.setattr(m, "_jobs", {})
    monkeypatch.setattr(m, "_uploads", UploadStore(str(tmp_path / "up")))
    started = []
    monkeypatch.setattr(m, "_job_thread", lambda jid, phase: started.append(jid))
    return TestClient(m.app), m, started


def _open(c, data, name="a.mov", uid=None, sid=ME):
    uid = uid or str(uuid.uuid4())
    r = c.post("/api/uploads", json={"upload_id": uid, "filename": name, "size": len(data),
                                     "part_size": PART, "session_id": sid})
    return uid, r


def _put(c, uid, data, i, sid=ME):
    return c.put(f"/api/uploads/{uid}/parts/{i}", params={"session_id": sid},
                 content=data[i * PART:(i + 1) * PART])


def _wait_for(cond):
    end = time.time() + 5
    while not cond() and time.time() < end:
        time.sleep(0.02)
    assert cond()


def test_parts_any_order_and_repeated_give_the_same_file(client):
    c, m, _ = client
    data = os.urandom(PART * 3 + 1234)
    uid, r = _open(c, data)
    assert r.json()["total"] == 4
    for i in (3, 1, 1, 0):
        assert _put(c, uid, data, i).status_code == 200
    assert _open(c, data, uid=uid)[1].json()["received"] == [0, 1, 3]
    done = _put(c, uid, data, 2).json()
    assert done["complete"]
    with open(done["path"], "rb") as f:
        assert f.read() == data


def test_short_long_or_foreign_parts_are_refused(client):
    c, _, _ = client
    data = os.urandom(PART * 2)
    uid, _ = _open(c, data)
    url = f"/api/uploads/{uid}/parts/0"
    assert c.put(url, params={"session_id": ME}, content=data[:100]).status_code == 400
    assert c.put(url, params={"session_id": ME}, content=data).status_code == 400
    assert _put(c, uid, data, 0, sid="someone-else").status_code == 404
    assert _put(c, uid, data, 9).status_code == 400
    assert _open(c, data, uid=uid)[1].json()["received"] == []
    assert _open(c, data, uid="../../etc/passwd")[1].status_code == 400
    assert _open(c, data, name="x.sh")[1].status_code == 400
    assert _open(c, data, uid=uid, sid="someone-else")[1].status_code == 409


def test_progress_survives_a_restart(tmp_path):
    root, uid = str(tmp_path), str(uuid.uuid4())
    a = UploadStore(root)
    a.create(uid, "a.mp4", PART * 2, PART, ME)
    a.mark(uid, 1)
    assert UploadStore(root).get(uid, ME)["received"] == [1]


def test_sweep_keeps_uploads_in_use(tmp_path):
    s = UploadStore(str(tmp_path))
    used, unused = str(uuid.uuid4()), str(uuid.uuid4())
    for u in (used, unused):
        s.create(u, "a.mp4", PART, PART, ME)
    assert s.sweep({used}, -1) == 1
    assert s.get(used, ME)
    with pytest.raises(UploadError):
        s.get(unused, ME)


def test_project_starts_once_when_the_last_clip_lands(client):
    c, m, started = client
    clips = [os.urandom(PART + 5) for _ in range(3)]
    ids = [_open(c, d)[0] for d in clips]
    pid = str(uuid.uuid4())
    body = {"project_id": pid, "session_id": ME, "storyline": "a day out", "upload_ids": ids}
    assert c.post("/api/projects", json=body).status_code == 200
    assert c.post("/api/projects", json=body).status_code == 200      # repeat is harmless
    todo = [(u, d, i) for u, d in zip(ids, clips) for i in range(2)]
    for u, d, i in todo[:-2]:
        _put(c, u, d, i)
    assert c.get("/api/jobs", params={"session_id": ME}).json()["jobs"][0]["status"] == "uploading"
    assert started == []
    ts = [threading.Thread(target=_put, args=(c, *t[:2], t[2])) for t in todo[-2:]]
    [t.start() for t in ts]
    [t.join() for t in ts]
    _wait_for(lambda: started)
    time.sleep(0.1)
    assert started == [pid]
    assert [os.path.exists(p) for p in m._jobs[pid]["clip_paths"]] == [True] * 3
    assert c.get("/api/jobs", params={"session_id": "other"}).json()["jobs"] == []


def test_project_rejects_bad_requests(client):
    c, _, _ = client
    uid, _ = _open(c, b"x" * PART)
    ok = {"project_id": str(uuid.uuid4()), "session_id": ME, "storyline": "s", "upload_ids": [uid]}
    for change in ({"storyline": " "}, {"upload_ids": []}, {"upload_ids": [str(uuid.uuid4())]},
                   {"aspect": "2:1"}, {"project_id": "nope"}, {"session_id": "other"},
                   {"music_upload_id": uid}, {"target_duration_sec": "soon"}):
        assert c.post("/api/projects", json={**ok, **change}).status_code in (400, 404), change


def test_wait_answers_when_the_job_stops(client):
    c, m, _ = client
    pid = str(uuid.uuid4())
    m._jobs[pid] = {"status": "running", "owner_session": ME, "created_at": 1, "events": []}
    threading.Timer(0.5, lambda: m._jobs[pid].update(status="planned")).start()
    r = c.get(f"/api/wait/{pid}", params={"session_id": ME})
    assert r.json() == {"job_id": pid, "status": "planned"}
    assert c.get(f"/api/wait/{pid}", params={"session_id": "other"}).status_code == 404


def test_alerts_go_to_the_owner_and_only_to_push_services(client, monkeypatch):
    import push
    import pywebpush
    c, m, _ = client
    assert len(c.get("/api/push/key").json()["key"]) == 87
    keys = {"p256dh": "k", "auth": "a"}
    for bad in ("http://web.push.apple.com/x", "https://evil.example/x",
                "https://push.apple.com.evil.example/x", "https://127.0.0.1/x"):
        r = c.post("/api/push/subscribe", json={"session_id": ME, "subscription": {"endpoint": bad, "keys": keys}})
        assert r.status_code == 400, bad
    good = {"endpoint": "https://web.push.apple.com/abc", "keys": keys}
    assert c.post("/api/push/subscribe", json={"session_id": ME, "subscription": good}).status_code == 200
    sent = []
    monkeypatch.setattr(pywebpush, "webpush", lambda sub, data, **k: sent.append((sub["endpoint"], json.loads(data))))
    m._jobs["j"] = {"status": "done", "owner_session": ME}
    m._jobs["k"] = {"status": "done", "owner_session": "other"}
    m._alert("j")
    m._alert("k")
    _wait_for(lambda: sent)
    time.sleep(0.1)
    assert [(e, d["job_id"], d["title"]) for e, d in sent] == [(good["endpoint"], "j", "Your video is ready")]
