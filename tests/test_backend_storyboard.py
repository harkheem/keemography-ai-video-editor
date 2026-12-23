"""End-to-end storyboard flow through the FastAPI app.

AI analysis (_analyze) is stubbed with a deterministic plan so no paid API
is called; the render phase runs the real editor on synthetic clips.
"""
import json
import os
import time

import pytest

pytestmark = pytest.mark.integration


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("JOBS_DIR", str(tmp_path / "jobs"))
    monkeypatch.setenv("FEEDBACK_PATH", str(tmp_path / "fb.jsonl"))
    monkeypatch.setenv("ANALYSIS_CACHE_DIR", str(tmp_path / "cache"))
    from fastapi.testclient import TestClient
    import backend.main as m

    def fake_analyze(job_id, params, api_key):
        from planner import assign_ids, entry_ref
        pool = [{"clip_index": i, "path": p, "narrative_role": "development", "shot_type": "medium",
                 "emotion": "neutral", "visual_score": 0.6, "duration_sec": 3.0,
                 "description": f"clip {i}", "features": {"visual_quality": 0.5 + i / 10},
                 "moments": []} for i, p in enumerate(params["clip_paths"])]
        plan = assign_ids([dict(pool[0]), dict(pool[1])])
        m._set(job_id, plan=plan, pool=pool, ai_plan_refs=[entry_ref(e) for e in plan],
               title="TEST TITLE")

    monkeypatch.setattr(m, "_analyze", fake_analyze)
    return TestClient(m.app), m


def _wait(c, job_id, sid, statuses, timeout=120):
    deadline = time.time() + timeout
    while time.time() < deadline:
        s = c.get(f"/api/status/{job_id}", params={"session_id": sid}).json()
        if s["status"] in statuses:
            return s
        time.sleep(0.2)
    raise AssertionError(f"timed out waiting for {statuses}")


def test_storyboard_edit_render_rate(client, make_clip, tmp_path):
    c, m = client
    clips = [make_clip(f"c{i}.mp4", 640, 360, duration=3.0, freq=300 + 100 * i) for i in range(3)]
    sid = "session-1"
    r = c.post("/api/generate", data={
        "clip_paths": json.dumps(clips), "storyline": "a test story", "target_duration_sec": "4",
        "show_opening_card": "false", "storyboard": "true", "aspect": "auto", "session_id": sid,
    })
    assert r.status_code == 200, r.text
    job_id = r.json()["job_id"]
    _wait(c, job_id, sid, ("planned",))

    plan = c.get(f"/api/plan/{job_id}", params={"session_id": sid}).json()
    assert [p["id"] for p in plan["plan"]] == ["c0", "c1"]
    assert [p["ref"] for p in plan["pool"]] == ["c2"]
    assert c.get(f"/api/plan/{job_id}", params={"session_id": "intruder"}).status_code == 404

    thumb = c.get(f"/api/thumb/{job_id}/c0", params={"session_id": sid})
    assert thumb.status_code == 200 and thumb.headers["content-type"] == "image/jpeg"

    bad = c.post(f"/api/revise/{job_id}", json={"session_id": sid, "items": [{"ref": "c99"}]})
    assert bad.status_code == 400

    edited = c.post(f"/api/revise/{job_id}", json={
        "session_id": sid, "items": [{"ref": "c2"}, {"ref": "c0", "locked": True}]}).json()
    assert [p["id"] for p in edited["plan"]] == ["c2", "c0"]
    assert edited["plan"][1]["locked"] is True

    r = c.post(f"/api/render/{job_id}", json={
        "session_id": sid, "items": [{"ref": "c2"}, {"ref": "c0"}], "title": "My Title"})
    assert r.status_code == 200, r.text
    s = _wait(c, job_id, sid, ("done", "error"))
    assert s["status"] == "done", s
    assert c.get(f"/api/download/{job_id}", params={"session_id": sid}).status_code == 200

    # storyboard edit logged as preference data: c1 removed, c2 added, c0 kept
    rows = [json.loads(l) for l in open(tmp_path / "fb.jsonl")]
    assert {r["src"] for r in rows} == {"storyboard_remove", "storyboard_add", "storyboard_keep"}

    assert c.post(f"/api/feedback/{job_id}", json={"session_id": sid, "rating": "up"}).json()["recorded"] == 2

    # job survives a restart: persisted record on disk
    saved = json.load(open(os.path.join(os.environ["JOBS_DIR"], f"{job_id}.json")))
    assert saved["status"] == "done" and saved["title"] == "My Title"
    assert "api_key" not in json.dumps(saved.get("params", {}))
    c.delete(f"/api/job/{job_id}", params={"session_id": sid})
