import json
from unittest.mock import MagicMock, patch

import pytest

import planner

POOL = [
    {"clip_index": i, "path": f"/tmp/{i}.mp4", "narrative_role": "development",
     "shot_type": "medium", "emotion": "neutral", "duration_sec": 10.0,
     "description": f"clip {i}", "features": {"visual_quality": 0.5},
     "moments": [{"start_sec": 0, "end_sec": 3}, {"start_sec": 5, "end_sec": 8}] if i == 3 else []}
    for i in range(5)
]


def _plan(*idx):
    return planner.assign_ids([dict(POOL[i]) for i in idx])


def _client(content):
    c = MagicMock()
    c.chat.completions.create.return_value = MagicMock(
        choices=[MagicMock(message=MagicMock(content=json.dumps(content)))])
    return c


def test_refs_and_moment_entries():
    assert planner.parse_ref("c3.m1") == (3, 1)
    assert planner.parse_ref("../etc") is None
    e = planner.moment_entry(POOL[3], 1)
    assert (e["trim_start_sec"], e["trim_end_sec"]) == (5.0, 8.0)
    assert planner.entry_ref(e) == "c3.m1"
    assert planner.moment_entry(POOL[3], 9) is None


def test_apply_client_edit_reorders_adds_and_rejects_unknown_refs():
    plan = _plan(0, 1)
    new = planner.apply_client_edit(
        [{"ref": "c1", "locked": True}, {"ref": "c3.m0"}, {"ref": "c0"}], plan, POOL)
    assert [e["id"] for e in new] == ["c1", "c3.m0", "c0"]
    assert new[0]["locked"] is True
    with pytest.raises(ValueError):
        planner.apply_client_edit([{"ref": "/etc/passwd"}], plan, POOL)


def test_revise_plan_respects_locks_and_applies_trims():
    plan = _plan(0, 1, 2)
    plan[0]["locked"] = True
    client = _client({"order": ["c2", "c4", "c1"], "trims": {"c4": [2, 6]}, "notes": "swapped"})
    with patch("openai.OpenAI", return_value=client):
        new, notes = planner.revise_plan(plan, POOL, "swap things", "story", "cinematic", 30, "key")
    assert new[0]["id"] == "c0"          # locked entry kept its slot
    assert [e["id"] for e in new[1:]] == ["c2", "c4", "c1"]
    c4 = new[2]
    assert (c4["trim_start_sec"], c4["trim_end_sec"]) == (2.0, 6.0)
    assert notes == "swapped"


def test_revise_plan_failure_returns_plan_unchanged():
    plan = _plan(0, 1)
    with patch("openai.OpenAI", side_effect=RuntimeError("down")):
        new, notes = planner.revise_plan(plan, POOL, "x", "s", "calm", 30, "key")
    assert new is plan and "failed" in notes.lower()


def test_critique_helpers():
    crit = {"score": 6, "summary": "slow open",
            "issues": [{"position": 0, "time_sec": 1.0, "problem": "weak hook", "suggestion": "replace"}]}
    timeline = [{"index": 0, "entry_id": "c2"}]
    assert planner.needs_revision(crit)
    assert not planner.needs_revision({"score": 9.5, "issues": [{"problem": "x"}]})
    text = planner.critique_to_instruction(crit, timeline)
    assert "ref c2" in text and "weak hook" in text


def test_feedback_labels_from_storyboard_edit(tmp_path, monkeypatch):
    monkeypatch.setenv("FEEDBACK_PATH", str(tmp_path / "fb.jsonl"))
    n = planner.feedback_from_edit(_plan(0, 1), _plan(1, 2), POOL)
    rows = [json.loads(l) for l in open(tmp_path / "fb.jsonl")]
    assert n == 3
    assert sorted((r["src"], r["y"]) for r in rows) == [
        ("storyboard_add", 1), ("storyboard_keep", 1), ("storyboard_remove", 0)]
