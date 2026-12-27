"""Who writes the opening title, and changing it afterwards."""
import json

import pytest

import planner
from test_backend_storyboard import _wait, client  # noqa: F401  (client is a fixture)

PLAN = [{"path": "/x/a.mp4", "clip_index": 0, "description": "drummers on a beach at sunset",
         "transcript": "we made it", "emotion": "joyful", "arc_slot": "hook"}]


@pytest.fixture
def ai(monkeypatch):
    """Stands in for the AI: records what it was sent, answers with .titles."""
    class AI:
        titles, sent = [], []

        def __call__(self, messages, api_key, **kw):
            self.sent.append(json.loads(messages[1]["content"]))
            return {"titles": self.titles}
    fake = AI()
    fake.sent = []
    monkeypatch.setattr("llm.chat_json", fake)
    return fake


def test_title_is_based_on_prompt_and_clips(ai):
    ai.titles = ['"Drums At Dusk."']
    assert planner.suggest_title(PLAN, "our Lagos beach trip", "Epic", "key") == "Drums At Dusk"
    sent = ai.sent[0]
    assert sent["users_prompt"] == "our Lagos beach trip"
    assert sent["clips_in_order"][0]["shows"] == "drummers on a beach at sunset"
    assert sent["clips_in_order"][0]["said"] == "we made it"


def test_a_new_title_is_never_a_repeat(ai):
    ai.titles = ["drums at dusk", "We Made It"]
    assert planner.suggest_title(PLAN, "s", None, "key", avoid=["Drums At Dusk"]) == "We Made It"
    ai.titles = ["Drums At Dusk"]
    assert planner.suggest_title(PLAN, "s", None, "key", avoid=["Drums At Dusk"]) is None


@pytest.mark.parametrize("answer", [None, "text", [], [None, ""]])
def test_bad_ai_answers_give_no_title(ai, answer):
    ai.titles = answer
    assert planner.suggest_title(PLAN, "s", None, "key") is None


def test_no_key_no_title():
    assert planner.suggest_title(PLAN, "s", None, None) is None


def test_own_title_is_kept_as_typed():
    assert planner.clip_title("  Tolu \u2013 'Forever'  2026. ") == "Tolu \u2013 'Forever' 2026."
    long = planner.clip_title("word " * 30)
    assert len(long) <= planner.TITLE_MAX and long.endswith("word")


def _start(c, make_clip, **extra):
    clips = [make_clip(f"c{i}.mp4", 320, 180, duration=2.0) for i in range(2)]
    r = c.post("/api/generate", data={
        "clip_paths": json.dumps(clips), "storyline": "beach trip", "target_duration_sec": "3",
        "storyboard": "true", "session_id": "s", **extra})
    assert r.status_code == 200, r.text
    job = r.json()["job_id"]
    _wait(c, job, "s", ("planned",))
    return job


@pytest.mark.integration
def test_ai_title_then_regenerate_then_edit_after_render(client, make_clip, ai, monkeypatch):  # noqa: F811
    c, m = client
    monkeypatch.setattr(m, "_get_env_key", lambda: "key")
    ai.titles = ["First Idea"]
    job = _start(c, make_clip)
    plan = lambda: c.get(f"/api/plan/{job}", params={"session_id": "s"}).json()  # noqa: E731
    assert plan()["title"] == "First Idea" and plan()["show_opening_card"] is True

    items = [{"ref": "c1"}, {"ref": "c0"}]
    ai.titles = ["First Idea", "Second Idea"]
    r = c.post(f"/api/title/{job}", json={"session_id": "s", "items": items, "current": "Typed One"})
    assert r.json() == {"title": "Second Idea"}
    assert [x["shows"] for x in ai.sent[-1]["clips_in_order"]] == ["clip 1", "clip 0"]
    assert "Typed One" in ai.sent[-1]["already_offered"]
    assert plan()["title"] == "Second Idea"       # still there after leaving and coming back

    rendered = []
    real = m.generate_video
    monkeypatch.setattr(m, "generate_video", lambda *a, **k: rendered.append(k["title_text"]) or real(*a, **k))
    c.post(f"/api/render/{job}", json={"session_id": "s", "items": items, "title": "Second Idea"})
    assert _wait(c, job, "s", ("done", "error"))["status"] == "done"

    # finished: a new idea is only used once the video is made again with it
    ai.titles = ["Third Idea"]
    assert c.post(f"/api/title/{job}", json={"session_id": "s", "items": items}).json()["title"] == "Third Idea"
    assert plan()["title"] == "Second Idea"
    c.post(f"/api/render/{job}", json={"session_id": "s", "items": items, "title": "Third Idea"})
    assert _wait(c, job, "s", ("done", "error"))["status"] == "done"
    assert rendered == ["Second Idea", "Third Idea"]

    ai.titles = []
    assert c.post(f"/api/title/{job}", json={"session_id": "s", "items": items}).status_code == 502
    assert c.post(f"/api/title/{job}", json={"session_id": "x", "items": items}).status_code == 404


@pytest.mark.integration
def test_own_title_skips_the_ai(client, make_clip, ai):  # noqa: F811
    c, _ = client
    job = _start(c, make_clip, title_text="My Own Title")
    assert c.get(f"/api/plan/{job}", params={"session_id": "s"}).json()["title"] == "My Own Title"
    assert ai.sent == []


@pytest.mark.integration
def test_no_ai_title_when_the_card_is_off(client, make_clip, ai, monkeypatch):  # noqa: F811
    c, m = client
    monkeypatch.setattr(m, "_get_env_key", lambda: "key")
    _start(c, make_clip, show_opening_card="false")
    assert ai.sent == []
