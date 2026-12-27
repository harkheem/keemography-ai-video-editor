"""The free AI on this computer, the paid GPT models, and choosing between them."""
import json

import pytest

import app_utils
import llm
import local_ai
import scoring
from test_backend_storyboard import _wait, client  # noqa: F401  (client is a fixture)


class _Reply:
    status_code = 200

    def __init__(self, body):
        self.body = body

    def json(self):
        return self.body

    def raise_for_status(self):
        pass


@pytest.fixture
def ollama(monkeypatch):
    """Stands in for Ollama: records requests, answers with .answer."""
    class Ollama:
        models = ["qwen3.8:27b", "embeddinggemma:latest"]
        answer, done, sent = {"ok": 1}, "stop", []

        def get(self, url, **kw):
            return _Reply({"models": [{"name": n} for n in self.models]})

        def post(self, url, json=None, **kw):  # noqa: A002
            self.sent.append((url, json))
            return _Reply({"message": {"content": _dumps(self.answer)}, "done_reason": self.done})
    fake = Ollama()
    fake.sent = []
    monkeypatch.setattr(local_ai.requests, "get", fake.get)
    monkeypatch.setattr(local_ai.requests, "post", fake.post)
    monkeypatch.setattr(local_ai, "has_whisper", lambda: True)
    return fake


_dumps = json.dumps


@pytest.fixture
def openai(monkeypatch):
    """Stands in for OpenAI: records what it was asked."""
    sent = []

    class Client:
        def __init__(self, api_key=None):
            self.chat = self.completions = self

        def create(self, **kw):
            sent.append(kw)
            msg = type("M", (), {"content": '{"ok": 1}'})
            return type("R", (), {"choices": [type("C", (), {"message": msg})]})
    monkeypatch.setattr("openai.OpenAI", Client)
    return sent


PICTURE = [{"role": "user", "content": [
    {"type": "text", "text": "What is this?"},
    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,QUJD"}}]}]


def test_new_gpt_models_get_the_settings_they_accept(openai):
    llm.chat_json(PICTURE, "sk-x", purpose="vision", max_tokens=900)
    sent = openai[0]
    assert sent["model"] == "gpt-6.3-astra" and sent["reasoning_effort"] == "low"
    assert "temperature" not in sent and "max_tokens" not in sent
    assert sent["max_completion_tokens"] > 900
    llm.chat_json(PICTURE, "sk-x", purpose="arc")
    assert openai[1]["model"] == "gpt-6.2-sol"


@pytest.mark.parametrize("name,thinks", [("gpt-4o", False), ("gpt-4.1", False), ("o4-mini", True),
                                         ("gpt-5.6-sol", True), ("gpt-6.2-sol", True), ("gpt-10", True)])
def test_which_models_think(name, thinks):
    assert llm.is_reasoning_model(name) is thinks


def test_free_ai_gets_pictures_and_never_touches_openai(ollama, openai):
    assert llm.chat_json(PICTURE, local_ai.LOCAL_KEY, schema={"type": "object"}) == {"ok": 1}
    url, body = ollama.sent[0]
    assert url.endswith("/api/chat") and body["model"] == "qwen3.8:27b"
    assert body["messages"][0] == {"role": "user", "content": "What is this?", "images": ["QUJD"]}
    assert body["think"] is False and body["format"] == {"type": "object"}
    assert openai == []


def test_long_prompts_get_a_window_they_fit_in(ollama):
    llm.chat_json([{"role": "user", "content": "x" * 60000}], local_ai.LOCAL_KEY)
    assert ollama.sent[0][1]["options"]["num_ctx"] >= 20000


def test_a_cut_off_answer_is_an_error(ollama):
    ollama.done = "length"
    with pytest.raises(RuntimeError, match="cut off"):
        llm.chat_json(PICTURE, local_ai.LOCAL_KEY)


def test_what_is_missing_is_named(ollama, monkeypatch):
    assert local_ai.problem() is None
    ollama.models = ["embeddinggemma:latest"]
    assert "ollama pull qwen3.8:27b" in local_ai.problem()

    def down(*a, **k):
        raise ConnectionError
    monkeypatch.setattr(local_ai.requests, "get", down)
    assert "Ollama app isn't running" in local_ai.problem()


@pytest.mark.integration
def test_stills_cover_the_whole_clip(make_clip):
    frames = scoring._sample_frames(make_clip("a.mp4", 1280, 720, duration=9.0), 9.0)
    times = [t for _, t in frames]
    assert len(times) == 6 and times == sorted(times)
    assert times[0] < 1 and times[-1] > 8


@pytest.mark.integration
def test_stops_when_no_clip_could_be_looked_at(make_clip, monkeypatch, tmp_path):
    monkeypatch.setenv("ANALYSIS_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    def broken(*a, **k):
        raise RuntimeError("model has been shut down")
    monkeypatch.setattr("llm.chat_json", broken)
    with pytest.raises(RuntimeError, match="couldn't look at any.*shut down"):
        scoring._score_clips_visually([{"path": make_clip("a.mp4", 320, 180)}], "sk-x")


@pytest.mark.integration
def test_speech_is_free_when_installed(make_clip, monkeypatch, tmp_path, openai):
    monkeypatch.setenv("ANALYSIS_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(local_ai, "has_whisper", lambda: True)
    monkeypatch.setattr(local_ai, "load_whisper", lambda: None)
    monkeypatch.setattr(local_ai, "transcribe", lambda p: {
        "text": "hello", "segments": [{"start": 0.1, "end": 0.5, "text": " hello"}],
        "words": [{"start": 0.1, "end": 0.5, "word": " hello"}]})
    out = app_utils.transcribe_videos_with_split([make_clip("a.mp4", 320, 180)], "sk-x")
    assert out[0]["text"] == "hello" and out[0]["words"] == [{"start": 0.1, "end": 0.5, "word": "hello"}]
    assert openai == []


@pytest.mark.integration
def test_choosing_the_engine(client, make_clip, ollama, monkeypatch):  # noqa: F811
    c, m = client
    monkeypatch.delenv("AI_ENGINE", raising=False)
    clips = [make_clip(f"c{i}.mp4", 320, 180, duration=2.0) for i in range(2)]

    def start(**extra):
        return c.post("/api/generate", data={"clip_paths": json.dumps(clips), "storyline": "x",
                                             "storyboard": "true", "session_id": "s",
                                             "show_opening_card": "false", **extra})
    assert c.get("/api/engines").json()["default"] == "mac"
    job = start(engine="mac").json()["job_id"]
    _wait(c, job, "s", ("planned",))
    assert m._ai_key(job) == local_ai.LOCAL_KEY

    monkeypatch.setattr(m, "_get_env_key", lambda: "sk-x")
    job = start(engine="gpt").json()["job_id"]
    _wait(c, job, "s", ("planned",))
    assert m._ai_key(job) == "sk-x"

    # Not ready: say why, never quietly switch to the paid one.
    ollama.models = []
    r = start(engine="mac")
    assert r.status_code == 409 and "ollama pull" in r.json()["detail"]
    assert c.get("/api/engines").json()["default"] == "gpt"
    assert start(engine="banana").status_code == 400
