import json
from unittest.mock import MagicMock, patch

import numpy as np

from scoring import _llm_arc_pass, _parse_seq_key

TX = [{"path": f"/tmp/{c}.mp4", "text": c} for c in "abcde"]
VM = {f"/tmp/{c}.mp4": {"narrative_role": "development", "shot_type": "medium"} for c in "abcde"}
VM["/tmp/c.mp4"]["moments"] = [
    {"start_sec": 0, "end_sec": 3, "description": "m0"},
    {"start_sec": 5, "end_sec": 9, "description": "m1"},
]


def _client(content):
    c = MagicMock()
    c.chat.completions.create.return_value = MagicMock(
        choices=[MagicMock(message=MagicMock(content=json.dumps(content)))])
    return c


def test_parse_seq_key():
    assert _parse_seq_key(3) == (3, None)
    assert _parse_seq_key("3") == (3, None)
    assert _parse_seq_key("3.1") == (3, 1)
    assert _parse_seq_key("x") is None


def test_moment_refs_slots_and_scaled_token_budget():
    client = _client({
        "order": ["2.1", 0, 1, "2.0", 3, 4, "2.9"],
        "dropped": [],
        "weights": {"2.1": 1.8},
        "transitions": {"1": "cut", "2.0": "crossfade"},
        "slots": {"2.1": "hook", "4": "resolution", "3": "climax"},
    })
    extras = {}
    with patch("openai.OpenAI", return_value=client):
        order, weights, transitions = _llm_arc_pass(
            story="s", transcriptions=TX, candidate_indices=[0, 1, 2, 3, 4], api_key="k",
            visual_meta=VM, costs=[3.0] * 5, budget_sec=30.0, rel_scores=np.ones(5),
            music_profile={"drops_sec": [8.0], "peak_energy_sec": 9.0},
            extras_out=extras,
        )
    assert order == [2, 0, 1, 3, 4]
    assert extras["sequence"] == [(2, 1), (0, None), (1, None), (2, 0), (3, None), (4, None)]
    assert extras["item_slots"][(3, None)] == "climax"
    assert extras["item_weights"][(2, 1)] == 1.8
    assert transitions == {1: "cut"}
    kwargs = client.chat.completions.create.call_args.kwargs
    assert kwargs["max_completion_tokens"] >= 500 + 70 * 7
    payload = json.loads(kwargs["messages"][1]["content"])
    assert payload["music"]["drops_sec"] == [8.0]
    assert any("MUSIC" in r for r in payload["rules"])
