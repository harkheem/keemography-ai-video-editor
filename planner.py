# planner.py
"""The edit plan as an editable object: storyboard, revisions, review loop.

A plan is an ordered list of timeline entries (see scoring.score_clips_with_
story). Every entry and every pool clip has a stable REF:

  "c7"     clip 7, its single best window
  "c7.m1"  moment 1 of clip 7 (a distinct shot inside a longer clip)

Refs are what the browser sends back — never file paths — so a client can
only rearrange footage the server already analysed for that job.

This module provides:
  * client_view()        slim, serialisable cards for the storyboard UI
  * apply_client_edit()  rebuild a plan from the user's reordered/locked refs
  * revise_plan()        natural-language edits ("shorter intro, more of the
                         dog") applied by the arc model, respecting locks
  * critique_draft()     Gemini watches a low-res draft and lists problems;
                         those become a revise_plan() instruction
  * feedback_from_edit() / feedback_from_rating() labels for feedback.py
"""

import json
import os
import re
import subprocess
from typing import Dict, List, Optional, Tuple

_REF_RE = re.compile(r"^c(\d+)(?:\.m(\d+))?$")


def entry_ref(e: Dict) -> str:
    ref = f"c{int(e.get('clip_index', 0))}"
    if e.get("moment_index") is not None:
        ref += f".m{int(e['moment_index'])}"
    return ref


def parse_ref(ref: str) -> Optional[Tuple[int, Optional[int]]]:
    m = _REF_RE.match(str(ref or "").strip())
    if not m:
        return None
    return int(m.group(1)), (int(m.group(2)) if m.group(2) is not None else None)


def assign_ids(plan: List[Dict]) -> List[Dict]:
    """Give each plan entry a unique id (= its ref, suffixed if repeated)."""
    seen: Dict[str, int] = {}
    for e in plan:
        ref = entry_ref(e)
        e["ref"] = ref
        seen[ref] = seen.get(ref, 0) + 1
        e["id"] = ref if seen[ref] == 1 else f"{ref}#{seen[ref]}"
        e.setdefault("locked", False)
    return plan


def moment_entry(base: Dict, m: Optional[int]) -> Optional[Dict]:
    """A pool clip as a timeline entry: whole best window, or moment m."""
    e = json.loads(json.dumps(base))  # deep copy, plain JSON types only
    e["segments"] = []
    e["moment_index"] = None
    e["arc_weight"] = None
    e["arc_transition"] = None
    e["arc_slot"] = None
    if m is None:
        return e
    moments = base.get("moments") or []
    if not (0 <= m < len(moments)):
        return None
    mo = moments[m]
    s, en = float(mo["start_sec"]), float(mo["end_sec"])
    ep = base.get("emotional_peak_sec")
    e.update({
        "trim_start_sec": s, "trim_end_sec": en,
        "best_moment_sec": mo.get("best_moment_sec", (s + en) / 2),
        "emotional_peak_sec": ep if (ep is not None and s <= float(ep) <= en) else None,
        "shot_type": mo.get("shot_type") or e.get("shot_type"),
        "emotion": mo.get("emotion") or e.get("emotion"),
        "description": mo.get("description") or e.get("description"),
        "visual_score": float(mo.get("visual_score") or e.get("visual_score") or 0.5),
        "moment_index": m,
    })
    return e


def resolve_ref(ref: str, plan_by_ref: Dict[str, Dict], pool_by_index: Dict[int, Dict]) -> Optional[Dict]:
    """Entry for a ref: the current plan's version if present (keeps arc
    weight/transition/slot), otherwise built fresh from the pool."""
    if ref in plan_by_ref:
        return json.loads(json.dumps(plan_by_ref[ref]))
    pr = parse_ref(ref)
    if not pr or pr[0] not in pool_by_index:
        return None
    return moment_entry(pool_by_index[pr[0]], pr[1])


def planned_seconds(e: Dict, tone: Optional[str]) -> float:
    from scoring import planned_cost
    return round(planned_cost(e, tone), 1)


def thumb_time(e: Dict) -> float:
    for k in ("best_moment_sec", "emotional_peak_sec"):
        if e.get(k) is not None:
            return float(e[k])
    ts, te = e.get("trim_start_sec"), e.get("trim_end_sec")
    if ts is not None and te is not None:
        return (float(ts) + float(te)) / 2
    return float(e.get("duration_sec") or 2.0) / 2


def client_view(e: Dict, tone: Optional[str], include_moments: bool = False) -> Dict:
    v = {
        "id": e.get("id") or entry_ref(e),
        "ref": e.get("ref") or entry_ref(e),
        "name": os.path.basename(e.get("path", "")),
        "role": e.get("narrative_role") or "development",
        "slot": e.get("arc_slot"),
        "shot": e.get("shot_type") or "unknown",
        "emotion": e.get("emotion") or "neutral",
        "description": (e.get("description") or "")[:240],
        "transcript": (e.get("transcript") or "")[:160],
        "seconds": planned_seconds(e, tone),
        "start": e.get("trim_start_sec"),
        "end": e.get("trim_end_sec"),
        "duration": e.get("duration_sec"),
        "visual_score": round(float(e.get("visual_score") or 0.5), 2),
        "transition_in": e.get("arc_transition"),
        "locked": bool(e.get("locked")),
    }
    if include_moments:
        v["moments"] = [
            {"ref": f"{v['ref']}.m{i}", "start": m.get("start_sec"), "end": m.get("end_sec"),
             "description": (m.get("description") or "")[:140]}
            for i, m in enumerate(e.get("moments") or [])
        ] if len(e.get("moments") or []) >= 2 else []
    return v


def unused_pool(plan: List[Dict], pool: List[Dict]) -> List[Dict]:
    used = {int(e.get("clip_index", -1)) for e in plan}
    return [p for p in pool if int(p.get("clip_index", -1)) not in used]


def apply_client_edit(items: List[Dict], plan: List[Dict], pool: List[Dict]) -> List[Dict]:
    """Rebuild the plan from the client's ordered [{ref, locked}] list.

    Unknown refs are rejected (ValueError) — the client can only reference
    clips analysed for this job.
    """
    plan_by_ref = {e.get("id") or entry_ref(e): e for e in plan}
    plan_by_ref.update({entry_ref(e): e for e in plan if entry_ref(e) not in plan_by_ref})
    pool_by_index = {int(p["clip_index"]): p for p in pool if "clip_index" in p}
    new_plan = []
    for it in items:
        ref = str((it or {}).get("ref") or (it or {}).get("id") or "")
        e = resolve_ref(ref, plan_by_ref, pool_by_index)
        if e is None:
            raise ValueError(f"Unknown clip reference: {ref!r}")
        e["locked"] = bool(it.get("locked"))
        new_plan.append(e)
    if not new_plan:
        raise ValueError("The storyboard is empty")
    return assign_ids(new_plan)


def revise_plan(
    plan: List[Dict],
    pool: List[Dict],
    instruction: str,
    story: str,
    tone: Optional[str],
    target_duration_sec: float,
    api_key: Optional[str],
) -> Tuple[List[Dict], str]:
    """Apply a natural-language change request to the plan.

    The arc model sees the current sequence (with lock flags), the unused
    pool (with moment refs), the instruction and the duration budget, and
    returns a new order of refs plus optional per-ref transitions, weights
    and trim windows. Locked entries are pinned to their current positions
    regardless of what the model returns. Returns (new_plan, notes); on any
    failure the plan comes back unchanged with an explanatory note.
    """
    if not api_key:
        return plan, "No OpenAI key — cannot revise automatically."
    if not (instruction or "").strip():
        return plan, "No change requested."
    from llm import chat_json
    from transition import list_available_transitions

    vocab = list_available_transitions()
    current = [{
        "ref": e.get("id") or entry_ref(e),
        "locked": bool(e.get("locked")),
        "role": e.get("narrative_role"), "slot": e.get("arc_slot"),
        "shot": e.get("shot_type"), "emotion": e.get("emotion"),
        "seconds": planned_seconds(e, tone),
        "window": [e.get("trim_start_sec"), e.get("trim_end_sec")],
        "source_seconds": e.get("duration_sec"),
        "desc": (e.get("description") or "")[:200],
        "speech": (e.get("transcript") or "")[:160],
        "transition_in": e.get("arc_transition"),
    } for e in plan]
    spare = []
    for p in unused_pool(plan, pool)[:60]:
        ref = entry_ref(p)
        spare.append({
            "ref": ref, "role": p.get("narrative_role"), "shot": p.get("shot_type"),
            "emotion": p.get("emotion"), "relevance": p.get("story_relevance"),
            "seconds": planned_seconds(p, tone), "source_seconds": p.get("duration_sec"),
            "desc": (p.get("description") or "")[:200],
            "speech": (p.get("transcript") or "")[:120],
            "moments": [{"ref": f"{ref}.m{i}", "start": m.get("start_sec"), "end": m.get("end_sec"),
                         "desc": (m.get("description") or "")[:100]}
                        for i, m in enumerate(p.get("moments") or [])] if len(p.get("moments") or []) >= 2 else [],
        })
    payload = {
        "task": "Revise this video edit according to the request.",
        "request": instruction.strip()[:1500],
        "story": (story or "")[:800],
        "tone": tone or "cinematic",
        "duration_budget_sec": round(float(target_duration_sec) * 1.15, 1),
        "current_sequence": current,
        "unused_clips": spare,
        "rules": [
            "Return the COMPLETE new sequence in 'order' as refs from current_sequence or unused_clips "
            "(moment refs like 'c7.m1' allowed).",
            "Entries with locked=true must keep their exact position and ref.",
            "Make only the changes the request implies; keep everything else as it is.",
            "Keep summed 'seconds' near duration_budget_sec unless the request is about length.",
            "Optional 'trims' {ref: [start, end]} adjust a clip's source window (seconds, within "
            "source_seconds, at least 1.5 s long) — use for 'cut earlier/later', 'shorter shot' requests.",
            "Optional 'transitions' {ref: name} for the cut INTO that ref; mostly 'cut'.",
            "Optional 'weights' {ref: 0.4-2.0} for relative screen time.",
            "'notes': one or two sentences describing what you changed.",
        ],
        "transition_vocab": vocab,
        "format": {"order": ["ref"], "trims": {}, "transitions": {}, "weights": {}, "notes": "string"},
    }
    try:
        parsed = chat_json(
            [{"role": "system", "content": "You are a professional video editor. Output strict JSON only."},
             {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}],
            api_key=api_key, purpose="arc", max_tokens=min(6000, 400 + 60 * (len(current) + len(spare))),
        )
    except Exception as e:
        return plan, f"Revision failed: {e!r}"

    plan_by_ref = {}
    for e in plan:
        plan_by_ref[e.get("id") or entry_ref(e)] = e
        plan_by_ref.setdefault(entry_ref(e), e)
    pool_by_index = {int(p["clip_index"]): p for p in pool if "clip_index" in p}
    proposed: List[Dict] = []
    seen = set()
    for ref in parsed.get("order") or []:
        ref = str(ref)
        if ref in seen:
            continue
        e = resolve_ref(ref, plan_by_ref, pool_by_index)
        if e is None:
            continue
        seen.add(ref)
        proposed.append(e)
    if not proposed:
        return plan, "The editor model returned no usable sequence — plan unchanged."

    # Pin locked entries to their original slots.
    locked = {i: e for i, e in enumerate(plan) if e.get("locked")}
    locked_ids = {(e.get("id") or entry_ref(e)) for e in locked.values()}
    free = [e for e in proposed if (e.get("id") or entry_ref(e)) not in locked_ids]
    final: List[Dict] = []
    total = len(free) + len(locked)
    fi = 0
    for pos in range(total):
        if pos in locked:
            final.append(json.loads(json.dumps(locked[pos])))
        elif fi < len(free):
            final.append(free[fi])
            fi += 1
    final += free[fi:]

    trims = parsed.get("trims") or {}
    transitions = parsed.get("transitions") or {}
    weights = parsed.get("weights") or {}
    for e in final:
        key_opts = [e.get("id"), e.get("ref"), entry_ref(e)]
        if e.get("locked"):
            continue
        for k in key_opts:
            if k in trims and isinstance(trims[k], (list, tuple)) and len(trims[k]) == 2:
                try:
                    s, en = float(trims[k][0]), float(trims[k][1])
                    dur = float(e.get("duration_sec") or en)
                    s, en = max(0.0, s), min(dur, en)
                    if en - s >= 1.5:
                        e["trim_start_sec"], e["trim_end_sec"] = s, en
                        e["best_moment_sec"] = (s + en) / 2
                        e["segments"] = []
                except (TypeError, ValueError):
                    pass
            if k in transitions and str(transitions[k]).lower() in vocab:
                e["arc_transition"] = str(transitions[k]).lower()
            if k in weights:
                try:
                    e["arc_weight"] = max(0.2, min(2.5, float(weights[k])))
                except (TypeError, ValueError):
                    pass
    notes = str(parsed.get("notes") or "Plan revised.")[:400]
    return assign_ids(final), notes


TITLE_MAX = 60


def clip_title(text) -> str:
    """A title the user typed: one line, cut between words if it's too long."""
    t = " ".join(str(text or "").split())
    if len(t) > TITLE_MAX:
        t = t[:TITLE_MAX + 1].rsplit(" ", 1)[0][:TITLE_MAX]
    return t


def _tidy_ai_title(text) -> str:
    """Models add quotes, dashes and full stops however they are asked not to."""
    t = re.sub(r"[\u2013\u2014]", " ", str(text or ""))
    return clip_title(t).strip(" \"'\u201c\u201d\u2018\u2019.,:;-")


def suggest_title(plan: List[Dict], story: str, tone: Optional[str], api_key: Optional[str],
                  avoid: Optional[List[str]] = None) -> Optional[str]:
    """An opening title drawn from the user's prompt and what the analysis found
    in the clips that made the edit. *avoid* lists titles already offered.
    Returns None if the model is unavailable or has nothing new."""
    if not api_key:
        return None
    from llm import chat_json

    used = [t for t in map(clip_title, avoid or []) if t]
    payload = {
        "task": "Write the opening title for this finished video edit.",
        "users_prompt": (story or "")[:1500],
        "tone": tone or "cinematic",
        "clips_in_order": [{
            "part": e.get("arc_slot") or e.get("narrative_role"),
            "emotion": e.get("emotion"),
            "shows": (e.get("description") or "")[:200],
            "said": (e.get("transcript") or "")[:160],
        } for e in plan[:40]],
        "already_offered": used[-20:],
        "rules": [
            "Base every title on both the user's prompt and what the clips actually show or say.",
            "If the prompt says what the title should be, use that.",
            "2 to 5 words. Specific to this video, not a line that would fit any video.",
            "Never invent a name, place, date or event that is not in the prompt or the clips.",
            "Title Case. No quotes, emoji, hashtags, dashes or closing punctuation.",
            "Give 4 clearly different titles, best first, none the same as or close to already_offered.",
        ],
        "format": {"titles": ["string"]},
    }
    try:
        parsed = chat_json(
            [{"role": "system", "content": "You title short films. Output strict JSON only."},
             {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}],
            api_key=api_key, purpose="arc", max_tokens=200, temperature=0.9 if used else 0.5,
        )
    except Exception as e:
        print(f"⚠️ [TITLE] Could not get a title from the AI: {e!r}")
        return None
    titles = parsed.get("titles")
    seen = {t.lower() for t in used}
    for t in map(_tidy_ai_title, titles if isinstance(titles, list) else []):
        if t and t.lower() not in seen:
            return t
    return None


_CRITIQUE_SCHEMA = {
    "type": "object",
    "properties": {
        "score": {"type": "number"},
        "summary": {"type": "string"},
        "issues": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "position": {"type": "integer"},
                    "time_sec": {"type": "number"},
                    "problem": {"type": "string"},
                    "suggestion": {"type": "string"},
                },
                "required": ["position", "time_sec", "problem", "suggestion"],
            },
        },
    },
    "required": ["score", "summary", "issues"],
}


def critique_draft(draft_path: str, timeline: List[Dict], story: str, tone: Optional[str],
                   google_api_key: Optional[str]) -> Optional[Dict]:
    """Have Gemini watch the draft render and list concrete editorial problems."""
    if not google_api_key or not draft_path or not os.path.exists(draft_path):
        return None
    from gemini_client import video_json
    shots = "\n".join(
        f"  #{t['index']} [{t['timeline_start']:.1f}-{t['timeline_end']:.1f}s] ref={t.get('entry_id')} "
        f"role={t.get('narrative_role')} — {t.get('description', '')[:120]}"
        for t in timeline
    )
    prompt = (
        "You are a demanding senior editor reviewing a rough cut of a short-form video.\n"
        f"Story brief: {(story or '')[:800]}\nTone: {tone or 'cinematic'}\n"
        f"Shot list (timeline seconds):\n{shots}\n\n"
        "Watch the whole cut with sound. Report only concrete, fixable problems, such as: a weak or "
        "slow opening; the climax not landing; a repeated or near-identical scene; a cut in the middle "
        "of a gesture, word or action; a dead or boring stretch; jarring shot-size jumps; music and "
        "picture energy fighting; an ending that doesn't resolve.\n"
        "For each issue give the shot position (#), the timeline second, the problem, and a specific "
        "fix (drop / replace with something stronger / move earlier or later / trim earlier or later / "
        "shorten / lengthen). score: 0-10 for the cut as a whole. Return only JSON."
    )
    try:
        parsed = video_json(draft_path, prompt, google_api_key, schema=_CRITIQUE_SCHEMA)
    except Exception as e:
        print(f"⚠️ [REVIEW] Draft critique failed: {e}")
        return None
    issues = []
    for it in parsed.get("issues") or []:
        if isinstance(it, dict) and str(it.get("problem") or "").strip():
            issues.append({
                "position": it.get("position"),
                "time_sec": it.get("time_sec"),
                "problem": str(it.get("problem"))[:300],
                "suggestion": str(it.get("suggestion") or "")[:300],
            })
    try:
        score = float(parsed.get("score"))
    except (TypeError, ValueError):
        score = None
    return {"score": score, "summary": str(parsed.get("summary") or "")[:600], "issues": issues[:12]}


def critique_to_instruction(critique: Dict, timeline: List[Dict]) -> str:
    """Turn a critique into a revise_plan() request that names entries by ref."""
    by_pos = {t["index"]: t for t in timeline}
    lines = ["A reviewer watched the draft cut and found these problems. Fix them:"]
    for it in critique.get("issues") or []:
        t = by_pos.get(it.get("position"))
        ref = f" (ref {t.get('entry_id')})" if t and t.get("entry_id") else ""
        lines.append(f"- Shot #{it.get('position')}{ref} at {it.get('time_sec')}s: "
                     f"{it.get('problem')} → {it.get('suggestion')}")
    if critique.get("summary"):
        lines.append(f"Overall: {critique['summary']}")
    return "\n".join(lines)


def needs_revision(critique: Optional[Dict], threshold: float = 8.5) -> bool:
    if not critique or not critique.get("issues"):
        return False
    score = critique.get("score")
    return score is None or score < threshold


def feedback_from_edit(ai_plan: List[Dict], final_plan: List[Dict], pool: List[Dict]) -> int:
    """Log storyboard edits as preference labels. Returns samples written."""
    import feedback
    by_idx = {int(p["clip_index"]): p for p in pool if "clip_index" in p}
    ai = {int(e.get("clip_index", -1)) for e in ai_plan}
    fin = {int(e.get("clip_index", -1)) for e in final_plan}
    n = 0
    n += feedback.record([by_idx[i] for i in ai - fin if i in by_idx], 0, 1.0, "storyboard_remove")
    n += feedback.record([by_idx[i] for i in fin - ai if i in by_idx], 1, 1.0, "storyboard_add")
    n += feedback.record([by_idx[i] for i in ai & fin if i in by_idx], 1, 0.3, "storyboard_keep")
    return n


def feedback_from_rating(final_plan: List[Dict], pool: List[Dict], positive: bool) -> int:
    import feedback
    by_idx = {int(p["clip_index"]): p for p in pool if "clip_index" in p}
    items = [by_idx[int(e.get("clip_index", -1))] for e in final_plan
             if int(e.get("clip_index", -1)) in by_idx]
    return feedback.record(items, 1 if positive else 0, 0.5, "rating_up" if positive else "rating_down")


def extract_thumbnail(path: str, t: float, out_path: str, width: int = 320) -> bool:
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-ss", f"{max(0.0, t):.2f}", "-i", path, "-frames:v", "1",
             "-vf", f"scale={width}:-2", "-q:v", "4", out_path],
            capture_output=True, check=True, timeout=30,
        )
        return os.path.exists(out_path) and os.path.getsize(out_path) > 0
    except Exception:
        return False
