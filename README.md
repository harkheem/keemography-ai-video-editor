# KEEMOGRAPHY AI Video Editor

Turn a rough set of video clips into a story-driven short edit. Gemini watches every clip, an editorial model arranges the best moments into a story arc timed to your music, you review and tweak the storyboard, and an optional AI review pass watches a draft and fixes weak cuts before the final render.

## How an edit is made

```
clips ──► transcribe (Whisper word timestamps, or Gemini)          ┐
      ──► local probes: motion, audio energy, faces, scene colour  │ cached by clip content
      ──► Gemini video analysis: shots, emotion, quality,          │ (story-agnostic)
          grounded timestamps, distinct "moments" per clip         ┘
      ──► story-fit pass: every clip scored against the story AND each other
      ──► ranking: semantic + vision + sensory + learned user preferences
      ──► arc pass: orders clips/moments into hook → build → climax → resolution,
          climax placed on the music's drop, hard cuts by default
      ──► STORYBOARD (optional): reorder, lock, swap, "make the intro shorter…"
      ──► AI REVIEW (optional): draft render → Gemini critique → revised plan
      ──► render: speech-safe trims, cuts on downbeats, J/L-cuts, face-guided
          reframing, exact target duration, native 4K replay
```

## Architecture

```
┌──────────────────────────────────┐
│  React + Vite + Tailwind (SPA)   │  Clips → Settings → Generate / Storyboard
└────────────────┬─────────────────┘
                 │ REST + SSE
┌────────────────▼─────────────────┐
│  FastAPI backend (uvicorn)       │
│  backend/main.py   jobs (persisted), analyse/render phases, storyboard API
│  scoring.py        vision, story fit, ranking, arc pass → plan entries
│  planner.py        storyboard edits, NL revisions, draft critique, feedback labels
│  editor.py         timeline assembly + render
│  allocation.py     screen-time math (pure)
│  transition.py     effects + deterministic picker (cuts by default)
│  speech.py         word-safe cut points, J/L-cut planning
│  music.py          beats, downbeats, energy, drops, trim window
│  title_card.py     opening title overlay (HyperFrames, plain fallback)
│  render_4k.py      4K proxy workflow + native-res ffmpeg replay
│  gemini_client.py  google-genai with JSON-schema output
│  llm.py            OpenAI JSON calls, model selection by env
│  cache.py          content-addressed analysis cache
│  feedback.py       learns ranking preferences from user edits/ratings
│  app_utils.py      chunked Whisper transcription with timestamps
└──────────────────────────────────┘
```

The FastAPI server also serves the built React frontend, so one container runs everything.

## Features

- **Storyboard review** — before rendering, see the planned sequence as thumbnails with roles, arc slots and durations. Reorder, lock, remove, add clips or individual moments from the unused pool, edit the title, or type a change ("shorter intro, more of the dog") and the editor model revises the plan around your locks.
- **AI review pass** — renders a fast low-res draft, has Gemini watch it and list concrete problems (weak opener, repeated scene, cut mid-gesture, dead stretch), revises the plan, then renders the final cut. The critique is shown with the result.
- **Moments, not clips** — Gemini logs the distinct usable shots inside each clip; the arc pass can use several moments of one long clip as separate, non-adjacent shots.
- **Story fit judged comparatively** — one pass scores all clips against the story together, so relevance is spread out instead of clustered.
- **Music-aware structure** — tempo, bar downbeats and drops are detected. The arc pass places the climax on the drop; the editor snaps that cut onto it and snaps other cuts to downbeats, then beats.
- **Speech-safe cutting** — Whisper word timestamps keep every in/out point out of the middle of a word, preferring sentence ends. Beat snapping and duration correction respect them too.
- **J-cuts and L-cuts** — at hard cuts between dialogue clips, the incoming line can pre-lap under the outgoing shot, or the outgoing phrase can finish under the new shot.
- **Hard cuts by default** — dissolves only for emotional resolution in softer tones, punch-ins only in energetic/epic edits, capped at 30% of cuts, never random.
- **Reframing** — output Auto, 16:9, 9:16, 1:1 or 4:5. Crops centre on detected faces rather than the frame centre, including in the native-4K replay.
- **Story title card** — the opening card uses a short AI-written title (editable in the storyboard), animated with HyperFrames and included in 1080p and 4K output. Drafts, and machines without HyperFrames, get a plain title.
- **Learns from you** — storyboard edits and 👍/👎 ratings are logged as preference data; after enough samples a logistic model adds a bounded bonus to clip ranking.
- **Fast regenerate** — transcripts, vision analysis and local probes are cached by file content, so Regenerate, a new story or a new tone skip the expensive calls.
- **Duration-exact** — knapsack selection, exact waterfill allocation and residual correction land within a fraction of a second of the target (footage permitting).
- **Jobs survive restarts** — job records are persisted; a storyboard interrupted by a restart can still be rendered.
- **URL ingest, chunked uploads, SSE progress, A/B vision comparison, Docker/Railway** — unchanged.

## Requirements

- Python 3.11+, Node.js 18+ (22.19+ for animated titles), FFmpeg on `PATH`
- `GOOGLE_API_KEY` (Gemini video analysis, draft review) and `OPENAI_API_KEY` (Whisper, embeddings, story/arc passes)

```bash
brew install ffmpeg node   # macOS
```

## Local development

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn backend.main:app --reload --port 8000

cd titles && npm ci && cd ..               # animated opening titles
cd frontend && npm install && npm run dev   # http://localhost:5173, proxies /api → :8000
```

Run the tests (ffmpeg required for the integration tests):

```bash
.venv/bin/python -m pytest -q
```

## Environment variables

| Variable | Default | Purpose |
|---|---|---|
| `OPENAI_API_KEY` / `API_KEY` | — | Whisper, embeddings, story plan, story fit, arc pass, revisions |
| `GOOGLE_API_KEY` | — | Gemini video analysis (primary), AI review pass |
| `GEMINI_MODEL` | `gemini-3.8-flash` | Gemini model for analysis and critique |
| `ARC_MODEL` | `gpt-4o` | Arc pass + storyboard revisions — point at your strongest reasoning model |
| `PLAN_MODEL` | `gpt-4o` | Story plan + story-fit scoring |
| `TRANSCRIBER` | `whisper` | `gemini` takes transcripts from the Gemini analysis call instead of Whisper (one fewer provider; segment-level timing only, so J-cuts are coarser) |
| `VISION_WORKERS` | `4` | Concurrent clip analyses |
| `ANALYSIS_CACHE_DIR` | `~/.cache/keemography` | Analysis cache, job records, feedback log |
| `ANALYSIS_CACHE` | `1` | `0` disables the cache |
| `JOBS_DIR` | `<cache>/jobs` | Persisted job records |
| `FEEDBACK_PATH` | `<cache>/feedback.jsonl` | Preference samples |
| `FEEDBACK_MIN_SAMPLES` | `40` | Samples needed before learned ranking kicks in |
| `VISION_AB_COMPARE` | off | Run Gemini and GPT-4o analysis on every job and write a comparison report |

## API reference

| Method | Path | Description |
|---|---|---|
| `POST` | `/api/upload/chunk`, `/api/upload/finalize` | Chunked clip upload |
| `POST` | `/api/uploads` | Start or resume an upload; returns the parts already received |
| `PUT` | `/api/uploads/{id}/parts/{n}` | Send one part (any order, safe to repeat) |
| `POST` | `/api/projects` | Queue a video before its clips arrive; editing starts when the last one lands |
| `GET` | `/api/jobs` | Recent videos for this browser or phone |
| `GET` | `/api/wait/{job_id}` | Answers once the job stops running |
| `GET`/`POST` | `/api/push/key`, `/api/push/subscribe` | "Your video is ready" alerts |
| `POST` | `/api/upload/music` | Upload music; returns analysis with suggested trim and drops |
| `POST` | `/api/fetch-url` | Download a clip from a URL |
| `POST` | `/api/generate` | Start a job. New fields: `storyboard`, `review_pass`, `aspect` |
| `GET` | `/api/plan/{job_id}` | Storyboard: plan cards, unused pool, title, revision notes |
| `GET` | `/api/thumb/{job_id}/{ref}` | JPEG still for a plan/pool item |
| `POST` | `/api/revise/{job_id}` | `{items:[{ref, locked}], instruction}` → revised plan |
| `POST` | `/api/render/{job_id}` | `{items, title, review_pass}` → render the edited plan |
| `POST` | `/api/feedback/{job_id}` | `{rating: "up" \| "down"}` |
| `GET` | `/api/status/{job_id}` | Status, analysis, review critique |
| `GET` | `/api/events/{job_id}` | SSE progress; ends on `done`, `error` or `planned` |
| `GET` | `/api/download/{job_id}` | Finished MP4 |
| `DELETE` | `/api/job/{job_id}` | Delete a job and its files |
| `GET` | `/api/health` | Keys present, transcriber, feedback stats |

Plan items are referenced as `c7` (clip 7's best window) or `c7.m1` (moment 1 of clip 7). Clients never send file paths.

## Troubleshooting

| Symptom | Fix |
|---|---|
| Every clip analysed by "GPT4V", never Gemini | Check `GOOGLE_API_KEY`, and that `GEMINI_MODEL` is a model your key can use. `gemini-2.5-flash` is closed to new users. |
| `insufficient_quota` / `credit_balance_exhausted` in logs | The OpenAI account has no credits. Whisper, embeddings and the arc pass fail and the edit falls back to heuristics. |
| Analysis re-runs on regenerate | Check `ANALYSIS_CACHE` isn't `0` and the cache dir is writable. |
| `No usable clips` | Verify files are valid video, not zero-byte, and not corrupted. |
| Title card missing | MoviePy needs a usable font (`Arial-Bold`); the render continues without it. |
| 4K xfade artifacts | FFmpeg ≥ 5.0; the pipeline normalizes timebase before chaining. |

## Security notes

- Never commit `.env` or API keys. Job records on disk never contain API keys.
- Generation only reads files the server created in its temp dir; storyboard requests reference clips by ref, never by path.
- Uploaded files are swept two hours after their job is evicted.

## Using it from a phone

Serve the editor over HTTPS (for example `tailscale serve --bg 8000`) and open that address on the phone.
Uploads resume after a dropped connection, and a running job can be reopened after the page is closed.
On iPhone, add the page to the Home Screen first to get "video ready" alerts.

`KEEP_HOURS` (default 2) sets how long finished videos stay available.

### iPhone app

`ios/KeemographyEditor.xcodeproj` (iOS 17+, Xcode 16+) uploads clips while the phone is locked.
Open it in Xcode, pick your team under Signing & Capabilities, choose your iPhone and press Run.
On first launch, enter the HTTPS address above.
