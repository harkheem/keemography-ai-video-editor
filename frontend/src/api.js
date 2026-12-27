// src/api.js
// All HTTP calls to the FastAPI backend.

const BASE = '/api'  // proxied in dev; same-origin in prod
// In dev the Vite proxy buffers large bodies — bypass it for uploads.
// In production the frontend IS the backend (same origin), so use relative URL.
const DIRECT = import.meta.env.DEV ? 'http://localhost:8000/api' : '/api'

// ---------------------------------------------------------------------------
// Per-browser session token. Sent with every job-related request so the
// backend can bind jobs to whoever created them — a leaked job_id alone
// isn't enough to view/download/delete someone else's job. Kept in
// localStorage so closing the page doesn't lose access to a running job.
// ---------------------------------------------------------------------------
const SESSION_KEY = 'keemo_session_id'

function getSessionId() {
  let id = localStorage.getItem(SESSION_KEY)
  if (!id) {
    id = sessionStorage.getItem(SESSION_KEY) || crypto.randomUUID()
    localStorage.setItem(SESSION_KEY, id)
  }
  return id
}

const withSession = (path) => `${path}?session_id=${encodeURIComponent(getSessionId())}`

// ---------------------------------------------------------------------------
// Resumable clip uploads. Each file goes up in parts, the server remembers
// which ones it has, and a dropped connection only repeats the current part.
// Choosing the same file again after the page was closed carries on too.
// ---------------------------------------------------------------------------
const PART_SIZE = 16 * 1024 * 1024
const UPLOADS_KEY = 'keemo_uploads'
const GIVE_UP_MS = 10 * 60 * 1000   // this long without any progress while awake

const sleep = (ms) => new Promise((r) => setTimeout(r, ms))

function uploadIdFor(file) {
  let known = {}
  try { known = JSON.parse(localStorage.getItem(UPLOADS_KEY)) || {} } catch {}
  const key = `${file.name}|${file.size}`
  if (!known[key]) {
    known[key] = crypto.randomUUID()
    localStorage.setItem(UPLOADS_KEY, JSON.stringify(Object.fromEntries(Object.entries(known).slice(-200))))
  }
  return known[key]
}

// Resolves once the page is on screen and online again.
async function untilAwake() {
  while (document.visibilityState !== 'visible' || navigator.onLine === false) await sleep(500)
}

function sendPart(url, blob, onLoaded) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest()
    xhr.open('PUT', url)
    xhr.timeout = 5 * 60 * 1000
    xhr.upload.onprogress = (e) => onLoaded(e.loaded)
    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) return resolve()
      let detail = `${xhr.status} ${xhr.statusText}`
      try { detail = JSON.parse(xhr.responseText).detail || detail } catch {}
      const err = new Error(`Upload failed: ${detail}`)
      // Anything else (bad gateway, dropped connection) is worth another go.
      err.fatal = [400, 404, 409, 413, 507].includes(xhr.status)
      reject(err)
    }
    xhr.onerror = xhr.ontimeout = xhr.onabort = () => reject(new Error('Upload failed: connection lost'))
    xhr.send(blob)
  })
}

// Runs `fn` until it works. Time spent asleep doesn't count against it.
async function retrying(fn, onWaiting) {
  let failingFor = 0
  for (let attempt = 0; ; attempt++) {
    await untilAwake()
    try {
      const out = await fn()
      onWaiting(false)
      return out
    } catch (e) {
      if (e.fatal || failingFor > GIVE_UP_MS) throw e
      onWaiting(true)
      const wait = Math.min(1000 * 2 ** attempt, 15000)
      failingFor += wait
      await sleep(wait)
    }
  }
}

async function openUpload(file) {
  const res = await fetch(`${DIRECT}/uploads`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      upload_id: uploadIdFor(file), filename: file.name, size: file.size,
      part_size: PART_SIZE, session_id: getSessionId(),
    }),
  })
  if (!res.ok) {
    const detail = await res.json().catch(() => ({}))
    const err = new Error(detail.detail || `Upload failed: ${res.statusText}`)
    err.fatal = res.status < 500 || res.status === 507
    throw err
  }
  return res.json()
}

// Keeps the phone's screen on while clips upload (where supported).
async function keepAwake() {
  let lock = null
  let stopped = false
  const take = async () => {
    if (stopped || document.visibilityState !== 'visible') return
    try {
      const l = await navigator.wakeLock?.request('screen')
      if (stopped) l?.release()
      else lock = l
    } catch {}
  }
  document.addEventListener('visibilitychange', take)
  await take()
  return () => {
    stopped = true
    document.removeEventListener('visibilitychange', take)
    lock?.release().catch(() => {})
  }
}

export async function uploadClips(files, onProgress, onWaiting = () => {}) {
  const list = Array.from(files)
  const totalBytes = list.reduce((s, f) => s + f.size, 0)
  let finished = 0
  const clips = []
  const report = (extra = 0) => {
    const done = Math.min(totalBytes, finished + extra)
    onProgress?.(Math.min(99, Math.floor((done / totalBytes) * 100)), done, totalBytes)
  }
  const release = await keepAwake()
  try {
    for (const file of list) {
      const state = await retrying(() => openUpload(file), onWaiting)
      const have = new Set(state.received)
      const sizeOf = (i) => Math.min(PART_SIZE, file.size - i * PART_SIZE)
      have.forEach((i) => { finished += sizeOf(i) })
      report()
      for (let i = 0; i < state.total; i++) {
        if (have.has(i)) continue
        const start = i * PART_SIZE
        const url = withSession(`${DIRECT}/uploads/${state.upload_id}/parts/${i}`)
        await retrying(() => sendPart(url, file.slice(start, start + sizeOf(i)), report), onWaiting)
        finished += sizeOf(i)
        report()
      }
      clips.push({ upload_id: state.upload_id, name: file.name, path: state.path, size: file.size })
    }
  } finally {
    release()
  }
  onProgress?.(100, totalBytes, totalBytes)
  return { clips }
}

// Drops clips the server no longer has (used when restoring an unfinished draft).
export async function stillUploaded(clips) {
  const checks = await Promise.all(clips.map(async (c) => {
    if (!c.upload_id) return false
    const res = await fetch(withSession(`${BASE}/uploads/${c.upload_id}`))
    return res.ok && (await res.json()).complete
  }))
  return clips.filter((_, i) => checks[i])
}

export async function listJobs() {
  const res = await fetch(withSession(`${BASE}/jobs`))
  return res.ok ? (await res.json()).jobs : []
}

// ---------------------------------------------------------------------------
// Alerts when a video is ready, even with the page closed
// ---------------------------------------------------------------------------
export const alertsSupported = () =>
  'serviceWorker' in navigator && 'PushManager' in window && 'Notification' in window

export async function alertsOn() {
  if (!alertsSupported() || Notification.permission !== 'granted') return false
  const reg = await navigator.serviceWorker.getRegistration()
  return !!(await reg?.pushManager.getSubscription())
}

export async function turnOnAlerts() {
  // Asked first: iPhone only allows this straight after a tap.
  if ((await Notification.requestPermission()) !== 'granted') {
    throw new Error('Alerts are turned off for this app in your phone settings.')
  }
  await navigator.serviceWorker.register('/sw.js')
  const reg = await navigator.serviceWorker.ready
  const res = await fetch(`${BASE}/push/key`)
  if (!res.ok) throw new Error('The editor could not set up alerts.')
  const { key } = await res.json()
  const raw = atob(key.replace(/-/g, '+').replace(/_/g, '/'))
  const subscription = await reg.pushManager.subscribe({
    userVisibleOnly: true,
    applicationServerKey: Uint8Array.from(raw, (c) => c.charCodeAt(0)),
  })
  const saved = await fetch(`${BASE}/push/subscribe`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ session_id: getSessionId(), subscription }),
  })
  if (!saved.ok) throw new Error('The editor could not set up alerts.')
}

// ---------------------------------------------------------------------------
// Upload background music
// ---------------------------------------------------------------------------
export async function uploadMusic(file, targetDurationSec) {
  const form = new FormData()
  form.append('file', file)
  // Lets the backend suggest a trim window matching the user's actual target
  // (it used to always analyze for a hardcoded 45s edit).
  if (targetDurationSec != null) form.append('target_duration_sec', String(targetDurationSec))
  const res = await fetch(`${BASE}/upload/music`, { method: 'POST', body: form })
  if (!res.ok) throw new Error(`Music upload failed: ${res.statusText}`)
  return res.json() // { name, path, size, analysis }
}

// ---------------------------------------------------------------------------
// Fetch a video from a URL
// ---------------------------------------------------------------------------
export async function fetchUrl(url) {
  const res = await fetch(`${BASE}/fetch-url`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ url }),
  })
  if (!res.ok) {
    const detail = await res.json().catch(() => ({}))
    throw new Error(detail.detail || `Fetch failed: ${res.statusText}`)
  }
  return res.json() // { name, path, size }
}

// ---------------------------------------------------------------------------
// Start a generation job
// ---------------------------------------------------------------------------
export async function startGenerate(params) {
  const form = new FormData()
  form.append('clip_paths', JSON.stringify(params.clipPaths))
  form.append('storyline', params.storyline)
  form.append('tone', params.tone)
  form.append('target_duration_sec', String(params.targetDurationSec))
  form.append('transition_duration', String(params.transitionDuration))
  form.append('mix_original_audio', String(params.mixOriginalAudio))
  form.append('show_opening_card', String(params.showOpeningCard))
  if (params.musicPath) form.append('music_path', params.musicPath)
  form.append('music_start_sec', String(params.musicStartSec ?? 0))
  if (params.musicEndSec != null) form.append('music_end_sec', String(params.musicEndSec))
  form.append('priority_keywords', params.priorityKeywords || '')
  form.append('exclude_keywords', params.excludeKeywords || '')
  if (params.apiKey) form.append('api_key', params.apiKey)
  form.append('storyboard', String(!!params.storyboard))
  form.append('review_pass', String(!!params.reviewPass))
  form.append('aspect', params.aspect || 'auto')
  form.append('title_text', params.titleText || '')
  form.append('engine', params.engine || '')
  form.append('session_id', getSessionId())

  const res = await fetch(`${BASE}/generate`, { method: 'POST', body: form })
  if (!res.ok) {
    const detail = await res.json().catch(() => ({}))
    throw new Error(detail.detail || `Generate failed: ${res.statusText}`)
  }
  return res.json() // { job_id }
}

// ---------------------------------------------------------------------------
// Poll job status (used when SSE is unavailable)
// ---------------------------------------------------------------------------
export async function pollStatus(jobId) {
  const res = await fetch(`${BASE}/status/${jobId}?session_id=${getSessionId()}`)
  if (!res.ok) {
    const err = new Error(res.status === 404 ? 'This video is no longer on the server.' : `Status check failed: ${res.statusText}`)
    err.gone = res.status === 404
    throw err
  }
  return res.json() // { status, progress, message, error, has_result, clip_analysis }
}

// ---------------------------------------------------------------------------
// SSE stream for live progress
// ---------------------------------------------------------------------------
export function streamEvents(jobId, onEvent, onDone, onError) {
  // EventSource can't send custom headers, so the session token travels as a
  // query param here (same mechanism api.js uses everywhere else for job auth).
  const es = new EventSource(`${BASE}/events/${jobId}?session_id=${getSessionId()}`)
  let closed = false

  const close = () => {
    closed = true
    es.close()
  }

  es.onmessage = (e) => {
    try {
      const data = JSON.parse(e.data)
      if (data.done) {
        close()
        onDone(data)
      } else if (data.error && !data.progress) {
        close()
        onError(new Error(data.error))
      } else {
        onEvent(data)
      }
    } catch {
      // non-JSON frame, ignore
    }
  }
  es.onerror = () => {
    if (closed) return  // server closed stream after done — not a real error
    close()
    onError(new Error('Cannot reach backend server. Make sure it is running.'))
  }
  return close
}

// ---------------------------------------------------------------------------
// Download URL
// ---------------------------------------------------------------------------
export function downloadUrl(jobId) {
  return `${BASE}/download/${jobId}?session_id=${getSessionId()}`
}

// ---------------------------------------------------------------------------
// Delete a job and its output file
// ---------------------------------------------------------------------------
export async function deleteJob(jobId) {
  const res = await fetch(`${BASE}/job/${jobId}?session_id=${getSessionId()}`, { method: 'DELETE' })
  if (!res.ok) throw new Error(`Delete failed: ${res.statusText}`)
  return res.json() // { deleted }
}

// ---------------------------------------------------------------------------
// Storyboard: fetch the plan, revise it, render it, rate the result
// ---------------------------------------------------------------------------
async function jsonOrThrow(res, what) {
  if (!res.ok) {
    const detail = await res.json().catch(() => ({}))
    throw new Error(detail.detail || `${what} failed: ${res.statusText}`)
  }
  return res.json()
}

export async function getPlan(jobId) {
  const res = await fetch(`${BASE}/plan/${jobId}?session_id=${getSessionId()}`)
  return jsonOrThrow(res, 'Loading storyboard') // { plan, pool, title, target_duration_sec, notes, review }
}

export function thumbUrl(jobId, ref) {
  return `${BASE}/thumb/${jobId}/${encodeURIComponent(ref)}?session_id=${getSessionId()}`
}

const toItems = (items) => items.map((it) => ({ ref: it.id || it.ref, locked: !!it.locked }))

export async function revisePlan(jobId, items, instruction) {
  const res = await fetch(`${BASE}/revise/${jobId}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ session_id: getSessionId(), items: toItems(items), instruction }),
  })
  return jsonOrThrow(res, 'Revision')
}

// Which AI can edit right now: the free one on the Mac, or paid GPT.
export async function getEngines() {
  return jsonOrThrow(await fetch(`${BASE}/engines`), 'Checking the AI')
}

export async function suggestTitle(jobId, items, current) {
  const res = await fetch(`${BASE}/title/${jobId}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ session_id: getSessionId(), items: toItems(items), current }),
  })
  return (await jsonOrThrow(res, 'New title')).title
}

export async function renderPlan(jobId, items, { title, reviewPass } = {}) {
  const res = await fetch(`${BASE}/render/${jobId}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      session_id: getSessionId(), items: toItems(items), title, review_pass: !!reviewPass,
    }),
  })
  return jsonOrThrow(res, 'Render')
}

export async function sendFeedback(jobId, rating) {
  const res = await fetch(`${BASE}/feedback/${jobId}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ session_id: getSessionId(), rating }),
  })
  return jsonOrThrow(res, 'Feedback')
}

// ---------------------------------------------------------------------------
// Health check
// ---------------------------------------------------------------------------
export async function healthCheck() {
  const res = await fetch(`${BASE}/health`)
  return res.ok ? res.json() : null
}
