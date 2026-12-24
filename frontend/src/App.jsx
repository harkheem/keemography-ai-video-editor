import { useState, useRef, useCallback, useEffect } from 'react'
import {
  uploadClips,
  uploadMusic,
  fetchUrl,
  startGenerate,
  pollStatus,
  streamEvents,
  downloadUrl,
  getPlan,
  thumbUrl,
  revisePlan,
  renderPlan,
  sendFeedback,
  stillUploaded,
  listJobs,
  alertsSupported,
  alertsOn,
  turnOnAlerts,
} from './api'

// Set when this page is shown inside the iPhone app, which picks and uploads
// clips itself and only uses the page for the storyboard and the result.
const nativeApp = window.webkit?.messageHandlers?.keemo

const JOB_KEY = 'keemo_current_job'
const DRAFT_KEY = 'keemo_draft'

function readJson(key) {
  try { return JSON.parse(localStorage.getItem(key)) } catch { return null }
}

// ─── tiny helpers ───────────────────────────────────────────────────────────

function fmtBytes(b) {
  if (b < 1024) return `${b} B`
  if (b < 1024 * 1024) return `${(b / 1024).toFixed(1)} KB`
  return `${(b / (1024 * 1024)).toFixed(1)} MB`
}

function Label({ children }) {
  return (
    <p className="text-[0.62rem] font-bold tracking-[0.22em] uppercase text-[#e63939] mb-1">
      {children}
    </p>
  )
}

function SecTitle({ children }) {
  return (
    <p className="text-[0.97rem] font-bold text-white mb-3">{children}</p>
  )
}

function Divider() {
  return <hr className="border-none border-t border-[#181818] my-5" />
}

function Panel({ children, className = '' }) {
  return (
    <div
      className={`bg-white/[0.026] border border-white/[0.07] rounded-2xl p-5 mb-3 ${className}`}
    >
      {children}
    </div>
  )
}

function Btn({ onClick, disabled, primary, danger, children, className = '' }) {
  let base =
    'px-4 py-2 rounded-xl font-semibold text-sm border transition-all cursor-pointer select-none '
  if (primary)
    base +=
      'bg-gradient-to-br from-[#b52828] to-[#e63939] border-transparent text-white font-extrabold text-[1.05rem] shadow-[0_4px_22px_rgba(230,57,57,0.38)] hover:shadow-[0_6px_30px_rgba(230,57,57,0.58)] active:scale-95 '
  else if (danger)
    base +=
      'bg-transparent border-[#3a1010] text-[#e63939] hover:bg-[#1a0808] hover:border-[#e63939] '
  else
    base +=
      'bg-[#111] border-[#252525] text-[#ddd] hover:border-[#e63939] hover:text-white hover:bg-[#1a0808] '
  return (
    <button
      onClick={onClick}
      disabled={disabled}
      className={base + (disabled ? 'opacity-40 cursor-not-allowed ' : '') + className}
    >
      {children}
    </button>
  )
}

function Input({ value, onChange, placeholder, type = 'text', className = '' }) {
  return (
    <input
      type={type}
      value={value}
      onChange={onChange}
      placeholder={placeholder}
      className={
        'w-full bg-[#0d0d0d] border border-[#242424] rounded-xl px-3 py-2 text-[0.9rem] text-[#f0f0f0] ' +
        'placeholder-[#3c3c3c] focus:outline-none focus:border-[#e63939] focus:ring-1 focus:ring-[#e63939]/20 ' +
        className
      }
    />
  )
}

function Textarea({ value, onChange, placeholder, rows = 4 }) {
  return (
    <textarea
      rows={rows}
      value={value}
      onChange={onChange}
      placeholder={placeholder}
      className={
        'w-full bg-[#0d0d0d] border border-[#242424] rounded-xl px-3 py-2 text-[0.9rem] text-[#f0f0f0] ' +
        'placeholder-[#3c3c3c] focus:outline-none focus:border-[#e63939] focus:ring-1 focus:ring-[#e63939]/20 ' +
        'resize-none'
      }
    />
  )
}

// ─── Upload drop zone ────────────────────────────────────────────────────────

function UploadZone({ clips, onAdd, onRemove }) {
  const inputRef = useRef()
  const [dragging, setDragging] = useState(false)
  const [uploading, setUploading] = useState(false)
  const [reading, setReading] = useState(false)   // true while resolving iOS file metadata
  const [uploadPct, setUploadPct] = useState(0)
  const [uploadLoaded, setUploadLoaded] = useState(0)
  const [uploadTotal, setUploadTotal] = useState(0)
  const [error, setError] = useState('')
  const [waiting, setWaiting] = useState(false)   // connection lost, retrying by itself
  // Staged files: selected by user but not yet uploaded
  const [pending, setPending] = useState([])

  const isVideo = (f) =>
    ['video/mp4', 'video/quicktime', 'video/x-msvideo', 'video/webm', 'video/x-matroska'].includes(f.type) ||
    /\.(mp4|mov|avi|mkv|webm|mpeg4)$/i.test(f.name)

  // Add files to the staging queue — does NOT start upload.
  // Uses setTimeout(0) so the "Reading…" state renders BEFORE we touch
  // File.size / File.name, which can block the main thread on iOS when
  // files are sourced from iCloud or the Photos library.
  const stageFiles = useCallback((files) => {
    const raw = Array.from(files)
    if (!raw.length) return
    setError('')
    setReading(true)
    if (inputRef.current) inputRef.current.value = ''

    setTimeout(() => {
      try {
        const videoFiles = raw.filter(isVideo)
        if (!videoFiles.length) {
          setError('Please select MP4, MOV, AVI, MKV, or WebM files.')
          return
        }
        setPending((prev) => {
          const existing = new Set(prev.map((f) => f.name + f.size))
          const fresh = videoFiles.filter((f) => !existing.has(f.name + f.size))
          return [...prev, ...fresh]
        })
      } finally {
        setReading(false)
      }
    }, 0)
  }, [])

  // Actually upload all staged files
  const startUpload = useCallback(async () => {
    if (!pending.length) return
    setError('')
    setUploading(true)
    setUploadPct(0)
    setUploadLoaded(0)
    setUploadTotal(0)
    try {
      const result = await uploadClips(pending, (pct, loaded, total) => {
        setUploadPct(pct)
        setUploadLoaded(loaded)
        setUploadTotal(total)
      }, setWaiting)
      onAdd(result.clips)
      setPending([])
    } catch (e) {
      setError(e.message)
    } finally {
      setUploading(false)
      setWaiting(false)
      setUploadPct(0)
    }
  }, [pending, onAdd])

  return (
    <div>
      {/* Drop / click zone */}
      <div
        onClick={() => !uploading && !reading && inputRef.current.click()}
        onDragOver={(e) => { e.preventDefault(); setDragging(true) }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => { e.preventDefault(); setDragging(false); stageFiles(e.dataTransfer.files) }}
        className={
          'border-2 border-dashed rounded-2xl p-6 text-center cursor-pointer transition-all ' +
          (dragging ? 'border-[#e63939] bg-[#1a0808]' : 'border-[#252525] bg-[#0a0a0a] hover:border-[#e63939]/60')
        }
      >
        {/* Specific MIME types let iOS match files without triggering transcoding.
            video/* causes iOS to transcode — individual types do not. */}
        <input
          ref={inputRef}
          type="file"
          multiple
          accept="video/mp4,video/quicktime,video/x-msvideo,video/webm,video/x-matroska,.mp4,.mov,.avi,.mkv,.webm,.mpeg4"
          onChange={(e) => stageFiles(e.target.files)}
          className="hidden"
        />
        {uploading ? (
          <div className="space-y-2">
            <div className="flex justify-between text-xs text-[#888] mb-1">
              <span>{waiting ? 'Connection lost, trying again…' : `Uploading… ${uploadPct}%`}</span>
              <span>{uploadTotal > 0 ? `${fmtBytes(uploadLoaded)} / ${fmtBytes(uploadTotal)}` : ''}</span>
            </div>
            <div className="w-full h-2 bg-[#1a1a1a] rounded-full overflow-hidden">
              <div
                className="h-full bg-gradient-to-r from-[#b52828] to-[#e63939] rounded-full transition-all duration-200"
                style={{ width: `${uploadPct}%` }}
              />
            </div>
            <p className="text-[#666] text-xs">
              Keep this page open. If it stops, choose the same clips again and it carries on.
            </p>
          </div>
        ) : reading ? (
          <p className="text-[#888] text-sm animate-pulse">Reading files…</p>
        ) : (
          <>
            <p className="text-[#555] text-sm mb-1">
              {pending.length > 0
                ? <span className="text-[#aaa]">Tap to add more clips</span>
                : <><span className="text-[#e63939]">Tap to select clips</span> or drag & drop</>}
            </p>
            <p className="text-[#333] text-xs">MP4 / MOV / AVI / MKV · no size limit</p>
          </>
        )}
      </div>

      {error && <p className="text-[#e63939] text-xs mt-2">{error}</p>}

      {/* Staged (not yet uploaded) files */}
      {pending.length > 0 && !uploading && (
        <div className="mt-3">
          <p className="text-[0.72rem] text-[#555] mb-1.5 uppercase tracking-wide font-bold">
            Ready to upload · {pending.length} file{pending.length > 1 ? 's' : ''} · {fmtBytes(pending.reduce((s, f) => s + f.size, 0))}
          </p>
          <div className="space-y-1.5 mb-3">
            {pending.map((f, i) => (
              <div key={i} className="flex items-center gap-2 bg-[#0d0d0d] border border-[#252525] rounded-xl px-3 py-2">
                <span className="text-[0.72rem] bg-[#101a10] text-[#4caf50] border border-[#1a3a1a] rounded px-1.5 py-0.5 uppercase tracking-wide font-bold flex-shrink-0">
                  STAGED
                </span>
                <span className="text-[0.82rem] text-[#ccc] flex-1 truncate">{f.name}</span>
                <span className="text-[0.72rem] text-[#555] flex-shrink-0">{fmtBytes(f.size)}</span>
                <button
                  onClick={() => setPending((prev) => prev.filter((_, j) => j !== i))}
                  className="text-[#333] hover:text-[#e63939] text-xs leading-none ml-1 flex-shrink-0"
                  title="Remove"
                >✕</button>
              </div>
            ))}
          </div>
          <Btn primary onClick={startUpload} className="w-full justify-center">
            Upload {pending.length} clip{pending.length > 1 ? 's' : ''}
          </Btn>
        </div>
      )}

      {clips.length > 0 && (
        <div className="mt-3 space-y-1.5">
          {clips.map((c, i) => (
            <div
              key={i}
              className="flex items-center gap-2 bg-[#0d0d0d] border border-[#1c1c1c] rounded-xl px-3 py-2"
            >
              <span className="text-[0.72rem] bg-[#1a0808] text-[#e63939] border border-[#3a1212] rounded px-1.5 py-0.5 uppercase tracking-wide font-bold flex-shrink-0">
                CLIP
              </span>
              <span className="text-[0.82rem] text-[#ccc] flex-1 truncate">{c.name}</span>
              <span className="text-[0.72rem] text-[#555] flex-shrink-0">{fmtBytes(c.size)}</span>
              <button
                onClick={() => onRemove(i)}
                className="text-[#333] hover:text-[#e63939] text-xs leading-none ml-1 flex-shrink-0"
                title="Remove"
              >
                ✕
              </button>
            </div>
          ))}
        </div>
      )}
    </div>
  )
}

// ─── URL fetcher ─────────────────────────────────────────────────────────────

function UrlFetcher({ onAdd }) {
  const [raw, setRaw] = useState('')
  const [fetching, setFetching] = useState(false)
  const [msgs, setMsgs] = useState([])

  const handleFetch = async () => {
    const urls = raw
      .split(/[\n,]+/)
      .map((u) => u.trim())
      .filter(Boolean)
    if (!urls.length) return
    setFetching(true)
    setMsgs([])
    const fetched = []
    for (const url of urls) {
      setMsgs((m) => [...m, { url, status: 'fetching' }])
      try {
        const result = await fetchUrl(url)
        fetched.push(result)
        setMsgs((m) =>
          m.map((x) => (x.url === url ? { ...x, status: 'ok', name: result.name } : x))
        )
      } catch (e) {
        setMsgs((m) =>
          m.map((x) => (x.url === url ? { ...x, status: 'error', error: e.message } : x))
        )
      }
    }
    if (fetched.length) onAdd(fetched)
    setFetching(false)
  }

  return (
    <div>
      <Textarea
        value={raw}
        onChange={(e) => setRaw(e.target.value)}
        placeholder="https://…/clip1.mp4&#10;https://…/clip2.mp4&#10;Google Drive / Dropbox links auto-converted"
        rows={3}
      />
      <div className="flex gap-2 mt-2">
        <Btn onClick={handleFetch} disabled={fetching || !raw.trim()} className="flex-1">
          {fetching ? 'Fetching…' : '⬇ Fetch URLs'}
        </Btn>
        <Btn
          onClick={() => {
            setRaw('')
            setMsgs([])
          }}
          disabled={fetching}
        >
          Clear
        </Btn>
      </div>
      {msgs.length > 0 && (
        <div className="mt-2 space-y-1">
          {msgs.map((m, i) => (
            <p
              key={i}
              className={
                'text-xs truncate ' +
                (m.status === 'ok'
                  ? 'text-green-400'
                  : m.status === 'error'
                  ? 'text-[#e63939]'
                  : 'text-[#888]')
              }
            >
              {m.status === 'ok' && '✓ '}
              {m.status === 'error' && '✗ '}
              {m.status === 'fetching' && '⏳ '}
              {m.status === 'ok' ? m.name : m.status === 'error' ? m.error : m.url.slice(0, 60)}
            </p>
          ))}
        </div>
      )}
    </div>
  )
}

// ─── Music upload ─────────────────────────────────────────────────────────────

function fmtTime(sec) {
  if (sec == null || isNaN(sec)) return '0:00'
  const s = Math.round(sec)
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`
}

function MusicUpload({ musicInfo, musicTrim, targetDuration, onSet, onTrimChange, onClear }) {
  const inputRef = useRef()
  const [uploading, setUploading] = useState(false)
  const [error, setError] = useState('')

  const handleFile = async (file) => {
    if (!file) return
    if (file.size > 100 * 1024 * 1024) {
      setError('Max 100 MB')
      return
    }
    setError('')
    setUploading(true)
    try {
      // Pass the user's target so the AI trim suggestion matches their edit length
      const result = await uploadMusic(file, targetDuration)
      onSet(result)
    } catch (e) {
      setError(e.message)
    } finally {
      setUploading(false)
    }
  }

  const analysis = musicInfo?.analysis
  const duration = analysis?.duration || 0
  const showSliders = musicInfo && duration > 0
  const trimStart = musicTrim?.start ?? 0
  const trimEnd = musicTrim?.end ?? duration

  return (
    <div>
      <input
        ref={inputRef}
        type="file"
        accept=".mp3,.wav,.m4a,.aac,.ogg,audio/*"
        className="hidden"
        onChange={(e) => handleFile(e.target.files[0])}
      />
      {musicInfo ? (
        <div className="space-y-3">
          {/* File badge */}
          <div className="flex items-center gap-2 bg-[#0d0d0d] border border-[#1c1c1c] rounded-xl px-3 py-2">
            <span className="text-green-400 text-sm">♪</span>
            <span className="text-[0.82rem] text-[#ccc] flex-1 truncate">{musicInfo.name}</span>
            {duration > 0 && (
              <span className="text-[0.72rem] text-[#555]">{fmtTime(duration)}</span>
            )}
            <span className="text-[0.72rem] text-[#444] mx-1">{fmtBytes(musicInfo.size)}</span>
            <button onClick={onClear} className="text-[#333] hover:text-[#e63939] text-xs ml-1">✕</button>
          </div>

          {/* AI-powered trim sliders */}
          {showSliders && (
            <div className="bg-[#0a0a0a] border border-[#1a1a1a] rounded-xl px-3 py-3 space-y-3">
              <div className="flex justify-between items-center">
                <p className="text-[0.75rem] text-[#888] font-medium">Trim music</p>
                <span className={`text-[0.62rem] px-2 py-0.5 rounded-full border font-semibold ${
                  musicTrim?.aiSuggested
                    ? 'bg-[#0a1f0a] border-[#1a5c1a] text-[#4caf50]'
                    : 'bg-[#1a0808] border-[#e63939] text-[#ff7070]'
                }`}>
                  {musicTrim?.aiSuggested ? 'AI Suggested' : 'Custom'}
                </span>
              </div>

              {/* Start slider */}
              <div>
                <div className="flex justify-between mb-1">
                  <span className="text-[0.65rem] text-[#555]">Start</span>
                  <span className="text-[0.65rem] text-[#aaa]">{fmtTime(trimStart)}</span>
                </div>
                <input
                  type="range"
                  min={0}
                  max={Math.max(0, duration - 5)}
                  step={1}
                  value={trimStart}
                  onChange={(e) => onTrimChange({ start: Number(e.target.value), end: trimEnd })}
                  className="w-full accent-[#e63939] bg-[#252525] rounded-full h-1 cursor-pointer"
                />
              </div>

              {/* End slider */}
              <div>
                <div className="flex justify-between mb-1">
                  <span className="text-[0.65rem] text-[#555]">End</span>
                  <span className="text-[0.65rem] text-[#aaa]">{fmtTime(trimEnd)}</span>
                </div>
                <input
                  type="range"
                  min={trimStart + 5}
                  max={duration}
                  step={1}
                  value={trimEnd}
                  onChange={(e) => onTrimChange({ start: trimStart, end: Number(e.target.value) })}
                  className="w-full accent-[#e63939] bg-[#252525] rounded-full h-1 cursor-pointer"
                />
              </div>

              <p className="text-[0.62rem] text-[#444]">
                Using {fmtTime(trimEnd - trimStart)} of {fmtTime(duration)} track
              </p>
            </div>
          )}
        </div>
      ) : (
        <Btn onClick={() => !uploading && inputRef.current.click()} disabled={uploading}>
          {uploading ? 'Analyzing…' : '+ Upload MP3 / WAV (optional)'}
        </Btn>
      )}
      {error && <p className="text-[#e63939] text-xs mt-1">{error}</p>}
    </div>
  )
}

// ─── Settings panel ───────────────────────────────────────────────────────────

const TONES = ['Cinematic', 'Energetic', 'Sentimental', 'Epic', 'Calm']
const ASPECTS = [
  { value: 'auto', label: 'Auto', hint: 'Match the majority of your clips' },
  { value: '16:9', label: '16:9', hint: 'Landscape — YouTube, TV' },
  { value: '9:16', label: '9:16', hint: 'Vertical — Reels, TikTok, Shorts' },
  { value: '1:1', label: '1:1', hint: 'Square' },
  { value: '4:5', label: '4:5', hint: 'Portrait feed post' },
]

function SettingsPanel({ settings, onChange }) {
  const set = (key) => (val) => onChange({ ...settings, [key]: val })

  return (
    <div className="space-y-4">
      {/* Tone */}
      <div>
        <p className="text-[0.78rem] text-[#888] font-medium mb-1.5">Tone</p>
        <div className="flex flex-wrap gap-2">
          {TONES.map((t) => (
            <button
              key={t}
              onClick={() => set('tone')(t)}
              className={
                'px-3 py-1.5 rounded-full text-xs font-bold border pill-transition ' +
                (settings.tone === t
                  ? 'bg-[#1a0808] border-[#e63939] text-[#ff7070] shadow-[0_0_14px_rgba(230,57,57,0.25)]'
                  : 'bg-[#0e0e0e] border-[#222] text-[#444] hover:border-[#444]')
              }
            >
              {t}
            </button>
          ))}
        </div>
      </div>

      {/* Duration slider */}
      <div>
        <div className="flex justify-between mb-1">
          <p className="text-[0.78rem] text-[#888] font-medium">Target duration</p>
          <p className="text-[0.78rem] text-[#aaa]">{settings.targetDuration}s</p>
        </div>
        <input
          type="range"
          min={15}
          max={180}
          step={5}
          value={settings.targetDuration}
          onChange={(e) => set('targetDuration')(Number(e.target.value))}
          className="w-full accent-[#e63939] bg-[#252525] rounded-full h-1 cursor-pointer"
        />
        <div className="flex justify-between mt-0.5">
          <span className="text-[0.65rem] text-[#444]">15s</span>
          <span className="text-[0.65rem] text-[#444]">180s</span>
        </div>
      </div>

      {/* Transition slider */}
      <div>
        <div className="flex justify-between mb-1">
          <p className="text-[0.78rem] text-[#888] font-medium">Transition length</p>
          <p className="text-[0.78rem] text-[#aaa]">{settings.transitionDuration.toFixed(2)}s</p>
        </div>
        <input
          type="range"
          min={0.15}
          max={1.5}
          step={0.05}
          value={settings.transitionDuration}
          onChange={(e) => set('transitionDuration')(Number(e.target.value))}
          className="w-full accent-[#e63939] bg-[#252525] rounded-full h-1 cursor-pointer"
        />
        <div className="flex justify-between mt-0.5">
          <span className="text-[0.65rem] text-[#444]">0.15s snappy</span>
          <span className="text-[0.65rem] text-[#444]">1.5s smooth</span>
        </div>
      </div>

      {/* Aspect ratio */}
      <div>
        <p className="text-[0.78rem] text-[#888] font-medium mb-1.5">Output shape</p>
        <div className="flex flex-wrap gap-2">
          {ASPECTS.map((a) => (
            <button
              key={a.value}
              onClick={() => set('aspect')(a.value)}
              title={a.hint}
              className={
                'px-3 py-1.5 rounded-full text-xs font-bold border pill-transition ' +
                (settings.aspect === a.value
                  ? 'bg-[#1a0808] border-[#e63939] text-[#ff7070]'
                  : 'bg-[#0e0e0e] border-[#222] text-[#444] hover:border-[#444]')
              }
            >
              {a.label}
            </button>
          ))}
        </div>
        <p className="text-[0.65rem] text-[#444] mt-1">
          Crops follow detected faces, so subjects stay in frame when reframing.
        </p>
      </div>

      {/* Toggles */}
      <div className="flex gap-4">
        <Toggle
          label="Mix original audio"
          value={settings.mixOriginalAudio}
          onChange={set('mixOriginalAudio')}
        />
        <Toggle
          label="Opening title card"
          value={settings.showOpeningCard}
          onChange={set('showOpeningCard')}
        />
      </div>
    </div>
  )
}

function Toggle({ label, value, onChange }) {
  return (
    <button
      onClick={() => onChange(!value)}
      className="flex items-center gap-2 text-[0.78rem] text-[#888] select-none"
    >
      <span
        className={
          'w-9 h-5 rounded-full relative transition-colors ' +
          (value ? 'bg-[#e63939]' : 'bg-[#2a2a2a]')
        }
      >
        <span
          className={
            'absolute top-0.5 w-4 h-4 bg-white rounded-full shadow transition-transform ' +
            (value ? 'translate-x-4' : 'translate-x-0.5')
          }
        />
      </span>
      {label}
    </button>
  )
}

// ─── Progress display ─────────────────────────────────────────────────────────

const STAGES = ['Upload', 'Transcribe', 'Analyze', 'Render', 'Done']

function stageName(progress) {
  if (progress < 12) return 'Upload'
  if (progress < 47) return 'Transcribe'
  if (progress < 68) return 'Analyze'
  if (progress < 100) return 'Render'
  return 'Done'
}

function ProgressPanel({ progress, message, status, startTime }) {
  const current = stageName(progress)
  const [elapsed, setElapsed] = useState(0)

  useEffect(() => {
    if (status !== 'running') return
    setElapsed(startTime ? Math.floor((Date.now() - startTime) / 1000) : 0)
    const id = setInterval(() => {
      setElapsed(startTime ? Math.floor((Date.now() - startTime) / 1000) : 0)
    }, 1000)
    return () => clearInterval(id)
  }, [status, startTime])

  const fmtTime = (s) => {
    const m = Math.floor(s / 60)
    const sec = s % 60
    return m > 0 ? `${m}m ${sec}s` : `${sec}s`
  }

  return (
    <Panel>
      <div className="flex flex-wrap gap-1.5 mb-4">
        {STAGES.map((s) => {
          const isDone = STAGES.indexOf(s) < STAGES.indexOf(current)
          const isActive = s === current
          return (
            <span
              key={s}
              className={
                'text-[0.65rem] font-bold tracking-wide uppercase px-3 py-1 rounded-full border pill-transition ' +
                (isDone
                  ? 'bg-[#0a160a] border-[#1a5c1a] text-[#5ed85e]'
                  : isActive
                  ? 'bg-[#1a0808] border-[#e63939] text-[#ff7070] shadow-[0_0_12px_rgba(230,57,57,0.2)]'
                  : 'bg-[#0e0e0e] border-[#222] text-[#444]')
              }
            >
              {s}
            </span>
          )
        })}
      </div>

      <div className="h-2 bg-[#181818] rounded-full overflow-hidden mb-2">
        {status === 'error' ? (
          <div className="h-full bg-[#e63939] rounded-full w-full opacity-40" />
        ) : (
          <div
            className={`h-full rounded-full transition-all duration-700 ${
              progress < 100 ? 'progress-shimmer' : 'bg-[#1a8c1a]'
            }`}
            style={{ width: `${progress}%` }}
          />
        )}
      </div>

      <p className="text-[0.8rem] text-[#888] mt-2">
        {status === 'error' ? (
          <span className="text-[#e63939]">✗ {message}</span>
        ) : (
          <>
            <span className="text-[#e63939] font-bold">{progress}%</span>
            <span className="mx-2 text-[#333]">·</span>
            {message}
            {status === 'running' && startTime && (
              <span className="ml-2 text-[#555]">· {fmtTime(elapsed)}</span>
            )}
          </>
        )}
      </p>
    </Panel>
  )
}

// ─── Clip analysis ────────────────────────────────────────────────────────────

const BADGE_STYLE = {
  hook:        'bg-[#2a0e00] text-[#ff8c2a] border-[#6b3000]',
  payoff:      'bg-[#18002e] text-[#c987ff] border-[#56228a]',
  turn:        'bg-[#00102e] text-[#54b4ff] border-[#1a446e]',
  development: 'bg-[#0a160a] text-[#68c868] border-[#26502a]',
  broll:       'bg-[#161616] text-[#888]    border-[#2e2e2e]',
}

function ClipAnalysis({ clips }) {
  const [open, setOpen] = useState(false)
  if (!clips || !clips.length) return null
  return (
    <Panel>
      <button
        onClick={() => setOpen(!open)}
        className="flex items-center justify-between w-full text-left"
      >
        <p className="text-[0.85rem] font-semibold text-white">
          🔍 Visual Analysis ({clips.length} clips)
        </p>
        <span className="text-[#555] text-sm">{open ? '▲' : '▼'}</span>
      </button>
      {open && (
        <div className="mt-3 space-y-1.5">
          {clips.map((c, i) => {
            const role = c.narrative_role || 'development'
            const badge = BADGE_STYLE[role] || BADGE_STYLE.broll
            return (
              <div
                key={i}
                className="flex items-center gap-2 bg-[#0d0d0d] border border-[#1c1c1c] rounded-xl px-3 py-2.5"
              >
                <span className={`text-[0.6rem] font-bold px-2 py-0.5 rounded border uppercase tracking-wide flex-shrink-0 ${badge}`}>
                  {role}
                </span>
                <span className="text-[0.62rem] font-semibold px-1.5 py-0.5 rounded border bg-[#141414] text-[#999] border-[#222] flex-shrink-0">
                  {c.emotion || 'neutral'}
                </span>
                <span className="text-[0.8rem] text-[#ddd] flex-1 truncate font-medium">{c.name}</span>
                <span className="text-[0.75rem] text-[#e63939] font-bold flex-shrink-0">
                  {(c.visual_score || 0).toFixed(2)}
                </span>
              </div>
            )
          })}
        </div>
      )}
    </Panel>
  )
}

// ─── Result panel ─────────────────────────────────────────────────────────────

function ResultPanel({ jobId }) {
  const [dlError, setDlError] = useState(null)

  const handleDownload = async () => {
    setDlError(null)
    try {
      const res = await fetch(downloadUrl(jobId))
      if (!res.ok) {
        const msg = await res.text()
        throw new Error(`Download failed (${res.status}): ${msg}`)
      }
      const blob = await res.blob()
      const url = URL.createObjectURL(blob)
      const a = document.createElement('a')
      a.href = url
      a.download = `keemography_${jobId.slice(0, 8)}.mp4`
      a.click()
      URL.revokeObjectURL(url)
    } catch (e) {
      setDlError(e.message)
    }
  }

  return (
    <div
      className="bg-gradient-to-br from-[#0b1508] to-[#080d08] border border-[#1a3a1a] rounded-2xl p-6 mt-4
                 shadow-[0_8px_40px_rgba(0,0,0,0.5)]"
    >
      <p className="text-[#6de06d] font-extrabold tracking-wide text-[1.05rem] mb-4">
        ✅ Video Ready
      </p>
      <video
        src={downloadUrl(jobId)}
        controls
        className="w-full rounded-xl bg-black mb-4"
        style={{ maxHeight: '340px' }}
      />
      <button
        onClick={nativeApp ? () => nativeApp.postMessage({ type: 'save', jobId }) : handleDownload}
        className={
          'block text-center w-full py-2.5 rounded-xl font-bold text-[#6de06d] ' +
          'bg-gradient-to-br from-[#0a1f0a] to-[#0e2e0e] border border-[#1a5c1a] ' +
          'shadow-[0_4px_16px_rgba(20,100,20,0.25)] hover:shadow-[0_6px_24px_rgba(20,100,20,0.4)] ' +
          'transition-all cursor-pointer w-full'
        }
      >
        {nativeApp ? '📥 Save to Photos' : '📥 Download MP4'}
      </button>
      {dlError && (
        <p className="text-red-400 text-xs mt-2 text-center">{dlError}</p>
      )}
    </div>
  )
}

// ─── Storyboard ───────────────────────────────────────────────────────────────

function clipOf(ref) {
  return String(ref || '').split('#')[0].split('.')[0]
}

function StoryCard({ jobId, item, index, count, onMove, onRemove, onLock }) {
  const role = item.role || 'development'
  const badge = BADGE_STYLE[role] || BADGE_STYLE.broll
  return (
    <div
      className={
        'flex gap-3 bg-[#0d0d0d] border rounded-xl p-2.5 ' +
        (item.locked ? 'border-[#5a4a10]' : 'border-[#1c1c1c]')
      }
    >
      <div className="flex flex-col items-center justify-center w-5 text-[0.7rem] text-[#555] font-bold">
        {index + 1}
      </div>
      <img
        src={thumbUrl(jobId, item.id)}
        alt=""
        loading="lazy"
        className="w-[104px] h-[58px] object-cover rounded-lg bg-black flex-shrink-0"
      />
      <div className="flex-1 min-w-0">
        <div className="flex flex-wrap items-center gap-1 mb-1">
          <span className={`text-[0.58rem] font-bold px-1.5 py-0.5 rounded border uppercase ${badge}`}>{role}</span>
          {item.slot && (
            <span className="text-[0.58rem] font-bold px-1.5 py-0.5 rounded border uppercase bg-[#141414] text-[#e6b339] border-[#3a3010]">
              {item.slot}
            </span>
          )}
          <span className="text-[0.6rem] text-[#888]">{item.emotion} · {item.shot.replace('_', ' ')}</span>
          <span className="text-[0.6rem] text-[#e63939] font-bold ml-auto">{(item.seconds || 0).toFixed(1)}s</span>
        </div>
        <p className="text-[0.74rem] text-[#ccc] leading-snug line-clamp-2">
          {item.description || item.name}
        </p>
        {item.transcript && (
          <p className="text-[0.66rem] text-[#666] italic truncate mt-0.5">“{item.transcript}”</p>
        )}
        {index > 0 && item.transition_in && item.transition_in !== 'cut' && (
          <p className="text-[0.6rem] text-[#557] mt-0.5">↳ {item.transition_in} in</p>
        )}
      </div>
      <div className="flex flex-col gap-1 flex-shrink-0">
        <button disabled={index === 0 || item.locked} onClick={() => onMove(index, -1)}
          className="text-[#666] hover:text-white disabled:opacity-20 text-xs">▲</button>
        <button disabled={index === count - 1 || item.locked} onClick={() => onMove(index, 1)}
          className="text-[#666] hover:text-white disabled:opacity-20 text-xs">▼</button>
        <button onClick={() => onLock(index)} title={item.locked ? 'Unlock' : 'Lock in place'}
          className={'text-xs ' + (item.locked ? 'text-[#e6b339]' : 'text-[#444] hover:text-[#e6b339]')}>
          {item.locked ? '🔒' : '🔓'}
        </button>
        <button disabled={item.locked} onClick={() => onRemove(index)} title="Remove"
          className="text-[#444] hover:text-[#e63939] disabled:opacity-20 text-xs">✕</button>
      </div>
    </div>
  )
}

function Storyboard({ jobId, data, busy, onRender, reviewPass, setReviewPass }) {
  const [items, setItems] = useState(data.plan || [])
  const [pool, setPool] = useState(data.pool || [])
  const [title, setTitle] = useState(data.title || '')
  const [instruction, setInstruction] = useState('')
  const [notes, setNotes] = useState(data.notes || '')
  const [revising, setRevising] = useState(false)
  const [err, setErr] = useState('')
  const [showPool, setShowPool] = useState(false)

  useEffect(() => {
    setItems(data.plan || [])
    setPool(data.pool || [])
    setTitle(data.title || '')
    setNotes(data.notes || '')
  }, [data])

  const total = items.reduce((s, it) => s + (it.seconds || 0), 0)
  const target = data.target_duration_sec || 0

  const move = (i, d) => {
    const j = i + d
    if (j < 0 || j >= items.length || items[j].locked) return
    const next = [...items]
    ;[next[i], next[j]] = [next[j], next[i]]
    setItems(next)
  }
  const remove = (i) => {
    const it = items[i]
    const rest = items.filter((_, k) => k !== i)
    setItems(rest)
    const c = clipOf(it.ref)
    if (!rest.some((x) => clipOf(x.ref) === c) && !pool.some((p) => p.ref === c)) {
      setPool([{ ...it, id: c, ref: c, locked: false, moments: [] }, ...pool])
    }
  }
  const lock = (i) => setItems(items.map((it, k) => (k === i ? { ...it, locked: !it.locked } : it)))
  const add = (p, ref) => {
    setItems([...items, { ...p, id: ref, ref, locked: false, transition_in: null }])
    setPool(pool.filter((x) => x.ref !== p.ref))
  }

  const handleRevise = async () => {
    setErr('')
    setRevising(true)
    try {
      const res = await revisePlan(jobId, items, instruction)
      setItems(res.plan)
      setPool(res.pool)
      setNotes(res.notes || (instruction ? '' : 'Edits saved.'))
      setInstruction('')
    } catch (e) {
      setErr(e.message)
    } finally {
      setRevising(false)
    }
  }

  return (
    <Panel>
      <div className="flex items-center justify-between mb-3">
        <Label>Storyboard</Label>
        <p className={'text-[0.72rem] font-semibold ' + (target && Math.abs(total - target * 1.15) > target * 0.35 ? 'text-[#e6b339]' : 'text-[#777]')}>
          ~{total.toFixed(0)}s planned · {target}s target
        </p>
      </div>

      <div className="mb-3">
        <p className="text-[0.7rem] text-[#666] mb-1">Title card</p>
        <Input value={title} onChange={(e) => setTitle(e.target.value)} placeholder="Opening title" />
      </div>

      <div className="space-y-1.5">
        {items.map((it, i) => (
          <StoryCard key={it.id + ':' + i} jobId={jobId} item={it} index={i} count={items.length}
            onMove={move} onRemove={remove} onLock={lock} />
        ))}
      </div>

      <button onClick={() => setShowPool(!showPool)}
        className="text-[0.75rem] text-[#777] hover:text-[#e63939] mt-3">
        {showPool ? '▲' : '▼'} Unused clips ({pool.length})
      </button>
      {showPool && (
        <div className="mt-2 space-y-1.5 max-h-[320px] overflow-y-auto pr-1">
          {pool.map((p) => (
            <div key={p.ref} className="flex gap-2 items-start bg-[#0a0a0a] border border-[#181818] rounded-xl p-2">
              <img src={thumbUrl(jobId, p.ref)} alt="" loading="lazy"
                className="w-[80px] h-[45px] object-cover rounded bg-black flex-shrink-0" />
              <div className="flex-1 min-w-0">
                <p className="text-[0.7rem] text-[#aaa] line-clamp-2">{p.description || p.name}</p>
                <div className="flex flex-wrap gap-1 mt-1">
                  <button onClick={() => add(p, p.ref)}
                    className="text-[0.62rem] px-2 py-0.5 rounded border border-[#2a2a2a] text-[#ccc] hover:border-[#e63939]">
                    + Add ({(p.seconds || 0).toFixed(1)}s)
                  </button>
                  {(p.moments || []).map((m) => (
                    <button key={m.ref} onClick={() => add({ ...p, description: m.description || p.description,
                      seconds: Math.max(1.5, (m.end || 0) - (m.start || 0)) }, m.ref)}
                      title={m.description}
                      className="text-[0.62rem] px-2 py-0.5 rounded border border-[#222] text-[#888] hover:border-[#e63939]">
                      + {Number(m.start).toFixed(0)}–{Number(m.end).toFixed(0)}s
                    </button>
                  ))}
                </div>
              </div>
            </div>
          ))}
          {!pool.length && <p className="text-[0.7rem] text-[#444]">Every clip is already in the edit.</p>}
        </div>
      )}

      <Divider />
      <p className="text-[0.75rem] text-[#888] mb-1.5">Tell the editor what to change</p>
      <Textarea rows={2} value={instruction} onChange={(e) => setInstruction(e.target.value)}
        placeholder="e.g. shorter intro, more of the dog, end on the sunset shot" />
      <div className="flex gap-2 mt-2">
        <Btn onClick={handleRevise} disabled={revising || busy} className="flex-1">
          {revising ? 'Revising…' : instruction.trim() ? '✨ Apply change' : 'Save edits'}
        </Btn>
      </div>
      {notes && <p className="text-[0.72rem] text-[#6de06d] mt-2">{notes}</p>}
      {err && <p className="text-[0.72rem] text-[#e63939] mt-2">{err}</p>}

      <Divider />
      <div className="flex items-center justify-between mb-3">
        <Toggle label="AI review pass (draft → critique → fix)" value={reviewPass} onChange={setReviewPass} />
      </div>
      <Btn primary onClick={() => onRender(items, title)} disabled={busy || revising || !items.length}
        className="w-full py-3.5">
        🎬  Render this cut
      </Btn>
    </Panel>
  )
}

function ReviewSummary({ review }) {
  if (!review || !review.critique) return null
  const c = review.critique
  return (
    <Panel>
      <p className="text-[0.85rem] font-semibold text-white mb-1">
        🧐 AI review {c.score != null && <span className="text-[#e63939]">· draft scored {c.score}/10</span>}
      </p>
      {c.summary && <p className="text-[0.75rem] text-[#999] mb-2">{c.summary}</p>}
      {(c.issues || []).length > 0 && (
        <ul className="text-[0.72rem] text-[#888] list-disc pl-4 space-y-0.5">
          {c.issues.map((it, i) => (
            <li key={i}>#{it.position} @ {it.time_sec}s — {it.problem}</li>
          ))}
        </ul>
      )}
      <p className="text-[0.72rem] mt-2 text-[#6de06d]">
        {review.revised ? `Fixed before the final render: ${review.notes || ''}` : 'No changes were needed.'}
      </p>
    </Panel>
  )
}

function RateResult({ jobId }) {
  const [rated, setRated] = useState(null)
  const rate = async (r) => {
    try {
      await sendFeedback(jobId, r)
      setRated(r)
    } catch {}
  }
  return (
    <div className="flex items-center justify-center gap-3 mt-3 text-[0.75rem] text-[#666]">
      {rated ? (
        <span>Thanks — the editor learns from this.</span>
      ) : (
        <>
          <span>How was this cut?</span>
          <button onClick={() => rate('up')} className="hover:scale-110 transition-transform">👍</button>
          <button onClick={() => rate('down')} className="hover:scale-110 transition-transform">👎</button>
        </>
      )}
    </div>
  )
}

// ─── Step indicator ───────────────────────────────────────────────────────────

function StepBar({ step, onBack }) {
  const steps = ['Clips', 'Settings', 'Generate']
  return (
    <div className="flex items-center justify-center gap-0 mb-8 px-4">
      {steps.map((label, i) => {
        const n = i + 1
        const done = step > n
        const active = step === n
        return (
          <div key={n} className="flex items-center">
            <button
              onClick={() => done && onBack(n)}
              disabled={!done}
              className={
                'flex items-center gap-2 px-3 py-2 rounded-xl text-[0.78rem] font-bold transition-all ' +
                (active
                  ? 'text-white bg-[#1a0808] border border-[#e63939] shadow-[0_0_14px_rgba(230,57,57,0.22)]'
                  : done
                  ? 'text-[#5ed85e] bg-[#0a160a] border border-[#1a5c1a] cursor-pointer hover:border-[#5ed85e]'
                  : 'text-[#333] bg-[#0d0d0d] border border-[#1c1c1c] cursor-default')
              }
            >
              <span className={
                'w-5 h-5 rounded-full flex items-center justify-center text-[0.65rem] font-black flex-shrink-0 ' +
                (active ? 'bg-[#e63939] text-white' : done ? 'bg-[#1a5c1a] text-[#5ed85e]' : 'bg-[#181818] text-[#333]')
              }>
                {done ? '✓' : n}
              </span>
              {label}
            </button>
            {i < steps.length - 1 && (
              <div className={
                'w-8 h-px mx-1 ' + (step > n ? 'bg-[#1a5c1a]' : 'bg-[#1c1c1c]')
              } />
            )}
          </div>
        )
      })}
    </div>
  )
}

// ─── Recent videos & alerts ──────────────────────────────────────────────────

const STATUS_TEXT = {
  uploading: 'Waiting for clips', pending: 'Starting', running: 'Editing',
  planned: 'Storyboard ready', done: 'Ready', error: 'Needs attention',
}

function RecentVideos({ onOpen }) {
  const [jobs, setJobs] = useState([])
  useEffect(() => { listJobs().then(setJobs).catch(() => {}) }, [])
  if (!jobs.length) return null
  return (
    <Panel className="mt-6">
      <Label>Recent videos</Label>
      <div className="space-y-1.5 mt-2">
        {jobs.map((j) => (
          <button key={j.job_id} onClick={() => onOpen(j.job_id)}
            className="flex items-center justify-between gap-3 w-full text-left bg-[#0d0d0d] border border-[#1c1c1c] rounded-xl px-3 py-3 hover:border-[#e63939]">
            <span className="text-[0.82rem] text-[#ddd] truncate">{j.title}</span>
            <span className={'text-[0.72rem] flex-shrink-0 ' + (j.status === 'done' ? 'text-[#5ed85e]' : 'text-[#999]')}>
              {STATUS_TEXT[j.status] || j.status}
            </span>
          </button>
        ))}
      </div>
    </Panel>
  )
}

function AlertsButton() {
  const [state, setState] = useState('hidden') // hidden | off | busy | on
  const [error, setError] = useState('')
  useEffect(() => {
    if (nativeApp || !alertsSupported()) return
    alertsOn().then((on) => setState(on ? 'on' : 'off')).catch(() => {})
  }, [])
  if (state === 'hidden' || state === 'on') return null
  const enable = async () => {
    setState('busy')
    setError('')
    try {
      await turnOnAlerts()
      setState('on')
    } catch (e) {
      setError(e.message)
      setState('off')
    }
  }
  return (
    <div className="mb-3">
      <Btn onClick={enable} disabled={state === 'busy'} className="w-full py-3">🔔  Alert me when it's ready</Btn>
      {error && <p className="text-[#e63939] text-xs mt-2">{error}</p>}
    </div>
  )
}

// ─── Main App ─────────────────────────────────────────────────────────────────

const DEFAULT_SETTINGS = {
  tone: 'Cinematic',
  targetDuration: 45,
  transitionDuration: 0.3,
  mixOriginalAudio: false,
  showOpeningCard: true,
  aspect: 'auto',
}

export default function App() {
  // ── Wizard step ─────────────────────────────────────────────────────────
  const [step, setStep] = useState(1) // 1 = Clips, 2 = Settings, 3 = Generate

  // ── Form state ─────────────────────────────────────────────────────────
  const [clips, setClips] = useState([])
  const [storyline, setStoryline] = useState('')
  const [musicInfo, setMusicInfo] = useState(null)
  const [musicTrim, setMusicTrim] = useState({ start: 0, end: null, aiSuggested: true })
  const [priorityKw, setPriorityKw] = useState('')
  const [excludeKw, setExcludeKw] = useState('')
  const [settings, setSettings] = useState(DEFAULT_SETTINGS)
  const [showKeywords, setShowKeywords] = useState(false)
  const [apiKeyInput, setApiKeyInput] = useState('')
  const [showApiKey, setShowApiKey] = useState(false)

  // ── Job state ───────────────────────────────────────────────────────────
  const [jobId, setJobId] = useState(null)
  const [jobStatus, setJobStatus] = useState(null) // null | running | planned | done | error
  const [progress, setProgress] = useState(0)
  const [message, setMessage] = useState('')
  const [clipAnalysis, setClipAnalysis] = useState([])
  const [error, setError] = useState('')
  const [startTime, setStartTime] = useState(null)
  const [planData, setPlanData] = useState(null)
  const [review, setReview] = useState(null)
  const [useStoryboard, setUseStoryboard] = useState(true)
  const [reviewPass, setReviewPass] = useState(false)
  const cleanupRef = useRef(null)
  const followRef = useRef(0)      // which followJob call is current
  const [restored, setRestored] = useState(false)

  // ── Pick up where the last visit left off ───────────────────────────────
  useEffect(() => {
    const asked = new URLSearchParams(window.location.search).get('job')
    const saved = asked || localStorage.getItem(JOB_KEY)
    if (asked) window.history.replaceState(null, '', '/')
    if (saved) openJob(saved)

    const draft = nativeApp ? null : readJson(DRAFT_KEY)
    if (draft) {
      if (draft.storyline) setStoryline(draft.storyline)
      if (draft.settings) setSettings({ ...DEFAULT_SETTINGS, ...draft.settings })
      stillUploaded(draft.clips || [])
        .then((ok) => setClips((prev) => [...ok, ...prev]))
        .catch(() => {})
        .finally(() => setRestored(true))
    } else {
      setRestored(true)
    }

    const onMessage = (e) => e.data?.openJob && openJob(e.data.openJob)
    navigator.serviceWorker?.addEventListener('message', onMessage)
    return () => {
      followRef.current++
      cleanupRef.current?.()
      navigator.serviceWorker?.removeEventListener('message', onMessage)
    }
  }, [])

  useEffect(() => {
    if (restored && !nativeApp) localStorage.setItem(DRAFT_KEY, JSON.stringify({ clips, storyline, settings }))
  }, [restored, clips, storyline, settings])

  // ── Clip management ─────────────────────────────────────────────────────
  const handleAddClips = (newClips) => setClips((prev) => [...prev, ...newClips])
  const handleRemoveClip = (i) => setClips((prev) => prev.filter((_, idx) => idx !== i))

  const fail = (msg) => {
    setJobStatus('error')
    setMessage(msg)
    setError(msg)
  }

  // Show wherever a job has got to.
  const showStatus = async (id, s) => {
    setProgress(s.progress || 0)
    setMessage(s.message || '')
    if (s.status === 'error') {
      if (s.has_plan) setPlanData(await getPlan(id))
      fail(s.error || 'Job failed')
    } else if (s.status === 'planned') {
      setPlanData(await getPlan(id))
      setJobStatus('planned')
    } else if (s.status === 'done') {
      if (s.clip_analysis?.length) setClipAnalysis(s.clip_analysis)
      setReview(s.review || null)
      setJobStatus('done')
    } else {
      setJobStatus('running')
    }
    return ['done', 'error', 'planned'].includes(s.status)
  }

  // Follow a job until it finishes, pauses for the storyboard, or fails.
  // Losing the connection (locked phone, no signal) is not a failure: the job
  // is still running on the server, so keep trying to reconnect.
  const followJob = async (id) => {
    cleanupRef.current?.()
    const mine = ++followRef.current
    const current = () => followRef.current === mine
    while (current()) {
      try {
        const s = await pollStatus(id)
        if (!current()) return
        if (await showStatus(id, s)) return
        await new Promise((resolve) => {
          const stop = streamEvents(id, (data) => {
            if (typeof data.progress === 'number' && data.progress >= 0) setProgress(data.progress)
            if (data.message) setMessage(data.message)
          }, resolve, resolve)
          cleanupRef.current = () => { stop(); resolve() }
        })
      } catch (e) {
        if (!current()) return
        if (e.gone) {
          localStorage.removeItem(JOB_KEY)
          fail(e.message)
          return
        }
        setMessage('Reconnecting…')
      }
      await new Promise((r) => setTimeout(r, 1500))
    }
  }

  const rememberJob = (id) => {
    setJobId(id)
    localStorage.setItem(JOB_KEY, id)
  }

  const openJob = (id) => {
    setError('')
    setPlanData(null)
    setClipAnalysis([])
    setReview(null)
    setStartTime(null)
    setMessage('Loading…')
    setJobStatus('running')
    setStep(3)
    rememberJob(id)
    followJob(id)
  }

  // ── Generate ─────────────────────────────────────────────────────────────
  const handleGenerate = async () => {
    setError('')
    setJobStatus('running')
    setProgress(0)
    setMessage('Starting…')
    setClipAnalysis([])
    setPlanData(null)
    setReview(null)
    setJobId(null)
    setStartTime(Date.now())

    try {
      const { job_id } = await startGenerate({
        clipPaths: clips.map((c) => c.path),
        storyline,
        tone: settings.tone,
        targetDurationSec: settings.targetDuration,
        transitionDuration: settings.transitionDuration,
        mixOriginalAudio: settings.mixOriginalAudio,
        showOpeningCard: settings.showOpeningCard,
        aspect: settings.aspect,
        musicPath: musicInfo?.path || null,
        musicStartSec: musicTrim.start,
        musicEndSec: musicTrim.end,
        priorityKeywords: priorityKw,
        excludeKeywords: excludeKw,
        apiKey: apiKeyInput || null,
        storyboard: useStoryboard,
        reviewPass,
      })
      rememberJob(job_id)
      followJob(job_id)
    } catch (e) {
      fail(e.message)
    }
  }

  // ── Render the (edited) storyboard ──────────────────────────────────────
  const handleRender = async (items, title) => {
    setError('')
    setClipAnalysis([])
    setReview(null)
    setJobStatus('running')
    setProgress(67)
    setMessage('Rendering…')
    setStartTime(Date.now())
    try {
      await renderPlan(jobId, items, { title, reviewPass })
      followJob(jobId)
    } catch (e) {
      fail(e.message)
    }
  }

  const backToStoryboard = async () => {
    try {
      setPlanData(await getPlan(jobId))
      setJobStatus('planned')
    } catch (e) {
      setError(e.message)
    }
  }

  const resetJob = () => {
    followRef.current++
    cleanupRef.current?.()
    localStorage.removeItem(JOB_KEY)
    setJobStatus(null)
    setJobId(null)
    setProgress(0)
    setMessage('')
    setClipAnalysis([])
    setPlanData(null)
    setReview(null)
    setError('')
  }

  const startNew = () => {
    if (nativeApp) return nativeApp.postMessage({ type: 'close' })
    resetJob()
    setClips([])
    setStoryline('')
    setStep(1)
  }

  const isRunning = jobStatus === 'running'

  return (
    <div className="min-h-screen bg-[#080808]">
      {/* ── Header ────────────────────────────────────────────────── */}
      <header className="bg-gradient-to-br from-[#0e0e0e] to-[#150808] border-b border-[#1e1e1e] text-center py-7 mb-8">
        <h1 className="text-[1.55rem] font-black tracking-[0.14em] uppercase text-white">
          Keem<span className="text-[#e63939]">ography</span>
        </h1>
        <p className="text-[0.7rem] text-[#555] tracking-[0.22em] uppercase mt-1">
          AI Video Editor
        </p>
      </header>

      {/* ── Step indicator ────────────────────────────────────────── */}
      {!nativeApp && <StepBar step={step} onBack={(n) => { if (!isRunning) resetJob(); setStep(n) }} />}

      {/* ── Step content ──────────────────────────────────────────── */}
      <main className="max-w-[640px] mx-auto px-4 pb-20">

        {/* ══════════════ STEP 1 — CLIPS ══════════════ */}
        {step === 1 && (
          <div>
            <Panel>
              <Label>Select Footage</Label>
              <UploadZone clips={clips} onAdd={handleAddClips} onRemove={handleRemoveClip} />
              <div className="mt-4">
                <p className="text-[0.78rem] text-[#555] mb-1.5">Or paste direct video URLs</p>
                <UrlFetcher onAdd={handleAddClips} />
              </div>
            </Panel>

            {clips.length > 0 && (
              <div className="mt-2 mb-4 px-1">
                <p className="text-[0.72rem] text-[#555]">
                  {clips.length} clip{clips.length > 1 ? 's' : ''} ready
                </p>
              </div>
            )}

            <Btn
              primary
              onClick={() => setStep(2)}
              disabled={clips.length === 0}
              className="w-full py-3.5 mt-2"
            >
              Next: Configure →
            </Btn>
            <RecentVideos onOpen={openJob} />
          </div>
        )}

        {/* ══════════════ STEP 2 — SETTINGS ══════════════ */}
        {step === 2 && (
          <div>
            {/* Story */}
            <Panel>
              <Label>Story</Label>
              <Textarea
                value={storyline}
                onChange={(e) => setStoryline(e.target.value)}
                placeholder="e.g. A behind-the-scenes look at a golden-hour photoshoot — raw, emotional, cinematic."
                rows={4}
              />
              <p className="text-[0.72rem] text-[#444] mt-1.5">
                The AI uses this to rank and arrange your clips.
              </p>
            </Panel>

            <Divider />

            {/* Settings */}
            <Panel>
              <Label>Settings</Label>
              <SettingsPanel settings={settings} onChange={setSettings} />
            </Panel>

            <Divider />

            {/* Music */}
            <Panel>
              <Label>
                Music{' '}
                <span className="text-[#555] font-normal text-[0.72rem] normal-case tracking-normal">
                  (optional)
                </span>
              </Label>
              <MusicUpload
                musicInfo={musicInfo}
                musicTrim={musicTrim}
                targetDuration={settings.targetDuration}
                onSet={(info) => {
                  setMusicInfo(info)
                  // Pre-populate trim from AI suggestion
                  const a = info?.analysis
                  if (a && a.duration > 0) {
                    setMusicTrim({ start: a.suggested_start, end: a.suggested_end, aiSuggested: true })
                  } else {
                    setMusicTrim({ start: 0, end: null, aiSuggested: true })
                  }
                }}
                onTrimChange={(trim) => setMusicTrim({ ...trim, aiSuggested: false })}
                onClear={() => { setMusicInfo(null); setMusicTrim({ start: 0, end: null, aiSuggested: true }) }}
              />
            </Panel>

            <Divider />

            {/* Keyword filters */}
            <div className="mb-4">
              <button
                onClick={() => setShowKeywords(!showKeywords)}
                className="text-[0.78rem] text-[#666] hover:text-[#e63939] transition-colors"
              >
                🔍 Keyword filters {showKeywords ? '▲' : '▼'} (optional)
              </button>
              {showKeywords && (
                <Panel className="mt-2">
                  <div className="grid grid-cols-2 gap-3">
                    <div>
                      <p className="text-[0.72rem] text-[#666] mb-1">Prioritize</p>
                      <Input
                        value={priorityKw}
                        onChange={(e) => setPriorityKw(e.target.value)}
                        placeholder="dance, culture, joy"
                      />
                    </div>
                    <div>
                      <p className="text-[0.72rem] text-[#666] mb-1">Exclude</p>
                      <Input
                        value={excludeKw}
                        onChange={(e) => setExcludeKw(e.target.value)}
                        placeholder="blurry, quiet"
                      />
                    </div>
                  </div>
                </Panel>
              )}
            </div>

            {/* API key override */}
            <div className="mb-6">
              <button
                onClick={() => setShowApiKey(!showApiKey)}
                className="text-[0.72rem] text-[#444] hover:text-[#e63939] transition-colors"
              >
                🔑 Override API key {showApiKey ? '▲' : '▼'}
              </button>
              {showApiKey && (
                <div className="mt-2">
                  <Input
                    value={apiKeyInput}
                    onChange={(e) => setApiKeyInput(e.target.value)}
                    placeholder="sk-… (uses server default)"
                    type="password"
                  />
                </div>
              )}
            </div>

            {/* Nav */}
            <div className="flex gap-3">
              <Btn onClick={() => setStep(1)} className="flex-1">← Back</Btn>
              <Btn
                primary
                onClick={() => setStep(3)}
                disabled={storyline.trim().length === 0}
                className="flex-[2] py-3.5"
              >
                Next: Generate →
              </Btn>
            </div>
            {storyline.trim().length === 0 && (
              <p className="text-[0.72rem] text-[#555] mt-2 text-center">
                Add a story description to continue
              </p>
            )}
          </div>
        )}

        {/* ══════════════ STEP 3 — GENERATE ══════════════ */}
        {step === 3 && (
          <div>
            {/* Summary */}
            {!isRunning && clips.length > 0 && jobStatus !== 'done' && jobStatus !== 'planned' && (
              <Panel>
                <Label>Ready to generate</Label>
                <div className="space-y-1.5 text-[0.82rem] text-[#999]">
                  <p>
                    <span className="text-[#555] mr-2">Clips</span>
                    <span className="text-white font-semibold">{clips.length}</span>
                  </p>
                  <p>
                    <span className="text-[#555] mr-2">Tone</span>
                    <span className="text-white font-semibold">{settings.tone}</span>
                  </p>
                  <p>
                    <span className="text-[#555] mr-2">Duration</span>
                    <span className="text-white font-semibold">{settings.targetDuration}s</span>
                  </p>
                  <p>
                    <span className="text-[#555] mr-2">Shape</span>
                    <span className="text-white font-semibold">{settings.aspect}</span>
                  </p>
                  <p className="text-[#555] mt-2 italic leading-snug line-clamp-2">
                    "{storyline.slice(0, 120)}{storyline.length > 120 ? '…' : ''}"
                  </p>
                </div>
                <div className="flex flex-col gap-2 mt-4">
                  <Toggle label="Review storyboard before rendering" value={useStoryboard} onChange={setUseStoryboard} />
                  <Toggle label="AI review pass (slower, catches weak cuts)" value={reviewPass} onChange={setReviewPass} />
                </div>
              </Panel>
            )}

            {/* Storyboard */}
            {jobStatus === 'planned' && planData && jobId && (
              <Storyboard jobId={jobId} data={planData} busy={isRunning} onRender={handleRender}
                reviewPass={reviewPass} setReviewPass={setReviewPass} />
            )}

            {/* Generate button */}
            {!isRunning && clips.length > 0 && jobStatus !== 'done' && jobStatus !== 'planned' && (
              <>
                <Btn
                  primary
                  onClick={handleGenerate}
                  disabled={isRunning}
                  className="w-full py-4 mt-2 text-[1.1rem]"
                >
                  ⬡  Generate Video
                </Btn>
                <div className="flex justify-center mt-3">
                  <Btn onClick={() => setStep(2)} className="text-xs px-3 py-1.5">
                    ← Edit settings
                  </Btn>
                </div>
              </>
            )}

            {error && !isRunning && (
              <p className="text-[#e63939] text-sm mt-3 bg-[#1a0808] border border-[#3a1212] rounded-xl px-4 py-3">
                {error}
              </p>
            )}

            {/* Progress */}
            {(isRunning || jobStatus === 'error') && (
              <ProgressPanel
                progress={progress}
                message={message}
                status={jobStatus}
                startTime={startTime}
              />
            )}
            {isRunning && jobId && (
              <>
                <AlertsButton />
                <p className="text-[0.75rem] text-[#777] text-center">
                  You can lock your phone or close this now. The editor keeps working.
                </p>
                {!nativeApp && (
                  <div className="flex justify-center mt-3">
                    <Btn onClick={startNew} className="text-xs px-3 py-1.5">Start another video</Btn>
                  </div>
                )}
              </>
            )}

            {/* Clip analysis */}
            {clipAnalysis.length > 0 && (
              <>
                <Divider />
                <ClipAnalysis clips={clipAnalysis} />
              </>
            )}

            {/* Result */}
            {jobStatus === 'done' && jobId && (
              <>
                <ResultPanel jobId={jobId} />
                <RateResult jobId={jobId} />
                <ReviewSummary review={review} />
                <div className="flex justify-center mt-3">
                  <Btn onClick={backToStoryboard} className="text-xs px-3 py-1.5">
                    🎞  Edit storyboard & re-render
                  </Btn>
                </div>
                {clips.length > 0 && <div className="flex gap-3 mt-4">
                  <Btn
                    primary
                    onClick={handleGenerate}
                    className="flex-1 py-3"
                  >
                    🔄  Regenerate
                  </Btn>
                  <Btn
                    onClick={() => { resetJob(); setStep(2) }}
                    className="flex-1 py-3"
                  >
                    ✏️  Edit & Regenerate
                  </Btn>
                </div>}
                <div className="flex justify-center mt-3">
                  <button
                    onClick={startNew}
                    className="text-xs text-[#555] hover:text-[#aaa] transition-colors cursor-pointer"
                  >
                    ↩ Start new video
                  </button>
                </div>
              </>
            )}

            {/* Error recovery buttons */}
            {jobStatus === 'error' && !isRunning && (
              <div className="flex gap-3 mt-3">
                {planData && (
                  <Btn onClick={backToStoryboard} className="flex-1 py-3">
                    🎞  Back to storyboard
                  </Btn>
                )}
                {clips.length > 0 ? (
                  <>
                    <Btn primary onClick={handleGenerate} className="flex-1 py-3">
                      🔄  Try Again
                    </Btn>
                    <Btn
                      onClick={() => { resetJob(); setStep(2) }}
                      className="flex-1 py-3"
                    >
                      ✏️  Edit & Retry
                    </Btn>
                  </>
                ) : (
                  <Btn primary onClick={startNew} className="flex-1 py-3">Start new video</Btn>
                )}
              </div>
            )}
          </div>
        )}

      </main>
    </div>
  )
}
