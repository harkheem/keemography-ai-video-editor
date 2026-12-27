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
  suggestTitle,
  getEngines,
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

function fmtTime(sec) {
  if (sec == null || isNaN(sec)) return '0:00'
  const s = Math.round(sec)
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`
}

const UUID_RE = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i

// Uploaded clips often come back as long random file names. Show something
// a person can read instead, and keep a short id so clips can still be told apart.
function prettyName(name) {
  const raw = String(name || '')
  const stem = raw.replace(/\.[a-z0-9]{2,5}$/i, '')
  if (UUID_RE.test(stem)) return { title: 'Untitled clip', tag: stem.slice(0, 6) }
  return { title: stem || 'Clip', tag: '' }
}

// Pull the readable sentence out of raw API errors like
// "Revision failed: RateLimitError(... 'message': 'You have no credits...' ...)"
function friendlyError(msg) {
  const text = String(msg || '')
  const m = text.match(/['"]message['"]\s*:\s*['"]([^'"]+)['"]/)
  if (!m) return { short: text, raw: '' }
  const prefix = text.split(':')[0]
  const short = prefix && prefix.length < 40 ? `${prefix}: ${m[1]}` : m[1]
  return { short, raw: text }
}

const looksLikeError = (s) => /\b(fail|failed|error|exception)\b/i.test(String(s || ''))

// ─── icons ────────────────────────────────────────────────────────────────────

const ICONS = {
  up: <path d="M6 15l6-6 6 6" />,
  down: <path d="M6 9l6 6 6-6" />,
  left: <path d="M15 18l-6-6 6-6" />,
  right: <path d="M9 6l6 6-6 6" />,
  x: <path d="M6 6l12 12M18 6L6 18" />,
  plus: <path d="M12 5v14M5 12h14" />,
  check: <path d="M5 12.5l4.5 4.5L19 7.5" />,
  lock: (
    <>
      <rect x="5" y="11" width="14" height="9" rx="2" />
      <path d="M8 11V8a4 4 0 018 0v3" />
    </>
  ),
  unlock: (
    <>
      <rect x="5" y="11" width="14" height="9" rx="2" />
      <path d="M8 11V8a4 4 0 017.5-1.9" />
    </>
  ),
  trash: <path d="M4 7h16M9 7V4.5h6V7M6.5 7l1 12.5h9l1-12.5" />,
  upload: <path d="M12 16V4M7 9l5-5 5 5M4 16v3a1 1 0 001 1h14a1 1 0 001-1v-3" />,
  download: <path d="M12 4v12M7 11l5 5 5-5M4 20h16" />,
  link: <path d="M10 14a4 4 0 005.7 0l3-3a4 4 0 00-5.7-5.7l-1 1M14 10a4 4 0 00-5.7 0l-3 3a4 4 0 005.7 5.7l1-1" />,
  music: (
    <>
      <path d="M9 18V5l11-2v13" />
      <circle cx="6.5" cy="18" r="2.5" />
      <circle cx="17.5" cy="16" r="2.5" />
    </>
  ),
  film: (
    <>
      <rect x="3" y="4" width="18" height="16" rx="2" />
      <path d="M7 4v16M17 4v16M3 9h4M3 15h4M17 9h4M17 15h4" />
    </>
  ),
  sparkle: <path d="M12 3l1.8 5.2L19 10l-5.2 1.8L12 17l-1.8-5.2L5 10l5.2-1.8L12 3zM19 16l.8 2.2L22 19l-2.2.8L19 22l-.8-2.2L16 19l2.2-.8L19 16z" />,
  play: <path d="M7 4.5v15l12-7.5-12-7.5z" />,
  refresh: <path d="M20 11a8 8 0 10-2.3 5.7M20 5v6h-6" />,
  edit: <path d="M4 20h4L19 9l-4-4L4 16v4zM14 6l4 4" />,
  search: (
    <>
      <circle cx="11" cy="11" r="6.5" />
      <path d="M16 16l4 4" />
    </>
  ),
  key: (
    <>
      <circle cx="8" cy="15" r="4" />
      <path d="M11 12l9-9M17 6l3 3" />
    </>
  ),
  thumbUp: <path d="M7 10v10H4V10h3zm0 0l4-7a2 2 0 012 2.5L12.5 9H19a2 2 0 012 2.3l-1.2 7A2 2 0 0117.8 20H7" />,
  thumbDown: <path d="M17 14V4h3v10h-3zm0 0l-4 7a2 2 0 01-2-2.5l.5-3.5H5a2 2 0 01-2-2.3l1.2-7A2 2 0 016.2 4H17" />,
  bell: <path d="M6 16V11a6 6 0 0112 0v5l1.5 2h-15L6 16zM10 20.5a2 2 0 004 0" />,
  alert: <path d="M12 8v5M12 16.5v.5M10.3 3.9L2.4 18a2 2 0 001.7 3h15.8a2 2 0 001.7-3L13.7 3.9a2 2 0 00-3.4 0z" />,
}

function Icon({ name, className = 'w-5 h-5', strokeWidth = 2 }) {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth={strokeWidth}
      strokeLinecap="round"
      strokeLinejoin="round"
      className={className}
      aria-hidden="true"
    >
      {ICONS[name]}
    </svg>
  )
}

// ─── building blocks ──────────────────────────────────────────────────────────

function SectionHead({ title, hint, right }) {
  return (
    <div className="flex items-start justify-between gap-3 mb-4">
      <div className="min-w-0">
        <h2 className="text-[1.05rem] font-semibold text-fg leading-tight">{title}</h2>
        {hint && <p className="text-[0.8rem] text-fg-subtle mt-1 leading-snug">{hint}</p>}
      </div>
      {right}
    </div>
  )
}

function Divider() {
  return <div className="h-px bg-white/[0.06] my-5" />
}

function Panel({ children, className = '' }) {
  return (
    <section
      className={`bg-ink-850 border border-white/[0.06] rounded-[20px] p-4 sm:p-5 mb-3 shadow-card ${className}`}
    >
      {children}
    </section>
  )
}

function Btn({ onClick, disabled, primary, danger, ghost, size = 'md', icon, children, className = '', title }) {
  const sizes = {
    sm: 'min-h-[36px] px-3 text-[0.8rem] rounded-xl gap-1.5',
    md: 'min-h-[44px] px-4 text-[0.9rem] rounded-2xl gap-2',
    lg: 'min-h-[54px] px-5 text-[1rem] rounded-2xl gap-2',
  }
  let look
  if (primary)
    look =
      'bg-brand text-white font-semibold shadow-brand hover:bg-brand-hover active:scale-[0.98] border border-white/10'
  else if (danger)
    look = 'bg-transparent border border-brand/40 text-brand-soft hover:bg-brand-tint'
  else if (ghost)
    look = 'bg-transparent border border-transparent text-fg-muted hover:text-fg hover:bg-white/[0.04]'
  else
    look =
      'bg-ink-700 border border-white/[0.06] text-fg font-medium hover:bg-ink-600 active:scale-[0.98]'
  return (
    <button
      onClick={onClick}
      disabled={disabled}
      title={title}
      className={
        'inline-flex items-center justify-center select-none cursor-pointer ' +
        sizes[size] +
        ' ' +
        look +
        (disabled ? ' opacity-40 cursor-not-allowed shadow-none active:scale-100' : '') +
        ' ' +
        className
      }
    >
      {icon && <Icon name={icon} className={size === 'sm' ? 'w-4 h-4' : 'w-[18px] h-[18px]'} />}
      {children}
    </button>
  )
}

// Square icon-only button with a full 40px touch area.
function IconBtn({ name, onClick, disabled, title, active, tone = 'neutral' }) {
  const tones = {
    neutral: active ? 'text-fg bg-white/[0.08]' : 'text-fg-muted hover:text-fg hover:bg-white/[0.06]',
    gold: active ? 'text-amber-300 bg-amber-400/10' : 'text-fg-subtle hover:text-amber-300 hover:bg-amber-400/10',
    red: 'text-fg-subtle hover:text-brand-soft hover:bg-brand-tint',
  }
  return (
    <button
      onClick={onClick}
      disabled={disabled}
      title={title}
      aria-label={title}
      className={
        'w-10 h-10 rounded-xl inline-flex items-center justify-center disabled:opacity-25 disabled:pointer-events-none ' +
        tones[tone]
      }
    >
      <Icon name={name} className="w-[18px] h-[18px]" />
    </button>
  )
}

// Inputs use 16px text so iPhone Safari doesn't zoom in when you tap them.
const fieldCls =
  'w-full bg-ink-900 border border-white/[0.08] rounded-2xl px-3.5 py-3 text-base text-fg ' +
  'placeholder-fg-faint focus:outline-none focus:border-brand/70 focus:ring-4 focus:ring-brand/15'

function Input({ value, onChange, placeholder, type = 'text', className = '', ...rest }) {
  return (
    <input
      type={type}
      value={value}
      onChange={onChange}
      placeholder={placeholder}
      className={fieldCls + ' ' + className}
      {...rest}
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
      className={fieldCls + ' resize-none leading-relaxed'}
    />
  )
}

function Range({ min, max, step, value, onChange }) {
  const pct = max > min ? ((value - min) / (max - min)) * 100 : 0
  return (
    <input
      type="range"
      min={min}
      max={max}
      step={step}
      value={value}
      onChange={onChange}
      style={{ '--fill': `${Math.min(100, Math.max(0, pct))}%` }}
    />
  )
}

function Chip({ active, onClick, children, title }) {
  return (
    <button
      onClick={onClick}
      title={title}
      className={
        'min-h-[38px] px-4 rounded-full text-[0.85rem] font-medium border whitespace-nowrap ' +
        (active
          ? 'bg-fg text-ink-950 border-fg'
          : 'bg-ink-800 border-white/[0.07] text-fg-muted hover:text-fg hover:border-white/20')
      }
    >
      {children}
    </button>
  )
}

function ErrorBox({ message, className = '' }) {
  const { short, raw } = friendlyError(message)
  return (
    <div className={`flex gap-2.5 rounded-2xl border border-brand/30 bg-brand/[0.08] px-3.5 py-3 ${className}`}>
      <Icon name="alert" className="w-[18px] h-[18px] text-brand-soft flex-shrink-0 mt-0.5" />
      <div className="min-w-0 flex-1">
        <p className="text-[0.85rem] text-[#ffc9c9] leading-snug break-words">{short}</p>
        {raw && (
          <details className="mt-1.5">
            <summary className="text-[0.72rem] text-fg-subtle cursor-pointer select-none">Technical details</summary>
            <p className="text-[0.7rem] text-fg-faint mt-1 break-all font-mono leading-snug">{raw}</p>
          </details>
        )}
      </div>
    </div>
  )
}

function SuccessNote({ children, className = '' }) {
  return (
    <div className={`flex gap-2.5 rounded-2xl border border-emerald-400/20 bg-emerald-400/[0.07] px-3.5 py-3 ${className}`}>
      <Icon name="check" className="w-[18px] h-[18px] text-emerald-300 flex-shrink-0 mt-0.5" />
      <p className="text-[0.85rem] text-emerald-100/90 leading-snug break-words">{children}</p>
    </div>
  )
}

// Bottom bar that keeps the main action within thumb reach on a phone.
function ActionBar({ children }) {
  return (
    <div className="fixed inset-x-0 bottom-0 z-30 pointer-events-none">
      <div className="h-6 bg-gradient-to-t from-ink-950 to-transparent" />
      <div className="bg-ink-950/95 backdrop-blur-xl border-t border-white/[0.06] pointer-events-auto pb-safe">
        <div className="max-w-[640px] mx-auto px-4 pt-3">{children}</div>
      </div>
    </div>
  )
}

function ListRow({ title, hint, right, onClick }) {
  return (
    <button
      onClick={onClick}
      className="w-full flex items-center gap-3 min-h-[56px] py-2.5 text-left select-none"
    >
      <div className="flex-1 min-w-0">
        <p className="text-[0.92rem] text-fg">{title}</p>
        {hint && <p className="text-[0.75rem] text-fg-subtle mt-0.5 leading-snug">{hint}</p>}
      </div>
      {right}
    </button>
  )
}

function Switch({ value }) {
  return (
    <span
      className={
        'w-[46px] h-7 rounded-full relative flex-shrink-0 transition-colors ' +
        (value ? 'bg-brand' : 'bg-ink-600')
      }
    >
      <span
        className={
          'absolute top-[3px] left-[3px] w-[22px] h-[22px] bg-white rounded-full shadow-md transition-transform ' +
          (value ? 'translate-x-[18px]' : 'translate-x-0')
        }
      />
    </span>
  )
}

function Toggle({ label, hint, value, onChange }) {
  return <ListRow title={label} hint={hint} onClick={() => onChange(!value)} right={<Switch value={value} />} />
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
          'rounded-[18px] border border-dashed px-5 py-7 text-center cursor-pointer ' +
          (dragging
            ? 'border-brand bg-brand-tint'
            : 'border-white/[0.12] bg-ink-900 hover:border-white/25 active:bg-ink-800')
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
          <div className="text-left">
            <div className="flex justify-between items-baseline mb-2">
              <span className={'text-[0.9rem] font-medium ' + (waiting ? 'text-amber-300' : 'text-fg')}>
                {waiting ? 'Connection lost, trying again…' : 'Uploading'}
              </span>
              <span className="num text-[0.9rem] text-fg font-semibold">{uploadPct}%</span>
            </div>
            <div className="w-full h-1.5 bg-ink-600 rounded-full overflow-hidden">
              <div
                className="h-full bg-brand rounded-full transition-all duration-200"
                style={{ width: `${uploadPct}%` }}
              />
            </div>
            <p className="num text-[0.75rem] text-fg-subtle mt-2">
              {uploadTotal > 0 ? `${fmtBytes(uploadLoaded)} of ${fmtBytes(uploadTotal)}` : 'Starting…'}
            </p>
            <p className="text-[0.75rem] text-fg-subtle mt-1 leading-snug">
              Keep this page open. If it stops, choose the same clips again and it carries on.
            </p>
          </div>
        ) : reading ? (
          <p className="text-fg-muted text-[0.9rem] animate-pulse py-3">Reading files…</p>
        ) : (
          <>
            <div className="w-12 h-12 mx-auto mb-3 rounded-2xl bg-brand-tint text-brand-soft flex items-center justify-center">
              <Icon name="upload" className="w-6 h-6" />
            </div>
            <p className="text-[0.95rem] text-fg font-medium">
              {pending.length > 0 ? 'Add more clips' : 'Choose clips'}
            </p>
            <p className="text-[0.78rem] text-fg-subtle mt-1">MP4, MOV, AVI or MKV · any size</p>
          </>
        )}
      </div>

      {error && <ErrorBox message={error} className="mt-3" />}

      {/* Staged (not yet uploaded) files */}
      {pending.length > 0 && !uploading && (
        <div className="mt-4">
          <div className="flex items-baseline justify-between mb-2">
            <p className="text-[0.8rem] text-fg-muted font-medium">Ready to upload</p>
            <p className="num text-[0.75rem] text-fg-subtle">
              {pending.length} file{pending.length > 1 ? 's' : ''} · {fmtBytes(pending.reduce((s, f) => s + f.size, 0))}
            </p>
          </div>
          <div className="rounded-2xl bg-ink-900 border border-white/[0.06] divide-y divide-white/[0.05] mb-3">
            {pending.map((f, i) => (
              <div key={i} className="flex items-center gap-3 pl-3.5 pr-1 min-h-[52px]">
                <span className="w-2 h-2 rounded-full bg-amber-400 flex-shrink-0" />
                <span className="text-[0.85rem] text-fg flex-1 truncate">{f.name}</span>
                <span className="num text-[0.75rem] text-fg-subtle flex-shrink-0">{fmtBytes(f.size)}</span>
                <IconBtn name="x" tone="red" title="Remove" onClick={() => setPending((prev) => prev.filter((_, j) => j !== i))} />
              </div>
            ))}
          </div>
          <Btn primary icon="upload" onClick={startUpload} className="w-full">
            Upload {pending.length} clip{pending.length > 1 ? 's' : ''}
          </Btn>
        </div>
      )}

      {clips.length > 0 && (
        <div className="mt-4">
          <p className="text-[0.8rem] text-fg-muted font-medium mb-2">
            Uploaded · <span className="num">{clips.length}</span>
          </p>
          <div className="rounded-2xl bg-ink-900 border border-white/[0.06] divide-y divide-white/[0.05]">
            {clips.map((c, i) => (
              <div key={i} className="flex items-center gap-3 pl-3.5 pr-1 min-h-[52px]">
                <Icon name="check" className="w-4 h-4 text-emerald-400 flex-shrink-0" />
                <span className="text-[0.85rem] text-fg flex-1 truncate">{c.name}</span>
                <span className="num text-[0.75rem] text-fg-subtle flex-shrink-0">{fmtBytes(c.size)}</span>
                <IconBtn name="x" tone="red" title="Remove" onClick={() => onRemove(i)} />
              </div>
            ))}
          </div>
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
        placeholder="Paste one link per line. Google Drive and Dropbox links work too."
        rows={3}
      />
      <div className="flex gap-2 mt-2.5">
        <Btn icon="download" onClick={handleFetch} disabled={fetching || !raw.trim()} className="flex-1">
          {fetching ? 'Fetching…' : 'Fetch links'}
        </Btn>
        <Btn
          ghost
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
        <div className="mt-3 space-y-1.5">
          {msgs.map((m, i) => (
            <p
              key={i}
              className={
                'text-[0.8rem] truncate flex items-center gap-1.5 ' +
                (m.status === 'ok'
                  ? 'text-emerald-300'
                  : m.status === 'error'
                  ? 'text-brand-soft'
                  : 'text-fg-subtle')
              }
            >
              {m.status === 'ok' && <Icon name="check" className="w-4 h-4 flex-shrink-0" />}
              {m.status === 'error' && <Icon name="alert" className="w-4 h-4 flex-shrink-0" />}
              {m.status === 'fetching' && <span className="w-3 h-3 rounded-full border-2 border-fg-faint border-t-fg animate-spin flex-shrink-0" />}
              <span className="truncate">
                {m.status === 'ok' ? m.name : m.status === 'error' ? m.error : m.url.slice(0, 60)}
              </span>
            </p>
          ))}
        </div>
      )}
    </div>
  )
}

// ─── Music upload ─────────────────────────────────────────────────────────────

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
          <div className="flex items-center gap-3 rounded-2xl bg-ink-900 border border-white/[0.06] pl-3 pr-1 min-h-[56px]">
            <div className="w-9 h-9 rounded-xl bg-violet-400/10 text-violet-300 flex items-center justify-center flex-shrink-0">
              <Icon name="music" className="w-[18px] h-[18px]" />
            </div>
            <div className="flex-1 min-w-0">
              <p className="text-[0.88rem] text-fg truncate">{musicInfo.name}</p>
              <p className="num text-[0.72rem] text-fg-subtle">
                {duration > 0 && `${fmtTime(duration)} · `}{fmtBytes(musicInfo.size)}
              </p>
            </div>
            <IconBtn name="x" tone="red" title="Remove music" onClick={onClear} />
          </div>

          {/* AI-powered trim sliders */}
          {showSliders && (
            <div className="rounded-2xl bg-ink-900 border border-white/[0.06] px-4 pt-3.5 pb-3">
              <div className="flex justify-between items-center mb-2">
                <p className="text-[0.85rem] text-fg font-medium">Trim music</p>
                <span className={`text-[0.7rem] px-2.5 py-1 rounded-full font-medium ${
                  musicTrim?.aiSuggested
                    ? 'bg-emerald-400/10 text-emerald-300'
                    : 'bg-white/[0.06] text-fg-muted'
                }`}>
                  {musicTrim?.aiSuggested ? 'AI suggested' : 'Custom'}
                </span>
              </div>

              {/* Start slider */}
              <div className="flex justify-between">
                <span className="text-[0.75rem] text-fg-subtle">Start</span>
                <span className="num text-[0.75rem] text-fg">{fmtTime(trimStart)}</span>
              </div>
              <Range
                min={0}
                max={Math.max(0, duration - 5)}
                step={1}
                value={trimStart}
                onChange={(e) => onTrimChange({ start: Number(e.target.value), end: trimEnd })}
              />

              {/* End slider */}
              <div className="flex justify-between mt-1">
                <span className="text-[0.75rem] text-fg-subtle">End</span>
                <span className="num text-[0.75rem] text-fg">{fmtTime(trimEnd)}</span>
              </div>
              <Range
                min={trimStart + 5}
                max={duration}
                step={1}
                value={trimEnd}
                onChange={(e) => onTrimChange({ start: trimStart, end: Number(e.target.value) })}
              />

              <p className="num text-[0.72rem] text-fg-subtle mt-1">
                Using {fmtTime(trimEnd - trimStart)} of the {fmtTime(duration)} track
              </p>
            </div>
          )}
        </div>
      ) : (
        <Btn icon="music" onClick={() => !uploading && inputRef.current.click()} disabled={uploading} className="w-full">
          {uploading ? 'Analyzing…' : 'Add a song (MP3 or WAV)'}
        </Btn>
      )}
      {error && <ErrorBox message={error} className="mt-3" />}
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
  const aspectHint = ASPECTS.find((a) => a.value === settings.aspect)?.hint

  return (
    <div className="space-y-6">
      {/* Tone */}
      <div>
        <p className="text-[0.85rem] text-fg-muted mb-2.5">Tone</p>
        <div className="flex gap-2 overflow-x-auto no-scrollbar -mx-4 px-4 sm:mx-0 sm:px-0 sm:flex-wrap">
          {TONES.map((t) => (
            <Chip key={t} active={settings.tone === t} onClick={() => set('tone')(t)}>
              {t}
            </Chip>
          ))}
        </div>
      </div>

      {/* Duration slider */}
      <div>
        <div className="flex justify-between items-baseline">
          <p className="text-[0.85rem] text-fg-muted">Length</p>
          <p className="num text-[0.95rem] text-fg font-semibold">{settings.targetDuration}s</p>
        </div>
        <Range
          min={15}
          max={180}
          step={5}
          value={settings.targetDuration}
          onChange={(e) => set('targetDuration')(Number(e.target.value))}
        />
        <div className="flex justify-between">
          <span className="text-[0.72rem] text-fg-faint">15s</span>
          <span className="text-[0.72rem] text-fg-faint">3 min</span>
        </div>
      </div>

      {/* Transition slider */}
      <div>
        <div className="flex justify-between items-baseline">
          <p className="text-[0.85rem] text-fg-muted">Transition length</p>
          <p className="num text-[0.95rem] text-fg font-semibold">{settings.transitionDuration.toFixed(2)}s</p>
        </div>
        <Range
          min={0.15}
          max={1.5}
          step={0.05}
          value={settings.transitionDuration}
          onChange={(e) => set('transitionDuration')(Number(e.target.value))}
        />
        <div className="flex justify-between">
          <span className="text-[0.72rem] text-fg-faint">Snappy</span>
          <span className="text-[0.72rem] text-fg-faint">Smooth</span>
        </div>
      </div>

      {/* Aspect ratio */}
      <div>
        <p className="text-[0.85rem] text-fg-muted mb-2.5">Shape</p>
        <div className="grid grid-cols-5 gap-1 p-1 rounded-2xl bg-ink-900 border border-white/[0.06]">
          {ASPECTS.map((a) => (
            <button
              key={a.value}
              onClick={() => set('aspect')(a.value)}
              title={a.hint}
              className={
                'min-h-[40px] rounded-xl text-[0.82rem] font-medium ' +
                (settings.aspect === a.value
                  ? 'bg-ink-600 text-fg shadow-card'
                  : 'text-fg-subtle hover:text-fg')
              }
            >
              {a.label}
            </button>
          ))}
        </div>
        <p className="text-[0.75rem] text-fg-subtle mt-2 leading-snug">
          {aspectHint}. Crops follow faces, so people stay in frame.
        </p>
      </div>

      {/* Toggles */}
      <div className="rounded-2xl bg-ink-900 border border-white/[0.06] px-4 divide-y divide-white/[0.05]">
        <Toggle
          label="Mix original audio"
          hint="Keep the sound from your clips under the music"
          value={settings.mixOriginalAudio}
          onChange={set('mixOriginalAudio')}
        />
        <Toggle
          label="Opening title card"
          value={settings.showOpeningCard}
          onChange={set('showOpeningCard')}
        />
      </div>

      {settings.showOpeningCard && (
        <div>
          <p id="title-question" className="text-[0.92rem] text-fg mb-2.5 leading-snug">
            Do you want AI to come up with a title for this video?
          </p>
          <div role="group" aria-labelledby="title-question"
            className="grid grid-cols-2 gap-1 p-1 rounded-2xl bg-ink-900 border border-white/[0.06]">
            {[[true, 'Yes'], [false, "No, I'll write it"]].map(([value, label]) => (
              <button
                key={label}
                onClick={() => set('aiTitle')(value)}
                aria-pressed={settings.aiTitle === value}
                className={
                  'min-h-[40px] rounded-xl text-[0.82rem] font-medium ' +
                  (settings.aiTitle === value ? 'bg-ink-600 text-fg shadow-card' : 'text-fg-subtle hover:text-fg')
                }
              >
                {label}
              </button>
            ))}
          </div>
          {settings.aiTitle ? (
            <p className="text-[0.75rem] text-fg-subtle mt-2 leading-snug">
              Based on your story and what's in your clips. You can edit it or get a new one later.
            </p>
          ) : (
            <Input value={settings.titleText} onChange={(e) => set('titleText')(e.target.value)}
              placeholder="Your title" aria-label="Your title" maxLength={TITLE_MAX} className="mt-2.5" />
          )}
        </div>
      )}
    </div>
  )
}

// ─── Progress display ─────────────────────────────────────────────────────────

const STAGES = ['Upload', 'Transcribe', 'Analyze', 'Render', 'Done']
const STAGE_VERB = {
  Upload: 'Uploading',
  Transcribe: 'Transcribing',
  Analyze: 'Analyzing',
  Render: 'Rendering',
  Done: 'Finished',
}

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

  const fmtElapsed = (s) => {
    const m = Math.floor(s / 60)
    const sec = s % 60
    return m > 0 ? `${m}m ${sec}s` : `${sec}s`
  }

  if (status === 'error') {
    return (
      <Panel>
        <SectionHead title="Something went wrong" />
        <ErrorBox message={message} />
      </Panel>
    )
  }

  return (
    <Panel>
      <div className="flex items-end justify-between mb-4">
        <div>
          <p className="text-[0.75rem] text-fg-subtle">
            {STAGE_VERB[current]}
          </p>
          <p className="num text-[2.4rem] leading-none font-semibold text-fg mt-1 tracking-tight">
            {progress}<span className="text-[1.2rem] text-fg-subtle">%</span>
          </p>
        </div>
        {status === 'running' && startTime && (
          <p className="num text-[0.8rem] text-fg-subtle pb-1">{fmtElapsed(elapsed)}</p>
        )}
      </div>

      <div className="h-1.5 bg-ink-600 rounded-full overflow-hidden">
        <div
          className={`h-full rounded-full transition-all duration-700 ${
            progress < 100 ? 'progress-shimmer' : 'bg-emerald-400'
          }`}
          style={{ width: `${progress}%` }}
        />
      </div>

      <div className="grid grid-cols-5 gap-1 mt-3">
        {STAGES.map((s) => {
          const isDone = STAGES.indexOf(s) < STAGES.indexOf(current)
          const isActive = s === current
          return (
            <span
              key={s}
              className={
                'text-[0.66rem] text-center font-medium truncate ' +
                (isActive ? 'text-fg' : isDone ? 'text-emerald-300/80' : 'text-fg-faint')
              }
            >
              {s}
            </span>
          )
        })}
      </div>

      {message && <p className="text-[0.85rem] text-fg-muted mt-4 leading-snug">{message}</p>}
    </Panel>
  )
}

// ─── Clip analysis ────────────────────────────────────────────────────────────

// One color per story role, used for the tag and the edge of each card.
const ROLE_STYLE = {
  hook:        { tag: 'bg-orange-400/10 text-orange-300', bar: 'bg-orange-400' },
  payoff:      { tag: 'bg-violet-400/10 text-violet-300', bar: 'bg-violet-400' },
  turn:        { tag: 'bg-sky-400/10 text-sky-300',       bar: 'bg-sky-400' },
  development: { tag: 'bg-emerald-400/10 text-emerald-300', bar: 'bg-emerald-400' },
  broll:       { tag: 'bg-white/[0.06] text-fg-muted',     bar: 'bg-zinc-500' },
}
const roleStyle = (role) => ROLE_STYLE[role] || ROLE_STYLE.broll
const roleLabel = (role) => (role === 'broll' ? 'B-roll' : role.charAt(0).toUpperCase() + role.slice(1))

function RoleTag({ role }) {
  return (
    <span className={`text-[0.68rem] font-semibold px-2 py-[3px] rounded-md ${roleStyle(role).tag}`}>
      {roleLabel(role)}
    </span>
  )
}

function ClipAnalysis({ clips }) {
  const [open, setOpen] = useState(false)
  if (!clips || !clips.length) return null
  return (
    <Panel className="!p-0 overflow-hidden">
      <button
        onClick={() => setOpen(!open)}
        className="flex items-center gap-3 w-full text-left px-4 sm:px-5 min-h-[60px]"
      >
        <div className="w-9 h-9 rounded-xl bg-white/[0.05] text-fg-muted flex items-center justify-center flex-shrink-0">
          <Icon name="search" className="w-[18px] h-[18px]" />
        </div>
        <div className="flex-1">
          <p className="text-[0.92rem] font-medium text-fg">Visual analysis</p>
          <p className="num text-[0.75rem] text-fg-subtle">{clips.length} clips scored</p>
        </div>
        <Icon name={open ? 'up' : 'down'} className="w-5 h-5 text-fg-subtle" />
      </button>
      {open && (
        <div className="border-t border-white/[0.05] divide-y divide-white/[0.05]">
          {clips.map((c, i) => {
            const role = c.narrative_role || 'development'
            const { title, tag } = prettyName(c.name)
            return (
              <div key={i} className="flex items-center gap-3 px-4 sm:px-5 py-3">
                <div className="flex-1 min-w-0">
                  <p className="text-[0.85rem] text-fg truncate">
                    {title}
                    {tag && <span className="ml-1.5 font-mono text-[0.72rem] text-fg-faint">{tag}</span>}
                  </p>
                  <div className="flex items-center gap-2 mt-1">
                    <RoleTag role={role} />
                    <span className="text-[0.72rem] text-fg-subtle">{c.emotion || 'neutral'}</span>
                  </div>
                </div>
                <span className="num text-[0.9rem] text-fg font-semibold flex-shrink-0">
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
    <Panel>
      <div className="flex items-center gap-2 mb-3">
        <span className="w-6 h-6 rounded-full bg-emerald-400/15 text-emerald-300 flex items-center justify-center">
          <Icon name="check" className="w-4 h-4" strokeWidth={2.5} />
        </span>
        <p className="text-[1.05rem] font-semibold text-fg">Your video is ready</p>
      </div>
      <video
        src={downloadUrl(jobId)}
        controls
        playsInline
        className="w-full rounded-2xl bg-black mb-3"
        style={{ maxHeight: '60vh' }}
      />
      <Btn primary size="lg" icon="download"
        onClick={nativeApp ? () => nativeApp.postMessage({ type: 'save', jobId }) : handleDownload}
        className="w-full">
        {nativeApp ? 'Save to Photos' : 'Download MP4'}
      </Btn>
      {dlError && <ErrorBox message={dlError} className="mt-3" />}
    </Panel>
  )
}

// ─── Storyboard ───────────────────────────────────────────────────────────────

function clipOf(ref) {
  return String(ref || '').split('#')[0].split('.')[0]
}

function StoryCard({ jobId, item, index, count, onMove, onRemove, onLock }) {
  const role = item.role || 'development'
  const shot = String(item.shot || '').replace('_', ' ')
  const meta = [item.emotion, shot && shot !== 'unknown' ? shot : null].filter(Boolean).join(' · ')
  const named = item.description ? { title: item.description, tag: '' } : prettyName(item.name)
  return (
    <div
      id={`story-${index}`}
      className={
        'relative rounded-[18px] border overflow-hidden scroll-mt-28 ' +
        (item.locked ? 'bg-amber-400/[0.04] border-amber-400/30' : 'bg-ink-900 border-white/[0.06]')
      }
    >
      <span className={`absolute left-0 top-0 bottom-0 w-[3px] ${roleStyle(role).bar}`} />
      <div className="flex gap-3 p-3 pl-4">
        <div className="relative flex-shrink-0">
          <img
            src={thumbUrl(jobId, item.id)}
            alt=""
            loading="lazy"
            className="w-[112px] h-[63px] object-cover rounded-xl bg-black"
          />
          <span className="num absolute top-1 left-1 min-w-[22px] h-[22px] px-1 rounded-md bg-black/70 backdrop-blur text-[0.7rem] font-semibold text-white flex items-center justify-center">
            {index + 1}
          </span>
          <span className="num absolute bottom-1 right-1 px-1.5 h-[20px] rounded-md bg-black/70 backdrop-blur text-[0.68rem] font-medium text-white flex items-center">
            {(item.seconds || 0).toFixed(1)}s
          </span>
        </div>
        <div className="flex-1 min-w-0">
          <div className="flex flex-wrap items-center gap-1.5 mb-1">
            <RoleTag role={role} />
            {item.slot && (
              <span className="text-[0.68rem] font-semibold px-2 py-[3px] rounded-md bg-amber-400/10 text-amber-300">
                {item.slot}
              </span>
            )}
            {meta && <span className="text-[0.72rem] text-fg-subtle truncate">{meta}</span>}
          </div>
          <p className="text-[0.86rem] text-fg leading-snug line-clamp-2">
            {named.title}
            {named.tag && <span className="ml-1.5 font-mono text-[0.72rem] text-fg-faint">{named.tag}</span>}
          </p>
          {item.transcript && (
            <p className="text-[0.75rem] text-fg-subtle italic truncate mt-0.5">“{item.transcript}”</p>
          )}
        </div>
      </div>
      <div className="flex items-center gap-0.5 px-2 pb-1.5 -mt-1">
        {index > 0 && item.transition_in && item.transition_in !== 'cut' ? (
          <span className="text-[0.7rem] text-sky-300/80 pl-2 flex-1 truncate">{item.transition_in} in</span>
        ) : (
          <span className="flex-1" />
        )}
        <IconBtn name="up" title="Move up" disabled={index === 0 || item.locked} onClick={() => onMove(index, -1)} />
        <IconBtn name="down" title="Move down" disabled={index === count - 1 || item.locked} onClick={() => onMove(index, 1)} />
        <IconBtn
          name={item.locked ? 'lock' : 'unlock'}
          tone="gold"
          active={item.locked}
          title={item.locked ? 'Unlock' : 'Lock in place'}
          onClick={() => onLock(index)}
        />
        <IconBtn name="trash" tone="red" title="Remove" disabled={item.locked} onClick={() => onRemove(index)} />
      </div>
    </div>
  )
}

// A strip that shows the whole cut at a glance, each clip as wide as it is long.
function Filmstrip({ jobId, items }) {
  const total = items.reduce((s, it) => s + (it.seconds || 0), 0) || 1
  return (
    <div className="flex h-12 gap-[2px] rounded-xl overflow-hidden bg-ink-950">
      {items.map((it, i) => (
        <button
          key={it.id + ':' + i}
          onClick={() => document.getElementById(`story-${i}`)?.scrollIntoView({ behavior: 'smooth', block: 'start' })}
          className="relative h-full min-w-[10px] bg-ink-700"
          style={{ flexGrow: Math.max(0.3, it.seconds || 0), flexBasis: 0 }}
          title={`${i + 1} · ${(it.seconds || 0).toFixed(1)}s`}
        >
          <img src={thumbUrl(jobId, it.id)} alt="" loading="lazy" className="absolute inset-0 w-full h-full object-cover opacity-80" />
          <span className={`absolute left-0 right-0 bottom-0 h-[3px] ${roleStyle(it.role || 'development').bar}`} />
        </button>
      ))}
    </div>
  )
}

// Rough price of a video edited by GPT: about 10 cents a clip, plus the ordering.
const gptPrice = (clips) => `about $${(clips * 0.1 + 0.1).toFixed(2)}`

// Who edits: the free AI on the Mac, or paid GPT.
function EnginePicker({ engines, value, onChange, clipCount }) {
  const mac = value === 'mac'
  return (
    <div>
      <div role="group" aria-label="Which AI edits this video"
        className="grid grid-cols-2 gap-1 p-1 rounded-2xl bg-ink-900 border border-white/[0.06]">
        {[['mac', 'My Mac', 'Free'], ['gpt', 'GPT', gptPrice(clipCount)]].map(([id, name, price]) => (
          <button
            key={id}
            onClick={() => onChange(id)}
            aria-pressed={value === id}
            className={
              'min-h-[52px] rounded-xl text-[0.88rem] font-medium ' +
              (value === id ? 'bg-ink-600 text-fg shadow-card' : 'text-fg-subtle hover:text-fg')
            }
          >
            {name}
            <span className="block num text-[0.72rem] font-normal opacity-75">{price}</span>
          </button>
        ))}
      </div>
      {mac && engines && !engines.mac.ready ? (
        <p className="text-[0.78rem] text-amber-300 mt-2 leading-snug">{engines.mac.problem}</p>
      ) : (
        <p className="text-[0.75rem] text-fg-subtle mt-2 leading-snug">
          {mac
            ? 'Slower. Your clips are not sent to any AI company.'
            : 'Stills from your clips are sent to OpenAI. Clips it has already seen cost nothing.'}
        </p>
      )}
    </div>
  )
}

const TITLE_MAX = 60

// The opening title: type over it, or have the AI suggest another.
function TitleField({ jobId, items, title, setTitle, disabled }) {
  const [thinking, setThinking] = useState(false)
  const [err, setErr] = useState('')
  const suggest = async () => {
    setErr('')
    setThinking(true)
    try {
      setTitle(await suggestTitle(jobId, items, title))
    } catch (e) {
      setErr(e.message)
    } finally {
      setThinking(false)
    }
  }
  return (
    <div>
      <p className="text-[0.85rem] text-fg-muted mb-2">Opening title</p>
      <Input value={title} onChange={(e) => setTitle(e.target.value)} placeholder="Opening title"
        aria-label="Opening title" maxLength={TITLE_MAX} disabled={thinking || disabled} />
      <Btn size="sm" icon="refresh" onClick={suggest} disabled={thinking || disabled || !items.length}
        className="mt-2">
        {thinking ? 'Thinking of one…' : 'New AI title'}
      </Btn>
      {err && <ErrorBox message={err} className="mt-2" />}
    </div>
  )
}

// Change the title of a finished video. The cut stays the same.
function RetitlePanel({ jobId, onRender }) {
  const [plan, setPlan] = useState(null)
  const [title, setTitle] = useState('')
  useEffect(() => {
    let live = true
    getPlan(jobId)
      .then((p) => { if (live) { setPlan(p); setTitle(p.title || '') } })
      .catch(() => {})
    return () => { live = false }
  }, [jobId])
  if (!plan || !plan.show_opening_card) return null
  const changed = title.trim() && title.trim() !== (plan.title || '')
  return (
    <Panel>
      <TitleField jobId={jobId} items={plan.plan} title={title} setTitle={setTitle} />
      {changed && (
        <>
          <Btn primary icon="film" onClick={() => onRender(plan.plan, title, false)} className="w-full mt-3">
            Remake with this title
          </Btn>
          <p className="text-[0.75rem] text-fg-subtle mt-2 leading-snug text-center">
            Same cut, new title. This makes the video again and replaces this one.
          </p>
        </>
      )}
    </Panel>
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
  const offTarget = target && Math.abs(total - target * 1.15) > target * 0.35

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
    <>
      <Panel>
        <SectionHead
          title="Storyboard"
          hint="Reorder, lock or remove clips, then render."
          right={
            <div className="text-right flex-shrink-0">
              <p className={'num text-[1.05rem] font-semibold leading-tight ' + (offTarget ? 'text-amber-300' : 'text-fg')}>
                {total.toFixed(0)}s
              </p>
              <p className="num text-[0.72rem] text-fg-subtle">of {target}s target</p>
            </div>
          }
        />

        {items.length > 0 && <Filmstrip jobId={jobId} items={items} />}

        {data.show_opening_card && (
          <div className="mt-4">
            <TitleField jobId={jobId} items={items} title={title} setTitle={setTitle} disabled={busy || revising} />
          </div>
        )}
      </Panel>

      <div className="space-y-2 mb-3">
        {items.map((it, i) => (
          <StoryCard key={it.id + ':' + i} jobId={jobId} item={it} index={i} count={items.length}
            onMove={move} onRemove={remove} onLock={lock} />
        ))}
      </div>

      <Panel className="!p-0 overflow-hidden">
        <button onClick={() => setShowPool(!showPool)}
          className="flex items-center gap-3 w-full text-left px-4 sm:px-5 min-h-[56px]">
          <div className="flex-1">
            <p className="text-[0.92rem] font-medium text-fg">Unused clips</p>
            <p className="num text-[0.75rem] text-fg-subtle">{pool.length} available to add</p>
          </div>
          <Icon name={showPool ? 'up' : 'down'} className="w-5 h-5 text-fg-subtle" />
        </button>
        {showPool && (
          <div className="border-t border-white/[0.05] max-h-[420px] overflow-y-auto divide-y divide-white/[0.05]">
            {pool.map((p) => {
              const named = p.description ? { title: p.description, tag: '' } : prettyName(p.name)
              return (
                <div key={p.ref} className="flex gap-3 items-start px-4 sm:px-5 py-3">
                  <img src={thumbUrl(jobId, p.ref)} alt="" loading="lazy"
                    className="w-[88px] h-[50px] object-cover rounded-lg bg-black flex-shrink-0" />
                  <div className="flex-1 min-w-0">
                    <p className="text-[0.82rem] text-fg-muted line-clamp-2 leading-snug">
                      {named.title}
                      {named.tag && <span className="ml-1.5 font-mono text-[0.7rem] text-fg-faint">{named.tag}</span>}
                    </p>
                    <div className="flex flex-wrap gap-1.5 mt-2">
                      <button onClick={() => add(p, p.ref)}
                        className="num inline-flex items-center gap-1 min-h-[32px] text-[0.75rem] px-2.5 rounded-lg bg-ink-700 text-fg hover:bg-ink-600">
                        <Icon name="plus" className="w-3.5 h-3.5" /> Add {(p.seconds || 0).toFixed(1)}s
                      </button>
                      {(p.moments || []).map((m) => (
                        <button key={m.ref} onClick={() => add({ ...p, description: m.description || p.description,
                          seconds: Math.max(1.5, (m.end || 0) - (m.start || 0)) }, m.ref)}
                          title={m.description}
                          className="num inline-flex items-center gap-1 min-h-[32px] text-[0.75rem] px-2.5 rounded-lg border border-white/[0.08] text-fg-muted hover:text-fg hover:border-white/20">
                          <Icon name="plus" className="w-3.5 h-3.5" /> {Number(m.start).toFixed(0)}–{Number(m.end).toFixed(0)}s
                        </button>
                      ))}
                    </div>
                  </div>
                </div>
              )
            })}
            {!pool.length && <p className="text-[0.8rem] text-fg-subtle px-5 py-4">Every clip is already in the edit.</p>}
          </div>
        )}
      </Panel>

      <Panel>
        <SectionHead title="Ask for changes" hint="Describe it in plain words and the editor reworks the order." />
        <Textarea rows={2} value={instruction} onChange={(e) => setInstruction(e.target.value)}
          placeholder="e.g. shorter intro, more of the dog, end on the sunset shot" />
        <Btn icon={instruction.trim() ? 'sparkle' : 'check'} onClick={handleRevise} disabled={revising || busy}
          className="w-full mt-2.5">
          {revising ? 'Revising…' : instruction.trim() ? 'Apply change' : 'Save edits'}
        </Btn>
        {notes && (looksLikeError(notes)
          ? <ErrorBox message={notes} className="mt-3" />
          : <SuccessNote className="mt-3">{notes}</SuccessNote>)}
        {err && <ErrorBox message={err} className="mt-3" />}

        <Divider />
        <Toggle label="AI review pass" hint="Drafts, critiques, then fixes weak cuts. Slower."
          value={reviewPass} onChange={setReviewPass} />
      </Panel>

      <ActionBar>
        <Btn primary size="lg" icon="film" onClick={() => onRender(items, title, reviewPass)} disabled={busy || revising || !items.length}
          className="w-full">
          Render this cut
        </Btn>
      </ActionBar>
    </>
  )
}

function ReviewSummary({ review }) {
  if (!review || !review.critique) return null
  const c = review.critique
  return (
    <Panel>
      <SectionHead
        title="AI review"
        right={c.score != null && (
          <span className="num text-[0.8rem] font-semibold px-2.5 py-1 rounded-full bg-white/[0.06] text-fg flex-shrink-0">
            Draft {c.score}/10
          </span>
        )}
      />
      {c.summary && <p className="text-[0.85rem] text-fg-muted mb-3 leading-relaxed">{c.summary}</p>}
      {(c.issues || []).length > 0 && (
        <ul className="space-y-2 mb-3">
          {c.issues.map((it, i) => (
            <li key={i} className="flex gap-2.5 text-[0.8rem] text-fg-muted leading-snug">
              <span className="num flex-shrink-0 text-[0.72rem] font-semibold text-fg bg-ink-700 rounded-md px-1.5 h-[20px] flex items-center">
                #{it.position} · {it.time_sec}s
              </span>
              <span>{it.problem}</span>
            </li>
          ))}
        </ul>
      )}
      <SuccessNote>
        {review.revised ? `Fixed before the final render: ${review.notes || ''}` : 'No changes were needed.'}
      </SuccessNote>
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
    <div className="flex items-center justify-center gap-2 my-4 text-[0.85rem] text-fg-subtle">
      {rated ? (
        <span>Thanks, the editor learns from this.</span>
      ) : (
        <>
          <span className="mr-1">How was this cut?</span>
          <IconBtn name="thumbUp" title="Good cut" onClick={() => rate('up')} />
          <IconBtn name="thumbDown" title="Bad cut" onClick={() => rate('down')} />
        </>
      )}
    </div>
  )
}

// ─── Header + step indicator ─────────────────────────────────────────────────

const STEP_NAMES = ['Clips', 'Settings', 'Generate']

function Header({ step, onBack }) {
  return (
    <header className="sticky top-0 z-20 bg-ink-950/85 backdrop-blur-xl border-b border-white/[0.05] pt-safe">
      <div className="max-w-[640px] mx-auto px-4 pt-3 pb-3">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-2.5">
            <div className="w-8 h-8 rounded-[10px] bg-brand flex items-center justify-center shadow-brand">
              <Icon name="play" className="w-4 h-4 text-white" strokeWidth={0} />
            </div>
            <div className="leading-none">
              <p className="text-[0.95rem] font-bold tracking-tight text-fg">Keemography</p>
              <p className="text-[0.68rem] text-fg-subtle mt-0.5">AI video editor</p>
            </div>
          </div>
          <p className="num text-[0.78rem] text-fg-subtle">
            Step {step} of {STEP_NAMES.length}
          </p>
        </div>

        <div className="grid grid-cols-3 gap-1.5 mt-3">
          {STEP_NAMES.map((label, i) => {
            const n = i + 1
            const done = step > n
            const active = step === n
            return (
              <button
                key={n}
                onClick={() => done && onBack(n)}
                disabled={!done}
                className="text-left group"
              >
                <span
                  className={
                    'block h-1 rounded-full ' +
                    (active ? 'bg-brand' : done ? 'bg-fg/70 group-hover:bg-fg' : 'bg-ink-600')
                  }
                />
                <span
                  className={
                    'block text-[0.72rem] mt-1.5 font-medium ' +
                    (active ? 'text-fg' : done ? 'text-fg-muted' : 'text-fg-faint')
                  }
                >
                  {label}
                </span>
              </button>
            )
          })}
        </div>
      </div>
    </header>
  )
}

function Stat({ label, value }) {
  return (
    <div className="rounded-2xl bg-ink-900 border border-white/[0.06] px-3.5 py-3">
      <p className="text-[0.72rem] text-fg-subtle">{label}</p>
      <p className="num text-[0.95rem] text-fg font-semibold mt-0.5 truncate">{value}</p>
    </div>
  )
}

// ─── Recent videos & alerts ──────────────────────────────────────────────────

const STATUS_TEXT = {
  uploading: 'Waiting for clips', pending: 'Starting', running: 'Editing',
  planned: 'Storyboard ready', done: 'Ready', error: 'Needs attention',
}
const STATUS_DOT = {
  done: 'bg-emerald-400', planned: 'bg-amber-400', error: 'bg-brand', running: 'bg-sky-400', pending: 'bg-sky-400',
}

function RecentVideos({ onOpen }) {
  const [jobs, setJobs] = useState([])
  useEffect(() => { listJobs().then(setJobs).catch(() => {}) }, [])
  if (!jobs.length) return null
  return (
    <Panel className="!p-0 overflow-hidden">
      <p className="text-[0.9rem] text-fg font-medium px-4 sm:px-5 pt-4 pb-2">Recent videos</p>
      <div className="divide-y divide-white/[0.05]">
        {jobs.map((j) => (
          <button key={j.job_id} onClick={() => onOpen(j.job_id)}
            className="flex items-center gap-3 w-full text-left px-4 sm:px-5 min-h-[56px] hover:bg-white/[0.03]">
            <span className="text-[0.88rem] text-fg truncate flex-1">{j.title}</span>
            <span className="flex items-center gap-1.5 flex-shrink-0">
              <span className={'w-2 h-2 rounded-full ' + (STATUS_DOT[j.status] || 'bg-zinc-500')} />
              <span className="text-[0.75rem] text-fg-subtle">{STATUS_TEXT[j.status] || j.status}</span>
            </span>
            <Icon name="right" className="w-4 h-4 text-fg-faint flex-shrink-0" />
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
      <Btn icon="bell" onClick={enable} disabled={state === 'busy'} className="w-full">Alert me when it's ready</Btn>
      {error && <ErrorBox message={error} className="mt-2" />}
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
  aiTitle: true,
  titleText: '',
  engine: '', // mac | gpt; empty = whichever the server suggests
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
  const [engines, setEngines] = useState(null)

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

  // Start each step at the top of the page.
  useEffect(() => { window.scrollTo({ top: 0 }) }, [step])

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
        engine,
        titleText: settings.showOpeningCard && !settings.aiTitle ? settings.titleText : '',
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
  const handleRender = async (items, title, withReview = reviewPass) => {
    setError('')
    setClipAnalysis([])
    setReview(null)
    setJobStatus('running')
    setProgress(67)
    setMessage('Rendering…')
    setStartTime(Date.now())
    window.scrollTo({ top: 0, behavior: 'smooth' })
    try {
      await renderPlan(jobId, items, { title, reviewPass: withReview })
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
    setSettings((s) => ({ ...s, titleText: '' }))
    setStep(1)
  }

  // Check again on every step, so opening Ollama or finishing a download shows up.
  useEffect(() => { getEngines().then(setEngines).catch(() => {}) }, [step])
  const engine = settings.engine || engines?.default || ''
  const macNotReady = engine === 'mac' && engines && !engines.mac.ready

  const isRunning = jobStatus === 'running'
  const needsTitle = settings.showOpeningCard && !settings.aiTitle && !settings.titleText.trim()
  const showGenerate = step === 3 && !isRunning && clips.length > 0 && jobStatus !== 'done' && jobStatus !== 'planned'
  const aspectLabel = ASPECTS.find((a) => a.value === settings.aspect)?.label || settings.aspect

  return (
    <div className="min-h-screen bg-ink-950">
      {/* Inside the iPhone app, the app's own bar (with Close) is the header. */}
      {!nativeApp && <Header step={step} onBack={(n) => { if (!isRunning) resetJob(); setStep(n) }} />}

      {/* ── Step content ──────────────────────────────────────────── */}
      <main className={'max-w-[640px] mx-auto px-4 pb-36 ' + (nativeApp ? 'pt-3' : 'pt-5')}>

        {/* ══════════════ STEP 1 — CLIPS ══════════════ */}
        {step === 1 && (
          <div>
            <Panel>
              <SectionHead title="Add your footage" hint="Pick clips from your phone, or paste links below." />
              <UploadZone clips={clips} onAdd={handleAddClips} onRemove={handleRemoveClip} />
            </Panel>

            <Panel>
              <div className="flex items-center gap-2 mb-3">
                <Icon name="link" className="w-4 h-4 text-fg-subtle" />
                <p className="text-[0.9rem] text-fg font-medium">From a link</p>
              </div>
              <UrlFetcher onAdd={handleAddClips} />
            </Panel>

            <RecentVideos onOpen={openJob} />

            <ActionBar>
              <Btn
                primary
                size="lg"
                onClick={() => setStep(2)}
                disabled={clips.length === 0}
                className="w-full"
              >
                {clips.length > 0
                  ? `Continue with ${clips.length} clip${clips.length > 1 ? 's' : ''}`
                  : 'Add clips to continue'}
                {clips.length > 0 && <Icon name="right" className="w-[18px] h-[18px]" />}
              </Btn>
            </ActionBar>
          </div>
        )}

        {/* ══════════════ STEP 2 — SETTINGS ══════════════ */}
        {step === 2 && (
          <div>
            {/* Story */}
            <Panel>
              <SectionHead title="What's the story?" hint="The AI uses this to rank and arrange your clips." />
              <Textarea
                value={storyline}
                onChange={(e) => setStoryline(e.target.value)}
                placeholder="e.g. A behind-the-scenes look at a golden-hour photoshoot. Raw, emotional, cinematic."
                rows={4}
              />
            </Panel>

            {/* Which AI */}
            <Panel>
              <SectionHead title="Which AI edits this video?" />
              <EnginePicker engines={engines} value={engine} clipCount={clips.length}
                onChange={(id) => {
                  setSettings((s) => ({ ...s, engine: id }))
                  getEngines().then(setEngines).catch(() => {})
                }} />
            </Panel>

            {/* Settings */}
            <Panel>
              <SectionHead title="Style" />
              <SettingsPanel settings={settings} onChange={setSettings} />
            </Panel>

            {/* Music */}
            <Panel>
              <SectionHead title="Music" hint="Optional. The AI picks the best section to use." />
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

            {/* Advanced: keyword filters + API key */}
            <Panel className="!p-0 overflow-hidden">
              <button
                onClick={() => setShowKeywords(!showKeywords)}
                className="flex items-center gap-3 w-full text-left px-4 sm:px-5 min-h-[56px]"
              >
                <Icon name="search" className="w-[18px] h-[18px] text-fg-subtle" />
                <span className="flex-1 text-[0.92rem] text-fg">Keyword filters</span>
                <span className="text-[0.75rem] text-fg-subtle">Optional</span>
                <Icon name={showKeywords ? 'up' : 'down'} className="w-5 h-5 text-fg-subtle" />
              </button>
              {showKeywords && (
                <div className="px-4 sm:px-5 pb-4 grid grid-cols-1 sm:grid-cols-2 gap-3">
                  <div>
                    <p className="text-[0.8rem] text-fg-muted mb-1.5">Prioritize</p>
                    <Input
                      value={priorityKw}
                      onChange={(e) => setPriorityKw(e.target.value)}
                      placeholder="dance, culture, joy"
                    />
                  </div>
                  <div>
                    <p className="text-[0.8rem] text-fg-muted mb-1.5">Exclude</p>
                    <Input
                      value={excludeKw}
                      onChange={(e) => setExcludeKw(e.target.value)}
                      placeholder="blurry, quiet"
                    />
                  </div>
                </div>
              )}
              <div className="h-px bg-white/[0.05]" />
              <button
                onClick={() => setShowApiKey(!showApiKey)}
                className="flex items-center gap-3 w-full text-left px-4 sm:px-5 min-h-[56px]"
              >
                <Icon name="key" className="w-[18px] h-[18px] text-fg-subtle" />
                <span className="flex-1 text-[0.92rem] text-fg">Use a different API key</span>
                <Icon name={showApiKey ? 'up' : 'down'} className="w-5 h-5 text-fg-subtle" />
              </button>
              {showApiKey && (
                <div className="px-4 sm:px-5 pb-4">
                  <Input
                    value={apiKeyInput}
                    onChange={(e) => setApiKeyInput(e.target.value)}
                    placeholder="sk-… (leave empty to use the server's key)"
                    type="password"
                  />
                </div>
              )}
            </Panel>

            <ActionBar>
              {storyline.trim().length === 0 && (
                <p className="text-[0.75rem] text-fg-subtle text-center mb-2">
                  Add a story description to continue
                </p>
              )}
              {storyline.trim().length > 0 && needsTitle && (
                <p className="text-[0.75rem] text-fg-subtle text-center mb-2">
                  Type a title, or let AI write it
                </p>
              )}
              <div className="flex gap-2">
                <Btn size="lg" icon="left" onClick={() => setStep(1)} className="px-4" title="Back">
                  <span className="sr-only">Back</span>
                </Btn>
                <Btn
                  primary
                  size="lg"
                  onClick={() => setStep(3)}
                  disabled={storyline.trim().length === 0 || needsTitle || macNotReady}
                  className="flex-1"
                >
                  Review and generate
                  <Icon name="right" className="w-[18px] h-[18px]" />
                </Btn>
              </div>
            </ActionBar>
          </div>
        )}

        {/* ══════════════ STEP 3 — GENERATE ══════════════ */}
        {step === 3 && (
          <div>
            {/* Summary */}
            {showGenerate && (
              <Panel>
                <SectionHead title="Ready to generate" />
                <div className="grid grid-cols-2 gap-2">
                  <Stat label="Clips" value={clips.length} />
                  <Stat label="Tone" value={settings.tone} />
                  <Stat label="Length" value={`${settings.targetDuration}s`} />
                  <Stat label="Shape" value={aspectLabel} />
                  <Stat label="AI" value={engine === 'mac' ? 'My Mac' : 'GPT'} />
                  <Stat label="AI cost" value={engine === 'mac' ? 'Free' : gptPrice(clips.length)} />
                </div>
                <p className="text-[0.85rem] text-fg-muted mt-3 italic leading-snug line-clamp-3">
                  “{storyline.slice(0, 160)}{storyline.length > 160 ? '…' : ''}”
                </p>
                <div className="rounded-2xl bg-ink-900 border border-white/[0.06] px-4 mt-4 divide-y divide-white/[0.05]">
                  <Toggle label="Review storyboard first" hint="See and edit the plan before it renders"
                    value={useStoryboard} onChange={setUseStoryboard} />
                  <Toggle label="AI review pass" hint="Slower, catches weak cuts"
                    value={reviewPass} onChange={setReviewPass} />
                </div>
                <Btn ghost size="sm" icon="edit" onClick={() => setStep(2)} className="mt-3 -ml-2">
                  Edit settings
                </Btn>
              </Panel>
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
                <p className="text-[0.8rem] text-fg-subtle text-center leading-snug px-4">
                  You can lock your phone or close this now. The editor keeps working.
                </p>
                {!nativeApp && (
                  <div className="flex justify-center mt-3">
                    <Btn ghost size="sm" icon="plus" onClick={startNew}>Start another video</Btn>
                  </div>
                )}
              </>
            )}

            {error && !isRunning && jobStatus !== 'error' && <ErrorBox message={error} className="mb-3" />}

            {/* Storyboard */}
            {jobStatus === 'planned' && planData && jobId && (
              <Storyboard jobId={jobId} data={planData} busy={isRunning} onRender={handleRender}
                reviewPass={reviewPass} setReviewPass={setReviewPass} />
            )}

            {/* Generate button */}
            {showGenerate && (
              <ActionBar>
                <Btn
                  primary
                  size="lg"
                  icon="sparkle"
                  onClick={handleGenerate}
                  disabled={isRunning}
                  className="w-full"
                >
                  Generate video
                </Btn>
              </ActionBar>
            )}

            {/* Error recovery buttons */}
            {jobStatus === 'error' && !isRunning && (
              <div className="grid grid-cols-2 gap-2 mb-3">
                {planData && (
                  <Btn icon="film" onClick={backToStoryboard} className="col-span-2">
                    Back to storyboard
                  </Btn>
                )}
                {clips.length > 0 ? (
                  <Btn icon="edit" onClick={() => { resetJob(); setStep(2) }} className="col-span-2">
                    Change settings
                  </Btn>
                ) : (
                  <Btn primary icon="plus" onClick={startNew} className="col-span-2">
                    Start a new video
                  </Btn>
                )}
              </div>
            )}

            {/* Result */}
            {jobStatus === 'done' && jobId && (
              <>
                <ResultPanel jobId={jobId} />
                <RateResult jobId={jobId} />
                <RetitlePanel jobId={jobId} onRender={handleRender} />
                <ReviewSummary review={review} />
                <div className="grid grid-cols-2 gap-2 mb-3">
                  <Btn icon="film" onClick={backToStoryboard} className="col-span-2">
                    Edit storyboard and re-render
                  </Btn>
                  {clips.length > 0 && (
                    <>
                      <Btn icon="refresh" onClick={handleGenerate}>
                        Regenerate
                      </Btn>
                      <Btn icon="edit" onClick={() => { resetJob(); setStep(2) }}>
                        Edit settings
                      </Btn>
                    </>
                  )}
                </div>
                <div className="flex justify-center">
                  <Btn ghost size="sm" icon="plus" onClick={startNew}>
                    Start a new video
                  </Btn>
                </div>
              </>
            )}

            {/* Clip analysis */}
            {clipAnalysis.length > 0 && <ClipAnalysis clips={clipAnalysis} />}
          </div>
        )}

      </main>
    </div>
  )
}
