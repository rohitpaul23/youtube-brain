import { useState, useEffect, useRef, useCallback } from 'react'
import { api } from './api.js'

// ─── CSS-in-JS via a style tag ────────────────────────────────────────────────
const STYLES = `
  *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

  :root {
    --ink:      #0f0e0d;
    --paper:    #f5f2ed;
    --cream:    #ede9e2;
    --rule:     #d6d0c6;
    --muted:    #8a8278;
    --accent:   #c0392b;
    --accent2:  #2c5f8a;
    --mono:     'DM Mono', monospace;
    --serif:    'DM Serif Display', Georgia, serif;
    --sans:     'DM Sans', system-ui, sans-serif;
  }

  html, body, #root {
    height: 100%;
    background: var(--paper);
    color: var(--ink);
    font-family: var(--sans);
    font-size: 15px;
    line-height: 1.6;
  }

  /* ── Layout ── */
  .shell {
    height: 100vh;
    display: grid;
    grid-template-columns: 300px 1fr 350px;
    grid-template-rows: auto 1fr;
    overflow: hidden;
  }

  .masthead {
    grid-column: 1 / -1;
    border-bottom: 1.5px solid var(--ink);
    padding: 18px 32px;
    display: flex;
    align-items: baseline;
    gap: 20px;
    background: var(--paper);
  }

  .masthead-title {
    font-family: var(--serif);
    font-size: 26px;
    letter-spacing: -0.5px;
    line-height: 1;
  }

  .masthead-title span { color: var(--accent); }

  .masthead-tag {
    font-family: var(--mono);
    font-size: 11px;
    color: var(--muted);
    letter-spacing: 0.06em;
    text-transform: uppercase;
    border: 1px solid var(--rule);
    padding: 2px 8px;
    border-radius: 2px;
  }

  .masthead-right {
    margin-left: auto;
    display: flex;
    align-items: center;
    gap: 10px;
  }

  .health-dot {
    width: 7px; height: 7px;
    border-radius: 50%;
    background: #22c55e;
    display: inline-block;
  }
  .health-dot.offline { background: var(--rule); }

  /* ── Sidebar ── */
  .sidebar {
    border-right: 1.5px solid var(--ink);
    padding: 24px 20px;
    display: flex;
    flex-direction: column;
    gap: 24px;
    background: var(--cream);
    overflow-y: auto;
  }

  .sidebar-section-label {
    font-family: var(--mono);
    font-size: 10px;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: var(--muted);
    margin-bottom: 10px;
  }

  /* ── Log Sidebar ── */
  .log-sidebar {
    border-left: 1.5px solid var(--ink);
    background: #1e1e1e;
    color: #a9b7c6;
    display: flex;
    flex-direction: column;
    overflow: hidden;
  }
  .log-header {
    padding: 12px 16px;
    border-bottom: 1.5px solid #333;
    font-family: var(--mono);
    font-size: 11px;
    color: #fff;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    background: #2b2b2b;
  }
  .log-content {
    flex: 1;
    overflow-y: auto;
    padding: 12px;
    font-family: var(--mono);
    font-size: 11px;
    line-height: 1.5;
    white-space: pre-wrap;
    word-wrap: break-word;
  }
  .log-line { margin-bottom: 4px; }
  .log-line.error { color: #ff6b6b; }
  .log-line.warn { color: #feca57; }

  /* Index form */
  .index-form { display: flex; flex-direction: column; gap: 8px; }

  .field-label {
    font-size: 12px;
    color: var(--muted);
    font-weight: 500;
    margin-bottom: 3px;
  }

  input[type="text"], input[type="number"] {
    width: 100%;
    background: var(--paper);
    border: 1px solid var(--rule);
    border-radius: 3px;
    padding: 8px 10px;
    font-family: var(--mono);
    font-size: 12px;
    color: var(--ink);
    outline: none;
    transition: border-color 0.15s;
  }
  input[type="text"]:focus, input[type="number"]:focus {
    border-color: var(--accent2);
  }

  .btn {
    font-family: var(--sans);
    font-size: 13px;
    font-weight: 500;
    padding: 8px 14px;
    border: 1.5px solid var(--ink);
    border-radius: 3px;
    background: var(--ink);
    color: var(--paper);
    cursor: pointer;
    transition: background 0.15s, color 0.15s;
    letter-spacing: 0.01em;
  }
  .btn:hover { background: var(--accent); border-color: var(--accent); }
  .btn:disabled { opacity: 0.4; cursor: not-allowed; }
  .btn.ghost {
    background: transparent;
    color: var(--ink);
  }
  .btn.ghost:hover { background: var(--ink); color: var(--paper); }

  /* Progress */
  .progress-wrap {
    background: var(--paper);
    border: 1px solid var(--rule);
    border-radius: 3px;
    height: 4px;
    overflow: hidden;
    margin-top: 4px;
  }
  .progress-bar {
    height: 100%;
    background: var(--accent);
    transition: width 0.4s ease, background-color 0.4s ease;
  }
  .progress-bar.success {
    background: #22c55e;
    box-shadow: 0 0 4px #22c55e;
  }
  .success-dot {
    width: 8px;
    height: 8px;
    background: #22c55e;
    border-radius: 50%;
    box-shadow: 0 0 6px #22c55e;
    display: inline-block;
  }

  .status-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 12px;
    color: var(--muted);
    margin-top: 4px;
  }

  /* Channel list */
  .channel-list { display: flex; flex-direction: column; gap: 4px; }

  .channel-item {
    display: flex;
    align-items: center;
    gap: 8px;
    padding: 8px 10px;
    border-radius: 3px;
    cursor: pointer;
    border: 1px solid transparent;
    transition: background 0.1s, border-color 0.1s;
    background: var(--paper);
  }
  .channel-item:hover { border-color: var(--rule); }
  .channel-item.active {
    border-color: var(--ink);
    background: var(--ink);
    color: var(--paper);
  }
  .channel-item.active .ch-meta { color: #aaa; }

  .ch-name {
    font-size: 13px;
    font-weight: 500;
    flex: 1;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  .ch-meta {
    font-family: var(--mono);
    font-size: 10px;
    color: var(--muted);
    flex-shrink: 0;
  }

  /* ── Main content ── */
  .main {
    display: flex;
    flex-direction: column;
    overflow: hidden;
  }

  /* Empty state */
  .empty-state {
    flex: 1;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    gap: 12px;
    padding: 40px;
    text-align: center;
  }
  .empty-title {
    font-family: var(--serif);
    font-size: 32px;
    color: var(--rule);
    line-height: 1.2;
  }
  .empty-sub {
    font-size: 14px;
    color: var(--muted);
    max-width: 320px;
  }

  /* Query area */
  .query-bar {
    border-bottom: 1.5px solid var(--ink);
    padding: 16px 28px;
    display: flex;
    gap: 10px;
    align-items: flex-end;
    background: var(--paper);
  }

  .query-input-wrap { flex: 1; }

  textarea {
    width: 100%;
    background: transparent;
    border: none;
    outline: none;
    font-family: var(--serif);
    font-size: 20px;
    color: var(--ink);
    resize: none;
    line-height: 1.3;
    letter-spacing: -0.2px;
  }
  textarea::placeholder { color: var(--rule); }

  .query-meta {
    font-family: var(--mono);
    font-size: 11px;
    color: var(--muted);
    margin-top: 4px;
  }

  /* Answer area */
  .answer-scroll {
    flex: 1;
    overflow-y: auto;
    padding: 28px;
  }

  /* Thinking state */
  .thinking {
    display: flex;
    align-items: center;
    gap: 10px;
    color: var(--muted);
    font-size: 14px;
    padding: 20px 0;
  }
  .dots span {
    display: inline-block;
    width: 5px; height: 5px;
    border-radius: 50%;
    background: var(--muted);
    animation: pulse 1.2s ease-in-out infinite;
    margin-right: 3px;
  }
  .dots span:nth-child(2) { animation-delay: 0.2s; }
  .dots span:nth-child(3) { animation-delay: 0.4s; }
  @keyframes pulse {
    0%, 80%, 100% { transform: scale(0.7); opacity: 0.4; }
    40% { transform: scale(1); opacity: 1; }
  }

  /* Answer block */
  .answer-block {
    animation: fadeUp 0.35s ease;
  }
  @keyframes fadeUp {
    from { opacity: 0; transform: translateY(8px); }
    to   { opacity: 1; transform: translateY(0); }
  }

  .answer-query {
    font-family: var(--serif);
    font-style: italic;
    font-size: 18px;
    color: var(--muted);
    margin-bottom: 16px;
    border-left: 3px solid var(--rule);
    padding-left: 14px;
    line-height: 1.4;
  }

  .answer-text {
    font-size: 15px;
    line-height: 1.75;
    color: var(--ink);
    max-width: 680px;
  }

  .answer-text .cite {
    font-family: var(--mono);
    font-size: 11px;
    color: var(--accent2);
    vertical-align: super;
    font-weight: 500;
    cursor: default;
  }

  .gap-notice {
    font-size: 14px;
    color: var(--muted);
    font-style: italic;
    padding: 14px 16px;
    border: 1px dashed var(--rule);
    border-radius: 3px;
    max-width: 560px;
  }

  /* Sources */
  .sources-header {
    font-family: var(--mono);
    font-size: 10px;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: var(--muted);
    margin: 24px 0 10px;
    padding-bottom: 6px;
    border-bottom: 1px solid var(--rule);
    max-width: 680px;
  }

  .sources-grid {
    display: flex;
    flex-direction: column;
    gap: 6px;
    max-width: 680px;
  }

  .source-card {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 10px 14px;
    border: 1px solid var(--rule);
    border-radius: 3px;
    text-decoration: none;
    color: inherit;
    background: var(--paper);
    transition: border-color 0.15s, background 0.15s;
  }
  .source-card:hover {
    border-color: var(--accent2);
    background: var(--cream);
  }

  .source-index {
    font-family: var(--mono);
    font-size: 11px;
    font-weight: 500;
    color: var(--accent2);
    flex-shrink: 0;
    min-width: 36px;
  }

  .source-body { flex: 1; overflow: hidden; }

  .source-title {
    font-size: 13px;
    font-weight: 500;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }

  .source-snippet {
    font-size: 12px;
    color: var(--muted);
    overflow: hidden;
    white-space: nowrap;
    text-overflow: ellipsis;
    margin-top: 1px;
  }

  .source-ts {
    font-family: var(--mono);
    font-size: 12px;
    color: var(--accent);
    flex-shrink: 0;
    font-weight: 500;
  }

  .yt-arrow {
    font-size: 12px;
    color: var(--rule);
    flex-shrink: 0;
  }

  /* Metadata bar */
  .answer-meta {
    margin-top: 24px;
    padding-top: 12px;
    border-top: 1px solid var(--rule);
    display: flex;
    gap: 20px;
    font-family: var(--mono);
    font-size: 11px;
    color: var(--muted);
    max-width: 680px;
    flex-wrap: wrap;
  }

  /* History */
  .history-list {
    display: flex;
    flex-direction: column;
    gap: 2px;
    margin-bottom: 16px;
    max-width: 680px;
  }

  .history-item {
    font-size: 13px;
    color: var(--muted);
    cursor: pointer;
    padding: 4px 0;
    border-bottom: 1px solid var(--rule);
    overflow: hidden;
    white-space: nowrap;
    text-overflow: ellipsis;
    transition: color 0.1s;
  }
  .history-item:hover { color: var(--ink); }
  .history-item::before {
    content: '↺ ';
    font-family: var(--mono);
    font-size: 11px;
    color: var(--rule);
  }

  /* Error toast */
  .toast {
    position: fixed;
    bottom: 24px;
    right: 24px;
    background: var(--accent);
    color: white;
    padding: 10px 16px;
    border-radius: 3px;
    font-size: 13px;
    font-weight: 500;
    animation: fadeUp 0.2s ease;
    z-index: 999;
    max-width: 340px;
  }

  /* Scrollbar */
  .answer-scroll::-webkit-scrollbar { width: 5px; }
  .answer-scroll::-webkit-scrollbar-track { background: transparent; }
  .answer-scroll::-webkit-scrollbar-thumb { background: var(--rule); border-radius: 3px; }
`

// ─── Inline citation renderer ─────────────────────────────────────────────────
function renderAnswerText(text) {
  // Replace [Doc N] with styled superscript spans
  const parts = text.split(/(\[Doc \d+(?:,\s*(?:Doc\s*)?\d+)*\])/gi)
  return parts.map((part, i) => {
    const match = part.match(/^\[(.+)\]$/)
    if (match) {
      return <span key={i} className="cite">{part}</span>
    }
    return <span key={i}>{part}</span>
  })
}

// ─── Components ───────────────────────────────────────────────────────────────

function Thinking() {
  return (
    <div className="thinking">
      <div className="dots">
        <span /><span /><span />
      </div>
      <span>Searching transcripts...</span>
    </div>
  )
}

function SourceCard({ source }) {
  return (
    <a
      href={source.youtube_url}
      target="_blank"
      rel="noopener noreferrer"
      className="source-card"
    >
      <span className="source-index">Doc {source.index}</span>
      <div className="source-body">
        <div className="source-title">{source.video_title}</div>
        {source.text_snippet && (
          <div className="source-snippet">"{source.text_snippet}"</div>
        )}
      </div>
      <span className="source-ts">{source.timestamp}</span>
      <span className="yt-arrow">↗</span>
    </a>
  )
}

function AnswerBlock({ result }) {
  const isGap = result.answer && result.answer.includes('do not contain sufficient information')

  return (
    <div className="answer-block">
      <div className="answer-query">"{result.query}"</div>

      {isGap ? (
        <div className="gap-notice">{result.answer}</div>
      ) : (
        <div className="answer-text">
          {renderAnswerText(result.answer)}
        </div>
      )}

      {result.sources && result.sources.length > 0 && (
        <>
          <div className="sources-header">
            {result.sources.length} source{result.sources.length !== 1 ? 's' : ''} cited
          </div>
          <div className="sources-grid">
            {result.sources.map(src => (
              <SourceCard key={src.index} source={src} />
            ))}
          </div>
        </>
      )}

      {result.metadata && (
        <div className="answer-meta">
          <span>model: {result.metadata.model}</span>
          <span>backend: {result.metadata.backend}</span>
          {result.metadata.input_tokens && (
            <span>tokens: {result.metadata.input_tokens}↑ {result.metadata.output_tokens}↓</span>
          )}
          <span>chunks: {result.metadata.chunks_used}</span>
        </div>
      )}
    </div>
  )
}

function IndexForm({ onIndexed }) {
  const [url, setUrl] = useState('')
  const [maxVideos, setMaxVideos] = useState(50)
  const [indexing, setIndexing] = useState(false)
  const [progress, setProgress] = useState(null)
  const pollRef = useRef(null)

  const startIndexing = async () => {
    if (!url.trim()) return
    setIndexing(true)
    setProgress({ status: 'starting', percent: 0, step: 'Connecting...' })

    try {
      const res = await api.startIndex(url.trim(), maxVideos)
      const queryId = res.channel_url || url.trim()

      // Poll for progress
      pollRef.current = setInterval(async () => {
        try {
          const status = await api.getStatus(queryId)
          const isDone = status.status === 'complete' || status.status === 'completed'
          const pct = isDone ? 100 : (status.progress || 0)

          setProgress({
            status: status.status,
            percent: pct,
            step: status.step || status.status,
            progress: status.progress,
            total: status.total,
            channelId: status.channel_id || queryId,
          })

          if (isDone) {
            clearInterval(pollRef.current)
            setIndexing(false)
            onIndexed(status.channel_id || queryId)
          } else if (status.status === 'error') {
            clearInterval(pollRef.current)
            setIndexing(false)
            setProgress(p => ({ ...p, step: 'Error — check server logs' }))
          }
        } catch (e) {
          // polling error — keep trying
        }
      }, 2000)
    } catch (e) {
      setIndexing(false)
      setProgress({ status: 'error', percent: 0, step: e.message })
    }
  }

  useEffect(() => () => clearInterval(pollRef.current), [])

  const stepLabels = {
    fetching:      'Fetching video list...',
    transcripts:   'Downloading transcripts...',
    embedding:     'Embedding chunks...',
    building_bm25: 'Building search index...',
    complete:      'Complete',
    completed:     'Complete',
    error:         'Error',
    starting:      'Starting...',
    crawling:      'Crawling channel...',
    fetching_transcripts: 'Downloading transcripts...',
    indexing:      'Building search index...',
  }

  return (
    <div className="index-form">
      <div>
        <div className="field-label">Channel URL</div>
        <input
          type="text"
          value={url}
          onChange={e => setUrl(e.target.value)}
          placeholder="youtube.com/@channel"
          onKeyDown={e => e.key === 'Enter' && !indexing && startIndexing()}
          disabled={indexing}
        />
      </div>
      <div>
        <div className="field-label">Max videos</div>
        <input
          type="number"
          value={maxVideos}
          min={1}
          max={500}
          onChange={e => setMaxVideos(Number(e.target.value))}
          disabled={indexing}
        />
      </div>
      <button className="btn" onClick={startIndexing} disabled={indexing || !url.trim()}>
        {indexing ? 'Indexing...' : 'Index channel'}
      </button>

      {progress && (
        <div>
          <div className="progress-wrap">
            <div 
              className={`progress-bar ${progress.status === 'completed' || progress.status === 'complete' ? 'success' : ''}`}
              style={{ width: `${progress.percent}%` }} 
            />
          </div>
          <div className="status-row">
            <span style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
              {(progress.status === 'complete' || progress.status === 'completed') && (
                <span className="success-dot" />
              )}
              {stepLabels[progress.status] || progress.step}
            </span>
            <span>
              {progress.percent}%
            </span>
          </div>
        </div>
      )}
    </div>
  )
}

// ─── Main App ─────────────────────────────────────────────────────────────────

export default function App() {
  const [channels, setChannels] = useState([])
  const [activeChannel, setActiveChannel] = useState(null)
  const [query, setQuery] = useState('')
  const [results, setResults] = useState([])          // history of answers
  const [currentResult, setCurrentResult] = useState(null)
  const [loading, setLoading] = useState(false)
  const [toast, setToast] = useState(null)
  const [healthy, setHealthy] = useState(null)
  const [logs, setLogs] = useState([])
  const textareaRef = useRef(null)
  const scrollRef = useRef(null)
  const logScrollRef = useRef(null)

  // Health check + load channels + logs on mount
  useEffect(() => {
    const fetchLogs = () => {
      api.getLogs().then(data => {
        setLogs(data.logs || [])
        // Auto scroll to bottom of logs
        if (logScrollRef.current) {
          logScrollRef.current.scrollTop = logScrollRef.current.scrollHeight
        }
      }).catch(() => {})
    }
    
    // Initial fetch
    fetchLogs()
    
    // Poll logs every 2s
    const logInterval = setInterval(fetchLogs, 2000)

    api.health()
      .then(() => setHealthy(true))
      .catch(() => setHealthy(false))

    api.listChannels()
      .then(data => {
        setChannels(data.channels || [])
        if (data.channels && data.channels.length > 0) {
          setActiveChannel(data.channels[0].channel_id)
        }
      })
      .catch(() => {})
      
    return () => clearInterval(logInterval)
  }, [])

  const showToast = (msg) => {
    setToast(msg)
    setTimeout(() => setToast(null), 4000)
  }

  const handleIndexed = (channelId) => {
    // Refresh channel list after indexing
    api.listChannels()
      .then(data => {
        setChannels(data.channels || [])
        setActiveChannel(channelId)
      })
      .catch(() => {})
  }

  const handleQuery = async () => {
    const q = query.trim()
    if (!q || !activeChannel || loading) return

    setLoading(true)
    setCurrentResult(null)

    try {
      const data = await api.query(activeChannel, q)
      const result = { ...data, query: q }
      setCurrentResult(result)
      setResults(prev => [result, ...prev.slice(0, 9)])  // keep last 10
      setQuery('')
      setTimeout(() => {
        scrollRef.current?.scrollTo({ top: 0, behavior: 'smooth' })
      }, 50)
    } catch (e) {
      showToast(e.message)
    } finally {
      setLoading(false)
    }
  }

  const activeChannelName = channels.find(c => c.channel_id === activeChannel)?.channel_title
    || activeChannel

  return (
    <>
      <style>{STYLES}</style>

      <div className="shell">
        {/* Masthead */}
        <header className="masthead">
          <h1 className="masthead-title">
            YouTube<span>Brain</span>
          </h1>
          <span className="masthead-tag">RAG · Timestamped citations</span>
          <div className="masthead-right">
            <span className={`health-dot ${healthy === false ? 'offline' : ''}`} />
            <span style={{ fontSize: 12, color: 'var(--muted)', fontFamily: 'var(--mono)' }}>
              {healthy === null ? 'connecting' : healthy ? 'api online' : 'api offline'}
            </span>
          </div>
        </header>

        {/* Sidebar */}
        <aside className="sidebar">
          <div>
            <div className="sidebar-section-label">Index a channel</div>
            <IndexForm onIndexed={handleIndexed} />
          </div>

          {channels.length > 0 && (
            <div>
              <div className="sidebar-section-label">Indexed channels</div>
              <div className="channel-list">
                {channels.map(ch => (
                  <div
                    key={ch.channel_id}
                    className={`channel-item ${activeChannel === ch.channel_id ? 'active' : ''}`}
                    onClick={() => {
                      setActiveChannel(ch.channel_id)
                      setCurrentResult(null)
                    }}
                  >
                    <div className="ch-name">
                      {ch.channel_title || ch.channel_id}
                    </div>
                    <div className="ch-meta">{ch.chunk_count?.toLocaleString() ?? '—'}</div>
                  </div>
                ))}
              </div>
            </div>
          )}
        </aside>

        {/* Main */}
        <main className="main">
          {!activeChannel ? (
            <div className="empty-state">
              <div className="empty-title">Index a channel<br />to get started.</div>
              <div className="empty-sub">
                Paste any YouTube channel URL into the sidebar. Once indexed,
                every word spoken becomes searchable.
              </div>
            </div>
          ) : (
            <>
              {/* Query bar */}
              <div className="query-bar">
                <div className="query-input-wrap">
                  <textarea
                    ref={textareaRef}
                    rows={2}
                    value={query}
                    onChange={e => setQuery(e.target.value)}
                    placeholder="Ask anything about this channel..."
                    onKeyDown={e => {
                      if (e.key === 'Enter' && !e.shiftKey) {
                        e.preventDefault()
                        handleQuery()
                      }
                    }}
                    disabled={loading}
                  />
                  <div className="query-meta">
                    {activeChannelName} · Enter to search · Shift+Enter for newline
                  </div>
                </div>
                <button
                  className="btn"
                  onClick={handleQuery}
                  disabled={loading || !query.trim()}
                >
                  {loading ? '...' : 'Ask'}
                </button>
              </div>

              {/* Answer scroll area */}
              <div className="answer-scroll" ref={scrollRef}>
                {loading && <Thinking />}

                {!loading && currentResult && (
                  <AnswerBlock result={currentResult} />
                )}

                {!loading && !currentResult && results.length === 0 && (
                  <div className="empty-state" style={{ flex: 'none', paddingTop: 60 }}>
                    <div className="empty-title" style={{ fontSize: 22 }}>
                      Ask anything.
                    </div>
                    <div className="empty-sub">
                      Every answer includes a timestamped citation
                      that opens the exact moment in the video.
                    </div>
                  </div>
                )}

                {/* Query history */}
                {!loading && results.length > 1 && (
                  <div style={{ marginTop: 40 }}>
                    <div className="sources-header" style={{ maxWidth: '100%' }}>
                      Previous questions
                    </div>
                    <div className="history-list">
                      {results.slice(1).map((r, i) => (
                        <div
                          key={i}
                          className="history-item"
                          onClick={() => {
                            setCurrentResult(r)
                            scrollRef.current?.scrollTo({ top: 0, behavior: 'smooth' })
                          }}
                        >
                          {r.query}
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            </>
          )}
        </main>
        
        {/* Log Sidebar */}
        <aside className="log-sidebar">
          <div className="log-header">
            Backend Logs
          </div>
          <div className="log-content" ref={logScrollRef}>
            {logs.length === 0 ? (
              <span style={{color: '#666'}}>No logs yet...</span>
            ) : (
              logs.map((log, i) => (
                <div 
                  key={i} 
                  className={`log-line ${log.includes('[ERROR]') ? 'error' : log.includes('[WARNING]') ? 'warn' : ''}`}
                >
                  {log}
                </div>
              ))
            )}
          </div>
        </aside>
      </div>

      {toast && <div className="toast">{toast}</div>}
    </>
  )
}
