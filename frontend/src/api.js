// All API calls go through this module.
// The Vite proxy forwards /index, /query, /channels to localhost:8000
// so no CORS issues in development.

const BASE = import.meta.env.VITE_API_URL || ''

async function request(method, path, body) {
  const res = await fetch(`${BASE}${path}`, {
    method,
    headers: { 'Content-Type': 'application/json' },
    body: body ? JSON.stringify(body) : undefined,
  })
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }))
    throw new Error(err.detail || `HTTP ${res.status}`)
  }
  return res.json()
}

export const api = {
  // Start indexing a channel in the background
  startIndex: (channelUrl, maxVideos = 50) =>
    request('POST', '/index', { channel_url: channelUrl, max_videos: maxVideos }),

  // Poll indexing status (call every 2s until status === 'complete')
  getStatus: (channelId) =>
    request('GET', `/index/status/${encodeURIComponent(channelId)}`),

  // Ask a question against an indexed channel
  query: (channelId, query) =>
    request('POST', '/query', { channel_id: channelId, query }),

  // List all indexed channels
  listChannels: () =>
    request('GET', '/channels'),

  // Health check
  health: () =>
    request('GET', '/health'),

  // Get backend logs
  getLogs: () =>
    request('GET', '/logs'),
}
