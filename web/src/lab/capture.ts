import type { Device } from '../data'
import { useEffect, useRef, useState } from 'react'
import { apiRoot, errorText } from '../data'
import {
  blank,
  accept,
  scrub,
  replay,
  type Recording,
  type Session,
  type Network,
  type Event,
} from './records'

export type Settings = {
  prompt: string
  input_format: 'auto' | 'chat' | 'raw'
  tokens: number
  coordinate: number
  focus_layer: number | null
  run_id: string | null
  device: Device
  profile: 'auto' | 'synchronous' | 'retained'
  graph: boolean
  verify: boolean
  heads?: boolean
  attention_layer?: number | null
  attribute?: number
  attribute_from?: number | null
  target_step?: number
}

type Control = {
  model_id: string
  revision: string
  topology: string
  vocabulary: string | null
  inputs: number[]
  targets: number[]
}
type Request = Settings & { control?: Control }
async function read(request: Request, view: Network, signal: AbortSignal, notify: (e: Event) => void) {
  return readStream<Event>(
    '/trace',
    { ...request, model_id: view.id, revision: view.revision },
    signal,
    notify,
  )
}

export async function readStream<T>(
  path: string,
  body: unknown,
  signal: AbortSignal,
  notify: (e: T) => void,
) {
  const response = await fetch(apiRoot + path, {
    method: 'POST',
    signal,
    headers: { 'X-Axon': '1', 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  })
  if (!response.ok) {
    const detail = (await response.json().catch(() => ({ detail: response.statusText }))).detail
    throw Error(Array.isArray(detail) ? detail.map((v) => v.msg).join(' · ') : detail || 'Stream unavailable')
  }
  if (!response.body) throw Error('Missing stream')
  const reader = response.body.getReader(),
    decoder = new TextDecoder()
  let text = '',
    total = 0
  try {
    for (;;) {
      const { done, value } = await reader.read()
      if (done) break
      total += value.byteLength
      if (total > 65 * 1024 * 1024) throw Error('The response exceeds the streaming budget')
      text += decoder.decode(value, { stream: true })
      let i
      while ((i = text.indexOf('\n')) !== -1) {
        const row = text.slice(0, i)
        text = text.slice(i + 1)
        if (row) notify(JSON.parse(row))
      }
    }
    if (text.trim()) throw Error('Incomplete event at the end of the stream')
  } finally {
    await reader.cancel().catch(() => {})
    reader.releaseLock()
  }
}

export type Pinned = { trace: Session; request: Settings; label: string; view: Network }
export type Comparison = { saved?: Pinned; keep: (x?: Pinned) => void; label: string }

export function useCapture(
  view: Network | undefined,
  comparison: Comparison,
  recording?: Recording,
  initialRun?: string,
) {
  const { saved, keep, label } = comparison
  const reference = saved?.trace
  const sent = useRef<Request | null>(null)
  const [settings, setSettings] = useState<Settings>({
    prompt: '',
    input_format: 'auto',
    tokens: 48,
    coordinate: 0,
    focus_layer: null,
    device: 'auto',
    profile: 'auto',
    graph: true,
    verify: false,
    heads: false,
    attention_layer: null,
    attribute: 0,
    attribute_from: null,
    target_step: 0,
    ...saved?.request,
    run_id: initialRun || null,
  })
  const [trace, setTrace] = useState<Session>(() => (recording ? replay(recording) : blank()))

  const [busy, setBusy] = useState(false),
    [error, setError] = useState('')
  const [cursor, setCursor] = useState<number | null>(null),
    [playing, play] = useState(false)
  const [speed, setSpeed] = useState(6)
  const running = useRef<AbortController | null>(null)
  const last = trace.positions.length - 1
  const at = Math.max(0, Math.min(last, cursor ?? last))
  const current = trace.positions[at]
  const seek = (v: number | null) => {
    play(false)
    setCursor(v)
  }
  function toggle() {
    if (!playing && at >= last) setCursor(0)
    play(!playing)
  }
  useEffect(() => {
    if (!playing) return
    if (at >= last) {
      play(false)
      return
    }
    const timer = setTimeout(() => setCursor(at + 1), 1000 / speed)
    return () => clearTimeout(timer)
  }, [playing, at, last, speed])
  useEffect(
    () => () => {
      running.current?.abort()
      running.current = null
    },
    [],
  )
  async function start(request: Request = settings) {
    if (!view || recording || running.current) return
    const controller = new AbortController()
    running.current = controller
    sent.current = request
    setBusy(true)
    setError('')
    seek(null)
    const s = blank()
    setTrace(s)
    let paint = 0
    // Keep every event. A fast backend can complete several predictions per browser frame.
    const publish = () => {
      paint = 0
      if (running.current === controller)
        setTrace({ ...s, positions: s.positions.slice(), steps: s.steps.slice(), graphs: s.graphs.slice() })
    }
    try {
      await read(request, view, controller.signal, (e) => {
        accept(s, view, e)
        if (!paint) paint = requestAnimationFrame(publish)
      })
      if (!s.end) throw Error('The trace stopped before the final event')
    } catch (err) {
      if (running.current !== controller) return
      if (controller.signal.aborted) s.stage = 'Stopped'
      else {
        s.stage = 'Failed'
        setError(errorText(err))
      }
    } finally {
      cancelAnimationFrame(paint)
      if (running.current === controller) {
        publish()
        running.current = null
        setBusy(false)
      }
    }
  }
  async function follow() {
    if (!view || !saved?.trace.prompt || !saved.trace.end || busy || recording) return
    const a = saved.trace.prompt
    const inputs = a.tokens.map((t) => t[0]),
      targets = saved.trace.steps.map((t) => (t.forced ?? t.next[0])[0])
    if (!a.topology || inputs.includes(null) || targets.includes(null))
      return setError('Pin an unredacted trace with complete token IDs.')
    const control = {
      model_id: a.model_id,
      revision: a.revision,
      topology: a.topology,
      vocabulary: a.vocabulary ?? null,
      inputs: inputs as number[],
      targets: targets as number[],
    }
    const request: Settings = {
      ...settings,
      prompt: saved.request.prompt,
      input_format: saved.request.input_format,
      tokens: targets.length,
    }
    if ((request.target_step ?? 0) >= targets.length) request.target_step = 0
    setSettings(request)
    await start({ ...request, control })
  }

  function clear() {
    if (busy || recording) return
    setTrace(blank())
    keep()
    sent.current = null
    setSettings((old) => ({ ...old, prompt: '' }))
    seek(null)
    setError('')
  }
  return {
    settings,
    edit: (v: Partial<Settings>) => setSettings((s) => ({ ...s, ...v })),
    trace,
    busy,
    error,
    start,
    repeat: (extra: Partial<Settings>) => {
      if (!sent.current || busy || recording) return
      const { control, ...next } = { ...sent.current, ...extra }
      setSettings(next)
      return start({ ...next, control })
    },
    stop: () => running.current?.abort(),
    clear,
    current,
    at,
    last,
    cursor,
    seek,
    toggle,
    playing,
    speed,
    setSpeed,
    reference,
    follow,
    referenceView: saved?.view,
    referenceLabel: saved?.label,
    pin: () => {
      if (reference) keep()
      else if (sent.current && trace.end && trace.end.verification?.status !== 'different') {
        const { control, ...savedRequest } = sent.current
        if (view) keep({ trace, request: savedRequest, label, view })
      }
    },
    offline: !!recording,
  }
}
export type Capture = ReturnType<typeof useCapture>

export async function save(view: Network, trace: Session, redacted: boolean, html: boolean) {
  const data = scrub(trace, view, redacted)
  let text = JSON.stringify(data)
  if (html) {
    const r = await fetch('/trace.html')
    const template = await r.text()
    const marker = ['<!--', 'AXON_TRACE', '-->'].join('')
    if (!r.ok || template.split(marker).length !== 2) throw Error('Missing the standalone viewer template')
    const inert = text.replaceAll('<', '\\u003c').replaceAll('>', '\\u003e').replaceAll('&', '\\u0026')
    text = template.replace(marker, () => inert)
  }
  const link = document.createElement('a')
  link.download =
    'axon-' +
    view.arch.replace(/[^a-z0-9_-]/gi, '') +
    '-trace' +
    (redacted ? '-redacted' : '') +
    (html ? '.html' : '.json')
  link.href = URL.createObjectURL(new Blob([text], { type: html ? 'text/html' : 'application/json' }))
  link.click()
  setTimeout(() => URL.revokeObjectURL(link.href), 30000)
}
