import type { Device } from '../data'
import { useEffect, useRef, useState } from 'react'
import { api, errorText } from '../data'
import { readStream } from './capture'
import type { Network, Observation } from './records'

export type ChatOptions = {
  context: number
  tokens: number
  run_id: string | null
  sampling: 'overview' | 'every' | 'off'
  input_format: 'auto' | 'chat' | 'raw'
  device: Device
}
type Status = {
  device: Device | null
  context: number | null
  text_only: boolean | null
  loaded: boolean
  model_id: string | null
  run_id: string | null
  remaining: number | null
  busy: boolean
}
type Ready = {
  event: 'ready'
  inputs: number
  context: number
  interval: number
  format: string
  dropped: number
  reused: boolean
  device: string
  observer: string
}
type End = {
  event: 'end'
  reason: 'stop' | 'limit'
  rate: number | null
  first_ms: number
  generated: number
  samples: number
  predictions: number
}
type Sample = { step: number; cells: Observation[]; id: number; piece: string }
type Row =
  | Ready
  | End
  | { event: 'status'; stage: 'queued' | 'loading' }
  | { event: 'prefill'; processed: number }
  | { event: 'error'; message: string }
  | { event: 'token'; step: number; text: string; id: number; stop: boolean; cells: Observation[] | null }
type Turn = {
  prompt: string
  text: string
  status: string
  samples: Sample[]
  ready?: Ready
  end?: End
  options: ChatOptions
  length: number
  peak: number
  partial?: boolean
  archived?: boolean
}

export function asMessages(turns: Turn[]) {
  return turns
    .filter((t) => t.end && t.text.trim())
    .flatMap((t) => [
      { role: 'user', content: t.prompt },
      { role: 'assistant', content: t.text },
    ])
}

export function useChat(view: Network | undefined, visible: boolean, run?: string) {
  const [options, set] = useState<ChatOptions>({
    context: 4096,
    tokens: 384,
    input_format: 'auto',
    run_id: run || null,
    sampling: 'overview',
    device: 'auto',
  })
  const [draft, write] = useState('')
  const [turns, update] = useState<Turn[]>([])
  const [busy, work] = useState(false)
  const [status, residency] = useState<Status>()
  const [problem, fail] = useState('')
  const [which, pick] = useState(-1)
  const [at, seek] = useState(-1)
  const flight = useRef<AbortController | null>(null)
  const latest = which < 0 ? turns.length - 1 : which
  const turn = turns[latest]
  const index = at < 0 ? (turn?.samples.length ?? 0) - 1 : at
  const sample = turn?.samples[index]
  const history = asMessages(turns)
  function edit(value: Partial<ChatOptions>) {
    set((old) => ({ ...old, ...value }))
  }
  function select(n: number) {
    pick(n)
    seek(-1)
  }
  function reset() {
    update([])
    select(-1)
    write('')
    fail('')
  }
  useEffect(
    () => () => {
      flight.current?.abort()
      flight.current = null
    },
    [],
  )
  useEffect(() => {
    if (!visible || busy) return
    let disposed = false
    const refresh = () =>
      api<Status>('/chat')
        .then((v) => {
          if (!disposed) residency(v)
        })
        .catch(() => {
          if (!disposed) residency(undefined)
        })
    void refresh()
    const timer = setInterval(refresh, 5000)
    return () => {
      disposed = true
      clearInterval(timer)
    }
  }, [visible, busy])
  async function unload() {
    try {
      residency(await api<Status>('/chat/unload', {}))
      fail('')
    } catch (e) {
      fail(errorText(e))
    }
  }
  async function send() {
    if (!view || flight.current || !draft.trim() || busy) return
    const controller = new AbortController()
    flight.current = controller
    const prompt = draft
    const messages = [...history.slice(-128), { role: 'user', content: prompt }]
    const omitted = Math.max(0, history.length / 2 - 64)
    const previous = turns.filter((t) => !t.partial)
    // Keep at most a bounded number of sensor readings across replies.
    const floats = view.depth * (view.config.streams * 4 + (view.config.top_k || 0) * 2)
    let room = Math.max(0, Math.floor(2300000 / floats) - (options.sampling === 'off' ? 0 : options.tokens))
    for (let i = previous.length - 1; i >= 0; i--) {
      const v = previous[i]
      room -= v.samples.length
      if (room < 0 && v.samples.length) previous[i] = { ...v, samples: [], archived: true }
    }
    const message: Turn = { prompt, options, text: '', samples: [], status: 'Starting', length: 0, peak: 0 }
    work(true)
    fail('')
    select(-1)
    write('')
    let frame = 0
    const draw = () => {
      frame = 0
      if (flight.current === controller)
        update([...previous, { ...message, samples: message.samples.slice() }])
    }
    draw()
    try {
      await readStream<Row>(
        '/chat',
        { ...options, model_id: view.id, revision: view.revision, messages },
        controller.signal,
        (e) => {
          if (e.event === 'error') throw Error(e.message)
          if (e.event === 'status')
            message.status = e.stage === 'queued' ? 'Waiting for compute' : 'Loading model'
          if (e.event === 'ready') {
            message.ready = { ...e, dropped: e.dropped + omitted }
            message.status = 'Processing ' + e.inputs + ' tokens'
          }
          if (e.event === 'prefill') message.status = 'Reading ' + e.processed + ' / ' + message.ready?.inputs
          if (e.event === 'token') {
            const { cells, step, id } = e
            if (cells) {
              if (cells.length !== view.depth) throw Error('The model shape changed. Refresh Studio.')
              for (const row of cells)
                if (row)
                  for (let i = 0; i < view.config.streams; i++)
                    message.peak = Math.max(message.peak, row[4 * i])
              message.samples.push({
                cells,
                step,
                id,
                piece: e.stop ? 'Stop' : e.text.slice(message.text.length),
              })
            }
            message.text = e.text
            message.length = e.step + 1
            message.status = 'Generating'
          }
          if (e.event === 'end') {
            message.end = e
            message.status = e.reason === 'limit' ? 'Reply limit' : 'Complete'
          }
          if (!frame) frame = requestAnimationFrame(draw)
        },
      )
      if (!message.end) throw Error('The stream closed before the reply finished.')
    } catch (error) {
      if (flight.current !== controller) return
      message.partial = true
      message.status = controller.signal.aborted ? 'Stopped' : 'Interrupted'
      write((old) => old || prompt)
      if (!controller.signal.aborted) fail(errorText(error))
    } finally {
      cancelAnimationFrame(frame)
      if (flight.current === controller) {
        draw()
        work(false)
        flight.current = null
      }
    }
  }
  return {
    options,
    edit,
    draft,
    write,
    send,
    turns,
    history,
    turn,
    latest,
    select,
    index,
    seek,
    sample,
    busy,
    reset,
    status,
    problem,
    unload,
    stop: () => flight.current?.abort(),
  }
}
export type ChatState = ReturnType<typeof useChat>
