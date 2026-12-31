// Stable wire format. A prompt batch has many inputs but a single next-token distribution.
export type Tensor = {
  name: string
  dtype: string
  role: string
  layer: number | null
  shape: number[]
  bytes: number
  shard: number
}
export type Mixer = 'state' | 'attention' | 'hybrid' | 'unknown'
export type Block = {
  index: number
  mixer: Mixer
  ffn: 'experts' | 'dense' | 'unknown'
  roles: Record<string, number>
  heads: number | null
  kv_heads: number | null
  windowed: boolean | null
  kv_source: number | null
  bytes: number
  tensors: number
}
export type Network = {
  schema: 1
  id: string
  arch: string
  format: string
  width: number
  depth: number
  config: {
    streams: number
    experts: number | null
    top_k: number | null
    context: number | null
    auxiliary: number
    tied: boolean | null
  }
  order: 'inner-first' | 'outer-first'
  layers: Block[]
  extra: Block[]
  tensors: Tensor[]
  bytes: number
  elements: number
  layout: string
  topology?: string
  vocabulary?: string | null
  revision: string
}
export type Tile = {
  name: string
  dtype: string
  layout: string
  row: number
  column: number
  plane: number
  height: number
  width: number
  planes: number
  values: number[][]
}
export type Token = [id: number | null, piece: string]
export type Choice = [...Token, probability: number]
export type Observation = number[] | null
export type Node = [
  name: string,
  op: string,
  dtype: string,
  shape: number[],
  sources: number[],
  view: number,
  order: number,
  buffer: string,
  strides: number[],
  offset: number,
  flags: number,
]
export type Graph = {
  event: 'graph'
  id: number
  kind: 'ggml' | 'modules'
  scheduled: number
  digest: string
  nodes: Node[]
}
export type Prompt = {
  event: 'prompt'
  schema: 1
  model_id: string
  layout: string
  topology?: string
  vocabulary?: string | null
  revision: string
  arch: string
  format: string
  depth: number
  width: number
  config: Network['config']
  adapter: string | null
  run_id: string | null
  profile: string
  device: string
  coordinate: number
  focus_layer?: number | null
  graph: boolean
  mode: string
  input_format?: string
  sampling: string
  limit: number
  tokens: Token[]
}
export type Step = {
  event: 'step'
  step: number
  start: number
  graph: number | null
  time_ms: number
  elapsed_ms: number
  output: string
  stop: boolean
  next: Choice[]
  rows: Observation[][]
  vectors?: (string | null)[]
  scores_sha256?: string
}
export type Summary = {
  event: 'end'
  reason: 'stop' | 'limit'
  output: string
  generated: number
  predictions: number
  positions: number
  measured: number
  routed: number
  missing: number
  graphs: number
  verification?: {
    status: 'match' | 'different' | 'unavailable'
    message?: string
    compared?: number
    first_difference?: number | null
    tokens?: boolean
    scores?: boolean
    text?: boolean
  }
  elapsed_ms: number
  scores_sha256?: string
}
export type Event =
  | { event: 'status'; stage: 'queued' | 'verifying' | 'loading' | 'checking' }
  | { event: 'error'; message: string }
  | Prompt
  | Step
  | Graph
  | Summary
export type Recording = { schema: 1; redacted: boolean; view: Network; events: Event[] }
export type Position = {
  vector?: Float32Array
  token: Token
  cells: Observation[]
  pass: Step
  prediction?: Step
}
export type Session = {
  prompt?: Prompt
  steps: Step[]
  positions: Position[]
  graphs: Graph[]
  end?: Summary
  events: Event[]
  stage: string
  redacted: boolean
  peak: number
  peakFeature: number
}
export function blank(redacted = false): Session {
  return {
    steps: [],
    positions: [],
    graphs: [],
    events: [],
    stage: 'Starting',
    redacted,
    peak: 0,
    peakFeature: 0,
  }
}

function decodeVector(encoded: string | null | undefined, row: Observation, prompt: Prompt) {
  if (encoded == null && row == null) return
  const n = prompt.width * prompt.config.streams
  if (!row || !encoded || encoded.length !== 4 * Math.ceil((n * 4) / 3))
    throw Error('Incomplete residual vector')
  const bytes = atob(encoded)
  if (bytes.length !== n * 4) throw Error('Unexpected vector size')
  const data = new Uint8Array(bytes.length)
  for (let i = 0; i < bytes.length; i++) data[i] = bytes.charCodeAt(i)
  const raw = new DataView(data.buffer)
  const out = new Float32Array(n)
  for (let i = 0; i < n; i++) {
    out[i] = raw.getFloat32(i * 4, true)
    if (!Number.isFinite(out[i])) throw Error('Non-finite residual coordinate')
  }
  for (let i = 0; i < prompt.config.streams; i++) {
    const off = i * prompt.width
    if (out[off + prompt.coordinate] !== row[4 * i + 1] || out[off + row[4 * i + 3]] !== row[4 * i + 2])
      throw Error('Full residual does not match the block reading')
  }
  return out
}

export function accept(s: Session, view: Network, event: Event) {
  if (s.end) throw Error('Unexpected data after the end of the trace')
  switch (event.event) {
    case 'error':
      throw Error(event.message)
    case 'status':
      s.stage = {
        queued: 'Waiting for local compute',
        verifying: 'Verifying adapter',
        loading: 'Loading checkpoint',
        checking: 'Checking ordinary generation',
      }[event.stage]
      break
    case 'prompt':
      if (
        s.prompt ||
        event.schema !== 1 ||
        view.revision !== event.revision ||
        event.layout !== view.layout ||
        event.topology !== view.topology ||
        event.vocabulary !== view.vocabulary ||
        event.model_id !== view.id ||
        event.depth !== view.depth ||
        event.width !== view.width ||
        !event.tokens.length ||
        event.tokens.length > 256 ||
        (event.focus_layer != null &&
          (!Number.isInteger(event.focus_layer) ||
            event.focus_layer < 0 ||
            event.focus_layer >= view.depth)) ||
        event.config.streams !== view.config.streams
      )
        throw Error('The trace and checkpoint do not match')
      s.prompt = event
      s.stage = 'Processing ' + event.tokens.length + ' input tokens'
      break
    case 'graph':
      if (
        !s.prompt ||
        event.id !== s.graphs.length ||
        event.id >= 8 ||
        !event.nodes.length ||
        event.nodes.length > 32000
      )
        throw Error('Unexpected runtime graph')
      s.graphs.push(event)
      break
    case 'step': {
      const prev = s.steps.at(-1),
        prompt = s.prompt
      if (
        !prompt ||
        prev?.stop ||
        s.steps.length !== event.step ||
        event.step >= prompt.limit ||
        event.start !== s.positions.length ||
        (event.graph != null && !s.graphs[event.graph]) ||
        event.rows.length !== (prev ? 1 : prompt.tokens.length) ||
        (prompt.focus_layer != null && event.vectors?.length !== event.rows.length) ||
        !event.next.length
      )
        throw Error('The trace skipped a step or lost its graph')
      for (const [i, cells] of event.rows.entries()) {
        if (cells.length !== view.depth) throw Error('Unexpected observation depth')
        for (const v of cells) {
          if (!v) continue
          const n = 4 * view.config.streams
          if ((v.length !== n && v.length !== n + 2 * (view.config.top_k || 0)) || !v.every(Number.isFinite))
            throw Error('Incomplete observation')
          for (let j = 0; j < n; j += 4) {
            s.peak = Math.max(s.peak, v[j])
            s.peakFeature = Math.max(s.peakFeature, Math.abs(v[j + 1]))
          }
        }
        const [id, piece] = prev ? prev.next[0] : prompt.tokens[i]
        s.positions.push({
          token: [id, piece],
          vector:
            prompt.focus_layer != null
              ? decodeVector(event.vectors?.[i], cells[prompt.focus_layer], prompt)
              : undefined,
          cells,
          pass: event,
          prediction: i === event.rows.length - 1 ? event : undefined,
        })
      }
      s.stage = 'Generating · ' + (event.step + 1) + ' / ' + prompt.limit
      s.steps.push(event)
      break
    }
    case 'end':
      if (
        event.positions !== s.positions.length ||
        !s.steps.length ||
        event.predictions !== s.steps.length ||
        event.graphs !== s.graphs.length ||
        event.measured + event.missing !== view.depth * event.positions
      )
        throw Error('Incomplete recording')
      s.end = event
      s.stage = event.reason === 'stop' ? 'Complete' : 'Token limit'
      break
    default:
      throw Error('Unknown trace event')
  }
  s.events.push(event)
}

export function replay(data: Recording) {
  if (data.schema !== 1 || data.view?.schema !== 1) throw Error('Unknown recording format')
  const s = blank(data.redacted)
  for (const event of data.events) accept(s, data.view, event)
  if (!s.end) throw Error('Incomplete trace')
  return s
}

export function scrub(s: Session, view: Network, redacted: boolean): Recording {
  if (!s.end || !s.prompt || s.prompt.revision !== view.revision)
    throw Error('Complete the trace before saving')
  redacted = redacted || s.redacted
  const events = s.events.map((e): Event => {
    if (e.event === 'prompt')
      return {
        ...e,
        model_id: 'offline',
        run_id: null,
        focus_layer: redacted ? null : e.focus_layer,
        tokens: redacted ? e.tokens.map(() => [null, ''] as Token) : e.tokens,
      }
    if (redacted && e.event === 'step')
      return {
        ...e,
        output: '',
        vectors: undefined,
        scores_sha256: undefined,
        next: e.next.map((v) => [null, '', v[2]] as Choice),
      }
    if (redacted && e.event === 'end') return { ...e, output: '', scores_sha256: undefined }
    return e
  })
  return { schema: 1, view: { ...view, id: 'offline' }, events, redacted }
}

export function tokenLabel([id, piece]: Token) {
  if (id == null) return 'Hidden'
  if (!piece) return '#' + id
  return piece.replaceAll(' ', '·').replaceAll('\n', '↵').replaceAll('\t', '⇥')
}
export function number(n: number) {
  return n.toLocaleString('en')
}
export function value(n: number, places = 4) {
  return n === 0
    ? '0'
    : Math.abs(n) < 0.0001 || Math.abs(n) >= 10000
      ? n.toExponential(3)
      : Number(n.toFixed(places)).toString()
}
export function bytes(n: number) {
  const scale = Math.min(4, Math.max(0, Math.floor(Math.log(Math.max(n, 1)) / Math.log(1024))))
  return Number((n / 1024 ** scale).toFixed(scale ? 2 : 0)) + ' ' + ['B', 'KiB', 'MiB', 'GiB', 'TiB'][scale]
}
export const mixerNames = {
  attention: 'Attention',
  state: 'Recurrent',
  hybrid: 'Hybrid',
  unknown: 'Unclassified',
}
export function roleName(role: string) {
  return (
    (
      {
        router: 'Router',
        shared: 'Shared expert',
        experts: 'Experts',
        streams: 'Hyper-connections',
        state: 'State space',
        norm: 'Normalization',
        qkv: 'Packed QKV',
        query: 'Query',
        key: 'Key',
        value: 'Value',
        attention: 'Attention',
        mlp: 'Feed-forward',
        input: 'Layer input',
        prediction: 'Prediction',
        embedding: 'Embedding',
        output: 'Readout',
        other: 'Other',
      } as Record<string, string>
    )[role] || role
  )
}
export function routes(cell: Observation, k: number, streams: number) {
  if (!cell || cell.length !== 4 * streams + 2 * k) return []
  return Array.from({ length: k }, (_, i) => ({
    id: cell[4 * streams + i],
    weight: cell[4 * streams + k + i],
  }))
}

// Once a token differs, a free-running comparison no longer has the same prefix.
// The prediction at the divergence itself *does* have a matched input context.
export function aligned(a: Prompt, b: Prompt) {
  if (a.model_id === b.model_id) return a.revision === b.revision && a.layout === b.layout
  return (
    !!a.topology &&
    !!a.vocabulary &&
    a.topology === b.topology &&
    a.vocabulary === b.vocabulary &&
    a.depth === b.depth &&
    a.width === b.width &&
    a.format === b.format &&
    a.arch === b.arch
  )
}

export function match(a: Session, b: Session) {
  if (
    !a.prompt ||
    !b.prompt ||
    !aligned(a.prompt, b.prompt) ||
    a.end?.verification?.status === 'different' ||
    b.end?.verification?.status === 'different' ||
    a.prompt.tokens.length !== b.prompt.tokens.length ||
    a.redacted ||
    b.redacted ||
    a.prompt.tokens.some(([id, text], i) => id !== b.prompt!.tokens[i][0] || text !== b.prompt!.tokens[i][1])
  )
    return -1
  const n = Math.min(a.positions.length, b.positions.length)
  for (let i = a.prompt.tokens.length; i < n; i++)
    if (
      a.positions[i].token[0] !== b.positions[i].token[0] ||
      a.positions[i].token[1] !== b.positions[i].token[1]
    )
      return i
  return n
}
// Compute deltas only while both traces have identical input histories. The
// block that produced the first different choice still has comparable input.
export type Differences = { values: (number | null)[][]; peak: number; prefix: number }
export function differences(s: Session, ref: Session | undefined, stream: number): Differences | undefined {
  if (!ref || ref === s) return
  const prefix = match(s, ref)
  if (prefix <= 0) return
  let peak = 0
  const values = s.positions.slice(0, prefix).map((pos, i) =>
    pos.cells.map((cell, l) => {
      const baseline = ref.positions[i].cells[l]
      if (!cell || !baseline) return null
      const difference = cell[stream * 4] - baseline[stream * 4]
      peak = Math.max(peak, Math.abs(difference))
      return difference
    }),
  )
  return { values, peak, prefix }
}
