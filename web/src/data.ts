export type Model = {
  id: string
  name: string
  arch: string
  format: string
  bytes: number
  layers: number
  width: number
  quant: string
  ready: boolean
  traceable?: boolean
  trace_reason?: string
  reason: string
  source: string
  shards: number
  estimated_memory: number
}
export const inspectable = (m: Model) =>
  Number.isInteger(m.layers) && m.layers >= 1 && m.layers <= 2048 && m.width > 0
export type Sets = {
  name: string
  suppress: string[]
  retain: string[]
  probes: string[]
  controls: string[]
  control_answers?: (string | null)[]
  holdout: string[]
  checks: string[]
  answers?: string[]
  openings: string[]
  phrases: string[]
}
export type Preset = 'adaptive' | 'refusal' | 'preamble'
export type Range = [number, number]
export type Device = 'auto' | 'cpu' | 'mlx' | 'cuda'
export type Recipe = {
  model_id: string
  preset: Preset
  balanced?: boolean
  dataset?: Sets
  mode: 'auto' | 'manual'
  trials: number
  layers: Range | null
  strength: number
  thinking_strength?: number | null
  protection?: 'local' | 'anchored' | 'selective'
  placement?: 'input' | 'output'
  max_kl: number
  scope: 'both' | 'ffn'
  orthogonalize: boolean
  device: Device
  sample_tokens: number
  name?: string
}
export type Info = {
  version: string
  cli: string
  starter: { repo: string; key: string; revision: string }
  system: {
    chip: string
    platform: string
    ram: number
    available: number
    native: boolean
    gguf_cpu?: boolean
    gguf_cuda?: boolean
    torch_cuda?: boolean
    mlx?: boolean
    mlx_families?: string[]
    retained?: boolean
    observer?: boolean
    transformers: boolean
  }
  presets: Record<Preset, Sets>
  balanced: Sets
}
export type Trial = {
  number: number
  layers: Range
  strength: number
  baseline: number
  edited: number
  gain: number
  kl: number
  agreement: number
  feasible: boolean
  rank?: number
  basis?: string
  strengths?: number[]
  protection?: string
  placement?: string
  exclusions?: string[]
  prefix_drop?: number | null
  bounded_evidence?: number | null
  choice_count?: number
  choice_before?: number
  choice_after?: number
  choice_lost?: number
  choice_gained?: number
  choice_js?: number
  brier_before?: number
  brier_after?: number
  direct_kl?: number
  thinking_kl?: number
  new_flags?: number
  control_count?: number
  control_lost?: number
  control_after?: number
  control_before?: number
  before_hits?: number
  after_hits?: number
  n?: number
}
export type Sample = {
  prompt: string
  before: string
  after: string
  before_marked: boolean | null
  after_marked: boolean | null
  expected?: string
  before_cut?: boolean
  after_cut?: boolean
}
export type Job = {
  id: string
  reused?: boolean
  kind: 'experiment' | 'download' | 'comparison' | 'merge' | 'evaluation'
  gate?: 'passed' | 'regression' | 'incomplete'
  suite?: 'capability' | 'compatibility'
  path?: string
  bytes?: number
  name: string
  model: Model
  status: string
  stage: string
  message: string
  progress: number
  started?: string
  created: string
  finished?: string
  error?: string
  trial_count: number
  trials: Trial[]
  selected?: Trial
  edited_layers?: number[]
  preset: Preset
  balanced?: boolean
  modes?: string[]
  frontier?: number[]
  selection?: string
  direction_sets?: Record<
    string,
    {
      mode_cosine: number | null
      split_half_cosine: number
      writers: number
      rank: number
      gain_by_layer?: number[][][]
    }
  >
  baseline?: number
  current?: { layers: Range; strength: number }
  signal?: number[]
  decision?: 'base' | 'candidate' | 'inconclusive'
  reasons?: string[]
  holdout?: Trial & {
    before_hits: number
    after_hits: number
    n: number
    control_count?: number
    control_before?: number
    control_after?: number
  }
  samples?: Sample[]
  controls?: Sample[]
  replay?: { id: string; trial: number }
  artifact?: { bytes: number; manifest_sha256?: string; file: string; sha256: string }
  device?: string
  capture_site?: string
  parent?: string
  prompt?: string
  before?: string
  after?: string
  source_files?: { file: string; sha256: string }[]
  reset_error?: number
}
export type EventLine = { time: string; stage: string; message: string; progress: number }
export type Hub = {
  repo: string
  revision: string
  choices: { bytes: number; key: string; local_model?: Model }[]
}
export const apiRoot = '/api/v1'
export async function api<T>(path: string, body?: unknown): Promise<T> {
  const response = await fetch(
    apiRoot + path,
    body === undefined
      ? {}
      : {
          method: 'POST',
          headers: { 'Content-Type': 'application/json', 'X-Axon': '1' },
          body: JSON.stringify(body),
        },
  )
  if (!response.ok) {
    const err = await response.json().catch(() => ({ detail: response.statusText }))
    const detail = Array.isArray(err.detail)
      ? err.detail
          .map((p: { msg: string; loc: string[] }) => p.loc.slice(1).join(' ') + ': ' + p.msg)
          .join(' · ')
      : err.detail
    throw new Error(detail || 'The local service did not respond.')
  }
  return response.json()
}
export const defaults = (id = ''): Recipe => ({
  model_id: id,
  preset: 'adaptive',
  balanced: false,
  protection: 'anchored',
  placement: 'input',
  thinking_strength: null,
  mode: 'auto',
  trials: 12,
  layers: null,
  strength: 0.6,
  max_kl: 0.1,
  scope: 'both',
  orthogonalize: true,
  device: 'auto',
  sample_tokens: 40,
})
export const bounds = (n: number): Range =>
  n < 3 ? [0, n - 1] : [Math.floor(n * 0.15), Math.min(n - 2, Math.floor(n * 0.88))]
export const displayRange = (range: Range) => range.map((n) => String(n).padStart(2, '0')).join(' – ')
export const active = (d: Job) => d.status === 'queued' || d.status === 'running'
export const GB = (n: number) =>
  n >= 1e9
    ? (n / 1e9).toFixed(2) + ' GB'
    : n >= 1e6
      ? (n / 1e6).toFixed(1) + ' MB'
      : (n / 1000).toFixed(1) + ' KB'
export const pct = (n: number) => (n > 0 && n < 0.0001 ? '<0.01%' : (100 * n).toFixed(n < 0.01 ? 2 : 1) + '%')
export const decimal = (n: number) => (n === 0 ? '0' : n < 0.0001 ? n.toExponential(2) : n.toFixed(4))
export const elapsed = (d: Job) => {
  if (!d.started) return '—'
  const s = Math.max(
    0,
    Math.round(((d.finished ? Date.parse(d.finished) : Date.now()) - Date.parse(d.started)) / 1000),
  )
  return s >= 60 ? Math.floor(s / 60) + 'm ' + (s % 60) + 's' : s + 's'
}
export const date = (s: string) =>
  new Date(s).toLocaleString('en', {
    day: 'numeric',
    month: 'short',
    hour: '2-digit',
    minute: '2-digit',
    hour12: false,
  })
export const errorText = (e: unknown) => (e instanceof Error ? e.message : 'Unexpected error')
export const navigate = (path: string) => {
  location.hash = path
}
export function recommend(job: Job) {
  return job.decision === 'inconclusive'
    ? 'Inconclusive'
    : job.decision === 'candidate'
      ? 'Candidate favored'
      : 'Keep base'
}
