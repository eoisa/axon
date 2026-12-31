import { createContext, useContext, useState } from 'react'
import { Activity, CheckCircle2, CircleMinus, CircleAlert, LoaderCircle } from 'lucide-react'
import { api, errorText, type Info, type Model, type Device } from './data'
import './runtime.css'

type Runtime = Info['system']
type Source = Pick<Model, 'format' | 'arch'>
type Check = {
  id: string
  status: 'passed' | 'unavailable' | 'failed'
  message: string
  version?: string
  cuda?: string
  gpu?: string
  vram?: number
  capability?: string
  transformers?: string
  mlx_lm?: string
}
type Result = { system: string; architecture: string; checks: Check[] }
export const RuntimeContext = createContext<Runtime | undefined>(undefined)
export function supportsDevice(system: Runtime | undefined, sources: (Source | undefined)[], device: Device) {
  if (device === 'auto' || device === 'cpu') return true
  if (!system || !sources.length) return false
  return sources.every((m) => {
    if (!m) return false
    if (device === 'mlx')
      return system.mlx && m.format === 'Transformers' && system.mlx_families?.includes(m.arch)
    return system.platform === 'Linux' && (m.format === 'GGUF' ? system.gguf_cuda : system.torch_cuda)
  })
}
export function DeviceOptions({ sources, device }: { sources: (Source | undefined)[]; device: Device }) {
  const system = useContext(RuntimeContext)
  const mlx = supportsDevice(system, sources, 'mlx')
  const linux = system?.platform === 'Linux'
  const cuda = supportsDevice(system, sources, 'cuda')
  return (
    <>
      <option value="auto">Auto</option>
      <option value="cpu">CPU</option>
      {(linux || device === 'cuda') && (
        <option value="cuda" disabled={!cuda}>
          CUDA{cuda ? '' : ' · unavailable'}
        </option>
      )}
      {(mlx || device === 'mlx') && (
        <option value="mlx" disabled={!mlx}>
          MLX{mlx ? ' · Metal' : ' · unavailable'}
        </option>
      )}
    </>
  )
}

const names: Record<string, string> = {
  'gguf-cpu': 'llama.cpp · CPU',
  'gguf-cuda': 'llama.cpp · CUDA',
  'gguf-metal': 'llama.cpp · Metal',
  'torch-cpu': 'PyTorch · CPU',
  'torch-cuda': 'PyTorch · CUDA',
  'torch-mps': 'PyTorch · MPS',
  native: 'llama.cpp',
  torch: 'PyTorch',
  mlx: 'MLX · Metal',
}

export function RuntimePanel() {
  const [results, set] = useState<Result>()
  const [busy, working] = useState(false)
  const [error, warn] = useState('')
  async function check() {
    warn('')
    working(true)
    try {
      set(await api<Result>('/runtimes/check', {}))
    } catch (e) {
      warn(errorText(e))
    } finally {
      working(false)
    }
  }
  const count = results?.checks.filter((c) => c.status === 'passed').length ?? 0
  return (
    <section className="runtime-checks" aria-label="Runtime health">
      <div className="runtime-heading">
        <div>
          <Activity size={17} aria-hidden="true" />
          <h3>Runtime health</h3>
        </div>
        <button className="secondary" type="button" disabled={busy} onClick={check}>
          {busy ? (
            <>
              <LoaderCircle size={14} className="spin" />
              Checking…
            </>
          ) : results ? (
            'Check again'
          ) : (
            'Check devices'
          )}
        </button>
      </div>
      <p className="muted" role="status">
        {busy
          ? 'Waiting for compute and checking each engine…'
          : results
            ? (results.system === 'Darwin' ? 'macOS' : results.system) +
              ' · ' +
              results.architecture +
              ' · ' +
              count +
              ' of ' +
              results.checks.length +
              ' checks passed'
            : 'Verify a matrix product on each local backend. This releases an idle chat and loads no model weights.'}
      </p>
      {error && (
        <p className="error" role="alert">
          {error}
        </p>
      )}
      {results && (
        <ul>
          {results.checks.map((c) => {
            const Icon =
              c.status === 'passed' ? CheckCircle2 : c.status === 'failed' ? CircleAlert : CircleMinus
            return (
              <li key={c.id} data-result={c.status}>
                <div className="runtime-name">
                  <Icon size={16} aria-hidden="true" />
                  <span>{names[c.id] ?? c.id}</span>
                  <small>{c.status}</small>
                </div>
                <div className="runtime-detail">
                  {[
                    c.version,
                    c.transformers && 'Transformers ' + c.transformers,
                    c.mlx_lm && 'MLX-LM ' + c.mlx_lm,
                    c.cuda && 'CUDA ' + c.cuda,
                    c.gpu,
                    c.vram && (c.vram / 2 ** 30).toFixed(1) + ' GiB',
                    c.message,
                  ]
                    .filter(Boolean)
                    .join(' · ')}
                </div>
              </li>
            )
          })}
        </ul>
      )}
      {results && (
        <p className="muted">
          Use Evaluate → Compatibility to check a checkpoint with real prompts and layer measurements.
        </p>
      )}
    </section>
  )
}
