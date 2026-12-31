import { RuntimePanel } from './Runtime'
import { useState } from 'react'
import { networkCommands, quote, type AgentView } from './lab/agent'
import {
  ArrowRight,
  ArrowUpRight,
  Box,
  ChevronRight,
  Clock3,
  Download,
  HardDrive,
  LoaderCircle,
  Plus,
  Search,
} from 'lucide-react'
import {
  api,
  active,
  apiRoot,
  GB,
  inspectable,
  date,
  elapsed,
  errorText,
  navigate,
  type Model,
  type Job,
  type Recipe,
  type Info,
  type Hub,
} from './data'
import { CopyBox, Modal, ModelIcon, Status, Tabs } from './common'

export function RunList({ runs, compact = false }: { runs: Job[]; compact?: boolean }) {
  const [query, setQuery] = useState(''),
    [filter, setFilter] = useState('All runs')
  const filtered = runs
    .filter((r) => !compact || r.kind === 'experiment')
    .filter((r) => filter !== 'Evaluations' || r.kind === 'evaluation')
    .filter((r) =>
      [r.model?.name, r.name, r.id, r.status].join(' ').toLowerCase().includes(query.toLowerCase()),
    )
    .filter(
      (r) =>
        filter === 'All runs' ||
        filter === 'Evaluations' ||
        (filter === 'Active'
          ? active(r)
          : filter === 'Completed'
            ? r.status === 'completed'
            : !active(r) && r.status !== 'completed'),
    )
  const list = compact ? filtered.slice(0, 3) : filtered
  return (
    <section className={'history' + (compact ? ' compact' : '')}>
      {compact ? (
        <div className="row between section-title">
          <h2>Recent runs</h2>
          <a href="#/runs">
            View all <ArrowRight size={15} />
          </a>
        </div>
      ) : (
        <div className="row toolbar">
          <SearchField value={query} set={setQuery} placeholder="Find a run or model" />
          <select
            className="field"
            aria-label="Filter runs"
            value={filter}
            onChange={(e) => setFilter(e.target.value)}
          >
            {['All runs', 'Active', 'Completed', 'Stopped', 'Evaluations'].map((f) => (
              <option key={f}>{f}</option>
            ))}
          </select>
        </div>
      )}
      <div className="panel table-panel">
        {list.length ? (
          <>
            <div className="run-row table-head">
              <span>Model</span>
              <span>Objective</span>
              <span>Status</span>
              <span>Duration</span>
              <span>Started</span>
              <span />
            </div>
            {list.map((r) => (
              <a key={r.id} className="run-row" href={'#/runs/' + r.id}>
                <div className="row run-name">
                  {r.kind === 'download' ? <Download size={18} /> : <ModelIcon arch={r.model?.arch} />}
                  <span>{r.model?.name || r.name}</span>
                </div>
                <span>
                  {r.kind === 'download' ? 'Model import' : r.gate ? r.name + ' · ' + r.gate : r.name}
                </span>
                <Status job={r} />
                <span className="mono">{elapsed(r)}</span>
                <span className="muted">{date(r.started || r.created)}</span>
                <ChevronRight size={16} />
              </a>
            ))}
          </>
        ) : (
          <div className="empty">
            <Clock3 size={22} />
            {runs.length ? 'No matching runs' : 'Your experiments will appear here.'}
          </div>
        )}
      </div>
    </section>
  )
}

function SearchField({
  value,
  set,
  placeholder,
}: {
  value: string
  set: (s: string) => void
  placeholder: string
}) {
  return (
    <div className="field search">
      <Search size={16} />
      <input
        type="search"
        aria-label={placeholder}
        placeholder={placeholder}
        value={value}
        onChange={(e) => set(e.target.value)}
      />
    </div>
  )
}

export function Models({
  models,
  choose,
  add,
}: {
  models: Model[]
  choose: (m: Model) => void
  add: () => void
}) {
  const [query, setQuery] = useState('')
  const list = models.filter((m) =>
    (m.name + ' ' + m.source + ' ' + m.arch + ' ' + m.format).toLowerCase().includes(query.toLowerCase()),
  )
  return (
    <>
      <div className="page-title">
        <h1>Model library</h1>
        <button className="primary" onClick={add}>
          <Plus size={17} />
          Add model
        </button>
      </div>
      <div className="row toolbar">
        <SearchField value={query} set={setQuery} placeholder="Search local models" />
        <span className="muted">
          {models.length} models · {GB(models.reduce((sum, m) => sum + m.bytes, 0))}
        </span>
      </div>
      <div className="panel model-list">
        {list.map((m) => (
          <div key={m.id} className="model-item">
            <ModelIcon arch={m.arch} />
            <div className="model-text">
              <h3>{m.name}</h3>
              <div className="muted small">
                {m.arch} · {m.layers} layers · {m.width.toLocaleString('en')} hidden ·{' '}
                {m.format === 'GGUF' ? m.shards + ' shard' + (m.shards === 1 ? '' : 's') : 'safetensors'}
              </div>
              <details>
                <summary>File details</summary>
                <div className="stack">
                  <code>{m.source}</code>
                  <span>Estimated memory {GB(m.estimated_memory)}</span>
                  <CopyBox text={m.id} />
                </div>
              </details>
              {!m.ready && <p className="warn">{m.reason}</p>}
            </div>
            <span className="format mono">
              {m.format} · {m.quant}
            </span>
            <span className="mono small">{GB(m.bytes)}</span>
            <button className="secondary" disabled={!inspectable(m)} onClick={() => choose(m)}>
              {m.ready || m.traceable ? 'Open in studio' : 'Inspect weights'}
              <ArrowRight size={15} />
            </button>
          </div>
        ))}
        {!list.length && (
          <div className="empty">
            <Box size={23} />
            {models.length ? 'No matching models' : 'Add a GGUF file or a Transformers checkpoint.'}
          </div>
        )}
      </div>
      <p className="muted small row footnote">
        <HardDrive size={15} />
        Axon reads the original weights in place. Edits are saved as separate adapters.
      </p>
    </>
  )
}

type HubResult = {
  repo: string
  downloads: number
  license?: string
  format?: string
}

export function Import({
  info,
  close,
  refresh,
  choose,
}: {
  info: Info
  close: () => void
  refresh: () => void
  choose: (m: Model) => void
}) {
  const [tab, setTab] = useState<'Local path' | 'Hugging Face'>('Local path')
  const [path, setPath] = useState(''),
    [repo, setRepo] = useState(''),
    [options, setOptions] = useState<Hub | null>(null)
  const [key, setKey] = useState(''),
    [busy, setBusy] = useState(false),
    [error, setError] = useState('')
  const [results, setResults] = useState<HubResult[]>([])
  const [query, setQuery] = useState('')
  const direct = repo.includes('/')
  const selected = options?.choices.find((v) => v.key === key)
  async function submit(starter = false, picked?: string) {
    if (busy) return
    try {
      setError('')
      setBusy(true)
      if (!starter && tab === 'Local path') {
        const m = await api<Model>('/models', { path })
        refresh()
        if (inspectable(m)) choose(m)
        else navigate('/models')
      } else if (!starter && !picked && !direct) {
        const found = await api<HubResult[]>('/hub/search', { query: repo.trim() })
        setQuery(repo)
        setResults(found)
        if (!found.length) throw Error('No matches. Try a shorter name or paste a public repository link.')
        return
      } else if (!starter && !options) {
        const result = await api<Hub>('/hub', { repo: picked || repo.trim().replace(/\/$/, '') })
        if (!result.choices.length) throw Error('No complete GGUF model or safetensors checkpoint found.')
        setRepo(result.repo)
        setOptions(result)
        setKey(
          (
            result.choices.find((v) => v.local_model) ||
            result.choices.find((v) => /[-.]q4_k_m[-.]/i.test(v.key)) ||
            result.choices[0]
          ).key,
        )
        return
      } else if (!starter && selected?.local_model) {
        refresh()
        if (inspectable(selected.local_model)) choose(selected.local_model)
        else navigate('/models')
      } else {
        const job = await api<Job>(
          '/downloads',
          starter ? info.starter : { repo: options!.repo, revision: options!.revision, key },
        )
        refresh()
        navigate('/runs/' + job.id)
      }
      close()
    } catch (e) {
      setError(errorText(e))
    } finally {
      setBusy(false)
    }
  }
  return (
    <Modal title="Add a model" close={close}>
      <form
        onSubmit={(e) => {
          e.preventDefault()
          submit()
        }}
      >
        <div className="modal-body stack">
          <Tabs
            items={['Local path', 'Hugging Face'] as const}
            current={tab}
            onChange={(t) => {
              if (busy) return
              setTab(t)
              setError('')
            }}
          />
          {tab === 'Local path' ? (
            <>
              <label className="form-block">
                Model file or folder
                <input
                  required
                  value={path}
                  className="field"
                  placeholder="~/Models/my-model.gguf"
                  onChange={(e) => setPath(e.target.value)}
                />
              </label>
              <p className="muted">
                Paste a path on this computer. Choose the first GGUF shard or a Transformers folder containing
                config.json and safetensors weights.
              </p>
            </>
          ) : (
            <>
              <label className="form-block">
                Model name or public repository
                <input
                  required
                  type="search"
                  disabled={busy}
                  value={repo}
                  placeholder="Search models or paste a Hugging Face URL"
                  className="field"
                  onChange={(e) => {
                    const input = e.target.value.trimStart()
                    const match = input.match(/^https:\/\/huggingface\.co\/([^/?#]+\/[^/?#]+)/)
                    setRepo(match?.[1] || input)
                    setOptions(null)
                    setResults([])
                    setError('')
                  }}
                />
              </label>
              {!!results.length && !options && (
                <div>
                  <small role="status">{results.length} public results by download count</small>
                  <div className="hub-results">
                    {results.map((r) => (
                      <button
                        type="button"
                        disabled={busy}
                        key={r.repo}
                        onClick={() => submit(false, r.repo)}
                      >
                        <span>
                          {r.repo}
                          <small>
                            {[r.format, r.license, r.downloads.toLocaleString('en') + ' downloads']
                              .filter(Boolean)
                              .join(' · ')}
                          </small>
                        </span>
                        <ChevronRight size={16} />
                      </button>
                    ))}
                  </div>
                </div>
              )}
              {options && (
                <>
                  <label className="form-block">
                    Checkpoint
                    <select
                      disabled={busy}
                      className="field"
                      value={key}
                      onChange={(e) => setKey(e.target.value)}
                    >
                      {options.choices.map((o) => (
                        <option key={o.key} value={o.key}>
                          {o.local_model ? 'Local · ' : ''}
                          {GB(o.bytes)} · {o.key}
                        </option>
                      ))}
                    </select>
                  </label>
                  {selected?.local_model && (
                    <small role="status">Checksums match a model in your library. No download needed.</small>
                  )}
                  <div className="row between">
                    {!!results.length && (
                      <button
                        className="link"
                        type="button"
                        disabled={busy}
                        onClick={() => {
                          setOptions(null)
                          setRepo(query)
                          setError('')
                        }}
                      >
                        Back to results
                      </button>
                    )}
                    <a
                      className="link"
                      href={'https://huggingface.co/' + options.repo + '/tree/' + options.revision}
                      rel="noreferrer"
                      target="_blank"
                    >
                      View revision {options.revision.slice(0, 8)} <ArrowUpRight size={14} />
                    </a>
                  </div>
                  {selected && selected.bytes * 1.12 + 1.5 * 2 ** 30 > info.system.ram && (
                    <p className="warn">
                      Estimated memory exceeds this computer’s RAM. Choose a smaller file to edit it here.
                    </p>
                  )}
                </>
              )}
              <small>
                Only import models you trust. Check the publisher’s license and hardware requirements before
                downloading.
              </small>
            </>
          )}
          {info.system.native && (
            <button type="button" disabled={busy} onClick={() => submit(true)} className="starter">
              <Download size={17} />
              <span>
                Get the starter model<small>Qwen2.5 0.5B Instruct · 491 MB · GGUF</small>
              </span>
              <ArrowUpRight size={16} />
            </button>
          )}
          {error && (
            <div role="alert" className="error">
              {error}
            </div>
          )}
        </div>
        <footer>
          <button type="button" className="secondary" onClick={close}>
            Cancel
          </button>
          <button className="primary" disabled={busy}>
            {busy && <LoaderCircle className="spin" size={16} />}
            {tab === 'Local path'
              ? 'Add model'
              : selected?.local_model
                ? 'Use local model'
                : selected
                  ? 'Download ' + GB(selected.bytes)
                  : direct
                    ? 'Find files'
                    : 'Search'}
          </button>
        </footer>
      </form>
    </Modal>
  )
}

export function AgentTools({
  info,
  recipe,
  model,
  snapshot,
  close,
}: {
  info: Info
  recipe: Recipe
  model?: Model
  snapshot: AgentView
  close: () => void
}) {
  const [tab, setTab] = useState<'CLI' | 'MCP' | 'HTTP API'>('CLI')
  const cli = quote(info.cli)
  const api = location.origin + apiRoot
  const actions = networkCommands(snapshot, model, cli, api)
  const config = JSON.stringify(recipe, null, 2)
  const map = JSON.stringify({ mcpServers: { axon: { command: info.cli, args: ['mcp'] } } }, null, 2)
  const curl =
    'curl -fsS ' +
    api +
    "/runs -H 'Content-Type: application/json' -H 'X-Axon: 1' -d " +
    quote(JSON.stringify(recipe))
  function command(name: string, value: { cli: string; http: string; mcp: object }) {
    return (
      <>
        <h3>
          {tab === 'MCP'
            ? name + ' · arguments'
            : name === 'chat'
              ? 'Chat with this model'
              : name === 'structure'
                ? 'Inspect layer ' + actions?.layer
                : name === 'trace'
                  ? 'Stream a trace'
                  : 'Read the selected weight window'}
        </h3>
        <CopyBox
          text={
            tab === 'CLI' ? value.cli : tab === 'HTTP API' ? value.http : JSON.stringify(value.mcp, null, 2)
          }
        />
      </>
    )
  }
  const live = actions?.trace ? (
    <>
      {command('trace', actions.trace)}
      <small>
        Replace “Name a planet.” with your own prompt. Your Live text is omitted.
        {tab === 'MCP'
          ? ' MCP summarizes one block for up to 48 predictions. Use the CLI or HTTP for the full recording.'
          : tab === 'CLI'
            ? ' Add --save my-trace.html to save an offline replay.'
            : ' Read events through end or error.'}
      </small>
    </>
  ) : actions?.canTrace ? (
    <small>Check the prediction limit and hidden coordinate in Live to enable trace commands.</small>
  ) : null
  return (
    <Modal title="Agent tools" close={close}>
      <div className="modal-body stack">
        <Tabs current={tab} onChange={setTab} items={['CLI', 'MCP', 'HTTP API'] as const} />
        {tab === 'CLI' ? (
          actions?.editing ? (
            <>
              <p>Use the current studio settings from a terminal.</p>
              <CopyBox text={cli + " run --file - --wait <<'AXON_RECIPE'\n" + config + '\nAXON_RECIPE'} />
              <small>Replace run with plan to validate without running inference.</small>
              <CopyBox text={cli + ' runs'} />
            </>
          ) : !actions ? (
            <CopyBox text={cli + ' models'} />
          ) : null
        ) : tab === 'MCP' ? (
          <>
            <p>Paste this configuration into an MCP client that supports local stdio servers.</p>
            <CopyBox text={map} />
            <p className="muted">
              The server runs only when launched by your client.{' '}
              {actions
                ? 'Use the arguments below with the named tools.'
                : 'Use models to list checkpoints or register_model to link a local file.'}
            </p>
          </>
        ) : (
          <>
            <p>
              Use the loopback API while this studio is running. Write requests require the X-Axon header.
            </p>
            {actions?.editing ? (
              <CopyBox text={curl} />
            ) : !actions ? (
              <CopyBox text={'curl -fsS ' + api + '/models'} />
            ) : null}
          </>
        )}
        {actions && (
          <>
            {actions.chat && (
              <>
                {command('chat', actions.chat)}
                <small>
                  {tab === 'CLI'
                    ? 'Use /new to clear the conversation and /quit to exit.'
                    : 'Send alternating user and assistant messages ending with a user message.'}{' '}
                  Your conversation is omitted.
                </small>
              </>
            )}
            {actions.isLive && live}
            {command('structure', actions.inspect)}
            {actions.window && command('weight_window', actions.window)}
            {!actions.isLive && live}
          </>
        )}
        {tab === 'HTTP API' && (
          <a className="link" href="/openapi.json" target="_blank" rel="noreferrer">
            Open API schema
            <ArrowUpRight size={15} />
          </a>
        )}
      </div>
    </Modal>
  )
}

export function About({ info, close }: { info: Info; close: () => void }) {
  const s = info.system
  return (
    <Modal title="Local workspace" close={close}>
      <div className="modal-body stack">
        <dl>
          {[
            ['Processor', s.chip],
            ['Physical memory', Math.round(s.ram / 2 ** 30) + ' GB'],
            ['Available at launch', GB(s.available)],
            [
              'GGUF engine',
              s.native ? (s.gguf_cpu === false ? 'Needs setup' : 'llama.cpp b13810') : 'Not installed',
            ],
            [
              'Live GGUF',
              s.retained ? 'Retained + synchronous' : s.observer ? 'Synchronous' : 'Not installed',
            ],
            ['Transformers', s.transformers ? 'Installed' : 'Not installed'],
            ...(s.platform === 'Darwin' ? [['MLX', s.mlx ? 'Installed' : 'Not installed']] : []),
            ['Axon', info.version],
          ].map(([k, v]) => (
            <div key={k}>
              <dt>{k}</dt>
              <dd>{v}</dd>
            </div>
          ))}
        </dl>
        <RuntimePanel />
        <h3>How the studio works</h3>
        <p>
          Axon measures how paired prompts differ inside the model. It tests removable edits, checks changes
          on unrelated prompts, then compares responses on fresh examples.
        </p>
        <p className="muted">
          Each ring represents one transformer block. Choose <strong>Layers</strong> to separate every ring
          and inspect a block by number. The final block participates in decoding and is reserved from
          editing. Stylized shows the schematic. Architecture reads tensors from the checkpoint. Live records
          block outputs and predictions from a prompt, with runtime operations in Execution. Space and color
          are display choices.
        </p>
        <p className="muted">
          Drag to orbit, Shift-drag to pan and scroll or pinch to zoom. Click the percentage to fit the view.
          With the network in focus, use the arrows to inspect, WASD to orbit, Q and E to roll, and 0 to
          reset.
        </p>
        <p className="muted">
          Prompts, outputs and adapters stay in the local workspace. A Hugging Face import contacts the public
          model repository.
        </p>
      </div>
    </Modal>
  )
}
