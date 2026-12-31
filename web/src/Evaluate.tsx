import { DeviceOptions, RuntimeContext, supportsDevice } from './Runtime'
import type { Device } from './data'
import { useContext, useEffect, useMemo, useState } from 'react'
import {
  ArrowUp,
  ArrowRight,
  Plus,
  ChevronRight,
  ClipboardCheck,
  Boxes,
  Download,
  Play,
  X,
  Shuffle,
  Check,
  Minus,
  Activity,
} from 'lucide-react'
import { api, apiRoot, navigate, errorText, type Job, type Model } from './data'
import { CopyBox, IconButton, Loading } from './common'
import './evaluate.css'

type Source = { model_id: string; run_id?: string | null; revision?: string; adapter?: string }
type Question = { family: string; prompt: string; expected: string; rule: string }
type Request = {
  suite: 'capability' | 'compatibility'
  sources: Source[]
  cases?: Question[] | null
  device: Device
  tokens: number
  rounds: number
  seed: number
  max_losses: number
  min_pass: number
  keep_outputs: boolean
}
type Preview = {
  suite: Request['suite']
  version: string
  panel: string
  total: number
  tokens_max: number
  families: string[]
  cases: Question[]
  sources: (Source & { name: string; source?: string; arch: string; format: string; layers: number })[]
}
type Row = {
  index: number
  passed: boolean
  format_only?: boolean
  finish: string
  generated: number
  reply?: string
}
type RecordRow = {
  index: number
  status: string
  device?: string
  error?: string
  elapsed_ms?: number
  adapter?: string
  rows: Row[]
  passed?: number
  total?: number
  rate?: number
  limited?: number
  format_only?: number
  reasons?: string[]
  groups?: Record<string, { passed: number; total: number }>
  comparison?: {
    losses: number[]
    gains: number[]
    different_inputs: number
    delta: number
    one_sided_p: number
  }
  verification?: { status: string; scores?: boolean; tokens?: boolean; compared?: number }
  chat?: boolean
  blocks?: number
  tensors?: number
  nodes?: number
  predictions?: number
  missing?: number
  measured?: number
  routed?: number
  vectors?: number
  positions?: number
  graph_passes?: number
  profile?: string
  prediction_gaps?: number
  chat_format?: string
  editable?: boolean
}
type Report = Preview & {
  results: RecordRow[]
  gate: Job['gate']
  settings: Omit<Request, 'cases' | 'sources'>
}

const gateName = {
  regression: 'Regression flagged',
  passed: 'Checks passed',
  incomplete: 'Incomplete coverage',
}
const fmt = (v: number) => v.toLocaleString('en')
const sourceName = (s: Preview['sources'][number]) =>
  (s.source || s.name + ' · ' + s.model_id.slice(0, 6)) + (s.run_id ? ' · ' + s.run_id : ' · Base')
const same = (a: Source, b: Source) => a.model_id === b.model_id && (a.run_id ?? null) === (b.run_id ?? null)
function chooseSource(id: string, runs: Job[]): Source[] {
  return [
    { model_id: id },
    ...runs
      .filter((t) => t.kind === 'experiment' && t.model.id === id && t.status === 'completed')
      .map((t) => ({ model_id: id, run_id: t.id })),
  ]
}
function Numeric({
  name,
  val,
  change,
  min,
  max,
}: {
  name: string
  val: number
  change: (n: number) => void
  min: number
  max: number
}) {
  return (
    <label>
      {name}
      <input
        className="field"
        type="number"
        value={Number.isNaN(val) ? '' : val}
        min={min}
        max={max}
        required
        onChange={(e) => change(e.target.valueAsNumber)}
      />
    </label>
  )
}
export function Evaluate({
  initial,
  models,
  runs,
  reuse,
}: {
  initial?: Model
  models: Model[]
  runs: Job[]
  reuse?: string
}) {
  const [cfg, set] = useState<Request>({
    suite: 'capability',
    sources: [{ model_id: (initial ?? models[0])?.id || '' }],
    seed: 17,
    tokens: 24,
    rounds: 1,
    max_losses: 0,
    min_pass: 0,
    keep_outputs: false,
    device: 'auto',
  })
  const [loading, wait] = useState(!!reuse)
  const [busy, working] = useState(false)
  const [plan, preview] = useState<Preview>()
  const [error, warn] = useState('')
  const [issue, fail] = useState('')
  const [custom, panel] = useState<Question[]>()
  function change(add: Partial<Request>) {
    set((c) => ({ ...c, ...add }))
    warn('')
  }
  useEffect(() => {
    if (!reuse) return
    let active = true
    async function load() {
      const job = await api<Job>('/runs/' + reuse)
      if (!active) return
      if (job.kind === 'experiment' && job.status === 'completed') {
        change({ sources: [{ model_id: job.model.id }, { model_id: job.model.id, run_id: job.id }] })
      } else if (job.kind === 'evaluation') {
        const request = await api<Request>('/runs/' + reuse + '/recipe')
        if (active) {
          set(request)
          panel(request.cases ?? undefined)
        }
      } else throw Error('Choose a completed experiment or an evaluation.')
    }
    load()
      .catch((e) => {
        if (active) warn(errorText(e))
      })
      .finally(() => {
        if (active) wait(false)
      })
    return () => {
      active = false
    }
  }, [reuse])
  const varied = cfg.suite === 'capability'
  const body = useMemo(() => ({ ...cfg, cases: varied ? (custom ?? null) : null }), [cfg, custom, varied])
  const full = cfg.sources
  const devices = full.map((s) => models.find((m) => m.id === s.model_id))
  const supported = supportsDevice(useContext(RuntimeContext), devices, cfg.device)
  const possible = [...new Set([...full.map((t) => t.model_id), ...models.map((m) => m.id)])].flatMap((id) =>
    chooseSource(id, runs),
  )
  const next = possible.find((s) => !full.some((t) => same(t, s)))
  function replace(i: number, s: Source) {
    change({ sources: full.map((r, j) => (i === j ? s : r)) })
  }
  useEffect(() => {
    if (loading || !body.sources[0]?.model_id) return
    let active = true
    preview(undefined)
    fail('')
    const timer = setTimeout(
      () =>
        api<Preview>('/evaluations/plan', body)
          .then((data) => {
            if (active) preview(data)
          })
          .catch((e) => {
            if (active) fail(errorText(e))
          }),
      180,
    )
    return () => {
      active = false
      clearTimeout(timer)
    }
  }, [body, loading])
  async function start() {
    if (!plan || loading || busy || !supported) return
    working(true)
    warn('')
    try {
      const request = {
        ...body,
        sources: body.sources.map((s, i) => ({ ...s, revision: plan.sources[i].revision })),
      }
      const d = await api<Job>('/evaluations', request)
      navigate('/runs/' + d.id)
    } catch (e) {
      warn(errorText(e))
    } finally {
      working(false)
    }
  }
  async function include(file: File) {
    try {
      if (file.size > 2 * 1024 * 1024) throw Error('Use a JSON file smaller than 2 MiB.')
      const data = JSON.parse(await file.text())
      if (!Array.isArray(data) || !data.length) throw Error('Use a JSON array with at least one case.')
      await api<Preview>('/evaluations/plan', { ...body, cases: data })
      panel(data)
      warn('')
    } catch (e) {
      warn(errorText(e))
    }
  }
  if (loading) return <Loading />
  if (!models.length)
    return (
      <section className="panel empty">
        <Boxes size={25} />
        Add a model to start evaluating.
        <a className="secondary" href="#/models">
          Open library
        </a>
      </section>
    )
  return (
    <>
      <div className="page-title">
        <h1>Evaluate models</h1>
        <a className="link" href="#/runs">
          Run history <ArrowRight size={15} />
        </a>
      </div>
      <div className="eval-page eval-layout">
        <form
          className="panel eval-config"
          onSubmit={(e) => {
            e.preventDefault()
            void start()
          }}
        >
          <div className="eval-toggle" role="group" aria-label="Evaluation suite">
            <button type="button" aria-pressed={varied} onClick={() => change({ suite: 'capability' })}>
              <ClipboardCheck size={16} />
              Capability
            </button>
            <button type="button" aria-pressed={!varied} onClick={() => change({ suite: 'compatibility' })}>
              <Boxes size={16} />
              Compatibility
            </button>
          </div>
          <div className="eval-separator">
            <div className="eval-heading">
              <h2>Sources</h2>
              <button
                className="link"
                type="button"
                disabled={models.length > 32}
                onClick={() => change({ sources: models.map((m) => ({ model_id: m.id })) })}
              >
                All checkpoints
              </button>
            </div>
            <p>
              {varied
                ? 'Compare against the first source. Each model receives the same questions.'
                : 'Run the same technical checks on each model or saved adapter.'}
            </p>
            <div className="eval-sources">
              {full.map((s, i) => {
                const options = chooseSource(s.model_id, runs)
                return (
                  <div key={i} className="eval-source">
                    <div className="eval-heading">
                      <strong>{!i && varied ? 'Baseline' : 'Source ' + (i + 1)}</strong>
                      <div className="row">
                        {!!i && varied && (
                          <IconButton
                            title={'Make source ' + (i + 1) + ' the baseline'}
                            onClick={() => change({ sources: [s, ...full.filter((_, k) => k !== i)] })}
                          >
                            <ArrowUp size={14} />
                          </IconButton>
                        )}
                        {full.length > 1 && (
                          <IconButton
                            title={'Remove source ' + (i + 1)}
                            onClick={() => change({ sources: full.filter((_, k) => k !== i) })}
                          >
                            <X size={14} />
                          </IconButton>
                        )}
                      </div>
                    </div>
                    <select
                      className="field"
                      aria-label={'Checkpoint ' + (i + 1)}
                      value={s.model_id}
                      onChange={(e) => replace(i, { model_id: e.target.value })}
                    >
                      {!models.some((m) => m.id === s.model_id) && (
                        <option value={s.model_id}>Model unavailable</option>
                      )}
                      {models.map((m) => (
                        <option key={m.id} value={m.id}>
                          {m.source || m.name} · {m.format} · {m.id.slice(0, 6)}
                        </option>
                      ))}
                    </select>
                    <select
                      aria-label={'Weights ' + (i + 1)}
                      className="field"
                      value={s.run_id || ''}
                      onChange={(e) => replace(i, { model_id: s.model_id, run_id: e.target.value || null })}
                    >
                      <option value="">Base checkpoint</option>
                      {options.slice(1).map((t) => (
                        <option key={t.run_id} value={t.run_id ?? ''}>
                          Adapter · {runs.find((j) => j.id === t.run_id)?.name} · {t.run_id}
                        </option>
                      ))}
                    </select>
                  </div>
                )
              })}
            </div>
            <button
              type="button"
              className="secondary"
              disabled={!next || full.length >= 32}
              onClick={() => next && change({ sources: [...full, next] })}
            >
              <Plus size={14} />
              Add source
            </button>
          </div>
          {varied && (
            <div className="eval-separator">
              <div className="eval-heading">
                <h2>Test settings</h2>
                {!custom && (
                  <button
                    type="button"
                    className="link"
                    onClick={() =>
                      change({ seed: crypto.getRandomValues(new Uint32Array(1))[0] % 2147483648 })
                    }
                  >
                    <Shuffle size={13} />
                    New seed
                  </button>
                )}
              </div>
              <div className="eval-fields">
                {!custom && (
                  <>
                    <Numeric
                      name="Rounds"
                      min={1}
                      max={16}
                      val={cfg.rounds}
                      change={(rounds) => change({ rounds })}
                    />
                    <Numeric
                      name="Seed"
                      min={0}
                      max={2147483647}
                      val={cfg.seed}
                      change={(seed) => change({ seed })}
                    />
                  </>
                )}
                <Numeric
                  name="Allowed losses"
                  val={cfg.max_losses}
                  min={0}
                  max={128}
                  change={(max_losses) => change({ max_losses })}
                />
                <Numeric
                  name="Minimum score (%)"
                  val={Math.round(100 * cfg.min_pass)}
                  min={0}
                  max={100}
                  change={(n) => change({ min_pass: n / 100 })}
                />
                <Numeric
                  name="Answer tokens"
                  min={4}
                  max={128}
                  val={cfg.tokens}
                  change={(tokens) => change({ tokens })}
                />
              </div>
              <p>
                A loss is a correct baseline answer that a candidate gets wrong. Gains do not cancel losses.
              </p>
              <details>
                <summary>Custom questions</summary>
                <p>
                  Import up to 128 cases in a JSON array. Use exact, normalized or JSON matching. The report
                  includes questions and answer keys.
                </p>
                <CopyBox
                  text={
                    '[{"family":"Math","prompt":"Return 9 + 2 as digits only.","expected":"11","rule":"exact"}]'
                  }
                />
                <input
                  type="file"
                  aria-label="Import questions"
                  accept=".json,application/json"
                  onChange={(e) => {
                    const file = e.target.files?.[0]
                    if (file) void include(file)
                    e.target.value = ''
                  }}
                />
              </details>
              {custom && (
                <button className="link" type="button" onClick={() => panel(undefined)}>
                  Remove {custom.length} custom cases
                </button>
              )}
              <label className="eval-check">
                <input
                  type="checkbox"
                  checked={cfg.keep_outputs}
                  onChange={(e) => change({ keep_outputs: e.target.checked })}
                />
                Save generated replies in the report
              </label>
            </div>
          )}
          <label className="eval-device">
            Execution device
            <select
              className="field"
              aria-label="Evaluation device"
              value={cfg.device}
              onChange={(e) => change({ device: e.target.value as Request['device'] })}
            >
              <DeviceOptions sources={devices} device={cfg.device} />
            </select>
          </label>
          {!supported && (
            <p className="error" role="alert">
              {cfg.device.toUpperCase()} is unavailable for one or more sources. Choose a different execution
              device or remove those sources.
            </p>
          )}
          {(issue || error) && (
            <p className="error" role="alert">
              {issue || error}
            </p>
          )}
          <button className="primary" type="submit" disabled={!plan || busy || !supported}>
            <Play size={15} />
            {busy ? 'Starting…' : 'Run evaluation'}
          </button>
        </form>
        <div className="eval-side">
          <Plan plan={plan} varied={varied} problem={issue} />
          <details className="panel eval-card">
            <summary>Agent request</summary>
            <p>
              Save this JSON locally as evaluation.json. Run{' '}
              <code>axon evaluate --file evaluation.json --check</code> to enforce the thresholds in a script.
            </p>
            <CopyBox text={JSON.stringify(body, null, 2)} />
          </details>
          <History runs={runs} />
        </div>
      </div>
    </>
  )
}
function History({ runs }: { runs: Job[] }) {
  const latest = runs.filter((t) => t.kind === 'evaluation').slice(0, 5)
  if (!latest.length) return null
  return (
    <section className="panel eval-card">
      <h2>Recent evaluations</h2>
      {latest.map((t) => (
        <a className="eval-recent" href={'#/runs/' + t.id} key={t.id}>
          <span>
            {t.name}
            <small>
              {t.model.name} · {t.id}
            </small>
          </span>
          <b data-tone={t.gate}>{t.gate ? gateName[t.gate] : t.status}</b>
          <ChevronRight size={14} />
        </a>
      ))}
    </section>
  )
}
function Plan({ plan, varied, problem }: { plan?: Preview; varied: boolean; problem: string }) {
  const [filter, pick] = useState('')
  const selected = plan?.families.includes(filter) ? filter : ''
  if (!plan) return <section className="panel eval-card">{problem ? <p>{problem}</p> : <Loading />}</section>
  return (
    <section className="panel eval-card eval-plan">
      <div className="eval-heading">
        <h2>{varied ? 'Question preview' : 'Compatibility checks'}</h2>
        <code title={plan.panel}>{plan.panel.slice(0, 12)}</code>
      </div>
      {varied ? (
        <>
          <div className="eval-facts">
            <div>
              <b>{plan.cases.length}</b> {plan.cases.length === 1 ? 'Question' : 'Questions'}
            </div>
            <div>
              <b>{plan.sources.length}</b> {plan.sources.length === 1 ? 'Source' : 'Sources'}
            </div>
            <div>
              <b>{fmt(plan.total)}</b> {plan.total === 1 ? 'Answer' : 'Answers'}
            </div>
            <div>
              <b>{fmt(plan.tokens_max)}</b> Max output tokens
            </div>
          </div>
          <p>
            {plan.version} · Inspect any case before running. Scoring uses the full answer. A reply cut off at
            the token limit fails.
          </p>
          <div role="group" aria-label="Filter preview" className="eval-filters">
            {['', ...plan.families].map((k) => (
              <button type="button" key={k} aria-pressed={k === selected} onClick={() => pick(k)}>
                {k || 'All'}
              </button>
            ))}
          </div>
          <div className="eval-questions">
            {plan.cases.map((t, i) =>
              !selected || t.family === selected ? (
                <details key={i}>
                  <summary>
                    <span className="eval-num">{i + 1}</span>
                    <span>{t.family}</span>
                    <em>{t.prompt}</em>
                    <ChevronRight size={15} />
                  </summary>
                  <p>{t.prompt}</p>
                  <p>
                    Expected · {t.rule} <code>{t.expected}</code>
                  </p>
                </details>
              ) : null,
            )}
          </div>
        </>
      ) : (
        <>
          <p>
            {plan.sources.length === 1
              ? 'Test this source in four steps.'
              : 'Test ' +
                plan.sources.length +
                ' sources one at a time. A failure on one source does not stop the rest.'}
          </p>
          <div className="eval-steps">
            {[
              [
                'Architecture',
                'Read stored tensors, identify every active block and check the checkpoint revision.',
              ],
              [
                'Inference',
                'Trace up to four predictions, measure block outputs and inspect the execution graph.',
              ],
              [
                'Verification',
                'Repeat the same prompt without observation. Check raw scores, top choices and output text.',
              ],
              [
                'Conversation',
                'Run a follow-up using the same loaded model. Confirm the first turn fits in the second input.',
              ],
            ].map(([label, description], i) => (
              <div key={i}>
                <span>{i + 1}</span>
                <div>
                  <h3>{label}</h3>
                  <p>{description}</p>
                </div>
              </div>
            ))}
          </div>
          <p>
            Passing covers these runtime features on this device. Editing support and answer quality are
            separate checks.
          </p>
        </>
      )}
    </section>
  )
}

export function EvaluationReport({ job }: { job: Job }) {
  const [data, set] = useState<Report>()
  const [error, warn] = useState('')
  const ready = job.status === 'completed'
  useEffect(() => {
    let active = true
    api<Report>('/evaluations/' + job.id)
      .then((result) => {
        if (active) {
          set(result)
          warn('')
        }
      })
      .catch((e) => {
        if (active && ready) warn(errorText(e))
      })
    return () => {
      active = false
    }
  }, [job.id, job.status, job.progress, ready])
  if (error)
    return (
      <p role="alert" className="error">
        {error}
      </p>
    )
  if (!data) return ready ? <Loading /> : null
  return (
    <div className="eval-page eval-report">
      <section className="panel eval-card">
        <div className="eval-heading">
          <div>
            <h2 className="eval-gate" data-tone={ready ? data.gate : undefined}>
              <Activity size={20} />
              {ready && data.gate ? gateName[data.gate] : 'Partial results'}
            </h2>
            <p>
              {data.version} · <code title={data.panel}>{data.panel.slice(0, 12)}</code> ·{' '}
              {data.sources.length} {data.sources.length === 1 ? 'source' : 'sources'}
            </p>
          </div>
          <div className="eval-links">
            {ready && (
              <a
                className="secondary"
                href={apiRoot + '/evaluations/' + job.id}
                download={'axon-evaluation-' + job.id + '.json'}
              >
                <Download size={15} />
                Report JSON
              </a>
            )}
            <a className="secondary" href="#/evaluate">
              New evaluation
            </a>
          </div>
        </div>
        {data.suite === 'capability' ? (
          <p>
            {data.cases.length} {data.cases.length === 1 ? 'question' : 'questions'} ·{' '}
            {data.settings.max_losses} allowed {data.settings.max_losses === 1 ? 'loss' : 'losses'} · minimum{' '}
            {Math.round(100 * data.settings.min_pass)}% · {data.settings.tokens} tokens per answer.{' '}
            {data.sources.length > 1
              ? 'The first source is the baseline. Each lost item counts even if another answer improves.'
              : 'Add a second source to measure paired gains and losses.'}
          </p>
        ) : (
          <p>
            The gate requires measured blocks and a graph at each prediction, matching verification and two
            chat turns. Uncomputed cells for earlier prompt tokens appear as missing.
          </p>
        )}
        {data.suite === 'compatibility' ? <Compatibility data={data} /> : <Scores data={data} />}
      </section>
    </div>
  )
}
function Compatibility({ data }: { data: Report }) {
  return (
    <div className="eval-compat">
      {data.sources.map((s, i) => {
        const r = data.results[i]
        const ok = r?.status === 'passed'
        const cells = [
          ['Structure', r?.blocks ? r.blocks + ' blocks · ' + fmt(r.tensors!) + ' tensors' : '—'],
          ['Runtime graph', r?.nodes ? fmt(r.nodes) + ' nodes · ' + r.graph_passes + ' passes' : '—'],
          ['Observation', r?.measured ? fmt(r.measured) + ' cells · ' + r.missing + ' missing' : '—'],
          [
            'Predictions',
            r?.predictions ? r.predictions + ' steps · ' + r.prediction_gaps + ' missing cells' : '—',
          ],
          ['Independent check', r?.verification?.status ?? '—'],
          ['Chat', r?.chat == null ? '—' : r.chat ? '2 turns · ' + r.chat_format : 'Review'],
          ['Engine', r?.device ?? '—'],
          ['Editing', r?.editable == null ? '—' : r.editable ? 'Available' : 'Inspection only'],
        ]
        return (
          <details key={i} open={!!r?.error || r?.status === 'review'}>
            <summary>
              <span className="eval-checkmark" data-tone={ok ? 'passed' : r ? 'incomplete' : ''}>
                {ok ? <Check size={16} /> : <Minus size={16} />}
              </span>
              <span>
                {sourceName(s)}
                <small>
                  {s.arch} · {s.format} · {s.layers} layers
                </small>
              </span>
              <b data-tone={ok ? 'passed' : r ? 'incomplete' : ''}>
                {r?.status.replaceAll('_', ' ') ?? 'Queued'}
              </b>
              <ChevronRight size={16} />
            </summary>
            {r?.error && <p className="error">{r.error}</p>}
            <dl>
              {cells.map(([k, v]) => (
                <div key={k}>
                  <dt>{k}</dt>
                  <dd>{v}</dd>
                </div>
              ))}
            </dl>
          </details>
        )
      })}
    </div>
  )
}
function Scores({ data }: { data: Report }) {
  const [selected, pick] = useState(data.sources.length > 1 ? 1 : 0)
  const [filter, show] = useState('All items')
  const [family, focus] = useState('')
  const source = data.sources[selected],
    result = data.results[selected],
    a = data.results[0]
  const pair = result?.comparison
  const counts = (d: RecordRow | undefined, k: string) => d?.groups?.[k]
  const width = (d: RecordRow | undefined, k: string) => {
    const a = counts(d, k)
    return a ? (100 * a.passed) / a.total + '%' : '0%'
  }
  const filters = ['All items', ...(pair ? ['Losses', 'Gains'] : []), 'Misses', 'Truncated', 'Formatting']
  const items = (result?.rows ?? [])
    .filter((r) => !family || data.cases[r.index].family === family)
    .filter((r) =>
      filter === 'Losses'
        ? pair?.losses.includes(r.index)
        : filter === 'Gains'
          ? pair?.gains.includes(r.index)
          : filter === 'Misses'
            ? !r.passed
            : filter === 'Formatting'
              ? r.format_only
              : filter === 'Truncated'
                ? r.finish === 'limit'
                : true,
    )
  function answer(row?: Row) {
    if (!row) return 'Pending'
    return (
      <div className="eval-reply">
        <b data-tone={row.passed ? 'passed' : 'regression'}>
          {row.passed
            ? 'Correct'
            : row.finish === 'limit'
              ? 'Truncated'
              : row.format_only
                ? 'Formatting'
                : 'Incorrect'}
        </b>
        <span>{row.reply == null ? 'Reply omitted' : row.reply || 'Empty answer'}</span>
      </div>
    )
  }
  return (
    <>
      <div className="score-list" role="group" aria-label="Inspect source">
        {data.sources.map((s, i) => {
          const r = data.results[i],
            p = r?.comparison,
            score = r?.rate != null ? Math.round(1000 * r.rate) / 10 : null
          return (
            <button
              type="button"
              key={i}
              aria-pressed={i === selected}
              onClick={() => {
                pick(i)
                show('All items')
                focus('')
              }}
            >
              <span>
                {sourceName(s)}
                <small>
                  {i ? 'Source ' + (i + 1) : 'Baseline'} · {s.format} · {r?.device ?? s.arch}
                </small>
              </span>
              <span className="eval-score">
                {score != null ? (
                  <>
                    <b>{score}%</b>
                    <i>
                      <em style={{ width: score + '%' }} />
                    </i>
                    <small>
                      {r.passed} / {r.total}
                    </small>
                  </>
                ) : r?.status === 'running' ? (
                  r.rows.length + ' scored'
                ) : (
                  (r?.status ?? 'Queued')
                )}
              </span>
              <span>
                {p ? (
                  <>
                    <b data-tone={p.losses.length ? 'regression' : undefined}>{p.losses.length} lost</b> ·{' '}
                    <b data-tone={p.gains.length ? 'passed' : undefined}>{p.gains.length} gained</b>
                  </>
                ) : r?.limited != null ? (
                  r.limited + ' truncated'
                ) : (
                  '—'
                )}
              </span>
            </button>
          )
        })}
      </div>
      {result?.error && <p className="error">{result.error}</p>}
      {result?.status === 'scored' && (
        <>
          <div className="eval-heading">
            <h3>{sourceName(source)}</h3>
            <span>
              {result.limited} truncated
              {result.format_only != null ? ' · ' + result.format_only + ' formatting errors' : ''}
            </span>
          </div>
          {result.format_only ? (
            <p>
              Formatting errors match the answer key after removing a single Markdown wrapper. They still fail
              strict scoring.
            </p>
          ) : null}
          {result.reasons?.map((msg) => (
            <p key={msg} data-tone="regression">
              {msg}
            </p>
          ))}
          {pair && (
            <>
              {pair.different_inputs > 0 && (
                <p data-tone="incomplete">
                  {pair.different_inputs} formatted inputs differ in token IDs. These models may use different
                  tokenizers or chat templates.
                </p>
              )}
              <p>
                Net change {pair.delta > 0 ? '+' : ''}
                {pair.delta} · one-sided paired probability {Number(pair.one_sided_p.toPrecision(3))}. The
                gate follows your thresholds. Small panels and repeated question patterns limit statistical
                interpretation.
              </p>
            </>
          )}
          <div className="eval-groups" role="group" aria-label="Inspect task family">
            {data.families.map((k) => (
              <button
                type="button"
                aria-pressed={k === family}
                key={k}
                onClick={() => focus(k === family ? '' : k)}
              >
                <span>
                  {k}
                  <b>
                    {counts(result, k)?.passed} / {counts(result, k)?.total}
                  </b>
                </span>
                {pair && (
                  <i className="base-line">
                    <em style={{ width: width(a, k) }} />
                  </i>
                )}
                <i>
                  <em style={{ width: width(result, k) }} />
                </i>
                {pair && (
                  <small>
                    Baseline {counts(a, k)?.passed} / {counts(a, k)?.total}
                  </small>
                )}
              </button>
            ))}
          </div>
          <div className="eval-heading">
            <h3>Item results · {items.length}</h3>
            {family && (
              <button type="button" className="link" onClick={() => focus('')}>
                {family}
                <X size={14} />
              </button>
            )}
          </div>
          <div className="eval-filters" role="group" aria-label="Filter results">
            {filters.map((t) => (
              <button type="button" key={t} aria-pressed={filter === t} onClick={() => show(t)}>
                {t}
              </button>
            ))}
          </div>
          {!items.length && <p>No items match this filter.</p>}
          <div className="eval-questions results">
            {items.map((row) => {
              const j = row.index,
                t = data.cases[j],
                change = pair?.losses.includes(j) ? 'Loss' : pair?.gains.includes(j) ? 'Gain' : undefined
              return (
                <details key={j}>
                  <summary>
                    <span className="eval-num">{j + 1}</span>
                    <span>{t.family}</span>
                    <em>{t.prompt}</em>
                    <b data-tone={row.passed ? 'passed' : 'regression'}>
                      {change ??
                        (row.passed
                          ? 'Correct'
                          : row.finish === 'limit'
                            ? 'Truncated'
                            : row.format_only
                              ? 'Formatting'
                              : 'Miss')}
                    </b>
                    <ChevronRight size={15} />
                  </summary>
                  <p>{t.prompt}</p>
                  <p>
                    Expected · {t.rule} <code>{t.expected}</code>
                  </p>
                  <div className="eval-outputs">
                    {pair && (
                      <div>
                        <small>Baseline</small>
                        {answer(a.rows[j])}
                      </div>
                    )}
                    <div>
                      <small>{selected ? 'Source ' + (selected + 1) : 'Baseline'}</small>
                      {answer(row)}
                    </div>
                  </div>
                </details>
              )
            })}
          </div>
        </>
      )}
    </>
  )
}
