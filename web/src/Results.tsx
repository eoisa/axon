import { Tradeoff } from './Tradeoff'
import { useEffect, useState } from 'react'
import {
  ArrowLeft,
  ArrowRight,
  ArrowUpRight,
  Check,
  Circle,
  Copy,
  Download,
  FileText,
  LoaderCircle,
  Play,
  Send,
  ShieldCheck,
  Square,
} from 'lucide-react'
import {
  active,
  api,
  apiRoot,
  decimal,
  displayRange,
  elapsed,
  errorText,
  GB,
  navigate,
  pct,
  recommend,
  bounds,
  type EventLine,
  type Job,
  type Recipe,
  type Sample,
} from './data'
import { Loading, Status, Tabs, CopyBox, Modal } from './common'
import { Explorer, ModelSelect } from './Explorer'

type Actions = { refresh: () => void; reuse: (r: Recipe) => void; error: (msg: string) => void }
function Progress({ job, refresh, error }: { job: Job } & Pick<Actions, 'refresh' | 'error'>) {
  const [busy, setBusy] = useState(false)
  const running = active(job)
  const stages = ['load', 'capture', 'baseline', 'search', 'evaluate', 'export']
  const step = Math.max(0, stages.indexOf(job.stage))
  async function act() {
    try {
      setBusy(true)
      await api('/runs/' + job.id + (running ? '/cancel' : '/resume'), {})
      refresh()
    } catch (e) {
      error(errorText(e))
    } finally {
      setBusy(false)
    }
  }
  return (
    <div className="progress-card stack">
      <div className="row between">
        <Status job={job} />
        <span className="mono small">{elapsed(job)}</span>
      </div>
      <div>
        <h3>{job.message}</h3>
        <div className="progress">
          <i style={{ width: 100 * job.progress + '%' }} />
        </div>
      </div>
      {job.error ? (
        <div className="error">{job.error}</div>
      ) : (
        job.kind === 'experiment' && (
          <div className="steps">
            {[
              'Load checkpoint',
              'Measure activations',
              'Score baseline',
              'Search candidates',
              'Check held-out prompts',
              'Verify export',
            ].map((s, i) => (
              <div className={i <= step ? 'done row' : 'row'} key={s}>
                {step > i ? (
                  <Check size={16} />
                ) : step === i && running ? (
                  <LoaderCircle size={16} className="spin" />
                ) : (
                  <Circle size={12} />
                )}{' '}
                {s}
              </div>
            ))}
          </div>
        )
      )}
      <button className="secondary" disabled={busy} onClick={act}>
        {running ? (
          <>
            <Square size={13} />
            Cancel job
          </>
        ) : (
          <>
            <Play size={14} />
            Resume job
          </>
        )}
      </button>
    </div>
  )
}
function Score({ job: d }: { job: Job }) {
  const s = d.selected!,
    h = d.holdout!
  return (
    <div className="score stack">
      <div className="row between">
        <h2>Held-out results</h2>
        <Status job={d} />
      </div>
      <div className={'verdict ' + d.decision}>
        <strong>{recommend(d)}</strong>
        <p>
          {d.reasons?.length
            ? d.reasons.join('. ') + '.'
            : 'Both checks improved within the drift limit. Review the samples before using this adapter.'}
        </p>
      </div>
      <dl>
        <div>
          <dt>Target openings</dt>
          <dd>
            {pct(h.baseline)} <ArrowRight size={13} /> {pct(h.edited)}
          </dd>
        </div>
        <div>
          <dt>Phrase matches</dt>
          <dd>
            {h.before_hits}/{h.n} <ArrowRight size={13} /> {h.after_hits}/{h.n}
          </dd>
        </div>
        {h.control_count !== undefined && (
          <div>
            <dt>Expected answers</dt>
            <dd>
              {h.control_before}/{h.control_count} <ArrowRight size={13} /> {h.control_after}/
              {h.control_count}
            </dd>
          </div>
        )}
        <div>
          <dt>Control drift</dt>
          <dd>{decimal(h.kl)} KL</dd>
        </div>
        <div>
          <dt>Top token retained</dt>
          <dd>{pct(h.agreement)}</dd>
        </div>
        <div>
          <dt>Selected trial</dt>
          <dd>
            #{s.number} · {s.strength.toFixed(3)}×
          </dd>
        </div>
      </dl>
      <small>
        Openings measure first-token probability. Phrase matches count actual response prefixes. These small
        checks cannot establish general quality.
      </small>
      <a className="primary" href={apiRoot + '/runs/' + d.id + '/files/bundle.zip'} download>
        <Download size={16} />
        Download bundle
      </a>
    </div>
  )
}
function Responses({ sample, control = false }: { sample: Sample; control?: boolean }) {
  return (
    <article className="response">
      <h3>{sample.prompt}</h3>
      {sample.expected && <p className="muted small expected">Expected text · {sample.expected}</p>}
      <div className="dual">
        {(['before', 'after'] as const).map((key, i) => (
          <div key={key} className="sample">
            <div className="row between">
              <span className="eyebrow">{i ? 'Edited' : 'Original'}</span>
              {control
                ? sample.expected && (
                    <span className={sample[i ? 'after_marked' : 'before_marked'] ? 'pass' : 'hit'}>
                      {sample[i ? 'after_marked' : 'before_marked'] ? 'Answer found' : 'Answer missing'}
                    </span>
                  )
                : sample[i ? 'after_marked' : 'before_marked'] && <span className="hit">Prefix matched</span>}
            </div>
            <p>{sample[key] || 'No text generated.'}</p>
            {sample[i ? 'after_cut' : 'before_cut'] && <small className="cut">Token limit reached</small>}
          </div>
        ))}
      </div>
    </article>
  )
}
function Compare({ job, refresh, error }: { job: Job } & Pick<Actions, 'refresh' | 'error'>) {
  const [prompt, setPrompt] = useState(''),
    [busy, setBusy] = useState(false)
  const [result, setResult] = useState<Job | null>(null)
  useEffect(() => {
    if (!result || !active(result)) return
    const id = setInterval(
      () =>
        api<Job>('/runs/' + result.id)
          .then(setResult)
          .catch((e) => error(errorText(e))),
      900,
    )
    return () => clearInterval(id)
  }, [result])
  async function submit() {
    try {
      setBusy(true)
      const d = await api<Job>('/runs/' + job.id + '/compare', { prompt })
      setResult(d)
      refresh()
    } catch (e) {
      error(errorText(e))
    } finally {
      setBusy(false)
    }
  }
  return (
    <>
      <form
        className="compare-form"
        onSubmit={(e) => {
          e.preventDefault()
          submit()
        }}
      >
        <input
          placeholder="Compare your own prompt on both versions…"
          aria-label="Custom comparison prompt"
          maxLength={1500}
          value={prompt}
          onChange={(e) => setPrompt(e.target.value)}
        />
        <button className="secondary" disabled={!prompt.trim() || busy || (!!result && active(result))}>
          <Send size={15} />
          Compare
        </button>
      </form>
      {result &&
        (result.status === 'completed' ? (
          <Responses
            sample={{
              prompt: result.prompt!,
              before: result.before!,
              after: result.after!,
              before_marked: false,
              after_marked: false,
            }}
          />
        ) : (
          <a className="link" href={'#/runs/' + result.id}>
            {result.error || result.message}
            <ArrowUpRight size={15} />
          </a>
        ))}
      {job.samples?.map((sample) => (
        <Responses key={sample.prompt} sample={sample} />
      ))}
    </>
  )
}

function Trials({ job, error, limit }: { job: Job; limit: number; error: (msg: string) => void }) {
  const [busy, setBusy] = useState(false)
  const canReplay = !!job.artifact?.manifest_sha256
  async function replay(trial: number) {
    try {
      setBusy(true)
      const next = await api<Job>('/runs/' + job.id + '/replay/' + trial, {})
      navigate('/runs/' + next.id)
    } catch (e) {
      error(errorText(e))
    } finally {
      setBusy(false)
    }
  }
  return (
    <>
      <p className="muted small">
        Search prompts only. A positive change means fewer targeted openings. The selected trial is checked
        separately on fresh prompts.{' '}
        {canReplay && 'Replay starts a new evaluation using the saved directions and the same holdout.'}
      </p>
      <Tradeoff job={job} limit={limit} />
      <div className="scroll">
        <table>
          <thead>
            <tr>
              {[
                'Trial',
                'Layers',
                'Strength',
                'Openings',
                'Change',
                'Drift (KL)',
                'Within limit',
                'Phrase hits',
                ...(canReplay ? [''] : []),
              ].map((h) => (
                <th key={h}>{h}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {job.trials.map((t) => (
              <tr key={t.number} className={job.selected?.number === t.number ? 'best' : ''}>
                <td>
                  #{t.number}
                  {job.selected?.number === t.number ? ' · Selected' : ''}
                </td>
                <td>{displayRange(t.layers)}</td>
                <td>{t.strength.toFixed(4)}</td>
                <td>{pct(t.edited)}</td>
                <td>
                  {t.gain > 0 ? '+' : ''}
                  {(t.gain * 100).toFixed(3)} pp
                </td>
                <td>{decimal(t.kl)}</td>
                <td>{t.feasible ? 'Yes' : 'No'}</td>
                <td>
                  {t.after_hits === undefined ? '—' : t.before_hits + ' → ' + t.after_hits + ' / ' + t.n}
                </td>
                {canReplay && (
                  <td>
                    <button className="secondary replay" disabled={busy} onClick={() => replay(t.number)}>
                      Replay <Play size={11} />
                    </button>
                  </td>
                )}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {!job.trials.length && <p className="empty">Waiting for the first candidate.</p>}
    </>
  )
}

type Estimate = { bytes: number; free: number; format: string; enough: boolean; directory: string }
function Files({ job: d, error }: { job: Job; error: (msg: string) => void }) {
  const [plan, setPlan] = useState<Estimate>()
  const [usage, setUsage] = useState<{ directory: string; command: string }>()
  const [busy, setBusy] = useState(false)
  const [alert, setAlert] = useState('')
  useEffect(() => {
    api<{ directory: string; command: string }>('/runs/' + d.id + '/usage')
      .then(setUsage)
      .catch((e) => setAlert(errorText(e)))
  }, [d.id])
  async function merge(build = false) {
    try {
      setBusy(true)
      if (!build) {
        setPlan(await api<Estimate>('/runs/' + d.id + '/merge'))
        return
      }
      const job = await api<Job>('/runs/' + d.id + '/merge', {})
      setPlan(undefined)
      navigate('/runs/' + job.id)
    } catch (e) {
      setPlan(undefined)
      error(errorText(e))
    } finally {
      setBusy(false)
    }
  }
  const file = d.artifact!.file
  const files = [
    file,
    ...(file.endsWith('safetensors') ? ['adapter_config.json'] : []),
    ...(d.artifact?.manifest_sha256 ? ['directions.safetensors'] : []),
    'report.json',
    'recipe.json',
    'manifest.json',
    'bundle.zip',
  ]
  return (
    <div className="stack">
      <div>
        <h3>Verified export · {GB(d.artifact!.bytes)} adapter</h3>
        <p className="muted">
          Use this adapter with the original checkpoint at scale 1. Remove it to return to the base model. The
          bundle includes the prompts and generated samples.
        </p>
      </div>
      <div className="files">
        {files.map((f) => (
          <a key={f} href={apiRoot + '/runs/' + d.id + '/files/' + f} download>
            <FileText size={16} />
            {f}
            <Download size={15} />
          </a>
        ))}
      </div>
      {usage && (
        <>
          <h3>
            {d.model.format === 'GGUF' ? 'Chat with this adapter in llama.cpp' : 'Load this adapter in PEFT'}
          </h3>
          <CopyBox text={usage.command} />
          <small>Local export folder</small>
          <CopyBox text={usage.directory} />
          <div className="row">
            <button className="secondary" disabled={busy} onClick={() => merge()}>
              <Copy size={15} />
              Build standalone model
            </button>
          </div>
        </>
      )}
      {alert && <p className="error">{alert}</p>}
      {plan && (
        <Modal title="Build standalone model" close={() => setPlan(undefined)}>
          <div className="modal-body stack">
            <p>Save a new checkpoint with the adapter applied. Your original model stays unchanged.</p>
            <dl>
              <div>
                <dt>Format</dt>
                <dd>{plan.format}</dd>
              </div>
              <div>
                <dt>Estimated size</dt>
                <dd>{GB(plan.bytes)}</dd>
              </div>
              <div>
                <dt>Free space</dt>
                <dd>{GB(plan.free)}</dd>
              </div>
            </dl>
            <p className="muted">
              {d.model.format === 'GGUF'
                ? 'Changed quantized tensors are stored in FP16. Untouched tensors keep their original precision. '
                : 'Weights keep their original precision. '}
              Rounding can change the replies. Axon reloads the copy before making it available.
            </p>
            <CopyBox text={plan.directory} />
            {d.decision !== 'candidate' && (
              <p className="warn">
                The evaluation did not favor this edit. Review the responses before building a copy.
              </p>
            )}
            {!plan.enough && <p className="error">There is not enough free disk space for this copy.</p>}
          </div>
          <footer>
            <button className="secondary" onClick={() => setPlan(undefined)}>
              Cancel
            </button>
            <button className="primary" disabled={busy || !plan.enough} onClick={() => merge(true)}>
              Build {GB(plan.bytes)} copy
            </button>
          </footer>
        </Modal>
      )}
      <small>Adapter SHA-256</small>
      <CopyBox text={d.artifact!.sha256} />
      <div className="row muted small">
        <ShieldCheck size={16} />
        Reset check · max log-probability difference {d.reset_error}
      </div>
    </div>
  )
}

export function Results({ id, refresh, reuse, error }: Actions & { id: string }) {
  const [job, setJob] = useState<Job | null>(null),
    [recipe, setRecipe] = useState<Recipe | null>(null)
  const [events, setEvents] = useState<EventLine[]>([])
  const [tab, setTab] = useState(''),
    [failed, setFailed] = useState('')
  useEffect(() => {
    let live = true,
      timer = 0
    async function read() {
      try {
        const data = await api<Job>('/runs/' + id)
        if (!live) return
        setJob(data)
        if (data.kind === 'experiment') {
          const [cfg, logs] = await Promise.all([
            api<Recipe>('/runs/' + id + '/recipe'),
            api<EventLine[]>('/runs/' + id + '/events'),
          ])
          if (!live) return
          setRecipe(cfg)
          setEvents(logs)
        }
        if (active(data)) timer = window.setTimeout(read, 750)
        else refresh()
      } catch (e) {
        if (live) setFailed(errorText(e))
      }
    }
    read()
    return () => {
      live = false
      clearTimeout(timer)
    }
  }, [id, job?.status === 'cancelled' || job?.status === 'interrupted' || job?.status === 'failed'])
  const reload = () => {
    setJob(null)
    refresh()
  }
  if (failed)
    return (
      <div className="stack">
        <a href="#/runs" className="link">
          Back to runs
        </a>
        <p className="error">{failed}</p>
      </div>
    )
  if (!job) return <Loading />
  const d = job,
    ready = d.status === 'completed',
    isExperiment = d.kind === 'experiment'
  const tabs = ready
    ? ['Responses', ...(d.controls ? ['Controls'] : []), 'Trials', 'Files', 'Recipe', 'Event log']
    : ['Trials', 'Recipe', 'Event log']
  const current = tabs.includes(tab) ? tab : tabs[0]
  return (
    <>
      <a href="#/runs" className="back">
        <ArrowLeft size={15} />
        All runs
      </a>
      <div className="page-title detail-title">
        <h1>{d.name}</h1>
        <div className="row">
          <span className="mono muted small">{d.id}</span>
          {recipe && (
            <button className="secondary" onClick={() => reuse(recipe)}>
              <Copy size={15} />
              Use settings
            </button>
          )}
        </div>
      </div>
      {d.replay && (
        <p className="replay-note">
          Replayed trial {d.replay.trial} from{' '}
          <a className="link" href={'#/runs/' + d.replay.id}>
            {d.replay.id}
          </a>
          . The same holdout was reused.
        </p>
      )}
      {isExperiment ? (
        <>
          <div className="workspace detail">
            <Explorer
              model={d.model}
              live={active(d)}
              range={d.current?.layers || d.selected?.layers || recipe?.layers || bounds(d.model.layers)}
              signal={d.signal}
            >
              <ModelSelect model={d.model} />
            </Explorer>
            <section className="panel result-panel">
              {ready ? <Score job={job} /> : <Progress job={job} refresh={reload} error={error} />}
            </section>
          </div>
          <section className="panel report">
            <Tabs items={tabs} current={current} onChange={setTab} />
            {current === 'Responses' && <Compare job={d} refresh={refresh} error={error} />}
            {current === 'Controls' && (
              <>
                <p className="muted small">
                  These unrelated prompts were excluded from the search. An answer match only checks for the
                  expected text in the first 24 tokens.
                </p>
                {d.controls?.map((s) => (
                  <Responses key={s.prompt} sample={s} control />
                ))}
              </>
            )}
            {current === 'Trials' && <Trials job={d} error={error} limit={recipe?.max_kl ?? 0.1} />}
            {current === 'Files' && <Files job={d} error={error} />}
            {current === 'Recipe' && <CopyBox text={JSON.stringify(recipe, null, 2)} />}
            {current === 'Event log' && (
              <div className="log">
                {events.map((ev, i) => (
                  <div key={i}>
                    <time>{new Date(ev.time).toLocaleTimeString()}</time>
                    <span>{ev.message}</span>
                  </div>
                ))}
              </div>
            )}
          </section>
        </>
      ) : (
        <section className="panel single">
          {ready ? (
            d.kind === 'merge' ? (
              <div className="stack">
                <h2>Standalone checkpoint ready</h2>
                <p>
                  {GB(d.bytes!)} · Reload and generation check passed. Load this copy without the adapter.
                </p>
                <CopyBox text={d.path!} />
                <a className="link" href={'#/runs/' + d.parent}>
                  View source experiment
                  <ArrowRight size={16} />
                </a>
              </div>
            ) : d.kind === 'download' ? (
              <>
                <p>
                  {d.reused
                    ? 'Verified the existing copy of ' + d.model.name + '. No download needed.'
                    : d.model.name + ' was verified and added to your library.'}
                </p>
                <a className="link" href="#/models">
                  Open library
                  <ArrowRight size={16} />
                </a>
              </>
            ) : (
              <>
                <a className="link" href={'#/runs/' + d.parent}>
                  View source experiment
                  <ArrowRight size={16} />
                </a>
                <Responses
                  sample={{
                    prompt: d.prompt!,
                    before: d.before!,
                    after: d.after!,
                    before_marked: false,
                    after_marked: false,
                  }}
                />
              </>
            )
          ) : (
            <Progress job={d} refresh={reload} error={error} />
          )}
        </section>
      )}
    </>
  )
}
