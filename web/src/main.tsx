import { RuntimeContext, supportsDevice } from './Runtime'
import { useEffect, useRef, useState } from 'react'
import { createRoot } from 'react-dom/client'
import {
  ClipboardCheck,
  ArrowRight,
  Box,
  ChevronDown,
  CircleHelp,
  History,
  Plus,
  Terminal,
  Workflow,
  X,
} from 'lucide-react'
import { About, AgentTools, Import, Models, RunList } from './Library'
import { Configure } from './Configure'
import { Evaluate } from './Evaluate'
import { Results } from './Results'
import { ModelSelect } from './Explorer'
import { ActiveNetwork, type AgentView } from './lab/agent'
import { NetworkStudio } from './lab/NetworkStudio'
import {
  active,
  api,
  bounds,
  defaults,
  inspectable,
  errorText,
  navigate,
  type Info,
  type Model,
  type Job,
  type Recipe,
} from './data'
import { IconButton, Loading } from './common'
import './style.css'

function route() {
  return location.hash.slice(1).split('/').filter(Boolean)
}
function App() {
  const network = useRef<AgentView>({})
  const [snapshot, setSnapshot] = useState<AgentView>({})
  const [[page = 'studio', id], setPage] = useState(route)
  const [info, setInfo] = useState<Info>()
  const [models, setModels] = useState<Model[]>([]),
    [runs, setRuns] = useState<Job[]>([])
  const [recipe, setRecipe] = useState<Recipe>(defaults(localStorage.getItem('axon.model') || ''))
  const [modal, setModal] = useState<'import' | 'about' | 'agents' | null>(null)
  const [error, setError] = useState(''),
    [busy, setBusy] = useState(false)
  const [loaded, setLoaded] = useState(false)
  const model =
    models.find((m) => m.id === recipe.model_id && inspectable(m)) ||
    models.find((m) => m.ready) ||
    models.find(inspectable)
  const cfg = { ...recipe, model_id: model?.id || '' }
  const activeJobs = runs.filter(active)
  async function refresh() {
    try {
      const [m, j] = await Promise.all([api<Model[]>('/models'), api<Job[]>('/runs')])
      setModels(m)
      setRuns(j)
      setLoaded(true)
    } catch (e) {
      setError(errorText(e))
    }
  }
  useEffect(() => {
    api<Info>('/info')
      .then(setInfo)
      .catch((e) => setError(errorText(e)))
    refresh()
    const change = () => {
      setPage(route())
      setModal(null)
      setError('')
      window.scrollTo(0, 0)
      refresh()
    }
    window.addEventListener('hashchange', change)
    return () => window.removeEventListener('hashchange', change)
  }, [])
  useEffect(() => {
    const timer = setInterval(
      () => {
        if (!document.hidden) refresh()
      },
      activeJobs.length ? 1800 : 8000,
    )
    return () => clearInterval(timer)
  }, [activeJobs.length])
  function choose(m: Model) {
    localStorage.setItem('axon.model', m.id)
    setRecipe((r) => ({ ...r, model_id: m.id, layers: null, mode: 'auto' }))
    if (!['#/studio/live', '#/studio/architecture', '#/studio/chat'].includes(location.hash))
      navigate('/studio')
  }
  async function start() {
    if (!model?.ready || busy || !supportsDevice(info?.system, [model], cfg.device)) return
    const invalid = document.querySelector<HTMLInputElement>('.configure input:invalid')
    if (invalid) {
      invalid.reportValidity()
      return
    }
    setBusy(true)
    setError('')
    try {
      const d = await api<Job>('/runs', cfg)
      refresh()
      navigate('/runs/' + d.id)
    } catch (e) {
      setError(errorText(e))
    } finally {
      setBusy(false)
    }
  }
  useEffect(() => {
    function key(e: KeyboardEvent) {
      if (
        page === 'studio' &&
        !modal &&
        !e.defaultPrevented &&
        document.querySelector('.configure')?.getClientRects().length &&
        !(e.target instanceof Element && e.target.closest('.lab-details, .lab-side')) &&
        (e.metaKey || e.ctrlKey) &&
        e.key === 'Enter' &&
        !document.querySelector('dialog[open], [role="dialog"][aria-modal="true"]')
      ) {
        e.preventDefault()
        start()
      }
    }
    window.addEventListener('keydown', key)
    return () => window.removeEventListener('keydown', key)
  })
  const close = () => setModal(null)
  const add = () => setModal('import')
  const goBack = (r: Recipe) => {
    const m = models.find((m) => m.id === r.model_id)
    if (!m) {
      setError('The original model is missing from the library.')
      return
    }
    const data =
      JSON.stringify(r.balanced ? info?.balanced : info?.presets[r.preset]) === JSON.stringify(r.dataset)
        ? undefined
        : r.dataset
    setRecipe({ ...r, dataset: data })
    localStorage.setItem('axon.model', m.id)
    navigate('/studio')
  }
  return (
    <ActiveNetwork.Provider value={network}>
      <RuntimeContext.Provider value={info?.system}>
        <header className="top">
          <div className="wrap">
            <a className="brand" href="#/studio">
              <img src="/mark.svg" alt="" width="34" height="34" />
              Axon
            </a>
            <nav>
              {(
                [
                  ['studio', 'Studio', Workflow],
                  ['models', 'Models', Box],
                  ['evaluate', 'Evaluate', ClipboardCheck],
                  ['runs', 'Runs', History],
                ] as const
              ).map(([key, title, Icon]) => (
                <a key={key} href={'#/' + key} aria-current={page === key ? 'page' : undefined}>
                  <Icon size={16} />
                  {title}
                  {key === 'runs' && !!activeJobs.length && <i className="live-dot" />}
                </a>
              ))}
            </nav>
            <div className="top-actions">
              <button
                className="agent-button"
                aria-label="Agent tools"
                onClick={() => {
                  setSnapshot({ ...network.current })
                  setModal('agents')
                }}
              >
                <Terminal size={17} />
                <span>Agent tools</span>
              </button>
              <span className="divider" />
              <IconButton title="Workspace details and help" onClick={() => setModal('about')}>
                <CircleHelp size={19} />
              </IconButton>
            </div>
          </div>
        </header>
        <main className="wrap">
          {!info || !loaded ? (
            error ? (
              <div className="empty">
                Can’t reach the local service.{' '}
                <button className="secondary" onClick={() => location.reload()}>
                  Reconnect
                </button>
              </div>
            ) : (
              <Loading />
            )
          ) : page === 'models' ? (
            <Models models={models} choose={choose} add={add} />
          ) : page === 'evaluate' ? (
            <Evaluate key={id || 'new'} initial={model} models={models} runs={runs} reuse={id} />
          ) : page === 'runs' ? (
            id ? (
              <Results
                retained={info.system.retained}
                key={id}
                id={id}
                refresh={refresh}
                reuse={goBack}
                error={setError}
              />
            ) : (
              <>
                <div className="page-title">
                  <h1>Run history</h1>
                  <a className="primary" href="#/studio">
                    <Plus size={16} />
                    New run
                  </a>
                </div>
                <RunList runs={runs} />
              </>
            )
          ) : (
            <>
              <div className="page-title">
                <h1>Abliteration studio</h1>
                <button className="hardware" onClick={() => setModal('about')}>
                  <i className="health" />
                  <span>Local</span>
                  <b>/</b>
                  {info.system.chip}
                  <b>·</b>
                  {Math.round(info.system.ram / 2 ** 30)} GB
                  <ChevronDown size={14} />
                </button>
              </div>
              {model ? (
                <div className="workspace">
                  <NetworkStudio
                    initialMode={location.hash.split('/')[2] ?? id}
                    jobs={runs}
                    retained={info.system.retained}
                    side={
                      <Configure
                        recipe={cfg}
                        info={info}
                        model={model}
                        start={start}
                        update={(patch) => setRecipe((r) => ({ ...r, ...patch }))}
                        reset={() => setRecipe(defaults(model.id))}
                        busy={busy}
                      />
                    }
                    model={model}
                    range={recipe.layers || bounds(model.layers)}
                    change={(layers) => setRecipe((r) => ({ ...r, layers }))}
                  >
                    <ModelSelect model={model} models={models} select={choose} add={add} />
                  </NetworkStudio>
                </div>
              ) : (
                <section className="panel welcome">
                  <div className="empty">
                    <img src="/mark.svg" alt="" width="55" />
                    <h2>Start with a local model</h2>
                    <p>Register existing weights or get a small starter checkpoint from Hugging Face.</p>
                    <button className="primary" onClick={add}>
                      <Plus size={16} />
                      Add model
                    </button>
                    {models.length > 0 && (
                      <a href="#/models" className="link">
                        Check compatibility
                        <ArrowRight size={14} />
                      </a>
                    )}
                  </div>
                </section>
              )}
              <RunList runs={runs} compact />
            </>
          )}
        </main>
        {error && (
          <aside className="toast" role="alert">
            {error}
            <IconButton title="Dismiss" onClick={() => setError('')}>
              <X size={15} />
            </IconButton>
          </aside>
        )}
        {info && modal === 'import' && <Import info={info} close={close} refresh={refresh} choose={choose} />}
        {info && modal === 'about' && <About info={info} close={close} />}
        {info && modal === 'agents' && (
          <AgentTools info={info} recipe={cfg} model={model} snapshot={snapshot} close={close} />
        )}
      </RuntimeContext.Provider>
    </ActiveNetwork.Provider>
  )
}
createRoot(document.getElementById('root')!).render(<App />)
