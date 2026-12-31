import { useContext, useEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import {
  Columns2,
  ArrowDown,
  ChartNoAxesCombined,
  AudioLines,
  Boxes,
  Eye,
  Layers3,
  Network as NetworkIcon,
  MessagesSquare,
  Orbit,
  Settings2,
  Waypoints,
} from 'lucide-react'
import { Explorer, type ExplorerProps } from '../Explorer'
import { api, errorText, type Model, type Job } from '../data'
import { Loading } from '../common'
import { ActiveNetwork, shareControls } from './agent'
import { PairedStudy } from './PairedStudy'
import { Signals } from './Signals'
import { Activity } from './Activity'
import { useChat } from './useChat'
import { ChatPanel, ChatRibbon } from './Chat'
import { Architecture, Inventory, Legend } from './Architecture'
import { GraphWalk } from './GraphWalk'
import { Inference, Reference, Tools, Transport } from './Playback'
import { geometry, projection, type Metric } from './geometry'
import { indexGraph, executionGeometry, executionProjection } from './execution'
import { useCapture, type Pinned, type Comparison } from './capture'
import { differences, mixerNames, number, value, type Network, type Recording, type Tensor } from './records'
import './lab.css'

type Props = ExplorerProps & {
  model: Model
  initialMode?: string
  side?: ReactNode
  jobs?: Job[]
  currentRun?: string
  retained?: boolean
  recording?: Recording
}
type Mode = 'stylized' | 'architecture' | 'live' | 'chat'
type Detail = 'activity' | 'execution' | 'tensors' | 'signals' | 'compare'
function historyReplace(mode: Mode) {
  if (location.hash.startsWith('#/studio') || !location.hash)
    window.history.replaceState(null, '', '#/studio' + (mode === 'stylized' ? '' : '/' + mode))
}
const modes = [
  ['stylized', 'Stylized', Orbit],
  ['architecture', 'Architecture', Boxes],
  ['live', 'Live', AudioLines],
  ['chat', 'Chat', MessagesSquare],
] as const

export function NetworkStudio(props: Props) {
  const [saved, keep] = useState<Pinned>()
  const m = props.model,
    src = saved?.trace.prompt
  // Only an explicit pin can carry a prompt to a second compatible checkpoint.
  // Exact topology, vocabulary and token histories are checked for every delta.
  const comparable =
    !!src &&
    (m.traceable ?? m.ready) &&
    src.format === m.format &&
    src.arch === m.arch &&
    src.depth === m.layers &&
    src.width === m.width &&
    (!props.currentRun || src.model_id === m.id)
  useEffect(() => {
    if (saved && !comparable) keep(undefined)
  }, [saved, comparable])
  const label = m.source || m.name
  return (
    <Workspace
      key={props.model.id}
      {...props}
      initialMode={comparable ? 'live' : props.initialMode}
      comparisonState={{ saved: comparable ? saved : undefined, label, keep }}
    />
  )
}

function Workspace({
  comparisonState,
  side,
  jobs = [],
  currentRun,
  retained = false,
  recording,
  model,
  children,
  initialMode,
  ...rest
}: Props & { comparisonState: Comparison }) {
  const readOnly = !recording && !model.ready
  const inspectOnly = readOnly && !model.traceable
  const [mode, setMode] = useState<Mode>(
    recording
      ? 'live'
      : inspectOnly
        ? 'architecture'
        : initialMode === 'live' || initialMode === 'architecture' || initialMode === 'chat'
          ? initialMode
          : readOnly
            ? 'architecture'
            : 'stylized',
  )
  const [solo, isolate] = useState(false)
  const [detail, show] = useState<Detail>('activity')
  const [view, setView] = useState<Network | undefined>(recording?.view)
  const [failure, fail] = useState(''),
    [retry, refresh] = useState(0)
  const [pinned, pin] = useState(-1),
    [selected, select] = useState<Tensor>()
  const layer = pinned >= 0 ? pinned : readOnly ? 0 : rest.range[0]
  const [preferredMetric, setMetric] = useState<Metric>('rms'),
    [stream, setStream] = useState(0)
  const [editor, setEditor] = useState(false)
  const [history, visit] = useState<{ graph: string; path: number[] }>({ graph: '', path: [] })
  const [find, search] = useState<string>()
  const talking = mode === 'chat'
  const chat = useChat(view, talking, currentRun)
  const c = useCapture(view, comparisonState, recording, currentRun)
  const delta = useMemo(() => differences(c.trace, c.reference, stream), [c.trace, c.reference, stream])
  const pairing = mode === 'live' && detail === 'compare' && !!c.reference
  const comparing = pairing && c.trace !== c.reference
  const metric = talking || pairing ? 'rms' : preferredMetric === 'delta' && !delta ? 'rms' : preferredMetric
  const more = useRef<HTMLDivElement>(null)
  const exploring = mode !== 'stylized'
  const live = mode === 'live'
  const isGraph = live && detail === 'execution'
  const showSide = (!exploring || editor) && !readOnly
  const load = (exploring || readOnly) && !view && !recording
  useEffect(() => {
    if (!load) return
    let fresh = true
    fail('')
    api<Network>('/models/' + model.id + '/structure')
      .then((v) => {
        if (
          v.id !== model.id ||
          v.depth !== model.layers ||
          v.layers.length !== model.layers ||
          v.width !== model.width
        )
          throw Error('The checkpoint shape changed. Reload Studio before inspecting it.')
        if (fresh) setView(v)
      })
      .catch((e) => {
        if (fresh) fail(errorText(e))
      })
    return () => {
      fresh = false
    }
  }, [load, model.id, model.layers, model.width, retry])
  const network = useContext(ActiveNetwork)
  const isStudio = !!rest.change && !recording
  useEffect(() => {
    if (!network || recording) return
    network.current.panel = {
      model,
      layer,
      mode: editor && isStudio ? 'stylized' : mode,
      revision: view?.revision,
      experiment: !isStudio,
      controls: shareControls(c.settings),
      chat: talking ? chat.options : undefined,
    }
    return () => {
      delete network.current.panel
    }
  }, [
    network,
    recording,
    model,
    layer,
    mode,
    editor,
    view?.revision,
    isStudio,
    c.settings,
    talking,
    chat.options,
  ])
  // A hash change inside an already mounted Studio must keep the camera,
  // prompt and recording. Local toolbar clicks use replaceState independently.
  useEffect(() => {
    if (!isStudio) return
    function followLink() {
      const match = /^#\/studio(?:\/(architecture|live|stylized|chat))?\/?$/.exec(location.hash)
      if (!match && location.hash) return
      const next = match?.[1] as Mode | undefined
      setMode(
        (next === 'live' || next === 'chat') && inspectOnly
          ? 'architecture'
          : (next ?? (readOnly ? 'architecture' : 'stylized')),
      )
      setEditor(false)
    }
    window.addEventListener('hashchange', followLink)
    return () => window.removeEventListener('hashchange', followLink)
  }, [isStudio, inspectOnly, readOnly])
  const activeGraph = c.current?.pass.graph
  const graph = activeGraph != null ? c.trace.graphs[activeGraph] : undefined
  const db = useMemo(() => (view && graph ? indexGraph(graph, view) : undefined), [graph, view])
  const actual = useMemo(() => (db && isGraph ? executionGeometry(db) : undefined), [db, isGraph])
  const isolated = solo && exploring && !isGraph ? layer : undefined
  const scene = useMemo(() => (view ? geometry(view, isolated) : undefined), [view, isolated])
  const firstView = c.referenceView
  const firstScene = useMemo(
    () => (pairing && firstView ? geometry(firstView, isolated) : undefined),
    [pairing, firstView, isolated],
  )
  useEffect(() => {
    if (c.reference) show('compare')
    else show((current) => (current === 'compare' ? 'activity' : current))
  }, [c.reference])
  const trail = history.graph === graph?.digest ? history.path : []
  const node = trail.at(-1) ?? db?.first(layer) ?? 0
  function go(id: number, back = false) {
    if (!db || !graph || !graph.nodes[id]) return
    const next = back
      ? trail.slice(0, -1)
      : id === node && trail.length
        ? trail
        : [...(trail.length ? trail.slice(-60) : [node]), id]
    visit({ graph: graph.digest, path: next })
    if (db.blocks[id] >= 0) pin(db.blocks[id])
  }
  function inspect(i: number) {
    pin(i)
    if (i < 0) isolate(false)
    if (i !== layer) select(undefined)
    visit({ graph: '', path: [] })
    search(undefined)
  }
  function showPanel(page: Detail, scroll = true) {
    if (page !== 'execution') search(undefined)
    show(page)
    if (scroll)
      requestAnimationFrame(() => {
        if (!document.querySelector('.explorer.expanded')) more.current?.scrollIntoView({ block: 'nearest' })
      })
  }
  function weights(t?: Tensor) {
    select(t)
    showPanel('tensors')
  }
  function findOperation(t: Tensor) {
    if (!db) return
    const id = db.fileNodes.get(t.name)
    search(id != null ? db.graph.nodes[id][0] : t.name)
    if (id != null) go(id)
    showPanel('execution')
  }
  const pos = live ? c.current : undefined
  const measured = talking ? chat.sample : pairing && !comparing ? undefined : pos
  const sharedPeak = Math.max(c.reference?.peak ?? 0, c.trace.peak)
  const firstPos =
    c.reference?.positions[comparing && pos ? c.at : Math.max(0, c.reference.positions.length - 1)]
  const paired =
    pairing && firstScene && firstView && c.reference?.prompt
      ? {
          reference: projection(firstScene, firstView, {
            position: firstPos,
            metric: 'rms',
            stream,
            max: sharedPeak,
            select: (name) => {
              const tensor = view?.tensors.find((t) => t.name === name)
              if (tensor?.layer != null && tensor.layer < model.layers) inspect(tensor.layer)
            },
          }),
          a: (c.referenceLabel || firstView.arch) + ' · ' + (c.reference.prompt.run_id || 'Base'),
          b:
            (model.source || model.name) +
            ' · ' +
            (comparing && pos
              ? c.trace.prompt?.run_id || 'Base'
              : (c.settings.run_id || 'Base') + ' · Awaiting run'),
          describe: (i: number) =>
            'Layer ' + i + (firstPos?.cells[i] ? ' · RMS ' + value(firstPos.cells[i]![4 * stream]) : ''),
        }
      : undefined
  const reading = measured?.cells[layer]
  const project =
    !exploring || !scene || !view
      ? undefined
      : actual && db
        ? executionProjection(db, actual, node, go)
        : projection(scene, view, {
            position: measured,
            metric,
            stream,
            max: pairing
              ? sharedPeak
              : talking
                ? chat.turn?.peak || 1
                : metric === 'delta'
                  ? delta!.peak
                  : metric === 'rms'
                    ? c.trace.peak
                    : c.trace.peakFeature,
            deltas: delta?.values[c.at],
            selected: !live || detail === 'tensors' ? selected?.name : undefined,
            select: (name) => {
              const t = view.tensors.find((x) => x.name === name)
              if (t) {
                if (t.layer == null || t.layer >= view.depth) isolate(false)
                select(t)
                if (pairing && t.layer != null && t.layer < model.layers) inspect(t.layer)
                else if (live) show('tensors')
              }
            },
          })
  const recent = jobs.filter(
    (j) => j.kind === 'experiment' && j.status === 'completed' && j.model?.id === model.id,
  )
  const toolbar = (
    <div className="lab-toolbar">
      <div className="lab-mode" role="group" aria-label="Network view">
        {modes
          .filter(([k]) => !recording || k !== 'chat')
          .map(([key, label, Icon]) => (
            <button
              type="button"
              key={key}
              disabled={(key === 'live' || key === 'chat') && inspectOnly}
              title={(key === 'live' || key === 'chat') && inspectOnly ? model.reason : undefined}
              aria-pressed={mode === key}
              onClick={() => {
                if (mode === key) return
                setMode(key)
                setEditor(false)
                if (!recording && rest.change) historyReplace(key)
                if (key === 'live' && detail !== 'execution') show('activity')
              }}
            >
              <Icon size={15} />
              {label}
              {((key === 'live' && c.busy) || (key === 'chat' && chat.busy)) && <i className="health" />}
            </button>
          ))}
      </div>
      {exploring && side && !readOnly ? (
        <button type="button" className="lab-switch" aria-pressed={editor} onClick={() => setEditor(!editor)}>
          {editor ? <Eye size={14} /> : <Settings2 size={14} />}
          {editor
            ? talking
              ? 'Conversation'
              : live
                ? 'Trace panel'
                : 'Inspector'
            : rest.change
              ? 'Edit settings'
              : 'Run results'}
        </button>
      ) : (
        <span className="lab-tag">{recording ? 'Offline replay' : '3D explorer'}</span>
      )}
    </div>
  )
  const below =
    exploring && view ? (
      <div className="lab-below">
        {isGraph && db ? (
          <div className="lab-legend">
            <span>
              <i className="lab-key in" />
              Inputs
            </span>
            <span>
              <i className="lab-key out" />
              Consumers
            </span>
            <span>
              <i className="lab-key shared-kv" />
              View source
            </span>
            <button type="button" className="link" onClick={() => showPanel('execution')}>
              <code>
                #{node} {db.graph.nodes[node][0] || db.graph.nodes[node][1]}
              </code>
              <ArrowDown size={13} />
            </button>
          </div>
        ) : (
          <Legend
            view={view}
            layer={layer}
            isolated={isolated != null}
            toggle={() => {
              if (isolated != null) isolate(false)
              else {
                if (selected?.layer !== layer) select(undefined)
                pin(layer)
                isolate(true)
              }
            }}
          />
        )}
        {pairing && (
          <div className="lab-readout paired-data">
            <span>Linked cameras · L{layer} · RMS</span>
            <span>A {firstPos?.cells[layer] ? value(firstPos.cells[layer]![4 * stream], 6) : '—'}</span>
            <span>B {reading ? value(reading[4 * stream], 6) : '—'}</span>
            <span>
              {comparing && pos
                ? delta && c.at < delta.prefix
                  ? 'Matched prefix'
                  : 'Different inputs'
                : 'Choose B and run'}
            </span>
          </div>
        )}
        {live && !pairing && pos && (
          <div className="lab-readout">
            <span>
              L{layer} · {mixerNames[view.layers[layer].mixer]}
            </span>
            <span>
              {metric === 'delta'
                ? delta?.values[c.at]?.[layer] != null
                  ? 'Δ RMS ' + value(delta.values[c.at][layer]!, 6)
                  : 'No matched reading'
                : reading
                  ? (metric === 'rms' ? 'RMS ' : 'x[' + c.trace.prompt?.coordinate + '] ') +
                    value(reading[4 * stream + (metric === 'feature' ? 1 : 0)], 6)
                  : 'No reading'}
            </span>
            {db && (
              <button
                type="button"
                className="link"
                onClick={() => showPanel(isGraph ? 'activity' : 'execution', false)}
              >
                {isGraph ? <Layers3 size={14} /> : <Waypoints size={14} />}
                {isGraph ? 'Block activity' : number(db.graph.nodes.length) + ' graph nodes'}
              </button>
            )}
          </div>
        )}
        {live && <Transport capture={c} />}
        {talking && (
          <ChatRibbon
            c={chat}
            layer={layer}
            streams={view.config.streams}
            stream={stream}
            change={setStream}
          />
        )}
      </div>
    ) : undefined
  return (
    <>
      <Explorer
        {...rest}
        model={model}
        change={readOnly ? undefined : rest.change}
        range={readOnly ? [0, model.layers - 1] : rest.range}
        extension={{
          readOnly,
          isolated: isolated != null,
          mode,
          tools: toolbar,
          below,
          projection: project,
          paired,
          pinned,
          pin: inspect,
          describe:
            exploring && view
              ? (i) =>
                  ' · ' +
                  mixerNames[view.layers[i].mixer] +
                  ' · ' +
                  view.layers[i].tensors +
                  ' tensors' +
                  (measured?.cells[i] ? ' · RMS ' + value(measured.cells[i]![4 * stream]) : '')
              : undefined,
        }}
      >
        {children}
      </Explorer>
      {side && !readOnly && (
        <div className="lab-existing" hidden={!showSide}>
          {side}
        </div>
      )}
      {(!showSide || !side) && (
        <aside className="panel lab-side">
          {readOnly && (
            <p className="lab-hint">
              {inspectOnly ? 'Inspection only' : 'Read-only'} · {model.reason}
              {!inspectOnly && '. Live will check this decoder when you run a trace.'}
            </p>
          )}
          {!exploring && recording ? (
            <section className="lab-inspect">
              <h2>Offline replay</h2>
              <p>
                The stylized network illustrates the layer range. Switch to Architecture for file details or
                Live for the recorded activity.
              </p>
              <button className="primary" onClick={() => setMode('live')}>
                Return to replay
              </button>
            </section>
          ) : !view ? (
            failure ? (
              <section className="lab-inspect">
                <h2>Inspection unavailable</h2>
                <p role="alert">{failure}</p>
                <button className="secondary" onClick={() => refresh(retry + 1)}>
                  Try again
                </button>
              </section>
            ) : (
              <Loading />
            )
          ) : talking ? (
            <ChatPanel c={chat} view={view} jobs={recent} />
          ) : live ? (
            <Inference capture={c} view={view} jobs={recent} retained={retained} />
          ) : (
            <Architecture {...{ view, layer, inspect, selected }} open={weights} />
          )}
        </aside>
      )}
      {exploring && view && (
        <div className="panel lab-details" ref={more}>
          <div className="lab-detail-tools">
            {live ? (
              <div className="lab-mode" role="group" aria-label="Inspection detail">
                <button
                  type="button"
                  aria-pressed={detail === 'activity'}
                  onClick={() => showPanel('activity', false)}
                >
                  <AudioLines size={15} />
                  Activity
                </button>
                <button
                  type="button"
                  aria-pressed={detail === 'signals'}
                  onClick={() => {
                    if (c.trace.attention) inspect(c.trace.attention.layer)
                    showPanel('signals', false)
                  }}
                >
                  <ChartNoAxesCombined size={15} />
                  Signals
                </button>
                {!recording && (
                  <button
                    type="button"
                    aria-pressed={detail === 'compare'}
                    onClick={() => showPanel('compare', false)}
                  >
                    <Columns2 size={15} />
                    Compare
                  </button>
                )}
                <button
                  type="button"
                  aria-pressed={detail === 'execution'}
                  onClick={() => showPanel('execution', false)}
                >
                  <NetworkIcon size={15} />
                  Execution
                </button>
                <button
                  type="button"
                  aria-pressed={detail === 'tensors'}
                  onClick={() => showPanel('tensors', false)}
                >
                  <Boxes size={15} />
                  Tensors
                </button>
              </div>
            ) : (
              <h2>Weight inspector</h2>
            )}
            {live ? (
              <Tools capture={c} view={view} />
            ) : (
              <span className="lab-tag" title={view.layout}>
                Layout · {view.layout.slice(0, 12)}
              </span>
            )}
          </div>
          {live && <Reference capture={c} />}
          {!live || detail === 'tensors' ? (
            <Inventory
              {...{ view, layer, inspect, selected, select, offline: !!recording }}
              runtime={live && db ? findOperation : undefined}
            />
          ) : detail === 'compare' ? (
            <PairedStudy {...{ c, view, layer, inspect, stream, setStream, delta }} />
          ) : !pos ? (
            <p className="lab-hint">
              {c.busy
                ? c.trace.stage
                : 'Run a trace to inspect actual token positions and runtime operations.'}
            </p>
          ) : detail === 'signals' ? (
            <Signals {...{ c, view, layer, inspect, stream, setStream }} />
          ) : detail === 'activity' ? (
            <Activity
              capture={c}
              {...{ view, layer, inspect, stream, metric, setMetric, setStream, changes: delta }}
              openGraph={() => showPanel('execution', false)}
            />
          ) : db ? (
            <GraphWalk
              db={db}
              view={view}
              at={pos}
              layer={layer}
              id={node}
              choose={go}
              initial={find}
              back={trail.length > 1 ? () => go(trail.at(-2)!, true) : undefined}
              weights={(name) => weights(view.tensors.find((t) => t.name === name))}
            />
          ) : (
            <p className="lab-hint">
              {c.trace.prompt?.graph
                ? 'No validated graph was retained for this pass. Block measurements remain available.'
                : 'Enable the execution graph in Trace settings and run another trace.'}
            </p>
          )}
        </div>
      )}
    </>
  )
}
