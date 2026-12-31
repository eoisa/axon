import { useEffect, useLayoutEffect, useRef, useState, type ReactNode } from 'react'
import {
  Box,
  Check,
  ChevronLeft,
  ChevronRight,
  CircleDot,
  Expand,
  Minus,
  Move3d,
  Pause,
  Play,
  Plus,
  RotateCcw,
  Rotate3d,
  Shrink,
  Layers3,
  X,
} from 'lucide-react'
import { displayRange, GB, inspectable, type Model, type Range } from './data'
import { IconButton, ModelIcon, Drop } from './common'
import { cameraFor, clamp, zoomAt, type View, type Projection } from './neural'
import { Viewport } from './Viewport'
import './network.css'

export function ModelSelect({
  model,
  models,
  select,
  add,
}: {
  model: Model
  models?: Model[]
  select?: (m: Model) => void
  add?: () => void
}) {
  const summary = (m: Model) => (
    <>
      <ModelIcon arch={m.arch} />
      <span className="model-name">
        <strong>{m.name}</strong>
        <small>
          {m.format}
          <b>·</b>
          {m.quant}
          <b>·</b>
          {GB(m.bytes)}
          {m.ready === false && m.reason && <span>{m.traceable ? '· Read-only' : '· Inspect only'}</span>}
        </small>
        {models?.some((other) => other.id !== m.id && other.name === m.name) && (
          <span className="source-caption" title={m.source}>
            {m.source}
            {models.some(
              (other) => other.id !== m.id && other.name === m.name && other.source === m.source,
            ) && ' · ' + m.id}
          </span>
        )}
      </span>
    </>
  )
  if (!models || !select) return <div className="static-model">{summary(model)}</div>
  return (
    <Drop className="model-select" label={'Choose model, ' + model.name} trigger={summary(model)}>
      {(close) => (
        <>
          <div className="eyebrow">Local models</div>
          {models.map((m) => (
            <button
              key={m.id}
              disabled={!inspectable(m)}
              title={m.reason || m.source}
              onClick={() => {
                select(m)
                close()
              }}
            >
              {summary(m)}
              {m.id === model.id && <Check size={17} />}
            </button>
          ))}
          <button
            className="add-link"
            onClick={() => {
              close()
              add?.()
            }}
          >
            <Plus size={16} />
            Add a model
          </button>
        </>
      )}
    </Drop>
  )
}

export type ExplorerProps = {
  extension?: {
    mode: string
    readOnly?: boolean
    isolated?: boolean
    tools: ReactNode
    below?: ReactNode
    projection?: Projection
    paired?: { reference: Projection; a: string; b: string; describe: (i: number) => string }
    pinned: number
    pin: (i: number) => void
    describe?: (i: number) => string
  }
  model: Pick<Model, 'id' | 'name' | 'width' | 'layers'>
  initialView?: View
  comparison?: { label: string; layers: number[]; shared: number; source: string }
  range: Range
  change?: (r: Range) => void
  signal?: number[]
  gains?: number[]
  taper?: number[][][] | null
  edited?: number[] | null
  live?: boolean
  children: ReactNode
}
export function Explorer(props: ExplorerProps) {
  return <LayerExplorer key={props.model.id + '/' + props.model.layers} {...props} />
}
const views = [
  ['orbit', 'Orbit', Box, 'Orbit the network in perspective'],
  ['layers', 'Layers', Layers3, 'Separate every layer and show the numbered index'],
  ['axial', 'Axial', CircleDot, 'Look through the network along the layer axis'],
] as const

function LayerExplorer({
  extension,
  model,
  range,
  change,
  signal,
  gains,
  taper,
  edited,
  comparison,
  live = false,
  children,
  initialView = 'orbit',
}: ExplorerProps) {
  const [low, high] = range,
    n = model.layers
  const [spin, setSpin] = useState(false)
  const [wide, setWide] = useState(() => cameraFor(initialView, n))
  const [close, setClose] = useState(() => cameraFor('axial', 1))
  const pose = extension?.isolated ? close : wide,
    setPose = extension?.isolated ? setClose : setWide
  const [hover, setHover] = useState(-1),
    [localPin, setLocalPin] = useState(-1)
  const pinned = extension?.pinned ?? localPin,
    setPinned = extension?.pin ?? setLocalPin
  const measured = !!extension?.projection
  const pair = extension?.paired
  const focus = hover >= 0 ? hover : pinned
  const [expanded, setExpanded] = useState(false)
  const [paused, setPaused] = useState(() => matchMedia('(prefers-reduced-motion: reduce)').matches)
  const track = useRef<HTMLDivElement>(null)
  const [columns, setColumns] = useState(n)
  const [cursor, setCursor] = useState(0)
  useLayoutEffect(() => {
    if (pose.kind !== 'layers') return
    const resize = () => {
      const w = track.current!.clientWidth
      const touch = matchMedia('(pointer:coarse)').matches || w < 480
      // Prefer one number aligned under each bar. Otherwise balance the rows.
      const fit = Math.max(1, Math.floor((w + 3) / (touch ? 37 : n > 99 ? 36 : 28)))
      setColumns(Math.ceil(n / Math.ceil(n / fit)))
    }
    const observer = new ResizeObserver(resize)
    observer.observe(track.current!)
    resize()
    return () => observer.disconnect()
  }, [n, pose.kind])
  const handle = useRef<'min' | 'max' | null>(null)
  const container = useRef<HTMLDivElement>(null)
  useEffect(() => {
    if (!expanded) return
    const panel = container.current!
    const root = panel.getRootNode() as Document | ShadowRoot
    const restore = root.activeElement instanceof HTMLElement ? root.activeElement : null
    const prev = document.body.style.overflow
    document.body.style.overflow = 'hidden'
    function key(e: KeyboardEvent) {
      if (e.key === 'Escape' && !panel.querySelector('[aria-expanded="true"]')) setExpanded(false)
      if (e.key === 'Tab') {
        const all = Array.from(
          panel.querySelectorAll<HTMLElement>(
            'button:not(:disabled),[tabindex="0"],input:not(:disabled),select:not(:disabled),textarea:not(:disabled),a[href]',
          ),
        ).filter((el) => el.offsetWidth > 0 && el.tabIndex >= 0)
        if (!all.length) return
        const first = all[0],
          last = all[all.length - 1]
        if (e.shiftKey && root.activeElement === first) {
          e.preventDefault()
          last.focus()
        } else if (!e.shiftKey && root.activeElement === last) {
          e.preventDefault()
          first.focus()
        }
      }
    }
    window.addEventListener('keydown', key)
    return () => {
      window.removeEventListener('keydown', key)
      document.body.style.overflow = prev
      restore?.focus({ preventScroll: true })
    }
  }, [expanded])

  const position = (clientX: number) => {
    const box = track.current!.getBoundingClientRect()
    return clamp(Math.floor(((clientX - box.left) / box.width) * n), 0, n - 1)
  }
  function adjust(which: 'min' | 'max', value: number) {
    const val = clamp(value, 0, n - 2)
    change?.(which === 'min' ? [Math.min(val, high), high] : [low, Math.max(val, low)])
  }
  const inspect = (i: number) => {
    setSpin(false)
    setHover(-1)
    setPinned(i)
    if (i >= 0) setCursor(i)
  }
  const choose = (kind: View) => {
    setSpin(false)
    setPose(cameraFor(kind, n))
    setHover(-1)
  }
  const reset = () => {
    choose(pose.kind)
    if (!extension?.isolated) setPinned(-1)
  }
  const steps = Math.max(1, Math.min(6, Math.floor(n / 3)))
  const maxSignal = signal ? Math.max(0.000001, ...signal) : 1
  const status = (i: number) =>
    extension?.readOnly
      ? 'Read-only'
      : i === n - 1
        ? 'Reserved'
        : i < low || i > high
          ? 'Outside range'
          : edited && !edited.includes(i)
            ? 'Skipped'
            : 'Selected'
  const strength = (i: number) => {
    if (!gains || status(i) !== 'Selected') return ''
    // Taper can differ between writer stages and orthogonal directions.
    const perStage = taper?.[i] ?? [gains.map(() => 1)]
    return gains
      .map((g, k) => {
        const values = perStage.map((row) => g * row[k])
        const a = Math.min(...values).toFixed(3)
        const b = Math.max(...values).toFixed(3)
        return (a === b ? a : a + '–' + b) + '×'
      })
      .join(' / ')
  }
  const description = (i: number) =>
    'Layer ' +
    i +
    ' · ' +
    status(i) +
    (signal?.[i] != null && i !== n - 1 ? ' · Signal ' + signal[i].toFixed(3) : '') +
    (strength(i) ? ' · Strength ' + strength(i) : '') +
    (comparison
      ? ' · ' + comparison.label + (comparison.layers.includes(i) ? ' edited' : ' unchanged')
      : '') +
    (extension?.describe?.(i) ?? '')
  return (
    <div
      ref={container}
      data-mode={extension?.mode}
      data-isolated={extension?.isolated || undefined}
      className={'panel explorer' + (expanded ? ' expanded' : '')}
      role={expanded ? 'dialog' : undefined}
      aria-modal={expanded || undefined}
      aria-label={expanded ? '3D layer explorer' : undefined}
    >
      <div className="exp-top">
        {children}
        <div className="row view-tools">
          {!measured && (
            <IconButton
              title={paused ? 'Play signal animation' : 'Pause signal animation'}
              onClick={() => setPaused(!paused)}
            >
              {paused ? <Play size={16} /> : <Pause size={16} />}
            </IconButton>
          )}
          <IconButton title="Reset view" onClick={reset}>
            <RotateCcw size={16} />
          </IconButton>
          <IconButton
            title={expanded ? 'Close expanded view' : 'Expand network'}
            onClick={() => setExpanded(!expanded)}
          >
            {expanded ? <Shrink size={17} /> : <Expand size={17} />}
          </IconButton>
        </div>
      </div>
      {extension?.tools}
      <div className="network">
        <div className="net-tools">
          <div className="camera-tabs" role="group" aria-label="3D camera">
            {views.map(([key, label, Icon, hint]) => (
              <button
                type="button"
                key={key}
                aria-pressed={pose.kind === key}
                title={hint}
                onClick={() => choose(key)}
              >
                <Icon size={14} />
                {label}
              </button>
            ))}
          </div>
          <button
            type="button"
            className="spin-control"
            title={spin ? 'Stop automatic rotation' : 'Rotate the network continuously'}
            aria-label="Spin network"
            aria-pressed={spin}
            onClick={() => {
              setHover(-1)
              setSpin(!spin)
            }}
          >
            {spin ? <Pause size={14} /> : <Rotate3d size={15} />}
            <span>Spin</span>
          </button>
          <div className="net-zoom" role="group" aria-label="Network zoom">
            <IconButton
              title="Zoom out"
              disabled={pose.scale <= 0.42}
              onClick={() => setPose((c) => zoomAt(c, 1 / 1.2))}
            >
              <Minus size={14} />
            </IconButton>
            <button
              type="button"
              className="zoom-fit"
              title="Fit network to view"
              aria-label={Math.round(pose.scale * 100) + '% zoom, fit network to view'}
              onClick={() => setPose((c) => ({ ...c, pan: [0, 0], scale: 1 }))}
            >
              {Math.round(pose.scale * 100)}%
            </button>
            <IconButton
              title="Zoom in"
              disabled={pose.scale >= 6}
              onClick={() => setPose((c) => zoomAt(c, 1.2))}
            >
              <Plus size={14} />
            </IconButton>
          </div>
        </div>
        {pair ? (
          <div className="pair-frames">
            {[pair.a, pair.b].map((label, i) => (
              <div className="pair-frame" key={i}>
                <div className="pair-label">
                  <b>{i ? 'B' : 'A'}</b>
                  <span title={label}>{label}</span>
                </div>
                <Viewport
                  name={(i ? 'B ' : 'A ') + label}
                  count={n}
                  first={low}
                  last={high}
                  projection={i ? extension?.projection : pair.reference}
                  live={false}
                  active={focus}
                  pinned={pinned}
                  pose={pose}
                  setPose={setPose}
                  spin={spin && i === 0}
                  stop={() => setSpin(false)}
                  pause={true}
                  inspect={inspect}
                  hover={setHover}
                  description={i ? description : pair.describe}
                  reset={reset}
                />
              </div>
            ))}
          </div>
        ) : (
          <Viewport
            name={model.name}
            count={n}
            first={low}
            last={high}
            projection={extension?.projection}
            signal={comparison ? undefined : signal}
            live={live}
            active={focus}
            pinned={pinned}
            pose={pose}
            setPose={setPose}
            spin={spin}
            stop={() => setSpin(false)}
            pause={measured || paused}
            inspect={inspect}
            hover={setHover}
            description={description}
            reset={reset}
          />
        )}
        <div className="net-footer">
          {focus < 0 ? (
            <span className="orbit-guide">
              <Move3d size={14} /> Drag to orbit <span>· Shift-drag to pan · Click a ring to inspect</span>
            </span>
          ) : (
            <div className="inspection">
              {pinned >= 0 && (
                <IconButton title="Previous layer" disabled={focus === 0} onClick={() => inspect(focus - 1)}>
                  <ChevronLeft size={15} />
                </IconButton>
              )}
              <span className="layer-readout" role={pinned >= 0 ? 'status' : undefined}>
                <b>L{focus}</b> {status(focus)}
                {signal?.[focus] != null && focus !== n - 1 && (
                  <span className="net-strength">Signal {signal[focus].toFixed(3)}</span>
                )}
              </span>
              {pinned >= 0 && (
                <>
                  <IconButton
                    title="Next layer"
                    disabled={focus === n - 1}
                    onClick={() => inspect(focus + 1)}
                  >
                    <ChevronRight size={15} />
                  </IconButton>
                  <IconButton title="Clear inspected layer" onClick={() => inspect(-1)}>
                    <X size={14} />
                  </IconButton>
                </>
              )}
            </div>
          )}
          <span className="orbit-stats" title="Transformer blocks and hidden size per block">
            {extension?.isolated ? 'L' + (pinned < 0 ? low : pinned) + ' of ' + n : n + ' layers'} <b>·</b>{' '}
            width {model.width.toLocaleString('en')}
          </span>
        </div>
      </div>
      {extension?.below}
      <div className="range-panel">
        <div className="row between">
          <span className="row range-label">
            <Layers3 size={16} />
            {extension?.readOnly
              ? 'Decoder blocks'
              : (comparison?.source ?? (signal ? 'Layer signal' : 'Layer range'))}
            <span className="range-number">{displayRange(range)}</span>
          </span>
          <span className="muted small">
            {high - low + 1} of {n} layers
          </span>
        </div>
        <div
          title={
            extension?.readOnly
              ? 'Each mark represents one decoder block.'
              : 'Each mark represents one layer. The final block is reserved.'
          }
          style={{ gap: 'min(3px, ' + 31 / n + '%)' }}
          ref={track}
          className={'range-track' + (change ? ' editable' : '')}
          onPointerDown={(e) => {
            if (!change) {
              inspect(position(e.clientX))
              return
            }
            const value = position(e.clientX)
            const target = (e.target as HTMLElement).dataset.handle
            handle.current =
              target === 'min' || target === 'max'
                ? target
                : Math.abs(value - low) < Math.abs(value - high)
                  ? 'min'
                  : 'max'
            e.currentTarget.setPointerCapture(e.pointerId)
            if (!target) adjust(handle.current, value)
            setHover(value)
          }}
          onPointerMove={(e) => {
            const value = position(e.clientX)
            setHover(value)
            if (handle.current) adjust(handle.current, value)
          }}
          onPointerUp={(e) => {
            handle.current = null
            if (e.currentTarget.hasPointerCapture(e.pointerId))
              e.currentTarget.releasePointerCapture(e.pointerId)
          }}
          onPointerLeave={() => setHover(-1)}
          onPointerCancel={() => {
            handle.current = null
          }}
        >
          {Array.from({ length: n }, (_, i) => (
            <i
              key={i}
              style={{
                height: signal
                  ? Math.round(16 + (84 * Math.max(0, signal[i] || 0)) / maxSignal) + '%'
                  : '100%',
              }}
              className={(i >= low && i <= high ? 'chosen ' : '') + (focus === i ? 'bright' : '')}
            />
          ))}
          {change &&
            (['min', 'max'] as const).map((tag, i) => (
              <button
                key={tag}
                role="slider"
                data-handle={tag}
                aria-label={i ? 'Last layer' : 'First layer'}
                aria-valuemin={i ? low : 0}
                aria-valuemax={i ? n - 2 : high}
                aria-valuenow={range[i]}
                onKeyDown={(e) => {
                  if (!['ArrowLeft', 'ArrowRight', 'ArrowDown', 'ArrowUp', 'Home', 'End'].includes(e.key))
                    return
                  e.preventDefault()
                  adjust(
                    tag,
                    e.key === 'Home'
                      ? 0
                      : e.key === 'End'
                        ? n - 2
                        : range[i] + (['ArrowRight', 'ArrowUp'].includes(e.key) ? 1 : -1),
                  )
                }}
                className="thumb"
                style={{ left: (100 * (range[i] + i)) / n + '%' }}
              />
            ))}
        </div>
        {comparison && (
          <div className="network-comparison">
            <div className="compare-strip" aria-hidden="true" style={{ gap: 'min(3px, ' + 31 / n + '%)' }}>
              {Array.from({ length: n }, (_, i) => (
                <i
                  key={i}
                  className={
                    (comparison.layers.includes(i) ? 'present ' : '') + (i === focus ? 'focused' : '')
                  }
                />
              ))}
            </div>
            <div className="compare-key">
              <span>
                {comparison.label} · {comparison.layers[0]}–{comparison.layers[comparison.layers.length - 1]}
              </span>
              <span>
                {focus < 0
                  ? comparison.shared + ' shared'
                  : 'L' + focus + (comparison.layers.includes(focus) ? ' edited' : ' unchanged')}
              </span>
            </div>
          </div>
        )}
        {pose.kind === 'layers' ? (
          <>
            <div className="layer-prompt">
              {pinned >= 0 && strength(pinned) ? (
                <>
                  <b>L{pinned} strength</b>
                  <span className="pin-strength">{strength(pinned)}</span>
                </>
              ) : (
                <>
                  Inspect a layer <span>{extension?.readOnly ? 'Read-only' : 'Last block reserved'}</span>
                </>
              )}
            </div>
            <div
              className="layer-index"
              role="group"
              aria-label="All layers"
              style={{
                gridTemplateColumns: 'repeat(' + columns + ',minmax(0,1fr))',
                columnGap: columns === n ? 'min(3px, ' + 31 / n + '%)' : '4px',
              }}
            >
              {Array.from({ length: n }, (_, i) => (
                <button
                  type="button"
                  key={i}
                  tabIndex={i === cursor ? 0 : -1}
                  onKeyDown={(e) => {
                    if (e.ctrlKey || e.altKey || e.metaKey) return
                    const moves: Record<string, number> = {
                      ArrowRight: i + 1,
                      ArrowLeft: i - 1,
                      ArrowUp: i - columns,
                      ArrowDown: i + columns,
                      Home: 0,
                      End: n - 1,
                    }
                    if (!Object.hasOwn(moves, e.key)) return
                    e.preventDefault()
                    const which = clamp(moves[e.key], 0, n - 1)
                    inspect(which)
                    e.currentTarget.parentElement!.querySelectorAll('button')[which].focus()
                  }}
                  aria-pressed={pinned === i}
                  aria-label={'Inspect ' + description(i).toLowerCase()}
                  className={(i >= low && i <= high ? 'in-range ' : '') + (focus === i ? 'current' : '')}
                  title={description(i)}
                  onPointerEnter={(e) => {
                    if (e.pointerType === 'mouse') setHover(i)
                  }}
                  onPointerLeave={() => setHover(-1)}
                  onClick={() => inspect(pinned === i ? -1 : i)}
                >
                  {i}
                </button>
              ))}
            </div>
          </>
        ) : (
          <div className="row between ticks">
            {Array.from({ length: steps + 1 }, (_, i) => (
              <span key={i}>{Math.round((i / steps) * (n - 1))}</span>
            ))}
          </div>
        )}
      </div>
    </div>
  )
}
