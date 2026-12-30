import { useEffect, useLayoutEffect, useRef, useState, type ReactNode } from 'react'
import { Check, Expand, Move3d, Pause, Play, Plus, RotateCcw, Shrink, Layers3 } from 'lucide-react'
import { displayRange, GB, type Model, type Range } from './data'
import { IconButton, ModelIcon, Drop } from './common'
import { animate, paint } from './neural'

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
        </small>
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
              disabled={!m.ready}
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

type Props = {
  model: Model
  range: Range
  change?: (r: Range) => void
  signal?: number[]
  live?: boolean
  children: ReactNode
}
export function Explorer({ model, range, change, signal, live = false, children }: Props) {
  const [low, high] = range,
    n = model.layers
  const main = useRef<HTMLCanvasElement>(null),
    motion = useRef<HTMLCanvasElement>(null)
  const projected = useRef<number[]>([])
  const [focus, setFocus] = useState(-1),
    [expanded, setExpanded] = useState(false)
  const [paused, setPaused] = useState(() => matchMedia('(prefers-reduced-motion: reduce)').matches)
  const [angle, angleSet] = useState(0.27),
    [tilt, tiltSet] = useState(-0.11)
  const [dims, setDims] = useState({ w: 0, h: 0 })
  const drag = useRef<{ x: number; y: number; angle: number; tilt: number } | null>(null)
  const track = useRef<HTMLDivElement>(null),
    handle = useRef<'min' | 'max' | null>(null)
  const container = useRef<HTMLDivElement>(null)
  useLayoutEffect(() => {
    const observer = new ResizeObserver(([entry]) =>
      setDims({ w: entry.contentRect.width, h: entry.contentRect.height }),
    )
    observer.observe(main.current!)
    return () => observer.disconnect()
  }, [])
  useEffect(() => {
    if (!expanded) return
    function key(e: KeyboardEvent) {
      if (e.key === 'Escape') setExpanded(false)
    }
    window.addEventListener('keydown', key)
    const previous = document.body.style.overflow
    document.body.style.overflow = 'hidden'
    return () => {
      window.removeEventListener('keydown', key)
      document.body.style.overflow = previous
    }
  }, [expanded])
  useLayoutEffect(() => {
    const { w, h } = dims
    if (!w || !h) return
    const ratio = Math.min(2, window.devicePixelRatio || 1)
    function prep(canvas: HTMLCanvasElement) {
      canvas.width = Math.round(w * ratio)
      canvas.height = Math.round(h * ratio)
      const ctx = canvas.getContext('2d')!
      ctx.scale(ratio, ratio)
      return ctx
    }
    const ctx = prep(main.current!),
      anim = prep(motion.current!)
    const snapshot = paint(ctx, w, h, { layers: n, low, high, focus, angle, tilt, signal, live })
    projected.current = snapshot.projected
    if (paused) return
    let frame = 0,
      last = 0
    function loop(t: number) {
      if (t - last > 40 && !document.hidden) {
        animate(anim, w, h, t * (live ? 2.1 : 1), snapshot.pulses)
        last = t
      }
      frame = requestAnimationFrame(loop)
    }
    frame = requestAnimationFrame(loop)
    return () => cancelAnimationFrame(frame)
  }, [dims, n, low, high, focus, angle, tilt, paused, signal, live])
  const nearest = (x: number) => {
    const a = projected.current
    if (!a.length || x < a[0] - 18 || x > a[a.length - 1] + 18) return -1
    return Math.max(0, Math.min(n - 1, Math.round(((x - a[0]) / (a[n - 1] - a[0])) * (n - 1))))
  }
  const position = (clientX: number) => {
    const box = track.current!.getBoundingClientRect()
    return Math.max(0, Math.min(n - 2, Math.floor(((clientX - box.left) / box.width) * n)))
  }
  function adjust(which: 'min' | 'max', value: number) {
    const val = Math.max(0, Math.min(n - 2, value))
    change?.(which === 'min' ? [Math.min(val, high), high] : [low, Math.max(val, low)])
  }
  const reset = () => {
    angleSet(0.27)
    tiltSet(-0.11)
    setFocus(-1)
  }
  const steps = Math.min(6, Math.floor(n / 3))
  const maxSignal = signal ? Math.max(0.000001, ...signal) : 1
  return (
    <div ref={container} className={'panel explorer' + (expanded ? ' expanded' : '')}>
      <div className="exp-top">
        {children}
        <div className="row view-tools">
          <IconButton
            title={paused ? 'Play signal animation' : 'Pause signal animation'}
            onClick={() => setPaused(!paused)}
          >
            {paused ? <Play size={16} /> : <Pause size={16} />}
          </IconButton>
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
      <div
        className="network"
        onPointerDown={(e) => {
          drag.current = { x: e.clientX, y: e.clientY, angle, tilt }
          e.currentTarget.setPointerCapture(e.pointerId)
          setFocus(-1)
        }}
        onPointerMove={(e) => {
          const d = drag.current
          if (!d) {
            setFocus(nearest(e.clientX - e.currentTarget.getBoundingClientRect().left))
            return
          }
          angleSet(Math.max(-0.8, Math.min(0.95, d.angle + (e.clientX - d.x) / 220)))
          tiltSet(Math.max(-0.46, Math.min(0.46, d.tilt + (e.clientY - d.y) / 210)))
        }}
        onPointerUp={(e) => {
          drag.current = null
          e.currentTarget.releasePointerCapture(e.pointerId)
        }}
        onPointerLeave={() => setFocus(-1)}
        onPointerCancel={() => {
          drag.current = null
          setFocus(-1)
        }}
        onDoubleClick={reset}
      >
        <canvas
          ref={main}
          role="img"
          aria-label={
            model.name + ', schematic of ' + n + ' layers. Selected layers ' + low + ' through ' + high + '.'
          }
        />
        <canvas ref={motion} aria-hidden="true" />
        <span className="view-hint">
          <Move3d size={14} /> Drag to rotate
        </span>
        <span className="view-label">
          {model.layers} layers <b>·</b> {model.width.toLocaleString('en')} hidden
        </span>
        {focus >= 0 && (
          <div
            className="layer-float"
            style={{ left: Math.max(58, Math.min(dims.w - 58, projected.current[focus])) }}
          >
            L{focus} ·{' '}
            {focus === n - 1
              ? 'Reserved'
              : signal?.[focus] !== undefined
                ? 'Signal ' + signal[focus].toFixed(3)
                : focus >= low && focus <= high
                  ? 'Selected'
                  : 'Outside'}
          </div>
        )}
      </div>
      <div className="range-panel">
        <div className="row between">
          <span className="row range-label">
            <Layers3 size={16} />
            {signal ? 'Layer signal' : 'Layer range'}
            <span className="range-number">{displayRange(range)}</span>
          </span>
          <span className="muted small">
            {high - low + 1} of {n} layers
          </span>
        </div>
        <div
          ref={track}
          className={'range-track' + (change ? ' editable' : '')}
          onPointerDown={(e) => {
            if (!change) return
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
          }}
          onPointerMove={(e) => {
            const value = position(e.clientX)
            setFocus(value)
            if (handle.current) adjust(handle.current, value)
          }}
          onPointerUp={(e) => {
            handle.current = null
            e.currentTarget.releasePointerCapture(e.pointerId)
          }}
          onPointerLeave={() => setFocus(-1)}
          onPointerCancel={() => {
            handle.current = null
          }}
        >
          {Array.from({ length: n }, (_, i) => (
            <i
              key={i}
              style={{ height: signal ? Math.round(16 + (84 * (signal[i] || 0)) / maxSignal) + '%' : '100%' }}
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
        <div className="row between ticks">
          {Array.from({ length: steps + 1 }, (_, i) => (
            <span key={i}>{Math.round((i / steps) * (n - 1))}</span>
          ))}
        </div>
      </div>
    </div>
  )
}
