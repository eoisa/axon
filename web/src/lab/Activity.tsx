import { useLayoutEffect, useRef, useState } from 'react'
import { ArrowDown, ArrowRight, ChartNoAxesColumn, Scan } from 'lucide-react'
import { clamp } from '../neural'
import { Residual } from './Residual'
import { LayerPicker } from './Architecture'
import { type Capture } from './capture'
import { level, type Metric } from './geometry'
import { match, mixerNames, number, routes, value, type Network, type Differences } from './records'

type Props = {
  capture: Capture
  view: Network
  layer: number
  inspect: (i: number) => void
  metric: Metric
  changes?: Differences
  stream: number
  setMetric: (m: Metric) => void
  setStream: (i: number) => void
  openGraph: () => void
}
export function Activity(props: Props) {
  const { capture: c, view, layer, inspect, metric, stream, setMetric, setStream, openGraph } = props
  const { trace: s, at, current } = c
  const canvas = useRef<HTMLCanvasElement>(null)
  const [hover, hoverAt] = useState<[number, number]>()
  const [scale, scaleTo] = useState<'log' | 'linear' | 'layer'>('log')
  const rows = view.depth,
    cols = s.positions.length
  const changes = props.changes
  const max = metric === 'delta' ? (changes?.peak ?? 0) : metric === 'rms' ? s.peak : s.peakFeature
  const channel = stream * 4 + (metric === 'feature' ? 1 : 0)
  const prefix = s.prompt?.tokens.length || 0
  useLayoutEffect(() => {
    const el = canvas.current
    if (!el || !cols) return
    function paint(box: HTMLCanvasElement) {
      const ctx = box.getContext('2d')
      if (!ctx) return
      const ratio = Math.min(2, window.devicePixelRatio || 1)
      const w = Math.round(box.clientWidth * ratio),
        h = Math.round(box.clientHeight * ratio)
      if (!w || !h) return
      if (box.width !== w) box.width = w
      if (box.height !== h) box.height = h
      ctx.globalAlpha = 1
      ctx.fillStyle = '#0c0e15'
      ctx.fillRect(0, 0, w, h)
      const dx = w / cols,
        dy = h / rows
      const maxima = Array.from({ length: rows }, (_, i) =>
        scale === 'layer'
          ? Math.max(
              1e-20,
              ...s.positions.map((p, k) =>
                Math.abs((metric === 'delta' ? changes?.values[k]?.[i] : p.cells[i]?.[channel]) ?? 0),
              ),
            )
          : Math.max(1e-20, max),
      )
      for (let j = 0; j < cols; j++) {
        const x = Math.round(j * dx),
          end = Math.round((j + 1) * dx)
        const cells = s.positions[j].cells
        for (let i = 0; i < rows; i++) {
          const cell = cells[i],
            y = Math.round(i * dy)
          const v = metric === 'delta' ? changes?.values[j]?.[i] : cell?.[channel]
          if (v == null) continue
          const a = scale === 'log' ? level(metric, v, max).amount : Math.abs(v) / maxima[i]
          ctx.fillStyle =
            metric !== 'rms'
              ? v === 0
                ? '#aaaec4'
                : v < 0
                  ? '#84b4ff'
                  : '#ffaf72'
              : 'rgb(' +
                Math.round(98 + 157 * Math.min(a * 1.65, 1)) +
                ',' +
                Math.round(86 + 116 * a * a) +
                ',' +
                Math.round(170 - 80 * Math.sin(Math.PI * a)) +
                ')'
          ctx.globalAlpha = 0.26 + a * 0.74
          ctx.fillRect(
            x,
            y,
            Math.max(1, end - x - (dx > 7 ? 1 : 0)),
            Math.max(1, Math.round((i + 1) * dy) - y - (dy > 6 ? 1 : 0)),
          )
        }
      }
      ctx.globalAlpha = 1
      if (prefix < cols) {
        ctx.fillStyle = '#bba9ff'
        ctx.fillRect(Math.round(prefix * dx) - ratio / 2, 0, ratio, h)
      }
      const outline = (j: number, i: number, color: string) => {
        ctx.lineWidth = ratio
        ctx.strokeStyle = color
        ctx.strokeRect(0.5 * ratio, i * dy + 0.5 * ratio, w - ratio, Math.max(1, dy - ratio))
        ctx.strokeRect(j * dx + 0.5 * ratio, 0.5 * ratio, Math.max(1, dx - ratio), h - ratio)
      }
      if (hover) outline(...hover, '#ffffff50')
      outline(at, layer, '#fff6de')
    }
    const observer = new ResizeObserver(() => paint(el))
    observer.observe(el)
    paint(el)
    return () => observer.disconnect()
  }, [s.positions, cols, rows, channel, at, layer, metric, max, prefix, hover, scale, changes])
  if (!s.prompt || !current) return null
  const [col, row] = hover || [at, layer]
  const point = metric === 'delta' ? changes?.values[col]?.[row] : s.positions[col]?.cells[row]?.[channel]
  const cell = current.cells[layer],
    j = stream * 4
  const b = view.layers[layer],
    streams = view.config.streams
  const k = view.config.top_k || 0
  const selected = routes(cell, k, streams)
  const reference =
    c.reference && s.end?.verification?.status !== 'different' && match(s, c.reference) > at
      ? c.reference.positions[at].cells[layer]
      : undefined
  const delta = cell && reference ? cell[j] - reference[j] : null
  const route = selected.length > 0 && view.config.experts
  const position = (clientX: number, clientY: number): [number, number] => {
    const rect = canvas.current!.getBoundingClientRect()
    return [
      clamp(Math.floor(((clientX - rect.left) * cols) / rect.width), 0, cols - 1),
      clamp(Math.floor(((clientY - rect.top) * rows) / rect.height), 0, rows - 1),
    ]
  }
  return (
    <div className="lab-activity">
      <section>
        <div className="lab-head">
          <h3>
            <ChartNoAxesColumn size={17} />
            Block activity
          </h3>
          <div className="lab-mode">
            <button type="button" aria-pressed={metric === 'rms'} onClick={() => setMetric('rms')}>
              RMS
            </button>
            <button type="button" aria-pressed={metric === 'feature'} onClick={() => setMetric('feature')}>
              Coordinate {s.prompt.coordinate}
            </button>
            {changes && (
              <button type="button" aria-pressed={metric === 'delta'} onClick={() => setMetric('delta')}>
                Δ RMS
              </button>
            )}
          </div>
        </div>
        <div className="lab-chart" style={{ height: clamp(rows * 6 + 30, 198, 390) }}>
          <div className="lab-y">
            <span>0</span>
            <ArrowDown size={12} />
            <span>{rows - 1}</span>
          </div>
          <canvas
            aria-label="Measured block outputs. Use the layer and trace position controls for keyboard access."
            ref={canvas}
            onPointerMove={(e) => {
              const p = position(e.clientX, e.clientY)
              if (e.pointerType === 'mouse') hoverAt(p)
              if (e.currentTarget.hasPointerCapture(e.pointerId)) {
                c.seek(p[0])
                inspect(p[1])
              }
            }}
            onPointerLeave={() => hoverAt(undefined)}
            onPointerDown={(e) => {
              if (e.button !== 0) return
              e.currentTarget.setPointerCapture(e.pointerId)
              const p = position(e.clientX, e.clientY)
              c.seek(p[0])
              inspect(p[1])
            }}
            onPointerUp={(e) => {
              e.currentTarget.releasePointerCapture(e.pointerId)
              hoverAt(undefined)
            }}
          />
        </div>
        <div className="lab-axis">
          <span>{prefix} prompt</span>
          <span>
            Token position <ArrowRight size={12} />
          </span>
          <span>{cols - prefix} decode</span>
        </div>
        <div className="lab-map-caption">
          <span>
            L{row} · input {col + 1} · <b>{point != null ? value(point, 6) : 'No reading'}</b>
          </span>
          <span>
            {metric === 'rms' ? '0' : scale === 'layer' ? '−max' : '−' + value(max, 3)}
            <i className={metric} />
            {scale === 'layer' ? 'max' : value(max, 3)}
          </span>
          <select
            className="lab-mini"
            aria-label="Activity color scale"
            value={scale}
            onChange={(e) => scaleTo(e.target.value as typeof scale)}
          >
            <option value="log">Log</option>
            <option value="linear">Linear</option>
            <option value="layer">Per layer</option>
          </select>
        </div>
        <small>
          Rows are decoder layers. Each column is one input position
          {s.prompt.input_format === 'raw' ? '.' : ', including the chat template.'}
          {metric === 'rms'
            ? ' RMS measures the scale of the block output.'
            : metric === 'delta'
              ? ' Values show current RMS minus pinned RMS. Blue means lower and orange means higher. Positions after the inputs diverge stay blank.'
              : ' The coordinate is a signed value in the output vector.'}{' '}
          {scale === 'layer'
            ? 'Each row is scaled to its own peak.'
            : scale === 'log'
              ? 'A logarithmic scale shows small and large signals together.'
              : 'A linear scale spans all streams and positions.'}{' '}
          Blank cells have no reading.
        </small>
        {s.prompt.focus_layer != null ? (
          <Residual capture={c} {...{ view, stream, inspect }} />
        ) : !c.offline && !c.busy ? (
          <button
            className="link"
            type="button"
            onClick={() => c.edit({ focus_layer: c.settings.focus_layer === layer ? null : layer })}
          >
            {c.settings.focus_layer === layer
              ? 'Full residual armed for L' + layer + ' · Undo'
              : 'Capture every channel of L' + layer + ' on the next trace'}
          </button>
        ) : null}
        {s.end && (
          <div className="lab-coverage">
            <span>
              <b>{number(s.end.measured)}</b> measured
            </span>
            <span>
              <b>{number(s.end.missing)}</b> missing
            </span>
            {s.end.routed > 0 && (
              <span>
                <b>{number(s.end.routed)}</b> routed
              </span>
            )}
            <span>
              <b>{number(s.end.predictions)}</b> {s.end.predictions === 1 ? 'prediction' : 'predictions'}
            </span>
            <span>
              <b>{(s.end.elapsed_ms / 1000).toFixed(2)}s</b> trace
            </span>
          </div>
        )}
      </section>
      <section>
        <div className="lab-head">
          <h3>
            <Scan size={16} />
            Observation
          </h3>
          <LayerPicker {...{ view, layer, inspect }} />
        </div>
        <div className="lab-head">
          <small>
            {mixerNames[b.mixer]} · input {at + 1}
          </small>
          {streams > 1 && (
            <select
              className="lab-mini"
              aria-label="Residual stream"
              value={stream}
              onChange={(e) => setStream(+e.target.value)}
            >
              {Array.from({ length: streams }, (_, i) => (
                <option key={i} value={i}>
                  Stream {i + 1}
                </option>
              ))}
            </select>
          )}
        </div>
        {cell ? (
          <>
            <div className="lab-pairs">
              <div>
                <small>Output RMS</small>
                <strong>{value(cell[j], 6)}</strong>
              </div>
              <div>
                <small>Coordinate {s.prompt.coordinate}</small>
                <strong>{value(cell[j + 1], 6)}</strong>
              </div>
              <div>
                <small>Largest magnitude</small>
                <strong>{value(cell[j + 2], 6)}</strong>
              </div>
              <div>
                <small>At coordinate</small>
                <strong>{cell[j + 3]}</strong>
              </div>
            </div>
            {delta != null && (
              <div className="lab-delta">
                RMS change vs pinned{' '}
                <b>
                  {delta > 0 ? '+' : ''}
                  {value(delta, 6)}
                </b>
              </div>
            )}
            {streams > 1 && (
              <div className="lab-streams">
                {Array.from({ length: streams }, (_, i) => (
                  <button type="button" key={i} aria-pressed={i === stream} onClick={() => setStream(i)}>
                    <span>S{i + 1}</span>
                    <i style={{ width: 100 * level('rms', cell[4 * i], s.peak).amount + '%' }} />
                    <code>{value(cell[4 * i])}</code>
                  </button>
                ))}
              </div>
            )}
            {route ? (
              <div className="lab-routes">
                <div className="lab-head">
                  <h3>Selected experts</h3>
                  <small>
                    {selected.length} of {number(route)}
                  </small>
                </div>
                {route <= 1024 && (
                  <div
                    className="lab-slots"
                    aria-hidden="true"
                    style={{ gridTemplateColumns: 'repeat(' + Math.min(route, 32) + ', 1fr)' }}
                  >
                    {Array.from({ length: route }, (_, id) => {
                      const weight = selected.find((v) => v.id === id)?.weight
                      return (
                        <i
                          key={id}
                          title={
                            'Expert ' + id + (weight != null ? ' · ' + value(weight) : ' · not selected')
                          }
                          style={
                            weight == null
                              ? undefined
                              : { backgroundColor: '#ff9c6a', opacity: 0.48 + Math.sqrt(weight) * 0.52 }
                          }
                        />
                      )
                    })}
                  </div>
                )}
                <div className="lab-routing">
                  {selected.map(({ id, weight }) => (
                    <span key={id} title={'Router weight ' + weight}>
                      <b>E{id}</b>
                      {(weight * 100).toFixed(2)}%
                    </span>
                  ))}
                </div>
                <small>
                  {view.format === 'GGUF' ? 'Normalized routing weights' : 'Scores from the router'} for this
                  layer only. Shared experts are separate.
                </small>
              </div>
            ) : (
              <small>
                {b.ffn === 'experts'
                  ? 'No supported routing weights were exposed here.'
                  : 'These values describe an output vector. They do not measure how much a feature caused a prediction.'}
              </small>
            )}
          </>
        ) : (
          <p className="lab-hint">
            No block output was measured here. Some runtimes skip earlier prompt positions after they have
            contributed to the context. Try the last prompt position.
          </p>
        )}
        {current.pass.graph != null && (
          <button type="button" className="link" onClick={openGraph}>
            Inspect this computation <ArrowRight size={14} />
          </button>
        )}
      </section>
    </div>
  )
}
