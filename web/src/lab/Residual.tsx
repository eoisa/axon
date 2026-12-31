import { useLayoutEffect, useRef, useState } from 'react'
import { Crosshair, Grid3X3 } from 'lucide-react'
import { clamp } from '../neural'
import { type Capture } from './capture'
import { match, number, value, type Network } from './records'

type Props = {
  capture: Capture
  view: Network
  stream: number
  inspect: (i: number) => void
}

// One cell per coordinate. Row wrapping is simply a way to fit a 1D vector.
export function Residual({ capture: c, view, stream, inspect }: Props) {
  const { current, at, trace: s, reference } = c
  const { width } = view
  const focus = s.prompt?.focus_layer
  const canvas = useRef<HTMLCanvasElement>(null)
  const [picked, pick] = useState<number>()
  const [hover, hoverAt] = useState<number>()
  const channel = picked != null && Number.isInteger(picked) ? picked : (s.prompt?.coordinate ?? 0)
  const cell = focus != null ? current?.cells[focus] : null
  const peak = cell?.[4 * stream + 2] ?? 0
  const peakIndex = cell?.[4 * stream + 3]
  const start = stream * width
  const vector = current?.vector
  const cols = Math.min(width, Math.max(1, 2 ** Math.ceil(Math.log2(Math.sqrt(2 * width)))))
  const rows = Math.ceil(width / cols)
  useLayoutEffect(() => {
    const el = canvas.current
    if (!el || !vector) return
    function paint(box: HTMLCanvasElement, v: Float32Array) {
      const ctx = box.getContext('2d')
      if (!ctx) return
      const ratio = Math.min(2, window.devicePixelRatio || 1)
      const w = Math.max(cols, Math.round(box.clientWidth * ratio))
      const h = Math.max(rows, Math.round(box.clientHeight * ratio))
      if (box.width !== w) box.width = w
      if (box.height !== h) box.height = h
      ctx.globalAlpha = 1
      ctx.fillStyle = '#0c0e15'
      ctx.fillRect(0, 0, w, h)
      const dx = w / cols,
        dy = h / rows
      const scale = Math.max(1e-30, Math.abs(peak))
      for (let i = 0; i < width; i++) {
        const a = v[start + i]
        const x = i % cols,
          y = Math.floor(i / cols)
        const left = Math.round(dx * x),
          top = Math.round(dy * y)
        ctx.fillStyle = a === 0 ? '#687086' : a > 0 ? '#ff9e67' : '#75b4ff'
        ctx.globalAlpha = 0.1 + 0.9 * Math.sqrt(Math.min(1, Math.abs(a) / scale))
        ctx.fillRect(
          left,
          top,
          Math.max(1, Math.round(dx * (x + 1)) - left - (dx > 4 ? 1 : 0)),
          Math.max(1, Math.round(dy * (y + 1)) - top - (dy > 4 ? 1 : 0)),
        )
      }
      function highlight(i: number, color: string) {
        if (!ctx) return
        const l = (i % cols) * dx,
          t = Math.floor(i / cols) * dy
        ctx.globalAlpha = 1
        ctx.strokeStyle = color
        ctx.lineWidth = ratio * 1.6
        ctx.strokeRect(l, t, dx, dy)
      }
      if (hover != null) highlight(hover, '#ffffff8c')
      highlight(channel, '#fff')
    }
    const observer = new ResizeObserver(() => paint(el, vector))
    observer.observe(el)
    paint(el, vector)
    return () => observer.disconnect()
  }, [rows, cols, start, width, vector, channel, hover, peak])
  if (focus == null) return null
  const coord = hover ?? channel
  const here = vector?.[start + coord]
  const prior =
    reference &&
    reference.prompt?.focus_layer === focus &&
    s.end?.verification?.status !== 'different' &&
    match(s, reference) > at
      ? reference.positions[at].vector?.[start + coord]
      : undefined
  const series = s.positions.map((p) => p.vector?.[start + channel])
  const high = Math.max(1e-20, ...series.map((v) => Math.abs(v ?? 0)))
  const locate = (x: number, y: number) => {
    const box = canvas.current!.getBoundingClientRect()
    const i = clamp(Math.floor(((x - box.left) * cols) / box.width), 0, cols - 1)
    const j = clamp(Math.floor(((y - box.top) * rows) / box.height), 0, rows - 1)
    const id = j * cols + i
    return id < width ? id : undefined
  }
  return (
    <section className="lab-residual">
      <div className="lab-head">
        <h3>
          <Grid3X3 size={15} />
          Full residual
          <button type="button" className="link" onClick={() => inspect(focus)}>
            Layer {focus}
            <Crosshair size={13} />
          </button>
        </h3>
        <small>
          {number(width)} values · stream {stream + 1} · input {at + 1}
        </small>
      </div>
      {vector ? (
        <>
          <canvas
            ref={canvas}
            style={{ height: clamp(rows * 7, 110, 285) }}
            role="img"
            aria-label={
              'Output vector with ' +
              width +
              ' coordinates. Use the channel number below to inspect each value.'
            }
            onPointerLeave={() => hoverAt(undefined)}
            onPointerMove={(e) => hoverAt(locate(e.clientX, e.clientY))}
            onClick={(e) => {
              const i = locate(e.clientX, e.clientY)
              if (i != null) pick(i)
              hoverAt(undefined)
            }}
          />
          <div className="lab-head">
            <label>
              Channel
              <input
                aria-label="Residual channel"
                type="number"
                min={0}
                max={width - 1}
                value={picked != null && Number.isNaN(picked) ? '' : channel}
                onChange={(e) => {
                  const v = e.target.valueAsNumber
                  if (Number.isInteger(v) && v >= 0 && v < width) pick(v)
                  else if (!e.target.value) pick(NaN)
                }}
                onBlur={() => {
                  if (Number.isNaN(picked)) pick(undefined)
                }}
              />
            </label>
            <code className="lab-scalar">
              x[{coord}] = {String(here)}
            </code>
            {peakIndex != null && (
              <button type="button" className="link" onClick={() => pick(peakIndex)}>
                Peak · {peakIndex}
              </button>
            )}
          </div>
          {prior != null && here != null && (
            <div className="lab-delta">
              Change vs pinned at x[{coord}] <b>{value(here - prior, 8)}</b>
            </div>
          )}
        </>
      ) : (
        <small>No vector at this position. Choose an input where the block returned a value.</small>
      )}
      <div
        className="lab-series"
        role="img"
        aria-label={
          'Signed values of channel ' +
          channel +
          ' across input positions. Use the timeline to move between inputs.'
        }
        onClick={(e) => {
          const box = e.currentTarget.getBoundingClientRect()
          c.seek(
            clamp(Math.floor(((e.clientX - box.left) * series.length) / box.width), 0, series.length - 1),
          )
        }}
      >
        <svg viewBox="0 0 1000 80" preserveAspectRatio="none" aria-hidden="true">
          <path d="M0 40H1000" stroke="#424858" />
          {series.map((v, i) => {
            const dx = 1000 / series.length
            const h = (37 * (v ?? 0)) / high
            return v == null ? null : (
              <rect
                key={i}
                x={(i + 0.05) * dx}
                width={dx * 0.9}
                y={40 - Math.max(0, h)}
                height={Math.max(1, Math.abs(h))}
                fill={v < 0 ? '#84b4ff' : '#ffaf72'}
                opacity={at === i ? 1 : 0.76}
              />
            )
          })}
          <rect
            x={(at * 1000) / series.length}
            y={1}
            width={1000 / series.length}
            height="78"
            fill="none"
            stroke="#fff"
            vectorEffect="non-scaling-stroke"
          />
        </svg>
      </div>
      <div className="lab-head">
        <small>Channel {channel} across inputs</small>
        <small>±{value(high, 6)}</small>
      </div>
      <small>
        Each cell is one coordinate, in order from left to right. Blue is negative and orange is positive.
        Brightness follows the square root of magnitude relative to this vector’s peak. Select a cell to
        follow it across inputs.
      </small>
    </section>
  )
}
