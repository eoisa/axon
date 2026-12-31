import { useId, useLayoutEffect, useRef, useState, type ReactNode } from 'react'
import { clamp } from '../neural'
import { value } from './records'

type Point = [number, number]
type Props = {
  title: string
  cols: number
  rows: number
  selected: Point
  get: (x: number, y: number) => number | null | undefined
  choose: (x: number, y: number) => void
  describe: (x: number, y: number) => string
  horizontal: string
  vertical: string
  max?: number
  signed?: boolean
  children?: ReactNode
}

function shade(x: number, max: number, linear: boolean) {
  const m = Math.min(1, Math.abs(x) / Math.max(max, 1e-30))
  const t = linear ? m : Math.log1p(80 * m) / Math.log(81)
  const ends =
    x < 0
      ? [
          [28, 33, 48],
          [58, 105, 182],
          [154, 224, 255],
        ]
      : [
          [28, 33, 48],
          [202, 92, 55],
          [255, 227, 157],
        ]
  const low = t <= 0.55 ? 0 : 1,
    mix = low === 0 ? t / 0.55 : (t - 0.55) / 0.45
  return 'rgb(' + ends[low].map((v, i) => Math.round(v + (ends[low + 1][i] - v) * mix)).join(',') + ')'
}
export function Matrix({
  title,
  cols,
  rows,
  selected,
  get,
  choose,
  describe,
  horizontal,
  vertical,
  max,
  signed,
  children,
}: Props) {
  const ref = useRef<HTMLCanvasElement>(null)
  const [hover, point] = useState<Point>()
  const [scale, setScale] = useState<'linear' | 'log'>('log')
  const note = useId()
  const [x, y] = hover && hover[0] < cols && hover[1] < rows ? hover : selected
  const amount = get(x, y)
  let peak = max ?? 0
  if (max == null)
    for (let y = 0; y < rows; y++)
      for (let x = 0; x < cols; x++) peak = Math.max(peak, Math.abs(get(x, y) ?? 0))
  useLayoutEffect(() => {
    const el = ref.current
    if (!el || cols < 1 || rows < 1) return
    const ctx = el.getContext('2d')
    if (!ctx) return
    const render = () => {
      const dpr = Math.min(window.devicePixelRatio || 1, 2)
      const w = Math.max(cols, Math.round(el.clientWidth * dpr)),
        h = Math.max(rows, Math.round(el.clientHeight * dpr))
      if (el.width !== w) el.width = w
      if (el.height !== h) el.height = h
      const dx = w / cols,
        dy = h / rows
      ctx.fillStyle = '#0c0e14'
      ctx.fillRect(0, 0, w, h)
      const gapX = dx > 6 ? 1 : 0,
        gapY = dy > 6 ? 1 : 0
      for (let j = 0; j < rows; j++) {
        const t = Math.round(j * dy)
        for (let i = 0; i < cols; i++) {
          const v = get(i, j)
          if (v == null) continue
          const l = Math.round(i * dx)
          ctx.fillStyle = shade(v, peak, scale === 'linear')
          ctx.fillRect(l, t, Math.round((i + 1) * dx) - l - gapX, Math.round((j + 1) * dy) - t - gapY)
        }
      }
    }
    render()
    const observer = new ResizeObserver(render)
    observer.observe(el)
    return () => observer.disconnect()
  }, [get, cols, rows, peak, scale])
  function hit(e: React.PointerEvent<HTMLCanvasElement> | React.MouseEvent<HTMLCanvasElement>): Point {
    const r = e.currentTarget.getBoundingClientRect()
    return [
      clamp(Math.floor(((e.clientX - r.left) * cols) / r.width), 0, cols - 1),
      clamp(Math.floor(((e.clientY - r.top) * rows) / r.height), 0, rows - 1),
    ]
  }
  function cursor(col: number, row: number, faint = false) {
    if (row < 0 || row >= rows || col < 0 || col >= cols) return null
    return (
      <i
        className={faint ? 'matrix-cursor faint' : 'matrix-cursor'}
        style={{
          left: (col * 100) / cols + '%',
          top: (row * 100) / rows + '%',
          width: 100 / cols + '%',
          height: 100 / rows + '%',
        }}
      />
    )
  }
  return (
    <div className="matrix">
      <div className="lab-head">
        <h3>{title}</h3>
        <div className="signal-tools">
          {children}
          <select
            aria-label={title + ' color scale'}
            className="lab-mini"
            value={scale}
            onChange={(e) => setScale(e.target.value as typeof scale)}
          >
            <option value="log">Log</option>
            <option value="linear">Linear</option>
          </select>
        </div>
      </div>
      <div className="matrix-axis">
        <span>{vertical}</span>
        <span>{horizontal} →</span>
      </div>
      <div className="matrix-area" style={{ height: clamp(rows * 13, 165, 356) }}>
        <canvas
          ref={ref}
          role="img"
          aria-label={title + '. Use arrow keys to select a cell.'}
          aria-describedby={note}
          tabIndex={0}
          onPointerMove={(e) => {
            if (e.pointerType === 'mouse') point(hit(e))
          }}
          onPointerLeave={() => point(undefined)}
          onClick={(e) => {
            point(undefined)
            choose(...hit(e))
          }}
          onKeyDown={(e) => {
            let [a, b] = selected
            if (e.key === 'ArrowLeft') a--
            else if (e.key === 'ArrowRight') a++
            else if (e.key === 'ArrowUp') b--
            else if (e.key === 'ArrowDown') b++
            else if (e.key === 'Home') a = 0
            else if (e.key === 'End') a = cols - 1
            else return
            e.preventDefault()
            point(undefined)
            choose(clamp(a, 0, cols - 1), clamp(b, 0, rows - 1))
          }}
        />
        {cursor(...selected)}
        {hover && cursor(x, y, true)}
      </div>
      <div className="matrix-value" id={note}>
        <span>{describe(x, y)}</span>
        <code>{amount == null ? 'No reading' : value(amount, 6)}</code>
      </div>
      <div className="matrix-axis">
        <span>Blank · unavailable</span>
        <span>
          {signed ? value(-peak, 3) : 0}
          <i className={'signal-gradient' + (signed ? ' signed' : '')} />
          {value(peak, 3)}
        </span>
      </div>
    </div>
  )
}
