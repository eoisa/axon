import {
  useId,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  type Dispatch,
  type SetStateAction,
  type PointerEvent,
} from 'react'
import {
  clamp,
  frameFor,
  network,
  orbit,
  outlines,
  pick,
  zoomAt,
  type Camera,
  type Projection,
  type Screen,
} from './neural'
import { software, webgl, type Renderer } from './render'

type Props = {
  name: string
  count: number
  signal?: number[]
  projection?: Projection
  live: boolean
  first: number
  last: number
  active: number
  pinned: number
  spin: boolean
  stop: () => void
  pause: boolean
  pose: Camera
  setPose: Dispatch<SetStateAction<Camera>>
  inspect: (index: number) => void
  hover: (index: number) => void
  description: (i: number) => string
  reset: () => void
}
type Pointer = { x: number; y: number; originX: number; originY: number; pan: boolean; moved: boolean }

function measure(a: Pointer, b: Pointer) {
  return { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2, distance: Math.max(3, Math.hypot(a.x - b.x, a.y - b.y)) }
}
function pan(c: Camera, x: number, y: number): Camera {
  return { ...c, pan: [c.pan[0] + x, c.pan[1] + y] }
}

export function Viewport({
  name,
  count,
  signal,
  projection,
  live,
  first,
  last,
  active,
  pinned,
  pause,
  spin,
  stop,
  pose,
  setPose,
  inspect,
  hover,
  description,
  reset,
}: Props) {
  const box = useRef<HTMLDivElement>(null)
  const primary = useRef<HTMLCanvasElement>(null)
  const alternate = useRef<HTMLCanvasElement>(null)
  const overlay = useRef<HTMLCanvasElement>(null)
  const renderer = useRef<Renderer | null>(null)
  const pointers = useRef(new Map<number, Pointer>())
  const elapsed = useRef(0)
  const [lost, setLost] = useState(false)
  const [screen, setScreen] = useState<Screen>({ w: 0, h: 0, ratio: 1 })
  const [visible, setVisible] = useState(true)
  const serialized = signal?.join(',')
  const source = projection?.scene
  const scene = useMemo(
    () => source ?? network(count, serialized?.split(',').map(Number)),
    [count, serialized, source],
  )
  const frame = useMemo(() => frameFor(pose, screen, scene), [pose, screen, scene])
  const targets = useMemo(() => outlines(scene, frame), [scene, frame])
  const instructions = useId()
  const lastPin = useRef(-1)
  useLayoutEffect(() => {
    if (lastPin.current === pinned || !screen.w || !screen.h) return
    lastPin.current = pinned
    if (pinned < 0) return
    const { x, y } = targets[pinned].center
    if (x < 12 || x > screen.w - 12 || y < 12 || y > screen.h - 12)
      setPose((c) => pan(c, 0.5 - x / screen.w, 0.5 - y / screen.h))
  }, [pinned, screen, targets, setPose])

  useLayoutEffect(() => {
    const el = box.current!
    const onSize = () => {
      const w = el.clientWidth,
        h = el.clientHeight
      const ratio = Math.max(
        0.75,
        Math.min(2, window.devicePixelRatio || 1, Math.sqrt(4_000_000 / Math.max(1, w * h))),
      )
      setScreen((old) => (old.w === w && old.h === h && old.ratio === ratio ? old : { w, h, ratio }))
    }
    const size = new ResizeObserver(onSize)
    size.observe(el)
    onSize()
    const seen = new IntersectionObserver(([entry]) => setVisible(entry.isIntersecting))
    seen.observe(el)
    const onLost = (e: Event) => {
      e.preventDefault()
      setLost(true)
    }
    const onBack = () => setLost(false)
    const canvas = primary.current!
    canvas.addEventListener('webglcontextlost', onLost)
    canvas.addEventListener('webglcontextrestored', onBack)
    window.addEventListener('resize', onSize)
    const wheel = (e: WheelEvent) => {
      if (!e.deltaY || e.metaKey) return
      e.preventDefault()
      const r = el.getBoundingClientRect()
      const steps = clamp(e.deltaY * (e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? r.height : 1), -360, 360)
      setPose((c) =>
        zoomAt(
          c,
          Math.exp(-steps * (e.ctrlKey ? 0.009 : 0.0018)),
          (e.clientX - r.left) / r.width - 0.5,
          (e.clientY - r.top) / r.height - 0.5,
        ),
      )
    }
    el.addEventListener('wheel', wheel, { passive: false })
    return () => {
      size.disconnect()
      seen.disconnect()
      canvas.removeEventListener('webglcontextlost', onLost)
      canvas.removeEventListener('webglcontextrestored', onBack)
      window.removeEventListener('resize', onSize)
      el.removeEventListener('wheel', wheel)
    }
  }, [setPose])

  useLayoutEffect(() => {
    let gpu: Renderer | undefined
    const front = primary.current!,
      back = alternate.current!
    if (!lost) {
      try {
        const gl = front.getContext('webgl2', {
          alpha: true,
          antialias: true,
          depth: true,
          powerPreference: 'low-power',
        })
        if (gl && !gl.isContextLost()) gpu = webgl(gl, scene)
      } catch {
        // A browser can expose WebGL but disable the shader compiler.
      }
    }
    front.hidden = !gpu
    back.hidden = !!gpu
    renderer.current = gpu ?? software(back.getContext('2d')!, scene)
    box.current!.dataset.renderer = gpu ? 'webgl2' : 'software'
    return () => {
      renderer.current?.dispose()
      renderer.current = null
    }
  }, [scene, lost])

  useLayoutEffect(() => {
    if (!frame.w || !frame.h || !renderer.current) return
    const canvas = primary.current!.hidden ? alternate.current! : primary.current!
    const w = Math.round(frame.w * frame.ratio),
      h = Math.round(frame.h * frame.ratio)
    if (canvas.width !== w) canvas.width = w
    if (canvas.height !== h) canvas.height = h
    const view = renderer.current
    const settings = { first, last, active, live }
    view.draw(frame, settings, pause ? -1 : elapsed.current)
    if ((pause && !spin) || !visible) return
    let previous = performance.now(),
      raf = 0
    function animate(now: number) {
      if (now - previous >= (spin ? 20 : 40) && !document.hidden) {
        const dt = Math.min(0.12, (now - previous) / 1000)
        if (!pause) elapsed.current += dt * (live ? 2.1 : 1)
        previous = now
        if (spin) setPose((c) => orbit(c, (dt * Math.PI) / 12, 0))
        else view.draw(frame, settings, elapsed.current)
      }
      raf = requestAnimationFrame(animate)
    }
    raf = requestAnimationFrame(animate)
    return () => cancelAnimationFrame(raf)
  }, [frame, first, last, active, live, scene, lost, pause, visible, spin, setPose])

  useLayoutEffect(() => {
    const canvas = overlay.current
    if (!canvas || !projection || !visible || !frame.w || !frame.h) return
    const ctx = canvas.getContext('2d')
    if (!ctx) return
    const w = Math.round(frame.w * frame.ratio),
      h = Math.round(frame.h * frame.ratio)
    if (canvas.width !== w) canvas.width = w
    if (canvas.height !== h) canvas.height = h
    ctx.setTransform(frame.ratio, 0, 0, frame.ratio, 0, 0)
    ctx.clearRect(0, 0, frame.w, frame.h)
    ctx.save()
    projection.draw(ctx, frame, active)
    ctx.restore()
  }, [projection, frame, active, visible])

  const closest = (e: PointerEvent<HTMLDivElement>) => {
    const rect = e.currentTarget.getBoundingClientRect()
    return pick(targets, e.clientX - rect.left, e.clientY - rect.top, e.pointerType !== 'mouse')
  }

  function begin(e: PointerEvent<HTMLDivElement>) {
    if (e.button > 2 || pointers.current.size >= 2) return
    stop()
    e.currentTarget.focus({ preventScroll: true })
    e.currentTarget.setPointerCapture(e.pointerId)
    const touch = pointers.current
    touch.set(e.pointerId, {
      x: e.clientX,
      y: e.clientY,
      originX: e.clientX,
      originY: e.clientY,
      pan: e.shiftKey || e.button !== 0,
      moved: false,
    })
    if (touch.size > 1) for (const p of touch.values()) p.moved = true
    hover(-1)
  }

  function move(e: PointerEvent<HTMLDivElement>) {
    const touch = pointers.current
    const p = touch.get(e.pointerId)
    if (!p) {
      if (touch.size === 0 && e.pointerType !== 'touch' && pinned < 0 && !spin) hover(closest(e))
      return
    }
    const dx = e.clientX - p.x,
      dy = e.clientY - p.y
    if (!p.moved && Math.hypot(e.clientX - p.originX, e.clientY - p.originY) < 3) return
    p.moved = true
    const rect = e.currentTarget.getBoundingClientRect()
    if (touch.size === 2) {
      const [a, b] = Array.from(touch.values())
      const old = measure(a, b)
      p.x = e.clientX
      p.y = e.clientY
      const next = measure(a, b)
      setPose((c) =>
        pan(
          zoomAt(
            c,
            next.distance / old.distance,
            (old.x - rect.left) / rect.width - 0.5,
            (old.y - rect.top) / rect.height - 0.5,
          ),
          (next.x - old.x) / rect.width,
          (next.y - old.y) / rect.height,
        ),
      )
      return
    }
    p.x = e.clientX
    p.y = e.clientY
    if (p.pan || e.shiftKey) {
      setPose((c) => pan(c, dx / rect.width, dy / rect.height))
    } else {
      const k = Math.PI / clamp(rect.width * 0.51, 175, 445)
      setPose((c) => orbit(c, dx * k, dy * k))
    }
  }

  function release(e: PointerEvent<HTMLDivElement>) {
    const p = pointers.current.get(e.pointerId)
    pointers.current.delete(e.pointerId)
    if (p && !p.moved && !p.pan && e.type === 'pointerup') {
      const r = e.currentTarget.getBoundingClientRect()
      const tensor = projection?.pick?.(frame, e.clientX - r.left, e.clientY - r.top)
      if (tensor) {
        if (tensor.layer >= 0) inspect(tensor.layer)
        projection?.select?.(tensor.name)
      } else {
        const i = closest(e)
        inspect(i === pinned ? -1 : i)
      }
    }
    if (e.currentTarget.hasPointerCapture(e.pointerId)) e.currentTarget.releasePointerCapture(e.pointerId)
  }

  const layer = pinned >= 0 ? pinned : first
  return (
    <>
      <div
        ref={box}
        className="volume"
        tabIndex={0}
        role="slider"
        aria-label={'Inspect layer in ' + name}
        aria-valuemin={0}
        aria-valuemax={count - 1}
        aria-valuenow={layer}
        aria-valuetext={description(layer)}
        aria-describedby={instructions}
        data-layers={count}
        data-view={pose.kind}
        onPointerDown={begin}
        onPointerMove={move}
        onPointerUp={release}
        onPointerCancel={release}
        onLostPointerCapture={(e) => {
          pointers.current.delete(e.pointerId)
        }}
        onPointerLeave={() => hover(-1)}
        onDoubleClick={reset}
        onContextMenu={(e) => e.preventDefault()}
        onKeyDown={(e) => {
          if (e.ctrlKey || e.metaKey || e.altKey) return
          const k = e.key.toLowerCase(),
            angle = Math.PI / 12
          if (k === 'home' || k === 'end') inspect(k === 'home' ? 0 : count - 1)
          else if (k === 'arrowright' || k === 'arrowup') inspect(clamp(layer + 1, 0, count - 1))
          else if (k === 'arrowleft' || k === 'arrowdown') inspect(clamp(layer - 1, 0, count - 1))
          else if (k === '+' || k === '=' || k === '-') setPose((c) => zoomAt(c, k === '-' ? 1 / 1.2 : 1.2))
          else if (k === '0') reset()
          else if (k === 'escape' && pinned >= 0) inspect(-1)
          else if (['w', 'a', 's', 'd', 'q', 'e'].includes(k))
            setPose((c) =>
              orbit(
                c,
                k === 'a' ? -angle : k === 'd' ? angle : 0,
                k === 'w' ? -angle : k === 's' ? angle : 0,
                k === 'q' ? angle : k === 'e' ? -angle : 0,
              ),
            )
          else return
          stop()
          e.preventDefault()
          e.stopPropagation()
        }}
      >
        <canvas ref={primary} aria-hidden="true" />
        <canvas ref={alternate} aria-hidden="true" hidden />
        {projection && <canvas ref={overlay} aria-hidden="true" className="lab-overlay" />}
      </div>
      <p id={instructions} className="net-help">
        {projection?.describe ??
          '3D schematic of ' +
            count +
            ' layers. Each ring is a layer. Nodes and links are illustrative.'}{' '}
        Selected layers {first} through {last}. Use arrows, Home or End to inspect, WASD to orbit, Q and E to
        roll, plus or minus to zoom and zero to reset. Drag to orbit, Shift-drag to pan or pinch with two
        fingers.
      </p>
    </>
  )
}
