// Orthographic projection of a schematic residual stream. Width is illustrative.
// A fixed seed keeps the topology stable while the camera or the layer range changes.
export type View = {
  layers: number
  low: number
  high: number
  focus: number
  angle: number
  tilt: number
  signal?: number[]
  live: boolean
}
const tau = 2 * Math.PI
function random(seed: number) {
  let x = seed | 0
  return () => {
    x ^= x << 13
    x ^= x >>> 17
    x ^= x << 5
    return (x >>> 0) / 4294967296
  }
}
type Dot = { x: number; y: number; z: number; r: number; light: number }
const mix = (a: number, b: number, t: number) => Math.round(a + (b - a) * t)
function tint(t: number) {
  const stops = [
    [106, 134, 255],
    [142, 126, 255],
    [190, 140, 255],
    [255, 166, 154],
    [255, 116, 69],
    [255, 149, 75],
    [255, 196, 129],
  ]
  const k = Math.min(stops.length - 1.0001, Math.max(0, t * (stops.length - 1))),
    i = Math.floor(k)
  return stops[i].map((x, j) => mix(x, stops[i + 1][j], k - i)).join(',')
}
function star(ctx: CanvasRenderingContext2D, x: number, y: number, r: number, color: string, power: number) {
  const gradient = ctx.createRadialGradient(x, y, 0, x, y, r)
  gradient.addColorStop(0, 'rgba(' + color + ',' + power + ')')
  gradient.addColorStop(0.25, 'rgba(' + color + ',' + power * 0.36 + ')')
  gradient.addColorStop(1, 'rgba(' + color + ',0)')
  ctx.fillStyle = gradient
  ctx.fillRect(x - r, y - r, 2 * r, 2 * r)
}
export function paint(ctx: CanvasRenderingContext2D, w: number, h: number, view: View) {
  const rng = random(675238),
    n = view.layers,
    scale = Math.min(w / 790, h / 315),
    size = Math.min(w * 0.82, h * 2.35)
  const radius = Math.min(h * 0.374, w * 0.172)
  const midX = w * 0.5,
    midY = h * 0.5
  const projected: number[] = [],
    pulses: { x: number; y: number; toX: number; toY: number; phase: number; color: string }[] = []
  ctx.clearRect(0, 0, w, h)
  ctx.globalCompositeOperation = 'lighter'
  for (let i = 0; i < 320; i++) {
    const x = rng() * w,
      y = rng() * h
    ctx.fillStyle = 'rgba(' + tint(x / w) + ',' + (0.06 + rng() * 0.33) + ')'
    ctx.fillRect(x, y, rng() * 1.5, rng() * 1.5)
  }
  const rings: Dot[][] = []
  const colors: string[] = []
  const density = Math.min(138, Math.max(48, Math.floor(3100 / n)))
  const dx = size * Math.cos(view.angle)
  for (let i = 0; i < n; i++) {
    const t = i / (n - 1),
      ct = t - 0.5
    const x = midX + ct * dx
    const y = midY + ct * view.tilt * h + Math.sin(t * tau) * h * 0.05
    projected.push(x)
    const power = view.signal?.[i] ?? 0
    const selected = i >= view.low && i <= view.high
    const color = tint(t)
    colors.push(color)
    const r = radius * (0.54 + 0.49 * Math.sin(Math.PI * (t * 1.63 + 0.18)) ** 2) * (0.91 + 0.12 * power)
    const depth = r * (0.23 + Math.sin(view.angle) * 0.52 + (0.5 - t) * 0.16)
    const dots: Dot[] = []
    for (let j = 0; j < density; j++) {
      const a = tau * (j / density + 0.035 * rng()) + t * 0.4
      const k = j % 4 === 0 ? Math.sqrt(rng()) : 0.92 + 0.094 * rng()
      const v = Math.sin(a) * k,
        z = Math.cos(a) * k
      dots.push({
        x: x + z * depth + v * r * 0.14,
        y: y + v * r + z * r * 0.06,
        z,
        r: (0.42 + Math.pow(rng(), 4) * 1.6) * Math.max(0.63, scale),
        light: 0.35 + 0.65 * rng(),
      })
    }
    rings.push(dots)
    if (i === view.focus || i % 3 === 0) {
      const alpha = i === view.focus ? 0.27 : selected ? 0.084 : 0.044
      star(ctx, x, y, r * 1.6, color, alpha)
    }
  }
  const gap = Math.max(1, Math.round(n / 14))
  for (let i = 0; i < n; i++) {
    const selected = i >= view.low && i <= view.high,
      focus = i === view.focus,
      color = colors[i],
      dots = rings[i]
    const dim = focus ? 1.6 : selected ? 1 : 0.5
    // Strands of attention across neighboring layers and longer skip paths.
    for (let j = 0; j < dots.length && i < n - 1; j++) {
      const a = dots[j]
      const jump = j % 4 === 0 ? gap * 2 + Math.floor(rng() * gap) : gap
      const end = Math.min(n - 1, i + jump)
      const offset = Math.floor((rng() - 0.5) * (j % 6 === 0 ? density : 0.16 * density)) + density
      const b = rings[end][(j + offset) % density]
      ctx.strokeStyle = 'rgba(' + color + ',' + dim * (0.035 + 0.16 * rng()) * (a.z + 2) * 0.44 + ')'
      ctx.lineWidth = (0.48 + rng() * 0.54) * Math.max(0.68, scale)
      ctx.beginPath()
      ctx.moveTo(a.x, a.y)
      const mx = (a.x + b.x) * 0.5
      ctx.bezierCurveTo(mx, a.y, mx, b.y, b.x, b.y)
      ctx.stroke()
      if (j % 23 === 1) pulses.push({ x: a.x, y: a.y, toX: b.x, toY: b.y, phase: rng(), color })
    }
    if (focus || i % gap === 0 || i === n - 1) {
      ctx.beginPath()
      for (let j = 1; j < dots.length; j++) {
        if (j % 4 === 0) continue
        const a = dots[j]
        ctx.lineTo(a.x, a.y)
      }
      ctx.closePath()
      ctx.strokeStyle = 'rgba(' + color + ',' + (focus ? 0.85 : 0.22 * dim) + ')'
      ctx.lineWidth = focus ? 1.5 : 0.65
      ctx.stroke()
    }
    for (const a of dots) {
      const glow = (a.z + 1.6) / 2.6
      const alpha = Math.min(1, (0.34 + 0.65 * glow) * dim * a.light * 1.6)
      const rad = a.r * (focus ? 1.65 : 1) * (0.68 + glow * 0.48)
      if (rad > 1.18 || focus) star(ctx, a.x, a.y, rad * 5.7, color, 0.32 * alpha)
      ctx.fillStyle = 'rgba(' + (focus || rad > 1.55 ? '255,235,216' : color) + ',' + alpha + ')'
      ctx.beginPath()
      ctx.arc(a.x, a.y, rad, 0, tau)
      ctx.fill()
    }
  }
  ctx.globalCompositeOperation = 'source-over'
  return { projected, pulses }
}
export function animate(
  ctx: CanvasRenderingContext2D,
  w: number,
  h: number,
  t: number,
  paths: ReturnType<typeof paint>['pulses'],
) {
  ctx.clearRect(0, 0, w, h)
  ctx.globalCompositeOperation = 'lighter'
  for (const p of paths) {
    const u = (t / 3100 + p.phase) % 1
    const v = 1 - u
    const x = p.x + (p.toX - p.x) * (1.5 * v * v * u + 1.5 * v * u * u + u ** 3)
    const y = p.y + (p.toY - p.y) * (3 * v * u * u + u ** 3)
    const a = 4 * u * v
    star(ctx, x, y, 7, p.color, 0.6 * a)
    ctx.fillStyle = 'rgba(255,235,213,' + a + ')'
    ctx.beginPath()
    ctx.arc(x, y, 1.1, 0, tau)
    ctx.fill()
  }
}
