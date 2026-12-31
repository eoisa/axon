import {
  clamp,
  type Dot,
  type Frame,
  type Plane,
  type Projection,
  type Scene,
  type Strand,
  type Vec,
} from '../neural'
import { routes, type Block, type Network, type Position, type Tensor } from './records'

const tau = Math.PI * 2
const lilac: Vec = [0.56, 0.54, 1],
  jade: Vec = [0.24, 0.87, 0.82],
  gold: Vec = [1, 0.62, 0.34]
const ice: Vec = [0.48, 0.78, 1],
  ink: Vec = [0.45, 0.49, 0.59],
  pink: Vec = [1, 0.5, 0.75]
const color = (block: Block) => ({ attention: lilac, state: jade, hybrid: pink, unknown: ink })[block.mixer]
const colors: Record<string, Vec> = {
  experts: gold,
  shared: gold,
  router: gold,
  mlp: gold,
  norm: ice,
  input: ice,
  streams: pink,
}
const roleSequence = [
  'query',
  'key',
  'value',
  'qkv',
  'attention',
  'state',
  'input',
  'streams',
  'norm',
  'router',
  'experts',
  'shared',
  'mlp',
  'other',
]

function orbitPoint(p: Plane, i: number, n: number, radius: number, phase = 0): Vec {
  const angle = (i * tau) / n + phase
  // In a close-up, separate the concentric groups slightly along the depth axis.
  const shift = !p.isolated ? 0 : radius === 1 ? 0 : radius > 0.55 ? 0.06 : radius > 0.3 ? -0.08 : -0.14
  return [
    p.center[0] + shift,
    p.center[1] + Math.sin(angle) * p.radius * radius,
    p.center[2] + Math.cos(angle) * p.radius * radius,
  ]
}
function slot(p: Plane, id: number, n: number) {
  // Concentric rings retain a stable coordinate for each expert within the block.
  const rings = Math.max(1, Math.ceil(n / 80))
  return orbitPoint(
    p,
    Math.floor(id / rings),
    Math.ceil(n / rings),
    0.88 - (0.28 * (id % rings)) / rings,
    (id % rings) * 0.025,
  )
}
function lane(p: Plane, i: number, n: number) {
  return orbitPoint(p, i, n, n === 1 ? 0 : 0.19, Math.PI * 0.25)
}

export type Geometry = { scene: Scene; tensors: Map<string, Dot>; slots: number; isolated?: number }
export function geometry(view: Network, isolated?: number): Geometry {
  const planes: Plane[] = [],
    strands: Strand[] = [],
    tensors = new Map<string, Dot>()
  const bounds: Vec[] = []
  const maxBytes = Math.max(1, ...view.layers.map((b) => b.bytes))
  const streams = Math.min(32, view.config.streams)
  const slots = view.config.experts || 0
  const files: Tensor[][] = view.layers.map(() => [])
  for (const t of view.tensors) if (t.layer != null && files[t.layer]) files[t.layer].push(t)
  for (const b of view.layers) {
    const i = b.index,
      x = isolated != null || view.depth === 1 ? 0 : (i * 2) / Math.max(1, view.depth - 1) - 1
    const radius = 0.172 + 0.104 * Math.sqrt(b.bytes / maxBytes)
    const p: Plane = { center: [x, 0, 0], radius, color: color(b), rim: [], points: [] }
    planes.push(p)
    if (isolated != null && i !== isolated) continue
    p.isolated = isolated != null
    p.rim = Array.from({ length: 96 }, (_, j) => orbitPoint(p, j, 96, 1))
    const records = files[i].sort(
      (a, b) => roleSequence.indexOf(a.role) - roleSequence.indexOf(b.role) || a.name.localeCompare(b.name),
    )
    for (const [j, t] of records.entries()) {
      const point: Dot = {
        p: orbitPoint(p, j, records.length, 1, ((i % 24) * tau) / 96),
        tensor: t.name,
        light: 1,
        size: (p.isolated ? 2.45 : 1.04) + 1.88 * Math.pow(t.bytes / Math.max(1, b.bytes), 0.32),
        color: colors[t.role] || p.color,
      }
      tensors.set(t.name, point)
      p.points.push(point)
    }
    if (b.ffn === 'experts' && slots > 0 && slots * view.depth <= 40000) {
      for (let j = 0; j < slots; j++)
        p.points.push({
          p: slot(p, j, slots),
          size: p.isolated ? 1.18 : 0.56,
          light: p.isolated ? 0.65 : 0.32,
          color: gold,
        })
    }
    // Declared head counts form two inner rings. They are distinct from tensor records.
    for (const [count, r, shade] of [
      [b.heads, 0.51, p.color],
      [b.kv_heads, 0.38, ice],
    ] as const) {
      if (count && count * view.depth <= 22000)
        for (let j = 0; j < count; j++)
          p.points.push({
            p: orbitPoint(p, j, count, r),
            size: p.isolated ? 1.84 : 1.11,
            light: 0.88,
            color: shade,
          })
    }
    for (let j = 0; j < streams; j++) {
      const end = lane(p, j, streams)
      p.points.push({ p: end, size: 1.75, light: 0.78, color: pink })
      if (!p.isolated && i && b.tensors && view.layers[i - 1].tensors)
        strands.push({
          a: lane(planes[i - 1], j, streams),
          b: end,
          from: i - 1,
          to: i,
          light: 0.7,
          color: pink,
        })
    }
    if (!p.isolated && b.kv_source != null && planes[b.kv_source]) {
      const source = planes[b.kv_source]
      for (let j = 0; j < 2; j++) {
        const a = orbitPoint(source, j, 2, 1, 1.52),
          end = orbitPoint(p, j, 2, 0.38, 1.52)
        const elbow: Vec = [
          (source.center[0] + x) / 2,
          (j ? -1 : 1) * (0.35 + (0.065 * (i - b.kv_source)) / view.depth),
          0,
        ]
        bounds.push(elbow)
        strands.push(
          { a, b: elbow, from: b.kv_source, to: i, light: 0.43, color: ice },
          { a: elbow, b: end, from: i, to: i, light: 0.43, color: ice },
        )
      }
    }
  }
  if (isolated != null) {
    const p = planes[isolated]
    for (const d of p.points) bounds.push(d.p)
    // Fit room for labels without changing the saved whole-network camera.
    for (let i = 0; i < 32; i++) bounds.push(orbitPoint(p, i, 32, 1.27))
  } else {
    // Files may include tied embeddings, unused prediction blocks and tensors
    // outside the decoder. Place them separately, without inventing input edges.
    const bookends: Tensor[][] = [[], [], []]
    for (const t of view.tensors) {
      if (t.layer == null) bookends[t.role === 'embedding' ? 0 : 1].push(t)
      else if (t.layer >= view.depth) bookends[2].push(t)
    }
    for (const [group, list] of bookends.entries())
      for (const [j, t] of list.entries()) {
        const theta = (tau * j) / Math.max(1, list.length)
        const r = list.length === 1 ? 0 : group === 2 ? 0.095 : 0.068
        const x = group === 0 ? -1.115 : group === 1 ? 1.105 : 1.19
        const point: Dot = {
          p: [x, Math.sin(theta) * r + (group === 2 ? -0.18 : 0), Math.cos(theta) * r],
          size: 1.95 + 1.5 * Math.min(1, Math.sqrt(t.bytes / maxBytes)),
          color: group === 0 ? jade : group === 1 ? ice : ink,
          layer: -2,
          light: 1,
          tensor: t.name,
        }
        bounds.push(point.p)
        tensors.set(t.name, point)
        planes[group === 0 ? 0 : planes.length - 1].points.push(point)
      }
  }
  return { scene: { planes, strands, stars: [], bounds }, tensors, slots, isolated }
}

export type Metric = 'rms' | 'feature' | 'delta'
export function level(metric: Metric, v: number, max: number) {
  const amount = Math.log1p(9999 * Math.min(1, Math.abs(v) / Math.max(1e-20, max))) / Math.log(10000)
  return { amount, shade: metric !== 'rms' && v < 0 ? '#84b4ff' : v === 0 ? '#aaaec4' : '#ffaf72' }
}

export function projection(
  g: Geometry,
  view: Network,
  options: {
    position?: Pick<Position, 'cells'>
    stream: number
    metric: Metric
    max: number
    deltas?: (number | null)[]
    selected?: string
    select: (tensor: string) => void
  },
): Projection {
  const { scene, slots } = g
  const { position, metric, max, selected, select } = options
  return {
    scene,
    select,
    describe:
      'One ring per decoder block. Outer points identify checkpoint tensors. The radius follows stored bytes. Inspect a layer to see the exact values.',
    pick(f, x, y) {
      if (f.scale < 1.08 && g.isolated == null) return
      let nearest = 8,
        found
      scene.planes.forEach((plane, layer) => {
        for (const dot of plane.points)
          if (dot.tensor) {
            const p = f.project(dot.p),
              d = Math.hypot(x - p.x, y - p.y) - p.depth * 0.5
            if (d < nearest) {
              nearest = d
              found = { layer: dot.layer ?? layer, name: dot.tensor }
            }
          }
      })
      return found
    },
    draw(ctx, f, active) {
      const size = clamp(Math.min(f.w / 750, f.h / 295) ** 0.42 * Math.sqrt(f.scale), 0.65, 2.4)
      if (position) {
        const { streams, top_k } = view.config
        const stream = options.stream
        ctx.globalCompositeOperation = 'lighter'
        for (const [i, p] of scene.planes.entries()) {
          const sample = position.cells[i]
          if (!sample || !p.rim.length) continue
          const v =
            metric === 'delta' ? options.deltas?.[i] : sample[stream * 4 + (metric === 'feature' ? 1 : 0)]
          if (v == null) continue
          const { amount, shade } = level(metric, v, max)
          const strength = active < 0 || active === i ? 1 : 0.7
          // Hot arcs and inner lanes are computed only from the selected input position.
          ctx.strokeStyle = shade
          ctx.lineWidth = size * (1.15 + 1.6 * amount)
          ctx.globalAlpha = strength * (0.16 + 0.84 * amount)
          ctx.beginPath()
          const front = p.rim.map(f.project)
          const at = front.reduce((a, b, j) => (b.depth > front[a].depth ? j : a), 0)
          for (let j = -18; j <= 18; j++) {
            const t = front[(at + j + front.length) % front.length]
            ctx.lineTo(t.x, t.y)
          }
          ctx.stroke()
          const origin = f.project(lane(p, stream, streams))
          beacon(ctx, origin, shade, size * (2 + 3.4 * amount), strength * (0.18 + 0.8 * amount))
          if (metric === 'delta') continue
          for (const { id, weight } of routes(sample, top_k || 0, streams)) {
            const end = f.project(slot(p, id, slots))
            ctx.globalAlpha = strength * (0.14 + 0.62 * Math.sqrt(weight))
            ctx.lineWidth = 0.85 * size
            ctx.strokeStyle = '#ffba76'
            ctx.beginPath()
            ctx.moveTo(origin.x, origin.y)
            ctx.lineTo(end.x, end.y)
            ctx.stroke()
            beacon(ctx, end, '#ffb357', size * (0.84 + 2.55 * Math.sqrt(weight)), strength * 0.85)
          }
        }
        ctx.globalCompositeOperation = 'source-over'
      }
      if (g.isolated != null) drawLabels(ctx, f, scene.planes[g.isolated], selected)
      const dot = selected ? g.tensors.get(selected) : null
      if (dot) target(ctx, f, dot.p)
      else if (active >= 0 && g.isolated == null) target(ctx, f, scene.planes[active].center)
    },
  }
}
function beacon(
  ctx: CanvasRenderingContext2D,
  p: { x: number; y: number },
  shade: string,
  r: number,
  alpha: number,
) {
  ctx.fillStyle = shade
  ctx.globalAlpha = alpha
  ctx.beginPath()
  ctx.arc(p.x, p.y, r, 0, tau)
  ctx.fill()
  ctx.globalAlpha = alpha * 0.17
  ctx.beginPath()
  ctx.arc(p.x, p.y, 2.25 * r, 0, tau)
  ctx.fill()
}
function target(ctx: CanvasRenderingContext2D, f: Frame, point: Vec) {
  const t = f.project(point)
  ctx.globalAlpha = 1
  ctx.beginPath()
  ctx.arc(t.x, t.y, 8.5, 0, tau)
  ctx.strokeStyle = '#090c15'
  ctx.lineWidth = 3.5
  ctx.stroke()
  ctx.strokeStyle = '#ffffeb'
  ctx.lineWidth = 1.5
  ctx.stroke()
}
function drawLabels(ctx: CanvasRenderingContext2D, f: Frame, plane: Plane, selected?: string) {
  if (f.w < 235) return
  const center = f.project(plane.center)
  const boxes: { x: number; y: number; w: number }[] = []
  const list = plane.points
    .filter((d) => d.tensor)
    .sort((a, b) => Number(b.tensor === selected) - Number(a.tensor === selected))
  ctx.font = (f.w < 450 ? '10' : '11') + 'px "IBM Plex Mono",monospace'
  ctx.textBaseline = 'middle'
  ctx.globalAlpha = 1
  for (const d of list) {
    const p = f.project(d.p)
    if (p.x < 0 || p.y < 0 || p.x > f.w || p.y > f.h) continue
    const right = p.x >= center.x
    const key = d
      .tensor!.replace(/^.*?\.\d+\./, '')
      .replace(/\.weight$/, '')
      .replace(/^self_attn\./, '')
      .replace(/^mlp\./, '')
    const label = key.length > 24 ? key.slice(0, 11) + '…' + key.slice(-12) : key
    const w = ctx.measureText(label).width + 8
    const x = right ? p.x + 14 : p.x - 14 - w
    const y = clamp(p.y - 9 + (p.y - center.y) * 0.105, 0, f.h - 18)
    if (
      x < 1 ||
      x + w > f.w - 1 ||
      boxes.some((b) => Math.abs(b.y - y) < 19 && b.x < x + w + 4 && b.x + b.w + 4 > x)
    )
      continue
    boxes.push({ x, y, w })
    const highlight = d.tensor === selected
    ctx.strokeStyle = highlight ? '#f7d8b8' : '#686f8b'
    ctx.lineWidth = 1
    ctx.beginPath()
    ctx.moveTo(p.x, p.y)
    ctx.lineTo(right ? x : x + w, y + 9)
    ctx.stroke()
    ctx.fillStyle = highlight ? '#53301e' : '#10131df2'
    ctx.fillRect(x, y, w, 18)
    ctx.fillStyle = highlight ? '#ffe9cb' : '#cbd2e5'
    ctx.fillText(label, x + 4, y + 9.5)
  }
}
