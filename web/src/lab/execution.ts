import type { Frame, Plane, Projection, Scene, Vec } from '../neural'
import type { Graph, Network, Node } from './records'

export type Edge = { id: number; slot: number }
export type Index = ReturnType<typeof indexGraph>
const tau = Math.PI * 2

function block(node: Node, depth: number) {
  const name = node[0]
  const found =
    /^(?:blk|(?:model\.)?layers|transformer\.(?:h|blocks)|model\.decoder\.layers|gpt_neox\.layers)\.(\d+)(?:\.|$)/.exec(
      name,
    ) ?? (node[6] >= 0 ? /^[a-zA-Z][\w.]*-(\d+)(?:$| \()/.exec(name) : null)
  return found && +found[1] < depth ? +found[1] : -1
}
export function indexGraph(graph: Graph, view: Network) {
  const n = graph.nodes.length,
    depth = view.depth
  const byName = new Map<string, number>(),
    consumers: Edge[][] = Array.from({ length: n }, () => [])
  const blocks = graph.nodes.map((node) => block(node, depth))
  const groups: number[][] = view.layers.map(() => [])
  const globals: number[] = []
  const order: number[] = [],
    sources: number[] = []
  const files = new Set(view.tensors.map((t) => t.name))
  const used = new Set<string>()
  const tensorNames = new Map<number, string[]>()
  const fileNodes = new Map<string, number>()
  let edges = 0,
    views = 0
  for (const [id, node] of graph.nodes.entries()) {
    if (!byName.has(node[0])) byName.set(node[0], id)
    // Module names identify owners of parameters, not input tensor edges.
    // Keep that cross-reference separate from the observed data-flow graph.
    const names = graph.kind === 'modules' ? ['weight', 'bias'].map((k) => node[0] + '.' + k) : [node[0]]
    const exact = names.filter((name) => files.has(name))
    if (exact.length) tensorNames.set(id, exact)
    for (const name of exact) {
      used.add(name)
      if (!fileNodes.has(name)) fileNodes.set(name, id)
    }
    if (node[6] >= 0) order[node[6]] = id
    else sources.push(id)
    if (node[5] >= 0) views++
    if (blocks[id] >= 0) groups[blocks[id]].push(id)
    else globals.push(id)
    for (const [slot, source] of node[4].entries())
      if (source >= 0) {
        consumers[source].push({ id, slot })
        edges++
      }
  }
  const output = (i: number) =>
    graph.kind === 'modules'
      ? [
          'model.layers.',
          'transformer.h.',
          'gpt_neox.layers.',
          'model.decoder.layers.',
          'transformer.blocks.',
        ]
          .map((p) => byName.get(p + i))
          .find((k) => k != null)
      : (byName.get('l_out-' + i) ?? byName.get('l_last-' + i))
  const first = (i: number) => output(i) ?? groups[i]?.[0] ?? order.at(-1) ?? 0
  return {
    graph,
    blocks,
    groups,
    globals,
    consumers,
    order,
    sources,
    byName,
    used,
    tensorNames,
    fileNodes,
    edges,
    views,
    first,
    output,
  }
}

const ice: Vec = [0.36, 0.74, 1],
  jade: Vec = [0.22, 0.91, 0.76],
  lilac: Vec = [0.74, 0.56, 1],
  gold: Vec = [1, 0.56, 0.27],
  slate: Vec = [0.6, 0.65, 0.76]
export function executionGeometry(db: Index) {
  const { graph, blocks, groups, globals } = db
  const depth = groups.length,
    locations: Vec[] = new Array(graph.nodes.length)
  const planes: Plane[] = groups.map((ids, i) => {
    const x = (2 * i) / Math.max(1, depth - 1) - 1
    const radius = 0.32
    const center: Vec = [x, 0, 0]
    const rim: Vec[] = Array.from({ length: 96 }, (_, j) => [
      x,
      Math.sin((j * tau) / 96) * radius,
      Math.cos((j * tau) / 96) * radius,
    ])
    // Exact indexed sources occupy the outer rim. Scheduled operations follow
    // their order around a concentric spiral. Geometry carries no timing claim.
    const sorted = ids.slice().sort((a, b) => graph.nodes[a][6] - graph.nodes[b][6])
    const first = Math.max(
      0,
      sorted.findIndex((id) => graph.nodes[id][6] >= 0),
    )
    const points = sorted.map((id, j) => {
      const node = graph.nodes[id],
        op = node[6] >= 0
      const t = op ? (j - first) / Math.max(1, sorted.length - first) : j / Math.max(1, first)
      const angle = t * tau * (op ? Math.ceil(sorted.length / 44) : 1) + i * 0.04
      const r = op ? 0.08 + 0.21 * t : radius
      const p: Vec = [x, Math.sin(angle) * r, Math.cos(angle) * r]
      locations[id] = p
      return {
        p,
        size: op ? 1.12 : 1.55,
        light: op ? 0.68 : 0.96,
        color: !op ? ice : node[5] >= 0 ? jade : /mul_mat|linear/i.test(node[1]) ? gold : lilac,
      }
    })
    return { center, radius, rim, points, color: slate }
  })
  // Unindexed inputs and operators stay on their own outer rails. No layer
  // is attributed by proximity, even for an unnamed intermediate tensor.
  const unassigned = globals.map((id, i) => {
    const node = graph.nodes[id]
    const t = node[6] >= 0 ? node[6] / Math.max(1, graph.scheduled - 1) : i / Math.max(1, globals.length - 1)
    const p: Vec = [
      2 * t - 1,
      (node[6] >= 0 ? -1 : 1) * (0.35 + 0.037 * Math.sin((tau * i) / 29)),
      0.13 * Math.cos((i * tau) / 29),
    ]
    locations[id] = p
    return { p, layer: -2, size: 1.1, color: node[6] >= 0 ? lilac : ice, light: 0.69 }
  })
  const strands: Scene['strands'] = []
  for (const [id, node] of graph.nodes.entries()) {
    for (const src of node[4])
      if (src >= 0) {
        strands.push({
          a: locations[src],
          b: locations[id],
          from: Math.max(0, blocks[id]),
          to: Math.max(0, blocks[src]),
          layer: blocks[id] < 0 ? -2 : blocks[id],
          color: blocks[id] < 0 ? slate : graph.nodes[src][6] < 0 ? ice : lilac,
          light: Math.abs(blocks[id] - blocks[src]) > 1 ? 0.086 : 0.21,
          straight: true,
        })
      }
  }
  planes[0].points.push(...unassigned)
  return { scene: { planes, strands, stars: [], bounds: unassigned.map((dot) => dot.p) }, locations }
}

export function executionProjection(
  db: Index,
  model: ReturnType<typeof executionGeometry>,
  current: number,
  change: (id: number) => void,
): Projection {
  const { locations, scene } = model
  const node = db.graph.nodes[current]
  return {
    scene,
    describe:
      'The observed execution graph. Points are tensor sources and recorded operations. Lines follow recorded input edges. Outer rails hold entries with no decoder layer label.',
    pick(f, x, y) {
      let nearest = 7,
        choice
      for (const [id, point] of locations.entries()) {
        const p = f.project(point)
        const d = Math.hypot(x - p.x, y - p.y) - p.depth * 0.48
        if (d < nearest) {
          nearest = d
          choice = { name: String(id), layer: db.blocks[id] }
        }
      }
      return choice
    },
    select: (id) => change(+id),
    draw(ctx: CanvasRenderingContext2D, f: Frame) {
      if (!node) return
      const selected = f.project(locations[current])
      function connect(id: number, color: string) {
        if (id < 0) return
        const p = f.project(locations[id])
        ctx.lineWidth = 1.6
        ctx.strokeStyle = color
        ctx.beginPath()
        ctx.moveTo(p.x, p.y)
        ctx.lineTo(selected.x, selected.y)
        ctx.stroke()
        ctx.beginPath()
        ctx.arc(p.x, p.y, 3.8, 0, tau)
        ctx.fillStyle = color
        ctx.fill()
      }
      for (const src of node[4]) connect(src, '#66d6ff')
      for (const other of db.consumers[current]) connect(other.id, '#ffb071')
      if (node[5] >= 0) connect(node[5], '#6bffbf')
      ctx.beginPath()
      ctx.arc(selected.x, selected.y, 7, 0, tau)
      ctx.fillStyle = '#11131e'
      ctx.fill()
      ctx.lineWidth = 2
      ctx.strokeStyle = '#fffbec'
      ctx.stroke()
      ctx.beginPath()
      ctx.arc(selected.x, selected.y, 2.4, 0, tau)
      ctx.fillStyle = '#fff'
      ctx.fill()
    },
  }
}
