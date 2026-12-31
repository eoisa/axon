// One world-space ring per transformer block. Nodes and links illustrate a
// residual stream. They do not purport to represent the individual weights.
export type Vec = [number, number, number]
export type View = 'orbit' | 'layers' | 'axial'
export type Camera = {
  kind: View
  rotation: number[]
  scale: number
  pan: [number, number]
}
export type Plane = { isolated?: boolean; center: Vec; radius: number; color: Vec; rim: Vec[]; points: Dot[] }
export type Dot = { p: Vec; size: number; light: number; color?: Vec; tensor?: string; layer?: number }
export type Strand = {
  a: Vec
  b: Vec
  from: number
  to: number
  light: number
  phase?: number
  color?: Vec
  layer?: number
  straight?: boolean
}
export type Scene = { planes: Plane[]; strands: Strand[]; stars: Dot[]; bounds?: Vec[] }
export type Settings = { first: number; last: number; active: number; live: boolean }
export type Screen = { w: number; h: number; ratio: number }
export const clamp = (x: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, x))
const tau = Math.PI * 2
const palette: Vec[] = [
  [101, 135, 255],
  [148, 127, 255],
  [199, 144, 255],
  [255, 170, 166],
  [255, 119, 72],
  [255, 154, 76],
  [255, 198, 129],
]

function tint(t: number): Vec {
  const v = t * (palette.length - 1)
  const i = Math.min(palette.length - 2, Math.floor(v))
  return palette[i].map((x, j) => (x + (palette[i + 1][j] - x) * (v - i)) / 255) as Vec
}
function random(seed: number) {
  let x = seed | 0
  return () => {
    x ^= x << 13
    x ^= x >>> 17
    x ^= x << 5
    return (x >>> 0) / 4294967296
  }
}

// Vertices are fixed in the model's frame. Only the camera changes on drag.
// The fourth coordinate of each GPU vertex is the original block index.
export function network(count: number, signal?: number[]): Scene {
  const rng = random(675238)
  const density = clamp(Math.round(3350 / count), 28, 124)
  const peak = Math.max(0.000001, ...(signal || []))
  const planes: Plane[] = []
  const strands: Strand[] = []
  const stars: Dot[] = []
  for (let i = 0; i < count; i++) {
    const t = i / Math.max(count - 1, 1)
    const power = clamp((signal?.[i] || 0) / peak, 0, 1)
    const center: Vec = [2 * t - 1, -0.049 * Math.sin(t * tau), 0.036 * Math.sin(t * tau * 1.35)]
    const radius = (0.214 + 0.181 * Math.sin(Math.PI * (t * 1.63 + 0.18)) ** 2) * (1 + 0.08 * power)
    const onRing = (a: number, k: number): Vec => [
      center[0],
      center[1] + radius * k * Math.sin(a),
      center[2] + radius * k * Math.cos(a),
    ]
    const rim = Array.from({ length: 96 }, (_, j) => onRing((j / 96) * tau, 1))
    const points = Array.from({ length: density }, (_, j) => {
      const t0 = (j + rng() * 0.8) / density
      const k = j % 5 === 0 ? Math.sqrt(rng()) : 0.89 + 0.14 * rng()
      return {
        p: onRing(tau * t0 + t * 0.52, k),
        size: 0.52 + Math.pow(rng(), 4.1) * 1.71,
        light: 0.43 + 0.57 * rng(),
      }
    })
    planes.push({ center, radius, color: tint(t), rim, points })
  }
  for (let i = 0; i < count - 1; i++) {
    for (let j = 0; j < density; j++) {
      const step = j % 4 === 0 ? 0.1 + 0.12 * rng() : 0.03 + 0.057 * rng()
      const to = Math.min(count - 1, i + Math.max(1, Math.round(count * step)))
      const index =
        (j + density + Math.round((rng() - 0.5) * density * (j % 7 === 0 ? 0.83 : 0.21))) % density
      strands.push({
        a: planes[i].points[j].p,
        b: planes[to].points[index].p,
        from: i,
        to,
        light: 0.025 + rng() * 0.146,
        phase: j % 21 === 4 ? rng() : undefined,
      })
    }
  }
  for (let i = 0; i < 345; i++) {
    stars.push({
      p: [(rng() - 0.5) * 2.65, (rng() - 0.5) * 1.46, (rng() - 0.5) * 1.2],
      size: 0.4 + 0.64 * rng(),
      light: 0.05 + 0.3 * rng(),
    })
  }
  return { planes, strands, stars }
}

export function along(a: Vec, b: Vec, u: number): Vec {
  const blend = u * u * (3 - 2 * u)
  return [
    a[0] + (b[0] - a[0]) * (0.75 * u + 0.25 * blend),
    a[1] + (b[1] - a[1]) * blend,
    a[2] + (b[2] - a[2]) * blend,
  ]
}

// A row-major orthonormal rotation. Left multiplying in screen coordinates
// lets the camera turn past either pole without a pitch limit or a flip.
function multiply(left: number[], right: number[]) {
  return left.map((_, i) => {
    const row = 3 * Math.floor(i / 3),
      col = i % 3
    return left[row] * right[col] + left[row + 1] * right[col + 3] + left[row + 2] * right[col + 6]
  })
}
function turn(a: number, axis: number) {
  const m = [1, 0, 0, 0, 1, 0, 0, 0, 1]
  const u = (axis + 1) % 3,
    v = (axis + 2) % 3
  m[4 * u] = m[4 * v] = Math.cos(a)
  m[u * 3 + v] = -Math.sin(a)
  m[v * 3 + u] = Math.sin(a)
  return m
}

export function orbit(camera: Camera, yaw: number, pitch: number, roll = 0): Camera {
  return {
    ...camera,
    rotation: multiply(turn(roll, 2), multiply(turn(pitch, 0), multiply(turn(yaw, 1), camera.rotation))),
  }
}
export function cameraFor(kind: View, count: number): Camera {
  const c: Camera = { kind, rotation: [1, 0, 0, 0, 1, 0, 0, 0, 1], scale: 1, pan: [0, 0] }
  if (kind === 'layers') return orbit(c, Math.min(0.11, 1.58 / count), 0)
  if (kind === 'axial') return orbit(c, -Math.PI / 2, 0)
  return orbit(c, -0.356, -0.027, 0.115)
}

// Pan is expressed as a fraction of the canvas for predictable resizes.
// Keep the world point under the cursor stationary as the lens changes.
export function zoomAt(c: Camera, amount: number, x = 0, y = 0): Camera {
  const scale = clamp(c.scale * amount, 0.42, 6)
  const k = scale / c.scale
  return { ...c, scale, pan: [x + (c.pan[0] - x) * k, y + (c.pan[1] - y) * k] }
}

export type Frame = ReturnType<typeof frameFor>
export type Projection = {
  scene: Scene
  describe: string
  draw: (ctx: CanvasRenderingContext2D, frame: Frame, active: number) => void
  pick?: (frame: Frame, x: number, y: number) => { layer: number; name: string } | undefined
  select?: (tensor: string) => void
}
export function frameFor(camera: Camera, screen: Screen, scene: Scene) {
  const { w, h } = screen
  const { rotation: m, scale, kind, pan } = camera
  // Parallel projection in Layers keeps the separation equal all the way
  // to the edges. Orbit and Axial are perspective views of the same mesh.
  const lens = kind === 'layers' ? 0 : 0.245
  // Use the projected extent of every rim. A constant radius would either
  // crop the outer layers when you roll the camera or leave a tiny end view.
  let left = Infinity,
    top = Infinity,
    right = -Infinity,
    bottom = -Infinity
  function include([x, y, z]: Vec) {
    const k = 1 / (1 - (m[6] * x + m[7] * y + m[8] * z) * lens)
    const u = (m[0] * x + m[1] * y + m[2] * z) * k
    const v = -(m[3] * x + m[4] * y + m[5] * z) * k
    left = Math.min(left, u)
    right = Math.max(right, u)
    top = Math.min(top, v)
    bottom = Math.max(bottom, v)
  }
  for (const plane of scene.planes) for (let i = 0; i < plane.rim.length; i += 3) include(plane.rim[i])
  // Some recorded nodes and shared-KV connectors sit outside the block rims.
  if (scene.bounds) for (const p of scene.bounds) include(p)
  const spanX = Math.max(right - left, 0.01),
    spanY = Math.max(bottom - top, 0.01)
  const unit = scale * Math.min((0.9 * w) / spanX, (0.91 * h) / spanY)
  const cx = w * (0.5 + pan[0]) - unit * (left + right) * 0.5
  const cy = h * (0.5 + pan[1]) - unit * (top + bottom) * 0.5
  const project = (p: Vec) => {
    const [x, y, z] = p
    const depth = m[6] * x + m[7] * y + m[8] * z
    const k = 1 / (1 - depth * lens)
    return {
      x: cx + unit * k * (m[0] * x + m[1] * y + m[2] * z),
      y: cy - unit * k * (m[3] * x + m[4] * y + m[5] * z),
      depth,
      k,
    }
  }
  return { m, lens, unit, scale, cx, cy, project, kind, ...screen }
}

type Projected = ReturnType<Frame['project']>
export function outlines(scene: Scene, frame: Frame) {
  return scene.planes.map(({ rim, center }) => ({
    rim: rim.filter((_, i) => !(i % 3)).map(frame.project),
    center: frame.project(center),
  }))
}
export type Outlines = ReturnType<typeof outlines>

// Test the projected perimeter, not the x coordinate. The near side wins
// a tie at a crossing, including after rotating the network 180 degrees.
export function pick(planes: Outlines, x: number, y: number, touch = false) {
  let best = touch ? 17 : 8
  let selected = -1
  const distance = (a: Projected, b: Projected) => {
    const dx = b.x - a.x,
      dy = b.y - a.y
    const u = clamp(((x - a.x) * dx + (y - a.y) * dy) / (dx * dx + dy * dy || 1), 0, 1)
    const depth = a.depth + (b.depth - a.depth) * u
    return Math.hypot(x - a.x - u * dx, y - a.y - u * dy) - depth * 0.48
  }
  for (let i = 0; i < planes.length; i++) {
    const { rim, center } = planes[i]
    if (!rim.length) continue
    let d = Math.hypot(center.x - x, center.y - y) + 1.2
    for (let j = 0; j < rim.length; j++) d = Math.min(d, distance(rim[j], rim[(j + 1) % rim.length]))
    if (d < best) {
      best = d
      selected = i
    }
  }
  return selected
}
