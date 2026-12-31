// An orbitable, locally rendered 3D layer schematic. The GPU gets the
// unprojected vertices once. Camera motion changes uniforms, not geometry.
import { along, clamp, type Frame, type Scene, type Settings, type Vec } from './neural'

export type Renderer = {
  draw: (frame: Frame, settings: Settings, seconds: number) => void
  dispose: () => void
}

const vertex = `#version 300 es
precision highp float;
layout(location=0) in vec4 position; // xyz and layer
layout(location=1) in vec4 tint;
layout(location=2) in vec2 point; // radius and animation phase
layout(location=3) in vec3 destination;
uniform mat3 rotation;
uniform vec2 viewport;
uniform vec2 offset;
uniform float lens;
uniform float unit;
uniform float density;
uniform float stroke;
uniform float clockTime;
uniform vec3 layers;
uniform float spacing;
uniform float crowded;
uniform int pass;
out vec4 color;
out float detail;
out float hotspot;
void main(){
  vec3 p=position.xyz;
  float layer=position.w;
  float opacity=tint.a;
  float r=point.x;
  vec3 rgb=tint.rgb;
  float hit=float(abs(layer-layers.z)<0.25 && layer>=0.);
  float selected=float(layer>=layers.x && layer<=layers.y);
  float level=mix(0.61,1.,selected);
  if (layers.z>=0.) level*=mix(0.46,1.0,hit);
  hotspot=hit;
  detail=0.;
  if (pass==3) {
    float u=fract(clockTime*0.32+point.y);
    float v=smoothstep(0.,1.,u);
    p=mix(p,destination,vec3(mix(u,v,0.25),v,v));
    opacity*=4.*u*(1.-u);
  }
  vec3 eye=rotation*p;
  float w=1.0-lens*eye.z;
  gl_Position=vec4((unit*eye.xy+offset*w)*2.0/viewport,-eye.z*0.36,w);
  float depth=clamp(0.85+eye.z*0.46,0.38,1.36);
  float px=stroke*density/w;
  if (pass==0) { // world-space strands
    opacity*=level*depth*(1.-0.45*spacing)*(1.-0.46*crowded)*stroke;
  } else if (pass==1) { // continuous layer outlines
    opacity=mix(mix(0.29,0.55,spacing)*level*depth*(1.-0.2*crowded)*stroke,0.98,hit);
    rgb=mix(rgb,vec3(1.,0.96,0.88),0.72*hit);
  } else if (pass==2) { // sampled nodes
    float diameter=2.*r*px*mix(1.,1.5,hit);
    float halo=diameter>2.1*density || hit>0. ? 5.4 : 1.65;
    gl_PointSize=max(1.75,diameter*halo);
    detail=1./halo;
    opacity*=level*depth*(1.-0.18*crowded);
    opacity=mix(opacity,1.,hit);
    hotspot=max(hit,smoothstep(1.05,1.9,r));
  } else if (pass==3) {
    gl_PointSize=15.*px;
    detail=0.16;
    opacity*=level;
    hotspot=1.;
  } else if (pass==4) { // ambient points
    gl_PointSize=max(1.,r*1.65*px);
    detail=0.83;
    opacity*=0.81;
  } else { // low intensity light in the volume
    gl_PointSize=2.9*unit*density*r/w;
    opacity=mix(opacity*level*(1.-0.5*crowded),0.19,hit);
    detail=-1.;
  }
  color=vec4(rgb,clamp(opacity,0.,1.));
}
`
const fragment = `#version 300 es
precision highp float;
in vec4 color;
in float detail;
in float hotspot;
out vec4 pixel;
void main(){
  float a=color.a;
  vec3 c=color.rgb;
  if (detail!=0.) {
    vec2 p=gl_PointCoord*2.-1.;
    float d=length(p);
    if(d>1.) discard;
    if(detail<0.) {
      a*=pow(1.-d,2.4);
    } else {
      float edge=clamp(fwidth(d)*0.48,0.015,detail*0.75);
      float solid=1.-smoothstep(detail-edge,detail+edge,d);
      float fog=0.48*pow(1.-d,3.8);
      float shine=1.-smoothstep(0.,detail*1.22,length(p+vec2(.24,.32)*detail));
      c=mix(c,vec3(1.,0.963,0.89),solid*min(1.,0.82*hotspot+shine*0.46));
      a*=max(solid,fog);
    }
  }
  pixel=vec4(c*a,a);
}
`

function batches(scene: Scene) {
  const fibers: number[] = [],
    rims: number[] = [],
    nodes: number[] = [],
    particles: number[] = [],
    sky: number[] = [],
    lights: number[] = []
  const store = (
    buffer: number[],
    p: Vec,
    i: number,
    c: Vec,
    alpha: number,
    radius = 1,
    phase = 0,
    q: Vec = p,
  ) => {
    buffer.push(...p, i, ...c, alpha, radius, phase, ...q)
  }
  for (const s of scene.strands) {
    const color = s.color ?? scene.planes[s.from].color
    let prev = s.a
    const pieces = s.straight ? 1 : 10
    for (let k = 1; k <= pieces; k++) {
      const current = k === pieces ? s.b : along(s.a, s.b, k / pieces)
      store(fibers, prev, s.layer ?? s.from, color, s.light)
      store(fibers, current, s.layer ?? s.from, color, s.light)
      prev = current
    }
    if (s.phase !== undefined) store(particles, s.a, s.from, color, 1, 1, s.phase, s.b)
  }
  for (let i = 0; i < scene.planes.length; i++) {
    const { center, radius, color, rim, points } = scene.planes[i]
    if (!rim.length) continue
    for (let j = 0; j < rim.length; j++) {
      store(rims, rim[j], i, color, 1)
      store(rims, rim[(j + 1) % rim.length], i, color, 1)
    }
    store(lights, center, i, color, Math.min(0.064, 1.55 / scene.planes.length), radius)
    for (const node of points)
      store(nodes, node.p, node.layer ?? i, node.color ?? color, node.light, node.size)
  }
  for (const dot of scene.stars)
    store(sky, dot.p, -3, dot.p[0] < 0 ? [0.61, 0.62, 1] : [1, 0.74, 0.5], dot.light, dot.size)
  return [fibers, rims, nodes, particles, sky, lights]
}

export function webgl(gl: WebGL2RenderingContext, scene: Scene): Renderer {
  const program = gl.createProgram()!
  const resources: (() => void)[] = [() => gl.deleteProgram(program)]
  const dispose = () => {
    for (const fn of resources.reverse()) fn()
    resources.length = 0
  }
  try {
    for (const [type, src] of [
      [gl.VERTEX_SHADER, vertex],
      [gl.FRAGMENT_SHADER, fragment],
    ] as const) {
      const shader = gl.createShader(type)!
      resources.push(() => gl.deleteShader(shader))
      gl.shaderSource(shader, src)
      gl.compileShader(shader)
      gl.attachShader(program, shader)
      if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS))
        throw Error(gl.getShaderInfoLog(shader) || 'Shader unavailable')
    }
    gl.linkProgram(program)
    if (!gl.getProgramParameter(program, gl.LINK_STATUS))
      throw Error(gl.getProgramInfoLog(program) || 'Cannot link 3D layer shaders')
    const uniform = (name: string) => gl.getUniformLocation(program, name)
    const uniforms = {
      rotation: uniform('rotation'),
      unit: uniform('unit'),
      lens: uniform('lens'),
      viewport: uniform('viewport'),
      offset: uniform('offset'),
      layers: uniform('layers'),
      density: uniform('density'),
      clockTime: uniform('clockTime'),
      stroke: uniform('stroke'),
      spacing: uniform('spacing'),
      crowded: uniform('crowded'),
      pass: uniform('pass'),
    }
    const parts = batches(scene).map((data, index) => {
      const vao = gl.createVertexArray()!
      const buffer = gl.createBuffer()!
      resources.push(() => {
        gl.deleteVertexArray(vao)
        gl.deleteBuffer(buffer)
      })
      gl.bindVertexArray(vao)
      gl.bindBuffer(gl.ARRAY_BUFFER, buffer)
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(data), gl.STATIC_DRAW)
      for (const [slot, n, at] of [
        [0, 4, 0],
        [1, 4, 4],
        [2, 2, 8],
        [3, 3, 10],
      ]) {
        gl.enableVertexAttribArray(slot)
        gl.vertexAttribPointer(slot, n, gl.FLOAT, false, 52, 4 * at)
      }
      return { vao, count: data.length / 13, mode: index < 2 ? gl.LINES : gl.POINTS }
    })
    gl.bindVertexArray(null)
    gl.bindBuffer(gl.ARRAY_BUFFER, null)
    return {
      draw(f, s, time) {
        const { m, w, h } = f
        gl.viewport(0, 0, gl.drawingBufferWidth, gl.drawingBufferHeight)
        gl.useProgram(program)
        gl.clearColor(0, 0, 0, 0)
        gl.depthMask(true)
        gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT)
        // The translucent shell uses additive light, so both sides remain
        // visible. A depth buffer resolves overlapping bright node cores.
        gl.enable(gl.BLEND)
        gl.blendFuncSeparate(gl.ONE, gl.ONE, gl.ONE, gl.ONE_MINUS_SRC_ALPHA)
        gl.disable(gl.DEPTH_TEST)
        gl.uniformMatrix3fv(uniforms.rotation, false, [m[0], m[3], m[6], m[1], m[4], m[7], m[2], m[5], m[8]])
        gl.uniform2f(uniforms.viewport, w, h)
        gl.uniform2f(uniforms.offset, f.cx - w * 0.5, h * 0.5 - f.cy)
        gl.uniform1f(uniforms.unit, f.unit)
        gl.uniform1f(uniforms.density, f.ratio)
        gl.uniform1f(uniforms.lens, f.lens)
        gl.uniform1f(uniforms.stroke, weight(f))
        gl.uniform1f(uniforms.spacing, Number(f.kind === 'layers'))
        gl.uniform1f(uniforms.crowded, Math.abs(m[6]) ** 4)
        gl.uniform3f(uniforms.layers, s.first, s.last, s.active)
        gl.uniform1f(uniforms.clockTime, time)
        for (const i of [4, 5, 0, 1, 2, 3]) {
          if (i === 2) {
            gl.enable(gl.DEPTH_TEST)
            gl.depthFunc(gl.LEQUAL)
          }
          if (i === 3) {
            gl.disable(gl.DEPTH_TEST)
            if (time < 0) continue
          }
          gl.uniform1i(uniforms.pass, i)
          gl.bindVertexArray(parts[i].vao)
          gl.drawArrays(parts[i].mode, 0, parts[i].count)
        }
        gl.bindVertexArray(null)
      },
      dispose,
    }
  } catch (e) {
    dispose()
    throw e
  }
}

function weight(f: Frame) {
  return clamp(Math.min(f.w / 804, f.h / 312) ** 0.55, 0.58, 1.6) * Math.pow(f.scale, 0.39)
}
// The fallback projects the very same 3D geometry. Orbit, camera presets,
// zoom, layer picking and keyboard controls also work with WebGL disabled.
export function software(ctx: CanvasRenderingContext2D, scene: Scene): Renderer {
  const css = (color: Vec) => 'rgb(' + color.map((v) => Math.round(255 * v)).join(',') + ')'
  const colors = scene.planes.map(({ color }) => css(color))
  const cache = document.createElement('canvas')
  const brush = cache.getContext('2d')!
  let prevFrame: Frame | undefined, prevSettings: Settings | undefined
  function spot(c: CanvasRenderingContext2D, x: number, y: number, r: number, color: string, power: number) {
    const grad = c.createRadialGradient(x, y, 0, x, y, r)
    grad.addColorStop(0, color)
    grad.addColorStop(1, 'transparent')
    c.fillStyle = grad
    c.globalAlpha = clamp(power, 0, 1)
    c.fillRect(x - r, y - r, 2 * r, 2 * r)
  }
  function base(f: Frame, s: Settings) {
    const { w, h, ratio, project } = f
    cache.width = Math.round(w * ratio)
    cache.height = Math.round(h * ratio)
    brush.setTransform(ratio, 0, 0, ratio, 0, 0)
    brush.globalCompositeOperation = 'lighter'
    const stroke = weight(f)
    const power = (i: number) =>
      (i === s.active ? 1.5 : s.active >= 0 ? 0.36 : 1) * (i >= s.first && i <= s.last ? 1 : 0.62)
    for (const star of scene.stars) {
      const p = project(star.p)
      brush.globalAlpha = star.light
      brush.fillStyle = star.p[0] < 0 ? '#99a2ff' : '#ffb799'
      brush.fillRect(p.x, p.y, star.size, star.size)
    }
    for (const link of scene.strands) {
      const p = project(link.a)
      brush.globalAlpha = clamp(
        link.light *
          power(link.layer ?? link.from) *
          (0.86 + p.depth * 0.36) *
          (f.kind === 'orbit' ? 1 : 0.6),
        0,
        1,
      )
      brush.lineWidth = stroke * 0.85
      brush.strokeStyle = link.color ? css(link.color) : colors[link.from]
      brush.beginPath()
      brush.moveTo(p.x, p.y)
      const segments = link.straight ? 1 : 7
      for (let j = 1; j <= segments; j++) {
        const end = project(along(link.a, link.b, j / segments))
        brush.lineTo(end.x, end.y)
      }
      brush.stroke()
    }
    for (let i = 0; i < scene.planes.length; i++) {
      const plane = scene.planes[i],
        color = colors[i],
        active = s.active === i
      if (!plane.rim.length) continue
      const center = project(plane.center)
      spot(
        brush,
        center.x,
        center.y,
        plane.radius * f.unit * center.k * 1.35,
        color,
        active ? 0.13 : 0.023 * power(i),
      )
      brush.beginPath()
      for (const point of plane.rim) {
        const p = project(point)
        brush.lineTo(p.x, p.y)
      }
      brush.closePath()
      brush.strokeStyle = active ? '#ffeada' : color
      brush.globalAlpha = active ? 1 : power(i) * (f.kind === 'layers' ? 0.6 : 0.32)
      brush.lineWidth = active ? 1.65 : 0.86
      brush.stroke()
      for (const node of plane.points) {
        const p = project(node.p)
        const r = node.size * stroke * p.k * (active && node.layer !== -2 ? 1.5 : 1)
        const light = clamp(node.light * power(node.layer ?? i) * (0.9 + p.depth * 0.38), 0, 1)
        const nodeColor = node.color ? css(node.color) : color
        if (r > 1.17 || (active && !node.color)) spot(brush, p.x, p.y, r * 4.9, nodeColor, 0.27 * light)
        brush.globalAlpha = light
        brush.fillStyle = r > 1.4 || (active && !node.color) ? '#fff0dd' : nodeColor
        brush.beginPath()
        brush.arc(p.x, p.y, r, 0, 2 * Math.PI)
        brush.fill()
      }
    }
  }
  return {
    draw(f, s, time) {
      if (prevFrame !== f || prevSettings !== s) {
        base(f, s)
        prevFrame = f
        prevSettings = s
      }
      ctx.setTransform(1, 0, 0, 1, 0, 0)
      ctx.globalAlpha = 1
      ctx.clearRect(0, 0, cache.width, cache.height)
      ctx.drawImage(cache, 0, 0)
      if (time < 0) return
      ctx.setTransform(f.ratio, 0, 0, f.ratio, 0, 0)
      for (const strand of scene.strands) {
        if (strand.phase === undefined) continue
        const u = (time * 0.32 + strand.phase) % 1
        const p = f.project(along(strand.a, strand.b, u))
        spot(ctx, p.x, p.y, 5 * p.k, colors[strand.from], 2.65 * u * (1 - u))
        ctx.globalAlpha = 4 * u * (1 - u)
        ctx.fillStyle = '#ffefd5'
        ctx.beginPath()
        ctx.arc(p.x, p.y, 1.14 * p.k, 0, 2 * Math.PI)
        ctx.fill()
      }
    },
    dispose() {
      cache.width = cache.height = 1
    },
  }
}
