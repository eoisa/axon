import { createContext, type RefObject } from 'react'
import type { Model } from '../data'
import type { ChatOptions } from './useChat'
import type { Settings } from './capture'

// Commands never need the user's prompt, generated text, measurements or weight values.
// Only the visible panel and weight window contribute to an Agent tools snapshot.
export type Controls = Omit<Settings, 'prompt'>
type Panel = {
  model: Model
  mode: 'stylized' | 'architecture' | 'live' | 'chat'
  chat?: ChatOptions
  layer: number
  revision?: string
  experiment: boolean
  controls: Controls
}
type Tile = {
  model: string
  name: string
  row: number
  column: number
  plane: number
  rows: number
  columns: number
}
export type AgentView = { panel?: Panel; tile?: Tile }
export const ActiveNetwork = createContext<RefObject<AgentView> | null>(null)

export function shareControls(s: Settings): Controls {
  const { device, profile, graph, tokens, run_id, input_format, focus_layer, coordinate, verify } = s
  return {
    device,
    profile,
    graph,
    tokens,
    run_id,
    input_format,
    focus_layer,
    coordinate,
    verify,
    heads: s.heads,
    attention_layer: s.attention_layer,
    attribute: s.attribute,
    attribute_from: s.attribute_from,
    target_step: s.target_step,
  }
}
export function quote(s: string) {
  return "'" + s.replaceAll("'", "'\\''") + "'"
}

export function networkCommands(snapshot: AgentView, model: Model | undefined, cli: string, api: string) {
  const panel = snapshot.panel
  const m = panel?.model ?? model
  if (!m) return
  const id = m.id
  const layer = panel?.layer ?? 0
  const revision = panel?.revision
  const url = api + '/models/' + id
  const inspect = {
    cli: cli + ' structure --model ' + id + ' --layer ' + layer,
    http: 'curl -fsS ' + url + '/structure',
    mcp: { model_id: id, layer },
  }
  let window
  if (snapshot.tile?.model === id) {
    const { name, row, column, plane, rows, columns } = snapshot.tile
    const coordinates = { row, column, plane, rows, columns }
    const query = new URLSearchParams({ name })
    for (const [k, v] of Object.entries(coordinates)) query.set(k, String(v))
    if (revision) query.set('revision', revision)
    window = {
      cli:
        cli +
        ' window --model ' +
        id +
        ' --tensor=' +
        quote(name) +
        Object.entries(coordinates)
          .map(([k, v]) => ' --' + k + ' ' + v)
          .join(''),
      http: 'curl -fsS ' + quote(url + '/window?' + query),
      mcp: { model_id: id, tensor: name, ...coordinates },
    }
  }
  const s: Controls = panel?.controls ?? {
    input_format: 'auto',
    tokens: 16,
    run_id: null,
    device: 'auto',
    profile: 'auto',
    graph: true,
    coordinate: 0,
    focus_layer: null,
    verify: false,
  }
  const valid =
    Number.isInteger(s.tokens) &&
    s.tokens >= 1 &&
    s.tokens <= 192 &&
    Number.isInteger(s.coordinate) &&
    s.coordinate >= 0 &&
    s.coordinate < m.width
  const canTrace = m.traceable ?? m.ready
  const isLive = panel?.mode === 'live'
  const editing = m.ready && !panel?.experiment && (!panel || panel.mode === 'stylized')
  let trace
  if (canTrace && valid) {
    const example = 'Name a planet.'
    const fields = ['--model', id, '--tokens', s.tokens, '--coordinate', s.coordinate]
    if (s.run_id) fields.push('--run', s.run_id)
    if (s.focus_layer != null) fields.push('--focus-layer', s.focus_layer)
    if (s.input_format !== 'auto') fields.push('--input-format', s.input_format)
    if (s.device !== 'auto') fields.push('--device', s.device)
    if (s.profile !== 'auto') fields.push('--profile', s.profile)
    if (!s.graph) fields.push('--no-graph')
    if (s.verify) fields.push('--verify')
    if (s.heads) fields.push('--heads')
    if (s.attention_layer != null) fields.push('--attention-layer', s.attention_layer)
    if (s.attribute) {
      fields.push('--attribute', s.attribute, '--target-step', s.target_step ?? 0)
      if (s.attribute_from != null) fields.push('--attribute-from', s.attribute_from)
    }
    const body = JSON.stringify({ model_id: id, revision, prompt: example, ...s })
    trace = {
      cli: "printf '%s' " + quote(example) + ' | ' + cli + ' trace ' + fields.join(' ') + ' --stream',
      http:
        'curl -fsSN ' + api + "/trace -H 'Content-Type: application/json' -H 'X-Axon: 1' -d " + quote(body),
      mcp: {
        model_id: id,
        prompt: example,
        layer,
        tokens: Math.min(48, s.tokens),
        coordinate: s.coordinate,
        input_format: s.input_format,
        run_id: s.run_id,
        device: s.device,
        verify: s.verify,
        heads: s.heads,
        attention_layer: s.attention_layer,
        attribute: s.attribute,
        attribute_from: s.attribute_from,
        target_step: Math.min(s.target_step ?? 0, 47),
      },
    }
  }
  let chat
  if (canTrace && panel?.mode === 'chat' && panel.chat) {
    const { context, tokens, sampling, run_id, device, input_format } = panel.chat
    const base = {
      model_id: id,
      messages: [{ role: 'user', content: 'Name a planet.' }],
      context,
      tokens,
      run_id,
      device,
      input_format,
    }
    const flags = [
      '--model',
      id,
      '--context',
      context,
      '--tokens',
      tokens,
      '--sampling',
      sampling,
      '--device',
      device,
      '--input-format',
      input_format,
    ]
    if (run_id) flags.push('--run', run_id)
    chat = {
      cli: cli + ' chat ' + flags.join(' ') + ' --interactive',
      http:
        'curl -fsSN ' +
        api +
        "/chat -H 'Content-Type: application/json' -H 'X-Axon: 1' -d " +
        quote(JSON.stringify({ ...base, sampling, revision })),
      mcp: base,
    }
  }
  return { inspect, window, trace, canTrace, editing, isLive, layer, chat }
}
