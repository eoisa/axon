import { useState, type ReactNode } from 'react'
import { ArrowRight, CircleDot, Grid3X3, Scan, Layers3, Waypoints, RotateCcw } from 'lucide-react'
import { LayerPicker } from './Architecture'
import { Matrix } from './Matrix'
import type { Capture, Settings } from './capture'
import { routes, tokenLabel, number, value, type Network } from './records'
import { clamp } from '../neural'
import './signals.css'

type Props = {
  c: Capture
  view: Network
  layer: number
  inspect: (i: number) => void
  stream: number
  setStream: (i: number) => void
}
const modes = [
  ['heads', 'Head outputs', Layers3],
  ['attention', 'Attention map', Grid3X3],
  ['tokens', 'Attribution', Scan],
  ['experts', 'Experts', Waypoints],
  ['channels', 'Activations', CircleDot],
] as const
type Mode = (typeof modes)[number][0]

function prefix(c: Capture, i: number) {
  const pos = c.trace.positions[i]
  return pos ? '#' + i + ' ' + tokenLabel(pos.token) : 'No input'
}
function Index({
  name,
  n,
  chosen,
  select,
}: {
  name: string
  n: number
  chosen: number
  select: (i: number) => void
}) {
  return (
    <select className="lab-mini" aria-label={name} value={chosen} onChange={(e) => select(+e.target.value)}>
      {Array.from({ length: n }, (_, i) => (
        <option value={i} key={i}>
          {name} {i}
        </option>
      ))}
    </select>
  )
}
function Repeat({ c, change, children }: { c: Capture; change: Partial<Settings>; children: ReactNode }) {
  return c.offline ? null : (
    <button
      type="button"
      className="secondary"
      disabled={!c.trace.end || c.busy}
      onClick={() => void c.repeat(change)}
      title="Rerun the recorded prompt with this measurement"
    >
      <RotateCcw size={14} />
      {children}
    </button>
  )
}
function Empty({ children }: { children: ReactNode }) {
  return <div className="signal-empty">{children}</div>
}
function ranked(
  values: (number | undefined | null)[],
  format: (i: number) => string,
  select: (i: number) => void,
  current: number,
  percent = false,
) {
  const entries = values
    .flatMap((v, i) => (v == null ? [] : [{ v, i }]))
    .sort((a, b) => Math.abs(b.v) - Math.abs(a.v))
  const max = Math.abs(entries[0]?.v ?? 0)
  return (
    <div className="signal-list">
      {entries.slice(0, 8).map(({ i, v }) => (
        <button type="button" aria-pressed={i === current} key={i} onClick={() => select(i)}>
          <span>{format(i)}</span>
          <i>
            <b
              style={{
                width: (100 * Math.abs(v)) / (max || 1) + '%',
                background: v < 0 ? '#84b4ff' : undefined,
              }}
            />
          </i>
          <code>{percent ? (100 * v).toFixed(2) + '%' : value(v, 5)}</code>
        </button>
      ))}
      {!entries.length && <p>No measurements at this position.</p>}
    </div>
  )
}

export function Signals(props: Props) {
  const { c, view, layer, inspect } = props
  const [mode, pick] = useState<Mode>(
    c.trace.attention
      ? 'attention'
      : c.trace.attribution
        ? 'tokens'
        : c.trace.prompt?.heads
          ? 'heads'
          : view.config.experts
            ? 'experts'
            : c.trace.prompt?.focus_layer != null
              ? 'channels'
              : 'heads',
  )
  const attentionBlocks = view.layers.filter((b) => !!b.heads && b.heads <= 1024)
  const [head, setHead] = useState(0)
  const attn = !!view.layers[layer].heads
  const single = c.trace.attention?.layer
  const target = attn ? layer : (single ?? attentionBlocks[0]?.index)
  const useLayer = (i: number) => {
    inspect(i)
    setHead(0)
  }
  return (
    <div className="signals">
      <div className="lab-head">
        <div className="signal-nav" role="group" aria-label="Measurement type">
          {modes
            .filter(([k]) => k !== 'experts' || !!view.config.experts)
            .map(([k, label, Icon]) => (
              <button
                type="button"
                key={k}
                aria-pressed={k === mode}
                onClick={() => {
                  pick(k)
                  if (k === 'attention' && single != null && single !== layer) useLayer(single)
                  if (k === 'channels' && c.trace.prompt?.focus_layer != null)
                    inspect(c.trace.prompt.focus_layer)
                }}
              >
                <Icon size={14} />
                {label}
              </button>
            ))}
        </div>
        <LayerPicker {...{ view, layer, inspect: useLayer }} />
      </div>
      {mode === 'tokens' ? (
        <Impact {...props} />
      ) : mode === 'experts' ? (
        <Experts {...props} />
      ) : mode === 'channels' ? (
        <Channels {...props} />
      ) : target == null ? (
        <Empty>No blocks have declared attention head counts.</Empty>
      ) : !attn ? (
        <Empty>
          <h3>Layer {layer} has no declared query heads</h3>
          <span>Choose an attention block to inspect its measured activity.</span>
          <button type="button" className="link" onClick={() => useLayer(target)}>
            Inspect layer {target}
            <ArrowRight size={14} />
          </button>
        </Empty>
      ) : mode === 'heads' ? (
        <HeadOutputs {...props} head={head} setHead={setHead} map={() => pick('attention')} />
      ) : (
        <Attention {...props} head={head} setHead={setHead} />
      )}
    </div>
  )
}

type HeadProps = Props & { head: number; setHead: (n: number) => void }
function HeadOutputs({ c, layer, view, head, setHead, map }: HeadProps & { map: () => void }) {
  const count = view.layers[layer].heads!
  const h = Math.min(count - 1, head)
  const positions = c.trace.positions
  const site = positions.find((p) => p.pass.head_sites?.[layer])?.pass.head_sites?.[layer]
  const get = (x: number, y: number) => positions[x]?.heads?.[layer]?.[y]
  if (!c.trace.prompt?.heads || !site)
    return (
      <Empty>
        <h3>Output magnitude by attention head</h3>
        <span>
          {c.trace.prompt?.heads
            ? 'No supported head boundary was exposed for this layer.'
            : 'Capture one RMS value per query head at each measured position.'}
        </span>
        {!c.trace.prompt?.heads && (
          <Repeat c={c} change={{ heads: true }}>
            Rerun with head outputs
          </Repeat>
        )}
      </Empty>
    )
  return (
    <div className="signal-grid">
      <Matrix
        title={'Head output RMS · L' + layer}
        cols={positions.length}
        rows={count}
        selected={[c.at, h]}
        get={get}
        choose={(x, y) => {
          c.seek(x)
          setHead(y)
        }}
        describe={(x, y) => 'Head ' + y + ' · ' + prefix(c, x)}
        horizontal={'Input 0 – ' + c.last}
        vertical={'Head 0 – ' + (count - 1)}
      >
        <Index name="Head" n={count} chosen={h} select={setHead} />
      </Matrix>
      <section>
        <h3>Strongest outputs</h3>
        <p>
          {prefix(c, c.at)} · {count} heads × {site[0]} channels ·{' '}
          {site[1] === 'projection_input'
            ? 'projection input'
            : site[1] === 'attn_pregate'
              ? 'before gating'
              : 'mixed values'}
        </p>
        {ranked(
          Array.from({ length: count }, (_, i) => get(c.at, i)),
          (i) => 'Head ' + i,
          setHead,
          h,
        )}
        <small>
          Each cell measures output magnitude. The map shows how the head distributes attention across keys.
        </small>
        <button type="button" className="link" onClick={map}>
          Inspect attention weights <ArrowRight size={14} />
        </button>
      </section>
    </div>
  )
}

function Attention({ c, layer, inspect, head, setHead }: HeadProps) {
  const { attention: a, weights } = c.trace
  const [chosen, setKey] = useState<number>()
  if (!a || !a.available || !weights || a.layer !== layer)
    return (
      <Empty>
        <h3>Attention map · L{layer}</h3>
        <span>
          {a && a.layer === layer && !a.available
            ? a.message
            : 'Replay the recorded input and generated prefix in one pass. Inspect the distribution from each query to earlier keys.'}
        </span>
        {a && a.layer !== layer && (
          <button type="button" className="link" onClick={() => inspect(a.layer)}>
            Show captured layer {a.layer}
          </button>
        )}
        <Repeat c={c} change={{ attention_layer: layer, heads: true }}>
          Rerun with attention map
        </Repeat>
      </Empty>
    )
  const { keys: n, first, heads } = a
  const h = Math.min(head, heads - 1)
  const get = (k: number, q: number) =>
    q < first || k > q ? null : weights[((q - first) * heads + h) * n + k]
  const query = clamp(c.at, first, n - 1)
  const values = Array.from({ length: n }, (_, k) => get(k, query))
  const current =
    chosen == null || chosen > query ? values.indexOf(Math.max(...values.map((v) => v ?? 0))) : chosen
  return (
    <div className="signal-grid">
      <Matrix
        title={'Attention weights · L' + layer}
        cols={n}
        rows={n - first}
        selected={[current, query - first]}
        get={(x, y) => get(x, y + first)}
        choose={(k, i) => {
          c.seek(i + first)
          setKey(Math.min(k, i + first))
        }}
        describe={(k, i) => 'Query ' + (i + first) + ' → Key ' + prefix(c, k)}
        horizontal={'Key 0 – ' + (n - 1)}
        vertical={first === n - 1 ? 'Only query ' + first : 'Query ' + first + ' – ' + (n - 1)}
        max={1}
      >
        <Index name="Head" n={heads} chosen={h} select={setHead} />
      </Matrix>
      <section>
        <h3>Top keys · Head {h}</h3>
        <p>
          Query {prefix(c, query)} · {n - first} of {n} query rows
        </p>
        {ranked(values, (i) => prefix(c, i), setKey, current, true)}
        <small>
          {a.source} replay.{' '}
          {a.scores_match
            ? 'Final scores matched exactly.'
            : a.token_match
              ? 'Same final prediction. Full scores differ.'
              : 'The final prediction differs from the original trace.'}{' '}
          Values describe this replay.
        </small>
        {c.at < first && <small>Position {c.at} is unavailable. Showing the first recorded query.</small>}
      </section>
    </div>
  )
}

function Impact({ c }: Props) {
  const a = c.trace.attribution
  const [from, setFrom] = useState<number | null>(null)
  const [count, resize] = useState(16)
  const step = c.current?.prediction?.step ?? 0
  const offset = from == null ? null : Math.min(from, (c.trace.prompt?.tokens.length || 1) + step - 1)
  return (
    <div className="signal-grid">
      <section>
        <div className="lab-head">
          <h3>Token attribution</h3>
          {a?.available && (
            <button type="button" className="link" onClick={() => c.seek(a.prefix - 1)}>
              Prediction {a.step + 1} ·{' '}
              {tokenLabel(c.trace.steps[a.step].forced ?? c.trace.steps[a.step].next[0])}
            </button>
          )}
        </div>
        {a?.available ? (
          <>
            <div className="signal-impact">
              {a.rows.map(([i, d, lp, top]) => {
                const max = Math.max(1e-10, ...a.rows.map((r) => Math.abs(r[1])))
                return (
                  <button
                    key={i}
                    type="button"
                    aria-pressed={i === c.at}
                    onClick={() => c.seek(i)}
                    title={
                      'With this token omitted, log probability ' +
                      value(lp, 6) +
                      (top ? ' · target ranked first' : ' · target did not rank first')
                    }
                  >
                    <span>{prefix(c, i)}</span>
                    <i>
                      <b
                        style={{
                          width: (50 * Math.abs(d)) / max + '%',
                          left: d < 0 ? undefined : '50%',
                          right: d < 0 ? '50%' : undefined,
                          background: d < 0 ? '#84b4ff' : undefined,
                        }}
                      />
                    </i>
                    <code>
                      {d > 0 ? '+' : ''}
                      {value(d, 4)}
                    </code>
                  </button>
                )
              })}
            </div>
            <div className="matrix-axis">
              <span>Blue · decreased</span>
              <span>Orange · increased</span>
            </div>
          </>
        ) : (
          <Empty>
            <h3>Which inputs influenced the prediction?</h3>
            <span>
              {a && !a.available
                ? a.message
                : 'Select a prediction on the timeline and measure how its score changes when one input at a time is removed.'}
            </span>
          </Empty>
        )}
      </section>
      <section>
        <h3>Leave one out</h3>
        {a?.available && (
          <p>
            Baseline probability {(Math.exp(a.baseline) * 100).toFixed(3)}% · {a.prefix} inputs.{' '}
            {a.top ? 'The replay chose the same token.' : 'The replay chose a different token.'}
          </p>
        )}
        <small>
          Bars show the target’s log probability with all inputs minus its log probability after deletion. A
          positive value means the token supported this prediction. Deletion also shifts positions and can
          disrupt template syntax.
        </small>
        {!c.offline && (
          <>
            <div className="signal-tools">
              <select
                aria-label="Omissions"
                className="lab-mini"
                value={count}
                onChange={(e) => resize(+e.target.value)}
              >
                {[4, 8, 16, 32].map((n) => (
                  <option key={n} value={n}>
                    {n} positions
                  </option>
                ))}
              </select>
              <select
                className="lab-mini"
                aria-label="Start omissions at"
                value={offset ?? ''}
                onChange={(e) => setFrom(e.target.value === '' ? null : +e.target.value)}
              >
                <option value="">From end</option>
                {c.trace.positions.slice(0, (c.trace.prompt?.tokens.length ?? 0) + step).map((_, i) => (
                  <option key={i} value={i}>
                    {prefix(c, i)}
                  </option>
                ))}
              </select>
            </div>
            <Repeat c={c} change={{ target_step: step, attribute: count, attribute_from: offset }}>
              Rerun for prediction {step + 1}
            </Repeat>
            <small>Each omission adds one forward pass. Use the timeline to change the prediction.</small>
          </>
        )}
      </section>
    </div>
  )
}

function Experts({ c, view, layer }: Props) {
  const { experts, top_k, streams } = view.config
  const [selection, choose] = useState<number>()
  const [order, sort] = useState<'visits' | 'mass' | 'id'>('visits')
  const [page, show] = useState(0)
  const data = c.trace.positions.map((p) => routes(p.cells[layer], top_k || 0, streams))
  const weights = data.map((row) => new Map(row.map((e) => [e.id, e.weight])))
  const n = data.filter((r) => r.length > 0).length
  const entries = new Map<number, { id: number; visits: number; mass: number }>()
  for (const row of data)
    for (const e of row) {
      const it = entries.get(e.id) ?? { id: e.id, visits: 0, mass: 0 }
      it.visits++
      it.mass += e.weight
      entries.set(e.id, it)
    }
  const items = [...entries.values()].sort((a, b) =>
    order === 'id' ? a.id - b.id : b[order] - a[order] || a.id - b.id,
  )
  if (!items.length || !experts)
    return (
      <Empty>
        <h3>No routing history at L{layer}</h3>
        <span>Choose an expert block with measured router selections. Missing data stays blank.</span>
      </Empty>
    )
  const start = clamp(page, 0, Math.floor((items.length - 1) / 32)) * 32
  const shown = items.slice(start, start + 32)
  const row = Math.max(
    0,
    shown.findIndex((r) => r.id === selection),
  )
  const id = shown[row].id
  const get = (x: number, y: number) => (weights[x]?.size ? (weights[x].get(shown[y].id) ?? 0) : null)
  return (
    <div className="signal-grid">
      <section>
        <Matrix
          title={'Expert routing · L' + layer}
          rows={shown.length}
          cols={data.length}
          selected={[c.at, row]}
          choose={(x, y) => {
            choose(shown[y].id)
            c.seek(x)
          }}
          get={get}
          describe={(x, y) => 'Expert ' + shown[y].id + ' · ' + prefix(c, x)}
          horizontal={'Input 0 – ' + c.last}
          vertical={'Rank ' + (start + 1) + ' – ' + (start + shown.length)}
        >
          <select
            className="lab-mini"
            aria-label="Expert order"
            value={order}
            onChange={(e) => {
              sort(e.target.value as typeof order)
              show(0)
            }}
          >
            <option value="visits">Visits</option>
            <option value="mass">Weight sum</option>
            <option value="id">Expert ID</option>
          </select>
        </Matrix>
        <div className="lab-head">
          <small>
            {items.length} of {experts} experts selected across {n} positions
          </small>
          <div className="signal-tools">
            <button type="button" className="link" disabled={!start} onClick={() => show(start / 32 - 1)}>
              Previous
            </button>
            <button
              type="button"
              className="link"
              disabled={start + 32 >= items.length}
              onClick={() => show(start / 32 + 1)}
            >
              Next
            </button>
          </div>
        </div>
      </section>
      <section>
        <h3>Expert {id}</h3>
        <p>
          {shown[row].visits} of {n} visits · mean weight {value(shown[row].mass / shown[row].visits, 5)} when
          selected
        </p>
        {ranked(
          weights.map((w) => w.get(id)),
          (i) => prefix(c, i),
          c.seek,
          c.at,
          true,
        )}
        <small>
          Each row is one selected expert. A dark cell is zero weight in a recorded router decision. Missing
          positions are blank. Frequencies describe this trace only.
        </small>
      </section>
    </div>
  )
}

function Channels({ c, view, layer, inspect, stream, setStream }: Props) {
  const [index, select] = useState(0)
  const focus = c.trace.prompt?.focus_layer
  if (focus == null || focus !== layer)
    return (
      <Empty>
        <h3>Residual activation heatmap · L{layer}</h3>
        <span>
          Capture the full residual for one block to see its signed coordinates across input positions.
        </span>
        {focus != null && (
          <button type="button" className="link" onClick={() => inspect(focus)}>
            Inspect recorded layer {focus}
          </button>
        )}
        <Repeat c={c} change={{ focus_layer: layer }}>
          Rerun with full residual
        </Repeat>
      </Empty>
    )
  const width = view.width
  const offset = stream * width
  const start = Math.floor(index / 64) * 64
  const rows = Math.min(64, width - start)
  const get = (x: number, y: number) => c.trace.positions[x]?.vector?.[offset + start + y]
  const vector = c.current?.vector?.subarray(offset, offset + width)
  return (
    <div className="signal-grid">
      <section>
        <Matrix
          title={'Signed activation · L' + layer}
          cols={c.trace.positions.length}
          rows={rows}
          selected={[c.at, index - start]}
          get={get}
          signed
          choose={(x, y) => {
            c.seek(x)
            select(start + y)
          }}
          describe={(x, y) => 'x[' + (start + y) + '] · ' + prefix(c, x)}
          horizontal={'Input 0 – ' + c.last}
          vertical={'Channel ' + start + ' – ' + (start + rows - 1)}
        >
          {view.config.streams > 1 && (
            <Index name="Stream" n={view.config.streams} chosen={stream} select={setStream} />
          )}
        </Matrix>
        <div className="chat-scrub">
          <input
            type="range"
            min={0}
            max={width - 1}
            aria-label="Residual channel"
            value={index}
            onChange={(e) => select(+e.target.value)}
          />
          <code>x[{index}]</code>
        </div>
      </section>
      <section>
        <h3>Largest magnitudes</h3>
        <p>
          {number(width)} channels · {prefix(c, c.at)}
        </p>
        {ranked(vector ? Array.from(vector) : [], (i) => 'x[' + i + ']', select, index)}
        <small>
          Each page shows up to 64 channels with its own symmetric color range. Click a value to jump to that
          coordinate.
        </small>
      </section>
    </div>
  )
}
