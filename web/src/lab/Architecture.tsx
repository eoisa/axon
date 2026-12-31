import { ActiveNetwork } from './agent'
import { useContext, useEffect, useMemo, useState } from 'react'
import {
  ArrowDown,
  ArrowDownLeft,
  ArrowLeft,
  ArrowRight,
  ArrowUp,
  Box,
  ChevronLeft,
  ChevronRight,
  Database,
  Focus,
  Layers3,
  Search,
} from 'lucide-react'
import { api, errorText } from '../data'
import { IconButton } from '../common'
import { clamp } from '../neural'
import {
  bytes,
  number,
  value,
  roleName,
  mixerNames,
  type Block,
  type Network,
  type Tensor,
  type Tile,
} from './records'

type LayerProps = { view: Network; layer: number; inspect: (i: number) => void }
export function LayerPicker({ view, layer, inspect }: LayerProps) {
  return (
    <div className="lab-picker">
      <IconButton title="Inspect preceding block" disabled={!layer} onClick={() => inspect(layer - 1)}>
        <ChevronLeft size={15} />
      </IconButton>
      <select aria-label="Inspected decoder block" value={layer} onChange={(e) => inspect(+e.target.value)}>
        {view.layers.map((b) => (
          <option key={b.index} value={b.index}>
            Layer {b.index}
          </option>
        ))}
      </select>
      <IconButton
        title="Inspect following block"
        disabled={layer === view.depth - 1}
        onClick={() => inspect(layer + 1)}
      >
        <ChevronRight size={15} />
      </IconButton>
    </div>
  )
}

export function Legend({
  view,
  layer,
  isolated,
  toggle,
}: {
  view: Network
  layer: number
  isolated: boolean
  toggle: () => void
}) {
  const blocks = isolated ? [view.layers[layer]] : view.layers
  const headCap = blocks.some(
    (b) => (b.heads || 0) * view.depth > 22000 || (b.kv_heads || 0) * view.depth > 22000,
  )
  return (
    <div className="lab-legend">
      <button type="button" className="link" aria-pressed={isolated} onClick={toggle}>
        {isolated ? <Layers3 size={14} /> : <Focus size={14} />}
        {isolated ? 'All layers' : 'Isolate L' + layer}
      </button>
      {isolated ? (
        <span>
          {blocks[0].tensors} tensors · L{layer}
        </span>
      ) : null}
      {(['attention', 'state', 'hybrid', 'unknown'] as const).map((m) => {
        const n = blocks.filter((b) => b.mixer === m).length
        return n ? (
          <span key={m}>
            <i className={'lab-key ' + m} />
            {n} {mixerNames[m].toLowerCase()}
          </span>
        ) : null
      })}
      <span>
        <i className="lab-key mlp" />
        {blocks.some((b) => b.ffn === 'experts') ? 'Feed-forward & experts' : 'Feed-forward'}
      </span>
      <span>
        <i className="lab-key residual" />
        {view.config.streams} residual {view.config.streams > 1 ? 'streams' : 'stream'}
      </span>
      {blocks.some((b) => b.kv_source != null) && (
        <span>
          <i className="lab-key shared-kv" />
          Shared KV
        </span>
      )}
      {(headCap || (view.config.experts || 0) * view.depth > 40000) && (
        <span>Large inner groups collapsed</span>
      )}
    </div>
  )
}
function mixer(b: Block) {
  if (b.windowed != null && b.mixer === 'attention')
    return b.windowed ? 'Local attention' : 'Global attention'
  return mixerNames[b.mixer]
}

export function Architecture({
  view,
  layer,
  inspect,
  open,
  selected,
}: LayerProps & {
  open: (t?: Tensor) => void
  selected?: Tensor
}) {
  const b = view.layers[layer],
    c = view.config
  const records = view.tensors.filter((t) => t.layer === layer)
  const first = (...roles: string[]) =>
    roles
      .map(
        (r) => records.find((t) => t.role === r && t.shape.length >= 2) ?? records.find((t) => t.role === r),
      )
      .find(Boolean)
  const recurrent = b.mixer === 'state'
  const projections = b.roles.qkv
    ? records.some((t) => t.role === 'qkv' && t.name.includes('qkv_gate'))
      ? 'Packed QKV + gate'
      : 'Packed QKV'
    : b.roles.query && b.roles.key && b.roles.value
      ? 'Separate Q / K / V'
      : null
  const experts = b.ffn === 'experts'
  return (
    <section className="lab-inspect">
      <div className="lab-head">
        <h2>Block anatomy</h2>
        <LayerPicker {...{ view, layer, inspect }} />
      </div>
      <div className="lab-atlas">
        <div className="lab-path-title">
          <span>Residual input</span>
          <code>
            {number(view.width)} × {c.streams}
          </code>
        </div>
        <div className="lab-path">
          <button
            type="button"
            className={'lab-component ' + b.mixer}
            onClick={() => open(first(...(recurrent ? ['state', 'qkv'] : ['query', 'qkv', 'attention'])))}
          >
            <span>
              <i className={'lab-key ' + b.mixer} />
              {mixer(b)}
            </span>
            <small>
              {recurrent
                ? (b.roles.state || 0) + ' state tensors'
                : b.heads
                  ? b.heads + ' query' + (b.kv_heads ? ' · ' + b.kv_heads + ' KV' : '') + ' heads'
                  : 'Inspect projections'}
            </small>
            {projections && <small>{projections}</small>}
          </button>
          {b.kv_source != null && (
            <button className="lab-kv" onClick={() => inspect(b.kv_source!)}>
              <ArrowDownLeft size={14} />
              KV from layer {b.kv_source}
            </button>
          )}
          <ArrowDown size={16} />
          <button
            type="button"
            className="lab-component feed"
            onClick={() => open(first('router', 'experts', 'mlp'))}
          >
            <span>
              <i className="lab-key mlp" />
              {experts ? 'Mixture of experts' : b.ffn === 'dense' ? 'Dense feed-forward' : 'Other tensors'}
            </span>
            <small>
              {experts
                ? (c.top_k && c.experts ? c.top_k + ' of ' + number(c.experts) + ' routed' : 'Routed') +
                  (b.roles.shared ? ' + shared' : '')
                : (b.roles.mlp || 0) + ' feed-forward tensors'}
            </small>
          </button>
        </div>
        <div className="lab-path-title">
          <span>Residual output</span>
          <code>
            {number(view.width)} × {c.streams}
          </code>
        </div>
      </div>
      <div className="lab-pairs">
        <div>
          <small>Layer storage</small>
          <strong>{bytes(b.bytes)}</strong>
        </div>
        <div>
          <small>Stored tensors</small>
          <strong>{number(b.tensors)}</strong>
        </div>
        <div>
          <small>Decoder blocks</small>
          <strong>{view.depth}</strong>
        </div>
        <div>
          <small>Additional blocks</small>
          <strong>{view.extra.length}</strong>
        </div>
      </div>
      {selected && (selected.layer === layer || selected.layer == null || selected.layer >= view.depth) && (
        <div className="lab-picked">
          <code>{selected.name}</code>
          <small>
            {selected.dtype} · {selected.shape.join(' × ')}
          </small>
        </div>
      )}
      <button className="secondary lab-go" onClick={() => open(selected)}>
        <Database size={15} />
        Explore tensors
        <ArrowDown size={14} />
      </button>
      <small>
        Outer points are stored tensors. Ring size reflects storage. Inner groups show declared heads and
        experts. Separate points at the ends represent embeddings, other global weights and any extra blocks.
        Isolate a layer or zoom in to select a tensor.
      </small>
    </section>
  )
}

function WeightWindow({ view, tensor }: { view: Network; tensor: Tensor }) {
  const axes = view.order === 'inner-first' ? tensor.shape : [...tensor.shape].reverse()
  const [width = 0, height = 1, ...outer] = axes,
    planes = outer.reduce((a, b) => a * b, 1)
  const [pos, setPos] = useState([0, 0, 0])
  const [x, y, z] = pos
  const [tile, setTile] = useState<Tile>()
  const [failed, fail] = useState('')
  const [point, setPoint] = useState([0, 0])
  const [u, v] = point
  const cols = 12,
    rows = 7
  useEffect(() => {
    let keep = true
    fail('')
    setTile(undefined)
    setPoint([0, 0])
    const q = new URLSearchParams({
      name: tensor.name,
      row: String(y),
      column: String(x),
      plane: String(z),
      rows: String(rows),
      columns: String(cols),
      revision: view.revision,
    })
    api<Tile>('/models/' + view.id + '/window?' + q)
      .then((data) => {
        if (!keep) return
        if (data.name !== tensor.name || data.layout !== view.layout) throw Error('Refresh the checkpoint')
        setTile(data)
      })
      .catch((err) => {
        if (keep) fail(errorText(err))
      })
    return () => {
      keep = false
    }
  }, [tensor, view, x, y, z])
  const network = useContext(ActiveNetwork)
  useEffect(() => {
    if (!network || !tile || tile.name !== tensor.name) return
    network.current.tile = {
      model: view.id,
      name: tensor.name,
      column: x,
      row: y,
      plane: z,
      rows: tile.values.length,
      columns: tile.values[0].length,
    }
    return () => {
      delete network.current.tile
    }
  }, [network, tile, view.id, tensor.name, x, y, z])
  const max = Math.max(1e-20, ...(tile?.values.flat().map(Math.abs) ?? []))
  const focus = tile?.values[v]?.[u]
  const move = (axis: number, to: number, limit: number) =>
    setPos((p) => p.map((a, i) => (i === axis ? clamp(to, 0, limit - 1) : a)))
  function input(label: string, axis: number, limit: number) {
    return (
      <label>
        {label}
        <input
          type="number"
          key={label + pos[axis]}
          defaultValue={pos[axis]}
          min={0}
          max={limit - 1}
          onKeyDown={(e) => {
            if (e.key === 'Enter') e.currentTarget.blur()
          }}
          onBlur={(e) => {
            if (e.target.value && e.target.validity.valid) move(axis, e.target.valueAsNumber, limit)
            else e.target.value = String(pos[axis])
          }}
        />
        <small>/ {number(limit - 1)}</small>
      </label>
    )
  }
  return (
    <div className="lab-weights">
      <div className="lab-head">
        <h3>Base weights</h3>
        <span className="lab-chip">
          {view.format === 'GGUF' ? 'Decoded' : 'Stored'} · {tensor.dtype}
        </span>
      </div>
      <div className="lab-offsets">
        {planes > 1 && input(planes === view.config.experts ? 'Expert' : 'Plane', 2, planes)}
        {input('Row', 1, height)}
        {input('Column', 0, width)}
      </div>
      {failed ? (
        <small role="alert">{failed}</small>
      ) : !tile ? (
        <small>Reading values…</small>
      ) : (
        <>
          <div
            className="lab-window"
            role="group"
            aria-label="Weight values"
            style={{ gridTemplateColumns: 'repeat(' + tile.values[0].length + ',minmax(0,1fr))' }}
          >
            {tile.values.map((line, i) =>
              line.map((n, j) => {
                const title = 'Row ' + (i + y) + ', column ' + (j + x) + ', value ' + n
                return (
                  <button
                    key={i + ',' + j}
                    type="button"
                    title={title}
                    aria-label={title}
                    aria-pressed={i === v && j === u}
                    tabIndex={i === v && j === u ? 0 : -1}
                    onClick={() => setPoint([j, i])}
                    onPointerEnter={(e) => {
                      if (e.pointerType === 'mouse') setPoint([j, i])
                    }}
                    onKeyDown={(e) => {
                      if (!['ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight'].includes(e.key)) return
                      e.preventDefault()
                      const col = clamp(
                        j + Number(e.key === 'ArrowRight') - Number(e.key === 'ArrowLeft'),
                        0,
                        line.length - 1,
                      )
                      const row = clamp(
                        i + Number(e.key === 'ArrowDown') - Number(e.key === 'ArrowUp'),
                        0,
                        tile.values.length - 1,
                      )
                      setPoint([col, row])
                      e.currentTarget
                        .parentElement!.querySelectorAll('button')
                        [row * line.length + col].focus()
                    }}
                    style={{
                      background:
                        'rgba(' +
                        (n < 0 ? '112,155,255,' : '255,143,93,') +
                        (0.04 + 0.96 * Math.sqrt(Math.abs(n) / max)) +
                        ')',
                    }}
                  />
                )
              }),
            )}
          </div>
          <div className="lab-window-nav">
            <IconButton title="Earlier columns" onClick={() => move(0, x - cols, width)} disabled={x === 0}>
              <ArrowLeft size={14} />
            </IconButton>
            <IconButton title="Earlier rows" onClick={() => move(1, y - rows, height)} disabled={y === 0}>
              <ArrowUp size={14} />
            </IconButton>
            <code title={String(focus)}>
              [{y + v}, {x + u}] {focus == null ? '' : value(focus, 7)}
            </code>
            <IconButton
              title="Later rows"
              onClick={() => move(1, y + rows, height)}
              disabled={y + rows >= height}
            >
              <ArrowDown size={14} />
            </IconButton>
            <IconButton
              title="Later columns"
              onClick={() => move(0, x + cols, width)}
              disabled={x + cols >= width}
            >
              <ArrowRight size={14} />
            </IconButton>
          </div>
          <small>
            Blue is negative. Orange is positive. Brightness scales with the square root of magnitude up to{' '}
            {value(max)} in this window. Columns follow the fastest storage axis.
          </small>
        </>
      )}
    </div>
  )
}

export function Inventory({
  view,
  layer,
  inspect,
  selected,
  select,
  offline,
  runtime,
}: LayerProps & {
  selected?: Tensor
  select: (v: Tensor) => void
  offline: boolean
  runtime?: (t: Tensor) => void
}) {
  const [search, filter] = useState('')
  const [scope, setScope] = useState('layer')
  const [page, setPage] = useState(0)
  const count = 8
  const all = useMemo(
    () =>
      view.tensors
        .filter(
          (t) =>
            scope === 'any' ||
            (scope === 'global' ? t.layer == null : t.layer === (scope === 'layer' ? layer : Number(scope))),
        )
        .filter((t) =>
          (t.name + ' ' + roleName(t.role) + ' ' + t.dtype)
            .toLowerCase()
            .includes(search.trim().toLowerCase()),
        ),
    [view, layer, scope, search],
  )
  const tensor =
    selected && all.includes(selected)
      ? selected
      : (all.find((t) => t.shape.length === 2 && t.shape[1] > 1) ?? all[0])
  useEffect(() => {
    if (!selected) return
    if (selected.layer == null) setScope('global')
    else if (selected.layer >= view.depth) setScope(String(selected.layer))
    else if (scope !== 'any') setScope('layer')
    if (!all.includes(selected)) filter('')
  }, [selected, view])
  useEffect(() => {
    setPage(Math.max(0, Math.floor((selected ? all.indexOf(selected) : 0) / count)))
  }, [all, selected])
  function choose(t: Tensor) {
    if (t.layer != null && t.layer < view.depth && t.layer !== layer) inspect(t.layer)
    select(t)
  }
  return (
    <div className="lab-inventory">
      <section>
        <div className="lab-head">
          <h3>
            <Database size={16} />
            Checkpoint tensors
          </h3>
          <small>
            {number(view.tensors.length)} total · {bytes(view.bytes)}
          </small>
        </div>
        <div className="lab-filters">
          <label>
            <Search size={14} />
            <input
              aria-label="Find a tensor"
              placeholder="Name, role or type"
              value={search}
              onChange={(e) => filter(e.target.value)}
            />
          </label>
          <select
            aria-label="Tensor scope"
            value={scope}
            onChange={(e) => {
              setScope(e.target.value)
              filter('')
            }}
          >
            <option value="layer">Layer {layer}</option>
            <option value="global">Global weights</option>
            {view.extra.map((b) => (
              <option value={b.index} key={b.index}>
                Extra block {b.index}
              </option>
            ))}
            <option value="any">All tensors</option>
          </select>
        </div>
        <div className="lab-records">
          {all.slice(page * count, (page + 1) * count).map((t) => (
            <button
              key={t.name}
              type="button"
              title={t.name}
              aria-pressed={t.name === tensor?.name}
              onClick={() => choose(t)}
            >
              <code>{t.name}</code>
              <span>{t.dtype}</span>
            </button>
          ))}
          {!all.length && <small>No tensors match this selection.</small>}
        </div>
        <div className="lab-paging">
          <IconButton title="Previous tensors" disabled={!page} onClick={() => setPage(page - 1)}>
            <ChevronLeft size={14} />
          </IconButton>
          <span>
            {all.length ? page * count + 1 : 0}–{Math.min(all.length, (page + 1) * count)} of{' '}
            {number(all.length)}
          </span>
          <IconButton
            title="More tensors"
            disabled={(page + 1) * count >= all.length}
            onClick={() => setPage(page + 1)}
          >
            <ChevronRight size={14} />
          </IconButton>
        </div>
      </section>
      {tensor && (
        <>
          <section>
            <div className="lab-head">
              <h3>
                <Box size={16} />
                {roleName(tensor.role)}
              </h3>
              <span className="lab-chip">Shard {tensor.shard}</span>
            </div>
            <code className="lab-name">{tensor.name}</code>
            <div className="lab-dims">
              {tensor.shape.map((n, i) => (
                <span key={i}>
                  <small>Axis {i}</small>
                  {number(n)}
                </span>
              ))}
            </div>
            <small>
              {view.order === 'inner-first' ? 'GGUF · fastest axis first' : 'Safetensors · fastest axis last'}{' '}
              · {bytes(tensor.bytes)}
            </small>
            <div className="lab-explain">
              {tensor.layer != null && tensor.layer >= view.depth && (
                <p>
                  This tensor belongs to a stored{' '}
                  {tensor.layer < view.depth + view.config.auxiliary ? 'prediction' : 'additional'} block
                  outside the main decoder.
                </p>
              )}
              {tensor.layer == null && view.config.tied && (
                <p>The checkpoint declares tied embedding and output weights.</p>
              )}
              <p>
                These are the checkpoint dimensions. Runtime operations can reshape or share the same storage.
              </p>
              <p>
                {number(view.elements)} scalar slots across this file set, including any auxiliary weights.
              </p>
            </div>
            {tensor.layer != null && tensor.layer < view.depth && tensor.layer !== layer && (
              <button className="link" onClick={() => inspect(tensor.layer!)}>
                Inspect layer {tensor.layer}
                <ArrowRight size={14} />
              </button>
            )}
            {runtime && (
              <button className="link" onClick={() => runtime(tensor)}>
                Find in execution
                <ArrowRight size={14} />
              </button>
            )}
          </section>
          <section>
            {offline ? (
              <>
                <h3>Metadata only</h3>
                <small>
                  Weight values stay on the computer that ran the model. Open this checkpoint in Studio to
                  inspect them.
                </small>
              </>
            ) : (
              <WeightWindow key={tensor.name} {...{ view, tensor }} />
            )}
          </section>
        </>
      )}
    </div>
  )
}
