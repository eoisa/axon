import { useEffect, useMemo, useState } from 'react'
import { ArrowLeft, ArrowRight, ChevronLeft, ChevronRight, Database, Search, Waypoints } from 'lucide-react'
import { IconButton } from '../common'
import { number, type Network, type Position } from './records'
import { type Index, type Edge } from './execution'

type Props = {
  db: Index
  view: Network
  at: Position
  layer: number
  id: number
  choose: (id: number) => void
  back?: () => void
  weights: (name: string) => void
  initial?: string
}
function name(db: Index, id: number) {
  const node = db.graph.nodes[id]
  return node?.[0] || node?.[1] || '#' + id
}
export function GraphWalk({ db, view, at, layer, id, choose, back, weights, initial }: Props) {
  const { graph: g } = db,
    nodes = g.nodes,
    module = g.kind === 'modules',
    mlx = module && nodes[0]?.[7] === 'MLX • Metal'
  const node = nodes[id]
  const [query, filter] = useState(initial || '')
  const [scope, setScope] = useState('all')
  const [page, go] = useState(0)
  const count = 7
  const hits = useMemo(() => {
    const ids =
      scope === 'layer'
        ? db.groups[layer]
        : scope === 'globals'
          ? db.globals
          : scope === 'sources'
            ? db.sources
            : scope === 'calls'
              ? db.order
              : [...db.order, ...db.sources]
    const q = query.trim().toLowerCase()
    return !q
      ? ids
      : ids.filter(
          (i) =>
            '#' + i === q || (nodes[i][0] + ' ' + nodes[i][1] + ' ' + nodes[i][2]).toLowerCase().includes(q),
        )
  }, [nodes, db, layer, query, scope])
  useEffect(() => {
    go(0)
  }, [scope, query, layer])
  useEffect(() => {
    if (initial) {
      filter(initial)
      setScope('all')
    }
  }, [initial])
  const inputs = node[4].map((id, slot) => ({ id, slot })).filter((v) => v.id >= 0)
  const links = (title: string, edges: Edge[], incoming: boolean) => (
    <div className="lab-links">
      <h3>
        <span className={'lab-key ' + (incoming ? 'in' : 'out')} />
        {title}
        <small>{edges.length}</small>
      </h3>
      <div>
        {edges.length ? (
          edges.map(({ id: other, slot }, i) => (
            <button
              type="button"
              className="lab-edge"
              key={i}
              title={name(db, other)}
              onClick={() => choose(other)}
            >
              <code>{name(db, other)}</code>
              <span>
                #{other} · {module ? 'input' : 'slot'} {slot}
              </span>
              <ArrowRight size={13} />
            </button>
          ))
        ) : (
          <small>
            {incoming ? (module ? 'No matching tensor object' : 'No linked inputs') : 'No recorded consumers'}
          </small>
        )}
      </div>
    </div>
  )
  const quick = [
    ['Layer output', db.output(layer)],
    ['Expert IDs', db.byName.get('ffn_moe_topk-' + layer)],
    ['Router weights', db.byName.get('ffn_moe_weights_norm-' + layer)],
    ['Logits', db.byName.get('result_output') ?? db.byName.get('lm_head')],
  ] as const
  return (
    <section className="lab-graph">
      <div className="lab-head">
        <h3>
          <Waypoints size={16} />
          {module ? 'Module returns' : 'Scheduled computation'}
        </h3>
        <small>
          {at.pass.step === 0 ? 'Prompt batch' : 'Decode ' + at.pass.step} · Graph {g.id + 1}
        </small>
      </div>
      <div className="lab-coverage">
        <span>
          <b>{number(g.scheduled)}</b> {module ? 'module calls' : 'scheduled nodes'}
        </span>
        {!module && (
          <span>
            <b>{number(db.sources.length)}</b> sources
          </span>
        )}
        <span>
          <b>{number(db.edges)}</b> input edges
        </span>
        {!module && (
          <>
            <span>
              <b>{number(db.views)}</b> views
            </span>
            <span>
              <b>
                {number(db.used.size)} / {number(view.tensors.length)}
              </b>{' '}
              exact checkpoint name matches
            </span>
          </>
        )}
      </div>
      <div className="lab-graph-grid">
        <section>
          <div className="lab-filters">
            <label>
              <Search size={14} />
              <input
                aria-label="Find an operation"
                value={query}
                placeholder="Name, operation or #ID"
                onChange={(e) => filter(e.target.value)}
              />
            </label>
            <select aria-label="Operation scope" value={scope} onChange={(e) => setScope(e.target.value)}>
              <option value="all">Everything</option>
              <option value="layer">Layer {layer}</option>
              {!module && <option value="sources">Sources</option>}
              {!module && <option value="calls">Scheduled</option>}
              <option value="globals">Unindexed</option>
            </select>
          </div>
          <div className="lab-records">
            {hits.slice(page * count, (page + 1) * count).map((i) => (
              <button
                type="button"
                key={i}
                title={name(db, i)}
                aria-pressed={i === id}
                onClick={() => choose(i)}
              >
                <code>{name(db, i)}</code>
                <span>#{i}</span>
              </button>
            ))}
            {!hits.length && (
              <small>No matching runtime names. A weight may be tied, renamed or unused in this pass.</small>
            )}
          </div>
          <div className="lab-paging">
            <IconButton title="Previous operations" disabled={page === 0} onClick={() => go(page - 1)}>
              <ChevronLeft size={14} />
            </IconButton>
            <span>
              {hits.length ? page * count + 1 : 0}–{Math.min(hits.length, (page + 1) * count)} of{' '}
              {number(hits.length)}
            </span>
            <IconButton
              title="More operations"
              disabled={(page + 1) * count >= hits.length}
              onClick={() => go(page + 1)}
            >
              <ChevronRight size={14} />
            </IconButton>
          </div>
          <div className="lab-shortcuts">
            {quick.map(
              ([title, index]) =>
                index != null && (
                  <button type="button" key={title} aria-pressed={index === id} onClick={() => choose(index)}>
                    {title}
                  </button>
                ),
            )}
          </div>
        </section>
        <section>
          <div className="lab-head">
            <IconButton title="Previous selection" disabled={!back} onClick={back}>
              <ArrowLeft size={15} />
            </IconButton>
            <small>
              {db.blocks[id] === -1 ? 'Unindexed' : 'Layer ' + db.blocks[id]} · #{id}
            </small>
          </div>
          <code className="lab-name">{name(db, id)}</code>
          <dl className="lab-node-data">
            <dt>{module ? 'Module' : 'Operation'}</dt>
            <dd>{node[1]}</dd>
            <dt>{module ? 'Return order' : 'Schedule'}</dt>
            <dd>{node[6] < 0 ? 'Source' : node[6] + 1 + ' of ' + g.scheduled}</dd>
            <dt>Shape</dt>
            <dd>{node[3].join(' × ') || 'Scalar'}</dd>
            <dt>Type</dt>
            <dd>{node[2]}</dd>
            <dt>Storage</dt>
            <dd>{node[7] || 'Unreported'}</dd>
            <dt>Strides (B)</dt>
            <dd>{node[8].join(' · ') || '—'}</dd>
            <dt>Offset (B)</dt>
            <dd>{mlx ? '—' : number(node[9])}</dd>
            {!module && (
              <>
                <dt>Flags</dt>
                <dd>{node[10]}</dd>
              </>
            )}
          </dl>
          {node[5] >= 0 && (
            <button type="button" className="link" onClick={() => choose(node[5])}>
              View source #{node[5]}
              <ArrowRight size={13} />
            </button>
          )}
          {db.tensorNames.get(id)?.map((name) => (
            <button type="button" className="link" key={name} onClick={() => weights(name)}>
              <Database size={14} />
              {module ? 'Module ' + name.split('.').at(-1) : 'Checkpoint tensor'}
            </button>
          ))}
        </section>
        <section>
          {links('Inputs', inputs, true)}
          {links('Consumers', db.consumers[id], false)}
        </section>
      </div>
      <small>
        {mlx
          ? 'MLX records each decoder block return. Edges connect the same tensor passed between blocks. Internal kernels, strides and offsets are unavailable.'
          : module
            ? 'Hooks report module returns in order. Edges connect identical returned and consumed tensor objects. Functional operations and internal attention weights can be invisible to hooks. Module parameter links are exact name matches to the checkpoint.'
            : 'Each point is a runtime tensor. Lines connect recorded input slots. Rims group indexed entries. The outer rails hold unindexed entries. One GPU kernel can fuse several scheduled operations. Shapes list the fastest axis first.'}
      </small>
    </section>
  )
}
