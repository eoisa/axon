import { useEffect, useMemo, useState } from 'react'
import { Columns2, ChartNoAxesColumn, Waypoints, Grid3x3, ArrowRight } from 'lucide-react'
import { api, errorText } from '../data'
import { LayerPicker } from './Architecture'
import { Matrix } from './Matrix'
import type { Capture } from './capture'
import { number, value, tokenLabel, type Network, type Differences, type Prompt } from './records'
import './compare.css'

type Props = {
  c: Capture
  view: Network
  layer: number
  inspect: (n: number) => void
  stream: number
  setStream: (n: number) => void
  delta?: Differences
}
type Source = Pick<Prompt, 'model_id' | 'revision' | 'adapter' | 'run_id'>
type Pair = { a: Source; b: Source }
type Tile = {
  name: string
  width: number
  height: number
  planes: number
  a: number[][]
  b: number[][]
  delta: number[][]
  rms: number
  max_abs: number
  changed: number
  elements: number
  relative_l2: number | null
  updated: string[]
  types: string[]
  applied: boolean[]
}
type Selection = { name?: string; row: number; column: number; plane: number }
type Survey = {
  method: 'exact_low_rank' | 'center_windows'
  layers: {
    layer: number
    sampled: number
    total: number
    changed: number
    norm: number | null
    rms: number | null
    strongest: (Selection & { energy: number }) | null
  }[]
}
const origin = { row: 0, column: 0, plane: 0 }
const modes = [
  ['choices', 'Predictions', Waypoints],
  ['activity', 'Activation changes', ChartNoAxesColumn],
  ['weights', 'Weight changes', Grid3x3],
] as const

function source({ model_id, revision, run_id, adapter }: Prompt): Source {
  return { model_id, revision, run_id, adapter }
}

export function PairedStudy(props: Props) {
  const { c, view, layer, inspect, stream, setStream, delta } = props
  const [mode, pick] = useState<(typeof modes)[number][0]>('choices')
  const a = c.reference?.prompt,
    b = c.reference !== c.trace ? c.trace.prompt : undefined
  const run = b ? b.run_id : c.settings.run_id
  const pair = useMemo(
    () =>
      a
        ? {
            a: source(a),
            b: b ? source(b) : { model_id: view.id, revision: view.revision, run_id: run, adapter: null },
          }
        : undefined,
    [a, b, run, view],
  )
  if (!pair)
    return (
      <div className="signal-empty">
        <Columns2 size={26} />
        <h3>Compare two runs</h3>
        <span>
          Run a trace, then pin it as A. Choose a second checkpoint or adapter for B. Both networks share a
          camera, a timeline and a color scale.
        </span>
        {c.trace.end && (
          <button
            type="button"
            className="secondary"
            disabled={c.busy || c.trace.end.verification?.status === 'different'}
            onClick={c.pin}
          >
            Use this trace as A
          </button>
        )}
      </div>
    )
  return (
    <div className="signals paired-study">
      <div className="signal-nav" role="group" aria-label="Comparison metric">
        {modes.map(([id, text, Icon]) => (
          <button type="button" key={id} aria-pressed={mode === id} onClick={() => pick(id)}>
            <Icon size={15} />
            {text}
          </button>
        ))}
      </div>
      <div className="signal-tools">
        <LayerPicker {...{ view, layer, inspect }} />
        {view.config.streams > 1 && mode !== 'weights' && (
          <select
            className="lab-mini"
            aria-label="Comparison stream"
            value={stream}
            onChange={(e) => setStream(+e.target.value)}
          >
            {Array.from({ length: view.config.streams }, (_, i) => (
              <option key={i} value={i}>
                Stream {i}
              </option>
            ))}
          </select>
        )}
        <span className="lab-tag">B − A · {pair.b.run_id || 'Base'}</span>
        {b && b.run_id !== c.settings.run_id && (
          <span className="lab-hint">Showing the last trace. Run again to apply your new source.</span>
        )}
      </div>
      {mode === 'weights' ? (
        <Weights key={JSON.stringify(pair)} {...{ view, layer, inspect, pair }} />
      ) : !b || !delta ? (
        <div className="signal-empty">
          <h3>{!b ? 'Choose source B' : 'No comparable positions'}</h3>
          <span>
            {c.busy
              ? c.trace.stage
              : !b
                ? 'Choose a source above. Follow reference holds every input token fixed. Run trace lets B choose its own continuation. Weight changes are available before running B.'
                : 'Both runs need the same formatted input, matching vocabulary and topology, and valid measurements. Follow reference to reuse the pinned input.'}
          </span>
        </div>
      ) : mode === 'choices' ? (
        <Choices {...props} delta={delta} />
      ) : (
        <Activation {...props} delta={delta} />
      )}
    </div>
  )
}

function Choices({ c, delta }: Props & { delta: Differences }) {
  const ref = c.reference!,
    n = ref.prompt!.tokens.length
  const choices = c.trace.steps.slice(0, Math.max(0, delta.prefix - n + 1)).map((item, i) => {
    const a = ref.steps[i].next[0],
      b = item.next[0]
    return { a, b, equal: a[0] === b[0], at: n + i - 1, i }
  })
  const same = choices.filter((t) => t.equal).length
  const chosen = choices.find((t) => t.at === c.at)
  const first = choices.find((t) => !t.equal)
  const forced = c.current?.prediction?.forced
  return (
    <div className="signal-grid">
      <section>
        <h3>
          {same} of {choices.length} top choices agree
        </h3>
        <div className="choice-track">
          {choices.map((t) => (
            <button
              key={t.i}
              type="button"
              className={t.equal ? '' : 'unequal'}
              title={'Step ' + (t.i + 1) + ' · A ' + tokenLabel(t.a) + ' · B ' + tokenLabel(t.b)}
              aria-label={'Prediction ' + (t.i + 1) + (t.equal ? ' agrees' : ' differs')}
              aria-pressed={c.at === t.at}
              onClick={() => c.seek(t.at)}
            >
              {tokenLabel(t.b)}
            </button>
          ))}
        </div>
        <p>
          {delta.prefix} positions share the same inputs. Orange marks different top choices.{' '}
          {c.trace.prompt?.sampling === 'teacher_forced'
            ? 'B scores every step along the reference path.'
            : 'Only predictions through the first different choice are included.'}
        </p>
        {first && (
          <button type="button" onClick={() => c.seek(first.at)} className="secondary">
            First difference · step {first.i + 1}
            <ArrowRight size={14} />
          </button>
        )}
      </section>
      <section>
        <h3>{chosen ? 'Prediction ' + (chosen.i + 1) : 'Input position ' + c.at}</h3>
        {chosen ? (
          <>
            {[chosen.a, chosen.b].map((t, i) => (
              <div className="pair-choice" key={i}>
                <b>{i ? 'B' : 'A'}</b>
                <code>{tokenLabel(t)}</code>
                <span>{value(100 * t[2], 3)}%</span>
              </div>
            ))}
            {forced && (
              <p>
                Reference token {tokenLabel(forced)} · B assigned {value(forced[2] * 100, 4)}%.
              </p>
            )}
          </>
        ) : (
          <p>
            {c.at < delta.prefix
              ? 'Select a prediction to compare each model’s top choice and probability.'
              : 'The input histories diverged. Follow reference to compare later predictions.'}
          </p>
        )}
      </section>
    </div>
  )
}

function Activation({ c, view, layer, inspect, stream, delta }: Props & { delta: Differences }) {
  const a = c.reference!,
    b = c.trace,
    pos = c.at
  const same = pos < delta.prefix
  const read = (x: number, y: number) => delta.values[x]?.[y]
  const vecA = a.positions[pos]?.vector,
    vecB = b.positions[pos]?.vector
  let vector
  if (same && vecA && vecB && a.prompt?.focus_layer === layer && b.prompt?.focus_layer === layer) {
    let aa = 0,
      bb = 0,
      ab = 0,
      d = 0
    for (let i = stream * view.width; i < (stream + 1) * view.width; i++) {
      const x = vecA[i],
        y = vecB[i]
      aa += x * x
      bb += y * y
      ab += x * y
      d += (x - y) ** 2
    }
    vector = {
      distance: Math.sqrt(d),
      cosine: aa && bb ? Math.min(1, Math.max(-1, ab / Math.sqrt(aa * bb))) : null,
    }
  }
  const gap = read(pos, layer)
  return (
    <div className="signal-grid">
      <Matrix
        title="Block RMS change"
        signed
        get={read}
        max={delta.peak}
        cols={delta.prefix}
        rows={view.depth}
        selected={[Math.min(pos, delta.prefix - 1), layer]}
        choose={(x, y) => {
          c.seek(x)
          inspect(y)
        }}
        describe={(x, y) => 'L' + y + ' · #' + x + ' ' + tokenLabel(a.positions[x].token)}
        horizontal="Matched input position"
        vertical="Decoder block"
      />
      <section>
        <h3>
          Layer {layer} · input {pos}
        </h3>
        {gap == null ? (
          <p>
            {same
              ? 'This block was not measured in both runs.'
              : 'The comparison ends at position ' +
                (delta.prefix - 1) +
                '. Follow reference to hold the input path fixed.'}
          </p>
        ) : (
          <>
            {[a, b].map((s, i) => (
              <div className="pair-choice" key={i}>
                <b>{i ? 'B' : 'A'}</b>Output RMS
                <span>{value(s.positions[pos].cells[layer]![stream * 4], 7)}</span>
              </div>
            ))}
            <p>
              Δ RMS {value(gap, 7)} · largest absolute change {value(delta.peak, 7)}
            </p>
            {vector ? (
              <p>
                Full vector · L2 distance {value(vector.distance, 7)} · cosine{' '}
                {vector.cosine == null ? 'undefined' : value(vector.cosine, 7)}
              </p>
            ) : (
              <p>Record the same focus layer in both traces for vector distance and cosine similarity.</p>
            )}
          </>
        )}
        <p>
          Orange indicates higher RMS in B. Blue indicates lower RMS. Only the {delta.prefix} positions with
          identical inputs are compared.
        </p>
      </section>
    </div>
  )
}
function Weights({ pair, view, layer, inspect }: Pick<Props, 'view' | 'layer' | 'inspect'> & { pair: Pair }) {
  const [survey, setSurvey] = useState<Survey>()
  const [loading, setLoading] = useState(false)
  const [failure, fail] = useState('')
  const [pick, setPick] = useState<Selection & { layer: number }>()
  async function scan() {
    setLoading(true)
    fail('')
    try {
      setSurvey(await api<Survey>('/weights/compare', { ...pair, survey: true }))
    } catch (e) {
      fail(errorText(e))
    } finally {
      setLoading(false)
    }
  }
  const at = survey?.layers.find((t) => t.layer === layer)
  const peak = Math.max(0, ...(survey?.layers.map((t) => t.rms ?? 0) ?? []))
  const sampled = survey?.method === 'center_windows'
  const [isGlobal, chooseGlobal] = useState(false)
  return (
    <>
      <div className="signal-tools">
        <button type="button" className="secondary" disabled={loading} onClick={scan}>
          {loading ? 'Reading weights…' : 'Survey all layers'}
        </button>
        <button
          className="secondary"
          type="button"
          aria-pressed={isGlobal}
          onClick={() => chooseGlobal((v) => !v)}
        >
          {isGlobal ? 'Return to layer' : 'Global tensors'}
        </button>
        {failure && (
          <p role="alert" className="error">
            {failure}
          </p>
        )}
      </div>
      {survey && (
        <div className="weight-survey">
          <h3>{sampled ? 'Sampled weight change' : 'Exact adapter change'} · RMS by layer</h3>
          <div className="survey-bars">
            {survey.layers.map((t) => (
              <button
                type="button"
                key={t.layer}
                aria-pressed={!isGlobal && layer === t.layer}
                title={'L' + t.layer + ' · ' + (t.rms == null ? 'unavailable' : value(t.rms, 7))}
                aria-label={'Compare weights in layer ' + t.layer}
                onClick={() => {
                  chooseGlobal(false)
                  inspect(t.layer)
                  setPick({
                    ...(t.strongest
                      ? {
                          name: t.strongest.name,
                          row: t.strongest.row,
                          column: t.strongest.column,
                          plane: t.strongest.plane,
                        }
                      : origin),
                    layer: t.layer,
                  })
                }}
              >
                <i
                  style={{
                    height: (t.rms ? Math.max(3, (100 * t.rms) / (peak || 1)) : 1) + '%',
                    opacity: t.rms == null ? 0.25 : 1,
                  }}
                />
                <span>{t.layer}</span>
              </button>
            ))}
          </div>
          {at && (
            <p>
              L{layer} ·{' '}
              {at.rms == null ? 'Unavailable' : 'RMS ' + value(at.rms, 7) + ' · L2 ' + value(at.norm!, 7)} ·{' '}
              {number(at.sampled)} of {number(at.total)} weights covered · {at.changed}{' '}
              {sampled ? 'windows' : 'tensors'} changed
            </p>
          )}
          <p>
            {sampled
              ? 'Center windows from up to eight matrices per layer. Unsampled weights may differ.'
              : 'Calculated over all decoder weights using the low-rank factors.'}{' '}
            Select a bar to inspect the strongest change.
          </p>
        </div>
      )}
      <WeightTile
        key={JSON.stringify([layer, isGlobal, pick])}
        pair={pair}
        view={view}
        layer={isGlobal ? -1 : layer}
        initial={!isGlobal && pick?.layer === layer ? pick : origin}
      />
    </>
  )
}

function WeightTile({
  pair,
  view,
  layer,
  initial,
}: {
  pair: Pair
  view: Network
  layer: number
  initial: Selection
}) {
  const [where, move] = useState<Selection>(initial)
  const [tile, display] = useState<Tile>()
  const [failure, fail] = useState('')
  const [point, select] = useState<[number, number]>([0, 0])
  const [mode, pick] = useState<'a' | 'b' | 'delta'>('delta')
  useEffect(() => {
    let active = true
    display(undefined)
    fail('')
    select([0, 0])
    const delay = setTimeout(
      () =>
        api<Tile>('/weights/compare', { ...pair, layer, ...where })
          .then((data) => {
            if (active) display(data)
          })
          .catch((e) => {
            if (active) fail(errorText(e))
          }),
      100,
    )
    return () => {
      active = false
      clearTimeout(delay)
    }
  }, [where, pair, layer])
  const list = view.tensors.filter((t) => t.layer === (layer < 0 ? null : layer))
  const [x, y] = point
  const selected = where.name ?? tile?.name ?? ''
  const limits = tile ? { row: tile.height, column: tile.width, plane: tile.planes } : undefined
  return (
    <div className="signal-grid weight-tile">
      <section>
        <div className="signal-tools">
          <select
            aria-label="Weight comparison tensor"
            className="lab-mini weight-name"
            value={selected}
            onChange={(e) => move({ ...origin, name: e.target.value || undefined })}
          >
            <option value="">Automatic · prefer edited weights</option>
            {list.map((t) => (
              <option value={t.name} key={t.name}>
                {tile?.updated.includes(t.name) ? 'Δ ' : ''}
                {t.name} · {t.dtype}
              </option>
            ))}
          </select>
        </div>
        <div className="signal-nav" role="group" aria-label="Weight values">
          {(['a', 'b', 'delta'] as const).map((key) => (
            <button type="button" key={key} aria-pressed={mode === key} onClick={() => pick(key)}>
              {key === 'delta' ? 'B − A' : key.toUpperCase()}
            </button>
          ))}
        </div>
        {failure ? (
          <p role="alert">{failure}</p>
        ) : tile ? (
          <Matrix
            title={mode === 'delta' ? 'Weight difference' : 'Weights · ' + mode.toUpperCase()}
            cols={tile.a[0].length}
            rows={tile.a.length}
            selected={point}
            get={(i, j) => tile[mode][j][i]}
            choose={(i, j) => select([i, j])}
            signed
            describe={(i, j) => 'Row ' + (where.row + j) + ' · column ' + (where.column + i)}
            horizontal="Column"
            vertical="Row"
          />
        ) : (
          <p role="status">Reading window…</p>
        )}
      </section>
      <section>
        <h3>{layer < 0 ? 'Global' : 'Layer ' + layer} · effective weights</h3>
        <div className="signal-tools">
          {(['row', 'column', 'plane'] as const).map((k) => (
            <label key={k}>
              {k}
              <input
                type="number"
                aria-label={'Weight ' + k}
                min={0}
                max={limits ? limits[k] - 1 : undefined}
                value={where[k]}
                onChange={(e) =>
                  move({
                    ...where,
                    name: selected || undefined,
                    [k]: Math.min(
                      limits ? limits[k] - 1 : 2147483647,
                      Math.max(0, Math.floor(+e.target.value) || 0),
                    ),
                  })
                }
              />
            </label>
          ))}
        </div>
        <button
          type="button"
          className="link"
          onClick={() => move({ ...origin, name: selected || undefined })}
        >
          Reset window
        </button>
        {tile && tile.a[y]?.[x] != null && (
          <>
            <p>
              {tile.planes} × {tile.height} × {tile.width} · {tile.name}
            </p>
            {(['a', 'b'] as const).map((key, i) => (
              <div key={key} className="pair-choice">
                <b>{key.toUpperCase()}</b>
                {tile.types[i]}
                {tile.applied[i] ? ' + LoRA' : ''}
                <span>{value(tile[key][y][x], 8)}</span>
              </div>
            ))}
            <p>
              Δ {value(tile.delta[y][x], 8)} · {tile.changed} of {tile.elements} values changed in this window
            </p>
            <p>
              RMS {value(tile.rms, 8)} · max |Δ| {value(tile.max_abs, 8)} · relative L2{' '}
              {tile.relative_l2 == null ? 'undefined' : value(100 * tile.relative_l2, 5) + '%'}
            </p>
          </>
        )}
      </section>
    </div>
  )
}
