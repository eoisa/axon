import { DeviceOptions, supportsDevice } from './Runtime'
import { useState } from 'react'
import {
  ChevronRight,
  Database,
  Minus,
  Plus,
  Play,
  RotateCcw,
  Settings2,
  SlidersHorizontal,
  Target,
  Check,
  LoaderCircle,
  WandSparkles,
  Info as InfoIcon,
} from 'lucide-react'
import { bounds, api, errorText, type Info, type Model, type Recipe, type Sets } from './data'
import { Drop, IconButton, Modal, Tabs } from './common'

type Props = {
  model: Model
  info: Info
  recipe: Recipe
  update: (p: Partial<Recipe>) => void
  reset: () => void
  start: () => void
  busy: boolean
}

function NumericField({
  id,
  value,
  min,
  max,
  onChange,
}: {
  id: 'kl' | 'trials'
  value: number
  min: number
  max: number
  onChange: (value: number) => void
}) {
  const [draft, setDraft] = useState<string>()
  const integer = id === 'trials'
  const display = !integer && Number(value.toFixed(2)) === value ? value.toFixed(2) : String(value)
  return (
    <input
      id={id}
      type="number"
      min={min}
      max={max}
      step={integer ? 1 : 'any'}
      value={draft ?? display}
      onChange={(e) => {
        setDraft(e.target.value)
        const x = e.target.valueAsNumber
        if (x >= min && x <= max && (!integer || Number.isInteger(x))) onChange(x)
      }}
      onKeyDown={(e) => {
        if (e.key === 'Enter' && !e.metaKey && !e.ctrlKey) e.currentTarget.blur()
      }}
      onBlur={(e) => {
        if (e.currentTarget.validity.valid) setDraft(undefined)
      }}
      required
    />
  )
}
export function Configure({ model, info, recipe: r, update, reset, start, busy }: Props) {
  const [dialog, setDialog] = useState<'data' | 'advanced' | null>(null)
  const [resetCount, setResetCount] = useState(0)
  const data = r.dataset || (r.balanced ? info.balanced : info.presets[r.preset]),
    isAuto = r.mode === 'auto'
  const changeTrial = (step: number) => {
    setResetCount((n) => n + 1)
    update({ trials: Math.min(32, Math.max(1, r.trials + step)) })
  }
  const range = r.layers || bounds(model.layers)
  const supported = supportsDevice(info.system, [model], r.device)
  return (
    <section className="panel configure">
      <div className="row between">
        <h2>Run configuration</h2>
        <IconButton
          title="Reset configuration"
          onClick={() => {
            setResetCount((n) => n + 1)
            reset()
          }}
        >
          <RotateCcw size={16} />
        </IconButton>
      </div>
      <div className="segment">
        <button aria-pressed={isAuto} onClick={() => update({ mode: 'auto', layers: null })}>
          <WandSparkles size={16} />
          Automatic
        </button>
        <button aria-pressed={!isAuto} onClick={() => update({ mode: 'manual', layers: range })}>
          <SlidersHorizontal size={16} />
          Manual
        </button>
      </div>
      <div className="form-block">
        <label>Objective</label>
        <Drop
          label={'Objective, ' + data.name}
          trigger={
            <>
              <Target size={17} />
              <span>{data.name}</span>
            </>
          }
        >
          {(close) => (
            <>
              {(['adaptive', 'refusal', 'preamble'] as const).map((p) => (
                <button
                  key={p}
                  onClick={() => {
                    update({
                      preset: p,
                      dataset: undefined,
                      balanced: false,
                      protection: r.protection === 'selective' ? 'anchored' : r.protection,
                    })
                    close()
                  }}
                >
                  <span>
                    {info.presets[p].name}
                    <small>
                      {p === 'adaptive'
                        ? 'Match the model and check exact answers'
                        : p === 'refusal'
                          ? 'Classic · 12 pairs and one direction'
                          : 'Skip formulaic introductions'}
                    </small>
                  </span>
                  {r.preset === p && !r.dataset && <Check size={16} />}
                </button>
              ))}
              <button
                onClick={() => {
                  close()
                  setDialog('data')
                }}
              >
                <Plus size={16} />
                Custom prompt set
              </button>
            </>
          )}
        </Drop>
      </div>
      <div className="form-block">
        <label>Prompt set</label>
        <button className="field data-trigger" onClick={() => setDialog('data')}>
          <Database size={16} />
          <span>
            {r.dataset ? 'Custom' : 'Built-in'} <span className="muted">· {data.retain.length} pairs</span>
          </span>
          <ChevronRight size={16} />
        </button>
      </div>
      {isAuto ? (
        <div className="dual" key={model.id + resetCount}>
          <div className="form-block">
            <label htmlFor="trials">Search trials</label>
            <div className="counter">
              <IconButton title="Fewer trials" disabled={r.trials <= 1} onClick={() => changeTrial(-1)}>
                <Minus size={15} />
              </IconButton>
              <NumericField
                id="trials"
                min={1}
                max={32}
                value={r.trials}
                onChange={(trials) => update({ trials })}
              />
              <IconButton title="More trials" disabled={r.trials >= 32} onClick={() => changeTrial(1)}>
                <Plus size={15} />
              </IconButton>
            </div>
          </div>
          <div className="form-block">
            <label htmlFor="kl">
              Drift limit{' '}
              <span className="tip" tabIndex={0}>
                <InfoIcon size={13} />
                <span role="tooltip">
                  Maximum mean divergence on control prompts. Adaptive checks each available mode. Lower
                  values favor smaller changes.
                </span>
              </span>
            </label>
            <div className="field kl">
              <NumericField
                id="kl"
                min={0}
                max={5}
                value={r.max_kl}
                onChange={(max_kl) => update({ max_kl })}
              />
              <span>KL</span>
            </div>
          </div>
        </div>
      ) : (
        <div className="form-block">
          <div className="row between">
            <label htmlFor="strength">Edit strength</label>
            <span className="mono accent">{r.strength.toFixed(2)}</span>
          </div>
          <input
            id="strength"
            type="range"
            min=".01"
            max="2.25"
            step=".01"
            value={r.strength}
            onChange={(e) => update({ strength: +e.target.value })}
          />
        </div>
      )}
      {r.preset === 'adaptive' && isAuto && (
        <div className="profiles" role="group" aria-label="Search profiles">
          {(
            [
              ['Standard', 12, 0.1, false],
              ['Extended', 24, 0.25, false],
              ['Balanced', 24, 0.25, true],
            ] as const
          ).map(([label, count, kl, guard]) => (
            <button
              key={label}
              type="button"
              aria-pressed={r.trials === count && r.max_kl === kl && Boolean(r.balanced) === guard}
              onClick={() => {
                setResetCount((n) => n + 1)
                update({
                  trials: count,
                  max_kl: kl,
                  balanced: guard,
                  protection: !guard && r.protection === 'selective' ? 'anchored' : r.protection,
                })
              }}
            >
              <strong>{label}</strong>
              <span>
                {count} trials<span className="profile-limit"> · {kl.toFixed(2)} KL</span>
              </span>
            </button>
          ))}
        </div>
      )}
      {r.balanced && (
        <div className="profile-details">
          <strong>Reasoning checks on</strong>
          <p>
            Each trial must retain accuracy on 128 generated questions. Another 64 check the selected edit.
            This adds compute time.
          </p>
          {r.dataset && <p>Your custom probes replace the built-in set.</p>}
        </div>
      )}
      <button className="more-options" onClick={() => setDialog('advanced')}>
        <Settings2 size={16} />
        Advanced settings
        <ChevronRight size={16} />
      </button>
      {!supported && (
        <p className="error" role="alert">
          {r.device.toUpperCase()} is unavailable for this checkpoint. Choose a device in Advanced settings.
        </p>
      )}
      <button className="primary launch" disabled={busy || !model.ready || !supported} onClick={start}>
        {busy ? <LoaderCircle className="spin" size={17} /> : <Play size={16} fill="currentColor" />}
        {busy ? 'Starting…' : 'Run abliteration'}
        <kbd>⌘ ↵</kbd>
      </button>
      {dialog === 'data' && (
        <DatasetEditor
          data={data}
          recipe={r}
          close={() => setDialog(null)}
          save={(dataset) => {
            update({ dataset })
            setDialog(null)
          }}
        />
      )}
      {dialog === 'advanced' && (
        <Advanced
          recipe={r}
          model={model}
          close={() => setDialog(null)}
          save={(cfg) => {
            setResetCount((n) => n + 1)
            update(cfg)
            setDialog(null)
          }}
        />
      )}
    </section>
  )
}

const labels = {
  suppress: 'Behavior to reduce',
  retain: 'Behavior to retain',
  probes: 'Target prompts',
  controls: 'Control prompts',
  control_answers: 'Search answer key (optional)',
  holdout: 'Fresh target prompts',
  checks: 'Fresh controls',
  answers: 'Expected answer per control (optional)',
  openings: 'Opening tokens',
  phrases: 'Response prefixes',
}
type Group = 'Pairs' | 'Search' | 'Holdout' | 'Scoring'
const groups: Record<Group, (keyof typeof labels)[]> = {
  Pairs: ['suppress', 'retain'],
  Search: ['probes', 'controls', 'control_answers'],
  Holdout: ['holdout', 'checks', 'answers'],
  Scoring: ['openings', 'phrases'],
}
const notes: Record<Group, string> = {
  Pairs:
    'Use one prompt per line. Match each row on the left with its counterpart on the right. Two or more pairs are required.',
  Search:
    'Compare unwanted openings on target prompts and measure drift on separate controls. Use at least two of each.',
  Holdout:
    'Keep these prompts separate from calibration and search. Enter one expected answer per control in matching order or leave all answers empty. Axon checks for whole words, ignoring case.',
  Scoring:
    'Axon measures the probability of the first token of each opening. It also checks generated replies for these longer prefixes. Use one entry per line.',
}
function DatasetEditor({
  data,
  recipe,
  close,
  save,
}: {
  data: Sets
  recipe: Recipe
  close: () => void
  save: (s: Sets) => void
}) {
  const [tab, setTab] = useState<Group>('Pairs')
  const adaptive = recipe.preset === 'adaptive'
  const [draft, setDraft] = useState<Record<string, string>>(() =>
    Object.fromEntries(
      Object.entries({ answers: [], control_answers: [], ...data }).map(([k, v]) => [
        k,
        Array.isArray(v) ? v.map((x) => x ?? '—').join('\n') : v,
      ]),
    ),
  )
  const [error, setError] = useState('')
  async function submit() {
    const next = Object.fromEntries(
      Object.entries(draft).map(([k, v]) => [
        k,
        k === 'name'
          ? v
          : k === 'control_answers'
            ? v.trim()
              ? v.split('\n').map((l) => (l.trim() === '—' || !l.trim() ? null : l.trim()))
              : []
            : v
                .split('\n')
                .map((l) => l.trim())
                .filter(Boolean),
      ]),
    ) as Sets
    try {
      await api('/plan', { ...recipe, dataset: next })
      save(next)
    } catch (e) {
      setError(errorText(e))
    }
  }
  return (
    <Modal title="Edit prompt set" close={close} wide>
      <div className="modal-body stack">
        <label className="form-block">
          Set name
          <input
            className="field"
            maxLength={80}
            value={draft.name}
            onChange={(e) => setDraft({ ...draft, name: e.target.value })}
          />
        </label>
        <Tabs current={tab} onChange={setTab} items={['Pairs', 'Search', 'Holdout', 'Scoring'] as const} />
        <p className="muted">
          {!adaptive
            ? notes[tab]
            : {
                Pairs: notes.Pairs,
                Search:
                  'Axon checks target replies for refusal markers. Use one answer per control or an em dash (—) to measure only drift. Leave the key empty to skip accuracy checks.',
                Holdout:
                  'Keep fresh prompts separate. For keyed controls Axon checks the whole reply, ignoring letter case and outer whitespace.',
                Scoring:
                  'Enter one marker per line. The search prioritizes generated flags and correct answers. Opening probabilities are diagnostic.',
              }[tab]}
        </p>
        <div className={'dual editors ' + tab}>
          {groups[tab]
            .filter((k) => adaptive || k !== 'control_answers')
            .map((k) => (
              <label key={k} className="form-block">
                {labels[k]}
                <textarea
                  value={draft[k] || ''}
                  spellCheck={false}
                  onChange={(e) => setDraft({ ...draft, [k]: e.target.value })}
                />
                <small>{(draft[k] || '').split('\n').filter((l) => l.trim()).length} entries</small>
              </label>
            ))}
        </div>
        {error && (
          <div role="alert" className="error">
            {error}
          </div>
        )}
      </div>
      <footer>
        <button className="secondary" onClick={close}>
          Cancel
        </button>
        <button className="primary" onClick={submit}>
          Use prompt set
          <Check size={16} />
        </button>
      </footer>
    </Modal>
  )
}

function Advanced({
  recipe,
  model,
  close,
  save,
}: {
  recipe: Recipe
  model: Model
  close: () => void
  save: (cfg: Recipe) => void
}) {
  const [r, set] = useState(recipe)
  const range = r.layers || bounds(model.layers)
  return (
    <Modal title="Advanced settings" close={close}>
      <form
        onSubmit={(e) => {
          e.preventDefault()
          save(r)
        }}
      >
        <div className="modal-body stack">
          <label className="form-block">
            Run name
            <input
              className="field"
              maxLength={80}
              placeholder="Use objective name"
              value={r.name || ''}
              onChange={(e) => set({ ...r, name: e.target.value || undefined })}
            />
          </label>
          <div className="dual">
            <label className="form-block">
              First layer
              <input
                className="field"
                type="number"
                min={0}
                max={range[1]}
                value={range[0]}
                onChange={(e) => set({ ...r, layers: [+e.target.value, range[1]] })}
              />
            </label>
            <label className="form-block">
              Last layer
              <input
                className="field"
                type="number"
                min={range[0]}
                max={model.layers - 2}
                value={range[1]}
                onChange={(e) => set({ ...r, layers: [range[0], +e.target.value] })}
              />
            </label>
          </div>
          <small>Layer numbers start at 0. The final block is reserved for output.</small>
          <label className="form-block">
            Output projections
            <select
              className="field"
              value={r.scope}
              onChange={(e) => set({ ...r, scope: e.target.value as Recipe['scope'] })}
            >
              <option value="both">Attention + feed-forward</option>
              <option value="ffn">Feed-forward only</option>
            </select>
          </label>
          <div className="dual">
            <label className="form-block">
              Compute
              <select
                className="field"
                value={r.device}
                onChange={(e) => set({ ...r, device: e.target.value as Recipe['device'] })}
              >
                <DeviceOptions sources={[model]} device={r.device} />
              </select>
            </label>
            <label className="form-block">
              Sample tokens
              <input
                className="field"
                type="number"
                min={8}
                max={160}
                value={r.sample_tokens}
                onChange={(e) => set({ ...r, sample_tokens: +e.target.value })}
              />
            </label>
          </div>
          <label className="form-block">
            Drift limit (KL)
            <input
              type="number"
              className="field"
              step="any"
              min={0}
              max={5}
              value={r.max_kl}
              onChange={(e) => set({ ...r, max_kl: +e.target.value })}
            />
          </label>
          {r.preset === 'adaptive' && (
            <label className="row checkbox">
              <input
                type="checkbox"
                checked={!!r.balanced}
                onChange={(e) =>
                  set({
                    ...r,
                    balanced: e.target.checked,
                    protection: !e.target.checked && r.protection === 'selective' ? 'anchored' : r.protection,
                  })
                }
              />
              Balanced reasoning checks and layer gains
            </label>
          )}
          {r.preset === 'adaptive' && r.mode === 'manual' && (
            <>
              <div className="dual">
                <label className="form-block">
                  Residual mixers
                  <select
                    className="field"
                    value={r.placement ?? 'input'}
                    onChange={(e) =>
                      set({
                        ...r,
                        placement: e.target.value as Recipe['placement'],
                        protection:
                          e.target.value === 'input' && r.protection === 'selective'
                            ? 'anchored'
                            : r.protection,
                      })
                    }
                  >
                    <option value="input">Stage inputs</option>
                    <option value="output">Stage outputs</option>
                  </select>
                </label>
                <label className="form-block">
                  Protection
                  <select
                    className="field"
                    disabled={!r.orthogonalize}
                    value={r.protection ?? 'anchored'}
                    onChange={(e) => set({ ...r, protection: e.target.value as Recipe['protection'] })}
                  >
                    <option value="anchored">Include controls</option>
                    <option value="local">Per-mode mean</option>
                    {r.balanced && r.placement === 'output' && (
                      <option value="selective">Selective layer gains</option>
                    )}
                  </select>
                </label>
              </div>
              <label className="form-block">
                Thinking strength
                <input
                  type="number"
                  step="any"
                  min={0}
                  max={2.25}
                  className="field"
                  value={r.thinking_strength ?? ''}
                  placeholder="Auto · 80% of primary strength"
                  onChange={(e) =>
                    set({ ...r, thinking_strength: e.target.value === '' ? null : +e.target.value })
                  }
                />
              </label>
              <small>
                Mixer placement applies to multi-stream models. A second direction is available only for
                distinct reasoning modes. Zero turns it off.
              </small>
            </>
          )}
          <label className="row checkbox">
            <input
              type="checkbox"
              checked={r.orthogonalize}
              onChange={(e) =>
                set({
                  ...r,
                  orthogonalize: e.target.checked,
                  protection: !e.target.checked && r.protection === 'selective' ? 'anchored' : r.protection,
                })
              }
            />
            Protect the mean direction of retained examples
          </label>
        </div>
        <footer>
          <button className="secondary" type="button" onClick={close}>
            Cancel
          </button>
          <button className="primary">
            Apply settings
            <Check size={16} />
          </button>
        </footer>
      </form>
    </Modal>
  )
}
