import { DeviceOptions } from '../Runtime'
import { useEffect, useRef, useState } from 'react'
import {
  ArrowRight,
  ChevronLeft,
  ChevronRight,
  Download,
  FastForward,
  LoaderCircle,
  Pause,
  Pin,
  PinOff,
  Play,
  SkipBack,
  SlidersHorizontal,
  Square,
  Trash2,
  AudioLines,
} from 'lucide-react'
import { IconButton, Modal } from '../common'
import { errorText, type Job } from '../data'
import { save, type Capture } from './capture'
import { aligned, match, number, tokenLabel, type Network } from './records'

export function Inference({
  capture: c,
  view,
  jobs,
  retained,
}: {
  capture: Capture
  view: Network
  jobs: Job[]
  retained: boolean
}) {
  const { trace: s, busy, settings, edit, current } = c
  const [options, toggle] = useState(false)
  const output = useRef<HTMLDivElement>(null)
  useEffect(() => {
    if (output.current && c.cursor == null) output.current.scrollTop = output.current.scrollHeight
  }, [c.cursor, current])
  const generated = current?.prediction
  const predictions = (generated?.step ?? 0) + 1
  const showing = s.prompt && current
  const coordValid =
    Number.isInteger(settings.coordinate) && settings.coordinate >= 0 && settings.coordinate < view.width
  const signalValid =
    !settings.attribute ||
    (Number.isInteger(settings.target_step) &&
      (settings.target_step ?? 0) >= 0 &&
      (settings.target_step ?? 0) < settings.tokens)
  const ready = !!settings.prompt.trim() && !busy && coordValid && signalValid
  const detail = s.prompt
  const isGG = view.format === 'GGUF'
  const head = s.prompt?.tokens.length || 0
  return (
    <section className="lab-inference">
      <div className="lab-head">
        <h2>{c.offline ? 'Recorded output' : 'Live inference'}</h2>
        {!c.offline && (
          <div className="row">
            {!!(s.prompt || c.error || c.reference) && !busy && (
              <IconButton title="Clear trace and prompt" onClick={c.clear}>
                <Trash2 size={15} />
              </IconButton>
            )}
            <IconButton
              title="Trace settings"
              aria-expanded={options}
              disabled={busy}
              onClick={() => toggle(!options)}
            >
              <SlidersHorizontal size={16} />
            </IconButton>
          </div>
        )}
      </div>
      {!c.offline && (
        <form
          onSubmit={(e) => {
            e.preventDefault()
            if (ready) c.start()
          }}
        >
          {options && (
            <div className="lab-options">
              <label>
                Input
                <select
                  aria-label="Input format"
                  disabled={busy}
                  value={settings.input_format}
                  onChange={(e) => edit({ input_format: e.target.value as typeof settings.input_format })}
                >
                  <option value="auto">Auto</option>
                  <option value="chat">Chat template</option>
                  <option value="raw">Raw text</option>
                </select>
              </label>
              <label>
                Device
                <select
                  value={settings.device}
                  disabled={busy}
                  onChange={(e) => edit({ device: e.target.value as typeof settings.device })}
                >
                  <DeviceOptions sources={[view]} device={settings.device} />
                </select>
              </label>
              {isGG && (
                <label>
                  Observer
                  <select
                    value={settings.profile}
                    disabled={busy}
                    onChange={(e) => edit({ profile: e.target.value as typeof settings.profile })}
                  >
                    <option value="auto">Auto</option>
                    <option value="synchronous">Synchronous</option>
                    <option disabled={!retained} value="retained">
                      Retained{retained ? '' : ' · needs setup'}
                    </option>
                  </select>
                </label>
              )}
              <label>
                Hidden coordinate
                <input
                  aria-label="Hidden coordinate"
                  type="number"
                  min={0}
                  max={view.width - 1}
                  required
                  disabled={busy}
                  value={Number.isNaN(settings.coordinate) ? '' : settings.coordinate}
                  onChange={(e) => edit({ coordinate: e.target.valueAsNumber })}
                />
              </label>
              <label>
                Full residual
                <select
                  aria-label="Full residual"
                  value={settings.focus_layer ?? ''}
                  disabled={busy}
                  onChange={(e) => edit({ focus_layer: e.target.value === '' ? null : +e.target.value })}
                >
                  <option value="">Off</option>
                  {view.layers.map((b) => (
                    <option key={b.index} value={b.index}>
                      Layer {b.index}
                    </option>
                  ))}
                </select>
              </label>
              <label className="lab-check">
                <input
                  type="checkbox"
                  checked={settings.graph}
                  disabled={busy}
                  onChange={(e) => edit({ graph: e.target.checked })}
                />
                Execution graph
              </label>
              <label className="lab-check">
                <input
                  type="checkbox"
                  checked={settings.verify}
                  disabled={busy}
                  onChange={(e) => edit({ verify: e.target.checked })}
                />
                Verify output
              </label>
              <label className="lab-check">
                <input
                  type="checkbox"
                  checked={!!settings.heads}
                  disabled={busy || !view.layers.some((b) => !!b.heads)}
                  onChange={(e) => edit({ heads: e.target.checked })}
                />
                Head outputs
              </label>
              <label>
                Attention map
                <select
                  aria-label="Attention map"
                  disabled={busy}
                  value={settings.attention_layer ?? ''}
                  onChange={(e) => edit({ attention_layer: e.target.value === '' ? null : +e.target.value })}
                >
                  <option value="">Off</option>
                  {view.layers
                    .filter((b) => !!b.heads && b.heads <= 1024)
                    .map((b) => (
                      <option key={b.index} value={b.index}>
                        Layer {b.index}
                      </option>
                    ))}
                </select>
              </label>
              <label>
                Token attribution
                <select
                  aria-label="Token attribution"
                  disabled={busy}
                  value={settings.attribute || 0}
                  onChange={(e) => edit({ attribute: +e.target.value })}
                >
                  <option value="0">Off</option>
                  {[4, 8, 16, 32].map((n) => (
                    <option value={n} key={n}>
                      {n} positions
                    </option>
                  ))}
                </select>
              </label>
              {!!settings.attribute && (
                <>
                  <label>
                    Prediction
                    <input
                      type="number"
                      aria-label="Attribution prediction"
                      min={1}
                      max={settings.tokens}
                      required
                      disabled={busy}
                      value={Number.isNaN(settings.target_step) ? '' : (settings.target_step ?? 0) + 1}
                      onChange={(e) => edit({ target_step: e.target.valueAsNumber - 1 })}
                    />
                  </label>
                  <label>
                    First position
                    <input
                      type="number"
                      aria-label="First attribution position"
                      min={0}
                      max={511}
                      placeholder="Last N"
                      disabled={busy}
                      value={settings.attribute_from ?? ''}
                      onChange={(e) =>
                        edit({ attribute_from: e.target.value === '' ? null : e.target.valueAsNumber })
                      }
                    />
                  </label>
                </>
              )}
              <small>
                {settings.heads && 'Head outputs measure RMS by query head. '}
                {settings.attention_layer != null && 'Attention maps use a separate full-prefix replay. '}
                {!!settings.attribute &&
                  'Each attribution removes one input and runs another pass. Positions count from zero, including template tokens. '}
                {settings.focus_layer != null && (
                  <>
                    Capturing {number(view.width * view.config.streams)} values per input at L
                    {settings.focus_layer}. Full vectors may contain private information.{' '}
                  </>
                )}
                {settings.verify && 'Verification runs the prompt twice and compares all scores. '}
                Greedy decoding. Up to 256 input tokens. Auto uses the chat template when available. Raw text
                goes straight to the tokenizer.{' '}
                {isGG
                  ? retained
                    ? 'Auto retains block outputs until the end of each pass and uses more memory.'
                    : 'Use ./setup.sh --fast on Apple Silicon for the retained observer.'
                  : 'Hooks record decoder outputs and module calls.'}
              </small>
            </div>
          )}
          {!options && !signalValid && (
            <button type="button" className="link" onClick={() => toggle(true)}>
              Choose a prediction within the current limit
            </button>
          )}
          {!options && !coordValid && (
            <button type="button" className="link" onClick={() => toggle(true)}>
              Choose a hidden coordinate between 0 and {view.width - 1}
            </button>
          )}
          {!options && settings.focus_layer != null && (
            <button type="button" className="link" disabled={busy} onClick={() => toggle(true)}>
              Full residual · Layer {settings.focus_layer}
              <SlidersHorizontal size={13} />
            </button>
          )}
          <label className="lab-source">
            Source
            <select
              value={settings.run_id || ''}
              disabled={busy}
              onChange={(e) => edit({ run_id: e.target.value || null })}
            >
              <option value="">Base checkpoint</option>
              {jobs.map((j) => (
                <option key={j.id} value={j.id}>
                  Adapter · {j.name} · {j.id}
                </option>
              ))}
            </select>
          </label>
          <label className="lab-question">
            Prompt
            <textarea
              disabled={busy}
              required
              placeholder="What makes a sunset orange?"
              rows={3}
              maxLength={1500}
              value={settings.prompt}
              onChange={(e) => edit({ prompt: e.target.value })}
              onKeyDown={(e) => {
                if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) {
                  e.preventDefault()
                  e.currentTarget.form?.requestSubmit()
                }
              }}
            />
          </label>
          <div className="lab-submit">
            <label>
              Limit
              <input
                aria-label="Prediction limit"
                required
                type="number"
                min={1}
                max={192}
                disabled={busy}
                value={Number.isNaN(settings.tokens) ? '' : settings.tokens}
                onChange={(e) => edit({ tokens: e.target.valueAsNumber })}
              />
            </label>
            {busy ? (
              <button
                key="stop-trace"
                type="button"
                className="secondary"
                onClick={(e) => {
                  e.preventDefault()
                  c.stop()
                }}
              >
                <Square size={13} />
                Stop trace
              </button>
            ) : (
              <button key="submit-trace" type="submit" className="primary" disabled={!ready}>
                <AudioLines size={16} />
                Run trace
              </button>
            )}
          </div>
        </form>
      )}
      {c.reference && !c.offline && (
        <div className="force-run">
          <small>
            Use the pinned prompt and feed A’s choices to this source. Its own predictions stay visible.
          </small>
          <button
            type="button"
            className="secondary"
            disabled={busy || !coordValid}
            onClick={() => void c.follow()}
          >
            Follow reference
          </button>
        </div>
      )}
      {c.error && (
        <p role="alert" className="error">
          {c.error}
        </p>
      )}
      {(busy || s.prompt) && (
        <div className="lab-status" role="status">
          {busy && <LoaderCircle className="spin" size={14} />}
          {s.stage}
          {detail && (
            <span>
              {detail.adapter ? 'Adapter' : 'Base'} · {detail.profile}
            </span>
          )}
        </div>
      )}
      {s.end?.verification && (
        <p role="status" className={'lab-verified ' + s.end.verification.status}>
          {s.end.verification.status === 'match'
            ? 'Verified · All ' +
              s.end.verification.compared +
              (s.prompt?.sampling === 'teacher_forced'
                ? ' score vectors and choices match an unobserved run on this reference path.'
                : ' score vectors and token choices match ordinary generation.')
            : s.end.verification.status === 'different'
              ? 'Output mismatch' +
                (s.end.verification.first_difference
                  ? ' at prediction ' + s.end.verification.first_difference
                  : '') +
                '. Use caution with this observer.'
              : 'Verification unavailable. ' + s.end.verification.message}
        </p>
      )}
      {showing ? (
        <div className="lab-response">
          <div className="lab-head">
            <h3>{s.prompt?.sampling === 'teacher_forced' ? 'Reference path' : 'Output'}</h3>
            <small>
              {c.at < head - 1
                ? 'Prompt batch'
                : predictions + (predictions === 1 ? ' prediction' : ' predictions')}
            </small>
          </div>
          <div className="lab-answer" ref={output} dir="auto">
            {s.redacted
              ? 'Text removed from this recording'
              : c.at < head - 1
                ? 'The last prompt position predicts the first token.'
                : generated?.output || (generated?.stop ? 'Stop token' : 'Waiting for text…')}
          </div>
          {generated && (
            <div className="lab-next">
              {generated.forced && (
                <p className="force-note">
                  Forced {tokenLabel(generated.forced)} · {(100 * generated.forced[2]).toFixed(2)}% ·{' '}
                  {generated.agreed ? 'greedy match' : 'greedy choice differs'}
                </p>
              )}
              <div className="lab-head">
                <small>
                  {generated.forced ? 'Model predictions' : generated.stop ? 'Stop token' : 'Next token'}
                </small>
                <small>Probability</small>
              </div>
              {generated.next.map(([id, piece, p], i) => (
                <div key={i} title={id != null ? 'Token ' + id + ' · ' + piece : undefined}>
                  <span style={{ width: 100 * p + '%' }} />
                  <code>{s.redacted ? 'Rank ' + (i + 1) : tokenLabel([id, piece])}</code>
                  <b>{(p * 100).toFixed(p >= 0.01 ? 1 : 3)}%</b>
                </div>
              ))}
            </div>
          )}
        </div>
      ) : (
        !busy && (
          <div className="lab-preamble">
            <h3>Follow a prediction</h3>
            <p>
              Run a prompt to see its input tokens, block activity and the next-token probabilities. Jump to
              any position to inspect the computation.
            </p>
            <small>
              Runs locally. Trace prompts stay out of run history. The model shares compute with experiments.
            </small>
          </div>
        )
      )}
      {detail && (
        <small className="lab-provenance">
          {detail.device} · {number(detail.tokens.length)}{' '}
          {detail.tokens.length === 1 ? 'input token' : 'input tokens'} · {detail.input_format ?? 'chat'} ·{' '}
          {detail.sampling}
          {detail.run_id && (
            <>
              {' '}
              · <a href={'#/runs/' + detail.run_id}>{detail.run_id}</a>
            </>
          )}
        </small>
      )}
    </section>
  )
}

export function Transport({ capture: c }: { capture: Capture }) {
  const { at, last, current, trace: s } = c
  const rail = useRef<HTMLDivElement>(null)
  useEffect(() => {
    const box = rail.current
    if (!box) return
    const el = box.children[at] as HTMLElement | undefined
    if (
      el &&
      (el.offsetLeft < box.scrollLeft || el.offsetLeft + el.offsetWidth > box.scrollLeft + box.clientWidth)
    )
      box.scrollLeft = el.offsetLeft - box.clientWidth / 2 + el.offsetWidth / 2
  }, [at])
  if (!s.prompt) return null
  const input = s.prompt.tokens.length
  if (!current)
    return (
      <div className="lab-transport">
        <small>
          {input} {input === 1 ? 'formatted input token' : 'formatted input tokens'}
        </small>
        <div className="lab-tokens">
          {s.prompt.tokens.map((t, i) => (
            <span key={i}>{tokenLabel(t)}</span>
          ))}
        </div>
      </div>
    )
  const token = tokenLabel(current.token)
  return (
    <div className="lab-transport">
      <div className="lab-head">
        <span className="lab-time">
          <b>{at < input ? 'Prompt' : 'Decode'}</b>
          <code title={token}>{s.redacted ? 'Position ' + (at + 1) : token}</code>
          {current.token[0] != null && <small>#{current.token[0]}</small>}
        </span>
        <span className="lab-ms">
          {current.pass.time_ms.toFixed(1)} ms{at < input ? ' batch' : ''}
        </span>
      </div>
      <div className="lab-tokens" ref={rail} role="group" aria-label="Input token positions">
        {s.positions.map((p, i) => (
          <button
            type="button"
            key={i}
            aria-pressed={i === at}
            className={i < input ? 'prefill' : 'decode'}
            tabIndex={i === at ? 0 : -1}
            title={
              'Position ' + (i + 1) + (s.redacted ? '' : ' · ' + tokenLabel(p.token) + ' · #' + p.token[0])
            }
            aria-label={'Position ' + (i + 1) + ' · ' + tokenLabel(p.token)}
            onClick={() => c.seek(i)}
            onKeyDown={(e) => {
              const next = (
                { ArrowLeft: i - 1, ArrowRight: i + 1, Home: 0, End: last } as Record<string, number>
              )[e.key]
              if (next == null || next < 0 || next > last) return
              e.preventDefault()
              c.seek(next)
              ;(rail.current?.children[next] as HTMLButtonElement)?.focus({ preventScroll: true })
            }}
          >
            {s.redacted ? i + 1 : tokenLabel(p.token)}
          </button>
        ))}
      </div>
      <div className="lab-play">
        <IconButton title="First input" disabled={at === 0} onClick={() => c.seek(0)}>
          <SkipBack size={13} />
        </IconButton>
        <IconButton title="Previous position" disabled={!at} onClick={() => c.seek(at - 1)}>
          <ChevronLeft size={15} />
        </IconButton>
        <IconButton title={c.playing ? 'Pause replay' : 'Play replay'} disabled={!last} onClick={c.toggle}>
          {c.playing ? <Pause size={14} /> : <Play size={14} />}
        </IconButton>
        <IconButton title="Next position" disabled={at === last} onClick={() => c.seek(at + 1)}>
          <ChevronRight size={15} />
        </IconButton>
        <input
          type="range"
          min={1}
          max={last + 1}
          value={at + 1}
          aria-label="Trace position"
          onChange={(e) => c.seek(e.target.valueAsNumber - 1)}
        />
        <code>
          {at + 1} / {last + 1}
        </code>
        <select
          aria-label="Replay speed in positions per second"
          value={c.speed}
          onChange={(e) => c.setSpeed(+e.target.value)}
        >
          {[1, 3, 6, 12, 24, 48].map((n) => (
            <option key={n} value={n}>
              {n}/s
            </option>
          ))}
        </select>
        <IconButton
          title={c.busy ? 'Follow live' : 'Last input'}
          aria-pressed={c.busy && c.cursor == null}
          onClick={() => c.seek(null)}
        >
          <FastForward size={14} />
        </IconButton>
      </div>
    </div>
  )
}
export function Tools({ capture: c, view }: { capture: Capture; view: Network }) {
  const [modal, show] = useState(false)
  const [redact, setRedact] = useState(false)
  const [failure, fail] = useState('')
  if (c.offline) return null
  async function download(html: boolean) {
    try {
      await save(view, c.trace, redact, html)
      show(false)
    } catch (e) {
      fail(errorText(e))
    }
  }
  return (
    <div className="lab-actions">
      {(c.trace.end || c.reference) && (
        <button
          className="secondary"
          disabled={c.busy || (!c.reference && c.trace.end?.verification?.status === 'different')}
          type="button"
          aria-pressed={!!c.reference}
          onClick={c.pin}
        >
          {c.reference ? <PinOff size={14} /> : <Pin size={14} />}
          {c.reference ? 'Unpin' : 'Pin for comparison'}
        </button>
      )}
      {c.trace.end && (
        <button
          className="secondary"
          disabled={c.busy}
          type="button"
          onClick={() => {
            fail('')
            show(true)
          }}
        >
          <Download size={14} />
          Save replay
        </button>
      )}
      {modal && (
        <Modal title="Save replay" close={() => show(false)}>
          <div className="lab-download">
            <p>
              Save a self-contained recording with the architecture, measurements and captured operations. The
              model weights stay here.
            </p>
            <label className="lab-check">
              <input type="checkbox" checked={!redact} onChange={(e) => setRedact(!e.target.checked)} />
              Include text and token IDs
            </label>
            <small>
              {redact
                ? 'Full residuals, text and IDs are removed. Remaining measurements and probabilities may still reveal sensitive information.'
                : 'This includes the formatted prompt, output, token choices, any full residuals and score hashes. Check the content before sharing.'}
            </small>
            {failure && <p role="alert">{failure}</p>}
            <div className="row">
              <button className="primary" onClick={() => download(true)}>
                Offline HTML
              </button>
              <button className="secondary" onClick={() => download(false)}>
                JSON data
              </button>
            </div>
          </div>
        </Modal>
      )}
    </div>
  )
}

export function Reference({ capture: c }: { capture: Capture }) {
  const { trace: s, reference: r, at } = c
  if (!r?.prompt) return null
  if (s.end?.verification?.status === 'different')
    return (
      <p className="lab-hint">
        Comparison disabled because the observed scores differ from ordinary generation.
      </p>
    )
  if (r === s || !s.prompt)
    return (
      <p className="lab-hint">
        Pinned{' '}
        <b>
          {c.referenceLabel} {r.prompt.run_id && '· ' + r.prompt.run_id}
        </b>
        . Keep the prompt and choose an adapter or another compatible checkpoint from the model menu.
      </p>
    )
  if (!aligned(r.prompt, s.prompt))
    return (
      <p className="lab-hint">
        The checkpoint revision, network layout or vocabulary is incompatible with the pinned trace. Activity
        deltas are hidden.
      </p>
    )
  const n = match(r, s),
    p = r.prompt.tokens.length
  const mismatch = n >= 0 && n < Math.min(s.positions.length, r.positions.length)
  const first = r.steps.findIndex((v, i) => s.steps[i] && v.next[0][0] !== s.steps[i].next[0][0])
  return (
    <div className="lab-reference">
      <div>
        <Pin size={14} />
        <b>
          Reference · {c.referenceLabel} · {r.prompt.run_id || 'Base'}
        </b>
        {n < 0 ? (
          'Input tokens differ. Activity deltas are hidden.'
        ) : first >= 0 ? (
          <button className="link" onClick={() => c.seek(p - 1 + first)}>
            First difference · prediction {first + 1}
            <ArrowRight size={14} />
          </button>
        ) : (
          'Same choices for ' + Math.min(r.steps.length, s.steps.length) + ' predictions'
        )}
        {mismatch && at >= n ? <span>Different input histories here</span> : null}
      </div>
      <p dir="auto">{r.end?.output || 'No output text'}</p>
      {s.prompt.model_id !== r.prompt.model_id && (
        <small>
          Matching structure and vocabulary. Check that the models share a common origin before interpreting
          differences. Quantization can also change the values.
        </small>
      )}
    </div>
  )
}
