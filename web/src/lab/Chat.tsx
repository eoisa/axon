import { DeviceOptions } from '../Runtime'
import { useEffect, useRef, useState } from 'react'
import {
  ArrowUp,
  ArrowDownToLine,
  ChevronDown,
  ChevronUp,
  MessageSquarePlus,
  Power,
  SlidersHorizontal,
  Square,
  AudioLines,
} from 'lucide-react'
import { IconButton } from '../common'
import type { Job } from '../data'
import type { ChatOptions, ChatState } from './useChat'
import { number, value, type Network } from './records'
import './chat.css'

function save(c: ChatState) {
  const href = URL.createObjectURL(
    new Blob([JSON.stringify(c.history, null, 2)], { type: 'application/json' }),
  )
  const link = document.createElement('a')
  link.download = 'axon-conversation.json'
  link.href = href
  link.click()
  setTimeout(() => URL.revokeObjectURL(href), 3000)
}

export function ChatPanel({ c, view, jobs }: { c: ChatState; view: Network; jobs: Job[] }) {
  const [settings, open] = useState(false)
  const { status, options: o, edit, turns, busy } = c
  const bottom = turns.at(-1)
  const same = status?.loaded && status.model_id === view.id && status.run_id === o.run_id
  const warm =
    same &&
    status.device === o.device &&
    status.context === o.context &&
    status.text_only === (o.sampling === 'off')
  const thread = useRef<HTMLDivElement>(null)
  const follow = useRef(true)
  const input = useRef<HTMLTextAreaElement>(null)
  useEffect(() => {
    const el = thread.current
    if (el && follow.current) el.scrollTop = el.scrollHeight
  }, [bottom?.text, turns.length, busy])
  function submit() {
    follow.current = true
    open(false)
    void c.send()
  }
  return (
    <section className="conversation">
      <div className="lab-head">
        <h2>Conversation</h2>
        <div className="row">
          <IconButton
            title="New chat"
            disabled={busy || (!turns.length && !c.draft)}
            onClick={() => {
              c.reset()
              input.current?.focus()
            }}
          >
            <MessageSquarePlus size={16} />
          </IconButton>
          <IconButton title="Download messages" disabled={busy || !c.history.length} onClick={() => save(c)}>
            <ArrowDownToLine size={16} />
          </IconButton>
          <IconButton
            title="Unload chat model"
            disabled={busy || !status?.loaded || status.busy}
            onClick={() => void c.unload()}
          >
            <Power size={15} />
          </IconButton>
        </div>
      </div>
      <div className="chat-state">
        <span
          data-warm={!!warm || busy}
          title={
            busy
              ? bottom?.ready?.device
              : warm
                ? 'Idle models unload after three minutes or when another job needs compute.'
                : 'Weights load when you send a message.'
          }
        >
          <i />
          {busy
            ? bottom?.status
            : warm
              ? 'Model loaded'
              : status?.busy
                ? 'Compute busy'
                : status?.loaded
                  ? same
                    ? 'Reload on send'
                    : 'Other model loaded'
                  : 'On demand'}
        </span>
        <button
          type="button"
          className="link"
          aria-expanded={settings}
          disabled={busy}
          onClick={() => open(!settings)}
        >
          <SlidersHorizontal size={13} />
          Chat settings{settings ? <ChevronUp size={13} /> : <ChevronDown size={13} />}
        </button>
      </div>
      <form
        onSubmit={(e) => {
          e.preventDefault()
          submit()
        }}
      >
        {settings && (
          <div className="lab-options">
            <label className="chat-wide">
              Source
              <select value={o.run_id || ''} onChange={(e) => edit({ run_id: e.target.value || null })}>
                <option value="">Base checkpoint</option>
                {jobs.map((j) => (
                  <option value={j.id} key={j.id}>
                    Adapter · {j.name} · {j.id}
                  </option>
                ))}
              </select>
            </label>
            <label>
              Context
              <select value={o.context} onChange={(e) => edit({ context: Number(e.target.value) })}>
                {[2048, 4096, 8192].map((n) => (
                  <option value={n} key={n}>
                    {number(n)}
                  </option>
                ))}
              </select>
            </label>
            <label>
              Reply limit
              <input
                type="number"
                min={1}
                max={1024}
                required
                value={o.tokens || ''}
                onChange={(e) => edit({ tokens: Number(e.target.value) })}
              />
            </label>
            <label>
              Device
              <select
                value={o.device}
                onChange={(e) => edit({ device: e.target.value as ChatOptions['device'] })}
              >
                <DeviceOptions sources={[view]} device={o.device} />
              </select>
            </label>
            <label>
              Format
              <select
                value={o.input_format}
                onChange={(e) => edit({ input_format: e.target.value as ChatOptions['input_format'] })}
              >
                <option value="auto">Auto</option>
                <option value="chat">Template</option>
                <option value="raw">Raw</option>
              </select>
            </label>
            <small>
              Context includes the reply and is capped by the model. Oldest full turns drop first. Changing
              source keeps the conversation. Use New chat for a fresh start.
            </small>
          </div>
        )}
        <div
          className="chat-thread"
          tabIndex={0}
          role="region"
          aria-label="Conversation history"
          ref={thread}
          onScroll={(e) => {
            const el = e.currentTarget
            follow.current = el.scrollHeight - el.scrollTop - el.clientHeight < 45
          }}
        >
          {!turns.length ? (
            <div className="chat-empty">
              <div className="chat-mark">
                <AudioLines size={22} />
              </div>
              <strong>Watch the model respond</strong>
              <small>
                Send a message to see activity across {view.depth} blocks. Select a reply to revisit its
                readings.
              </small>
              <button
                type="button"
                onClick={() => {
                  c.write('Why do sunsets look orange?')
                  input.current?.focus()
                }}
              >
                Why do sunsets look orange?
              </button>
            </div>
          ) : (
            turns.map((t, i) => (
              <div className="chat-pair" key={i}>
                <p className="chat-in">{t.prompt}</p>
                <div className="chat-byline">
                  <b>Axon · {t.options.run_id || 'Base'}</b>
                  {t.ready && (
                    <span title={t.ready.device + ' · ' + t.ready.format + ' · ' + t.ready.observer}>
                      {t.ready.reused ? 'Reused' : 'Loaded'} · {number(t.ready.inputs)} in
                    </span>
                  )}
                </div>
                <p className="chat-out">
                  {t.text || (t.end ? 'No visible text' : t.status)}
                  {!t.end && !t.partial && <i className="chat-cursor" />}
                </p>
                <div className="chat-results">
                  <span>
                    {t.end
                      ? (t.end.reason === 'limit' ? 'Limit · ' : '') +
                        t.end.generated +
                        ' out' +
                        (t.end.rate ? ' · ' + t.end.rate.toFixed(1) + ' t/s' : '')
                      : t.partial
                        ? t.status + ' · omitted from history'
                        : t.length + ' predictions'}
                  </span>
                  {!!t.samples.length && (
                    <button
                      type="button"
                      aria-pressed={i === c.latest}
                      onClick={() => c.select(i)}
                      aria-label={'Inspect reply ' + (i + 1)}
                    >
                      <AudioLines size={13} />
                      {t.samples.length} {t.samples.length === 1 ? 'sample' : 'samples'}
                    </button>
                  )}
                  {t.archived && <span>Readings expired</span>}
                </div>
                {!!t.ready?.dropped && (
                  <small>
                    Omitted {t.ready.dropped} earlier {t.ready.dropped === 1 ? 'turn' : 'turns'} from this
                    input.
                  </small>
                )}
              </div>
            ))
          )}
        </div>
        {c.problem && (
          <div className="chat-error" role="alert">
            {c.problem}
          </div>
        )}
        <div className="chat-compose">
          <textarea
            aria-label="Message"
            ref={input}
            value={c.draft}
            maxLength={32768}
            placeholder={turns.length ? 'Ask a follow-up…' : 'Message this model…'}
            onChange={(e) => c.write(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter' && (e.ctrlKey || e.metaKey) && !e.nativeEvent.isComposing) {
                e.preventDefault()
                if (!busy && c.draft.trim()) e.currentTarget.form?.requestSubmit()
              }
            }}
          />
          <div className="chat-send">
            <select
              aria-label="Network sampling"
              disabled={busy}
              value={o.sampling}
              onChange={(e) => edit({ sampling: e.target.value as ChatOptions['sampling'] })}
            >
              <option value="overview">Overview</option>
              <option value="every">Every token</option>
              <option value="off">Text only</option>
            </select>
            {busy ? (
              <button
                key="stop"
                type="button"
                className="secondary"
                onClick={(event) => {
                  event.preventDefault()
                  c.stop()
                }}
              >
                <Square size={13} />
                Stop
              </button>
            ) : (
              <button
                key="send"
                type="submit"
                className="primary"
                title="Send with Ctrl or ⌘ and Enter"
                disabled={!c.draft.trim() || !o.tokens}
              >
                <ArrowUp size={15} />
                Send
              </button>
            )}
          </div>
        </div>
      </form>
      <small className="chat-foot">
        {o.run_id ? 'Adapter ' + o.run_id + ' · ' : ''}
        {o.sampling === 'overview'
          ? 'Samples every 16 predictions'
          : o.sampling === 'every'
            ? 'Records every prediction'
            : 'Network sampling off'}{' '}
        · {number(o.context)} context
      </small>
    </section>
  )
}

export function ChatRibbon({
  c,
  layer,
  streams,
  stream,
  change,
}: {
  c: ChatState
  layer: number
  streams: number
  stream: number
  change: (n: number) => void
}) {
  const { turn, sample } = c
  const cell = sample?.cells[layer]
  return (
    <div className="chat-ribbon">
      <div className="lab-readout">
        <span>
          {sample
            ? 'Reply ' + (c.latest + 1) + ' · Prediction ' + (sample.step + 1)
            : (turn?.status ?? 'Awaiting first message')}
        </span>
        <span>
          {cell
            ? 'L' + layer + ' · RMS ' + value(cell[4 * stream], 5)
            : turn?.options.sampling === 'off'
              ? 'Text only'
              : 'No reading'}
        </span>
        {streams > 1 && (
          <select
            aria-label="Chat residual stream"
            className="lab-mini"
            value={stream}
            onChange={(e) => change(Number(e.target.value))}
          >
            {Array.from({ length: streams }, (_, i) => (
              <option value={i} key={i}>
                Stream {i + 1}
              </option>
            ))}
          </select>
        )}
        {sample && (
          <code title={'Predicted ID ' + sample.id}>{sample.piece.trim() || 'ID ' + sample.id}</code>
        )}
      </div>
      {!!turn?.samples.length && (
        <div className="chat-scrub">
          <input
            type="range"
            min={0}
            max={Math.max(0, turn.samples.length - 1)}
            aria-label="Chat sample"
            value={c.index}
            onChange={(e) => c.seek(Number(e.target.value))}
          />
          <button type="button" className="link" onClick={() => c.select(-1)}>
            Latest
          </button>
        </div>
      )}
      <div className="chat-facts">
        {turn?.ready ? (
          <>
            {number(turn.ready.inputs)} / {number(turn.ready.context)} input · {turn.ready.format} ·{' '}
            {turn.ready.observer}
            {turn.end ? ' · ' + Math.round(turn.end.first_ms) + ' ms to first token' : ''}
          </>
        ) : (
          'Messages stay in this tab. Changing models or leaving Studio clears the conversation.'
        )}
      </div>
    </div>
  )
}
