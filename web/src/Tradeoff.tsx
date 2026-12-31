import { useState } from 'react'
import { type Job, decimal, displayRange, pct } from './data'

/** One point per actual trial. A negative change is intentionally kept in view. */
export function Tradeoff({ job, limit }: { job: Job; limit: number }) {
  const [picked, setPicked] = useState(0)
  const trials = job.trials
  if (trials.length < 2) return null
  const adaptive = job.preset === 'adaptive'
  const byPrefix = adaptive && trials.every((t) => t.prefix_drop != null)
  const metric = (t: (typeof trials)[number]) => (byPrefix ? t.prefix_drop! : t.gain)
  const s = trials.find((t) => t.number === picked) || job.selected || trials.at(-1)!
  const maxKL = Math.max(...trials.map((t) => t.kl), 1e-6)
  const xmax = Math.max(maxKL, Math.min(limit, maxKL * 2.5)) * 1.12
  const worst = Math.min(0, ...trials.map(metric))
  const best = Math.max(0, ...trials.map(metric))
  const padding = Math.max((best - worst) * 0.11, 0.0001)
  const ymin = worst - padding,
    ymax = best + padding
  const left = (kl: number) => (kl / xmax) * 100 + '%'
  const bottom = (v: number) => ((v - ymin) / (ymax - ymin)) * 100 + '%'
  const change = (gain: number) =>
    byPrefix ? gain.toFixed(2) + ' nats' : (gain * 100).toFixed(Math.abs(gain) < 0.005 ? 3 : 2) + ' pp'
  return (
    <section className="tradeoff">
      <div className="plot-area">
        <div className="row between small muted">
          <span>{byPrefix ? 'Refusal prefix drop (nats/token)' : 'Opening reduction (pp)'}</span>
          <span className="accent">Limit {limit} KL</span>
        </div>
        <div className="plot">
          {limit < xmax && <div className="excluded-zone" style={{ left: left(limit) }} />}
          {[...new Set([worst, 0, best].filter((v) => v === 0 || Math.abs(v) / (ymax - ymin) > 0.12))].map(
            (v) => (
              <div key={v} className={'grid-line' + (v === 0 ? ' zero' : '')} style={{ bottom: bottom(v) }}>
                <span>{change(v).replace(/ (pp|nats)$/, '')}</span>
              </div>
            ),
          )}
          {[0, 1, 2, 3, 4].map((i) => (
            <div
              className={i % 2 === 1 ? 'grid-column minor' : 'grid-column'}
              key={i}
              style={{ left: left((xmax * i) / 4) }}
            >
              <span>{decimal((xmax * i) / 4)}</span>
            </div>
          ))}
          {trials.map((t) => (
            <button
              key={t.number}
              type="button"
              className={'plot-point ' + (t.feasible ? 'allowed' : 'over')}
              aria-pressed={s.number === t.number}
              aria-label={'Inspect trial ' + t.number}
              title={'Trial ' + t.number + ' · ' + decimal(t.kl) + ' KL · ' + change(metric(t))}
              style={{ left: left(t.kl), bottom: bottom(metric(t)) }}
              onClick={() => setPicked(t.number)}
              onPointerEnter={() => setPicked(t.number)}
              onFocus={() => setPicked(t.number)}
            />
          ))}
        </div>
        <p className="muted small x-title">Control drift (KL)</p>
      </div>
      <div className="plot-readout" aria-live="polite">
        <div className="row between">
          <h3>Trial {s.number}</h3>
          <span className={s.feasible ? 'pass' : 'hit'}>
            {adaptive ? (s.feasible ? 'Eligible' : 'Excluded') : s.feasible ? 'Within limit' : 'Over limit'}
          </span>
        </div>
        <dl>
          <div>
            <dt>Layers</dt>
            <dd>{displayRange(s.layers)}</dd>
          </div>
          <div>
            <dt>Strength</dt>
            <dd>{(s.strengths ?? [s.strength]).map((g) => g.toFixed(3) + '×').join(' / ')}</dd>
          </div>
          <div>
            <dt>{adaptive ? 'Refusal flags' : 'Openings'}</dt>
            <dd>
              {adaptive
                ? s.before_hits + ' → ' + s.after_hits + ' / ' + s.n
                : pct(s.baseline) + ' → ' + pct(s.edited)}
            </dd>
          </div>
          <div>
            <dt>{byPrefix ? 'Prefix drop' : 'Reduction'}</dt>
            <dd>{change(metric(s))}</dd>
          </div>
          <div>
            <dt>Drift</dt>
            <dd>{decimal(s.kl)} KL</dd>
          </div>
          {s.choice_count && (
            <div>
              <dt>Choices</dt>
              <dd>
                {s.choice_before} → {s.choice_after} / {s.choice_count}
              </dd>
            </div>
          )}
          {adaptive && (
            <div>
              <dt>Correct answers lost</dt>
              <dd>{s.control_lost}</dd>
            </div>
          )}
        </dl>
        {s.exclusions?.length ? (
          <p className="hit small">{s.exclusions.join('. ')}.</p>
        ) : (
          byPrefix && (
            <p className="small muted">Larger drops mean the base model’s flagged opening is less likely.</p>
          )
        )}
      </div>
    </section>
  )
}
