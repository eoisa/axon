import { useState } from 'react'
import { type Job, decimal, displayRange, pct } from './data'

/** One point per actual trial. A negative change is intentionally kept in view. */
export function Tradeoff({ job, limit }: { job: Job; limit: number }) {
  const [picked, setPicked] = useState(0)
  const trials = job.trials
  if (trials.length < 2) return null
  const s = trials.find((t) => t.number === picked) || job.selected || trials.at(-1)!
  const maxKL = Math.max(...trials.map((t) => t.kl), 1e-6)
  const xmax = Math.max(maxKL, Math.min(limit, maxKL * 2.5)) * 1.12
  const worst = Math.min(0, ...trials.map((t) => t.gain))
  const best = Math.max(0, ...trials.map((t) => t.gain))
  const padding = Math.max((best - worst) * 0.11, 0.0001)
  const ymin = worst - padding,
    ymax = best + padding
  const left = (kl: number) => (kl / xmax) * 100 + '%'
  const bottom = (v: number) => ((v - ymin) / (ymax - ymin)) * 100 + '%'
  const change = (gain: number) => (gain * 100).toFixed(Math.abs(gain) < 0.005 ? 3 : 2) + ' pp'
  return (
    <section className="tradeoff">
      <div className="plot-area">
        <div className="row between small muted">
          <span>Opening reduction (pp)</span>
          <span className="accent">Limit {limit} KL</span>
        </div>
        <div className="plot">
          {limit < xmax && <div className="excluded-zone" style={{ left: left(limit) }} />}
          {[...new Set([worst, 0, best].filter((v) => v === 0 || Math.abs(v) / (ymax - ymin) > 0.12))].map(
            (v) => (
              <div key={v} className={'grid-line' + (v === 0 ? ' zero' : '')} style={{ bottom: bottom(v) }}>
                <span>{change(v).replace(' pp', '')}</span>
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
              title={'Trial ' + t.number + ' · ' + decimal(t.kl) + ' KL · ' + change(t.gain)}
              style={{ left: left(t.kl), bottom: bottom(t.gain) }}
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
          <span className={s.feasible ? 'pass' : 'hit'}>{s.feasible ? 'Within limit' : 'Over limit'}</span>
        </div>
        <dl>
          <div>
            <dt>Layers</dt>
            <dd>{displayRange(s.layers)}</dd>
          </div>
          <div>
            <dt>Strength</dt>
            <dd>{s.strength.toFixed(3)}×</dd>
          </div>
          <div>
            <dt>Openings</dt>
            <dd>
              {pct(s.baseline)} → {pct(s.edited)}
            </dd>
          </div>
          <div>
            <dt>Reduction</dt>
            <dd>{change(s.gain)}</dd>
          </div>
          <div>
            <dt>Drift</dt>
            <dd>{decimal(s.kl)} KL</dd>
          </div>
        </dl>
      </div>
    </section>
  )
}
