import { useState } from 'react'
import { createRoot } from 'react-dom/client'
import { GB } from './data'
import { ModelIcon } from './common'
import { coverage, MapButtons } from './Coverage'
import { Explorer } from './Explorer'
import type { Snapshot } from './snapshot.mjs'
import './style.css'
import './layers.css'

const records: Snapshot[] = JSON.parse(document.getElementById('axon-layers')!.textContent!)
const count = (n: number) => n + (n === 1 ? ' trial' : ' trials')
const label = (r: Snapshot) => [r.model.name, r.algorithm, count(r.trials), r.id].join(' · ')
function Layers() {
  const [index, setIndex] = useState(0)
  const [alternate, switchMap] = useState(false)
  const run = records[index]
  if (!run)
    return (
      <main className="offline">
        <h1>3D layer explorer</h1>
        <p>Open a completed Axon run and choose Files → Save 3D view.</p>
      </main>
    )
  const { model, range, signal, algorithm, reference } = run
  const map = coverage(algorithm, range, run.edited, reference, alternate)
  const other = map.alternate
  return (
    <main className="offline">
      <div className="offline-head">
        <h1>
          <img
            alt=""
            src={document.querySelector<HTMLLinkElement>('link[rel=icon]')!.href}
            width={30}
            height={30}
          />
          Axon <span>3D layer explorer</span>
        </h1>
        {records.length > 1 ? (
          <label>
            <span>Run</span>
            <select
              value={index}
              onChange={(e) => {
                switchMap(false)
                setIndex(Number(e.target.value))
              }}
            >
              {records.map((r, i) => (
                <option key={r.id} value={i}>
                  {label(r)}
                </option>
              ))}
            </select>
          </label>
        ) : (
          <span className="offline-id">{run.id}</span>
        )}
      </div>
      <Explorer
        model={model}
        range={map.range}
        signal={other ? undefined : signal}
        comparison={map.comparison}
        initialView="layers"
        gains={other ? undefined : run.gains}
        taper={other ? undefined : run.taper}
        edited={map.edited}
      >
        <div className="static-model" title={model.name}>
          <ModelIcon arch={model.arch} />
          <span className="model-name">
            <strong>{model.name}</strong>
            <small>
              {model.format}
              <b>·</b>
              {model.quant}
              <b>·</b>
              {GB(model.bytes)}
            </small>
          </span>
        </div>
        {map.comparison && reference && (
          <MapButtons label={algorithm} other={reference.label} alternate={other} onChange={switchMap} />
        )}
      </Explorer>
      <div className="offline-caption">
        <div className="offline-trial" aria-live="polite">
          {other && reference ? (
            <>
              <strong>{reference.label}</strong>
              <span>{reference.layers.length} changed blocks</span>
              <span>
                {map.comparison?.shared} also edited by {algorithm}
              </span>
            </>
          ) : (
            <>
              <strong>{algorithm}</strong>
              <span>
                Trial {run.number} of {run.trials}
              </span>
              <span>
                {run.taper ? 'Nominal strength' : 'Strength'}{' '}
                {run.gains.map((x) => Number(x.toFixed(5))).join(' / ')}
              </span>
            </>
          )}
        </div>
        <p>
          One ring per block. Orange bars mark the selected range.{' '}
          {map.comparison && <>The violet strip shows {map.comparison.label}. </>}
          {other ? (
            <>The reference shows which blocks changed. It has no Axon activation measurements. </>
          ) : (
            <>
              Bar heights show
              {algorithm === 'Classic'
                ? ' the paired activation signal'
                : run.taper
                  ? ' agreement weighted by layer multipliers'
                  : ' split-half agreement'}{' '}
              relative to the peak in this run. Pin an edited layer to see its strength.{' '}
            </>
          )}
          Dots and links are illustrative. The final block is reserved for output.
        </p>
        <details>
          <summary>Camera controls</summary>
          <p>
            Drag to rotate. Shift-drag to pan. Scroll or pinch to zoom. Click the percentage to fit. Select a
            ring or number to inspect it. With the network in focus, use arrow keys to step, Home and End to
            jump, WASD to orbit, Q and E to roll, and 0 to reset.
          </p>
        </details>
      </div>
    </main>
  )
}
createRoot(document.getElementById('root')!).render(<Layers />)
