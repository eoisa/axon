// Read-only layer figure for a standalone comparison page.
// The optional comparison supplies measured indices from a separate artifact.
import { useState } from 'react'
import { createRoot } from 'react-dom/client'
import { Explorer } from './Explorer'
import { coverage, MapButtons, type BlockMap } from './Coverage'
import type { Job, Model } from './data'
import './style.css'
import './figure.css'

type FigureData = { label: string; model: Model; run: Job; other?: BlockMap }

function Diagram({ label, model, run, other }: FigureData) {
  const [alternate, switchMap] = useState(false)
  const trial = run.selected!
  const map = coverage(label, trial.layers, run.edited_layers, other, alternate)
  const theirs = map.alternate
  const basis = trial.basis && run.direction_sets?.[trial.basis]
  return (
    <Explorer
      model={model}
      signal={theirs ? undefined : run.signal}
      range={map.range}
      comparison={map.comparison}
      edited={map.edited}
      gains={theirs ? undefined : (trial.strengths ?? [trial.strength])}
      taper={theirs || !basis ? undefined : basis.gain_by_layer}
    >
      {map.comparison && other ? (
        <MapButtons label={label} other={other.label} alternate={theirs} onChange={switchMap} />
      ) : (
        <span className="map-title">
          {label} <small>3D layers</small>
        </span>
      )}
    </Explorer>
  )
}

// Keep the report's typography, navigation and tables independent of the Studio CSS.
export function mount(node: HTMLElement, data: FigureData) {
  const shadow = node.attachShadow({ mode: 'open' })
  const style = document.createElement('style')
  style.textContent = '__AXON_FIGURE_CSS__'
  const host = document.createElement('div')
  shadow.append(style, host)
  const root = createRoot(host)
  root.render(<Diagram {...data} />)
  return () => root.unmount()
}
