import { createRoot } from 'react-dom/client'
import { ModelSelect } from '../Explorer'
import { type Model, bounds } from '../data'
import { NetworkStudio } from './NetworkStudio'
import { replay, type Recording } from './records'
import '../style.css'

function Offline() {
  const raw = document.getElementById('axon-trace')?.textContent
  if (!raw?.trim().startsWith('{'))
    return (
      <main className="wrap lab-offline">
        <h1>Trace replay</h1>
        <p>Choose Live in Axon Studio, run a prompt and save the replay as offline HTML.</p>
      </main>
    )
  let data: Recording
  try {
    data = JSON.parse(raw)
    replay(data)
  } catch {
    return (
      <main className="wrap lab-offline">
        <h1>Incomplete recording</h1>
        <p>Export a new replay in Studio.</p>
      </main>
    )
  }
  const v = data.view
  const model: Model = {
    id: v.id,
    name: v.arch + ' · ' + v.format,
    arch: v.arch,
    format: v.format,
    bytes: v.bytes,
    layers: v.depth,
    width: v.width,
    quant: v.depth + ' layers',
    ready: false,
    reason: 'Offline',
    source: '',
    shards: Math.max(1, ...v.tensors.map((t) => t.shard)),
    estimated_memory: 0,
  }
  return (
    <main className="wrap lab-offline">
      <header className="page-title">
        <h1>
          <img
            src={document.querySelector<HTMLLinkElement>('link[rel=icon]')!.href}
            width={30}
            height={30}
            alt=""
          />
          Axon <span>Trace replay</span>
        </h1>
        <small>
          Offline · {data.redacted ? 'Text removed' : 'Includes token text'} · {v.layout.slice(0, 12)}
        </small>
      </header>
      <div className="workspace">
        <NetworkStudio model={model} range={bounds(v.depth)} recording={data}>
          <ModelSelect model={model} />
        </NetworkStudio>
      </div>
      <p className="lab-hint">
        This file contains a recorded inference. It works offline and contains no model weights. The orange
        range is a visual guide. The positions of objects in space are a layout choice.
      </p>
    </main>
  )
}
createRoot(document.getElementById('root')!).render(<Offline />)
