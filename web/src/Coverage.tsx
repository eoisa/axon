// Compare the locations of edits. Signal and strength belong only to the fitted run.
import type { Range } from './data'
import './coverage.css'

export type BlockMap = { label: string; layers: number[] }

export function coverage(
  label: string,
  range: Range,
  edited: number[] | null | undefined,
  reference: BlockMap | undefined,
  alternate: boolean,
) {
  const local = {
    label,
    layers: edited ?? Array.from({ length: range[1] - range[0] + 1 }, (_, i) => range[0] + i),
  }
  if (!reference || !local.layers.length || !reference.layers.length)
    return { alternate: false, range, edited, comparison: undefined }
  const [active, other] = alternate ? [reference, local] : [local, reference]
  const limits: Range = [active.layers[0], active.layers[active.layers.length - 1]]
  const shared = local.layers.filter((i) => reference.layers.includes(i)).length
  return {
    alternate,
    range: alternate ? limits : range,
    edited: active.layers,
    comparison: { ...other, shared, source: active.label },
  }
}

export function MapButtons({
  label,
  other,
  alternate,
  onChange,
}: {
  label: string
  other: string
  alternate: boolean
  onChange: (value: boolean) => void
}) {
  return (
    <div className="maps" role="group" aria-label="Highlight edited blocks">
      <button type="button" aria-pressed={!alternate} onClick={() => onChange(false)}>
        {label}
      </button>
      <button type="button" aria-pressed={alternate} onClick={() => onChange(true)}>
        {other}
      </button>
    </div>
  )
}
