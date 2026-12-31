import type { BlockMap } from './Coverage'
import type { Job, Model, Range } from './data'
export type Snapshot = {
  id: string
  model: Pick<Model, 'id' | 'name' | 'arch' | 'layers' | 'width' | 'bytes' | 'format' | 'quant'>
  signal: number[]
  range: Range
  number: number
  trials: number
  gains: number[]
  taper: number[][][] | null
  edited: number[] | null
  reference?: BlockMap
  algorithm: 'Balanced' | 'Adaptive' | 'Classic'
}
export function snapshot(job: Job): Snapshot
export function layerFile(template: string, jobs: Job[], reference?: BlockMap & { model: string }): string
