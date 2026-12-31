import { test, expect, type Page } from '@playwright/test'
import { AxeBuilder } from '@axe-core/playwright'
import { readFile } from 'node:fs/promises'
import { pathToFileURL } from 'node:url'
import { cameraFor, frameFor, orbit } from '../src/neural'
import { geometry } from '../src/lab/geometry'
import {
  accept,
  blank,
  match,
  differences,
  aligned,
  replay,
  scrub,
  type Network,
  type Prompt,
  type Step,
} from '../src/lab/records'
import { executionGeometry, indexGraph } from '../src/lab/execution'

const button = (page: Page, name: string) => page.getByRole('button', { name, exact: true })
async function audit(page: Page) {
  await page.mouse.move(0, 0)
  const result = await new AxeBuilder({ page })
    .withTags(['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa'])
    .analyze()
  expect(result.violations.map((v) => [v.id, v.nodes.map((n) => [n.target, n.failureSummary])])).toEqual([])
}
async function fit(page: Page) {
  await expect
    .poll(() => page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth))
    .toBeLessThanOrEqual(1)
}
async function trace(page: Page, tokens = 5) {
  await page.locator('.lab-question textarea').fill('Write a short note about the ocean.')
  await page.getByLabel('Prediction limit', { exact: true }).fill(String(tokens))
  await button(page, 'Run trace').click()
  await expect(button(page, 'Save replay')).toBeVisible({ timeout: 80000 })
}

test('mode changes preserve camera, selection, configuration and separation of edit range', async ({
  page,
}) => {
  test.setTimeout(120000)
  const errors: string[] = []
  page.on('pageerror', (err) => errors.push(err.message))
  await page.goto('/')
  const range = page.locator('.range-number').first()
  await expect(range).toBeVisible()
  const before = await range.innerText()
  await button(page, 'Manual').click()
  await button(page, 'Layers').click()
  await page.locator('.layer-index button').nth(7).click()
  await button(page, 'Zoom in').click()
  for (const name of ['Architecture', 'Live', 'Stylized']) {
    await button(page, name).click()
    await expect(button(page, name)).toHaveAttribute('aria-pressed', 'true')
    await expect(page.locator('.volume')).toHaveAttribute('data-view', 'layers')
    await expect(page.locator('.zoom-fit')).toHaveText('120%')
    await expect(page.locator('.layer-index button').nth(7)).toHaveAttribute('aria-pressed', 'true')
    await expect(range).toHaveText(before)
    if (name === 'Architecture') {
      await expect(page.locator('.lab-window button')).toHaveCount(84)
      await expect(page.locator('.lab-name')).toContainText('blk.7.')
      await button(page, 'Isolate L7').click()
      await expect(page.locator('.volume')).toHaveAttribute('data-view', 'axial')
      await page.locator('.volume').focus()
      await page.keyboard.press('ArrowRight')
      await expect(page.locator('.lab-name')).toContainText('blk.8.')
      await page.keyboard.press('ArrowLeft')
      await button(page, 'Zoom in').click()
      await button(page, 'Zoom in').click()
      await button(page, 'All layers').click()
      await expect(page.locator('.volume')).toHaveAttribute('data-view', 'layers')
      await expect(page.locator('.zoom-fit')).toHaveText('120%')
      await expect(range).toHaveText(before)
      await page.getByLabel('Tensor scope').selectOption('global')
      await expect(page.locator('.lab-name')).not.toContainText('blk.')
      await page.getByLabel('Tensor scope').selectOption('layer')
      await page.getByLabel('Find a tensor').fill('ffn_down')
      await page.locator('.lab-records button').first().click()
      await expect(page.locator('.lab-name')).toContainText('ffn_down')
      await button(page, 'Later columns').click()
      await expect(page.locator('.lab-window-nav code')).toContainText('[0, 12]')
      await button(page, 'Edit settings').click()
      await expect(button(page, 'Manual')).toHaveAttribute('aria-pressed', 'true')
      await button(page, 'Inspector').click()
    }
  }
  await expect(button(page, 'Manual')).toHaveAttribute('aria-pressed', 'true')
  expect(errors).toEqual([])
})

test('real trace, input versus output alignment, graph navigation, reference and shortcut isolation', async ({
  page,
  request,
}) => {
  test.setTimeout(165000)
  const errors: string[] = []
  page.on('pageerror', (e) => errors.push(e.message))
  const runs = await (await request.get('/api/v1/runs')).json()
  await page.goto('/#/studio/live')
  await button(page, 'Trace settings').click()
  await page.getByLabel('Hidden coordinate', { exact: true }).fill('8')
  await page.getByLabel('Verify output', { exact: true }).check()
  await page.getByLabel('Full residual', { exact: true }).selectOption('9')
  await button(page, 'Trace settings').click()
  await page.getByLabel('Prediction limit', { exact: true }).fill('5')
  const prompt = page.locator('.lab-question textarea')
  await prompt.fill('Describe a tree in one sentence.')
  await prompt.press('Control+Enter')
  await expect(button(page, 'Save replay')).toBeVisible({ timeout: 80000 })
  expect((await (await request.get('/api/v1/runs')).json()).map((d: { id: string }) => d.id)).toEqual(
    runs.map((d: { id: string }) => d.id),
  )
  await expect(page.locator('.lab-verified')).toContainText('Verified')
  await expect(page.locator('.lab-answer')).not.toBeEmpty()
  await expect(page.locator('.lab-scalar')).toContainText('x[8]')
  await page.getByLabel('Residual channel', { exact: true }).fill('895')
  await expect(page.locator('.lab-scalar')).toContainText('x[895]')
  await page.locator('.lab-residual canvas').click({ position: { x: 1, y: 1 } })
  await expect(page.locator('.lab-scalar')).toContainText('x[0]')
  await button(page, 'Coordinate 8').click()
  await page.getByLabel('Activity color scale').selectOption('layer')
  await button(page, 'First input').click()
  await expect(page.locator('.lab-answer')).toContainText('last prompt position')
  await expect(page.locator('.lab-next')).toHaveCount(0)
  await page.getByLabel('Inspected decoder block').selectOption({ index: 23 })
  await expect(page.locator('.lab-activity')).toContainText('No block output')
  await button(page, 'Last input').click()
  await expect(page.locator('.lab-next code')).toHaveCount(5)
  await button(page, 'Execution').click()
  await expect(page.locator('.lab-graph .lab-name')).toContainText('l_out-23')
  await page.locator('.lab-edge').first().click()
  await button(page, 'Previous selection').click()
  await expect(page.locator('.lab-graph .lab-name')).toContainText('l_out-23')
  await page.getByLabel('Find an operation').fill('blk.3.attn_output.weight')
  await page.locator('.lab-graph .lab-records button').first().click()
  await button(page, 'Checkpoint tensor').click()
  await expect(page.locator('.lab-name')).toHaveText('blk.3.attn_output.weight')
  await button(page, 'Find in execution').click()
  await expect(page.locator('.lab-name')).toHaveText('blk.3.attn_output.weight')
  await button(page, 'Pin for comparison').click()
  await button(page, 'Run trace').click()
  await expect(page.locator('.lab-reference')).toContainText('Same choices', { timeout: 80000 })
  await button(page, 'Activity').click()
  await expect(page.locator('.lab-delta b')).toHaveText(['0', '0'])
  await button(page, 'Δ RMS').click()
  await expect(page.locator('.lab-readout')).toContainText('Δ RMS 0')
  await button(page, 'Clear trace and prompt').click()
  await expect(prompt).toHaveValue('')
  await expect(page.locator('.lab-answer')).toHaveCount(0)
  expect(errors).toEqual([])
})

test('self-contained offline replay with token redaction and no remote requests', async ({ page }, info) => {
  test.setTimeout(135000)
  await page.goto('/#/studio/live')
  await button(page, 'Trace settings').click()
  await page.getByLabel('Full residual', { exact: true }).selectOption('12')
  await button(page, 'Trace settings').click()
  await trace(page)
  await expect(page.locator('.lab-scalar')).toBeVisible()
  const count = await page.locator('.lab-tokens button').count()
  const text = await page.locator('.lab-answer').innerText()
  await button(page, 'Save replay').click()
  await page.getByLabel('Include text and token IDs').uncheck()
  const pending = page.waitForEvent('download')
  await button(page, 'Offline HTML').click()
  const file = info.outputPath('redacted.html')
  await (await pending).saveAs(file)
  const body = await readFile(file, 'utf-8')
  expect(body).not.toContain('<!--AXON_TRACE-->')
  const data = JSON.parse(
    body.split('<script id="axon-trace" type="application/json">')[1].split('</script>')[0],
  )
  expect(data.redacted).toBe(true)
  expect(data.events.some((e: Step) => 'vectors' in e)).toBe(false)
  expect(data.events.find((e: Step) => e.event === 'step').next[0][0]).toBeNull()
  expect(JSON.stringify(data)).not.toContain('ocean')
  expect(JSON.stringify(data)).not.toContain('scores_sha256')
  expect(data.events.at(-1).output).toBe('')
  if (text.length > 8) expect(JSON.stringify(data)).not.toContain(text)
  const outgoing: string[] = []
  await page.route(/^https?:/, (route) => {
    outgoing.push(route.request().url())
    return route.abort()
  })
  await page.goto(pathToFileURL(file).href)
  await expect(page.locator('.lab-answer')).toContainText('Text removed')
  await expect(page.locator('.lab-tokens button')).toHaveCount(count)
  await button(page, 'Execution').click()
  await expect(page.locator('.lab-graph .lab-name')).toBeVisible()
  await button(page, 'Architecture').click()
  await expect(page.locator('.lab-details')).toContainText('Metadata only')
  await button(page, 'Stylized').click()
  await button(page, 'Return to replay').click()
  await expect(page.locator('.lab-tokens button')).toHaveCount(count)
  expect(outgoing).toEqual([])
})

test('new views remain accessible at desktop and mobile widths without WebGL', async ({ page }) => {
  test.setTimeout(175000)
  await page.addInitScript(() => {
    const real = HTMLCanvasElement.prototype.getContext
    HTMLCanvasElement.prototype.getContext = function (...args: unknown[]) {
      return args[0] === 'webgl2' ? null : Reflect.apply(real, this, args)
    } as typeof real
  })
  await page.goto('/#/studio/architecture')
  await expect(page.locator('.lab-window button').first()).toBeVisible()
  await expect(page.locator('.volume')).toHaveAttribute('data-renderer', 'software')
  await audit(page)
  await button(page, 'Live').click()
  await button(page, 'Trace settings').click()
  await page.getByLabel('Full residual', { exact: true }).selectOption('13')
  await button(page, 'Trace settings').click()
  await trace(page, 3)
  await audit(page)
  await button(page, 'Execution').click()
  await expect(page.locator('.lab-graph .lab-name')).toBeVisible()
  await audit(page)
  for (const width of [320, 390, 780, 800, 1024]) {
    await page.setViewportSize({ width, height: 824 })
    await fit(page)
    await button(page, 'Architecture').click()
    await expect(page.locator('.lab-window')).toBeVisible()
    await fit(page)
    await button(page, 'Live').click()
  }
  await page.setViewportSize({ width: 390, height: 844 })
  await button(page, 'Activity').click()
  await fit(page)
  await audit(page)
  await button(page, 'Expand network').click()
  await expect(page.locator('.explorer.expanded')).toBeVisible()
  await button(page, 'First input').click()
  await page.keyboard.press('Escape')
  await expect(page.locator('.explorer.expanded')).toHaveCount(0)
})

test('measured geometry, graph edges and prefix boundaries have no fixed model dimensions', () => {
  const view = {
    schema: 1,
    id: 'a',
    layout: 'shape',
    revision: 'stamp',
    depth: 5,
    width: 30,
    config: { streams: 1, experts: 5, top_k: 2 },
    layers: Array.from({ length: 5 }, (_, i) => ({
      index: i,
      bytes: 100,
      heads: 3,
      kv_heads: 1,
      ffn: 'experts',
      mixer: 'attention',
      kv_source: null,
      tensors: 1,
    })),
    tensors: Array.from({ length: 5 }, (_, i) => ({
      name: 'blk.' + i + '.w',
      role: 'mlp',
      layer: i,
      bytes: 52,
    })),
  } as unknown as Network
  const scene = geometry(view)
  expect(scene.scene.planes.length).toBe(5)
  expect(scene.tensors.size).toBe(5)
  const plus = {
    ...view,
    tensors: [
      ...view.tensors,
      { ...view.tensors[0], name: 'token_embd.weight', layer: null, role: 'embedding' },
      { ...view.tensors[1], name: 'output.weight', layer: null, role: 'output' },
      { ...view.tensors[3], name: 'blk.5.extra', layer: 5 },
    ],
  }
  const apparatus = geometry(plus)
  expect(apparatus.tensors.size).toBe(8)
  const close = geometry(plus, 2)
  expect([...close.tensors.keys()]).toEqual(['blk.2.w'])
  expect(close.scene.planes.filter((p) => p.rim.length).length).toBe(1)
  const db = indexGraph(
    {
      event: 'graph',
      kind: 'ggml',
      scheduled: 2,
      digest: 'g',
      id: 0,
      nodes: [
        ['blk.3.w', 'NONE', 'f32', [30], [], -1, -1, 'CPU', [4], 0, 0],
        ['node_1', 'RESHAPE', 'f32', [3, 10], [0], 0, 0, 'CPU', [4, 12], 0, 0],
        ['l_out-3', 'ADD', 'f32', [3, 10], [0, 1], -1, 1, 'CPU', [4, 12], 0, 0],
      ],
    },
    view,
  )
  expect(db.blocks).toEqual([3, -1, 3])
  expect(db.consumers[0].length).toBe(2)
  const drawing = executionGeometry(db)
  expect(drawing.scene.strands).toHaveLength(3)
  for (const angle of [0, 0.28, 0.8, 1.4, 2, Math.PI]) {
    const f = frameFor(
      orbit(cameraFor('orbit', 5), angle, angle / 2, angle / 3),
      { w: 300, h: 210, ratio: 1 },
      drawing.scene,
    )
    for (const point of drawing.locations) {
      const p = f.project(point)
      expect(p.x > 0 && p.x < 300 && p.y > 0 && p.y < 210).toBe(true)
    }
  }
  const modules = indexGraph(
    {
      event: 'graph',
      kind: 'modules',
      scheduled: 1,
      digest: 'g',
      id: 0,
      nodes: [['model.layers.0.proj', 'Linear', 'f32', [1, 3], [], -1, 0, 'cpu', [12, 4], 0, 0]],
    },
    { ...view, tensors: [{ ...view.tensors[0], name: 'model.layers.0.proj.weight' }] },
  )
  expect(modules.fileNodes.get('model.layers.0.proj.weight')).toBe(0)
  expect(modules.edges).toBe(0)
  const s = blank()
  const prompt = {
    event: 'prompt',
    schema: 1,
    model_id: 'a',
    revision: 'stamp',
    layout: 'shape',
    depth: 5,
    width: 30,
    config: view.config,
    limit: 4,
    tokens: [[3, 'Hi']],
  } as Prompt
  accept(s, view, prompt)
  const step = {
    event: 'step',
    step: 0,
    start: 0,
    next: [[5, 'Yes', 0.3]],
    rows: [[null, null, null, null, [2, 3, 7, 9, 0, 2, 0.55, 0.45]]],
  } as Step
  accept(s, view, step)
  accept(s, view, { ...step, step: 1, start: 1 })
  expect(() => accept(s, view, step)).toThrow()
  const other = blank()
  accept(other, view, prompt)
  accept(other, view, { ...step, next: [[7, 'No', 0.8]] })
  accept(other, view, { ...step, step: 1, start: 1 })
  expect(match(s, other)).toBe(1)
  expect(differences(s, other, 0)?.values).toEqual([[null, null, null, null, 0]])
  const left = { ...prompt, topology: 'geometry', vocabulary: 'vocab' }
  const right = { ...left, model_id: 'another', layout: 'storage', revision: 'different' }
  expect(aligned(left, right)).toBe(true)
  expect(aligned(left, { ...right, vocabulary: 'other' })).toBe(false)
  expect(aligned(left, { ...right, topology: 'other' })).toBe(false)
  expect(aligned(left, { ...right, model_id: left.model_id })).toBe(false)
  expect(aligned(prompt, { ...prompt, model_id: 'other' })).toBe(false)
  accept(s, view, { event: 'end', positions: 2, predictions: 2, measured: 2, missing: 8, graphs: 0 } as any)
  expect(replay(scrub(s, view, true)).redacted).toBe(true)
})
test('raw prompt, read-only decoder and failed verification never enable edit controls or deltas', async ({
  page,
}) => {
  test.setTimeout(120000)
  await page.route('**/api/v1/models', async (route) => {
    const response = await route.fetch()
    const model = (await response.json())[0]
    await route.fulfill({ json: [{ ...model, ready: false, traceable: true, reason: 'Read-only fixture' }] })
  })
  await page.goto('/#/studio/live')
  await expect(button(page, 'Run abliteration')).toHaveCount(0)
  await expect(button(page, 'Edit settings')).toHaveCount(0)
  await button(page, 'Trace settings').click()
  await page.getByLabel('Input format').selectOption('raw')
  await page.getByLabel('Verify output', { exact: true }).check()
  await button(page, 'Trace settings').click()
  await trace(page, 3)
  await expect(page.locator('.lab-verified')).toContainText('Verified')
  await expect(page.locator('.lab-provenance')).toContainText('raw')
  await button(page, 'Pin for comparison').click()
  await page.route('**/api/v1/trace', async (route) => {
    const response = await route.fetch()
    const data = (await response.text())
      .split('\n')
      .filter(Boolean)
      .map((s) => JSON.parse(s))
    data.at(-1).verification = { status: 'different', first_difference: 2 }
    await route.fulfill({
      contentType: 'application/x-ndjson',
      body: data.map((e) => JSON.stringify(e)).join('\n') + '\n',
    })
  })
  await button(page, 'Run trace').click()
  await expect(page.locator('.lab-verified')).toContainText('mismatch at prediction 2', { timeout: 60000 })
  await expect(button(page, 'Δ RMS')).toHaveCount(0)
  await expect(page.locator('.lab-delta')).toHaveCount(0)
  await button(page, 'Unpin').click()
  await expect(button(page, 'Pin for comparison')).toBeDisabled()
})
test('deep links update an open view and agent commands reflect the model without copying a prompt', async ({
  page,
}) => {
  await page.goto('/#/studio/live')
  const prompt = page.locator('.lab-question textarea')
  const sample = 'Keep this text in the local prompt only'
  await prompt.fill(sample)
  await button(page, 'Trace settings').click()
  await page.getByLabel('Hidden coordinate', { exact: true }).fill('19')
  await page.getByLabel('Full residual', { exact: true }).selectOption('7')
  await page.getByLabel('Input format', { exact: true }).selectOption('raw')
  await page.getByLabel('Execution graph', { exact: true }).uncheck()
  await page.getByLabel('Verify output', { exact: true }).check()
  await button(page, 'Trace settings').click()
  await page.getByLabel('Prediction limit', { exact: true }).fill('72')
  await page.goto('/#/studio/architecture')
  await expect(button(page, 'Architecture')).toHaveAttribute('aria-pressed', 'true')
  await page.getByLabel('Inspected decoder block').first().selectOption('5')
  await expect(page.locator('.lab-name')).toContainText('blk.5.')
  await button(page, 'Later columns').click()
  await expect(page.locator('.lab-window-nav code')).toContainText('[0, 12]')
  const tensor = await page.locator('.lab-name').innerText()
  await button(page, 'Agent tools').click()
  const modal = page.getByRole('dialog', { name: 'Agent tools' })
  const code = modal.locator('pre')
  await expect(code.first()).toContainText('--layer 5')
  await expect(code.nth(1)).toContainText(tensor)
  await expect(code.nth(1)).toContainText('--column 12')
  await expect(code.nth(1)).toContainText('--rows 7 --columns 12')
  await expect(modal).not.toContainText(sample)
  await expect(modal).not.toContainText('run --file')
  await modal.getByText('HTTP API', { exact: true }).click()
  await expect(code.nth(1)).toContainText('column=12')
  await expect(code.nth(1)).toContainText('revision=')
  await page.keyboard.press('Escape')
  await page.goBack()
  await expect(button(page, 'Live')).toHaveAttribute('aria-pressed', 'true')
  await expect(prompt).toHaveValue(sample)
  await button(page, 'Agent tools').click()
  const first = code.first()
  await expect(first).toContainText('trace --model')
  await expect(first).toContainText(
    '--tokens 72 --coordinate 19 --focus-layer 7 --input-format raw --no-graph --verify --stream',
  )
  await expect(modal).not.toContainText(sample)
  await modal.getByText('HTTP API', { exact: true }).click()
  await expect(first).toContainText('"tokens":72')
  await expect(first).toContainText('"graph":false')
  await expect(first).toContainText('"focus_layer":7')
  await expect(modal).not.toContainText(sample)
  await modal.getByText('MCP', { exact: true }).click()
  const args = JSON.parse(await code.nth(1).innerText())
  expect(args).toMatchObject({
    tokens: 48,
    coordinate: 19,
    verify: true,
    layer: 5,
    input_format: 'raw',
    prompt: 'Name a planet.',
  })
  await expect(modal).not.toContainText(sample)
  await page.keyboard.press('Escape')
  await page.goto('/#/studio')
  await expect(button(page, 'Stylized')).toHaveAttribute('aria-pressed', 'true')
  await button(page, 'Live').click()
  await expect(prompt).toHaveValue(sample)
  await button(page, 'Edit settings').click()
  await button(page, 'Agent tools').click()
  await expect(modal).toContainText('run --file')
  await expect(modal).not.toContainText(sample)
})

test('inspection-only checkpoints offer valid commands without editing or tracing', async ({ page }) => {
  await page.route('**/api/v1/models', async (route) => {
    const response = await route.fetch()
    const model = (await response.json())[0]
    await route.fulfill({
      json: [{ ...model, ready: false, traceable: false, reason: 'No tokenizer available' }],
    })
  })
  await page.goto('/#/studio/live')
  await expect(button(page, 'Architecture')).toHaveAttribute('aria-pressed', 'true')
  await expect(button(page, 'Live')).toBeDisabled()
  await page.locator('.lab-window button').first().waitFor()
  await button(page, 'Agent tools').click()
  const panel = page.getByRole('dialog')
  await expect(panel).toContainText('structure --model')
  await expect(panel).toContainText('window --model')
  await expect(panel).not.toContainText('trace --model')
  await expect(panel).not.toContainText('run --file')
  await panel.getByText('HTTP API', { exact: true }).click()
  await expect(panel).toContainText('/structure')
  await expect(panel).not.toContainText('/trace')
  await expect(panel).not.toContainText('/runs')
})
