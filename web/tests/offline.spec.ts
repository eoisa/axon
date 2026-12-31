import { test, expect } from '@playwright/test'
import { execFileSync } from 'node:child_process'
import { readFileSync, writeFileSync } from 'node:fs'
import { pathToFileURL } from 'node:url'
import { AxeBuilder } from '@axe-core/playwright'

test('offline viewer transports only layer data and preserves pins across runs', async ({ page }, info) => {
  const special = 'literal $& </script><img src=x onerror=alert(1)>'
  const job = {
    id: '100000000001',
    name: 'private-name',
    source_files: ['private-file'],
    model: {
      id: '1000000000000001',
      name: special,
      arch: 'test',
      layers: 40,
      width: 2048,
      format: 'GGUF',
      quant: 'Q4',
      bytes: 8000000,
      source: 'private-model-path',
    },
    samples: [{ prompt: 'private-prompt', after: 'private-answer' }],
    trials: [{ number: 1 }],
    selected: { number: 1, layers: [3, 21], basis: 'input', strengths: [0.5, 0.3] },
    signal: Array.from({ length: 39 }, (_, i) => i / 40),
  }
  const first = info.outputPath('first.json'),
    second = info.outputPath('second.json'),
    out = info.outputPath('view.html')
  writeFileSync(first, JSON.stringify(job))
  writeFileSync(
    second,
    JSON.stringify({
      ...job,
      id: '100000000002',
      selected: { ...job.selected, layers: [7, 24], choice_count: 128, protection: 'selective' },
      direction_sets: {
        input: {
          gain_by_layer: Array.from({ length: 39 }, () => [
            [1, 0.5],
            [0.5, 0.75],
          ]),
        },
      },
      edited_layers: [7, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24],
    }),
  )
  const build = (...files: string[]) =>
    execFileSync(process.execPath, ['tools/pack-layers.mjs', out, ...files], { stdio: 'pipe' })
  expect(() => build(first, first)).toThrow(/distinct runs/)
  build(first, second)
  expect(() => build(first)).toThrow(/EEXIST/)
  const html = readFileSync(out, 'utf8')
  for (const field of [
    'private-name',
    'private-file',
    'private-model-path',
    'private-prompt',
    'private-answer',
    special,
  ])
    expect(html).not.toContain(field)
  const errors: string[] = []
  page.on('pageerror', (e) => errors.push(String(e)))
  page.on('request', (req) => {
    if (/^https?:/.test(req.url())) errors.push(req.url())
  })
  page.on('dialog', (dialog) => {
    errors.push(dialog.message())
    void dialog.dismiss()
  })
  await page.context().setOffline(true)
  await page.goto(pathToFileURL(out).href)
  await expect(page.locator('.model-name strong')).toHaveText(special)
  await expect(page.locator('.volume[data-renderer]')).toHaveAttribute('data-layers', '40')
  const rows = page.locator('.layer-index button')
  await expect(rows).toHaveCount(40)
  await rows.nth(4).click()
  await page.mouse.move(0, 0)
  await expect(page.locator('.layer-readout')).toContainText('Selected')
  await expect(page.locator('.pin-strength')).toHaveText('0.500× / 0.300×')
  await page.getByRole('combobox', { name: 'Run' }).selectOption({ index: 1 })
  await expect(page.locator('.layer-readout')).toContainText('Outside range')
  await expect(rows.nth(4)).toHaveAttribute('aria-pressed', 'true')
  await expect(page.locator('.offline-trial')).toContainText('Balanced')
  await expect(page.locator('.pin-strength')).toHaveCount(0)
  await rows.nth(8).click()
  await expect(page.locator('.layer-readout')).toContainText('Skipped')
  await rows.nth(7).click()
  await expect(page.locator('.pin-strength')).toHaveText('0.250–0.500× / 0.150–0.225×')
  await page.mouse.move(0, 0)
  await page.setViewportSize({ width: 320, height: 680 })
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(320)
  const audit = await new AxeBuilder({ page })
    .withTags(['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa'])
    .analyze()
  expect(audit.violations.map((v) => [v.id, v.nodes.map((n) => n.target)])).toEqual([])
  expect(errors).toEqual([])
})

test('incomplete or misaligned layer measurements are rejected', async ({}, info) => {
  const candidate = info.outputPath('bad.json')
  const write = (value: unknown) => writeFileSync(candidate, JSON.stringify(value))
  const build = () =>
    execFileSync(process.execPath, ['tools/pack-layers.mjs', info.outputPath('bad.html'), candidate], {
      stdio: 'pipe',
    })
  write({ id: '100000000001' })
  expect(build).toThrow(/Expected an Axon report/)
  const job = {
    id: '100000000001',
    model: {
      id: '0000000000000001',
      name: 'test',
      arch: 'test',
      layers: 3,
      width: 2,
      quant: 'FP16',
      format: 'GGUF',
      bytes: 512,
    },
    selected: { number: 1, layers: [0, 1], strength: 1 },
    trials: [{}],
    signal: [1],
  }
  write(job)
  expect(build).toThrow(/Expected an Axon report/)
  write({ ...job, signal: [1, 2], selected: { ...job.selected, layers: [0, 2] } })
  expect(build).toThrow(/Expected an Axon report/)
})
test('optional coverage matches only the parent, with no transfer of scores', async ({ page }, info) => {
  const one = info.outputPath('one.json'),
    two = info.outputPath('two.json')
  const template = {
    id: '100000000001',
    model: {
      id: '0000000000000001',
      name: 'test',
      arch: 'test',
      layers: 6,
      width: 8,
      quant: 'FP16',
      format: 'GGUF',
      bytes: 512,
    },
    selected: { number: 1, layers: [1, 3], strength: 1 },
    edited_layers: [1, 2, 3],
    trials: [{}],
    signal: [1, 2, 3, 4, 5],
  }
  writeFileSync(one, JSON.stringify(template))
  writeFileSync(
    two,
    JSON.stringify({ ...template, id: '100000000002', model: { ...template.model, id: '0000000000000002' } }),
  )
  const out = info.outputPath('both.html')
  const ref = info.outputPath('compare.json')
  const build = (overrides = {}) => {
    writeFileSync(
      ref,
      JSON.stringify({
        model: template.model.id,
        label: 'Other',
        layers: [2, 3, 4],
        secret: 'other-private-source',
        ...overrides,
      }),
    )
    execFileSync(process.execPath, ['tools/pack-layers.mjs', '--compare', ref, out, one, two], {
      stdio: 'pipe',
    })
  }
  expect(() => build({ model: 'bad' })).toThrow(/parent model ID/)
  for (const label of ['Classic', '<script>', '     ', 'more-than-twelve-characters'])
    expect(() => build({ label })).toThrow(/distinct short name/)
  for (const layers of [[], [-1, 0], [1, 1], [1, 3], [2, 1], [4, 5], [6], ['1']])
    expect(() => build({ layers })).toThrow(/consecutive block/)
  build()
  expect(readFileSync(out, 'utf8')).not.toContain('other-private-source')
  await page.context().setOffline(true)
  await page.goto(pathToFileURL(out).href)
  const grid = page.locator('.layer-index button')
  const lower = page.locator('.compare-key')
  await expect(lower).toContainText('2 shared')
  await grid.nth(1).click()
  await page.getByRole('button', { name: 'Zoom in' }).click()
  await expect(lower).toContainText('L1 unchanged')
  await expect(page.locator('.pin-strength')).toContainText('1.000×')
  await page.getByRole('button', { name: 'Other', exact: true }).click()
  await expect(grid.nth(1)).toHaveAttribute('aria-pressed', 'true')
  await expect(lower).toContainText('L1 edited')
  await expect(page.locator('.zoom-fit')).toHaveText('120%')
  await expect(page.locator('.layer-readout')).toContainText('Outside range')
  await grid.nth(2).click()
  await expect(page.locator('.pin-strength,.net-strength')).toHaveCount(0)
  await expect(page.locator('.offline-trial')).not.toContainText('Trial')
  await page.locator('select').selectOption({ index: 1 })
  await expect(page.locator('.maps,.compare-key')).toHaveCount(0)
  await page.locator('select').selectOption({ index: 0 })
  await expect(page.getByRole('button', { name: 'Classic', exact: true })).toHaveAttribute(
    'aria-pressed',
    'true',
  )
})
