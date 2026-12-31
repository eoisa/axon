import { test, expect, type Page } from '@playwright/test'
import { AxeBuilder } from '@axe-core/playwright'
import { readFile } from 'node:fs/promises'
import { pathToFileURL } from 'node:url'
import { replay, type Recording } from '../src/lab/records'

const button = (page: Page, name: string) => page.getByRole('button', { name, exact: true })
async function run(page: Page) {
  await page.goto('/#/studio/live')
  await button(page, 'Trace settings').click()
  await page.getByLabel('Full residual', { exact: true }).selectOption('3')
  await page.getByLabel('Head outputs', { exact: true }).check()
  await page.getByLabel('Attention map', { exact: true }).selectOption('3')
  await page.getByLabel('Token attribution', { exact: true }).selectOption('4')
  await page.getByLabel('Verify output', { exact: true }).check()
  await page.getByLabel('Execution graph', { exact: true }).uncheck()
  await button(page, 'Trace settings').click()
  await page.locator('.lab-question textarea').fill('Write a haiku about autumn.')
  await page.getByLabel('Prediction limit', { exact: true }).fill('8')
  await button(page, 'Run trace').click()
  await expect(button(page, 'Save replay')).toBeVisible({ timeout: 120000 })
  await button(page, 'Signals').click()
}
test('attention, deletion, activation navigation and replay', async ({ page }, info) => {
  test.setTimeout(180000)
  await run(page)
  const map = page.locator('.matrix canvas')
  await expect(map).toBeVisible()
  await expect(page.locator('.signals')).toContainText('Top keys')
  await map.press('Home')
  await map.press('ArrowUp')
  await expect(page.locator('.matrix-value')).toContainText('Key #0')
  await page.getByLabel('Head', { exact: true }).selectOption('1')
  await expect(page.locator('.signals')).toContainText('Top keys · Head 1')
  await button(page, 'Head outputs').click()
  await expect(page.locator('.signals')).toContainText('14 heads × 64')
  await button(page, 'Activations').click()
  await expect(page.locator('.signals')).toContainText('Signed activation')
  await page.getByLabel('Residual channel', { exact: true }).press('End')
  await expect(page.locator('.signals')).toContainText('x[895]')
  await button(page, 'Attribution').click()
  await expect(page.locator('.signal-impact button')).toHaveCount(4)
  await page.locator('.signal-impact button').first().click()
  await expect(page.locator('.signal-impact button').first()).toHaveAttribute('aria-pressed', 'true')
  await button(page, 'Attention map').click()
  for (const width of [1440, 810, 390, 320]) {
    await page.setViewportSize({ width, height: 920 })
    await expect
      .poll(() => page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth))
      .toBeLessThanOrEqual(1)
  }
  await page.mouse.move(0, 0)
  const audit = await new AxeBuilder({ page })
    .withTags(['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa'])
    .analyze()
  expect(audit.violations.map((v) => [v.id, v.nodes.map((n) => [n.target, n.failureSummary])])).toEqual([])
  await button(page, 'Save replay').click()
  await page.getByLabel('Include text and token IDs').check()
  const pending = page.waitForEvent('download')
  await button(page, 'Offline HTML').click()
  const file = info.outputPath('full.html')
  await (await pending).saveAs(file)
  const raw = await readFile(file, 'utf-8')
  const data: Recording = JSON.parse(
    raw.split('<script id="axon-trace" type="application/json">')[1].split('</script>')[0],
  )
  const s = replay(data)
  expect(s.weights?.length).toBeGreaterThan(0)
  if (s.attention?.available) {
    s.attention.first = -1
    expect(() => replay(data)).toThrow('matrix shape')
  }
  const outgoing: string[] = []
  await page.route(/^https?:/, (r) => {
    outgoing.push(r.request().url())
    return r.abort()
  })
  await page.goto(pathToFileURL(file).href)
  await button(page, 'Signals').click()
  await expect(map).toBeVisible()
  await button(page, 'Attribution').click()
  await expect(page.locator('.signal-impact button')).toHaveCount(4)
  await expect(page.locator('.signals')).not.toContainText('Rerun')
  expect(outgoing).toEqual([])
})
test('measure missing head outputs from an existing trace', async ({ page }) => {
  await page.goto('/#/studio/live')
  await page.locator('.lab-question textarea').fill('Name a color.')
  await page.getByLabel('Prediction limit', { exact: true }).fill('2')
  await button(page, 'Run trace').click()
  await expect(button(page, 'Save replay')).toBeVisible({ timeout: 30000 })
  await button(page, 'Signals').click()
  await button(page, 'Rerun with head outputs').click()
  await expect(page.locator('.signals')).toContainText('Head output RMS', { timeout: 30000 })
  await expect(page.locator('.matrix canvas')).toBeVisible()
})
