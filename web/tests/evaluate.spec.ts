import { test, expect, type Page } from '@playwright/test'
import { AxeBuilder } from '@axe-core/playwright'
import { readFile } from 'node:fs/promises'

const btn = (page: Page, name: string) => page.getByRole('button', { name, exact: true })
async function inspect(page: Page) {
  for (const width of [1440, 820, 740, 581, 390, 320]) {
    await page.setViewportSize({ width, height: 930 })
    await expect
      .poll(() => page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth))
      .toBeLessThanOrEqual(1)
  }
  await page.mouse.move(0, 0)
  const audit = await new AxeBuilder({ page })
    .withTags(['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa'])
    .analyze()
  expect(audit.violations.map((v) => [v.id, v.nodes.map((n) => [n.target, n.failureSummary])])).toEqual([])
}
test('preview tasks, enforce loss policy, download and reuse an evaluation', async ({ page }, info) => {
  test.setTimeout(150000)
  await page.goto('/#/studio')
  await page.getByRole('link', { name: 'Evaluate', exact: true }).click()
  await expect(page.locator('.eval-questions details')).toHaveCount(8)
  await page.getByLabel('Rounds').fill('2')
  await expect(page.locator('.eval-questions details')).toHaveCount(16)
  await btn(page, 'Arithmetic').click()
  await expect(page.locator('.eval-questions details')).toHaveCount(2)
  await page.locator('.eval-questions details summary').first().click()
  await expect(page.locator('.eval-plan')).toContainText('Expected')
  await inspect(page)
  await page.getByText('Custom questions', { exact: true }).click()
  const file = [
    {
      family: 'Example',
      prompt: 'Write only the sum of 8 and 13.',
      expected: 'Deliberately wrong control 55bff24a',
    },
  ]
  await page.getByLabel('Import questions').setInputFiles({
    name: 'example.json',
    mimeType: 'application/json',
    buffer: Buffer.from(JSON.stringify(file)),
  })
  await expect(page.locator('.eval-questions details')).toHaveCount(1)
  await expect(page.locator('.eval-facts > div').nth(0)).toHaveText('1 Question')
  await expect(page.locator('.eval-facts > div').nth(1)).toHaveText('1 Source')
  await expect(page.locator('.eval-facts > div').nth(2)).toHaveText('1 Answer')
  await page.getByLabel('Minimum score (%)').fill('100')
  await page.getByLabel('Save generated replies in the report').check()
  await btn(page, 'Run evaluation').click()
  await expect(page.locator('.eval-gate')).toContainText('Regression flagged', { timeout: 60000 })
  await btn(page, 'Misses').click()
  await page.locator('.eval-questions summary').click()
  await expect(page.locator('.eval-reply')).toContainText('Incorrect')
  await expect(page.locator('.eval-reply')).not.toContainText('Reply omitted')
  await inspect(page)
  const download = page.waitForEvent('download')
  await page.getByRole('link', { name: 'Report JSON' }).click()
  const path = info.outputPath('report.json')
  await (await download).saveAs(path)
  const data = JSON.parse(await readFile(path, 'utf8'))
  expect(data.cases[0].prompt).toEqual(file[0].prompt)
  expect(data.gate).toEqual('regression')
  await page.getByRole('link', { name: 'Use settings' }).click()
  await expect(page.getByLabel('Minimum score (%)')).toHaveValue('100')
  await expect(page.locator('.eval-questions details')).toHaveCount(1)
})
test('check compatibility, inspect evidence and find the job in history', async ({ page }) => {
  test.setTimeout(120000)
  await page.goto('/#/evaluate')
  await btn(page, 'Compatibility').click()
  await expect(page.locator('.eval-steps')).toContainText('Verification')
  await btn(page, 'All checkpoints').click()
  await btn(page, 'Run evaluation').click()
  await expect(page.locator('.eval-gate')).toHaveText('Checks passed', { timeout: 60000 })
  await page.locator('.eval-compat summary').first().click()
  await expect(page.locator('.eval-compat')).toContainText('0 missing cells')
  await expect(page.locator('.eval-compat')).toContainText('match')
  await inspect(page)
  await page.getByRole('link', { name: 'All runs', exact: true }).click()
  await page.getByLabel('Filter runs').selectOption('Evaluations')
  await expect(page.locator('.run-row').nth(1)).toContainText('Model compatibility')
})
