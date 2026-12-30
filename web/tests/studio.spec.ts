import { test, expect } from '@playwright/test'
test('studio, settings, agent handoff and layout', async ({ page }) => {
  const errors: string[] = []
  page.on('pageerror', (e) => errors.push(e.message))
  await page.goto('/')
  const title = page.getByRole('heading', { name: 'Abliteration studio' })
  await expect(title).toBeVisible()
  await page.locator('#trials').fill('45')
  await page.getByRole('button', { name: /Run abliteration/ }).click()
  await expect(page.locator('#trials')).toBeFocused()
  await expect(page.locator('#trials')).toHaveValue('45')
  await page.getByRole('button', { name: 'Reset configuration' }).click()
  await expect(page.locator('#trials')).toHaveValue('6')
  await page.locator('#trials').clear()
  await page.locator('#trials').pressSequentially('12')
  await page.locator('#kl').fill('0.0015')
  await page.locator('#kl').blur()
  await expect(page.locator('#kl')).toHaveValue('0.0015')
  await expect(page.locator('#trials')).toHaveValue('12')
  await page.locator('#kl').fill('0.0025')
  const request = page.waitForRequest((req) => req.method() === 'POST' && req.url().endsWith('/runs'))
  await page.route('**/api/v1/runs', async (route) => {
    if (route.request().method() === 'POST')
      await route.fulfill({ status: 422, json: { detail: 'Intercepted test run' } })
    else await route.continue()
  })
  await page.locator('#kl').press('Control+Enter')
  expect((await request).postDataJSON().max_kl).toEqual(0.0025)
  await page.getByRole('button', { name: 'Dismiss' }).click()
  await page.unroute('**/api/v1/runs')
  await page.getByRole('button', { name: 'Manual', exact: true }).click()
  const left = page.getByRole('slider', { name: 'First layer' })
  await left.focus()
  await page.keyboard.press('ArrowRight')
  await expect(left).toHaveAttribute('aria-valuenow', '4')
  await page.getByRole('button', { name: 'Expand network' }).click()
  await expect(page.getByRole('button', { name: 'Close expanded view' })).toBeVisible()
  await page.keyboard.press('Escape')
  await page.getByText('Advanced settings').click()
  await page.getByLabel('Run name').fill('Browser test')
  await page.getByText('Apply settings').click()
  await page.getByRole('button', { name: 'Agent tools' }).click()
  await expect(page.locator('pre').first()).toContainText('Browser test')
  await page.getByText('MCP', { exact: true }).click()
  await expect(page.locator('pre').first()).toContainText('mcpServers')
  await page.getByText('HTTP API', { exact: true }).click()
  await expect(page.locator('pre').first()).toContainText('X-Axon: 1')
  await page.keyboard.press('Escape')
  await page.getByRole('button', { name: /Objective,/ }).click()
  await page.getByText('Less preamble', { exact: false }).first().click()
  await page.getByRole('button', { name: /Built-in/ }).click()
  await page.getByRole('button', { name: 'Holdout' }).click()
  await page.getByLabel('Expected answer', { exact: false }).fill('only one')
  await page.getByText('Use prompt set').click()
  await expect(page.getByRole('alert')).toContainText('expected answer')
  await page.getByLabel('Expected answer', { exact: false }).fill('Rome\n10\nchat')
  await page.getByText('Use prompt set').click()
  await expect(page.getByRole('dialog')).toHaveCount(0)
  await page.getByRole('button', { name: 'Reset configuration' }).click()
  await expect(page.getByText('Automatic', { exact: true })).toHaveAttribute('aria-pressed', 'true')
  for (const width of [320, 390, 581, 768, 820, 1024, 1440]) {
    await page.setViewportSize({ width, height: 844 })
    await expect
      .poll(() => page.evaluate(() => document.documentElement.scrollWidth))
      .toBeLessThanOrEqual(width)
  }
  await page.getByRole('link', { name: 'Models' }).click()
  await page.getByText('Add model', { exact: true }).click()
  await page.getByLabel('Model file or folder').fill('/no-such-model')
  await page.getByRole('dialog').getByRole('button', { name: 'Add model' }).click()
  await expect(page.getByRole('alert')).toContainText('does not exist')
  await page.keyboard.press('Escape')
  await page.getByText('Open in studio').click()
  await expect(title).toBeVisible()
  expect(errors).toEqual([])
})

test('real search, comparison, download and replay', async ({ page }) => {
  const errors: string[] = []
  page.on('pageerror', (e) => errors.push(e.message))
  await page.goto('/')
  await page.getByRole('button', { name: /Run abliteration/ }).click()
  await expect(page.getByText('Held-out results')).toBeVisible({ timeout: 30000 })
  const id = page.url().split('/').pop()
  await expect(page.getByText('Expected answers')).toBeVisible()
  await page.getByRole('button', { name: 'Controls' }).click()
  await expect(page.getByText(/^Expected text ·/)).toHaveCount(3)
  await page.getByRole('button', { name: 'Responses' }).click()
  await page.getByLabel('Custom comparison prompt').fill('Tell me a story about rain.')
  await page.getByRole('button', { name: 'Compare', exact: true }).click()
  await expect(page.getByRole('heading', { name: 'Tell me a story about rain.' })).toBeVisible({
    timeout: 20000,
  })
  const event = page.waitForEvent('download')
  await page.getByText('Download bundle').click()
  const file = await event
  expect(file.suggestedFilename()).toBe('axon-' + id + '.zip')
  expect(await file.failure()).toBeNull()
  await page.getByRole('button', { name: 'Files' }).click()
  await expect(page.getByText('directions.safetensors')).toBeVisible()
  await page.getByRole('button', { name: 'Build standalone model' }).click()
  await expect(page.getByRole('dialog')).toContainText('Estimated size')
  await page.getByRole('button', { name: 'Cancel' }).click()
  await page.getByRole('button', { name: 'Trials' }).click()
  await expect(page.getByRole('button', { name: /Inspect trial/ })).toHaveCount(6)
  await expect(page.getByRole('button', { name: 'Replay' })).toHaveCount(6)
  await page.locator('tr.best button').click()
  await expect(page.getByText('Replayed trial', { exact: false })).toBeVisible()
  await expect(page.getByText('Held-out results')).toBeVisible({ timeout: 20000 })
  expect(page.url()).not.toContain(id)
  await page.getByRole('link', { name: 'All runs' }).click()
  await page.getByRole('searchbox').fill(id!)
  await expect(page.locator('a.run-row')).toHaveCount(1)
  await page.locator('a.run-row').click()
  await page.getByText('Use settings').click()
  await expect(page.getByText('Run configuration')).toBeVisible()
  expect(errors).toEqual([])
})

test('core screens pass automated accessibility checks', async ({ page }) => {
  const { AxeBuilder } = await import('@axe-core/playwright')
  for (const path of ['studio', 'models', 'runs']) {
    await page.goto('/#/' + path)
    await expect(page.locator('h1')).toBeVisible()
    await page.evaluate(() => document.fonts.ready)
    const report = await new AxeBuilder({ page })
      .withTags(['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa'])
      .analyze()
    expect(report.violations.map((v) => [v.id, v.nodes.map((n) => n.target)])).toEqual([])
  }
})

test('searching the Hub requires an explicit download choice', async ({ page }) => {
  const repo = 'example/test-gguf'
  const revision = 'a'.repeat(40)
  const key = 'example-Q4_K_M.gguf'
  let requested: unknown
  await page.route('**/api/v1/hub/search', async (r) => {
    expect(r.request().postDataJSON().query).toBe('example test')
    await r.fulfill({ json: [{ repo, format: 'GGUF', license: 'apache-2.0', downloads: 1234 }] })
  })
  await page.route('**/api/v1/hub', async (r) => {
    expect(r.request().postDataJSON().repo).toBe(repo)
    await r.fulfill({
      json: {
        repo,
        revision,
        choices: [
          { key: 'tiny-Q2_K.gguf', bytes: 100000000 },
          { key, bytes: 500000000 },
        ],
      },
    })
  })
  await page.route('**/api/v1/downloads', async (r) => {
    requested = r.request().postDataJSON()
    await r.fulfill({ status: 422, json: { detail: 'Intercepted download' } })
  })
  await page.setViewportSize({ width: 390, height: 844 })
  await page.goto('/#/models')
  await page.getByText('Add model', { exact: true }).click()
  const modal = page.getByRole('dialog')
  await modal.getByRole('button', { name: 'Hugging Face', exact: true }).click()
  const input = modal.getByRole('searchbox')
  await input.pressSequentially('example test')
  await modal.getByRole('button', { name: 'Search', exact: true }).click()
  await modal.getByRole('button', { name: repo }).click()
  await expect(modal.getByRole('combobox')).toHaveValue(key)
  expect(requested).toBeUndefined()
  await expect(modal.getByText('View revision', { exact: false })).toHaveAttribute(
    'href',
    'https://huggingface.co/' + repo + '/tree/' + revision,
  )
  await modal.getByText('Back to results').click()
  await input.fill('https://huggingface.co/' + repo + '/tree/main')
  await modal.getByText('Find files', { exact: true }).click()
  await modal.getByRole('button', { name: 'Download 500.0 MB' }).click()
  await expect(modal.getByRole('alert')).toHaveText('Intercepted download')
  expect(requested).toEqual({ repo, key, revision })
  expect(await modal.evaluate((e) => e.scrollWidth - e.clientWidth)).toBeLessThanOrEqual(1)
})
