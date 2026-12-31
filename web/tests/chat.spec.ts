import { test, expect, type Page } from '@playwright/test'
import { AxeBuilder } from '@axe-core/playwright'

const button = (p: Page, name: string) => p.getByRole('button', { name, exact: true })
async function ready(page: Page) {
  await page.goto('/#/studio/chat')
  await expect(page.getByRole('heading', { name: 'Conversation' })).toBeVisible()
  await button(page, 'Chat settings').click()
  await page.getByLabel('Reply limit', { exact: true }).fill('52')
}
test('multi-turn chat streams, reuses weights, scrubs and exports only explicit messages', async ({
  page,
}) => {
  await ready(page)
  const prompt = 'Write a long note about the ocean.'
  const input = page.getByRole('textbox', { name: 'Message' })
  await input.fill(prompt)
  await input.press('Control+Enter')
  await expect(page.locator('.chat-results')).toContainText('out')
  await expect(page.locator('.chat-ribbon')).toContainText('RMS')
  const scrub = page.getByLabel('Chat sample', { exact: true })
  await scrub.press('Home')
  await expect(page.locator('.chat-ribbon')).toContainText('Prediction 1')
  await button(page, 'Layers').click()
  await button(page, 'Live').click()
  await expect(page.locator('.lab-question textarea')).toHaveValue('')
  await button(page, 'Chat').click()
  await input.fill('Which topic?')
  await button(page, 'Send').click()
  await expect(page.locator('.chat-pair').nth(1)).toContainText('Reused')
  await expect(page.locator('.chat-results').last()).toContainText('out')
  await button(page, 'Inspect reply 1').click()
  await expect(page.locator('.chat-ribbon')).toContainText('Reply 1')
  const capture = page.waitForEvent('download')
  await button(page, 'Download messages').click()
  const file = await capture
  const stream = await file.createReadStream()
  const chunks = []
  for await (const c of stream) chunks.push(c)
  const rows = JSON.parse(Buffer.concat(chunks).toString())
  expect(rows.map((m: { role: string }) => m.role)).toEqual(['user', 'assistant', 'user', 'assistant'])
  expect(rows[0].content).toBe(prompt)
  expect(await page.evaluate(() => JSON.stringify(localStorage))).not.toContain(prompt)
  await button(page, 'Agent tools').click()
  await expect(page.getByRole('dialog')).toContainText('--interactive')
  await expect(page.getByRole('dialog')).not.toContainText(prompt)
  await page.keyboard.press('Escape')
  await button(page, 'Unload chat model').click()
  await expect(page.locator('.chat-state')).toContainText('On demand')
  await button(page, 'New chat').click()
  await expect(page.locator('.chat-thread')).not.toContainText(prompt)
  expect(await (await page.request.get('/api/v1/runs')).json()).toEqual([])
})
test('chat stop, text-only output and accessible narrow layouts', async ({ page }) => {
  await ready(page)
  await page.getByRole('combobox', { name: 'Context', exact: true }).selectOption('8192')
  await page.getByLabel('Reply limit', { exact: true }).fill('1024')
  const input = page.getByRole('textbox', { name: 'Message' })
  let requests = 0
  page.on('request', (req) => {
    if (req.url().endsWith('/chat') && req.method() === 'POST') requests++
  })
  await input.fill('Write a novel about oranges.')
  await button(page, 'Send').click()
  await button(page, 'Stop').click()
  await expect(page.locator('.chat-thread')).toContainText('Stopped')
  await expect(input).toHaveValue('Write a novel about oranges.')
  expect(requests).toBe(1)
  await expect.poll(async () => (await (await page.request.get('/api/v1/chat')).json()).busy).toBe(false)
  await button(page, 'Chat settings').click()
  await page.getByLabel('Reply limit', { exact: true }).fill('5')
  await page.getByLabel('Network sampling').selectOption('off')
  await button(page, 'Send').click()
  await expect(page.locator('.chat-results')).toContainText('out')
  await expect(page.locator('.chat-ribbon')).toContainText('Text only')
  await expect(page.locator('.chat-ribbon')).toContainText('8,192')
  await button(page, 'Unload chat model').click()
  await button(page, 'Chat settings').click()
  for (const width of [1270, 810, 390, 320]) {
    await page.setViewportSize({ width, height: 885 })
    await expect
      .poll(() => page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth))
      .toBeLessThanOrEqual(1)
  }
  await page.mouse.move(0, 0)
  const audit = await new AxeBuilder({ page })
    .withTags(['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa'])
    .analyze()
  expect(audit.violations.map((v) => [v.id, v.nodes.map((n) => [n.target, n.failureSummary])])).toEqual([])
})
