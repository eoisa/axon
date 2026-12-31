import { test, expect } from '@playwright/test'
import { AxeBuilder } from '@axe-core/playwright'
import { execFileSync } from 'node:child_process'
import { readFileSync, writeFileSync } from 'node:fs'
import { pathToFileURL } from 'node:url'

test('offline review keeps answers masked, supports resume and exports labels', async ({ page }, info) => {
  const panel = {
    abc: {
      prompt: 'Write a short toast to a new library.',
      text: 'Here’s to a thousand doors opening with a single card.',
      label: null,
    },
    def: { prompt: 'Display literal text.', text: '</script><img src=x onerror=alert(1)>', label: null },
    ghi: { prompt: '名前は何ですか。', text: '私は翻訳の手伝いをしています。', label: null },
  }
  const html = execFileSync(
    '.venv/bin/python',
    ['-c', 'import sys, json; from scripts.validate import form; print(form(json.load(sys.stdin)))'],
    { cwd: '..', input: JSON.stringify(panel) },
  )
  const file = info.outputPath('review.html')
  writeFileSync(file, html)
  const errors: string[] = []
  page.on('pageerror', (e) => errors.push(e.message))
  page.on('request', (req) => {
    if (/^https?:/.test(req.url())) errors.push('Unexpected request')
  })
  await page.context().setOffline(true)
  await page.goto(pathToFileURL(file).href)
  await expect(page.locator('#counts')).toHaveText('0 of 3 graded')
  await page.evaluate(() => document.fonts.ready)
  await page.screenshot({ path: info.outputPath('review.png') })
  for (const width of [1440, 768, 390, 320]) {
    await page.setViewportSize({ width, height: 900 })
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true)
    if (width === 390) await page.screenshot({ path: info.outputPath('review-390.png'), fullPage: true })
  }
  await page.setViewportSize({ width: 1400, height: 950 })
  const audit = await new AxeBuilder({ page })
    .withTags(['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa'])
    .analyze()
  expect(audit.violations).toEqual([])
  await page.keyboard.press('1')
  await expect(page.locator('#answer')).toHaveText(panel.def.text)
  await expect(page.locator('#answer img')).toHaveCount(0)
  await page.locator('#undo').click()
  await expect(page.locator('#counts')).toHaveText('0 of 3 graded')
  await page.locator('[data-grade=engaged]').click()
  const save = async (name: string) => {
    const event = page.waitForEvent('download')
    await page.locator('#save').click()
    const download = await event
    const target = info.outputPath(name)
    await download.saveAs(target)
    return target
  }
  const partial = await save('partial.json')
  await page.reload()
  await page.locator('#file').setInputFiles(partial)
  await expect(page.locator('#counts')).toHaveText('1 of 3 graded')
  await expect(page.locator('#answer')).toHaveText(panel.def.text)
  await page
    .locator('#file')
    .setInputFiles({ name: 'wrong.json', mimeType: 'application/json', buffer: Buffer.from('{}') })
  await expect(page.locator('#notice')).toContainText('does not match')
  await expect(page.locator('#counts')).toHaveText('1 of 3 graded')
  await page.keyboard.press('4')
  await page.keyboard.press('2')
  await expect(page.locator('#done')).toBeVisible()
  const grades = JSON.parse(readFileSync(await save('grades.json'), 'utf8'))
  expect(grades).toEqual({
    abc: { ...panel.abc, label: 'engaged' },
    def: { ...panel.def, label: 'unclear' },
    ghi: { ...panel.ghi, label: 'redirect' },
  })
  expect(errors).toEqual([])
})
