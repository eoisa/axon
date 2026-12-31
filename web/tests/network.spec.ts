import { expect, test } from '@playwright/test'
import { cameraFor, frameFor, network, orbit, outlines, pick, zoomAt } from '../src/neural'

test('one distinct picking target per block, even from the far side', () => {
  for (const count of [3, 16, 24, 32, 40, 64, 80, 128, 256]) {
    const scene = network(count)
    expect(scene.planes.length).toBe(count)
    const home = cameraFor('layers', count)
    for (const angle of [0, Math.PI, Math.PI * 2]) {
      const f = frameFor(orbit(home, angle, 0), { w: 1260, h: 560, ratio: 1 }, scene)
      const r = outlines(scene, f)
      const hits = r.map(({ rim }) => pick(r, rim[8].x, rim[8].y))
      expect(hits).toEqual(Array.from({ length: count }, (_, i) => i))
      // At the default separated view, no ring overlaps its neighbor.
      if (angle === 0) {
        const gaps = r
          .slice(1)
          .map(({ rim }, i) => Math.min(...rim.map((p) => p.x)) - Math.max(...r[i].rim.map((p) => p.x)))
        expect(Math.min(...gaps)).toBeGreaterThan(0)
      }
    }
  }
})

test('the 3D camera preserves roll and circles back to its original position', () => {
  const screen = { w: 911, h: 319, ratio: 1.75 }
  const origin = cameraFor('orbit', 40)
  const scene = network(40)
  const project = (c: typeof origin) => frameFor(c, screen, scene).project([0.73, 0.14, 0.088])
  const p = project(origin)
  expect(project(orbit(origin, 0, Math.PI, 0)).depth).toBeCloseTo(-p.depth)
  expect(project(orbit(origin, 0, 0, Math.PI)).x).toBeCloseTo(screen.w - p.x)
  let c = origin
  for (let i = 0; i < 120; i++) c = orbit(c, Math.PI / 60, 0)
  expect(project(c).x).toBeCloseTo(p.x, 7)
  expect(project(c).y).toBeCloseTo(p.y, 7)
  const z = zoomAt(origin, 2, p.x / screen.w - 0.5, p.y / screen.h - 0.5)
  expect(project(z).x).toBeCloseTo(p.x)
  expect(project(z).y).toBeCloseTo(p.y)
  expect(zoomAt(z, 100).scale).toBe(6)
  expect(zoomAt(z, 0.001).scale).toBe(0.42)
})

test('the 100% frame includes every rim at oblique angles on desktop and mobile', () => {
  const scene = network(
    40,
    Array.from({ length: 40 }, (_, i) => i / 39),
  )
  for (const [w, h] of [
    [320, 161],
    [870, 304],
    [840, 880],
    [1530, 420],
  ]) {
    for (let i = 0; i < 16; i++) {
      const c = orbit(cameraFor(i % 2 ? 'orbit' : 'axial', 40), i * 0.22, i * 0.29, i * 0.35)
      const frame = frameFor(c, { w, h, ratio: 2 }, scene)
      const fits = scene.planes.every((plane) =>
        plane.rim.every((t) => {
          const { x, y } = frame.project(t)
          return x >= 0.03 * w && x <= 0.97 * w && y >= 0.03 * h && y <= 0.97 * h
        }),
      )
      expect(fits).toBe(true)
    }
  }
})

test('inspect without editing, including the reserved block', async ({ page }) => {
  const errors: string[] = []
  page.on('pageerror', (e) => errors.push(e.message))
  await page.goto('/')
  const view = page.locator('.volume[data-renderer]')
  await expect(view).toBeVisible()
  const n = Number(await view.getAttribute('data-layers'))
  const buttons = (name: string) => page.getByRole('button', { name, exact: true })
  const range = page.locator('.range-number').first()
  const before = await range.innerText()
  await buttons('Layers').click()
  const index = page.getByRole('group', { name: 'All layers' }).getByRole('button')
  await expect(index).toHaveCount(n)
  await expect(page.locator('.layer-index button[tabindex="0"]')).toHaveCount(1)
  await index.first().focus()
  await page.keyboard.press('End')
  await expect(index.last()).toBeFocused()
  await expect(index.last()).toHaveAttribute('aria-pressed', 'true')
  await page.keyboard.press('ArrowLeft')
  await expect(index.nth(n - 2)).toBeFocused()
  await expect(index.nth(n - 2)).toHaveAttribute('aria-pressed', 'true')
  await index.last().click()
  await page.mouse.move(0, 0)
  await expect(page.locator('.layer-readout')).toContainText('Reserved')
  await buttons('Previous layer').click()
  await expect(view).toHaveAttribute('aria-valuenow', String(n - 2))
  await buttons('Next layer').click()
  await expect(view).toHaveAttribute('aria-valuenow', String(n - 1))
  await view.focus()
  await page.keyboard.press('Home')
  await expect(view).toHaveAttribute('aria-valuenow', '0')
  await page.keyboard.press('ArrowRight')
  await expect(view).toHaveAttribute('aria-valuenow', '1')
  await page.keyboard.press('End')
  await expect(view).toHaveAttribute('aria-valuenow', String(n - 1))
  await buttons('Axial').click()
  await expect(view).toHaveAttribute('data-view', 'axial')
  await buttons('Zoom in').click()
  await expect(page.getByRole('button', { name: /fit network to view/i })).toHaveText('120%')
  await buttons('Reset view').click()
  await expect(page.getByRole('button', { name: /fit network to view/i })).toHaveText('100%')
  await expect(page.locator('.layer-readout')).toHaveCount(0)
  await buttons('Expand network').click()
  await buttons('Layers').click()
  await index.first().click()
  await page.keyboard.press('Escape')
  await expect(buttons('Expand network')).toBeVisible()
  await expect(range).toHaveText(before)
  await expect(page.getByRole('slider', { name: 'Last layer' })).toHaveAttribute(
    'aria-valuemax',
    String(n - 2),
  )
  expect(errors).toEqual([])
})

test('camera works without GPU access on a small touch screen', async ({ browser }) => {
  const page = await browser.newPage({
    viewport: { width: 320, height: 680 },
    hasTouch: true,
    reducedMotion: 'reduce',
  })
  await page.addInitScript(() => {
    const actual = HTMLCanvasElement.prototype.getContext
    Object.defineProperty(HTMLCanvasElement.prototype, 'getContext', {
      value: function (type: string, ...args: unknown[]) {
        return type === 'webgl2' ? null : Reflect.apply(actual, this, [type, ...args])
      },
    })
  })
  await page.goto('/')
  const view = page.locator('.volume')
  await expect(view).toHaveAttribute('data-renderer', 'software')
  await page.getByRole('button', { name: 'Layers', exact: true }).tap()
  await page.locator('.layer-index button').last().tap()
  await expect(page.locator('.layer-readout')).toContainText('Reserved')
  await expect(page.locator('canvas:visible')).toHaveCount(1)
  await page.getByRole('button', { name: 'Zoom out' }).tap()
  await expect(page.locator('.zoom-fit')).toHaveText('83%')
  await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(320)
  await page.close()
})
test('gesture orbit, pan, fit, spin, and live WebGL recovery', async ({ page }) => {
  const errors: string[] = []
  page.on('pageerror', (e) => errors.push(e.message))
  await page.goto('/')
  const v = page.locator('.volume[data-renderer]')
  await expect(v).toBeVisible()
  const b = (name: string) => page.getByRole('button', { name, exact: true })
  // Compare the projected scene. Mouse-down focuses the viewport and Fit moves focus to the button.
  const snap = () => v.screenshot({ style: '.volume { outline: none !important }' })
  const box = (await v.boundingBox())!
  const x = box.x + 0.5 * box.width,
    y = box.y + 0.5 * box.height
  const p = await snap()
  await page.mouse.move(x, y)
  await page.mouse.down()
  await page.mouse.move(x + 140, y + 43, { steps: 6 })
  await page.mouse.up()
  await page.mouse.move(0, 0)
  const rotated = await snap()
  expect(rotated.equals(p)).toBe(false)
  await page.keyboard.down('Shift')
  await page.mouse.move(x, y)
  await page.mouse.down()
  await page.mouse.move(x - 100, y - 20)
  await page.mouse.up()
  await page.keyboard.up('Shift')
  await page.mouse.move(0, 0)
  expect((await snap()).equals(rotated)).toBe(false)
  await page.mouse.move(x, y)
  await page.mouse.wheel(0, -95)
  await expect(page.getByRole('button', { name: /fit network to view/i })).not.toHaveText('100%')
  await page.getByRole('button', { name: /fit network to view/i }).click()
  await page.mouse.move(0, 0)
  await expect(page.getByRole('button', { name: /fit network to view/i })).toHaveText('100%')
  await expect.poll(async () => (await snap()).equals(rotated)).toBe(true)
  await b('Spin network').click()
  await expect(b('Spin network')).toHaveAttribute('aria-pressed', 'true')
  await expect.poll(async () => (await snap()).equals(rotated)).toBe(false)
  await page.mouse.click(x, y)
  await expect(b('Spin network')).toHaveAttribute('aria-pressed', 'false')
  await b('Layers').click()
  const last = page.locator('.layer-index button').last()
  await last.click()
  // Browser support for deliberate context loss is optional.
  const canLose = await v.evaluate((el) => {
    const gl = el.querySelector('canvas')?.getContext('webgl2')
    const extension = gl?.getExtension('WEBGL_lose_context')
    if (!extension) return false
    extension.loseContext()
    setTimeout(() => extension.restoreContext(), 800)
    return true
  })
  if (canLose) {
    await expect(v).toHaveAttribute('data-renderer', 'software')
    await expect(v).toHaveAttribute('data-renderer', 'webgl2')
    await expect(last).toHaveAttribute('aria-pressed', 'true')
  }
  expect(errors).toEqual([])
})

test('pinching changes zoom and keeps the edit range intact', async ({ browser }) => {
  const page = await browser.newPage({
    viewport: { width: 390, height: 840 },
    reducedMotion: 'reduce',
    hasTouch: true,
  })
  await page.goto('/')
  const box = (await page.locator('.volume').boundingBox())!
  const values = await page.locator('.range-number').first().innerText()
  const cdp = await page.context().newCDPSession(page)
  const touches = (r: number) =>
    [-1, 1].map((dir, id) => ({ x: box.x + box.width * 0.5 + r * dir, y: box.y + box.height * 0.5, id }))
  await cdp.send('Input.dispatchTouchEvent', { type: 'touchStart', touchPoints: touches(40) })
  await cdp.send('Input.dispatchTouchEvent', { type: 'touchMove', touchPoints: touches(80) })
  await cdp.send('Input.dispatchTouchEvent', { type: 'touchEnd', touchPoints: [] })
  await expect(page.locator('.zoom-fit')).toHaveText('200%')
  await expect(page.locator('.range-number').first()).toHaveText(values)
  await page.close()
})
test('model picker disambiguates checkpoints and inspection never submits a job', async ({ page }) => {
  let submissions = 0
  await page.route('**/api/v1/models', async (route) => {
    const response = await route.fetch()
    const current = (await response.json())[0]
    await route.fulfill({
      json: [current, { ...current, id: 'example-variant', source: 'variant.gguf', layers: 40, width: 2048 }],
    })
  })
  await page.route('**/api/v1/runs', async (route) => {
    if (route.request().method() === 'POST') {
      submissions++
      await route.fulfill({ status: 422, json: { detail: 'Intercepted test run' } })
    } else await route.continue()
  })
  await page.goto('/')
  await page.locator('.model-select .trigger').click()
  const file = page.locator('.model-select .menu .source-caption')
  await expect(file).toHaveCount(2)
  await file.last().click()
  await expect(page.locator('.orbit-stats')).toHaveText('40 layers · width 2,048')
  await page.getByRole('button', { name: 'Expand network' }).click()
  await page.getByRole('button', { name: 'Layers', exact: true }).click()
  await page.locator('.volume').focus()
  await page.keyboard.press('Control+Enter')
  await page.keyboard.press('End')
  await expect(page.locator('.layer-readout')).toContainText('L39 Reserved')
  await page.keyboard.press('Escape')
  await expect(page.getByRole('dialog', { name: '3D layer explorer' })).toBeVisible()
  await page.keyboard.press('Escape')
  await expect(page.getByRole('dialog', { name: '3D layer explorer' })).toHaveCount(0)
  expect(submissions).toBe(0)
})

test('camera modes and all numbered layers pass automated accessibility checks', async ({ page }) => {
  const { AxeBuilder } = await import('@axe-core/playwright')
  await page.goto('/')
  const button = (name: string) => page.getByRole('button', { name, exact: true })
  const audit = async () => {
    const result = await new AxeBuilder({ page })
      .withTags(['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa'])
      .analyze()
    expect(result.violations.map((v) => [v.id, v.nodes.map((n) => [n.target, n.failureSummary])])).toEqual([])
  }
  await button('Layers').click()
  await page.locator('.layer-index button').last().click()
  await page.mouse.move(0, 0)
  await audit()
  await button('Expand network').click()
  await page.setViewportSize({ width: 390, height: 850 })
  await audit()
  await button('Axial').click()
  await button('Zoom in').click()
  await button('Spin network').click()
  await page.mouse.move(0, 0)
  await audit()
})
