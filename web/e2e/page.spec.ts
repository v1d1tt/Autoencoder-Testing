import { expect, test, type Page } from '@playwright/test'

const pixels = (page: Page, id: string) =>
  page.locator(id).evaluate((c: HTMLCanvasElement) => [...c.getContext('2d')!.getImageData(0, 0, 28, 28).data])
const ink = async (page: Page, id: string) => (await pixels(page, id)).filter((v, i) => i % 4 === 0 && v > 120).length
const change = (a: number[], b: number[]) => a.reduce((s, v, i) => s + Math.abs(v - b[i]!), 0) / a.length

let errors: string[]
test.beforeEach(async ({ page }) => {
  errors = []
  page.on('console', (m) => { if (m.type() === 'error') errors.push(m.text()) })
  page.on('pageerror', (e) => errors.push(e.message))
  await page.emulateMedia({ reducedMotion: 'reduce' })
  await page.goto('/')
  await expect.poll(() => ink(page, '#out')).toBeGreaterThan(20)
})

test('fits the screen and logs no errors', async ({ page }) => {
  expect(await page.evaluate(() => document.documentElement.scrollWidth - innerWidth)).toBeLessThanOrEqual(0)
  expect(errors).toEqual([])
})

test('every size and every model redraws the letter', async ({ page }) => {
  for (const name of ['Convolutional network', 'Deeper network', 'Dense network', 'Plain maths (PCA)']) {
    await page.getByRole('button', { name }).click()
    for (const [i, n] of [4, 8, 16, 32, 64, 128].entries()) {
      await page.getByRole('slider').fill(String(i))
      await expect(page.locator('#code i')).toHaveCount(n)
      await expect.poll(() => ink(page, '#out')).toBeGreaterThan(5)
      await expect(page.locator('.big')).toHaveText(String(n))
    }
  }
  await expect(page.locator('#status')).toHaveText('')
  expect(errors).toEqual([])
})

test('a drawing replaces the sample, and Clear empties the page', async ({ page }) => {
  const before = await pixels(page, '#out')
  const box = (await page.locator('#pad').boundingBox())!
  const at = (x: number, y: number) => [box.x + x * box.width, box.y + y * box.height] as const
  await page.mouse.move(...at(0.3, 0.2))
  await page.mouse.down()
  await page.mouse.move(...at(0.3, 0.8), { steps: 8 })
  await page.mouse.move(...at(0.7, 0.8), { steps: 8 })
  await page.mouse.up()
  await expect.poll(async () => change(before, await pixels(page, '#out'))).toBeGreaterThan(5)
  await expect(page.locator('#samples [aria-pressed=true]')).toHaveCount(0)

  await page.getByRole('button', { name: 'Clear' }).click()
  await expect(page.locator('#hint')).toBeVisible()
  await expect.poll(() => ink(page, '#out')).toBe(0)
})

test('swapped numbers change the plain model but not the skip model', async ({ page }) => {
  const plain = await pixels(page, '#swap-plain')
  const skip = await pixels(page, '#swap-skip')
  await page.locator('#others').getByRole('button', { name: 'W' }).click()
  await expect.poll(async () => change(plain, await pixels(page, '#swap-plain'))).toBeGreaterThan(15)
  expect(change(skip, await pixels(page, '#swap-skip'))).toBeLessThan(3)
})

test('a model that does not load gives a message, and the next try works', async ({ page }) => {
  await page.route('**/cnn-64.bin', (r) => r.abort())
  await page.getByRole('slider').fill('4')
  await expect(page.locator('#status')).toContainText('did not load')
  await page.unroute('**/cnn-64.bin')
  await page.getByRole('slider').fill('3')
  await page.getByRole('slider').fill('4')
  await expect(page.locator('#status')).toHaveText('')
  await expect.poll(() => ink(page, '#out')).toBeGreaterThan(20)
})

test('a slow model shows that it is loading', async ({ page }) => {
  let release = () => {}
  const held = new Promise<void>((done) => { release = done })
  await page.route('**/ann-32.bin', async (r) => { await held; await r.continue() })
  await page.getByRole('button', { name: 'Dense network' }).click()
  await expect(page.locator('#status')).toHaveText('Loading the model')
  await page.getByRole('button', { name: 'Clear' }).click()
  await expect(page.locator('#status')).toHaveText('')
  await page.locator('#samples').getByRole('button', { name: 'K' }).click()
  await expect(page.locator('#status')).toHaveText('Loading the model')
  release()
  await expect(page.locator('#status')).toHaveText('')
})

test('fits a 320 pixel screen', async ({ page }) => {
  await page.setViewportSize({ width: 320, height: 640 })
  expect(await page.evaluate(() => document.documentElement.scrollWidth - innerWidth)).toBeLessThanOrEqual(0)
})

test('the page cannot send data to another site', async ({ page }) => {
  const sent = await page.evaluate(() => fetch('https://example.com/', { mode: 'no-cors' }).then(() => true, () => false))
  expect(sent).toBe(false)
  expect(errors.join()).toContain('Content Security Policy')
})
