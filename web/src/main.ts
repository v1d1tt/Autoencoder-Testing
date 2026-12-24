import '@fontsource-variable/bricolage-grotesque'
import './style.css'
import { Pad, paint } from './draw'
import { loadModel } from './model'

const SIZES = [4, 8, 16, 32, 64, 128]
// Half the height of the neck, in percent, for each size.
const NECK = [9, 13, 18, 24, 33, 46]
const KINDS = { cnn: 'Convolutional network', rescnn: 'Deeper network', ann: 'Dense network', pca: 'Plain maths (PCA)' }
const WALK_STEPS = 9

const $ = <T extends Element>(q: string) => document.querySelector<T>(q)!
const still = matchMedia('(prefers-reduced-motion: reduce)')
const narrow = matchMedia('(max-width: 720px)')

let letter: Float32Array | null = null
let other: Float32Array
let kind: keyof typeof KINDS = 'cnn'
let size = 3
let turn = 0 // counts redraws, so that a slow old one cannot overwrite a new one

// The picture and the neck glide to their new shape.
const shown = new Float32Array(784)
let target = new Float32Array(784)
let gap = NECK[size]!
let frame = 0

function neckPath(h: number): string {
  const a = 50 - h, b = 50 + h
  return narrow.matches
    ? `M0 0C0 35 ${a} 25 ${a} 50C${a} 75 0 65 0 100L100 100C100 65 ${b} 75 ${b} 50C${b} 25 100 35 100 0Z`
    : `M0 0C35 0 25 ${a} 50 ${a}C75 ${a} 65 0 100 0L100 100C65 100 75 ${b} 50 ${b}C25 ${b} 35 100 0 100Z`
}

function glide() {
  const pace = still.matches ? 1 : 0.2
  let far = Math.abs(NECK[size]! - gap) / 100
  gap += (NECK[size]! - gap) * pace
  for (let i = 0; i < 784; i++) {
    const d = target[i]! - shown[i]!
    shown[i] = shown[i]! + d * pace
    far = Math.max(far, Math.abs(d))
  }
  paint($('#out'), shown)
  $('#neck').setAttribute('d', neckPath(gap))
  frame = far > 0.003 ? requestAnimationFrame(glide) : 0
}

function showCode(z: Float32Array | null) {
  const n = SIZES[size]!
  const box = $<HTMLElement>('#code')
  if (box.children.length !== n) box.replaceChildren(...Array.from({ length: n }, () => document.createElement('i')))
  box.style.setProperty('--cols', String(narrow.matches && n === 128 ? 16 : Math.min(8, n)))
  const top = z ? Math.max(...z.map(Math.abs), 1e-6) : 1
  ;[...box.children].forEach((dot, i) => {
    const v = z ? z[i]! / top : 0
    const s = (dot as HTMLElement).style
    s.setProperty('--a', Math.abs(v).toFixed(2))
    s.setProperty('--tone', v < 0 ? 'var(--minus)' : 'var(--accent)')
  })
}

async function redraw() {
  const mine = ++turn
  const n = SIZES[size]!
  document.querySelectorAll('.n').forEach((e) => { e.textContent = String(n) })
  $('#size').setAttribute('aria-valuetext', `${n} numbers`)
  $<HTMLElement>('#hint').hidden = letter !== null
  if (!letter) {
    target = new Float32Array(784)
    $('#status').textContent = ''
    showCode(null)
    for (const c of document.querySelectorAll<HTMLCanvasElement>('.swap canvas, #walk canvas')) paint(c, target)
    if (!frame) glide()
    return
  }
  const x = letter
  // Say so only when it takes long enough to notice.
  const wait = setTimeout(() => { if (mine === turn) $('#status').textContent = 'Loading the model' }, 200)
  try {
    const [model, plain, skip] = await Promise.all([loadModel(`${kind}-${n}`), loadModel('cnn-32'), loadModel('skip-32')])
    if (mine !== turn) return
    const code = model.encode(x)
    target = model.decode(code) as Float32Array<ArrayBuffer>
    showCode(code.z)
    if (!frame) glide()

    const a = plain.encode(x), b = plain.encode(other)
    paint($('#swap-plain'), plain.decode(b))
    paint($('#swap-skip'), skip.decode({ ...skip.encode(x), z: skip.encode(other).z }))
    document.querySelectorAll<HTMLCanvasElement>('#walk canvas').forEach((c, i) => {
      const t = i / (WALK_STEPS - 1)
      paint(c, plain.decode({ z: a.z.map((v, j) => v + (b.z[j]! - v) * t) }))
    })
    $('#status').textContent = ''
  } catch {
    if (mine === turn) $('#status').textContent = 'A model did not load. Check your connection, then move the slider to try again.'
  } finally {
    clearTimeout(wait)
  }
}

function choices(box: string, labels: string[], start: number, pick: (i: number) => void) {
  const buttons = labels.map((label, i) => {
    const b = document.createElement('button')
    b.type = 'button'
    b.textContent = label
    b.addEventListener('click', () => { mark(i); pick(i) })
    return b
  })
  const mark = (on: number) => buttons.forEach((b, i) => b.setAttribute('aria-pressed', String(i === on)))
  mark(start)
  $(box).replaceChildren(...buttons)
  return mark
}

async function start() {
  $('#walk').replaceChildren(...Array.from({ length: WALK_STEPS }, (_, i) => {
    const c = document.createElement('canvas')
    c.width = c.height = 28
    c.setAttribute('role', 'img')
    c.setAttribute('aria-label', `Step ${i + 1} of ${WALK_STEPS}`)
    return c
  }))
  const list: { letter: string; pixels: string }[] = await fetch('samples.json').then((r) => r.json())
  const images = list.map((s) => Float32Array.from(atob(s.pixels), (c) => c.charCodeAt(0) / 255))
  const names = list.map((s) => s.letter)
  const first = names.indexOf('G'), second = names.indexOf('K')

  const pad = new Pad($('#pad'), () => { markSample(-1); letter = pad.read(); redraw() })
  const useSample = (i: number) => { letter = images[i]!; pad.show(letter); redraw() }
  const markSample = choices('#samples', names, first, useSample)
  choices('#others', names, second, (i) => { other = images[i]!; redraw() })
  const kinds = Object.keys(KINDS) as (keyof typeof KINDS)[]
  choices('#models', Object.values(KINDS), 0, (i) => { kind = kinds[i]!; redraw() })
  $('#clear').addEventListener('click', () => { pad.clear(); markSample(-1); letter = null; redraw() })
  $<HTMLInputElement>('#size').addEventListener('input', (e) => { size = Number((e.target as HTMLInputElement).value); redraw() })
  narrow.addEventListener('change', redraw)

  other = images[second]!
  useSample(first)
}

start().catch(() => { $('#status').textContent = 'The page data did not load. Reload the page to try again.' })
