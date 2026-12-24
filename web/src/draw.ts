export const SIDE = 28
const PAD = 280
const MARGIN = 2 // EMNIST leaves two empty pixels around each letter

type RGB = [number, number, number]
const FIELD: RGB = [16, 32, 28]
const INK: RGB = [233, 245, 238]

/** Show 784 brightness values on a 28 by 28 canvas. */
export function paint(canvas: HTMLCanvasElement, pixels: ArrayLike<number>): void {
  const ctx = canvas.getContext('2d')!
  const image = ctx.createImageData(SIDE, SIDE)
  for (let i = 0; i < SIDE * SIDE; i++) {
    const v = Math.min(1, Math.max(0, pixels[i]!))
    for (let c = 0; c < 3; c++) image.data[i * 4 + c] = FIELD[c]! + (INK[c]! - FIELD[c]!) * v
    image.data[i * 4 + 3] = 255
  }
  ctx.putImageData(image, 0, 0)
}

/** The square that holds all ink, or null for an empty pad. */
export function inkBox(alpha: (i: number) => number, side: number) {
  let left = side, top = side, right = -1, bottom = -1
  for (let y = 0; y < side; y++)
    for (let x = 0; x < side; x++)
      if (alpha(y * side + x) > 20) {
        left = Math.min(left, x); right = Math.max(right, x)
        top = Math.min(top, y); bottom = Math.max(bottom, y)
      }
  if (right < 0) return null
  // The lower limit keeps a dot from growing to the size of a letter.
  const size = Math.max(right - left + 1, bottom - top + 1, side / 6)
  return { x: (left + right + 1 - size) / 2, y: (top + bottom + 1 - size) / 2, size }
}

export class Pad {
  private ctx: CanvasRenderingContext2D
  private last: [number, number] | null = null
  private isSample = false

  constructor(private canvas: HTMLCanvasElement, private onStroke: () => void) {
    this.ctx = canvas.getContext('2d', { willReadFrequently: true })!
    canvas.addEventListener('pointerdown', (e) => {
      canvas.setPointerCapture(e.pointerId)
      if (this.isSample) this.clear() // a new stroke starts a new letter
      this.last = this.at(e)
      this.line(this.last)
    })
    canvas.addEventListener('pointermove', (e) => { if (this.last) this.line(this.at(e)) })
    const stop = () => { this.last = null }
    canvas.addEventListener('pointerup', stop)
    canvas.addEventListener('pointercancel', stop)
  }

  private at(e: PointerEvent): [number, number] {
    const r = this.canvas.getBoundingClientRect()
    return [((e.clientX - r.left) * PAD) / r.width, ((e.clientY - r.top) * PAD) / r.height]
  }

  private line(to: [number, number]) {
    const c = this.ctx
    c.strokeStyle = `rgb(${INK})`
    c.lineWidth = 24
    c.lineCap = c.lineJoin = 'round'
    c.beginPath()
    c.moveTo(...this.last!)
    c.lineTo(...to)
    c.stroke()
    this.last = to
    this.onStroke()
  }

  clear() {
    this.ctx.clearRect(0, 0, PAD, PAD)
    this.isSample = false
  }

  show(pixels: Float32Array) {
    this.clear()
    const small = new OffscreenCanvas(SIDE, SIDE)
    const c = small.getContext('2d')!
    const image = c.createImageData(SIDE, SIDE)
    pixels.forEach((v, i) => image.data.set([...INK, v * 255], i * 4))
    c.putImageData(image, 0, 0)
    this.ctx.imageSmoothingEnabled = false
    this.ctx.drawImage(small, 0, 0, PAD, PAD)
    this.isSample = true
  }

  /** The drawing, centred and scaled the way EMNIST does it. Null when empty. */
  read(): Float32Array | null {
    const data = this.ctx.getImageData(0, 0, PAD, PAD).data
    const box = inkBox((i) => data[i * 4 + 3]!, PAD)
    if (!box) return null
    const small = new OffscreenCanvas(SIDE, SIDE)
    const c = small.getContext('2d')!
    c.imageSmoothingQuality = 'high'
    const inner = SIDE - 2 * MARGIN
    c.drawImage(this.canvas, box.x, box.y, box.size, box.size, MARGIN, MARGIN, inner, inner)
    const out = c.getImageData(0, 0, SIDE, SIDE).data
    return Float32Array.from({ length: SIDE * SIDE }, (_, i) => out[i * 4 + 3]! / 255)
  }
}
