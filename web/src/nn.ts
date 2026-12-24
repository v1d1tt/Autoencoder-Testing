// The few layers that the models need, on flat arrays in channel, row, column order.
// Batch norm is already folded into the weights (see src/letters/export.py).

export type Layer =
  | { op: 'linear'; cin: number; cout: number; w: number; b: number }
  | { op: 'conv' | 'deconv'; cin: number; cout: number; k: number; s: number; p: number; w: number; b: number }
  | { op: 'residual'; body: Layer[] }
  | { op: 'relu' | 'sigmoid' | 'clamp' }

type Conv = Extract<Layer, { op: 'conv' | 'deconv' }>
export type Weights = Float32Array

/** Turn float16 bytes into float32. Float16Array is still missing in some browsers. */
export function fromHalf(buffer: ArrayBuffer): Float32Array {
  const half = new Uint16Array(buffer)
  const out = new Float32Array(half.length)
  for (let i = 0; i < half.length; i++) {
    const h = half[i]!
    const sign = h >> 15 ? -1 : 1
    const exp = (h >> 10) & 31
    const frac = h & 1023
    out[i] = sign * (exp === 0 ? frac * 2 ** -24 : (1 + frac / 1024) * 2 ** (exp - 15))
  }
  return out
}

function linear(x: Float32Array, cin: number, cout: number, W: Weights, w: number, b: number) {
  const out = new Float32Array(cout)
  for (let o = 0; o < cout; o++) {
    let sum = W[b + o]!
    const row = w + o * cin
    for (let i = 0; i < cin; i++) sum += W[row + i]! * x[i]!
    out[o] = sum
  }
  return out
}

function conv(x: Float32Array, { cin, cout, k, s, p, w, b }: Conv, W: Weights) {
  const n = Math.sqrt(x.length / cin)
  const m = Math.floor((n + 2 * p - k) / s) + 1
  const out = new Float32Array(cout * m * m)
  for (let o = 0; o < cout; o++)
    for (let r = 0; r < m; r++)
      for (let c = 0; c < m; c++) {
        let sum = W[b + o]!
        for (let i = 0; i < cin; i++)
          for (let kr = 0; kr < k; kr++) {
            const y = r * s + kr - p
            if (y < 0 || y >= n) continue
            for (let kc = 0; kc < k; kc++) {
              const z = c * s + kc - p
              if (z < 0 || z >= n) continue
              sum += W[w + ((o * cin + i) * k + kr) * k + kc]! * x[(i * n + y) * n + z]!
            }
          }
        out[(o * m + r) * m + c] = sum
      }
  return out
}

/** The reverse of conv: each input pixel stamps a k by k patch onto a larger output. */
function deconv(x: Float32Array, { cin, cout, k, s, p, w, b }: Conv, W: Weights) {
  const n = Math.sqrt(x.length / cin)
  const m = (n - 1) * s - 2 * p + k
  const out = new Float32Array(cout * m * m)
  for (let o = 0; o < cout; o++) out.fill(W[b + o]!, o * m * m, (o + 1) * m * m)
  for (let i = 0; i < cin; i++)
    for (let r = 0; r < n; r++)
      for (let c = 0; c < n; c++) {
        const v = x[(i * n + r) * n + c]!
        if (v === 0) continue
        for (let o = 0; o < cout; o++)
          for (let kr = 0; kr < k; kr++) {
            const y = r * s + kr - p
            if (y < 0 || y >= m) continue
            for (let kc = 0; kc < k; kc++) {
              const z = c * s + kc - p
              if (z < 0 || z >= m) continue
              const at = (o * m + y) * m + z
              out[at] = out[at]! + W[w + ((i * cout + o) * k + kr) * k + kc]! * v
            }
          }
      }
  return out
}

export function run(layers: Layer[], x: Float32Array, W: Weights): Float32Array {
  for (const l of layers) {
    switch (l.op) {
      case 'linear': x = linear(x, l.cin, l.cout, W, l.w, l.b); break
      case 'conv': x = conv(x, l, W); break
      case 'deconv': x = deconv(x, l, W); break
      case 'residual': { const y = run(l.body, x, W); x = x.map((v, i) => Math.max(0, v + y[i]!)); break }
      case 'relu': x = x.map((v) => Math.max(0, v)); break
      case 'sigmoid': x = x.map((v) => 1 / (1 + Math.exp(-v))); break
      case 'clamp': x = x.map((v) => Math.min(1, Math.max(0, v))); break
    }
  }
  return x
}

export function concat(a: Float32Array, b: Float32Array): Float32Array {
  const out = new Float32Array(a.length + b.length)
  out.set(a)
  out.set(b, a.length)
  return out
}
