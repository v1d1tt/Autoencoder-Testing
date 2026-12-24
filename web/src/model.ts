import { concat, fromHalf, run, type Layer, type Weights } from './nn'

type Plain = { encoder: Layer[]; decoder: Layer[] }
type Skip = Record<'enc1' | 'enc2' | 'to_z' | 'from_z' | 'dec1' | 'dec2', Layer[]>

/** What the encoder passes on: the code, and for the skip model two feature maps. */
export type Encoded = { z: Float32Array; s1?: Float32Array; s2?: Float32Array }

export class Model {
  constructor(private parts: Plain | Skip, private weights: Weights) {}

  encode(x: Float32Array): Encoded {
    const p = this.parts
    if ('encoder' in p) return { z: run(p.encoder, x, this.weights) }
    const s1 = run(p.enc1, x, this.weights)
    const s2 = run(p.enc2, s1, this.weights)
    return { z: run(p.to_z, s2, this.weights), s1, s2 }
  }

  decode({ z, s1, s2 }: Encoded): Float32Array {
    const p = this.parts
    if ('decoder' in p) return run(p.decoder, z, this.weights)
    if (!s1 || !s2) throw new Error('the skip model needs its feature maps')
    const h = run(p.dec1, concat(run(p.from_z, z, this.weights), s2), this.weights)
    return run(p.dec2, concat(h, s1), this.weights)
  }
}

const cache = new Map<string, Promise<Model>>()

async function get(url: string): Promise<Response> {
  const r = await fetch(url)
  if (!r.ok) throw new Error(`${url}: ${r.status}`)
  return r
}

export function loadModel(name: string): Promise<Model> {
  let model = cache.get(name)
  if (!model) {
    model = Promise.all([
      get(`models/${name}.json`).then((r) => r.json()),
      get(`models/${name}.bin`).then((r) => r.arrayBuffer()),
    ]).then(([parts, bytes]) => new Model(parts, fromHalf(bytes)))
    // Forget a failed load, so that the next try can work.
    model.catch(() => cache.delete(name))
    cache.set(name, model)
  }
  return model
}
