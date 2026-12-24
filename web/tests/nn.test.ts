import { readFileSync } from 'node:fs'
import { expect, test } from 'vitest'
import { Model } from '../src/model'
import { fromHalf } from '../src/nn'

const file = (name: string) => readFileSync(new URL(`./fixtures/${name}`, import.meta.url))
const expected = JSON.parse(file('expected.json').toString())

function load(name: string) {
  const b = file(`${name}.bin`)
  return new Model(JSON.parse(file(`${name}.json`).toString()), fromHalf(new Uint8Array(b).buffer))
}

const worst = (a: ArrayLike<number>, b: number[]) => Math.max(...b.map((v, i) => Math.abs(v - a[i]!)))

test.each([['ann', 'ann'], ['cnn', 'cnn'], ['rescnn', 'rescnn'], ['skip', 'skip'], ['pca', 'pca-4']])(
  '%s gives the same answer as PyTorch',
  (key, name) => {
    const model = load(name)
    const code = model.encode(Float32Array.from(expected.x))
    const out = model.decode(code)
    expect(code.z.length).toBe(4)
    expect(out.length).toBe(784)
    // Weights are float16, so a small rounding error is normal.
    expect(worst(code.z, expected[key].z)).toBeLessThan(0.01)
    expect(worst(out, expected[key].y)).toBeLessThan(0.005)
  },
)

test('fromHalf reads normal, tiny and negative numbers', () => {
  expect([...fromHalf(new Uint16Array([0x3c00, 0xc000, 0x0001, 0x0000, 0x3555]).buffer)]).toEqual([
    1, -2, 2 ** -24, 0, Math.fround(0.333251953125),
  ])
})
