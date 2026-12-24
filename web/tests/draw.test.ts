import { expect, test } from 'vitest'
import { inkBox } from '../src/draw'

const pad = (inside: (x: number, y: number) => boolean) => (i: number) => (inside(i % 100, Math.floor(i / 100)) ? 255 : 0)

test('the box is square and centred on the ink', () => {
  // Ink fills x 10 to 19 and y 40 to 79: a tall stroke of 10 by 40.
  expect(inkBox(pad((x, y) => x >= 10 && x < 20 && y >= 40 && y < 80), 100)).toEqual({ x: -5, y: 40, size: 40 })
})

test('an empty pad has no box, and a dot does not fill the picture', () => {
  expect(inkBox(() => 0, 100)).toBeNull()
  expect(inkBox(pad((x, y) => x === 50 && y === 50), 100)!.size).toBeCloseTo(100 / 6)
})
