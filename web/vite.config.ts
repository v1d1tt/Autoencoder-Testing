import { defineConfig } from 'vitest/config'

export default defineConfig({
  base: './', // works at a domain root and in a subfolder
  test: { include: ['tests/**/*.test.ts'] },
})
