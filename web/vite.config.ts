import { defineConfig } from 'vitest/config'

export default defineConfig({
  base: './', // the page lives in a subfolder on GitHub Pages
  test: { include: ['tests/**/*.test.ts'] },
})
