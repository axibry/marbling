import { defineConfig } from 'vitest/config';

export default defineConfig({
  test: {
    environment: 'node',
    include: ['src/tests/integration/**/*.integration.test.ts'],
    testTimeout: 60000,
    hookTimeout: 45000,
  },
});
