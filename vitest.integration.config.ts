import { defineConfig } from 'vitest/config';

export default defineConfig({
  test: {
    environment: 'node',
    include: ['src/tests/integration/**/*.integration.test.ts'],
    fileParallelism: false,
    testTimeout: 180000,
    hookTimeout: 45000,
  },
});
