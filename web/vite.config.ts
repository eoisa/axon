import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
export default defineConfig({
  plugins: [react()],
  build: { outDir: '../axon/static', emptyOutDir: true },
  server: {
    host: '127.0.0.1',
    proxy: {
      '/api': 'http://127.0.0.1:8790',
      '/layers.html': 'http://127.0.0.1:8790',
      '/trace.html': 'http://127.0.0.1:8790',
    },
  },
})
