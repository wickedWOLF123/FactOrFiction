import tailwindcss from '@tailwindcss/vite'
import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// https://vite.dev/config/
export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    port: 5173,
    // Real mode (VITE_USE_MOCK=false) talks to the Python API on port 8000.
    proxy: { '/api': 'http://localhost:8000' },
  },
})
