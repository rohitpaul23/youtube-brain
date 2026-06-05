import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      '/index': 'http://localhost:8000',
      '/query': 'http://localhost:8000',
      '/channels': 'http://localhost:8000',
      '/health': 'http://localhost:8000',
      '/logs': 'http://localhost:8000',
    }
  }
})
