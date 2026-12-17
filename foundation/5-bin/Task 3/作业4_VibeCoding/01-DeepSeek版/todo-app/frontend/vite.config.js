import { defineConfig } from 'vite';
import vue from '@vitejs/plugin-vue';

// 开发与预览服务器统一把 API 请求代理到后端；可用 VITE_API_PROXY_TARGET 覆盖。
// 生产构建由 FastAPI 在 `/` 直接托管 frontend/dist，因此 base 固定为 `/`。
const apiProxyTarget = process.env.VITE_API_PROXY_TARGET || 'http://127.0.0.1:8000';
const proxy = {
  '/todos': { target: apiProxyTarget, changeOrigin: true },
  '/health': { target: apiProxyTarget, changeOrigin: true },
};

export default defineConfig({
  base: '/',
  plugins: [vue()],
  server: {
    proxy,
  },
  preview: {
    proxy,
  },
  build: {
    outDir: 'dist',
    assetsDir: 'assets',
    emptyOutDir: true,
  },
});
