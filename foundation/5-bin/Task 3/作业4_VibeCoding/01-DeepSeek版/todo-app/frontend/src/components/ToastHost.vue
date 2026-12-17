<script setup>
import { CircleAlert, CircleCheck, Info, X } from 'lucide-vue-next';

defineProps({
  toast: { type: Object, default: null },
});

const emit = defineEmits(['dismiss']);
</script>

<template>
  <Teleport to="body">
    <div class="toast-region" aria-live="polite" aria-atomic="true" data-testid="toast-region">
      <Transition name="toast">
        <!-- 不绑定 key：替换提示时复用同一个 DOM 节点，保证 `[data-testid="toast"]` 始终最多一个 -->
        <div
          v-if="toast"
          class="toast"
          :class="`toast--${toast.type || 'success'}`"
          :data-testid="'toast'"
          :data-type="toast.type || 'success'"
          :role="toast.type === 'error' ? 'alert' : 'status'"
        >
          <span class="toast__icon" aria-hidden="true">
            <CircleAlert v-if="toast.type === 'error'" :size="18" />
            <Info v-else-if="toast.type === 'info'" :size="18" />
            <CircleCheck v-else :size="18" />
          </span>
          <p class="toast__message">{{ toast.message }}</p>
          <button
            type="button"
            class="toast__close"
            data-testid="toast-close"
            aria-label="关闭提示"
            title="关闭提示"
            @click="emit('dismiss')"
          >
            <X :size="15" aria-hidden="true" />
          </button>
        </div>
      </Transition>
    </div>
  </Teleport>
</template>

<style scoped>
.toast-region {
  position: fixed;
  left: 50%;
  bottom: 28px;
  transform: translateX(-50%);
  z-index: 1200;
  display: flex;
  justify-content: center;
  width: min(calc(100vw - 32px), 560px);
  pointer-events: none;
}

.toast {
  pointer-events: auto;
  display: flex;
  align-items: flex-start;
  gap: 10px;
  max-width: 100%;
  padding: 11px 12px 11px 13px;
  border-radius: 16px;
  background: rgba(21, 51, 41, 0.97);
  color: #fbf7ec;
  border: 1px solid rgba(247, 241, 226, 0.14);
  box-shadow:
    0 1px 0 rgba(255, 255, 255, 0.12) inset,
    0 22px 46px -18px rgba(8, 26, 20, 0.65),
    0 3px 10px rgba(8, 26, 20, 0.18);
  backdrop-filter: blur(10px);
}

.toast--error {
  background: rgba(118, 43, 30, 0.98);
  border-color: rgba(255, 226, 214, 0.22);
}

.toast--info {
  background: rgba(38, 59, 52, 0.97);
}

.toast__icon {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 26px;
  height: 26px;
  flex: none;
  border-radius: 9px;
  background: rgba(247, 241, 226, 0.12);
  color: #f4c9a2;
}

.toast--success .toast__icon {
  color: #b9d9b0;
}

.toast--error .toast__icon {
  color: #ffd3c2;
  background: rgba(255, 240, 232, 0.14);
}

.toast__message {
  flex: 1;
  min-width: 0;
  margin: 2px 0 0;
  font-size: 13.5px;
  font-weight: 500;
  line-height: 1.65;
  letter-spacing: 0.02em;
  overflow-wrap: anywhere;
}

.toast__close {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 26px;
  height: 26px;
  flex: none;
  border: none;
  border-radius: 50%;
  background: transparent;
  color: rgba(247, 241, 226, 0.62);
  transition: background-color 0.16s ease, color 0.16s ease;
}

.toast__close:hover {
  background: rgba(247, 241, 226, 0.14);
  color: #fbf7ec;
}

.toast__close:focus-visible {
  outline-color: #f6c99f;
}

@media (max-width: 640px) {
  .toast-region {
    bottom: 16px;
    width: calc(100vw - 24px);
  }

  .toast {
    padding: 10px 10px 10px 11px;
    border-radius: 14px;
  }

  .toast__message {
    font-size: 13px;
  }
}
</style>
