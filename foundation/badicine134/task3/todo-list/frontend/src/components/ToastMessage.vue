<script setup>
defineProps({
  toast: { type: Object, default: null },
})

defineEmits(['dismiss'])
</script>

<template>
  <Transition name="toast">
    <div
      v-if="toast"
      :key="toast.id"
      class="toast"
      :class="`toast-${toast.type || 'success'}`"
      :role="toast.type === 'error' ? 'alert' : 'status'"
      aria-live="polite"
    >
      <span class="toast-icon" aria-hidden="true">
        <svg v-if="toast.type === 'error'" width="18" height="18" viewBox="0 0 24 24" fill="none">
          <circle cx="12" cy="12" r="9" stroke="currentColor" stroke-width="1.8" />
          <path
            d="M12 7.5v5.2M12 16.3h.01"
            stroke="currentColor"
            stroke-width="2"
            stroke-linecap="round"
          />
        </svg>
        <svg v-else-if="toast.type === 'info'" width="18" height="18" viewBox="0 0 24 24" fill="none">
          <circle cx="12" cy="12" r="9" stroke="currentColor" stroke-width="1.8" />
          <path
            d="M12 11v5.2M12 7.7h.01"
            stroke="currentColor"
            stroke-width="2"
            stroke-linecap="round"
          />
        </svg>
        <svg v-else width="18" height="18" viewBox="0 0 24 24" fill="none">
          <circle cx="12" cy="12" r="9" stroke="currentColor" stroke-width="1.8" />
          <path
            d="M8 12.3l2.8 2.7L16 9.2"
            stroke="currentColor"
            stroke-width="2"
            stroke-linecap="round"
            stroke-linejoin="round"
          />
        </svg>
      </span>

      <p class="toast-message">{{ toast.message }}</p>

      <button type="button" class="toast-close" aria-label="关闭提示" @click="$emit('dismiss')">
        <svg width="15" height="15" viewBox="0 0 24 24" fill="none" aria-hidden="true">
          <path
            d="M6.5 6.5l11 11M17.5 6.5l-11 11"
            stroke="currentColor"
            stroke-width="1.9"
            stroke-linecap="round"
          />
        </svg>
      </button>
    </div>
  </Transition>
</template>

<style scoped>
.toast {
  position: fixed;
  right: 24px;
  bottom: 24px;
  z-index: 90;
  display: flex;
  align-items: flex-start;
  gap: 10px;
  width: max-content;
  max-width: min(410px, calc(100vw - 32px));
  padding: 13px 12px 13px 14px;
  border: 1px solid rgba(255, 255, 255, 0.09);
  border-radius: 15px;
  background: #1e332a;
  color: #fbf8f0;
  box-shadow: 0 22px 45px -18px rgba(15, 29, 22, 0.65);
}

.toast-error {
  background: #43251e;
}

.toast-info {
  background: #343026;
}

.toast-icon {
  flex: 0 0 auto;
  margin-top: 1px;
  color: #8fd0b2;
}

.toast-error .toast-icon {
  color: #ffb19f;
}

.toast-info .toast-icon {
  color: #f2d392;
}

.toast-message {
  min-width: 0;
  font-size: 13.5px;
  font-weight: 500;
  line-height: 1.55;
  overflow-wrap: anywhere;
}

.toast-close {
  display: grid;
  flex: 0 0 auto;
  place-items: center;
  width: 26px;
  height: 26px;
  margin: -2px -2px 0 0;
  padding: 0;
  border: 0;
  border-radius: 8px;
  background: transparent;
  color: rgba(251, 248, 240, 0.68);
  transition:
    background-color 150ms ease,
    color 150ms ease;
}

.toast-close:hover {
  background: rgba(255, 255, 255, 0.1);
  color: #ffffff;
}

.toast-enter-active,
.toast-leave-active {
  transition:
    opacity 180ms ease,
    transform 220ms ease;
}

.toast-enter-from,
.toast-leave-to {
  opacity: 0;
  transform: translateY(12px);
}

@media (max-width: 560px) {
  .toast {
    right: 16px;
    bottom: 16px;
    left: 16px;
    width: auto;
    max-width: none;
  }
}
</style>
