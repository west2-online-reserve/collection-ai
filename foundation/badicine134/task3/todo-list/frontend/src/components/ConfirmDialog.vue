<script setup>
import { computed, ref } from 'vue'
import { useModalDialog } from '../composables/useModalDialog'

const props = defineProps({
  open: { type: Boolean, default: false },
  title: { type: String, default: '' },
  message: { type: String, default: '' },
  confirmLabel: { type: String, default: '确认' },
  cancelLabel: { type: String, default: '取消' },
  danger: { type: Boolean, default: false },
  busy: { type: Boolean, default: false },
})

const emit = defineEmits(['confirm', 'cancel'])

const dialogEl = ref(null)
useModalDialog(
  computed(() => props.open),
  dialogEl,
)

function requestCancel() {
  if (props.busy) return
  emit('cancel')
}

function handleBackdropClick(event) {
  if (event.target === dialogEl.value) requestCancel()
}
</script>

<template>
  <dialog
    ref="dialogEl"
    class="modal"
    aria-labelledby="confirm-dialog-title"
    @cancel.prevent="requestCancel"
    @click="handleBackdropClick"
  >
    <div class="modal-card">
      <div class="modal-head">
        <div class="modal-icon" :class="{ danger }" aria-hidden="true">
          <svg v-if="danger" width="21" height="21" viewBox="0 0 24 24" fill="none">
            <path
              d="M4 7h16M9.5 7V4.8h5V7M6.6 7l.8 12.1a1.4 1.4 0 0 0 1.4 1.3h6.4a1.4 1.4 0 0 0 1.4-1.3L18.4 7M10 11v5.6M14 11v5.6"
              stroke="currentColor"
              stroke-width="1.7"
              stroke-linecap="round"
              stroke-linejoin="round"
            />
          </svg>
          <svg v-else width="21" height="21" viewBox="0 0 24 24" fill="none">
            <path
              d="M12 3.8l8.3 14.4a1.4 1.4 0 0 1-1.2 2H4.9a1.4 1.4 0 0 1-1.2-2L12 3.8zM12 9.5v4.3M12 17h.01"
              stroke="currentColor"
              stroke-width="1.8"
              stroke-linecap="round"
              stroke-linejoin="round"
            />
          </svg>
        </div>
        <div class="modal-copy">
          <h2 id="confirm-dialog-title">{{ title }}</h2>
          <p class="message">{{ message }}</p>
        </div>
      </div>

      <footer class="modal-actions">
        <button type="button" class="btn btn-secondary" :disabled="busy" @click="requestCancel">
          {{ cancelLabel }}
        </button>
        <button
          type="button"
          class="btn"
          :class="danger ? 'btn-danger' : 'btn-primary'"
          :disabled="busy"
          @click="emit('confirm')"
        >
          <span v-if="busy" class="spinner" aria-hidden="true"></span>
          <span>{{ busy ? '处理中…' : confirmLabel }}</span>
        </button>
      </footer>
    </div>
  </dialog>
</template>

<style scoped>
.modal {
  width: min(450px, calc(100vw - 32px));
  max-width: none;
  margin: auto;
  padding: 0;
  border: 0;
  border-radius: 22px;
  background: transparent;
  color: var(--ink);
  overflow: visible;
}

.modal::backdrop {
  background: rgba(18, 28, 23, 0.48);
  backdrop-filter: blur(3px);
}

.modal-card {
  max-height: calc(100dvh - 32px);
  padding: 24px;
  overflow-y: auto;
  border: 1px solid rgba(226, 218, 205, 0.95);
  border-radius: 22px;
  background: var(--surface);
  box-shadow: var(--shadow-lg);
  animation: modal-in 180ms ease-out;
}

.modal-head {
  display: flex;
  align-items: flex-start;
  gap: 14px;
}

.modal-icon {
  display: grid;
  flex: 0 0 auto;
  place-items: center;
  width: 42px;
  height: 42px;
  border-radius: 13px;
  background: var(--accent-soft);
  color: var(--accent-ink);
}

.modal-icon.danger {
  background: var(--danger-soft);
  color: var(--danger);
}

.modal-copy {
  min-width: 0;
  padding-top: 1px;
}

h2 {
  color: var(--ink);
  font-size: 19px;
  font-weight: 760;
  line-height: 1.4;
  letter-spacing: -0.015em;
}

.message {
  margin-top: 6px;
  color: var(--muted);
  font-size: 13.5px;
  line-height: 1.68;
  overflow-wrap: anywhere;
}

.modal-actions {
  display: flex;
  flex-wrap: wrap;
  justify-content: flex-end;
  gap: 8px;
  margin-top: 22px;
}

@keyframes modal-in {
  from {
    opacity: 0;
    transform: translateY(8px) scale(0.985);
  }
  to {
    opacity: 1;
    transform: translateY(0) scale(1);
  }
}

@media (max-width: 480px) {
  .modal-card {
    padding: 20px;
  }

  .modal-actions .btn {
    flex: 1 1 130px;
  }
}
</style>
