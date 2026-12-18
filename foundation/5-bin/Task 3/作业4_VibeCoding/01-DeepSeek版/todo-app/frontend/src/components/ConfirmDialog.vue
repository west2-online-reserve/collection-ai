<script setup>
import { computed } from 'vue';
import {
  AlertTriangle,
  CircleAlert,
  Eraser,
  LoaderCircle,
  Trash2,
  X,
} from 'lucide-vue-next';
import BaseModal from './BaseModal.vue';

const props = defineProps({
  open: { type: Boolean, default: false },
  title: { type: String, default: '' },
  subject: { type: String, default: '' },
  message: { type: String, default: '' },
  count: { type: Number, default: 0 },
  countUnit: { type: String, default: '项' },
  confirmLabel: { type: String, default: '确认' },
  tone: { type: String, default: 'danger' },
  icon: { type: String, default: 'trash' },
  loading: { type: Boolean, default: false },
  error: { type: String, default: '' },
});

const emit = defineEmits(['accept', 'cancel']);

const iconComp = computed(() => {
  if (props.icon === 'eraser') return Eraser;
  if (props.icon === 'alert') return AlertTriangle;
  return Trash2;
});

function cancel() {
  if (props.loading) return;
  emit('cancel');
}
</script>

<template>
  <BaseModal
    :open="open"
    :busy="loading"
    test-id="confirm-dialog"
    labelled-by="confirm-title"
    described-by="confirm-desc"
    fallback-selector="#list-panel"
    panel-class="modal-panel--confirm"
    @close="cancel"
  >
    <div class="confirm" :data-tone="tone">
      <div class="confirm__top">
        <span class="confirm__badge" :class="`confirm__badge--${tone}`" aria-hidden="true">
          <component :is="iconComp" :size="22" :stroke-width="1.9" />
        </span>
        <button
          type="button"
          class="icon-btn dialog-close"
          data-testid="confirm-close"
          aria-label="关闭确认弹窗"
          title="关闭"
          :disabled="loading"
          @click="cancel"
        >
          <X :size="18" aria-hidden="true" />
        </button>
      </div>

      <p class="eyebrow">
        <span class="eyebrow__line" aria-hidden="true"></span>
        PLEASE CONFIRM
      </p>
      <h2 id="confirm-title" class="confirm__title">{{ title }}</h2>

      <p v-if="subject" class="confirm__subject">
        <span class="confirm__subject-mark" aria-hidden="true">“</span>{{ subject }}<span class="confirm__subject-mark" aria-hidden="true">”</span>
      </p>

      <p id="confirm-desc" class="confirm__message">{{ message }}</p>

      <p class="confirm__count" data-testid="confirm-count">
        <span class="confirm__count-label">本次影响</span>
        <span class="confirm__count-value">共 <strong>{{ count }}</strong> {{ countUnit }}</span>
      </p>

      <p v-if="error" class="dialog-error" role="alert" data-testid="confirm-error">
        <CircleAlert :size="15" aria-hidden="true" />
        <span>{{ error }}</span>
      </p>

      <div class="confirm__actions">
        <button
          type="button"
          class="btn btn--ghost"
          data-testid="confirm-cancel"
          data-autofocus
          :disabled="loading"
          @click="cancel"
        >
          取消
        </button>
        <button
          type="button"
          class="btn"
          :class="tone === 'danger' ? 'btn--danger' : 'btn--primary'"
          data-testid="confirm-accept"
          :disabled="loading"
          :aria-busy="loading ? 'true' : 'false'"
          :data-loading="loading ? 'true' : 'false'"
          @click="emit('accept')"
        >
          <LoaderCircle v-if="loading" class="spin" :size="15" aria-hidden="true" />
          <component :is="iconComp" v-else :size="15" aria-hidden="true" />
          {{ loading ? '处理中…' : confirmLabel }}
        </button>
      </div>
    </div>
  </BaseModal>
</template>

<style scoped>
.confirm {
  padding: 22px 26px 22px;
}

.confirm__top {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  margin-bottom: 12px;
}

.confirm__badge {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 46px;
  height: 46px;
  border-radius: 15px;
  flex: none;
}

.confirm__badge--danger {
  background: var(--danger-soft);
  color: var(--danger);
  border: 1px solid #f0d4cb;
}

.confirm__badge--primary {
  background: #e8f0e2;
  color: var(--forest);
  border: 1px solid #d3e2cc;
}

.eyebrow {
  margin-bottom: 7px;
}

.confirm__title {
  margin: 0;
  font-family: var(--font-serif);
  font-size: 25px;
  font-weight: 700;
  line-height: 1.3;
  letter-spacing: 0.05em;
  color: var(--forest);
}

.confirm__subject {
  margin: 13px 0 0;
  padding: 10px 13px;
  border-left: 3px solid var(--clay);
  border-radius: 0 10px 10px 0;
  background: rgba(196, 98, 58, 0.07);
  font-family: var(--font-serif);
  font-size: 15px;
  font-weight: 600;
  line-height: 1.7;
  letter-spacing: 0.02em;
  color: var(--ink);
  overflow-wrap: anywhere;
}

.confirm__subject-mark {
  color: var(--clay);
  font-family: var(--font-latin);
  font-size: 18px;
  line-height: 0;
}

.confirm__message {
  margin: 13px 0 0;
  font-size: 13px;
  line-height: 1.85;
  letter-spacing: 0.02em;
  color: var(--ink-soft);
  overflow-wrap: anywhere;
}

.confirm__count {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 14px;
  margin: 15px 0 0;
  padding: 10px 13px;
  border-radius: 12px;
  background: rgba(30, 43, 36, 0.04);
  border: 1px dashed var(--line-strong);
}

.confirm__count-label {
  font-size: 11.5px;
  font-weight: 600;
  letter-spacing: 0.1em;
  color: var(--ink-mute);
}

.confirm__count-value {
  font-size: 13px;
  color: var(--ink-soft);
}

.confirm__count-value strong {
  font-family: var(--font-latin);
  font-size: 21px;
  font-weight: 700;
  color: var(--danger-dark);
  margin: 0 1px;
  font-variant-numeric: tabular-nums;
}

.dialog-error {
  display: flex;
  align-items: flex-start;
  gap: 6px;
  margin: 13px 0 0;
  padding: 9px 11px;
  border-radius: 10px;
  background: var(--danger-soft);
  border: 1px solid #efcdc4;
  color: var(--danger-dark);
  font-size: 12.5px;
  font-weight: 600;
  line-height: 1.6;
  overflow-wrap: anywhere;
}

.dialog-error svg {
  flex: none;
  margin-top: 2px;
}

.confirm__actions {
  display: flex;
  align-items: center;
  justify-content: flex-end;
  gap: 9px;
  margin-top: 20px;
  padding-top: 16px;
  border-top: 1px dashed var(--line);
}

.confirm__actions .btn {
  min-width: 96px;
  min-height: 42px;
}

@media (max-width: 520px) {
  .confirm {
    padding: 18px 16px 16px;
  }

  .confirm__title {
    font-size: 22px;
  }

  .confirm__actions {
    display: grid;
    grid-template-columns: 1fr 1fr;
  }

  .confirm__actions .btn {
    width: 100%;
    min-height: 46px;
  }
}
</style>
