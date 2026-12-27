<script setup>
import { computed, ref, watch } from 'vue'
import { useModalDialog } from '../composables/useModalDialog'

const props = defineProps({
  open: { type: Boolean, default: false },
  todo: { type: Object, default: null },
  suggestions: { type: Array, default: () => [] },
  busy: { type: Boolean, default: false },
})

const emit = defineEmits(['save', 'cancel'])

const TAG_TONES = {
  学习: 'tag-study',
  生活: 'tag-life',
  紧急: 'tag-urgent',
}

const dialogEl = ref(null)
const draft = ref('')
const error = ref('')

useModalDialog(
  computed(() => props.open),
  dialogEl,
)

watch(
  [() => props.open, () => props.todo?.id],
  ([open]) => {
    if (!open) return
    draft.value = props.todo?.tag || ''
    error.value = ''
  },
  { immediate: true },
)

const trimmedDraft = computed(() => draft.value.trim())
const previewClass = computed(() => TAG_TONES[trimmedDraft.value] || 'tag-custom')

function choose(value) {
  draft.value = value
  error.value = ''
}

function submit() {
  if (props.busy) return
  const value = trimmedDraft.value
  if (!value) {
    error.value = '请输入标签；如果要移除已有标签，请点击“清除标签”。'
    return
  }
  if (value.length > 20) {
    error.value = '标签不能超过 20 个字符'
    return
  }
  emit('save', value)
}

function requestClear() {
  if (props.busy || !props.todo?.tag) return
  emit('save', null)
}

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
    class="modal tag-modal"
    aria-labelledby="tag-dialog-title"
    @cancel.prevent="requestCancel"
    @click="handleBackdropClick"
  >
    <form class="modal-card" novalidate @submit.prevent="submit">
      <button
        type="button"
        class="close-button"
        :disabled="busy"
        aria-label="关闭标签设置"
        @click="requestCancel"
      >
        <svg width="17" height="17" viewBox="0 0 24 24" fill="none" aria-hidden="true">
          <path
            d="M6 6l12 12M18 6L6 18"
            stroke="currentColor"
            stroke-width="1.9"
            stroke-linecap="round"
          />
        </svg>
      </button>

      <header class="modal-head">
        <p class="eyebrow">ORGANIZE</p>
        <h2 id="tag-dialog-title">设置标签</h2>
        <p class="subtitle">
          为“<strong>{{ todo?.title }}</strong>”选择一个标签，或输入自己的分类。
        </p>
      </header>

      <fieldset class="tag-options">
        <legend>常用标签</legend>
        <div class="option-list">
          <button
            v-for="item in suggestions"
            :key="item"
            type="button"
            class="tag-option"
            :class="{ active: trimmedDraft === item }"
            :aria-pressed="trimmedDraft === item"
            :disabled="busy"
            @click="choose(item)"
          >
            {{ item }}
          </button>
        </div>
      </fieldset>

      <div class="field">
        <label for="tag-dialog-input">自定义标签</label>
        <input
          id="tag-dialog-input"
          v-model="draft"
          class="control"
          type="text"
          name="tag"
          maxlength="20"
          list="tag-dialog-options"
          placeholder="输入最多 20 个字符"
          autocomplete="off"
          autofocus
          :disabled="busy"
          :aria-invalid="Boolean(error)"
          :aria-describedby="error ? 'tag-dialog-error' : 'tag-dialog-hint'"
          @input="error = ''"
        />
        <datalist id="tag-dialog-options">
          <option v-for="item in suggestions" :key="item" :value="item"></option>
        </datalist>

        <p v-if="error" id="tag-dialog-error" class="field-error" role="alert">{{ error }}</p>
        <p v-else id="tag-dialog-hint" class="hint">点击上方标签可快速填入，也可以直接修改文字。</p>
      </div>

      <p v-if="trimmedDraft" class="preview">
        保存后显示为
        <span class="tag-badge" :class="previewClass">{{ trimmedDraft }}</span>
      </p>

      <footer class="modal-actions">
        <button
          type="button"
          class="btn btn-plain is-danger clear-button"
          :disabled="busy || !todo?.tag"
          @click="requestClear"
        >
          清除标签
        </button>
        <button type="button" class="btn btn-secondary" :disabled="busy" @click="requestCancel">
          取消
        </button>
        <button type="submit" class="btn btn-primary" :disabled="busy">
          <span v-if="busy" class="spinner" aria-hidden="true"></span>
          <span>{{ busy ? '保存中…' : '保存标签' }}</span>
        </button>
      </footer>
    </form>
  </dialog>
</template>

<style scoped>
.modal {
  width: min(490px, calc(100vw - 32px));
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
  position: relative;
  max-height: calc(100dvh - 32px);
  padding: 24px;
  overflow-y: auto;
  border: 1px solid rgba(226, 218, 205, 0.95);
  border-radius: 22px;
  background: var(--surface);
  box-shadow: var(--shadow-lg);
  animation: modal-in 180ms ease-out;
}

.close-button {
  position: absolute;
  top: 16px;
  right: 16px;
  display: grid;
  place-items: center;
  width: 32px;
  height: 32px;
  padding: 0;
  border: 0;
  border-radius: 50%;
  background: transparent;
  color: var(--muted);
  transition:
    background-color 150ms ease,
    color 150ms ease;
}

.close-button:hover:not(:disabled) {
  background: var(--surface-soft);
  color: var(--ink);
}

.modal-head {
  padding-right: 34px;
}

.eyebrow {
  margin-bottom: 5px;
  color: var(--accent);
  font-size: 10.5px;
  font-weight: 800;
  letter-spacing: 0.18em;
}

h2 {
  color: var(--ink);
  font-size: 22px;
  font-weight: 760;
  line-height: 1.3;
  letter-spacing: -0.02em;
}

.subtitle {
  margin-top: 6px;
  color: var(--muted);
  font-size: 13.5px;
  line-height: 1.65;
  overflow-wrap: anywhere;
}

.subtitle strong {
  color: var(--ink-soft);
  font-weight: 650;
}

.tag-options {
  min-width: 0;
  margin: 20px 0 0;
  padding: 0;
  border: 0;
}

.tag-options legend {
  margin-bottom: 8px;
  padding: 0;
  color: var(--ink-soft);
  font-size: 12.5px;
  font-weight: 700;
}

.option-list {
  display: flex;
  flex-wrap: wrap;
  gap: 7px;
}

.tag-option {
  padding: 6px 13px;
  border: 1px solid var(--line);
  border-radius: 999px;
  background: var(--surface-soft);
  color: var(--ink-soft);
  font-size: 13px;
  font-weight: 650;
  line-height: 1.4;
  transition:
    background-color 150ms ease,
    border-color 150ms ease,
    color 150ms ease,
    transform 120ms ease;
}

.tag-option:hover:not(:disabled) {
  border-color: #cfc4b2;
  background: #fffefb;
}

.tag-option.active {
  border-color: var(--accent);
  background: var(--accent);
  color: #fffdf8;
  box-shadow: 0 6px 14px -9px rgba(31, 76, 59, 0.8);
}

.field {
  display: flex;
  flex-direction: column;
  margin-top: 18px;
}

.field label {
  margin-bottom: 7px;
  color: var(--ink-soft);
  font-size: 12.5px;
  font-weight: 700;
}

.control {
  width: 100%;
  padding: 11px 13px;
  border: 1px solid var(--line);
  border-radius: 12px;
  outline: none;
  background: #fffefb;
  color: var(--ink);
  font-size: 14.5px;
  line-height: 1.5;
  transition:
    border-color 150ms ease,
    box-shadow 150ms ease;
}

.control::placeholder {
  color: var(--faint);
}

.control:hover {
  border-color: #d2c8b7;
}

.control:focus {
  border-color: var(--accent);
  background: #ffffff;
  box-shadow: 0 0 0 4px var(--focus);
}

.control[aria-invalid='true'] {
  border-color: var(--danger);
}

.control[aria-invalid='true']:focus {
  box-shadow: 0 0 0 4px rgba(180, 66, 47, 0.16);
}

.control:disabled {
  opacity: 0.65;
}

.hint,
.field-error {
  margin-top: 6px;
  font-size: 11.5px;
  line-height: 1.55;
}

.hint {
  color: var(--faint);
}

.field-error {
  color: var(--danger);
  font-weight: 550;
}

.preview {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 7px;
  margin-top: 14px;
  color: var(--muted);
  font-size: 12px;
}

.modal-actions {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
  margin-top: 20px;
  padding-top: 16px;
  border-top: 1px solid var(--line-soft);
}

.clear-button {
  margin-right: auto;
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

@media (max-width: 520px) {
  .modal-card {
    padding: 20px;
  }

  .close-button {
    top: 12px;
    right: 12px;
  }

  .modal-actions .btn {
    flex: 1 1 120px;
  }

  .clear-button {
    flex-basis: 100%;
    margin-right: 0;
  }
}
</style>
