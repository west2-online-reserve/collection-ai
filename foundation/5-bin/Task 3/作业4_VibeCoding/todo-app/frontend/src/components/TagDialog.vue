<script setup>
import { computed, nextTick, ref, watch } from 'vue';
import {
  Check,
  CircleAlert,
  Eraser,
  LoaderCircle,
  Plus,
  Sparkles,
  Tag,
  X,
} from 'lucide-vue-next';
import BaseModal from './BaseModal.vue';
import { PRESET_TAGS, tagCssVars } from '../utils/tagTheme.js';

const props = defineProps({
  open: { type: Boolean, default: false },
  todo: { type: Object, default: null },
  saving: { type: Boolean, default: false },
  error: { type: String, default: '' },
});

const emit = defineEmits(['save', 'clear', 'close', 'dirty']);

const TAG_MAX = 30;

const selectedPreset = ref(null);
const customTag = ref('');
const localError = ref('');
const customInput = ref(null);
/** 输入法组合态：compositionstart → true，compositionend → false；用于拦截候选词确认的 Enter */
let composing = false;

const tagLength = computed(() => customTag.value.trim().length);
const displayError = computed(() => localError.value || props.error || '');
const currentTagLabel = computed(() => {
  const tag = props.todo?.tag;
  return tag ? `「${tag}」` : '无标签';
});

function initFromTodo() {
  const tag = props.todo?.tag || '';
  localError.value = '';
  customTag.value = '';
  composing = false;
  if (tag && PRESET_TAGS.includes(tag)) {
    selectedPreset.value = tag;
  } else {
    selectedPreset.value = null;
    customTag.value = tag;
  }
}

watch(
  () => [props.open, props.todo?.id],
  ([open]) => {
    if (open) initFromTodo();
  },
);

function choosePreset(tag) {
  if (props.saving) return;
  selectedPreset.value = tag;
  customTag.value = '';
  localError.value = '';
  emit('dirty');
}

function onCustomInput(event) {
  customTag.value = event.target.value;
  selectedPreset.value = null;
  localError.value = '';
  emit('dirty');
}

function onCustomCompositionStart() {
  composing = true;
}

function onCustomCompositionEnd() {
  composing = false;
}

/**
 * 自定义标签输入框的 Enter：
 *  - 输入法组合中（isComposing / keyCode 229 / 已收到 compositionstart）直接 return：
 *    不 preventDefault、不提交，把 Enter 留给输入法确认候选词；
 *  - 普通 Enter 才阻止默认行为并保存标签（与点击「保存标签」一致）。
 */
function onCustomKeydown(event) {
  if (event.key !== 'Enter') return;
  if (event.isComposing || event.keyCode === 229 || composing) return;
  event.preventDefault();
  submit();
}

function requestClose() {
  if (props.saving) return;
  emit('close');
}

function requestClear() {
  if (props.saving) return;
  localError.value = '';
  emit('clear');
}

async function submit() {
  if (props.saving) return;
  const custom = customTag.value.trim();
  let nextTag = null;

  if (custom) {
    if (custom.length > TAG_MAX) {
      localError.value = `自定义标签不能超过 ${TAG_MAX} 个字符（当前 ${custom.length} 个）。`;
      await nextTick();
      customInput.value?.focus();
      return;
    }
    nextTag = custom;
  } else if (selectedPreset.value) {
    nextTag = selectedPreset.value;
  } else {
    localError.value = '请选择预设标签，或输入自定义标签；如需移除标签请点「清除标签」。';
    await nextTick();
    customInput.value?.focus();
    return;
  }

  localError.value = '';
  emit('save', nextTag);
}
</script>

<template>
  <BaseModal
    :open="open"
    :busy="saving"
    test-id="tag-dialog"
    labelled-by="tag-dialog-title"
    described-by="tag-dialog-desc"
    fallback-selector="#list-panel"
    @close="requestClose"
  >
    <div class="tag-dialog">
      <header class="dialog-head">
        <div class="dialog-head__text">
          <p class="eyebrow">
            <span class="eyebrow__line" aria-hidden="true"></span>
            EDIT TAG
          </p>
          <h2 id="tag-dialog-title" class="dialog-title">编辑标签</h2>
        </div>
        <button
          type="button"
          class="icon-btn dialog-close"
          data-testid="tag-dialog-close"
          aria-label="关闭标签弹窗"
          title="关闭"
          :disabled="saving"
          @click="requestClose"
        >
          <X :size="18" aria-hidden="true" />
        </button>
      </header>

      <p id="tag-dialog-desc" class="dialog-desc">
        为「<strong class="dialog-desc__title">{{ todo?.title || '' }}</strong>」选择或输入一个标签。
      </p>
      <p class="tag-dialog__current">
        <Tag :size="12" aria-hidden="true" />
        当前标签：<span class="tag-dialog__current-value">{{ currentTagLabel }}</span>
      </p>

      <div class="tag-dialog__section">
        <div class="field-label" id="tag-preset-label">
          <Sparkles :size="12" aria-hidden="true" />
          快捷标签
        </div>
        <div class="preset-grid" role="group" aria-labelledby="tag-preset-label">
          <button
            v-for="tag in PRESET_TAGS"
            :key="tag"
            type="button"
            class="preset-option"
            :class="{ 'is-selected': selectedPreset === tag }"
            :style="tagCssVars(tag)"
            :data-testid="`tag-option-${tag}`"
            :data-tag="tag"
            :aria-pressed="selectedPreset === tag"
            :data-autofocus="selectedPreset === tag ? '' : undefined"
            :disabled="saving"
            @click="choosePreset(tag)"
          >
            <span class="preset-option__dot" aria-hidden="true"></span>
            <span class="preset-option__name">{{ tag }}</span>
            <Check
              v-if="selectedPreset === tag"
              class="preset-option__check"
              :size="14"
              :stroke-width="2.6"
              aria-hidden="true"
            />
          </button>
        </div>
      </div>

      <div class="tag-dialog__section">
        <label class="field-label" for="tag-custom-input">
          <Plus :size="12" aria-hidden="true" />
          自定义标签
        </label>
        <div class="custom-field" :class="{ 'is-invalid': !!displayError }">
          <input
            id="tag-custom-input"
            ref="customInput"
            :value="customTag"
            class="custom-field__input"
            data-testid="tag-custom-input"
            type="text"
            name="customTag"
            placeholder="输入自定义标签，最多 30 字（如：旅行、阅读）"
            autocomplete="off"
            enterkeyhint="done"
            :aria-invalid="displayError ? 'true' : undefined"
            :aria-describedby="displayError ? 'tag-error' : undefined"
            :data-autofocus="!selectedPreset ? '' : undefined"
            :disabled="saving"
            @input="onCustomInput"
            @compositionstart="onCustomCompositionStart"
            @compositionend="onCustomCompositionEnd"
            @keydown="onCustomKeydown"
          />
          <span class="custom-field__count" :class="{ 'is-over': tagLength > TAG_MAX }" aria-hidden="true">
            {{ tagLength }}/{{ TAG_MAX }}
          </span>
        </div>
        <p class="field-hint">输入自定义内容后，上面的快捷标签会自动取消选中。</p>
      </div>

      <p v-if="displayError" id="tag-error" class="dialog-error" role="alert" data-testid="tag-error">
        <CircleAlert :size="15" aria-hidden="true" />
        <span>{{ displayError }}</span>
      </p>

      <footer class="dialog-actions">
        <button
          type="button"
          class="btn btn--ghost-danger dialog-actions__clear"
          data-testid="tag-clear"
          :disabled="saving"
          @click="requestClear"
        >
          <Eraser :size="14" aria-hidden="true" />
          清除标签
        </button>
        <div class="dialog-actions__right">
          <button
            type="button"
            class="btn btn--ghost"
            data-testid="tag-cancel"
            :disabled="saving"
            @click="requestClose"
          >
            取消
          </button>
          <button
            type="button"
            class="btn btn--primary"
            data-testid="tag-save"
            :disabled="saving"
            :aria-busy="saving ? 'true' : 'false'"
            :data-loading="saving ? 'true' : 'false'"
            @click="submit"
          >
            <LoaderCircle v-if="saving" class="spin" :size="15" aria-hidden="true" />
            <Check v-else :size="15" aria-hidden="true" />
            {{ saving ? '保存中…' : '保存标签' }}
          </button>
        </div>
      </footer>
    </div>
  </BaseModal>
</template>

<style scoped>
.tag-dialog {
  padding: 24px 26px 22px;
}

.dialog-head {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 14px;
}

.dialog-head__text {
  min-width: 0;
}

.eyebrow {
  margin-bottom: 7px;
}

.dialog-title {
  margin: 0;
  font-family: var(--font-serif);
  font-size: 25px;
  font-weight: 700;
  line-height: 1.25;
  letter-spacing: 0.06em;
  color: var(--forest);
}

.dialog-desc {
  margin: 12px 0 0;
  font-size: 13px;
  line-height: 1.8;
  letter-spacing: 0.02em;
  color: var(--ink-soft);
  overflow-wrap: anywhere;
}

.dialog-desc__title {
  color: var(--ink);
  font-weight: 700;
}

.tag-dialog__current {
  display: inline-flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 5px;
  margin: 10px 0 0;
  padding: 4px 10px;
  border-radius: 999px;
  background: rgba(23, 63, 52, 0.055);
  font-size: 11.5px;
  line-height: 1.6;
  color: var(--ink-mute);
}

.tag-dialog__current svg {
  color: var(--clay);
}

.tag-dialog__current-value {
  color: var(--forest);
  font-weight: 700;
}

.tag-dialog__section {
  margin-top: 18px;
}

.field-label {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  margin-bottom: 9px;
  font-size: 12px;
  font-weight: 700;
  letter-spacing: 0.08em;
  color: var(--ink-soft);
}

.field-label svg {
  color: var(--clay);
}

.preset-grid {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 8px;
}

.preset-option {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 6px;
  min-height: 42px;
  padding: 8px 8px;
  border-radius: 12px;
  border: 1px solid var(--line);
  background: rgba(255, 253, 248, 0.8);
  color: var(--ink-soft);
  font-size: 13px;
  font-weight: 600;
  letter-spacing: 0.03em;
  transition:
    background-color 0.18s ease,
    border-color 0.18s ease,
    color 0.18s ease,
    transform 0.18s ease,
    box-shadow 0.18s ease;
}

.preset-option__dot {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  flex: none;
  background: var(--tag-dot, #cfc3ab);
}

.preset-option__name {
  min-width: 0;
  overflow-wrap: anywhere;
}

.preset-option__check {
  flex: none;
}

.preset-option:hover:not(:disabled):not(.is-selected) {
  background: var(--tag-bg, #f7f1e5);
  border-color: var(--tag-border, var(--line-strong));
  color: var(--tag-ink, var(--ink));
  transform: translateY(-1px);
}

.preset-option.is-selected {
  background: var(--tag-bg, #eef2e7);
  border-color: var(--tag-dot, var(--forest));
  color: var(--tag-ink, var(--ink));
  font-weight: 700;
  box-shadow:
    0 0 0 1px var(--tag-dot, var(--forest)) inset,
    0 10px 18px -14px rgba(58, 44, 22, 0.45);
}

.preset-option:disabled {
  opacity: 0.55;
}

.custom-field {
  display: flex;
  align-items: center;
  gap: 8px;
  height: 46px;
  padding: 0 12px 0 14px;
  border-radius: 12px;
  border: 1px solid var(--line-strong);
  background: var(--card-raised);
  transition: border-color 0.18s ease, box-shadow 0.18s ease;
}

.custom-field:focus-within {
  border-color: var(--clay);
  box-shadow: 0 0 0 3px rgba(196, 98, 58, 0.16);
}

.custom-field.is-invalid {
  border-color: var(--danger);
}

.custom-field__input {
  flex: 1;
  min-width: 0;
  height: 100%;
  border: none;
  background: transparent;
  color: var(--ink);
  font-size: 14px;
  outline: none;
}

.custom-field__input::placeholder {
  color: #9a9a8e;
}

.custom-field__count {
  flex: none;
  font-size: 11px;
  font-variant-numeric: tabular-nums;
  color: var(--ink-mute);
}

.custom-field__count.is-over {
  color: var(--danger);
  font-weight: 700;
}

.field-hint {
  margin: 7px 0 0;
  font-size: 11px;
  line-height: 1.6;
  color: var(--ink-mute);
  letter-spacing: 0.01em;
}

.dialog-error {
  display: flex;
  align-items: flex-start;
  gap: 6px;
  margin: 14px 0 0;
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

.dialog-actions {
  display: flex;
  align-items: center;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 10px;
  margin-top: 22px;
  padding-top: 16px;
  border-top: 1px dashed var(--line);
}

.dialog-actions__right {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  margin-left: auto;
}

.dialog-actions__clear {
  border-color: #ecd3c8;
}

@media (max-width: 520px) {
  .tag-dialog {
    padding: 20px 16px 16px;
  }

  .dialog-title {
    font-size: 22px;
  }

  .preset-grid {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }

  .dialog-actions {
    flex-direction: column-reverse;
    align-items: stretch;
  }

  .dialog-actions__right {
    display: grid;
    grid-template-columns: 1fr 1fr;
    margin-left: 0;
  }

  .dialog-actions__right .btn {
    width: 100%;
    min-height: 44px;
  }

  .dialog-actions__clear {
    justify-content: center;
    min-height: 42px;
  }
}
</style>
