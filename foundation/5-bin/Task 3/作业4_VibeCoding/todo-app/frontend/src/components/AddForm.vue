<script setup>
import { computed, nextTick, ref } from 'vue';
import { CircleAlert, LoaderCircle, Plus, Sparkles, Tag, X } from 'lucide-vue-next';
import { PRESET_TAGS, tagCssVars } from '../utils/tagTheme.js';

const props = defineProps({
  submitAdd: { type: Function, required: true },
});

const TITLE_MAX = 200;
const TAG_MAX = 30;

const title = ref('');
/** 当前将要提交的标签：'' 表示无标签，否则为预设或自定义标签 */
const selectedTag = ref('');
const customMode = ref(false);
const customTag = ref('');
const error = ref('');
const errorField = ref('');
const submitting = ref(false);

const titleInput = ref(null);
const customInput = ref(null);

const titleLength = computed(() => title.value.trim().length);
const tagLength = computed(() => customTag.value.trim().length);
const isNoneActive = computed(() => !customMode.value && selectedTag.value === '');
const isCustomActive = computed(() => customMode.value);

/**
 * 输入法组合态保护（标题输入框 & 自定义标签输入框共用）：
 *  - compositionstart → 组合中；compositionend → 结束并记录时间；
 *  - 组合中 / 刚结束（80ms 内残留的 Enter，Safari 等可能先 compositionend 再派发 Enter）的 Enter
 *    只阻止原生隐式提交、不添加事项，把按键留给输入法确认候选词；
 *  - 普通 Enter 则显式调用与「添加到清单」按钮相同的 submit()，避免原生隐式提交造成重复。
 */
const composing = ref(false);
let compositionEndedAt = -1;
const COMPOSITION_ENTER_GUARD_MS = 80;

function onCompositionStart() {
  composing.value = true;
}

function onCompositionEnd() {
  composing.value = false;
  compositionEndedAt = performance.now();
}

function onFieldBlur() {
  // 防止极端情况下（未触发 compositionend 就失焦）组合态一直为 true
  composing.value = false;
}

function onFieldKeydown(event) {
  if (event.key !== 'Enter') return;
  const now = performance.now();
  const imeEnter =
    Boolean(event.isComposing) ||
    event.keyCode === 229 ||
    composing.value ||
    (compositionEndedAt >= 0 && now - compositionEndedAt < COMPOSITION_ENTER_GUARD_MS);
  if (imeEnter) {
    // 必须阻止默认行为：否则原生 form 会在候选词确认时隐式提交。
    event.preventDefault();
    return;
  }
  event.preventDefault();
  submit();
}

function clearError() {
  if (error.value) error.value = '';
  if (errorField.value) errorField.value = '';
}

function onTitleInput(event) {
  title.value = event.target.value;
  clearError();
}

function selectNone() {
  if (submitting.value) return;
  customMode.value = false;
  customTag.value = '';
  selectedTag.value = '';
  clearError();
}

function selectPreset(tag) {
  if (submitting.value) return;
  customMode.value = false;
  customTag.value = '';
  selectedTag.value = tag;
  clearError();
}

async function openCustom() {
  if (submitting.value) return;
  customMode.value = true;
  clearError();
  selectedTag.value = customTag.value.trim();
  await nextTick();
  customInput.value?.focus();
}

function onCustomInput(event) {
  customTag.value = event.target.value;
  selectedTag.value = customTag.value.trim();
  if (errorField.value === 'tag') clearError();
  else if (error.value) error.value = '';
}

function closeCustom() {
  if (submitting.value) return;
  customMode.value = false;
  customTag.value = '';
  selectedTag.value = '';
  clearError();
}

/** 汇总当前表单里最需要提示的一个问题；返回 { message, field } 或 null。 */
function validate() {
  const cleanTitle = title.value.trim();
  if (!cleanTitle) {
    return { field: 'title', message: '待办内容不能为空，请先写下要做的事。' };
  }
  if (cleanTitle.length > TITLE_MAX) {
    return {
      field: 'title',
      message: `待办内容不能超过 ${TITLE_MAX} 个字符（当前 ${cleanTitle.length} 个）。`,
    };
  }
  if (customMode.value) {
    const cleanCustom = customTag.value.trim();
    if (!cleanCustom) {
      return {
        field: 'tag',
        message: '自定义标签不能为空；如不需要标签，请选择「无标签」。',
      };
    }
    if (cleanCustom.length > TAG_MAX) {
      return {
        field: 'tag',
        message: `自定义标签不能超过 ${TAG_MAX} 个字符（当前 ${cleanCustom.length} 个）。`,
      };
    }
  }
  return null;
}

function resetForm() {
  title.value = '';
  selectedTag.value = '';
  customMode.value = false;
  customTag.value = '';
  error.value = '';
  errorField.value = '';
}

async function submit() {
  if (submitting.value || composing.value) return;
  const problem = validate();
  if (problem) {
    error.value = problem.message;
    errorField.value = problem.field;
    await nextTick();
    if (problem.field === 'title') titleInput.value?.focus();
    else customInput.value?.focus();
    return;
  }

  const cleanTitle = title.value.trim();
  const cleanTag = customMode.value ? customTag.value.trim() : selectedTag.value.trim();
  submitting.value = true;
  error.value = '';
  errorField.value = '';
  try {
    const result = await props.submitAdd({ title: cleanTitle, tag: cleanTag || null });
    if (result && result.ok) {
      resetForm();
      await nextTick();
      titleInput.value?.focus();
    } else {
      error.value = result?.error || '添加失败，请稍后重试';
      errorField.value = 'title';
    }
  } catch (err) {
    error.value = err?.message || '添加失败，请稍后重试';
  } finally {
    submitting.value = false;
  }
}
</script>

<template>
  <form
    class="add-form"
    data-testid="add-form"
    novalidate
    aria-label="添加待办"
    @submit.prevent="submit"
  >
    <div class="add-form__head">
      <h2 class="add-form__title">
        <Sparkles :size="15" aria-hidden="true" />
        写下新事项
      </h2>
      <span class="add-form__hint">按 Enter 快速添加</span>
    </div>

    <div class="add-title-wrap">
      <label class="sr-only" for="add-title">待办标题</label>
      <input
        id="add-title"
        ref="titleInput"
        :value="title"
        class="add-title"
        :class="{ 'is-invalid': errorField === 'title' && !!error }"
        data-testid="add-title"
        type="text"
        name="title"
        placeholder="今天想完成什么？比如「整理本周读书笔记」"
        autocomplete="off"
        enterkeyhint="done"
        aria-required="true"
        :aria-invalid="errorField === 'title' && !!error ? 'true' : undefined"
        :aria-describedby="error ? 'add-error' : undefined"
        :disabled="submitting"
        @compositionstart="onCompositionStart"
        @compositionend="onCompositionEnd"
        @blur="onFieldBlur"
        @keydown="onFieldKeydown"
        @input="onTitleInput"
      />
      <span
        class="add-title__count"
        :class="{ 'is-over': titleLength > TITLE_MAX }"
        aria-hidden="true"
      >
        {{ titleLength }}/{{ TITLE_MAX }}
      </span>
    </div>

    <div class="add-tags" role="group" aria-label="选择标签">
      <span class="add-tags__label">
        <Tag :size="13" aria-hidden="true" />
        标签
      </span>
      <div class="add-tags__chips">
        <button
          type="button"
          class="tag-pick tag-pick--none"
          :class="{ 'is-active': isNoneActive }"
          data-testid="add-tag"
          data-tag=""
          :aria-pressed="isNoneActive"
          :disabled="submitting"
          @click="selectNone"
        >
          <span class="tag-pick__dot tag-pick__dot--none" aria-hidden="true"></span>
          无标签
        </button>
        <button
          v-for="tag in PRESET_TAGS"
          :key="tag"
          type="button"
          class="tag-pick"
          :class="{ 'is-active': !customMode && selectedTag === tag }"
          :style="tagCssVars(tag)"
          data-testid="add-tag"
          :data-tag="tag"
          :aria-pressed="!customMode && selectedTag === tag"
          :disabled="submitting"
          @click="selectPreset(tag)"
        >
          <span class="tag-pick__dot" aria-hidden="true"></span>
          {{ tag }}
        </button>
        <button
          type="button"
          class="tag-pick tag-pick--custom"
          :class="{ 'is-active': isCustomActive }"
          data-testid="add-tag-custom"
          :aria-pressed="isCustomActive"
          :aria-expanded="isCustomActive"
          aria-controls="add-custom-panel"
          :disabled="submitting"
          @click="openCustom"
        >
          <Plus :size="13" aria-hidden="true" />
          自定义
        </button>
      </div>
    </div>

    <Transition name="reveal">
      <div v-if="customMode" id="add-custom-panel" class="add-custom">
        <label class="sr-only" for="add-tag-input">自定义标签</label>
        <input
          id="add-tag-input"
          ref="customInput"
          :value="customTag"
          class="add-custom__input"
          :class="{ 'is-invalid': errorField === 'tag' && !!error }"
          data-testid="add-tag-input"
          type="text"
          name="customTag"
          placeholder="输入自定义标签，最多 30 字"
          autocomplete="off"
          :aria-invalid="errorField === 'tag' && !!error ? 'true' : undefined"
          :aria-describedby="error ? 'add-error' : undefined"
          :disabled="submitting"
          @compositionstart="onCompositionStart"
          @compositionend="onCompositionEnd"
          @blur="onFieldBlur"
          @keydown="onFieldKeydown"
          @input="onCustomInput"
        />
        <span
          class="add-custom__count"
          :class="{ 'is-over': tagLength > TAG_MAX }"
          aria-hidden="true"
        >
          {{ tagLength }}/{{ TAG_MAX }}
        </span>
        <button
          type="button"
          class="add-custom__close"
          aria-label="收起自定义标签输入"
          title="收起"
          :disabled="submitting"
          @click="closeCustom"
        >
          <X :size="14" aria-hidden="true" />
        </button>
      </div>
    </Transition>

    <div class="add-form__foot">
      <p v-if="error" id="add-error" class="add-error" role="alert" data-testid="add-error">
        <CircleAlert :size="15" aria-hidden="true" />
        <span>{{ error }}</span>
      </p>
      <p v-else class="add-form__tip">
        <span class="add-form__tip-mark" aria-hidden="true"></span>
        标签可留空，稍后也可以在事项卡片上修改
      </p>
      <button
        type="submit"
        class="add-submit"
        data-testid="add-submit"
        :disabled="submitting"
        :aria-busy="submitting ? 'true' : 'false'"
        :data-loading="submitting ? 'true' : 'false'"
      >
        <LoaderCircle v-if="submitting" class="spin" :size="17" aria-hidden="true" />
        <Plus v-else :size="17" aria-hidden="true" />
        <span>{{ submitting ? '正在添加…' : '添加到清单' }}</span>
      </button>
    </div>
  </form>
</template>

<style scoped>
.add-form {
  --focus-ring: #b6512c;
  position: relative;
  margin-top: clamp(22px, 3vw, 32px);
  padding: 20px 22px 18px;
  border-radius: 22px;
  background:
    linear-gradient(180deg, rgba(255, 253, 248, 0.98), rgba(250, 245, 234, 0.97));
  border: 1px solid rgba(255, 255, 255, 0.55);
  box-shadow:
    0 1px 0 rgba(255, 255, 255, 0.9) inset,
    0 26px 50px -32px rgba(4, 20, 15, 0.65);
  color: var(--ink);
}

.add-form__head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  margin-bottom: 12px;
}

.add-form__title {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  margin: 0;
  font-family: var(--font-serif);
  font-size: 17px;
  font-weight: 700;
  letter-spacing: 0.06em;
  color: var(--forest);
}

.add-form__title svg {
  color: var(--clay);
}

.add-form__hint {
  font-size: 11px;
  letter-spacing: 0.06em;
  color: var(--ink-mute);
  white-space: nowrap;
}

.add-title-wrap {
  position: relative;
  display: flex;
  align-items: center;
}

.add-title {
  width: 100%;
  height: 52px;
  padding: 0 68px 0 16px;
  border-radius: 14px;
  border: 1px solid var(--line-strong);
  background: var(--card-raised);
  color: var(--ink);
  font-size: 16px;
  font-weight: 500;
  letter-spacing: 0.01em;
  transition:
    border-color 0.18s ease,
    box-shadow 0.18s ease,
    background-color 0.18s ease;
  -webkit-appearance: none;
  appearance: none;
}

.add-title::placeholder {
  color: #98998d;
  font-weight: 400;
}

.add-title:hover:not(:disabled) {
  border-color: #c5b79d;
}

.add-title:focus {
  outline: none;
  border-color: var(--clay);
  box-shadow: 0 0 0 3px rgba(196, 98, 58, 0.18);
  background: #fffefa;
}

.add-title.is-invalid {
  border-color: var(--danger);
  box-shadow: 0 0 0 3px rgba(176, 71, 49, 0.14);
}

.add-title:disabled {
  opacity: 0.68;
  background: #f6f1e7;
}

.add-title__count {
  position: absolute;
  right: 14px;
  top: 50%;
  transform: translateY(-50%);
  font-size: 11px;
  font-variant-numeric: tabular-nums;
  letter-spacing: 0.02em;
  color: var(--ink-mute);
  pointer-events: none;
  transition: color 0.18s ease;
}

.add-title__count.is-over {
  color: var(--danger);
  font-weight: 700;
}

.add-tags {
  display: flex;
  align-items: flex-start;
  gap: 10px;
  margin-top: 13px;
}

.add-tags__label {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  height: 32px;
  flex: none;
  font-size: 12px;
  font-weight: 600;
  letter-spacing: 0.08em;
  color: var(--ink-mute);
}

.add-tags__label svg {
  color: var(--clay);
}

.add-tags__chips {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  min-width: 0;
}

.tag-pick {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  height: 32px;
  padding: 0 12px;
  border-radius: 999px;
  border: 1px solid var(--line-strong);
  background: rgba(255, 253, 248, 0.9);
  color: var(--ink-soft);
  font-size: 12.5px;
  font-weight: 500;
  letter-spacing: 0.02em;
  line-height: 1;
  transition:
    background-color 0.18s ease,
    border-color 0.18s ease,
    color 0.18s ease,
    transform 0.18s ease,
    box-shadow 0.18s ease;
  white-space: nowrap;
}

.tag-pick__dot {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: var(--tag-dot, #cfc3ab);
  flex: none;
}

.tag-pick__dot--none {
  background: transparent;
  box-shadow: inset 0 0 0 1.5px #b9ad97;
}

.tag-pick:hover:not(:disabled) {
  border-color: var(--tag-dot, #b7a98f);
  background: #fffefa;
  color: var(--ink);
  transform: translateY(-1px);
}

.tag-pick:disabled {
  opacity: 0.55;
}

.tag-pick.is-active {
  background: var(--forest);
  border-color: var(--forest);
  color: var(--cream);
  font-weight: 600;
  box-shadow: 0 10px 18px -12px rgba(23, 63, 52, 0.8);
}

.tag-pick.is-active .tag-pick__dot {
  box-shadow: 0 0 0 2px rgba(255, 255, 255, 0.18);
}

.tag-pick.is-active .tag-pick__dot--none {
  background: var(--cream);
  box-shadow: none;
}

.tag-pick--custom {
  border-style: dashed;
  border-color: #c9b99d;
  color: #7b6248;
}

.tag-pick--custom.is-active {
  background: var(--clay);
  border-color: var(--clay);
  border-style: solid;
  color: #fffaf3;
  box-shadow: 0 10px 18px -12px rgba(164, 76, 42, 0.75);
}

.add-custom {
  display: flex;
  align-items: center;
  gap: 8px;
  margin-top: 10px;
  padding: 8px 10px 8px 12px;
  border-radius: 12px;
  background: rgba(255, 253, 248, 0.85);
  border: 1px dashed #cdbfa6;
}

.add-custom__input {
  flex: 1;
  min-width: 0;
  height: 34px;
  padding: 0 4px;
  border: none;
  background: transparent;
  color: var(--ink);
  font-size: 13.5px;
  outline: none;
}

.add-custom__input::placeholder {
  color: #9a9a8e;
}

.add-custom__input.is-invalid {
  color: var(--danger-dark);
}

.add-custom:focus-within {
  border-color: var(--clay);
  border-style: solid;
  box-shadow: 0 0 0 3px rgba(196, 98, 58, 0.14);
}

.add-custom__count {
  font-size: 11px;
  color: var(--ink-mute);
  font-variant-numeric: tabular-nums;
  flex: none;
}

.add-custom__count.is-over {
  color: var(--danger);
  font-weight: 700;
}

.add-custom__close {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 28px;
  height: 28px;
  flex: none;
  border: none;
  border-radius: 50%;
  background: transparent;
  color: var(--ink-mute);
  transition: background-color 0.16s ease, color 0.16s ease;
}

.add-custom__close:hover:not(:disabled) {
  background: #f0e8da;
  color: var(--ink);
}

.add-form__foot {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 14px;
  margin-top: 14px;
  min-height: 42px;
}

.add-form__tip {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  margin: 0;
  font-size: 11.5px;
  letter-spacing: 0.02em;
  color: var(--ink-mute);
  line-height: 1.5;
}

.add-form__tip-mark {
  width: 5px;
  height: 5px;
  border-radius: 50%;
  background: var(--clay);
  flex: none;
  opacity: 0.8;
}

.add-error {
  display: flex;
  align-items: flex-start;
  gap: 6px;
  margin: 0;
  font-size: 12.5px;
  font-weight: 600;
  line-height: 1.5;
  color: var(--danger-dark);
}

.add-error svg {
  flex: none;
  margin-top: 2px;
}

.add-submit {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 7px;
  height: 44px;
  padding: 0 22px;
  flex: none;
  border: none;
  border-radius: 13px;
  background: linear-gradient(180deg, #cc6c42, #b8562f);
  color: #fffaf3;
  font-size: 14px;
  font-weight: 700;
  letter-spacing: 0.08em;
  box-shadow:
    0 1px 0 rgba(255, 255, 255, 0.25) inset,
    0 14px 24px -14px rgba(164, 76, 42, 0.85);
  transition:
    transform 0.18s ease,
    box-shadow 0.18s ease,
    filter 0.18s ease;
  white-space: nowrap;
}

.add-submit:hover:not(:disabled) {
  transform: translateY(-1px);
  filter: brightness(1.04);
  box-shadow:
    0 1px 0 rgba(255, 255, 255, 0.25) inset,
    0 18px 28px -14px rgba(164, 76, 42, 0.9);
}

.add-submit:active:not(:disabled) {
  transform: translateY(0);
  filter: brightness(0.98);
}

.add-submit:disabled {
  opacity: 0.72;
  cursor: wait;
  transform: none;
}

.reveal-enter-active,
.reveal-leave-active {
  transition: opacity 0.18s ease, transform 0.18s ease;
}

.reveal-enter-from,
.reveal-leave-to {
  opacity: 0;
  transform: translateY(-4px);
}

@media (max-width: 640px) {
  .add-form {
    padding: 16px 14px 14px;
    border-radius: 18px;
    margin-top: 20px;
  }

  .add-form__hint {
    display: none;
  }

  .add-title {
    height: 48px;
    font-size: 16px;
    padding-right: 62px;
  }

  .add-tags {
    flex-direction: column;
    gap: 7px;
  }

  .add-tags__label {
    height: auto;
  }

  .add-tags__chips {
    gap: 6px;
  }

  .tag-pick {
    height: 34px;
    padding: 0 11px;
    font-size: 12.5px;
  }

  .add-form__foot {
    flex-direction: column-reverse;
    align-items: stretch;
    gap: 10px;
    margin-top: 12px;
  }

  .add-submit {
    width: 100%;
    height: 46px;
    font-size: 15px;
  }

  .add-form__tip {
    justify-content: center;
    font-size: 11px;
  }

  .add-error {
    justify-content: flex-start;
  }
}
</style>
