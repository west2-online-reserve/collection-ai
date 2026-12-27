<script setup>
import { nextTick, reactive, ref, watch } from 'vue'

const props = defineProps({
  suggestions: {
    type: Array,
    default: () => [],
  },
  submitting: {
    type: Boolean,
    default: false,
  },
  resetSignal: {
    type: Number,
    default: 0,
  },
})

const emit = defineEmits(['submit'])

const titleInput = ref(null)
const title = ref('')
const description = ref('')
const tag = ref('')
const errors = reactive({ title: '', description: '', tag: '' })

function clearErrors() {
  errors.title = ''
  errors.description = ''
  errors.tag = ''
}

function validate() {
  clearErrors()
  const cleanTitle = title.value.trim()
  const cleanDescription = description.value.trim()
  const cleanTag = tag.value.trim()

  if (!cleanTitle) {
    errors.title = '请填写事项标题'
  } else if (cleanTitle.length > 100) {
    errors.title = '标题不能超过 100 个字符'
  }

  if (cleanDescription.length > 1000) {
    errors.description = '描述不能超过 1000 个字符'
  }

  if (cleanTag.length > 20) {
    errors.tag = '标签不能超过 20 个字符'
  }

  return !errors.title && !errors.description && !errors.tag
}

function chooseTag(value) {
  tag.value = tag.value.trim() === value ? '' : value
  errors.tag = ''
}

function handleSubmit() {
  if (props.submitting || !validate()) return
  emit('submit', {
    title: title.value.trim(),
    description: description.value.trim(),
    tag: tag.value.trim() || null,
  })
}

watch(
  () => props.resetSignal,
  (value) => {
    if (!value) return
    title.value = ''
    description.value = ''
    tag.value = ''
    clearErrors()
    nextTick(() => titleInput.value?.focus())
  },
)
</script>

<template>
  <section class="composer" aria-labelledby="composer-title">
    <header class="composer-head">
      <p class="eyebrow">NEW TASK</p>
      <h2 id="composer-title">添加新事项</h2>
      <p class="lede">记下一件要做的事，让今天更有条理。</p>
    </header>

    <form class="form" novalidate @submit.prevent="handleSubmit">
      <div class="field">
        <div class="label-row">
          <label for="todo-title">事项标题</label>
          <span class="optional">必填</span>
        </div>
        <input
          id="todo-title"
          ref="titleInput"
          v-model="title"
          class="control"
          type="text"
          name="title"
          maxlength="100"
          placeholder="例如：整理本周学习笔记"
          autocomplete="off"
          :aria-invalid="Boolean(errors.title)"
          :aria-describedby="errors.title ? 'todo-title-error' : undefined"
          @input="errors.title = ''"
        />
        <div class="field-meta">
          <p v-if="errors.title" id="todo-title-error" class="field-error" role="alert">
            {{ errors.title }}
          </p>
          <span class="counter" :class="{ 'is-near': title.length > 90 }">
            {{ title.length }}/100
          </span>
        </div>
      </div>

      <div class="field">
        <div class="label-row">
          <label for="todo-description">描述</label>
          <span class="optional">可选</span>
        </div>
        <textarea
          id="todo-description"
          v-model="description"
          class="control textarea"
          name="description"
          rows="3"
          maxlength="1000"
          placeholder="补充一点背景、截止时间或下一步行动"
          :aria-invalid="Boolean(errors.description)"
          :aria-describedby="errors.description ? 'todo-description-error' : undefined"
          @input="errors.description = ''"
        ></textarea>
        <div class="field-meta">
          <p
            v-if="errors.description"
            id="todo-description-error"
            class="field-error"
            role="alert"
          >
            {{ errors.description }}
          </p>
          <span class="counter">{{ description.length }}/1000</span>
        </div>
      </div>

      <fieldset class="tag-field">
        <legend>
          标签 <span class="optional">可选 · 单选</span>
        </legend>

        <div class="suggestions" aria-label="常用标签">
          <button
            v-for="item in suggestions"
            :key="item"
            type="button"
            class="tag-chip"
            :class="{ active: tag.trim() === item }"
            :aria-pressed="tag.trim() === item"
            @click="chooseTag(item)"
          >
            {{ item }}
          </button>
        </div>

        <label class="sr-only" for="todo-tag">自定义标签</label>
        <input
          id="todo-tag"
          v-model="tag"
          class="control"
          type="text"
          name="tag"
          maxlength="20"
          list="todo-form-tag-options"
          placeholder="也可以输入自定义标签"
          autocomplete="off"
          :aria-invalid="Boolean(errors.tag)"
          :aria-describedby="errors.tag ? 'todo-tag-error' : 'todo-tag-hint'"
          @input="errors.tag = ''"
        />
        <datalist id="todo-form-tag-options">
          <option v-for="item in suggestions" :key="item" :value="item"></option>
        </datalist>

        <p v-if="errors.tag" id="todo-tag-error" class="field-error hint" role="alert">
          {{ errors.tag }}
        </p>
        <p v-else id="todo-tag-hint" class="hint">
          再次点击已选建议可取消；留空表示没有标签。
        </p>
      </fieldset>

      <button class="btn btn-primary submit-button" type="submit" :disabled="submitting">
        <span v-if="submitting" class="spinner" aria-hidden="true"></span>
        <svg
          v-else
          width="17"
          height="17"
          viewBox="0 0 24 24"
          fill="none"
          aria-hidden="true"
        >
          <path
            d="M12 5v14M5 12h14"
            stroke="currentColor"
            stroke-width="2.2"
            stroke-linecap="round"
          />
        </svg>
        <span>{{ submitting ? '请稍候…' : '添加到清单' }}</span>
      </button>
    </form>
  </section>
</template>

<style scoped>
.composer {
  position: relative;
  overflow: hidden;
  padding: 24px 22px 22px;
  border: 1px solid rgba(226, 218, 205, 0.9);
  border-radius: var(--radius-lg);
  background: var(--surface);
  box-shadow: var(--shadow-md);
}

.composer::before {
  content: '';
  position: absolute;
  inset: 0 0 auto 0;
  height: 4px;
  background: linear-gradient(90deg, var(--accent) 0%, #75a18b 54%, #d3af73 100%);
}

.composer-head {
  margin-bottom: 20px;
}

.eyebrow {
  margin-bottom: 6px;
  color: var(--accent);
  font-size: 10.5px;
  font-weight: 800;
  letter-spacing: 0.18em;
}

h2 {
  color: var(--ink);
  font-size: 24px;
  font-weight: 780;
  line-height: 1.25;
  letter-spacing: -0.025em;
}

.lede {
  margin-top: 6px;
  color: var(--muted);
  font-size: 13px;
  line-height: 1.55;
}

.form {
  display: flex;
  flex-direction: column;
  gap: 16px;
}

.field {
  display: flex;
  flex-direction: column;
}

.label-row {
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  gap: 8px;
  margin-bottom: 7px;
}

label,
legend {
  color: var(--ink-soft);
  font-size: 13px;
  font-weight: 700;
  letter-spacing: 0.01em;
}

.optional {
  color: var(--faint);
  font-size: 11.5px;
  font-weight: 550;
  letter-spacing: 0.02em;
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
    box-shadow 150ms ease,
    background-color 150ms ease;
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

.textarea {
  min-height: 88px;
  resize: vertical;
}

.field-meta {
  display: flex;
  align-items: flex-start;
  justify-content: flex-end;
  gap: 8px;
  min-height: 18px;
  margin-top: 4px;
}

.field-error {
  margin: 0 auto 0 0;
  color: var(--danger);
  font-size: 12px;
  font-weight: 550;
  line-height: 1.5;
}

.counter {
  flex: 0 0 auto;
  margin-left: auto;
  color: var(--faint);
  font-size: 11px;
  font-variant-numeric: tabular-nums;
  line-height: 1.7;
}

.counter.is-near {
  color: var(--amber);
}

.tag-field {
  min-width: 0;
  margin: 0;
  padding: 0;
  border: 0;
}

.tag-field legend {
  margin-bottom: 8px;
  padding: 0;
}

.suggestions {
  display: flex;
  flex-wrap: wrap;
  gap: 7px;
  margin-bottom: 9px;
}

.tag-chip {
  padding: 4px 11px;
  border: 1px solid var(--line);
  border-radius: 999px;
  background: transparent;
  color: var(--muted);
  font-size: 12.5px;
  font-weight: 650;
  line-height: 1.45;
  transition:
    background-color 150ms ease,
    border-color 150ms ease,
    color 150ms ease;
}

.tag-chip:hover {
  border-color: #cfc5b4;
  background: var(--surface-soft);
  color: var(--ink);
}

.tag-chip.active {
  border-color: rgba(40, 96, 75, 0.26);
  background: var(--accent-soft);
  color: var(--accent-ink);
}

.hint {
  margin-top: 6px;
  color: var(--faint);
  font-size: 11.5px;
  line-height: 1.5;
}

.hint.field-error {
  color: var(--danger);
}

.submit-button {
  width: 100%;
  min-height: 46px;
  margin-top: 2px;
  border-radius: 13px;
  font-size: 14.5px;
}

@media (max-width: 900px) {
  .composer {
    padding: 22px 20px 20px;
  }
}
</style>
