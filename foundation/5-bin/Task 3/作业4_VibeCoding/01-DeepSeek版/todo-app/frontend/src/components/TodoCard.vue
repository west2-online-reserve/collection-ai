<script setup>
import { computed } from 'vue';
import { Check, Clock3, LoaderCircle, Tag, Trash2 } from 'lucide-vue-next';
import { tagCssVars } from '../utils/tagTheme.js';
import { formatDateTime } from '../utils/format.js';

const props = defineProps({
  todo: { type: Object, required: true },
  /** 'toggle' | null：该事项当前正在进行的操作 */
  busy: { type: String, default: null },
});

const emit = defineEmits(['toggle', 'edit-tag', 'delete']);

const isDone = computed(() => props.todo.status === 'done');
const themeVars = computed(() => tagCssVars(props.todo.tag));
const createdAt = computed(() => formatDateTime(props.todo.created_at));

const toggleLabel = computed(() =>
  isDone.value ? `将「${props.todo.title}」恢复为待办` : `将「${props.todo.title}」标为已完成`,
);
const tagLabel = computed(() =>
  props.todo.tag ? `编辑标签：${props.todo.tag}` : '为这条事项添加标签',
);
const deleteLabel = computed(() => `删除待办：${props.todo.title}`);
const toggling = computed(() => props.busy === 'toggle');
</script>

<template>
  <article
    class="todo-card"
    :class="{ 'is-done': isDone, 'is-busy': !!busy, 'has-tag': !!todo.tag }"
    :style="themeVars"
    data-testid="todo-item"
    :data-id="todo.id"
    :data-status="todo.status"
    :data-tag="todo.tag || ''"
    :aria-busy="busy ? 'true' : 'false'"
  >
    <button
      type="button"
      class="todo-check"
      :class="{ 'is-checked': isDone }"
      role="checkbox"
      :aria-checked="isDone ? 'true' : 'false'"
      :aria-label="toggleLabel"
      :title="toggleLabel"
      data-testid="toggle-todo"
      :data-checked="isDone ? 'true' : 'false'"
      :disabled="!!busy"
      :aria-busy="toggling ? 'true' : 'false'"
      :data-loading="toggling ? 'true' : 'false'"
      @click="emit('toggle', todo)"
    >
      <LoaderCircle v-if="toggling" class="spin" :size="17" aria-hidden="true" />
      <Check v-else :size="17" :stroke-width="3.2" aria-hidden="true" />
    </button>

    <div class="todo-card__body">
      <h3 class="todo-card__title" data-testid="todo-title" :title="todo.title">
        {{ todo.title }}
      </h3>
      <div class="todo-card__meta">
        <button
          type="button"
          class="todo-tag"
          :class="{ 'is-empty': !todo.tag }"
          data-testid="edit-tag"
          :aria-label="tagLabel"
          :title="tagLabel"
          :disabled="!!busy"
          @click="emit('edit-tag', todo)"
        >
          <span v-if="todo.tag" class="todo-tag__dot" aria-hidden="true"></span>
          <Tag v-else :size="12" aria-hidden="true" />
          <span class="todo-tag__text">{{ todo.tag || '添加标签' }}</span>
        </button>
        <span v-if="createdAt" class="todo-card__time">
          <Clock3 :size="12" aria-hidden="true" />
          创建于 {{ createdAt }}
        </span>
      </div>
    </div>

    <div class="todo-card__actions">
      <button
        type="button"
        class="todo-delete"
        data-testid="delete-todo"
        :aria-label="deleteLabel"
        :title="deleteLabel"
        :disabled="!!busy"
        @click="emit('delete', todo)"
      >
        <Trash2 :size="15" aria-hidden="true" />
        <span>删除</span>
      </button>
    </div>
  </article>
</template>

<style scoped>
.todo-card {
  position: relative;
  display: flex;
  align-items: flex-start;
  gap: 12px;
  padding: 15px 14px 15px 20px;
  border-radius: 16px;
  background: var(--card-raised);
  border: 1px solid #ebe3d3;
  box-shadow:
    0 1px 0 rgba(255, 255, 255, 0.85) inset,
    0 10px 24px -22px rgba(58, 44, 22, 0.5);
  transition:
    transform 0.2s cubic-bezier(0.2, 0.8, 0.2, 1),
    border-color 0.2s ease,
    box-shadow 0.2s ease,
    background-color 0.2s ease;
}

.todo-card::before {
  content: '';
  position: absolute;
  left: 0;
  top: 16px;
  bottom: 16px;
  width: 3px;
  border-radius: 0 3px 3px 0;
  background: var(--tag-dot, #d9cdb8);
  opacity: 0.95;
  transition: opacity 0.2s ease, background-color 0.2s ease;
}

.todo-card:not(.has-tag)::before {
  opacity: 0.4;
}

.todo-card:hover {
  transform: translateY(-2px);
  border-color: #dbd0ba;
  box-shadow:
    0 1px 0 rgba(255, 255, 255, 0.9) inset,
    0 18px 30px -22px rgba(58, 44, 22, 0.5);
}

.todo-card:focus-within {
  border-color: #cdbfa6;
}

.todo-card.is-done {
  background: #fbf8f1;
  border-color: #eee7d9;
}

.todo-card.is-done::before {
  opacity: 0.5;
}

.todo-card.is-busy {
  background: #fdfbf6;
}

.todo-check {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 27px;
  height: 27px;
  flex: none;
  margin-top: 0;
  padding: 0;
  border-radius: 50%;
  border: 1.8px solid #bdb19b;
  background: #fffefa;
  color: transparent;
  transition:
    background-color 0.18s ease,
    border-color 0.18s ease,
    color 0.18s ease,
    transform 0.18s ease,
    box-shadow 0.18s ease;
}

.todo-check:hover:not(:disabled):not(.is-checked) {
  border-color: var(--forest);
  background: #f4f7f0;
  color: rgba(23, 63, 52, 0.35);
  transform: scale(1.06);
}

.todo-check:hover:not(:disabled):not(.is-checked) svg {
  opacity: 0.45;
}

.todo-check.is-checked {
  background: linear-gradient(145deg, #265345, #173f34);
  border-color: #173f34;
  color: #fbf7ec;
  box-shadow: 0 8px 14px -9px rgba(23, 63, 52, 0.8);
}

.todo-check.is-checked:hover:not(:disabled) {
  transform: scale(1.05);
  background: linear-gradient(145deg, #2d5d4d, #1a4639);
}

.todo-check:disabled {
  cursor: default;
  opacity: 0.82;
}

.todo-check[data-loading='true'] {
  color: var(--forest);
  border-color: var(--forest);
  background: #f4f7f0;
}

.todo-card__body {
  flex: 1;
  min-width: 0;
  padding-top: 1px;
}

.todo-card__title {
  margin: 0;
  font-family: var(--font-sans);
  font-size: 15.5px;
  font-weight: 600;
  line-height: 1.58;
  letter-spacing: 0.015em;
  color: #23322a;
  overflow-wrap: anywhere;
  word-break: break-word;
  transition: color 0.2s ease;
}

.todo-card.is-done .todo-card__title {
  color: #858a7e;
  font-weight: 500;
  text-decoration: line-through;
  text-decoration-color: rgba(196, 98, 58, 0.55);
  text-decoration-thickness: 1.5px;
}

.todo-card__meta {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 7px 12px;
  margin-top: 9px;
}

.todo-tag {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  min-height: 26px;
  padding: 2px 8px 2px 8px;
  border-radius: 999px;
  border: 1px solid var(--tag-border, #d8ccb6);
  background: var(--tag-bg, #f7f2e8);
  color: var(--tag-ink, var(--ink-soft));
  font-size: 11.5px;
  font-weight: 600;
  letter-spacing: 0.03em;
  line-height: 1.4;
  transition:
    background-color 0.18s ease,
    border-color 0.18s ease,
    color 0.18s ease,
    box-shadow 0.18s ease,
    transform 0.18s ease;
}

.todo-tag__dot {
  width: 6px;
  height: 6px;
  flex: none;
  border-radius: 50%;
  background: var(--tag-dot, #cfc3ab);
}

.todo-tag__text {
  max-width: 150px;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

/* 悬停时以 CSS 伪元素提示「可编辑」，不进入 DOM 文本（innerText / 可访问名称保持干净） */
.todo-tag:not(.is-empty)::after {
  content: '编辑';
  font-size: 10px;
  font-weight: 500;
  letter-spacing: 0.02em;
  color: var(--tag-ink, var(--ink-mute));
  opacity: 0;
  max-width: 0;
  overflow: hidden;
  transition: opacity 0.18s ease, max-width 0.2s ease;
}

.todo-tag:hover:not(:disabled)::after,
.todo-tag:focus-visible::after {
  opacity: 0.66;
  max-width: 26px;
}

.todo-tag:hover:not(:disabled) {
  transform: translateY(-1px);
  box-shadow: 0 6px 12px -9px rgba(58, 44, 22, 0.45);
}

.todo-tag.is-empty {
  border-style: dashed;
  border-color: #cfc3ad;
  background: transparent;
  color: var(--ink-mute);
  font-weight: 500;
  padding-left: 7px;
}

.todo-tag.is-empty:hover:not(:disabled) {
  border-color: var(--clay);
  color: var(--clay-dark);
  background: rgba(196, 98, 58, 0.05);
}

.todo-tag:disabled {
  opacity: 0.6;
}

.todo-card__time {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  font-size: 11px;
  letter-spacing: 0.02em;
  color: #8e9086;
  white-space: nowrap;
  font-variant-numeric: tabular-nums;
}

.todo-card__time svg {
  opacity: 0.75;
  flex: none;
}

.todo-card__actions {
  flex: none;
  display: flex;
  align-items: center;
  margin-top: -2px;
}

.todo-delete {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  height: 32px;
  padding: 0 9px;
  border: 1px solid transparent;
  border-radius: 10px;
  background: transparent;
  color: #8a8d82;
  font-size: 12px;
  font-weight: 500;
  letter-spacing: 0.02em;
  transition:
    background-color 0.18s ease,
    color 0.18s ease,
    border-color 0.18s ease;
}

.todo-delete:hover:not(:disabled) {
  background: #f9eae3;
  border-color: #f0d8cd;
  color: var(--danger-dark);
}

.todo-delete:disabled {
  opacity: 0.45;
}

.todo-card.is-busy .todo-delete,
.todo-card.is-busy .todo-tag {
  opacity: 0.55;
}

@media (max-width: 520px) {
  .todo-card {
    gap: 10px;
    padding: 13px 10px 13px 16px;
    border-radius: 14px;
  }

  .todo-check {
    width: 26px;
    height: 26px;
  }

  .todo-card__title {
    font-size: 15px;
    line-height: 1.6;
  }

  .todo-card__meta {
    gap: 6px 9px;
    margin-top: 8px;
  }

  .todo-card__time {
    font-size: 10.5px;
  }

  .todo-delete {
    width: 34px;
    padding: 0;
    justify-content: center;
  }

  .todo-delete span {
    display: none;
  }

  .todo-tag:not(.is-empty)::after {
    display: none;
  }
}
</style>
