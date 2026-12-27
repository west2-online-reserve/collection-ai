<script setup>
import { computed } from 'vue'

const props = defineProps({
  todo: {
    type: Object,
    required: true,
  },
  busy: {
    type: Boolean,
    default: false,
  },
})

defineEmits(['toggle', 'edit-tag', 'delete'])

const TAG_TONES = {
  学习: 'tag-study',
  生活: 'tag-life',
  紧急: 'tag-urgent',
}

const shortDate = new Intl.DateTimeFormat('zh-CN', {
  month: 'numeric',
  day: 'numeric',
  hour: '2-digit',
  minute: '2-digit',
  hour12: false,
})

const longDate = new Intl.DateTimeFormat('zh-CN', {
  year: 'numeric',
  month: 'long',
  day: 'numeric',
  hour: '2-digit',
  minute: '2-digit',
  hour12: false,
})

const tagClass = computed(() => TAG_TONES[props.todo.tag] || 'tag-custom')

const createdDate = computed(() => {
  const value = new Date(props.todo.created_at)
  return Number.isNaN(value.getTime()) ? null : value
})

const createdLabel = computed(() =>
  createdDate.value ? shortDate.format(createdDate.value) : props.todo.created_at,
)

const createdTitle = computed(() =>
  createdDate.value ? `创建于 ${longDate.format(createdDate.value)}` : '',
)

const toggleLabel = computed(() =>
  props.todo.completed
    ? `将“${props.todo.title}”恢复为待办`
    : `将“${props.todo.title}”标为已完成`,
)
</script>

<template>
  <li class="todo-item" :class="{ completed: todo.completed, busy }">
    <button
      type="button"
      class="check"
      :aria-pressed="todo.completed"
      :aria-label="toggleLabel"
      :disabled="busy"
      @click="$emit('toggle', todo)"
    >
      <svg
        v-if="todo.completed"
        width="15"
        height="15"
        viewBox="0 0 24 24"
        fill="none"
        aria-hidden="true"
      >
        <path
          d="M5 12.5l4.3 4.2L19 7.6"
          stroke="currentColor"
          stroke-width="2.6"
          stroke-linecap="round"
          stroke-linejoin="round"
        />
      </svg>
    </button>

    <div class="content">
      <div class="title-row">
        <h3 class="title">{{ todo.title }}</h3>
        <span v-if="todo.tag" class="tag-badge" :class="tagClass" :title="`标签：${todo.tag}`">
          {{ todo.tag }}
        </span>
      </div>

      <p v-if="todo.description" class="description">{{ todo.description }}</p>

      <div class="meta">
        <span class="state">
          <span class="state-dot" aria-hidden="true"></span>
          {{ todo.completed ? '已完成' : '待办中' }}
        </span>
        <span class="meta-separator" aria-hidden="true">·</span>
        <time :datetime="todo.created_at" :title="createdTitle">{{ createdLabel }}</time>
      </div>
    </div>

    <div class="actions">
      <button
        type="button"
        class="icon-button"
        :disabled="busy"
        :aria-label="`修改“${todo.title}”的标签`"
        title="修改标签"
        @click="$emit('edit-tag', todo)"
      >
        <svg width="15" height="15" viewBox="0 0 24 24" fill="none" aria-hidden="true">
          <path
            d="M20.6 13.2l-7.4 7.4a2 2 0 0 1-1.4.6H4.5a1 1 0 0 1-1-1v-7.3a2 2 0 0 1 .6-1.4l7.4-7.4a2 2 0 0 1 2.8 0l6.3 6.3a2 2 0 0 1 0 2.8z"
            stroke="currentColor"
            stroke-width="1.7"
            stroke-linejoin="round"
          />
          <circle cx="8.2" cy="8.2" r="1.3" fill="currentColor" />
        </svg>
        <span>标签</span>
      </button>
      <button
        type="button"
        class="icon-button is-danger"
        :disabled="busy"
        :aria-label="`删除“${todo.title}”`"
        title="删除事项"
        @click="$emit('delete', todo)"
      >
        <svg width="15" height="15" viewBox="0 0 24 24" fill="none" aria-hidden="true">
          <path
            d="M4 7h16M9.5 7V4.8h5V7M6.6 7l.8 12.1a1.4 1.4 0 0 0 1.4 1.3h6.4a1.4 1.4 0 0 0 1.4-1.3L18.4 7M10 11v5.6M14 11v5.6"
            stroke="currentColor"
            stroke-width="1.7"
            stroke-linecap="round"
            stroke-linejoin="round"
          />
        </svg>
        <span>删除</span>
      </button>
    </div>
  </li>
</template>

<style scoped>
.todo-item {
  display: grid;
  grid-template-columns: auto minmax(0, 1fr) auto;
  align-items: start;
  gap: 14px;
  margin: 0 -10px;
  padding: 18px 10px;
  border-bottom: 1px solid var(--line-soft);
  border-radius: 16px;
  transition:
    background-color 160ms ease,
    opacity 160ms ease;
}

.todo-item:last-child {
  border-bottom-color: transparent;
}

.todo-item:hover {
  background: rgba(248, 243, 233, 0.78);
}

.todo-item.busy {
  opacity: 0.68;
}

.check {
  display: grid;
  place-items: center;
  width: 24px;
  height: 24px;
  margin-top: 1px;
  padding: 0;
  border: 2px solid #c8bdac;
  border-radius: 50%;
  background: #fffefb;
  color: #ffffff;
  transition:
    background-color 160ms ease,
    border-color 160ms ease,
    box-shadow 160ms ease,
    transform 140ms ease;
}

.check:hover:not(:disabled) {
  border-color: var(--accent);
  background: var(--accent-soft);
  transform: scale(1.04);
}

.check[aria-pressed='true'] {
  border-color: var(--accent);
  background: var(--accent);
  box-shadow: 0 0 0 4px rgba(40, 96, 75, 0.11);
}

.check[aria-pressed='true']:hover:not(:disabled) {
  border-color: var(--accent-strong);
  background: var(--accent-strong);
}

.check:disabled {
  opacity: 0.6;
}

.content {
  min-width: 0;
}

.title-row {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 7px 9px;
  min-width: 0;
}

.title {
  min-width: 0;
  color: var(--ink);
  font-size: 16px;
  font-weight: 660;
  line-height: 1.5;
  letter-spacing: -0.005em;
  overflow-wrap: anywhere;
  transition: color 160ms ease;
}

.todo-item.completed .title {
  color: var(--muted);
  text-decoration: line-through;
  text-decoration-color: rgba(111, 123, 116, 0.55);
  text-decoration-thickness: 1.5px;
}

.description {
  margin-top: 3px;
  color: var(--ink-soft);
  font-size: 13px;
  line-height: 1.65;
  white-space: pre-wrap;
  overflow-wrap: anywhere;
}

.todo-item.completed .description {
  color: var(--faint);
}

.meta {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 5px;
  margin-top: 8px;
  color: var(--faint);
  font-size: 11.5px;
  line-height: 1.5;
  font-variant-numeric: tabular-nums;
}

.state {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  color: var(--muted);
  font-weight: 600;
}

.state-dot {
  width: 6px;
  height: 6px;
  border-radius: 50%;
  background: #c59445;
}

.todo-item.completed .state {
  color: var(--accent);
}

.todo-item.completed .state-dot {
  background: var(--accent);
}

.meta-separator {
  opacity: 0.65;
}

.actions {
  display: flex;
  align-items: center;
  gap: 2px;
  margin-top: -2px;
}

.icon-button {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 7px 8px;
  border: 0;
  border-radius: 9px;
  background: transparent;
  color: var(--muted);
  font-size: 12.5px;
  font-weight: 600;
  line-height: 1;
  transition:
    background-color 150ms ease,
    color 150ms ease;
}

.icon-button:hover:not(:disabled) {
  background: var(--accent-soft);
  color: var(--accent-ink);
}

.icon-button.is-danger:hover:not(:disabled) {
  background: var(--danger-soft);
  color: var(--danger-strong);
}

.icon-button:disabled {
  opacity: 0.55;
}

@media (max-width: 620px) {
  .todo-item {
    grid-template-columns: auto minmax(0, 1fr);
    gap: 8px 12px;
    margin: 0;
    padding: 16px 4px;
  }

  .actions {
    grid-column: 2;
    margin-top: -3px;
    margin-left: -8px;
  }
}
</style>
