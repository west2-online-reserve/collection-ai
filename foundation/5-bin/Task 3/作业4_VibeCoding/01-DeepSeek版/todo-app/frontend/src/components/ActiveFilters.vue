<script setup>
import { computed } from 'vue';
import {
  CircleCheck,
  CircleDashed,
  Eraser,
  ListTodo,
  Search,
  X,
} from 'lucide-vue-next';
import { tagCssVars } from '../utils/tagTheme.js';

const props = defineProps({
  status: { type: String, default: 'all' },
  tag: { type: String, default: null },
  keyword: { type: String, default: '' },
  /** 空态里已经有清除按钮时，已选筛选行不再重复渲染 data-testid="clear-filters" */
  showClear: { type: Boolean, default: true },
});

const emit = defineEmits(['clear-status', 'clear-tag', 'clear-keyword', 'clear-all']);

const statusMeta = computed(() => {
  if (props.status === 'pending') return { label: '待办', icon: CircleDashed };
  if (props.status === 'done') return { label: '已完成', icon: CircleCheck };
  return { label: '全部', icon: ListTodo };
});
</script>

<template>
  <div class="active-filters" role="group" aria-label="已选筛选条件">
    <span class="active-filters__label">已选筛选</span>

    <span v-if="status !== 'all'" class="filter-chip" data-testid="filter-chip-status">
      <component :is="statusMeta.icon" :size="12" aria-hidden="true" />
      <span class="filter-chip__text">状态 · {{ statusMeta.label }}</span>
      <button
        type="button"
        class="filter-chip__remove"
        data-testid="filter-chip-status-remove"
        :aria-label="`移除状态筛选：${statusMeta.label}`"
        title="移除该筛选"
        @click="emit('clear-status')"
      >
        <X :size="12" aria-hidden="true" />
      </button>
    </span>

    <span v-if="tag" class="filter-chip filter-chip--tag" :style="tagCssVars(tag)" data-testid="filter-chip-tag">
      <span class="filter-chip__dot" aria-hidden="true"></span>
      <span class="filter-chip__text">标签 · {{ tag }}</span>
      <button
        type="button"
        class="filter-chip__remove"
        data-testid="filter-chip-tag-remove"
        :aria-label="`移除标签筛选：${tag}`"
        title="移除该筛选"
        @click="emit('clear-tag')"
      >
        <X :size="12" aria-hidden="true" />
      </button>
    </span>

    <span v-if="keyword" class="filter-chip filter-chip--keyword" data-testid="filter-chip-keyword">
      <Search :size="12" aria-hidden="true" />
      <span class="filter-chip__text">关键词 · “{{ keyword }}”</span>
      <button
        type="button"
        class="filter-chip__remove"
        data-testid="filter-chip-keyword-remove"
        :aria-label="`移除关键词筛选：${keyword}`"
        title="移除该筛选"
        @click="emit('clear-keyword')"
      >
        <X :size="12" aria-hidden="true" />
      </button>
    </span>

    <button
      v-if="showClear"
      type="button"
      class="clear-filters"
      data-testid="clear-filters"
      @click="emit('clear-all')"
    >
      <Eraser :size="13" aria-hidden="true" />
      清除筛选
    </button>
  </div>
</template>

<style scoped>
.active-filters {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 7px;
  margin-top: 12px;
  padding: 9px 10px;
  border-radius: 12px;
  background: rgba(23, 63, 52, 0.035);
  border: 1px dashed var(--line-strong);
  animation: filters-in 0.24s ease both;
}

.active-filters__label {
  font-size: 10.5px;
  font-weight: 700;
  letter-spacing: 0.14em;
  color: var(--ink-mute);
  margin: 0 2px 0 2px;
  white-space: nowrap;
}

.filter-chip {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  min-height: 28px;
  padding: 2px 4px 2px 9px;
  border-radius: 999px;
  border: 1px solid var(--line-strong);
  background: var(--card-raised);
  color: var(--ink-soft);
  font-size: 11.5px;
  font-weight: 600;
  letter-spacing: 0.02em;
  line-height: 1.4;
  max-width: 100%;
}

.filter-chip > svg {
  color: var(--forest);
  flex: none;
}

.filter-chip__text {
  min-width: 0;
  overflow-wrap: anywhere;
}

.filter-chip__dot {
  width: 6px;
  height: 6px;
  border-radius: 50%;
  background: var(--tag-dot, #cfc3ab);
  flex: none;
}

.filter-chip--tag {
  background: var(--tag-bg, #f7f2e8);
  border-color: var(--tag-border, var(--line-strong));
  color: var(--tag-ink, var(--ink-soft));
}

.filter-chip--tag > svg {
  color: var(--tag-ink, var(--forest));
}

.filter-chip--keyword {
  border-color: #e6c9b9;
  background: #fdf3ec;
  color: #7c4a2d;
}

.filter-chip--keyword > svg {
  color: var(--clay);
}

.filter-chip__remove {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 22px;
  height: 22px;
  flex: none;
  border: none;
  border-radius: 50%;
  background: transparent;
  color: inherit;
  opacity: 0.62;
  transition: background-color 0.16s ease, opacity 0.16s ease;
}

.filter-chip__remove:hover {
  background: rgba(30, 43, 36, 0.1);
  opacity: 1;
}

.clear-filters {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  min-height: 28px;
  margin-left: auto;
  padding: 3px 10px;
  border-radius: 999px;
  border: 1px solid transparent;
  background: transparent;
  color: var(--clay-dark);
  font-size: 12px;
  font-weight: 700;
  letter-spacing: 0.02em;
  white-space: nowrap;
  transition: background-color 0.16s ease, border-color 0.16s ease, color 0.16s ease;
}

.clear-filters:hover {
  background: #f8e9e1;
  border-color: #f0d4c6;
  color: var(--danger-dark);
}

@keyframes filters-in {
  from {
    opacity: 0;
    transform: translateY(-3px);
  }
  to {
    opacity: 1;
    transform: translateY(0);
  }
}

@media (max-width: 520px) {
  .active-filters {
    gap: 6px;
    padding: 8px;
  }

  .clear-filters {
    margin-left: 0;
  }
}
</style>
