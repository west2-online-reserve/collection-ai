<script setup>
import { computed } from 'vue'

const props = defineProps({
  page: { type: Number, required: true },
  totalPages: { type: Number, required: true },
  total: { type: Number, required: true },
  pageSize: { type: Number, required: true },
})

const emit = defineEmits(['page-change', 'page-size-change'])

const pageSizeOptions = [5, 10, 20, 50]

const currentPage = computed(() => Math.min(Math.max(props.page, 1), Math.max(props.totalPages, 1)))

const rangeStart = computed(() =>
  props.total === 0 ? 0 : (currentPage.value - 1) * props.pageSize + 1,
)
const rangeEnd = computed(() => Math.min(currentPage.value * props.pageSize, props.total))

const pageItems = computed(() => {
  const total = props.totalPages
  const current = currentPage.value
  if (total <= 7) return Array.from({ length: total }, (_, index) => index + 1)

  let left = Math.max(2, current - 1)
  let right = Math.min(total - 1, current + 1)
  if (current <= 3) {
    left = 2
    right = 4
  } else if (current >= total - 2) {
    left = total - 4
    right = total - 1
  }

  const items = [1]
  if (left > 2) items.push('left-ellipsis')
  for (let value = left; value <= right; value += 1) items.push(value)
  if (right < total - 1) items.push('right-ellipsis')
  items.push(total)
  return items
})

function goTo(target) {
  if (target < 1 || target > props.totalPages || target === props.page) return
  emit('page-change', target)
}

function handleSizeChange(event) {
  const next = Number(event.target.value)
  if (next !== props.pageSize) emit('page-size-change', next)
}
</script>

<template>
  <nav class="pagination" aria-label="事项分页">
    <p class="summary">
      第 {{ rangeStart }}–{{ rangeEnd }} 条，共 <strong>{{ total }}</strong> 条
    </p>

    <div class="controls">
      <label class="size-control">
        <span>每页</span>
        <span class="select-wrap">
          <select :value="pageSize" aria-label="每页显示条数" @change="handleSizeChange">
            <option v-for="size in pageSizeOptions" :key="size" :value="size">
              {{ size }} 条
            </option>
          </select>
          <svg width="12" height="12" viewBox="0 0 24 24" fill="none" aria-hidden="true">
            <path
              d="M6 9l6 6 6-6"
              stroke="currentColor"
              stroke-width="2"
              stroke-linecap="round"
              stroke-linejoin="round"
            />
          </svg>
        </span>
      </label>

      <div class="pager">
        <button
          type="button"
          class="nav-button"
          :disabled="page <= 1"
          aria-label="上一页"
          title="上一页"
          @click="goTo(page - 1)"
        >
          <svg width="15" height="15" viewBox="0 0 24 24" fill="none" aria-hidden="true">
            <path
              d="M14.5 6l-6 6 6 6"
              stroke="currentColor"
              stroke-width="2"
              stroke-linecap="round"
              stroke-linejoin="round"
            />
          </svg>
        </button>

        <template v-for="item in pageItems" :key="item">
          <span v-if="typeof item === 'string'" class="ellipsis" aria-hidden="true">…</span>
          <button
            v-else
            type="button"
            class="page-button"
            :class="{ active: item === page }"
            :aria-current="item === page ? 'page' : undefined"
            :aria-label="`第 ${item} 页`"
            @click="goTo(item)"
          >
            {{ item }}
          </button>
        </template>

        <button
          type="button"
          class="nav-button"
          :disabled="page >= totalPages"
          aria-label="下一页"
          title="下一页"
          @click="goTo(page + 1)"
        >
          <svg width="15" height="15" viewBox="0 0 24 24" fill="none" aria-hidden="true">
            <path
              d="M9.5 6l6 6-6 6"
              stroke="currentColor"
              stroke-width="2"
              stroke-linecap="round"
              stroke-linejoin="round"
            />
          </svg>
        </button>
      </div>
    </div>
  </nav>
</template>

<style scoped>
.pagination {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 14px 18px;
  margin-top: 6px;
  padding-top: 18px;
  border-top: 1px solid var(--line-soft);
}

.summary {
  color: var(--muted);
  font-size: 12.5px;
  font-variant-numeric: tabular-nums;
}

.summary strong {
  color: var(--ink-soft);
  font-weight: 700;
}

.controls {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 10px 12px;
}

.size-control {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  color: var(--muted);
  font-size: 12.5px;
  white-space: nowrap;
}

.select-wrap {
  position: relative;
  display: inline-flex;
  align-items: center;
}

.select-wrap select {
  appearance: none;
  padding: 6px 27px 6px 10px;
  border: 1px solid var(--line);
  border-radius: 9px;
  outline: none;
  background: var(--surface);
  color: var(--ink-soft);
  font-size: 12.5px;
  font-weight: 600;
  line-height: 1.4;
  cursor: pointer;
  transition:
    border-color 150ms ease,
    box-shadow 150ms ease;
}

.select-wrap select:hover {
  border-color: #cec4b3;
}

.select-wrap select:focus-visible {
  border-color: var(--accent);
  box-shadow: 0 0 0 3px var(--focus);
}

.select-wrap svg {
  position: absolute;
  right: 8px;
  color: var(--muted);
  pointer-events: none;
}

.pager {
  display: flex;
  align-items: center;
  gap: 3px;
}

.page-button,
.nav-button {
  display: grid;
  place-items: center;
  width: 32px;
  height: 32px;
  padding: 0;
  border: 1px solid transparent;
  border-radius: 9px;
  background: transparent;
  color: var(--ink-soft);
  font-size: 12.5px;
  font-weight: 650;
  font-variant-numeric: tabular-nums;
  transition:
    background-color 150ms ease,
    border-color 150ms ease,
    color 150ms ease;
}

.page-button:hover:not(.active),
.nav-button:hover:not(:disabled) {
  border-color: var(--line);
  background: var(--surface-soft);
}

.page-button.active {
  border-color: var(--accent);
  background: var(--accent);
  color: #fffdf8;
}

.nav-button {
  border-color: var(--line);
  background: var(--surface);
}

.nav-button:disabled {
  opacity: 0.4;
}

.ellipsis {
  width: 22px;
  color: var(--faint);
  font-size: 13px;
  text-align: center;
  user-select: none;
}

@media (max-width: 620px) {
  .pagination {
    align-items: flex-start;
    flex-direction: column;
  }

  .controls {
    width: 100%;
    justify-content: space-between;
  }
}
</style>
