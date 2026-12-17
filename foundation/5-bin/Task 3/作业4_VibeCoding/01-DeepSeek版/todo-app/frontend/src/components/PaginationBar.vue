<script setup>
import { computed, ref, watch } from 'vue';
import { ChevronDown, ChevronLeft, ChevronRight } from 'lucide-vue-next';

const props = defineProps({
  page: { type: Number, default: 1 },
  pageSize: { type: Number, default: 6 },
  total: { type: Number, default: 0 },
  totalPages: { type: Number, default: 1 },
});

const emit = defineEmits(['page', 'page-size']);

const jumpValue = ref('');

const prevDisabled = computed(() => props.total <= 0 || props.page <= 1);
const nextDisabled = computed(() => props.total <= 0 || props.page >= props.totalPages);

/** 页码窗口：总页数 ≤ 7 全展示；否则展示首尾 + 当前页邻近页，其余用省略号占位。 */
const pageItems = computed(() => {
  const count = Math.max(1, props.totalPages);
  const current = Math.min(Math.max(1, props.page), count);
  if (count <= 7) {
    return Array.from({ length: count }, (_, index) => ({
      type: 'page',
      value: index + 1,
      key: `p-${index + 1}`,
    }));
  }
  const picked = new Set([1, count, current, current - 1, current + 1]);
  if (current <= 3) [2, 3, 4].forEach((n) => picked.add(n));
  if (current >= count - 2) [count - 1, count - 2, count - 3].forEach((n) => picked.add(n));
  const numbers = [...picked].filter((n) => n >= 1 && n <= count).sort((a, b) => a - b);
  const result = [];
  let previous = 0;
  for (const n of numbers) {
    if (n - previous > 1) result.push({ type: 'gap', key: `gap-${previous}-${n}` });
    result.push({ type: 'page', value: n, key: `p-${n}` });
    previous = n;
  }
  return result;
});

watch(
  () => [props.page, props.totalPages, props.pageSize],
  () => {
    jumpValue.value = '';
  },
);

function go(target) {
  emit('page', target);
}

function onSizeChange(event) {
  const size = Number(event.target.value);
  if (Number.isFinite(size)) emit('page-size', size);
}

function submitJump() {
  const raw = String(jumpValue.value ?? '').trim();
  if (!raw) return;
  const parsed = Number(raw);
  if (!Number.isFinite(parsed)) {
    jumpValue.value = '';
    return;
  }
  const target = Math.min(Math.max(1, Math.round(parsed)), Math.max(1, props.totalPages));
  jumpValue.value = '';
  go(target);
}
</script>

<template>
  <nav class="pagination" data-testid="pagination" aria-label="清单分页">
    <div class="pagination__size">
      <label for="page-size" class="pagination__size-label">每页</label>
      <div class="select-wrap">
        <select
          id="page-size"
          class="page-size"
          data-testid="page-size"
          :value="pageSize"
          aria-label="每页显示条数"
          @change="onSizeChange"
        >
          <option :value="6">6 条</option>
          <option :value="10">10 条</option>
          <option :value="20">20 条</option>
        </select>
        <ChevronDown class="select-wrap__icon" :size="14" aria-hidden="true" />
      </div>
      <span class="pagination__size-unit">/ 页</span>
    </div>

    <div class="pagination__main">
      <button
        type="button"
        class="page-btn page-btn--nav"
        data-testid="page-prev"
        aria-label="上一页"
        title="上一页"
        :disabled="prevDisabled"
        @click="go(page - 1)"
      >
        <ChevronLeft :size="16" aria-hidden="true" />
        <span>上一页</span>
      </button>

      <div class="page-numbers" role="group" aria-label="页码">
        <template v-for="entry in pageItems" :key="entry.key">
          <span v-if="entry.type === 'gap'" class="page-gap" aria-hidden="true">…</span>
          <button
            v-else
            type="button"
            class="page-btn page-btn--num"
            :class="{ 'is-active': entry.value === page }"
            :data-testid="`page-${entry.value}`"
            :data-page="entry.value"
            :aria-label="`第 ${entry.value} 页`"
            :aria-current="entry.value === page ? 'page' : undefined"
            @click="go(entry.value)"
          >
            {{ entry.value }}
          </button>
        </template>
      </div>

      <button
        type="button"
        class="page-btn page-btn--nav"
        data-testid="page-next"
        aria-label="下一页"
        title="下一页"
        :disabled="nextDisabled"
        @click="go(page + 1)"
      >
        <span>下一页</span>
        <ChevronRight :size="16" aria-hidden="true" />
      </button>

      <form class="page-jump" @submit.prevent="submitJump">
        <label for="page-jump-input" class="page-jump__label">跳至</label>
        <input
          id="page-jump-input"
          v-model="jumpValue"
          class="page-jump__input"
          data-testid="page-jump-input"
          type="number"
          inputmode="numeric"
          min="1"
          :max="Math.max(1, totalPages)"
          placeholder="—"
          aria-label="跳转页码"
          :disabled="totalPages <= 1"
        />
        <span class="page-jump__unit">页</span>
        <button
          type="submit"
          class="page-jump__btn"
          data-testid="page-jump-submit"
          :disabled="totalPages <= 1"
        >
          跳转
        </button>
      </form>
    </div>
  </nav>
</template>

<style scoped>
.pagination {
  display: flex;
  align-items: center;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 12px 16px;
  margin-top: 18px;
  padding-top: 16px;
  border-top: 1px dashed var(--line);
}

.pagination__size {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-size: 11.5px;
  color: var(--ink-mute);
  letter-spacing: 0.02em;
  white-space: nowrap;
}

.pagination__size-label {
  font-weight: 600;
}

.select-wrap {
  position: relative;
  display: inline-flex;
  align-items: center;
}

.page-size {
  appearance: none;
  -webkit-appearance: none;
  height: 34px;
  padding: 0 28px 0 11px;
  border-radius: 10px;
  border: 1px solid var(--line-strong);
  background: var(--card-raised);
  color: var(--ink);
  font-size: 12px;
  font-weight: 600;
  letter-spacing: 0.01em;
  cursor: pointer;
  transition: border-color 0.18s ease, box-shadow 0.18s ease, background-color 0.18s ease;
}

.page-size:hover {
  border-color: #c2b398;
  background: #fffefa;
}

.page-size:focus {
  outline: none;
  border-color: var(--clay);
  box-shadow: 0 0 0 3px rgba(196, 98, 58, 0.16);
}

.select-wrap__icon {
  position: absolute;
  right: 9px;
  top: 50%;
  transform: translateY(-50%);
  color: var(--ink-mute);
  pointer-events: none;
}

.pagination__main {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 6px;
  margin-left: auto;
}

.page-numbers {
  display: inline-flex;
  align-items: center;
  gap: 4px;
}

.page-btn {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 3px;
  height: 34px;
  border-radius: 10px;
  border: 1px solid transparent;
  background: transparent;
  color: var(--ink-soft);
  font-size: 12.5px;
  font-weight: 600;
  letter-spacing: 0.02em;
  transition:
    background-color 0.16s ease,
    border-color 0.16s ease,
    color 0.16s ease,
    transform 0.16s ease,
    box-shadow 0.16s ease;
}

.page-btn--nav {
  padding: 0 10px;
  border-color: var(--line);
  background: rgba(255, 253, 248, 0.7);
}

.page-btn--nav:hover:not(:disabled) {
  border-color: #c9bba2;
  background: #fffefa;
  color: var(--forest);
}

.page-btn--num {
  min-width: 34px;
  padding: 0 7px;
  font-family: var(--font-latin);
  font-size: 13.5px;
  font-variant-numeric: tabular-nums;
}

.page-btn--num:hover:not(.is-active) {
  background: rgba(23, 63, 52, 0.06);
  color: var(--forest);
}

.page-btn--num.is-active {
  background: linear-gradient(135deg, #1f4a3c, #153a30);
  border-color: #173f34;
  color: #fbf7ec;
  box-shadow: 0 10px 18px -12px rgba(23, 63, 52, 0.75);
}

.page-btn:disabled {
  opacity: 0.4;
  cursor: not-allowed;
}

.page-gap {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 20px;
  height: 34px;
  color: var(--ink-mute);
  font-size: 13px;
  user-select: none;
}

.page-jump {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  margin-left: 6px;
  padding-left: 10px;
  border-left: 1px solid var(--line);
  font-size: 11.5px;
  color: var(--ink-mute);
  white-space: nowrap;
}

.page-jump__input {
  width: 46px;
  height: 32px;
  padding: 0 4px;
  text-align: center;
  border-radius: 9px;
  border: 1px solid var(--line-strong);
  background: var(--card-raised);
  color: var(--ink);
  font-size: 12px;
  font-variant-numeric: tabular-nums;
  appearance: textfield;
  -moz-appearance: textfield;
}

.page-jump__input::-webkit-outer-spin-button,
.page-jump__input::-webkit-inner-spin-button {
  -webkit-appearance: none;
  margin: 0;
}

.page-jump__input:focus {
  outline: none;
  border-color: var(--clay);
  box-shadow: 0 0 0 3px rgba(196, 98, 58, 0.14);
}

.page-jump__input:disabled {
  opacity: 0.45;
  cursor: not-allowed;
}

.page-jump__btn {
  height: 32px;
  padding: 0 9px;
  border: 1px solid var(--line-strong);
  border-radius: 9px;
  background: transparent;
  color: var(--ink-soft);
  font-size: 11.5px;
  font-weight: 600;
  transition: background-color 0.16s ease, color 0.16s ease, border-color 0.16s ease;
}

.page-jump__btn:hover:not(:disabled) {
  background: rgba(23, 63, 52, 0.06);
  color: var(--forest);
  border-color: #c9bba2;
}

.page-jump__btn:disabled {
  opacity: 0.45;
  cursor: not-allowed;
}

@media (max-width: 720px) {
  .page-jump {
    display: none;
  }

  .pagination__main {
    margin-left: 0;
  }

  .pagination {
    justify-content: space-between;
  }
}

@media (max-width: 440px) {
  .page-btn--nav span {
    display: none;
  }

  .page-btn--nav {
    padding: 0 6px;
  }

  .pagination {
    gap: 10px;
  }

  .pagination__main {
    gap: 4px;
  }
}
</style>
