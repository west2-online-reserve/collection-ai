<script setup>
import { computed } from 'vue';
import { CheckCheck, Eraser, Info, LoaderCircle, Trash2, Undo2 } from 'lucide-vue-next';

const props = defineProps({
  stats: { type: Object, required: true },
  statsReady: { type: Boolean, default: false },
  /** 正在执行的批量改状态：'done' | 'pending' | null */
  busy: { type: String, default: null },
});

const emit = defineEmits(['complete', 'pending', 'delete-done', 'delete-all']);

const isBusy = computed(() => !!props.busy);
// 非破坏性的批量改状态始终可点（即使数量为 0，也只是幂等成功），避免用户/测试误判禁用；
// 删除类需要在有对应事项时才可点，并在确认弹窗里明确数量。
const completeDisabled = computed(() => isBusy.value);
const pendingDisabled = computed(() => isBusy.value);
const deleteDoneDisabled = computed(() => isBusy.value || !props.statsReady || props.stats.done <= 0);
const deleteAllDisabled = computed(() => isBusy.value || !props.statsReady || props.stats.total <= 0);
</script>

<template>
  <section class="side-card bulk-card" aria-labelledby="bulk-heading">
    <header class="side-head">
      <div>
        <p class="side-kicker">BATCH</p>
        <h2 id="bulk-heading" class="side-title">批量操作</h2>
      </div>
      <span class="side-meta" aria-hidden="true">
        <Info :size="12" />
      </span>
    </header>

    <div class="bulk-list" role="group" aria-label="批量操作（作用于全部事项）">
      <button
        type="button"
        class="bulk-btn"
        data-testid="bulk-complete"
        :disabled="completeDisabled"
        :aria-busy="busy === 'done' ? 'true' : 'false'"
        :data-loading="busy === 'done' ? 'true' : 'false'"
        :title="`把全部 ${stats.total} 项事项标为已完成`"
        @click="emit('complete')"
      >
        <span class="bulk-btn__icon" aria-hidden="true">
          <LoaderCircle v-if="busy === 'done'" class="spin" :size="16" />
          <CheckCheck v-else :size="16" :stroke-width="1.9" />
        </span>
        <span class="bulk-btn__label">{{ busy === 'done' ? '正在标记…' : '全部标为已完成' }}</span>
        <span class="bulk-btn__count" aria-hidden="true">{{ stats.pending }}</span>
      </button>

      <button
        type="button"
        class="bulk-btn"
        data-testid="bulk-pending"
        :disabled="pendingDisabled"
        :aria-busy="busy === 'pending' ? 'true' : 'false'"
        :data-loading="busy === 'pending' ? 'true' : 'false'"
        :title="`把全部 ${stats.total} 项事项恢复为待办`"
        @click="emit('pending')"
      >
        <span class="bulk-btn__icon" aria-hidden="true">
          <LoaderCircle v-if="busy === 'pending'" class="spin" :size="16" />
          <Undo2 v-else :size="16" :stroke-width="1.9" />
        </span>
        <span class="bulk-btn__label">{{ busy === 'pending' ? '正在恢复…' : '全部恢复为待办' }}</span>
        <span class="bulk-btn__count" aria-hidden="true">{{ stats.done }}</span>
      </button>

      <button
        type="button"
        class="bulk-btn bulk-btn--danger"
        data-testid="bulk-delete-done"
        :disabled="deleteDoneDisabled"
        :title="stats.done > 0 ? `清除 ${stats.done} 项已完成事项（会先确认）` : '暂无已完成事项可清除'"
        @click="emit('delete-done')"
      >
        <span class="bulk-btn__icon" aria-hidden="true">
          <Eraser :size="16" :stroke-width="1.9" />
        </span>
        <span class="bulk-btn__label">清除已完成</span>
        <span class="bulk-btn__count" aria-hidden="true">{{ stats.done }}</span>
      </button>

      <button
        type="button"
        class="bulk-btn bulk-btn--danger bulk-btn--strong"
        data-testid="bulk-delete-all"
        :disabled="deleteAllDisabled"
        :title="stats.total > 0 ? `清空全部 ${stats.total} 项事项（会先确认）` : '清单已是空的'"
        @click="emit('delete-all')"
      >
        <span class="bulk-btn__icon" aria-hidden="true">
          <Trash2 :size="16" :stroke-width="1.9" />
        </span>
        <span class="bulk-btn__label">清空全部</span>
        <span class="bulk-btn__count" aria-hidden="true">{{ stats.total }}</span>
      </button>
    </div>

    <p class="bulk-note">
      <Info :size="12" aria-hidden="true" />
      <span>批量操作作用于<strong>全部事项</strong>，不受当前筛选影响；删除前会再确认。</span>
    </p>
  </section>
</template>

<style scoped>
.bulk-list {
  display: flex;
  flex-direction: column;
  gap: 6px;
  margin-top: 12px;
}

.bulk-btn {
  display: flex;
  align-items: center;
  gap: 9px;
  width: 100%;
  min-height: 40px;
  padding: 6px 9px;
  border: 1px solid transparent;
  border-radius: 12px;
  background: transparent;
  color: var(--ink-soft);
  font-size: 13px;
  font-weight: 600;
  letter-spacing: 0.02em;
  text-align: left;
  transition:
    background-color 0.18s ease,
    border-color 0.18s ease,
    color 0.18s ease,
    transform 0.18s ease;
}

.bulk-btn__icon {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 28px;
  height: 28px;
  flex: none;
  border-radius: 9px;
  background: rgba(23, 63, 52, 0.06);
  color: var(--forest);
  transition: background-color 0.18s ease, color 0.18s ease;
}

.bulk-btn__label {
  flex: 1;
  min-width: 0;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}

.bulk-btn__count {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  min-width: 24px;
  height: 21px;
  padding: 0 7px;
  border-radius: 999px;
  background: rgba(30, 43, 36, 0.055);
  color: var(--ink-mute);
  font-family: var(--font-latin);
  font-size: 11.5px;
  font-weight: 600;
  font-variant-numeric: tabular-nums;
  flex: none;
}

.bulk-btn:hover:not(:disabled) {
  background: rgba(23, 63, 52, 0.05);
  border-color: rgba(23, 63, 52, 0.08);
  color: var(--ink);
}

.bulk-btn:hover:not(:disabled) .bulk-btn__icon {
  background: rgba(23, 63, 52, 0.11);
}

.bulk-btn--danger {
  color: #8a4a32;
}

.bulk-btn--danger .bulk-btn__icon {
  background: rgba(176, 71, 49, 0.07);
  color: #a04a32;
}

.bulk-btn--danger:hover:not(:disabled) {
  background: #fbeee8;
  border-color: #f0d6cb;
  color: var(--danger-dark);
}

.bulk-btn--danger:hover:not(:disabled) .bulk-btn__icon {
  background: rgba(176, 71, 49, 0.13);
  color: var(--danger-dark);
}

.bulk-btn--strong {
  color: var(--danger-dark);
}

.bulk-btn--strong .bulk-btn__icon {
  background: rgba(176, 71, 49, 0.1);
}

.bulk-btn:disabled {
  opacity: 0.46;
  cursor: not-allowed;
}

.bulk-btn[data-loading='true'] {
  opacity: 0.8;
  cursor: wait;
}

.bulk-note {
  display: flex;
  align-items: flex-start;
  gap: 6px;
  margin: 12px 0 0;
  padding-top: 11px;
  border-top: 1px dashed var(--line);
  font-size: 11px;
  line-height: 1.7;
  color: var(--ink-mute);
  letter-spacing: 0.01em;
}

.bulk-note svg {
  flex: none;
  margin-top: 3px;
  color: var(--clay);
}

.bulk-note strong {
  color: var(--ink-soft);
  font-weight: 600;
  /* 「全部事项」四个字不拆行（390px 下避免被拆成「全部事 / 项」）；整句仍可正常流式换行 */
  white-space: nowrap;
}
</style>
