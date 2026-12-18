<script setup>
import { computed } from 'vue';
import { CircleCheck, CircleDashed, ListTodo, RefreshCw } from 'lucide-vue-next';

const props = defineProps({
  status: { type: String, default: 'all' },
  stats: { type: Object, required: true },
  statsReady: { type: Boolean, default: false },
  statsLoading: { type: Boolean, default: false },
  statsError: { type: String, default: '' },
});

const emit = defineEmits(['change', 'retry-stats']);

const options = [
  { value: 'all', label: '全部事项', short: '全部', icon: ListTodo },
  { value: 'pending', label: '待办中', short: '待办', icon: CircleDashed },
  { value: 'done', label: '已完成', short: '完成', icon: CircleCheck },
];

const counts = computed(() => ({
  all: props.stats.total,
  pending: props.stats.pending,
  done: props.stats.done,
}));
</script>

<template>
  <section class="side-card status-card" aria-labelledby="status-heading">
    <header class="side-head">
      <div>
        <p class="side-kicker">VIEW</p>
        <h2 id="status-heading" class="side-title">状态</h2>
      </div>
      <span class="side-meta">按进度查看</span>
    </header>

    <div class="status-list" role="group" aria-label="按状态筛选事项">
      <button
        v-for="option in options"
        :key="option.value"
        type="button"
        class="status-btn"
        :class="{ 'is-active': status === option.value }"
        :data-testid="`status-${option.value}`"
        :data-status="option.value"
        :aria-pressed="status === option.value"
        :title="`查看${option.label}`"
        @click="emit('change', option.value)"
      >
        <span class="status-btn__icon" aria-hidden="true">
          <component :is="option.icon" :size="17" :stroke-width="1.9" />
        </span>
        <span class="status-btn__label">{{ option.label }}</span>
        <span class="status-btn__count" :class="{ 'is-pending': !statsReady }">{{ counts[option.value] }}</span>
      </button>
    </div>

    <button
      v-if="statsError"
      type="button"
      class="side-retry"
      data-testid="stats-retry"
      @click="emit('retry-stats')"
    >
      <RefreshCw :size="12" aria-hidden="true" />
      统计没加载出来，点此重试
    </button>
  </section>
</template>

<style scoped>
.status-card {
  --side-accent: var(--forest);
}

.status-list {
  display: flex;
  flex-direction: column;
  gap: 5px;
  margin-top: 12px;
}

.status-btn {
  display: flex;
  align-items: center;
  gap: 10px;
  width: 100%;
  min-height: 44px;
  padding: 8px 10px;
  border: 1px solid transparent;
  border-radius: 13px;
  background: transparent;
  color: var(--ink-soft);
  font-size: 13.5px;
  font-weight: 600;
  letter-spacing: 0.03em;
  text-align: left;
  transition:
    background-color 0.18s ease,
    color 0.18s ease,
    border-color 0.18s ease,
    transform 0.18s ease;
}

.status-btn__icon {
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

.status-btn__label {
  flex: 1;
  min-width: 0;
}

.status-btn__count {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  min-width: 30px;
  height: 23px;
  padding: 0 8px;
  border-radius: 999px;
  background: rgba(23, 63, 52, 0.075);
  color: var(--ink-soft);
  font-family: var(--font-latin);
  font-size: 13px;
  font-weight: 600;
  font-variant-numeric: tabular-nums;
  letter-spacing: 0;
  transition: background-color 0.18s ease, color 0.18s ease;
}

.status-btn__count.is-pending {
  opacity: 0.55;
}

.status-btn:hover:not(.is-active) {
  background: rgba(23, 63, 52, 0.045);
  color: var(--ink);
  transform: translateX(1px);
}

.status-btn:hover:not(.is-active) .status-btn__icon {
  background: rgba(23, 63, 52, 0.1);
}

.status-btn.is-active {
  background: linear-gradient(135deg, #1c473b, #143a30);
  border-color: rgba(23, 63, 52, 0.3);
  color: #f9f4e7;
  box-shadow:
    0 1px 0 rgba(255, 255, 255, 0.1) inset,
    0 14px 24px -18px rgba(18, 48, 38, 0.8);
}

.status-btn.is-active .status-btn__icon {
  background: rgba(247, 241, 226, 0.14);
  color: #f4c9a2;
}

.status-btn.is-active .status-btn__count {
  background: rgba(247, 241, 226, 0.14);
  color: #fbf7ec;
}

.side-retry {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  margin-top: 10px;
  padding: 4px 2px;
  border: none;
  background: transparent;
  color: var(--danger-dark);
  font-size: 11.5px;
  font-weight: 600;
  border-radius: 6px;
}

.side-retry:hover {
  text-decoration: underline;
}

@media (max-width: 640px) {
  .status-list {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 6px;
    margin-top: 11px;
  }

  .status-btn {
    position: relative;
    flex-direction: column;
    justify-content: center;
    gap: 5px;
    min-height: 78px;
    padding: 10px 4px 8px;
    text-align: center;
    border-radius: 13px;
  }

  .status-btn:hover:not(.is-active) {
    transform: none;
  }

  .status-btn__label {
    flex: none;
    font-size: 12px;
    letter-spacing: 0.02em;
  }

  .status-btn__count {
    position: absolute;
    top: 6px;
    right: 6px;
    min-width: 22px;
    height: 19px;
    padding: 0 5px;
    font-size: 11px;
  }

  .status-btn.is-active .status-btn__count {
    background: rgba(247, 241, 226, 0.2);
  }
}
</style>
