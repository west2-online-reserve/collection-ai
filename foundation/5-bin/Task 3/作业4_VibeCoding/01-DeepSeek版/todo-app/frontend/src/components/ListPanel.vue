<script setup>
import { computed } from 'vue';
import {
  CircleAlert,
  LoaderCircle,
  RefreshCw,
  Search,
  X,
} from 'lucide-vue-next';
import ActiveFilters from './ActiveFilters.vue';
import EmptyState from './EmptyState.vue';
import TodoCard from './TodoCard.vue';
import PaginationBar from './PaginationBar.vue';

const props = defineProps({
  items: { type: Array, default: () => [] },
  total: { type: Number, default: 0 },
  page: { type: Number, default: 1 },
  pageSize: { type: Number, default: 6 },
  totalPages: { type: Number, default: 1 },
  loading: { type: Boolean, default: false },
  error: { type: String, default: '' },
  /** 列表错误类型：'validation' | 'connection' | 'other'（后端 msg 仍原样展示） */
  errorKind: { type: String, default: 'other' },
  filtersActive: { type: Boolean, default: false },
  status: { type: String, default: 'all' },
  tag: { type: String, default: null },
  keyword: { type: String, default: '' },
  searchInput: { type: String, default: '' },
  searchPending: { type: Boolean, default: false },
  itemBusy: { type: Object, default: () => ({}) },
  filteredEmpty: { type: Boolean, default: false },
  initialEmpty: { type: Boolean, default: false },
});

const emit = defineEmits([
  'update:search-input',
  'search-enter',
  'search-clear',
  'set-status',
  'remove-tag',
  'remove-keyword',
  'clear-filters',
  'retry',
  'page',
  'page-size',
  'toggle',
  'edit-tag',
  'delete',
  'focus-add',
]);

const showSkeleton = computed(() => props.loading && props.items.length === 0 && !props.error);
const isUpdating = computed(() => props.loading && props.items.length > 0);
const searching = computed(() => props.searchPending || (props.loading && props.searchInput.trim() !== ''));

/** 与后端 keyword 参数上限（100 字符）一致 */
const SEARCH_MAX_LENGTH = 100;

/** 错误态提示语按错误类型区分，避免把参数校验失败误导为「后端没启动 / 网络异常」。 */
const errorHint = computed(() => {
  if (props.errorKind === 'validation') return '请调整输入或筛选条件后重试。';
  if (props.errorKind === 'connection') return '请确认后端服务已启动、网络正常，然后重试。';
  return '请稍后重试；若问题持续，可刷新页面再试。';
});

const errorEyebrow = computed(() => {
  if (props.errorKind === 'validation') return 'CHECK YOUR INPUT';
  if (props.errorKind === 'connection') return 'CONNECTION LOST';
  return 'SOMETHING WENT WRONG';
});

const summaryText = computed(() => {
  if (props.error) return '清单暂时没有加载出来';
  if (props.loading && props.items.length === 0) return '正在加载清单…';
  if (props.total === 0) {
    return props.filtersActive ? '筛选后共 0 条' : '共 0 条 · 清单还是空的';
  }
  const from = (props.page - 1) * props.pageSize + 1;
  const to = Math.min(props.page * props.pageSize, props.total);
  return `${props.filtersActive ? '筛选后共' : '共'} ${props.total} 条 · 第 ${from}–${to} 条`;
});

const skeletonWidths = ['64%', '46%', '72%'];

/** 输入法组合态：搜索框的 Enter 在候选词确认期间 / 刚结束（keyCode 229）不应触发即时搜索。 */
let searchComposing = false;

function onSearchCompositionStart() {
  searchComposing = true;
}

function onSearchCompositionEnd() {
  searchComposing = false;
}

/** 按 Unicode 码点截断到 100 字符（maxlength 只约束键入，这里兜底粘贴 / 程序化赋值）。 */
function clampKeyword(value) {
  const text = String(value ?? '');
  if (text.length <= SEARCH_MAX_LENGTH) return text;
  return Array.from(text).slice(0, SEARCH_MAX_LENGTH).join('');
}

function onSearchInput(event) {
  const target = event.target;
  const raw = String(target?.value ?? '');
  const value = clampKeyword(raw);
  if (target && raw !== value) target.value = value;
  emit('update:search-input', value);
}

function onSearchKeydown(event) {
  const imeKey = event.isComposing || event.keyCode === 229 || searchComposing;
  if (event.key === 'Enter' && !imeKey) {
    event.preventDefault();
    emit('search-enter');
    return;
  }
  if (event.key === 'Escape' && !imeKey && (props.searchInput || props.keyword)) {
    event.preventDefault();
    event.stopPropagation();
    emit('search-clear');
  }
}
</script>

<template>
  <section id="list-panel" class="panel" aria-labelledby="list-heading" tabindex="-1">
    <header class="panel__head">
      <div class="panel__titles">
        <p class="eyebrow">
          <span class="eyebrow__line" aria-hidden="true"></span>
          YOUR LIST
        </p>
        <h2 id="list-heading" class="panel__title">清单明细</h2>
      </div>

      <div class="search" role="search" aria-label="搜索事项" :class="{ 'is-pending': searching }">
        <Search class="search__icon" :size="17" aria-hidden="true" />
        <label class="sr-only" for="search-input">搜索事项标题</label>
        <input
          id="search-input"
          class="search__input"
          data-testid="search-input"
          type="search"
          :value="searchInput"
          placeholder="搜索事项标题…"
          autocomplete="off"
          spellcheck="false"
          enterkeyhint="search"
          maxlength="100"
          aria-label="搜索事项标题"
          @compositionstart="onSearchCompositionStart"
          @compositionend="onSearchCompositionEnd"
          @input="onSearchInput"
          @keydown="onSearchKeydown"
        />
        <LoaderCircle
          v-if="searching"
          class="search__spinner spin"
          :size="15"
          aria-hidden="true"
        />
        <button
          v-if="searchInput.length > 0 || keyword"
          type="button"
          class="search__clear"
          data-testid="search-clear"
          aria-label="清空搜索"
          title="清空搜索"
          @click="emit('search-clear')"
        >
          <X :size="14" aria-hidden="true" />
        </button>
      </div>
    </header>

    <div class="panel__meta">
      <p class="list-summary" data-testid="list-summary" role="status" aria-live="polite">
        {{ summaryText }}
      </p>
      <div class="panel__meta-right">
        <span v-if="isUpdating" class="panel__busy" data-testid="list-updating">
          <LoaderCircle class="spin" :size="13" aria-hidden="true" />
          正在更新…
        </span>
        <span v-else-if="searchPending" class="panel__hint" data-testid="search-status">
          输入停顿后自动搜索…
        </span>
        <span v-else-if="keyword" class="panel__hint" data-testid="search-status">
          已搜索「{{ keyword }}」
        </span>
        <span v-else-if="!loading && !error && total > 0" class="panel__hint">按创建时间倒序</span>
      </div>
    </div>

    <ActiveFilters
      v-if="filtersActive"
      :status="status"
      :tag="tag"
      :keyword="keyword"
      :show-clear="!filteredEmpty"
      @clear-status="emit('set-status', 'all')"
      @clear-tag="emit('remove-tag')"
      @clear-keyword="emit('remove-keyword')"
      @clear-all="emit('clear-filters')"
    />

    <div
      class="list-region"
      :class="{ 'is-refreshing': isUpdating }"
      data-testid="todo-list"
      :aria-busy="loading ? 'true' : 'false'"
      :data-loading="loading ? 'true' : 'false'"
    >
      <div v-if="isUpdating" class="list-progress" aria-hidden="true"><span></span></div>

      <div v-if="showSkeleton" class="skeleton-list" aria-hidden="true" data-testid="list-skeleton">
        <div v-for="(width, index) in skeletonWidths" :key="index" class="skeleton-card">
          <span class="skeleton-card__check"></span>
          <div class="skeleton-card__body">
            <span class="sk-line skeleton-card__title" :style="{ width }"></span>
            <div class="skeleton-card__meta">
              <span class="sk-line skeleton-card__pill"></span>
              <span class="sk-line skeleton-card__time"></span>
            </div>
          </div>
          <span class="sk-line skeleton-card__action"></span>
        </div>
        <p class="sr-only" role="status">正在加载清单…</p>
      </div>

      <div v-else-if="error" class="error-state" role="alert" data-testid="error-state">
        <span class="error-state__icon" aria-hidden="true">
          <CircleAlert :size="26" :stroke-width="1.7" />
        </span>
        <p class="eyebrow error-state__eyebrow">{{ errorEyebrow }}</p>
        <h3 class="error-state__title">清单暂时没有加载出来</h3>
        <p class="error-state__message" data-testid="error-message">{{ error }}</p>
        <p class="error-state__hint" data-testid="error-hint">{{ errorHint }}</p>
        <button
          type="button"
          class="btn btn--primary error-state__retry"
          data-testid="retry-load"
          @click="emit('retry')"
        >
          <RefreshCw :size="15" aria-hidden="true" />
          重新加载
        </button>
      </div>

      <EmptyState
        v-else-if="filteredEmpty"
        kind="filtered"
        @clear-filters="emit('clear-filters')"
      />
      <EmptyState v-else-if="initialEmpty" kind="initial" @focus-add="emit('focus-add')" />

      <TransitionGroup v-else name="card" tag="div" class="todo-cards">
        <TodoCard
          v-for="todo in items"
          :key="todo.id"
          :todo="todo"
          :busy="itemBusy[todo.id] || null"
          @toggle="emit('toggle', $event)"
          @edit-tag="emit('edit-tag', $event)"
          @delete="emit('delete', $event)"
        />
      </TransitionGroup>
    </div>

    <PaginationBar
      :page="page"
      :page-size="pageSize"
      :total="total"
      :total-pages="totalPages"
      @page="emit('page', $event)"
      @page-size="emit('page-size', $event)"
    />
  </section>
</template>

<style scoped>
.panel {
  grid-area: list;
  position: relative;
  min-width: 0;
  padding: clamp(18px, 2.4vw, 30px) clamp(16px, 2.4vw, 30px) clamp(16px, 2vw, 24px);
  border-radius: var(--radius-lg);
  background:
    radial-gradient(90% 55% at 100% 0%, rgba(233, 153, 95, 0.07), transparent 62%),
    linear-gradient(180deg, #fdfbf6 0%, #fbf8f1 100%);
  border: 1px solid rgba(224, 214, 196, 0.9);
  box-shadow:
    0 1px 0 rgba(255, 255, 255, 0.85) inset,
    0 28px 54px -40px rgba(58, 44, 22, 0.5);
}

.panel:focus {
  outline: none;
}

.panel__head {
  display: flex;
  align-items: flex-end;
  justify-content: space-between;
  gap: 16px;
}

.panel__titles {
  min-width: 0;
}

.panel__titles .eyebrow {
  margin-bottom: 6px;
}

.panel__title {
  margin: 0;
  font-family: var(--font-serif);
  font-size: clamp(22px, 2.1vw, 27px);
  font-weight: 700;
  line-height: 1.2;
  letter-spacing: 0.08em;
  color: var(--forest);
  white-space: nowrap;
}

.search {
  position: relative;
  display: flex;
  align-items: center;
  flex: 0 1 292px;
  min-width: 0;
  height: 42px;
  padding: 0 8px 0 36px;
  border-radius: 13px;
  border: 1px solid var(--line-strong);
  background: var(--card-raised);
  box-shadow: 0 1px 0 rgba(255, 255, 255, 0.8) inset;
  transition:
    border-color 0.18s ease,
    box-shadow 0.18s ease,
    background-color 0.18s ease;
}

.search:hover {
  border-color: #c5b79d;
}

.search:focus-within {
  border-color: var(--clay);
  background: #fffefa;
  box-shadow: 0 0 0 3px rgba(196, 98, 58, 0.15);
}

.search__icon {
  position: absolute;
  left: 13px;
  top: 50%;
  transform: translateY(-50%);
  color: var(--ink-mute);
  pointer-events: none;
  transition: color 0.18s ease;
}

.search:focus-within .search__icon,
.search.is-pending .search__icon {
  color: var(--clay);
}

.search__input {
  flex: 1;
  min-width: 0;
  height: 100%;
  padding: 0 2px;
  border: none;
  background: transparent;
  color: var(--ink);
  font-size: 13.5px;
  font-weight: 500;
  letter-spacing: 0.01em;
  outline: none;
  appearance: none;
  -webkit-appearance: none;
}

.search__input::-webkit-search-cancel-button,
.search__input::-webkit-search-decoration {
  -webkit-appearance: none;
  appearance: none;
  display: none;
}

.search__input::placeholder {
  color: #97998d;
  font-weight: 400;
}

.search__spinner {
  flex: none;
  color: var(--clay);
  margin-right: 2px;
}

.search__clear {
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

.search__clear:hover {
  background: #f0e9db;
  color: var(--ink);
}

.panel__meta {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px 14px;
  flex-wrap: wrap;
  margin-top: 12px;
  min-height: 20px;
}

.list-summary {
  margin: 0;
  font-size: 12px;
  font-weight: 600;
  letter-spacing: 0.03em;
  color: var(--ink-soft);
  font-variant-numeric: tabular-nums;
}

.panel__meta-right {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  min-height: 18px;
  font-size: 11px;
  letter-spacing: 0.02em;
  color: var(--ink-mute);
}

.panel__busy {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  color: var(--clay-dark);
  font-weight: 600;
}

.panel__hint {
  overflow-wrap: anywhere;
}

.list-region {
  position: relative;
  margin-top: 14px;
  min-height: 96px;
}

.list-progress {
  position: absolute;
  top: -8px;
  left: 0;
  right: 0;
  height: 3px;
  border-radius: 3px;
  background: rgba(23, 63, 52, 0.07);
  overflow: hidden;
  z-index: 2;
}

.list-progress span {
  display: block;
  width: 36%;
  height: 100%;
  border-radius: 3px;
  background: linear-gradient(90deg, transparent, var(--clay), transparent);
  animation: progress-slide 1.05s ease-in-out infinite;
}

.todo-cards {
  display: flex;
  flex-direction: column;
  gap: 10px;
}

/* ---------- 骨架屏 ---------- */
.skeleton-list {
  display: flex;
  flex-direction: column;
  gap: 10px;
}

.skeleton-card {
  display: flex;
  align-items: flex-start;
  gap: 12px;
  padding: 17px 16px 17px 20px;
  border-radius: 16px;
  border: 1px solid #eee6d7;
  background: #fffdf9;
}

.skeleton-card__check {
  width: 27px;
  height: 27px;
  flex: none;
  border-radius: 50%;
  background: #eee7d9;
  animation: shimmer 1.4s ease-in-out infinite;
}

.skeleton-card__body {
  flex: 1;
  min-width: 0;
}

.skeleton-card__meta {
  display: flex;
  align-items: center;
  gap: 10px;
  margin-top: 12px;
}

.skeleton-card__action {
  width: 46px;
  height: 16px;
  flex: none;
  margin-top: 5px;
}

.sk-line {
  display: block;
  height: 12px;
  border-radius: 6px;
  background: linear-gradient(90deg, #efe8da 25%, #f8f3e9 42%, #efe8da 60%);
  background-size: 300% 100%;
  animation: shimmer 1.5s ease-in-out infinite;
}

.skeleton-card__title {
  height: 15px;
  border-radius: 7px;
}

.skeleton-card__pill {
  width: 58px;
  height: 20px;
  border-radius: 999px;
}

.skeleton-card__time {
  width: 96px;
  height: 10px;
}

/* ---------- 错误态 ---------- */
.error-state {
  display: flex;
  flex-direction: column;
  align-items: center;
  text-align: center;
  padding: 26px 16px 30px;
}

.error-state__icon {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 62px;
  height: 62px;
  margin-bottom: 12px;
  border-radius: 50%;
  background: var(--danger-soft);
  border: 1px dashed #e4bdb2;
  color: var(--danger);
}

.error-state__eyebrow {
  margin: 0 0 8px;
  color: var(--danger);
}

.error-state__title {
  margin: 0;
  font-family: var(--font-serif);
  font-size: 21px;
  font-weight: 700;
  letter-spacing: 0.04em;
  color: var(--forest);
}

.error-state__message {
  max-width: 32em;
  margin: 10px 0 0;
  font-size: 13px;
  font-weight: 600;
  line-height: 1.7;
  color: var(--danger-dark);
  overflow-wrap: anywhere;
}

.error-state__hint {
  margin: 5px 0 0;
  font-size: 11.5px;
  line-height: 1.8;
  color: var(--ink-mute);
}

.error-state__retry {
  margin-top: 16px;
  min-height: 42px;
}

@keyframes shimmer {
  0% {
    background-position: 100% 0;
  }
  100% {
    background-position: 0 0;
  }
}

@keyframes progress-slide {
  0% {
    transform: translateX(-110%);
  }
  100% {
    transform: translateX(320%);
  }
}

@media (max-width: 720px) {
  .panel__head {
    flex-direction: column;
    align-items: stretch;
    gap: 14px;
  }

  .search {
    flex: 1 1 auto;
    width: 100%;
    height: 44px;
  }

  .search__input {
    font-size: 16px;
  }
}

@media (max-width: 520px) {
  .panel {
    border-radius: 20px;
    padding: 16px 12px 14px;
  }

  .panel__title {
    font-size: 22px;
  }

  .list-region {
    margin-top: 12px;
  }

  .skeleton-card {
    padding: 14px 10px 14px 16px;
  }

  .skeleton-card__action {
    display: none;
  }
}
</style>
