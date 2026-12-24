<script setup>
import { computed, onBeforeUnmount, onMounted, reactive, ref, watch } from 'vue'
import { ApiError, todoApi } from './api'
import ConfirmDialog from './components/ConfirmDialog.vue'
import PaginationBar from './components/PaginationBar.vue'
import TagDialog from './components/TagDialog.vue'
import ToastMessage from './components/ToastMessage.vue'
import TodoForm from './components/TodoForm.vue'
import TodoItem from './components/TodoItem.vue'

const PRESET_TAGS = ['学习', '生活', '紧急']
const STATUS_TABS = [
  { value: 'all', label: '全部' },
  { value: 'pending', label: '待办' },
  { value: 'completed', label: '已完成' },
]

const now = new Date()
const todayLabel = new Intl.DateTimeFormat('zh-CN', {
  month: 'long',
  day: 'numeric',
  weekday: 'long',
}).format(now)
const todayIso = [
  now.getFullYear(),
  String(now.getMonth() + 1).padStart(2, '0'),
  String(now.getDate()).padStart(2, '0'),
].join('-')

const filters = reactive({
  status: 'all',
  keyword: '',
  tag: '',
  page: 1,
  pageSize: 10,
})

const searchInput = ref('')
const items = ref([])
const total = ref(0)
const totalPages = ref(0)
const loading = ref(false)
const loadError = ref('')
const tags = ref([])
const actionPending = ref(false)
const formResetSignal = ref(0)

const toast = ref(null)
const confirmState = reactive({
  open: false,
  title: '',
  message: '',
  confirmLabel: '确认',
  danger: false,
})
const tagEditor = reactive({
  open: false,
  todo: null,
})

let confirmAction = null
let listRequestId = 0
let searchTimer = null
let toastTimer = null

const hasQueryFilters = computed(() => filters.keyword !== '' || filters.tag !== '')
const isFiltered = computed(() => filters.status !== 'all' || hasQueryFilters.value)
const initialLoading = computed(() => loading.value && items.value.length === 0)

const tagSuggestions = computed(() => {
  const names = tags.value.map((item) => item.name)
  return Array.from(new Set([...PRESET_TAGS, ...names]))
})

const emptyContent = computed(() => {
  if (hasQueryFilters.value) {
    return {
      title: '没有找到匹配的事项',
      text: '换个关键词，或者清除搜索与标签筛选后再看看。',
      action: 'clear',
      actionLabel: '清除搜索和标签',
    }
  }
  if (filters.status === 'pending') {
    return {
      title: '待办已经清空',
      text: '当前没有未完成的事项。可以添加新事项，或者查看全部内容。',
      action: 'all',
      actionLabel: '查看全部事项',
    }
  }
  if (filters.status === 'completed') {
    return {
      title: '还没有已完成的事项',
      text: '完成一件事后，它会出现在这里。',
      action: 'pending',
      actionLabel: '查看待办事项',
    }
  }
  return {
    title: '清单还是空的',
    text: '添加第一条事项，给今天一个清晰的开始。',
    action: null,
    actionLabel: '',
  }
})

function friendlyError(error) {
  if (error instanceof ApiError) return error.message
  return '操作失败，请稍后重试。'
}

function displayTitle(title, maxLength = 22) {
  return title.length > maxLength ? `${title.slice(0, maxLength)}…` : title
}

function showToast(message, type = 'success') {
  if (toastTimer) clearTimeout(toastTimer)
  toast.value = { id: `${Date.now()}-${Math.random()}`, message, type }
  toastTimer = setTimeout(
    () => {
      toast.value = null
    },
    type === 'error' ? 5000 : 3200,
  )
}

function dismissToast() {
  if (toastTimer) clearTimeout(toastTimer)
  toast.value = null
}

async function loadTodos() {
  const requestId = ++listRequestId
  loading.value = true
  loadError.value = ''
  try {
    const data = await todoApi.list({ ...filters })
    if (requestId !== listRequestId) return

    // 删除后当前页可能已超出范围，自动退回最后一页并重新加载。
    if (data.total_pages === 0 && data.page !== 1) {
      filters.page = 1
      return
    }
    if (data.total_pages > 0 && data.page > data.total_pages) {
      filters.page = data.total_pages
      return
    }

    items.value = data.items
    total.value = data.total
    totalPages.value = data.total_pages
  } catch (error) {
    if (requestId !== listRequestId) return
    items.value = []
    total.value = 0
    totalPages.value = 0
    loadError.value = friendlyError(error)
  } finally {
    if (requestId === listRequestId) loading.value = false
  }
}

async function loadTags() {
  try {
    const result = await todoApi.tags()
    tags.value = result
    if (filters.tag && !result.some((item) => item.name === filters.tag)) {
      filters.tag = ''
      filters.page = 1
    }
  } catch (error) {
    // 列表请求会单独展示连接错误；这里保留已有标签，不中断主流程。
    console.error('加载标签失败', error)
  }
}

async function refreshData() {
  await loadTags()
  await loadTodos()
}

watch(
  () => [filters.status, filters.keyword, filters.tag, filters.page, filters.pageSize],
  () => {
    loadTodos()
  },
)

watch(searchInput, (value) => {
  if (searchTimer) clearTimeout(searchTimer)
  if (value.trim() === filters.keyword) return
  searchTimer = setTimeout(applyKeywordSearch, 320)
})

function applyKeywordSearch() {
  if (searchTimer) {
    clearTimeout(searchTimer)
    searchTimer = null
  }
  const next = searchInput.value.trim()
  if (next === filters.keyword) return
  filters.keyword = next
  filters.page = 1
}

function submitSearch() {
  applyKeywordSearch()
}

function clearSearch() {
  searchInput.value = ''
  applyKeywordSearch()
}

function clearFilterQuery() {
  if (searchTimer) {
    clearTimeout(searchTimer)
    searchTimer = null
  }
  searchInput.value = ''
  if (!filters.keyword && !filters.tag && filters.page === 1) return
  filters.keyword = ''
  filters.tag = ''
  filters.page = 1
}

function setStatus(status) {
  if (filters.status === status) return
  filters.status = status
  filters.page = 1
}

function onTagFilterChange(event) {
  const next = event.target.value
  if (next === filters.tag) return
  filters.tag = next
  filters.page = 1
}

function setPage(page) {
  if (page < 1 || page > totalPages.value || page === filters.page) return
  filters.page = page
}

function setPageSize(size) {
  if (filters.pageSize === size) return
  filters.pageSize = size
  filters.page = 1
}

function handleEmptyAction() {
  const action = emptyContent.value.action
  if (action === 'clear') clearFilterQuery()
  else if (action === 'all') setStatus('all')
  else if (action === 'pending') setStatus('pending')
}

async function runAction(action) {
  if (actionPending.value) return false
  actionPending.value = true
  try {
    await action()
    return true
  } catch (error) {
    showToast(friendlyError(error), 'error')
    return false
  } finally {
    actionPending.value = false
  }
}

async function createTodo(payload) {
  if (actionPending.value) return
  actionPending.value = true
  try {
    const created = await todoApi.create(payload)
    formResetSignal.value += 1

    // 清掉筛选并回到第一页，确保刚添加的事项一定可见。
    if (searchTimer) {
      clearTimeout(searchTimer)
      searchTimer = null
    }
    searchInput.value = ''
    filters.status = 'all'
    filters.keyword = ''
    filters.tag = ''
    filters.page = 1

    await refreshData()
    showToast(`已添加“${displayTitle(created.title)}”`)
  } catch (error) {
    showToast(friendlyError(error), 'error')
  } finally {
    actionPending.value = false
  }
}

async function toggleTodo(todo) {
  await runAction(async () => {
    const updated = await todoApi.setStatus(todo.id, !todo.completed)
    await refreshData()
    showToast(updated.completed ? '已标记为已完成' : '已恢复为待办')
  })
}

function openTagEditor(todo) {
  if (actionPending.value) return
  tagEditor.todo = todo
  tagEditor.open = true
}

function closeTagEditor() {
  if (actionPending.value) return
  tagEditor.open = false
}

async function saveTag(tag) {
  if (actionPending.value || !tagEditor.todo) return
  actionPending.value = true
  try {
    await todoApi.setTag(tagEditor.todo.id, tag)
    tagEditor.open = false
    await refreshData()
    showToast(tag === null ? '已清除标签' : `标签已更新为“${tag}”`)
  } catch (error) {
    tagEditor.open = false
    showToast(friendlyError(error), 'error')
  } finally {
    actionPending.value = false
  }
}

function askConfirm({ title, message, confirmLabel, danger = false, action }) {
  if (actionPending.value) return
  confirmAction = action
  Object.assign(confirmState, {
    open: true,
    title,
    message,
    confirmLabel,
    danger,
  })
}

function closeConfirm() {
  if (actionPending.value) return
  confirmState.open = false
  confirmAction = null
}

async function handleConfirm() {
  if (!confirmAction || actionPending.value) return
  const action = confirmAction
  await runAction(action)
  confirmState.open = false
  confirmAction = null
}

function requestDelete(todo) {
  askConfirm({
    title: '删除这条事项？',
    message: `“${displayTitle(todo.title, 30)}”将从清单中移除。它会保留在数据库里并带上删除标记，但之后不会再出现在查询、筛选或批量操作中。`,
    confirmLabel: '删除事项',
    danger: true,
    action: async () => {
      await todoApi.remove(todo.id)
      await refreshData()
      showToast('已删除事项')
    },
  })
}

function requestBulkStatus(completed) {
  askConfirm({
    title: completed ? '把全部待办事项设为已完成？' : '把全部已完成事项设为待办？',
    message: completed
      ? '所有未完成的事项都会标记为已完成，包括当前筛选和分页之外的数据。'
      : '所有已完成的事项都会恢复为待办，包括当前筛选和分页之外的数据。',
    confirmLabel: completed ? '全部标为已完成' : '全部恢复为待办',
    danger: false,
    action: async () => {
      const { updated_count: updatedCount } = await todoApi.setAllStatus(completed)
      await refreshData()
      if (updatedCount === 0) {
        showToast('没有需要修改的事项', 'info')
      } else if (completed) {
        showToast(`已将 ${updatedCount} 条事项标为已完成`)
      } else {
        showToast(`已将 ${updatedCount} 条事项恢复为待办`)
      }
    },
  })
}

function requestBulkDelete(status) {
  const scopes = {
    completed: {
      title: '删除全部已完成事项？',
      description: '所有已完成事项',
      confirmLabel: '删除已完成',
    },
    pending: {
      title: '删除全部待办事项？',
      description: '所有待办事项',
      confirmLabel: '删除待办',
    },
    all: {
      title: '删除清单中的全部事项？',
      description: '所有事项（无论待办还是已完成）',
      confirmLabel: '删除全部事项',
    },
  }
  const scope = scopes[status]

  askConfirm({
    title: scope.title,
    message: `${scope.description}都会被移出清单，包括当前筛选和分页之外的数据。这是逻辑删除：不会物理清空数据库，但它们之后不会再出现在任何查询结果中。`,
    confirmLabel: scope.confirmLabel,
    danger: true,
    action: async () => {
      const { deleted_count: deletedCount } = await todoApi.removeByStatus(status)
      await refreshData()
      showToast(
        deletedCount === 0 ? '没有需要删除的事项' : `已删除 ${deletedCount} 条事项`,
        deletedCount === 0 ? 'info' : 'success',
      )
    },
  })
}

onMounted(() => {
  refreshData()
})

onBeforeUnmount(() => {
  if (searchTimer) clearTimeout(searchTimer)
  if (toastTimer) clearTimeout(toastTimer)
})
</script>

<template>
  <div class="page">
    <header class="masthead">
      <div class="brand-block">
        <div class="brand-mark" aria-hidden="true">
          <svg width="25" height="25" viewBox="0 0 32 32" fill="none">
            <path
              d="M8.5 16.6l5.1 5 9.9-11.4"
              stroke="currentColor"
              stroke-width="3"
              stroke-linecap="round"
              stroke-linejoin="round"
            />
          </svg>
          <span class="brand-spark"></span>
        </div>
        <div>
          <p class="eyebrow">MY DAY · TODO</p>
          <h1>待办清单</h1>
          <p class="tagline">把想做的事写下来，一件一件完成。</p>
        </div>
      </div>

      <time class="today-pill" :datetime="todayIso">
        <svg width="15" height="15" viewBox="0 0 24 24" fill="none" aria-hidden="true">
          <rect
            x="4"
            y="5.5"
            width="16"
            height="14.5"
            rx="3"
            stroke="currentColor"
            stroke-width="1.7"
          />
          <path
            d="M4 10h16M8.5 3.5v4M15.5 3.5v4"
            stroke="currentColor"
            stroke-width="1.7"
            stroke-linecap="round"
          />
        </svg>
        <span>{{ todayLabel }}</span>
      </time>
    </header>

    <div class="layout">
      <aside class="sidebar">
        <TodoForm
          :suggestions="tagSuggestions"
          :submitting="actionPending"
          :reset-signal="formResetSignal"
          @submit="createTodo"
        />

        <div class="tip-card">
          <span class="tip-icon" aria-hidden="true">
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none">
              <path
                d="M9.2 18h5.6M10.2 21h3.6M12 3a6 6 0 0 0-3.7 10.7c.7.6 1.1 1.4 1.2 2.3h5c.1-.9.5-1.7 1.2-2.3A6 6 0 0 0 12 3z"
                stroke="currentColor"
                stroke-width="1.7"
                stroke-linecap="round"
                stroke-linejoin="round"
              />
            </svg>
          </span>
          <div>
            <p class="tip-title">小提示</p>
            <p>
              点击圆圈即可完成，标签随时可改。删除只写入标记，不会真正清空数据表。
            </p>
          </div>
        </div>
      </aside>

      <main class="board" aria-labelledby="board-heading">
        <div class="loading-strip" :class="{ active: loading }" aria-hidden="true"></div>

        <header class="board-head">
          <div>
            <p class="board-kicker">YOUR LIST</p>
            <h2 id="board-heading">事项清单</h2>
          </div>
          <p class="count" aria-live="polite">
            <template v-if="isFiltered">筛选结果 <strong>{{ total }}</strong> 条</template>
            <template v-else>共 <strong>{{ total }}</strong> 条</template>
          </p>
        </header>

        <div class="status-tabs" role="group" aria-label="按完成状态筛选">
          <button
            v-for="tab in STATUS_TABS"
            :key="tab.value"
            type="button"
            class="tab-button"
            :class="{ active: filters.status === tab.value }"
            :aria-pressed="filters.status === tab.value"
            @click="setStatus(tab.value)"
          >
            {{ tab.label }}
          </button>
        </div>

        <div class="query-row">
          <form class="search-box" role="search" @submit.prevent="submitSearch">
            <span class="search-icon" aria-hidden="true">
              <svg width="16" height="16" viewBox="0 0 24 24" fill="none">
                <circle cx="10.8" cy="10.8" r="6.3" stroke="currentColor" stroke-width="1.8" />
                <path
                  d="M15.6 15.6L20 20"
                  stroke="currentColor"
                  stroke-width="1.8"
                  stroke-linecap="round"
                />
              </svg>
            </span>
            <label class="sr-only" for="todo-search">搜索事项</label>
            <input
              id="todo-search"
              v-model="searchInput"
              type="search"
              name="keyword"
              maxlength="100"
              placeholder="搜索标题或描述…"
              autocomplete="off"
            />
            <button
              v-if="searchInput"
              type="button"
              class="search-clear"
              aria-label="清空搜索"
              title="清空搜索"
              @click="clearSearch"
            >
              <svg width="14" height="14" viewBox="0 0 24 24" fill="none" aria-hidden="true">
                <path
                  d="M6.5 6.5l11 11M17.5 6.5l-11 11"
                  stroke="currentColor"
                  stroke-width="2"
                  stroke-linecap="round"
                />
              </svg>
            </button>
          </form>

          <label class="tag-select">
            <span class="sr-only">按标签筛选</span>
            <span class="tag-select-icon" aria-hidden="true">
              <svg width="15" height="15" viewBox="0 0 24 24" fill="none">
                <path
                  d="M20.6 13.2l-7.4 7.4a2 2 0 0 1-1.4.6H4.5a1 1 0 0 1-1-1v-7.3a2 2 0 0 1 .6-1.4l7.4-7.4a2 2 0 0 1 2.8 0l6.3 6.3a2 2 0 0 1 0 2.8z"
                  stroke="currentColor"
                  stroke-width="1.7"
                  stroke-linejoin="round"
                />
                <circle cx="8.2" cy="8.2" r="1.3" fill="currentColor" />
              </svg>
            </span>
            <select :value="filters.tag" @change="onTagFilterChange">
              <option value="">全部标签</option>
              <option v-for="item in tags" :key="item.name" :value="item.name">
                {{ item.name }}（{{ item.count }}）
              </option>
            </select>
            <svg class="chevron" width="12" height="12" viewBox="0 0 24 24" fill="none" aria-hidden="true">
              <path
                d="M6 9l6 6 6-6"
                stroke="currentColor"
                stroke-width="2"
                stroke-linecap="round"
                stroke-linejoin="round"
              />
            </svg>
          </label>

          <button
            v-if="hasQueryFilters"
            type="button"
            class="clear-link"
            @click="clearFilterQuery"
          >
            清除筛选
          </button>
        </div>

        <div class="bulk-bar" aria-label="批量操作">
          <span class="bulk-label">批量操作</span>
          <div class="bulk-actions">
            <button
              type="button"
              class="bulk-button"
              :disabled="actionPending"
              @click="requestBulkStatus(true)"
            >
              全部标为已完成
            </button>
            <button
              type="button"
              class="bulk-button"
              :disabled="actionPending"
              @click="requestBulkStatus(false)"
            >
              全部恢复为待办
            </button>
            <span class="bulk-divider" aria-hidden="true"></span>
            <button
              type="button"
              class="bulk-button is-danger"
              :disabled="actionPending"
              @click="requestBulkDelete('completed')"
            >
              删除已完成
            </button>
            <button
              type="button"
              class="bulk-button is-danger"
              :disabled="actionPending"
              @click="requestBulkDelete('pending')"
            >
              删除待办
            </button>
            <button
              type="button"
              class="bulk-button is-danger"
              :disabled="actionPending"
              @click="requestBulkDelete('all')"
            >
              删除全部
            </button>
          </div>
          <span class="bulk-scope">作用于全部未删除事项，不受筛选影响</span>
        </div>

        <div v-if="loadError" class="state-panel error-panel" role="alert">
          <div class="state-icon error-icon" aria-hidden="true">
            <svg width="24" height="24" viewBox="0 0 24 24" fill="none">
              <path
                d="M12 3.8l8.3 14.4a1.4 1.4 0 0 1-1.2 2H4.9a1.4 1.4 0 0 1-1.2-2L12 3.8zM12 9.5v4.3M12 17h.01"
                stroke="currentColor"
                stroke-width="1.8"
                stroke-linecap="round"
                stroke-linejoin="round"
              />
            </svg>
          </div>
          <h3>事项加载失败</h3>
          <p>{{ loadError }}</p>
          <button type="button" class="btn btn-secondary" :disabled="loading" @click="refreshData">
            {{ loading ? '正在重试…' : '重新加载' }}
          </button>
        </div>

        <div v-else-if="initialLoading" class="skeleton-list" aria-label="正在加载事项" aria-busy="true">
          <div v-for="n in 3" :key="n" class="skeleton-row">
            <span class="skeleton-circle"></span>
            <div class="skeleton-lines">
              <span class="skeleton-line line-title"></span>
              <span class="skeleton-line line-text"></span>
              <span class="skeleton-line line-meta"></span>
            </div>
          </div>
        </div>

        <div v-else-if="items.length === 0" class="empty-state">
          <div class="empty-art" aria-hidden="true">
            <svg width="92" height="92" viewBox="0 0 96 96" fill="none">
              <circle cx="48" cy="48" r="44" fill="var(--accent-soft)" />
              <rect
                x="28"
                y="20"
                width="40"
                height="56"
                rx="10"
                fill="var(--surface)"
                stroke="var(--line)"
                stroke-width="2"
              />
              <path
                d="M37 34h22M37 43h16M37 52h12"
                stroke="var(--faint)"
                stroke-width="2.4"
                stroke-linecap="round"
              />
              <circle cx="64" cy="65" r="13" fill="var(--accent)" />
              <path
                d="M58.3 65.3l3.8 3.7 7.3-8.2"
                stroke="#fffdf8"
                stroke-width="2.5"
                stroke-linecap="round"
                stroke-linejoin="round"
              />
            </svg>
          </div>
          <h3>{{ emptyContent.title }}</h3>
          <p>{{ emptyContent.text }}</p>
          <button
            v-if="emptyContent.action"
            type="button"
            class="btn btn-secondary empty-action"
            @click="handleEmptyAction"
          >
            {{ emptyContent.actionLabel }}
          </button>
        </div>

        <ul v-else class="todo-list" :class="{ 'is-refreshing': loading }" :aria-busy="loading">
          <TodoItem
            v-for="todo in items"
            :key="todo.id"
            :todo="todo"
            :busy="actionPending"
            @toggle="toggleTodo"
            @edit-tag="openTagEditor"
            @delete="requestDelete"
          />
        </ul>

        <PaginationBar
          v-if="total > 0 && !loadError"
          :page="filters.page"
          :total-pages="totalPages"
          :total="total"
          :page-size="filters.pageSize"
          @page-change="setPage"
          @page-size-change="setPageSize"
        />
      </main>
    </div>

    <footer class="page-footer">
      <span>FastAPI</span>
      <span>Vue 3</span>
      <span>SQLite · 全部数据保存在本机</span>
    </footer>

    <ConfirmDialog
      :open="confirmState.open"
      :title="confirmState.title"
      :message="confirmState.message"
      :confirm-label="confirmState.confirmLabel"
      :danger="confirmState.danger"
      :busy="actionPending"
      @confirm="handleConfirm"
      @cancel="closeConfirm"
    />

    <TagDialog
      :open="tagEditor.open"
      :todo="tagEditor.todo"
      :suggestions="tagSuggestions"
      :busy="actionPending"
      @save="saveTag"
      @cancel="closeTagEditor"
    />

    <ToastMessage :toast="toast" @dismiss="dismissToast" />
  </div>
</template>

<style scoped>
.page {
  width: min(1140px, 100%);
  margin: 0 auto;
  padding: 36px clamp(16px, 4vw, 40px) 40px;
}

.masthead {
  display: flex;
  align-items: flex-end;
  justify-content: space-between;
  gap: 20px;
  margin-bottom: 28px;
  padding: 0 4px;
}

.brand-block {
  display: flex;
  align-items: center;
  gap: 15px;
  min-width: 0;
}

.brand-mark {
  position: relative;
  display: grid;
  flex: 0 0 auto;
  place-items: center;
  width: 48px;
  height: 48px;
  border-radius: 15px;
  background: var(--accent);
  color: #fffdf8;
  box-shadow: 0 12px 22px -13px rgba(31, 76, 59, 0.9);
}

.brand-spark {
  position: absolute;
  top: -3px;
  right: -3px;
  width: 12px;
  height: 12px;
  border: 2px solid var(--bg);
  border-radius: 50%;
  background: #d49c52;
}

.eyebrow {
  margin-bottom: 3px;
  color: var(--accent);
  font-size: 10.5px;
  font-weight: 800;
  letter-spacing: 0.18em;
}

h1 {
  color: var(--ink);
  font-size: clamp(34px, 4.5vw, 46px);
  font-weight: 800;
  line-height: 1.12;
  letter-spacing: -0.04em;
}

.tagline {
  margin-top: 7px;
  color: var(--muted);
  font-size: 13.5px;
}

.today-pill {
  display: inline-flex;
  flex: 0 0 auto;
  align-items: center;
  gap: 7px;
  padding: 9px 14px;
  border: 1px solid rgba(226, 218, 205, 0.9);
  border-radius: 999px;
  background: rgba(255, 253, 248, 0.72);
  color: var(--ink-soft);
  font-size: 12.5px;
  font-weight: 650;
  white-space: nowrap;
  box-shadow: var(--shadow-sm);
  backdrop-filter: blur(8px);
}

.today-pill svg {
  color: var(--accent);
}

.layout {
  display: grid;
  grid-template-columns: minmax(280px, 340px) minmax(0, 1fr);
  align-items: start;
  gap: 26px;
}

.sidebar {
  position: sticky;
  top: 24px;
  display: flex;
  flex-direction: column;
  gap: 14px;
  min-width: 0;
}

.tip-card {
  display: flex;
  align-items: flex-start;
  gap: 11px;
  padding: 15px 16px;
  border: 1px dashed #d6cbb9;
  border-radius: 17px;
  background: rgba(255, 253, 248, 0.42);
  color: var(--muted);
  font-size: 12px;
  line-height: 1.68;
}

.tip-icon {
  display: grid;
  flex: 0 0 auto;
  place-items: center;
  width: 29px;
  height: 29px;
  border-radius: 9px;
  background: var(--amber-soft);
  color: var(--amber);
}

.tip-title {
  margin-bottom: 1px;
  color: var(--ink-soft);
  font-size: 12px;
  font-weight: 750;
}

.board {
  position: relative;
  min-width: 0;
  padding: 24px 24px 20px;
  overflow: hidden;
  border: 1px solid rgba(226, 218, 205, 0.9);
  border-radius: var(--radius-lg);
  background: var(--surface);
  box-shadow: var(--shadow-md);
}

.loading-strip {
  position: absolute;
  inset: 0 0 auto 0;
  height: 3px;
  overflow: hidden;
  opacity: 0;
  transition: opacity 160ms ease;
}

.loading-strip::after {
  content: '';
  position: absolute;
  inset: 0 auto 0 0;
  width: 36%;
  background: linear-gradient(90deg, transparent, var(--accent), transparent);
  transform: translateX(-120%);
}

.loading-strip.active {
  opacity: 1;
}

.loading-strip.active::after {
  animation: loading-slide 1.15s ease-in-out infinite;
}

.board-head {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 16px;
  margin-bottom: 18px;
  padding-top: 2px;
}

.board-kicker {
  margin-bottom: 3px;
  color: var(--faint);
  font-size: 10px;
  font-weight: 800;
  letter-spacing: 0.17em;
}

h2 {
  color: var(--ink);
  font-size: 24px;
  font-weight: 790;
  line-height: 1.25;
  letter-spacing: -0.025em;
}

.count {
  flex: 0 0 auto;
  margin-top: 4px;
  padding: 5px 10px;
  border: 1px solid var(--line-soft);
  border-radius: 999px;
  background: var(--surface-soft);
  color: var(--muted);
  font-size: 12px;
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
}

.count strong {
  color: var(--ink-soft);
  font-weight: 750;
}

.status-tabs {
  display: inline-flex;
  gap: 3px;
  margin-bottom: 14px;
  padding: 4px;
  border: 1px solid var(--line-soft);
  border-radius: 13px;
  background: var(--surface-soft);
}

.tab-button {
  padding: 7px 17px;
  border: 0;
  border-radius: 9px;
  background: transparent;
  color: var(--muted);
  font-size: 13px;
  font-weight: 650;
  line-height: 1.4;
  transition:
    background-color 150ms ease,
    color 150ms ease,
    box-shadow 150ms ease;
}

.tab-button:hover:not(.active) {
  background: rgba(255, 255, 255, 0.55);
  color: var(--ink);
}

.tab-button.active {
  background: var(--surface);
  color: var(--accent-ink);
  box-shadow: 0 2px 8px rgba(36, 50, 41, 0.09);
}

.query-row {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 9px;
  margin-bottom: 14px;
}

.search-box {
  position: relative;
  flex: 1 1 210px;
  min-width: 0;
}

.search-icon {
  position: absolute;
  top: 50%;
  left: 12px;
  display: inline-flex;
  color: var(--faint);
  pointer-events: none;
  transform: translateY(-50%);
}

.search-box input {
  width: 100%;
  height: 40px;
  padding: 0 38px 0 38px;
  border: 1px solid var(--line);
  border-radius: 12px;
  outline: none;
  background: #fffefb;
  color: var(--ink);
  font-size: 13.5px;
  transition:
    border-color 150ms ease,
    box-shadow 150ms ease;
}

.search-box input::placeholder {
  color: var(--faint);
}

.search-box input:hover {
  border-color: #d2c8b7;
}

.search-box input:focus {
  border-color: var(--accent);
  box-shadow: 0 0 0 3px var(--focus);
}

.search-box input::-webkit-search-cancel-button {
  display: none;
}

.search-clear {
  position: absolute;
  top: 50%;
  right: 7px;
  display: grid;
  place-items: center;
  width: 28px;
  height: 28px;
  padding: 0;
  border: 0;
  border-radius: 8px;
  background: transparent;
  color: var(--muted);
  transform: translateY(-50%);
  transition:
    background-color 150ms ease,
    color 150ms ease;
}

.search-clear:hover {
  background: var(--surface-soft);
  color: var(--ink);
}

.tag-select {
  position: relative;
  display: inline-flex;
  flex: 0 1 auto;
  align-items: center;
}

.tag-select-icon {
  position: absolute;
  left: 11px;
  display: inline-flex;
  color: var(--muted);
  pointer-events: none;
}

.tag-select select {
  appearance: none;
  height: 40px;
  min-width: 122px;
  max-width: 195px;
  padding: 0 32px 0 34px;
  border: 1px solid var(--line);
  border-radius: 12px;
  outline: none;
  background: #fffefb;
  color: var(--ink-soft);
  font-size: 13px;
  font-weight: 600;
  cursor: pointer;
  transition:
    border-color 150ms ease,
    box-shadow 150ms ease;
}

.tag-select:hover select {
  border-color: #d2c8b7;
}

.tag-select select:focus-visible {
  border-color: var(--accent);
  box-shadow: 0 0 0 3px var(--focus);
}

.tag-select .chevron {
  position: absolute;
  right: 10px;
  color: var(--muted);
  pointer-events: none;
}

.clear-link {
  padding: 6px 8px;
  border: 0;
  border-radius: 8px;
  background: transparent;
  color: var(--accent-ink);
  font-size: 12.5px;
  font-weight: 650;
  text-decoration: underline;
  text-decoration-color: rgba(40, 96, 75, 0.35);
  text-underline-offset: 3px;
  white-space: nowrap;
  transition:
    background-color 150ms ease,
    text-decoration-color 150ms ease;
}

.clear-link:hover {
  background: var(--accent-soft);
  text-decoration-color: currentColor;
}

.bulk-bar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 5px 8px;
  margin-bottom: 10px;
  padding: 8px 11px;
  border: 1px solid var(--line-soft);
  border-radius: 13px;
  background: var(--surface-soft);
}

.bulk-label {
  color: var(--ink-soft);
  font-size: 11.5px;
  font-weight: 750;
  letter-spacing: 0.02em;
  white-space: nowrap;
}

.bulk-actions {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 1px 2px;
}

.bulk-button {
  padding: 5px 7px;
  border: 0;
  border-radius: 8px;
  background: transparent;
  color: var(--muted);
  font-size: 12px;
  font-weight: 600;
  line-height: 1.45;
  white-space: nowrap;
  transition:
    background-color 150ms ease,
    color 150ms ease;
}

.bulk-button:hover:not(:disabled) {
  background: rgba(40, 96, 75, 0.09);
  color: var(--accent-ink);
}

.bulk-button.is-danger:hover:not(:disabled) {
  background: var(--danger-soft);
  color: var(--danger-strong);
}

.bulk-button:disabled {
  opacity: 0.5;
}

.bulk-divider {
  width: 1px;
  height: 13px;
  margin: 0 4px;
  background: var(--line);
}

.bulk-scope {
  margin-left: auto;
  color: var(--faint);
  font-size: 10.5px;
  white-space: nowrap;
}

.state-panel {
  display: flex;
  flex-direction: column;
  align-items: center;
  padding: 42px 20px 38px;
  text-align: center;
}

.state-icon {
  display: grid;
  place-items: center;
  width: 52px;
  height: 52px;
  margin-bottom: 14px;
  border-radius: 16px;
}

.error-icon {
  background: var(--danger-soft);
  color: var(--danger);
}

.state-panel h3,
.empty-state h3 {
  color: var(--ink);
  font-size: 17px;
  font-weight: 730;
  letter-spacing: -0.01em;
}

.state-panel p,
.empty-state p {
  max-width: 350px;
  margin-top: 6px;
  color: var(--muted);
  font-size: 13px;
  line-height: 1.7;
}

.error-panel .btn {
  margin-top: 16px;
}

.empty-state {
  display: flex;
  flex-direction: column;
  align-items: center;
  min-height: 286px;
  padding: 34px 20px 30px;
  text-align: center;
}

.empty-art {
  margin-bottom: 14px;
}

.empty-action {
  margin-top: 17px;
}

.skeleton-list {
  padding: 2px 0;
}

.skeleton-row {
  display: flex;
  align-items: flex-start;
  gap: 14px;
  padding: 18px 0;
  border-bottom: 1px solid var(--line-soft);
}

.skeleton-row:last-child {
  border-bottom-color: transparent;
}

.skeleton-circle {
  flex: 0 0 auto;
  width: 24px;
  height: 24px;
  border-radius: 50%;
  background: #eee8dd;
}

.skeleton-lines {
  display: flex;
  flex: 1;
  flex-direction: column;
  gap: 9px;
  padding-top: 1px;
}

.skeleton-line {
  display: block;
  height: 11px;
  border-radius: 999px;
  background: linear-gradient(90deg, #ede7dc 25%, #f8f4ec 50%, #ede7dc 75%);
  background-size: 200% 100%;
  animation: shimmer 1.4s linear infinite;
}

.line-title {
  width: 46%;
  height: 14px;
  margin-bottom: 2px;
}

.line-text {
  width: 68%;
}

.line-meta {
  width: 26%;
  height: 9px;
}

.todo-list {
  margin: 0;
  padding: 0;
  list-style: none;
  transition: opacity 150ms ease;
}

.todo-list.is-refreshing {
  opacity: 0.5;
  pointer-events: none;
}

.page-footer {
  margin-top: 24px;
  color: var(--faint);
  font-size: 11px;
  letter-spacing: 0.02em;
  text-align: center;
}

.page-footer span + span::before {
  content: '·';
  margin: 0 7px;
  opacity: 0.7;
}

@keyframes loading-slide {
  0% {
    transform: translateX(-120%);
  }
  100% {
    transform: translateX(380%);
  }
}

@keyframes shimmer {
  to {
    background-position: -200% 0;
  }
}

@media (max-width: 920px) {
  .layout {
    grid-template-columns: minmax(0, 1fr);
    gap: 18px;
  }

  .sidebar {
    position: static;
  }

  .tip-card {
    display: none;
  }
}

@media (max-width: 680px) {
  .page {
    padding: 24px 14px 34px;
  }

  .masthead {
    flex-wrap: wrap;
    align-items: flex-start;
    gap: 14px;
    margin-bottom: 20px;
    padding: 0 2px;
  }

  h1 {
    font-size: 34px;
  }

  .tagline {
    font-size: 12.5px;
  }

  .today-pill {
    padding: 7px 11px;
    font-size: 12px;
  }

  .board {
    padding: 20px 14px 16px;
    border-radius: 20px;
  }

  .board-head {
    margin-bottom: 14px;
  }

  h2 {
    font-size: 21px;
  }

  .status-tabs {
    display: flex;
    width: 100%;
  }

  .tab-button {
    flex: 1;
    padding: 8px 10px;
  }

  .search-box {
    flex-basis: 100%;
  }

  .tag-select {
    flex: 1 1 150px;
  }

  .tag-select select {
    width: 100%;
    max-width: none;
  }

  .bulk-bar {
    padding: 8px 9px;
  }

  .bulk-scope {
    flex-basis: 100%;
    margin-left: 0;
    padding-top: 2px;
    white-space: normal;
  }

  .page-footer {
    margin-top: 18px;
  }
}
</style>
