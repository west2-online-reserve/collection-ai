<script setup>
import { computed, nextTick, onMounted, onUnmounted, ref } from 'vue'
import { api } from './api.js'
import { localDayBounds, localParts, scheduleInstant } from './schedule.js'
import { useReminders } from './useReminders.js'
import PriorityControl from './PriorityControl.vue'
import ReminderAlerts from './ReminderAlerts.vue'
import TagPicker from './TagPicker.vue'

const shortcuts = [
  { view: 'today', status: 'all', label: '今日待办' },
  { view: 'upcoming', status: 'all', label: '即将到期' },
  { view: 'important', status: 'all', label: '重要事项' },
  { view: 'all', status: 'all', label: '全部事项' },
  { view: 'all', status: 'pending', label: '待完成' },
  { view: 'all', status: 'completed', label: '已完成事项' },
]
const statusLabels = { all: '全部', pending: '待完成', completed: '已完成' }
const pageSize = 6
const stats = ref({})
let statsRequest = 0
const statColors = ['blue', 'orange', 'rose', 'slate', 'violet', 'green']
const statIcons = [
  'M4 6h16v14H4z M4 10h16 M8 4v4 M16 4v4 M8 14h3',
  'M12 3a9 9 0 1 0 0 18 9 9 0 1 0 0-18 M12 7v5l3 2',
  'M12 4l2.5 5 5.5.8-4 3.9.9 5.5-4.9-2.6-4.9 2.6.9-5.5-4-3.9 5.5-.8z',
  'M4 6h16v13H4z M4 10h16',
  'M6 5h12 M6 12h12 M6 19h9',
  'M12 3a9 9 0 1 0 0 18 9 9 0 1 0 0-18 M8 12l3 3 5-6',
]
const colorScheme = window.matchMedia('(prefers-color-scheme: dark)')
const theme = ref(colorScheme.matches ? 'dark' : 'light')
let manualTheme
try { manualTheme = localStorage.getItem('todo-theme') } catch { /* storage can be disabled */ }
if (manualTheme === 'dark' || manualTheme === 'light') theme.value = manualTheme

function applyTheme() {
  document.documentElement.dataset.theme = theme.value
}

function syncTheme(event) {
  if (manualTheme) return
  theme.value = event.matches ? 'dark' : 'light'
  applyTheme()
}

function toggleTheme() {
  theme.value = theme.value === 'dark' ? 'light' : 'dark'
  manualTheme = theme.value
  applyTheme()
  try { localStorage.setItem('todo-theme', theme.value) } catch { /* use the in-memory choice */ }
}
applyTheme()
const filters = ref({ status: 'all', view: 'all', q: '', tag: '', sort: 'newest' })
const keyword = ref('')
const page = ref(1)
const results = ref(null)
const availableTags = ref([])
const draft = ref(null)
const draftTags = ref(null)
const lookup = ref('')
const detail = ref(null)
const dialog = ref(null)
const detailHeading = ref(null)
const bulkAction = ref('')
const busy = ref(false)
const error = ref('')
const notice = ref('')
const now = ref(Date.now())
let clock
const { alerts, permission, enableNotifications, dismiss } = useReminders()
const selectedTag = computed({
  get: () => filters.value.tag,
  set: tag => changeFilters({ tag }),
})
const dateFormat = new Intl.DateTimeFormat('zh-CN', { dateStyle: 'medium', timeStyle: 'short' })

async function run(action) {
  if (busy.value) return
  busy.value = true
  error.value = ''
  notice.value = ''
  try {
    await action()
  } catch (cause) {
    error.value = cause instanceof TypeError ? '无法连接到服务，请检查后端是否已启动。' : cause.message
  } finally {
    busy.value = false
  }
}

async function refresh(nextFilters = filters.value, nextPage = page.value) {
  const tags = await api.tags()
  const query = { ...nextFilters, tag: tags.includes(nextFilters.tag) ? nextFilters.tag : '' }
  const day = query.view === 'today' ? localDayBounds() : {}
  const fetchPage = number => api.list({ ...query, ...day, page: number, page_size: pageSize })
  let data = await fetchPage(nextPage)
  const lastPage = Math.max(1, data.total_pages)
  if (nextPage > lastPage) data = await fetchPage(lastPage)
  filters.value = query
  keyword.value = query.q
  page.value = data.page
  results.value = data
  availableTags.value = tags
}

function changeFilters(change) {
  run(() => refresh({ ...filters.value, ...change }, 1))
}

async function refreshStats() {
  const request = ++statsRequest
  try {
    const values = await Promise.all(shortcuts.map(({ status, view }) => api.list({
      status, view, page_size: 1, ...(view === 'today' ? localDayBounds() : {}),
    })))
    if (request === statsRequest) {
      stats.value = Object.fromEntries(shortcuts.map(({ label }, index) => [label, values[index].total]))
    }
  } catch {
    if (request === statsRequest) stats.value = {}
  }
}

async function showEditor(todo = null) {
  detail.value = todo
  draft.value = {
    title: todo?.title ?? '',
    description: todo?.description ?? '',
    tags: [...(todo?.tags ?? [])],
    priority: todo?.priority ?? 3,
    due: localParts(todo?.due_at),
    reminder: localParts(todo?.reminder_at),
    reminderEnabled: todo?.reminder_enabled ?? false,
  }
  await nextTick()
  dialog.value.showModal()
  detailHeading.value?.focus()
}

function closeDetail() {
  if (dialog.value.open) dialog.value.close()
}

function resetDetail() {
  detail.value = null
  draft.value = null
}

function openDetail(id) {
  run(async () => {
    await showEditor(await api.get(id))
  })
}

function editTodo(todo = null) {
  error.value = ''
  notice.value = ''
  return showEditor(todo)
}

function cancelDetail(event) {
  if (busy.value) event.preventDefault()
}

function saveTodo() {
  if (!draftTags.value.commit()) return
  run(async () => {
    const { title, description, tags, priority, due, reminder, reminderEnabled } = draft.value
    if (!title.trim()) throw new Error('请输入事项名称。')
    if (reminderEnabled && (!reminder.date || !reminder.time)) {
      throw new Error('请选择提醒日期和时间。')
    }
    const item = detail.value
    const payload = {
      title, description, tags, priority,
      due_at: scheduleInstant(due.date, due.time || '23:59', item?.due_at),
      reminder_enabled: reminderEnabled,
      reminder_at: reminder.time ? scheduleInstant(reminder.date, reminder.time, item?.reminder_at) : null,
    }
    if (item) {
      await api.update(item.id, payload)
      closeDetail()
      notice.value = '已保存事项。'
      void refreshStats()
      await refresh()
    } else {
      await api.create(payload)
      closeDetail()
      notice.value = '已添加事项。'
      void refreshStats()
      await refresh({ ...filters.value, status: 'all', view: 'all', q: '', tag: '' }, 1)
    }
  })
}

function isOverdue(todo) {
  return !todo.completed && todo.due_at && Date.parse(todo.due_at) < now.value
}

function toggle(todo) {
  run(async () => {
    const updated = await api.setStatus(!todo.completed, todo.id)
    if (detail.value?.id === todo.id) detail.value = updated
    notice.value = updated.completed ? '已标记为完成。' : '已恢复为待办。'
    void refreshStats()
    await refresh()
  })
}

function deleteOne(todo) {
  if (!window.confirm('删除「' + todo.title + '」？')) return
  run(async () => {
    await api.remove(todo.id)
    if (detail.value?.id === todo.id) closeDetail()
    notice.value = '已删除事项。'
    void refreshStats()
    await refresh()
  })
}

function applyBulkAction() {
  const action = bulkAction.value
  if (!action) return
  const deleting = action.startsWith('delete-')
  const selectedLabel = statusLabels[action.slice(7)]
  const prompt = deleting ? '删除「' + selectedLabel + '」事项？' :
    action === 'complete' ? '将所有待办设为已完成？' : '将所有已完成事项恢复为待办？'
  if (!window.confirm(prompt + '\n本操作覆盖所有分页，且与当前筛选无关。')) return
  run(async () => {
    const result = deleting ? await api.removeMany(action.slice(7)) :
      await api.setStatus(action === 'complete')
    bulkAction.value = ''
    notice.value = '已处理 ' + result.affected + ' 项。'
    void refreshStats()
    await refresh()
  })
}

onMounted(() => {
  colorScheme.addEventListener('change', syncTheme)
  void refreshStats()
  void run(refresh)
  clock = window.setInterval(() => { now.value = Date.now() }, 1000)
})
onUnmounted(() => {
  window.clearInterval(clock)
  colorScheme.removeEventListener('change', syncTheme)
})
</script>

<template>
  <main class="workspace">
    <header class="page-heading">
      <h1>待办清单</h1>
      <div class="header-actions">
        <button class="theme-button" type="button" :aria-label="theme === 'dark' ? '切换浅色模式' : '切换深色模式'" @click="toggleTheme">
          <svg viewBox="0 0 24 24" aria-hidden="true">
            <path v-if="theme === 'light'" d="M20 15a8 8 0 0 1-11-11 8.5 8.5 0 1 0 11 11Z" />
            <path v-else d="M12 8a4 4 0 1 0 0 8 4 4 0 1 0 0-8 M12 2v3m0 14v3M2 12h3m14 0h3M5 5l2 2m10 10 2 2M5 19l2-2M17 7l2-2" />
          </svg>
        </button>
        <button class="primary new-todo" :disabled="busy" @click="editTodo()">
          <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 5v14M5 12h14" /></svg>
          新增事项
        </button>
      </div>
    </header>

    <div v-if="!draft" class="feedback" aria-live="polite">
      <p v-if="error" class="error">{{ error }}</p>
      <p v-if="notice" class="notice">{{ notice }}</p>
    </div>
    <ReminderAlerts v-if="!draft" :alerts="alerts" @dismiss="dismiss" />

    <section class="panel tasks" :aria-busy="busy">
        <div class="tabs" role="group" aria-label="快捷筛选">
          <button v-for="(shortcut, index) in shortcuts" :key="shortcut.label" :class="'stat-' + statColors[index]"
            :aria-pressed="filters.status === shortcut.status && filters.view === shortcut.view"
            :disabled="busy" @click="changeFilters({ status: shortcut.status, view: shortcut.view })">
            <span class="stat-icon"><svg viewBox="0 0 24 24" aria-hidden="true"><path :d="statIcons[index]" /></svg></span>
            <strong :aria-label="stats[shortcut.label] === undefined ? '统计待加载' : stats[shortcut.label] + ' 项'">{{ stats[shortcut.label] ?? '—' }}</strong>
            <span>{{ shortcut.label }}</span>
          </button>
        </div>
        <div class="section-heading list-heading">
          <h2>我的事项</h2>
          <div class="inline">
            <button v-if="permission === 'default'" class="quiet notification-button" type="button" @click="enableNotifications">
              启用浏览器通知
            </button>
            <span v-if="results" class="muted">{{ results.total }} 项</span>
          </div>
        </div>
        <div class="filters">
          <form class="inline" @submit.prevent="changeFilters({ q: keyword.trim() })">
            <input v-model="keyword" maxlength="120" placeholder="搜索名称或备注" aria-label="关键词" :disabled="busy">
            <button :disabled="busy">搜索</button>
            <button v-if="keyword || filters.q" type="button" :disabled="busy" @click="changeFilters({ q: '' })">清空</button>
          </form>
          <select v-model="selectedTag" aria-label="按标签筛选" :disabled="busy">
            <option value="">所有标签</option>
            <option v-for="tag in availableTags" :key="tag" :value="tag">{{ tag }}</option>
          </select>
          <select :value="filters.sort" aria-label="排序方式" :disabled="busy"
            @change="changeFilters({ sort: $event.target.value })">
            <option value="newest">最新创建</option>
            <option value="oldest">最早创建</option>
            <option value="due_asc">截止时间从早到晚</option>
            <option value="due_desc">截止时间从晚到早</option>
            <option value="priority_desc">重要程度从高到低</option>
            <option value="priority_asc">重要程度从低到高</option>
          </select>
        </div>
        <details class="advanced">
          <summary>高级查询</summary>
          <form class="inline" @submit.prevent="openDetail(lookup)">
            <input v-model.trim="lookup" type="text" inputmode="numeric" pattern="[1-9][0-9]*" required
              placeholder="输入事项 ID" aria-label="事项 ID" :disabled="busy">
            <button :disabled="busy">按 ID 查找</button>
          </form>
        </details>

        <p v-if="!results" class="empty">{{ busy ? '正在加载…' : '事项加载失败。' }}
          <button v-if="!busy" @click="run(refresh)">重试</button>
        </p>
        <p v-else-if="!results.items.length" class="empty">没有符合条件的事项。</p>
        <ul v-else :key="[filters.view, filters.status, filters.sort, filters.q, filters.tag, page].join('|')" class="todo-list">
          <li v-for="todo in results.items" :key="todo.id" class="todo" :class="{ completed: todo.completed }">
            <input type="checkbox" :checked="todo.completed" :disabled="busy" :aria-label="todo.title + '的完成状态'" @click.prevent="toggle(todo)">
            <div class="todo-body">
              <button class="todo-title" :disabled="busy" @click="openDetail(todo.id)">{{ todo.title }}</button>
              <p v-if="todo.description" class="description">{{ todo.description }}</p>
              <div v-if="todo.tags.length || todo.due_at || todo.reminder_enabled" class="meta">
                <button v-for="tag in todo.tags" :key="tag" class="tag" :disabled="busy" @click="changeFilters({ tag })">{{ tag }}</button>
                <span v-if="todo.due_at" class="muted" :class="{ overdue: isOverdue(todo) }">
                  {{ isOverdue(todo) ? '已逾期' : '截止' }} · {{ dateFormat.format(new Date(todo.due_at)) }}
                </span>
                <span v-if="todo.reminder_enabled && !todo.completed" class="muted">
                  提醒 · {{ dateFormat.format(new Date(todo.reminder_at)) }}
                </span>
              </div>
              <PriorityControl :model-value="todo.priority" />
            </div>
            <div class="todo-actions">
              <button class="edit-button" :disabled="busy" :aria-label="'编辑 ' + todo.title" @click="editTodo(todo)">编辑</button>
              <button class="quiet danger" :disabled="busy" :aria-label="'删除 ' + todo.title" @click="deleteOne(todo)">删除</button>
            </div>
          </li>
        </ul>

        <nav v-if="results && results.total_pages > 1" class="pagination" aria-label="分页">
          <button :disabled="busy || page === 1" @click="run(() => refresh(filters, page - 1))">上一页</button>
          <span>{{ page }} / {{ results.total_pages }}</span>
          <button :disabled="busy || page >= results.total_pages" @click="run(() => refresh(filters, page + 1))">下一页</button>
        </nav>

        <details class="bulk-tools">
          <summary>批量操作</summary>
          <div class="bulk inline">
          <select v-model="bulkAction" aria-label="批量操作" :disabled="busy">
            <option value="">选择批量操作</option>
            <option value="complete">完成所有待办</option>
            <option value="reopen">恢复所有已完成事项</option>
            <option value="delete-completed">删除所有已完成事项</option>
            <option value="delete-pending">删除所有待办</option>
            <option value="delete-all">删除所有事项</option>
          </select>
          <button :disabled="busy || !bulkAction" @click="applyBulkAction">执行</button>
          </div>
        </details>
    </section>

    <dialog ref="dialog" class="panel details" aria-labelledby="detail-heading" @close="resetDetail" @cancel="cancelDetail">
      <template v-if="draft">
        <div class="section-heading">
          <h2 id="detail-heading" ref="detailHeading" tabindex="-1">{{ detail ? '事项详情 #' + detail.id : '新增事项' }}</h2>
          <button class="quiet" :disabled="busy" @click="closeDetail">取消</button>
        </div>
        <p v-if="detail" class="muted detail-time">
          {{ detail.completed ? '已完成' : '待完成' }} · 创建于 {{ dateFormat.format(new Date(detail.created_at)) }}
        </p>
        <div class="feedback" aria-live="polite">
          <p v-if="error" class="error">{{ error }}</p>
          <p v-if="notice" class="notice">{{ notice }}</p>
        </div>
        <ReminderAlerts :alerts="alerts" @dismiss="dismiss" />
        <form class="stack" @submit.prevent="saveTodo">
          <fieldset class="stack" :disabled="busy">
            <label>事项名称<input v-model="draft.title" required maxlength="120" placeholder="准备做什么？"></label>
            <label>备注<textarea v-model="draft.description" rows="2" maxlength="1000" placeholder="选填"></textarea></label>
            <TagPicker ref="draftTags" v-model="draft.tags" :suggestions="availableTags" />
            <PriorityControl v-model="draft.priority" editable />
            <fieldset class="schedule-card">
              <legend>截止时间</legend>
              <div class="date-fields">
                <label>截止日期<input v-model="draft.due.date" type="date" max="9999-12-31"></label>
                <label>截止时刻<input v-model="draft.due.time" type="time" :disabled="!draft.due.date"></label>
              </div>
              <div v-if="draft.due.date" class="schedule-note">
                <span v-if="!draft.due.time" class="muted">时间留空时使用 23:59</span>
                <button type="button" class="quiet" @click="draft.due = { date: '', time: '' }">清除截止时间</button>
              </div>
            </fieldset>
            <fieldset class="schedule-card">
              <legend>提醒</legend>
              <label class="reminder-switch">
                <span>在指定时间提醒</span>
                <input v-model="draft.reminderEnabled" type="checkbox" role="switch">
              </label>
              <div v-if="draft.reminderEnabled" class="date-fields">
                <label>提醒日期<input v-model="draft.reminder.date" type="date" max="9999-12-31" required></label>
                <label>提醒时刻<input v-model="draft.reminder.time" type="time" required></label>
              </div>
            </fieldset>
          </fieldset>
          <div class="detail-actions">
            <button class="primary" :disabled="busy">{{ detail ? '保存修改' : '添加事项' }}</button>
            <template v-if="detail">
              <button type="button" :disabled="busy" @click="toggle(detail)">{{ detail.completed ? '恢复为待办' : '标记已完成' }}</button>
              <button type="button" class="danger" :disabled="busy" @click="deleteOne(detail)">删除</button>
            </template>
          </div>
        </form>
      </template>
    </dialog>
  </main>
</template>

