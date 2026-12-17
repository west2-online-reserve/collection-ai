<script setup>
import { computed, onMounted, reactive, ref, watch } from 'vue'
import { api } from './api.js'
import { tagColor } from './tags.js'
import ConfirmDialog from './components/ConfirmDialog.vue'
import PaginationBar from './components/PaginationBar.vue'
import TodoForm from './components/TodoForm.vue'
import TodoItem from './components/TodoItem.vue'

const TABS = [
  { key: 'all', label: '全部' },
  { key: 'pending', label: '待办' },
  { key: 'completed', label: '已完成' },
]

// ---------- 状态 ----------
const status = ref('all')
const keywordInput = ref('')
const keyword = ref('') // 实际生效的关键字（输入防抖后）
const activeTag = ref('')
const page = ref(1)
const size = ref(10)

const result = reactive({ items: [], total: 0, pages: 0 })
const counts = reactive({ all: 0, pending: 0, completed: 0 })
const tags = ref([])
const loading = ref(false)
const toast = ref(null)
const confirmState = ref(null)

const tagNames = computed(() => tags.value.map((t) => t.name))
const emptyText = computed(() => {
  if (keyword.value) return `没有找到包含「${keyword.value}」的事项`
  if (activeTag.value) return `标签「${activeTag.value}」下暂无事项`
  return { all: '还没有任何事项，先添加一条吧', pending: '没有待办事项，干得漂亮', completed: '还没有已完成的事项' }[
    status.value
  ]
})

// ---------- 数据加载 ----------
// 关键字与标签互斥：关键字优先走搜索接口，否则选中标签走标签接口，都没有则按状态列表查询
async function loadList() {
  loading.value = true
  try {
    let data
    if (keyword.value) data = await api.search(keyword.value, status.value, page.value, size.value)
    else if (activeTag.value) data = await api.listByTag(activeTag.value, status.value, page.value, size.value)
    else data = await api.list(status.value, page.value, size.value)

    // 删除后当前页可能已无数据，自动回退到最后一个有效页（全部删光时回到第 1 页）
    if (data.items.length === 0 && page.value > 1) {
      page.value = Math.max(1, data.pages)
      return
    }
    Object.assign(result, data)
  } catch (e) {
    notify(e.message, 'error')
  } finally {
    loading.value = false
  }
}

async function loadSummary() {
  try {
    const [all, pending, completed, tagList] = await Promise.all([
      api.list('all', 1, 1),
      api.list('pending', 1, 1),
      api.list('completed', 1, 1),
      api.tags(),
    ])
    Object.assign(counts, { all: all.total, pending: pending.total, completed: completed.total })
    tags.value = tagList
    if (activeTag.value && !tagList.some((t) => t.name === activeTag.value)) activeTag.value = ''
  } catch (e) {
    notify(e.message, 'error')
  }
}

function refresh() {
  return Promise.all([loadList(), loadSummary()])
}

watch([status, keyword, activeTag, size], () => {
  if (page.value !== 1) page.value = 1 // 触发下面的 page 监听去加载
  else loadList()
})
watch(page, loadList)

let searchTimer
watch(keywordInput, (value) => {
  clearTimeout(searchTimer)
  searchTimer = setTimeout(() => {
    keyword.value = value.trim()
    if (keyword.value) activeTag.value = ''
  }, 300)
})

function pickTag(name) {
  activeTag.value = activeTag.value === name ? '' : name
  if (activeTag.value) keywordInput.value = ''
}

onMounted(refresh)

// ---------- 交互 ----------
function notify(message, type = 'success') {
  toast.value = { message, type, id: Date.now() }
  const id = toast.value.id
  setTimeout(() => {
    if (toast.value?.id === id) toast.value = null
  }, 2500)
}

function askConfirm(message) {
  return new Promise((resolve) => {
    confirmState.value = { message, resolve }
  })
}

function closeConfirm(answer) {
  confirmState.value?.resolve(answer)
  confirmState.value = null
}

// 执行一个接口操作：成功后提示并刷新列表与统计，失败时提示后端返回的错误信息
async function run(action, successText) {
  try {
    const data = await action()
    notify(typeof successText === 'function' ? successText(data) : successText)
    await refresh()
    return true
  } catch (e) {
    notify(e.message, 'error')
    await refresh()
    return false
  }
}

async function createTodo(payload, done) {
  done(await run(() => api.create(payload), '已添加'))
}

const toggle = (todo) =>
  run(
    () => (todo.is_completed ? api.markPending(todo.id) : api.markCompleted(todo.id)),
    todo.is_completed ? '已设为待办' : '已完成 ✓',
  )
const saveTodo = (id, fields) => run(() => api.update(id, fields), '已保存')
const saveTags = (id, list) => run(() => api.setTags(id, list), '标签已更新')

async function removeTodo(todo) {
  if (await askConfirm(`确定删除「${todo.title}」吗？`)) run(() => api.remove(todo.id), '已删除')
}

const affected = (text) => (data) => `${text}（${data.affected} 条）`
const BATCH = {
  completeAll: { run: api.markAllCompleted, done: affected('已全部设为已完成') },
  pendingAll: { run: api.markAllPending, done: affected('已全部设为待办') },
  removeCompleted: { run: api.removeCompleted, done: affected('已删除已完成事项'), confirm: '确定删除所有已完成事项吗？' },
  removePending: { run: api.removePending, done: affected('已删除待办事项'), confirm: '确定删除所有待办事项吗？' },
  removeAll: { run: api.removeAll, done: affected('已清空'), confirm: '确定删除全部事项吗？此操作会清空列表。' },
}

async function batch(key) {
  const op = BATCH[key]
  if (op.confirm && !(await askConfirm(op.confirm))) return
  run(op.run, op.done)
}
</script>

<template>
  <div class="page">
    <header class="header">
      <div>
        <h1>待办清单</h1>
        <p class="muted">{{ counts.pending }} 项待办 · {{ counts.completed }} 项已完成</p>
      </div>
      <div class="progress" :title="`完成度 ${counts.all ? Math.round((counts.completed / counts.all) * 100) : 0}%`">
        <div class="progress-bar" :style="{ width: (counts.all ? (counts.completed / counts.all) * 100 : 0) + '%' }"></div>
      </div>
    </header>

    <TodoForm :suggestions="tagNames" @submit="createTodo" />

    <section class="card list-card">
      <div class="toolbar">
        <div class="tabs" role="tablist">
          <button
            v-for="tab in TABS"
            :key="tab.key"
            role="tab"
            class="tab"
            :class="{ active: status === tab.key }"
            :aria-selected="status === tab.key"
            @click="status = tab.key"
          >
            {{ tab.label }}<span class="count">{{ counts[tab.key] }}</span>
          </button>
        </div>
        <input v-model="keywordInput" class="search" type="search" placeholder="搜索标题或描述…" aria-label="搜索" />
      </div>

      <div v-if="tags.length" class="tag-filter">
        <span class="muted">标签</span>
        <button
          v-for="tag in tags"
          :key="tag.name"
          class="tag tag-toggle"
          :class="[`tag-${tagColor(tag.name)}`, { selected: activeTag === tag.name }]"
          :aria-pressed="activeTag === tag.name"
          @click="pickTag(tag.name)"
        >
          {{ tag.name }} <small>{{ tag.count }}</small>
        </button>
        <button v-if="activeTag" class="link-btn" @click="activeTag = ''">清除筛选</button>
      </div>

      <div class="batch-bar">
        <button class="btn btn-small" :disabled="!counts.pending" @click="batch('completeAll')">全部完成</button>
        <button class="btn btn-small" :disabled="!counts.completed" @click="batch('pendingAll')">全部设为待办</button>
        <span class="spacer"></span>
        <button class="btn btn-small btn-ghost-danger" :disabled="!counts.completed" @click="batch('removeCompleted')">
          删除已完成
        </button>
        <button class="btn btn-small btn-ghost-danger" :disabled="!counts.pending" @click="batch('removePending')">
          删除待办
        </button>
        <button class="btn btn-small btn-ghost-danger" :disabled="!counts.all" @click="batch('removeAll')">清空全部</button>
      </div>

      <ul class="todo-list" :class="{ loading }">
        <TodoItem
          v-for="todo in result.items"
          :key="todo.id"
          :todo="todo"
          :suggestions="tagNames"
          @toggle="toggle"
          @remove="removeTodo"
          @save="saveTodo"
          @save-tags="saveTags"
          @pick-tag="pickTag"
        />
      </ul>
      <p v-if="!loading && result.items.length === 0" class="empty">{{ emptyText }}</p>

      <PaginationBar
        v-if="result.total > 0"
        v-model:page="page"
        v-model:size="size"
        :pages="result.pages"
        :total="result.total"
      />
    </section>

    <Transition name="fade">
      <div v-if="toast" :key="toast.id" class="toast" :class="toast.type" role="status">{{ toast.message }}</div>
    </Transition>

    <ConfirmDialog
      v-if="confirmState"
      :message="confirmState.message"
      @confirm="closeConfirm(true)"
      @cancel="closeConfirm(false)"
    />
  </div>
</template>
