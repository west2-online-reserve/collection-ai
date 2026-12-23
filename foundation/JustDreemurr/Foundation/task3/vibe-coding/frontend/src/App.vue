<script setup>
import { computed, nextTick, onMounted, ref } from 'vue'

const statuses = [
  { value: '', label: '全部事项', icon: '≡' },
  { value: 'pending', label: '待办', icon: '○' },
  { value: 'completed', label: '已完成', icon: '✓' },
]
const pageSize = 8
const status = ref('')
const title = ref('')
const keyword = ref('')
const tag = ref('')
const appliedKeyword = ref('')
const appliedTag = ref('')
const lookupId = ref('')
const activeId = ref('')
const items = ref([])
const page = ref(1)
const total = ref(0)
const pages = ref(0)
const busy = ref(false)
const error = ref('')
const notice = ref('')
const bulkChoice = ref('')
const tagEditor = ref(null)
const tagText = ref('')
const editing = ref(null)
const listHeading = ref(null)

const currentHeading = computed(() =>
  activeId.value ? `事项 #${activeId.value}` : statuses.find(option => option.value === status.value).label,
)
const filtered = computed(() => Boolean(appliedKeyword.value || appliedTag.value || activeId.value))

async function request(path = '', method = 'GET', body) {
  const response = await fetch(`/api/todos${path}`, {
    method,
    ...(body && { headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }),
  })
  const result = await response.json()
  if (!response.ok) {
    throw new Error(typeof result.detail === 'string' ? result.detail : '请求失败，请检查输入后重试。')
  }
  return result
}

async function run(action) {
  if (busy.value) return
  busy.value = true
  error.value = ''
  notice.value = ''
  try {
    await action()
  } catch (failure) {
    error.value = failure.message === 'Failed to fetch' ? '无法连接服务，请稍后重试。' : failure.message
  } finally {
    busy.value = false
  }
}

async function load(target = 1) {
  if (activeId.value) {
    items.value = []
    total.value = 0
    items.value = [await request(`/${activeId.value}`)]
    total.value = 1
    return
  }
  const params = new URLSearchParams({ page: target, page_size: pageSize })
  if (status.value) params.set('status', status.value)
  if (appliedKeyword.value) params.set('keyword', appliedKeyword.value)
  if (appliedTag.value) params.set('tag', appliedTag.value)
  let result = await request(`?${params}`)
  if (target > Math.max(result.total_pages, 1)) {
    params.set('page', Math.max(result.total_pages, 1))
    result = await request(`?${params}`)
  }
  items.value = result.items
  total.value = result.total
  page.value = result.page
  pages.value = result.total_pages
}

function resetFilters() {
  keyword.value = ''
  tag.value = ''
  appliedKeyword.value = ''
  appliedTag.value = ''
  activeId.value = ''
  lookupId.value = ''
}

function selectStatus(value) {
  run(async () => {
    status.value = value
    activeId.value = ''
    lookupId.value = ''
    await load()
  })
}

function applyFilters() {
  run(async () => {
    activeId.value = ''
    lookupId.value = ''
    appliedKeyword.value = keyword.value.trim()
    appliedTag.value = tag.value.trim()
    await load()
  })
}

function findById() {
  run(async () => {
    const id = lookupId.value.trim()
    if (!/^[1-9]\d*$/.test(id)) {
      throw new Error('请输入正整数 ID。')
    }
    resetFilters()
    lookupId.value = id
    activeId.value = id
    await load()
  })
}

function addTodo() {
  run(async () => {
    if (!title.value.trim()) throw new Error('请输入事项名称。')
    await request('', 'POST', { title: title.value })
    title.value = ''
    resetFilters()
    status.value = ''
    await load()
    notice.value = '已添加事项。'
  })
}

function toggle(todo) {
  run(async () => {
    const newStatus = todo.status === 'pending' ? 'completed' : 'pending'
    await request(`/${todo.id}`, 'PATCH', { status: newStatus })
    await load(page.value)
    await focusListIfRemoved(todo.id)
    notice.value = newStatus === 'completed' ? '已完成事项。' : '已移回待办。'
  })
}

function deleteTodo(todo) {
  if (!window.confirm(`删除「${todo.title}」？`)) return
  run(async () => {
    await request(`/${todo.id}`, 'DELETE')
    activeId.value = ''
    lookupId.value = ''
    await load(page.value)
    await focusListIfRemoved(todo.id)
    notice.value = '已删除事项。'
  })
}

async function focusListIfRemoved(id) {
  if (items.value.some(todo => todo.id === id)) return
  await nextTick()
  listHeading.value.focus()
}

function editTags(todo) {
  editing.value = todo
  tagText.value = todo.tags.join('\n')
  error.value = ''
  tagEditor.value.showModal()
}

function saveTags() {
  run(async () => {
    const id = editing.value.id
    const tags = tagText.value.split('\n').map(value => value.trim()).filter(Boolean)
    if (tags.length > 20 || tags.some(value => [...value].length > 32)) {
      throw new Error('最多填写 20 个标签，每个标签最多 32 个字符。')
    }
    await request(`/${id}/tags`, 'PUT', { tags })
    tagEditor.value.close()
    await load(page.value)
    await focusListIfRemoved(id)
    notice.value = '已保存标签。'
  })
}

const bulkActions = {
  complete: { label: '完成所有待办', method: 'PATCH', body: { status: 'completed' } },
  reopen: { label: '将所有已完成移回待办', method: 'PATCH', body: { status: 'pending' } },
  'delete-completed': { label: '删除所有已完成', method: 'DELETE', path: '?status=completed' },
  'delete-pending': { label: '删除所有待办', method: 'DELETE', path: '?status=pending' },
  'delete-all': { label: '删除全部事项', method: 'DELETE' },
}

function applyBulk() {
  const action = bulkActions[bulkChoice.value]
  if (!action || !window.confirm(`确定要${action.label}？此操作针对所有符合该状态的事项。`)) return
  run(async () => {
    const result = await request(action.path, action.method, action.body)
    bulkChoice.value = ''
    if (action.method === 'DELETE') {
      activeId.value = ''
      lookupId.value = ''
    }
    await load(page.value)
    notice.value = `操作完成，共影响 ${result.affected} 项。`
  })
}

onMounted(() => run(load))
</script>

<template>
  <a class="skip-link" href="#main">跳到主要内容</a>
  <div class="shell">
    <aside class="sidebar">
      <div class="brand">
        <span class="brand-mark" aria-hidden="true">✓</span>
        待办清单
      </div>
      <nav aria-label="事项状态">
        <button
          v-for="option in statuses" :key="option.value" class="nav-button" type="button"
          :aria-pressed="!activeId && status === option.value" :disabled="busy"
          @click="selectStatus(option.value)"
        >
          <span class="nav-icon" aria-hidden="true">{{ option.icon }}</span>{{ option.label }}
        </button>
      </nav>
      <a class="docs-link" href="/docs">API 文档 <span aria-hidden="true">↗</span></a>
    </aside>

    <main id="main" tabindex="-1">
      <header class="page-header">
        <h1>待办事项</h1>
      </header>
      <form class="card add-form" @submit.prevent="addTodo">
        <label for="title">新建事项 <span class="muted">（必填）</span></label>
        <div class="control-row">
          <input id="title" v-model="title" required maxlength="200" placeholder="例如：整理本周笔记">
          <button class="primary" :disabled="busy">添加事项</button>
        </div>
      </form>

      <section class="card board" aria-labelledby="list-heading">
        <header class="board-header">
          <div>
            <h2 id="list-heading" ref="listHeading" tabindex="-1">{{ currentHeading }}</h2>
            <p class="muted">共 {{ total }} 项{{ filtered ? '符合查询条件' : '' }}</p>
          </div>
          <form class="control-row bulk" @submit.prevent="applyBulk">
            <select v-model="bulkChoice" aria-label="批量操作">
              <option value="">批量操作</option>
              <option v-for="(action, key) in bulkActions" :key="key" :value="key">{{ action.label }}</option>
            </select>
            <button :disabled="busy || !bulkChoice">执行</button>
          </form>
        </header>
        <div class="filters">
          <form class="filter-form" @submit.prevent="applyFilters">
            <div class="field">
              <label for="keyword">关键词</label>
              <input id="keyword" v-model="keyword" maxlength="200" placeholder="搜索事项名称">
            </div>
            <div class="field">
              <label for="tag">标签</label>
              <input id="tag" v-model="tag" maxlength="32" placeholder="输入完整标签">
            </div>
            <button :disabled="busy">筛选</button>
          </form>
          <form class="filter-form lookup" @submit.prevent="findById">
            <div class="field">
              <label for="lookup-id">事项 ID</label>
              <input id="lookup-id" v-model="lookupId" inputmode="numeric" required maxlength="19" placeholder="例如 12">
            </div>
            <button :disabled="busy">查找</button>
          </form>
          <button v-if="filtered" class="clear-button" type="button" :disabled="busy"
            @click="run(async () => { resetFilters(); await load() })">清除筛选</button>
        </div>

        <p class="feedback" role="status">{{ busy ? '处理中…' : notice }}</p>
        <p v-if="error && !editing" class="error" role="alert">{{ error }}</p>

        <ul v-if="items.length" class="todo-list" :aria-busy="busy">
          <li v-for="todo in items" :key="todo.id" class="todo-row">
            <button type="button" class="check" :disabled="busy" :aria-pressed="todo.status === 'completed'"
              :aria-label="`完成状态：${todo.title}`" @click="toggle(todo)">
              <span aria-hidden="true">{{ todo.status === 'completed' ? '✓' : '○' }}</span>
            </button>
            <div class="todo-info">
              <strong :class="{ completed: todo.status === 'completed' }">{{ todo.title }}</strong>
              <div class="metadata">
                <span>#{{ todo.id }}</span>
                <span>{{ todo.status === 'completed' ? '已完成' : '待办' }}</span>
                <span v-for="label in todo.tags" :key="label" class="tag">{{ label }}</span>
              </div>
            </div>
            <div class="row-actions">
              <button type="button" :disabled="busy" :aria-label="`编辑标签：${todo.title}`" @click="editTags(todo)">标签</button>
              <button type="button" class="danger" :disabled="busy" :aria-label="`删除：${todo.title}`" @click="deleteTodo(todo)">删除</button>
            </div>
          </li>
        </ul>
        <div v-else-if="!busy" class="empty">
          <span aria-hidden="true">✓</span>
          <p>{{ filtered ? '没有找到符合条件的事项' : '这里还没有事项' }}</p>
          <small>{{ filtered ? '可以修改查询条件，或清除筛选。' : '可以在上方添加新的待办事项。' }}</small>
        </div>

        <nav v-if="!activeId && pages > 1" class="pagination" aria-label="事项分页">
          <button :disabled="busy || page === 1" @click="run(() => load(page - 1))">上一页</button>
          <span aria-live="polite">第 {{ page }} / {{ pages }} 页</span>
          <button :disabled="busy || page === pages" @click="run(() => load(page + 1))">下一页</button>
        </nav>
      </section>
    </main>
  </div>

  <dialog ref="tagEditor" aria-labelledby="tag-editor-heading" @close="editing = null">
    <form @submit.prevent="saveTags">
      <h2 id="tag-editor-heading">编辑标签</h2>
      <p class="muted">{{ editing?.title }}</p>
      <label for="tag-text">每行一个标签</label>
      <textarea id="tag-text" v-model="tagText" rows="5" placeholder="学习" autofocus></textarea>
      <p v-if="error" class="error" role="alert">{{ error }}</p>
      <div class="dialog-actions">
        <button type="button" @click="tagEditor.close(); error = ''">取消</button>
        <button class="primary" :disabled="busy">保存标签</button>
      </div>
    </form>
  </dialog>
</template>
