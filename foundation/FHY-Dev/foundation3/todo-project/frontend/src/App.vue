<template>
  <div class="page">
    <h1>TODO LIST</h1>

    <div class="card">
      <h3>新增待办</h3>
      <div class="form-row">
        <input v-model="form.title" placeholder="标题" />
        <input v-model="form.description" placeholder="描述" />
        <input v-model="form.tags" placeholder="标签，用逗号分隔，如：学习,紧急" />
        <button @click="addTodo">添加</button>
      </div>
    </div>

    <div class="card">
      <div class="toolbar">
        <select v-model="status" @change="changeStatus">
          <option value="all">全部</option>
          <option value="pending">待办</option>
          <option value="completed">已完成</option>
        </select>

        <input v-model="keyword" placeholder="关键字搜索" @keyup.enter="doSearch" />
        <button @click="doSearch">搜索</button>

        <input v-model="tagFilter" placeholder="按标签筛选" @keyup.enter="doTagFilter" />
        <button @click="doTagFilter">标签筛选</button>

        <button @click="clearFilters">清空筛选</button>
      </div>

      <div class="toolbar batch">
        <button @click="batchCompleteAll">全部设为已完成</button>
        <button @click="batchPendingAll">全部设为待办</button>
        <button @click="batchDeleteCompleted">删除所有已完成</button>
        <button @click="batchDeletePending">删除所有待办</button>
        <button class="danger" @click="batchDeleteAll">删除所有事项</button>
      </div>
    </div>

    <p v-if="error" class="error">{{ error }}</p>
    <p v-if="loading">加载中...</p>

    <div class="card">
      <table>
        <thead>
          <tr>
            <th>ID</th>
            <th>标题</th>
            <th>描述</th>
            <th>标签</th>
            <th>状态</th>
            <th>操作</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="todo in todos" :key="todo.id">
            <td>{{ todo.id }}</td>
            <td>{{ todo.title }}</td>
            <td>{{ todo.description || '-' }}</td>
            <td>
              <span v-for="tag in todo.tags" :key="tag" class="tag">{{ tag }}</span>
            </td>
            <td>{{ todo.completed ? '已完成' : '待办' }}</td>
            <td class="actions">
              <button @click="toggleComplete(todo)">
                {{ todo.completed ? '设为待办' : '设为完成' }}
              </button>
              <button @click="editTags(todo)">编辑标签</button>
              <button class="danger" @click="removeTodo(todo)">删除</button>
            </td>
          </tr>
          <tr v-if="!loading && todos.length === 0">
            <td colspan="6" class="empty">暂无数据</td>
          </tr>
        </tbody>
      </table>

      <div class="pagination">
        <button :disabled="page <= 1" @click="goPage(page - 1)">上一页</button>
        <span>第 {{ page }} / {{ pages }} 页，共 {{ total }} 条</span>
        <button :disabled="page >= pages" @click="goPage(page + 1)">下一页</button>
      </div>
    </div>
  </div>
</template>

<script setup>
import { ref, computed, onMounted } from 'vue'
import { todoApi } from './api/todo'

const todos = ref([])
const total = ref(0)
const page = ref(1)
const pageSize = ref(5)
const pages = computed(() => Math.max(1, Math.ceil(total.value / pageSize.value)))

const status = ref('all')
const keyword = ref('')
const tagFilter = ref('')

const loading = ref(false)
const error = ref('')

const form = ref({
  title: '',
  description: '',
  tags: ''
})

function parseTags(text) {
  return text
    .split(/[,，]/)
    .map((s) => s.trim())
    .filter(Boolean)
}

async function load() {
  loading.value = true
  error.value = ''
  try {
    const params = { page: page.value, page_size: pageSize.value }
    let data

    if (keyword.value.trim()) {
      data = await todoApi.search({ keyword: keyword.value.trim(), ...params })
    } else if (tagFilter.value.trim()) {
      data = await todoApi.byTag(tagFilter.value.trim(), params)
    } else {
      data = await todoApi.list({ status: status.value, ...params })
    }

    todos.value = data.items
    total.value = data.total

    if (page.value > pages.value && pages.value >= 1) {
      page.value = pages.value
      await load()
    }
  } catch (e) {
    error.value = e.message
  } finally {
    loading.value = false
  }
}

async function addTodo() {
  if (!form.value.title.trim()) {
    error.value = '标题不能为空'
    return
  }
  try {
    await todoApi.create({
      title: form.value.title,
      description: form.value.description,
      tags: parseTags(form.value.tags)
    })
    form.value = { title: '', description: '', tags: '' }
    page.value = 1
    await load()
  } catch (e) {
    error.value = e.message
  }
}

function changeStatus() {
  keyword.value = ''
  tagFilter.value = ''
  page.value = 1
  load()
}

function doSearch() {
  tagFilter.value = ''
  page.value = 1
  load()
}

function doTagFilter() {
  keyword.value = ''
  page.value = 1
  load()
}

function clearFilters() {
  keyword.value = ''
  tagFilter.value = ''
  status.value = 'all'
  page.value = 1
  load()
}

async function toggleComplete(todo) {
  try {
    if (todo.completed) {
      await todoApi.pending(todo.id)
    } else {
      await todoApi.complete(todo.id)
    }
    await load()
  } catch (e) {
    error.value = e.message
  }
}

async function editTags(todo) {
  const input = prompt('请输入标签，用逗号分隔', todo.tags.join(','))
  if (input === null) return
  try {
    await todoApi.updateTags(todo.id, parseTags(input))
    await load()
  } catch (e) {
    error.value = e.message
  }
}

async function removeTodo(todo) {
  if (!confirm(`确定删除「${todo.title}」吗？`)) return
  try {
    await todoApi.remove(todo.id)
    await load()
  } catch (e) {
    error.value = e.message
  }
}

async function batchCompleteAll() {
  try {
    await todoApi.completeAll()
    await load()
  } catch (e) {
    error.value = e.message
  }
}

async function batchPendingAll() {
  try {
    await todoApi.pendingAll()
    await load()
  } catch (e) {
    error.value = e.message
  }
}

async function batchDeleteCompleted() {
  if (!confirm('确定删除所有已完成事项吗？')) return
  try {
    await todoApi.removeCompleted()
    await load()
  } catch (e) {
    error.value = e.message
  }
}

async function batchDeletePending() {
  if (!confirm('确定删除所有待办事项吗？')) return
  try {
    await todoApi.removePending()
    await load()
  } catch (e) {
    error.value = e.message
  }
}

async function batchDeleteAll() {
  if (!confirm('确定删除所有事项吗？')) return
  try {
    await todoApi.removeAll()
    page.value = 1
    await load()
  } catch (e) {
    error.value = e.message
  }
}

function goPage(p) {
  if (p < 1 || p > pages.value) return
  page.value = p
  load()
}

onMounted(load)
</script>

<style>
body {
  margin: 0;
  font-family: Arial, "Microsoft YaHei", sans-serif;
  background: #f5f7fa;
}
.page {
  max-width: 1100px;
  margin: 0 auto;
  padding: 24px;
}
.card {
  background: #fff;
  border-radius: 8px;
  padding: 16px;
  margin-bottom: 16px;
  box-shadow: 0 1px 4px rgba(0, 0, 0, 0.08);
}
.form-row,
.toolbar {
  display: flex;
  gap: 8px;
  flex-wrap: wrap;
  margin-bottom: 8px;
}
input,
select {
  padding: 8px;
  border: 1px solid #dcdfe6;
  border-radius: 4px;
}
button {
  padding: 8px 12px;
  border: none;
  border-radius: 4px;
  background: #409eff;
  color: #fff;
  cursor: pointer;
}
button:disabled {
  background: #a0cfff;
  cursor: not-allowed;
}
button.danger {
  background: #f56c6c;
}
table {
  width: 100%;
  border-collapse: collapse;
}
th,
td {
  border-bottom: 1px solid #ebeef5;
  padding: 10px 8px;
  text-align: left;
  vertical-align: top;
}
.tag {
  display: inline-block;
  background: #ecf5ff;
  color: #409eff;
  border-radius: 4px;
  padding: 2px 6px;
  margin-right: 4px;
  font-size: 12px;
}
.actions {
  display: flex;
  gap: 6px;
  flex-wrap: wrap;
}
.pagination {
  margin-top: 12px;
  display: flex;
  gap: 12px;
  align-items: center;
}
.error {
  color: #f56c6c;
}
.empty {
  text-align: center;
  color: #909399;
}
</style>