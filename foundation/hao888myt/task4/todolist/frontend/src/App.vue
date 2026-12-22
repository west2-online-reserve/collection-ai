<script setup>
import { onMounted, ref } from 'vue'
import PageBar from './components/PageBar.vue'
import TagFilter from './components/TagFilter.vue'
import TaskForm from './components/TaskForm.vue'
import TaskItem from './components/TaskItem.vue'
import { useTaskList } from './composables/use_task_list'

const {
  state,
  refresh,
  changeStatus,
  changeTag,
  search,
  goPage,
  createTask,
  updateTask,
  replaceTags,
  toggleTask,
  changeAllStatus,
  removeTask,
  removeByStatus,
} = useTaskList()

const keywordInput = ref('')

const tabs = [
  { value: 'all', label: '全部', countKey: 'all' },
  { value: 'pending', label: '待办', countKey: 'pending' },
  { value: 'completed', label: '已完成', countKey: 'completed' },
]

function listTitle() {
  // 根据当前筛选给出列表标题
  if (state.activeTag) {
    return `标签「${state.activeTag.name}」`
  }
  if (state.keyword) {
    return `搜索「${state.keyword}」`
  }
  if (state.status === 'pending') {
    return '待办事项'
  }
  if (state.status === 'completed') {
    return '已完成事项'
  }
  return '全部事项'
}

async function handleCreate(payload) {
  return createTask(payload)
}

async function handleSearch() {
  await search(keywordInput.value)
}

async function handleTagSelect(tag) {
  await changeTag(tag)
}

async function handleTabSelect(status) {
  keywordInput.value = ''
  await changeStatus(status)
}

async function handleSave(payload) {
  const updated = await updateTask(payload.id, {
    title: payload.title,
    description: payload.description,
  })
  if (!updated) {
    return
  }
  await replaceTags(payload.id, payload.tags)
}

async function handleToggle(task) {
  await toggleTask(task)
}

async function handleRemove(task) {
  await removeTask(task)
}

async function handleAllStatus(status) {
  await changeAllStatus(status)
}

async function handleDeleteByStatus(status, label) {
  const confirmed = window.confirm(`确定删除所有${label}事项吗？该操作只打删除标记。`)
  if (!confirmed) {
    return
  }
  await removeByStatus(status)
}

async function handleDeleteAll() {
  const confirmed = window.confirm('确定清空全部事项吗？逻辑删除后不可在界面找回。')
  if (!confirmed) {
    return
  }
  await removeByStatus('all')
}

onMounted(async () => {
  await refresh()
})
</script>

<template>
  <div class="page">
    <header class="hero">
      <div>
        <p class="eyebrow">Vue 3 · FastAPI · SQLite</p>
        <h1>待办清单</h1>
        <p class="subtitle">记录、归类、完成。数据落在本地，删除只是打标记。</p>
      </div>
      <div class="stats">
        <div class="stat">
          <span class="stat-value">{{ state.counts.all }}</span>
          <span class="stat-label">全部</span>
        </div>
        <div class="stat">
          <span class="stat-value">{{ state.counts.pending }}</span>
          <span class="stat-label">待办</span>
        </div>
        <div class="stat">
          <span class="stat-value">{{ state.counts.completed }}</span>
          <span class="stat-label">已完成</span>
        </div>
      </div>
    </header>

    <section class="panel">
      <h2 class="panel-title">新建事项</h2>
      <TaskForm :submit-task="handleCreate" />
    </section>

    <section class="panel">
      <div class="toolbar">
        <div class="tabs">
          <button
            v-for="tab in tabs"
            :key="tab.value"
            type="button"
            class="tab"
            :class="{ active: state.status === tab.value && !state.activeTag && !state.keyword }"
            @click="handleTabSelect(tab.value)"
          >
            {{ tab.label }}
            <span class="tab-count">{{ state.counts[tab.countKey] }}</span>
          </button>
        </div>
        <form class="search" @submit.prevent="handleSearch">
          <input v-model="keywordInput" class="input search-input" type="search" placeholder="搜索标题或描述" />
          <button class="ghost" type="submit">搜索</button>
        </form>
      </div>

      <TagFilter :tags="state.tags" :active-id="state.activeTag ? state.activeTag.id : null" @select="handleTagSelect" />

      <div class="list-head">
        <h2 class="list-title">{{ listTitle() }}</h2>
        <div class="bulk">
          <button class="ghost small" type="button" @click="handleAllStatus('completed')">全部完成</button>
          <button class="ghost small" type="button" @click="handleAllStatus('pending')">全部待办</button>
          <button class="ghost small danger-text" type="button" @click="handleDeleteByStatus('completed', '已完成')">
            删除已完成
          </button>
          <button class="ghost small danger-text" type="button" @click="handleDeleteByStatus('pending', '待办')">
            删除待办
          </button>
          <button class="ghost small danger-text" type="button" @click="handleDeleteAll">清空全部</button>
        </div>
      </div>

      <div class="task-list" :class="{ dim: state.loading }">
        <TaskItem
          v-for="task in state.items"
          :key="task.id"
          :task="task"
          @toggle="handleToggle"
          @save="handleSave"
          @remove="handleRemove"
        />
        <p v-if="!state.loading && !state.items.length" class="empty">
          这里还很空，先添加第一件事吧。
        </p>
      </div>

      <PageBar :page="state.page" :total-pages="state.totalPages" :total="state.total" @change="goPage" />
    </section>

    <p v-if="state.notice || state.error" class="toast" :class="{ error: state.error }">
      {{ state.error || state.notice }}
    </p>
  </div>
</template>
