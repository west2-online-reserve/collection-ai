import { computed, reactive } from 'vue'
import { taskApi } from '../api/task_api'
import { tagApi } from '../api/tag_api'

const PAGE_SIZE = 8

export function useTaskList() {
  // 列表筛选、分页与增删改的统一状态
  const state = reactive({
    items: [],
    total: 0,
    page: 1,
    pageSize: PAGE_SIZE,
    totalPages: 0,
    status: 'all',
    keyword: '',
    activeTag: null,
    tags: [],
    counts: { all: 0, pending: 0, completed: 0 },
    loading: false,
    notice: '',
    error: '',
  })

  const hasPrev = computed(() => state.page > 1)
  const hasNext = computed(() => state.page < state.totalPages)

  function flash(message, isError = false) {
    // 短暂提示，四秒后自动消失
    if (isError) {
      state.error = message
    } else {
      state.notice = message
    }
    setTimeout(() => {
      state.error = ''
      state.notice = ''
    }, 4000)
  }

  async function loadTags() {
    // 拉取标签用于筛选与编辑
    try {
      state.tags = await tagApi.list()
    } catch (error) {
      flash(error.message, true)
    }
  }

  async function loadCounts() {
    // 分别取三种范围的总数
    try {
      const [all, pending, completed] = await Promise.all([
        taskApi.list({ status: 'all', page: 1, page_size: 1 }),
        taskApi.list({ status: 'pending', page: 1, page_size: 1 }),
        taskApi.list({ status: 'completed', page: 1, page_size: 1 }),
      ])
      state.counts = {
        all: all.total,
        pending: pending.total,
        completed: completed.total,
      }
    } catch (error) {
      flash(error.message, true)
    }
  }

  async function loadTasks() {
    // 按当前模式取一页数据
    state.loading = true
    try {
      let pageData = null
      if (state.activeTag) {
        pageData = await tagApi.listTasks(state.activeTag.id, state.page, state.pageSize)
      } else if (state.keyword) {
        pageData = await taskApi.search(state.keyword, state.page, state.pageSize)
      } else {
        pageData = await taskApi.list({
          status: state.status,
          page: state.page,
          page_size: state.pageSize,
        })
      }
      state.items = pageData.items
      state.total = pageData.total
      state.totalPages = pageData.total_pages
      if (state.totalPages > 0 && state.page > state.totalPages) {
        state.page = state.totalPages
        await loadTasks()
      }
    } catch (error) {
      flash(error.message, true)
    } finally {
      state.loading = false
    }
  }

  async function refresh() {
    // 列表、标签与计数一起刷新
    await Promise.all([loadTasks(), loadTags(), loadCounts()])
  }

  async function changeStatus(status) {
    state.status = status
    state.activeTag = null
    state.keyword = ''
    state.page = 1
    await loadTasks()
  }

  async function changeTag(tag) {
    state.activeTag = tag
    state.keyword = ''
    if (tag) {
      state.status = 'all'
    }
    state.page = 1
    await loadTasks()
  }

  async function search(keyword) {
    state.keyword = keyword.trim()
    state.activeTag = null
    state.status = 'all'
    state.page = 1
    await loadTasks()
  }

  async function goPage(page) {
    if (page < 1 || (state.totalPages > 0 && page > state.totalPages)) {
      return
    }
    state.page = page
    await loadTasks()
  }

  async function createTask(payload) {
    try {
      await taskApi.create(payload)
      flash('已添加事项')
      state.page = 1
      await refresh()
      return true
    } catch (error) {
      flash(error.message, true)
      return false
    }
  }

  async function updateTask(taskId, payload) {
    try {
      await taskApi.update(taskId, payload)
      flash('已保存修改')
      await refresh()
      return true
    } catch (error) {
      flash(error.message, true)
      return false
    }
  }

  async function replaceTags(taskId, tags) {
    try {
      await taskApi.replaceTags(taskId, tags)
      flash('标签已更新')
      await refresh()
      return true
    } catch (error) {
      flash(error.message, true)
      return false
    }
  }

  async function toggleTask(task) {
    const nextStatus = task.status === 'completed' ? 'pending' : 'completed'
    try {
      await taskApi.changeStatus(task.id, nextStatus)
      await refresh()
    } catch (error) {
      flash(error.message, true)
    }
  }

  async function changeAllStatus(status) {
    try {
      const result = await taskApi.changeAllStatus(status)
      flash(`已更新 ${result.affected} 条事项`)
      await refresh()
    } catch (error) {
      flash(error.message, true)
    }
  }

  async function removeTask(task) {
    try {
      await taskApi.remove(task.id)
      flash('已删除事项')
      await refresh()
    } catch (error) {
      flash(error.message, true)
    }
  }

  async function removeByStatus(status) {
    try {
      const result = await taskApi.removeByStatus(status, true)
      flash(`已删除 ${result.affected} 条事项`)
      state.page = 1
      await refresh()
    } catch (error) {
      flash(error.message, true)
    }
  }

  return {
    state,
    hasPrev,
    hasNext,
    refresh,
    loadTasks,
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
  }
}
