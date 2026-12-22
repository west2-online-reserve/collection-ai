import http from './http'

export class TaskApi {
  // 事项资源的接口封装

  list(params) {
    return http.get('/tasks', { params })
  }

  search(keyword, page, pageSize) {
    return http.get('/tasks/search', {
      params: { keyword, page, page_size: pageSize },
    })
  }

  getById(taskId) {
    return http.get(`/tasks/${taskId}`)
  }

  create(payload) {
    return http.post('/tasks', payload)
  }

  update(taskId, payload) {
    return http.patch(`/tasks/${taskId}`, payload)
  }

  changeStatus(taskId, status) {
    return http.patch(`/tasks/${taskId}/status`, { status })
  }

  changeAllStatus(status) {
    return http.patch('/tasks/status', { status })
  }

  replaceTags(taskId, tags) {
    return http.put(`/tasks/${taskId}/tags`, { tags })
  }

  remove(taskId) {
    return http.delete(`/tasks/${taskId}`)
  }

  removeByStatus(status, confirm = false) {
    return http.delete('/tasks', { params: { status, confirm } })
  }
}

export const taskApi = new TaskApi()
