import axios from 'axios'

const http = axios.create({
  baseURL: 'http://127.0.0.1:8000/api',
  timeout: 10000
})

http.interceptors.response.use(
  (res) => {
    if (res.data.code !== 0) {
      return Promise.reject(new Error(res.data.message || '请求失败'))
    }
    return res.data.data
  },
  (err) => {
    const message = err.response?.data?.message || err.message || '网络错误'
    return Promise.reject(new Error(message))
  }
)

export const todoApi = {
  list(params) {
    return http.get('/todos', { params })
  },
  search(params) {
    return http.get('/todos/search', { params })
  },
  byTag(tag, params) {
    return http.get(`/todos/tag/${encodeURIComponent(tag)}`, { params })
  },
  get(id) {
    return http.get(`/todos/${id}`)
  },
  create(data) {
    return http.post('/todos', data)
  },
  complete(id) {
    return http.patch(`/todos/${id}/complete`)
  },
  completeAll() {
    return http.patch('/todos/complete-all')
  },
  pending(id) {
    return http.patch(`/todos/${id}/pending`)
  },
  pendingAll() {
    return http.patch('/todos/pending-all')
  },
  updateTags(id, tags) {
    return http.put(`/todos/${id}/tags`, { tags })
  },
  remove(id) {
    return http.delete(`/todos/${id}`)
  },
  removeCompleted() {
    return http.delete('/todos/completed')
  },
  removePending() {
    return http.delete('/todos/pending')
  },
  removeAll() {
    return http.delete('/todos')
  }
}