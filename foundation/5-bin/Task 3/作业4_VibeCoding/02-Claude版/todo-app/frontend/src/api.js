// 后端接口封装：统一处理 {code, message, data} 响应格式，失败时抛出带后端提示信息的 Error
const BASE = '/api/v1'

async function request(method, path, { params, body } = {}) {
  const url = new URL(BASE + path, window.location.origin)
  for (const [key, value] of Object.entries(params || {})) {
    if (value !== undefined && value !== null && value !== '') url.searchParams.set(key, value)
  }

  let res
  try {
    res = await fetch(url, {
      method,
      headers: body ? { 'Content-Type': 'application/json' } : undefined,
      body: body ? JSON.stringify(body) : undefined,
    })
  } catch {
    throw new Error('无法连接后端服务，请确认后端已启动')
  }

  let json
  try {
    json = await res.json()
  } catch {
    throw new Error(`服务器响应异常（HTTP ${res.status}）`)
  }
  if (!res.ok || json.code !== 0) throw new Error(json.message || `请求失败（HTTP ${res.status}）`)
  return json.data
}

const statusPath = { all: '/todos', completed: '/todos/completed', pending: '/todos/pending' }

export const api = {
  // 查
  list: (status, page, size) => request('GET', statusPath[status], { params: { page, size } }),
  search: (keyword, status, page, size) =>
    request('GET', '/todos/search', { params: { keyword, status, page, size } }),
  listByTag: (tag, status, page, size) =>
    request('GET', `/tags/${encodeURIComponent(tag)}/todos`, { params: { status, page, size } }),
  get: (id) => request('GET', `/todos/${id}`),
  tags: () => request('GET', '/tags'),

  // 增
  create: (todo) => request('POST', '/todos', { body: todo }),

  // 改
  update: (id, fields) => request('PATCH', `/todos/${id}`, { body: fields }),
  markCompleted: (id) => request('PATCH', `/todos/${id}/mark-completed`),
  markPending: (id) => request('PATCH', `/todos/${id}/mark-pending`),
  markAllCompleted: () => request('PATCH', '/todos/mark-all-completed'),
  markAllPending: () => request('PATCH', '/todos/mark-all-pending'),
  setTags: (id, tags) => request('PUT', `/todos/${id}/tags`, { body: { tags } }),

  // 删（后端为逻辑删除）
  remove: (id) => request('DELETE', `/todos/${id}`),
  removeCompleted: () => request('DELETE', '/todos/completed'),
  removePending: () => request('DELETE', '/todos/pending'),
  removeAll: () => request('DELETE', '/todos'),
}
