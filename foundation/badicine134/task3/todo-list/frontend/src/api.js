const API_BASE = '/api/v1'

export class ApiError extends Error {
  constructor(message, { status = 0, data = null } = {}) {
    super(message)
    this.name = 'ApiError'
    this.status = status
    this.data = data
  }
}

function buildQuery(params = {}) {
  const search = new URLSearchParams()
  for (const [key, value] of Object.entries(params)) {
    if (value === undefined || value === null || value === '') continue
    search.set(key, String(value))
  }
  const query = search.toString()
  return query ? `?${query}` : ''
}

async function request(path, { method = 'GET', body, params } = {}) {
  const headers = { Accept: 'application/json' }
  if (body !== undefined) headers['Content-Type'] = 'application/json'

  let response
  try {
    response = await fetch(`${API_BASE}${path}${buildQuery(params)}`, {
      method,
      headers,
      body: body === undefined ? undefined : JSON.stringify(body),
    })
  } catch (error) {
    throw new ApiError('无法连接服务器，请确认后端服务已经启动。', { data: error })
  }

  let payload = null
  const text = await response.text()
  if (text) {
    try {
      payload = JSON.parse(text)
    } catch {
      payload = null
    }
  }

  if (!response.ok || !payload || payload.code >= 400) {
    let message = payload?.message || `请求失败（HTTP ${response.status}）`
    const firstFieldError = payload?.data?.errors?.[0]?.message
    if (firstFieldError) message = `${message}：${firstFieldError}`
    throw new ApiError(message, { status: response.status, data: payload?.data ?? null })
  }

  if (!('data' in payload)) {
    throw new ApiError('服务器返回了无法识别的数据格式。', { status: response.status })
  }
  return payload.data
}

export const todoApi = {
  list({ status, keyword, tag, page, pageSize }) {
    return request('/todos', {
      params: {
        status,
        keyword,
        tag,
        page,
        page_size: pageSize,
      },
    })
  },

  get(id) {
    return request(`/todos/${id}`)
  },

  create({ title, description, tag }) {
    return request('/todos', {
      method: 'POST',
      body: { title, description, tag },
    })
  },

  setStatus(id, completed) {
    return request(`/todos/${id}/status`, {
      method: 'PATCH',
      body: { completed },
    })
  },

  setAllStatus(completed) {
    return request('/todos/status', {
      method: 'PATCH',
      body: { completed },
    })
  },

  setTag(id, tag) {
    return request(`/todos/${id}/tag`, {
      method: 'PATCH',
      body: { tag },
    })
  },

  remove(id) {
    return request(`/todos/${id}`, { method: 'DELETE' })
  },

  removeByStatus(status) {
    return request('/todos', {
      method: 'DELETE',
      params: { status },
    })
  },

  tags() {
    return request('/tags')
  },
}
