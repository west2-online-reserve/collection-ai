async function request(path, { method = 'GET', body } = {}) {
  const response = await fetch('/api' + path, {
    method,
    headers: body ? { 'Content-Type': 'application/json' } : undefined,
    body: body ? JSON.stringify(body) : undefined,
  })
  if (!response.ok) {
    const error = await response.json().catch(() => ({}))
    const detail = typeof error.detail === 'string' ? error.detail : null
    throw new Error(detail ?? (response.status === 422 ? '请检查输入格式或长度。' : '请求失败，请稍后重试。'))
  }
  return response.json()
}

export const api = {
  list: filters => request('/todos?' + new URLSearchParams(filters)),
  tags: () => request('/tags'),
  get: id => request('/todos/' + id),
  create: body => request('/todos', { method: 'POST', body }),
  setStatus: (completed, id) => request(id ? '/todos/' + id + '/status' : '/todos/status', {
    method: 'PATCH', body: { completed },
  }),
  update: (id, body) => request('/todos/' + id, {
    method: 'PUT', body,
  }),
  dueReminders: () => request('/reminders/due', { method: 'POST' }),
  remove: id => request('/todos/' + id, { method: 'DELETE' }),
  removeMany: status => request('/todos?' + new URLSearchParams({ status }), { method: 'DELETE' }),
}

