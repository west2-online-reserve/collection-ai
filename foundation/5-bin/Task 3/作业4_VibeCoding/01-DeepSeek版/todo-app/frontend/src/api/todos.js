/**
 * 待办事项 API（与 docs/API.md 一一对应）。
 * 所有请求都走真实后端，不做任何本地 mock / 持久化。
 */
import { request } from './http.js';

const enc = (id) => encodeURIComponent(String(id));

/**
 * 查询事项列表（状态、关键字、标签可任意组合，分页）。
 * @param {{ status?: string, keyword?: string, tag?: string|null, page?: number, size?: number, signal?: AbortSignal }} params
 */
export function fetchTodos({ status = 'all', keyword = '', tag = null, page = 1, size = 6, signal } = {}) {
  return request('/todos', {
    method: 'GET',
    query: {
      status,
      keyword: keyword || undefined,
      tag: tag || undefined,
      page,
      size,
    },
    signal,
  });
}

/** 概览统计：全部 / 待办 / 已完成数量与标签分布。 */
export function fetchStats({ signal } = {}) {
  return request('/todos/stats', { method: 'GET', signal });
}

/** 新建待办；tag 为 null 表示无标签。 */
export function createTodo({ title, tag = null }) {
  return request('/todos', {
    method: 'POST',
    body: { title, tag: tag || null },
  });
}

/** 单条设置状态（done / pending）。 */
export function updateTodoStatus(id, status) {
  return request(`/todos/${enc(id)}/status`, {
    method: 'PATCH',
    body: { status },
  });
}

/** 单条设置 / 修改 / 清除标签；tag 为 null 表示清除。 */
export function updateTodoTag(id, tag) {
  return request(`/todos/${enc(id)}/tag`, {
    method: 'PATCH',
    body: { tag: tag === undefined ? null : tag },
  });
}

/** 删除单条（后端逻辑删除）。 */
export function deleteTodo(id) {
  return request(`/todos/${enc(id)}`, { method: 'DELETE' });
}

/** 批量设置全部有效事项的状态（done / pending）。 */
export function bulkUpdateStatus(status) {
  return request('/todos/status', {
    method: 'PATCH',
    body: { status },
  });
}

/** 批量删除：status = done | pending | all（后端逻辑删除，必须显式传 status）。 */
export function bulkDelete(status) {
  return request('/todos', {
    method: 'DELETE',
    query: { status },
  });
}

/** 健康检查（供部署探活 / 调试使用）。 */
export function fetchHealth() {
  return request('/health', { method: 'GET' });
}
