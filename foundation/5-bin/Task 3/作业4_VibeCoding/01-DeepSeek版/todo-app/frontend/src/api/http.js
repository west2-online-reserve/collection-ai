/**
 * 极简 fetch 封装：统一解析后端 `{ code, msg, data }` 信封。
 *
 * - 默认同源相对路径（由 Vite dev/preview 代理或 FastAPI 静态托管承接）；
 * - 可通过 `VITE_API_BASE_URL` 指向独立后端（如 http://127.0.0.1:8000）；
 * - 失败时优先抛出后端信封里的 `msg`，网络错误 / 非 JSON 响应给出可读兜底文案；
 * - AbortError 原样抛出，交由调用方按「请求已被新请求取代」静默处理。
 */

const RAW_BASE = import.meta.env.VITE_API_BASE_URL || '';

/** 去掉末尾斜杠，避免拼出 `//todos`。空串表示同源相对路径。 */
export const API_BASE = String(RAW_BASE).replace(/\/+$/, '');

export class ApiError extends Error {
  constructor(message, { status = 0, code = 0, data = null } = {}) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.code = code;
    this.data = data;
  }
}

function buildUrl(path, query) {
  const url = `${API_BASE}${path}`;
  if (!query) return url;
  const params = new URLSearchParams();
  Object.entries(query).forEach(([key, value]) => {
    if (value === undefined || value === null || value === '') return;
    params.append(key, String(value));
  });
  const qs = params.toString();
  return qs ? `${url}?${qs}` : url;
}

function fallbackMessage(status) {
  if (status === 502 || status === 503 || status === 504) return '无法连接到后端服务，请确认后端已启动后重试';
  if (status === 404) return '请求的接口不存在（404）';
  if (status === 405) return '请求方法不被允许（405）';
  if (status >= 500) return '服务器暂时开小差了，请稍后重试';
  return `请求失败（HTTP ${status}）`;
}

/**
 * @param {string} path 以 `/` 开头的接口路径
 * @param {{ method?: string, query?: Record<string, unknown>, body?: unknown, signal?: AbortSignal }} [options]
 * @returns {Promise<any>} 信封中的 data
 */
export async function request(path, { method = 'GET', query, body, signal } = {}) {
  const url = buildUrl(path, query);
  const headers = { Accept: 'application/json' };
  const init = { method, headers, signal };
  if (body !== undefined) {
    headers['Content-Type'] = 'application/json';
    init.body = JSON.stringify(body);
  }

  let response;
  try {
    response = await fetch(url, init);
  } catch (error) {
    if (error && error.name === 'AbortError') throw error;
    throw new ApiError('网络连接失败，请检查网络或确认后端服务已启动后重试', {
      status: 0,
      code: 'NETWORK_ERROR',
    });
  }

  let text = '';
  try {
    text = await response.text();
  } catch (error) {
    if (error && error.name === 'AbortError') throw error;
    text = '';
  }

  let payload = null;
  if (text) {
    try {
      payload = JSON.parse(text);
    } catch {
      payload = null;
    }
  }

  const hasEnvelope = payload && typeof payload === 'object' && !Array.isArray(payload);
  const businessOk = response.ok && hasEnvelope && Number(payload.code) === 200;

  if (businessOk) return payload.data;

  // 错误：优先展示统一信封中的 msg（后端错误提示可直接给用户看）。
  let message = '';
  if (hasEnvelope && typeof payload.msg === 'string' && payload.msg.trim()) {
    message = payload.msg.trim();
  } else if (hasEnvelope && typeof payload.detail === 'string' && payload.detail.trim()) {
    message = payload.detail.trim();
  } else if (hasEnvelope && payload.detail) {
    message = '请求参数有误，请检查后重试';
  } else {
    message = fallbackMessage(response.status);
  }

  throw new ApiError(message, {
    status: response.status,
    code: hasEnvelope && payload.code !== undefined ? payload.code : response.status,
    data: hasEnvelope ? payload.data ?? null : payload,
  });
}
