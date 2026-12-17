#!/usr/bin/env node
/**
 * 拾光清单 · 真实浏览器端到端验收脚本（e2e/ui_test.mjs）
 * ---------------------------------------------------------------------------
 * 一条命令自包含运行：
 *     cd e2e && npm ci && node ui_test.mjs
 *
 * 它做什么：
 *   1. 在 e2e/.tmp/ 下创建隔离的临时数据库与临时目录（不触碰 backend/data/todo.db、不占用 8000）；
 *   2. 用项目内 .venv/bin/python 启动一个随机空闲端口的 FastAPI 测试服务，由它托管 frontend/dist；
 *   3. 用 playwright-core 驱动本机已安装的 Google Chrome（headless，不下载任何浏览器），
 *      以真实点击 / 输入验收全部核心用户流程（空态、添加、状态、标签、搜索、分页、删除、
 *      批量、刷新持久化、响应式与可访问性基础、/docs）；
 *   4. 另外启动 Vite dev server（独立端口），对开发代理做最小冒烟；
 *   5. 把 README 用的截图写入 docs/screenshots/（desktop.png / mobile.png 及补充截图）；
 *   6. 清理自己启动的全部子进程与临时文件；任何断言失败都会以非 0 退出码结束，
 *      并把失败截图 / HTML / 控制台与网络日志留在 e2e/.tmp/<run>/ 供诊断。
 *
 * 环境变量：
 *   CHROME_PATH   本机 Chrome 可执行文件路径（默认 macOS 的
 *                 /Applications/Google Chrome.app/Contents/MacOS/Google Chrome；
 *                 其它系统也可以指向 chromium / chrome 可执行文件）
 *   E2E_HEADED=1  有头模式运行（调试用，默认 headless）
 *   E2E_SKIP_DEV=1 跳过 Vite dev 代理冒烟（默认会跑）
 *   E2E_KEEP=1    运行结束后保留 e2e/.tmp/<run>/（默认成功时清理，失败时保留）
 *
 * 说明：
 *   - 所有业务交互（添加、勾选、改标签、搜索、筛选、分页、删除、批量…）都通过真实 UI 完成；
 *     脚本仅用 Node 的 fetch 做两件事：a) 交叉核对持久化结果；b) 为截图准备一组示例数据。
 *   - 测试数据是确定的固定文案；截图示例数据与断言数据互不依赖。
 */
import fs from 'node:fs';
import path from 'node:path';
import net from 'node:net';
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';

// ---------------------------------------------------------------------------
// 路径与临时目录（必须在加载 playwright-core 之前把 TMPDIR 指到项目内，
// 这样 Chrome 的临时 profile 也不会落到项目外）
// ---------------------------------------------------------------------------
const E2E_DIR = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(E2E_DIR, '..');
const TMP_ROOT = path.join(E2E_DIR, '.tmp');
const SCREENSHOT_DIR = path.join(ROOT, 'docs', 'screenshots');
const RUN_STAMP = new Date().toISOString().replace(/[:.]/g, '-');
const RUN_DIR = path.join(TMP_ROOT, `run-${RUN_STAMP}-${process.pid}`);
const CHROME_TMP = path.join(RUN_DIR, 'tmp');
fs.mkdirSync(CHROME_TMP, { recursive: true });
fs.mkdirSync(SCREENSHOT_DIR, { recursive: true });
process.env.TMPDIR = CHROME_TMP;
process.env.TMP = CHROME_TMP;
process.env.TEMP = CHROME_TMP;

const { chromium } = await import('playwright-core');

// ---------------------------------------------------------------------------
// 配置
// ---------------------------------------------------------------------------
const PYTHON = path.join(ROOT, '.venv', 'bin', 'python');
const BACKEND_DIR = path.join(ROOT, 'backend');
const FRONTEND_DIR = path.join(ROOT, 'frontend');
const DIST_INDEX = path.join(FRONTEND_DIR, 'dist', 'index.html');
const CHROME_PATH = process.env.CHROME_PATH || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const HEADLESS = process.env.E2E_HEADED !== '1';
const SKIP_DEV = process.env.E2E_SKIP_DEV === '1';
const KEEP_TMP = process.env.E2E_KEEP === '1';
const ACTION_TIMEOUT = 10000;
const NAV_TIMEOUT = 20000;

const DESKTOP_VIEWPORT = { width: 1440, height: 1000 };
const MOBILE_VIEWPORT = { width: 390, height: 844 };
const TABLET_VIEWPORT = { width: 768, height: 1024 };

// 测试用固定文案（断言不依赖随机数据）
const T = {
  a1: { title: '整理本周读书笔记', tag: '学习' },
  a2: { title: '周末去公园散步', tag: null },
  a3: { title: '记录一个灵感', tag: '灵感' },
  // 分页阶段通过 UI 逐条添加的 10 条（顺序即添加顺序，越晚添加越靠前）
  p: [
    { title: '复习线性代数第三章', tag: '学习' },
    { title: '给妈妈打个电话', tag: '生活' },
    { title: '准备周一项目周报', tag: '工作' },
    { title: '复习英语听力真题', tag: '学习' },
    { title: '整理书架与旧物', tag: '生活' },
    { title: '处理紧急报销单据', tag: '紧急' },
    { title: '复习线性代数习题课', tag: '学习' },
    { title: '预约年度体检', tag: '生活' },
    { title: '回复客户邮件', tag: '工作' },
    { title: '阅读《置身事内》第二章', tag: '学习' },
  ],
};

// 截图用示例数据（美观、中文、各类标签、待办/完成混合；共 11 条 → size=6 时两页）
const SHOWCASE = [
  { title: '晨间冥想与拉伸 15 分钟', tag: '生活', done: true },
  { title: '整理本周读书笔记：《置身事内》', tag: '学习', done: false },
  { title: '提交季度项目复盘报告', tag: '工作', done: false },
  { title: '给妈妈打个电话，约周末回家吃饭', tag: '生活', done: true },
  { title: '复习线性代数第三章错题', tag: '学习', done: false },
  { title: '处理紧急报销单据（周五前）', tag: '紧急', done: false },
  { title: '回复客户关于交付排期的邮件', tag: '工作', done: true },
  { title: '预约年度体检', tag: '生活', done: false },
  { title: '阅读《人类简史》第四章并写摘要', tag: '学习', done: false },
  { title: '为阳台的绿植换盆浇水', tag: '灵感', done: false },
  { title: '准备周会分享的三页幻灯片', tag: '工作', done: true },
];

// ---------------------------------------------------------------------------
// 轻量断言 / 步骤报告
// ---------------------------------------------------------------------------
class AssertionError extends Error {}
function assert(condition, message) {
  if (!condition) throw new AssertionError(message);
}
function assertEqual(actual, expected, message) {
  if (actual !== expected) {
    throw new AssertionError(`${message}（期望 ${JSON.stringify(expected)}，实际 ${JSON.stringify(actual)}）`);
  }
}
function assertIncludes(haystack, needle, message) {
  if (typeof haystack !== 'string' || !haystack.includes(needle)) {
    throw new AssertionError(`${message}（期望包含 ${JSON.stringify(needle)}，实际 ${JSON.stringify(haystack)}）`);
  }
}
function assertNotIncludes(haystack, needle, message) {
  if (typeof haystack === 'string' && haystack.includes(needle)) {
    throw new AssertionError(`${message}（不应包含 ${JSON.stringify(needle)}，实际 ${JSON.stringify(haystack)}）`);
  }
}

const results = [];
let groupTitle = '';
function group(title) {
  groupTitle = title;
  console.log(`\n━━━ ${title} ━━━`);
}
async function step(name, fn) {
  const started = Date.now();
  const entry = { group: groupTitle, name, status: 'PASS', ms: 0, error: null };
  try {
    await fn();
    entry.ms = Date.now() - started;
    results.push(entry);
    console.log(`  PASS  ${name}  (${entry.ms}ms)`);
  } catch (err) {
    entry.status = 'FAIL';
    entry.ms = Date.now() - started;
    entry.error = err instanceof Error ? err.stack || err.message : String(err);
    results.push(entry);
    console.log(`  FAIL  ${name}  (${entry.ms}ms)`);
    console.log(`        → ${err instanceof Error ? err.message : err}`);
    throw err;
  }
}

let browser = null;
const managedChildren = [];
let activePage = null;
let failureCount = 0;
const runErrors = [];
const phaseLog = [];
const runMeta = { screenshots: [], docs: null, devProxy: null, keyboardFocus: null, dist: null };

function logPhase(msg) {
  const line = `[${new Date().toISOString()}] ${msg}`;
  phaseLog.push(line);
  console.log(`\n• ${msg}`);
}

// ---------------------------------------------------------------------------
// 进程 / 端口 / HTTP 工具
// ---------------------------------------------------------------------------
const delay = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

async function getFreePort() {
  return new Promise((resolve, reject) => {
    const srv = net.createServer();
    srv.unref();
    srv.once('error', reject);
    srv.listen(0, '127.0.0.1', () => {
      const { port } = srv.address();
      srv.close(() => resolve(port));
    });
  });
}

function spawnManaged(cmd, args, { cwd, env, logFile, name }) {
  const fd = fs.openSync(logFile, 'a');
  const child = spawn(cmd, args, {
    cwd,
    env: { ...process.env, ...env },
    stdio: ['ignore', fd, fd],
    detached: process.platform !== 'win32',
  });
  child.__name = name;
  child.__logFile = logFile;
  child.__fd = fd;
  managedChildren.push(child);
  return child;
}

async function stopManaged(child, { timeoutMs = 4000 } = {}) {
  if (!child) return;
  const signalGroup = (signal) => {
    try {
      if (process.platform !== 'win32' && child.pid) process.kill(-child.pid, signal);
      else child.kill(signal);
    } catch {
      try { child.kill(signal); } catch { /* already gone */ }
    }
  };
  if (child.exitCode !== null || child.signalCode !== null) {
    try { fs.closeSync(child.__fd); } catch { /* ignore */ }
    return;
  }
  const exited = new Promise((resolve) => child.once('exit', resolve));
  signalGroup('SIGTERM');
  const graceful = await Promise.race([exited.then(() => true), delay(timeoutMs).then(() => false)]);
  if (!graceful) {
    signalGroup('SIGKILL');
    await Promise.race([exited, delay(1500)]);
  }
  try { fs.closeSync(child.__fd); } catch { /* ignore */ }
}

async function fetchJson(url, options = {}) {
  const res = await fetch(url, { ...options, signal: AbortSignal.timeout(8000) });
  let body = null;
  try { body = await res.json(); } catch { /* not json */ }
  return { status: res.status, body };
}

async function waitForHealth(baseUrl, child, timeoutMs = 40000) {
  const deadline = Date.now() + timeoutMs;
  let lastErr = null;
  while (Date.now() < deadline) {
    if (child && child.exitCode !== null) {
      throw new Error(`测试后端提前退出（exit=${child.exitCode}），日志：${child.__logFile}`);
    }
    try {
      const res = await fetch(`${baseUrl}/health`, { signal: AbortSignal.timeout(1500) });
      if (res.ok) {
        const json = await res.json().catch(() => null);
        if (json && json.code === 200 && json.data && json.data.status === 'ok') return json;
      }
    } catch (err) {
      lastErr = err;
    }
    await delay(150);
  }
  throw new Error(`等待测试后端就绪超时（${timeoutMs}ms）：${lastErr ? lastErr.message : 'no response'}`);
}

function readTail(file, maxLines = 40) {
  try {
    const text = fs.readFileSync(file, 'utf8');
    return text.split('\n').slice(-maxLines).join('\n');
  } catch {
    return '(no log)';
  }
}

function pngDimensions(buffer) {
  if (!buffer || buffer.length < 24 || buffer.toString('ascii', 1, 4) !== 'PNG') return { width: 0, height: 0 };
  return { width: buffer.readUInt32BE(16), height: buffer.readUInt32BE(20) };
}

// ---------------------------------------------------------------------------
// 浏览器侧：网络 / 控制台 / 失败请求 / 外部域请求 监听
// ---------------------------------------------------------------------------
function isLoopbackUrl(rawUrl) {
  try {
    const u = new URL(rawUrl);
    if (['data:', 'blob:', 'about:', 'file:'].includes(u.protocol)) return true;
    return ['127.0.0.1', 'localhost', '::1', '[::1]'].includes(u.hostname);
  } catch {
    return true;
  }
}

function createTracker(page, { label, allowExternal = false }) {
  const tracker = {
    label,
    allowExternal,
    consoleErrors: [],
    consoleWarnings: [],
    pageErrors: [],
    requestFailed: [],
    aborted: [],
    httpErrors: [],
    external: [],
    requests: [],
    responses: [],
    allowedHttp: [], // {method, url: RegExp|string, status} 预期内的 4xx/5xx
    allowedConsole: [], // RegExp 允许的 console.error（如预期 422 引发的浏览器资源日志）
    allowedExternal: [], // RegExp 允许的外部请求（仅 /docs 的 Swagger CDN 等）
  };
  page.on('console', (msg) => {
    const type = msg.type();
    const entry = { text: msg.text(), location: msg.location() };
    if (type === 'error') tracker.consoleErrors.push(entry);
    else if (type === 'warning') tracker.consoleWarnings.push(entry);
  });
  page.on('pageerror', (err) => tracker.pageErrors.push(String((err && err.stack) || err)));
  page.on('request', (req) => {
    const url = req.url();
    const entry = { method: req.method(), url, resourceType: req.resourceType() };
    tracker.requests.push(entry);
    if (!isLoopbackUrl(url)) tracker.external.push(entry);
  });
  page.on('response', (res) => {
    const req = res.request();
    const entry = { method: req.method(), url: res.url(), status: res.status() };
    tracker.responses.push(entry);
    if (res.status() >= 400) tracker.httpErrors.push(entry);
  });
  page.on('requestfailed', (req) => {
    const failure = req.failure();
    const errorText = failure ? failure.errorText : 'unknown error';
    const entry = { method: req.method(), url: req.url(), resourceType: req.resourceType(), error: errorText };
    if (/ERR_ABORTED/i.test(errorText)) tracker.aborted.push(entry);
    else tracker.requestFailed.push(entry);
  });
  return tracker;
}

function collectTrackerIssues(tracker) {
  const issues = [];
  for (const e of tracker.pageErrors) issues.push(`pageerror: ${e.split('\n')[0]}`);
  for (const e of tracker.consoleErrors) {
    if (tracker.allowedConsole.some((re) => re.test(e.text))) continue;
    issues.push(`console.error: ${e.text}`);
  }
  for (const e of tracker.requestFailed) issues.push(`requestfailed: ${e.method} ${e.url} → ${e.error}`);
  for (const e of tracker.httpErrors) {
    if (tracker.allowedHttp.some((a) => a.status === e.status && a.method === e.method && (a.url instanceof RegExp ? a.url.test(e.url) : e.url.includes(a.url)))) continue;
    issues.push(`HTTP ${e.status}: ${e.method} ${e.url}`);
  }
  if (!tracker.allowExternal) {
    for (const e of tracker.external) {
      if (tracker.allowedExternal.some((re) => re.test(e.url))) continue;
      issues.push(`external request: ${e.method} ${e.url}（${e.resourceType}）`);
    }
  }
  return issues;
}

function assertTrackerClean(tracker, context) {
  const issues = collectTrackerIssues(tracker);
  assert(issues.length === 0, `${context}：发现 ${issues.length} 个控制台/网络异常：\n  - ${issues.join('\n  - ')}`);
}

// ---------------------------------------------------------------------------
// 浏览器侧：等待 / 定位 / 读取工具
// ---------------------------------------------------------------------------
async function waitForAppReady(page) {
  await page.waitForSelector('[data-testid="add-form"]', { state: 'visible', timeout: NAV_TIMEOUT });
  await page.waitForFunction(
    () => {
      const list = document.querySelector('[data-testid="todo-list"]');
      const empty = document.querySelector('[data-testid="empty-state"]');
      return Boolean(list || empty);
    },
    null,
    { timeout: NAV_TIMEOUT },
  );
  await page.waitForLoadState('networkidle').catch(() => {});
}

/** 等待某个 GET /todos 列表响应（可带查询参数条件）。 */
function waitForTodosResponse(page, { method = 'GET', predicate, timeout = ACTION_TIMEOUT } = {}) {
  return page.waitForResponse((res) => {
    try {
      const req = res.request();
      if (req.method() !== method) return false;
      const u = new URL(res.url());
      if (!/\/todos$/.test(u.pathname)) return false;
      return predicate ? predicate(u, res) : true;
    } catch {
      return false;
    }
  }, { timeout });
}

async function withResponse(page, matcher, action, timeout = ACTION_TIMEOUT) {
  const [res] = await Promise.all([page.waitForResponse(matcher, { timeout }), action()]);
  return res;
}

/** 读取列表当前可见事项：id、标题、状态、标签文本。 */
async function readVisibleItems(page) {
  return page.$$eval('[data-testid="todo-item"]', (els) =>
    els.map((el) => ({
      id: el.getAttribute('data-id'),
      status: el.getAttribute('data-status'),
      title: el.querySelector('[data-testid="todo-title"]')?.textContent?.trim() || '',
      text: (el.innerText || '').replace(/\s+/g, ' ').trim(),
      hasEditTag: Boolean(el.querySelector('[data-testid="edit-tag"]')),
    })),
  );
}

async function readTitles(page) {
  return (await readVisibleItems(page)).map((it) => it.title);
}

/** 读取某个统计数字（stat-total / stat-pending / stat-done），容忍数字旁有装饰性文字。 */
async function readStat(page, testid) {
  const loc = page.locator(`[data-testid="${testid}"]`);
  await loc.first().waitFor({ state: 'attached', timeout: ACTION_TIMEOUT });
  return (await loc.first().innerText()).trim();
}

function parseLeadingInt(text) {
  const m = String(text).replace(/\s+/g, ' ').match(/-?\d+/);
  return m ? Number(m[0]) : NaN;
}

/** 轮询直到 fn 返回 truthy（用于等待 UI 状态稳定；不使用固定 sleep 作为断言依据）。 */
async function pollUntil(fn, { timeout = ACTION_TIMEOUT, interval = 80, label = '条件' } = {}) {
  const deadline = Date.now() + timeout;
  let lastErr = null;
  while (Date.now() < deadline) {
    try {
      const v = await fn();
      if (v) return v;
    } catch (err) {
      lastErr = err;
    }
    await delay(interval);
  }
  throw new Error(`等待${label}超时（${timeout}ms）${lastErr ? `：${lastErr.message.split('\n')[0]}` : ''}`);
}

async function waitNoToast(page, { timeout = 8000 } = {}) {
  await pollUntil(async () => {
    const visible = await page.locator('[data-testid="toast"]:visible').count();
    return visible === 0;
  }, { timeout, label: 'toast 消失' });
}

async function waitListSettled(page) {
  await page.waitForLoadState('networkidle').catch(() => {});
  await pollUntil(async () => page.locator('[data-testid="todo-item"]').count() >= 0, { timeout: 2000, label: '列表稳定' });
  await page.waitForFunction(() => !document.querySelector('[data-testid="todo-list"][aria-busy="true"]'), null, { timeout: ACTION_TIMEOUT }).catch(() => {});
  await page.waitForFunction(() => !document.querySelector('.skeleton, [data-testid="skeleton"], [class*="skeleton"]'), null, { timeout: ACTION_TIMEOUT }).catch(() => {});
}

async function fillSearch(page, value) {
  const input = page.locator('[data-testid="search-input"]');
  await input.waitFor({ state: 'visible', timeout: ACTION_TIMEOUT });
  await input.fill(value);
}

async function shot(page, filePath) {
  await page.screenshot({ path: filePath, animations: 'disabled' });
}

// ---------------------------------------------------------------------------
// 主流程（各阶段在下方实现）
// ---------------------------------------------------------------------------
async function main() {
  logPhase(`工作目录：${ROOT}`);
  logPhase(`运行临时目录：${RUN_DIR}`);

  // 环境 & 构建产物检查（给出明确可操作的错误）
  assert(fs.existsSync(PYTHON), `未找到项目内 Python 虚拟环境：${PYTHON}（请先按 README 创建 .venv 并安装后端依赖）`);
  assert(fs.existsSync(DIST_INDEX), `未找到前端构建产物：${DIST_INDEX}（请先在 frontend/ 执行 npm run build）`);
  assert(fs.existsSync(CHROME_PATH), `未找到 Chrome：${CHROME_PATH}（可设置 CHROME_PATH 环境变量指向本机 Chrome/Chromium）`);

  const dbPath = path.join(RUN_DIR, 'todo-e2e.db');
  const backendLog = path.join(RUN_DIR, 'backend.log');
  const port = await getFreePort();
  const baseUrl = `http://127.0.0.1:${port}`;
  logPhase(`启动隔离测试后端：${baseUrl}（TODO_DB_PATH=${dbPath}）`);
  const backend = spawnManaged(PYTHON, [
    '-m', 'uvicorn', 'app.main:app',
    '--app-dir', BACKEND_DIR,
    '--host', '127.0.0.1',
    '--port', String(port),
  ], {
    cwd: ROOT,
    env: {
      TODO_DB_PATH: dbPath,
      PYTHONDONTWRITEBYTECODE: '1',
      PYTHONUNBUFFERED: '1',
      TMPDIR: TMP_ROOT,
    },
    logFile: backendLog,
    name: 'backend',
  });
  try {
    await waitForHealth(baseUrl, backend);
  } catch (err) {
    console.error(`\n✗ 测试后端启动失败：${err.message}`);
    console.error(`--- backend.log 末尾 ---\n${readTail(backendLog)}`);
    throw err;
  }
  logPhase('测试后端健康检查通过');
  runMeta.dist = {
    builtAt: fs.statSync(DIST_INDEX).mtime.toISOString(),
    assets: fs.readdirSync(path.join(FRONTEND_DIR, 'dist', 'assets')).sort(),
  };
  logPhase(`被测 dist：index.html mtime=${runMeta.dist.builtAt}；assets=${runMeta.dist.assets.join(', ')}`);

  // 交叉核对用 API（仅用于持久化断言与截图数据准备，不替代 UI 流程）
  const api = {
    async list(params = {}) {
      const qs = new URLSearchParams({ status: 'all', page: '1', size: '100', ...params });
      return fetchJson(`${baseUrl}/todos?${qs}`);
    },
    async stats() {
      return fetchJson(`${baseUrl}/todos/stats`);
    },
    async create(title, tag = null) {
      return fetchJson(`${baseUrl}/todos`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ title, tag }),
      });
    },
    async setStatus(id, status) {
      return fetchJson(`${baseUrl}/todos/${id}/status`, {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ status }),
      });
    },
    async remove(id) {
      return fetchJson(`${baseUrl}/todos/${id}`, { method: 'DELETE' });
    },
  };

  // Chrome 启动
  logPhase(`启动 Chrome（${HEADLESS ? 'headless' : 'headed'}）：${CHROME_PATH}`);
  browser = await chromium.launch({
    executablePath: CHROME_PATH,
    headless: HEADLESS,
    args: [
      '--disable-background-networking',
      '--disable-component-update',
      '--disable-default-apps',
      '--disable-sync',
      '--no-first-run',
      '--no-default-browser-check',
      '--hide-scrollbars',
      '--force-color-profile=srgb',
    ],
  });

  const context = await browser.newContext({
    viewport: DESKTOP_VIEWPORT,
    locale: 'zh-CN',
    timezoneId: 'Asia/Shanghai',
    deviceScaleFactor: 1,
    reducedMotion: 'no-preference',
  });
  context.setDefaultTimeout(ACTION_TIMEOUT);
  context.setDefaultNavigationTimeout(NAV_TIMEOUT);
  const page = await context.newPage();
  activePage = page;
  const tracker = createTracker(page, { label: 'desktop-app' });

  await runAcceptance({ page, context, browser, tracker, api, baseUrl, port, RUN_DIR, backendLog });

  await context.close();
}

// ---------------------------------------------------------------------------
// 全量验收流程
// ---------------------------------------------------------------------------
async function runAcceptance({ page, context, browser, tracker, api, baseUrl, port, RUN_DIR }) {
  // =========================================================================
  // 局部工具：所有业务交互都走真实 UI；Node fetch 只用于交叉核对与准备截图数据
  // =========================================================================
  const byTestId = (id) => page.locator(`[data-testid="${id}"]`);
  const itemById = (id) => page.locator(`[data-testid="todo-item"][data-id="${id}"]`);
  const tagPicker = (tag) => page.locator(`[data-testid="add-tag"][data-tag="${tag}"]`);
  const ids = {};
  const pIds = [];
  let initialEmptyText = '';

  /** 匹配 GET /todos 列表请求的查询参数（null 表示该参数必须不存在）。 */
  const todosListMatcher = (expected = {}) => (res) => {
    if (res.request().method() !== 'GET') return false;
    try {
      const u = new URL(res.url());
      if (u.pathname !== '/todos') return false;
      return Object.entries(expected).every(([key, value]) => {
        const actual = u.searchParams.get(key);
        return value === null ? actual === null : actual === String(value);
      });
    } catch {
      return false;
    }
  };

  /** 等待指定列表响应并同时执行 UI 动作；可选对响应 data 做校验。 */
  async function withList(expected, action, { checkData, label = '' } = {}) {
    const [res] = await Promise.all([
      page.waitForResponse(todosListMatcher(expected), { timeout: ACTION_TIMEOUT }),
      action(),
    ]);
    assertEqual(res.status(), 200, `${label || '列表请求'} GET /todos ${JSON.stringify(expected)} HTTP 状态`);
    if (checkData) {
      const json = await res.json();
      assertEqual(json.code, 200, `${label || '列表请求'} 响应 code`);
      checkData(json.data, json);
    }
    return res;
  }

  async function readStats() {
    return {
      total: parseLeadingInt(await readStat(page, 'stat-total')),
      pending: parseLeadingInt(await readStat(page, 'stat-pending')),
      done: parseLeadingInt(await readStat(page, 'stat-done')),
    };
  }

  /** 断言统计数字 + 进度环 aria-valuenow / 百分比文案与统计一致。 */
  async function expectStats(expected, label = '') {
    let actual = null;
    try {
      await pollUntil(async () => {
        actual = await readStats();
        return actual.total === expected.total && actual.pending === expected.pending && actual.done === expected.done;
      }, { label: `${label}统计` });
    } catch {
      throw new AssertionError(`${label}统计不符：期望 total=${expected.total}/pending=${expected.pending}/done=${expected.done}，实际 ${JSON.stringify(actual)}`);
    }
    const percent = expected.total > 0 ? Math.round((expected.done / expected.total) * 100) : 0;
    await pollUntil(async () => Number(await byTestId('progress-ring').getAttribute('aria-valuenow')) === percent, { timeout: 3000, label: `${label}进度环 aria-valuenow=${percent}` });
    const pctText = (await byTestId('progress-percent').innerText()).replace(/\s+/g, '');
    assertEqual(pctText, `${percent}%`, `${label}进度百分比文案`);
  }

  async function expectVisibleTitles(expectedTitles, label = '') {
    let actual = null;
    try {
      await pollUntil(async () => {
        actual = await readTitles(page);
        return actual.length === expectedTitles.length && actual.every((t, i) => t === expectedTitles[i]);
      }, { label: `${label}可见标题` });
    } catch {
      throw new AssertionError(`${label}可见标题不符：期望 ${JSON.stringify(expectedTitles)}，实际 ${JSON.stringify(actual)}`);
    }
  }

  async function expectSummary(expected, label = '') {
    let actual = '';
    try {
      await pollUntil(async () => {
        actual = (await byTestId('list-summary').innerText()).replace(/\s+/g, ' ').trim();
        return actual === expected;
      }, { label: `${label}列表摘要` });
    } catch {
      throw new AssertionError(`${label}列表摘要不符：期望 ${JSON.stringify(expected)}，实际 ${JSON.stringify(actual)}`);
    }
  }

  async function expectToast({ type = 'success', includes = [] } = {}, label = '') {
    let text = '';
    let actualType = null;
    try {
      await pollUntil(async () => {
        const t = byTestId('toast');
        if ((await t.count()) === 0 || !(await t.isVisible())) return false;
        text = (await t.innerText()).replace(/\s+/g, ' ').trim();
        actualType = await t.getAttribute('data-type');
        return actualType === type && includes.every((s) => text.includes(s));
      }, { timeout: 6000, label: `${label} toast` });
    } catch {
      throw new AssertionError(`${label} toast 不符：期望 type=${type} 且包含 ${JSON.stringify(includes)}，实际 type=${actualType} text=${JSON.stringify(text)}`);
    }
    assertEqual(await byTestId('toast').getAttribute('role'), type === 'error' ? 'alert' : 'status', `${label} toast role`);
    return text;
  }

  async function dismissToast() {
    const close = page.locator('[data-testid="toast-close"]');
    if ((await close.count()) > 0) {
      await close.click({ timeout: 2500 }).catch(() => {});
    }
    await page.waitForFunction(() => !document.querySelector('[data-testid="toast"]'), null, { timeout: 5000 }).catch(() => {});
  }

  async function getActive() {
    return page.evaluate(() => {
      const el = document.activeElement;
      if (!el || el === document.body) return { testid: null, id: null, tag: 'BODY' };
      return { testid: el.getAttribute('data-testid'), id: el.id || null, tag: el.tagName };
    });
  }

  async function expectFocus(expected, label) {
    const wanted = Array.isArray(expected) ? expected : [expected];
    let actual = null;
    try {
      await pollUntil(async () => {
        actual = await getActive();
        return wanted.includes(actual.testid) || wanted.includes(actual.id);
      }, { timeout: 4000, label: `${label}焦点` });
    } catch {
      throw new AssertionError(`${label}焦点不符：期望 ${JSON.stringify(wanted)} 之一，实际 ${JSON.stringify(actual)}`);
    }
  }

  async function expectFormReset() {
    await pollUntil(async () => {
      const title = await byTestId('add-title').inputValue();
      const nonePressed = await tagPicker('').getAttribute('aria-pressed');
      return title === '' && nonePressed === 'true';
    }, { label: '添加表单重置' });
    await pollUntil(async () => (await page.locator('[data-testid="add-tag-input"]').count()) === 0, { label: '自定义标签输入收起' });
    assertEqual(await byTestId('add-error').count(), 0, '添加成功后不应残留校验错误');
  }

  async function checkOverflow(p, label) {
    const metrics = await p.evaluate(() => {
      const doc = document.documentElement;
      const body = document.body;
      const pageEl = document.querySelector('.page');
      const vw = window.innerWidth;
      const overflowing = [];
      document.querySelectorAll('button, input, select, a, [role="checkbox"]').forEach((el) => {
        const r = el.getBoundingClientRect();
        const cs = getComputedStyle(el);
        if (r.width <= 0 || r.height <= 0 || cs.visibility === 'hidden' || cs.display === 'none') return;
        if (r.left < -1 || r.right > vw + 1) {
          overflowing.push(`${el.tagName.toLowerCase()}[${el.getAttribute('data-testid') || el.id || (el.innerText || '').trim().slice(0, 12)}] ${Math.round(r.left)}..${Math.round(r.right)}`);
        }
      });
      return {
        vw,
        docScrollW: doc.scrollWidth,
        docClientW: doc.clientWidth,
        bodyScrollW: body.scrollWidth,
        pageScrollW: pageEl ? pageEl.scrollWidth : null,
        overflowing,
      };
    });
    assertEqual(metrics.docScrollW, metrics.vw, `${label}：documentElement.scrollWidth 应等于视口宽度（无横向溢出）`);
    assertEqual(metrics.docScrollW, metrics.docClientW, `${label}：文档不应出现横向滚动`);
    assert(metrics.bodyScrollW <= metrics.vw + 1, `${label}：body.scrollWidth=${metrics.bodyScrollW} 超出视口 ${metrics.vw}`);
    assert(metrics.pageScrollW === null || metrics.pageScrollW <= metrics.vw + 1, `${label}：.page scrollWidth=${metrics.pageScrollW} 超出视口 ${metrics.vw}`);
    assertEqual(metrics.overflowing.length, 0, `${label}：以下交互控件超出视口水平范围：${metrics.overflowing.join('；')}`);
    return metrics;
  }

  /** 截图前等待：字体、网络、toast、过渡稳定。 */
  async function settleForScreenshot(p) {
    await p.waitForLoadState('networkidle').catch(() => {});
    await p.evaluate(() => document.fonts.ready);
    await waitNoToast(p, { timeout: 10000 });
    await p.waitForFunction(() => !document.querySelector('[data-testid="toast"]'), null, { timeout: 10000 }).catch(() => {});
    await p.evaluate(() => window.scrollTo(0, 0));
    await p.waitForTimeout(450);
  }

  // =========================================================================
  group('1. 全新空库：空态、统计 0/0/0、无控制台错误 / 失败请求 / 外部域请求');
  // =========================================================================
  await step('1.1 生产构建由 FastAPI 托管：GET / 返回 HTML，空态可见，统计 0/0/0', async () => {
    const docRes = await page.goto(`${baseUrl}/`, { waitUntil: 'domcontentloaded' });
    assert(docRes, 'page.goto 应返回文档响应');
    assertEqual(docRes.status(), 200, 'GET / 文档状态');
    assertIncludes(docRes.headers()['content-type'] || '', 'text/html', 'GET / 应返回 HTML（生产构建）');
    await waitForAppReady(page);
    assertEqual(await page.title(), '拾光清单 · 把今天想做的事，一件件拾起', '页面标题');
    const empty = byTestId('empty-state');
    await empty.waitFor({ state: 'visible' });
    assertEqual(await empty.getAttribute('data-empty-kind'), 'initial', '空库空态类型');
    initialEmptyText = (await empty.innerText()).replace(/\s+/g, ' ').trim();
    assertIncludes(initialEmptyText, '还没有事项', '空库空态文案');
    assert(!initialEmptyText.includes('没有找到符合条件的事项'), '空库空态不应显示「没有找到符合条件的事项」');
    assertEqual(await byTestId('empty-add').count(), 1, '空库空态应提供「写下第一件事」入口');
    assertEqual(await page.locator('[data-testid="todo-item"]').count(), 0, '空库不应有事项卡片');
    await expectStats({ total: 0, pending: 0, done: 0 }, '空库');
    await expectSummary('共 0 条 · 清单还是空的', '空库');
    assert(await byTestId('page-prev').isDisabled(), '空库时上一页应禁用');
    assert(await byTestId('page-next').isDisabled(), '空库时下一页应禁用');
    assertEqual(await byTestId('page-size').inputValue(), '6', '默认每页条数应为 6');
    assertEqual(await page.locator('[role="dialog"]').count(), 0, '空库时不应有弹窗');
    assertEqual((await api.list()).body.data.total, 0, 'API 复核空库 total');
  });

  await step('1.2 空库首屏无 console.error / pageerror / 失败请求 / 4xx/5xx / 外部域请求', async () => {
    await page.waitForLoadState('networkidle').catch(() => {});
    assertTrackerClean(tracker, '空库首屏');
    assertEqual(tracker.external.length, 0, '应用页面不应发出任何外部域请求');
    assert(tracker.requests.length >= 3, '应观察到本地静态资源与 API 请求');
    const httpStatic = tracker.requests.filter((r) => /^https?:/i.test(r.url) && ['script', 'stylesheet', 'image', 'font'].includes(r.resourceType));
    assert(httpStatic.length >= 2, '应加载本地 JS/CSS 资源');
    assert(httpStatic.every((r) => new URL(r.url).origin === baseUrl), `静态资源应全部来自同源 ${baseUrl}：${httpStatic.map((r) => r.url).join(', ')}`);
    // 空库初始数据请求应来自同源 API
    assert(tracker.requests.some((r) => new URL(r.url).pathname === '/todos' && r.method === 'GET'), '应实际请求 GET /todos');
    assert(tracker.requests.some((r) => new URL(r.url).pathname === '/todos/stats' && r.method === 'GET'), '应实际请求 GET /todos/stats');
  });

  // =========================================================================
  group('2. 添加：空标题校验、预设/自定义/无标签、中文输入、toast、表单重置');
  // =========================================================================
  await step('2.1 空标题被前端拦截：可见错误、aria-invalid、不产生事项、不发 POST', async () => {
    const postCount = () => tracker.requests.filter((r) => r.method === 'POST' && new URL(r.url).pathname === '/todos').length;
    const before = postCount();
    await byTestId('add-submit').click();
    await byTestId('add-error').waitFor({ state: 'visible' });
    const text = (await byTestId('add-error').innerText()).replace(/\s+/g, ' ');
    assertIncludes(text, '待办内容不能为空', '空标题错误提示');
    assertEqual(await byTestId('add-error').getAttribute('role'), 'alert', '错误提示 role=alert');
    assertEqual(await byTestId('add-title').getAttribute('aria-invalid'), 'true', '标题输入框 aria-invalid=true');
    await expectFocus('add-title', '空标题校验后');
    assertEqual(postCount(), before, '空标题不应发出 POST /todos 请求');
    assertEqual(await page.locator('[data-testid="todo-item"]').count(), 0, '空标题不应产生事项');
    await expectStats({ total: 0, pending: 0, done: 0 }, '空标题校验后');
    assertEqual((await api.list()).body.data.total, 0, 'API 复核空标题未入库');
  });

  await step('2.2 纯空白标题同样被拦截，不产生事项、不发 POST', async () => {
    const postCount = () => tracker.requests.filter((r) => r.method === 'POST' && new URL(r.url).pathname === '/todos').length;
    const before = postCount();
    await byTestId('add-title').fill('   ');
    await byTestId('add-submit').click();
    await pollUntil(async () => (await byTestId('add-error').count()) === 1 && (await byTestId('add-error').innerText()).includes('待办内容不能为空'), { label: '空白标题错误提示' });
    assertEqual(postCount(), before, '纯空白标题不应发出 POST /todos 请求');
    assertEqual(await page.locator('[data-testid="todo-item"]').count(), 0, '纯空白标题不应产生事项');
    assertEqual((await api.list()).body.data.total, 0, 'API 复核纯空白标题未入库');
  });

  await step('2.3 添加带预设标签「学习」的中文事项：POST 200、卡片/统计/侧栏更新、toast、表单重置', async () => {
    await byTestId('add-title').fill(T.a1.title);
    await pollUntil(async () => (await byTestId('add-error').count()) === 0, { label: '输入后校验错误消失' });
    await tagPicker('学习').click();
    assertEqual(await tagPicker('学习').getAttribute('aria-pressed'), 'true', '预设标签「学习」应选中');
    const [res] = await Promise.all([
      page.waitForResponse((r) => r.request().method() === 'POST' && new URL(r.url()).pathname === '/todos', { timeout: ACTION_TIMEOUT }),
      byTestId('add-submit').click(),
    ]);
    assertEqual(res.status(), 200, 'POST /todos 状态');
    const json = await res.json();
    assertEqual(json.code, 200, 'POST /todos 响应 code');
    assertEqual(json.msg, 'success', 'POST /todos 响应 msg');
    assertEqual(json.data.title, T.a1.title, '返回标题（中文输入）');
    assertEqual(json.data.tag, '学习', '返回标签');
    assertEqual(json.data.status, 'pending', '新事项默认 pending');
    assertEqual(res.request().postDataJSON().title, T.a1.title, 'POST 请求体标题');
    ids.a1 = json.data.id;
    const loc = itemById(ids.a1);
    await loc.waitFor({ state: 'visible' });
    assertEqual((await loc.locator('[data-testid="todo-title"]').innerText()).trim(), T.a1.title, '卡片标题（中文输入）');
    assertEqual(await loc.getAttribute('data-status'), 'pending', '卡片 data-status');
    assertEqual(await loc.getAttribute('data-tag'), '学习', '卡片 data-tag');
    await expectVisibleTitles([T.a1.title], '添加 A1 后');
    await expectStats({ total: 1, pending: 1, done: 0 }, '添加 A1 后');
    await expectSummary('共 1 条 · 第 1–1 条', '添加 A1 后');
    await expectFormReset();
    const toast = await expectToast({ type: 'success', includes: ['已添加', T.a1.title] }, '添加 A1 后');
    assertIncludes(toast, '已添加', '添加成功 toast');
    await pollUntil(async () => (await page.locator('[data-testid="tag-filter-学习"]').innerText()).replace(/\s+/g, ' ').includes('1'), { label: '侧栏「学习」计数 1' });
    await dismissToast();
  });

  await step('2.4 无标签事项用 Enter 提交（键盘可用）：tag=null、最新在前、toast、表单重置', async () => {
    await byTestId('add-title').fill(T.a2.title);
    assertEqual(await tagPicker('').getAttribute('aria-pressed'), 'true', '默认应选中「无标签」');
    const [res] = await Promise.all([
      page.waitForResponse((r) => r.request().method() === 'POST' && new URL(r.url()).pathname === '/todos', { timeout: ACTION_TIMEOUT }),
      page.keyboard.press('Enter'),
    ]);
    assertEqual(res.status(), 200, 'Enter 提交 POST /todos 状态');
    const json = await res.json();
    assertEqual(json.data.title, T.a2.title, '返回标题');
    assertEqual(json.data.tag, null, '无标签事项 tag 应为 null');
    assertEqual(res.request().postDataJSON().tag, null, 'POST 请求体 tag 应为 null');
    ids.a2 = json.data.id;
    await itemById(ids.a2).waitFor({ state: 'visible' });
    assertEqual(await itemById(ids.a2).getAttribute('data-tag'), '', '无标签卡片 data-tag 为空');
    await expectVisibleTitles([T.a2.title, T.a1.title], '添加 A2 后（最新在前）');
    await expectStats({ total: 2, pending: 2, done: 0 }, '添加 A2 后');
    await expectSummary('共 2 条 · 第 1–2 条', '添加 A2 后');
    await expectFormReset();
    await expectToast({ includes: ['已添加', T.a2.title] }, '添加 A2 后');
    await dismissToast();
  });

  await step('2.5 自定义标签为空被拦截；填写「灵感」后添加成功，侧栏出现自定义标签', async () => {
    await byTestId('add-title').fill(T.a3.title);
    await byTestId('add-tag-custom').click();
    await byTestId('add-tag-input').waitFor({ state: 'visible' });
    await expectFocus('add-tag-input', '打开自定义标签输入后');
    const postCount = () => tracker.requests.filter((r) => r.method === 'POST' && new URL(r.url).pathname === '/todos').length;
    const before = postCount();
    await byTestId('add-submit').click();
    await pollUntil(async () => (await byTestId('add-error').count()) === 1 && (await byTestId('add-error').innerText()).includes('自定义标签不能为空'), { label: '空自定义标签错误提示' });
    assertEqual(postCount(), before, '空自定义标签不应发出 POST');
    assertEqual((await api.list()).body.data.total, 2, 'API 复核空自定义标签未新增');
    await byTestId('add-tag-input').fill(T.a3.tag);
    await pollUntil(async () => (await byTestId('add-error').count()) === 0, { label: '填写自定义标签后错误消失' });
    const [res] = await Promise.all([
      page.waitForResponse((r) => r.request().method() === 'POST' && new URL(r.url()).pathname === '/todos', { timeout: ACTION_TIMEOUT }),
      byTestId('add-submit').click(),
    ]);
    assertEqual(res.status(), 200, '自定义标签 POST 状态');
    const json = await res.json();
    assertEqual(json.data.title, T.a3.title, '返回标题');
    assertEqual(json.data.tag, '灵感', '返回自定义标签');
    assertEqual(res.request().postDataJSON().tag, '灵感', 'POST 请求体自定义标签');
    ids.a3 = json.data.id;
    await itemById(ids.a3).waitFor({ state: 'visible' });
    assertEqual(await itemById(ids.a3).getAttribute('data-tag'), '灵感', '自定义标签写入卡片');
    await expectVisibleTitles([T.a3.title, T.a2.title, T.a1.title], '添加 A3 后（最新在前）');
    await expectStats({ total: 3, pending: 3, done: 0 }, '添加 A3 后');
    await expectSummary('共 3 条 · 第 1–3 条', '添加 A3 后');
    await expectFormReset();
    await expectToast({ includes: ['已添加', T.a3.title] }, '添加 A3 后');
    await dismissToast();
    const list = (await api.list()).body.data;
    assertEqual(list.total, 3, 'API 复核 3 条');
    assertEqual(list.items.map((x) => x.title).join('|'), [T.a3.title, T.a2.title, T.a1.title].join('|'), 'API 排序与 UI 一致（最新在前）');
    assertEqual(list.items.map((x) => x.tag ?? '').join('|'), '灵感||学习', 'API 标签与 UI 一致（无标签为 null）');
    assertEqual(await page.locator('[data-testid="tag-filter-学习"]').count(), 1, '侧栏应有「学习」标签');
    assertEqual(await page.locator('[data-testid="tag-filter-灵感"]').count(), 1, '侧栏应有「灵感」标签');
  });

  // =========================================================================
  group('3. 状态切换：完成 / 恢复 / 状态筛选 / 刷新后持久化');
  // =========================================================================
  await step('3.1 勾选 A1 完成：PATCH 正确、卡片与 aria-checked、统计 3/2/1、进度 33%、toast', async () => {
    const [res] = await Promise.all([
      page.waitForResponse((r) => r.request().method() === 'PATCH' && new URL(r.url()).pathname === `/todos/${ids.a1}/status`, { timeout: ACTION_TIMEOUT }),
      itemById(ids.a1).locator('[data-testid="toggle-todo"]').click(),
    ]);
    assertEqual(res.status(), 200, 'PATCH 单条状态 HTTP 状态');
    assertEqual(res.request().postDataJSON().status, 'done', 'PATCH 请求体 status=done');
    const json = await res.json();
    assertEqual(json.data.status, 'done', 'PATCH 响应 status=done');
    const item = itemById(ids.a1);
    await pollUntil(async () => (await item.getAttribute('data-status')) === 'done', { label: '卡片 data-status 变为 done' });
    assertEqual(await item.locator('[data-testid="toggle-todo"]').getAttribute('aria-checked'), 'true', '勾选框 aria-checked=true');
    assertEqual(await item.locator('[data-testid="toggle-todo"]').getAttribute('role'), 'checkbox', '勾选框 role=checkbox');
    await expectStats({ total: 3, pending: 2, done: 1 }, '完成 A1 后');
    await expectToast({ includes: ['已完成', T.a1.title] }, '完成 A1 后');
    await dismissToast();
  });

  await step('3.2 状态筛选：已完成仅 A1、待办仅 A2/A3、全部恢复 3 条；统计保持全局', async () => {
    await withList({ status: 'done', page: '1', size: '6' }, () => byTestId('status-done').click(), {
      label: '已完成筛选',
      checkData: (d) => { assertEqual(d.total, 1, 'done 列表 total'); assertEqual(d.items.map((x) => x.id).join(','), String(ids.a1), 'done 列表仅 A1'); },
    });
    await expectVisibleTitles([T.a1.title], '已完成筛选');
    await expectSummary('筛选后共 1 条 · 第 1–1 条', '已完成筛选');
    assertEqual(await byTestId('status-done').getAttribute('aria-pressed'), 'true', 'status-done 应选中');
    assertEqual(await byTestId('filter-chip-status').count(), 1, '应显示状态筛选 chip');
    await expectStats({ total: 3, pending: 2, done: 1 }, '已完成筛选时');
    await withList({ status: 'pending', page: '1', size: '6' }, () => byTestId('status-pending').click(), {
      label: '待办筛选',
      checkData: (d) => { assertEqual(d.total, 2, 'pending 列表 total'); assertEqual(d.items.length, 2, 'pending 列表条数'); },
    });
    await expectVisibleTitles([T.a3.title, T.a2.title], '待办筛选');
    await expectSummary('筛选后共 2 条 · 第 1–2 条', '待办筛选');
    assertEqual(await byTestId('status-pending').getAttribute('aria-pressed'), 'true', 'status-pending 应选中');
    await expectStats({ total: 3, pending: 2, done: 1 }, '待办筛选时');
    await withList({ status: 'all', page: '1', size: '6' }, () => byTestId('status-all').click(), {
      label: '全部筛选',
      checkData: (d) => { assertEqual(d.total, 3, 'all 列表 total'); },
    });
    await expectVisibleTitles([T.a3.title, T.a2.title, T.a1.title], '全部筛选');
    await expectSummary('共 3 条 · 第 1–3 条', '全部筛选');
    assertEqual(await byTestId('filter-chip-status').count(), 0, '切回全部后状态 chip 应消失');
  });

  await step('3.3 刷新页面后完成状态持久化：A1 仍 done、统计 3/2/1、筛选回全部', async () => {
    await page.reload({ waitUntil: 'domcontentloaded' });
    await waitForAppReady(page);
    await itemById(ids.a1).waitFor({ state: 'visible' });
    assertEqual(await itemById(ids.a1).getAttribute('data-status'), 'done', '刷新后 A1 仍为 done');
    await expectVisibleTitles([T.a3.title, T.a2.title, T.a1.title], '刷新后');
    await expectStats({ total: 3, pending: 2, done: 1 }, '刷新后');
    assertEqual(await byTestId('status-all').getAttribute('aria-pressed'), 'true', '刷新后筛选回到全部');
    assertEqual(await byTestId('filter-chip-status').count(), 0, '刷新后不应残留筛选 chip');
    const apiItem = await fetchJson(`${baseUrl}/todos/${ids.a1}`);
    assertEqual(apiItem.status, 200, 'API 复核 A1 存在');
    assertEqual(apiItem.body.data.status, 'done', 'API 复核 A1 状态持久化');
  });

  await step('3.4 取消完成（恢复待办）：统计 3/3/0、进度 0%、toast 正确', async () => {
    const [res] = await Promise.all([
      page.waitForResponse((r) => r.request().method() === 'PATCH' && new URL(r.url()).pathname === `/todos/${ids.a1}/status`, { timeout: ACTION_TIMEOUT }),
      itemById(ids.a1).locator('[data-testid="toggle-todo"]').click(),
    ]);
    assertEqual(res.status(), 200, 'PATCH 恢复待办 HTTP 状态');
    assertEqual(res.request().postDataJSON().status, 'pending', 'PATCH 请求体 status=pending');
    await pollUntil(async () => (await itemById(ids.a1).getAttribute('data-status')) === 'pending', { label: '卡片状态恢复 pending' });
    assertEqual(await itemById(ids.a1).locator('[data-testid="toggle-todo"]').getAttribute('aria-checked'), 'false', '恢复后 aria-checked=false');
    await expectStats({ total: 3, pending: 3, done: 0 }, '恢复 A1 后');
    await expectToast({ includes: ['已恢复为待办', T.a1.title] }, '恢复 A1 后');
    await dismissToast();
  });

  // =========================================================================
  group('4. 标签：弹窗语义 / 保存 / 自定义 / 清除 / Escape·取消不保存 / 侧栏标签与筛选');
  // =========================================================================
  await step('4.1 edit-tag 打开 dialog（role=dialog、aria-modal、aria-labelledby、初始焦点、焦点陷阱）；Escape 不保存并还原焦点', async () => {
    const dialog = byTestId('tag-dialog');
    await itemById(ids.a2).locator('[data-testid="edit-tag"]').click();
    await dialog.waitFor({ state: 'visible' });
    assertEqual(await dialog.getAttribute('role'), 'dialog', '标签弹窗 role=dialog');
    assertEqual(await dialog.getAttribute('aria-modal'), 'true', '标签弹窗 aria-modal=true');
    const labelledBy = await dialog.getAttribute('aria-labelledby');
    assertEqual(await page.evaluate((id) => document.getElementById(id)?.innerText?.trim() || '', labelledBy), '编辑标签', 'aria-labelledby 指向弹窗标题');
    const dText = (await dialog.innerText()).replace(/\s+/g, ' ').replace(/\s*：\s*/g, '：');
    assertIncludes(dText, T.a2.title, '弹窗应显示目标事项标题');
    assertIncludes(dText, '当前标签：无标签', '弹窗应显示当前标签');
    await expectFocus('tag-custom-input', '打开无标签事项的标签弹窗后');
    for (let i = 0; i < 10; i += 1) {
      await page.keyboard.press('Tab');
      const inside = await page.evaluate(() => Boolean(document.activeElement && document.activeElement.closest('[data-testid="tag-dialog"]')));
      assert(inside, `标签弹窗内第 ${i + 1} 次 Tab 应仍停留在弹窗中`);
    }
    const patchesBefore = tracker.requests.filter((r) => r.method === 'PATCH').length;
    await page.keyboard.press('Escape');
    await dialog.waitFor({ state: 'detached' });
    await expectFocus(['edit-tag', 'list-panel'], 'Escape 关闭标签弹窗后');
    assertEqual(await itemById(ids.a2).getAttribute('data-tag'), '', 'Escape 不应保存标签');
    assertEqual(tracker.requests.filter((r) => r.method === 'PATCH').length, patchesBefore, 'Escape 不应发出 PATCH');
  });

  await step('4.2 选择「紧急」后点取消：不保存、无 PATCH、弹窗关闭', async () => {
    await itemById(ids.a2).locator('[data-testid="edit-tag"]').click();
    await byTestId('tag-dialog').waitFor({ state: 'visible' });
    await byTestId('tag-option-紧急').click();
    assertEqual(await byTestId('tag-option-紧急').getAttribute('aria-pressed'), 'true', '「紧急」选项应被选中');
    const patchesBefore = tracker.requests.filter((r) => r.method === 'PATCH').length;
    await byTestId('tag-cancel').click();
    await byTestId('tag-dialog').waitFor({ state: 'detached' });
    assertEqual(await itemById(ids.a2).getAttribute('data-tag'), '', '取消不应保存标签');
    assertEqual(tracker.requests.filter((r) => r.method === 'PATCH').length, patchesBefore, '取消不应发出 PATCH');
  });

  await step('4.3 改为预设标签「生活」并保存：PATCH tag=生活、卡片/侧栏/计数更新、toast', async () => {
    await itemById(ids.a2).locator('[data-testid="edit-tag"]').click();
    await byTestId('tag-dialog').waitFor({ state: 'visible' });
    assertIncludes((await byTestId('tag-dialog').innerText()).replace(/\s+/g, ' ').replace(/\s*：\s*/g, '：'), '当前标签：无标签', '打开时当前标签应为无标签');
    await byTestId('tag-option-生活').click();
    const [res] = await Promise.all([
      page.waitForResponse((r) => r.request().method() === 'PATCH' && new URL(r.url()).pathname === `/todos/${ids.a2}/tag`, { timeout: ACTION_TIMEOUT }),
      byTestId('tag-save').click(),
    ]);
    assertEqual(res.status(), 200, 'PATCH 标签 HTTP 状态');
    assertEqual(res.request().postDataJSON().tag, '生活', 'PATCH 请求体 tag=生活');
    const json = await res.json();
    assertEqual(json.data.tag, '生活', 'PATCH 响应 tag=生活');
    await byTestId('tag-dialog').waitFor({ state: 'detached' });
    await pollUntil(async () => (await itemById(ids.a2).getAttribute('data-tag')) === '生活', { label: '卡片标签更新为生活' });
    assertIncludes((await itemById(ids.a2).innerText()).replace(/\s+/g, ' '), '生活', '卡片应显示标签「生活」');
    await pollUntil(async () => (await page.locator('[data-testid="tag-filter-生活"]').count()) === 1, { label: '侧栏出现生活标签' });
    const tagText = (await page.locator('[data-testid="tag-filter-生活"]').innerText()).replace(/\s+/g, ' ');
    assertIncludes(tagText, '生活', '侧栏标签项文案');
    assert(/\b1\b/.test(tagText), `侧栏「生活」计数应为 1，实际 ${JSON.stringify(tagText)}`);
    await expectStats({ total: 3, pending: 3, done: 0 }, '改标签后');
    await expectToast({ includes: ['已将', T.a2.title, '标签更新为「生活」'] }, '保存标签后');
    await dismissToast();
  });

  await step('4.4 改为自定义标签「阅读」并保存：侧栏出现阅读、无事项的「生活」被移除', async () => {
    await itemById(ids.a2).locator('[data-testid="edit-tag"]').click();
    await byTestId('tag-dialog').waitFor({ state: 'visible' });
    await byTestId('tag-custom-input').fill('阅读');
    assertEqual(await byTestId('tag-option-生活').getAttribute('aria-pressed'), 'false', '输入自定义标签后预设应取消选中');
    const [res] = await Promise.all([
      page.waitForResponse((r) => r.request().method() === 'PATCH' && new URL(r.url()).pathname === `/todos/${ids.a2}/tag`, { timeout: ACTION_TIMEOUT }),
      byTestId('tag-save').click(),
    ]);
    assertEqual(res.status(), 200, 'PATCH 自定义标签 HTTP 状态');
    assertEqual(res.request().postDataJSON().tag, '阅读', 'PATCH 请求体 tag=阅读');
    await byTestId('tag-dialog').waitFor({ state: 'detached' });
    await pollUntil(async () => (await itemById(ids.a2).getAttribute('data-tag')) === '阅读', { label: '卡片标签更新为阅读' });
    await pollUntil(async () => (await page.locator('[data-testid="tag-filter-阅读"]').count()) === 1, { label: '侧栏出现阅读标签' });
    await pollUntil(async () => (await page.locator('[data-testid="tag-filter-生活"]').count()) === 0, { label: '侧栏移除生活标签' });
    assertIncludes((await page.locator('[data-testid="tag-filter-阅读"]').innerText()).replace(/\s+/g, ' '), '阅读', '侧栏阅读标签文案');
    await expectStats({ total: 3, pending: 3, done: 0 }, '自定义标签后');
    await expectToast({ includes: ['已将', T.a2.title, '标签更新为「阅读」'] }, '保存自定义标签后');
    await dismissToast();
  });

  await step('4.5 清除标签：PATCH tag=null、卡片回到无标签、侧栏「阅读」消失、toast', async () => {
    await itemById(ids.a2).locator('[data-testid="edit-tag"]').click();
    await byTestId('tag-dialog').waitFor({ state: 'visible' });
    const [res] = await Promise.all([
      page.waitForResponse((r) => r.request().method() === 'PATCH' && new URL(r.url()).pathname === `/todos/${ids.a2}/tag`, { timeout: ACTION_TIMEOUT }),
      byTestId('tag-clear').click(),
    ]);
    assertEqual(res.status(), 200, 'PATCH 清除标签 HTTP 状态');
    assertEqual(res.request().postDataJSON().tag, null, '清除标签请求体 tag=null');
    const json = await res.json();
    assertEqual(json.data.tag, null, '清除后响应 tag=null');
    await byTestId('tag-dialog').waitFor({ state: 'detached' });
    await pollUntil(async () => (await itemById(ids.a2).getAttribute('data-tag')) === '', { label: '卡片标签清空' });
    await pollUntil(async () => (await page.locator('[data-testid="tag-filter-阅读"]').count()) === 0, { label: '侧栏移除阅读标签' });
    await expectVisibleTitles([T.a3.title, T.a2.title, T.a1.title], '清除标签后');
    await expectStats({ total: 3, pending: 3, done: 0 }, '清除标签后');
    await expectToast({ includes: ['已清除', T.a2.title, '标签'] }, '清除标签后');
    await dismissToast();
  });

  await step('4.6 侧栏按标签筛选：仅显示匹配项；再次点击取消；清除筛选恢复全部', async () => {
    await withList({ status: 'all', tag: '学习', page: '1', size: '6' }, () => page.locator('[data-testid="tag-filter-学习"]').click(), {
      label: '标签筛选 学习',
      checkData: (d) => { assertEqual(d.total, 1, 'tag=学习 total'); assertEqual(d.items[0].id, ids.a1, 'tag=学习 仅 A1'); },
    });
    await expectVisibleTitles([T.a1.title], '标签筛选 学习');
    await expectSummary('筛选后共 1 条 · 第 1–1 条', '标签筛选 学习');
    assertEqual(await page.locator('[data-testid="tag-filter-学习"]').getAttribute('aria-pressed'), 'true', '标签「学习」应处于选中态');
    assertIncludes((await byTestId('filter-chip-tag').innerText()).replace(/\s+/g, ' '), '标签 · 学习', '标签筛选 chip');
    await expectStats({ total: 3, pending: 3, done: 0 }, '标签筛选时全局统计');
    await withList({ status: 'all', page: '1', size: '6' }, () => page.locator('[data-testid="tag-filter-学习"]').click(), {
      label: '取消标签筛选',
      checkData: (d) => { assertEqual(d.total, 3, '取消标签筛选后 total'); },
    });
    await expectVisibleTitles([T.a3.title, T.a2.title, T.a1.title], '取消标签筛选');
    assertEqual(await page.locator('[data-testid="tag-filter-学习"]').getAttribute('aria-pressed'), 'false', '取消后标签筛选未选中');
    assertEqual(await byTestId('filter-chip-tag').count(), 0, '取消后标签 chip 消失');
    await withList({ status: 'all', tag: '灵感', page: '1', size: '6' }, () => page.locator('[data-testid="tag-filter-灵感"]').click(), {
      label: '标签筛选 灵感',
      checkData: (d) => { assertEqual(d.total, 1, 'tag=灵感 total'); },
    });
    await expectVisibleTitles([T.a3.title], '标签筛选 灵感');
    assertEqual(await byTestId('clear-filters').count(), 1, '有筛选时应显示清除筛选按钮');
    await withList({ status: 'all', page: '1', size: '6' }, () => byTestId('clear-filters').click(), {
      label: '清除筛选',
      checkData: (d) => { assertEqual(d.total, 3, '清除筛选后 total'); },
    });
    await expectVisibleTitles([T.a3.title, T.a2.title, T.a1.title], '清除筛选');
    assertEqual(await page.locator('[data-testid="tag-filter-灵感"]').getAttribute('aria-pressed'), 'false', '清除筛选后标签未选中');
    assertEqual(await byTestId('filter-chip-tag').count(), 0, '清除筛选后无 chip');
    assertEqual(await byTestId('clear-filters').count(), 0, '清除筛选后按钮消失');
  });

  // =========================================================================
  group('5. 搜索：防抖、无结果空态、清空恢复、Enter 搜索');
  // =========================================================================
  await step('5.1 输入关键字（防抖后）仅显示匹配项；清空搜索恢复全部', async () => {
    await withList({ status: 'all', keyword: '读书', page: '1', size: '6' }, () => byTestId('search-input').fill('读书'), {
      label: '搜索 读书',
      checkData: (d) => { assertEqual(d.total, 1, 'keyword=读书 total'); assertEqual(d.items[0].title, T.a1.title, 'keyword=读书 仅 A1'); },
    });
    await expectVisibleTitles([T.a1.title], '搜索 读书');
    await expectSummary('筛选后共 1 条 · 第 1–1 条', '搜索 读书');
    assertEqual(await byTestId('filter-chip-keyword').count(), 1, '应显示关键词 chip');
    assertIncludes((await byTestId('filter-chip-keyword').innerText()).replace(/\s+/g, ' '), '读书', '关键词 chip 文案');
    await pollUntil(async () => (await byTestId('search-status').innerText()).includes('已搜索「读书」'), { label: '搜索状态提示' });
    assertEqual(await byTestId('search-clear').count(), 1, '有搜索词时应出现清空搜索按钮');
    await withList({ status: 'all', page: '1', size: '6' }, () => byTestId('search-clear').click(), {
      label: '清空搜索',
      checkData: (d) => { assertEqual(d.total, 3, '清空搜索后 total'); },
    });
    await expectVisibleTitles([T.a3.title, T.a2.title, T.a1.title], '清空搜索');
    assertEqual(await byTestId('search-input').inputValue(), '', '清空搜索后输入框应为空');
    assertEqual(await byTestId('filter-chip-keyword').count(), 0, '清空搜索后关键词 chip 消失');
  });

  await step('5.2 搜索无结果：显示与空库不同的「筛选无结果」空态，清除筛选可恢复', async () => {
    await withList({ status: 'all', keyword: '火星基地', page: '1', size: '6' }, () => byTestId('search-input').fill('火星基地'), {
      label: '搜索 火星基地',
      checkData: (d) => { assertEqual(d.total, 0, '无结果搜索 total'); assertEqual(d.items.length, 0, '无结果 items'); },
    });
    const empty = byTestId('empty-state');
    await empty.waitFor({ state: 'visible' });
    assertEqual(await empty.getAttribute('data-empty-kind'), 'filtered', '无结果空态类型应为 filtered');
    const filteredText = (await empty.innerText()).replace(/\s+/g, ' ').trim();
    assertIncludes(filteredText, '没有找到符合条件的事项', '无结果空态文案');
    assert(!filteredText.includes('还没有事项'), '无结果空态不应显示「还没有事项」');
    assert(initialEmptyText !== filteredText, '无结果空态应与空库空态不同');
    await expectSummary('筛选后共 0 条', '无结果搜索');
    assertEqual(await page.locator('[data-testid="todo-item"]').count(), 0, '无结果时不应有事项卡片');
    await expectStats({ total: 3, pending: 3, done: 0 }, '无结果搜索时全局统计');
    assertEqual(await byTestId('filter-chip-keyword').count(), 1, '无结果时仍应显示关键词 chip');
    assertEqual(await byTestId('search-clear').count(), 1, '无结果时仍可清空搜索');
    assertEqual(await byTestId('clear-filters').count(), 1, '无结果态应提供唯一的清除筛选按钮');
    await withList({ status: 'all', page: '1', size: '6' }, () => byTestId('clear-filters').click(), {
      label: '清除筛选恢复',
      checkData: (d) => { assertEqual(d.total, 3, '清除筛选后 total'); },
    });
    await expectVisibleTitles([T.a3.title, T.a2.title, T.a1.title], '清除筛选恢复');
    assertEqual(await byTestId('search-input').inputValue(), '', '清除筛选后搜索框应清空');
    await pollUntil(async () => (await byTestId('empty-state').count()) === 0, { label: '恢复后空态消失' });
    await expectSummary('共 3 条 · 第 1–3 条', '清除筛选恢复');
  });

  await step('5.3 按 Enter 立即搜索（键盘）并可用清空按钮恢复', async () => {
    const [res] = await Promise.all([
      page.waitForResponse(todosListMatcher({ status: 'all', keyword: '公园', page: '1', size: '6' }), { timeout: ACTION_TIMEOUT }),
      (async () => {
        await byTestId('search-input').fill('公园');
        await page.keyboard.press('Enter');
      })(),
    ]);
    assertEqual(res.status(), 200, 'Enter 搜索响应状态');
    await expectVisibleTitles([T.a2.title], '搜索 公园');
    await expectSummary('筛选后共 1 条 · 第 1–1 条', '搜索 公园');
    await withList({ status: 'all', page: '1', size: '6' }, () => byTestId('search-clear').click(), {
      label: '清空搜索恢复',
      checkData: (d) => { assertEqual(d.total, 3, '清空后 total'); },
    });
    await expectVisibleTitles([T.a3.title, T.a2.title, T.a1.title], '清空搜索恢复');
    assertEqual(await byTestId('search-input').inputValue(), '', '清空后输入框为空');
  });

  // =========================================================================
  group('6. 分页：13 条多页、范围与页码、每页 6/10/20、筛选回第 1 页、越界自动回退');
  // =========================================================================
  const P_TITLES = T.p.map((x) => x.title); // 添加顺序；展示顺序为倒序
  const allTitlesAfterP = [...P_TITLES].reverse().concat([T.a3.title, T.a2.title, T.a1.title]);
  const page1AfterP = allTitlesAfterP.slice(0, 6);
  const page2AfterP = allTitlesAfterP.slice(6, 12);

  await step('6.1 通过 UI 逐条添加 10 条（共 13 条）：中文/标签/统计正确，默认每页 6 条共 3 页', async () => {
    for (let i = 0; i < T.p.length; i += 1) {
      const entry = T.p[i];
      await byTestId('add-title').fill(entry.title);
      await tagPicker(entry.tag).click();
      const [res] = await Promise.all([
        page.waitForResponse((r) => r.request().method() === 'POST' && new URL(r.url()).pathname === '/todos', { timeout: ACTION_TIMEOUT }),
        byTestId('add-submit').click(),
      ]);
      assertEqual(res.status(), 200, `第 ${i + 1} 条分页数据 POST 状态`);
      const json = await res.json();
      assertEqual(json.data.title, entry.title, `第 ${i + 1} 条返回标题`);
      assertEqual(json.data.tag, entry.tag, `第 ${i + 1} 条返回标签`);
      pIds.push(json.data.id);
      await itemById(json.data.id).waitFor({ state: 'visible' });
      await expectToast({ includes: ['已添加', entry.title] }, `添加第 ${i + 1} 条`);
      await dismissToast();
    }
    await expectVisibleTitles(page1AfterP, '添加 10 条后第 1 页');
    await expectStats({ total: 13, pending: 13, done: 0 }, '添加 10 条后');
    await expectSummary('共 13 条 · 第 1–6 条', '添加 10 条后');
    assertEqual(await byTestId('page-size').inputValue(), '6', '默认每页 6 条');
    assertEqual(await page.locator('[data-testid="page-1"]').getAttribute('aria-current'), 'page', '当前页应为 1');
    assertEqual(await page.locator('[data-testid="page-2"]').count(), 1, '应有第 2 页按钮');
    assertEqual(await page.locator('[data-testid="page-3"]').count(), 1, '应有第 3 页按钮');
    assertEqual(await page.locator('[data-testid="page-4"]').count(), 0, '不应有第 4 页按钮');
    assert(await byTestId('page-prev').isDisabled(), '第 1 页上一页应禁用');
    assert(await byTestId('page-next').isEnabled(), '第 1 页下一页应可用');
    const list = (await api.list()).body.data;
    assertEqual(list.total, 13, 'API 复核 13 条');
    assertEqual(list.items.map((x) => x.title).join('|'), allTitlesAfterP.join('|'), 'API 排序与 UI 一致');
  });

  await step('6.2 上一页 / 下一页 / 页码按钮：第 2 页 7–12 条、第 3 页末页 1 条，边界禁用正确', async () => {
    await withList({ status: 'all', page: '2', size: '6' }, () => byTestId('page-next').click(), {
      label: '下一页到第 2 页',
      checkData: (d) => { assertEqual(d.page, 2, '响应 page'); assertEqual(d.total, 13, '响应 total'); assertEqual(d.items.length, 6, '第 2 页条数'); },
    });
    await expectVisibleTitles(page2AfterP, '第 2 页');
    await expectSummary('共 13 条 · 第 7–12 条', '第 2 页');
    assertEqual(await byTestId('page-2').getAttribute('aria-current'), 'page', '当前页应为 2');
    assert(await byTestId('page-prev').isEnabled(), '第 2 页上一页应可用');
    assert(await byTestId('page-next').isEnabled(), '第 2 页下一页应可用');
    await withList({ status: 'all', page: '3', size: '6' }, () => byTestId('page-next').click(), {
      label: '下一页到第 3 页',
      checkData: (d) => { assertEqual(d.page, 3, '响应 page'); assertEqual(d.items.length, 1, '末页条数应为 1'); assertEqual(d.items[0].title, T.a1.title, '末页应为最早创建的 A1'); },
    });
    await expectVisibleTitles([T.a1.title], '第 3 页（末页）');
    await expectSummary('共 13 条 · 第 13–13 条', '第 3 页（末页）');
    assertEqual(await byTestId('page-3').getAttribute('aria-current'), 'page', '当前页应为 3');
    assert(await byTestId('page-next').isDisabled(), '末页下一页应禁用');
    assert(await byTestId('page-prev').isEnabled(), '末页上一页应可用');
    await withList({ status: 'all', page: '2', size: '6' }, () => byTestId('page-prev').click(), { label: '上一页回第 2 页' });
    await expectVisibleTitles(page2AfterP, '上一页回第 2 页');
    assertEqual(await byTestId('page-2').getAttribute('aria-current'), 'page', '上一页后当前页应为 2');
    await withList({ status: 'all', page: '1', size: '6' }, () => byTestId('page-1').click(), { label: '点击页码 1' });
    await expectVisibleTitles(page1AfterP, '点击页码 1');
    assertEqual(await byTestId('page-1').getAttribute('aria-current'), 'page', '点击页码 1 后当前页为 1');
    assert(await byTestId('page-prev').isDisabled(), '回到第 1 页后上一页恢复禁用');
    await withList({ status: 'all', page: '3', size: '6' }, () => byTestId('page-3').click(), { label: '点击页码 3' });
    await expectVisibleTitles([T.a1.title], '直接点击页码 3');
    await expectSummary('共 13 条 · 第 13–13 条', '直接点击页码 3');
    assertEqual(await byTestId('page-3').getAttribute('aria-current'), 'page', '直接点击页码 3 后当前页为 3');
    const pageNumTexts = await page.locator('.page-numbers .page-btn--num').allInnerTexts();
    assertEqual(pageNumTexts.map((s) => s.trim()).join(','), '1,2,3', '浏览器页码按钮显示');
  });

  await step('6.3 在第 2 页把 P1 标为完成：统计 13/12/1、仍留在第 2 页、toast 正确', async () => {
    await withList({ status: 'all', page: '2', size: '6' }, () => byTestId('page-prev').click(), { label: '回到第 2 页' });
    const id = pIds[0];
    const [res] = await Promise.all([
      page.waitForResponse((r) => r.request().method() === 'PATCH' && new URL(r.url()).pathname === `/todos/${id}/status`, { timeout: ACTION_TIMEOUT }),
      itemById(id).locator('[data-testid="toggle-todo"]').click(),
    ]);
    assertEqual(res.status(), 200, 'PATCH P1 状态 HTTP 状态');
    assertEqual(res.request().postDataJSON().status, 'done', 'PATCH P1 请求体 status=done');
    await pollUntil(async () => (await itemById(id).getAttribute('data-status')) === 'done', { label: 'P1 变为 done' });
    await expectStats({ total: 13, pending: 12, done: 1 }, 'P1 完成后');
    await expectVisibleTitles(page2AfterP, 'P1 完成后第 2 页');
    assertEqual(await byTestId('page-2').getAttribute('aria-current'), 'page', '完成后仍应在第 2 页');
    await expectToast({ includes: ['已完成', T.p[0].title] }, 'P1 完成后');
    await dismissToast();
  });

  await step('6.4 每页条数切换 10 / 20 / 6：条数、范围、页码、按钮禁用均正确', async () => {
    await withList({ status: 'all', page: '1', size: '10' }, () => byTestId('page-size').selectOption('10'), {
      label: '切换每页 10 条',
      checkData: (d) => { assertEqual(d.size, 10, '响应 size'); assertEqual(d.page, 1, '切每页条数应回第 1 页'); assertEqual(d.items.length, 10, '每页 10 条时首页条数'); assertEqual(d.total, 13, 'total'); },
    });
    await expectVisibleTitles(allTitlesAfterP.slice(0, 10), '每页 10 条第 1 页');
    await expectSummary('共 13 条 · 第 1–10 条', '每页 10 条第 1 页');
    assertEqual(await byTestId('page-1').getAttribute('aria-current'), 'page', '每页 10 条第 1 页当前');
    assertEqual(await page.locator('[data-testid="page-2"]').count(), 1, '每页 10 条应有第 2 页');
    assertEqual(await page.locator('[data-testid="page-3"]').count(), 0, '每页 10 条不应有第 3 页');
    assert(await byTestId('page-prev').isDisabled(), '每页 10 条第 1 页上一页禁用');
    assert(await byTestId('page-next').isEnabled(), '每页 10 条第 1 页下一页可用');
    await withList({ status: 'all', page: '2', size: '10' }, () => byTestId('page-next').click(), {
      label: '每页 10 条下一页',
      checkData: (d) => { assertEqual(d.items.length, 3, '每页 10 条末页条数应为 3'); },
    });
    await expectVisibleTitles(allTitlesAfterP.slice(10), '每页 10 条第 2 页');
    await expectSummary('共 13 条 · 第 11–13 条', '每页 10 条第 2 页');
    assert(await byTestId('page-next').isDisabled(), '每页 10 条末页下一页禁用');
    await withList({ status: 'all', page: '1', size: '20' }, () => byTestId('page-size').selectOption('20'), {
      label: '切换每页 20 条',
      checkData: (d) => { assertEqual(d.size, 20, '响应 size=20'); assertEqual(d.page, 1, '回第 1 页'); assertEqual(d.items.length, 13, '每页 20 条时显示全部 13 条'); assertEqual(d.total, 13, 'total'); },
    });
    await expectVisibleTitles(allTitlesAfterP, '每页 20 条');
    await expectSummary('共 13 条 · 第 1–13 条', '每页 20 条');
    assertEqual(await page.locator('.page-numbers .page-btn--num').count(), 1, '每页 20 条时只应有 1 个页码');
    assert(await byTestId('page-prev').isDisabled(), '每页 20 条时上一页禁用');
    assert(await byTestId('page-next').isDisabled(), '每页 20 条时下一页禁用');
    await withList({ status: 'all', page: '1', size: '6' }, () => byTestId('page-size').selectOption('6'), {
      label: '切回每页 6 条',
      checkData: (d) => { assertEqual(d.size, 6, '响应 size=6'); assertEqual(d.page, 1, '回第 1 页'); assertEqual(d.items.length, 6, '每页 6 条条数'); },
    });
    await expectVisibleTitles(page1AfterP, '切回每页 6 条');
    await expectSummary('共 13 条 · 第 1–6 条', '切回每页 6 条');
    assertEqual(await page.locator('[data-testid="page-3"]').count(), 1, '每页 6 条应有第 3 页');
  });

  await step('6.5 筛选后回到第 1 页：第 2 页点「待办中」→ 12 条 / 2 页 / 当前 1–6', async () => {
    await withList({ status: 'all', page: '2', size: '6' }, () => byTestId('page-next').click(), { label: '先到第 2 页' });
    assertEqual(await byTestId('page-2').getAttribute('aria-current'), 'page', '筛选前应在第 2 页');
    await withList({ status: 'pending', page: '1', size: '6' }, () => byTestId('status-pending').click(), {
      label: '待办筛选回第 1 页',
      checkData: (d) => { assertEqual(d.total, 12, '待办 total'); assertEqual(d.items.length, 6, '待办首页条数'); assertEqual(d.page, 1, '筛选后 page 应为 1'); },
    });
    await expectVisibleTitles([P_TITLES[9], P_TITLES[8], P_TITLES[7], P_TITLES[6], P_TITLES[5], P_TITLES[4]], '待办筛选第 1 页');
    await expectSummary('筛选后共 12 条 · 第 1–6 条', '待办筛选');
    assertEqual(await byTestId('page-1').getAttribute('aria-current'), 'page', '筛选后当前页应为 1');
    assertEqual(await page.locator('[data-testid="page-3"]').count(), 0, '待办 12 条每页 6 条不应有第 3 页');
    assert(await byTestId('page-prev').isDisabled(), '筛选回第 1 页后上一页禁用');
    assert(await byTestId('page-next').isEnabled(), '待办筛选下一页可用');
    assertEqual(await byTestId('filter-chip-status').count(), 1, '状态筛选 chip 可见');
  });

  await step('6.6 组合筛选（状态 + 标签 + 关键词）：待办+学习+复习=2；已完成+学习+复习=1；清除后恢复 13', async () => {
    await withList({ status: 'pending', tag: '学习', page: '1', size: '6' }, () => page.locator('[data-testid="tag-filter-学习"]').click(), {
      label: '待办+学习',
      checkData: (d) => { assertEqual(d.total, 4, '待办+学习 total'); },
    });
    await expectVisibleTitles([P_TITLES[9], P_TITLES[6], P_TITLES[3], T.a1.title], '待办+学习');
    await expectSummary('筛选后共 4 条 · 第 1–4 条', '待办+学习');
    assertEqual(await byTestId('filter-chip-status').count(), 1, '状态 chip');
    assertIncludes((await byTestId('filter-chip-tag').innerText()).replace(/\s+/g, ' '), '标签 · 学习', '标签 chip');
    await withList({ status: 'pending', tag: '学习', keyword: '复习', page: '1', size: '6' }, () => byTestId('search-input').fill('复习'), {
      label: '待办+学习+复习',
      checkData: (d) => { assertEqual(d.total, 2, '待办+学习+复习 total'); assertEqual(d.items.map((x) => x.title).join('|'), [P_TITLES[6], P_TITLES[3]].join('|'), '组合筛选结果'); },
    });
    await expectVisibleTitles([P_TITLES[6], P_TITLES[3]], '待办+学习+复习');
    await expectSummary('筛选后共 2 条 · 第 1–2 条', '待办+学习+复习');
    assertEqual(await byTestId('filter-chip-keyword').count(), 1, '关键词 chip');
    assertEqual(await byTestId('filter-chip-tag').count(), 1, '标签 chip');
    assertEqual(await byTestId('filter-chip-status').count(), 1, '状态 chip');
    await withList({ status: 'done', tag: '学习', keyword: '复习', page: '1', size: '6' }, () => byTestId('status-done').click(), {
      label: '已完成+学习+复习',
      checkData: (d) => { assertEqual(d.total, 1, '已完成+学习+复习 total'); assertEqual(d.items[0].title, P_TITLES[0], '组合筛选仅 P1'); },
    });
    await expectVisibleTitles([P_TITLES[0]], '已完成+学习+复习');
    await expectSummary('筛选后共 1 条 · 第 1–1 条', '已完成+学习+复习');
    assertEqual(await byTestId('status-done').getAttribute('aria-pressed'), 'true', '已完成选中');
    assertEqual(await byTestId('search-input').inputValue(), '复习', '搜索框保留关键词');
    await withList({ status: 'all', page: '1', size: '6' }, () => byTestId('clear-filters').click(), {
      label: '清除组合筛选',
      checkData: (d) => { assertEqual(d.total, 13, '清除后 total'); assertEqual(d.items.length, 6, '清除后当前页条数'); },
    });
    await expectVisibleTitles(page1AfterP, '清除组合筛选');
    await expectSummary('共 13 条 · 第 1–6 条', '清除组合筛选');
    assertEqual(await byTestId('search-input').inputValue(), '', '清除后搜索框为空');
    assertEqual(await byTestId('filter-chip-status').count(), 0, '清除后无状态 chip');
    assertEqual(await byTestId('filter-chip-tag').count(), 0, '清除后无标签 chip');
    assertEqual(await byTestId('filter-chip-keyword').count(), 0, '清除后无关键词 chip');
    assertEqual(await byTestId('status-all').getAttribute('aria-pressed'), 'true', '清除后状态回全部');
    assertEqual(await page.locator('[data-testid="tag-filter-学习"]').getAttribute('aria-pressed'), 'false', '清除后标签未选中');
  });

  await step('6.7 仅关键词「复习」= 3 条；仅标签「学习」= 5 条；再次点击标签取消筛选', async () => {
    await withList({ status: 'all', keyword: '复习', page: '1', size: '6' }, () => byTestId('search-input').fill('复习'), {
      label: '仅关键词 复习',
      checkData: (d) => { assertEqual(d.total, 3, '仅关键词 total'); assertEqual(d.items.map((x) => x.title).join('|'), [P_TITLES[6], P_TITLES[3], P_TITLES[0]].join('|'), '关键词结果'); },
    });
    await expectVisibleTitles([P_TITLES[6], P_TITLES[3], P_TITLES[0]], '仅关键词 复习');
    await expectSummary('筛选后共 3 条 · 第 1–3 条', '仅关键词 复习');
    await withList({ status: 'all', page: '1', size: '6' }, () => byTestId('search-clear').click(), {
      label: '清空关键词',
      checkData: (d) => { assertEqual(d.total, 13, '清空关键词后 total'); },
    });
    await expectVisibleTitles(page1AfterP, '清空关键词');
    await withList({ status: 'all', tag: '学习', page: '1', size: '6' }, () => page.locator('[data-testid="tag-filter-学习"]').click(), {
      label: '仅标签 学习',
      checkData: (d) => { assertEqual(d.total, 5, '仅标签 学习 total'); assertEqual(d.items.map((x) => x.title).join('|'), [P_TITLES[9], P_TITLES[6], P_TITLES[3], P_TITLES[0], T.a1.title].join('|'), '标签筛选结果'); },
    });
    await expectVisibleTitles([P_TITLES[9], P_TITLES[6], P_TITLES[3], P_TITLES[0], T.a1.title], '仅标签 学习');
    await expectSummary('筛选后共 5 条 · 第 1–5 条', '仅标签 学习');
    await withList({ status: 'all', page: '1', size: '6' }, () => page.locator('[data-testid="tag-filter-学习"]').click(), {
      label: '再次点击取消标签筛选',
      checkData: (d) => { assertEqual(d.total, 13, '取消标签筛选后 total'); },
    });
    await expectVisibleTitles(page1AfterP, '取消标签筛选后');
    assertEqual(await page.locator('[data-testid="tag-filter-学习"]').getAttribute('aria-pressed'), 'false', '再次点击后标签未选中');
    assertEqual(await byTestId('filter-chip-tag').count(), 0, '取消后标签 chip 消失');
    await expectSummary('共 13 条 · 第 1–6 条', '取消标签筛选后');
  });

  await step('6.8 待办末页把唯一项标为完成 → 页码越界自动回退到第 2 页（13 → 12 条）', async () => {
    await withList({ status: 'all', page: '2', size: '6' }, () => byTestId('page-next').click(), { label: '到第 2 页' });
    const p1 = pIds[0];
    const [restoreRes] = await Promise.all([
      page.waitForResponse((r) => r.request().method() === 'PATCH' && new URL(r.url()).pathname === `/todos/${p1}/status`, { timeout: ACTION_TIMEOUT }),
      itemById(p1).locator('[data-testid="toggle-todo"]').click(),
    ]);
    assertEqual(restoreRes.status(), 200, 'PATCH P1 恢复待办状态');
    assertEqual(restoreRes.request().postDataJSON().status, 'pending', 'PATCH P1 请求体 pending');
    await pollUntil(async () => (await itemById(p1).getAttribute('data-status')) === 'pending', { label: 'P1 恢复 pending' });
    await expectStats({ total: 13, pending: 13, done: 0 }, 'P1 恢复待办后');
    await expectToast({ includes: ['已恢复为待办', T.p[0].title] }, 'P1 恢复待办后');
    await dismissToast();
    await withList({ status: 'pending', page: '1', size: '6' }, () => byTestId('status-pending').click(), {
      label: '待办视图 13 条',
      checkData: (d) => { assertEqual(d.total, 13, 'pending total'); assertEqual(d.items.length, 6, 'pending 首页条数'); },
    });
    await expectSummary('筛选后共 13 条 · 第 1–6 条', '待办视图 13 条');
    assertEqual(await page.locator('[data-testid="page-3"]').count(), 1, '待办 13 条应有第 3 页');
    await withList({ status: 'pending', page: '3', size: '6' }, () => byTestId('page-3').click(), {
      label: '到待办末页',
      checkData: (d) => { assertEqual(d.total, 13, '末页 total'); assertEqual(d.items.length, 1, '待办末页 1 条'); assertEqual(d.items[0].title, T.a1.title, '待办末页为 A1'); },
    });
    await expectVisibleTitles([T.a1.title], '待办末页');
    await expectSummary('筛选后共 13 条 · 第 13–13 条', '待办末页');
    assertEqual(await byTestId('page-3').getAttribute('aria-current'), 'page', '待办末页当前页 3');
    const [patchRes, fallbackRes] = await Promise.all([
      page.waitForResponse((r) => r.request().method() === 'PATCH' && new URL(r.url()).pathname === `/todos/${ids.a1}/status`, { timeout: ACTION_TIMEOUT }),
      page.waitForResponse(todosListMatcher({ status: 'pending', page: '2', size: '6' }), { timeout: ACTION_TIMEOUT }),
      itemById(ids.a1).locator('[data-testid="toggle-todo"]').click(),
    ]);
    assertEqual(patchRes.status(), 200, '末页切换状态 PATCH');
    assertEqual(fallbackRes.status(), 200, '越界回退后自动请求有效页 GET page=2');
    await expectStats({ total: 13, pending: 12, done: 1 }, '末页切换后全局统计');
    await expectVisibleTitles([P_TITLES[3], P_TITLES[2], P_TITLES[1], P_TITLES[0], T.a3.title, T.a2.title], '越界回退到第 2 页');
    await expectSummary('筛选后共 12 条 · 第 7–12 条', '越界回退到第 2 页');
    await pollUntil(async () => (await byTestId('page-2').getAttribute('aria-current')) === 'page', { label: '回退后当前页为 2' });
    assertEqual(await page.locator('[data-testid="page-3"]').count(), 0, '12 条 / 每页 6 条时不应再有第 3 页按钮');
    assert(await byTestId('page-next').isDisabled(), '回退到末页后下一页应禁用');
    assert(await byTestId('page-prev').isEnabled(), '回退后上一页可用');
    assertEqual(await itemById(ids.a1).count(), 0, 'A1 已不在待办列表');
    await expectToast({ includes: ['已完成', T.a1.title] }, '末页切换后');
    await dismissToast();
    await withList({ status: 'all', page: '1', size: '6' }, () => byTestId('status-all').click(), {
      label: '回到全部视图',
      checkData: (d) => { assertEqual(d.total, 13, '全部 total'); },
    });
    await expectVisibleTitles(page1AfterP, '回到全部视图');
  });

  // =========================================================================
  group('7. 单条删除确认：Escape / 取消不删、确认后删除、页码回退、刷新后仍不存在');
  // =========================================================================
  await step('7.1 进入全部视图末页（仅 A1）：点删除弹确认框，语义/文案/数量/初始焦点正确；Escape 不删', async () => {
    await withList({ status: 'all', page: '3', size: '6' }, () => byTestId('page-3').click(), {
      label: '到全部末页',
      checkData: (d) => { assertEqual(d.items.length, 1, '全部末页 1 条'); assertEqual(d.items[0].id, ids.a1, '全部末页为 A1'); },
    });
    await expectVisibleTitles([T.a1.title], '全部末页');
    await expectSummary('共 13 条 · 第 13–13 条', '全部末页');
    const deleteCount = () => tracker.requests.filter((r) => r.method === 'DELETE').length;
    assertEqual(deleteCount(), 0, '此前不应有 DELETE 请求');
    await itemById(ids.a1).locator('[data-testid="delete-todo"]').click();
    const dlg = byTestId('confirm-dialog');
    await dlg.waitFor({ state: 'visible' });
    assertEqual(await dlg.getAttribute('role'), 'dialog', '确认弹窗 role=dialog');
    assertEqual(await dlg.getAttribute('aria-modal'), 'true', '确认弹窗 aria-modal=true');
    const labelledBy = await dlg.getAttribute('aria-labelledby');
    assertEqual(await page.evaluate((id) => document.getElementById(id)?.innerText?.trim() || '', labelledBy), '删除这条待办？', '确认弹窗 aria-labelledby 指向标题');
    const dText = (await dlg.innerText()).replace(/\s+/g, ' ');
    assertIncludes(dText, T.a1.title, '确认弹窗显示目标事项标题');
    assertIncludes(dText, '共 1 项', '确认弹窗显示影响数量');
    assertIncludes(dText, '确认删除', '确认按钮文案');
    assertIncludes(dText, '取消', '取消按钮文案');
    await expectFocus('confirm-cancel', '打开单条删除确认弹窗后');
    await page.keyboard.press('Escape');
    await dlg.waitFor({ state: 'detached' });
    assertEqual(deleteCount(), 0, 'Escape 关闭确认框不应发出 DELETE');
    assertEqual(await itemById(ids.a1).count(), 1, 'Escape 后事项仍存在');
    await expectVisibleTitles([T.a1.title], 'Escape 后仍在末页');
    await expectStats({ total: 13, pending: 12, done: 1 }, 'Escape 后统计');
    assertEqual(await page.locator('[role="dialog"]').count(), 0, 'Escape 后弹窗关闭');
  });

  await step('7.2 再次点删除 → 点「取消」不删、不发 DELETE；再开确认框点「确认删除」→ 删除并从第 3 页回退到第 2 页', async () => {
    const deleteCount = () => tracker.requests.filter((r) => r.method === 'DELETE').length;
    await itemById(ids.a1).locator('[data-testid="delete-todo"]').click();
    await byTestId('confirm-dialog').waitFor({ state: 'visible' });
    await byTestId('confirm-cancel').click();
    await byTestId('confirm-dialog').waitFor({ state: 'detached' });
    assertEqual(deleteCount(), 0, '取消不应发出 DELETE');
    assertEqual(await itemById(ids.a1).count(), 1, '取消后事项仍存在');
    await expectStats({ total: 13, pending: 12, done: 1 }, '取消后统计');
    await expectSummary('共 13 条 · 第 13–13 条', '取消后仍在末页');
    await itemById(ids.a1).locator('[data-testid="delete-todo"]').click();
    await byTestId('confirm-dialog').waitFor({ state: 'visible' });
    const [delRes, fallbackRes] = await Promise.all([
      page.waitForResponse((r) => r.request().method() === 'DELETE' && new URL(r.url()).pathname === `/todos/${ids.a1}`, { timeout: ACTION_TIMEOUT }),
      page.waitForResponse(todosListMatcher({ status: 'all', page: '2', size: '6' }), { timeout: ACTION_TIMEOUT }),
      byTestId('confirm-accept').click(),
    ]);
    assertEqual(delRes.status(), 200, 'DELETE /todos/{id} HTTP 状态');
    const delJson = await delRes.json();
    assertEqual(delJson.code, 200, '删除响应 code');
    assertEqual(delJson.data.id, ids.a1, '删除响应 id');
    assertEqual(delJson.data.deleted, 1, '删除响应 deleted=1');
    assertEqual(fallbackRes.status(), 200, '删除末页唯一项后自动请求有效页 page=2');
    await byTestId('confirm-dialog').waitFor({ state: 'detached' });
    assertEqual(deleteCount(), 1, '确认后应只发出一次 DELETE');
    await expectStats({ total: 12, pending: 12, done: 0 }, '删除 A1 后全局统计');
    await expectVisibleTitles([P_TITLES[3], P_TITLES[2], P_TITLES[1], P_TITLES[0], T.a3.title, T.a2.title], '删除末页后回退到第 2 页');
    await expectSummary('共 12 条 · 第 7–12 条', '删除末页后回退到第 2 页');
    await pollUntil(async () => (await byTestId('page-2').getAttribute('aria-current')) === 'page', { label: '删除后当前页回退为 2' });
    assertEqual(await page.locator('[data-testid="page-3"]').count(), 0, '删除后总 12 条应只有 2 页');
    assertEqual(await itemById(ids.a1).count(), 0, 'A1 应从列表消失');
    await expectToast({ includes: ['已删除', T.a1.title] }, '确认删除后');
    await dismissToast();
  });

  await step('7.3 刷新后 A1 仍不存在；API 跨查 404 且列表 total=12（删除持久化）', async () => {
    await page.reload({ waitUntil: 'domcontentloaded' });
    await waitForAppReady(page);
    await pollUntil(async () => (await page.locator('[data-testid="todo-item"]').count()) === 6, { label: '刷新后加载 6 条' });
    await expectStats({ total: 12, pending: 12, done: 0 }, '刷新后');
    await expectVisibleTitles([P_TITLES[9], P_TITLES[8], P_TITLES[7], P_TITLES[6], P_TITLES[5], P_TITLES[4]], '刷新后第 1 页');
    await expectSummary('共 12 条 · 第 1–6 条', '刷新后');
    assertEqual(await itemById(ids.a1).count(), 0, '刷新后已删除的 A1 不应复活');
    assertEqual(await byTestId('page-1').getAttribute('aria-current'), 'page', '刷新后回到第 1 页');
    const list = (await api.list()).body.data;
    assertEqual(list.total, 12, 'API 复核删除后 total=12');
    assert(!list.items.some((x) => x.id === ids.a1), 'API 列表不应包含已删除的 A1');
    const gone = await fetchJson(`${baseUrl}/todos/${ids.a1}`);
    assertEqual(gone.status, 404, '已删除事项按 id 查询应返回 404');
    assertEqual(gone.body.code, 404, '已删除事项 404 统一信封 code');
  });

  // =========================================================================
  group('8. 批量：全部完成 / 全部恢复 / 清除已完成确认 / 清空全部确认 / 已删除不复活');
  // =========================================================================
  await step('8.1 全部标为已完成：PATCH /todos/status {done} updated=12；卡片全 done、统计 12/0/12、进度 100%', async () => {
    const [res] = await Promise.all([
      page.waitForResponse((r) => r.request().method() === 'PATCH' && new URL(r.url()).pathname === '/todos/status', { timeout: ACTION_TIMEOUT }),
      byTestId('bulk-complete').click(),
    ]);
    assertEqual(res.status(), 200, 'PATCH /todos/status HTTP 状态');
    assertEqual(res.request().postDataJSON().status, 'done', '批量完成请求体 status=done');
    const json = await res.json();
    assertEqual(json.data.status, 'done', '批量完成响应 status');
    assertEqual(json.data.updated, 12, '批量完成 updated 应等于有效总数 12');
    await expectStats({ total: 12, pending: 0, done: 12 }, '全部标为完成后');
    await expectVisibleTitles([P_TITLES[9], P_TITLES[8], P_TITLES[7], P_TITLES[6], P_TITLES[5], P_TITLES[4]], '全部标为完成后第 1 页');
    const statuses = await page.locator('[data-testid="todo-item"]').evaluateAll((els) => els.map((el) => el.getAttribute('data-status')));
    assert(statuses.length === 6 && statuses.every((s) => s === 'done'), `全部标为完成后当前页应全部 done：${JSON.stringify(statuses)}`);
    const checked = await page.locator('[data-testid="toggle-todo"]').evaluateAll((els) => els.map((el) => el.getAttribute('aria-checked')));
    assert(checked.every((v) => v === 'true'), '全部标为完成后勾选框 aria-checked 应均为 true');
    await expectToast({ includes: ['已将 12 项事项全部标为已完成'] }, '全部标为完成后');
    await dismissToast();
    assert(await byTestId('bulk-pending').isEnabled(), '有已完成事项时「全部恢复为待办」应可用');
    assert(await byTestId('bulk-delete-done').isEnabled(), '有已完成事项时「清除已完成」应可用');
  });

  await step('8.2 空筛选结果：全部完成后「待办中」显示 filtered 空态（区别于空库），清除筛选恢复', async () => {
    await withList({ status: 'pending', page: '1', size: '6' }, () => byTestId('status-pending').click(), {
      label: '待办筛选（空）',
      checkData: (d) => { assertEqual(d.total, 0, '待办 total=0'); assertEqual(d.items.length, 0, '待办 items 空'); },
    });
    const empty = byTestId('empty-state');
    await empty.waitFor({ state: 'visible' });
    assertEqual(await empty.getAttribute('data-empty-kind'), 'filtered', '无待办时应为 filtered 空态');
    assertIncludes((await empty.innerText()).replace(/\s+/g, ' '), '没有找到符合条件的事项', '无待办时空态文案');
    await expectSummary('筛选后共 0 条', '待办筛选（空）');
    await expectStats({ total: 12, pending: 0, done: 12 }, '待办筛选（空）时全局统计');
    assertEqual(await byTestId('clear-filters').count(), 1, 'filtered 空态应有清除筛选按钮');
    await withList({ status: 'all', page: '1', size: '6' }, () => byTestId('clear-filters').click(), {
      label: '清除空筛选',
      checkData: (d) => { assertEqual(d.total, 12, '清除后 total'); },
    });
    await expectVisibleTitles([P_TITLES[9], P_TITLES[8], P_TITLES[7], P_TITLES[6], P_TITLES[5], P_TITLES[4]], '清除空筛选后');
    assertEqual(await byTestId('filter-chip-status').count(), 0, '清除后状态 chip 消失');
  });

  await step('8.3 全部恢复为待办：PATCH updated=12；统计 12/12/0、进度 0%、卡片全 pending、toast', async () => {
    const [res] = await Promise.all([
      page.waitForResponse((r) => r.request().method() === 'PATCH' && new URL(r.url()).pathname === '/todos/status', { timeout: ACTION_TIMEOUT }),
      byTestId('bulk-pending').click(),
    ]);
    assertEqual(res.status(), 200, 'PATCH /todos/status（pending）HTTP 状态');
    assertEqual(res.request().postDataJSON().status, 'pending', '批量恢复请求体 status=pending');
    const json = await res.json();
    assertEqual(json.data.updated, 12, '批量恢复 updated=12');
    await expectStats({ total: 12, pending: 12, done: 0 }, '全部恢复为待办后');
    const statuses = await page.locator('[data-testid="todo-item"]').evaluateAll((els) => els.map((el) => el.getAttribute('data-status')));
    assert(statuses.length === 6 && statuses.every((s) => s === 'pending'), `全部恢复后当前页应全部 pending：${JSON.stringify(statuses)}`);
    await expectToast({ includes: ['已将 12 项事项全部恢复为待办'] }, '全部恢复为待办后');
    await dismissToast();
    assert(await byTestId('bulk-delete-done').isDisabled(), '无已完成事项时「清除已完成」应禁用');
  });

  await step('8.4 勾选前两条为完成（12/10/2）；「清除已完成」确认框取消：不删、无 DELETE、数量与文案正确', async () => {
    const firstTwo = [P_TITLES[9], P_TITLES[8]];
    const doneIds = [pIds[9], pIds[8]];
    for (let i = 0; i < 2; i += 1) {
      const id = doneIds[i];
      const [res] = await Promise.all([
        page.waitForResponse((r) => r.request().method() === 'PATCH' && new URL(r.url()).pathname === `/todos/${id}/status`, { timeout: ACTION_TIMEOUT }),
        itemById(id).locator('[data-testid="toggle-todo"]').click(),
      ]);
      assertEqual(res.status(), 200, `勾选第 ${i + 1} 条完成 HTTP 状态`);
      await pollUntil(async () => (await itemById(id).getAttribute('data-status')) === 'done', { label: `第 ${i + 1} 条变为 done` });
      await expectStats({ total: 12, pending: 11 - i, done: 1 + i }, `勾选第 ${i + 1} 条完成后`);
      await expectToast({ includes: ['已完成', firstTwo[i]] }, `勾选第 ${i + 1} 条完成后`);
      await dismissToast();
    }
    await pollUntil(async () => (await byTestId('bulk-delete-done').isEnabled()), { label: '清除已完成按钮可用' });
    const deleteCountBefore = tracker.requests.filter((r) => r.method === 'DELETE').length;
    await byTestId('bulk-delete-done').click();
    const dlg = byTestId('confirm-dialog');
    await dlg.waitFor({ state: 'visible' });
    assertEqual(await dlg.getAttribute('role'), 'dialog', '清除已完成确认框 role=dialog');
    assertEqual(await dlg.getAttribute('aria-modal'), 'true', '清除已完成确认框 aria-modal=true');
    const dText = (await dlg.innerText()).replace(/\s+/g, ' ');
    assertIncludes(dText, '清除已完成事项？', '清除已完成确认框标题');
    assertIncludes(dText, '共 2 项', '清除已完成确认框数量');
    assertIncludes(dText, '已完成', '确认框应说明影响范围');
    assertIncludes(dText, '确认清除', '确认按钮文案');
    await expectFocus('confirm-cancel', '打开清除已完成确认框后');
    await byTestId('confirm-cancel').click();
    await dlg.waitFor({ state: 'detached' });
    assertEqual(tracker.requests.filter((r) => r.method === 'DELETE').length, deleteCountBefore, '取消「清除已完成」不应发出 DELETE');
    await expectStats({ total: 12, pending: 10, done: 2 }, '取消清除已完成后');
    await expectVisibleTitles([P_TITLES[9], P_TITLES[8], P_TITLES[7], P_TITLES[6], P_TITLES[5], P_TITLES[4]], '取消清除已完成后');
    assertEqual(await itemById(doneIds[0]).count(), 1, '取消后已完成事项仍存在（1）');
    assertEqual(await itemById(doneIds[1]).count(), 1, '取消后已完成事项仍存在（2）');
  });

  await step('8.5 再点「清除已完成」并确认：DELETE ?status=done deleted=2，只删已完成，余 10 条待办', async () => {
    const deleteBefore = tracker.requests.filter((r) => r.method === 'DELETE').length;
    await byTestId('bulk-delete-done').click();
    await byTestId('confirm-dialog').waitFor({ state: 'visible' });
    assertIncludes((await byTestId('confirm-dialog').innerText()).replace(/\s+/g, ' '), '共 2 项', '确认框数量仍为 2');
    const [delRes, listRes] = await Promise.all([
      page.waitForResponse((r) => r.request().method() === 'DELETE' && new URL(r.url()).pathname === '/todos' && new URL(r.url()).searchParams.get('status') === 'done', { timeout: ACTION_TIMEOUT }),
      page.waitForResponse(todosListMatcher({ status: 'all', page: '1', size: '6' }), { timeout: ACTION_TIMEOUT }),
      byTestId('confirm-accept').click(),
    ]);
    assertEqual(delRes.status(), 200, 'DELETE /todos?status=done HTTP 状态');
    assertEqual(listRes.status(), 200, '清除完成后列表刷新状态');
    const delJson = await delRes.json();
    assertEqual(delJson.data.status, 'done', '批量删除响应 status=done');
    assertEqual(delJson.data.deleted, 2, '批量删除 deleted=2');
    await byTestId('confirm-dialog').waitFor({ state: 'detached' });
    assertEqual(tracker.requests.filter((r) => r.method === 'DELETE').length, deleteBefore + 1, '确认后应新增一次 DELETE');
    await expectStats({ total: 10, pending: 10, done: 0 }, '清除已完成后全局统计');
    const remaining = [P_TITLES[7], P_TITLES[6], P_TITLES[5], P_TITLES[4], P_TITLES[3], P_TITLES[2]];
    await expectVisibleTitles(remaining, '清除已完成后第 1 页');
    await expectSummary('共 10 条 · 第 1–6 条', '清除已完成后第 1 页');
    assertEqual(await itemById(pIds[9]).count(), 0, '被清除的已完成事项 P10 应从列表消失');
    assertEqual(await itemById(pIds[8]).count(), 0, '被清除的已完成事项 P9 应从列表消失');
    assertEqual(await byTestId('page-2').count(), 1, '清除后 10 条应有第 2 页');
    await expectToast({ includes: ['已清除 2 项已完成事项'] }, '清除已完成后');
    await dismissToast();
    assert(await byTestId('bulk-delete-done').isDisabled(), '清除后无已完成事项，按钮应禁用');
    await page.reload({ waitUntil: 'domcontentloaded' });
    await waitForAppReady(page);
    await pollUntil(async () => (await page.locator('[data-testid="todo-item"]').count()) === 6, { label: '刷新后加载 6 条' });
    await expectStats({ total: 10, pending: 10, done: 0 }, '清除已完成并刷新后');
    await expectVisibleTitles(remaining, '清除已完成并刷新后');
    assertEqual(await itemById(pIds[9]).count(), 0, '刷新后被清除的已完成事项不应复活');
    assertEqual(await itemById(pIds[8]).count(), 0, '刷新后被清除的已完成事项不应复活');
    const apiList = (await api.list()).body.data;
    assertEqual(apiList.total, 10, 'API 复核清除已完成后 total=10');
    assertEqual(apiList.items.filter((x) => x.status === 'done').length, 0, 'API 复核清除已完成后无 done 遗留');
  });

  await step('8.6 清空全部：确认框（取消不执行 → 确认）→ DELETE ?status=all deleted=10，回到空库空态', async () => {
    assert(await byTestId('bulk-delete-all').isEnabled(), '有事项时「清空全部」应可用');
    const deleteBefore = tracker.requests.filter((r) => r.method === 'DELETE').length;
    await byTestId('bulk-delete-all').click();
    const dlg = byTestId('confirm-dialog');
    await dlg.waitFor({ state: 'visible' });
    const dText = (await dlg.innerText()).replace(/\s+/g, ' ');
    assertIncludes(dText, '清空全部事项？', '清空全部确认框标题');
    assertIncludes(dText, '共 10 项', '清空全部确认框数量');
    assertIncludes(dText, '待办 10 项', '确认框提示待办数量');
    assertIncludes(dText, '已完成 0 项', '确认框提示已完成数量');
    assertIncludes(dText, '确认清空', '确认按钮文案');
    assertEqual(await dlg.getAttribute('aria-modal'), 'true', '清空全部确认框 aria-modal');
    await expectFocus('confirm-cancel', '打开清空全部确认框后');
    await byTestId('confirm-cancel').click();
    await dlg.waitFor({ state: 'detached' });
    assertEqual(tracker.requests.filter((r) => r.method === 'DELETE').length, deleteBefore, '取消「清空全部」不应发出 DELETE');
    await expectStats({ total: 10, pending: 10, done: 0 }, '取消清空全部后');
    await expectVisibleTitles([P_TITLES[7], P_TITLES[6], P_TITLES[5], P_TITLES[4], P_TITLES[3], P_TITLES[2]], '取消清空全部后');
    await byTestId('bulk-delete-all').click();
    await dlg.waitFor({ state: 'visible' });
    const [delRes, listRes] = await Promise.all([
      page.waitForResponse((r) => r.request().method() === 'DELETE' && new URL(r.url()).pathname === '/todos' && new URL(r.url()).searchParams.get('status') === 'all', { timeout: ACTION_TIMEOUT }),
      page.waitForResponse(todosListMatcher({ status: 'all', page: '1', size: '6' }), { timeout: ACTION_TIMEOUT }),
      byTestId('confirm-accept').click(),
    ]);
    assertEqual(delRes.status(), 200, 'DELETE /todos?status=all HTTP 状态');
    assertEqual(listRes.status(), 200, '清空后列表刷新状态');
    const delJson = await delRes.json();
    assertEqual(delJson.data.status, 'all', '批量清空响应 status=all');
    assertEqual(delJson.data.deleted, 10, '批量清空 deleted=10');
    await dlg.waitFor({ state: 'detached' });
    assertEqual(tracker.requests.filter((r) => r.method === 'DELETE').length, deleteBefore + 1, '确认清空后应新增一次 DELETE');
    await expectStats({ total: 0, pending: 0, done: 0 }, '清空全部后');
    await expectSummary('共 0 条 · 清单还是空的', '清空全部后');
    const empty = byTestId('empty-state');
    await empty.waitFor({ state: 'visible' });
    assertEqual(await empty.getAttribute('data-empty-kind'), 'initial', '清空全部后应回到 initial 空态');
    assertIncludes((await empty.innerText()).replace(/\s+/g, ' '), '还没有事项', '清空全部后空态文案');
    assertEqual(await page.locator('[data-testid="todo-item"]').count(), 0, '清空全部后不应有事项卡片');
    assert(await byTestId('page-prev').isDisabled() && await byTestId('page-next').isDisabled(), '清空后分页按钮应禁用');
    assert(await byTestId('bulk-delete-all').isDisabled() && await byTestId('bulk-delete-done').isDisabled(), '清空后删除类批量按钮应禁用');
    await expectToast({ includes: ['已清空全部 10 项事项'] }, '清空全部后');
    await dismissToast();
    const list = (await api.list()).body.data;
    assertEqual(list.total, 0, 'API 复核清空后 total=0');
    for (const id of [ids.a1, pIds[9], pIds[8]]) {
      const gone = await fetchJson(`${baseUrl}/todos/${id}`);
      assertEqual(gone.status, 404, `已删除事项 ${id} 在批量操作后仍应为 404`);
    }
  });

  await step('8.7 刷新后仍为空库：统计 0/0/0、空态 initial、已删除事项不复活、网络全程无异常', async () => {
    await page.reload({ waitUntil: 'domcontentloaded' });
    await waitForAppReady(page);
    await expectStats({ total: 0, pending: 0, done: 0 }, '清空并刷新后');
    await expectSummary('共 0 条 · 清单还是空的', '清空并刷新后');
    const empty = byTestId('empty-state');
    await empty.waitFor({ state: 'visible' });
    assertEqual(await empty.getAttribute('data-empty-kind'), 'initial', '刷新后空态仍为 initial');
    assertEqual(await page.locator('[data-testid="todo-item"]').count(), 0, '刷新后不应有事项复活');
    for (const status of ['all', 'pending', 'done']) {
      const res = await api.list({ status });
      assertEqual(res.body.data.total, 0, `API 复核刷新后 status=${status} total=0`);
    }
    assertEqual((await fetchJson(`${baseUrl}/todos/${ids.a1}`)).status, 404, '已删除 A1 仍 404');
    await pollUntil(async () => (await page.locator('[data-testid="toast"]').count()) === 0, { label: '空库无 toast' });
    assertTrackerClean(tracker, '1–8 全部功能流程结束后');
  });

  // =========================================================================
  group('9. 响应式、视觉与成品截图（1440×1000 / 390×844 / 768×1024）');
  // =========================================================================
  // 清掉旧的成品截图，保证 docs/screenshots 只有本次运行的干净产物
  for (const f of fs.readdirSync(SCREENSHOT_DIR)) {
    if (f.endsWith('.png')) fs.rmSync(path.join(SCREENSHOT_DIR, f), { force: true });
  }
  runMeta.screenshots = [];
  const saveShot = async (p, fileName, opts = {}) => {
    const target = path.join(SCREENSHOT_DIR, fileName);
    await p.screenshot({ path: target, animations: 'disabled', ...opts });
    runMeta.screenshots.push(`docs/screenshots/${fileName}`);
    return target;
  };
  const expectPng = (filePath, expectedW, expectedH, label) => {
    const dims = pngDimensions(fs.readFileSync(filePath));
    if (expectedH === null) {
      assertEqual(dims.width, expectedW, `${label} 宽`);
      assert(dims.height > 1000, `${label} 应为完整长页（高度 > 1000，实际 ${dims.height}）`);
    } else {
      assertEqual(`${dims.width}x${dims.height}`, `${expectedW}x${expectedH}`, `${label} 像素尺寸`);
    }
    return dims;
  };

  await step('9.1 用测试 API 准备 11 条美观中文示例数据（5 类标签、7 待办 / 4 完成），加载后校验统计与分页', async () => {
    const existing = (await api.list()).body.data;
    if (existing.total > 0) await fetchJson(`${baseUrl}/todos?status=all`, { method: 'DELETE' });
    const created = [];
    for (const entry of [...SHOWCASE].reverse()) {
      const r = await api.create(entry.title, entry.tag);
      assertEqual(r.status, 200, `准备截图数据：创建「${entry.title}」`);
      created.push({ ...entry, id: r.body.data.id });
    }
    for (const entry of created) {
      if (!entry.done) continue;
      const r = await api.setStatus(entry.id, 'done');
      assertEqual(r.status, 200, `准备截图数据：完成「${entry.title}」`);
    }
    const stats = (await api.stats()).body.data;
    assertEqual(stats.total, 11, '截图数据 total');
    assertEqual(stats.pending, 7, '截图数据 pending');
    assertEqual(stats.done, 4, '截图数据 done');
    assertEqual(stats.tags.map((t) => `${t.tag}:${t.count}`).join(','), '学习:3,工作:3,生活:3,灵感:1,紧急:1', '截图数据标签分布');
    await page.goto(`${baseUrl}/`, { waitUntil: 'domcontentloaded' });
    await waitForAppReady(page);
    await pollUntil(async () => (await page.locator('[data-testid="todo-item"]').count()) === 6, { label: '示例数据加载 6 条' });
    await expectStats({ total: 11, pending: 7, done: 4 }, '示例数据加载后');
    await expectVisibleTitles(SHOWCASE.slice(0, 6).map((x) => x.title), '示例数据第 1 页');
    await expectSummary('共 11 条 · 第 1–6 条', '示例数据第 1 页');
    await settleForScreenshot(page);
    assertEqual(await page.locator('[data-testid="toast"]').count(), 0, '示例数据加载后不应有 toast');
  });

  await step('9.2 桌面 1440×1000 首屏：无横向溢出，统计/进度/标签/分页数据正确；保存 desktop.png', async () => {
    await settleForScreenshot(page);
    const metrics = await checkOverflow(page, '桌面 1440×1000 首屏');
    assertEqual(metrics.vw, 1440, '桌面视口宽');
    const vp = page.viewportSize();
    assertEqual(`${vp.width}x${vp.height}`, '1440x1000', '桌面视口尺寸');
    for (const tid of ['progress-ring', 'stat-total', 'stat-pending', 'stat-done', 'add-form', 'todo-list', 'pagination', 'search-input']) {
      assertEqual(await byTestId(tid).count(), 1, `桌面首屏应存在 ${tid}`);
    }
    assertIncludes(await page.locator('#hero-title').innerText(), '把今天想做的事', 'hero 标题');
    assertEqual(await page.locator('[role="dialog"]').count(), 0, '首屏截图时不应有弹窗');
    assertEqual(await page.locator('[data-testid="toast"]').count(), 0, '首屏截图时不应有 toast');
    const shotPath = await saveShot(page, 'desktop.png');
    expectPng(shotPath, 1440, 1000, 'desktop.png');
  });

  await step('9.3 桌面全页 desktop-full.png 与清单区 desktop-list.png（含卡片、标签侧栏、批量操作、分页）', async () => {
    await settleForScreenshot(page);
    const fullPath = await saveShot(page, 'desktop-full.png', { fullPage: true });
    expectPng(fullPath, 1440, null, 'desktop-full.png');
    await page.evaluate(() => {
      const el = document.querySelector('#list-panel');
      window.scrollTo(0, Math.round(el.getBoundingClientRect().top + window.scrollY - 16));
    });
    await page.waitForTimeout(450);
    assert(await byTestId('pagination').isVisible(), '清单区截图中分页应可见');
    assert(await byTestId('list-summary').isVisible(), '清单区截图中摘要应可见');
    assert(await page.locator('[data-testid="tag-filter-学习"]').isVisible(), '清单区截图中标签侧栏应可见');
    const listPath = await saveShot(page, 'desktop-list.png');
    expectPng(listPath, 1440, 1000, 'desktop-list.png');
    await page.evaluate(() => window.scrollTo(0, 0));
    await page.waitForTimeout(250);
  });

  await step('9.4 标签弹窗实拍 tag-dialog.png；Escape 关闭后数据不变、无 toast', async () => {
    await settleForScreenshot(page);
    const firstItem = page.locator('[data-testid="todo-item"]').first();
    const tagBefore = await firstItem.getAttribute('data-tag');
    await firstItem.locator('[data-testid="edit-tag"]').click();
    await byTestId('tag-dialog').waitFor({ state: 'visible' });
    await page.waitForTimeout(420);
    assertEqual(await page.locator('[role="dialog"]').count(), 1, '应只打开一个弹窗');
    assertEqual(await byTestId('toast').count(), 0, '弹窗截图时不应有 toast');
    const dlgBox = await byTestId('tag-dialog').boundingBox();
    assert(dlgBox && dlgBox.x >= 0 && dlgBox.y >= 0 && dlgBox.x + dlgBox.width <= 1440 && dlgBox.y + dlgBox.height <= 1000, `标签弹窗应完整落在 1440×1000 视口内：${JSON.stringify(dlgBox)}`);
    const tagPath = await saveShot(page, 'tag-dialog.png');
    expectPng(tagPath, 1440, 1000, 'tag-dialog.png');
    await page.keyboard.press('Escape');
    await byTestId('tag-dialog').waitFor({ state: 'detached' });
    assertEqual(await page.locator('[data-testid="todo-item"]').first().getAttribute('data-tag'), tagBefore, 'Escape 关闭后首条标签保持不变');
  });

  await step('9.5 搜索态实拍 search.png（关键词「理」→ 2 条匹配），清空后恢复 11 条', async () => {
    await settleForScreenshot(page);
    await withList({ status: 'all', keyword: '理', page: '1', size: '6' }, () => byTestId('search-input').fill('理'), {
      label: '搜索态截图',
      checkData: (d) => { assertEqual(d.total, 2, '关键词 理 total'); assertEqual(d.items.map((x) => x.title).join('|'), [SHOWCASE[1].title, SHOWCASE[5].title].join('|'), '关键词 理 匹配 2 条'); },
    });
    await expectVisibleTitles([SHOWCASE[1].title, SHOWCASE[5].title], '搜索态截图');
    await expectSummary('筛选后共 2 条 · 第 1–2 条', '搜索态截图');
    await page.evaluate(() => {
      const el = document.querySelector('#list-panel');
      window.scrollTo(0, Math.round(el.getBoundingClientRect().top + window.scrollY - 16));
    });
    await page.waitForTimeout(450);
    assertEqual(await byTestId('toast').count(), 0, '搜索截图时不应有 toast');
    const searchPath = await saveShot(page, 'search.png');
    expectPng(searchPath, 1440, 1000, 'search.png');
    await withList({ status: 'all', page: '1', size: '6' }, () => byTestId('search-clear').click(), {
      label: '截图后清空搜索',
      checkData: (d) => { assertEqual(d.total, 11, '清空后 total=11'); },
    });
    await expectVisibleTitles(SHOWCASE.slice(0, 6).map((x) => x.title), '清空搜索后');
    assertEqual(await byTestId('search-input').inputValue(), '', '清空后搜索框为空');
    await page.evaluate(() => window.scrollTo(0, 0));
    await page.waitForTimeout(250);
  });

  let mobileEnv = null;
  await step('9.6 手机 390×844：无横向溢出，首屏 / 全页截图 mobile.png、mobile-full.png 干净且关键内容完整', async () => {
    const mobileContext = await browser.newContext({ viewport: MOBILE_VIEWPORT, locale: 'zh-CN', timezoneId: 'Asia/Shanghai', deviceScaleFactor: 1 });
    mobileContext.setDefaultTimeout(ACTION_TIMEOUT);
    mobileContext.setDefaultNavigationTimeout(NAV_TIMEOUT);
    const p = await mobileContext.newPage();
    const t = createTracker(p, { label: 'mobile-app' });
    mobileEnv = { context: mobileContext, page: p, tracker: t };
    await p.goto(`${baseUrl}/`, { waitUntil: 'domcontentloaded' });
    await waitForAppReady(p);
    await pollUntil(async () => (await p.locator('[data-testid="todo-item"]').count()) === 6, { label: '手机端加载 6 条' });
    for (const [tid, val] of [['stat-total', '11'], ['stat-pending', '7'], ['stat-done', '4']]) {
      assertEqual((await p.locator(`[data-testid="${tid}"]`).innerText()).trim(), val, `手机端 ${tid}`);
    }
    assertIncludes((await p.locator('[data-testid="list-summary"]').innerText()).replace(/\s+/g, ' '), '共 11 条 · 第 1–6 条', '手机端列表摘要');
    const metrics = await checkOverflow(p, '手机 390×844');
    assertEqual(metrics.vw, 390, '手机视口宽');
    await settleForScreenshot(p);
    const mobilePath = await saveShot(p, 'mobile.png');
    expectPng(mobilePath, 390, 844, 'mobile.png');
    const fullPath = await saveShot(p, 'mobile-full.png', { fullPage: true });
    const fullDims = pngDimensions(fs.readFileSync(fullPath));
    assertEqual(fullDims.width, 390, 'mobile-full.png 宽 390');
    assert(fullDims.height > 844, `mobile-full.png 应为完整长页（高度 > 844，实际 ${fullDims.height}）`);
    assertEqual(await p.locator('[data-testid="toast"]').count(), 0, '手机截图时不应有 toast');
    assertEqual(await p.locator('[role="dialog"]').count(), 0, '手机截图时不应有弹窗');
    assertTrackerClean(t, '手机端首屏加载');
  });

  await step('9.7 手机端交互：搜索「读书」→ 1 条 → 清空；标签弹窗完整在视口内、按钮可点，mobile-tag-dialog.png', async () => {
    const p = mobileEnv.page;
    const t = mobileEnv.tracker;
    const [searchRes] = await Promise.all([
      p.waitForResponse(todosListMatcher({ status: 'all', keyword: '读书', page: '1', size: '6' }), { timeout: ACTION_TIMEOUT }),
      p.locator('[data-testid="search-input"]').fill('读书'),
    ]);
    assertEqual(searchRes.status(), 200, '手机端搜索响应');
    await pollUntil(async () => (await readTitles(p)).length === 1 && (await readTitles(p))[0] === SHOWCASE[1].title, { label: '手机端搜索 读书 命中 1 条' });
    assertIncludes((await p.locator('[data-testid="list-summary"]').innerText()).replace(/\s+/g, ' '), '筛选后共 1 条 · 第 1–1 条', '手机端搜索摘要');
    const [clearRes] = await Promise.all([
      p.waitForResponse(todosListMatcher({ status: 'all', page: '1', size: '6' }), { timeout: ACTION_TIMEOUT }),
      p.locator('[data-testid="search-clear"]').click(),
    ]);
    assertEqual(clearRes.status(), 200, '手机端清空搜索响应');
    await pollUntil(async () => (await p.locator('[data-testid="todo-item"]').count()) === 6, { label: '手机端清空搜索后 6 条' });
    assertEqual(await p.locator('[data-testid="search-input"]').inputValue(), '', '手机端清空后输入框为空');
    // 标签弹窗
    const firstItem = p.locator('[data-testid="todo-item"]').first();
    await firstItem.scrollIntoViewIfNeeded();
    await firstItem.locator('[data-testid="edit-tag"]').click();
    const dlg = p.locator('[data-testid="tag-dialog"]');
    await dlg.waitFor({ state: 'visible' });
    await p.waitForTimeout(420);
    const box = await dlg.boundingBox();
    assert(box && box.x >= 0 && box.y >= 0 && box.x + box.width <= 391 && box.y + box.height <= 845, `手机端标签弹窗应完整落在 390×844 视口内：${JSON.stringify(box)}`);
    for (const tid of ['tag-option-学习', 'tag-option-生活', 'tag-option-紧急', 'tag-option-工作', 'tag-custom-input', 'tag-clear', 'tag-cancel', 'tag-save']) {
      const loc = p.locator(`[data-testid="${tid}"]`);
      assert(await loc.isVisible(), `手机端标签弹窗应显示 ${tid}`);
      const r = await loc.boundingBox();
      assert(r && r.x >= -1 && r.x + r.width <= 391 && r.y >= -1 && r.y + r.height <= 845, `手机端 ${tid} 应完整在视口内：${JSON.stringify(r)}`);
      assert(await loc.isEnabled(), `手机端 ${tid} 应可点击`);
    }
    await checkOverflow(p, '手机端标签弹窗打开时');
    await saveShot(p, 'mobile-tag-dialog.png');
    await p.keyboard.press('Escape');
    await dlg.waitFor({ state: 'detached' });
    assertEqual(await p.locator('[data-testid="todo-item"]').first().getAttribute('data-tag'), '生活', '手机端 Escape 后首条标签保持不变');
    assertTrackerClean(t, '手机端搜索 + 标签弹窗');
  });

  await step('9.8 手机端分页可用：下一页 → 第 2 页 5 条（7–11）、上一页回第 1 页；保存 mobile-list.png', async () => {
    const p = mobileEnv.page;
    const t = mobileEnv.tracker;
    const pag = p.locator('[data-testid="pagination"]');
    await pag.scrollIntoViewIfNeeded();
    await p.waitForTimeout(300);
    const pagBox = await pag.boundingBox();
    assert(pagBox && pagBox.x >= -1 && pagBox.x + pagBox.width <= 391, `手机端分页应完整在视口水平范围内：${JSON.stringify(pagBox)}`);
    assert(await p.locator('[data-testid="page-next"]').isEnabled(), '手机端下一页应可用');
    const [nextRes] = await Promise.all([
      p.waitForResponse(todosListMatcher({ status: 'all', page: '2', size: '6' }), { timeout: ACTION_TIMEOUT }),
      p.locator('[data-testid="page-next"]').click(),
    ]);
    assertEqual(nextRes.status(), 200, '手机端下一页响应');
    await pollUntil(async () => (await p.locator('[data-testid="todo-item"]').count()) === 5, { label: '手机端第 2 页 5 条' });
    assertEqual((await readTitles(p)).join('|'), SHOWCASE.slice(6).map((x) => x.title).join('|'), '手机端第 2 页标题');
    assertIncludes((await p.locator('[data-testid="list-summary"]').innerText()).replace(/\s+/g, ' '), '共 11 条 · 第 7–11 条', '手机端第 2 页摘要');
    assertEqual(await p.locator('[data-testid="page-2"]').getAttribute('aria-current'), 'page', '手机端第 2 页当前页');
    assert(await p.locator('[data-testid="page-next"]').isDisabled(), '手机端末页下一页禁用');
    await pag.scrollIntoViewIfNeeded();
    await p.waitForTimeout(350);
    await saveShot(p, 'mobile-list.png');
    const [prevRes] = await Promise.all([
      p.waitForResponse(todosListMatcher({ status: 'all', page: '1', size: '6' }), { timeout: ACTION_TIMEOUT }),
      p.locator('[data-testid="page-prev"]').click(),
    ]);
    assertEqual(prevRes.status(), 200, '手机端上一页响应');
    await pollUntil(async () => (await p.locator('[data-testid="todo-item"]').count()) === 6, { label: '手机端回第 1 页 6 条' });
    assertEqual(await p.locator('[data-testid="page-1"]').getAttribute('aria-current'), 'page', '手机端回第 1 页');
    assertEqual(await p.locator('[data-testid="filter-chip-status"]').count(), 0, '手机端无残留筛选');
    await settleForScreenshot(p);
    await checkOverflow(p, '手机端交互结束后');
    assertTrackerClean(t, '手机端全流程');
    await mobileEnv.context.close();
    mobileEnv = null;
  });

  await step('9.9 平板 768×1024：无横向溢出、统计正确、筛选控件可点；保存 tablet.png / tablet-full.png', async () => {
    const tabletContext = await browser.newContext({ viewport: TABLET_VIEWPORT, locale: 'zh-CN', timezoneId: 'Asia/Shanghai', deviceScaleFactor: 1 });
    tabletContext.setDefaultTimeout(ACTION_TIMEOUT);
    tabletContext.setDefaultNavigationTimeout(NAV_TIMEOUT);
    const p = await tabletContext.newPage();
    const t = createTracker(p, { label: 'tablet-app' });
    try {
      await p.goto(`${baseUrl}/`, { waitUntil: 'domcontentloaded' });
      await waitForAppReady(p);
      await pollUntil(async () => (await p.locator('[data-testid="todo-item"]').count()) === 6, { label: '平板加载 6 条' });
      assertEqual((await p.locator('[data-testid="stat-total"]').innerText()).trim(), '11', '平板 stat-total');
      assertIncludes((await p.locator('[data-testid="list-summary"]').innerText()).replace(/\s+/g, ' '), '共 11 条 · 第 1–6 条', '平板列表摘要');
      const metrics = await checkOverflow(p, '平板 768×1024');
      assertEqual(metrics.vw, 768, '平板视口宽');
      await settleForScreenshot(p);
      const tabletPath = await saveShot(p, 'tablet.png');
      expectPng(tabletPath, 768, 1024, 'tablet.png');
      const fullPath = await saveShot(p, 'tablet-full.png', { fullPage: true });
      const fullDims = pngDimensions(fs.readFileSync(fullPath));
      assertEqual(fullDims.width, 768, 'tablet-full.png 宽 768');
      assert(fullDims.height > 1024, `tablet-full.png 应为完整长页（高度 > 1024，实际 ${fullDims.height}）`);
      const [doneRes] = await Promise.all([
        p.waitForResponse(todosListMatcher({ status: 'done', page: '1', size: '6' }), { timeout: ACTION_TIMEOUT }),
        p.locator('[data-testid="status-done"]').click(),
      ]);
      assertEqual(doneRes.status(), 200, '平板端状态筛选响应');
      await pollUntil(async () => (await p.locator('[data-testid="todo-item"]').count()) === 4, { label: '平板端已完成 4 条' });
      assertIncludes((await p.locator('[data-testid="list-summary"]').innerText()).replace(/\s+/g, ' '), '筛选后共 4 条 · 第 1–4 条', '平板端筛选摘要');
      const [allRes] = await Promise.all([
        p.waitForResponse(todosListMatcher({ status: 'all', page: '1', size: '6' }), { timeout: ACTION_TIMEOUT }),
        p.locator('[data-testid="status-all"]').click(),
      ]);
      assertEqual(allRes.status(), 200, '平板端回全部响应');
      await pollUntil(async () => (await p.locator('[data-testid="todo-item"]').count()) === 6, { label: '平板端回全部 6 条' });
      await settleForScreenshot(p);
      assertEqual(await p.locator('[data-testid="toast"]').count(), 0, '平板端不应有 toast');
      assertTrackerClean(t, '平板端全流程');
    } finally {
      await tabletContext.close().catch(() => {});
    }
  });

  // =========================================================================
  group('10. 可访问性基础与 /docs 接口文档');
  // =========================================================================
  await step('10.1 可访问名称 / 语义地标 / 进度条 / aria 属性（11 条示例数据，无弹窗）', async () => {
    await page.goto(`${baseUrl}/`, { waitUntil: 'domcontentloaded' });
    await waitForAppReady(page);
    await pollUntil(async () => (await page.locator('[data-testid="todo-item"]').count()) === 6, { label: '回到桌面页 6 条' });
    await settleForScreenshot(page);
    const a11y = await page.evaluate(() => {
      const visible = (el) => { const r = el.getBoundingClientRect(); const cs = getComputedStyle(el); return r.width > 0 && r.height > 0 && cs.visibility !== 'hidden' && cs.display !== 'none'; };
      const nameOf = (el) => (el.getAttribute('aria-label') || el.innerText || el.getAttribute('title') || '').replace(/\s+/g, ' ').trim();
      const buttons = [...document.querySelectorAll('button')].filter(visible);
      const unnamedButtons = buttons.filter((b) => !nameOf(b)).map((b) => b.outerHTML.slice(0, 140));
      const checks = [...document.querySelectorAll('[role="checkbox"]')].filter(visible);
      const unnamedChecks = checks.filter((c) => !(c.getAttribute('aria-label') || '').trim()).map((c) => c.outerHTML.slice(0, 140));
      const fields = [...document.querySelectorAll('input, select')].filter(visible);
      const unnamedFields = fields.filter((el) => {
        if (el.getAttribute('aria-label')) return false;
        if (el.id && document.querySelector(`label[for="${el.id}"]`)) return false;
        if (el.closest('label')) return false;
        return true;
      }).map((el) => el.outerHTML.slice(0, 140));
      const ring = document.querySelector('[data-testid="progress-ring"]');
      return {
        buttonCount: buttons.length,
        unnamedButtons,
        checkboxCount: checks.length,
        unnamedChecks,
        fieldCount: fields.length,
        unnamedFields,
        h1Count: document.querySelectorAll('h1').length,
        mainCount: document.querySelectorAll('main').length,
        lang: document.documentElement.lang,
        paginationLabel: document.querySelector('[data-testid="pagination"]')?.getAttribute('aria-label') || '',
        ringRole: ring?.getAttribute('role') || '',
        ringNow: ring?.getAttribute('aria-valuenow') || '',
        ringMin: ring?.getAttribute('aria-valuemin') || '',
        ringMax: ring?.getAttribute('aria-valuemax') || '',
        ringText: ring?.getAttribute('aria-valuetext') || '',
        toastRegionLive: document.querySelector('[data-testid="toast-region"]')?.getAttribute('aria-live') || '',
        skipLink: document.querySelector('.skip-link')?.textContent?.trim() || '',
        skipOpacity: document.querySelector('.skip-link') ? getComputedStyle(document.querySelector('.skip-link')).opacity : 'missing',
      };
    });
    assertEqual(a11y.lang, 'zh-CN', 'html lang');
    assertEqual(a11y.unnamedButtons.length, 0, `以下可见按钮缺少可读名称：${JSON.stringify(a11y.unnamedButtons)}`);
    assert(a11y.buttonCount >= 20, `可见按钮数量应 ≥20（实际 ${a11y.buttonCount}）`);
    assertEqual(a11y.unnamedChecks.length, 0, `勾选框应均有 aria-label：${JSON.stringify(a11y.unnamedChecks)}`);
    assertEqual(a11y.checkboxCount, 6, '第 1 页应有 6 个 role=checkbox 勾选框');
    assertEqual(a11y.unnamedFields.length, 0, `以下输入框缺少 label / aria-label：${JSON.stringify(a11y.unnamedFields)}`);
    assertEqual(a11y.h1Count, 1, '页面应有唯一 h1');
    assertEqual(a11y.mainCount, 1, '页面应有 main 地标');
    assertEqual(a11y.paginationLabel, '清单分页', '分页 nav aria-label');
    assertEqual(a11y.ringRole, 'progressbar', '进度环 role=progressbar');
    assertEqual(a11y.ringNow, '36', '进度环 aria-valuenow=36');
    assertEqual(a11y.ringMin, '0', '进度环 aria-valuemin');
    assertEqual(a11y.ringMax, '100', '进度环 aria-valuemax');
    assertIncludes(a11y.ringText, '已完成 4 项，共 11 项', '进度环 aria-valuetext');
    assertEqual(a11y.toastRegionLive, 'polite', 'toast 区域 aria-live=polite');
    assertEqual(a11y.skipLink, '跳到清单', 'skip link 文案');
    assertEqual(a11y.skipOpacity, '0', 'skip link 默认 opacity=0（避免遮挡）');
    runMeta.a11y = { buttonCount: a11y.buttonCount, checkboxCount: a11y.checkboxCount, fieldCount: a11y.fieldCount, unnamedButtons: 0, unnamedChecks: 0, unnamedFields: 0 };
  });

  await step('10.2 键盘 Tab：主要交互控件可聚焦、:focus-visible 生效、有可见焦点样式（outline / box-shadow）', async () => {
    await page.goto(`${baseUrl}/`, { waitUntil: 'domcontentloaded' });
    await waitForAppReady(page);
    await pollUntil(async () => (await page.locator('[data-testid="todo-item"]').count()) === 6, { label: '键盘检查前加载' });
    await page.evaluate(() => window.scrollTo(0, 0));
    await page.locator('#hero-title').click();
    const required = ['add-title', 'add-tag', 'add-submit', 'status-all', 'search-input', 'toggle-todo', 'edit-tag', 'delete-todo'];
    const seen = new Set();
    let visited = 0;
    for (let i = 0; i < 44; i += 1) {
      await page.keyboard.press('Tab');
      await page.waitForTimeout(240);
      const info = await page.evaluate(() => {
        const el = document.activeElement;
        if (!el || el === document.body) return null;
        const cs = getComputedStyle(el);
        const parentCs = el.parentElement ? getComputedStyle(el.parentElement) : null;
        return {
          testid: el.getAttribute('data-testid'),
          tag: el.tagName,
          text: (el.innerText || el.getAttribute('aria-label') || '').replace(/\s+/g, ' ').trim().slice(0, 24),
          focusVisible: el.matches(':focus-visible'),
          outlineVisible: cs.outlineStyle !== 'none' && parseFloat(cs.outlineWidth) > 0,
          shadowVisible: cs.boxShadow !== 'none' && cs.boxShadow.trim() !== '',
          parentFocusWithin: el.parentElement ? el.parentElement.matches(':focus-within') : false,
          parentShadow: parentCs ? parentCs.boxShadow !== 'none' && parentCs.boxShadow.trim() !== '' : false,
        };
      });
      if (!info) break;
      visited += 1;
      if (info.testid) seen.add(info.testid);
      assert(info.focusVisible, `Tab 第 ${i + 1} 次聚焦元素应匹配 :focus-visible：${JSON.stringify(info)}`);
      assert(info.outlineVisible || info.shadowVisible || (info.parentFocusWithin && info.parentShadow), `Tab 第 ${i + 1} 次聚焦元素缺少可见焦点样式：${JSON.stringify(info)}`);
      if (required.every((r) => seen.has(r))) break;
    }
    assert(required.every((r) => seen.has(r)), `Tab 遍历应覆盖主要控件 ${JSON.stringify(required)}，实际聚焦到 ${JSON.stringify([...seen])}`);
    runMeta.keyboardFocus = { visited, seen: [...seen] };
    await page.evaluate(() => window.scrollTo(0, 0));
  });

  await step('10.3 /docs（Swagger UI）展示全部 10 个接口，并可展开调用 GET /health 成功', async () => {
    const docsPage = await context.newPage();
    docsPage.setDefaultTimeout(ACTION_TIMEOUT);
    const docsTracker = createTracker(docsPage, { label: 'docs', allowExternal: true });
    try {
      const docRes = await docsPage.goto(`${baseUrl}/docs`, { waitUntil: 'domcontentloaded', timeout: NAV_TIMEOUT });
      assert(docRes, '/docs 应有文档响应');
      assertEqual(docRes.status(), 200, '/docs HTTP 状态');
      await docsPage.waitForSelector('.opblock', { timeout: 45000 });
      await pollUntil(async () => (await docsPage.locator('.opblock').count()) === 10, { timeout: 20000, label: '/docs 渲染 10 个接口' });
      assertIncludes(await docsPage.title(), '拾光清单 API', '/docs 标题');
      const swaggerText = (await docsPage.locator('body').innerText()).replace(/\s+/g, ' ');
      for (const requiredPath of ['/todos', '/todos/{id}', '/todos/{id}/status', '/todos/{id}/tag', '/todos/stats', '/todos/status', '/health']) {
        assertIncludes(swaggerText, requiredPath, `/docs 应展示接口路径 ${requiredPath}`);
      }
      const methodCounts = await docsPage.evaluate(() => {
        const classes = [...document.querySelectorAll('.opblock')].map((el) => el.className);
        const count = (m) => classes.filter((c) => c.split(/\s+/).includes(`opblock-${m}`)).length;
        return { get: count('get'), post: count('post'), patch: count('patch'), delete: count('delete'), total: classes.length };
      });
      assertEqual(methodCounts.total, 10, '/docs 接口总数');
      assertEqual(methodCounts.get, 4, '/docs GET 接口数（health, stats, list, detail）');
      assertEqual(methodCounts.post, 1, '/docs POST 接口数');
      assertEqual(methodCounts.patch, 3, '/docs PATCH 接口数（批量状态、单条状态、标签）');
      assertEqual(methodCounts.delete, 2, '/docs DELETE 接口数（批量、单条）');
      const opblocks = docsPage.locator('.opblock');
      let healthIndex = -1;
      for (let i = 0; i < 10; i += 1) {
        const txt = (await opblocks.nth(i).innerText()).replace(/\s+/g, ' ');
        if (txt.includes('/health')) { healthIndex = i; break; }
      }
      assert(healthIndex >= 0, '应在 /docs 找到 GET /health 接口');
      const healthBlock = opblocks.nth(healthIndex);
      if ((await healthBlock.locator('.opblock-body').count()) === 0) {
        await healthBlock.locator('.opblock-summary').click();
      }
      const tryOut = healthBlock.locator('.try-out__btn');
      await tryOut.waitFor({ state: 'visible', timeout: 10000 });
      if ((await tryOut.innerText()).includes('Try it out')) await tryOut.click();
      const execute = healthBlock.locator('.execute');
      await execute.waitFor({ state: 'visible', timeout: 10000 });
      const [executeRes] = await Promise.all([
        docsPage.waitForResponse((r) => { try { return new URL(r.url()).pathname === '/health' && r.request().method() === 'GET'; } catch { return false; } }, { timeout: 15000 }),
        execute.click(),
      ]);
      assertEqual(executeRes.status(), 200, '在 /docs 中调用 GET /health 的响应状态');
      await pollUntil(async () => {
        const t = await healthBlock.innerText();
        return t.includes('"status": "ok"') || t.includes('"status":"ok"');
      }, { timeout: 10000, label: '/docs 响应体展示 status: ok' });
      assertEqual(await docsPage.locator('.opblock').count(), 10, '/docs 展开后接口数不变');
      runMeta.docs = {
        opblocks: 10,
        methodCounts,
        externalRequests: [...new Set(docsTracker.external.map((r) => r.url))],
        executeHealthStatus: executeRes.status(),
        consoleErrors: docsTracker.consoleErrors.map((e) => e.text),
      };
      assertEqual(docsTracker.pageErrors.length, 0, `/docs 不应有 pageerror：${JSON.stringify(docsTracker.pageErrors)}`);
      assertEqual(docsTracker.consoleErrors.length, 0, `/docs 不应有 console.error：${JSON.stringify(docsTracker.consoleErrors.map((e) => e.text))}`);
      assertEqual(docsTracker.requestFailed.length, 0, `/docs 不应有失败请求：${JSON.stringify(docsTracker.requestFailed)}`);
      assertEqual(docsTracker.httpErrors.length, 0, `/docs 不应有 4xx/5xx：${JSON.stringify(docsTracker.httpErrors)}`);
      for (const ext of docsTracker.external) {
        assert(/^https:\/\//.test(ext.url), `/docs 外部资源应为 HTTPS：${ext.url}`);
      }
      const openapi = await fetchJson(`${baseUrl}/openapi.json`);
      assertEqual(openapi.status, 200, '/openapi.json HTTP 状态');
      const pathNames = Object.keys(openapi.body.paths || {});
      for (const requiredPath of ['/todos', '/todos/{id}', '/todos/{id}/status', '/todos/{id}/tag', '/todos/stats', '/todos/status', '/health']) {
        assert(pathNames.includes(requiredPath), `/openapi.json 应包含路径 ${requiredPath}`);
      }
      const methods = Object.values(openapi.body.paths).flatMap((p) => Object.keys(p));
      assertEqual(methods.length, 10, `OpenAPI 操作数应为 10（实际 ${methods.length}）`);
    } finally {
      await docsPage.close().catch(() => {});
    }
  });

  // =========================================================================
  group('11. Vite 开发模式代理冒烟（独立后端 + 独立端口，不影响生产测试与截图数据）');
  // =========================================================================
  await step('11.1 启动独立测试后端与 Vite dev（VITE_API_PROXY_TARGET）：/health、/todos 代理可达；真实浏览器经 dev 页面添加成功', async () => {
    if (SKIP_DEV) { console.log('  （E2E_SKIP_DEV=1，跳过 Vite dev 代理冒烟）'); return; }
    const devBackendPort = await getFreePort();
    const devBackendDb = path.join(RUN_DIR, 'dev-smoke.db');
    const devBackendUrl = `http://127.0.0.1:${devBackendPort}`;
    const devBackendLog = path.join(RUN_DIR, 'dev-backend.log');
    const devBackend = spawnManaged(PYTHON, ['-m', 'uvicorn', 'app.main:app', '--app-dir', BACKEND_DIR, '--host', '127.0.0.1', '--port', String(devBackendPort)], {
      cwd: ROOT,
      env: { TODO_DB_PATH: devBackendDb, PYTHONDONTWRITEBYTECODE: '1', PYTHONUNBUFFERED: '1', TMPDIR: TMP_ROOT },
      logFile: devBackendLog,
      name: 'dev-backend',
    });
    await waitForHealth(devBackendUrl, devBackend);
    const devPort = await getFreePort();
    const devUrl = `http://127.0.0.1:${devPort}`;
    const viteLog = path.join(RUN_DIR, 'vite-dev.log');
    const viteBin = path.join(FRONTEND_DIR, 'node_modules', 'vite', 'bin', 'vite.js');
    assert(fs.existsSync(viteBin), `未找到本地 Vite：${viteBin}（请先在 frontend/ 执行 npm install）`);
    const vite = spawnManaged(process.execPath, [viteBin, '--host', '127.0.0.1', '--port', String(devPort), '--strictPort'], {
      cwd: FRONTEND_DIR,
      env: { VITE_API_PROXY_TARGET: devBackendUrl, TMPDIR: TMP_ROOT, BROWSER: 'none' },
      logFile: viteLog,
      name: 'vite-dev',
    });
    runMeta.devProxy = { devUrl, backendUrl: devBackendUrl };
    let devContext = null;
    try {
      const deadline = Date.now() + 40000;
      let lastErr = null;
      let ready = false;
      while (Date.now() < deadline) {
        if (vite.exitCode !== null) throw new Error(`Vite dev 提前退出（exit=${vite.exitCode}）：\n${readTail(viteLog, 30)}`);
        try {
          const r = await fetch(`${devUrl}/`, { signal: AbortSignal.timeout(1500) });
          const body = await r.text();
          if (r.ok && body.includes('id="app"')) { ready = true; break; }
        } catch (e) { lastErr = e; }
        await delay(200);
      }
      if (!ready) throw new Error(`等待 Vite dev 就绪超时：${lastErr ? lastErr.message : 'no response'}\n${readTail(viteLog, 30)}`);
      const health = await fetchJson(`${devUrl}/health`);
      assertEqual(health.status, 200, 'Vite dev 代理 GET /health HTTP 状态');
      assertEqual(health.body?.data?.status, 'ok', 'Vite dev 代理 /health 返回 data.status=ok');
      const todosViaProxy = await fetchJson(`${devUrl}/todos?status=all&page=1&size=6`);
      assertEqual(todosViaProxy.status, 200, 'Vite dev 代理 GET /todos HTTP 状态');
      assertEqual(todosViaProxy.body?.data?.total, 0, 'Vite dev 代理 /todos 初始 total=0');
      const devBackendDirect = await fetchJson(`${devBackendUrl}/todos?status=all&page=1&size=6`);
      assertEqual(devBackendDirect.body?.data?.total, 0, '独立 dev 后端初始为空（与生产测试数据隔离）');

      devContext = await browser.newContext({ viewport: DESKTOP_VIEWPORT, locale: 'zh-CN', timezoneId: 'Asia/Shanghai', deviceScaleFactor: 1 });
      devContext.setDefaultTimeout(ACTION_TIMEOUT);
      const devPage = await devContext.newPage();
      const devTracker = createTracker(devPage, { label: 'vite-dev', allowExternal: false });
      await devPage.goto(`${devUrl}/`, { waitUntil: 'domcontentloaded' });
      await waitForAppReady(devPage);
      await pollUntil(async () => (await devPage.locator('[data-testid="empty-state"][data-empty-kind="initial"]').count()) === 1, { label: 'dev 页面空态' });
      await devPage.waitForLoadState('networkidle').catch(() => {});
      await devPage.locator('[data-testid="add-title"]').fill('开发代理冒烟：验证 /todos 转发');
      await devPage.locator('[data-testid="add-tag"][data-tag="学习"]').click();
      const [postRes] = await Promise.all([
        devPage.waitForResponse((r) => r.request().method() === 'POST' && new URL(r.url()).pathname === '/todos', { timeout: ACTION_TIMEOUT }),
        devPage.locator('[data-testid="add-submit"]').click(),
      ]);
      assertEqual(postRes.status(), 200, 'dev 页面 POST /todos（经 Vite 代理）状态');
      const postJson = await postRes.json();
      assertEqual(postJson.data.title, '开发代理冒烟：验证 /todos 转发', 'dev 页面创建标题');
      await devPage.locator(`[data-testid="todo-item"][data-id="${postJson.data.id}"]`).waitFor({ state: 'visible' });
      await pollUntil(async () => (await devPage.locator('[data-testid="stat-total"]').innerText()).trim() === '1', { label: 'dev 页面统计 total=1' });
      await devPage.locator('[data-testid="toast"]').waitFor({ state: 'visible' });
      const backendAfter = await fetchJson(`${devBackendUrl}/todos?status=all&page=1&size=6`);
      assertEqual(backendAfter.body.data.total, 1, 'dev 后端应收到经代理创建的事项');
      assertEqual(backendAfter.body.data.items[0].title, '开发代理冒烟：验证 /todos 转发', 'dev 后端数据标题');
      const productionList = (await api.list()).body.data;
      assertEqual(productionList.total, 11, '生产（截图）后端不应被 dev 冒烟影响（仍 11 条）');
      const viaProxyAfter = await fetchJson(`${devUrl}/todos?status=all&page=1&size=6`);
      assertEqual(viaProxyAfter.body.data.total, 1, '经 Vite 代理 GET /todos 应返回 1 条');
      await devPage.waitForLoadState('networkidle').catch(() => {});
      assertTrackerClean(devTracker, 'Vite dev 页面');
      assertEqual(devTracker.external.length, 0, 'dev 页面不应有外部域请求');
      runMeta.devProxy = { ...runMeta.devProxy, pageTitle: await devPage.title(), addedId: postJson.data.id, proxyHealth: health.body?.data?.status, proxyTodosTotal: viaProxyAfter.body.data.total, consoleErrors: 0 };
    } finally {
      if (devContext) await devContext.close().catch(() => {});
      await stopManaged(vite, { timeoutMs: 4000 });
      await stopManaged(devBackend, { timeoutMs: 4000 });
    }
  });

  await step('11.2 全程汇总：应用页面 console.error / pageerror / 失败请求 / 4xx/5xx / 外部域请求均为 0', async () => {
    assertTrackerClean(tracker, '全部验收结束时（desktop 页面全程）');
    runMeta.network = {
      appRequests: tracker.requests.length,
      appAbortedRequests: tracker.aborted.length,
      appExternalRequests: tracker.external.length,
      consoleErrors: tracker.consoleErrors.length,
      consoleWarnings: tracker.consoleWarnings.length,
      pageErrors: tracker.pageErrors.length,
      failedRequests: tracker.requestFailed.length,
      httpErrors: tracker.httpErrors.length,
    };
    assertEqual(runMeta.network.appExternalRequests, 0, '应用页面全程不应有外部域请求');
    assertEqual(runMeta.network.httpErrors, 0, '应用页面全程不应有 4xx/5xx 响应');
    assertEqual(runMeta.network.failedRequests, 0, '应用页面全程不应有失败请求');
    assertEqual(runMeta.network.consoleErrors, 0, '应用页面全程不应有 console.error');
    assertEqual(runMeta.network.pageErrors, 0, '应用页面全程不应有 pageerror');
    if (runMeta.network.appAbortedRequests > 0) {
      console.log(`  （说明：检测到 ${runMeta.network.appAbortedRequests} 次应用主动取消的请求（ERR_ABORTED），属搜索/刷新竞态保护，不计为失败）`);
    }
  });
}

// ---------------------------------------------------------------------------
// 入口 / 清理
// ---------------------------------------------------------------------------
let exitCode = 0;
let fatalError = null;
try {
  await main();
} catch (err) {
  exitCode = 1;
  fatalError = err;
  runErrors.push(err instanceof Error ? err.stack || err.message : String(err));
  try {
    if (activePage && !activePage.isClosed()) {
      await activePage.screenshot({ path: path.join(RUN_DIR, 'failure-final.png') }).catch(() => {});
      fs.writeFileSync(path.join(RUN_DIR, 'failure-final.html'), await activePage.content().catch(() => ''));
    }
  } catch { /* ignore */ }
} finally {
  try { await browser?.close(); } catch { /* ignore */ }
  for (const child of managedChildren) {
    try { await stopManaged(child); } catch { /* ignore */ }
  }
  // 汇总
  const passed = results.filter((r) => r.status === 'PASS').length;
  if (runMeta.dist) console.log(`\n被测构建：dist/index.html mtime=${runMeta.dist.builtAt}；assets=${runMeta.dist.assets.join(', ')}`);
  if (runMeta.screenshots.length) console.log(`截图（${runMeta.screenshots.length} 张）：${runMeta.screenshots.map((s) => (typeof s === 'string' ? s : s.file)).join('、')}`);
  if (runMeta.docs) console.log(`/docs：10 个 opblock（GET×4 / POST×1 / PATCH×3 / DELETE×2）；外部 CDN 请求：${runMeta.docs.externalRequests.join(', ') || '无'}；/docs 内调用 GET /health → HTTP ${runMeta.docs.executeHealthStatus}`);
  if (runMeta.devProxy) console.log(`Vite dev 代理：${runMeta.devProxy.devUrl} → ${runMeta.devProxy.backendUrl}；/health=${runMeta.devProxy.proxyHealth}；/todos total=${runMeta.devProxy.proxyTodosTotal}`);
  if (runMeta.keyboardFocus) console.log(`键盘 Tab：遍历 ${runMeta.keyboardFocus.visited} 个可聚焦控件，覆盖 ${runMeta.keyboardFocus.seen.join('、')}`);
  if (runMeta.network) console.log(`应用页面网络：${runMeta.network.appRequests} 次请求；console.error=${runMeta.network.consoleErrors}；pageerror=${runMeta.network.pageErrors}；失败请求=${runMeta.network.failedRequests}；HTTP 4xx/5xx=${runMeta.network.httpErrors}；外部域请求=${runMeta.network.appExternalRequests}；主动取消(ERR_ABORTED)=${runMeta.network.appAbortedRequests}`);
  const failed = results.filter((r) => r.status === 'FAIL').length;
  const notRun = exitCode !== 0 && failed === 0;
  if (results.length > 0 || fatalError) {
    console.log('\n══════════════════════════════════════════════════════════');
    console.log(`汇总：${passed} PASS / ${failed} FAIL${notRun ? ' / 流程提前中止（在首个失败处停止）' : ''}`);
    if (fatalError) console.log(`致命错误：${fatalError.message || fatalError}`);
    console.log('══════════════════════════════════════════════════════════');
  }
  if (exitCode !== 0) {
    console.log(`\n诊断产物保留在：${RUN_DIR}`);
    try {
      fs.writeFileSync(path.join(RUN_DIR, 'failure.log'), [...runErrors, ...phaseLog].join('\n\n'));
    } catch { /* ignore */ }
  } else if (!KEEP_TMP) {
    // 成功：清理本次运行的临时数据库 / 日志 / profile；保留一份轻量摘要
    try {
      fs.writeFileSync(path.join(TMP_ROOT, 'last-run-summary.json'), JSON.stringify({
        finishedAt: new Date().toISOString(),
        passed, failed,
        meta: runMeta,
        results: results.map(({ group, name, status, ms }) => ({ group, name, status, ms })),
      }, null, 2));
    } catch { /* ignore */ }
    try { fs.rmSync(RUN_DIR, { recursive: true, force: true }); } catch { /* ignore */ }
  } else {
    console.log(`\n临时目录按要求保留：${RUN_DIR}`);
  }
  process.exit(exitCode);
}
