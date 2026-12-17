import { computed, reactive, ref } from 'vue';
import * as api from '../api/todos.js';
import { useToast } from './useToast.js';

const PAGE_SIZES = [6, 10, 20];
const DEFAULT_PAGE_SIZE = 6;
const SEARCH_DEBOUNCE_MS = 300;
/** 搜索关键字上限，与后端 `keyword` 参数（≤100 字符）保持一致。 */
const SEARCH_MAX_LENGTH = 100;

/**
 * 与后端 SQLite `lower()` 保持一致：只折叠 ASCII A–Z。
 * 不能使用 JS `toLowerCase()`（它会把 Ä→ä 等非 ASCII 字符也折叠），
 * 否则「当前筛选能否看到新事项」的前端判断会与后端关键字匹配结果不一致。
 */
function asciiLower(value) {
  return String(value ?? '').replace(/[A-Z]/g, (ch) => ch.toLowerCase());
}

/** 按 Unicode 码点把关键字截断到上限（避免截断代理对）。 */
function clampKeyword(value) {
  const text = String(value ?? '');
  const chars = Array.from(text);
  return chars.length > SEARCH_MAX_LENGTH ? chars.slice(0, SEARCH_MAX_LENGTH).join('') : text;
}

/**
 * 列表加载失败归类：'validation' | 'connection' | 'other'。
 * 只用于选择错误态下的提示语；后端返回的 msg 始终原样展示。
 */
function classifyListError(error) {
  const message = String(error?.message || '');
  const status = Number(error?.status) || 0;
  const code = Number(error?.code) || 0;
  if (/参数校验失败|校验失败|不能为空|不能超过|只能是|必须是|非法|无效|过长/.test(message)) {
    return 'validation';
  }
  if (status === 422 || status === 400 || code === 422 || code === 400) return 'validation';
  if (
    status === 0 ||
    status >= 500 ||
    status === 408 ||
    status === 429 ||
    /网络|连接|后端服务|无法连接|超时|Failed to fetch|NetworkError/i.test(message)
  ) {
    return 'connection';
  }
  return 'other';
}

/** 把后端 stats 响应整理成前端可安全渲染的形状。 */
function normalizeStats(raw) {
  const source = raw && typeof raw === 'object' ? raw : {};
  const tags = Array.isArray(source.tags)
    ? source.tags
        .filter((item) => item && typeof item.tag === 'string' && item.tag.trim() !== '')
        .map((item) => ({ tag: item.tag, count: Math.max(0, Number(item.count) || 0) }))
    : [];
  return {
    total: Math.max(0, Number(source.total) || 0),
    pending: Math.max(0, Number(source.pending) || 0),
    done: Math.max(0, Number(source.done) || 0),
    tags,
  };
}

/**
 * 「拾光清单」的核心状态编排：
 * 列表查询（状态 + 标签 + 关键字组合、防抖搜索、分页、越界回退、竞态保护）、
 * 统计、新增 / 切换状态 / 改标签 / 删除 / 批量操作、确认弹窗与标签弹窗的流程。
 *
 * 约定：所有写操作成功后都先刷新统计与列表，再给出成功 toast；失败则直接展示后端 msg。
 */
export function useTodoApp() {
  const { toast, success: toastSuccess, error: toastError, dismiss: dismissToast } = useToast();

  // ---------------------------------------------------------------- 查询条件
  const statusFilter = ref('all');
  const tagFilter = ref(null);
  /** 搜索框里的即时输入（可能尚未应用） */
  const searchInput = ref('');
  /** 防抖 / 回车后真正生效的关键字 */
  const appliedKeyword = ref('');
  const searchPending = ref(false);
  const page = ref(1);
  const pageSize = ref(DEFAULT_PAGE_SIZE);

  // ---------------------------------------------------------------- 列表
  const items = ref([]);
  const total = ref(0);
  const listLoading = ref(true);
  const listError = ref('');
  /** 列表错误类型：'validation' | 'connection' | 'other' | ''，供错误态显示贴切的提示 */
  const listErrorKind = ref('');

  // ---------------------------------------------------------------- 统计
  const stats = ref({ total: 0, pending: 0, done: 0, tags: [] });
  const statsLoading = ref(true);
  const statsReady = ref(false);
  const statsError = ref('');

  // ---------------------------------------------------------------- 写操作忙碌态
  /** 以事项 id 为键：'toggle' | ...，防止同一事项重复提交 */
  const itemBusy = reactive({});
  /** 'done' | 'pending' | null，批量改状态进行中 */
  const bulkBusy = ref(null);
  /** 全部标为已完成 / 全部恢复为待办进行中 */
  const adding = ref(false);

  // ---------------------------------------------------------------- 标签弹窗
  const tagTarget = ref(null);
  const tagSaving = ref(false);
  const tagError = ref('');

  // ---------------------------------------------------------------- 确认弹窗
  const confirm = reactive({
    open: false,
    kind: '',
    title: '',
    subject: '',
    message: '',
    count: 0,
    countUnit: '项',
    confirmLabel: '确认',
    tone: 'danger',
    icon: 'trash',
    todoId: null,
    loading: false,
    error: '',
  });

  // ---------------------------------------------------------------- 内部计时 / 竞态令牌
  let disposed = false;
  let searchTimer = null;
  let listToken = 0;
  let listAbort = null;
  let statsToken = 0;

  // ---------------------------------------------------------------- 派生状态
  const filtersActive = computed(
    () =>
      statusFilter.value !== 'all' ||
      tagFilter.value !== null ||
      appliedKeyword.value !== '',
  );
  const totalPages = computed(() => Math.max(1, Math.ceil(total.value / pageSize.value)));
  const rangeStart = computed(() =>
    total.value === 0 ? 0 : (page.value - 1) * pageSize.value + 1,
  );
  const rangeEnd = computed(() => Math.min(page.value * pageSize.value, total.value));
  const initialEmpty = computed(
    () => !listLoading.value && !listError.value && total.value === 0 && !filtersActive.value,
  );
  const filteredEmpty = computed(
    () => !listLoading.value && !listError.value && total.value === 0 && filtersActive.value,
  );
  /** 侧栏标签：来自 stats；若正在筛选的标签已没有事项（例如最后一条被删/改标签），保留一个 0 计数的入口 */
  const sidebarTags = computed(() => {
    const list = stats.value.tags.slice();
    if (tagFilter.value && !list.some((entry) => entry.tag === tagFilter.value)) {
      list.unshift({ tag: tagFilter.value, count: 0, missing: true });
    }
    return list;
  });
  const progressPercent = computed(() => {
    const { total: totalCount, done } = stats.value;
    if (!totalCount) return 0;
    return Math.max(0, Math.min(100, Math.round((done / totalCount) * 100)));
  });

  // ================================================================ 加载
  function cancelSearchTimer() {
    if (searchTimer) {
      clearTimeout(searchTimer);
      searchTimer = null;
    }
    searchPending.value = false;
  }

  /**
   * 拉取列表。
   * @param {{ reset?: false | 'all' | 'page' }} [options]
   *  - 'all'：清空 items 与 total（筛选/搜索/每页条数变化，结果集改变）；
   *  - 'page'：清空 items、保留 total（翻页时页码区域不闪烁）；
   *  - false（默认）：保留现有 items 做静默刷新（增删改后的刷新）。
   */
  async function loadList({ reset = false } = {}) {
    if (disposed) return false;
    if (reset === 'all') {
      items.value = [];
      total.value = 0;
    } else if (reset === 'page') {
      items.value = [];
    }
    const seq = ++listToken;
    if (listAbort) {
      try {
        listAbort.abort();
      } catch {
        /* 忽略重复 abort */
      }
    }
    const controller = new AbortController();
    listAbort = controller;
    listLoading.value = true;
    listError.value = '';
    listErrorKind.value = '';

    try {
      const data = await api.fetchTodos({
        status: statusFilter.value,
        keyword: appliedKeyword.value,
        tag: tagFilter.value,
        page: page.value,
        size: pageSize.value,
        signal: controller.signal,
      });
      if (seq !== listToken || disposed) return false;
      const nextTotal = Math.max(0, Number(data?.total) || 0);
      const nextItems = Array.isArray(data?.items) ? data.items : [];
      const lastPage = Math.max(1, Math.ceil(nextTotal / pageSize.value));

      // 页码越界自动回退：例如删掉最后一页唯一一条、或在「待办」视图把末页清空。
      if (nextTotal > 0 && page.value > lastPage) {
        page.value = lastPage;
        return await loadList();
      }
      // 全部清空后把页码归位到 1（不必再发一次请求：page=1 同样是空列表）。
      if (nextTotal === 0 && page.value !== 1) page.value = 1;

      items.value = nextItems;
      total.value = nextTotal;
      return true;
    } catch (error) {
      if (error?.name === 'AbortError' || seq !== listToken || disposed) return false;
      items.value = [];
      total.value = 0;
      listError.value = error?.message || '清单加载失败，请稍后重试';
      listErrorKind.value = classifyListError(error);
      return false;
    } finally {
      if (seq === listToken) {
        listLoading.value = false;
        if (listAbort === controller) listAbort = null;
      }
    }
  }

  /** 拉取概览统计；失败时保留旧统计并暴露可重试的 statsError。 */
  async function loadStats() {
    if (disposed) return false;
    const seq = ++statsToken;
    statsLoading.value = true;
    try {
      const data = await api.fetchStats();
      if (seq !== statsToken || disposed) return false;
      stats.value = normalizeStats(data);
      statsReady.value = true;
      statsError.value = '';
      return true;
    } catch (error) {
      if (seq !== statsToken || disposed) return false;
      statsError.value = error?.message || '统计信息加载失败';
      return false;
    } finally {
      if (seq === statsToken) statsLoading.value = false;
    }
  }

  /**
   * 写操作成功后的统一刷新。
   * 先刷新统计：若全部有效事项已被清空，则筛选条件不再有意义（此时应显示「还没有事项」
   * 而不是「筛选无结果」），因此自动清除筛选并回到「全部」视图；否则保持当前筛选。
   */
  async function refreshAfterMutation() {
    const statsOk = await loadStats();
    if (statsOk && stats.value.total === 0 && filtersActive.value) {
      cancelSearchTimer();
      statusFilter.value = 'all';
      tagFilter.value = null;
      appliedKeyword.value = '';
      searchInput.value = '';
      page.value = 1;
    }
    await loadList();
  }

  // ================================================================ 初始化 / 清理
  let started = false;
  function start() {
    if (started) return Promise.resolve();
    started = true;
    return Promise.all([loadStats(), loadList({ reset: 'all' })]);
  }

  function stop() {
    disposed = true;
    cancelSearchTimer();
    if (listAbort) {
      try {
        listAbort.abort();
      } catch {
        /* noop */
      }
      listAbort = null;
    }
    dismissToast();
  }

  /** 错误态「重新加载」：同时重试统计与列表。 */
  function retryLoad() {
    loadStats();
    return loadList({ reset: 'all' });
  }

  // ================================================================ 筛选 / 搜索 / 分页
  function setStatusFilter(next) {
    if (!['all', 'pending', 'done'].includes(next) || statusFilter.value === next) return;
    statusFilter.value = next;
    page.value = 1;
    loadList({ reset: 'all' });
  }

  function toggleTagFilter(tag) {
    if (!tag) return;
    const next = tagFilter.value === tag ? null : tag;
    if (next === tagFilter.value) return;
    tagFilter.value = next;
    page.value = 1;
    loadList({ reset: 'all' });
  }

  function removeTagFilter() {
    if (tagFilter.value === null) return;
    tagFilter.value = null;
    page.value = 1;
    loadList({ reset: 'all' });
  }

  function removeKeywordFilter() {
    cancelSearchTimer();
    searchInput.value = '';
    if (appliedKeyword.value === '') return;
    appliedKeyword.value = '';
    page.value = 1;
    loadList({ reset: 'all' });
  }

  /** 清除全部筛选（重置状态 / 标签 / 关键字与页码），保留每页条数。 */
  function clearFilters() {
    cancelSearchTimer();
    const hadApplied = filtersActive.value;
    statusFilter.value = 'all';
    tagFilter.value = null;
    searchInput.value = '';
    appliedKeyword.value = '';
    page.value = 1;
    if (hadApplied) loadList({ reset: 'all' });
  }

  /** 搜索框输入：防抖 300ms 后应用关键字并重置页码；关键字未变则不请求。 */
  function handleSearchInput(value) {
    // 搜索框 maxlength=100 是第一道限制；这里再按码点截断，防程序化赋值 / 粘贴绕过导致 422。
    searchInput.value = clampKeyword(value);
    cancelSearchTimer();
    const next = searchInput.value.trim();
    if (next === appliedKeyword.value) return;
    searchPending.value = true;
    searchTimer = setTimeout(() => {
      searchTimer = null;
      searchPending.value = false;
      applyKeyword();
    }, SEARCH_DEBOUNCE_MS);
  }

  /** 立即应用当前搜索词（回车 / 防抖计时结束）。 */
  function applyKeyword() {
    cancelSearchTimer();
    searchInput.value = clampKeyword(searchInput.value);
    const next = searchInput.value.trim();
    if (next === appliedKeyword.value) return;
    appliedKeyword.value = next;
    page.value = 1;
    loadList({ reset: 'all' });
  }

  /** 清空搜索框与已应用的关键字。 */
  function clearSearch() {
    cancelSearchTimer();
    searchInput.value = '';
    if (appliedKeyword.value === '') return;
    appliedKeyword.value = '';
    page.value = 1;
    loadList({ reset: 'all' });
  }

  function goToPage(next) {
    const parsed = Math.round(Number(next));
    if (!Number.isFinite(parsed)) return;
    const target = Math.min(Math.max(1, parsed), totalPages.value);
    if (target === page.value) return;
    page.value = target;
    loadList({ reset: 'page' });
  }

  function setPageSize(next) {
    const size = Number(next);
    if (!PAGE_SIZES.includes(size) || size === pageSize.value) return;
    pageSize.value = size;
    page.value = 1;
    loadList({ reset: 'all' });
  }

  // ================================================================ 新增
  /** 新事项在当前筛选（状态 / 标签 / 已应用关键字）下是否可见。 */
  function isVisibleUnderCurrentFilters(todo) {
    if (statusFilter.value !== 'all' && todo.status !== statusFilter.value) return false;
    if (tagFilter.value !== null && (todo.tag ?? null) !== tagFilter.value) return false;
    // 后端关键字是 SQLite `lower()`（仅 ASCII 大小写不敏感），这里做同样的 ASCII-only 折叠。
    const keyword = asciiLower(appliedKeyword.value);
    if (keyword && !asciiLower(todo.title).includes(keyword)) return false;
    return true;
  }

  /**
   * 添加待办。成功后：
   *  - 若当前筛选看不到新事项，自动切回全部视图（清空状态 / 标签 / 关键字）；
   *  - 回到第 1 页并刷新列表与统计（最新创建排在最前）；
   *  - 返回 { ok, error? } 供表单展示后端错误。
   */
  async function addTodo(payload) {
    if (adding.value) return { ok: false, error: '正在添加，请稍候…' };
    adding.value = true;
    try {
      const title = String(payload?.title ?? '').trim();
      const rawTag = payload?.tag;
      const tag = rawTag === null || rawTag === undefined || String(rawTag).trim() === ''
        ? null
        : String(rawTag).trim();
      const created = await api.createTodo({ title, tag });
      const safeCreated = created && typeof created === 'object' ? created : { title, tag, status: 'pending' };
      const visible = isVisibleUnderCurrentFilters(safeCreated);
      let switched = false;
      if (!visible) {
        cancelSearchTimer();
        statusFilter.value = 'all';
        tagFilter.value = null;
        appliedKeyword.value = '';
        searchInput.value = '';
        switched = true;
      }
      page.value = 1;
      toastSuccess(
        switched
          ? `已添加「${safeCreated.title}」，已切回全部事项以便查看`
          : `已添加「${safeCreated.title}」`,
      );
      await Promise.all([loadStats(), loadList({ reset: 'all' })]);
      return { ok: true, data: safeCreated, switched };
    } catch (error) {
      const message = error?.message || '添加失败，请稍后重试';
      toastError(message);
      return { ok: false, error: message };
    } finally {
      adding.value = false;
    }
  }

  // ================================================================ 单条操作
  async function toggleTodo(todo) {
    if (!todo || !todo.id) return;
    const id = todo.id;
    if (itemBusy[id]) return;
    const nextStatus = todo.status === 'done' ? 'pending' : 'done';
    itemBusy[id] = 'toggle';
    try {
      await api.updateTodoStatus(id, nextStatus);
      await refreshAfterMutation();
      toastSuccess(
        nextStatus === 'done'
          ? `已完成「${todo.title}」`
          : `已恢复为待办「${todo.title}」`,
      );
    } catch (error) {
      const message = error?.message || '更新状态失败，请稍后重试';
      toastError(message);
      if (error?.status === 404) await refreshAfterMutation();
    } finally {
      delete itemBusy[id];
    }
  }

  /** 更新单条标签（tag 为 null 表示清除）；返回 { ok, error? }。 */
  async function setTodoTag(todo, nextTag) {
    const clean =
      nextTag === null || nextTag === undefined ? null : String(nextTag).trim() || null;
    try {
      await api.updateTodoTag(todo.id, clean);
      await refreshAfterMutation();
      toastSuccess(
        clean
          ? `已将「${todo.title}」的标签更新为「${clean}」`
          : `已清除「${todo.title}」的标签`,
      );
      return { ok: true, tag: clean };
    } catch (error) {
      const message = error?.message || '标签更新失败，请稍后重试';
      toastError(message);
      if (error?.status === 404) await refreshAfterMutation();
      return { ok: false, error: message };
    }
  }

  function openTagDialog(todo) {
    if (!todo || tagSaving.value || confirm.open) return;
    tagError.value = '';
    tagTarget.value = todo;
  }

  function closeTagDialog() {
    if (tagSaving.value) return;
    tagTarget.value = null;
    tagError.value = '';
  }

  /** 用户改动了弹窗里的选项：清掉上一次的服务端错误。 */
  function touchTagDialog() {
    if (tagError.value) tagError.value = '';
  }

  async function submitTag(nextTag) {
    const target = tagTarget.value;
    if (!target || tagSaving.value) return;
    tagSaving.value = true;
    tagError.value = '';
    try {
      const result = await setTodoTag(target, nextTag);
      if (result.ok) {
        tagTarget.value = null;
        tagError.value = '';
      } else {
        tagError.value = result.error;
      }
    } finally {
      tagSaving.value = false;
    }
  }

  async function clearTargetTag() {
    const target = tagTarget.value;
    if (!target || tagSaving.value) return;
    tagSaving.value = true;
    tagError.value = '';
    try {
      const result = await setTodoTag(target, null);
      if (result.ok) {
        tagTarget.value = null;
        tagError.value = '';
      } else {
        tagError.value = result.error;
      }
    } finally {
      tagSaving.value = false;
    }
  }

  // ================================================================ 确认弹窗 / 删除
  function openConfirm(config) {
    Object.assign(confirm, {
      open: true,
      kind: '',
      title: '',
      subject: '',
      message: '',
      count: 0,
      countUnit: '项',
      confirmLabel: '确认',
      tone: 'danger',
      icon: 'trash',
      todoId: null,
      loading: false,
      error: '',
      ...config,
    });
  }

  function openDeleteTodo(todo) {
    if (!todo || confirm.open || itemBusy[todo.id]) return;
    openConfirm({
      kind: 'delete-one',
      title: '删除这条待办？',
      subject: todo.title,
      message: '删除后，这条事项将从清单中消失，且无法在页面中恢复。',
      count: 1,
      countUnit: '项',
      confirmLabel: '确认删除',
      tone: 'danger',
      icon: 'trash',
      todoId: todo.id,
    });
  }

  function openBulkDeleteDone() {
    if (confirm.open || bulkBusy.value || !statsReady.value) return;
    const count = stats.value.done;
    if (count <= 0) return;
    openConfirm({
      kind: 'delete-done',
      title: '清除已完成事项？',
      subject: '',
      message: '将清除清单中全部已完成事项。删除后这些事项不会再出现在清单中，请确认后继续。',
      count,
      countUnit: '项',
      confirmLabel: '确认清除',
      tone: 'danger',
      icon: 'eraser',
    });
  }

  function openBulkDeleteAll() {
    if (confirm.open || bulkBusy.value || !statsReady.value) return;
    const count = stats.value.total;
    if (count <= 0) return;
    openConfirm({
      kind: 'delete-all',
      title: '清空全部事项？',
      subject: '',
      message: `将清空清单中的全部 ${count} 项事项（其中待办 ${stats.value.pending} 项、已完成 ${stats.value.done} 项）。清空后无法在页面中恢复，请确认后继续。`,
      count,
      countUnit: '项',
      confirmLabel: '确认清空',
      tone: 'danger',
      icon: 'trash',
    });
  }

  /** 取消 / Esc / 点击遮罩关闭；处理中不允许关闭。 */
  function closeConfirm() {
    if (confirm.loading) return;
    confirm.open = false;
    confirm.error = '';
  }

  async function acceptConfirm() {
    if (!confirm.open || confirm.loading) return;
    const kind = confirm.kind;
    confirm.loading = true;
    confirm.error = '';
    try {
      if (kind === 'delete-one') {
        const subject = confirm.subject;
        await api.deleteTodo(confirm.todoId);
        await refreshAfterMutation();
        confirm.open = false;
        toastSuccess(`已删除「${subject}」`);
      } else if (kind === 'delete-done') {
        const result = await api.bulkDelete('done');
        const count = Math.max(0, Number(result?.deleted) || 0);
        await refreshAfterMutation();
        confirm.open = false;
        toastSuccess(count > 0 ? `已清除 ${count} 项已完成事项` : '没有需要清除的已完成事项');
      } else if (kind === 'delete-all') {
        const result = await api.bulkDelete('all');
        const count = Math.max(0, Number(result?.deleted) || 0);
        await refreshAfterMutation();
        confirm.open = false;
        toastSuccess(count > 0 ? `已清空全部 ${count} 项事项` : '清单已经是空的');
      }
    } catch (error) {
      const message = error?.message || '操作失败，请稍后重试';
      toastError(message);
      if (error?.status === 404) {
        // 事项已不存在：同步最新数据；单条删除直接收起弹窗，批量删除保留弹窗展示错误。
        await refreshAfterMutation();
        if (kind === 'delete-one') confirm.open = false;
        else confirm.error = message;
      } else {
        confirm.error = message;
      }
    } finally {
      confirm.loading = false;
    }
  }

  // ================================================================ 批量改状态
  async function bulkSetStatus(nextStatus) {
    if (bulkBusy.value) return;
    if (nextStatus !== 'done' && nextStatus !== 'pending') return;
    bulkBusy.value = nextStatus;
    try {
      const result = await api.bulkUpdateStatus(nextStatus);
      const updated = Math.max(0, Number(result?.updated) || 0);
      await refreshAfterMutation();
      toastSuccess(
        nextStatus === 'done'
          ? `已将 ${updated} 项事项全部标为已完成`
          : `已将 ${updated} 项事项全部恢复为待办`,
      );
    } catch (error) {
      toastError(error?.message || '批量操作失败，请稍后重试');
    } finally {
      bulkBusy.value = null;
    }
  }

  return {
    // toast
    toast,
    dismissToast,
    toastError,
    // 查询条件
    statusFilter,
    tagFilter,
    searchInput,
    appliedKeyword,
    searchPending,
    page,
    pageSize,
    pageSizes: PAGE_SIZES,
    // 列表 / 统计
    items,
    total,
    listLoading,
    listError,
    listErrorKind,
    stats,
    statsLoading,
    statsReady,
    statsError,
    // 派生
    filtersActive,
    totalPages,
    rangeStart,
    rangeEnd,
    initialEmpty,
    filteredEmpty,
    sidebarTags,
    progressPercent,
    // 忙碌态 / 弹窗
    adding,
    itemBusy,
    bulkBusy,
    tagTarget,
    tagSaving,
    tagError,
    confirm,
    // 生命周期
    start,
    stop,
    loadStats,
    retryLoad,
    // 筛选 / 搜索 / 分页
    setStatusFilter,
    toggleTagFilter,
    removeTagFilter,
    removeKeywordFilter,
    clearFilters,
    handleSearchInput,
    applyKeyword,
    clearSearch,
    goToPage,
    setPageSize,
    // 写操作
    addTodo,
    toggleTodo,
    openTagDialog,
    closeTagDialog,
    touchTagDialog,
    submitTag,
    clearTargetTag,
    openDeleteTodo,
    openBulkDeleteDone,
    openBulkDeleteAll,
    closeConfirm,
    acceptConfirm,
    bulkSetStatus,
  };
}
