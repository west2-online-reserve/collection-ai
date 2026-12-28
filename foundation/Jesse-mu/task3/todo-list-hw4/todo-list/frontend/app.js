const { createApp } = Vue;

function splitTags(text) {
  return (text || '')
    .split(/[,，]/)
    .map((t) => t.trim())
    .filter(Boolean);
}

createApp({
  data() {
    return {
      tabs: [
        { value: '', label: '全部' },
        { value: 'todo', label: '待办' },
        { value: 'done', label: '已完成' },
      ],
      form: { title: '', description: '', tagsText: '' },
      filters: { state: '', keyword: '', tag: '', page: 1, page_size: 10 },
      lookupId: '',
      items: [],
      total: 0,
      totalPages: 0,
      loading: false,
      singleMode: false,
      editingId: null,
      editForm: { title: '', description: '' },
      tagEditId: null,
      tagEditText: '',
      toast: { text: '', type: 'ok' },
      toastTimer: null,
    };
  },
  computed: {
    allTags() {
      const set = new Set();
      this.items.forEach((t) => (t.tags || []).forEach((x) => set.add(x)));
      return [...set];
    },
  },
  mounted() {
    this.loadTodos();
  },
  methods: {
    showToast(text, type = 'ok') {
      this.toast = { text, type };
      clearTimeout(this.toastTimer);
      this.toastTimer = setTimeout(() => (this.toast.text = ''), 2500);
    },
    // 统一调用后端，解析 { code, message, data } 格式
    async request(path, options = {}) {
      const res = await fetch('/api' + path, {
        headers: { 'Content-Type': 'application/json' },
        ...options,
      });
      let body;
      try {
        body = await res.json();
      } catch (e) {
        throw new Error('服务器返回的不是 JSON');
      }
      if (!res.ok || body.code !== 0) {
        throw new Error(body.message || '请求失败（HTTP ' + res.status + '）');
      }
      return body.data;
    },
    async run(fn, successText) {
      try {
        await fn();
        if (successText) this.showToast(successText);
      } catch (e) {
        this.showToast(e.message, 'error');
      }
    },
    async loadTodos() {
      if (this.singleMode) return this.lookupById(true);
      this.loading = true;
      try {
        const params = new URLSearchParams({
          page: this.filters.page,
          page_size: this.filters.page_size,
        });
        if (this.filters.state) params.set('state', this.filters.state);
        if (this.filters.keyword.trim()) params.set('keyword', this.filters.keyword.trim());
        if (this.filters.tag.trim()) params.set('tag', this.filters.tag.trim());
        const data = await this.request('/todos?' + params.toString());
        this.items = data.items;
        this.total = data.total;
        this.totalPages = data.total_pages;
        // 删除后当前页可能超出范围，自动回到最后一页
        if (this.items.length === 0 && this.filters.page > 1 && this.totalPages < this.filters.page) {
          this.filters.page = Math.max(this.totalPages, 1);
          await this.loadTodos();
        }
      } catch (e) {
        this.showToast(e.message, 'error');
      } finally {
        this.loading = false;
      }
    },
    setState(state) {
      this.singleMode = false;
      this.filters.state = state;
      this.filters.page = 1;
      this.loadTodos();
    },
    search() {
      this.singleMode = false;
      this.filters.page = 1;
      this.loadTodos();
    },
    resetFilters() {
      this.filters = { state: '', keyword: '', tag: '', page: 1, page_size: this.filters.page_size };
      this.lookupId = '';
      this.singleMode = false;
      this.loadTodos();
    },
    filterByTag(tag) {
      this.filters.tag = tag;
      this.search();
    },
    goPage(p) {
      this.filters.page = p;
      this.loadTodos();
    },
    async lookupById(silent) {
      const id = parseInt(this.lookupId, 10);
      if (!id || id < 1) return this.showToast('请输入有效的 id', 'error');
      this.loading = true;
      try {
        const todo = await this.request('/todos/' + id);
        this.items = [todo];
        this.total = 1;
        this.singleMode = true;
      } catch (e) {
        this.items = [];
        this.total = 0;
        this.singleMode = true;
        if (!silent) this.showToast(e.message, 'error');
      } finally {
        this.loading = false;
      }
    },
    exitSingle() {
      this.singleMode = false;
      this.lookupId = '';
      this.loadTodos();
    },
    createTodo() {
      return this.run(async () => {
        const created = await this.request('/todos', {
          method: 'POST',
          body: JSON.stringify({
            title: this.form.title,
            description: this.form.description,
            tags: splitTags(this.form.tagsText),
          }),
        });
        this.form = { title: '', description: '', tagsText: '' };
        this.singleMode = false;
        this.filters.page = 1;
        await this.loadTodos();
        this.showToast('已创建 #' + created.id);
      });
    },
    completeOne(id) {
      return this.run(async () => {
        await this.request('/todos/' + id + '/complete', { method: 'PATCH' });
        await this.loadTodos();
      }, '已设为已完成');
    },
    reopenOne(id) {
      return this.run(async () => {
        await this.request('/todos/' + id + '/reopen', { method: 'PATCH' });
        await this.loadTodos();
      }, '已设为待办');
    },
    completeAll() {
      return this.run(async () => {
        const d = await this.request('/todos/complete', { method: 'PATCH' });
        await this.loadTodos();
        this.showToast('已完成 ' + d.affected + ' 条待办');
      });
    },
    reopenAll() {
      return this.run(async () => {
        const d = await this.request('/todos/reopen', { method: 'PATCH' });
        await this.loadTodos();
        this.showToast('已将 ' + d.affected + ' 条设为待办');
      });
    },
    startEdit(todo) {
      this.editingId = todo.id;
      this.editForm = { title: todo.title, description: todo.description };
    },
    saveEdit(todo) {
      return this.run(async () => {
        await this.request('/todos/' + todo.id, {
          method: 'PATCH',
          body: JSON.stringify({ title: this.editForm.title, description: this.editForm.description }),
        });
        this.editingId = null;
        await this.loadTodos();
      }, '已保存');
    },
    startTagEdit(todo) {
      this.tagEditId = todo.id;
      this.tagEditText = (todo.tags || []).join(', ');
    },
    saveTags(todo) {
      return this.run(async () => {
        await this.request('/todos/' + todo.id + '/tags', {
          method: 'PUT',
          body: JSON.stringify({ tags: splitTags(this.tagEditText) }),
        });
        this.tagEditId = null;
        await this.loadTodos();
      }, '标签已更新');
    },
    deleteOne(todo) {
      if (!confirm('确定删除 #' + todo.id + '「' + todo.title + '」吗？（逻辑删除）')) return;
      return this.run(async () => {
        await this.request('/todos/' + todo.id, { method: 'DELETE' });
        if (this.singleMode) this.exitSingle();
        else await this.loadTodos();
      }, '已删除');
    },
    deleteMany(state) {
      const label = state === 'done' ? '所有已完成事项' : state === 'todo' ? '所有待办事项' : '所有事项';
      if (!confirm('确定删除' + label + '吗？（逻辑删除）')) return;
      return this.run(async () => {
        const d = await this.request('/todos' + (state ? '?state=' + state : ''), { method: 'DELETE' });
        this.singleMode = false;
        this.filters.page = 1;
        await this.loadTodos();
        this.showToast('已删除 ' + d.affected + ' 条');
      });
    },
    formatTime(s) {
      if (!s) return '';
      const d = new Date(s.endsWith('Z') || s.includes('+') ? s : s + 'Z');
      return d.toLocaleString('zh-CN', { hour12: false });
    },
  },
}).mount('#app');
