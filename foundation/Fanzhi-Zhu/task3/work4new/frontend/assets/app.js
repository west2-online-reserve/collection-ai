/* Root Vue application. */
(function () {
  "use strict";

  var api = window.TodoAPI;
  var utils = window.TodoUtils;

  var app = Vue.createApp({
    components: window.VibeComponents,

    data: function () {
      return {
        items: [],
        stats: { total: 0, active: 0, completed: 0, completion_rate: 0 },
        tags: [],
        pagination: {
          page: 1,
          page_size: 6,
          total: 0,
          total_pages: 0,
          has_prev: false,
          has_next: false
        },
        filters: {
          status: "all",
          keyword: "",
          tag: "",
          page: 1,
          page_size: 6
        },
        loading: true,
        error: "",
        bulkBusy: false,
        busyIds: {},
        editOpen: false,
        editingTodo: null,
        editSaving: false,
        confirm: {
          open: false,
          title: "",
          message: "",
          confirmText: "确认",
          busy: false,
          danger: true,
          action: null
        },
        toasts: [],
        suppressFilterWatch: false,
        searchTimer: null,
        loadSeq: 0,
        toastSeq: 0
      };
    },

    computed: {
      tagNames: function () {
        return this.tags.map(function (item) {
          return item.name;
        });
      },
      boardTitle: function () {
        if (this.filters.keyword) return "搜索 · " + this.filters.keyword;
        if (this.filters.tag) return "#" + this.filters.tag;
        if (this.filters.status === "completed") return "已经完成";
        if (this.filters.status === "active") return "还在进行";
        return "全部事项";
      },
      todayLabel: function () {
        var date = new Date();
        var weekdays = ["日", "一", "二", "三", "四", "五", "六"];
        return (
          date.getMonth() +
          1 +
          "月" +
          date.getDate() +
          "日 · 周" +
          weekdays[date.getDay()]
        );
      }
    },

    watch: {
      "filters.status": function () {
        if (this.suppressFilterWatch) return;
        this.filters.page = 1;
        this.loadTodos();
      },
      "filters.tag": function () {
        if (this.suppressFilterWatch) return;
        this.filters.page = 1;
        this.loadTodos();
      },
      "filters.keyword": function () {
        if (this.suppressFilterWatch) return;
        this.filters.page = 1;
        if (this.searchTimer) window.clearTimeout(this.searchTimer);
        var self = this;
        this.searchTimer = window.setTimeout(function () {
          self.loadTodos();
        }, 320);
      }
    },

    mounted: function () {
      this._onKeydown = this.handleShortcut.bind(this);
      document.addEventListener("keydown", this._onKeydown);
      this.init();
    },

    beforeUnmount: function () {
      document.removeEventListener("keydown", this._onKeydown);
      if (this.searchTimer) window.clearTimeout(this.searchTimer);
    },

    methods: {
      tagStyle: function (tag) {
        return utils.tagStyle(tag);
      },

      handleShortcut: function (event) {
        var tag = document.activeElement && document.activeElement.tagName;
        var typing = tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT";
        if (event.key === "/" && !typing && !event.ctrlKey && !event.metaKey) {
          var input = document.querySelector(".search-input");
          if (input) {
            event.preventDefault();
            input.focus();
          }
        }
      },

      init: async function () {
        this.loading = true;
        this.error = "";
        await Promise.all([this.loadTodos(), this.refreshMeta()]);
      },

      retry: function () {
        this.init();
      },

      loadTodos: async function (options) {
        options = options || {};
        if (this.searchTimer) {
          window.clearTimeout(this.searchTimer);
          this.searchTimer = null;
        }
        var seq = ++this.loadSeq;
        if (!options.background) this.loading = true;
        this.error = "";
        try {
          var data = await api.listTodos({
            status: this.filters.status,
            q: this.filters.keyword || undefined,
            tag: this.filters.tag || undefined,
            page: this.filters.page,
            page_size: this.filters.page_size,
            sort: "created_at",
            order: "desc"
          });
          if (seq !== this.loadSeq) return;
          this.items = data.items;
          this.pagination = data.pagination;
          if (data.pagination.total > 0 && this.filters.page > data.pagination.total_pages) {
            this.filters.page = data.pagination.total_pages;
            return this.loadTodos({ background: true });
          }
          if (data.pagination.total === 0 && this.filters.page > 1) {
            this.filters.page = 1;
          }
        } catch (error) {
          if (seq !== this.loadSeq) return;
          this.error = error.message || "加载清单失败。";
        } finally {
          if (seq === this.loadSeq) this.loading = false;
        }
      },

      refreshMeta: async function () {
        var results = await Promise.allSettled([api.stats(), api.tags()]);
        if (results[0].status === "fulfilled") {
          this.stats = results[0].value;
        }
        if (results[1].status === "fulfilled") {
          this.tags = results[1].value.items;
        }
      },

      refreshAll: async function () {
        await Promise.all([this.loadTodos(), this.refreshMeta()]);
      },

      createTodo: async function (payload) {
        var self = this;
        var todo = await api.createTodo(payload);
        var haystack = (todo.title + " " + (todo.description || "")).toLowerCase();
        var hiddenByFilter =
          this.filters.status === "completed" ||
          (this.filters.tag && todo.tags.indexOf(this.filters.tag) === -1) ||
          (this.filters.keyword &&
            haystack.indexOf(this.filters.keyword.toLowerCase()) === -1);

        if (hiddenByFilter) {
          // Never make a just-created item invisible because of a stale filter.
          this.suppressFilterWatch = true;
          this.filters.status = "all";
          this.filters.tag = "";
          this.filters.keyword = "";
          this.$nextTick(function () {
            self.suppressFilterWatch = false;
          });
        }

        this.filters.page = 1;
        this.notify("已加入清单：“" + todo.title + "”");
        await this.refreshAll();
      },

      onComposerCreated: function () {
        this.$nextTick(function () {
          var board = document.querySelector(".board-heading");
          if (board) board.scrollIntoView({ behavior: "smooth", block: "start" });
        });
      },

      toggleTodo: async function (todo) {
        if (this.busyIds[todo.id]) return;
        this.busyIds[todo.id] = true;
        try {
          var updated = await api.setCompleted(todo.id, !todo.completed);
          this.notify(updated.completed ? "完成一件，很好。" : "已放回待办清单。");
          await Promise.all([this.loadTodos({ background: true }), this.refreshMeta()]);
        } catch (error) {
          this.handleActionError(error);
        } finally {
          delete this.busyIds[todo.id];
        }
      },

      completeAll: async function () {
        if (this.bulkBusy || this.stats.active === 0) return;
        this.bulkBusy = true;
        try {
          var result = await api.setAllCompleted(true);
          this.notify("已把 " + result.affected + " 件待办标记为完成。");
          await this.refreshAll();
        } catch (error) {
          this.handleActionError(error);
        } finally {
          this.bulkBusy = false;
        }
      },

      restoreAll: async function () {
        if (this.bulkBusy || this.stats.completed === 0) return;
        this.bulkBusy = true;
        try {
          var result = await api.setAllCompleted(false);
          this.notify("已把 " + result.affected + " 件事项恢复为待办。");
          await this.refreshAll();
        } catch (error) {
          this.handleActionError(error);
        } finally {
          this.bulkBusy = false;
        }
      },

      openEdit: function (todo) {
        this.editingTodo = Object.assign({}, todo, { tags: todo.tags.slice() });
        this.editOpen = true;
      },

      closeEdit: function () {
        if (this.editSaving) return;
        this.editOpen = false;
        this.editingTodo = null;
      },

      saveEdit: async function (payload) {
        if (!this.editingTodo || this.editSaving) return;
        this.editSaving = true;
        try {
          await api.updateTodo(this.editingTodo.id, payload);
          this.editOpen = false;
          this.editingTodo = null;
          this.notify("修改已保存。");
          await this.refreshAll();
        } catch (error) {
          this.handleActionError(error);
        } finally {
          this.editSaving = false;
        }
      },

      requestDelete: function (todo) {
        var self = this;
        this.confirm = {
          open: true,
          title: "删除这件事？",
          message:
            "“" +
            todo.title +
            "”会从清单中消失，但数据库里仍保留这条记录和删除标记。",
          confirmText: "逻辑删除",
          busy: false,
          danger: true,
          action: async function () {
            await api.removeTodo(todo.id);
            self.notify("已逻辑删除，1 条记录从清单移出。");
            await self.refreshAll();
          }
        };
      },

      requestBulkDelete: function (scope) {
        var labels = { completed: "已完成事项", active: "待办事项", all: "全部事项" };
        var counts = {
          completed: this.stats.completed,
          active: this.stats.active,
          all: this.stats.total
        };
        var count = counts[scope] || 0;
        if (!count) return;

        var self = this;
        this.confirm = {
          open: true,
          title: scope === "all" ? "清空整份清单？" : "清空" + labels[scope] + "？",
          message:
            "将逻辑删除 " +
            count +
            " 件" +
            labels[scope] +
            "。它们不会再出现在任何列表和查询中，但物理数据仍会保留。",
          confirmText: scope === "all" ? "全部删除" : "确认删除",
          busy: false,
          danger: true,
          action: async function () {
            var result = await api.removeTodos(scope);
            self.notify("已逻辑删除 " + result.deleted + " 件事项。");
            await self.refreshAll();
          }
        };
      },

      runConfirm: async function () {
        if (this.confirm.busy || !this.confirm.action) return;
        this.confirm.busy = true;
        try {
          await this.confirm.action();
          this.confirm.busy = false;
          this.closeConfirm();
        } catch (error) {
          this.handleActionError(error);
        } finally {
          this.confirm.busy = false;
        }
      },

      closeConfirm: function () {
        if (this.confirm.busy) return;
        this.confirm.open = false;
        this.confirm.action = null;
      },

      selectTag: function (tag) {
        this.filters.tag = this.filters.tag === tag ? "" : tag;
      },

      clearFilters: function () {
        var self = this;
        this.suppressFilterWatch = true;
        this.filters.status = "all";
        this.filters.keyword = "";
        this.filters.tag = "";
        this.filters.page = 1;
        this.$nextTick(function () {
          self.suppressFilterWatch = false;
          self.loadTodos();
        });
      },

      changePage: function (page) {
        this.filters.page = page;
        this.loadTodos();
        this.$nextTick(function () {
          var heading = document.querySelector(".board-heading");
          if (heading) heading.scrollIntoView({ behavior: "smooth", block: "start" });
        });
      },

      notify: function (message, type) {
        var id = ++this.toastSeq;
        this.toasts.push({
          id: id,
          message: message,
          type: type || "success"
        });
        var self = this;
        window.setTimeout(function () {
          self.dismissToast(id);
        }, 3800);
      },

      dismissToast: function (id) {
        this.toasts = this.toasts.filter(function (toast) {
          return toast.id !== id;
        });
      },

      handleActionError: function (error) {
        this.notify(error.message || "操作失败，请重试。", "error");
      }
    }
  });

  window.__VIBE_TODO_APP__ = app.mount("#app");
})();
