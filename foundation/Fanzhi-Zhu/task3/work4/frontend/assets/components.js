/* Vue 3 components. Templates use the runtime compiler included in vue.global.prod.js. */
(function () {
  "use strict";

  var utils = window.TodoUtils;

  var tagEditorMixin = {
    data: function () {
      return { tagDraft: "", tagError: "" };
    },
    methods: {
      addDraftTags: function () {
        var self = this;
        var chunks = String(this.tagDraft || "")
          .split(/[,，]/)
          .map(function (item) {
            return item.trim();
          })
          .filter(Boolean);
        if (!chunks.length) return;
        chunks.forEach(function (chunk) {
          var result = utils.addTagTo(self.tags, chunk);
          self.tags = result.tags;
          if (result.error) self.tagError = result.error;
        });
        this.tagDraft = "";
        if (!this.tagError) {
          window.setTimeout(function () {
            self.tagError = "";
          }, 1800);
        }
      },
      onTagKeydown: function (event) {
        if (event.key === "Enter" || event.key === "," || event.key === "，") {
          event.preventDefault();
          this.addDraftTags();
        } else if (event.key === "Backspace" && !this.tagDraft && this.tags.length) {
          this.tags.pop();
        }
      },
      removeTag: function (index) {
        this.tags.splice(index, 1);
      },
      toggleQuickTag: function (tag) {
        var index = this.tags.findIndex(function (item) {
          return item.toLowerCase() === tag.toLowerCase();
        });
        if (index >= 0) {
          this.tags.splice(index, 1);
          return;
        }
        var result = utils.addTagTo(this.tags, tag);
        this.tags = result.tags;
        if (result.error) this.tagError = result.error;
      }
    }
  };

  var TodoComposer = {
    props: {
      createTodo: { type: Function, required: true },
      suggestions: { type: Array, default: function () { return []; } }
    },
    emits: ["created"],
    mixins: [tagEditorMixin],
    data: function () {
      return {
        title: "",
        description: "",
        tags: [],
        submitting: false,
        error: ""
      };
    },
    computed: {
      quickTags: function () {
        var base = ["学习", "生活", "紧急", "工作"];
        var self = this;
        base.concat(this.suggestions).forEach(function (tag) {
          if (!tag) return;
          var exists = base.some(function (item) {
            return item.toLowerCase() === tag.toLowerCase();
          });
          if (!exists) base.push(tag);
        });
        return base
          .filter(function (tag) {
            return (
              self.suggestions.length === 0 ||
              base.indexOf(tag) < 4 ||
              self.suggestions.indexOf(tag) >= 0
            );
          })
          .slice(0, 7);
      }
    },
    watch: {
      title: function () {
        if (this.error) this.error = "";
      }
    },
    methods: {
      isSelected: function (tag) {
        return this.tags.some(function (item) {
          return item.toLowerCase() === tag.toLowerCase();
        });
      },
      submit: async function () {
        if (this.submitting) return;
        var title = this.title.trim();
        if (!title) {
          this.error = "先给这件事起个名字吧。";
          this.$refs.titleInput && this.$refs.titleInput.focus();
          return;
        }
        this.submitting = true;
        this.error = "";
        try {
          await this.createTodo({
            title: title,
            description: this.description.trim() || null,
            tags: this.tags.slice()
          });
          this.title = "";
          this.description = "";
          this.tags = [];
          this.tagDraft = "";
          this.$emit("created");
          this.$nextTick(function () {
            if (this.$refs.titleInput) this.$refs.titleInput.focus();
          });
        } catch (error) {
          this.error = error.message || "创建失败，请重试。";
        } finally {
          this.submitting = false;
        }
      }
    },
    template: `
      <section class="composer-card">
        <div class="composer-topline">
          <span class="micro-label">NEW MISSION</span>
          <span class="key-hint">Ctrl / ⌘ + Enter</span>
        </div>
        <h2>记下一件事<span class="accent-dot">.</span></h2>
        <form class="composer-form" @submit.prevent="submit">
          <label class="sr-only" for="new-title">待办标题</label>
          <input
            id="new-title"
            ref="titleInput"
            v-model="title"
            class="composer-title"
            type="text"
            maxlength="200"
            placeholder="今天想推进什么？"
            autocomplete="off"
          />

          <label class="sr-only" for="new-description">补充描述</label>
          <textarea
            id="new-description"
            v-model="description"
            class="composer-description"
            maxlength="2000"
            rows="2"
            placeholder="补充一点细节（可选）"
            @keydown.ctrl.enter.prevent="submit"
            @keydown.meta.enter.prevent="submit"
          ></textarea>

          <div class="tag-editor" :class="{ 'has-error': tagError }">
            <span v-for="(tag, index) in tags" :key="tag" class="tag-chip tag-chip--editable" :style="$root.tagStyle(tag)">
              #{{ tag }}
              <button type="button" aria-label="移除标签" @click="removeTag(index)">×</button>
            </span>
            <input
              v-model="tagDraft"
              class="tag-input"
              type="text"
              maxlength="20"
              placeholder="+ 标签"
              aria-label="添加标签"
              @keydown="onTagKeydown"
              @blur="addDraftTags"
            />
          </div>
          <p v-if="tagError" class="inline-hint is-error">{{ tagError }}</p>

          <div class="quick-tags">
            <span class="quick-label">常用</span>
            <button
              v-for="tag in quickTags"
              :key="tag"
              type="button"
              class="quick-tag"
              :class="{ active: isSelected(tag) }"
              @click="toggleQuickTag(tag)"
            >#{{ tag }}</button>
          </div>

          <p v-if="error" class="form-message is-error" role="alert">{{ error }}</p>

          <button type="submit" class="btn btn-primary composer-submit" :disabled="submitting">
            <span>{{ submitting ? '正在加入…' : '加入清单' }}</span>
            <svg v-if="!submitting" viewBox="0 0 24 24" aria-hidden="true">
              <path d="M5 12h13M13 6l6 6-6 6" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"/>
            </svg>
            <span v-else class="spinner spinner--light"></span>
          </button>
        </form>
      </section>
    `
  };

  var FilterBar = {
    props: {
      status: { type: String, default: "all" },
      keyword: { type: String, default: "" },
      tag: { type: String, default: "" },
      tags: { type: Array, default: function () { return []; } },
      stats: { type: Object, default: function () { return { total: 0, active: 0, completed: 0 }; } }
    },
    emits: ["update:status", "update:keyword", "update:tag", "clear"],
    computed: {
      tabs: function () {
        return [
          { value: "all", label: "全部", count: this.stats.total },
          { value: "active", label: "待办", count: this.stats.active },
          { value: "completed", label: "已完成", count: this.stats.completed }
        ];
      },
      hasFilter: function () {
        return this.status !== "all" || Boolean(this.keyword) || Boolean(this.tag);
      }
    },
    methods: {
      pickTag: function (name) {
        this.$emit("update:tag", this.tag === name ? "" : name);
      }
    },
    template: `
      <div class="filter-panel">
        <div class="filter-top">
          <div class="segmented" role="tablist" aria-label="事项状态筛选">
            <button
              v-for="tab in tabs"
              :key="tab.value"
              type="button"
              class="segment"
              :class="{ active: status === tab.value }"
              role="tab"
              :aria-selected="status === tab.value"
              @click="$emit('update:status', tab.value)"
            >
              {{ tab.label }}
              <span class="segment-count">{{ tab.count }}</span>
            </button>
          </div>

          <div class="search-wrap">
            <svg class="search-icon" viewBox="0 0 24 24" aria-hidden="true">
              <circle cx="11" cy="11" r="6.5" fill="none" stroke="currentColor" stroke-width="1.6"/>
              <path d="m16 16 4.2 4.2" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/>
            </svg>
            <input
              class="search-input"
              :value="keyword"
              type="search"
              maxlength="100"
              placeholder="搜索标题或描述…"
              aria-label="搜索事项"
              @input="$emit('update:keyword', $event.target.value)"
            />
            <button
              v-if="keyword"
              type="button"
              class="search-clear"
              aria-label="清空搜索"
              @click="$emit('update:keyword', '')"
            >×</button>
            <kbd v-else class="search-kbd">/</kbd>
          </div>
        </div>

        <div v-if="tags.length || hasFilter" class="filter-bottom">
          <div class="tag-filter-list" v-if="tags.length">
            <button
              type="button"
              class="tag-filter"
              :class="{ active: !tag }"
              @click="$emit('update:tag', '')"
            >全部标签</button>
            <button
              v-for="item in tags"
              :key="item.name"
              type="button"
              class="tag-filter"
              :class="{ active: tag === item.name }"
              @click="pickTag(item.name)"
            >
              #{{ item.name }}<span>{{ item.count }}</span>
            </button>
          </div>
          <button v-if="hasFilter" type="button" class="clear-filters" @click="$emit('clear')">
            清除筛选
            <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M6 6l12 12M18 6 6 18" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/></svg>
          </button>
        </div>
      </div>
    `
  };

  var TodoItem = {
    props: {
      todo: { type: Object, required: true },
      busy: { type: Boolean, default: false }
    },
    emits: ["toggle", "edit", "remove", "tag"],
    computed: {
      dateLabel: function () {
        if (this.todo.completed && this.todo.completed_at) {
          return "完成于 " + utils.formatDate(this.todo.completed_at);
        }
        return "创建于 " + utils.formatDate(this.todo.created_at);
      }
    },
    methods: {
      tagStyle: function (tag) {
        return utils.tagStyle(tag);
      }
    },
    template: `
      <article class="todo-card" :class="{ 'is-completed': todo.completed, 'is-busy': busy }">
        <button
          type="button"
          class="check-button"
          :class="{ checked: todo.completed }"
          :aria-label="todo.completed ? '恢复为待办' : '标记为已完成'"
          :aria-pressed="todo.completed"
          :disabled="busy"
          @click="$emit('toggle', todo)"
        >
          <svg v-if="todo.completed" viewBox="0 0 24 24" aria-hidden="true">
            <path d="m5.5 12.5 4.2 4.2L18.5 7.5" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>
          </svg>
          <span v-else class="check-hover"></span>
        </button>

        <div class="todo-body">
          <div class="todo-heading">
            <button type="button" class="todo-title" @click="$emit('edit', todo)">{{ todo.title }}</button>
            <span v-if="todo.completed" class="done-badge">DONE</span>
          </div>
          <p v-if="todo.description" class="todo-description">{{ todo.description }}</p>
          <div class="todo-meta">
            <div class="todo-tags">
              <button
                v-for="tag in todo.tags"
                :key="tag"
                type="button"
                class="tag-chip"
                :style="tagStyle(tag)"
                :title="'筛选标签 #' + tag"
                @click="$emit('tag', tag)"
              >#{{ tag }}</button>
              <span v-if="!todo.tags.length" class="no-tag">未分类</span>
            </div>
            <span class="meta-separator" aria-hidden="true"></span>
            <time :datetime="todo.created_at">{{ dateLabel }}</time>
          </div>
        </div>

        <div class="todo-actions">
          <button type="button" class="icon-button" title="编辑事项" aria-label="编辑事项" :disabled="busy" @click="$emit('edit', todo)">
            <svg viewBox="0 0 24 24" aria-hidden="true">
              <path d="M4 20h4l10.5-10.5a2.1 2.1 0 0 0-3-3L5 17v3Z" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linejoin="round"/>
              <path d="m14 7 3 3" fill="none" stroke="currentColor" stroke-width="1.6"/>
            </svg>
          </button>
          <button type="button" class="icon-button icon-button--danger" title="删除事项" aria-label="删除事项" :disabled="busy" @click="$emit('remove', todo)">
            <svg viewBox="0 0 24 24" aria-hidden="true">
              <path d="M5 7h14M9 7V4.5h6V7m-8 0 1 13h8l1-13M10 11v5.5M14 11v5.5" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/>
            </svg>
          </button>
        </div>
      </article>
    `
  };

  var TodoEditModal = {
    props: {
      open: { type: Boolean, default: false },
      todo: { type: Object, default: null },
      busy: { type: Boolean, default: false },
      suggestions: { type: Array, default: function () { return []; } }
    },
    emits: ["close", "save"],
    mixins: [tagEditorMixin],
    data: function () {
      return { title: "", description: "", tags: [], error: "" };
    },
    computed: {
      quickTags: function () {
        var all = ["学习", "生活", "紧急", "工作"].concat(this.suggestions);
        var seen = {};
        return all.filter(function (tag) {
          var key = String(tag).toLowerCase();
          if (!tag || seen[key]) return false;
          seen[key] = true;
          return true;
        }).slice(0, 7);
      }
    },
    watch: {
      open: function (value) {
        if (value) this.reset();
      },
      todo: {
        deep: true,
        handler: function () {
          if (this.open) this.reset();
        }
      },
      title: function () {
        if (this.error) this.error = "";
      }
    },
    mounted: function () {
      this._onKey = this.handleKey.bind(this);
      document.addEventListener("keydown", this._onKey);
    },
    beforeUnmount: function () {
      document.removeEventListener("keydown", this._onKey);
    },
    methods: {
      handleKey: function (event) {
        if (!this.open) return;
        if (event.key === "Escape" && !this.busy) this.$emit("close");
        if ((event.ctrlKey || event.metaKey) && event.key === "Enter" && !this.busy) this.save();
      },
      reset: function () {
        if (!this.todo) return;
        this.title = this.todo.title || "";
        this.description = this.todo.description || "";
        this.tags = (this.todo.tags || []).slice();
        this.tagDraft = "";
        this.tagError = "";
        this.error = "";
      },
      isSelected: function (tag) {
        return this.tags.some(function (item) {
          return item.toLowerCase() === tag.toLowerCase();
        });
      },
      save: function () {
        if (this.busy) return;
        var title = this.title.trim();
        if (!title) {
          this.error = "标题不能为空。";
          return;
        }
        this.$emit("save", {
          title: title,
          description: this.description.trim() || null,
          tags: this.tags.slice()
        });
      }
    },
    template: `
      <Teleport to="body">
        <Transition name="modal">
          <div v-if="open" class="modal-backdrop" @click.self="!busy && $emit('close')">
            <section class="modal-card" role="dialog" aria-modal="true" aria-labelledby="edit-modal-title">
              <div class="modal-head">
                <div>
                  <span class="micro-label">REFINE THE MISSION</span>
                  <h2 id="edit-modal-title">编辑这件事</h2>
                </div>
                <button type="button" class="icon-button modal-close" aria-label="关闭" :disabled="busy" @click="$emit('close')">
                  <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M6 6l12 12M18 6 6 18" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/></svg>
                </button>
              </div>

              <form class="modal-form" @submit.prevent="save">
                <label class="field-label" for="edit-title">标题</label>
                <input id="edit-title" v-model="title" class="field-input" type="text" maxlength="200" />

                <label class="field-label" for="edit-description">描述</label>
                <textarea id="edit-description" v-model="description" class="field-input field-textarea" maxlength="2000" rows="4" placeholder="补充背景、下一步或完成标准…"></textarea>

                <span class="field-label">标签</span>
                <div class="tag-editor tag-editor--light" :class="{ 'has-error': tagError }">
                  <span v-for="(tag, index) in tags" :key="tag" class="tag-chip tag-chip--editable" :style="$root.tagStyle(tag)">
                    #{{ tag }}
                    <button type="button" aria-label="移除标签" @click="removeTag(index)">×</button>
                  </span>
                  <input
                    v-model="tagDraft"
                    class="tag-input"
                    type="text"
                    maxlength="20"
                    placeholder="+ 输入后回车"
                    @keydown="onTagKeydown"
                    @blur="addDraftTags"
                  />
                </div>
                <p v-if="tagError" class="inline-hint is-error">{{ tagError }}</p>

                <div class="quick-tags quick-tags--light">
                  <span class="quick-label">快捷</span>
                  <button
                    v-for="tag in quickTags"
                    :key="tag"
                    type="button"
                    class="quick-tag"
                    :class="{ active: isSelected(tag) }"
                    @click="toggleQuickTag(tag)"
                  >#{{ tag }}</button>
                </div>

                <p v-if="error" class="form-message is-error" role="alert">{{ error }}</p>

                <div class="modal-actions">
                  <button type="button" class="btn btn-ghost" :disabled="busy" @click="$emit('close')">取消</button>
                  <button type="submit" class="btn btn-primary" :disabled="busy">
                    <span>{{ busy ? '保存中…' : '保存修改' }}</span>
                    <span v-if="busy" class="spinner spinner--light"></span>
                  </button>
                </div>
              </form>
            </section>
          </div>
        </Transition>
      </Teleport>
    `
  };

  var ConfirmDialog = {
    props: {
      open: { type: Boolean, default: false },
      title: { type: String, default: "确认操作" },
      message: { type: String, default: "" },
      confirmText: { type: String, default: "确认" },
      busy: { type: Boolean, default: false },
      danger: { type: Boolean, default: true }
    },
    emits: ["close", "confirm"],
    mounted: function () {
      this._onKey = this.handleKey.bind(this);
      document.addEventListener("keydown", this._onKey);
    },
    beforeUnmount: function () {
      document.removeEventListener("keydown", this._onKey);
    },
    methods: {
      handleKey: function (event) {
        if (this.open && event.key === "Escape" && !this.busy) this.$emit("close");
      }
    },
    template: `
      <Teleport to="body">
        <Transition name="modal">
          <div v-if="open" class="modal-backdrop" @click.self="!busy && $emit('close')">
            <section class="confirm-card" role="alertdialog" aria-modal="true" aria-labelledby="confirm-title">
              <div class="confirm-icon" :class="{ danger }">
                <svg viewBox="0 0 24 24" aria-hidden="true">
                  <path d="M12 8v5m0 3.2v.1M10.3 4.4 2.8 17.5A2 2 0 0 0 4.5 20h15a2 2 0 0 0 1.7-2.5L13.7 4.4a2 2 0 0 0-3.4 0Z" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/>
                </svg>
              </div>
              <h2 id="confirm-title">{{ title }}</h2>
              <p>{{ message }}</p>
              <div class="modal-actions">
                <button type="button" class="btn btn-ghost" :disabled="busy" @click="$emit('close')">先不删</button>
                <button type="button" class="btn" :class="danger ? 'btn-danger' : 'btn-primary'" :disabled="busy" @click="$emit('confirm')">
                  <span>{{ busy ? '处理中…' : confirmText }}</span>
                  <span v-if="busy" class="spinner spinner--light"></span>
                </button>
              </div>
            </section>
          </div>
        </Transition>
      </Teleport>
    `
  };

  var PaginationBar = {
    props: {
      pagination: { type: Object, required: true }
    },
    emits: ["change"],
    computed: {
      pageItems: function () {
        var total = this.pagination.total_pages;
        var current = this.pagination.page;
        if (total <= 7) {
          return Array.from({ length: total }, function (_, index) {
            return index + 1;
          });
        }
        var pages = { 1: true, 2: true, total: true, [current]: true };
        pages[current - 1] = true;
        pages[current + 1] = true;
        pages[total - 1] = true;
        var sorted = Object.keys(pages)
          .map(Number)
          .filter(function (page) { return page >= 1 && page <= total; })
          .sort(function (a, b) { return a - b; });
        var result = [];
        sorted.forEach(function (page, index) {
          if (index > 0 && page - sorted[index - 1] > 1) result.push("…");
          result.push(page);
        });
        return result;
      }
    },
    methods: {
      go: function (page) {
        if (page < 1 || page > this.pagination.total_pages) return;
        if (page === this.pagination.page) return;
        this.$emit("change", page);
      }
    },
    template: `
      <nav v-if="pagination.total > 0" class="pagination" aria-label="分页">
        <p class="pagination-summary">
          共 <strong>{{ pagination.total }}</strong> 件
          <span>·</span>
          第 {{ pagination.page }} / {{ pagination.total_pages }} 页
        </p>
        <div class="pagination-controls" v-if="pagination.total_pages > 1">
          <button type="button" class="page-arrow" :disabled="!pagination.has_prev" aria-label="上一页" @click="go(pagination.page - 1)">
            <svg viewBox="0 0 24 24" aria-hidden="true"><path d="m14.5 6-6 6 6 6" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/></svg>
          </button>
          <template v-for="(item, index) in pageItems" :key="index">
            <span v-if="item === '…'" class="page-ellipsis">…</span>
            <button
              v-else
              type="button"
              class="page-number"
              :class="{ active: item === pagination.page }"
              :aria-current="item === pagination.page ? 'page' : undefined"
              @click="go(item)"
            >{{ item }}</button>
          </template>
          <button type="button" class="page-arrow" :disabled="!pagination.has_next" aria-label="下一页" @click="go(pagination.page + 1)">
            <svg viewBox="0 0 24 24" aria-hidden="true"><path d="m9.5 6 6 6-6 6" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/></svg>
          </button>
        </div>
      </nav>
    `
  };

  var BulkPanel = {
    props: {
      stats: { type: Object, required: true },
      busy: { type: Boolean, default: false }
    },
    emits: ["complete-all", "restore-all", "delete-scope"],
    template: `
      <section class="bulk-card">
        <div class="bulk-head">
          <span class="micro-label">BULK OPS</span>
          <span class="bulk-note">逻辑删除</span>
        </div>
        <h3>批量整理</h3>
        <div class="bulk-row">
          <button type="button" class="bulk-button" :disabled="busy || stats.active === 0" @click="$emit('complete-all')">
            <svg viewBox="0 0 24 24" aria-hidden="true"><path d="m5 12 4.5 4.5L19 7" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/></svg>
            全部完成
            <span>{{ stats.active }}</span>
          </button>
          <button type="button" class="bulk-button" :disabled="busy || stats.completed === 0" @click="$emit('restore-all')">
            <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 10a8 8 0 1 1 2.3 6.7M4 5v5h5" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"/></svg>
            全部恢复
            <span>{{ stats.completed }}</span>
          </button>
        </div>
        <div class="bulk-divider"></div>
        <p class="bulk-label">清空范围</p>
        <div class="bulk-links">
          <button type="button" :disabled="busy || stats.completed === 0" @click="$emit('delete-scope', 'completed')">已完成 <span>{{ stats.completed }}</span></button>
          <button type="button" :disabled="busy || stats.active === 0" @click="$emit('delete-scope', 'active')">待办 <span>{{ stats.active }}</span></button>
          <button type="button" class="danger-link" :disabled="busy || stats.total === 0" @click="$emit('delete-scope', 'all')">全部 <span>{{ stats.total }}</span></button>
        </div>
        <p class="bulk-footnote">删除只是打上标记，不会从数据表移除。</p>
      </section>
    `
  };

  var EmptyState = {
    props: {
      status: { type: String, default: "all" },
      keyword: { type: String, default: "" },
      tag: { type: String, default: "" }
    },
    emits: ["clear"],
    computed: {
      title: function () {
        if (this.keyword) return "没有找到「" + this.keyword + "」";
        if (this.tag) return "「" + this.tag + "」下暂时没有事项";
        if (this.status === "completed") return "还没有完成的事项";
        if (this.status === "active") return "待办已经清空";
        return "清单还是空的";
      },
      description: function () {
        if (this.keyword || this.tag) return "换个关键字或标签试试，也可能它被逻辑删除后藏起来了。";
        if (this.status === "completed") return "完成第一件小事之后，它会出现在这里。";
        if (this.status === "active") return "去泡杯茶，或者给明天加一件小事。";
        return "从左边写下第一件事。不必宏大，只要具体。";
      },
      showClear: function () {
        return Boolean(this.keyword || this.tag || this.status !== "all");
      }
    },
    template: `
      <div class="empty-state">
        <div class="empty-art" aria-hidden="true">
          <span class="orbit orbit-one"></span>
          <span class="orbit orbit-two"></span>
          <div class="empty-sheet">
            <span></span><span></span><span></span>
            <svg viewBox="0 0 24 24"><path d="m5 12 4.5 4.5L19 7" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/></svg>
          </div>
        </div>
        <h3>{{ title }}</h3>
        <p>{{ description }}</p>
        <button v-if="showClear" type="button" class="btn btn-ghost" @click="$emit('clear')">清除筛选，看看全部</button>
      </div>
    `
  };

  var LoadingSkeleton = {
    template: `
      <div class="skeleton-list" aria-hidden="true">
        <div v-for="index in 3" :key="index" class="skeleton-card">
          <span class="skeleton-circle"></span>
          <div class="skeleton-lines">
            <span class="skeleton-line w-60"></span>
            <span class="skeleton-line w-90"></span>
            <span class="skeleton-line w-35"></span>
          </div>
        </div>
      </div>
    `
  };

  var ToastStack = {
    props: {
      toasts: { type: Array, default: function () { return []; } }
    },
    emits: ["dismiss"],
    template: `
      <Teleport to="body">
        <div class="toast-stack" aria-live="polite">
          <TransitionGroup name="toast">
            <div v-for="toast in toasts" :key="toast.id" class="toast" :class="'toast--' + toast.type">
              <span class="toast-icon">
                <svg v-if="toast.type === 'error'" viewBox="0 0 24 24" aria-hidden="true"><path d="M12 8v5m0 3.2v.1M10.3 4.4 2.8 17.5A2 2 0 0 0 4.5 20h15a2 2 0 0 0 1.7-2.5L13.7 4.4a2 2 0 0 0-3.4 0Z" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></svg>
                <svg v-else viewBox="0 0 24 24" aria-hidden="true"><path d="m5 12 4.5 4.5L19 7" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg>
              </span>
              <span class="toast-message">{{ toast.message }}</span>
              <button type="button" aria-label="关闭提示" @click="$emit('dismiss', toast.id)">×</button>
            </div>
          </TransitionGroup>
        </div>
      </Teleport>
    `
  };

  window.VibeComponents = {
    TodoComposer: TodoComposer,
    FilterBar: FilterBar,
    TodoItem: TodoItem,
    TodoEditModal: TodoEditModal,
    ConfirmDialog: ConfirmDialog,
    PaginationBar: PaginationBar,
    BulkPanel: BulkPanel,
    EmptyState: EmptyState,
    LoadingSkeleton: LoadingSkeleton,
    ToastStack: ToastStack
  };
})();
