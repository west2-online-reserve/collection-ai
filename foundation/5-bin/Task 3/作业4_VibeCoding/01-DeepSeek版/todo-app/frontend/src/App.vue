<script setup>
import { onBeforeUnmount, onMounted, reactive } from 'vue';
import { useTodoApp } from './composables/useTodoApp.js';
import AppHeader from './components/AppHeader.vue';
import HeroSection from './components/HeroSection.vue';
import StatusNav from './components/StatusNav.vue';
import TagFilterList from './components/TagFilterList.vue';
import BulkActions from './components/BulkActions.vue';
import LocalNotice from './components/LocalNotice.vue';
import ListPanel from './components/ListPanel.vue';
import TagDialog from './components/TagDialog.vue';
import ConfirmDialog from './components/ConfirmDialog.vue';
import ToastHost from './components/ToastHost.vue';

/**
 * 应用外壳：把 useTodoApp() 的状态与动作通过 props / events 分发给各展示组件。
 * 用 reactive 包裹，模板里可以直接 `app.items`、`app.totalPages` 等访问解包后的值。
 */
const app = reactive(useTodoApp());

onMounted(() => {
  app.start();
});

onBeforeUnmount(() => {
  app.stop();
});

/** 空态 CTA：滚回 hero 并聚焦标题输入框。 */
function focusAddInput() {
  const el = document.querySelector('[data-testid="add-title"]');
  if (!el) return;
  const reduceMotion = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
  el.scrollIntoView({ behavior: reduceMotion ? 'auto' : 'smooth', block: 'center' });
  el.focus({ preventScroll: true });
}
</script>

<template>
  <div id="top" class="page">
    <a class="skip-link" href="#list-panel">跳到清单</a>
    <div class="shell">
      <AppHeader />

      <HeroSection
        :stats="app.stats"
        :stats-loading="app.statsLoading"
        :stats-ready="app.statsReady"
        :progress="app.progressPercent"
        :submit-add="app.addTodo"
      />

      <main class="layout" aria-label="拾光清单主体">
        <StatusNav
          :status="app.statusFilter"
          :stats="app.stats"
          :stats-ready="app.statsReady"
          :stats-loading="app.statsLoading"
          :stats-error="app.statsError"
          @change="app.setStatusFilter"
          @retry-stats="app.loadStats"
        />

        <TagFilterList
          :tags="app.sidebarTags"
          :active-tag="app.tagFilter"
          :stats-ready="app.statsReady"
          @toggle="app.toggleTagFilter"
        />

        <BulkActions
          :stats="app.stats"
          :stats-ready="app.statsReady"
          :busy="app.bulkBusy"
          @complete="app.bulkSetStatus('done')"
          @pending="app.bulkSetStatus('pending')"
          @delete-done="app.openBulkDeleteDone"
          @delete-all="app.openBulkDeleteAll"
        />

        <LocalNotice />

        <ListPanel
          :items="app.items"
          :total="app.total"
          :page="app.page"
          :page-size="app.pageSize"
          :total-pages="app.totalPages"
          :loading="app.listLoading"
          :error="app.listError"
          :error-kind="app.listErrorKind"
          :filters-active="app.filtersActive"
          :status="app.statusFilter"
          :tag="app.tagFilter"
          :keyword="app.appliedKeyword"
          :search-input="app.searchInput"
          :search-pending="app.searchPending"
          :item-busy="app.itemBusy"
          :filtered-empty="app.filteredEmpty"
          :initial-empty="app.initialEmpty"
          @update:search-input="app.handleSearchInput"
          @search-enter="app.applyKeyword"
          @search-clear="app.clearSearch"
          @set-status="app.setStatusFilter"
          @remove-tag="app.removeTagFilter"
          @remove-keyword="app.removeKeywordFilter"
          @clear-filters="app.clearFilters"
          @retry="app.retryLoad"
          @page="app.goToPage"
          @page-size="app.setPageSize"
          @toggle="app.toggleTodo"
          @edit-tag="app.openTagDialog"
          @delete="app.openDeleteTodo"
          @focus-add="focusAddInput"
        />
      </main>

      <footer class="site-footer">
        <p class="site-footer__motto">
          <span class="site-footer__brand">拾光清单</span>
          <span class="site-footer__dot" aria-hidden="true"></span>
          把今天想做的事，一件件拾起
        </p>
        <p class="site-footer__meta">数据仅存本机 · Vue 3 + Vite · FastAPI</p>
      </footer>
    </div>

    <TagDialog
      :open="!!app.tagTarget"
      :todo="app.tagTarget"
      :saving="app.tagSaving"
      :error="app.tagError"
      @save="app.submitTag"
      @clear="app.clearTargetTag"
      @close="app.closeTagDialog"
      @dirty="app.touchTagDialog"
    />

    <ConfirmDialog
      :open="app.confirm.open"
      :title="app.confirm.title"
      :subject="app.confirm.subject"
      :message="app.confirm.message"
      :count="app.confirm.count"
      :count-unit="app.confirm.countUnit"
      :confirm-label="app.confirm.confirmLabel"
      :tone="app.confirm.tone"
      :icon="app.confirm.icon"
      :loading="app.confirm.loading"
      :error="app.confirm.error"
      @accept="app.acceptConfirm"
      @cancel="app.closeConfirm"
    />

    <ToastHost :toast="app.toast" @dismiss="app.dismissToast" />
  </div>
</template>
