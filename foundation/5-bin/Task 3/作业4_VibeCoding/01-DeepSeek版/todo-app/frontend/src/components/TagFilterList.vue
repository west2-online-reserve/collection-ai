<script setup>
import { tagCssVars } from '../utils/tagTheme.js';

const props = defineProps({
  tags: { type: Array, default: () => [] },
  activeTag: { type: String, default: null },
  statsReady: { type: Boolean, default: false },
});

const emit = defineEmits(['toggle']);
</script>

<template>
  <section class="side-card tags-card" aria-labelledby="tags-heading">
    <header class="side-head">
      <div>
        <p class="side-kicker">TAGS</p>
        <h2 id="tags-heading" class="side-title">标签</h2>
      </div>
      <span v-if="tags.length" class="side-meta">{{ tags.length }} 个标签</span>
    </header>

    <div v-if="tags.length" class="tag-filter-list" role="group" aria-label="按标签筛选事项">
      <button
        v-for="item in tags"
        :key="item.tag"
        type="button"
        class="tag-filter"
        :class="{ 'is-active': activeTag === item.tag }"
        :style="tagCssVars(item.tag)"
        :data-testid="`tag-filter-${item.tag}`"
        :data-tag="item.tag"
        :aria-pressed="activeTag === item.tag"
        :title="activeTag === item.tag ? `取消筛选标签「${item.tag}」` : `只看标签「${item.tag}」`"
        @click="emit('toggle', item.tag)"
      >
        <span class="tag-filter__dot" aria-hidden="true"></span>
        <span class="tag-filter__name">{{ item.tag }}</span>
        <span class="tag-filter__count">{{ item.count }}</span>
      </button>
    </div>
    <p v-else class="side-empty">
      还没有带标签的事项。给待办贴个标签，这里就会亮起来。
    </p>
  </section>
</template>

<style scoped>
.tag-filter-list {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  margin-top: 13px;
}

.tag-filter {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  min-height: 34px;
  max-width: 100%;
  padding: 5px 8px 5px 10px;
  border-radius: 999px;
  border: 1px solid var(--line);
  background: rgba(255, 253, 248, 0.65);
  color: var(--ink-soft);
  font-size: 12.5px;
  font-weight: 500;
  line-height: 1.2;
  transition:
    background-color 0.18s ease,
    border-color 0.18s ease,
    color 0.18s ease,
    transform 0.18s ease,
    box-shadow 0.18s ease;
}

.tag-filter__dot {
  width: 7px;
  height: 7px;
  flex: none;
  border-radius: 50%;
  background: var(--tag-dot, #cfc3ab);
  transition: box-shadow 0.18s ease;
}

.tag-filter__name {
  min-width: 0;
  overflow-wrap: anywhere;
}

.tag-filter__count {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  min-width: 21px;
  height: 19px;
  padding: 0 6px;
  border-radius: 999px;
  background: rgba(30, 43, 36, 0.055);
  color: var(--ink-mute);
  font-family: var(--font-latin);
  font-size: 11.5px;
  font-weight: 600;
  font-variant-numeric: tabular-nums;
  transition: background-color 0.18s ease, color 0.18s ease;
}

.tag-filter:hover {
  border-color: var(--tag-border, var(--line-strong));
  background: var(--tag-bg, #fffdf8);
  color: var(--tag-ink, var(--ink));
  transform: translateY(-1px);
}

.tag-filter:hover .tag-filter__count {
  background: rgba(255, 253, 248, 0.55);
  color: var(--tag-ink, var(--ink-soft));
}

.tag-filter.is-active {
  background: var(--tag-bg, #eef2e7);
  border-color: var(--tag-dot, var(--forest));
  color: var(--tag-ink, var(--ink));
  font-weight: 700;
  box-shadow:
    0 0 0 1px var(--tag-dot, var(--forest)) inset,
    0 10px 18px -14px rgba(58, 44, 22, 0.5);
}

.tag-filter.is-active .tag-filter__dot {
  box-shadow: 0 0 0 2px rgba(255, 253, 248, 0.7);
}

.tag-filter.is-active .tag-filter__count {
  background: rgba(255, 253, 248, 0.66);
  color: var(--tag-ink, var(--ink));
}

.side-empty {
  margin: 12px 0 0;
  font-size: 12px;
  line-height: 1.8;
  color: var(--ink-mute);
  letter-spacing: 0.02em;
}
</style>
