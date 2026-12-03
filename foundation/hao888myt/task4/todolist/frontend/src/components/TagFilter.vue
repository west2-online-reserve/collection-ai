<script setup>
import { computed } from 'vue'

const props = defineProps({
  tags: {
    type: Array,
    default: () => [],
  },
  activeId: {
    type: Number,
    default: null,
  },
})

const visibleTags = computed(() => props.tags.filter((tag) => tag.task_count > 0))

const emit = defineEmits(['select'])
</script>

<template>
  <div class="tag-filter">
    <span class="filter-label">标签</span>
    <button
      type="button"
      class="chip"
      :class="{ active: activeId === null }"
      @click="emit('select', null)"
    >
      全部
    </button>
    <button
      v-for="tag in visibleTags"
      :key="tag.id"
      type="button"
      class="chip"
      :class="{ active: activeId === tag.id }"
      @click="emit('select', tag)"
    >
      {{ tag.name }}
      <span class="chip-count">{{ tag.task_count }}</span>
    </button>
    <span v-if="!visibleTags.length" class="filter-empty">还没有标签</span>
  </div>
</template>
