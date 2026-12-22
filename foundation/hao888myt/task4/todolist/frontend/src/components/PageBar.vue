<script setup>
defineProps({
  page: {
    type: Number,
    default: 1,
  },
  totalPages: {
    type: Number,
    default: 0,
  },
  total: {
    type: Number,
    default: 0,
  },
})

const emit = defineEmits(['change'])
</script>

<template>
  <div v-if="totalPages > 1" class="pager">
    <button class="ghost" type="button" :disabled="page <= 1" @click="emit('change', page - 1)">
      上一页
    </button>
    <span class="pager-info">第 {{ page }} / {{ totalPages }} 页 · 共 {{ total }} 条</span>
    <button
      class="ghost"
      type="button"
      :disabled="page >= totalPages"
      @click="emit('change', page + 1)"
    >
      下一页
    </button>
  </div>
</template>
