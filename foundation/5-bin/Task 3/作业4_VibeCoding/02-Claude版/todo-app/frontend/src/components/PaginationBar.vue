<script setup>
const props = defineProps({
  page: { type: Number, required: true },
  pages: { type: Number, required: true },
  total: { type: Number, required: true },
  size: { type: Number, required: true },
})
const emit = defineEmits(['update:page', 'update:size'])

function go(target) {
  if (target >= 1 && target <= props.pages && target !== props.page) emit('update:page', target)
}
</script>

<template>
  <nav class="pagination" aria-label="分页">
    <span class="muted">共 {{ total }} 条</span>
    <div class="pager">
      <button class="btn btn-small" :disabled="page <= 1" @click="go(page - 1)">上一页</button>
      <span>{{ pages ? page : 0 }} / {{ pages }}</span>
      <button class="btn btn-small" :disabled="page >= pages" @click="go(page + 1)">下一页</button>
    </div>
    <label class="muted">
      每页
      <select :value="size" @change="emit('update:size', Number($event.target.value))">
        <option v-for="n in [5, 10, 20, 50]" :key="n" :value="n">{{ n }}</option>
      </select>
      条
    </label>
  </nav>
</template>
