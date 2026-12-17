<script setup>
import { ref } from 'vue'
import TagInput from './TagInput.vue'

defineProps({ suggestions: { type: Array, default: () => [] } })
// submit 事件把数据交给父组件，父组件请求成功后调用 done() 清空表单
const emit = defineEmits(['submit'])

const title = ref('')
const description = ref('')
const tags = ref([])
const expanded = ref(false)
const submitting = ref(false)

function reset() {
  title.value = ''
  description.value = ''
  tags.value = []
  expanded.value = false
}

function submit() {
  if (!title.value.trim() || submitting.value) return
  submitting.value = true
  emit(
    'submit',
    { title: title.value.trim(), description: description.value.trim(), tags: tags.value },
    (success) => {
      submitting.value = false
      if (success) reset()
    },
  )
}
</script>

<template>
  <form class="todo-form card" @submit.prevent="submit">
    <div class="form-row">
      <input
        v-model="title"
        class="title-input"
        maxlength="200"
        placeholder="添加一条待办事项…"
        aria-label="待办标题"
        @focus="expanded = true"
      />
      <button class="btn btn-primary" type="submit" :disabled="!title.trim() || submitting">添加</button>
    </div>
    <div v-show="expanded" class="form-extra">
      <textarea v-model="description" maxlength="2000" rows="2" placeholder="补充描述（可选）" aria-label="描述" />
      <TagInput v-model="tags" :suggestions="suggestions" />
    </div>
  </form>
</template>
