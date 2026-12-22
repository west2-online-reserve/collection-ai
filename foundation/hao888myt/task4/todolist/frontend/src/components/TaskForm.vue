<script setup>
import { reactive, ref } from 'vue'

const props = defineProps({
  submitTask: {
    type: Function,
    required: true,
  },
})

const form = reactive({ title: '', description: '', tagsText: '' })
const submitting = ref(false)
const titleInput = ref(null)

function parseTags(text) {
  // 支持中英文逗号与空格分隔
  return text
    .split(/[,，\s]+/)
    .map((item) => item.trim())
    .filter((item) => item.length > 0)
}

function reset() {
  form.title = ''
  form.description = ''
  form.tagsText = ''
}

async function handleSubmit() {
  const title = form.title.trim()
  if (!title) {
    if (titleInput.value) {
      titleInput.value.focus()
    }
    return
  }
  submitting.value = true
  const payload = {
    title,
    description: form.description.trim(),
    tags: parseTags(form.tagsText),
  }
  try {
    const ok = await props.submitTask(payload)
    if (ok) {
      reset()
    }
  } finally {
    submitting.value = false
  }
}

defineExpose({ reset })
</script>

<template>
  <form class="composer-form" @submit.prevent="handleSubmit">
    <input
      ref="titleInput"
      v-model="form.title"
      class="input title-input"
      type="text"
      maxlength="200"
      placeholder="要做什么？例如：整理本周学习笔记"
    />
    <textarea
      v-model="form.description"
      class="input textarea"
      maxlength="2000"
      rows="2"
      placeholder="补充说明（可选）"
    ></textarea>
    <div class="composer-row">
      <input
        v-model="form.tagsText"
        class="input tag-input"
        type="text"
        placeholder="标签，用逗号或空格分隔，如：学习 紧急"
      />
      <button class="primary" type="submit" :disabled="submitting">
        {{ submitting ? '提交中…' : '添加事项' }}
      </button>
    </div>
  </form>
</template>
