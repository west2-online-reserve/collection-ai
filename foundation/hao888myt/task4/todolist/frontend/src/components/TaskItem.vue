<script setup>
import { reactive, ref } from 'vue'

const props = defineProps({
  task: {
    type: Object,
    required: true,
  },
})

const emit = defineEmits(['toggle', 'save', 'remove'])

const editing = ref(false)
const draft = reactive({ title: '', description: '', tagsText: '' })

function parseTags(text) {
  // 支持中英文逗号与空格分隔
  return text
    .split(/[,，\s]+/)
    .map((item) => item.trim())
    .filter((item) => item.length > 0)
}

function startEdit() {
  draft.title = props.task.title
  draft.description = props.task.description
  draft.tagsText = props.task.tags.map((tag) => tag.name).join(' ')
  editing.value = true
}

function cancelEdit() {
  editing.value = false
}

function submitEdit() {
  const title = draft.title.trim()
  if (!title) {
    return
  }
  emit('save', {
    id: props.task.id,
    title,
    description: draft.description.trim(),
    tags: parseTags(draft.tagsText),
  })
  editing.value = false
}

function tagStyle(name) {
  // 由标签名散列出稳定的色相
  let hash = 0
  for (let index = 0; index < name.length; index += 1) {
    hash = (hash * 31 + name.charCodeAt(index)) % 360
  }
  return {
    background: `hsl(${hash} 70% 94%)`,
    color: `hsl(${hash} 55% 34%)`,
    borderColor: `hsl(${hash} 60% 86%)`,
  }
}
</script>

<template>
  <article class="task" :class="{ done: task.status === 'completed' }">
    <button
      class="check"
      type="button"
      :class="{ checked: task.status === 'completed' }"
      :title="task.status === 'completed' ? '标记为待办' : '标记为已完成'"
      @click="emit('toggle', task)"
    >
      <span v-if="task.status === 'completed'">✓</span>
    </button>

    <div v-if="!editing" class="task-body">
      <div class="task-head">
        <h3 class="task-title">{{ task.title }}</h3>
        <span class="task-time">{{ new Date(task.created_at).toLocaleString('zh-CN') }}</span>
      </div>
      <p v-if="task.description" class="task-desc">{{ task.description }}</p>
      <div v-if="task.tags.length" class="tags">
        <span v-for="tag in task.tags" :key="tag.id" class="tag" :style="tagStyle(tag.name)">
          {{ tag.name }}
        </span>
      </div>
      <div class="task-actions">
        <button class="ghost" type="button" @click="startEdit">编辑</button>
        <button class="ghost danger-text" type="button" @click="emit('remove', task)">删除</button>
      </div>
    </div>

    <div v-else class="task-body editing">
      <input v-model="draft.title" class="input" type="text" maxlength="200" />
      <textarea v-model="draft.description" class="input textarea" rows="2" maxlength="2000"></textarea>
      <input v-model="draft.tagsText" class="input" type="text" placeholder="标签，空格分隔" />
      <div class="task-actions">
        <button class="primary small" type="button" @click="submitEdit">保存</button>
        <button class="ghost" type="button" @click="cancelEdit">取消</button>
      </div>
    </div>
  </article>
</template>
