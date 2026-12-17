<script setup>
import { ref } from 'vue'
import { tagColor } from '../tags.js'
import TagInput from './TagInput.vue'

const props = defineProps({
  todo: { type: Object, required: true },
  suggestions: { type: Array, default: () => [] },
})
const emit = defineEmits(['toggle', 'remove', 'save', 'save-tags', 'pick-tag'])

// 编辑模式：none / text（改标题描述）/ tags（改标签）
const mode = ref('none')
const draftTitle = ref('')
const draftDesc = ref('')
const draftTags = ref([])

function startEdit() {
  draftTitle.value = props.todo.title
  draftDesc.value = props.todo.description
  mode.value = 'text'
}

function startTags() {
  draftTags.value = [...props.todo.tags]
  mode.value = 'tags'
}

function saveText() {
  const title = draftTitle.value.trim()
  if (!title) return
  emit('save', props.todo.id, { title, description: draftDesc.value.trim() })
  mode.value = 'none'
}

function saveTags() {
  emit('save-tags', props.todo.id, draftTags.value)
  mode.value = 'none'
}

function formatTime(value) {
  const d = new Date(value)
  const pad = (n) => String(n).padStart(2, '0')
  return `${d.getMonth() + 1}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}`
}
</script>

<template>
  <li class="todo-item" :class="{ done: todo.is_completed }">
    <label class="check" :title="todo.is_completed ? '设为待办' : '设为已完成'">
      <input type="checkbox" :checked="todo.is_completed" @change="emit('toggle', todo)" />
      <span class="check-box" aria-hidden="true"></span>
    </label>

    <div class="todo-body">
      <template v-if="mode === 'text'">
        <input v-model="draftTitle" class="edit-title" maxlength="200" aria-label="编辑标题" @keydown.enter="saveText" />
        <textarea v-model="draftDesc" rows="2" maxlength="2000" placeholder="描述（可选）" aria-label="编辑描述" />
        <div class="edit-actions">
          <button class="btn btn-small btn-primary" :disabled="!draftTitle.trim()" @click="saveText">保存</button>
          <button class="btn btn-small" @click="mode = 'none'">取消</button>
        </div>
      </template>

      <template v-else>
        <div class="todo-title">{{ todo.title }}</div>
        <p v-if="todo.description" class="todo-desc">{{ todo.description }}</p>
      </template>

      <template v-if="mode === 'tags'">
        <TagInput v-model="draftTags" :suggestions="suggestions" />
        <div class="edit-actions">
          <button class="btn btn-small btn-primary" @click="saveTags">保存标签</button>
          <button class="btn btn-small" @click="mode = 'none'">取消</button>
        </div>
      </template>

      <div v-else-if="mode === 'none'" class="todo-meta">
        <button
          v-for="tag in todo.tags"
          :key="tag"
          class="tag"
          :class="`tag-${tagColor(tag)}`"
          :title="`筛选「${tag}」`"
          @click="emit('pick-tag', tag)"
        >
          {{ tag }}
        </button>
        <span class="time">#{{ todo.id }} · 创建于 {{ formatTime(todo.created_at) }}</span>
        <span v-if="todo.completed_at" class="time">· 完成于 {{ formatTime(todo.completed_at) }}</span>
      </div>
    </div>

    <div v-if="mode === 'none'" class="todo-actions">
      <button class="icon-btn" title="编辑标签" aria-label="编辑标签" @click="startTags">🏷</button>
      <button class="icon-btn" title="编辑" aria-label="编辑" @click="startEdit">✎</button>
      <button class="icon-btn danger" title="删除" aria-label="删除" @click="emit('remove', todo)">✕</button>
    </div>
  </li>
</template>
