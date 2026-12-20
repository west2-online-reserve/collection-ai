<script setup>
import { computed, ref, useId, watch } from 'vue'

const props = defineProps({ suggestions: { type: Array, default: () => [] } })
const tags = defineModel({ type: Array, required: true })
const custom = ref('')
const error = ref('')
const listId = useId()
const presets = ['学习', '工作', '生活']
const choices = computed(() => [...new Set([...presets, ...tags.value])])
const suggestions = computed(() => props.suggestions.filter(tag => !choices.value.includes(tag)))

function toggle(tag) {
  error.value = ''
  tags.value = tags.value.includes(tag)
    ? tags.value.filter(value => value !== tag)
    : [...tags.value, tag]
}

function commit() {
  const tag = custom.value.trim()
  error.value = ''
  if (tag && !tags.value.includes(tag)) {
    if (Array.from(tag).length > 30) {
      error.value = '单个标签最多 30 个字符。'
      return false
    }
    if (tags.value.length >= 10) {
      error.value = '每项最多 10 个标签。'
      return false
    }
    tags.value = [...tags.value, tag]
  }
  custom.value = ''
  return true
}

function onEnter(event) {
  if (event.isComposing) return
  event.preventDefault()
  commit()
}

watch(custom, () => { error.value = '' })
defineExpose({ commit })
</script>

<template>
  <fieldset class="tag-picker">
    <legend>分类标签</legend>
    <div class="tag-options">
      <button v-for="tag in choices" :key="tag" type="button" class="tag-option"
        :aria-pressed="tags.includes(tag)" :disabled="tags.length >= 10 && !tags.includes(tag)"
        @click="toggle(tag)">{{ tag }}</button>
    </div>
    <div class="inline">
      <input v-model="custom" :list="listId" aria-label="自定义标签" placeholder="自定义标签" @keydown.enter="onEnter">
      <datalist :id="listId">
        <option v-for="tag in suggestions" :key="tag" :value="tag"></option>
      </datalist>
      <button type="button" :disabled="!custom.trim()" @click="commit">添加</button>
    </div>
    <p v-if="error" class="tag-error" role="alert">{{ error }}</p>
  </fieldset>
</template>

