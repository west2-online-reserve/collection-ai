<script setup>
import { computed, ref } from 'vue'
import { PRESET_TAGS, tagColor } from '../tags.js'

// v-model：已选标签数组
const model = defineModel({ type: Array, default: () => [] })
const props = defineProps({ suggestions: { type: Array, default: () => [] } })

const MAX_TAGS = 10
const MAX_LEN = 30
const draft = ref('')

// 预设标签 + 已有标签 + 已选中的自定义标签，去重后作为候选
const options = computed(() => [...new Set([...PRESET_TAGS, ...props.suggestions, ...model.value])])

function toggle(name) {
  if (model.value.includes(name)) model.value = model.value.filter((t) => t !== name)
  else if (model.value.length < MAX_TAGS) model.value = [...model.value, name]
}

function addDraft() {
  const name = draft.value.trim().slice(0, MAX_LEN)
  if (name && !model.value.includes(name) && model.value.length < MAX_TAGS) model.value = [...model.value, name]
  draft.value = ''
}
</script>

<template>
  <div class="tag-input">
    <button
      v-for="name in options"
      :key="name"
      type="button"
      class="tag tag-toggle"
      :class="[`tag-${tagColor(name)}`, { selected: model.includes(name) }]"
      :aria-pressed="model.includes(name)"
      @click="toggle(name)"
    >
      {{ name }}
    </button>
    <input
      v-model="draft"
      class="tag-draft"
      :maxlength="MAX_LEN"
      placeholder="+ 自定义标签，回车添加"
      @keydown.enter.prevent="addDraft"
      @blur="addDraft"
    />
  </div>
</template>
