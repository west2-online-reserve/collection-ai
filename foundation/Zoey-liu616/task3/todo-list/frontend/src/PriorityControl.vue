<script setup>
import { useId } from 'vue'

defineProps({ editable: Boolean })
const priority = defineModel({ type: Number, required: true })
const inputId = useId()
const levels = ['不重要', '较低', '一般', '重要', '非常重要']
</script>

<template>
  <div class="priority" :class="'level-' + priority">
    <template v-if="editable">
      <div class="priority-heading">
        <label :for="inputId">重要程度</label>
        <span class="priority-value">{{ levels[priority - 1] }}</span>
      </div>
      <input :id="inputId" v-model.number="priority" type="range" min="1" max="5" step="1"
        :aria-valuetext="levels[priority - 1]">
    </template>
    <div v-else class="priority-indicator">
      <span class="priority-segments" role="meter" aria-label="重要程度" aria-valuemin="1" aria-valuemax="5"
        :aria-valuenow="priority" :aria-valuetext="levels[priority - 1]">
        <span v-for="step in 5" :key="step" :class="{ filled: step <= priority }"></span>
      </span>
      <span class="priority-value" aria-hidden="true">{{ levels[priority - 1] }}</span>
    </div>
  </div>
</template>

