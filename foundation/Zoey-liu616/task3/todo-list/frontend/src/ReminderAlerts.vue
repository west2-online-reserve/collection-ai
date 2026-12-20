<script setup>
defineProps({ alerts: { type: Array, required: true } })
defineEmits(['dismiss'])
</script>

<template>
  <div role="log" aria-label="待办提醒">
    <div v-for="alert in alerts" :key="alert.alertId" class="reminder-alert">
      <p><strong>待办提醒</strong><span>{{ alert.title }}</span></p>
      <button type="button" class="quiet" @click="$emit('dismiss', alert)">知道了</button>
    </div>
  </div>
</template>

