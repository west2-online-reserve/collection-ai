<script setup>
defineProps({ message: { type: String, required: true } })
const emit = defineEmits(['confirm', 'cancel'])
</script>

<template>
  <div class="overlay" @click.self="emit('cancel')" @keydown.esc="emit('cancel')">
    <div class="dialog card" role="alertdialog" aria-modal="true">
      <p>{{ message }}</p>
      <div class="dialog-actions">
        <button class="btn" @click="emit('cancel')">取消</button>
        <button class="btn btn-danger" autofocus @click="emit('confirm')">确定</button>
      </div>
    </div>
  </div>
</template>
