import { nextTick, onMounted, watch } from 'vue'

/**
 * 让原生 <dialog> 的 showModal/close 跟随一个响应式开关。
 * 原生模态框负责焦点约束、Esc 事件和置于页面最上层。
 */
export function useModalDialog(open, dialogEl) {
  function sync(shouldOpen) {
    const dialog = dialogEl.value
    if (!dialog) return
    if (shouldOpen) {
      if (!dialog.open) dialog.showModal()
    } else if (dialog.open) {
      dialog.close()
    }
  }

  watch(
    open,
    (value) => {
      nextTick(() => sync(value))
    },
    { flush: 'post' },
  )

  onMounted(() => {
    if (open.value) sync(true)
  })

  return { sync }
}
