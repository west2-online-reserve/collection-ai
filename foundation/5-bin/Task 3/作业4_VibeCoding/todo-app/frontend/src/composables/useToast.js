import { getCurrentScope, onScopeDispose, ref } from 'vue';

/**
 * 单例式 toast 状态：同一时刻只保留一条提示，新提示会替换旧提示并重置计时器。
 * 这样 `[data-testid="toast"]` 在 DOM 中始终唯一，既方便屏幕阅读器，也方便 E2E 定位。
 *
 * @param {{ successMs?: number, errorMs?: number }} [options]
 */
export function useToast({ successMs = 4200, errorMs = 6000 } = {}) {
  const toast = ref(null);
  let timer = null;
  let seq = 0;

  function clearTimer() {
    if (timer) {
      clearTimeout(timer);
      timer = null;
    }
  }

  function dismiss() {
    clearTimer();
    toast.value = null;
  }

  /**
   * @param {'success'|'error'|'info'} type
   * @param {string} message
   * @param {number} [duration]
   */
  function show(type, message, duration) {
    clearTimer();
    const text =
      String(message ?? '').trim() || (type === 'error' ? '操作失败，请稍后重试' : '操作成功');
    seq += 1;
    const current = { id: seq, type, message: text };
    toast.value = current;
    const ms = duration ?? (type === 'error' ? errorMs : successMs);
    timer = setTimeout(() => {
      if (toast.value && toast.value.id === current.id) toast.value = null;
      timer = null;
    }, ms);
  }

  const success = (message, duration) => show('success', message, duration);
  const error = (message, duration) => show('error', message, duration);

  if (getCurrentScope()) {
    onScopeDispose(clearTimer);
  }

  return { toast, success, error, dismiss };
}
