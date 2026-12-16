import { onBeforeUnmount, onMounted, ref } from 'vue';

/**
 * 每 intervalMs 刷新一次的「当前时间」，用于顶部中文日期、hero 问候语。
 * 组件卸载时自动清理定时器。
 */
export function useClock(intervalMs = 30000) {
  const now = ref(new Date());
  let timer = null;

  onMounted(() => {
    timer = setInterval(() => {
      now.value = new Date();
    }, intervalMs);
  });

  onBeforeUnmount(() => {
    if (timer) clearInterval(timer);
    timer = null;
  });

  return now;
}
