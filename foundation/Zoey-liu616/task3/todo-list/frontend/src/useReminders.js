import { onMounted, onUnmounted, ref } from 'vue'
import { api } from './api.js'

function notificationPermission() {
  return window.isSecureContext && typeof window.Notification === 'function'
    ? Notification.permission
    : 'unavailable'
}

export function useReminders() {
  const permission = ref(notificationPermission())
  const alerts = ref([])
  let polling = false
  let timer
  let alertId = 0

  function showReminder(reminder) {
    const fallback = () => {
      alerts.value.push({ ...reminder, alertId: ++alertId })
    }
    if (notificationPermission() === 'granted') {
      try {
        const notification = new Notification('待办提醒', { body: reminder.title })
        notification.addEventListener('error', fallback, { once: true })
        return
      } catch {
        // 支持程度随浏览器而异，页面内的提醒仍可用。
      }
    }
    fallback()
  }

  async function poll() {
    if (polling) return
    permission.value = notificationPermission()
    if (document.hidden && permission.value !== 'granted') return
    polling = true
    try {
      const reminders = await api.dueReminders()
      reminders.forEach(showReminder)
    } catch {
      // 服务暂时不可用时，保留已有提示并等待下一次轮询。
    } finally {
      polling = false
    }
  }

  async function enableNotifications() {
    try {
      permission.value = await Notification.requestPermission()
    } catch {
      permission.value = 'unavailable'
    }
  }

  function dismiss(reminder) {
    alerts.value = alerts.value.filter(alert => alert !== reminder)
  }

  onMounted(() => {
    void poll()
    timer = window.setInterval(poll, 5000)
    window.addEventListener('focus', poll)
    document.addEventListener('visibilitychange', poll)
  })

  onUnmounted(() => {
    window.clearInterval(timer)
    window.removeEventListener('focus', poll)
    document.removeEventListener('visibilitychange', poll)
  })

  return { alerts, permission, enableNotifications, dismiss }
}

