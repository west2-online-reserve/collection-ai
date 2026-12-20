export function localParts(instant) {
  if (!instant) return { date: '', time: '' }
  const local = new Date(instant)
  const pad = value => String(value).padStart(2, '0')
  return {
    date: [String(local.getFullYear()).padStart(4, '0'), pad(local.getMonth() + 1), pad(local.getDate())].join('-'),
    time: [pad(local.getHours()), pad(local.getMinutes())].join(':'),
  }
}

export function scheduleInstant(date, time, existing) {
  if (!date) return null
  const previous = localParts(existing)
  if (previous.date === date && previous.time === time) return existing
  const instant = new Date(date + 'T' + time)
  const input = localParts(instant)
  if (input.date !== date || input.time !== time) {
    throw new Error('所选时间在当前时区无效，请选择其他时间。')
  }
  return instant.toISOString()
}

export function localDayBounds() {
  const start = new Date()
  start.setHours(0, 0, 0, 0)
  const end = new Date(start)
  end.setDate(end.getDate() + 1)
  return { day_start: start.toISOString(), day_end: end.toISOString() }
}

