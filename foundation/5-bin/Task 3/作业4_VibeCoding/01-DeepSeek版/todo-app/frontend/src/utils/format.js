/** 日期 / 问候语等纯函数格式化工具（全部以浏览器本地时区展示）。 */

const WEEKDAYS = ['星期日', '星期一', '星期二', '星期三', '星期四', '星期五', '星期六'];

const pad2 = (n) => String(n).padStart(2, '0');

/** 例：2026年12月16日 · 星期三 */
export function formatFullDate(date = new Date()) {
  return `${date.getFullYear()}年${date.getMonth() + 1}月${date.getDate()}日 · ${WEEKDAYS[date.getDay()]}`;
}

/** 例：12月16日 · 星期三 */
export function formatShortDate(date = new Date()) {
  return `${date.getMonth() + 1}月${date.getDate()}日 · ${WEEKDAYS[date.getDay()]}`;
}

/** 用于 <time datetime="..."> 的本地日期：YYYY-MM-DD */
export function isoLocalDate(date = new Date()) {
  return `${date.getFullYear()}-${pad2(date.getMonth() + 1)}-${pad2(date.getDate())}`;
}

/** 按本地时间给出问候语（hero 今日文案）。 */
export function greetingFor(date = new Date()) {
  const hour = date.getHours();
  if (hour < 5) return '夜深了';
  if (hour < 9) return '早上好';
  if (hour < 12) return '上午好';
  if (hour < 14) return '中午好';
  if (hour < 18) return '下午好';
  if (hour < 20) return '傍晚好';
  if (hour < 23) return '晚上好';
  return '夜深了';
}

/** 事项卡片上的创建时间：同年 `12月16日 23:50`，跨年带年份；非法值返回空串。 */
export function formatDateTime(input) {
  if (!input) return '';
  const date = new Date(input);
  if (Number.isNaN(date.getTime())) return '';
  const now = new Date();
  const time = `${pad2(date.getHours())}:${pad2(date.getMinutes())}`;
  if (date.getFullYear() === now.getFullYear()) {
    return `${date.getMonth() + 1}月${date.getDate()}日 ${time}`;
  }
  return `${date.getFullYear()}年${date.getMonth() + 1}月${date.getDate()}日 ${time}`;
}
