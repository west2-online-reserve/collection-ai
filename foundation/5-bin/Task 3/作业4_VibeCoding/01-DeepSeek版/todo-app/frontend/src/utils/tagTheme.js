/**
 * 标签配色：预设标签有固定色彩语义，自定义标签按名称稳定散列到一组低饱和暖色。
 * 所有前景 / 背景组合均保证足够对比度（正文级 ≥ 4.5:1 左右）。
 */
export const PRESET_TAGS = ['学习', '生活', '紧急', '工作'];

const PRESET_THEMES = {
  学习: { bg: '#e8f0e2', ink: '#2f5837', dot: '#6f9a68', border: '#c8dcc0' },
  生活: { bg: '#f9ecdc', ink: '#86471f', dot: '#d9844a', border: '#efd3b6' },
  紧急: { bg: '#fae4de', ink: '#8f3529', dot: '#d05a45', border: '#f0c6bd' },
  工作: { bg: '#e5eef3', ink: '#2a5165', dot: '#5a8fa6', border: '#c6dbe5' },
};

const EXTRA_THEMES = [
  { bg: '#f3ecd2', ink: '#66531d', dot: '#b8963e', border: '#e5d9ae' }, // 麦穗
  { bg: '#ece5f1', ink: '#573b6c', dot: '#9470ad', border: '#dbcee6' }, // 暮紫
  { bg: '#e2f0ee', ink: '#265a54', dot: '#4f9a90', border: '#c3e0db' }, // 青瓷
  { bg: '#f5e6e8', ink: '#7e3c46', dot: '#c67a86', border: '#ecd0d4' }, // 豆沙
  { bg: '#eaeadf', ink: '#485539', dot: '#87966a', border: '#d6d9c4' }, // 苔绿
  { bg: '#f6ead8', ink: '#74501f', dot: '#c99a54', border: '#ecd9ba' }, // 焦糖
];

function hashTag(tag) {
  let hash = 0;
  for (const ch of String(tag)) {
    hash = (hash * 31 + ch.codePointAt(0)) >>> 0;
  }
  return hash;
}

/**
 * 返回标签色板；无标签返回 null。
 * @param {string|null|undefined} tag
 * @returns {{bg:string, ink:string, dot:string, border:string}|null}
 */
export function tagTheme(tag) {
  if (tag === null || tag === undefined || String(tag).trim() === '') return null;
  const key = String(tag).trim();
  if (PRESET_THEMES[key]) return PRESET_THEMES[key];
  return EXTRA_THEMES[hashTag(key) % EXTRA_THEMES.length];
}

/** 转成可直接绑定到 :style 的 CSS 变量；无标签时返回空对象（走中性样式）。 */
export function tagCssVars(tag) {
  const theme = tagTheme(tag);
  if (!theme) return {};
  return {
    '--tag-bg': theme.bg,
    '--tag-ink': theme.ink,
    '--tag-dot': theme.dot,
    '--tag-border': theme.border,
  };
}
