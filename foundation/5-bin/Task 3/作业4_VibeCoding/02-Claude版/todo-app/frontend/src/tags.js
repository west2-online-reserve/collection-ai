// 预设标签与配色；自定义标签按名称哈希到固定色板，保证同名标签颜色稳定
export const PRESET_TAGS = ['学习', '生活', '工作', '紧急']

const PRESET_COLORS = {
  学习: 'blue',
  生活: 'green',
  工作: 'violet',
  紧急: 'red',
}
const PALETTE = ['amber', 'teal', 'pink', 'slate']

export function tagColor(name) {
  if (PRESET_COLORS[name]) return PRESET_COLORS[name]
  let hash = 0
  for (const ch of name) hash = (hash * 31 + ch.codePointAt(0)) >>> 0
  return PALETTE[hash % PALETTE.length]
}
