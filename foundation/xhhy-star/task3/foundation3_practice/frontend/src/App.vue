<script setup>
import Shortcuts from './Shortcuts.vue'
import { computed, ref, onMounted } from 'vue'
import './style.css'

const data = ref({ items: [], total: 0, all: 0, done: 0 })
const notice = ref('')
const query = ref(''), mode = ref('keyword')
const tab = ref(''), page = ref(1), size = ref(10), filter = ref({})
const busy = ref(false), error = ref(''), menu = ref(false)
const editing = ref(null), draft = ref('')
const pages = computed(() => Math.max(1, Math.ceil(data.value.total / size.value)))
const percent = computed(() => data.value.all ? Math.round(100 * data.value.done / data.value.all) : 0)
const modes = { keyword: '关键词', tag: '标签', id: 'ID' }
const tabs = { '': '全部', false: '待办', true: '已完成' }
const actions = [
  ['全部标为已完成', true], ['全部恢复为待办', false],
  ['删除所有已完成事项', 'completed'], ['删除所有待办事项', 'pending'], ['删除全部事项', 'all']
]
const parse = value => value.split(/[,，]/).map(s => s.trim()).filter(Boolean)

async function request(path, method = 'GET', body) {
  const res = await fetch('/api/todos' + path, {
    signal: AbortSignal.timeout(10000), method, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body)
  })
  if (!res.ok) throw Error(res.status === 404 ? '事项已不存在，请刷新' :
    res.status === 422 ? '请检查 ID 或标签（最多 20 个，每个不超过 30 字）' : '请求失败，请重试')
  return res.json()
}

async function refresh(target = 1, mutation) {
  if (busy.value) return
  busy.value = true
  notice.value = error.value = ''
  menu.value = false
  try {
    if (mutation) await mutation()
    editing.value = null
    const params = new URLSearchParams({ ...filter.value, page_size: size.value, page: target })
    if (tab.value) params.set('completed', tab.value)
    let result = await request('?' + params)
    const last = Math.max(1, Math.ceil(result.total / size.value))
    if (target > last) {
      params.set('page', last)
      result = await request('?' + params)
    }
    page.value = result.page
    data.value = result
  } catch (e) {
    error.value = notice.value ? '添加成功，但列表加载失败，请刷新' :
      e.name === 'TimeoutError' || e instanceof TypeError
        ? '无法连接服务，请检查后端是否已启动，刷新确认后再试' : e.message
  } finally {
    busy.value = false
  }
}
onMounted(() => refresh())

function reset() {
  tab.value = query.value = ''
  filter.value = {}
  mode.value = 'keyword'
}
function search() {
  filter.value = query.value.trim() ? { [mode.value]: query.value.trim() } : {}
  refresh()
}
function add(event) {
  const form = event.currentTarget
  const fields = new FormData(form)
  const title = fields.get('title').trim()
  const tags = parse(fields.get('tags'))
  notice.value = ''
  if (!title) {
    error.value = '请先在第一个输入框填写待办内容'
    form.elements.namedItem('title').focus()
    return
  }
  refresh(1, async () => {
    const created = await request('', 'POST', { title, tags })
    notice.value = '已添加「' + created.title + '」'
    form.reset()
    reset()
  })
}
function update(item, body) {
  refresh(page.value, () => request('/' + item.id, 'PATCH', body))
}
function remove(item) {
  if (confirm('确定删除「' + item.title + '」？')) {
    refresh(page.value, () => request('/' + item.id, 'DELETE'))
  }
}
function bulk(label, action) {
  menu.value = false
  if (!confirm('确定' + label + '？操作覆盖整个清单的所有分页，不受当前筛选限制。')) return
  refresh(1, () => typeof action === 'boolean'
    ? request('', 'PATCH', { completed: action })
    : request('?scope=' + action, 'DELETE'))
}
</script>

<template>
  <main @keydown.esc="menu = false; editing = null" @click="menu = false">
    <header><b><i>✓</i> TodoList</b><span>{{ new Date().toLocaleDateString('zh-CN', {month:'long',day:'numeric',weekday:'long'}) }}</span></header>
    <div class="workspace">
      <Shortcuts />
      <div class="tasks">
    <section>
      <div><h1>我的清单</h1>还有 {{ data.all - data.done }} 项待办</div>
      <div class="progress">已完成 {{ data.done }} / {{ data.all }} <b>{{ percent }}%</b>
        <div class="track"><div :style="{width: percent + '%'}"></div></div>
      </div>
    </section>
    <fieldset :disabled="busy">
      <form class="composer" @input="notice = error = ''" @submit.prevent="add">
        <input aria-label="新事项" placeholder="输入待办内容（必填）" name="title" maxlength="200" aria-required="true">
        <input aria-label="新事项标签" placeholder="标签（选填，逗号分隔）" name="tags">
        <button class="primary" type="submit">＋ 添加</button>
      </form>
      <p v-if="error" role="alert" class="danger">{{ error }} <button type="button" @click="refresh(page)">刷新</button></p>
      <p v-else-if="notice" role="status" style="overflow-wrap:anywhere;color:#286a51">{{ notice }}</p>
      <article>
        <nav>
          <button v-for="(name,key) in tabs" :key="key" :class="{active:tab===key}" @click="tab=key; refresh()">{{ name }}</button>
          <div class="menu">
            <button @click.stop="menu=!menu" :aria-expanded="menu">批量操作 ⌄</button>
            <aside v-if="menu">
              <button v-for="[label,action] in actions" :key="label" :class="{danger:typeof action==='string'}" @click="bulk(label,action)">{{ label }}</button>
            </aside>
          </div>
        </nav>
        <form class="search" @submit.prevent="search">
          <select v-model="mode" aria-label="查询方式"><option v-for="(name,key) in modes" :value="key" :key="key">{{ name }}</option></select>
          <input v-model="query" :placeholder="'输入' + modes[mode] + '查询'" :pattern="mode==='id'?'[1-9][0-9]*':undefined" aria-label="查询内容">
          <button>查询</button><button type="button" @click="reset(); refresh()">重置</button>
        </form>
        <div v-for="item in data.items" :key="item.id" class="row">
          <input type="checkbox" :checked="item.completed" :aria-label="item.completed?'恢复为待办':'标为完成'" @click.prevent="update(item,{completed:!item.completed})">
          <div class="content">
            <strong :class="{done:item.completed}">{{ item.title }}</strong>
            <div class="meta">#{{ item.id }}
              <button v-for="tag in item.tags" :key="tag" @click="mode='tag'; query=tag; search()">{{ tag }}</button>
            </div>
            <form v-if="editing===item.id" @submit.prevent="update(item,{tags:parse(draft)})">
              <input aria-label="编辑标签" v-model="draft" placeholder="逗号分隔，留空清除">
              <button class="active">保存</button><button type="button" @click="editing=null">取消</button>
            </form>
          </div>
          <button v-if="editing!==item.id" @click="editing=item.id; draft=item.tags.join('，')">{{ item.tags.length?'编辑标签':'添加标签' }}</button>
          <button class="danger" @click="remove(item)">删除</button>
        </div>
        <div class="empty" v-if="!data.items.length && !error">
          <svg width="86" height="86" viewBox="0 0 86 86" fill="none" aria-hidden="true">
            <circle cx="43" cy="43" r="41" fill="#f1efff"/>
            <g transform="rotate(10 43 43)" stroke="#7665da" stroke-width="3" stroke-linecap="round">
              <rect x="24" y="18" width="39" height="51" rx="6" fill="white"/>
              <path d="M34 45h19M34 55h12M34 33l4 4 8-9"/>
            </g>
          </svg>
          <h3>{{ busy?'加载中…':data.all?'没有匹配的事项':'清单还是空的' }}</h3>
          {{ data.all?'试试其他筛选条件':'在上方输入第一条待办事项' }}
        </div>
        <footer>共 {{ data.total }} 项
          <select aria-label="每页条数" v-model="size" @change="refresh()"><option v-for="n in [5,10,20]" :key="n" :value="n">{{ n }} 条/页</option></select>
          <button :disabled="page<=1" @click="refresh(page-1)">上一页</button>{{ page }} / {{ pages }}
          <button :disabled="page>=pages" @click="refresh(page+1)">下一页</button>
        </footer>
      </article>
    </fieldset>
      </div>
    </div>
  </main>
</template>

