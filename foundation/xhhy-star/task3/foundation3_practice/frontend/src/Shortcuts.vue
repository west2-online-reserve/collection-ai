<script setup>
import { ref } from 'vue'

const key = 'foundation3_practice.shortcuts.v1'
const dialog = ref(null)
const name = ref(''), url = ref(''), error = ref('')
const index = ref(-1)
const expanded = ref(!window.matchMedia('(max-width: 900px)').matches)
const links = ref([
  { name: '百度', url: 'https://www.baidu.com/' },
  { name: '哔哩哔哩', url: 'https://www.bilibili.com/' },
  { name: 'GitHub', url: 'https://github.com/' },
  { name: '网易邮箱', url: 'https://mail.163.com/' }
])

function address(value) {
  const text = value.trim()
  const target = new URL(/^https?:\/\//i.test(text) ? text : 'https://' + text)
  if (target.username || target.password || (!target.hostname.includes('.') && target.hostname !== 'localhost' && !target.hostname.startsWith('['))) throw Error()
  return target.href
}

try {
  const saved = localStorage.getItem(key)
  if (saved !== null) {
    links.value = JSON.parse(saved).map(item => ({ name: String(item.name), url: address(item.url) }))
  }
} catch {
  error.value = '无法读取此浏览器保存的入口'
}

function edit(i) {
  index.value = i
  name.value = links.value[i]?.name ?? ''
  url.value = links.value[i]?.url ?? ''
  error.value = ''
  dialog.value.showModal()
}

function store(next) {
  try {
    localStorage.setItem(key, JSON.stringify(next))
    links.value = next
    dialog.value.close()
  } catch {
    error.value = '保存失败，请允许浏览器使用本地存储'
  }
}

function save() {
  if (!name.value.trim()) {
    error.value = '请输入名称'
    return
  }
  let target
  try {
    target = address(url.value)
  } catch {
    error.value = '请输入有效网址，例如 https://example.com'
    return
  }
  const next = links.value.slice()
  next[index.value < 0 ? next.length : index.value] = { name: name.value.trim(), url: target }
  store(next)
}

function remove() {
  if (confirm('移除入口「' + links.value[index.value].name + '」？')) {
    store(links.value.filter((_, i) => i !== index.value))
  }
}
</script>

<template>
  <section class="shortcuts" aria-label="常用入口">
    <button class="toggle" :aria-expanded="expanded" @click="expanded=!expanded">
      常用入口 <span>{{ expanded ? '⌃' : '⌄' }}</span>
    </button>
    <div v-show="expanded">
      <div class="link" v-for="(item,i) in links" :key="i">
        <a :href="item.url" :title="item.url" target="_blank" rel="noopener noreferrer">
          <b>{{ Array.from(item.name)[0] }}</b><span>{{ item.name }}</span>↗
        </a>
        <button :aria-label="'编辑入口 ' + item.name" title="编辑或移除" @click="edit(i)">•••</button>
      </div>
      <button class="add" @click="edit(-1)">＋ 添加入口</button>
    </div>
    <dialog ref="dialog" aria-labelledby="shortcut-title">
      <form @submit.prevent="save">
        <h2 id="shortcut-title">{{ index < 0 ? '添加入口' : '编辑入口' }}</h2>
        <label>名称<input v-model="name" autofocus required maxlength="32" placeholder="例如，工作邮箱"></label>
        <label>网址<input v-model="url" inputmode="url" required maxlength="2048" placeholder="例如，mail.163.com"></label>
        <small>只保存在当前浏览器，电脑和手机可分别设置。</small>
        <div role="alert" class="danger" v-if="error">{{ error }}</div>
        <div class="actions">
          <button v-if="index>=0" type="button" class="danger" @click="remove">移除</button>
          <button type="button" @click="dialog.close()">取消</button>
          <button class="primary">保存</button>
        </div>
      </form>
    </dialog>
  </section>
</template>

<style scoped>
.shortcuts { display:block; margin:0; background:white; border:1px solid #e5e6f1; border-radius:17px; padding:12px; color:#282544; position:sticky; top:16px; max-height:calc(100dvh - 32px); overflow:auto }
.toggle,.link,a,.actions { display:flex; align-items:center; gap:8px }
.toggle { width:100%; justify-content:space-between; font-weight:bold; font-size:16px; color:#282544 }
.link { margin:6px 0; gap:0 }
a { flex:1; min-width:0; padding:7px; color:#494468; text-decoration:none; border-radius:9px }
a:hover { background:#f4f2ff }
a span { overflow:hidden; white-space:nowrap; text-overflow:ellipsis; flex:1 }
a b { display:grid; place-items:center; width:30px; height:30px; border-radius:9px; background:#eeeaff; color:#5942bd }
.link:nth-child(3n+2) b { background:#ffeaf3; color:#ab386b }
.link:nth-child(3n) b { background:#dcf5ef; color:#236b59 }
.link button { padding:12px 8px }
.add { width:100%; border:1px dashed #a99ddd; color:#5942bd; margin-top:6px }
dialog { width:min(400px,92vw); border:0; border-radius:18px; padding:24px; color:#282544 }
dialog::backdrop { background:#20193566 }
form { display:grid; gap:16px }
h2 { margin:0; font-size:20px }
input { display:block; width:100%; margin-top:6px; border-color:#a69dc8; font-size:16px }
small { color:#65617e }
.actions { justify-content:flex-end }
.actions .danger { margin-right:auto }
@media(max-width:900px) { .shortcuts { position:static; padding:6px 12px; max-height:50dvh } }
</style>
