<template>
  <div style="max-width:860px;margin:24px auto;font-family:sans-serif">
    <h2>📝 AI TODO</h2>
    <el-input v-model="newTitle" placeholder="输入待办事项" style="width:60%"/>
    <el-input v-model="newTags" placeholder="标签(逗号分隔)" style="width:25%;margin-left:8px"/>
    <el-button type="primary" @click="add" style="margin-left:8px">添加</el-button>

    <div style="margin:16px 0">
      <el-radio-group v-model="status" @change="load">
        <el-radio-button label="all">全部</el-radio-button>
        <el-radio-button label="pending">待办</el-radio-button>
        <el-radio-button label="done">已完成</el-radio-button>
      </el-radio-group>
      <el-input v-model="keyword" placeholder="搜索关键字" style="width:200px;margin-left:16px"/>
      <el-button @click="search">搜索</el-button>
      <el-input v-model="tagFilter" placeholder="按标签筛选" style="width:160px;margin-left:8px"/>
      <el-button @click="filterByTag">筛选</el-button>
    </div>

    <el-table :data="items" border>
      <el-table-column prop="id" label="ID" width="60"/>
      <el-table-column prop="title" label="标题"/>
      <el-table-column prop="tags" label="标签" width="140"/>
      <el-table-column label="状态" width="90">
        <template #default="{row}">{{ row.done ? '✅已完成' : '⏳待办' }}</template>
      </el-table-column>
      <el-table-column label="操作" width="240">
        <template #default="{row}">
          <el-button size="small" @click="toggle(row)">{{ row.done ? '恢复' : '完成' }}</el-button>
          <el-button size="small" @click="editTags(row)">改标签</el-button>
          <el-button size="small" type="danger" @click="remove(row)">删除</el-button>
        </template>
      </el-table-column>
    </el-table>

    <el-pagination style="margin-top:16px" background layout="prev,pager,next"
      :total="total" :page-size="size" :current-page="page" @current-change="onPage"/>
  </div>
</template>

<script setup>
import { ref, onMounted } from 'vue'
import axios from 'axios'
import { ElMessageBox } from 'element-plus'

const API = 'http://localhost:8000/api/v1/todos'
const items = ref([]), total = ref(0), page = ref(1), size = 10
const status = ref('all'), keyword = ref(''), tagFilter = ref('')
const newTitle = ref(''), newTags = ref('')

const load = async () => {
  const r = await axios.get(API, { params: { status: status.value, page: page.value, size } })
  items.value = r.data.data.items; total.value = r.data.data.total
}
const search = async () => {
  const r = await axios.get(`${API}/search`, { params: { keyword: keyword.value, page: page.value, size } })
  items.value = r.data.data.items; total.value = r.data.data.total
}
const filterByTag = async () => {
  const r = await axios.get(`${API}/by-tag`, { params: { tag: tagFilter.value, page: page.value, size } })
  items.value = r.data.data.items; total.value = r.data.data.total
}
const add = async () => {
  if (!newTitle.value.trim()) return
  await axios.post(API, { title: newTitle.value, tags: newTags.value })
  newTitle.value = ''; newTags.value = ''; load()
}
const toggle = async (row) => {
  await axios.patch(`${API}/${row.id}/${row.done ? 'pending' : 'done'}`)
  load()
}
const editTags = async (row) => {
  const { value } = await ElMessageBox.prompt('输入新标签(逗号分隔)', '改标签', { inputValue: row.tags })
  await axios.put(`${API}/${row.id}/tags`, null, { params: { tags: value } })
  load()
}
const remove = async (row) => {
  await axios.delete(`${API}/${row.id}`); load()
}
const onPage = (p) => { page.value = p; load() }

onMounted(load)
</script>