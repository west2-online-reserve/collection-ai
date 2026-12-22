import http from './http'

export class TagApi {
  // 标签资源的接口封装

  list() {
    return http.get('/tags')
  }

  create(name) {
    return http.post('/tags', { name })
  }

  listTasks(tagId, page, pageSize) {
    return http.get(`/tags/${tagId}/tasks`, {
      params: { page, page_size: pageSize },
    })
  }
}

export const tagApi = new TagApi()
