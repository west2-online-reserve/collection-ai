import axios from 'axios'

const http = axios.create({
  baseURL: '/api/v1',
  timeout: 10000,
})

http.interceptors.response.use(
  (response) => {
    // 拆掉统一信封，调用方直接拿 data
    const body = response.data
    if (body && body.code === 0) {
      return body.data
    }
    const message = (body && body.message) || '请求失败'
    return Promise.reject(new Error(message))
  },
  (error) => {
    const body = error.response && error.response.data
    const message = (body && body.message) || error.message || '网络异常'
    return Promise.reject(new Error(message))
  },
)

export default http
