/* Tiny API client for the Vibe Todo backend. No third-party dependency. */
(function () {
  "use strict";

  var API_BASE = window.__TODO_API_BASE__ || "/api/v1";

  function ApiError(message, status, errors) {
    this.name = "ApiError";
    this.message = message || "请求失败";
    this.status = status || 0;
    this.errors = errors || [];
  }
  ApiError.prototype = Object.create(Error.prototype);
  ApiError.prototype.constructor = ApiError;

  function buildUrl(path, params) {
    var url = new URL(API_BASE + path, window.location.origin);
    if (params) {
      Object.keys(params).forEach(function (key) {
        var value = params[key];
        if (value !== undefined && value !== null && value !== "") {
          url.searchParams.set(key, value);
        }
      });
    }
    return url.toString();
  }

  async function request(path, options) {
    options = options || {};
    var headers = { Accept: "application/json" };
    var fetchOptions = {
      method: options.method || "GET",
      headers: headers
    };
    if (options.body !== undefined) {
      headers["Content-Type"] = "application/json";
      fetchOptions.body = JSON.stringify(options.body);
    }

    var response;
    try {
      response = await fetch(buildUrl(path, options.params), fetchOptions);
    } catch (networkError) {
      throw new ApiError(
        "无法连接后端服务，请确认 FastAPI 已启动。",
        0,
        []
      );
    }

    var text = await response.text();
    var payload = null;
    try {
      payload = text ? JSON.parse(text) : null;
    } catch (parseError) {
      throw new ApiError("服务端返回了非 JSON 内容。", response.status, []);
    }

    if (!response.ok || !payload || payload.code !== 0) {
      throw new ApiError(
        (payload && payload.message) || "请求失败（HTTP " + response.status + "）",
        response.status,
        (payload && payload.errors) || []
      );
    }
    return payload.data;
  }

  window.TodoApiError = ApiError;
  window.TodoAPI = {
    base: API_BASE,

    health: function () {
      return request("/health");
    },

    listTodos: function (params) {
      return request("/todos", { params: params });
    },

    stats: function () {
      return request("/todos/stats");
    },

    tags: function () {
      return request("/tags");
    },

    getTodo: function (id) {
      return request("/todos/" + id);
    },

    createTodo: function (payload) {
      return request("/todos", { method: "POST", body: payload });
    },

    updateTodo: function (id, payload) {
      return request("/todos/" + id, { method: "PATCH", body: payload });
    },

    replaceTags: function (id, tags) {
      return request("/todos/" + id + "/tags", {
        method: "PUT",
        body: { tags: tags }
      });
    },

    setCompleted: function (id, completed) {
      return request("/todos/" + id + "/completion", {
        method: "PATCH",
        body: { completed: completed }
      });
    },

    setAllCompleted: function (completed) {
      return request("/todos/completion", {
        method: "PATCH",
        body: { completed: completed }
      });
    },

    removeTodo: function (id) {
      return request("/todos/" + id, { method: "DELETE" });
    },

    removeTodos: function (scope) {
      return request("/todos", {
        method: "DELETE",
        params: { scope: scope }
      });
    }
  };
})();
