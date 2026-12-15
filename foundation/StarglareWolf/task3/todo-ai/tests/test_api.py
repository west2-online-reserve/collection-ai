import requests, sys

BASE = "http://127.0.0.1:8000/api/v1/todos"

# ---- 给所有 requests 请求默认加 5 秒超时 ----
_orig_request = requests.Session.request
def _patched_request(self, method, url, **kwargs):
    kwargs.setdefault("timeout", 5)
    return _orig_request(self, method, url, **kwargs)
requests.Session.request = _patched_request
# --------------------------------------------

def check(r, desc=""):
    """desc 可省略；不传时用 URL 当描述"""
    label = desc if desc else str(r.url)
    assert r.status_code in (200, 201), f"{label} HTTP {r.status_code}: {r.text[:200]}"
    j = r.json()
    assert j.get("code") == 0, f"{label} code!=0: {j}"
    print(f"✅ {label}")
    return j

def main():
    # 清空
    check(requests.delete(BASE), "清空所有")

    # 增
    ids = []
    for t, tag in [("学习FastAPI", "学习"), ("买牛奶", "生活"), ("修复线上bug", "紧急,学习")]:
        j = check(requests.post(BASE, json={"title": t, "tags": tag}), f"新增 {t}")
        ids.append(j["data"]["id"])

    # 查
    j = check(requests.get(BASE, params={"status": "all", "page": 1, "size": 2}), "分页查全部")
    assert j["data"]["total"] == 3 and len(j["data"]["items"]) == 2
    assert check(requests.get(BASE, params={"status": "pending"}), "查待办")["data"]["total"] == 3
    assert check(requests.get(BASE, params={"status": "done"}), "查已完成")["data"]["total"] == 0
    assert check(requests.get(f"{BASE}/{ids[0]}"), "按ID查")["data"]["title"] == "学习FastAPI"
    assert check(requests.get(f"{BASE}/search", params={"keyword": "牛奶"}), "关键字查")["data"]["total"] == 1
    assert check(requests.get(f"{BASE}/by-tag", params={"tag": "学习"}), "按标签查")["data"]["total"] == 2

    # 改
    check(requests.patch(f"{BASE}/{ids[0]}/done"), "单条完成")
    assert check(requests.get(BASE, params={"status": "done"}), "单条完成后已完成数")["data"]["total"] == 1
    check(requests.patch(f"{BASE}/done"), "全部完成")
    assert check(requests.get(BASE, params={"status": "done"}), "全部完成后已完成数")["data"]["total"] == 3
    check(requests.patch(f"{BASE}/{ids[0]}/pending"), "单条恢复")
    assert check(requests.get(BASE, params={"status": "pending"}), "单条恢复后待办数")["data"]["total"] == 1
    check(requests.patch(f"{BASE}/pending"), "全部恢复")
    check(requests.put(f"{BASE}/{ids[0]}/tags", params={"tags": "学习,紧急"}), "改标签")

    # 删（逻辑）
    check(requests.delete(f"{BASE}/{ids[1]}"), "逻辑删除单条")
    r = requests.get(f"{BASE}/{ids[1]}")
    assert r.status_code == 404, f"已逻辑删除的数据按ID查应返回 404，实际 {r.status_code}"
    print("✅ 逻辑删除后按ID查询返回404")

    check(requests.patch(f"{BASE}/{ids[0]}/done"), "再完成一条")
    j = check(requests.delete(f"{BASE}/done"), "删除所有已完成")
    assert j["data"]["deleted"] == 1
    check(requests.delete(f"{BASE}/pending"), "删除所有待办")
    check(requests.delete(BASE), "删除所有")
    assert check(requests.get(BASE, params={"status": "all"}), "删除所有后查全部")["data"]["total"] == 0

    print("\n🎉 全部 API 测试通过！")

if __name__ == "__main__":
    try:
        main()
    except AssertionError as e:
        print(f"\n❌ FAIL: {e}")
        sys.exit(1)
    except requests.exceptions.RequestException as e:
        print(f"\n❌ 网络/超时错误: {e}")
        sys.exit(1)