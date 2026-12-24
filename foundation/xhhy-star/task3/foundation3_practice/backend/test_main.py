import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
import main

URL = "/api/todos"


class TodoTests(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.object(main, "DB", Path(folder) / "test.sqlite3"))
        self.client = self.enterContext(TestClient(main.app))
        for i in range(6):
            r = self.client.post(URL, json={"title": f"学习 Vue {i}", "tags": ["学习", "学习"]})
            self.assertEqual(r.status_code, 201)
            self.assertEqual(r.json()["tags"], ["学习"])
            if i % 2:
                self.client.patch(f"{URL}/{i+1}", json={"completed": True}).raise_for_status()

    def query(self, **params):
        return self.client.get(URL, params=params).raise_for_status().json()

    def test_pages(self):
        for params, ids in [
            ({}, [6,5,4,3,2,1]), ({"completed": True}, [6,4,2]),
            ({"completed": False}, [5,3,1]), ({"keyword":"vue"}, [6,5,4,3,2,1]),
            ({"tag":"学习"}, [6,5,4,3,2,1]),
            ({"tag":"学习","completed":True,"keyword":"Vue 3"}, [4])
        ]:
            with self.subTest(filters=params):
                found = []
                for page in range(1, 5):
                    result = self.query(**params, page=page, page_size=2)
                    self.assertEqual(result["total"], len(ids))
                    found.extend(t["id"] for t in result["items"])
                self.assertEqual(found, ids)
        for params in [{"keyword":"%"},{"tag":"学"},{"keyword":"不存在"}]:
            self.assertEqual(self.query(**params)["total"], 0)

    def test_detail_and_tags(self):
        path = URL + "/1"
        self.assertEqual(self.client.get(path).json()["title"], "学习 Vue 0")
        for tags in [[], ["工作"], ["项目","紧急"]]:
            self.client.patch(path, json={"tags":tags}).raise_for_status()
            self.assertEqual(self.query(id=1)["items"][0]["tags"], tags)
        self.assertEqual(self.query(tag="工作")["total"], 0)

    def test_status(self):
        for state in (True, False):
            result = self.client.patch(URL+"/1", json={"completed":state})
            self.assertIs(result.json()["completed"], state)
        for state in (True, False):
            self.client.patch(URL, json={"completed":state}).raise_for_status()
            self.assertEqual(self.query(completed=state)["total"], 6)

    def test_soft_delete(self):
        path = URL + "/1"
        self.client.delete(path).raise_for_status()
        self.assertEqual(self.client.get(path).status_code, 404)
        self.assertEqual(self.client.delete(path).status_code, 404)
        for body in [{"completed":True},{"tags":["新"]}]:
            self.assertEqual(self.client.patch(path,json=body).status_code,404)
        self.client.patch(URL,json={"completed":True}).raise_for_status()
        self.assertEqual(self.query(id=1)["items"], [])
        self.assertEqual(self.query(keyword="Vue 0")["total"],0)
        self.assertEqual(self.query(tag="学习")["total"],5)
        self.assertEqual(self.query()["done"],5)
        with main.database() as db:
            row = db.execute("SELECT * FROM todos WHERE id=1").fetchone()
            self.assertIsNotNone(row["deleted_at"])
            self.assertEqual(row["completed"],0)

    def test_delete_groups(self):
        for scope, remaining in [("completed",3),("pending",0),("all",0)]:
            if scope == "all":
                self.client.post(URL,json={"title":"测试"}).raise_for_status()
            self.client.delete(URL,params={"scope":scope}).raise_for_status()
            result = self.query()
            self.assertEqual((result["all"],result["done"]),(remaining,0))
        with main.database() as db:
            self.assertEqual(db.execute("SELECT count(*) FROM todos WHERE deleted_at IS NOT NULL").fetchone()[0],7)

    def test_invalid(self):
        self.assertEqual(self.client.post(URL,json={"title":"  "}).status_code,422)
        self.assertEqual(self.client.get(URL+"?page=0").status_code,422)
        self.assertEqual(self.client.delete(URL).status_code,422)
        self.assertEqual(self.query()["total"],6)
