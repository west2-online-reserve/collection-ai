from fastapi import FastAPI, Depends, Query, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session
from sqlalchemy import or_
from typing import Optional
from .database import engine, SessionLocal, Base
from .models import Todo
from .schemas import TodoCreate

Base.metadata.create_all(bind=engine)
app = FastAPI(title="AI TODO API", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_methods=["*"], allow_headers=["*"],
)

def get_db():
    db = SessionLocal()
    try: yield db
    finally: db.close()

def ok(data=None, msg="ok"):
    return {"code": 0, "message": msg, "data": data}

def fmt(t: Todo):
    return {"id": t.id, "title": t.title, "done": t.done,
            "tags": t.tags, "created_at": t.created_at.strftime("%Y-%m-%d %H:%M:%S")}

def paginate(db, q, page, size):
    total = q.count()
    items = q.offset((page-1)*size).limit(size).all()
    return ok({"total": total, "page": page, "size": size,
               "items": [fmt(t) for t in items]})

# ---------- 增 ----------
@app.post("/api/v1/todos")
def create_todo(payload: TodoCreate, db: Session = Depends(get_db)):
    t = Todo(title=payload.title, tags=payload.tags or "")
    db.add(t); db.commit(); db.refresh(t)
    return ok(fmt(t), "created")

# ---------- 查 ----------
@app.get("/api/v1/todos")
def list_todos(status: str = Query("all", pattern="^(all|done|pending)$"),
               page: int = 1, size: int = 10, db: Session = Depends(get_db)):
    q = db.query(Todo).filter(Todo.is_deleted == False)
    if status == "done":    q = q.filter(Todo.done == True)
    if status == "pending": q = q.filter(Todo.done == False)
    return paginate(db, q.order_by(Todo.id.desc()), page, size)

@app.get("/api/v1/todos/search")
def search(keyword: str, page: int = 1, size: int = 10, db: Session = Depends(get_db)):
    q = db.query(Todo).filter(Todo.is_deleted == False,
                              Todo.title.like(f"%{keyword}%"))
    return paginate(db, q.order_by(Todo.id.desc()), page, size)

@app.get("/api/v1/todos/by-tag")
def by_tag(tag: str, page: int = 1, size: int = 10, db: Session = Depends(get_db)):
    q = db.query(Todo).filter(Todo.is_deleted == False,
                              Todo.tags.like(f"%{tag}%"))
    return paginate(db, q.order_by(Todo.id.desc()), page, size)

@app.get("/api/v1/todos/{tid}")
def get_one(tid: int, db: Session = Depends(get_db)):
    t = db.query(Todo).filter(Todo.id == tid, Todo.is_deleted == False).first()
    if not t: raise HTTPException(404, "not found")
    return ok(fmt(t))

# ---------- 改 ----------
@app.patch("/api/v1/todos/{tid}/done")
def mark_done(tid: int, db: Session = Depends(get_db)):
    t = db.query(Todo).filter(Todo.id == tid, Todo.is_deleted == False).first()
    if not t: raise HTTPException(404, "not found")
    t.done = True; db.commit(); return ok(fmt(t), "done")

@app.patch("/api/v1/todos/done")
def mark_all_done(db: Session = Depends(get_db)):
    n = db.query(Todo).filter(Todo.is_deleted == False, Todo.done == False)\
          .update({"done": True}); db.commit()
    return ok({"updated": n})

@app.patch("/api/v1/todos/{tid}/pending")
def mark_pending(tid: int, db: Session = Depends(get_db)):
    t = db.query(Todo).filter(Todo.id == tid, Todo.is_deleted == False).first()
    if not t: raise HTTPException(404, "not found")
    t.done = False; db.commit(); return ok(fmt(t), "pending")

@app.patch("/api/v1/todos/pending")
def mark_all_pending(db: Session = Depends(get_db)):
    n = db.query(Todo).filter(Todo.is_deleted == False, Todo.done == True)\
          .update({"done": False}); db.commit()
    return ok({"updated": n})

@app.put("/api/v1/todos/{tid}/tags")
def update_tags(tid: int, tags: str = Query(...), db: Session = Depends(get_db)):
    t = db.query(Todo).filter(Todo.id == tid, Todo.is_deleted == False).first()
    if not t: raise HTTPException(404, "not found")
    t.tags = tags; db.commit(); return ok(fmt(t), "tags updated")

# ---------- 删（逻辑删除）----------
# 静态子路径必须写在 /{tid} 之前！
@app.delete("/api/v1/todos/done")
def del_done(db: Session = Depends(get_db)):
    n = db.query(Todo).filter(Todo.is_deleted == False, Todo.done == True)\
          .update({"is_deleted": True}); db.commit()
    return ok({"deleted": n})

@app.delete("/api/v1/todos/pending")
def del_pending(db: Session = Depends(get_db)):
    n = db.query(Todo).filter(Todo.is_deleted == False, Todo.done == False)\
          .update({"is_deleted": True}); db.commit()
    return ok({"deleted": n})

@app.delete("/api/v1/todos")
def del_all(db: Session = Depends(get_db)):
    n = db.query(Todo).filter(Todo.is_deleted == False)\
          .update({"is_deleted": True}); db.commit()
    return ok({"deleted": n})

@app.delete("/api/v1/todos/{tid}")
def del_one(tid: int, db: Session = Depends(get_db)):
    t = db.query(Todo).filter(Todo.id == tid, Todo.is_deleted == False).first()
    if not t:
        raise HTTPException(404, "not found")
    t.is_deleted = True; db.commit()
    return ok(None, "deleted")