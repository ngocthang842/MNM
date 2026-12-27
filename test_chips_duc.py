"""Run from project root with a local data/diemdanh.db. No external API."""
from pathlib import Path
import os, re, sqlite3, tempfile
from datetime import date
from contextlib import closing

root = Path(__file__).resolve().parent
source = Path(os.environ.get("DIEMDANH_DATA_DIR", root/"data"))/"diemdanh.db"
static = root/"static"

def questions(file, count):
    html = (static/file).read_text(encoding="utf-8")
    items = re.findall(r"""onclick="ask(?:Stu)?Chip\('([^']+)'""",html)
    assert len(items)==count, file
    return items

def run():
    import db, rag, duc_nlp
    db.init_db()
    code = "MNM-01"
    with db.get_conn() as conn:
        cid = conn.execute("SELECT id FROM classes WHERE code=?", (code,)).fetchone()[0]
        ids = {r[0] for r in conn.execute("SELECT id FROM students WHERE class_id=?", (cid,))}
        sessions = list(conn.execute("SELECT id,date FROM sessions WHERE class_id=? ORDER BY date", (cid,)))
        def marks(table):
            return {day:{r[0] for r in conn.execute(f"SELECT student_id FROM {table} WHERE session_id=? AND class_id=?", (key,cid))} for key,day in sessions}
        present, exc = marks("attendance"), marks("excused")
    n = len(sessions)
    assert n and ids
    latest = max(present)
    fmt = lambda day: date.fromisoformat(day).strftime("%d/%m/%Y")
    counts = {sid:sum(sid in group for group in present.values()) for sid in ids}
    missed = {sid:n-counts[sid]-0.5*sum(sid in group for group in exc.values()) for sid in ids}
    banned = {sid for sid in ids if round(100*missed[sid]/n)>20}
    def ask(q,expected,sid=None):
        user = dict(role="student" if sid else "teacher", user_id=sid or "test")
        r = rag.answer_question(q,code,code,user,mode="local",class_id=cid)
        assert r["nlp"]["intent"]==expected,(q,r["nlp"]["intent"])
        a=r["answer"]
        if sid:
            assert not any(x in a for x in ids-{sid}), q
        return a
    def policy(a):
        assert all(x in a for x in ("0,5","15%","20%","cảnh báo","cấm thi","Nguồn"))
    q=questions("index.html",6)
    today=date.today().isoformat()
    a=ask(q[0],"session_summary")
    assert fmt(today) in a and (today in present or "chưa có" in a)
    a=ask(q[1],"check_ban_exam")
    assert all(x in a for x in banned) and f"{len(banned)} SV" in a
    a=ask(q[2],"session_summary")
    assert fmt(latest) in a and f"{len(present[latest])}/{len(ids)}" in a
    a=ask(q[3],"class_overview")
    assert all(f'{x}' in a for x in (len(ids),n,sum(counts.values())))
    a=ask(q[4],"session_extreme")
    assert "Vắng nhiều nhất" in a and "Có mặt nhiều nhất" in a
    for day,group in present.items():
        if len(group) in (max(map(len,present.values())),min(map(len,present.values()))):
            assert fmt(day) in a
    policy(ask(q[5],"knowledge_qa"))
    print("Teacher 6/6",len(ids),n,len(banned),flush=True)
    q=questions("student.html",4)
    for sid in sorted(ids):
        a=ask(q[0],"student_summary",sid)
        assert sid in a and f"{counts[sid]}/{n}" in a and f"{round(100*missed[sid]/n)}%" in a
        a=ask(q[1],"check_ban_exam",sid)
        pct=round(100*missed[sid]/n,1)
        label="BỊ CẤM THI" if pct>20 else "CẢNH BÁO" if pct>15 else "ĐỦ ĐIỀU KIỆN"
        assert sid in a and label in a and f'{pct}%' in a and f"\x60{max(0.0,round(n*.2-missed[sid],1))}\x60" in a
        a=ask(q[2],"student_date_check",sid)
        status="CÓ MẶT" if sid in present[latest] else "VẮNG CÓ PHÉP" if sid in exc[latest] else "VẮNG KHÔNG PHÉP"
        assert fmt(latest) in a and sid in a and status in a.upper()
        policy(ask(q[3],"knowledge_qa",sid))
    print("Student 4 x",len(ids),"passed")
    rows=[dict(id="A",name="A",count=3,excused=2,unexcused=0,absent_pct=20),
          dict(id="B",name="B",count=3,excused=1,unexcused=1,absent_pct=30)]
    a=duc_nlp.ranking("Ai vắng nhiều nhất?",dict(per_student=rows))
    assert "1.5 buổi" in a and "(B)" in a and "(A)" not in a

if __name__=="__main__":
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["DIEMDANH_DATA_DIR"]=tmp
        with closing(sqlite3.connect(source.resolve().as_uri()+"?mode=ro",uri=True)) as original, closing(sqlite3.connect(Path(tmp)/source.name)) as copy:
            original.backup(copy)
        run()
