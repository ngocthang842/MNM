import contextlib
import hashlib
import hmac
import json
import os
import secrets
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path

DATA_DIR = Path(os.environ.get("DIEMDANH_DATA_DIR", Path(__file__).parent / "data"))
DATA_DIR.mkdir(parents=True, exist_ok=True)
DB_PATH = DATA_DIR / "diemdanh.db"
DB_PATH.parent.mkdir(parents=True, exist_ok=True)

DEFAULT_CLASS_ID = 1
DEFAULT_CLASS_CODE = "MNM-01"
DEFAULT_CLASS_NAME = "Lớp · Mã nguồn mở"


@contextlib.contextmanager
def get_conn():
    conn = sqlite3.connect(DB_PATH, timeout=15)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute("PRAGMA synchronous = NORMAL")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _cols(c, table):
    return {r["name"] for r in c.execute(f"PRAGMA table_info({table})").fetchall()}


def _table_sql(c, table) -> str:
    r = c.execute(
        "SELECT sql FROM sqlite_master WHERE type='table' AND name=?", (table,)
    ).fetchone()
    return (r["sql"] or "") if r else ""


def init_db():
    with get_conn() as c:
        c.executescript("""
        CREATE TABLE IF NOT EXISTS classes(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            code TEXT UNIQUE,
            name TEXT,
            created_at TEXT
        );
        CREATE TABLE IF NOT EXISTS students(
            id TEXT NOT NULL,
            name TEXT NOT NULL,
            pw_hash TEXT,
            pw_salt TEXT,
            class_id INTEGER NOT NULL DEFAULT 1,
            PRIMARY KEY(class_id, id)
        );
        CREATE TABLE IF NOT EXISTS sessions(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            date TEXT NOT NULL,
            class_code TEXT NOT NULL,
            created_at TEXT NOT NULL,
            class_id INTEGER NOT NULL DEFAULT 1,
            UNIQUE(date, class_code)
        );
        CREATE TABLE IF NOT EXISTS attendance(
            session_id INTEGER NOT NULL,
            student_id TEXT NOT NULL,
            crop TEXT,
            claimed_by TEXT,
            class_id INTEGER NOT NULL DEFAULT 1,
            PRIMARY KEY(session_id, student_id),
            FOREIGN KEY(session_id) REFERENCES sessions(id) ON DELETE CASCADE
        );
        CREATE TABLE IF NOT EXISTS excused(
            session_id INTEGER NOT NULL,
            student_id TEXT NOT NULL,
            class_id INTEGER NOT NULL DEFAULT 1,
            PRIMARY KEY(session_id, student_id),
            FOREIGN KEY(session_id) REFERENCES sessions(id) ON DELETE CASCADE
        );
        CREATE TABLE IF NOT EXISTS teachers(
            username TEXT PRIMARY KEY,
            pw_hash TEXT NOT NULL,
            pw_salt TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS tokens(
            token TEXT PRIMARY KEY,
            role TEXT NOT NULL,
            user_id TEXT NOT NULL,
            expires_at TEXT NOT NULL
        );
        -- Ảnh + các khung mặt của một ngày điểm danh (chưa chốt thành buổi)
        CREATE TABLE IF NOT EXISTS rolls(
            date TEXT NOT NULL,
            class_code TEXT NOT NULL,
            image_id TEXT NOT NULL,
            width INTEGER NOT NULL,
            height INTEGER NOT NULL,
            faces_json TEXT NOT NULL,
            is_open INTEGER NOT NULL DEFAULT 1,
            rev INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL,
            class_id INTEGER NOT NULL DEFAULT 1,
            PRIMARY KEY(date, class_code)
        );
        -- Ai nhận khuôn mặt nào (SV tự chọn hoặc GV gán)
        CREATE TABLE IF NOT EXISTS claims(
            date TEXT NOT NULL,
            class_code TEXT NOT NULL,
            fid TEXT NOT NULL,
            student_id TEXT NOT NULL,
            claimed_by TEXT NOT NULL,
            claimed_at TEXT NOT NULL,
            class_id INTEGER NOT NULL DEFAULT 1,
            PRIMARY KEY(date, class_code, fid),
            UNIQUE(date, class_code, student_id)
        );
        -- Tài liệu kho tri thức bổ sung cho RAG Chatbot (quy chế môn học, thông báo lớp...)
        CREATE TABLE IF NOT EXISTS knowledge_docs(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            class_code TEXT NOT NULL,
            title TEXT NOT NULL,
            content TEXT NOT NULL,
            created_at TEXT NOT NULL,
            class_id INTEGER NOT NULL DEFAULT 1
        );
        -- Cấu hình hệ thống (provider/model cho RAG Generator...)
        CREATE TABLE IF NOT EXISTS app_settings(
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );
        """)
        # Migrate DB cũ nếu đã tạo từ phiên bản trước
        if "pw_hash" not in _cols(c, "students"):
            c.execute("ALTER TABLE students ADD COLUMN pw_hash TEXT")
            c.execute("ALTER TABLE students ADD COLUMN pw_salt TEXT")
        if "crop" not in _cols(c, "attendance"):
            c.execute("ALTER TABLE attendance ADD COLUMN crop TEXT")
            c.execute("ALTER TABLE attendance ADD COLUMN claimed_by TEXT")

    migrate_multi_class()


def migrate_multi_class():
    """
    Tự động migrate dữ liệu đơn lớp (MNM-01) lên đa lớp (Multi-class):
    1. Thêm cột class_id vào các bảng dữ liệu liên quan nếu chưa có.
    2. Nếu bảng classes chưa có lớp MNM-01, tạo lớp mặc định MNM-01 - Lớp · Mã nguồn mở (id=1).
    3. Cập nhật toàn bộ dữ liệu cũ có class_id IS NULL về class_id = 1.
    4. Nâng cấp khoá chính bảng students lên (class_id, id) để nhiều lớp có thể độc lập danh sách SV.
    """
    conn = sqlite3.connect(DB_PATH, timeout=10)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA foreign_keys = OFF")
        conn.execute("""
            CREATE TABLE IF NOT EXISTS classes(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                code TEXT UNIQUE,
                name TEXT,
                created_at TEXT
            )
        """)

        tables_with_class_id = [
            "students",
            "sessions",
            "attendance",
            "excused",
            "rolls",
            "claims",
            "knowledge_docs",
        ]
        for tbl in tables_with_class_id:
            if "class_id" not in _cols(conn, tbl):
                conn.execute(f"ALTER TABLE {tbl} ADD COLUMN class_id INTEGER")

        # Đảm bảo lớp mặc định MNM-01 (id=1) tồn tại
        row = conn.execute(
            "SELECT id FROM classes WHERE code=? OR id=1", (DEFAULT_CLASS_CODE,)
        ).fetchone()
        now = datetime.now().isoformat(timespec="seconds")
        if not row:
            conn.execute(
                "INSERT INTO classes(id, code, name, created_at) VALUES(1, ?, ?, ?)",
                (DEFAULT_CLASS_CODE, DEFAULT_CLASS_NAME, now),
            )
            default_cid = 1
        else:
            default_cid = int(row["id"])

        # Cập nhật toàn bộ dữ liệu cũ đang có class_id IS NULL về class_id = 1
        for tbl in tables_with_class_id:
            conn.execute(
                f"UPDATE {tbl} SET class_id=? WHERE class_id IS NULL", (default_cid,)
            )

        # Nếu bảng students cũ có PRIMARY KEY đơn (id TEXT PRIMARY KEY) hoặc các bảng con
        # còn ràng buộc FOREIGN KEY(student_id) REFERENCES students(id) làm chặn đa lớp,
        # thực hiện nâng cấp schema bảo toàn 100% dữ liệu.
        stu_sql = _table_sql(conn, "students").upper()
        att_sql = _table_sql(conn, "attendance").upper()
        exc_sql = _table_sql(conn, "excused").upper()
        clm_sql = _table_sql(conn, "claims").upper()

        if "PRIMARY KEY(CLASS_ID, ID)" not in stu_sql.replace(" ", ""):
            conn.executescript("""
                CREATE TABLE students_new(
                    id TEXT NOT NULL,
                    name TEXT NOT NULL,
                    pw_hash TEXT,
                    pw_salt TEXT,
                    class_id INTEGER NOT NULL DEFAULT 1,
                    PRIMARY KEY(class_id, id)
                );
                INSERT OR IGNORE INTO students_new(id, name, pw_hash, pw_salt, class_id)
                SELECT id, name, pw_hash, pw_salt, COALESCE(class_id, 1) FROM students;
                DROP TABLE students;
                ALTER TABLE students_new RENAME TO students;
            """)

        if "REFERENCES STUDENTS(ID)" in att_sql:
            conn.executescript("""
                CREATE TABLE attendance_new(
                    session_id INTEGER NOT NULL,
                    student_id TEXT NOT NULL,
                    crop TEXT,
                    claimed_by TEXT,
                    class_id INTEGER NOT NULL DEFAULT 1,
                    PRIMARY KEY(session_id, student_id),
                    FOREIGN KEY(session_id) REFERENCES sessions(id) ON DELETE CASCADE
                );
                INSERT OR IGNORE INTO attendance_new(session_id, student_id, crop, claimed_by, class_id)
                SELECT session_id, student_id, crop, claimed_by, COALESCE(class_id, 1) FROM attendance;
                DROP TABLE attendance;
                ALTER TABLE attendance_new RENAME TO attendance;
            """)

        if "REFERENCES STUDENTS(ID)" in exc_sql:
            conn.executescript("""
                CREATE TABLE excused_new(
                    session_id INTEGER NOT NULL,
                    student_id TEXT NOT NULL,
                    class_id INTEGER NOT NULL DEFAULT 1,
                    PRIMARY KEY(session_id, student_id),
                    FOREIGN KEY(session_id) REFERENCES sessions(id) ON DELETE CASCADE
                );
                INSERT OR IGNORE INTO excused_new(session_id, student_id, class_id)
                SELECT session_id, student_id, COALESCE(class_id, 1) FROM excused;
                DROP TABLE excused;
                ALTER TABLE excused_new RENAME TO excused;
            """)

        if "REFERENCES STUDENTS(ID)" in clm_sql:
            conn.executescript("""
                CREATE TABLE claims_new(
                    date TEXT NOT NULL,
                    class_code TEXT NOT NULL,
                    fid TEXT NOT NULL,
                    student_id TEXT NOT NULL,
                    claimed_by TEXT NOT NULL,
                    claimed_at TEXT NOT NULL,
                    class_id INTEGER NOT NULL DEFAULT 1,
                    PRIMARY KEY(date, class_code, fid),
                    UNIQUE(date, class_code, student_id)
                );
                INSERT OR IGNORE INTO claims_new(date, class_code, fid, student_id, claimed_by, claimed_at, class_id)
                SELECT date, class_code, fid, student_id, claimed_by, claimed_at, COALESCE(class_id, 1) FROM claims;
                DROP TABLE claims;
                ALTER TABLE claims_new RENAME TO claims;
            """)

        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


# ---------- Quản lý lớp học (Multi-class) ----------
def list_classes() -> list[dict]:
    with get_conn() as c:
        rows = c.execute(
            "SELECT id, code, name, created_at FROM classes ORDER BY id ASC"
        ).fetchall()
    return [dict(r) for r in rows]


def get_class(class_id: int = DEFAULT_CLASS_ID) -> dict | None:
    with get_conn() as c:
        r = c.execute(
            "SELECT id, code, name, created_at FROM classes WHERE id=?", (class_id,)
        ).fetchone()
    return dict(r) if r else None


def get_class_by_code(code: str) -> dict | None:
    if not code:
        return None
    with get_conn() as c:
        r = c.execute(
            "SELECT id, code, name, created_at FROM classes WHERE LOWER(code)=LOWER(?)",
            (code.strip(),),
        ).fetchone()
    return dict(r) if r else None


def create_class(code: str, name: str) -> dict:
    code_clean = code.strip()
    name_clean = name.strip()
    if get_class_by_code(code_clean):
        raise sqlite3.IntegrityError("Duplicate class code")
    now = datetime.now().isoformat(timespec="seconds")
    with get_conn() as c:
        cur = c.execute(
            "INSERT INTO classes(code, name, created_at) VALUES(?,?,?)",
            (code_clean, name_clean, now),
        )
        cid = int(cur.lastrowid)
    return {"id": cid, "code": code_clean, "name": name_clean, "created_at": now}


def _resolve_class(c, class_code=None, class_id: int | None = None) -> tuple[int, str, str]:
    """Trả về (class_id, class_code, class_name) chuẩn từ class_id hoặc class_code."""
    if class_id is not None:
        r = c.execute("SELECT id, code, name FROM classes WHERE id=?", (int(class_id),)).fetchone()
        if r:
            return int(r["id"]), r["code"], r["name"]
    if class_code is not None:
        if isinstance(class_code, int) or (isinstance(class_code, str) and class_code.isdigit()):
            r = c.execute("SELECT id, code, name FROM classes WHERE id=?", (int(class_code),)).fetchone()
            if r:
                return int(r["id"]), r["code"], r["name"]
        r = c.execute(
            "SELECT id, code, name FROM classes WHERE LOWER(code)=LOWER(?)",
            (str(class_code).strip(),),
        ).fetchone()
        if r:
            return int(r["id"]), r["code"], r["name"]
    r = c.execute("SELECT id, code, name FROM classes WHERE id=1").fetchone()
    if r:
        return int(r["id"]), r["code"], r["name"]
    return DEFAULT_CLASS_ID, str(class_code or DEFAULT_CLASS_CODE), DEFAULT_CLASS_NAME


# ---------- Mật khẩu / đăng nhập ----------
def _hash(pw, salt_hex):
    return hashlib.pbkdf2_hmac("sha256", pw.encode(), bytes.fromhex(salt_hex), 120_000).hex()


def _new_hash(pw):
    salt = secrets.token_hex(16)
    return _hash(pw, salt), salt


def ensure_teacher(username, password):
    with get_conn() as c:
        if c.execute("SELECT COUNT(*) FROM teachers").fetchone()[0] == 0:
            h, s = _new_hash(password)
            c.execute("INSERT INTO teachers(username, pw_hash, pw_salt) VALUES(?,?,?)",
                      (username, h, s))
            return True
    return False


def verify_teacher(username, password):
    with get_conn() as c:
        r = c.execute("SELECT pw_hash, pw_salt FROM teachers WHERE username=?",
                      (username,)).fetchone()
    if not r:
        return False
    return hmac.compare_digest(_hash(password, r["pw_salt"]), r["pw_hash"])


def set_teacher_password(username, pw):
    h, s = _new_hash(pw)
    with get_conn() as c:
        return c.execute("UPDATE teachers SET pw_hash=?, pw_salt=? WHERE username=?",
                         (h, s, username)).rowcount


def get_student(sid, class_id: int | None = None):
    """Tra cứu sinh viên không phân biệt hoa/thường của MSSV, trả về id chuẩn."""
    if not sid:
        return None
    with get_conn() as c:
        if class_id is not None:
            r = c.execute(
                "SELECT id, name, class_id FROM students WHERE LOWER(id)=LOWER(?) AND class_id=?",
                (sid.strip(), int(class_id)),
            ).fetchone()
        else:
            r = c.execute(
                "SELECT id, name, class_id FROM students WHERE LOWER(id)=LOWER(?) ORDER BY class_id ASC LIMIT 1",
                (sid.strip(),),
            ).fetchone()
    return dict(r) if r else None


def get_student_classes(sid: str) -> list[dict]:
    """Lấy danh sách các lớp mà sinh viên này thuộc về."""
    if not sid:
        return []
    with get_conn() as c:
        rows = c.execute(
            "SELECT cl.id, cl.code, cl.name FROM classes cl "
            "JOIN students s ON s.class_id = cl.id "
            "WHERE LOWER(s.id)=LOWER(?) ORDER BY cl.id ASC",
            (sid.strip(),),
        ).fetchall()
    return [dict(r) for r in rows]


def verify_student(sid, password):
    """
    Chưa đặt mật khẩu riêng (pw_hash NULL) thì mật khẩu mặc định = MSSV
    (hỗ trợ không phân biệt hoa/thường khi đăng nhập lần đầu trên điện thoại).
    """
    if not sid:
        return False
    with get_conn() as c:
        rows = c.execute(
            "SELECT id, pw_hash, pw_salt FROM students WHERE LOWER(id)=LOWER(?)",
            (sid.strip(),),
        ).fetchall()
    if not rows:
        return False
    for r in rows:
        if r["pw_hash"] is None:
            if hmac.compare_digest(password.strip().lower().encode(), r["id"].lower().encode()):
                return True
        else:
            if hmac.compare_digest(_hash(password, r["pw_salt"]), r["pw_hash"]):
                return True
    return False


def set_student_password(sid, pw, class_id: int | None = None):
    """pw=None: về lại mật khẩu mặc định (= MSSV)."""
    h, s = (None, None) if pw is None else _new_hash(pw)
    with get_conn() as c:
        if class_id is not None:
            return c.execute(
                "UPDATE students SET pw_hash=?, pw_salt=? WHERE LOWER(id)=LOWER(?) AND class_id=?",
                (h, s, sid.strip(), int(class_id)),
            ).rowcount
        return c.execute(
            "UPDATE students SET pw_hash=?, pw_salt=? WHERE LOWER(id)=LOWER(?)",
            (h, s, sid.strip()),
        ).rowcount


def create_token(role, user_id, days=7):
    tok = secrets.token_urlsafe(32)
    now = datetime.now()
    with get_conn() as c:
        c.execute("DELETE FROM tokens WHERE expires_at < ?", (now.isoformat(timespec="seconds"),))
        c.execute("INSERT INTO tokens(token, role, user_id, expires_at) VALUES(?,?,?,?)",
                  (tok, role, user_id, (now + timedelta(days=days)).isoformat(timespec="seconds")))
    return tok


def get_token(tok):
    with get_conn() as c:
        r = c.execute("SELECT role, user_id, expires_at FROM tokens WHERE token=?", (tok,)).fetchone()
        if not r:
            return None
        if r["expires_at"] < datetime.now().isoformat(timespec="seconds"):
            c.execute("DELETE FROM tokens WHERE token=?", (tok,))
            return None
    return {"role": r["role"], "user_id": r["user_id"]}


def delete_token(tok):
    with get_conn() as c:
        c.execute("DELETE FROM tokens WHERE token=?", (tok,))


# ---------- Sinh viên ----------
def list_students(class_id: int = DEFAULT_CLASS_ID):
    with get_conn() as c:
        rows = c.execute(
            "SELECT id, name FROM students WHERE class_id=? ORDER BY id",
            (int(class_id),),
        ).fetchall()
    return [dict(r) for r in rows]


def seed_students_if_empty(default_students, class_id: int = DEFAULT_CLASS_ID):
    with get_conn() as c:
        n = c.execute("SELECT COUNT(*) FROM students WHERE class_id=?", (int(class_id),)).fetchone()[0]
    if n == 0:
        merge_students(default_students, class_id=class_id)


def add_student(sid, name, class_id: int = DEFAULT_CLASS_ID):
    """Ném sqlite3.IntegrityError nếu MSSV đã tồn tại trong lớp (kể cả khác hoa/thường)."""
    if get_student(sid, class_id=class_id):
        raise sqlite3.IntegrityError("Duplicate student id")
    with get_conn() as c:
        c.execute(
            "INSERT INTO students(id, name, class_id) VALUES(?,?,?)",
            (sid, name, int(class_id)),
        )


def update_student(sid, name, class_id: int = DEFAULT_CLASS_ID):
    with get_conn() as c:
        cur = c.execute(
            "UPDATE students SET name=? WHERE LOWER(id)=LOWER(?) AND class_id=?",
            (name, sid, int(class_id)),
        )
        return cur.rowcount


def delete_student(sid, class_id: int = DEFAULT_CLASS_ID):
    """Xoá luôn lịch sử điểm danh + lựa chọn khuôn mặt của SV này trong lớp."""
    stu = get_student(sid, class_id=class_id)
    if not stu:
        return 0
    canonical_id = stu["id"]
    with get_conn() as c:
        c.execute(
            "DELETE FROM attendance WHERE LOWER(student_id)=LOWER(?) AND (class_id=? OR session_id IN (SELECT id FROM sessions WHERE class_id=?))",
            (canonical_id, int(class_id), int(class_id)),
        )
        c.execute(
            "DELETE FROM excused WHERE LOWER(student_id)=LOWER(?) AND (class_id=? OR session_id IN (SELECT id FROM sessions WHERE class_id=?))",
            (canonical_id, int(class_id), int(class_id)),
        )
        c.execute(
            "DELETE FROM claims WHERE LOWER(student_id)=LOWER(?) AND class_id=?",
            (canonical_id, int(class_id)),
        )
        cur = c.execute(
            "DELETE FROM students WHERE LOWER(id)=LOWER(?) AND class_id=?",
            (canonical_id, int(class_id)),
        )
        return cur.rowcount


def merge_students(students, class_id: int = DEFAULT_CLASS_ID):
    """Thêm SV mới, cập nhật tên nếu MSSV đã có trong lớp. Không xoá ai, không đụng mật khẩu."""
    cid = int(class_id)
    with get_conn() as c:
        for s in students:
            existing = c.execute(
                "SELECT id FROM students WHERE LOWER(id)=LOWER(?) AND class_id=?",
                (s["id"], cid),
            ).fetchone()
            if existing:
                c.execute(
                    "UPDATE students SET name=? WHERE id=? AND class_id=?",
                    (s["name"], existing["id"], cid),
                )
            else:
                c.execute(
                    "INSERT INTO students(id, name, class_id) VALUES(?,?,?)",
                    (s["id"], s["name"], cid),
                )


# ---------- Quản lý file ảnh đang được tham chiếu ----------
def referenced_upload_files() -> set[str]:
    """Tập tất cả tên file .jpg trong uploads còn đang dùng bởi rolls hoặc attendance."""
    used: set[str] = set()
    with get_conn() as c:
        for r in c.execute("SELECT image_id, faces_json FROM rolls").fetchall():
            used.add(f"{r['image_id']}.jpg")
            try:
                for f in json.loads(r["faces_json"]):
                    if f.get("crop"):
                        used.add(f["crop"])
            except Exception:
                pass
        for r in c.execute("SELECT crop FROM attendance WHERE crop IS NOT NULL").fetchall():
            if r["crop"]:
                used.add(r["crop"])
    return used


# ---------- Roll: ảnh + khung + lựa chọn ----------
def get_roll(date, class_code=None, class_id: int | None = None):
    with get_conn() as c:
        cid, ccode, _ = _resolve_class(c, class_code, class_id)
        r = c.execute(
            "SELECT * FROM rolls WHERE date=? AND (class_id=? OR class_code=?)",
            (date, cid, ccode),
        ).fetchone()
        if not r:
            return None
        claims = {
            x["fid"]: {"student_id": x["student_id"], "claimed_by": x["claimed_by"],
                       "claimed_at": x["claimed_at"]}
            for x in c.execute(
                "SELECT fid, student_id, claimed_by, claimed_at FROM claims "
                "WHERE date=? AND (class_id=? OR class_code=?)", (date, cid, ccode))
        }
    return {"date": r["date"], "class_id": r["class_id"] or cid, "class_code": r["class_code"],
            "image_id": r["image_id"], "width": r["width"],
            "height": r["height"], "faces": json.loads(r["faces_json"]),
            "is_open": bool(r["is_open"]), "rev": r["rev"], "claims": claims}


def latest_roll(class_code=None, class_id: int | None = None):
    with get_conn() as c:
        cid, ccode, _ = _resolve_class(c, class_code, class_id)
        r = c.execute(
            "SELECT date FROM rolls WHERE (class_id=? OR class_code=?) ORDER BY date DESC LIMIT 1",
            (cid, ccode),
        ).fetchone()
    return get_roll(r["date"], class_code=ccode, class_id=cid) if r else None


def list_roll_dates(class_code=None, class_id: int | None = None):
    with get_conn() as c:
        cid, ccode, _ = _resolve_class(c, class_code, class_id)
        rows = c.execute(
            "SELECT date, is_open FROM rolls WHERE (class_id=? OR class_code=?) ORDER BY date DESC",
            (cid, ccode),
        ).fetchall()
    return [{"date": r["date"], "is_open": bool(r["is_open"])} for r in rows]


def create_roll(date, class_code, image_id, width, height, faces, class_id: int | None = None):
    now = datetime.now().isoformat(timespec="seconds")
    with get_conn() as c:
        cid, ccode, _ = _resolve_class(c, class_code, class_id)
        c.execute("DELETE FROM claims WHERE date=? AND (class_id=? OR class_code=?)", (date, cid, ccode))
        c.execute("DELETE FROM rolls WHERE date=? AND (class_id=? OR class_code=?)", (date, cid, ccode))
        c.execute(
            "INSERT OR REPLACE INTO rolls(date, class_code, image_id, width, height, "
            "faces_json, is_open, rev, created_at, class_id) VALUES(?,?,?,?,?,?,1,0,?,?)",
            (date, ccode, image_id, width, height, json.dumps(faces), now, cid))


def update_roll_faces(date, class_code, faces, class_id: int | None = None):
    fids = [f["fid"] for f in faces]
    with get_conn() as c:
        cid, ccode, _ = _resolve_class(c, class_code, class_id)
        c.execute(
            "UPDATE rolls SET faces_json=?, rev=rev+1 WHERE date=? AND (class_id=? OR class_code=?)",
            (json.dumps(faces), date, cid, ccode),
        )
        if fids:
            q = ",".join("?" * len(fids))
            c.execute(
                f"DELETE FROM claims WHERE date=? AND (class_id=? OR class_code=?) AND fid NOT IN ({q})",
                [date, cid, ccode, *fids],
            )
        else:
            c.execute("DELETE FROM claims WHERE date=? AND (class_id=? OR class_code=?)", (date, cid, ccode))


def set_roll_open(date, class_code, is_open, class_id: int | None = None):
    with get_conn() as c:
        cid, ccode, _ = _resolve_class(c, class_code, class_id)
        return c.execute(
            "UPDATE rolls SET is_open=? WHERE date=? AND (class_id=? OR class_code=?)",
            (1 if is_open else 0, date, cid, ccode),
        ).rowcount


def set_claim(date, class_code, fid, student_id, claimed_by, class_id: int | None = None):
    """Gán SV vào khung (GV). Mỗi khung 1 SV, mỗi SV 1 khung."""
    now = datetime.now().isoformat(timespec="seconds")
    with get_conn() as c:
        cid, ccode, _ = _resolve_class(c, class_code, class_id)
        c.execute(
            "DELETE FROM claims WHERE date=? AND (class_id=? OR class_code=?) AND (fid=? OR student_id=?)",
            (date, cid, ccode, fid, student_id),
        )
        c.execute(
            "INSERT INTO claims(date, class_code, fid, student_id, claimed_by, claimed_at, class_id) "
            "VALUES(?,?,?,?,?,?,?)",
            (date, ccode, fid, student_id, claimed_by, now, cid),
        )


def clear_claim(date, class_code, fid, class_id: int | None = None):
    with get_conn() as c:
        cid, ccode, _ = _resolve_class(c, class_code, class_id)
        c.execute(
            "DELETE FROM claims WHERE date=? AND (class_id=? OR class_code=?) AND fid=?",
            (date, cid, ccode, fid),
        )


def clear_student_claim(date, class_code, student_id, class_id: int | None = None):
    with get_conn() as c:
        cid, ccode, _ = _resolve_class(c, class_code, class_id)
        return c.execute(
            "DELETE FROM claims WHERE date=? AND (class_id=? OR class_code=?) AND student_id=?",
            (date, cid, ccode, student_id),
        ).rowcount


def student_claim(date, class_code, fid, student_id, class_id: int | None = None):
    """SV tự chọn mặt. Trả 'ok' hoặc 'taken' (khung đã có người khác)."""
    now = datetime.now().isoformat(timespec="seconds")
    with get_conn() as c:
        cid, ccode, _ = _resolve_class(c, class_code, class_id)
        c.execute("BEGIN IMMEDIATE")
        r = c.execute(
            "SELECT student_id FROM claims WHERE date=? AND (class_id=? OR class_code=?) AND fid=?",
            (date, cid, ccode, fid),
        ).fetchone()
        if r and r["student_id"] != student_id:
            return "taken"
        c.execute(
            "DELETE FROM claims WHERE date=? AND (class_id=? OR class_code=?) AND student_id=?",
            (date, cid, ccode, student_id),
        )
        c.execute(
            "INSERT INTO claims(date, class_code, fid, student_id, claimed_by, claimed_at, class_id) "
            "VALUES(?,?,?,?,?,?,?)",
            (date, ccode, fid, student_id, "student", now, cid),
        )
    return "ok"


# ---------- Buổi điểm danh ----------
def upsert_session(date, class_code, items, class_id: int | None = None):
    """items: [{student_id, crop, claimed_by}]"""
    now = datetime.now().isoformat(timespec="seconds")
    with get_conn() as c:
        cid, ccode, _ = _resolve_class(c, class_code, class_id)
        row = c.execute(
            "SELECT id FROM sessions WHERE date=? AND (class_id=? OR class_code=?)",
            (date, cid, ccode),
        ).fetchone()
        if row:
            sid = row["id"]
            c.execute("DELETE FROM attendance WHERE session_id=?", (sid,))
            c.execute("UPDATE sessions SET created_at=?, class_id=?, class_code=? WHERE id=?", (now, cid, ccode, sid))
        else:
            cur = c.execute(
                "INSERT INTO sessions(date, class_code, created_at, class_id) VALUES(?,?,?,?)",
                (date, ccode, now, cid),
            )
            sid = cur.lastrowid
        c.executemany(
            "INSERT INTO attendance(session_id, student_id, crop, claimed_by, class_id) VALUES(?,?,?,?,?)",
            [(sid, i["student_id"], i.get("crop"), i.get("claimed_by"), cid) for i in items],
        )
        # đã có mặt thì không thể "vắng có phép"
        c.executemany(
            "DELETE FROM excused WHERE session_id=? AND student_id=?",
            [(sid, i["student_id"]) for i in items],
        )
    return sid


def list_sessions(class_code=None, class_id: int | None = None):
    with get_conn() as c:
        if class_code is not None or class_id is not None:
            cid, ccode, _ = _resolve_class(c, class_code, class_id)
            rows = c.execute(
                "SELECT * FROM sessions WHERE (class_id=? OR class_code=?) ORDER BY date DESC",
                (cid, ccode),
            ).fetchall()
        else:
            rows = c.execute("SELECT * FROM sessions ORDER BY date DESC").fetchall()
    return [dict(r) for r in rows]


def get_session_detail(date, class_code=None, class_id: int | None = None):
    with get_conn() as c:
        cid, ccode, _ = _resolve_class(c, class_code, class_id)
        s = c.execute(
            "SELECT * FROM sessions WHERE date=? AND (class_id=? OR class_code=?)",
            (date, cid, ccode),
        ).fetchone()
        if not s:
            return None
        present = [dict(r) for r in c.execute(
            "SELECT student_id, crop, claimed_by FROM attendance WHERE session_id=?",
            (s["id"],)).fetchall()]
        excused = [r["student_id"] for r in c.execute(
            "SELECT student_id FROM excused WHERE session_id=?", (s["id"],)).fetchall()]
    return {"id": s["id"], "date": s["date"], "class_code": s["class_code"],
            "class_id": s["class_id"] or cid,
            "created_at": s["created_at"],
            "present_ids": [p["student_id"] for p in present],
            "present_items": present, "excused_ids": excused}


def set_excused(date, class_code, student_id, flag, class_id: int | None = None):
    """Trả 'ok' | 'nosession' | 'present'."""
    with get_conn() as c:
        cid, ccode, _ = _resolve_class(c, class_code, class_id)
    stu = get_student(student_id, class_id=cid)
    canonical_id = stu["id"] if stu else student_id
    with get_conn() as c:
        s = c.execute(
            "SELECT id FROM sessions WHERE date=? AND (class_id=? OR class_code=?)",
            (date, cid, ccode),
        ).fetchone()
        if not s:
            return "nosession"
        if c.execute("SELECT 1 FROM attendance WHERE session_id=? AND student_id=?",
                     (s["id"], canonical_id)).fetchone():
            return "present"
        if flag:
            c.execute(
                "INSERT OR IGNORE INTO excused(session_id, student_id, class_id) VALUES(?,?,?)",
                (s["id"], canonical_id, cid),
            )
        else:
            c.execute("DELETE FROM excused WHERE session_id=? AND student_id=?",
                      (s["id"], canonical_id))
    return "ok"


def delete_session(date, class_code=None, class_id: int | None = None):
    with get_conn() as c:
        cid, ccode, _ = _resolve_class(c, class_code, class_id)
        c.execute("DELETE FROM sessions WHERE date=? AND (class_id=? OR class_code=?)", (date, cid, ccode))
        c.execute("DELETE FROM claims WHERE date=? AND (class_id=? OR class_code=?)", (date, cid, ccode))
        c.execute("DELETE FROM rolls WHERE date=? AND (class_id=? OR class_code=?)", (date, cid, ccode))


def student_history(student_id, class_code=None, class_id: int | None = None):
    with get_conn() as c:
        cid, ccode, _ = _resolve_class(c, class_code, class_id)
    stu = get_student(student_id, class_id=cid)
    canonical_id = stu["id"] if stu else student_id
    with get_conn() as c:
        rows = c.execute(
            "SELECT s.date, a.crop, a.claimed_by, "
            "(a.student_id IS NOT NULL) AS present, (e.student_id IS NOT NULL) AS excused "
            "FROM sessions s "
            "LEFT JOIN attendance a ON a.session_id=s.id AND a.student_id=? "
            "LEFT JOIN excused e ON e.session_id=s.id AND e.student_id=? "
            "WHERE (s.class_id=? OR s.class_code=?) ORDER BY s.date DESC",
            (canonical_id, canonical_id, cid, ccode)).fetchall()
    out = []
    for r in rows:
        status = "present" if r["present"] else "excused" if r["excused"] else "absent"
        out.append({"date": r["date"], "status": status, "crop": r["crop"],
                    "claimed_by": r["claimed_by"]})
    return out


def _ban_status(absent_pct: float) -> str:
    if absent_pct > 20:
        return "banned"
    if absent_pct > 15:
        return "warning"
    return "ok"


def list_class_dates_summary(class_code=None, class_id: int | None = None) -> list[dict]:
    """Liệt kê tất cả các ngày đã có ảnh (rolls) hoặc đã lưu buổi (sessions) của lớp để tô sáng lịch."""
    with get_conn() as c:
        cid, ccode, _ = _resolve_class(c, class_code, class_id)
        rolls = {
            r["date"]: {"is_open": bool(r["is_open"]), "faces_count": len(json.loads(r["faces_json"]))}
            for r in c.execute(
                "SELECT date, is_open, faces_json FROM rolls WHERE (class_id=? OR class_code=?)",
                (cid, ccode),
            ).fetchall()
        }
        sess_rows = c.execute(
            "SELECT s.id, s.date, (SELECT COUNT(*) FROM attendance a WHERE a.session_id=s.id) AS present_count "
            "FROM sessions s WHERE (s.class_id=? OR s.class_code=?)",
            (cid, ccode),
        ).fetchall()
        sessions = {r["date"]: {"present_count": r["present_count"]} for r in sess_rows}

    all_dates = sorted(set(rolls.keys()) | set(sessions.keys()), reverse=True)
    out = []
    for d in all_dates:
        r = rolls.get(d)
        s = sessions.get(d)
        out.append({
            "date": d,
            "has_session": s is not None,
            "has_roll": r is not None,
            "is_open": r["is_open"] if r else False,
            "faces_count": r["faces_count"] if r else 0,
            "present_count": s["present_count"] if s else 0,
        })
    return out


def student_dashboard(student_id: str, class_code=None, class_id: int | None = None) -> dict:
    """Thống kê chuyên cần cá nhân cho giao diện Sinh viên (ngưỡng vắng 20% cấm thi)."""
    with get_conn() as c:
        cid, ccode, cname = _resolve_class(c, class_code, class_id)
    stu = get_student(student_id, class_id=cid)
    canonical_id = stu["id"] if stu else student_id
    hist = student_history(canonical_id, class_code=ccode, class_id=cid)
    total = len(hist)
    present = sum(1 for h in hist if h["status"] == "present")
    excused = sum(1 for h in hist if h["status"] == "excused")
    unexcused = sum(1 for h in hist if h["status"] == "absent")
    absent_total = excused + unexcused
    weighted_absent = unexcused + 0.5 * excused
    absent_pct = round(weighted_absent / total * 100, 1) if total > 0 else 0.0
    attend_pct = round(max(0.0, 100.0 - absent_pct), 1) if total > 0 else 0.0
    ban_status = _ban_status(absent_pct)
    # Số buổi vắng không phép tối đa có thể nghỉ thêm (tính trên tổng buổi hiện tại hoặc dự kiến)
    max_allowed_weighted = total * 0.20
    remaining_absent = max(0.0, round(max_allowed_weighted - weighted_absent, 1)) if total > 0 else 0.0

    return {
        "class_id": cid,
        "class_code": ccode,
        "class_name": cname,
        "student_id": canonical_id,
        "student_name": stu["name"] if stu else canonical_id,
        "total_sessions": total,
        "present": present,
        "excused": excused,
        "unexcused": unexcused,
        "absent_total": absent_total,
        "weighted_absent": round(weighted_absent, 1),
        "absent_pct": absent_pct,
        "attend_pct": attend_pct,
        "ban_status": ban_status,
        "remaining_absent": remaining_absent,
        "history": [{"date": h["date"], "status": h["status"]} for h in hist],
    }


def dashboard_stats(class_code=None, class_id: int | None = None):
    """Tỉ lệ chuyên cần & Tỉ lệ vắng (vắng có phép tính nhẹ 0.5, >20% vắng = Cấm thi)."""
    EXCUSED_WEIGHT = 0.5
    with get_conn() as c:
        cid, ccode, cname = _resolve_class(c, class_code, class_id)
        sessions = c.execute(
            "SELECT id, date FROM sessions WHERE (class_id=? OR class_code=?) ORDER BY date",
            (cid, ccode)).fetchall()
        students = c.execute(
            "SELECT id, name FROM students WHERE class_id=? ORDER BY id",
            (cid,),
        ).fetchall()
        pres_by_sess = {r[0]: r[1] for r in c.execute(
            "SELECT a.session_id, COUNT(*) FROM attendance a JOIN sessions s ON s.id=a.session_id "
            "WHERE (s.class_id=? OR s.class_code=?) GROUP BY a.session_id", (cid, ccode))}
        exc_by_sess = {r[0]: r[1] for r in c.execute(
            "SELECT e.session_id, COUNT(*) FROM excused e JOIN sessions s ON s.id=e.session_id "
            "WHERE (s.class_id=? OR s.class_code=?) GROUP BY e.session_id", (cid, ccode))}
        pres_by_stu = {r[0]: r[1] for r in c.execute(
            "SELECT a.student_id, COUNT(*) FROM attendance a JOIN sessions s ON s.id=a.session_id "
            "WHERE (s.class_id=? OR s.class_code=?) GROUP BY a.student_id", (cid, ccode))}
        exc_by_stu = {r[0]: r[1] for r in c.execute(
            "SELECT e.student_id, COUNT(*) FROM excused e JOIN sessions s ON s.id=e.session_id "
            "WHERE (s.class_id=? OR s.class_code=?) GROUP BY e.student_id", (cid, ccode))}

    n_sess, n_stu = len(sessions), len(students)
    total_present = sum(pres_by_sess.values())
    total_excused = sum(exc_by_sess.values())

    per_student = []
    for r in students:
        cnt = pres_by_stu.get(r["id"], 0)
        exc = exc_by_stu.get(r["id"], 0)
        unexc = max(0, n_sess - cnt - exc)
        if n_sess == 0:
            pct = 0
            absent_pct = 0
        else:
            pct = round((cnt + EXCUSED_WEIGHT * exc) / n_sess * 100)
            absent_pct = round((unexc + EXCUSED_WEIGHT * exc) / n_sess * 100)
        per_student.append({
            "id": r["id"],
            "name": r["name"],
            "count": cnt,
            "excused": exc,
            "unexcused": unexc,
            "total": n_sess,
            "pct": pct,
            "absent_pct": absent_pct,
            "ban_status": _ban_status(absent_pct),
        })

    sessions_summary = []
    for s in sessions:
        pc = pres_by_sess.get(s["id"], 0)
        ec = exc_by_sess.get(s["id"], 0)
        sessions_summary.append({
            "date": s["date"], "present": pc, "excused": ec,
            "absent": max(0, n_stu - pc), "total": n_stu,
            "pct": round((pc + EXCUSED_WEIGHT * ec) / n_stu * 100) if n_stu > 0 else 0,
        })

    today = datetime.now().strftime("%Y-%m-%d")
    today_present = None
    for s in sessions:
        if s["date"] == today:
            today_present = pres_by_sess.get(s["id"], 0)
            break

    return {
        "class_id": cid,
        "class_code": ccode,
        "class_name": cname,
        "total_students": n_stu,
        "total_sessions": n_sess,
        "total_present_all": total_present,
        "total_excused_all": total_excused,
        "total_absent_all": max(0, n_sess * n_stu - total_present),
        "avg_present_per_session": round(total_present / n_sess, 1) if n_sess else 0,
        "today_present": today_present,
        "today": today,
        "sessions": [s["date"] for s in sessions],
        "sessions_summary": sessions_summary,
        "per_student": per_student,
    }


def attendance_matrix(class_code=None, class_id: int | None = None):
    """Ma trận điểm danh phục vụ xuất báo cáo CSV / Excel."""
    EXCUSED_WEIGHT = 0.5
    with get_conn() as c:
        cid, ccode, _ = _resolve_class(c, class_code, class_id)
        sessions = [dict(r) for r in c.execute(
            "SELECT id, date FROM sessions WHERE (class_id=? OR class_code=?) ORDER BY date",
            (cid, ccode)).fetchall()]
        students = [dict(r) for r in c.execute(
            "SELECT id, name FROM students WHERE class_id=? ORDER BY id",
            (cid,),
        ).fetchall()]
        present_pairs = {(r[0], r[1]) for r in c.execute(
            "SELECT a.session_id, a.student_id FROM attendance a "
            "JOIN sessions s ON s.id=a.session_id WHERE (s.class_id=? OR s.class_code=?)",
            (cid, ccode)).fetchall()}
        excused_pairs = {(r[0], r[1]) for r in c.execute(
            "SELECT e.session_id, e.student_id FROM excused e "
            "JOIN sessions s ON s.id=e.session_id WHERE (s.class_id=? OR s.class_code=?)",
            (cid, ccode)).fetchall()}

    n_sess = len(sessions)
    rows = []
    for st in students:
        sid = st["id"]
        cells = []
        cnt_p, cnt_e, cnt_a = 0, 0, 0
        for s in sessions:
            pair = (s["id"], sid)
            if pair in present_pairs:
                cells.append("Có mặt")
                cnt_p += 1
            elif pair in excused_pairs:
                cells.append("Có phép")
                cnt_e += 1
            else:
                cells.append("Vắng")
                cnt_a += 1
        pct = round((cnt_p + EXCUSED_WEIGHT * cnt_e) / n_sess * 100) if n_sess else 0
        rows.append({
            "id": sid,
            "name": st["name"],
            "cells": cells,
            "present": cnt_p,
            "excused": cnt_e,
            "unexcused": cnt_a,
            "total": n_sess,
            "pct": pct,
            "note": "Tốt" if pct >= 80 else "Cần chú ý",
        })
    return {"dates": [s["date"] for s in sessions], "rows": rows}


# ---------- Kho tri thức RAG & Cài đặt ----------
def list_knowledge_docs(class_code: str | None = None, class_id: int | None = None) -> list[dict]:
    with get_conn() as c:
        cid, ccode, _ = _resolve_class(c, class_code, class_id)
        rows = c.execute(
            "SELECT id, class_code, class_id, title, content, created_at "
            "FROM knowledge_docs WHERE (class_id=? OR class_code=?) ORDER BY id DESC",
            (cid, ccode),
        ).fetchall()
    return [dict(r) for r in rows]


def add_knowledge_doc(class_code: str, title: str, content: str, class_id: int | None = None) -> int:
    now = datetime.now().isoformat(timespec="seconds")
    with get_conn() as c:
        cid, ccode, _ = _resolve_class(c, class_code, class_id)
        cur = c.execute(
            "INSERT INTO knowledge_docs(class_code, title, content, created_at, class_id) VALUES(?,?,?,?,?)",
            (ccode, title.strip(), content.strip(), now, cid),
        )
        return int(cur.lastrowid)


def delete_knowledge_doc(doc_id: int, class_code: str | None = None, class_id: int | None = None) -> int:
    with get_conn() as c:
        cid, ccode, _ = _resolve_class(c, class_code, class_id)
        return c.execute(
            "DELETE FROM knowledge_docs WHERE id=? AND (class_id=? OR class_code=?)",
            (doc_id, cid, ccode),
        ).rowcount


def get_settings() -> dict[str, str]:
    with get_conn() as c:
        rows = c.execute("SELECT key, value FROM app_settings").fetchall()
    return {r["key"]: r["value"] for r in rows}


def set_settings(mapping: dict[str, str]):
    with get_conn() as c:
        for k, v in mapping.items():
            c.execute(
                "INSERT INTO app_settings(key, value) VALUES(?,?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (k, v),
            )
