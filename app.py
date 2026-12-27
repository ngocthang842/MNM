import atexit
import base64
import csv
import io
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
import unicodedata
import urllib.request
import uuid
import xml.etree.ElementTree as ET
import zipfile
from datetime import date as _date
from pathlib import Path

import cv2
import numpy as np
from fastapi import (Depends, FastAPI, File, Form, HTTPException, Request,
                     Response, UploadFile)
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, RedirectResponse, StreamingResponse
from pydantic import BaseModel, Field

import db
import rag
import recognizer
from detector import get_detector

BASE = Path(__file__).parent
STATIC = BASE / "static"
DATA_DIR = db.DATA_DIR
UPLOADS = DATA_DIR / "uploads"
UPLOADS.mkdir(parents=True, exist_ok=True)
PUBLIC_URL_FILE = DATA_DIR / "public_url.txt"
CF_TUNNEL_CFG_FILE = DATA_DIR / "cf_tunnel.json"
NGROK_CFG_FILE = DATA_DIR / "ngrok.json"

CLASS_CODE = "MNM-01"
CLASS_NAME = "Lớp · Mã nguồn mở"

ADMIN_USER = os.environ.get("DIEMDANH_ADMIN_USER", "admin")
ADMIN_PASS = os.environ.get("DIEMDANH_ADMIN_PASSWORD", "admin123")

DEFAULT_STUDENTS = [
    {"id": "SV01", "name": "Nguyễn Văn An"},
    {"id": "SV02", "name": "Trần Thị Bích"},
    {"id": "SV03", "name": "Lê Minh Châu"},
    {"id": "SV04", "name": "Phạm Quốc Dũng"},
    {"id": "SV05", "name": "Đặng Ngọc Thắng"},
    {"id": "SV06", "name": "Hoàng Thu Hà"},
    {"id": "SV07", "name": "Vũ Đức Huy"},
    {"id": "SV08", "name": "Bùi Khánh Linh"},
    {"id": "SV09", "name": "Ngô Thanh Nam"},
    {"id": "SV10", "name": "Đỗ Mai Phương"},
]

db.init_db()
db.seed_students_if_empty(DEFAULT_STUDENTS, class_id=1)
if db.ensure_teacher(ADMIN_USER, ADMIN_PASS) and ADMIN_PASS == "admin123":
    print(f"[!] Đã tạo tài khoản giáo viên '{ADMIN_USER}' với mật khẩu mặc định 'admin123'. "
          f"Hãy đăng nhập và đổi mật khẩu ngay.")


def _class_upload_dir(class_id: int = 1) -> Path:
    """Thư mục lưu ảnh/crop khuôn mặt được cô lập riêng cho từng class_id."""
    d = UPLOADS / f"class_{int(class_id)}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _migrate_upload_files():
    """Sao chép ảnh cũ ở thư mục gốc data/uploads/ vào data/uploads/class_1/ để cô lập dữ liệu lớp MNM-01."""
    c1 = _class_upload_dir(1)
    for p in UPLOADS.glob("*.jpg"):
        target = c1 / p.name
        if not target.exists():
            try:
                shutil.copy2(p, target)
            except Exception:
                pass


_migrate_upload_files()

app = FastAPI(title="Điểm danh khuôn mặt AI + Trợ lý RAG")

COOKIE = "dd_session"
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
FID_RE = re.compile(r"^[0-9a-f]{4,16}$")
MIN_BOX = 12


def _get_class_or_404(class_id: int = 1) -> dict:
    cls = db.get_class(class_id)
    if not cls:
        raise HTTPException(404, f"Không tìm thấy lớp học (class_id={class_id})")
    return cls


def _cleanup_uploads():
    """Dọn các file ảnh .jpg mồ côi không còn được tham chiếu bởi bất kỳ roll hay buổi học nào."""
    keep = db.referenced_upload_files()
    for p in UPLOADS.glob("*.jpg"):
        if p.name not in keep:
            p.unlink(missing_ok=True)
    for sub in UPLOADS.glob("class_*"):
        if sub.is_dir():
            for p in sub.glob("*.jpg"):
                if p.name not in keep:
                    p.unlink(missing_ok=True)


def _resolve_upload_file(name: str, class_id: int | None = None) -> Path | None:
    """Tìm file ảnh trong thư mục cô lập class_{class_id} hoặc fallback thư mục gốc."""
    if class_id is not None:
        p = _class_upload_dir(class_id) / name
        if p.exists():
            return p
    p_root = UPLOADS / name
    if p_root.exists():
        return p_root
    for sub in UPLOADS.glob("class_*"):
        if sub.is_dir():
            cand = sub / name
            if cand.exists():
                return cand
    return None


# ---------- Xác thực ----------
def _user_or_none(request: Request):
    tok = request.cookies.get(COOKIE)
    u = db.get_token(tok) if tok else None
    # phiên của sinh viên đã bị xoá khỏi danh sách: coi như chưa đăng nhập
    if u and u["role"] == "student" and not db.get_student(u["user_id"]):
        db.delete_token(tok)
        return None
    return u


def current_user(request: Request):
    u = _user_or_none(request)
    if not u:
        raise HTTPException(401, "Chưa đăng nhập hoặc phiên đã hết hạn")
    if u["role"] == "student" and not db.get_student(u["user_id"]):
        raise HTTPException(401, "Tài khoản không còn tồn tại")
    return u


def teacher_only(u=Depends(current_user)):
    if u["role"] != "teacher":
        raise HTTPException(403, "Chỉ giáo viên được dùng chức năng này")
    return u


def student_only(u=Depends(current_user)):
    if u["role"] != "student":
        raise HTTPException(403, "Chỉ sinh viên được dùng chức năng này")
    return u


FAILS: dict = {}


def _throttled(key):
    now = time.time()
    # Dọn dẹp định kỳ các khoá hết hạn để tránh rò rỉ bộ nhớ
    if len(FAILS) > 200:
        expired = [k for k, v in FAILS.items() if not v or now - v[-1] >= 300]
        for k in expired:
            FAILS.pop(k, None)
    lst = [t for t in FAILS.get(key, []) if now - t < 300]
    if lst:
        FAILS[key] = lst
    else:
        FAILS.pop(key, None)
    return len(lst) >= 8


class LoginBody(BaseModel):
    username: str
    password: str


def _client_ip(request: Request) -> str:
    """Lấy IP thực của người dùng khi chạy qua Cloudflare Tunnel hoặc Reverse Proxy Cloud."""
    cf_ip = request.headers.get("cf-connecting-ip")
    if cf_ip:
        return cf_ip.strip()
    xff = request.headers.get("x-forwarded-for")
    if xff:
        return xff.split(",")[0].strip()
    return request.client.host if request.client else "?"


def _is_https(request: Request) -> bool:
    proto = (request.headers.get("x-forwarded-proto") or request.url.scheme or "").lower()
    return "https" in proto


@app.post("/api/auth/login")
def login(body: LoginBody, request: Request, response: Response):
    username = body.username.strip()
    key = (_client_ip(request), username.lower())
    if _throttled(key):
        raise HTTPException(429, "Đăng nhập sai quá nhiều lần, thử lại sau 5 phút")
    role = None
    canonical_user = username
    if db.verify_teacher(username, body.password):
        role = "teacher"
    elif db.verify_student(username, body.password):
        role = "student"
        st = db.get_student(username)
        if st:
            canonical_user = st["id"]
    if not role:
        FAILS.setdefault(key, []).append(time.time())
        raise HTTPException(401, "Sai tài khoản hoặc mật khẩu")
    FAILS.pop(key, None)
    tok = db.create_token(role, canonical_user)
    response.set_cookie(
        COOKIE,
        tok,
        httponly=True,
        samesite="lax",
        secure=_is_https(request),
        max_age=7 * 86400,
    )
    return {"ok": True, "role": role}


@app.post("/api/auth/logout")
def logout(request: Request, response: Response):
    tok = request.cookies.get(COOKIE)
    if tok:
        db.delete_token(tok)
    response.delete_cookie(COOKIE)
    return {"ok": True}


@app.get("/api/auth/me")
def me(class_id: int = 1, u=Depends(current_user)):
    cls = db.get_class(class_id) or db.get_class(1) or {
        "id": 1, "code": CLASS_CODE, "name": CLASS_NAME
    }
    if u["role"] == "teacher":
        return {
            "role": "teacher",
            "id": u["user_id"],
            "name": u["user_id"],
            "class_id": cls["id"],
            "class_code": cls["code"],
            "class_name": cls["name"],
        }
    stu_classes = db.get_student_classes(u["user_id"])
    active_cls = next((c for c in stu_classes if c["id"] == class_id), None) or (
        stu_classes[0] if stu_classes else cls
    )
    s = db.get_student(u["user_id"], class_id=active_cls["id"]) or db.get_student(u["user_id"])
    return {
        "role": "student",
        "id": s["id"],
        "name": s["name"],
        "class_id": active_cls["id"],
        "class_code": active_cls["code"],
        "class_name": active_cls["name"],
        "classes": stu_classes,
    }


class PwBody(BaseModel):
    old_password: str
    new_password: str


@app.post("/api/auth/change-password")
def change_password(body: PwBody, u=Depends(current_user)):
    if len(body.new_password) < 6:
        raise HTTPException(400, "Mật khẩu mới phải từ 6 ký tự")
    if u["role"] == "teacher":
        if not db.verify_teacher(u["user_id"], body.old_password):
            raise HTTPException(400, "Mật khẩu hiện tại không đúng")
        db.set_teacher_password(u["user_id"], body.new_password)
    else:
        if not db.verify_student(u["user_id"], body.old_password):
            raise HTTPException(400, "Mật khẩu hiện tại không đúng")
        db.set_student_password(u["user_id"], body.new_password)
    return {"ok": True}


_TUNNEL_PROC: subprocess.Popen | None = None
_TUNNEL_LOCK = threading.Lock()
CF_TRY_RE = re.compile(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com")
LHR_TRY_RE = re.compile(r"https://[a-zA-Z0-9.-]+\.lhr\.life")


def _stop_tunnel_proc():
    global _TUNNEL_PROC
    if _TUNNEL_PROC is not None and _TUNNEL_PROC.poll() is None:
        try:
            _TUNNEL_PROC.terminate()
        except Exception:
            pass
    _TUNNEL_PROC = None


atexit.register(_stop_tunnel_proc)


def _ensure_cloudflared_bin() -> Path | None:
    found = shutil.which("cloudflared")
    if found:
        return Path(found)
    bin_dir = BASE / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    if sys.platform == "win32":
        exe = bin_dir / "cloudflared.exe"
        dl_url = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-windows-amd64.exe"
    else:
        exe = bin_dir / "cloudflared"
        dl_url = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"
    if not exe.exists():
        try:
            urllib.request.urlretrieve(dl_url, str(exe))
            if sys.platform != "win32":
                exe.chmod(0o755)
        except Exception:
            return None
    return exe


def _spawn_pipe_tunnel(cmd: list[str], url_re: re.Pattern, timeout_s: float) -> tuple[subprocess.Popen | None, str | None]:
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="ignore",
        creationflags=creationflags,
    )
    found: list[str] = []
    failed: list[bool] = []

    def _drain():
        assert proc.stdout is not None
        for line in proc.stdout:
            m = url_re.search(line)
            if m:
                u = m.group(0)
                found[:] = [u]
                try:
                    PUBLIC_URL_FILE.write_text(u, encoding="utf-8")
                except Exception:
                    pass
            if "status 429" in line or "Tunnelstore request failed" in line:
                failed.append(True)

    threading.Thread(target=_drain, daemon=True).start()
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if found:
            return proc, found[0]
        if failed or proc.poll() is not None:
            break
        time.sleep(0.25)
    try:
        proc.terminate()
    except Exception:
        pass
    return None, None


def _load_cf_tunnel_cfg() -> dict[str, str]:
    token = os.environ.get("CLOUDFLARE_TUNNEL_TOKEN", "").strip()
    pub_url = os.environ.get("PUBLIC_URL", "").strip().rstrip("/")
    if CF_TUNNEL_CFG_FILE.exists():
        try:
            d = json.loads(CF_TUNNEL_CFG_FILE.read_text(encoding="utf-8"))
            token = (d.get("token") or token).strip()
            pub_url = (d.get("public_url") or pub_url).strip().rstrip("/")
        except Exception:
            pass
    if pub_url and not pub_url.startswith(("http://", "https://")):
        pub_url = "https://" + pub_url
    return {"token": token, "public_url": pub_url}


def _start_named_cloudflare_tunnel(cf_bin: Path, token: str, pub_url: str) -> tuple[subprocess.Popen | None, str | None]:
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
    proc = subprocess.Popen(
        [
            str(cf_bin),
            "tunnel",
            "--no-autoupdate",
            "--protocol",
            "http2",
            "--edge-ip-version",
            "4",
            "run",
            "--token",
            token,
        ],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="ignore",
        creationflags=creationflags,
    )
    connected: list[bool] = []
    failed: list[str] = []

    def _drain():
        assert proc.stdout is not None
        for line in proc.stdout:
            low = line.lower()
            if "registered tunnel connection" in low or "connection registered" in low:
                connected.append(True)
            if "unauthorized" in low or "invalid tunnel" in low or "provided token is not valid" in low:
                failed.append(line.strip())

    threading.Thread(target=_drain, daemon=True).start()
    deadline = time.time() + 18.0
    while time.time() < deadline:
        if connected:
            PUBLIC_URL_FILE.write_text(pub_url, encoding="utf-8")
            return proc, pub_url
        if failed or proc.poll() is not None:
            break
        time.sleep(0.25)
    try:
        proc.terminate()
    except Exception:
        pass
    if failed:
        raise RuntimeError(f"Token Cloudflare Tunnel không hợp lệ: {failed[0]}")
    return None, None


def _start_cloudflare_tunnel_sync(local_port: int) -> str:
    global _TUNNEL_PROC
    with _TUNNEL_LOCK:
        if _TUNNEL_PROC is not None and _TUNNEL_PROC.poll() is None and PUBLIC_URL_FILE.exists():
            existing = PUBLIC_URL_FILE.read_text(encoding="utf-8").strip()
            if existing.startswith("https://"):
                return existing
        _stop_tunnel_proc()
        PUBLIC_URL_FILE.unlink(missing_ok=True)

        cf_bin = _ensure_cloudflared_bin()
        cfg = _load_cf_tunnel_cfg()

        # 0a. Nếu đã cấu hình Ngrok Static Domain (data/ngrok.json) -> ưu tiên chạy ngay
        ngrok_bin = shutil.which("ngrok") or str(BASE / "bin" / ("ngrok.exe" if sys.platform == "win32" else "ngrok"))
        if NGROK_CFG_FILE.exists() and Path(ngrok_bin).exists():
            try:
                ng = json.loads(NGROK_CFG_FILE.read_text(encoding="utf-8"))
                ng_tok = (ng.get("authtoken") or "").strip()
                ng_dom = (ng.get("domain") or "").replace("https://", "").replace("http://", "").strip("/")
                if ng_tok:
                    cmd = [str(ngrok_bin), "http", f"--authtoken={ng_tok}"]
                    if ng_dom:
                        cmd.append(f"--url={ng_dom}")
                    cmd.extend(["--log=stdout", "--log-format=json", f"http://127.0.0.1:{local_port}"])
                    proc, pub_url = _spawn_pipe_tunnel(cmd, re.compile(r'https://[a-zA-Z0-9.-]+\.ngrok[-a-zA-Z0-9.]*'), 16.0)
                    if proc and pub_url:
                        _TUNNEL_PROC = proc
                        return pub_url
            except Exception:
                pass

        # 0b. Nếu đã cấu hình Cloudflare Named Tunnel (Tên miền cố định + Token) -> ưu tiên chạy ngay
        if cf_bin and cfg["token"] and cfg["public_url"]:
            proc, pub_url = _start_named_cloudflare_tunnel(cf_bin, cfg["token"], cfg["public_url"])
            if proc and pub_url:
                _TUNNEL_PROC = proc
                return pub_url

        # 1. Thử Quick Tunnel (không cần tài khoản)
        if cf_bin:
            proc, pub_url = _spawn_pipe_tunnel(
                [
                    str(cf_bin),
                    "tunnel",
                    "--url",
                    f"http://127.0.0.1:{local_port}",
                    "--no-autoupdate",
                    "--protocol",
                    "http2",
                    "--edge-ip-version",
                    "4",
                ],
                CF_TRY_RE,
                14.0,
            )
            if proc and pub_url:
                _TUNNEL_PROC = proc
                return pub_url

        # 2. Nếu Cloudflare báo quá tải IP (HTTP 429), tự động chuyển sang đường hầm HTTPS localhost.run
        ssh_bin = shutil.which("ssh")
        if ssh_bin:
            null_hosts = "NUL" if sys.platform == "win32" else "/dev/null"
            proc, pub_url = _spawn_pipe_tunnel(
                [
                    ssh_bin,
                    "-T",
                    "-o",
                    "StrictHostKeyChecking=no",
                    "-o",
                    f"UserKnownHostsFile={null_hosts}",
                    "-o",
                    "ServerAliveInterval=30",
                    "-R",
                    f"80:127.0.0.1:{local_port}",
                    "nokey@localhost.run",
                ],
                LHR_TRY_RE,
                18.0,
            )
            if proc and pub_url:
                _TUNNEL_PROC = proc
                return pub_url

        raise RuntimeError("Không mở được kết nối đường hầm Online. Hãy kiểm tra mạng Internet.")


class CfTunnelConfigBody(BaseModel):
    public_url: str = ""
    token: str = ""


@app.get("/api/public-url/config")
def api_get_cf_tunnel_config(u=Depends(teacher_only)):
    cfg = _load_cf_tunnel_cfg()
    return {
        "public_url": cfg["public_url"],
        "has_token": bool(cfg["token"]),
    }


@app.post("/api/public-url/config")
def api_save_cf_tunnel_config(body: CfTunnelConfigBody, u=Depends(teacher_only)):
    pub = body.public_url.strip().rstrip("/")
    tok = body.token.strip()
    if pub and not pub.startswith(("http://", "https://")):
        pub = "https://" + pub
    if not pub and not tok:
        CF_TUNNEL_CFG_FILE.unlink(missing_ok=True)
        return {"ok": True, "configured": False}
    if not pub or not tok:
        raise HTTPException(400, "Vui lòng nhập đủ cả Tên miền (https://...) và Cloudflare Tunnel Token")
    CF_TUNNEL_CFG_FILE.write_text(
        json.dumps({"public_url": pub, "token": tok}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return {"ok": True, "configured": True, "public_url": pub}


@app.get("/api/health")
def api_health():
    return {"ok": True, "status": "healthy"}


@app.get("/api/public-url")
def api_public_url(request: Request, u=Depends(teacher_only)):
    """Trả về link công khai hiện tại (Cloudflare Tunnel / Cloud Domain) để tạo mã QR cho sinh viên."""
    env_url = os.environ.get("PUBLIC_URL", "").strip().rstrip("/")
    file_url = ""
    if PUBLIC_URL_FILE.exists():
        try:
            file_url = PUBLIC_URL_FILE.read_text(encoding="utf-8").strip().rstrip("/")
        except Exception:
            file_url = ""
    host = (request.headers.get("x-forwarded-host") or request.headers.get("host") or "").strip()
    proto = "https" if _is_https(request) else "http"
    req_origin = f"{proto}://{host}" if host else ""
    is_local_host = any(
        host.startswith(p) for p in ("localhost", "127.0.0.1", "0.0.0.0", "192.168.", "10.", "172.")
    )
    if not is_local_host and req_origin:
        url = req_origin
        mode = "cloud"
    elif env_url:
        url = env_url
        mode = "env"
    elif file_url:
        url = file_url
        mode = "cloudflare_tunnel"
    else:
        url = req_origin
        mode = "local"
    return {"url": url, "mode": mode, "is_public": mode != "local"}


@app.post("/api/public-url/start")
async def api_start_public_tunnel(request: Request, u=Depends(teacher_only)):
    """Tải cloudflared (nếu chưa có) và mở ngay đường link HTTPS công khai ngay từ giao diện Web."""
    host_hdr = request.headers.get("host") or "127.0.0.1:8000"
    local_port = request.url.port or (int(host_hdr.split(":")[1]) if ":" in host_hdr and host_hdr.split(":")[1].isdigit() else 8000)
    try:
        pub_url = await run_in_threadpool(_start_cloudflare_tunnel_sync, local_port)
    except Exception as exc:
        raise HTTPException(500, str(exc))
    return {"ok": True, "url": pub_url, "mode": "cloudflare_tunnel", "is_public": True}


# ---------- Quản lý Đa lớp học (Classes API) ----------
class CreateClassBody(BaseModel):
    code: str
    name: str


@app.get("/api/classes")
def api_list_classes(u=Depends(current_user)):
    if u["role"] == "student":
        classes = db.get_student_classes(u["user_id"])
        return {"classes": classes or db.list_classes()}
    return {"classes": db.list_classes()}


@app.post("/api/classes")
def api_create_class(body: CreateClassBody, u=Depends(teacher_only)):
    code = body.code.strip()
    name = body.name.strip()
    if not code or not name:
        raise HTTPException(400, "Mã lớp và Tên lớp không được để trống")
    try:
        cls = db.create_class(code, name)
    except sqlite3.IntegrityError:
        raise HTTPException(409, f"Mã lớp '{code}' đã tồn tại")
    _class_upload_dir(cls["id"])
    return {"ok": True, "class": cls}


# ---------- Trang ----------
NOCACHE = {"Cache-Control": "no-store"}


@app.get("/")
def root(request: Request):
    u = _user_or_none(request)
    if u:
        return RedirectResponse("/teacher" if u["role"] == "teacher" else "/student")
    return FileResponse(STATIC / "login.html", headers=NOCACHE)


@app.get("/teacher")
def page_teacher(request: Request):
    u = _user_or_none(request)
    if not u or u["role"] != "teacher":
        return RedirectResponse("/")
    return FileResponse(STATIC / "index.html", headers=NOCACHE)


@app.get("/student")
def page_student(request: Request):
    u = _user_or_none(request)
    if not u or u["role"] != "student":
        return RedirectResponse("/")
    return FileResponse(STATIC / "student.html", headers=NOCACHE)


SAFE_NAME = re.compile(r"^[0-9a-f]{12}(_[0-9A-Za-z]+)*\.jpg$")


@app.get("/uploads/class_{class_id}/{name}")
def uploads_by_class(class_id: int, name: str, u=Depends(current_user)):
    if not SAFE_NAME.match(name):
        raise HTTPException(404)
    p = _resolve_upload_file(name, class_id=class_id)
    if not p:
        raise HTTPException(404)
    return FileResponse(p, headers={"Cache-Control": "private, max-age=86400"})


@app.get("/uploads/{name}")
def uploads(name: str, class_id: int | None = None, u=Depends(current_user)):
    if not SAFE_NAME.match(name):
        raise HTTPException(404)
    p = _resolve_upload_file(name, class_id=class_id)
    if not p:
        raise HTTPException(404)
    return FileResponse(p, headers={"Cache-Control": "private, max-age=86400"})


def _upload_url(name: str | None, class_id: int = 1) -> str | None:
    if not name:
        return None
    return f"/uploads/class_{int(class_id)}/{name}"


# ---------- Sinh viên (giáo viên) ----------
@app.get("/api/students")
def get_students(class_id: int = 1, u=Depends(teacher_only)):
    cls = _get_class_or_404(class_id)
    return {
        "class_id": cls["id"],
        "class_code": cls["code"],
        "class_name": cls["name"],
        "students": db.list_students(class_id=cls["id"]),
    }


class StudentBody(BaseModel):
    id: str
    name: str
    class_id: int | None = None


class StudentNameBody(BaseModel):
    name: str
    class_id: int | None = None


@app.post("/api/students")
def add_student(body: StudentBody, class_id: int = 1, u=Depends(teacher_only)):
    cid = body.class_id if body.class_id is not None else class_id
    cls = _get_class_or_404(cid)
    sid, name = body.id.strip(), body.name.strip()
    if not sid or not name:
        raise HTTPException(400, "MSSV và họ tên không được để trống")
    try:
        db.add_student(sid, name, class_id=cls["id"])
    except sqlite3.IntegrityError:
        raise HTTPException(409, f"MSSV {sid} đã tồn tại trong lớp {cls['code']}")
    return {"ok": True}


@app.put("/api/students/{sid}")
def rename_student(sid: str, body: StudentNameBody, class_id: int = 1, u=Depends(teacher_only)):
    cid = body.class_id if body.class_id is not None else class_id
    cls = _get_class_or_404(cid)
    name = body.name.strip()
    if not name:
        raise HTTPException(400, "Họ tên không được để trống")
    if not db.update_student(sid, name, class_id=cls["id"]):
        raise HTTPException(404, "Không có sinh viên này")
    return {"ok": True}


@app.delete("/api/students/{sid}")
def remove_student(sid: str, class_id: int = 1, u=Depends(teacher_only)):
    cls = _get_class_or_404(class_id)
    if not db.delete_student(sid, class_id=cls["id"]):
        raise HTTPException(404, "Không có sinh viên này")
    return {"ok": True}


@app.post("/api/students/{sid}/reset-password")
def reset_password(sid: str, class_id: int = 1, u=Depends(teacher_only)):
    cls = _get_class_or_404(class_id)
    if not db.set_student_password(sid, None, class_id=cls["id"]):
        raise HTTPException(404, "Không có sinh viên này")
    return {"ok": True}


@app.get("/api/students/{sid}/history")
def student_history(sid: str, class_id: int = 1, u=Depends(teacher_only)):
    cls = _get_class_or_404(class_id)
    s = db.get_student(sid, class_id=cls["id"])
    if not s:
        raise HTTPException(404, "Không có sinh viên này")
    items = db.student_history(s["id"], cls["code"], class_id=cls["id"])
    for i in items:
        i["crop_url"] = _upload_url(i["crop"], class_id=cls["id"]) if i["crop"] else None
        del i["crop"]
    return {"student": s, "history": items}


class ImportCSVBody(BaseModel):
    csv_text: str = ""
    file_b64: str | None = None
    filename: str | None = None
    class_id: int | None = None


HEADER_WORDS = {"mssv", "id", "masv", "ma sv", "mã sv", "mã số sinh viên", "stt", "no"}


def _col_to_idx(cell_ref: str) -> int:
    col = "".join(ch for ch in (cell_ref or "") if ch.isalpha()).upper()
    idx = 0
    for ch in col:
        idx = idx * 26 + (ord(ch) - ord("A") + 1)
    return max(0, idx - 1)


def _parse_xlsx_rows(raw_bytes: bytes) -> list[list[str]]:
    """Đọc file Excel .xlsx thuần bằng thư viện chuẩn (zipfile + ElementTree), không cần cài thêm package ngoài."""
    with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
        names = set(zf.namelist())
        shared: list[str] = []
        if "xl/sharedStrings.xml" in names:
            root_ss = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in root_ss.iter():
                if si.tag.endswith("}si") or si.tag == "si":
                    texts = [
                        t.text or ""
                        for t in si.iter()
                        if t.tag.endswith("}t") or t.tag == "t"
                    ]
                    shared.append("".join(texts))

        sheet_name = next(
            (n for n in sorted(names) if n.startswith("xl/worksheets/sheet") and n.endswith(".xml")),
            None,
        )
        if not sheet_name:
            return []

        root = ET.fromstring(zf.read(sheet_name))
        rows_out: list[list[str]] = []
        for row_el in root.iter():
            if not (row_el.tag.endswith("}row") or row_el.tag == "row"):
                continue
            cells: dict[int, str] = {}
            next_idx = 0
            for c_el in row_el:
                if not (c_el.tag.endswith("}c") or c_el.tag == "c"):
                    continue
                ref = c_el.attrib.get("r", "")
                c_idx = _col_to_idx(ref) if ref else next_idx
                next_idx = c_idx + 1
                c_type = c_el.attrib.get("t", "")
                val = ""
                if c_type == "inlineStr":
                    texts = [
                        t.text or ""
                        for t in c_el.iter()
                        if t.tag.endswith("}t") or t.tag == "t"
                    ]
                    val = "".join(texts)
                else:
                    v_el = next(
                        (ch for ch in c_el if ch.tag.endswith("}v") or ch.tag == "v"),
                        None,
                    )
                    raw_v = (v_el.text or "") if v_el is not None else ""
                    if c_type == "s":
                        try:
                            val = shared[int(raw_v)]
                        except Exception:
                            val = raw_v
                    else:
                        val = raw_v
                cells[c_idx] = val.strip()
            if cells:
                max_c = max(cells.keys())
                rows_out.append([cells.get(i, "") for i in range(max_c + 1)])
        return rows_out


def _extract_students_from_rows(rows: list[list[str]]) -> list[dict]:
    students, seen = [], set()
    id_col, name_col = 0, 1
    for row in rows:
        cleaned = [str(c).strip() for c in row]
        if len(cleaned) < 2 or not any(cleaned):
            continue
        low = [c.lower() for c in cleaned]
        # Tự động nhận diện cột nếu file có cột STT đứng đầu (STT | MSSV | Họ tên)
        if any(h in low for h in ("mssv", "mã sv", "ma sv", "mã số sinh viên")):
            for idx, cell_low in enumerate(low):
                if cell_low in {"mssv", "id", "masv", "ma sv", "mã sv", "mã số sinh viên"}:
                    id_col = idx
                elif "tên" in cell_low or "ten" in cell_low or "name" in cell_low:
                    name_col = idx
            continue
        if len(cleaned) >= 3 and cleaned[0].isdigit() and len(cleaned[0]) <= 3 and len(cleaned[1]) >= 4:
            sid, name = cleaned[1], cleaned[2]
        else:
            sid = cleaned[id_col] if id_col < len(cleaned) else cleaned[0]
            name = cleaned[name_col] if name_col < len(cleaned) else cleaned[1]
        if sid.endswith(".0") and sid[:-2].isdigit():
            sid = sid[:-2]
        if not sid or not name or sid.lower() in HEADER_WORDS or sid.lower() in seen:
            continue
        seen.add(sid.lower())
        students.append({"id": sid, "name": name})
    return students


@app.post("/api/import-students")
def import_students(body: ImportCSVBody, class_id: int = 1, u=Depends(teacher_only)):
    cid = body.class_id if body.class_id is not None else class_id
    cls = _get_class_or_404(cid)

    raw_bytes: bytes | None = None
    b64_str = body.file_b64
    if not b64_str and (body.csv_text or "").startswith("__XLSX_BASE64__:"):
        b64_str = body.csv_text.split(":", 1)[1]
    if b64_str:
        try:
            raw_bytes = base64.b64decode(b64_str)
        except Exception:
            raise HTTPException(400, "Dữ liệu file tải lên không hợp lệ")

    rows: list[list[str]] = []
    # 1. Nếu là file Excel (.xlsx) - nhận diện qua magic bytes PK\x03\x04
    if raw_bytes and raw_bytes[:4] == b"PK\x03\x04":
        try:
            rows = _parse_xlsx_rows(raw_bytes)
        except Exception as e:
            raise HTTPException(400, f"Không đọc được file Excel (.xlsx): {e}")
    else:
        # 2. Nếu là file CSV (hỗ trợ cả UTF-8, UTF-8-SIG, UTF-16, CP1258/Latin1)
        text = body.csv_text or ""
        if raw_bytes and not text:
            for enc in ("utf-8-sig", "utf-16", "cp1258", "latin1"):
                try:
                    text = raw_bytes.decode(enc)
                    break
                except Exception:
                    continue
        if text.startswith("PK\x03\x04"):
            raise HTTPException(
                400,
                "Bạn đang chọn file Excel (.xlsx). Hãy làm mới trang (Ctrl+F5) rồi bấm Import lại.",
            )
        text = text.lstrip("\ufeff").replace("\x00", "")
        first = next((l for l in text.splitlines() if l.strip()), "")
        delim = ";" if first.count(";") > first.count(",") else ("\t" if "\t" in first else ",")
        try:
            rows = list(csv.reader(io.StringIO(text), delimiter=delim))
        except csv.Error as e:
            raise HTTPException(400, f"Định dạng file CSV không hợp lệ: {e}")

    students = _extract_students_from_rows(rows)
    if not students:
        raise HTTPException(400, "File danh sách không hợp lệ hoặc không tìm thấy cột MSSV, Họ tên")
    db.merge_students(students, class_id=cls["id"])
    return {"ok": True, "count": len(students)}


# ---------- Roll: ảnh + khung + lựa chọn ----------
def make_crop(img, x, y, w, h, name, class_id: int = 1):
    H, W = img.shape[:2]
    pad = int(0.15 * max(w, h))
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(W, x + w + pad), min(H, y + h + pad)
    crop = img[y0:y1, x0:x1]
    if crop.size:
        cls_dir = _class_upload_dir(class_id)
        cv2.imwrite(str(cls_dir / name), crop)
    return name


def roll_json(r, class_id: int = 1):
    cid = r.get("class_id") or class_id
    return {
        "date": r["date"],
        "class_id": cid,
        "image_id": r["image_id"],
        "image_url": _upload_url(f"{r['image_id']}.jpg", class_id=cid),
        "image_width": r["width"],
        "image_height": r["height"],
        "is_open": r["is_open"],
        "faces": [
            {
                **{k: v for k, v in f.items() if k != "crop"},
                "crop_url": _upload_url(f["crop"], class_id=cid),
            }
            for f in r["faces"]
        ],
        "claims": r["claims"],
    }


def _need_date(d):
    if not DATE_RE.match(d or ""):
        raise HTTPException(400, "Ngày không hợp lệ (định dạng YYYY-MM-DD)")


def _detect_and_store_sync(date: str, raw: bytes, cls: dict):
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return None
    found = get_detector().detect(img)
    img_id = uuid.uuid4().hex[:12]
    cid = cls["id"]
    cls_dir = _class_upload_dir(cid)
    cv2.imwrite(str(cls_dir / f"{img_id}.jpg"), img)
    H, W = img.shape[:2]

    faces = []
    for f in found:
        x = max(0, min(int(f["x"]), W - 1))
        y = max(0, min(int(f["y"]), H - 1))
        w = min(int(f["w"]), W - x)
        h = min(int(f["h"]), H - y)
        if w < 2 or h < 2:
            continue
        fid = uuid.uuid4().hex[:8]
        crop = make_crop(img, x, y, w, h, f"{img_id}_{fid}_0.jpg", class_id=cid)
        faces.append({"fid": fid, "x": x, "y": y, "w": w, "h": h,
                      "score": round(float(f["score"]), 3), "manual": False,
                      "crop": crop})

    db.create_roll(date, cls["code"], img_id, W, H, faces, class_id=cid)
    _cleanup_uploads()
    return db.get_roll(date, cls["code"], class_id=cid)


@app.post("/api/detect")
async def detect(
    date: str = Form(...),
    file: UploadFile = File(...),
    class_id: int = Form(1),
    q_class_id: int | None = None,
    u=Depends(teacher_only),
):
    cid = q_class_id if q_class_id is not None else class_id
    cls = _get_class_or_404(cid)
    _need_date(date)
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(400, "Chỉ nhận file ảnh")
    raw = await file.read()
    roll = await run_in_threadpool(_detect_and_store_sync, date, raw, cls)
    if roll is None:
        raise HTTPException(400, "Không đọc được ảnh")
    return {"roll": roll_json(roll, class_id=cls["id"])}


@app.get("/api/roll-dates")
def teacher_roll_dates(class_id: int = 1, u=Depends(teacher_only)):
    cls = _get_class_or_404(class_id)
    return {"dates": db.list_class_dates_summary(cls["code"], class_id=cls["id"]), "class_id": cls["id"]}


@app.get("/api/roll/{date}")
def get_roll(date: str, class_id: int = 1, u=Depends(teacher_only)):
    cls = _get_class_or_404(class_id)
    r = db.get_roll(date, cls["code"], class_id=cls["id"])
    return {"roll": roll_json(r, class_id=cls["id"]) if r else None}


class BoxIn(BaseModel):
    fid: str
    x: float
    y: float
    w: float
    h: float


class FacesBody(BaseModel):
    faces: list[BoxIn]
    class_id: int | None = None


@app.put("/api/roll/{date}/faces")
def edit_faces(date: str, body: FacesBody, class_id: int = 1, u=Depends(teacher_only)):
    cid = body.class_id if body.class_id is not None else class_id
    cls = _get_class_or_404(cid)
    roll = db.get_roll(date, cls["code"], class_id=cls["id"])
    if not roll:
        raise HTTPException(404, "Chưa có ảnh cho ngày này")
    img_path = _resolve_upload_file(f"{roll['image_id']}.jpg", class_id=cls["id"])
    img = cv2.imread(str(img_path)) if img_path else None
    if img is None:
        raise HTTPException(500, "Không đọc được ảnh gốc")
    H, W = img.shape[:2]
    old = {f["fid"]: f for f in roll["faces"]}
    rev = roll["rev"] + 1
    out, seen = [], set()
    for b in body.faces:
        if not FID_RE.match(b.fid) or b.fid in seen:
            raise HTTPException(400, "Mã khung không hợp lệ")
        seen.add(b.fid)
        x = max(0, min(int(round(b.x)), W - 1))
        y = max(0, min(int(round(b.y)), H - 1))
        w = min(int(round(b.w)), W - x)
        h = min(int(round(b.h)), H - y)
        if w < MIN_BOX or h < MIN_BOX:
            raise HTTPException(400, "Khung quá nhỏ")
        o = old.get(b.fid)
        if o and (o["x"], o["y"], o["w"], o["h"]) == (x, y, w, h):
            out.append(o)
            continue
        crop = make_crop(img, x, y, w, h, f"{roll['image_id']}_{b.fid}_{rev}.jpg", class_id=cls["id"])
        out.append({"fid": b.fid, "x": x, "y": y, "w": w, "h": h,
                    "score": o["score"] if o else 1.0,
                    "manual": o.get("manual", False) if o else True,
                    "crop": crop})
    db.update_roll_faces(date, cls["code"], out, class_id=cls["id"])
    _cleanup_uploads()
    return {"roll": roll_json(db.get_roll(date, cls["code"], class_id=cls["id"]), class_id=cls["id"])}


class ClaimBody(BaseModel):
    fid: str
    student_id: str | None = None
    class_id: int | None = None


@app.put("/api/roll/{date}/claim")
def teacher_claim(date: str, body: ClaimBody, class_id: int = 1, u=Depends(teacher_only)):
    cid = body.class_id if body.class_id is not None else class_id
    cls = _get_class_or_404(cid)
    roll = db.get_roll(date, cls["code"], class_id=cls["id"])
    if not roll:
        raise HTTPException(404, "Chưa có ảnh cho ngày này")
    if body.fid not in {f["fid"] for f in roll["faces"]}:
        raise HTTPException(404, "Khung này chưa được lưu hoặc đã bị xoá")
    if body.student_id is None:
        db.clear_claim(date, cls["code"], body.fid, class_id=cls["id"])
    else:
        st = db.get_student(body.student_id, class_id=cls["id"])
        if not st:
            raise HTTPException(404, "Không có sinh viên này")
        db.set_claim(date, cls["code"], body.fid, st["id"], "teacher", class_id=cls["id"])
    return {"ok": True}


class OpenBody(BaseModel):
    open: bool
    class_id: int | None = None


@app.put("/api/roll/{date}/open")
def roll_open(date: str, body: OpenBody, class_id: int = 1, u=Depends(teacher_only)):
    cid = body.class_id if body.class_id is not None else class_id
    cls = _get_class_or_404(cid)
    if not db.set_roll_open(date, cls["code"], body.open, class_id=cls["id"]):
        raise HTTPException(404, "Chưa có ảnh cho ngày này")
    return {"ok": True}


# ---------- Sinh viên tự chọn mặt ----------
def norm_name(s: str) -> str:
    s = unicodedata.normalize("NFD", s.lower())
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn").replace("đ", "d")
    return " ".join(s.split())


def _resolve_student_class(u: dict, class_id: int | None = None) -> dict:
    stu_classes = db.get_student_classes(u["user_id"])
    if class_id is not None:
        matched = next((c for c in stu_classes if c["id"] == class_id), None)
        if matched:
            return matched
    if stu_classes:
        return stu_classes[0]
    if class_id is not None:
        cls = db.get_class(class_id)
        if cls:
            return cls
    return db.get_class(1) or {"id": 1, "code": CLASS_CODE, "name": CLASS_NAME}


@app.get("/api/student/roll-dates")
def student_roll_dates(class_id: int | None = None, u=Depends(student_only)):
    cls = _resolve_student_class(u, class_id)
    return {"dates": db.list_roll_dates(cls["code"], class_id=cls["id"]), "class_id": cls["id"]}


@app.get("/api/student/dashboard")
def student_dashboard_api(class_id: int | None = None, u=Depends(student_only)):
    cls = _resolve_student_class(u, class_id)
    return db.student_dashboard(u["user_id"], class_code=cls["code"], class_id=cls["id"])


class SfaceSuggestBody(BaseModel):
    date: str
    fid: str
    class_id: int | None = None


@app.post("/api/sface/suggest")
async def sface_suggest(body: SfaceSuggestBody, class_id: int = 1, u=Depends(current_user)):
    _need_date(body.date)
    if u["role"] == "student":
        cls = _resolve_student_class(u, body.class_id)
    else:
        cid = body.class_id if body.class_id is not None else class_id
        cls = _get_class_or_404(cid)
    roll = db.get_roll(body.date, cls["code"], class_id=cls["id"])
    if not roll:
        raise HTTPException(404, "Chưa có buổi điểm danh này")
    face = next((f for f in roll["faces"] if f["fid"] == body.fid), None)
    if not face or not face.get("crop"):
        raise HTTPException(404, "Không tìm thấy ảnh khuôn mặt này")
    crop_path = _resolve_upload_file(face["crop"], class_id=cls["id"])
    if not crop_path:
        raise HTTPException(404, "Không tìm thấy file ảnh mặt")
    exclude_sids = {c["student_id"] for fid_k, c in roll["claims"].items() if fid_k != body.fid}
    return await run_in_threadpool(
        recognizer.suggest_top_matches,
        crop_path,
        cls["id"],
        UPLOADS,
        body.date,
        exclude_sids,
        3,
    )


class SfaceSuggestAllBody(BaseModel):
    date: str
    class_id: int | None = None


@app.post("/api/sface/suggest-all")
async def sface_suggest_all(body: SfaceSuggestAllBody, class_id: int = 1, u=Depends(teacher_only)):
    _need_date(body.date)
    cid = body.class_id if body.class_id is not None else class_id
    cls = _get_class_or_404(cid)
    roll = db.get_roll(body.date, cls["code"], class_id=cls["id"])
    if not roll:
        raise HTTPException(404, "Chưa có ảnh điểm danh cho ngày này")
    claimed_sids = {c["student_id"] for c in roll["claims"].values()}
    face_items: list[tuple[str, Path]] = []
    for f in roll["faces"]:
        if f["fid"] in roll["claims"] or not f.get("crop"):
            continue
        cp = _resolve_upload_file(f["crop"], class_id=cls["id"])
        if cp:
            face_items.append((f["fid"], cp))
    return await run_in_threadpool(
        recognizer.suggest_batch_for_roll,
        face_items,
        cls["id"],
        UPLOADS,
        body.date,
        claimed_sids,
        3,
    )


class StudentFindFaceBody(BaseModel):
    date: str
    class_id: int | None = None


@app.post("/api/student/sface-find-me")
async def student_sface_find_me(body: StudentFindFaceBody, class_id: int | None = None, u=Depends(student_only)):
    _need_date(body.date)
    cid_param = body.class_id if body.class_id is not None else class_id
    cls = _resolve_student_class(u, cid_param)
    roll = db.get_roll(body.date, cls["code"], class_id=cls["id"])
    if not roll:
        raise HTTPException(404, "Chưa có buổi điểm danh này")
    me_row = db.get_student(u["user_id"], class_id=cls["id"]) or db.get_student(u["user_id"])
    face_items = []
    for idx, f in enumerate(roll["faces"]):
        c = roll["claims"].get(f["fid"])
        if c and c["student_id"].lower() != me_row["id"].lower():
            continue
        cp = _resolve_upload_file(f["crop"], class_id=cls["id"]) if f.get("crop") else None
        if cp:
            face_items.append({
                "fid": f["fid"],
                "face_index": idx + 1,
                "crop_path": cp,
                "crop_url": _upload_url(f["crop"], class_id=cls["id"]),
            })
    return await run_in_threadpool(
        recognizer.find_my_faces_in_roll,
        me_row["id"],
        face_items,
        cls["id"],
        UPLOADS,
        body.date,
        3,
    )


@app.get("/api/student/roll")
def student_roll(date: str | None = None, class_id: int | None = None, u=Depends(student_only)):
    cls = _resolve_student_class(u, class_id)
    cid, ccode = cls["id"], cls["code"]
    if date:
        _need_date(date)
        r = db.get_roll(date, ccode, class_id=cid)
    else:
        r = db.get_roll(_date.today().isoformat(), ccode, class_id=cid) or db.latest_roll(ccode, class_id=cid)
    if not r:
        return {"roll": None}
    me_id = u["user_id"]
    claims = r["claims"]
    faces = []
    for f in r["faces"]:
        c = claims.get(f["fid"])
        faces.append({
            "fid": f["fid"], "x": f["x"], "y": f["y"], "w": f["w"], "h": f["h"],
            "crop_url": _upload_url(f["crop"], class_id=cid),
            "taken": c is not None,
            "mine": bool(c and c["student_id"].lower() == me_id.lower()),
        })
    return {
        "roll": {
            "date": r["date"],
            "class_id": cid,
            "image_id": r["image_id"],
            "image_url": _upload_url(f"{r['image_id']}.jpg", class_id=cid),
            "image_width": r["width"],
            "image_height": r["height"],
            "is_open": r["is_open"],
            "faces": faces,
        }
    }


class StudentClaimBody(BaseModel):
    date: str
    fid: str
    student_id: str
    name: str
    class_id: int | None = None


@app.post("/api/student/claim")
def student_claim(body: StudentClaimBody, class_id: int | None = None, u=Depends(student_only)):
    _need_date(body.date)
    cid_param = body.class_id if body.class_id is not None else class_id
    cls = _resolve_student_class(u, cid_param)
    me_row = db.get_student(u["user_id"], class_id=cls["id"]) or db.get_student(u["user_id"])
    if body.student_id.strip().lower() != me_row["id"].lower():
        raise HTTPException(400, "MSSV không khớp với tài khoản của bạn")
    if norm_name(body.name) != norm_name(me_row["name"]):
        raise HTTPException(400, "Họ tên không khớp với MSSV này")
    roll = db.get_roll(body.date, cls["code"], class_id=cls["id"])
    if not roll:
        raise HTTPException(404, "Chưa có buổi điểm danh này")
    if not roll["is_open"]:
        raise HTTPException(403, "Buổi điểm danh đã đóng")
    if body.fid not in {f["fid"] for f in roll["faces"]}:
        raise HTTPException(404, "Khuôn mặt này không còn tồn tại, hãy tải lại trang")
    try:
        res = db.student_claim(body.date, cls["code"], body.fid, me_row["id"], class_id=cls["id"])
    except sqlite3.IntegrityError:
        res = "taken"
    if res == "taken":
        raise HTTPException(409, "Khuôn mặt này đã có người chọn")
    return {"ok": True}


@app.delete("/api/student/claim")
def student_unclaim(date: str, class_id: int | None = None, u=Depends(student_only)):
    _need_date(date)
    cls = _resolve_student_class(u, class_id)
    roll = db.get_roll(date, cls["code"], class_id=cls["id"])
    if not roll:
        raise HTTPException(404, "Chưa có buổi điểm danh này")
    if not roll["is_open"]:
        raise HTTPException(403, "Buổi điểm danh đã đóng")
    me_row = db.get_student(u["user_id"], class_id=cls["id"]) or db.get_student(u["user_id"])
    db.clear_student_claim(date, cls["code"], me_row["id"] if me_row else u["user_id"], class_id=cls["id"])
    return {"ok": True}


# ---------- Buổi điểm danh ----------
class SaveBody(BaseModel):
    date: str
    class_id: int | None = None


@app.post("/api/save")
def save_session(body: SaveBody, class_id: int = 1, u=Depends(teacher_only)):
    cid = body.class_id if body.class_id is not None else class_id
    cls = _get_class_or_404(cid)
    _need_date(body.date)
    roll = db.get_roll(body.date, cls["code"], class_id=cls["id"])
    if not roll:
        raise HTTPException(400, "Chưa có ảnh điểm danh cho ngày này")
    fmap = {f["fid"]: f for f in roll["faces"]}
    items = [{"student_id": c["student_id"], "crop": fmap[fid]["crop"],
              "claimed_by": c["claimed_by"]}
             for fid, c in roll["claims"].items() if fid in fmap]
    if not items:
        raise HTTPException(400, "Chưa có sinh viên nào được xác nhận")
    sid = db.upsert_session(body.date, cls["code"], items, class_id=cls["id"])
    _cleanup_uploads()
    return {"ok": True, "session_id": sid, "present_count": len(items)}


@app.get("/api/dashboard")
def dashboard(class_id: int = 1, u=Depends(teacher_only)):
    cls = _get_class_or_404(class_id)
    return db.dashboard_stats(cls["code"], class_id=cls["id"])


@app.get("/api/sessions")
def sessions_list(class_id: int = 1, u=Depends(teacher_only)):
    cls = _get_class_or_404(class_id)
    return {
        "class_id": cls["id"],
        "class_code": cls["code"],
        "sessions": db.list_sessions(cls["code"], class_id=cls["id"]),
        "total_students": len(db.list_students(class_id=cls["id"])),
    }


@app.get("/api/sessions/{date}")
def session_detail(date: str, class_id: int = 1, u=Depends(teacher_only)):
    cls = _get_class_or_404(class_id)
    detail = db.get_session_detail(date, cls["code"], class_id=cls["id"])
    if not detail:
        raise HTTPException(404, "Không có buổi điểm danh này")
    students = db.list_students(class_id=cls["id"])
    pmap = {p["student_id"]: p for p in detail["present_items"]}
    exc = set(detail["excused_ids"])
    detail["present"] = [
        {
            **s,
            "crop_url": _upload_url(pmap[s["id"]]["crop"], class_id=cls["id"]) if pmap[s["id"]]["crop"] else None,
            "claimed_by": pmap[s["id"]]["claimed_by"],
        }
        for s in students if s["id"] in pmap
    ]
    detail["absent"] = [{**s, "excused": s["id"] in exc}
                        for s in students if s["id"] not in pmap]
    detail["total"] = len(students)
    detail["present_count"] = len(detail["present"])
    detail["excused_count"] = sum(1 for s in detail["absent"] if s["excused"])
    detail["absent_count"] = len(detail["absent"])
    del detail["present_items"]
    return detail


class ExcusedBody(BaseModel):
    student_id: str
    excused: bool
    class_id: int | None = None


@app.put("/api/sessions/{date}/excused")
def set_excused(date: str, body: ExcusedBody, class_id: int = 1, u=Depends(teacher_only)):
    cid = body.class_id if body.class_id is not None else class_id
    cls = _get_class_or_404(cid)
    res = db.set_excused(date, cls["code"], body.student_id, body.excused, class_id=cls["id"])
    if res == "nosession":
        raise HTTPException(404, "Không có buổi điểm danh này")
    if res == "present":
        raise HTTPException(400, "Sinh viên này đã có mặt trong buổi")
    return {"ok": True}


@app.delete("/api/sessions/{date}")
def session_delete(date: str, class_id: int = 1, u=Depends(teacher_only)):
    cls = _get_class_or_404(class_id)
    db.delete_session(date, cls["code"], class_id=cls["id"])
    _cleanup_uploads()
    return {"ok": True}


# ---------- Xuất báo cáo chuyên cần CSV & Excel (.xlsx) ----------
def _build_xlsx_bytes(sheet_title: str, headers: list[str], rows: list[list[object]]) -> bytes:
    """Tạo file Excel .xlsx thuần bằng thư viện chuẩn (zipfile + XML), không cần openpyxl."""
    from xml.sax.saxutils import escape

    def _col_letter(idx: int) -> str:
        res = ""
        n = idx + 1
        while n > 0:
            n, rem = divmod(n - 1, 26)
            res = chr(65 + rem) + res
        return res

    all_rows = [headers] + rows
    col_widths = [max(8, min(42, max((len(str(r[c])) if c < len(r) else 0) for r in all_rows) + 3)) for c in range(len(headers))]

    cols_xml = "<cols>" + "".join(
        f'<col min="{i + 1}" max="{i + 1}" width="{w}" customWidth="1"/>'
        for i, w in enumerate(col_widths)
    ) + "</cols>"

    row_xmls: list[str] = []
    for r_idx, r in enumerate(all_rows, start=1):
        cells_xml: list[str] = []
        style_attr = ' s="1"' if r_idx == 1 else ""
        for c_idx, val in enumerate(r):
            ref = f"{_col_letter(c_idx)}{r_idx}"
            if r_idx > 1 and isinstance(val, (int, float)) and not isinstance(val, bool):
                cells_xml.append(f'<c r="{ref}" t="n"><v>{val}</v></c>')
            else:
                txt = escape(str(val if val is not None else ""))
                cells_xml.append(
                    f'<c r="{ref}"{style_attr} t="inlineStr"><is><t xml:space="preserve">{txt}</t></is></c>'
                )
        row_xmls.append(f'<row r="{r_idx}">{"".join(cells_xml)}</row>')

    sheet_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        + cols_xml
        + "<sheetData>"
        + "".join(row_xmls)
        + "</sheetData></worksheet>"
    )
    styles_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        '<fonts count="2"><font><sz val="11"/><name val="Calibri"/></font>'
        '<font><b/><sz val="11"/><name val="Calibri"/></font></fonts>'
        '<fills count="2"><fill><patternFill patternType="none"/></fill>'
        '<fill><patternFill patternType="gray125"/></fill></fills>'
        '<borders count="1"><border><left/><right/><top/><bottom/><diagonal/></border></borders>'
        '<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>'
        '<cellXfs count="2">'
        '<xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>'
        '<xf numFmtId="0" fontId="1" fillId="0" borderId="0" xfId="0" applyFont="1"/>'
        '</cellXfs></styleSheet>'
    )
    safe_title = escape((sheet_title or "DiemDanh")[:31])
    workbook_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        f'<sheets><sheet name="{safe_title}" sheetId="1" r:id="rId1"/></sheets></workbook>'
    )
    wb_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>'
        '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>'
        '</Relationships>'
    )
    root_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>'
        '</Relationships>'
    )
    content_types = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
        '<Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
        '<Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>'
        '</Types>'
    )

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types.encode("utf-8"))
        zf.writestr("_rels/.rels", root_rels.encode("utf-8"))
        zf.writestr("xl/workbook.xml", workbook_xml.encode("utf-8"))
        zf.writestr("xl/_rels/workbook.xml.rels", wb_rels.encode("utf-8"))
        zf.writestr("xl/styles.xml", styles_xml.encode("utf-8"))
        zf.writestr("xl/worksheets/sheet1.xml", sheet_xml.encode("utf-8"))
    return buf.getvalue()


def _collect_export_table(cls: dict, scope: str = "all", date: str = "") -> tuple[str, list[str], list[list[object]], str]:
    sc = (scope or "all").strip().lower()
    if sc == "date" and date:
        det = db.get_session_detail(date, cls["code"], class_id=cls["id"])
        students = db.list_students(class_id=cls["id"])
        headers = ["STT", "MSSV", "Họ và tên", "Trạng thái", "Nguồn xác nhận"]
        rows: list[list[object]] = []
        if det:
            pmap = {p["student_id"]: p for p in det["present_items"]}
            exset = set(det.get("excused_ids", []))
            for idx, st in enumerate(students, 1):
                sid = st["id"]
                if sid in pmap:
                    src = "SV tự chọn" if pmap[sid].get("claimed_by") == "student" else "GV xác nhận"
                    rows.append([idx, sid, st["name"], "Có mặt", src])
                elif sid in exset:
                    rows.append([idx, sid, st["name"], "Vắng có phép", "Giáo viên"])
                else:
                    rows.append([idx, sid, st["name"], "Vắng không phép", "—"])
        return (
            f"Buổi {date}",
            headers,
            rows,
            f"diemdanh_{cls['code']}_{date}",
        )

    if sc == "banned":
        dash = db.dashboard_stats(cls["code"], class_id=cls["id"])
        headers = ["STT", "MSSV", "Họ và tên", "Có mặt", "Vắng có phép", "Vắng không phép", "Tổng buổi", "Tỉ lệ vắng (%)", "Điều kiện thi"]
        rows = []
        filtered = [s for s in dash["per_student"] if s.get("ban_status") in ("banned", "warning")]
        target_list = filtered if filtered else dash["per_student"]
        for idx, s in enumerate(target_list, 1):
            st_lbl = "Bị cấm thi (>20%)" if s.get("ban_status") == "banned" else "Cảnh báo (15-20%)" if s.get("ban_status") == "warning" else "Đủ điều kiện"
            rows.append([
                idx, s["id"], s["name"], s["count"], s["excused"],
                s.get("unexcused", 0), s["total"], s.get("absent_pct", 0), st_lbl,
            ])
        return (
            f"CamThi_{cls['code']}",
            headers,
            rows,
            f"camthi_{cls['code']}_{_date.today().isoformat()}",
        )

    mat = db.attendance_matrix(cls["code"], class_id=cls["id"])
    vn_dates = [f"{d[8:10]}/{d[5:7]}/{d[0:4]}" for d in mat["dates"]]
    headers = [
        "STT", "MSSV", "Họ và tên",
        *vn_dates,
        "Có mặt", "Vắng có phép", "Vắng không phép", "Tổng số buổi", "Tỉ lệ (%)", "Đánh giá",
    ]
    rows = [
        [
            idx, r["id"], r["name"],
            *r["cells"],
            r["present"], r["excused"], r["unexcused"], r["total"], r["pct"], r["note"],
        ]
        for idx, r in enumerate(mat["rows"], start=1)
    ]
    return (
        f"ChuyenCan_{cls['code']}",
        headers,
        rows,
        f"chuyencan_{cls['code']}_{_date.today().isoformat()}",
    )


@app.get("/api/export/attendance.csv")
def export_attendance_csv(class_id: int = 1, scope: str = "all", date: str = "", u=Depends(teacher_only)):
    cls = _get_class_or_404(class_id)
    _, headers, rows, base_name = _collect_export_table(cls, scope=scope, date=date)
    buf = io.StringIO()
    buf.write("\ufeff")  # UTF-8 BOM để mở trực tiếp trên Microsoft Excel không lỗi font tiếng Việt
    writer = csv.writer(buf)
    writer.writerow(headers)
    writer.writerows(rows)

    filename = f"{base_name}.csv"
    return StreamingResponse(
        iter([buf.getvalue().encode("utf-8")]),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.get("/api/export/attendance.xlsx")
def export_attendance_xlsx(class_id: int = 1, scope: str = "all", date: str = "", u=Depends(teacher_only)):
    cls = _get_class_or_404(class_id)
    sheet_title, headers, rows, base_name = _collect_export_table(cls, scope=scope, date=date)
    xlsx_bytes = _build_xlsx_bytes(sheet_title, headers, rows)
    filename = f"{base_name}.xlsx"
    return StreamingResponse(
        iter([xlsx_bytes]),
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


# ---------- Trợ lý AI Hỏi đáp Điểm danh (RAG + XLNNTN) ----------
class ChatTurn(BaseModel):
    role: str
    content: str


class RagAskBody(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)
    history: list[ChatTurn] = []
    class_id: int | None = None
    mode: str | None = None


@app.post("/api/rag/ask")
async def rag_ask(body: RagAskBody, class_id: int = 1, u=Depends(current_user)):
    q = body.question.strip()
    if not q:
        raise HTTPException(400, "Câu hỏi không được để trống")
    cid = body.class_id if body.class_id is not None else class_id
    if u["role"] == "student":
        cls = _resolve_student_class(u, body.class_id)
    else:
        cls = _get_class_or_404(cid)
    hist = [{"role": t.role, "content": t.content} for t in body.history[-6:]]
    result = await run_in_threadpool(
        rag.answer_question, q, cls["code"], cls["name"], u, hist, 4, cls["id"], body.mode
    )
    return result


class GeminiKeyBody(BaseModel):
    api_key: str


@app.post("/api/rag/gemini-key")
def rag_save_gemini_key(body: GeminiKeyBody, u=Depends(teacher_only)):
    key = body.api_key.strip()
    db.set_settings({"rag_api_key": key})
    return {"ok": True, "has_key": bool(key)}


@app.get("/api/rag/stats")
def rag_stats(class_id: int = 1, u=Depends(current_user)):
    if u["role"] == "student":
        cls = _resolve_student_class(u, class_id)
    else:
        cls = _get_class_or_404(class_id)
    return rag.corpus_stats(cls["code"], cls["name"], u, class_id=cls["id"])


@app.get("/api/rag/docs")
def rag_list_docs(class_id: int = 1, u=Depends(current_user)):
    if u["role"] == "student":
        cls = _resolve_student_class(u, class_id)
    else:
        cls = _get_class_or_404(class_id)
    return {
        "builtin": [{"id": d["id"], "title": d["title"], "content": d["content"]} for d in rag.BUILTIN_KB_DOCS],
        "custom": db.list_knowledge_docs(cls["code"], class_id=cls["id"]),
    }


class KnowledgeDocBody(BaseModel):
    title: str = Field(..., min_length=2, max_length=200)
    content: str = Field(..., min_length=5, max_length=10000)
    class_id: int | None = None


@app.post("/api/rag/docs")
def rag_add_doc(body: KnowledgeDocBody, class_id: int = 1, u=Depends(teacher_only)):
    cid = body.class_id if body.class_id is not None else class_id
    cls = _get_class_or_404(cid)
    doc_id = db.add_knowledge_doc(cls["code"], body.title, body.content, class_id=cls["id"])
    return {"ok": True, "id": doc_id}


@app.delete("/api/rag/docs/{doc_id}")
def rag_del_doc(doc_id: int, class_id: int = 1, u=Depends(teacher_only)):
    cls = _get_class_or_404(class_id)
    if not db.delete_knowledge_doc(doc_id, cls["code"], class_id=cls["id"]):
        raise HTTPException(404, "Không tìm thấy tài liệu")
    return {"ok": True}


class RagConfigBody(BaseModel):
    provider: str  # local | gemini | openai | ollama
    model: str = ""
    base_url: str = ""
    api_key: str | None = None  # None = giữ nguyên key cũ, "" = xoá key


@app.get("/api/rag/config")
def rag_get_config(u=Depends(teacher_only)):
    cfg = rag.get_rag_config()
    return {
        "provider": cfg["provider"],
        "model": cfg["model"],
        "base_url": cfg["base_url"],
        "has_saved_key": bool(cfg["api_key"]),
        "has_env_key": bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("OPENAI_API_KEY")),
    }


@app.put("/api/rag/config")
def rag_put_config(body: RagConfigBody, u=Depends(teacher_only)):
    prov = body.provider.strip().lower()
    if prov not in {"local", "gemini", "openai", "ollama"}:
        raise HTTPException(400, "Provider chỉ nhận: local, gemini, openai, ollama")
    updates = {
        "rag_provider": prov,
        "rag_model": body.model.strip(),
        "rag_base_url": body.base_url.strip(),
    }
    if body.api_key is not None:
        updates["rag_api_key"] = body.api_key.strip()
    db.set_settings(updates)
    return {"ok": True}


@app.get("/api/teacher/tg-latest")
def teacher_tg_latest(u=Depends(teacher_only)):
    ev_file = DATA_DIR / "tg_last_event.json"
    if not ev_file.exists():
        return {"ts": 0}
    try:
        return json.loads(ev_file.read_text(encoding="utf-8"))
    except Exception:
        return {"ts": 0}
