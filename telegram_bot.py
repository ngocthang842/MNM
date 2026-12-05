"""
Telegram Bot Điểm danh AI (@diemdanh_winai_bot):
- Cho phép giảng viên chụp/gửi ảnh lớp từ điện thoại kèm ngày (VD: "buổi điểm danh 5/12", "MNM-02 5/12")
  để tự động nhận diện khuôn mặt (YuNet) và đẩy thẳng lên Web đúng lớp, đúng ngày.
- Hỗ trợ các lệnh nhanh: /start, /dangnhap, /lop, /luu, /vang, /dangxuat.
- Dùng 100% thư viện chuẩn Python (urllib, json, threading) + OpenCV, không cần cài thêm package ngoài.
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from datetime import date
from pathlib import Path
from typing import Any

import cv2
import numpy as np

import db
import rag

ROOT = Path(__file__).parent.resolve()
DATA_DIR = Path(os.environ.get("DIEMDANH_DATA_DIR", ROOT / "data"))
TG_CFG_FILE = DATA_DIR / "telegram.json"
TG_EVENT_FILE = DATA_DIR / "tg_last_event.json"
PUBLIC_URL_FILE = DATA_DIR / "public_url.txt"


def _emit_ui_event(cls: dict, target_date: str, action: str = "upload", faces: int = 0) -> None:
    try:
        TG_EVENT_FILE.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "ts": time.time(),
            "class_id": cls["id"],
            "class_code": cls["code"],
            "date": target_date,
            "action": action,
            "faces": faces,
        }
        TG_EVENT_FILE.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    except Exception:
        pass

_CFG_LOCK = threading.Lock()
_PENDING_OVERWRITES: dict[str, dict[str, Any]] = {}


def load_tg_config() -> dict[str, Any]:
    with _CFG_LOCK:
        if not TG_CFG_FILE.exists():
            return {"bot_token": "", "allowed_chat_ids": [], "default_class_by_chat": {}}
        try:
            data = json.loads(TG_CFG_FILE.read_text(encoding="utf-8"))
            data.setdefault("bot_token", "")
            data.setdefault("allowed_chat_ids", [])
            data.setdefault("default_class_by_chat", {})
            return data
        except Exception:
            return {"bot_token": "", "allowed_chat_ids": [], "default_class_by_chat": {}}


def save_tg_config(cfg: dict[str, Any]) -> None:
    with _CFG_LOCK:
        TG_CFG_FILE.parent.mkdir(parents=True, exist_ok=True)
        TG_CFG_FILE.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")


def _get_public_url() -> str:
    try:
        if PUBLIC_URL_FILE.exists():
            u = PUBLIC_URL_FILE.read_text(encoding="utf-8").strip().rstrip("/")
            if u.startswith("http"):
                return u
    except Exception:
        pass
    return "http://localhost:8000"


def tg_call(token: str, method: str, payload: dict[str, Any] | None = None, timeout: int = 30) -> dict[str, Any]:
    url = f"https://api.telegram.org/bot{token}/{method}"
    data = json.dumps(payload or {}).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def tg_send_message(
    token: str,
    chat_id: int | str,
    text: str,
    reply_markup: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    payload: dict[str, Any] = {
        "chat_id": chat_id,
        "text": text,
        "parse_mode": "HTML",
        "disable_web_page_preview": True,
    }
    if reply_markup:
        payload["reply_markup"] = reply_markup
    try:
        return tg_call(token, "sendMessage", payload, timeout=15)
    except Exception:
        # Fallback không parse_mode nếu lỡ có ký tự HTML lạ
        payload.pop("parse_mode", None)
        try:
            return tg_call(token, "sendMessage", payload, timeout=15)
        except Exception:
            return None


def tg_send_photo_bytes(
    token: str,
    chat_id: int | str,
    img_bytes: bytes,
    caption: str = "",
    filename: str = "detected.jpg",
) -> None:
    url = f"https://api.telegram.org/bot{token}/sendPhoto"
    boundary = f"----TgBoundary{uuid.uuid4().hex}"
    parts: list[bytes] = []

    def _add_field(name: str, value: str) -> None:
        parts.append(
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n".encode("utf-8")
        )

    _add_field("chat_id", str(chat_id))
    if caption:
        _add_field("caption", caption[:1024])
        _add_field("parse_mode", "HTML")

    parts.append(
        (
            f"--{boundary}\r\n"
            f"Content-Disposition: form-data; name=\"photo\"; filename=\"{filename}\"\r\n"
            f"Content-Type: image/jpeg\r\n\r\n"
        ).encode("utf-8")
        + img_bytes
        + b"\r\n"
    )
    parts.append(f"--{boundary}--\r\n".encode("utf-8"))
    body = b"".join(parts)

    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            resp.read()
    except Exception:
        if caption:
            tg_send_message(token, chat_id, caption)


def tg_download_file(token: str, file_id: str) -> bytes | None:
    info = tg_call(token, "getFile", {"file_id": file_id}, timeout=20)
    if not info.get("ok"):
        return None
    file_path = info["result"]["file_path"]
    dl_url = f"https://api.telegram.org/file/bot{token}/{file_path}"
    with urllib.request.urlopen(dl_url, timeout=45) as resp:
        return resp.read()


def parse_class_and_date(text: str, default_class_id: int = 1) -> tuple[dict, str]:
    """Tách lớp học (nếu ghi trong caption) và ngày học (VD 'buổi điểm danh 5/12' -> 2026-12-05)."""
    classes = db.list_classes()
    if not classes:
        raise RuntimeError("Chưa có lớp học nào trong cơ sở dữ liệu.")

    chosen_cls = next((c for c in classes if c["id"] == default_class_id), classes[0])
    t_plain = rag.strip_accents(text or "").lower()
    t_compact = re.sub(r"[^a-z0-9]", "", t_plain)

    for c in classes:
        code_plain = rag.strip_accents(c["code"]).lower()
        code_compact = re.sub(r"[^a-z0-9]", "", code_plain)
        name_plain = rag.strip_accents(c["name"]).lower()
        if (code_plain and code_plain in t_plain) or (code_compact and code_compact in t_compact):
            chosen_cls = c
            break
        if name_plain and len(name_plain) >= 3 and re.search(rf"\b{re.escape(name_plain)}\b", t_plain):
            chosen_cls = c
            break

    known_dates = [r["date"] if isinstance(r, dict) else str(r) for r in db.list_roll_dates(chosen_cls["code"], class_id=chosen_cls["id"])]
    dates = rag.extract_dates(text or "", known_dates=known_dates, today=date.today())
    target_date = dates[0] if dates else date.today().isoformat()
    return chosen_cls, target_date


def _draw_annotated_preview(raw_bytes: bytes, faces: list[dict]) -> bytes | None:
    arr = np.frombuffer(raw_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return None
    h, w = img.shape[:2]
    max_side = 1280
    scale = min(1.0, max_side / max(h, w))
    if scale < 1.0:
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

    for idx, f in enumerate(faces, 1):
        x1 = int(f["x"] * scale)
        y1 = int(f["y"] * scale)
        x2 = int((f["x"] + f["w"]) * scale)
        y2 = int((f["y"] + f["h"]) * scale)
        cv2.rectangle(img, (x1, y1), (x2, y2), (34, 197, 94), 2)
        cv2.putText(
            img,
            str(idx),
            (x1, max(16, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    return buf.tobytes() if ok else None


def _process_and_publish_roll(token: str, chat_id: int | str, cls: dict, target_date: str, raw: bytes) -> None:
    import app as web_app

    roll = web_app._detect_and_store_sync(target_date, raw, cls)
    if roll is None:
        tg_send_message(token, chat_id, "❌ Không đọc được định dạng ảnh này. Thầy/cô gửi lại ảnh JPG/PNG nhé.")
        return

    vn_d = rag.fmt_vn_date(target_date)
    n_faces = len(roll["faces"])
    _emit_ui_event(cls, target_date, action="upload", faces=n_faces)
    pub = _get_public_url()
    summary = (
        f"✅ <b>Đã đẩy ảnh lên Web thành công!</b>\n"
        f"• Lớp: <b>{cls['code']}</b> ({cls['name']})\n"
        f"• Ngày điểm danh: <b>{vn_d}</b>\n"
        f"• Số khuôn mặt cắt được: <b>{n_faces}</b> khuôn mặt\n\n"
        f"👨‍🏫 Trang Giáo viên: {pub}/teacher\n"
        f"🎓 Link Sinh viên tự điểm danh: {pub}/"
    )
    preview = _draw_annotated_preview(raw, roll["faces"])
    if preview:
        tg_send_photo_bytes(token, chat_id, preview, caption=summary)
    else:
        tg_send_message(token, chat_id, summary)


def _is_authorized(cfg: dict[str, Any], chat_id: int | str) -> bool:
    return str(chat_id) in {str(x) for x in cfg.get("allowed_chat_ids", [])}


def _send_class_picker(token: str, chat_id: int | str, default_cid: int) -> None:
    classes = db.list_classes()
    keyboard = []
    for c in classes:
        mark = "✅ " if c["id"] == default_cid else ""
        keyboard.append([{
            "text": f"{mark}{c['code']} — {c['name']}",
            "callback_data": f"set_cls:{c['id']}",
        }])
    tg_send_message(
        token,
        chat_id,
        "📚 <b>Chọn lớp học mặc định</b> khi gửi ảnh điểm danh:",
        reply_markup={"inline_keyboard": keyboard},
    )


def _handle_text_command(token: str, chat_id: int | str, text: str) -> None:
    cfg = load_tg_config()
    msg = text.strip()
    low = msg.lower()
    chat_key = str(chat_id)
    default_cid = int(cfg["default_class_by_chat"].get(chat_key, 1))

    if low.startswith("/dangnhap") or low.startswith("/login"):
        parts = msg.split(maxsplit=1)
        if len(parts) < 2 or not parts[1].strip():
            tg_send_message(
                token,
                chat_id,
                "🔑 Nhập mật khẩu giáo viên theo cú pháp:\n<code>/dangnhap mat_khau_cua_ban</code>",
            )
            return
        pw = parts[1].strip()
        if db.verify_teacher("admin", pw):
            allowed = {str(x) for x in cfg.get("allowed_chat_ids", [])}
            allowed.add(chat_key)
            cfg["allowed_chat_ids"] = sorted(allowed)
            save_tg_config(cfg)
            classes = db.list_classes()
            cur_cls = next((c for c in classes if c["id"] == default_cid), classes[0] if classes else None)
            cls_label = f"{cur_cls['code']} ({cur_cls['name']})" if cur_cls else "MNM-01"
            tg_send_message(
                token,
                chat_id,
                f"🔓 <b>Xác thực giáo viên thành công!</b>\n"
                f"• Lớp mặc định hiện tại: <b>{cls_label}</b>\n\n"
                f"📸 Bây giờ thầy/cô chỉ cần <b>gửi ảnh cả lớp</b> kèm chú thích như:\n"
                f"<code>buổi điểm danh 5/12</code> hoặc <code>MNM-02 5/12</code>\n"
                f"→ Hệ thống sẽ tự cắt mặt và đẩy thẳng lên Web đúng ngày đó!",
            )
        else:
            tg_send_message(token, chat_id, "❌ Mật khẩu giáo viên chưa đúng. Thầy/cô thử lại nhé.")
        return

    if low.startswith("/start") or low.startswith("/help"):
        if not _is_authorized(cfg, chat_id):
            tg_send_message(
                token,
                chat_id,
                "👋 Chào thầy/cô! Đây là <b>Bot Điểm danh AI</b>.\n\n"
                "Để bảo mật dữ liệu lớp học, thầy/cô xác thực 1 lần bằng lệnh:\n"
                "<code>/dangnhap mat_khau_giao_vien</code>\n\n"
                "Sau khi xác thực, chỉ cần chụp ảnh lớp gửi vào đây kèm ngày (VD: <code>buổi điểm danh 5/12</code>) là ảnh tự động lên Web.",
            )
            return
        classes = db.list_classes()
        cur_cls = next((c for c in classes if c["id"] == default_cid), classes[0] if classes else None)
        cls_label = f"{cur_cls['code']} ({cur_cls['name']})" if cur_cls else "Chưa chọn"
        tg_send_message(
            token,
            chat_id,
            f"🤖 <b>Bot Điểm danh AI đã sẵn sàng!</b>\n"
            f"• Lớp đang chọn: <b>{cls_label}</b>\n\n"
            f"<b>Cách dùng nhanh trên điện thoại:</b>\n"
            f"1. Chụp/gửi ảnh lớp kèm chú thích ngày: <code>buổi điểm danh 5/12</code> hoặc <code>MNM-02 5/12</code> (không ghi ngày = hôm nay).\n"
            f"2. Dùng /lop để đổi lớp mặc định.\n"
            f"3. Dùng /luu [ngày] để chốt lưu buổi.\n"
            f"4. Dùng /vang [ngày] để xem nhanh ai vắng.",
        )
        return

    if not _is_authorized(cfg, chat_id):
        tg_send_message(
            token,
            chat_id,
            "🔒 Thầy/cô chưa xác thực quyền giáo viên. Vui lòng nhắn:\n<code>/dangnhap mat_khau_giao_vien</code>",
        )
        return

    if low.startswith("/dangxuat"):
        cfg["allowed_chat_ids"] = [x for x in cfg.get("allowed_chat_ids", []) if str(x) != chat_key]
        save_tg_config(cfg)
        tg_send_message(token, chat_id, "🔒 Đã đăng xuất tài khoản giáo viên trên Telegram.")
        return

    if low.startswith("/lop"):
        arg = msg.split(maxsplit=1)[1].strip() if len(msg.split(maxsplit=1)) > 1 else ""
        if arg:
            cls, _ = parse_class_and_date(arg, default_class_id=default_cid)
            cfg["default_class_by_chat"][chat_key] = cls["id"]
            save_tg_config(cfg)
            tg_send_message(token, chat_id, f"✅ Đã chuyển lớp mặc định sang <b>{cls['code']} ({cls['name']})</b>.")
        else:
            _send_class_picker(token, chat_id, default_cid)
        return

    if low.startswith("/luu"):
        arg = msg.split(maxsplit=1)[1].strip() if len(msg.split(maxsplit=1)) > 1 else ""
        cls, target_date = parse_class_and_date(arg, default_class_id=default_cid)
        roll = db.get_roll(target_date, cls["code"], class_id=cls["id"])
        if not roll:
            tg_send_message(
                token,
                chat_id,
                f"⚠️ Lớp <b>{cls['code']}</b> ngày <b>{rag.fmt_vn_date(target_date)}</b> chưa có phiên ảnh nào để lưu.",
            )
            return
        claims = roll.get("claims", {})
        present_items = [
            {"student_id": sid, "crop": info.get("crop", ""), "source": info.get("source", "student")}
            for sid, info in claims.items()
        ]
        prev = db.get_session_detail(target_date, cls["code"], class_id=cls["id"])
        excused_ids = prev.get("excused_ids", []) if prev else []
        db.save_session(target_date, cls["code"], present_items, excused_ids=excused_ids, class_id=cls["id"])
        _emit_ui_event(cls, target_date, action="save", faces=len(present_items))
        total_stu = len(db.list_students(class_id=cls["id"]))
        tg_send_message(
            token,
            chat_id,
            f"💾 <b>Đã chốt lưu buổi {rag.fmt_vn_date(target_date)} — {cls['code']}</b>\n"
            f"• Có mặt: <b>{len(present_items)}/{total_stu}</b> sinh viên.",
        )
        return

    if low.startswith("/vang"):
        arg = msg.split(maxsplit=1)[1].strip() if len(msg.split(maxsplit=1)) > 1 else ""
        cls, target_date = parse_class_and_date(arg, default_class_id=default_cid)
        if not arg:
            sessions = db.list_sessions(cls["code"], class_id=cls["id"])
            if sessions:
                target_date = sessions[0]["date"]
        det = db.get_session_detail(target_date, cls["code"], class_id=cls["id"])
        if not det:
            tg_send_message(
                token,
                chat_id,
                f"📅 Lớp <b>{cls['code']}</b> ngày <b>{rag.fmt_vn_date(target_date)}</b> chưa có buổi điểm danh được lưu.",
            )
            return
        all_stu = db.list_students(class_id=cls["id"])
        present_set = set(det["present_ids"])
        absent_students = [s for s in all_stu if s["id"] not in present_set]
        abs_list = absent_students[:25]
        names = ", ".join(f"{s['id']} {s['name']}" for s in abs_list)
        extra = f"\n<i>(và {len(absent_students) - 25} bạn khác...)</i>" if len(absent_students) > 25 else ""
        tg_send_message(
            token,
            chat_id,
            f"📋 <b>Báo cáo {cls['code']} — {rag.fmt_vn_date(target_date)}</b>\n"
            f"• Có mặt: <b>{len(det['present_ids'])}/{len(all_stu)}</b>\n"
            f"• Vắng ({len(absent_students)}): {names or 'Không có'}{extra}",
        )
        return

    # Tin nhắn thường: hướng dẫn ngắn gọn
    tg_send_message(
        token,
        chat_id,
        "📸 Để đẩy ảnh điểm danh lên Web, thầy/cô gửi <b>ảnh lớp</b> kèm chú thích ngày (VD: <code>buổi điểm danh 5/12</code>).\n"
        "Hoặc dùng các lệnh: /lop · /luu · /vang",
    )


def _handle_photo_message(token: str, message: dict[str, Any]) -> None:
    chat_id = message["chat"]["id"]
    cfg = load_tg_config()
    if not _is_authorized(cfg, chat_id):
        tg_send_message(
            token,
            chat_id,
            "🔒 Thầy/cô vui lòng xác thực quyền giáo viên trước khi gửi ảnh:\n<code>/dangnhap mat_khau_giao_vien</code>",
        )
        return

    file_id = None
    if message.get("photo"):
        file_id = message["photo"][-1]["file_id"]
    elif message.get("document") and str(message["document"].get("mime_type", "")).startswith("image/"):
        file_id = message["document"]["file_id"]

    if not file_id:
        return

    caption = message.get("caption") or ""
    default_cid = int(cfg["default_class_by_chat"].get(str(chat_id), 1))
    cls, target_date = parse_class_and_date(caption, default_class_id=default_cid)
    vn_d = rag.fmt_vn_date(target_date)

    tg_send_message(token, chat_id, f"⏳ Đang nhận ảnh và chạy AI nhận diện cho <b>{cls['code']}</b> ngày <b>{vn_d}</b>...")

    raw = tg_download_file(token, file_id)
    if not raw:
        tg_send_message(token, chat_id, "❌ Không tải được ảnh từ Telegram, thầy/cô thử gửi lại nhé.")
        return

    existing_sess = db.get_session_detail(target_date, cls["code"], class_id=cls["id"])
    existing_roll = db.get_roll(target_date, cls["code"], class_id=cls["id"])
    if existing_sess or (existing_roll and existing_roll.get("claims")):
        key = uuid.uuid4().hex[:10]
        _PENDING_OVERWRITES[key] = {
            "chat_id": str(chat_id),
            "class_id": cls["id"],
            "date": target_date,
            "raw": raw,
            "ts": time.time(),
        }
        # Dọn pending cũ > 15 phút
        now_ts = time.time()
        for k in [k for k, v in _PENDING_OVERWRITES.items() if now_ts - v["ts"] > 900]:
            _PENDING_OVERWRITES.pop(k, None)

        total_stu = len(db.list_students(class_id=cls["id"]))
        info_old = (
            f"đã lưu ({len(existing_sess['present_ids'])}/{total_stu} SV)"
            if existing_sess
            else f"đang mở ({len(existing_roll['claims'])} SV đã chọn mặt)"
        )
        tg_send_message(
            token,
            chat_id,
            f"⚠️ Lớp <b>{cls['code']}</b> ngày <b>{vn_d}</b> đã có dữ liệu {info_old}.\n"
            f"Thầy/cô muốn ghi đè bằng ảnh mới này không?",
            reply_markup={
                "inline_keyboard": [[
                    {"text": "✅ Ghi đè ảnh mới", "callback_data": f"ow_yes:{key}"},
                    {"text": "❌ Huỷ", "callback_data": f"ow_no:{key}"},
                ]]
            },
        )
        return

    _process_and_publish_roll(token, chat_id, cls, target_date, raw)


def _handle_callback_query(token: str, cb: dict[str, Any]) -> None:
    cb_id = cb["id"]
    chat_id = cb["message"]["chat"]["id"]
    data = cb.get("data", "")

    try:
        tg_call(token, "answerCallbackQuery", {"callback_query_id": cb_id}, timeout=10)
    except Exception:
        pass

    cfg = load_tg_config()
    if not _is_authorized(cfg, chat_id):
        return

    if data.startswith("set_cls:"):
        cid = int(data.split(":", 1)[1])
        cls = db.get_class(cid)
        if cls:
            cfg["default_class_by_chat"][str(chat_id)] = cid
            save_tg_config(cfg)
            tg_send_message(
                token,
                chat_id,
                f"✅ Đã chọn lớp mặc định: <b>{cls['code']} ({cls['name']})</b>.\n"
                f"Thầy/cô gửi ảnh lớp kèm ngày (VD: <code>buổi điểm danh 5/12</code>) ngay được rồi!",
            )
    elif data.startswith("ow_yes:"):
        key = data.split(":", 1)[1]
        item = _PENDING_OVERWRITES.pop(key, None)
        if not item or item["chat_id"] != str(chat_id):
            tg_send_message(token, chat_id, "⚠️ Yêu cầu này đã hết hạn, thầy/cô vui lòng gửi lại ảnh.")
            return
        cls = db.get_class(item["class_id"])
        if cls:
            _process_and_publish_roll(token, chat_id, cls, item["date"], item["raw"])
    elif data.startswith("ow_no:"):
        key = data.split(":", 1)[1]
        _PENDING_OVERWRITES.pop(key, None)
        tg_send_message(token, chat_id, "👌 Đã giữ nguyên dữ liệu buổi học cũ, không ghi đè.")


def run_polling(stop_event: threading.Event | None = None) -> None:
    cfg = load_tg_config()
    token = (cfg.get("bot_token") or os.environ.get("TELEGRAM_BOT_TOKEN", "")).strip()
    if not token:
        return

    offset = 0
    while stop_event is None or not stop_event.is_set():
        try:
            res = tg_call(
                token,
                "getUpdates",
                {"offset": offset, "timeout": 25, "allowed_updates": ["message", "callback_query"]},
                timeout=35,
            )
            if not res.get("ok"):
                time.sleep(3)
                continue
            for upd in res.get("result", []):
                offset = max(offset, upd["update_id"] + 1)
                try:
                    if "callback_query" in upd:
                        _handle_callback_query(token, upd["callback_query"])
                    elif "message" in upd:
                        m = upd["message"]
                        if m.get("photo") or (m.get("document") and str(m["document"].get("mime_type", "")).startswith("image/")):
                            _handle_photo_message(token, m)
                        elif m.get("text"):
                            _handle_text_command(token, m["chat"]["id"], m["text"])
                except Exception as exc:
                    import traceback
                    traceback.print_exc()
                    cid = (
                        upd.get("callback_query", {}).get("message", {}).get("chat", {}).get("id")
                        or upd.get("message", {}).get("chat", {}).get("id")
                    )
                    if cid:
                        tg_send_message(token, cid, f"⚠️ Lỗi xử lý Telegram Bot: <code>{exc}</code>")
        except urllib.error.HTTPError as e:
            if e.code == 409:
                # Conflict nếu có tiến trình khác đang polling cùng token
                time.sleep(5)
            else:
                time.sleep(3)
        except Exception:
            time.sleep(3)


def start_background() -> threading.Thread | None:
    cfg = load_tg_config()
    token = (cfg.get("bot_token") or os.environ.get("TELEGRAM_BOT_TOKEN", "")).strip()
    if not token:
        return None
    t = threading.Thread(target=run_polling, daemon=True, name="telegram-bot-polling")
    t.start()
    return t


if __name__ == "__main__":
    db.init_db()
    print("Đang chạy Telegram Bot Điểm danh AI (@diemdanh_winai_bot)...", flush=True)
    run_polling()
