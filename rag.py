"""
Hệ thống Trợ lý Hỏi đáp Điểm danh bằng Ngôn ngữ Tự nhiên (Vietnamese Hybrid RAG + XLNNTN).

Kiến trúc 3 tầng:
1. Tiền xử lý XLNNTN tiếng Việt (NLP):
   - Chuẩn hoá Unicode NFC, mở rộng từ viết tắt/khẩu ngữ sinh viên, tách token song ngữ
     (kênh giữ dấu + kênh bỏ dấu), lọc hư từ (stopwords), trích xuất n-gram từ & ký tự.
   - Nhận diện thực thể (NER) & Phân tích ý định (Intent + Coreference qua lịch sử hội thoại):
     nhận diện MSSV, tên/họ đệm sinh viên, biểu thức thời gian tiếng Việt ("hôm nay",
     "hôm qua", "buổi mới nhất", "ngày 4/11", "26/11/2026"...).
2. Truy xuất lai (Hybrid Retrieval):
   - Tự động lập chỉ mục động (Dynamic Indexing) từ SQLite (hồ sơ sinh viên, chi tiết buổi học,
     phiên đang mở thời gian thực, thống kê cảnh báo chuyên cần) + Kho tri thức tuỳ chỉnh (Knowledge Base).
   - Kết hợp điểm Okapi BM25 + Cosine Similarity trên vector Sublinear TF-IDF (NumPy) + Entity Reranking,
     có kiểm soát quyền truy cập theo vai trò (Giáo viên vs Sinh viên).
3. Sinh câu trả lời (Dual-Mode Generation):
   - Chế độ Local XLNNTN (mặc định, chạy offline 100% không cần API key, chính xác tuyệt đối số liệu).
   - Chế độ LLM RAG (hỗ trợ Google Gemini, OpenAI-compatible API, hoặc Ollama cục bộ).
"""
from __future__ import annotations

import json
import math
import os
import pickle
import re
import unicodedata
import urllib.error
import urllib.request
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

import db
import duc_nlp as duc

# ==================== 1. TIỀN XỬ LÝ NGÔN NGỮ TỰ NHIÊN TIẾNG VIỆT ====================

SLANG_MAP = {
    "ko": "không",
    "k": "không",
    "khong": "không",
    "hok": "không",
    "hong": "không",
    "chx": "chưa",
    "dc": "được",
    "đc": "được",
    "sv": "sinh viên",
    "hs": "sinh viên",
    "gv": "giáo viên",
    "mk": "mật khẩu",
    "pass": "mật khẩu",
    "dd": "điểm danh",
    "cc": "chuyên cần",
    "bn": "bao nhiêu",
    "bnh": "bao nhiêu",
    "ntn": "như thế nào",
    "cam": "cấm",
    "rot": "rớt",
    "ct": "cấm thi",
    "cp": "có phép",
    "kp": "không phép",
    "đk": "điều kiện",
    "dk": "điều kiện",
    "hq": "hôm qua",
    "hqua": "hôm qua",
    "hn": "hôm nay",
    "hnay": "hôm nay",
    "nghi": "nghỉ",
}

VI_STOPWORDS = {
    "là", "của", "và", "với", "những", "các", "được", "trong", "này", "đó",
    "thì", "mà", "ở", "ra", "vào", "nhé", "nha", "ạ", "ơi", "hãy", "giúp",
    "cho", "biết", "hỏi", "xem", "vậy", "thế", "nào", "như", "về", "một",
    "cái", "con", "người", "em", "mình", "tớ", "cậu", "thầy", "cô",
}

WORD_RE = re.compile(r"[0-9a-zA-ZÀ-ỹđĐ]+(?:[/-][0-9a-zA-ZÀ-ỹđĐ]+)*")


def strip_accents(text: str) -> str:
    s = unicodedata.normalize("NFD", text)
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    return s.replace("đ", "d").replace("Đ", "D")


def normalize_vi(text: str) -> str:
    text = unicodedata.normalize("NFC", text or "").strip()
    words = []
    for raw in text.split():
        clean = raw.lower().strip(".,?!:;\"'()[]{}")
        if clean in SLANG_MAP:
            words.append(SLANG_MAP[clean])
        else:
            words.append(raw)
    return " ".join(words)


def fmt_vn_date(iso_date: str) -> str:
    if re.match(r"^\d{4}-\d{2}-\d{2}$", iso_date or ""):
        y, m, d = iso_date.split("-")
        return f"{d}/{m}/{y}"
    return iso_date


def tokenize_vi(text: str, include_char_ngrams: bool = False) -> list[str]:
    """
    Tách token tiếng Việt kênh đôi (có dấu + không dấu) kèm word bigrams
    để bắt cụm từ ghép tiếng Việt ('chuyên cần', 'có phép', 'điểm danh', tên riêng).
    """
    norm = normalize_vi(text).lower()
    raw_tokens = WORD_RE.findall(norm)
    kept = [t for t in raw_tokens if t not in VI_STOPWORDS and len(t) > 0]
    plain = [strip_accents(t) for t in kept]

    features: list[str] = []
    for t, p in zip(kept, plain):
        features.append(t)
        if p != t:
            features.append(f"u:{p}")

    # Word bigrams giúp giữ ngữ nghĩa từ ghép 2 âm tiết tiếng Việt
    for i in range(len(kept) - 1):
        bg = f"{kept[i]}_{kept[i + 1]}"
        bg_plain = f"u:{plain[i]}_{plain[i + 1]}"
        features.append(bg)
        if plain[i] != kept[i] or plain[i + 1] != kept[i + 1]:
            features.append(bg_plain)

    # Character 3-grams không dấu giúp chịu lỗi chính tả nhẹ
    if include_char_ngrams:
        joined = " ".join(plain)
        compact = re.sub(r"\s+", " ", joined).strip()
        if len(compact) >= 3:
            for i in range(0, min(len(compact) - 2, 180)):
                tri = compact[i:i + 3]
                if " " not in tri:
                    features.append(f"c:{tri}")
    return features


# ==================== 2. NHẬN DIỆN THỰC THỂ (NER) & PHÂN TÍCH Ý ĐỊNH ====================

DATE_FULL_DMY = re.compile(r"\b(\d{1,2})[/-](\d{1,2})[/-](\d{4})\b")
DATE_FULL_YMD = re.compile(r"\b(\d{4})[/-](\d{1,2})[/-](\d{1,2})\b")
DATE_SHORT_DM = re.compile(r"(?:ngày|hôm|buổi|\b)\s*(\d{1,2})[/-](\d{1,2})(?![/-]\d)")
DATE_TEXT_DM = re.compile(r"ngày\s+(\d{1,2})\s+tháng\s+(\d{1,2})(?:\s+năm\s+(\d{4}))?")


def extract_dates(query: str, known_dates: list[str], today: date | None = None) -> list[str]:
    """Trích xuất ngày học (YYYY-MM-DD) từ câu hỏi tiếng Việt tự nhiên."""
    today = today or date.today()
    q_low = normalize_vi(query).lower()
    q_plain = strip_accents(q_low)
    found: list[str] = []

    def _add(d_str: str):
        if d_str and d_str not in found:
            found.append(d_str)

    # Biểu thức tương đối
    if any(k in q_low for k in ("hôm nay", "bữa nay", "ngay hom nay")) or "hom nay" in q_plain:
        _add(today.isoformat())
    if "hôm qua" in q_low or "hom qua" in q_plain:
        _add((today - timedelta(days=1)).isoformat())
    if "hôm kia" in q_low or "hom kia" in q_plain:
        _add((today - timedelta(days=2)).isoformat())

    sorted_dates = sorted(set(known_dates))
    if sorted_dates:
        if re.search(
            r"(?:buoi|lan|ngay)\s+(?:hoc\s+|diem\s+danh\s+)?(?:moi\s+nhat|gan\s+nhat|gan\s+day\s+nhat|cuoi(?:\s+cung)?|vua\s+roi|vua\s+qua)",
            q_plain,
        ):
            _add(sorted_dates[-1])
        if re.search(r"buoi\s+(?:hoc\s+|diem\s+danh\s+)?dau(?:\s+tien)?", q_plain):
            _add(sorted_dates[0])
        if re.search(r"buoi\s+(?:hoc\s+|diem\s+danh\s+)?(?:truoc(?!\s+do)|ap\s+chot)", q_plain) and len(sorted_dates) >= 2:
            _add(sorted_dates[-2])
        if re.search(r"(?:cac|may|nhung|3)\s+buoi\s+(?:hoc\s+)?gan\s+(?:day|nhat)", q_plain):
            for kd in sorted_dates[-3:]:
                _add(kd)

    # Ngày đầy đủ YYYY-MM-DD
    for m in DATE_FULL_YMD.finditer(q_low):
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 1 <= mo <= 12 and 1 <= d <= 31:
            _add(f"{y:04d}-{mo:02d}-{d:02d}")

    # Ngày đầy đủ DD/MM/YYYY
    for m in DATE_FULL_DMY.finditer(q_low):
        d, mo, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 1 <= mo <= 12 and 1 <= d <= 31:
            _add(f"{y:04d}-{mo:02d}-{d:02d}")

    # "ngày D tháng M [năm Y]"
    for m in DATE_TEXT_DM.finditer(q_low):
        d, mo = int(m.group(1)), int(m.group(2))
        y = int(m.group(3)) if m.group(3) else None
        if 1 <= mo <= 12 and 1 <= d <= 31:
            if y:
                _add(f"{y:04d}-{mo:02d}-{d:02d}")
            else:
                suffix = f"-{mo:02d}-{d:02d}"
                matched = [kd for kd in reversed(sorted_dates) if kd.endswith(suffix)]
                _add(matched[0] if matched else f"{today.year:04d}{suffix}")

    # Ngắn gọn DD/MM (tránh trùng với DD/MM/YYYY đã bắt)
    cleaned = DATE_FULL_DMY.sub(" ", DATE_FULL_YMD.sub(" ", q_low))
    for m in DATE_SHORT_DM.finditer(cleaned):
        d, mo = int(m.group(1)), int(m.group(2))
        if 1 <= mo <= 12 and 1 <= d <= 31:
            suffix = f"-{mo:02d}-{d:02d}"
            matched = [kd for kd in reversed(sorted_dates) if kd.endswith(suffix)]
            _add(matched[0] if matched else f"{today.year:04d}{suffix}")

    return found


def extract_students(query: str, students: list[dict], user: dict) -> list[dict]:
    """
    Nhận diện sinh viên được nhắc tới trong câu hỏi (theo MSSV, họ tên đầy đủ,
    tên đệm + tên, hoặc đại từ nhân xưng 'tôi'/'em' nếu người hỏi là sinh viên).
    """
    q_norm = normalize_vi(query)
    q_clean_low = " ".join(WORD_RE.findall(q_norm.lower()))
    q_low = f" {q_clean_low} "
    q_words_plain = WORD_RE.findall(strip_accents(q_norm.lower()))
    q_plain = f" {' '.join(q_words_plain)} "

    matched: dict[str, dict] = {}

    # Nếu sinh viên tự hỏi về bản thân ("tôi", "mình", "em", "của tôi")
    if user.get("role") == "student":
        self_markers = (" tôi ", " của tôi ", " mình ", " của mình ", " em ", " của em ")
        if any(mk in q_low for mk in self_markers) or any(
            mk in q_plain for mk in (" toi ", " cua toi ")
        ):
            me = next((s for s in students if s["id"].lower() == user["user_id"].lower()), None)
            if me:
                matched[me["id"]] = me

    # 1. Khớp chính xác theo MSSV (không phân biệt hoa/thường)
    token_set = {t.lower() for t in WORD_RE.findall(q_norm)}
    for s in students:
        if s["id"].lower() in token_set:
            matched[s["id"]] = s

    # 2. Khớp họ tên đầy đủ (có dấu hoặc không dấu)
    for s in students:
        full_low = s["name"].lower().strip()
        full_plain = strip_accents(full_low)
        if f" {full_low} " in re.sub(r"[^\w\sÀ-ỹđĐ]", " ", q_low) or (
            len(full_plain.split()) >= 2
            and f" {full_plain} " in f" {' '.join(q_words_plain)} "
        ):
            matched[s["id"]] = s

    if matched:
        return list(matched.values())

    # 3. Khớp cụm 2 âm tiết cuối (tên đệm + tên, ví dụ "Ngọc Thắng", "Văn An")
    joined_plain = f" {' '.join(q_words_plain)} "
    joined_low = f" {' '.join(WORD_RE.findall(q_low))} "
    for s in students:
        parts = s["name"].lower().split()
        if len(parts) >= 2:
            tail2_low = " ".join(parts[-2:])
            tail2_plain = strip_accents(tail2_low)
            if f" {tail2_low} " in joined_low or f" {tail2_plain} " in joined_plain:
                matched[s["id"]] = s

    if matched:
        return list(matched.values())

    # 4. Khớp tên gọi 1 âm tiết khi đi sau danh xưng ("bạn Thắng", "sv An", "sinh viên Linh")
    honorific_re = re.compile(
        r"(?:bạn|ban|sinh viên|sinh vien|anh|chị|chi)\s+([a-zA-ZÀ-ỹđĐ]+)",
        re.IGNORECASE,
    )
    for m in honorific_re.finditer(q_norm):
        given = m.group(1).lower()
        given_plain = strip_accents(given)
        # Tìm khớp có dấu trước, nếu không có mới khớp không dấu
        exact_given = [s for s in students if s["name"].lower().split()[-1] == given]
        cands = exact_given or [
            s for s in students if strip_accents(s["name"].lower().split()[-1]) == given_plain
        ]
        for s in cands:
            matched[s["id"]] = s

    return list(matched.values())


_INTENT_MODEL_PATH = Path(__file__).parent / "models" / "intent_clf.pkl"
_INTENT_CLF_CACHE: dict[str, Any] | None = None
_INTENT_CLF_TRIED = False

_CLF_SLANG_NORM = {
    "k": "khong", "ko": "khong", "hok": "khong", "khum": "khong",
    "dc": "duoc", "đc": "duoc", "dk": "duoc",
    "sv": "sinh vien", "hs": "sinh vien",
    "gv": "giang vien",
    "kp": "khong phep", "cp": "co phep",
    "ct": "cam thi", "dd": "diem danh",
    "mk": "mat khau", "pw": "mat khau",
    "hp": "hoc phi", "hb": "hoc bong",
    "bn": "bao nhieu", "hq": "hom qua", "hqua": "hom qua", "hn": "hom nay", "hnay": "hom nay",
    "e": "em", "r": "roi", "ntn": "nhu the nao",
}


def _load_intent_clf() -> dict[str, Any] | None:
    global _INTENT_CLF_CACHE, _INTENT_CLF_TRIED
    if not _INTENT_CLF_TRIED:
        _INTENT_CLF_TRIED = True
        if _INTENT_MODEL_PATH.exists():
            try:
                import warnings
                from sklearn.exceptions import InconsistentVersionWarning
                with warnings.catch_warnings(), _INTENT_MODEL_PATH.open("rb") as f:
                    warnings.simplefilter("error", InconsistentVersionWarning)
                    _INTENT_CLF_CACHE = pickle.load(f)
            except Exception:
                _INTENT_CLF_CACHE = None
    return _INTENT_CLF_CACHE


def _preprocess_for_clf(query: str, entities_students: list[dict]) -> str:
    s = query.strip()
    s = re.sub(r"\b\d{7,12}\b", " __mssv__ ", s)
    s = re.sub(r"\b\d{1,2}[/-]\d{1,2}(?:[/-]\d{2,4})?\b", " __ngay__ ", s)
    s_plain = strip_accents(s).lower()
    for st in entities_students:
        nm_plain = strip_accents(st.get("name", "")).lower().strip()
        if nm_plain and nm_plain in s_plain:
            s_plain = s_plain.replace(nm_plain, " __sv__ ")
    tokens = re.findall(r"[a-z0-9_]+|%", s_plain)
    out: list[str] = []
    for t in tokens:
        if t in _CLF_SLANG_NORM:
            out.extend(_CLF_SLANG_NORM[t].split())
        else:
            out.append(t)
    return " ".join(out)


def _predict_intent_ml(query: str, entities_students: list[dict]) -> tuple[str | None, float]:
    bundle = _load_intent_clf()
    if not bundle or "pipeline" not in bundle:
        return None, 0.0
    pipe = bundle["pipeline"]
    text = _preprocess_for_clf(query, entities_students)
    if not text:
        return None, 0.0
    probs = pipe.predict_proba([text])[0]
    best_idx = int(np.argmax(probs))
    return str(pipe.classes_[best_idx]), float(probs[best_idx])


def _rule_classify_intent(query: str, entities_students: list[dict], entities_dates: list[str]) -> str:
    """Phân loại ý định câu hỏi tiếng Việt theo bộ luật dự phòng."""
    q_plain = strip_accents(normalize_vi(query).lower())

    if any(k in q_plain for k in (
        "lich thi", "phong thi", "hoc phi", "hoc bong", "phuc khao", "gpa", "thang diem 4",
        "diem ren luyen", "hoan thi", "bao luu", "giay xac nhan", "bang diem", "dang ky hoc phan",
        "thoi tiet", "ke chuyen", "lam bai tap", "diem thi", "qua mon",
    )) and not any(k in q_plain for k in ("cam thi", "du dieu kien thi", "dieu kien du thi", "diem danh")):
        return "out_of_scope"

    if any(k in q_plain for k in (
        "khieu nai", "bao vang oan", "bi danh vang", "bi ghi vang", "nhan nham nguoi",
        "sua diem danh", "diem danh nham", "co di hoc ma", "nop giay phep",
    )):
        return "appeal"

    if any(k in q_plain for k in (
        "yunet", "sface", "0.36", "do chinh xac", "luu o dau", "bao mat", "goi y ai",
        "diem danh thu cong", "lop dong", "can gpu", "ma hoa", "he thong hoat dong",
        "mo hinh ai", "thuat toan", "chong diem danh ho", "2 buoi co anh",
    )):
        return "system_tech"

    if any(k in q_plain for k in (
        "quen mat khau", "doi mat khau", "mat khau mac dinh", "cach diem danh",
        "chon mat", "chon nham", "nhan sai ten", "khong tim thay mat", "nut goi y",
    )):
        return "how_to_use"

    rule_keywords = (
        "cach tinh", "cong thuc", "quy dinh", "quy che", "huong dan", "lam sao",
        "ket noi", "mang lan", "dien thoai", "gian lan",
    )
    if any(k in q_plain for k in rule_keywords) and not entities_students and not entities_dates:
        return "knowledge_qa"

    if entities_students and entities_dates:
        return "student_date_check"

    ban_keywords = (
        "cam thi", "du dieu kien", "dieu kien thi", "20%", "qua 20", "tren 20",
        "duoc nghi may", "nghi toi da", "nghi them", "nguong 20", "sap cam", "bi cam",
        "muc canh bao", "15%",
    )
    if any(k in q_plain for k in ban_keywords) and not entities_dates:
        return "check_ban_exam"

    if entities_students:
        return "student_summary"

    if any(k in q_plain for k in (
        "buoi nao vang nhieu", "buoi nao dong", "buoi nao it", "buoi vang nhieu nhat",
        "buoi di hoc dong nhat", "so sanh cac buoi", "xu huong",
    )):
        return "session_extreme"

    if entities_dates:
        return "session_summary"

    ranking_keywords = (
        "nhieu nhat", "it nhat", "thap nhat", "cao nhat", "canh bao",
        "can chu y", "can luu y", "duoi 80", "< 80", "top", "xep hang", "cham chi",
        "day du nhat", "chuyen can tot", "nguy co", "chuyen can kem",
    )
    if any(k in q_plain for k in ranking_keywords):
        return "at_risk_ranking"

    if any(k in q_plain for k in ("ai vang", "nhung ai vang", "ai di hoc", "co mat hom", "vang khong phep", "vang co phep")):
        return "session_summary"

    overview_keywords = (
        "tong quan", "thong ke", "bao nhieu sinh vien", "si so", "may buoi",
        "bao nhieu buoi", "tinh hinh lop", "trung binh", "da diem danh",
    )
    if any(k in q_plain for k in overview_keywords):
        return "class_overview"

    if re.match(r"^(?:xin chao|chao|hi|hello|alo|cam on|thanks|ok|tam biet)\b", q_plain) and len(q_plain.split()) <= 6:
        return "greeting"

    return "general_rag"


def classify_intent(query: str, entities_students: list[dict], entities_dates: list[str]) -> tuple[str, float, str]:
    """Kết hợp Mô hình ML đã train (TF-IDF + LogisticRegression) và Bộ luật bảo vệ thực thể."""
    q_plain = strip_accents(normalize_vi(query).lower())

    if not entities_dates and duc.has(duc.plain(query),'han nop|cham nhat|thoi han|bao lau') and duc.has(duc.plain(query),'giay|don xin nghi'):
        return 'knowledge_qa', 0.0, 'domain_rule'
    # Guard 1: Khiếu nại điểm danh sai -> ưu tiên appeal dù có ngày/SV
    if (
        any(k in q_plain for k in (
            "khieu nai", "bao vang oan", "bi danh vang", "bi ghi vang",
            "sua diem danh", "diem danh nham", "co di hoc ma", "nop giay phep",
            "nhan nham nguoi", "sao bao vang", "sao lai bao vang", "sao lai ghi vang",
            "sao van bi vang", "khong thay ten",
        ))
        or bool(re.search(r"\bdi hoc ma\b.*\b(bao|ghi|danh|van)\s*vang\b", q_plain))
    ):
        return "appeal", 0.99, "rule_guard"

    # Guard 2: Đã bắt được cả Sinh viên + Ngày cụ thể -> luôn là student_date_check
    if entities_students and entities_dates:
        return "student_date_check", 0.99, "rule_guard"

    routed = duc.route(query,entities_students,entities_dates)
    if routed:
        return routed, 0.0, "domain_rule"
    # Guard 2B: Hỏi quy định / công thức / cách tính (không gắn SV hay ngày) -> knowledge_qa
    if (
        any(k in q_plain for k in ("cach tinh", "cong thuc", "quy dinh", "quy che", "tinh the nao"))
        and not entities_students
        and not entities_dates
        and not any(k in q_plain for k in ("gpa", "thang diem 4", "hoc bong", "ren luyen"))
    ):
        return "knowledge_qa", 0.96, "rule_guard"

    # Guard 3: Hỏi cấm thi / đủ ĐK / còn được nghỉ mấy buổi (không gắn ngày cụ thể)
    ban_keywords = (
        "cam thi", "du dieu kien", "dieu kien thi", "20%", "qua 20", "tren 20",
        "duoc nghi may", "nghi toi da", "nghi them", "nguong 20", "sap cam", "bi cam",
        "muc canh bao", "15%",
    )
    if any(k in q_plain for k in ban_keywords) and not entities_dates:
        return "check_ban_exam", 0.95, "rule_guard"

    # Thử dự đoán bằng mô hình ML đã huấn luyện
    ml_label, ml_conf = _predict_intent_ml(query, entities_students)
    if ml_label and ml_conf >= 0.45:
        has_domain_word = any(
            w in q_plain for w in ("diem danh", "chuyen can", "cam thi", "co phep", "khong phep", "vang", "buoi hoc")
        )
        # Chống chặn nhầm out_of_scope / greeting khi câu thực chất chứa thực thể hoặc từ khoá điểm danh
        if ml_label == "out_of_scope" and (entities_students or entities_dates or has_domain_word):
            pass
        elif ml_label == "greeting" and (entities_students or entities_dates or len(q_plain.split()) > 7):
            pass
        elif ml_label == "student_date_check" and not (entities_students and entities_dates):
            pass
        elif ml_label == "student_summary" and not entities_students:
            pass
        else:
            return ml_label, round(ml_conf, 3), "ml_tfidf_logreg"

    return _rule_classify_intent(query, entities_students, entities_dates), round(ml_conf, 3), "rule_fallback"


_GROUP_CUE_RE = re.compile(
    r"\b(ai|nhung ai|bao nhieu ban|bao nhieu nguoi|bao nhieu sinh vien|ca lop|toan lop|lop minh|"
    r"tong quan|si so|danh sach|buoi nao|top|xep hang|cac ban|sinh vien nao|ban nao)\b"
)


def _has_group_cue(q_plain: str) -> bool:
    return bool(_GROUP_CUE_RE.search(q_plain))


def _focus_student_from_history(history: list[dict], students: list[dict], user: dict) -> list[dict]:
    """Tìm sinh viên đang là chủ thể hội thoại: đi lùi các câu hỏi trước,
    gặp câu nhắc tên SV -> trả về SV đó; gặp câu hỏi về cả lớp/nhóm -> dừng (chủ thể là lớp)."""
    for h in reversed(history[-10:]):
        if h.get("role") != "user":
            continue
        text = h.get("content", "")
        found = extract_students(text, students, user)
        if found:
            return found[:5]
        tp = " ".join(WORD_RE.findall(strip_accents(normalize_vi(text).lower())))
        if _has_group_cue(tp):
            return []
    return []


def analyze_query(
    query: str,
    students: list[dict],
    known_dates: list[str],
    user: dict,
    history: list[dict] | None = None,
) -> dict[str, Any]:
    """
    Phân tích toàn diện câu hỏi, giải quyết đồng tham chiếu (coreference) đa lượt
    từ lịch sử hội thoại (cả câu hỏi người dùng lẫn câu trả lời trước của Bot).
    """
    ents_stu = extract_students(query, students, user)
    ents_date = extract_dates(query, known_dates)

    q_plain = " ".join(WORD_RE.findall(strip_accents(normalize_vi(query).lower())))
    policy_question = not ents_stu and not ents_date and duc.route(query, [], []) == 'knowledge_qa'
    is_group_query = policy_question or bool(duc.comparison_target(duc.plain(query))) or any(
        g in q_plain for g in (
            "nhung ai", "sinh vien nao", "ban nao", "ai bi", "ai dang", "cac ban dang",
            "trong so cac", "top ", "danh sach", "ca lop", "toan lop",
        )
    )
    stu_pronouns = (
        "ban ay", "ban do", "ban nay", "sinh vien do", "sinh vien nay",
        "em ay", "em do", "anh ay", "chi ay", "3 ban nay", "ba ban nay",
    )
    date_pronouns = ("hom do", "buoi do", "ngay do", "buoi nay", "hom ay", "ngay ay")
    implicit_stu_followup = (
        not is_group_query
        and not ents_date
        and any(
            k in q_plain for k in (
                "con duoc nghi", "nghi toi da", "co bi cam thi", "vang nhung ngay nao",
                "nghi nhung ngay nao", "di hoc nhung ngay nao", "co phep may buoi",
                "khong phep may buoi", "ti le vang",
            )
        )
        and user.get("role") == "teacher"
    )
    implicit_date_followup = (
        not ents_stu
        and any(
            k in q_plain for k in (
                "nhung ai vang", "ai vang", "vang khong phep", "vang co phep",
                "ai co mat", "ai di hoc", "bao nhieu nguoi",
            )
        )
        and not any(k in q_plain for k in ("nhieu nhat", "tat ca", "tong", "hom nay"))
    )

    Followup_start = bool(re.match(r"^(?:the\s+con|vay\s+con|con\s+(?:ngay|hom|buoi|ban|sv))\b", q_plain))
    has_followup_cue = (
        Followup_start
        or any(kw in q_plain for kw in (*stu_pronouns, *date_pronouns))
        or implicit_stu_followup
        or implicit_date_followup
    )

    # Hỏi cụt kiểu "thế ngày 30/10 có đi học không", "hôm 23/10 nó có đi không", "thế ngày 28/10 thì sao":
    # nếu đoạn hội thoại gần nhất đang nói về 1 sinh viên -> giữ nguyên sinh viên đó (bộ nhớ chủ thể hội thoại).
    if (
        history
        and not ents_stu
        and not is_group_query
        and user.get("role") == "teacher"
        and not _has_group_cue(q_plain)
        and (
            ents_date
            or re.search(r"\b(no|nguoi nay|nguoi do|thang nay|con nay|ban kia)\b", q_plain)
            or re.match(r"^(?:the|vay|con|roi)\b", q_plain)
        )
        and re.search(
            r"\b(co di|di hoc|co mat|vang|nghi|thi sao|the nao|sao roi|co phep|khong phep|cam thi|diem danh)\b"
            r"|\b(no|nguoi nay|nguoi do)\b",
            q_plain,
        )
    ):
        focus = _focus_student_from_history(history, students, user)
        if focus:
            ents_stu = focus

    if history and re.search(r"\b(?:buoi|ngay|hom)\s+truoc\s+do\b", q_plain):
        sorted_kd = sorted(known_dates)
        for h in reversed(history[-6:]):
            if h.get("role") == "user":
                prev_dt = extract_dates(h.get("content", ""), known_dates)
                if prev_dt and prev_dt[0] in sorted_kd:
                    pos = sorted_kd.index(prev_dt[0])
                    if pos > 0:
                        ents_date = [sorted_kd[pos - 1]]
                    break

    if history and has_followup_cue:
        recent_turns = list(reversed(history[-6:]))
        need_stu = (
            not ents_stu
            and not is_group_query
            and (
                any(p in q_plain for p in stu_pronouns)
                or implicit_stu_followup
                or (bool(ents_date) and any(k in q_plain for k in ("co di hoc", "co mat", "vang")))
            )
        )
        if need_stu:
            for h in recent_turns:
                if h.get("role") == "user":
                    prev_stu = extract_students(h.get("content", ""), students, user)
                    if prev_stu:
                        ents_stu = prev_stu[:5]
                        break
            if not ents_stu and any(p in q_plain for p in ("3 ban nay", "ba ban nay", "ban do", "ban ay")):
                for h in recent_turns:
                    if h.get("role") == "assistant":
                        prev_stu = extract_students(h.get("content", ""), students, user)
                        if prev_stu:
                            ents_stu = prev_stu[:5]
                            break

        need_date = (
            not ents_date
            and not implicit_stu_followup
            and (
                any(p in q_plain for p in date_pronouns)
                or implicit_date_followup
                or bool(re.match(r"^(?:the\s+con|vay\s+con|con\s+(?:ngay|hom|buoi))\b", q_plain))
            )
        )
        if need_date:
            for h in recent_turns:
                if h.get("role") == "user":
                    prev_dt = extract_dates(h.get("content", ""), known_dates)
                    if prev_dt:
                        ents_date = prev_dt
                        break

    # Nếu sinh viên đăng nhập hỏi chung kiểu "Đã vắng mấy buổi?", "Điểm danh chưa?", "hq e co di hoc k?" -> gán chính SV đó
    if user.get("role") == "student" and not ents_stu and not policy_question and not is_group_query:
        personal_hints = (
            "vang may buoi", "nghi may buoi", "di hoc may buoi", "ti le", "chuyen can",
            "diem danh chua", "co mat chua", "cam thi", "du dieu kien", "20%", "bao nhieu buoi",
        )
        has_first_person = bool(re.search(r"\b(em|e|minh|toi|to)\b", q_plain))
        has_att_check = bool(re.search(r"\b(co di hoc|di hoc|co mat|diem danh|vang|nghi|co ten)\b", q_plain))
        if any(h in q_plain for h in personal_hints) or (has_first_person and has_att_check):
            me = next((s for s in students if s["id"].lower() == user["user_id"].lower()), None)
            if me:
                ents_stu = [me]

    intent, intent_conf, intent_src = classify_intent(query, ents_stu, ents_date)
    return {
        "normalized_query": normalize_vi(query),
        "intent": intent,
        "intent_confidence": intent_conf,
        "intent_source": intent_src,
        "students": ents_stu,
        "dates": ents_date,
    }


# ==================== 3. XÂY DỰNG KHO TRI THỨC ĐỘNG (CORPUS CHUNKING) ====================

BUILTIN_KB_DOCS = [
    {
        "id": "builtin:cong-thuc-chuyen-can",
        "title": "Quy định & Công thức tính tỉ lệ vắng / Cấm thi 20%",
        "content": (
            "Quy định chuyên cần & ngưỡng 20% cấm thi:\n"
            "- Vắng không phép tính 1.0 buổi vắng; Vắng có phép tính nhẹ 0.5 buổi vắng.\n"
            "- Tỉ lệ vắng (%) = (Vắng không phép + 0.5 × Vắng có phép) / Tổng số buổi đã học × 100.\n"
            "- Ngưỡng dự thi: Tỉ lệ vắng <= 15% là Đủ điều kiện dự thi; 15% < Tỉ lệ vắng <= 20% là Cảnh báo; "
            "Tỉ lệ vắng > 20% là Bị cấm thi."
        ),
    },
    {
        "id": "builtin:quy-trinh-diem-danh",
        "title": "Quy trình điểm danh khuôn mặt bằng AI và chống điểm danh hộ",
        "content": (
            "Quy trình điểm danh gồm 5 bước:\n"
            "1. Giáo viên chụp ảnh cả lớp và tải lên hệ thống theo ngày học.\n"
            "2. Mô hình AI YuNet (OpenCV ONNX) tự động phát hiện toạ độ các khuôn mặt và cắt ảnh từng mặt.\n"
            "3. Sinh viên đăng nhập tài khoản cá nhân (MSSV) qua Wi-Fi/LAN, bấm vào khuôn mặt của mình và "
            "nhập đúng MSSV + Họ tên để xác nhận (cơ chế khoá giao dịch đảm bảo mỗi khung chỉ 1 người chọn).\n"
            "4. Giáo viên kiểm tra trực quan thời gian thực, chỉnh sửa khung nếu sót và bấm 'Lưu buổi điểm danh'.\n"
            "5. Chống gian lận / điểm danh hộ: Hệ thống lưu ảnh cắt khuôn mặt qua từng buổi học để giáo viên "
            "đối chiếu chuỗi ảnh mặt của mỗi sinh viên theo thời gian."
        ),
    },
    {
        "id": "builtin:huong-dan-su-dung-lan",
        "title": "Hướng dẫn truy cập mạng LAN trên điện thoại và tài khoản đăng nhập",
        "content": (
            "Hướng dẫn đăng nhập và kết nối mạng LAN:\n"
            "- Sinh viên đăng nhập bằng MSSV (không phân biệt chữ hoa/thường), mật khẩu lần đầu mặc định chính là MSSV. "
            "Sinh viên nên đổi mật khẩu ngay sau lần đăng nhập đầu tiên (tối thiểu 6 ký tự).\n"
            "- Nếu quên mật khẩu, giáo viên có thể bấm 'Đặt lại MK' trong tab Data để đưa về mặc định (= MSSV).\n"
            "- Để sinh viên truy cập bằng điện thoại: Máy tính giáo viên chạy server với '--host 0.0.0.0', "
            "kiểm tra IPv4 Wi-Fi bằng lệnh 'ipconfig' (ví dụ http://192.168.1.5:8000) và mở cổng trên Windows Firewall."
        ),
    },
]


def _chunk_text(title: str, content: str, max_chars: int = 700) -> list[str]:
    """Chia nhỏ tài liệu dài thành các đoạn ngữ nghĩa (semantic paragraphs) vừa vặn cho RAG."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", content.strip()) if p.strip()]
    if not paragraphs:
        return [content.strip()] if content.strip() else []
    chunks: list[str] = []
    buf = ""
    for p in paragraphs:
        candidate = f"{buf}\n\n{p}".strip() if buf else p
        if len(candidate) <= max_chars:
            buf = candidate
        else:
            if buf:
                chunks.append(f"{title}\n{buf}")
            buf = p
    if buf:
        chunks.append(f"{title}\n{buf}")
    return chunks


def build_corpus(
    class_code: str,
    class_name: str,
    user: dict,
    class_id: int = 1,
) -> tuple[list[dict], dict[str, Any]]:
    """
    Xây dựng tập tài liệu RAG (chunks) từ dữ liệu trực tiếp trong SQLite + Kho tri thức,
    đồng thời lọc quyền truy cập dữ liệu theo vai trò người dùng.
    """
    is_teacher = user.get("role") == "teacher"
    viewer_sid = user.get("user_id", "")

    dash = db.dashboard_stats(class_code, class_id=class_id)
    students = db.list_students(class_id=class_id)
    stu_map = {s["id"]: s["name"] for s in students}
    sessions = db.list_sessions(class_code, class_id=class_id)  # giảm dần theo ngày
    rolls_dates = db.list_roll_dates(class_code, class_id=class_id)

    chunks: list[dict] = []

    # 1. Tài liệu quy chế mặc định + tài liệu giáo viên nạp thêm
    for doc in BUILTIN_KB_DOCS:
        chunks.append({
            "id": doc["id"],
            "doc_type": "knowledge",
            "title": doc["title"],
            "content": f"{doc['title']}\n{doc['content']}",
            "meta": {"source": "Tài liệu hệ thống"},
        })

    for custom in db.list_knowledge_docs(class_code, class_id=class_id):
        parts = _chunk_text(custom["title"], custom["content"])
        for idx, part in enumerate(parts):
            chunks.append({
                "id": f"kb:{custom['id']}:{idx}",
                "doc_type": "knowledge",
                "title": custom["title"] + (f" (Phần {idx + 1})" if len(parts) > 1 else ""),
                "content": part,
                "meta": {"source": f"Tri thức lớp học #{custom['id']}", "doc_id": custom["id"]},
            })

    # 2. Tổng quan lớp & Xếp hạng cảnh báo 20% (chỉ Giáo viên xem chi tiết cả lớp; SV xem số liệu chung)
    if is_teacher:
        banned_list = [s for s in dash["per_student"] if s.get("ban_status") == "banned"]
        warned_list = [s for s in dash["per_student"] if s.get("ban_status") == "warning"]
        ok_list = [s for s in dash["per_student"] if s.get("ban_status") == "ok"]
        top_good = sorted(dash["per_student"], key=lambda x: (x.get("absent_pct", 0), -x["count"], x["id"]))[:8]
        most_abs = sorted(
            dash["per_student"],
            key=lambda x: (-x.get("absent_pct", 0), -(x["total"] - x["count"]), x["id"]),
        )[:10]

        sess_trend_lines = "\n".join(
            f"  + Ngày {fmt_vn_date(ss['date'])}: có mặt {ss['present']}/{ss['total']} SV, vắng {ss['absent']} (có phép: {ss['excused']}), tỉ lệ tham gia {ss['pct']}%"
            for ss in dash.get("sessions_summary", [])
        ) or "  + Chưa có buổi nào"

        overview_txt = (
            f"Tổng quan điểm danh lớp {class_code} ({class_name}):\n"
            f"- Tổng số sinh viên: {dash['total_students']} sinh viên.\n"
            f"- Tổng số buổi đã chốt điểm danh: {dash['total_sessions']} buổi.\n"
            f"- Trung bình có mặt mỗi buổi: {dash['avg_present_per_session']}/{dash['total_students']} sinh viên.\n"
            f"- Tổng lượt có mặt: {dash['total_present_all']}; tổng lượt vắng: {dash['total_absent_all']} "
            f"(trong đó vắng có phép: {dash['total_excused_all']}).\n"
            f"- Phân loại điều kiện dự thi (ngưỡng vắng > 20% cấm thi): Đủ ĐK (<=15%): {len(ok_list)} SV; "
            f"Cảnh báo (15–20%): {len(warned_list)} SV; Bị cấm thi (>20%): {len(banned_list)} SV.\n"
            f"- Diễn biến từng buổi học:\n{sess_trend_lines}"
        )
        chunks.append({
            "id": f"class:overview:{class_code}",
            "doc_type": "class_overview",
            "title": f"Tổng quan & diễn biến chuyên cần lớp {class_code}",
            "content": overview_txt,
            "meta": {"source": "Thống kê SQLite"},
        })

        if dash["total_sessions"] > 0:
            banned_lines = (
                ", ".join(
                    f"{s['id']} {s['name']} (vắng {s.get('absent_pct', 0)}%, có mặt {s['count']}/{s['total']}, phép {s['excused']}, KP {s.get('unexcused', 0)})"
                    for s in banned_list
                )
                or "Không có sinh viên nào bị cấm thi (> 20% vắng)."
            )
            warn_lines = (
                ", ".join(
                    f"{s['id']} {s['name']} (vắng {s.get('absent_pct', 0)}%, có mặt {s['count']}/{s['total']}, phép {s['excused']}, KP {s.get('unexcused', 0)})"
                    for s in warned_list
                )
                or "Không có sinh viên nào ở mức cảnh báo (15–20%)."
            )
            good_lines = ", ".join(
                f"{s['id']} {s['name']} (có mặt {s['count']}/{s['total']} buổi, vắng {s.get('absent_pct', 0)}%)"
                for s in top_good
            )
            chunks.append({
                "id": f"class:ranking:{class_code}",
                "doc_type": "at_risk_ranking",
                "title": "Danh sách Cấm thi (>20% vắng), Cảnh báo (15–20%) & Chuyên cần tốt",
                "content": (
                    f"Phân tích điều kiện dự thi & xếp hạng chuyên cần lớp {class_code} (qua {dash['total_sessions']} buổi):\n"
                    f"- Danh sách BỊ CẤM THI (tỉ lệ vắng > 20%, tổng {len(banned_list)} SV): {banned_lines}\n"
                    f"- Danh sách CẢNH BÁO SẮP CẤM THI (15% < tỉ lệ vắng <= 20%, tổng {len(warned_list)} SV): {warn_lines}\n"
                    f"- Nhóm sinh viên chuyên cần tốt nhất: {good_lines}"
                ),
                "meta": {"source": "Phân tích ngưỡng 20%"},
            })
    else:
        chunks.append({
            "id": f"class:public:{class_code}",
            "doc_type": "class_overview",
            "title": f"Thông tin chung lớp {class_code}",
            "content": (
                f"Lớp {class_code} ({class_name}) hiện có {dash['total_students']} sinh viên, "
                f"đã lưu chính thức {dash['total_sessions']} buổi điểm danh "
                f"({', '.join(fmt_vn_date(d) for d in dash['sessions']) or 'chưa có'})."
            ),
            "meta": {"source": "Thông tin lớp học"},
        })

    # 3. Thông tin từng buổi điểm danh đã lưu (sessions)
    saved_dates = set()
    for sess in sessions:
        d = sess["date"]
        saved_dates.add(d)
        detail = db.get_session_detail(d, class_code, class_id=class_id)
        if not detail:
            continue
        pres_ids = set(detail["present_ids"])
        exc_ids = set(detail["excused_ids"])

        if is_teacher:
            pres_names = [f"{sid} {stu_map.get(sid, '')}".strip() for sid in sorted(pres_ids)]
            exc_names = [f"{sid} {stu_map.get(sid, '')}".strip() for sid in sorted(exc_ids)]
            unexc_names = [
                f"{s['id']} {s['name']}"
                for s in students
                if s["id"] not in pres_ids and s["id"] not in exc_ids
            ]
            total_n = len(students)
            pct = round((len(pres_ids) + 0.5 * len(exc_ids)) / total_n * 100) if total_n else 0
            sess_text = (
                f"Buổi điểm danh ngày {fmt_vn_date(d)} ({d}):\n"
                f"- Sĩ số có mặt: {len(pres_ids)}/{total_n} sinh viên (tỉ lệ buổi: {pct}%).\n"
                f"- Tổng vắng: {total_n - len(pres_ids)} (trong đó vắng có phép: {len(exc_ids)}, "
                f"vắng không phép: {len(unexc_names)}).\n"
                f"- Danh sách có mặt: {', '.join(pres_names) or 'Không có'}.\n"
                f"- Danh sách vắng có phép: {', '.join(exc_names) or 'Không có'}.\n"
                f"- Danh sách vắng không phép: {', '.join(unexc_names) or 'Không có'}."
            )
        else:
            my_state = (
                "Có mặt" if viewer_sid in pres_ids
                else "Vắng có phép" if viewer_sid in exc_ids
                else "Vắng không phép"
            )
            sess_text = (
                f"Buổi điểm danh ngày {fmt_vn_date(d)} ({d}):\n"
                f"- Lớp có {len(pres_ids)}/{len(students)} sinh viên có mặt.\n"
                f"- Trạng thái của bạn ({viewer_sid}): {my_state}."
            )

        chunks.append({
            "id": f"session:{d}",
            "doc_type": "session",
            "title": f"Chi tiết buổi học ngày {fmt_vn_date(d)}",
            "content": sess_text,
            "meta": {"source": f"Buổi học {fmt_vn_date(d)}", "date": d},
        })

    # 4. Các phiên chụp ảnh đang diễn ra (rolls) chưa chốt hoặc đang mở
    for rd in rolls_dates:
        d = rd["date"]
        roll = db.get_roll(d, class_code, class_id=class_id)
        if not roll:
            continue
        state_str = "ĐANG MỞ cho sinh viên chọn mặt" if roll["is_open"] else "ĐÃ KHOÁ chọn mặt"
        claimed_sids = [c["student_id"] for c in roll["claims"].values()]
        if is_teacher:
            claimed_names = [f"{sid} {stu_map.get(sid, '')}".strip() for sid in sorted(claimed_sids)]
            unclaimed_names = [
                f"{s['id']} {s['name']}" for s in students if s["id"] not in set(claimed_sids)
            ]
            roll_txt = (
                f"Ảnh điểm danh trực tiếp (Roll) ngày {fmt_vn_date(d)} ({d}) — {state_str}"
                f"{' (đã lưu thành buổi chính thức)' if d in saved_dates else ' (CHƯA bấm Lưu buổi chính thức)'}:\n"
                f"- AI phát hiện {len(roll['faces'])} khuôn mặt trên ảnh lớp; "
                f"đã xác nhận {len(claimed_sids)}/{len(students)} sinh viên.\n"
                f"- Đã chọn mặt: {', '.join(claimed_names) or 'Chưa có ai'}.\n"
                f"- Chưa chọn mặt: {', '.join(unclaimed_names) or 'Tất cả đã chọn đủ'}."
            )
        else:
            mine_claimed = viewer_sid in set(claimed_sids)
            roll_txt = (
                f"Ảnh điểm danh ngày {fmt_vn_date(d)} ({d}) hiện {state_str}: "
                f"AI phát hiện {len(roll['faces'])} khuôn mặt. "
                f"Bạn ({viewer_sid}) {'ĐÃ xác nhận khuôn mặt trên ảnh này' if mine_claimed else 'CHƯA chọn khuôn mặt trên ảnh này'}."
            )
        chunks.append({
            "id": f"roll:{d}",
            "doc_type": "roll_live",
            "title": f"Trạng thái ảnh điểm danh ngày {fmt_vn_date(d)}",
            "content": roll_txt,
            "meta": {"source": f"Phiên ảnh {fmt_vn_date(d)}", "date": d},
        })

    # 5. Hồ sơ chuyên cần chi tiết từng sinh viên
    visible_students = (
        dash["per_student"]
        if is_teacher
        else [s for s in dash["per_student"] if s["id"].lower() == viewer_sid.lower()]
    )
    for st in visible_students:
        sid = st["id"]
        hist = db.student_history(sid, class_code, class_id=class_id)
        pres_dates = [fmt_vn_date(h["date"]) for h in hist if h["status"] == "present"]
        exc_dates = [fmt_vn_date(h["date"]) for h in hist if h["status"] == "excused"]
        abs_dates = [fmt_vn_date(h["date"]) for h in hist if h["status"] == "absent"]
        unexc_cnt = max(0, st["total"] - st["count"] - st["excused"])
        abs_pct = st.get("absent_pct", 0)
        ban_st = st.get("ban_status", "ok")
        badge = (
            "Bị cấm thi (vắng > 20%)" if ban_st == "banned"
            else "Cảnh báo (15% < vắng <= 20%)" if ban_st == "warning"
            else "Đủ điều kiện dự thi (vắng <= 15%)"
        )
        stu_txt = (
            f"Hồ sơ chuyên cần sinh viên {sid} - {st['name']}:\n"
            f"- Số buổi có mặt: {st['count']}/{st['total']} buổi.\n"
            f"- Số buổi vắng: {st['total'] - st['count']} buổi "
            f"(vắng có phép: {st['excused']}, vắng không phép: {unexc_cnt}).\n"
            f"- Tỉ lệ vắng: {abs_pct}% — Điều kiện dự thi: {badge}.\n"
            f"- Các ngày có mặt: {', '.join(pres_dates) or 'Chưa có'}.\n"
            f"- Các ngày vắng có phép: {', '.join(exc_dates) or 'Không có'}.\n"
            f"- Các ngày vắng không phép: {', '.join(abs_dates) or 'Không có'}."
        )
        chunks.append({
            "id": f"student:{sid}",
            "doc_type": "student",
            "title": f"Hồ sơ sinh viên {sid} · {st['name']}",
            "content": stu_txt,
            "meta": {"source": f"Hồ sơ {sid}", "student_id": sid, "student_name": st["name"]},
        })

    known_dates = sorted(
        {s["date"] for s in sessions} | {r["date"] for r in rolls_dates}
    )
    ctx_snapshot = {
        "dash": dash,
        "students": students,
        "known_dates": known_dates,
    }
    return chunks, ctx_snapshot


# ==================== 4. BỘ TRUY XUẤT LAI (HYBRID BM25 + SUBLINEAR TF-IDF) ====================

class HybridRetriever:
    """
    Kết hợp:
    - Điểm từ vựng BM25 Okapi (k1=1.5, b=0.75) trên token tiếng Việt kênh đôi.
    - Độ tương đồng Cosine trên vector Sublinear TF-IDF (bao gồm word bigrams + char 3-grams).
    - Điểm thưởng ngữ cảnh thực thể (Entity / Temporal Reranking).
    """

    def __init__(self, chunks: list[dict]):
        self.chunks = chunks
        self.n_docs = len(chunks)
        self.bm25_docs = [tokenize_vi(c["content"], include_char_ngrams=False) for c in chunks]
        self.tfidf_docs = [tokenize_vi(c["content"], include_char_ngrams=True) for c in chunks]

        # Thống kê cho BM25
        self.doc_lens = np.array([max(1, len(d)) for d in self.bm25_docs], dtype=np.float32)
        self.avgdl = float(self.doc_lens.mean()) if self.n_docs else 1.0
        self.bm25_df: dict[str, int] = {}
        self.bm25_tf: list[dict[str, int]] = []
        for doc in self.bm25_docs:
            tf: dict[str, int] = {}
            for tok in doc:
                tf[tok] = tf.get(tok, 0) + 1
            self.bm25_tf.append(tf)
            for tok in tf:
                self.bm25_df[tok] = self.bm25_df.get(tok, 0) + 1

        # Xây dựng ma trận Sublinear TF-IDF chuẩn hoá L2 bằng NumPy
        vocab: dict[str, int] = {}
        df_counts: dict[int, int] = {}
        doc_term_counts: list[dict[int, int]] = []
        for doc in self.tfidf_docs:
            counts: dict[int, int] = {}
            for tok in doc:
                idx = vocab.setdefault(tok, len(vocab))
                counts[idx] = counts.get(idx, 0) + 1
            doc_term_counts.append(counts)
            for idx in counts:
                df_counts[idx] = df_counts.get(idx, 0) + 1

        self.vocab = vocab
        v_size = len(vocab)
        if self.n_docs > 0 and v_size > 0:
            idf = np.zeros(v_size, dtype=np.float32)
            for idx, df in df_counts.items():
                idf[idx] = math.log((1.0 + self.n_docs) / (1.0 + df)) + 1.0
            self.idf = idf

            mat = np.zeros((self.n_docs, v_size), dtype=np.float32)
            for d_idx, counts in enumerate(doc_term_counts):
                for t_idx, c in counts.items():
                    mat[d_idx, t_idx] = (1.0 + math.log(c)) * idf[t_idx]
            norms = np.linalg.norm(mat, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            self.tfidf_matrix = mat / norms
        else:
            self.idf = np.zeros(0, dtype=np.float32)
            self.tfidf_matrix = np.zeros((0, 0), dtype=np.float32)

    def search(self, query: str, analysis: dict[str, Any], top_k: int = 4) -> list[dict]:
        if not self.chunks:
            return []

        # 1. Điểm BM25 Okapi
        q_bm25 = tokenize_vi(query, include_char_ngrams=False)
        bm25_scores = np.zeros(self.n_docs, dtype=np.float32)
        k1, b = 1.5, 0.75
        for tok in q_bm25:
            df = self.bm25_df.get(tok, 0)
            if df == 0:
                continue
            idf = math.log(1.0 + (self.n_docs - df + 0.5) / (df + 0.5))
            for i, tf_map in enumerate(self.bm25_tf):
                tf = tf_map.get(tok, 0)
                if tf:
                    denom = tf + k1 * (1.0 - b + b * (self.doc_lens[i] / self.avgdl))
                    bm25_scores[i] += idf * (tf * (k1 + 1.0)) / denom

        max_bm25 = float(bm25_scores.max()) if bm25_scores.size else 0.0
        bm25_norm = bm25_scores / max_bm25 if max_bm25 > 0 else bm25_scores

        # 2. Điểm TF-IDF Cosine Similarity
        q_tfidf = tokenize_vi(query, include_char_ngrams=True)
        cosine_scores = np.zeros(self.n_docs, dtype=np.float32)
        if self.tfidf_matrix.size > 0 and q_tfidf:
            q_vec = np.zeros(len(self.vocab), dtype=np.float32)
            q_counts: dict[int, int] = {}
            for tok in q_tfidf:
                if tok in self.vocab:
                    idx = self.vocab[tok]
                    q_counts[idx] = q_counts.get(idx, 0) + 1
            for idx, c in q_counts.items():
                q_vec[idx] = (1.0 + math.log(c)) * self.idf[idx]
            q_norm = float(np.linalg.norm(q_vec))
            if q_norm > 0:
                q_vec /= q_norm
                cosine_scores = self.tfidf_matrix @ q_vec

        # 3. Điểm thưởng khớp thực thể & ý định (Entity / Intent Reranking)
        target_sids = {s["id"] for s in analysis.get("students", [])}
        target_dates = set(analysis.get("dates", []))
        intent = analysis.get("intent", "general_rag")

        boost = np.zeros(self.n_docs, dtype=np.float32)
        for i, ch in enumerate(self.chunks):
            meta = ch.get("meta", {})
            dtype = ch.get("doc_type")
            if meta.get("student_id") in target_sids:
                boost[i] += 0.45
            if meta.get("date") in target_dates:
                boost[i] += 0.45
            if intent in ("at_risk_ranking", "check_ban_exam") and dtype == "at_risk_ranking":
                boost[i] += 0.45
            elif intent in ("class_overview", "session_extreme") and dtype == "class_overview":
                boost[i] += 0.45
            elif intent == "knowledge_qa" and dtype == "knowledge":
                boost[i] += 0.35

        # Hợp nhất điểm Hybrid
        hybrid = 0.45 * bm25_norm + 0.35 * cosine_scores + boost
        concept = np.zeros(self.n_docs)
        if intent == "knowledge_qa":
            wanted = duc.vector(query)
            for k,doc in enumerate(self.chunks):
                if doc["doc_type"] != "knowledge":
                    hybrid[k] = -1
                else:
                    concept[k] = duc.related(query,doc["content"])
                    hybrid[k] += 0.55 * concept[k]
                    found = duc.vector(doc["content"])
                    for topic in (10, 2, 3):
                        if topic in wanted:
                            hybrid[k] += 0.85 if topic in found else 0
                            break
        order = np.argsort(-hybrid)

        results: list[dict] = []
        for idx in order[:top_k]:
            sc = float(hybrid[idx])
            if sc < 0: continue
            if sc <= 0.01 and len(results) >= 2:
                continue
            ch = self.chunks[int(idx)]
            results.append({
                "id": ch["id"],
                "title": ch["title"],
                "doc_type": ch["doc_type"],
                "source": ch.get("meta", {}).get("source", "Kho tri thức"),
                "content": ch["content"],
                "score": round(min(0.999, sc), 3),
                "bm25": round(float(bm25_norm[idx]), 3), "concept": float(concept[idx]),
                "tfidf": round(float(cosine_scores[idx]), 3),
            })
        return results


# ==================== 5. TỔNG HỢP CÂU TRẢ LỜI (LOCAL XLNNTN + LLM GENERATION) ====================

def _local_synthesize(
    query: str,
    analysis: dict[str, Any],
    retrieved: list[dict],
    snapshot: dict[str, Any],
    class_code: str,
    class_name: str,
    user: dict,
    class_id: int = 1,
) -> str:
    """
    Bộ sinh câu trả lời tiếng Việt tự nhiên nội bộ (Local NLG):
    Khai thác trực tiếp dữ liệu SQLite đã xác thực + các đoạn tri thức RAG Top-K.
    Không bao giờ bịa đặt số liệu và hoạt động ngay cả khi offline.
    """
    is_teacher = user.get("role") == "teacher"
    viewer_sid = user.get("user_id", "")
    intent = analysis["intent"]
    ents_stu = analysis["students"]
    ents_date = analysis["dates"]
    dash = snapshot["dash"]

    # Chặn sinh viên hỏi thông tin của bạn khác
    if not is_teacher and ents_stu:
        others = [s for s in ents_stu if s["id"].lower() != viewer_sid.lower()]
        if others:
            return (
                "🔒 Vì lý do quyền riêng tư, tài khoản **Sinh viên** chỉ được tra cứu "
                "lịch sử điểm danh của **chính bạn** và các quy định chung của lớp học."
            )
        ents_stu = [s for s in ents_stu if s["id"].lower() == viewer_sid.lower()]

    if intent == "clarify":
        return "Bạn muốn tìm sinh viên nào hay buổi học nào? Bạn có thể hỏi ‘Ai vắng nhiều nhất?’ hoặc ‘Buổi nào vắng nhiều nhất?’"
    if intent == "knowledge_qa":
        return duc.policy(query,retrieved)
    # CASE 1: Kiểm tra sinh viên X trong ngày D có đi học không
    if intent == "student_date_check" and ents_stu and ents_date:
        lines: list[str] = []
        for d in ents_date:
            detail = db.get_session_detail(d, class_code, class_id=class_id)
            roll = db.get_roll(d, class_code, class_id=class_id)
            vn_d = fmt_vn_date(d)

            if not detail and not roll:
                lines.append(
                    f"📅 Ngày **{vn_d}** hiện **chưa có dữ liệu buổi học hay ảnh điểm danh** nào trong hệ thống."
                )
                continue

            for st in ents_stu:
                sid, sname = st["id"], st["name"]
                if detail:
                    pmap = {p["student_id"]: p for p in detail["present_items"]}
                    exc_set = set(detail["excused_ids"])
                    if sid in pmap:
                        by = "tự chọn mặt" if pmap[sid].get("claimed_by") == "student" else "giáo viên xác nhận"
                        lines.append(
                            f"✅ Ngày **{vn_d}**, **{sid} · {sname}** **CÓ MẶT** (đã chốt buổi, {by})."
                        )
                    elif sid in exc_set:
                        lines.append(
                            f"🟡 Ngày **{vn_d}**, **{sid} · {sname}** **VẮNG CÓ PHÉP** (được tính 0.5 buổi chuyên cần)."
                        )
                    else:
                        lines.append(
                            f"❌ Ngày **{vn_d}**, **{sid} · {sname}** **VẮNG KHÔNG PHÉP**."
                        )
                elif roll:
                    claimed = {c["student_id"]: c for c in roll["claims"].values()}
                    if sid in claimed:
                        lines.append(
                            f"🟢 Ngày **{vn_d}** *(phiên đang mở, chưa bấm Lưu buổi)*: **{sid} · {sname}** "
                            f"**đã xác nhận khuôn mặt** trên ảnh điểm danh."
                        )
                    else:
                        lines.append(
                            f"⏳ Ngày **{vn_d}** *(phiên đang mở, chưa bấm Lưu buổi)*: **{sid} · {sname}** "
                            f"**chưa chọn khuôn mặt** trên ảnh lớp."
                        )
        return "\n\n".join(lines)

    # CASE 1.5: Kiểm tra điều kiện dự thi / ngưỡng vắng 20% cấm thi
    if intent == "check_ban_exam":
        if dash["total_sessions"] == 0:
            return f"Lớp **{class_code}** hiện chưa có buổi điểm danh nào được lưu nên chưa tính ngưỡng 20% cấm thi."
        if not is_teacher or ents_stu:
            target_sids = (
                [s["id"] for s in ents_stu]
                if ents_stu
                else [viewer_sid]
            )
            blocks = []
            for sid in target_sids:
                sd = db.student_dashboard(sid, class_code=class_code, class_id=class_id)
                st_label = (
                    "🔴 **BỊ CẤM THI (vắng > 20%)**" if sd["ban_status"] == "banned"
                    else "🟡 **CẢNH BÁO (15% < vắng ≤ 20%)**" if sd["ban_status"] == "warning"
                    else "🟢 **ĐỦ ĐIỀU KIỆN DỰ THI (vắng ≤ 15%)**"
                )
                blocks.append(
                    f"📋 **Kiểm tra ngưỡng cấm thi 20%: {sd['student_id']} · {sd['student_name']}**\n"
                    f"- **Trạng thái:** {st_label}\n"
                    f"- **Tỉ lệ vắng hiện tại:** **{sd['absent_pct']}%** "
                    f"(có mặt `{sd['present']}/{sd['total_sessions']}` buổi · vắng có phép `{sd['excused']}` · vắng không phép `{sd['unexcused']}`)\n"
                    f"- **Số buổi quy đổi còn được nghỉ tối đa (để không vượt 20%):** `{sd['remaining_absent']}` buổi."
                )
            return "\n\n".join(blocks)

        q_plain = strip_accents(normalize_vi(query).lower())
        ask_only_warn = any(k in q_plain for k in ("canh bao", "15%", "sap cam")) and not any(
            k in q_plain for k in ("bi cam", "qua 20", "tren 20")
        )
        banned = [s for s in dash["per_student"] if s.get("absent_pct", 0) > 20]
        warned = [s for s in dash["per_student"] if 15 < s.get("absent_pct", 0) <= 20]
        ok_list = [s for s in dash["per_student"] if s.get("absent_pct", 0) <= 15]

        ask_only_ok = (
            any(k in q_plain for k in ("du dieu kien", "du dk", "duoc thi", "duoc du thi", "dieu kien thi"))
            and not any(k in q_plain for k in ("khong du", "bi cam", "cam thi", "canh bao"))
        )
        if ask_only_ok:
            lines = [
                f"🟢 **Sinh viên đủ điều kiện dự thi (vắng ≤ 15%) lớp {class_code}:** "
                f"**{len(ok_list)}/{len(dash['per_student'])}** SV *(qua {dash['total_sessions']} buổi)*"
            ]
            for s in ok_list:
                lines.append(
                    f"- `{s['id']}` **{s['name']}** — có mặt `{s['count']}/{s['total']}` · vắng **{s.get('absent_pct', 0)}%**"
                )
            lines.append(
                f"\n*(Còn lại: 🟡 Cảnh báo **{len(warned)}** SV · 🔴 Bị cấm thi **{len(banned)}** SV)*"
            )
            return "\n".join(lines)

        if ask_only_warn:
            lines = [f"🟡 **Danh sách Cảnh báo sắp cấm thi (15% < vắng ≤ 20%) lớp {class_code}** *(qua {dash['total_sessions']} buổi)*:"]
            if warned:
                for s in warned:
                    lines.append(
                        f"- `{s['id']}` **{s['name']}** — Vắng **{s.get('absent_pct', 0)}%** "
                        f"(có mặt `{s['count']}/{s['total']}`, phép `{s['excused']}`, KP `{s.get('unexcused', 0)}`)"
                    )
            else:
                lines.append(
                    f"- Hiện **không có sinh viên nào** nằm trong ngưỡng Cảnh báo (15%–20%).\n"
                    f"- *(Tổng quan lớp: 🟢 Đủ ĐK ≤15%: **{len(dash['per_student']) - len(banned) - len(warned)}** SV · "
                    f"🔴 Đã cấm thi >20%: **{len(banned)}** SV)*."
                )
            return "\n".join(lines)

        lines = [f"🚨 **Thống kê ngưỡng cấm thi (>20% vắng) lớp {class_code}** *(qua {dash['total_sessions']} buổi)*:"]
        if banned:
            lines.append(f"\n🔴 **Bị cấm thi — Vắng > 20% ({len(banned)} SV):**")
            for s in banned:
                lines.append(
                    f"- `{s['id']}` **{s['name']}** — Vắng **{s.get('absent_pct', 0)}%** "
                    f"(có phép: {s['excused']}, không phép: {s.get('unexcused', 0)})"
                )
        else:
            lines.append("\n✅ Hiện **chưa có sinh viên nào bị cấm thi** (không ai vắng > 20%).")
        if warned:
            lines.append(f"\n🟡 **Sắp chạm ngưỡng 20% — 15% < Vắng ≤ 20% ({len(warned)} SV):**")
            for s in warned:
                lines.append(
                    f"- `{s['id']}` **{s['name']}** — Vắng **{s.get('absent_pct', 0)}%**"
                )
        else:
            lines.append("\n🟡 **Mức Cảnh báo (15%–20%):** `0` sinh viên.")
        return "\n".join(lines)

    # CASE 1.6: Buổi vắng nhiều nhất / đông nhất
    if intent == "session_extreme":
        if not is_teacher:
            return "🔒 Thống kê so sánh giữa các buổi của cả lớp chỉ dành cho **Giáo viên**."
        ss = dash.get("sessions_summary", [])
        if not ss:
            return "Lớp chưa có buổi điểm danh nào được lưu."
        direct = duc.session_answer(query, ss)
        if direct:
            return direct
        most_pres = max(ss, key=lambda x: x["present"])
        most_abs = max(ss, key=lambda x: x["absent"])
        return (
            f"📊 **So sánh các buổi học lớp {class_code}** *(tổng {len(ss)} buổi)*:\n"
            f"- **Buổi đi học đông nhất:** ngày **{fmt_vn_date(most_pres['date'])}** — có mặt **{most_pres['present']}/{most_pres['total']}** SV.\n"
            f"- **Buổi vắng nhiều nhất:** ngày **{fmt_vn_date(most_abs['date'])}** — vắng **{most_abs['absent']}/{most_abs['total']}** SV."
        )

    # CASE 2: Hồ sơ chuyên cần của 1 hoặc nhiều sinh viên
    if intent == "student_summary" and ents_stu:
        stu_stats = {s["id"]: s for s in dash["per_student"]}
        blocks: list[str] = []
        for st_ent in ents_stu:
            sid = st_ent["id"]
            st = stu_stats.get(sid)
            if not st:
                continue
            hist = db.student_history(sid, class_code, class_id=class_id)
            unexc = max(0, st["total"] - st["count"] - st["excused"])
            abs_pct = st.get("absent_pct", 0)
            ban_st = st.get("ban_status", "ok")
            status_txt = (
                "🔴 **Bị cấm thi** (vắng > 20%)" if ban_st == "banned"
                else "🟡 **Cảnh báo** (15% < vắng ≤ 20%)" if ban_st == "warning"
                else "🟢 **Đủ ĐK dự thi** (vắng ≤ 15%)"
            )
            pres_d = [fmt_vn_date(h["date"]) for h in hist if h["status"] == "present"]
            exc_d = [fmt_vn_date(h["date"]) for h in hist if h["status"] == "excused"]
            abs_d = [fmt_vn_date(h["date"]) for h in hist if h["status"] == "absent"]
            rem = max(0.0, round(st["total"] * 0.20 - (unexc + 0.5 * st["excused"]), 1))

            b = (
                f"👤 **Hồ sơ chuyên cần: {sid} · {st['name']}**\n"
                f"- **Tỉ lệ vắng:** **{abs_pct}%** — Trạng thái: {status_txt}\n"
                f"- **Có mặt:** `{st['count']}/{st['total']}` buổi"
                + (f" ({', '.join(pres_d)})" if pres_d else "") + "\n"
                f"- **Vắng có phép:** `{st['excused']}` buổi"
                + (f" ({', '.join(exc_d)})" if exc_d else "") + "\n"
                f"- **Vắng không phép:** `{unexc}` buổi"
                + (f" ({', '.join(abs_d)})" if abs_d else "")
                + (f"\n- **Quỹ buổi nghỉ còn lại (trước ngưỡng 20%):** `{rem}` buổi quy đổi" if ban_st != "banned" else "")
            )
            blocks.append(b)
        if len(ents_stu) > 1:
            blocks.insert(0, f"Tìm thấy **{len(ents_stu)} sinh viên** khớp với tên bạn hỏi:")
        return "\n\n".join(blocks)

    # CASE 3: Thống kê một buổi học cụ thể
    if intent == "session_summary":
        target_dates = ents_date or ([snapshot["known_dates"][-1]] if snapshot["known_dates"] else [])
        if not target_dates:
            return "Hiện tại lớp **chưa có buổi điểm danh nào** được tạo trong hệ thống."

        stu_map = {s["id"]: s["name"] for s in snapshot["students"]}
        out_blocks: list[str] = []
        for d in target_dates:
            vn_d = fmt_vn_date(d)
            detail = db.get_session_detail(d, class_code, class_id=class_id)
            roll = db.get_roll(d, class_code, class_id=class_id)

            if detail:
                pres_ids = set(detail["present_ids"])
                exc_ids = set(detail["excused_ids"])
                total_n = len(snapshot["students"])
                pct = round((len(pres_ids) + 0.5 * len(exc_ids)) / total_n * 100) if total_n else 0
                if not is_teacher:
                    my_st = (
                        "✅ **Có mặt**" if viewer_sid in pres_ids
                        else "🟡 **Vắng có phép**" if viewer_sid in exc_ids
                        else "❌ **Vắng không phép**"
                    )
                    out_blocks.append(
                        f"📅 **Buổi học ngày {vn_d}:**\n"
                        f"- Sĩ số có mặt: **{len(pres_ids)}/{total_n}** sinh viên ({pct}%).\n"
                        f"- Trạng thái của bạn (`{viewer_sid}`): {my_st}."
                    )
                    continue

                unexc = [s for s in snapshot["students"] if s["id"] not in pres_ids and s["id"] not in exc_ids]
                exc_list = [f"`{sid}` {stu_map.get(sid, '')}" for sid in sorted(exc_ids)]
                unexc_list = [f"`{s['id']}` {s['name']}" for s in unexc]
                pres_list = [f"`{sid}` {stu_map.get(sid, '')}" for sid in sorted(pres_ids)]

                q_plain = strip_accents(normalize_vi(query).lower())
                only_excused = "vang co phep" in q_plain and "khong phep" not in q_plain
                only_present = any(k in q_plain for k in ("ai co mat", "ai di hoc", "danh sach co mat")) and "vang" not in q_plain
                only_absent = "vang" in q_plain and "co mat" not in q_plain and not only_excused

                if only_excused:
                    text = (
                        f"📅 **Buổi điểm danh ngày {vn_d} — Vắng có phép ({len(exc_list)} SV):**\n"
                        f"- {', '.join(exc_list) or 'Không có sinh viên nào vắng có phép trong buổi này.'}\n"
                        f"- *(Tổng quan buổi: Có mặt **{len(pres_ids)}/{total_n}** · Vắng không phép **{len(unexc_list)}**)*"
                    )
                elif only_present:
                    text = (
                        f"📅 **Buổi điểm danh ngày {vn_d} — Danh sách có mặt ({len(pres_list)}/{total_n} SV, {pct}%):**\n"
                        f"- {', '.join(pres_list) or 'Chưa có sinh viên nào có mặt.'}"
                    )
                else:
                    text = (
                        f"📅 **Báo cáo buổi điểm danh ngày {vn_d}:**\n"
                        f"- **Có mặt:** **{len(pres_ids)}/{total_n}** sinh viên — Tỉ lệ tham gia: **{pct}%**\n"
                        f"- **Vắng không phép ({len(unexc_list)}):** {', '.join(unexc_list) or 'Không có ai 🎉'}\n"
                        f"- **Vắng có phép ({len(exc_list)}):** {', '.join(exc_list) or 'Không có'}"
                    )
                    if not only_absent and len(pres_list) <= 35:
                        text += f"\n- **Danh sách có mặt ({len(pres_list)}):** {', '.join(pres_list) or 'Chưa có'}"
                out_blocks.append(text)
            elif roll:
                claimed_sids = {c["student_id"] for c in roll["claims"].values()}
                if not is_teacher:
                    st_me = "đã chọn mặt ✅" if viewer_sid in claimed_sids else "chưa chọn mặt ⏳"
                    out_blocks.append(
                        f"📷 **Phiên điểm danh ngày {vn_d}** *(chưa chốt lưu buổi)*: "
                        f"AI nhận diện **{len(roll['faces'])}** khuôn mặt. Bạn hiện **{st_me}**."
                    )
                else:
                    unclaimed = [f"`{s['id']}` {s['name']}" for s in snapshot["students"] if s["id"] not in claimed_sids]
                    out_blocks.append(
                        f"📷 **Phiên ảnh ngày {vn_d}** *(đang điểm danh, chưa bấm Lưu buổi)*:\n"
                        f"- Đã xác nhận: **{len(claimed_sids)}/{len(snapshot['students'])}** sinh viên "
                        f"(trên {len(roll['faces'])} khung mặt).\n"
                        f"- **Chưa xác nhận ({len(unclaimed)}):** {', '.join(unclaimed) or 'Tất cả đã chọn đủ!'}"
                    )
            else:
                out_blocks.append(f"📅 Ngày **{vn_d}** chưa có dữ liệu điểm danh trong hệ thống.")
        return "\n\n".join(out_blocks)

    # CASE 4: Xếp hạng / Cảnh báo cấm thi / Ai vắng nhiều nhất
    if intent == "at_risk_ranking":
        if not is_teacher:
            return "🔒 Thống kê xếp hạng và danh sách cảnh báo toàn lớp chỉ dành cho **Giáo viên**."
        if dash["total_sessions"] == 0:
            return "Lớp hiện **chưa có buổi điểm danh nào được lưu**, nên chưa có thống kê xếp hạng hay cảnh báo vắng."

        q_plain = strip_accents(normalize_vi(query).lower())
        if intent == "at_risk_ranking":
            ranked = duc.ranking(query,dash)
            if ranked: return ranked
        banned = [s for s in dash["per_student"] if s.get("ban_status") == "banned"]
        warned = [s for s in dash["per_student"] if s.get("ban_status") == "warning"]
        most_abs = sorted(
            dash["per_student"],
            key=lambda x: (-x.get("absent_pct", 0), -(x["total"] - x["count"]), x["id"]),
        )
        top_good = sorted(dash["per_student"], key=lambda x: (x.get("absent_pct", 0), -x["count"], x["id"]))

        if any(k in q_plain for k in ("day du", "cao nhat", "cham chi", "chuyen can tot", "it nhat")):
            best_abs = top_good[0].get("absent_pct", 0) if top_good else 0
            leaders = [s for s in top_good if s.get("absent_pct", 0) == best_abs][:10]
            items = "\n".join(
                f"- `{s['id']}` **{s['name']}** — Có mặt **{s['count']}/{s['total']}** buổi (vắng **{s.get('absent_pct', 0)}%**)"
                for s in leaders
            )
            return f"🏆 **Sinh viên chuyên cần tốt nhất lớp (vắng {best_abs}%):**\n{items}"

        lines = [f"📊 **Thống kê vắng học & cảnh báo lớp {class_code}** *(qua {dash['total_sessions']} buổi)*:"]
        abs_nonzero = [s for s in most_abs if (s["total"] - s["count"]) > 0][:8]
        if abs_nonzero:
            lines.append("\n**Top sinh viên vắng nhiều buổi nhất:**")
            for s in abs_nonzero:
                v_total = s["total"] - s["count"]
                lines.append(
                    f"- `{s['id']}` **{s['name']}**: vắng **{v_total}/{s['total']}** buổi "
                    f"(phép: {s['excused']}, KP: {s.get('unexcused', 0)}) — Tỉ lệ vắng: **{s.get('absent_pct', 0)}%**"
                )
        else:
            lines.append("\n🎉 Cả lớp đi học đầy đủ 100%, chưa có sinh viên nào vắng!")

        lines.append(
            f"\n📌 **Tổng hợp ngưỡng 20%:** 🔴 Cấm thi (>20%): **{len(banned)}** SV · "
            f"🟡 Cảnh báo (15–20%): **{len(warned)}** SV."
        )
        return "\n".join(lines)

    # CASE 5: Tổng quan lớp học
    if intent == "class_overview":
        if not is_teacher:
            return (
                f"📚 **Lớp {class_code} ({class_name}):**\n"
                f"- Sĩ số lớp: **{dash['total_students']}** sinh viên.\n"
                f"- Số buổi đã điểm danh: **{dash['total_sessions']}** buổi."
            )
        if duc.has(duc.plain(query),'co phep|khong phep') and duc.has(duc.plain(query),'luot|bao nhieu'):
            exc = dash['total_excused_all']
            unexc = sum(st['unexcused'] for st in dash['per_student'])
            return f"Lớp {class_code} có {exc} lượt vắng có phép và {unexc} lượt vắng không phép."
        banned_cnt = sum(1 for s in dash["per_student"] if s.get("ban_status") == "banned")
        warned_cnt = sum(1 for s in dash["per_student"] if s.get("ban_status") == "warning")
        ok_cnt = sum(1 for s in dash["per_student"] if s.get("ban_status") == "ok")
        return (
            f"📊 **Tổng quan chuyên cần {class_code} ({class_name}):**\n"
            f"- **Sĩ số lớp:** `{dash['total_students']}` sinh viên · **Số buổi đã lưu:** `{dash['total_sessions']}` buổi\n"
            f"- **Trung bình có mặt:** `{dash['avg_present_per_session']}/{dash['total_students']}` SV/buổi\n"
            f"- **Tổng lượt có mặt:** `{dash['total_present_all']}` · **Tổng lượt vắng:** `{dash['total_absent_all']}` "
            f"*(vắng có phép: `{dash['total_excused_all']}`)*\n"
            f"- **Điều kiện dự thi:** 🟢 Đủ ĐK (≤15%): `{ok_cnt}` SV · 🟡 Cảnh báo (15–20%): `{warned_cnt}` SV · 🔴 Cấm thi (>20%): `{banned_cnt}` SV"
        )

    # CASE 5B: 5 nhãn giao tiếp, hướng dẫn, khiếu nại, kỹ thuật và ngoài phạm vi
    if intent == "greeting":
        if is_teacher:
            return (
                f"Chào thầy/cô 👋 Mình là trợ lý AI chuyên cần của lớp **{class_code} ({class_name})**.\n\n"
                "💡 **Thầy/cô có thể hỏi nhanh:**\n"
                "- *\"Tổng quan chuyên cần của cả lớp?\"*\n"
                "- *\"Buổi học mới nhất lớp đi học bao nhiêu người?\"*\n"
                "- *\"Những ai bị cấm thi (> 20%) hoặc sắp cảnh báo (15%)?\"*"
            )
        return (
            f"Chào em 👋 Mình là trợ lý **điểm danh & chuyên cần** của lớp **{class_code}**.\n\n"
            "💡 **Em có thể hỏi:**\n"
            "- *\"Em điểm danh bao nhiêu buổi rồi ạ?\"*\n"
            "- *\"Em có bị cấm thi chưa, còn được nghỉ tối đa mấy buổi?\"*\n"
            "- *\"Hôm qua em có mặt không?\"*"
        )

    if intent == "out_of_scope":
        return (
            "🚫 Mình chỉ hỗ trợ **tra cứu điểm danh, chuyên cần và quy chế vắng 20%** của lớp học thôi.\n"
            "- Các thông tin như **lịch thi, phòng thi, học phí, học bổng, điểm thi/GPA, phúc khảo hoặc thủ tục hành chính**, "
            "em vui lòng xem trên **Cổng thông tin sinh viên** hoặc liên hệ **Phòng Đào tạo** nhé."
        )

    if intent == "how_to_use":
        q_plain = strip_accents(normalize_vi(query).lower())
        if any(k in q_plain for k in ("mat khau", "mk", "password")):
            return (
                "🔑 **Hướng dẫn mật khẩu tài khoản sinh viên:**\n"
                "- Mật khẩu đăng nhập lần đầu mặc định chính là **MSSV** của bạn.\n"
                "- Bạn nên đổi mật khẩu (tối thiểu 6 ký tự) ngay sau khi đăng nhập.\n"
                "- Nếu quên mật khẩu đã đổi, hãy báo giáo viên bấm **Đặt lại MK** trong tab **Data** để đưa về mặc định (= MSSV)."
            )
        if any(k in q_plain for k in ("chon nham", "sai ten", "sua", "nham mat")):
            return (
                "✏️ **Cách xử lý khi chọn nhầm mặt hoặc nhận sai tên:**\n"
                "- **Nếu buổi học chưa bấm Lưu:** Báo giáo viên sửa trực tiếp ở ô chọn **MSSV** của khung mặt đó trên màn hình.\n"
                "- **Nếu buổi học đã lưu:** Giáo viên mở lại đúng buổi ngày hôm đó trong tab **Điểm danh** (hoặc Data) để điều chỉnh và lưu lại."
            )
        if any(k in q_plain for k in ("khong tim thay", "khong thay mat", "thieu khung")):
            return (
                "🖼️ **Khi không thấy khuôn mặt của mình trong ảnh lớp:**\n"
                "- Có thể góc chụp bị khuất hoặc mờ khiến YuNet chưa cắt ra khung.\n"
                "- Em báo giáo viên bấm nút **+ Thêm khung** trên ảnh lớp rồi khoanh vị trí của em để điểm danh nhé."
            )
        return (
            "📱 **Hướng dẫn sinh viên tự điểm danh trên điện thoại / máy tính:**\n"
            "1. Mở link điểm danh do giáo viên chia sẻ và đăng nhập bằng **MSSV**.\n"
            "2. Bấm vào **khuôn mặt của em** trong ảnh lớp (hoặc dùng nút **Tìm mặt của tôi bằng AI** nếu đã học ≥ 2 buổi).\n"
            "3. Kiểm tra lại **MSSV + Họ tên** rồi bấm **Xác nhận**."
        )

    if intent == "appeal":
        status_note = ""
        target_dates = ents_date or (snapshot["known_dates"][-1:] if snapshot["known_dates"] else [])
        target_sid = viewer_sid if not is_teacher else (ents_stu[0]["id"] if ents_stu else "")
        if target_sid and target_dates:
            d0 = target_dates[0]
            vn_d0 = fmt_vn_date(d0)
            det0 = db.get_session_detail(d0, class_code, class_id=class_id)
            if det0:
                pmap = {p["student_id"]: p for p in det0["present_items"]}
                exmap = set(det0.get("excused_ids", []))
                if target_sid in pmap:
                    status_note = f"- Hệ thống ghi nhận ngày **{vn_d0}**: bạn đang ở trạng thái **CÓ MẶT**.\n"
                elif target_sid in exmap:
                    status_note = f"- Hệ thống ghi nhận ngày **{vn_d0}**: bạn đang ở trạng thái **VẮNG CÓ PHÉP (0.5)**.\n"
                else:
                    status_note = f"- Hệ thống ghi nhận ngày **{vn_d0}**: bạn đang ở trạng thái **VẮNG KHÔNG PHÉP**.\n"
        return (
            "📝 **Quy trình kiểm tra & khiếu nại điểm danh sai:**\n"
            f"{status_note}"
            "- Nếu kết quả chưa đúng (có đi học nhưng bị báo vắng, hoặc bạn khác chọn nhầm khung): "
            "em báo trực tiếp cho **giáo viên phụ trách** kèm **vị trí chỗ ngồi / khuôn mặt** của em trong ảnh buổi hôm đó.\n"
            "- Giáo viên sẽ đối chiếu **chuỗi ảnh cắt khuôn mặt** đã lưu qua các buổi và cập nhật lại trạng thái ngay trên hệ thống.\n"
            "- Nếu nghỉ có phép nhưng đang bị tính không phép, em gửi minh chứng/đơn xin phép để giáo viên chuyển sang **Vắng có phép (0.5 buổi)**."
        )

    if intent == "system_tech":
        q_plain = strip_accents(normalize_vi(query).lower())
        if any(k in q_plain for k in ("0.36", "0 36", "nguong", "cosine", "2 buoi")):
            return (
                "⚙️ **Giải thích kỹ thuật ngưỡng 0.363 và điều kiện 2 buổi trong SFace:**\n"
                "- **Ngưỡng 0.363:** Là ngưỡng **Cosine Similarity chuẩn** do OpenCV khuyến nghị cho mô hình nhận diện khuôn mặt **SFace** (`face_recognition_sface_2021dec.onnx`, vector 128 chiều). Cặp ảnh có độ tương đồng ≥ **0.363** được xác định là cùng một người.\n"
                "- **Điều kiện ≥ 2 buổi có ảnh:** Mỗi sinh viên cần ít nhất 2 buổi đã điểm danh có ảnh cắt khuôn mặt để hệ thống tính **vector trung bình chuẩn hoá (centroid)**, giúp giảm nhiễu do góc nghiêng hoặc ánh sáng ở một buổi đơn lẻ."
            )
        if any(k in q_plain for k in ("chinh xac", "sai so", "bao nhieu %")):
            return (
                "🎯 **Độ chính xác và cơ chế kiểm soát sai số:**\n"
                "- Mô hình **SFace** đạt độ chính xác ~**99%** trên tập chuẩn LFW (theo công bố của OpenCV Zoo).\n"
                "- Trong điều kiện lớp học thực tế (ánh sáng, góc mặt, độ phân giải camera), AI không tự động chốt điểm danh mà chỉ **gợi ý Top-3 ứng viên** có điểm Cosine cao nhất.\n"
                "- **Quyết định cuối cùng vẫn do người dùng/giáo viên xác nhận**, đảm bảo không bị điểm danh nhầm."
            )
        if any(k in q_plain for k in ("bao mat", "luu o dau", "gui ra ngoai", "mat khau", "ma hoa", "offline")):
            return (
                "🔐 **Lưu trữ dữ liệu và bảo mật hệ thống:**\n"
                "- **Ảnh lớp & ảnh cắt khuôn mặt:** Lưu hoàn toàn **cục bộ trên máy giáo viên** (thư mục `data/`), không gửi ảnh lên dịch vụ nhận diện bên ngoài.\n"
                "- **Chế độ Học sâu (Gemini):** Chỉ gửi ngữ cảnh số liệu điểm danh dạng văn bản khi giáo viên chủ động chọn, tuyệt đối không gửi ảnh khuôn mặt.\n"
                "- **Mật khẩu & phân quyền:** Mật khẩu được băm bằng **PBKDF2-SHA256 (120.000 vòng) kèm salt riêng**; sinh viên chỉ tra cứu được dữ liệu của chính mình."
            )
        if any(k in q_plain for k in ("lop dong", "gpu", "mo rong", "100", "80", "thu cong", "nhanh hon")):
            return (
                "🚀 **So sánh với điểm danh thủ công & khả năng mở rộng lớp đông:**\n"
                "- **Tốc độ:** Gọi tên 60 SV mất 5–10 phút; hệ thống này chỉ cần chụp 1 ảnh và để sinh viên tự chọn song song trên điện thoại trong **1–2 phút**, kèm bằng chứng ảnh và tự tính ngưỡng cấm thi 20%.\n"
                "- **Lớp đông & phần cứng:** YuNet phát hiện nhiều mặt trong 1 ảnh (đã thử 50 mặt/ảnh); lớp 80–100 SV có thể chụp **2–3 ảnh** theo dãy bàn. Cả YuNet và SFace chạy hoàn toàn trên **CPU**, không cần GPU rời."
            )
        if any(k in q_plain for k in ("sai thi", "xu ly", "chong diem danh ho", "gian lan")):
            return (
                "🛡️ **Xử lý khi nhận diện sai & chống điểm danh hộ:**\n"
                "- Khi AI gợi ý sai hoặc SV chọn nhầm, giáo viên sửa trực tiếp ở ô MSSV trước khi lưu (hoặc mở lại buổi đã lưu để sửa).\n"
                "- Mỗi khung mặt áp dụng **khoá giao dịch** (1 khung chỉ 1 người được nhận).\n"
                "- Hệ thống lưu **chuỗi ảnh cắt khuôn mặt theo từng buổi** để giáo viên đối chiếu trực quan, phát hiện điểm danh hộ."
            )
        return (
            "🧠 **Kiến trúc kỹ thuật của hệ thống Điểm danh AI & Chatbot:**\n"
            "1. **Phát hiện mặt (YuNet ONNX):** Ngưỡng tin cậy `0.6`, `NMS 0.3`, tự động cắt từng khuôn mặt từ ảnh lớp.\n"
            "2. **Nhận diện mặt (SFace ONNX 128-d):** Khi SV có ≥ 2 buổi ảnh, tính vector trung bình và so khớp Cosine (ngưỡng **0.363**) để gợi ý Top-3.\n"
            "3. **Chatbot Dual-Mode:** Bản **Local** dùng chuẩn hoá tiếng Việt + **mô hình phân loại ý định đã train (TF-IDF + Logistic Regression)** + truy vấn SQLite + BM25; bản **Học sâu** dùng **Gemini** bám sát dữ liệu đã trích xuất."
        )

    # CASE 6: Hỏi đáp dựa trên đoạn tri thức RAG Top-K (quy chế, tài liệu tuỳ chỉnh, câu hỏi mở)
    if retrieved and retrieved[0]["score"] >= 0.12:
        best = retrieved[0]
        body_lines = best["content"].splitlines()
        # Bỏ dòng tiêu đề lặp nếu trùng với title
        if body_lines and body_lines[0].strip() == best["title"].strip():
            body = "\n".join(body_lines[1:]).strip()
        else:
            body = best["content"].strip()

        reply = f"📘 **{best['title']}**\n\n{body}"
        if (
            len(retrieved) > 1
            and retrieved[1]["score"] >= 0.6
            and retrieved[1]["id"] != best["id"]
            and retrieved[1]["doc_type"] == best["doc_type"]
            and not str(retrieved[1]["id"]).startswith("builtin:huong-dan")
        ):
            sec = retrieved[1]
            sec_lines = sec["content"].splitlines()
            sec_body = "\n".join(sec_lines[1:]).strip() if sec_lines else sec["content"]
            reply += f"\n\n---\n💡 **Thông tin liên quan ({sec['title']}):**\n{sec_body}"
        return reply

    return (
        "Mình chưa tìm thấy thông tin khớp chính xác với câu hỏi của bạn trong dữ liệu điểm danh hiện tại.\n\n"
        "💡 **Bạn có thể thử hỏi:**\n"
        "- *\"Hôm nay những ai vắng học?\"*\n"
        "- *\"Những sinh viên nào bị cấm thi (> 20% vắng)?\"*\n"
        "- *\"Buổi mới nhất lớp đi học bao nhiêu người?\"*\n"
        "- *\"Tổng quan chuyên cần của cả lớp?\"*\n"
        "- *\"Cách tính tỉ lệ vắng và ngưỡng 20% như thế nào?\"*"
    )


def _call_llm_provider(
    cfg: dict[str, str],
    system_prompt: str,
    user_prompt: str,
    history: list[dict] | None = None,
) -> str:
    """Gọi LLM API (Gemini / OpenAI-compatible / Ollama) bằng urllib chuẩn của Python."""
    provider = cfg.get("provider", "local").lower()
    api_key = cfg.get("api_key", "").strip()
    model = cfg.get("model", "").strip()
    base_url = cfg.get("base_url", "").strip()
    history = (history or [])[-4:]

    if provider == "gemini":
        key = api_key or os.environ.get("GEMINI_API_KEY", "")
        if not key:
            raise ValueError("Chưa cấu hình GEMINI_API_KEY")
        candidates = [model] if model else [
            "gemini-3.5-flash-lite",
            "gemini-3-flash-preview",
            "gemini-3.1-flash-lite",
        ]
        contents = []
        for h in history:
            role = "model" if h.get("role") == "assistant" else "user"
            contents.append({"role": role, "parts": [{"text": str(h.get("content", ""))[:1500]}]})
        contents.append({"role": "user", "parts": [{"text": user_prompt}]})
        payload = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": contents,
            "generationConfig": {"temperature": 0.15, "maxOutputTokens": 900},
        }
        last_err: Exception | None = None
        for mdl in candidates:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{mdl}:generateContent?key={key}"
            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=20) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                parts = data.get("candidates", [{}])[0].get("content", {}).get("parts", [])
                return "".join(p.get("text", "") for p in parts).strip()
            except urllib.error.HTTPError as exc:
                last_err = exc
                if exc.code in (404, 429, 503):
                    continue
                raise
        if last_err:
            raise last_err
        raise RuntimeError("Không gọi được Gemini API")

    if provider == "openai":
        key = api_key or os.environ.get("OPENAI_API_KEY", "")
        if not key:
            raise ValueError("Chưa cấu hình API Key cho OpenAI-compatible")
        mdl = model or "gpt-4o-mini"
        burl = (base_url or "https://api.openai.com/v1").rstrip("/")
        messages = [{"role": "system", "content": system_prompt}]
        for h in history:
            r = "assistant" if h.get("role") == "assistant" else "user"
            messages.append({"role": r, "content": str(h.get("content", ""))[:1500]})
        messages.append({"role": "user", "content": user_prompt})
        payload = {"model": mdl, "messages": messages, "temperature": 0.15, "max_tokens": 900}
        req = urllib.request.Request(
            f"{burl}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data["choices"][0]["message"]["content"].strip()

    if provider == "ollama":
        mdl = model or "qwen2.5:3b"
        burl = (base_url or "http://localhost:11434").rstrip("/")
        messages = [{"role": "system", "content": system_prompt}]
        for h in history:
            r = "assistant" if h.get("role") == "assistant" else "user"
            messages.append({"role": r, "content": str(h.get("content", ""))[:1500]})
        messages.append({"role": "user", "content": user_prompt})
        payload = {"model": mdl, "messages": messages, "stream": False, "options": {"temperature": 0.15}}
        req = urllib.request.Request(
            f"{burl}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=25) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data.get("message", {}).get("content", "").strip()

    raise ValueError(f"Provider không hỗ trợ: {provider}")


def get_rag_config() -> dict[str, str]:
    saved = db.get_settings()
    provider = saved.get("rag_provider") or (
        "gemini" if os.environ.get("GEMINI_API_KEY")
        else "openai" if os.environ.get("OPENAI_API_KEY")
        else "local"
    )
    return {
        "provider": provider,
        "model": saved.get("rag_model", ""),
        "base_url": saved.get("rag_base_url", ""),
        "api_key": saved.get("rag_api_key", ""),
    }


def _build_extracted_records(
    analysis: dict[str, Any],
    snapshot: dict[str, Any],
    class_code: str,
    class_id: int,
    user: dict,
) -> list[dict[str, Any]]:
    """Tạo danh sách bản ghi trích xuất thực tế từ SQLite để người dùng kiểm chứng độ chính xác."""
    is_teacher = user.get("role") == "teacher"
    viewer_sid = user.get("user_id", "")
    dash = snapshot["dash"]
    intent = analysis.get("intent", "")
    records: list[dict[str, Any]] = []
    if is_teacher and intent in ('session_extreme','at_risk_ranking'):
        question = analysis['normalized_query']
        detail = (duc.session_answer(question, dash.get('sessions_summary', []))
                  if intent == 'session_extreme' else duc.ranking(question,dash))
        if detail:
            return [{"type":"Thống kê SQL","label":class_code,"detail":detail}]

    target_students = analysis.get("students") or []
    if not is_teacher:
        target_students = [s for s in target_students if s["id"].lower() == viewer_sid.lower()]
        if not target_students:
            me = next((s for s in snapshot["students"] if s["id"].lower() == viewer_sid.lower()), None)
            if me:
                target_students = [me]

    stu_stats = {s["id"]: s for s in dash["per_student"]}
    for st in target_students[:5]:
        s = stu_stats.get(st["id"])
        if s:
            st_lbl = "Cấm thi" if s.get("ban_status") == "banned" else "Cảnh báo" if s.get("ban_status") == "warning" else "Đủ ĐK"
            records.append({
                "type": "Hồ sơ SV",
                "label": f"{s['id']} · {s['name']}",
                "detail": f"Có mặt {s['count']}/{s['total']} · Phép {s['excused']} · KP {s.get('unexcused', 0)} · Vắng {s.get('absent_pct', 0)}% ({st_lbl})",
            })

    dates_to_show = list(analysis.get("dates") or [])
    if not dates_to_show and intent == "session_summary" and snapshot.get("known_dates"):
        dates_to_show = [snapshot["known_dates"][-1]]

    for d in dates_to_show[:4]:
        det = db.get_session_detail(d, class_code, class_id=class_id)
        if det:
            unexc_n = max(0, dash["total_students"] - len(det["present_ids"]) - len(det["excused_ids"]))
            records.append({
                "type": "Buổi đã lưu",
                "label": fmt_vn_date(d),
                "detail": f"Có mặt {len(det['present_ids'])}/{dash['total_students']} SV · Phép {len(det['excused_ids'])} · Không phép {unexc_n}",
            })
        else:
            rl = db.get_roll(d, class_code, class_id=class_id)
            if rl:
                records.append({
                    "type": "Ảnh chưa chốt",
                    "label": fmt_vn_date(d),
                    "detail": f"{len(rl['claims'])}/{len(rl['faces'])} khuôn mặt đã xác nhận",
                })

    if is_teacher and intent in ("check_ban_exam", "at_risk_ranking") and not target_students:
        banned_n = sum(1 for s in dash["per_student"] if s.get("ban_status") == "banned")
        warn_n = sum(1 for s in dash["per_student"] if s.get("ban_status") == "warning")
        ok_n = sum(1 for s in dash["per_student"] if s.get("ban_status") == "ok")
        records.append({
            "type": "Thống kê SQL",
            "label": f"Ngưỡng 20% ({class_code})",
            "detail": f"Đủ ĐK: {ok_n} SV · Cảnh báo (15–20%): {warn_n} SV · Cấm thi (>20%): {banned_n} SV",
        })

    if is_teacher and intent == "session_extreme" and dash.get("sessions_summary"):
        ss = dash["sessions_summary"]
        mp = max(ss, key=lambda x: x["present"])
        ma = max(ss, key=lambda x: x["absent"])
        records.append({
            "type": "Đối chiếu buổi",
            "label": f"Đông nhất {fmt_vn_date(mp['date'])} · Vắng nhất {fmt_vn_date(ma['date'])}",
            "detail": f"Đông nhất: {mp['present']}/{mp['total']} SV · Vắng nhất: {ma['absent']}/{ma['total']} SV",
        })

    if not records:
        banned_n = sum(1 for s in dash["per_student"] if s.get("ban_status") == "banned")
        records.append({
            "type": "Lớp học",
            "label": class_code,
            "detail": f"Sĩ số {dash['total_students']} SV · {dash['total_sessions']} buổi · Cấm thi (>20%): {banned_n} SV",
        })
    return records


def answer_question(
    question: str,
    class_code: str,
    class_name: str,
    user: dict,
    history: list[dict] | None = None,
    top_k: int = 6,
    class_id: int = 1,
    mode: str | None = None,
) -> dict[str, Any]:
    """Pipeline RAG đầu-cuối: NLP Analyze -> Build/Index Corpus -> Hybrid Retrieve -> Generate."""
    chunks, snapshot = build_corpus(class_code, class_name, user, class_id=class_id)
    analysis = analyze_query(
        question,
        students=snapshot["students"],
        known_dates=snapshot["known_dates"],
        user=user,
        history=history,
    )
    retriever = HybridRetriever(chunks)
    retrieved = retriever.search(question, analysis=analysis, top_k=top_k)

    # Luôn tính sẵn câu trả lời chuẩn xác từ Local NLG làm đối chứng / dự phòng
    local_answer = _local_synthesize(
        question, analysis, retrieved, snapshot, class_code, class_name, user, class_id=class_id
    )

    cfg = get_rag_config()
    is_student = user.get("role") == "student"
    req_mode = "local" if is_student else (mode or cfg["provider"] or "local").lower()

    generator_used = "local_xlnntn"
    final_answer = local_answer
    fallback_note = None

    if req_mode == "gemini" and analysis["intent"] not in ("out_of_scope", "greeting", "clarify"):
        gemini_cfg = {**cfg, "provider": "gemini"}
        # Đảm bảo Gemini luôn có bức tranh tổng quan lớp + xếp hạng 20% + buổi mới nhất bên cạnh Top-K chunks
        pinned_ids = {r["id"] for r in retrieved}
        extra_chunks = [
            ch for ch in chunks
            if ch["id"] not in pinned_ids and (
                ch["doc_type"] in ("class_overview", "at_risk_ranking")
                or (snapshot["known_dates"] and ch.get("meta", {}).get("date") == snapshot["known_dates"][-1])
            )
        ]
        merged_ctx = list(retrieved) + [
            {"title": c["title"], "content": c["content"], "score": "pinned"} for c in extra_chunks[:3]
        ]
        context_str = "\n\n".join(
            f"[Nguồn {i + 1} | {r['title']}]\n{r['content']}"
            for i, r in enumerate(merged_ctx)
        )
        today_str = fmt_vn_date(datetime.now().strftime("%Y-%m-%d"))
        sys_prompt = (
            f"Bạn là Trợ lý AI Quản lý Chuyên cần của {class_name} ({class_code}). Hôm nay là {today_str}.\n"
            "QUY TẮC TRẢ LỜI BẮT BUỘC:\n"
            "1. Dựa 100% vào số liệu thật trong [Dữ liệu lớp học] và [Kết quả SQL trực tiếp]. Tuyệt đối không tự bịa MSSV, họ tên hay con số.\n"
            "2. Quy chế duy nhất áp dụng: Vắng không phép = 1.0 buổi; Vắng có phép = 0.5 buổi; Tỉ lệ vắng = (KP + 0.5*Phép)/Tổng buổi * 100%. "
            "Từ 0–15%: Đủ điều kiện dự thi; Trên 15% đến 20%: Cảnh báo; Trên 20%: Bị cấm thi. (KHÔNG nhắc tới mốc 80% cũ).\n"
            "3. Đi thẳng ngay vào trọng tâm câu hỏi (KHÔNG viết câu mở đầu máy móc kiểu 'Dựa trên dữ liệu ngữ cảnh được cung cấp...').\n"
            "4. KHÔNG dùng cú pháp LaTeX ($, $$, \\text, \\mathbf). Trình bày gọn gàng, súc tích, chia mục rõ ràng bằng **in đậm** và gạch đầu dòng `- `, dẫn chứng kèm con số cụ thể (ngày học, MSSV, họ tên).\n"
            "5. Chỉ tư vấn đúng phạm vi người dùng hỏi, không lan man sang tính năng kỹ thuật khác nếu không được hỏi."
        )
        user_prompt = (
            f"### Ngữ cảnh RAG truy xuất được:\n{context_str or 'Không có'}\n\n"
            f"### Kết quả đối chiếu SQL trực tiếp:\n{local_answer}\n\n"
            f"### Câu hỏi của người dùng ({user.get('role')} - {user.get('user_id')}):\n{question}"
        )
        try:
            llm_reply = _call_llm_provider(gemini_cfg, sys_prompt, user_prompt, history=history)
            if llm_reply:
                final_answer = llm_reply
                generator_used = f"gemini:{gemini_cfg['model'] or 'gemini-3.5-flash-lite'}"
        except Exception as exc:
            fallback_note = f"Chưa gọi được Gemini ({exc}); đã tự động trả lời bằng bộ Local XLNNTN."

    extracted = _build_extracted_records(analysis, snapshot, class_code, class_id, user)

    return {
        "answer": final_answer,
        "generator": generator_used,
        "fallback_note": fallback_note,
        "extracted": extracted,
        "nlp": {
            "intent": analysis["intent"],
            "intent_confidence": analysis.get("intent_confidence", 1.0),
            "intent_source": analysis.get("intent_source", "rule"),
            "entities_students": [{"id": s["id"], "name": s["name"]} for s in analysis["students"]],
            "entities_dates": analysis["dates"],
            "normalized_query": analysis["normalized_query"],
        },
        "sources": [
            {
                "id": r["id"],
                "title": r["title"],
                "source": r["source"],
                "doc_type": r["doc_type"],
                "score": r["score"],
                "bm25": r["bm25"],
                "tfidf": r["tfidf"],
                "snippet": r["content"][:280] + ("…" if len(r["content"]) > 280 else ""),
            }
            for r in retrieved
        ],
        "corpus_size": len(chunks),
    }


def corpus_stats(class_code: str, class_name: str, user: dict, class_id: int = 1) -> dict[str, Any]:
    chunks, _ = build_corpus(class_code, class_name, user, class_id=class_id)
    ret = HybridRetriever(chunks)
    cfg = get_rag_config()
    return {
        "class_id": class_id,
        "class_code": class_code,
        "total_chunks": len(chunks),
        "vocab_size": len(ret.vocab),
        "retriever": "Hybrid (Okapi BM25 + Sublinear TF-IDF Cosine + Vietnamese NER Rerank)",
        "provider": cfg["provider"],
        "model": cfg["model"],
        "has_api_key": bool(cfg["api_key"] or os.environ.get("GEMINI_API_KEY") or os.environ.get("OPENAI_API_KEY")),
    }
