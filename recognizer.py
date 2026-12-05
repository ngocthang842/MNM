"""
Module nhận dạng khuôn mặt bằng mô hình SFace (OpenCV FaceRecognizerSF).
Học hồ sơ khuôn mặt (vector 128 chiều chuẩn hoá L2) từ các sinh viên đã có
từ 2 buổi điểm danh trở lên trong lớp, phục vụ gợi ý thông minh Top-3 (1 chạm)
cho cả Giáo viên (gán SV cho khung mặt) và Sinh viên (tự tìm nhanh mặt mình trên ảnh lớp).
"""
from __future__ import annotations

import threading
import urllib.request
from pathlib import Path
from typing import Any

import cv2
import numpy as np

import db
from detector import get_detector

SFACE_PATH = Path(__file__).parent / "models" / "face_recognition_sface_2021dec.onnx"
SFACE_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_recognition_sface/face_recognition_sface_2021dec.onnx"
)

MIN_SESSIONS_FOR_PROFILE = 2
SFACE_MATCH_THRESH = 0.363  # Ngưỡng chuẩn của OpenCV SFace


def score_to_pct(sc: float) -> int:
    """Quy đổi Cosine Similarity của SFace sang % thân thiện (0.363 ~ 78%, 0.55+ ~ 96-99%)."""
    if sc <= 0:
        return 0
    if sc >= SFACE_MATCH_THRESH:
        pct = 75 + (sc - SFACE_MATCH_THRESH) / (0.62 - SFACE_MATCH_THRESH) * 24
    else:
        pct = (sc / SFACE_MATCH_THRESH) * 74
    return max(1, min(99, int(round(pct))))


class FaceRecognizer:
    def __init__(self, model_path: str = str(SFACE_PATH)):
        mp = Path(model_path)
        if not mp.exists():
            mp.parent.mkdir(parents=True, exist_ok=True)
            try:
                urllib.request.urlretrieve(SFACE_URL, str(mp))
            except Exception as exc:
                raise FileNotFoundError(
                    f"Không tìm thấy model SFace: {model_path} ({exc})"
                ) from exc
        self._lock = threading.Lock()
        self.recognizer = cv2.FaceRecognizerSF.create(str(mp), "")

    def extract_embedding(self, crop_bgr: np.ndarray) -> np.ndarray | None:
        """Tìm lại 5 điểm mốc trên ảnh mặt bằng YuNet, căn thẳng (alignCrop) và trích vector 128-d."""
        if crop_bgr is None or crop_bgr.size == 0:
            return None
        h, w = crop_bgr.shape[:2]
        if h < 12 or w < 12:
            return None

        det = get_detector()
        with det._lock:
            det.detector.setInputSize((w, h))
            _, faces = det.detector.detect(crop_bgr)

        if faces is None or len(faces) == 0:
            big = cv2.resize(crop_bgr, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
            bh, bw = big.shape[:2]
            with det._lock:
                det.detector.setInputSize((bw, bh))
                _, faces = det.detector.detect(big)
            if faces is None or len(faces) == 0:
                return None
            face_row = faces[int(np.argmax(faces[:, -1]))]
            src_img = big
        else:
            face_row = faces[int(np.argmax(faces[:, -1]))]
            src_img = crop_bgr

        with self._lock:
            aligned = self.recognizer.alignCrop(src_img, face_row)
            feat = self.recognizer.feature(aligned)
        vec = feat.flatten().astype(np.float32)
        norm = float(np.linalg.norm(vec))
        if norm <= 1e-9:
            return None
        return vec / norm


_recognizer: FaceRecognizer | None = None
_rec_lock = threading.Lock()
_emb_cache: dict[str, np.ndarray] = {}


def get_recognizer() -> FaceRecognizer:
    global _recognizer
    if _recognizer is None:
        with _rec_lock:
            if _recognizer is None:
                _recognizer = FaceRecognizer()
    return _recognizer


def _cached_embedding(img_path: Path) -> np.ndarray | None:
    key = f"{img_path.resolve()}:{img_path.stat().st_mtime_ns if img_path.exists() else 0}"
    if key in _emb_cache:
        return _emb_cache[key]
    img = cv2.imread(str(img_path))
    if img is None:
        return None
    vec = get_recognizer().extract_embedding(img)
    if vec is not None:
        if len(_emb_cache) > 3000:
            _emb_cache.clear()
        _emb_cache[key] = vec
    return vec


def _resolve_crop_path(uploads_root: Path, class_id: int, crop_name: str) -> Path | None:
    p1 = uploads_root / f"class_{int(class_id)}" / crop_name
    if p1.exists():
        return p1
    p2 = uploads_root / crop_name
    if p2.exists():
        return p2
    return None


def build_class_profiles(
    class_id: int,
    uploads_root: Path,
    exclude_date: str | None = None,
    min_sessions: int = MIN_SESSIONS_FOR_PROFILE,
) -> tuple[list[str], np.ndarray | None, dict[str, str], dict[str, int]]:
    """
    Xây dựng hồ sơ vector SFace cho các sinh viên có >= min_sessions buổi điểm danh có ảnh.
    """
    with db.get_conn() as c:
        cls_row = c.execute("SELECT code FROM classes WHERE id=?", (int(class_id),)).fetchone()
        ccode = cls_row["code"] if cls_row else ""
        students = c.execute(
            "SELECT id, name FROM students WHERE class_id=? ORDER BY id",
            (int(class_id),),
        ).fetchall()
        name_map = {r["id"]: r["name"] for r in students}

        rows = c.execute(
            "SELECT s.date, a.student_id, a.crop "
            "FROM attendance a JOIN sessions s ON s.id = a.session_id "
            "WHERE (s.class_id=? OR s.class_code=?) AND a.crop IS NOT NULL AND a.crop != '' "
            "ORDER BY s.date ASC",
            (int(class_id), ccode),
        ).fetchall()

    by_stu_vecs: dict[str, list[np.ndarray]] = {}
    by_stu_dates: dict[str, set[str]] = {}
    for r in rows:
        d = r["date"]
        if exclude_date and d == exclude_date:
            continue
        sid = r["student_id"]
        crop_path = _resolve_crop_path(uploads_root, class_id, r["crop"])
        if not crop_path:
            continue
        vec = _cached_embedding(crop_path)
        if vec is None:
            continue
        by_stu_dates.setdefault(sid, set()).add(d)
        by_stu_vecs.setdefault(sid, []).append(vec)

    eligible_ids: list[str] = []
    profile_vecs: list[np.ndarray] = []
    session_counts: dict[str, int] = {}

    for sid, vecs in by_stu_vecs.items():
        n_sess = len(by_stu_dates.get(sid, set()))
        session_counts[sid] = n_sess
        if n_sess >= min_sessions and vecs:
            mean_v = np.mean(vecs, axis=0)
            norm = float(np.linalg.norm(mean_v))
            if norm > 1e-9:
                eligible_ids.append(sid)
                profile_vecs.append(mean_v / norm)

    if not eligible_ids:
        return [], None, name_map, session_counts

    mat = np.vstack(profile_vecs).astype(np.float32)
    return eligible_ids, mat, name_map, session_counts


def _rank_against_profiles(
    q_vec: np.ndarray,
    ids: list[str],
    mat: np.ndarray,
    name_map: dict[str, str],
    sess_counts: dict[str, int],
    excl: set[str],
    top_k: int = 3,
) -> list[dict[str, Any]]:
    scores = mat @ q_vec
    order = np.argsort(-scores)
    out: list[dict[str, Any]] = []
    for idx in order:
        sid = ids[int(idx)]
        if sid.lower() in excl:
            continue
        sc = float(scores[int(idx)])
        if sc < 0.18 and len(out) >= 1:
            continue
        out.append({
            "student_id": sid,
            "name": name_map.get(sid, sid),
            "score": round(sc, 3),
            "confidence_pct": score_to_pct(sc),
            "strong": sc >= SFACE_MATCH_THRESH,
            "sessions_learned": sess_counts.get(sid, 0),
        })
        if len(out) >= top_k:
            break
    return out


def suggest_top_matches(
    crop_path: Path,
    class_id: int,
    uploads_root: Path,
    exclude_date: str | None = None,
    exclude_sids: set[str] | None = None,
    top_k: int = 3,
) -> dict[str, Any]:
    ids, mat, name_map, sess_counts = build_class_profiles(
        class_id=class_id,
        uploads_root=uploads_root,
        exclude_date=exclude_date,
        min_sessions=MIN_SESSIONS_FOR_PROFILE,
    )
    if not ids or mat is None:
        return {
            "ready": False,
            "eligible_count": 0,
            "message": f"Lớp chưa có sinh viên nào đủ {MIN_SESSIONS_FOR_PROFILE} buổi điểm danh có ảnh để gợi ý SFace.",
            "suggestions": [],
        }

    q_vec = _cached_embedding(crop_path)
    if q_vec is None:
        return {
            "ready": False,
            "eligible_count": len(ids),
            "message": "Ảnh mặt quá mờ hoặc nhỏ, không trích xuất được đặc trưng.",
            "suggestions": [],
        }

    excl = {s.lower() for s in (exclude_sids or set())}
    suggestions = _rank_against_profiles(q_vec, ids, mat, name_map, sess_counts, excl, top_k=top_k)
    return {
        "ready": True,
        "eligible_count": len(ids),
        "suggestions": suggestions,
    }


def suggest_batch_for_roll(
    face_items: list[tuple[str, Path]],
    class_id: int,
    uploads_root: Path,
    exclude_date: str | None = None,
    exclude_sids: set[str] | None = None,
    top_k: int = 3,
) -> dict[str, Any]:
    """Quét hàng loạt tất cả khung mặt chưa gán chỉ với 1 lần nạp hồ sơ lớp (nhanh gấp 30 lần)."""
    ids, mat, name_map, sess_counts = build_class_profiles(
        class_id=class_id,
        uploads_root=uploads_root,
        exclude_date=exclude_date,
        min_sessions=MIN_SESSIONS_FOR_PROFILE,
    )
    if not ids or mat is None:
        return {
            "ready": False,
            "eligible_count": 0,
            "message": f"Lớp chưa có sinh viên nào đủ {MIN_SESSIONS_FOR_PROFILE} buổi điểm danh có ảnh để gợi ý SFace.",
            "by_fid": {},
        }

    excl = {s.lower() for s in (exclude_sids or set())}
    by_fid: dict[str, list[dict[str, Any]]] = {}
    for fid, crop_path in face_items:
        q_vec = _cached_embedding(crop_path)
        if q_vec is None:
            continue
        by_fid[fid] = _rank_against_profiles(q_vec, ids, mat, name_map, sess_counts, excl, top_k=top_k)

    return {
        "ready": True,
        "eligible_count": len(ids),
        "by_fid": by_fid,
    }


def find_my_faces_in_roll(
    student_id: str,
    face_items: list[dict[str, Any]],
    class_id: int,
    uploads_root: Path,
    exclude_date: str | None = None,
    top_k: int = 3,
) -> dict[str, Any]:
    """
    Dành cho Sinh viên: Dùng hồ sơ khuôn mặt của chính SV đang đăng nhập (nếu đã học >= 2 buổi)
    quét toàn bộ các khung mặt còn trống trên ảnh lớp để chỉ ra Top-3 khung giống bạn đó nhất!
    """
    ids, mat, name_map, sess_counts = build_class_profiles(
        class_id=class_id,
        uploads_root=uploads_root,
        exclude_date=exclude_date,
        min_sessions=MIN_SESSIONS_FOR_PROFILE,
    )
    sid_match = next((i for i, s in enumerate(ids) if s.lower() == student_id.lower()), None)
    if mat is None or sid_match is None:
        learned = sess_counts.get(student_id, 0)
        return {
            "ready": False,
            "sessions_learned": learned,
            "message": f"Tài khoản của bạn mới có {learned}/{MIN_SESSIONS_FOR_PROFILE} buổi có ảnh lưu trữ. Hãy điểm danh đủ 2 buổi để mở khoá tìm mặt 1 chạm từ buổi thứ 3!",
            "candidates": [],
        }

    my_vec = mat[sid_match]
    canonical_id = ids[sid_match]
    my_name = name_map.get(canonical_id, canonical_id)
    scored: list[dict[str, Any]] = []

    for item in face_items:
        q_vec = _cached_embedding(item["crop_path"])
        if q_vec is None:
            continue
        sc = float(my_vec @ q_vec)
        scored.append({
            "fid": item["fid"],
            "face_index": item["face_index"],
            "crop_url": item["crop_url"],
            "student_id": canonical_id,
            "name": my_name,
            "score": round(sc, 3),
            "confidence_pct": score_to_pct(sc),
            "strong": sc >= SFACE_MATCH_THRESH,
        })

    scored.sort(key=lambda x: -x["score"])
    return {
        "ready": True,
        "sessions_learned": sess_counts.get(canonical_id, MIN_SESSIONS_FOR_PROFILE),
        "candidates": scored[:top_k],
    }
