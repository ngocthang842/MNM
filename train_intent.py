"""
Script huấn luyện mô hình phân loại ý định (Intent Classification) cho Chatbot điểm danh.
- Đọc câu gốc từ data/intent_seed.csv
- Nhân bản tự nhiên (có dấu, không dấu, viết tắt, từ đệm, thay tên/MSSV/ngày) -> data/intent_dataset.csv
- Chia Train/Test theo nhóm câu gốc (GroupShuffleSplit 80/20) để tránh rò rỉ dữ liệu
- Huấn luyện FeatureUnion (TF-IDF Word 1-2 + Char 3-5) + LogisticRegression
- Xuất báo cáo models/intent_report.txt, ma trận nhầm lẫn models/confusion_matrix.png
- Lưu mô hình hoàn chỉnh models/intent_clf.pkl
"""

from __future__ import annotations

import csv
import pickle
import random
import re
import sqlite3
import unicodedata
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import FeatureUnion, Pipeline

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
SEED_PATH = DATA_DIR / "intent_seed.csv"
DATASET_PATH = DATA_DIR / "intent_dataset.csv"
MODEL_PATH = MODELS_DIR / "intent_clf.pkl"
REPORT_PATH = MODELS_DIR / "intent_report.txt"
CM_PATH = MODELS_DIR / "confusion_matrix.png"
DB_PATH = DATA_DIR / "diemdanh.db"

SLANG_REPLACEMENTS = [
    (r"\bkhong\b", ["k", "ko", "kh", "khum", "hok"]),
    (r"\bkhông\b", ["k", "ko", "kh", "khum", "hok"]),
    (r"\bem\b", ["e"]),
    (r"\bmình\b", ["mik", "m"]),
    (r"\btôi\b", ["t"]),
    (r"\bđược\b", ["dc", "đc"]),
    (r"\bduoc\b", ["dc"]),
    (r"\brồi\b", ["r"]),
    (r"\broi\b", ["r"]),
    (r"\bchưa\b", ["ch", "chx", "chs"]),
    (r"\bchua\b", ["ch", "chx", "chs"]),
    (r"\bcấm thi\b", ["ct"]),
    (r"\bcam thi\b", ["ct"]),
    (r"\bcó phép\b", ["cp"]),
    (r"\bco phep\b", ["cp"]),
    (r"\bkhông phép\b", ["kp"]),
    (r"\bkhong phep\b", ["kp"]),
    (r"\bsinh viên\b", ["sv"]),
    (r"\bsinh vien\b", ["sv"]),
    (r"\bmật khẩu\b", ["mk"]),
    (r"\bmat khau\b", ["mk"]),
    (r"\bbao nhiêu\b", ["bn", "bnh", "may"]),
    (r"\bhôm qua\b", ["hqua", "hq"]),
    (r"\bhom qua\b", ["hqua", "hq"]),
    (r"\bhôm nay\b", ["hnay", "hn"]),
    (r"\bhom nay\b", ["hnay", "hn"]),
    (r"\bđiểm danh\b", ["dd"]),
    (r"\bdiem danh\b", ["dd"]),
    (r"\bchuyên cần\b", ["cc"]),
    (r"\bchuyen can\b", ["cc"]),
    (r"\bdanh sách\b", ["ds"]),
    (r"\bdanh sach\b", ["ds"]),
    (r"\bbáo cáo\b", ["bc"]),
    (r"\bbao cao\b", ["bc"]),
    (r"\bhọc phí\b", ["hp"]),
    (r"\bhọc bổng\b", ["hb"]),
    (r"\bexcel\b", ["exel", "ecxel", "xlsx"]),
    (r"\bxuất\b", ["xuat", "export"]),
    (r"\btải\b", ["tai", "down", "download"]),
]

PREFIX_FILLERS = ["", "cho mình hỏi ", "thầy ơi ", "bot ơi ", "ad ơi ", "cho em hỏi ", "cho t ", "mik hỏi "]
SUFFIX_FILLERS = ["", " ạ", " nhé", " nha", " vậy", " với", " đi", " với ạ"]

SLANG_NORM_MAP = {
    "k": "khong", "ko": "khong", "kh": "khong", "hok": "khong", "khum": "khong", "hong": "khong",
    "dc": "duoc", "đc": "duoc", "dk": "duoc",
    "sv": "sinh vien", "hs": "sinh vien",
    "gv": "giang vien",
    "kp": "khong phep", "cp": "co phep",
    "ct": "cam thi", "cb": "canh bao", "dd": "diem danh", "cc": "chuyen can",
    "mk": "mat khau", "pw": "mat khau",
    "mik": "minh", "m": "minh", "t": "toi", "b": "ban", "ng": "nguoi", "mn": "moi nguoi",
    "ds": "danh sach", "bc": "bao cao", "tl": "ti le", "sl": "so luong", "pt": "phan tram",
    "hp": "hoc phi", "hb": "hoc bong",
    "bn": "bao nhieu", "bnh": "bao nhieu",
    "hq": "hom qua", "hqua": "hom qua", "hn": "hom nay", "hnay": "hom nay",
    "trc": "truoc", "ms": "moi", "hk": "hoc", "vs": "voi", "cx": "cung", "j": "gi", "z": "vay",
    "e": "em", "r": "roi", "ch": "chua", "chx": "chua", "chs": "chua", "ntn": "nhu the nao",
    "exel": "excel", "ecxel": "excel", "xlsx": "excel", "xls": "excel",
    "export": "xuat", "down": "tai", "download": "tai",
}


def strip_accents(text: str) -> str:
    text = text.replace("đ", "d").replace("Đ", "D")
    nfd = unicodedata.normalize("NFD", text)
    return "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")


def preprocess_for_clf(text: str, student_names: list[str] | None = None) -> str:
    """Chuẩn hoá câu hỏi và ẩn thực thể cụ thể (MSSV, ngày, tên SV) để mô hình học cấu trúc câu."""
    s = text.strip()
    # Ẩn MSSV (7-12 chữ số)
    s = re.sub(r"\b\d{7,12}\b", " __mssv__ ", s)
    # Ẩn ngày dd/mm hoặc dd/mm/yyyy hoặc dd-mm
    s = re.sub(r"\b\d{1,2}[/-]\d{1,2}(?:[/-]\d{2,4})?\b", " __ngay__ ", s)

    s_plain = strip_accents(s).lower()
    if student_names:
        for nm in student_names:
            nm_plain = strip_accents(nm).lower().strip()
            if nm_plain and nm_plain in s_plain:
                s_plain = s_plain.replace(nm_plain, " __sv__ ")

    tokens = re.findall(r"[a-z0-9_]+|%", s_plain)
    out: list[str] = []
    for t in tokens:
        if t in SLANG_NORM_MAP:
            out.extend(SLANG_NORM_MAP[t].split())
        else:
            out.append(t)
    return " ".join(out)


def load_sample_entities() -> tuple[list[str], list[str], list[str]]:
    names = [
        "Nguyễn Minh Đức", "Đặng Ngọc Thắng", "Đinh Tiến Vinh", "Nguyễn Tuấn Phúc",
        "Trịnh Hoài Đức", "Vương Gia Bảo", "Phạm Nhật Nam", "Lê Thị Minh Hồng",
        "Trần Tuấn Vũ", "Phạm Quang Thọ",
    ]
    mssvs = [
        "2421050014", "2421050184", "2121050073", "1821050134",
        "2421050086", "2421050115", "2421050168", "2421050143",
    ]
    dates = ["27/11", "30/10", "05/12/2026", "23/10", "20/11", "28/10", "04/11"]

    if DB_PATH.exists():
        try:
            conn = sqlite3.connect(str(DB_PATH))
            rows = conn.execute("SELECT id, name FROM students LIMIT 40").fetchall()
            if rows:
                mssvs = [r[0] for r in rows[:15]]
                names = [r[1] for r in rows[:15]]
            drows = conn.execute("SELECT DISTINCT date FROM sessions ORDER BY date DESC LIMIT 10").fetchall()
            if drows:
                dates = []
                for (iso,) in drows:
                    parts = iso.split("-")
                    if len(parts) == 3:
                        dates.append(f"{parts[2]}/{parts[1]}")
                        dates.append(f"{parts[2]}/{parts[1]}/{parts[0]}")
            conn.close()
        except Exception:
            pass
    return names, mssvs, dates


def apply_slang(text: str, rng: random.Random) -> str:
    res = text
    for pat, repls in SLANG_REPLACEMENTS:
        if rng.random() < 0.75:
            res = re.sub(pat, rng.choice(repls), res, flags=re.IGNORECASE)
    return res


def generate_dataset(seed_path: Path, out_path: Path) -> list[dict]:
    names, mssvs, dates = load_sample_entities()
    rng = random.Random(42)

    with seed_path.open("r", encoding="utf-8") as f:
        seeds = list(csv.DictReader(f))

    rows: list[dict] = []
    seen: set[tuple[str, str]] = set()

    for seed_idx, row in enumerate(seeds):
        tpl = row["cau_hoi"].strip()
        label = row["nhan"].strip()
        if not tpl or not label:
            continue

        variants: list[str] = []
        # Tạo nhiều phiên bản thay thế thực thể
        n_fill = 4 if any(p in tpl for p in ("{ten}", "{mssv}", "{ngay}")) else 2
        filled_bases: list[str] = []
        for _ in range(n_fill):
            s = tpl
            if "{ten}" in s:
                s = s.replace("{ten}", rng.choice(names))
            if "{mssv}" in s:
                s = s.replace("{mssv}", rng.choice(mssvs))
            if "{ngay}" in s:
                s = s.replace("{ngay}", rng.choice(dates))
            filled_bases.append(s)

        for base in filled_bases:
            variants.append(base)
            variants.append(base.rstrip("?.!"))
            variants.append(strip_accents(base).lower())
            variants.append(apply_slang(base, rng))
            variants.append(strip_accents(apply_slang(base, rng)).lower())

            # Thêm từ đệm lịch sự / gọi bot ở đầu hoặc cuối
            pref = rng.choice(PREFIX_FILLERS)
            suff = rng.choice(SUFFIX_FILLERS)
            if pref or suff:
                b_clean = base.rstrip("?.!")
                b_low = b_clean[0].lower() + b_clean[1:] if pref and len(b_clean) > 1 else b_clean
                v_fill = f"{pref}{b_low}{suff}".strip()
                variants.append(v_fill)
                if rng.random() < 0.5:
                    variants.append(strip_accents(v_fill).lower())

        for v in variants:
            v_clean = re.sub(r"\s+", " ", v).strip()
            key = (v_clean.lower(), label)
            if v_clean and key not in seen:
                seen.add(key)
                rows.append({
                    "cau_hoi": v_clean,
                    "nhan": label,
                    "seed_id": seed_idx,
                })

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["cau_hoi", "nhan", "seed_id"])
        writer.writeheader()
        writer.writerows(rows)
    return rows


def build_pipeline() -> Pipeline:
    feats = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=2)),
    ])
    clf = LogisticRegression(C=4.0, max_iter=1200, class_weight="balanced")
    return Pipeline([("features", feats), ("clf", clf)])


def save_confusion_matrix(cm: np.ndarray, labels: list[str], out_path: Path, acc: float) -> None:
    fig, ax = plt.subplots(figsize=(11, 9), dpi=140)
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set(
        xticks=np.arange(len(labels)),
        yticks=np.arange(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        ylabel="Nhãn thực tế",
        xlabel="Nhãn dự đoán",
        title=f"Ma trận nhầm lẫn Intent Classifier (Test Accuracy: {acc * 100:.2f}%)",
    )
    plt.setp(ax.get_xticklabels(), rotation=38, ha="right", rotation_mode="anchor", fontsize=9)
    plt.setp(ax.get_yticklabels(), fontsize=9)

    thresh = cm.max() / 2.0 if cm.max() else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, format(cm[i, j], "d"),
                ha="center", va="center", fontsize=8,
                color="white" if cm[i, j] > thresh else "black",
            )
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    names, _, _ = load_sample_entities()

    rows = generate_dataset(SEED_PATH, DATASET_PATH)
    X_raw = [r["cau_hoi"] for r in rows]
    X = [preprocess_for_clf(q, student_names=names) for q in X_raw]
    y = np.array([r["nhan"] for r in rows])
    groups = np.array([r["seed_id"] for r in rows])

    n_seeds = len(set(groups.tolist()))
    print(f"Tổng câu gốc (seed): {n_seeds}")
    print(f"Tổng dữ liệu sau nhân bản: {len(rows)} câu -> {DATASET_PATH}")

    # Đánh giá chéo 5-Fold theo nhóm câu gốc (StratifiedGroupKFold) để không rò rỉ dữ liệu
    sgkf = StratifiedGroupKFold(n_splits=5)
    eval_pipe = build_pipeline()
    y_pred = cross_val_predict(eval_pipe, X, y, groups=groups, cv=sgkf)

    acc = float(accuracy_score(y, y_pred))
    f1_macro = float(f1_score(y, y_pred, average="macro"))
    f1_weighted = float(f1_score(y, y_pred, average="weighted"))
    labels = sorted(list(set(y.tolist())))
    cls_rep = classification_report(y, y_pred, labels=labels, digits=3, zero_division=0)
    cm = confusion_matrix(y, y_pred, labels=labels)

    report_text = (
        f"=== BÁO CÁO HUẤN LUYỆN INTENT CLASSIFIER (5-FOLD GROUP CV) ===\n"
        f"Số câu gốc (seeds) : {n_seeds}\n"
        f"Tổng mẫu dataset   : {len(rows)} ({len(labels)} nhãn)\n"
        f"Phương pháp đánh giá: StratifiedGroupKFold (5-Fold, tách theo câu gốc)\n"
        f"CV Accuracy        : {acc * 100:.2f}%\n"
        f"CV Macro F1        : {f1_macro * 100:.2f}%\n"
        f"CV Weighted F1     : {f1_weighted * 100:.2f}%\n\n"
        f"Chi tiết từng nhãn:\n{cls_rep}\n"
    )
    REPORT_PATH.write_text(report_text, encoding="utf-8")
    save_confusion_matrix(cm, labels, CM_PATH, acc)
    print(report_text)

    # Fit mô hình cuối cùng trên 100% dataset để triển khai thực tế
    full_pipe = build_pipeline()
    full_pipe.fit(X, y)
    payload = {
        "pipeline": full_pipe,
        "labels": labels,
        "accuracy_test": round(acc, 4),
        "f1_macro_test": round(f1_macro, 4),
        "n_seeds": n_seeds,
        "n_samples": len(rows),
    }
    with MODEL_PATH.open("wb") as f:
        pickle.dump(payload, f)
    print(f"Đã lưu model: {MODEL_PATH}")
    print(f"Đã lưu ma trận nhầm lẫn: {CM_PATH}")


if __name__ == "__main__":
    main()
