"""Paired forms for local intent training. Keep both forms in one family."""
from itertools import product
from unicodedata import normalize, combining


def unaccented(text):
    normalized = normalize("NFD", text.replace("đ", "d").replace("Đ", "D"))
    return "".join(c for c in normalized if not combining(c))


def families():
    for day, phrase in product(
        ("Lần học nào", "Ca học nào", "Bữa nào", "Hôm nào", "Buổi nào",
         "Ngày học nào", "Tiết nào", "Đợt điểm danh nào"),
        ("có ít sinh viên tham dự nhất", "lớp mình tới đông nhất",
         "vắng nhiều người nhất", "ít bạn đến lớp nhất", "đông đủ nhất",
         "có sĩ số thấp nhất", "cả lớp nghỉ ít nhất", "nhiều người đi học nhất",
         "có số bạn có mặt cao nhất", "ít người vắng nhất")):
        yield f"{day} {phrase}?", "session_extreme"
    for person, phrase in product(
        ("Ai", "Sinh viên nào", "Bạn nào", "Người nào", "Học sinh nào", "SV nào"),
        ("có mặt ít buổi nhất", "vắng nhiều lần nhất", "đến lớp đều nhất",
         "nghỉ ít buổi nhất", "bỏ tiết nhiều nhất", "đi học nhiều buổi nhất",
         "đi học ít ngày nhất", "cúp tiết nhiều lần nhất")):
        yield f"{person} {phrase}?", "at_risk_ranking"
    for kind, phrase in product(
        ("Vắng có phép", "Nghỉ có giấy phép", "Vắng không phép", "Nghỉ có lý do"),
        ("thì tính bao nhiêu buổi", "được quy đổi thế nào", "tính ra sao",
         "bị trừ mấy buổi", "được tính bằng mấy lần vắng")):
        yield f"{kind} {phrase}?", "knowledge_qa"
    for question in ("Hạn nộp đơn xin nghỉ là khi nào", "Giấy phép nộp trong bao lâu",
                     "Hạn cuối nộp giấy xin phép là lúc nào", "Chậm nhất mấy ngày phải nộp giấy"):
        yield question + "?", "knowledge_qa"


def augment(data, preprocess):
    seen = {preprocess(q, []) for q, _ in data}
    result = []
    for q, label in families():
        key = preprocess(q, [])
        if key in seen:
            continue
        seen.add(key)
        result.extend([(q, label), (unaccented(q), label)])
    return result
