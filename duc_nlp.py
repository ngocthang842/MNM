"""Vietnamese attendance domain features. No external API."""
import re, unicodedata, math
def plain(q):
    s=unicodedata.normalize('NFD',q.lower().replace('đ','d'))
    s=''.join(c for c in s if not unicodedata.combining(c))
    words=re.findall('[a-z0-9%]+',s)
    ab={'sv':'sinh vien','hs':'hoc sinh','cp':'co phep','kp':'khong phep','k':'khong','ko':'khong','dc':'duoc','bn':'bao nhieu','ct':'cam thi','vangg':'vang','nghii':'nghi','dd':'diem danh','hn':'hom nay'}
    return ' '.join(ab.get(w,w) for w in words).replace('%',' phan tram')
def has(s,p):
    return bool(re.search(r'\b(?:'+p+r')\b',s))
def route(q,students,dates):
    s=plain(q)
    if has(s,'hoc phi|lich thi|diem thi|hoc bong|diem trung binh|thoi tiet|bong da'):return 'out_of_scope'
    if has(s,'giay|don|nghi phep') and has(s,'han nop|thoi han|cham nhat|bao lau|may ngay'):return 'knowledge_qa'
    if dates and has(s,'buoi moi nhat|buoi gan nhat|hom nay') and has(s,'vang|bao nhieu nguoi|diem danh'):return 'session_summary'
    if dates or has(s,'khieu nai|bi ghi vang|vang oan|di hoc ma|nop giay|gui giay|ghi nham'):return
    if has(s,'tong quan|tinh hinh') and has(s,'lop'):return 'class_overview'
    if students:
        if has(s,'cam thi|canh bao|du thi|duoc nghi|dieu kien thi'):return 'check_ban_exam'
        if has(s,'ti le vang|ty le vang|co phep|khong phep'):return 'student_summary'
        return
    target = comparison_target(s)
    if target:return target
    if has(s,'ai|sinh vien nao|ban nao|danh sach|lop|toi|em|minh|chung toi|con duoc nghi'):
        if has(s,'cam thi|canh bao|du thi|duoc nghi|dieu kien thi'):return 'check_ban_exam'
        if has(s,'lop') and has(s,'luot|bao nhieu') and has(s,'co phep|khong phep'):return 'class_overview'
        return
    if has(s,'ti le vang|ty le vang') and has(s,'tinh|quy doi'):return 'knowledge_qa'
    if has(s,'co ly do|co don xin phep') and has(s,'tinh|quy doi'):return 'knowledge_qa'
    if has(s,'xin phep|co phep|khong phep|giay (xin )?(nghi|phep)|nghi phep|vang phep') and has(s,'tinh|quy doi|bao nhieu|tru may|bang may') and not has(s,'da nghi|da vang|con duoc'):return 'knowledge_qa'
    if has(s,'quy che|quy dinh|cong thuc|nguong|cach tinh') and has(s,'tinh|canh bao|cam thi|du thi|chuyen can|vang|nghi hoc'):return 'knowledge_qa'
    if has(s,'(?:15|20) phan tram') and has(s,'cam thi|canh bao|du thi|dieu kien thi'):return 'knowledge_qa'
    if has(s,'nhat|xep hang|top|thu hang') and has(s,'di hoc|nghi|vang|co mat|si so|cup tiet|tron tiet|bo tiet|chuyen can|dong|thua'):
        if has(s,'bua nao|hom nao|ngay nao|buoi nao|tiet nao|buoi hoc nao|ngay hoc nao'):return 'session_extreme'
        if has(s,'dua nao|ai|ban nao|sinh vien nao|nguoi nao|top|xep hang'):return 'at_risk_ranking'
        if not has(s,'nao|nguoi|sinh vien|lop|dua|hoc sinh'):return 'clarify'
    if has(s,'^nghi bao nhieu$|^vang bao nhieu$|^the nao roi$'):return 'clarify'

TOPICS=[
 'xin phep|co phep|giay phep|giay xin nghi|nghi phep|vang phep|don xin nghi',
 'khong phep|tu y nghi|tron tiet|cup tiet|bo tiet',
 'quy doi|tinh|cong thuc|tinh diem|tru may|bang may',
 'cam thi|du thi|du dieu kien|duoc thi|canh bao|nguong',
 'diem danh ho|gian lan|gia mao|cham cong ho',
 'khuon mat|guong mat|nhan dien|nhan dang|yunet|sface',
 'dang nhap|mat khau|tai khoan',
 'khieu nai|vang oan|ghi nham|ghi sai|sai sot',
 'ma qr|quet ma|qr','telegram|bot','han nop|thoi han|cham nhat|bao lau|may ngay|trong vong']
def vector(q):
    s=plain(q)
    return {i for i,p in enumerate(TOPICS) if has(s,p)}
def related(query,doc):
    a,b=vector(query),vector(doc)
    if 10 in a and 10 not in b:return 0.0
    if 2 in a and 10 not in a and 10 in b and 2 not in b:return 0.0
    return len(a&b)/math.sqrt(len(a)*len(b)) if a and b else 0.

SESSION = r'(?:lan|buoi|ngay|ca|tiet|dot)(?: di)?(?: hoc| diem danh)? (?:thu may|nao)|(?:hom|bua|luc|khi) nao'
ABSENT = 'vang|nghi|cup tiet|tron tiet|bo tiet|thieu mat|khong (?:di hoc|den|co mat|tham gia)'
LOW = r'(?:it|thap|thua|vang ve|kem|nho|thap hon|it hon)\b.{0,42}\bnhat|toi thieu'
HIGH = r'(?:nhieu|cao|dong|lon|day du|deu|cham|tot)\b.{0,42}\bnhat|toi da'


def comparison_target(s):
    if not has(s, 'nhat|toi thieu|toi da'):
        return
    if has(s, 'nghi toi da|duoc nghi|hoc phi|diem thi|diem so|diem trung binh'):
        return
    if not has(s, ABSENT+'|den lop|toi lop|den|tham du|tham gia|di hoc|co mat|si so|dong|thua|chuyen can|di deu'):
        return
    # "Ai nghỉ nhiều buổi nhất" asks for a person, not a date.
    if has(s, SESSION):
        return 'session_extreme'
    if has(s,'ai|(?:ban|nguoi|sinh vien|hoc sinh|thanh vien|dua) nao'):
        return 'at_risk_ranking'


def measure(s):
    absent = has(s, ABSENT) and not has(s,'vang ve')
    low = has(s, LOW)
    if has(s, 'ty le|ti le|phan tram|canh bao|cam thi|top') or not (low or has(s,HIGH)):
        return None
    return absent, low


def session_answer(query, sessions):
    if has(plain(query),'vang nhieu nhat') and has(plain(query),'dong nhat'):
        return session_answer('vắng nhiều nhất',sessions) + '\n' + session_answer('đông nhất',sessions) if sessions else None
    metric = measure(plain(query))
    if not sessions or not metric:
        return
    absent, low = metric
    key = 'absent' if absent else 'present'
    n = (min if low else max)(row[key] for row in sessions)
    winners = sorted((r for r in sessions if r[key] == n), key=lambda r:r['date'])
    dates = ', '.join('/'.join(r['date'].split('-')[::-1]) + f" ({n}/{r['total']} SV)" for r in winners)
    label = ('Vắng' if absent else 'Có mặt') + (' ít nhất' if low else ' nhiều nhất')
    return f'{label}: {dates}. Nguồn: bảng điểm danh theo buổi.'


def ranking(query,dash):
    s=plain(query)
    if not has(s,'nhat') or has(s,'top|canh bao|cam thi'):return
    ratio = has(s,'ty le vang|ti le vang|phan tram vang')
    metric = (True,has(s,'thap nhat|it nhat')) if ratio else measure(s)
    data = dash['per_student']
    if not metric or not data:return
    absent,low = metric
    def score(row):
        if ratio:return row['absent_pct']
        if not absent:return row['count']
        return row['unexcused'] + 0.5 * row['excused']
    n = (min if low else max)(map(score,data))
    winners = [r for r in data if score(r)==n]
    label = 'Tỉ lệ vắng' if ratio else ('Vắng' if absent else 'Có mặt')
    label += (' thấp nhất' if low else ' cao nhất') if ratio else (' ít nhất' if low else ' nhiều nhất')
    value = f'{n:g}%' if ratio else f'{n:g} buổi'
    lines = [f'{label} ({value}) · {len(winners)} SV']
    lines.extend(f"- {r['name']} ({r['id']})" for r in winners[:5])
    if len(winners)>5:lines.append(f'… và {len(winners)-5} SV đồng hạng.')
    if absent:lines.append('Vắng có phép tính 0,5 buổi. Không phép tính 1 buổi.')
    return '\n'.join(lines+['Nguồn: bảng điểm danh.'])

def policy(query,results):
    s=plain(query)
    docs=[d for d in results if d['doc_type']=='knowledge']
    if not docs:return 'Chưa tìm thấy quy chế phù hợp. Bạn muốn hỏi về nội dung nào?'
    d=docs[0]
    if max(d['bm25'],d['tfidf'],d.get('concept',0))<=0:return 'Chưa có căn cứ trong kho tri thức để trả lời câu này.'
    source='\n\nNguồn: '+d['title']+' · '+d['source']
    if d['id']=='builtin:cong-thuc-chuyen-can':
        if has(s,'han nop|bao lau|may ngay|thoi han|cham nhat'):return 'Quy chế hiện có chưa nêu thời hạn nộp giấy phép.'
        return ('Vắng có phép tính 0,5 buổi, không phép tính 1 buổi. '
                'Tỉ lệ vắng = (số buổi không phép + 0,5 × số buổi có phép) / tổng buổi đã học × 100%. '
                'Đến 15% vẫn đủ điều kiện. Trên 15% đến hết 20% là cảnh báo. Chỉ khi vượt 20% mới bị cấm thi.') + source
    return d['content']+source


