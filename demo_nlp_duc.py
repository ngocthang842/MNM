from pathlib import Path
import os,sys,csv,pickle,json,tempfile
root=Path(__file__).resolve().parent
tmp=tempfile.TemporaryDirectory()
os.environ['DIEMDANH_DATA_DIR']=tmp.name
import rag,db,duc_nlp
from nlp_examples import augment
from sklearn.pipeline import Pipeline,FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
import sklearn
extras={
'at_risk_ranking':'ai hay trốn tiết nhất lớp|bạn nào có ít lần đi học nhất|người nghỉ nhiều nhất là ai|xếp hạng theo số buổi vắng|ai thường xuyên bỏ học|sinh viên có mặt nhiều nhất',
'session_extreme':'hôm nào ít người đến lớp nhất|buổi học nào đông nhất|ngày nào lớp thiếu nhiều bạn nhất|hôm nào sĩ số giảm mạnh nhất|buổi nào thưa nhất|ngày nào có đông sinh viên đi học nhất',
'knowledge_qa':'vắng có phép quy ra mấy buổi|cách tính ngày nghỉ có giấy phép|xin nghỉ có phép bị trừ mấy buổi|nghỉ có phép được tính bao nhiêu|cách quy đổi vắng không phép|nghỉ phép bằng bao nhiêu ngày vắng'}
def train():
    file=root/'data'/'intent_dataset.csv'
    data=[(r['cau_hoi'],r['nhan']) for r in csv.DictReader(file.open(encoding='utf-8-sig'))]
    for m,name in [(rag,'intent_clf')]:
        if m is rag:data.extend((q,y) for y,v in extras.items() for q in v.split('|'))
        added = augment(data, rag._preprocess_for_clf)
        print('Added pairs:', len(added)//2)
        data.extend(added)
        pipe=Pipeline([('features',FeatureUnion([('word',TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True)),('char',TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),min_df=2,sublinear_tf=True))])),('clf',LogisticRegression(C=4,max_iter=1200,class_weight='balanced'))])
        with threadpool_limits(limits=1):pipe.fit([rag._preprocess_for_clf(q,[]) for q,y in data],[y for q,y in data])
        (root/'models').mkdir(exist_ok=True)
        (root/'models'/(name+'.pkl')).write_bytes(pickle.dumps({'pipeline':pipe,'version':sklearn.__version__}))
        print(name,len(data))
    return {duc_nlp.plain(q) for q,y in data}
def setup():

    db.init_db()
    for i,name in enumerate(['Nguyễn Minh An','Trần Anh Bình','Lê Thanh Mai','Phạm Hải Nam']):
        db.add_student(str(90000001+i),name)
    for n,ids in enumerate([[1,2,3,4],[1,2,3],[1,2],[1,3,4],[1,2,3]],1):
        db.upsert_session(f'2026-10-0{n}','MNM-01',[{'student_id':str(90000000+k)} for k in ids],1)
    db.add_knowledge_doc('MNM-01','Thời hạn nộp đơn (dữ liệu minh họa)','Thời hạn nộp giấy xin nghỉ là 48 giờ sau buổi học. Áp dụng cho lớp mô phỏng.',1)
def ask(m,q,student=False,h=None):
    return m.answer_question(q,'MNM-01','Lớp mô phỏng',{'role':'student' if student else 'teacher','user_id':'90000001' if student else 'demo'},history=h,mode='local')
if __name__=='__main__':
    if '--train' in sys.argv:
        train()
    setup()
    cases = [
        ('ai di hoc it nhat','90000004',False),
        ('ai vang it nhat','90000001',False),
        ('buoi nao vang nhieu nhat','03/10',False),
        ('co giay xin nghi thi tinh nhu nao','0,5',False),
        ('Hạn nộp giấy xin nghỉ là bao lâu','48 giờ',False),
        ('vang 20% co bi cam thi ko','hết 20%',False),
        ('Đúng 15% có bị cảnh báo không','Đến 15%',False),
        ('vang nhieu nhat','Bạn muốn',False),
        ('ai nghi nhieu nhat','🔒',True),
        ('90000004 vang may buoi','🔒',True),
        ('sv nao nghii nhieu nhat','90000004',False)]
    for q,expected,student in cases:
        result=ask(rag,q,student)
        assert expected in result['answer'], q
        if student:
            assert 'Phạm Hải Nam' not in str(result['sources'])+str(result['extracted']),q
    print('11/11 Local scenarios passed')
    if '--chat' in sys.argv:
        history=[]
        while True:
            q=input('Question (Enter to exit)> ').strip()
            if not q:break
            answer=ask(rag,q,h=history)['answer']
            print(answer)
            history.extend([dict(role='user',content=q),dict(role='assistant',content=answer)])
