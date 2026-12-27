"""Run with python test_nlp_duc.py in a separate process, using a temporary database."""
import csv
from pathlib import Path
import demo_nlp_duc as demo
from nlp_examples import unaccented

# The fixture in demo.setup has headcounts 4, 3, 2, 3, 3.
SESSION = {
    ('Có mặt ít nhất','03/10/2026',2): [
        'Lần học nào có ít bạn đến nhất', 'Hôm nào có ít sinh viên đi học nhất?',
        'Ngày nào lớp mình có mặt ít nhất?', 'Vào buổi nào sĩ số thấp nhất vậy?',
        'Bữa nào có ít người tham gia nhất?', 'Tiết nào thưa nhất lớp?',
        'Ca học nào có số người đến lớp thấp nhất?', 'Bữa nào lớp vắng vẻ nhất?',
        'Ít người đến lớp nhất là buổi nào?', 'Lần nào ít người đến nhất?'],
    ('Có mặt nhiều nhất','01/10/2026',4): [
        'Ngày nào đông người đi học nhất?', 'Lần học nào có nhiều bạn đến nhất?',
        'Buổi nào sĩ số cao nhất?', 'Hôm nào lớp mình đi học đông đủ nhất?',
        'Có mặt nhiều nhất vào ngày nào?', 'Buổi học nào đông nhất vậy?'],
    ('Vắng ít nhất','01/10/2026',0): [
        'Lần học nào ít người nghỉ nhất?', 'Ngày nào có ít bạn vắng nhất?',
        'Bữa nào số bạn vắng thấp nhất?', 'Tiết nào ít sinh viên bỏ tiết nhất?'],
    ('Vắng nhiều nhất','03/10/2026',2): [
        'Lần học nào có nhiều bạn nghỉ nhất?', 'Buổi nào lớp vắng nhiều nhất?',
        'Bữa nào số người vắng cao nhất?', 'Nghỉ nhiều nhất vào ngày nào?',
        'Ngày học nào nhiều bạn không đến nhất?']
}
PERSON = {
    ('Có mặt ít nhất','90000004',2): ['Ai có ít buổi đi học nhất?', 'Bạn nào có số lần có mặt thấp nhất?', 'SV nào đến lớp ít nhất?'],
    ('Có mặt nhiều nhất','90000001',5): ['Bạn nào đi học đều nhất?', 'Ai tham dự nhiều buổi nhất?', 'Sinh viên nào có mặt nhiều lần nhất?'],
    ('Vắng ít nhất','90000001',0): ['Sinh viên nào có số buổi vắng thấp nhất?', 'Ai nghỉ ít ngày nhất?', 'Bạn nào ít bỏ tiết nhất?'],
    ('Vắng nhiều nhất','90000004',3): ['SV nào nghii nhiều nhất?', 'Ai có nhiều lần vắng nhất?', 'Bạn nào nghỉ nhiều buổi nhất?']
}


def run():
    demo.setup()
    with Path(__file__).with_name('kiem-tra-cuoi.csv').open(encoding='utf-8-sig') as f:
        cases = list(csv.DictReader(f))
    features = [demo.rag._preprocess_for_clf(r['Câu'], []) for r in cases]
    bundle = demo.rag._load_intent_clf()
    if bundle:
        predicted = bundle["pipeline"].predict(features)
        print("ML only:",sum(r["Mong đợi"] == y for r,y in zip(cases,predicted)), "/",len(cases))
    else:
        print("No compatible model. Testing rules only.")
    for row in cases:
        assert demo.rag.classify_intent(row['Câu'], [], [])[0] == row['Mong đợi'], row
    print('Regression set:', len(cases), 'passed')
    errors=[]
    history=[]
    checks=0
    for group,intent in [(SESSION,'session_extreme'),(PERSON,'at_risk_ranking')]:
        for (label,target,n),questions in group.items():
            for question in questions:
                for q in (question,unaccented(question)):
                    result=demo.ask(demo.rag,q,h=history[-6:])
                    answer=result['answer']
                    history.extend([dict(role='user',content=q),dict(role='assistant',content=answer)])
                    value=f'{n}/4 SV' if group is SESSION else f'{n} buổi'
                    checks+=1
                    if (result['nlp']['intent']!=intent or not answer.startswith(label)
                        or target not in answer or value not in answer
                        or not any(x['detail']==answer for x in result['extracted'])):
                        errors.append((q,result['nlp']['intent'],answer[:110]))
                    if checks<=2: print(q,answer)
    print('Comparison + evidence:', checks-len(errors), '/',checks)
    for error in errors[:12]:print(error)
    for q in ('Lần học nào có ít bạn đến nhất','ai co mat nhieu nhat','90000004 di hoc may buoi'):
        result=demo.ask(demo.rag,q,student=True)
        assert '🔒' in result['answer'] and '90000004' not in str(result['extracted'])+str(result['sources']),q
    assert demo.ask(demo.rag,'vang nhieu nhat')['nlp']['intent']=='clarify'
    for q,expected in [('co giay xin nghi thi tinh nhu nao','0,5'),('hạn nộp giấy xin nghỉ là bao lâu','48 giờ'),('Vắng vừa tròn 20% bị cấm thi chưa','hết 20%')]:
        assert expected in demo.ask(demo.rag,q)['answer'],q
    history=[dict(role='user',content='90000004 đi học mấy buổi?')]
    assert '03/10/2026' in demo.ask(demo.rag,'lan hoc nao co it ban den nhat',h=history)['answer']
    demo.db.upsert_session('2026-10-06','MNM-01',[{'student_id':str(i)} for i in (90000001,90000004)],1)
    answer=demo.ask(demo.rag,'Buổi nào ít người đi học nhất?')['answer']
    assert all(x in answer for x in ['03/10/2026','06/10/2026']),answer
    assert '02/10/2026' not in answer
    print('9 additional checks passed')
    if errors:raise AssertionError(len(errors))


if __name__=='__main__':
    run()
