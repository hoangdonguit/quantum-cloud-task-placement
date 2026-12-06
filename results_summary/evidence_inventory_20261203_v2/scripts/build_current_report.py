"""Build a new review DOCX from verified CSVs and the group's DOCX styles/OMML.

Never overwrites the historical report; no LibreOffice round-trip. Cover/styles,
member table and native equations are inherited. Numerical tables come from CSV.
"""
import argparse
import copy
import json
import re
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import pandas as pd
import numpy as np
from docx import Document
from docx.shared import Inches,Pt,Mm
from docx.enum.style import WD_STYLE_TYPE
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from rebuild.io import sha,atomic_json

S=ROOT/'results_summary/rebuild_20261123_mqt_v3'
R=ROOT/'results/rebuild_20261123_mqt_v3'
NS={'m':'http://schemas.openxmlformats.org/officeDocument/2006/math','w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
LABEL={'higher':'Thắng','lower':'Thua','not_rejected':'Chưa bác bỏ H₀','positive':'Dương','negative':'Âm'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--template',type=Path,default=ROOT/'docs/release_20261118/NT409_Project6.docx')
    parser.add_argument('--out',type=Path,default=ROOT/'docs/current/NT409_Project6_bao_cao_20261202.docx')
    parser.add_argument('--acknowledge-historical-statistics', action='store_true',
                        help='Explicitly reproduce the pre-correction report; not the current release')
    args=parser.parse_args()
    if not args.acknowledge_historical_statistics:
        parser.error('Historical report builder: may reproduce p=0 and 22/21/20. '
                     'Use scripts/export_current_tables.py for corrected tables and '
                     'scripts/build_report_revised_20261202.py for the current report. '
                     'Historical reproduction requires --acknowledge-historical-statistics.')
    if args.out.exists():raise ValueError('Use a new output path; existing reports are preserved')
    checked=json.loads((R/'RESULTS_CHECK.json').read_text())
    assert checked['artifact_checks_passed']
    for name,digest in checked['outputs'].items():assert sha(S/name)==digest,(name,'checker hash')
    source=Document(args.template);doc=Document(args.template)
    equations=[copy.deepcopy(x) for x in source._element.findall('.//m:oMath',NS)]
    assert len(equations)==17
    for i in [10,11]:
        for t in equations[i].findall('.//m:t',NS):
            if t.text=='200':t.text='500'
    equations[12]=OxmlElement('m:oMath');run=OxmlElement('m:r');text=OxmlElement('m:t')
    text.text='B = 27 + 324 + 551,10 + 720 = 1.622,10 triệu bước'
    run.append(text);equations[12].append(run)
    body=doc._element.body;cover=[]
    for child in body:
        value=''.join(x.text or '' for x in child.findall('.//w:t',NS))
        if value.strip() in ['Mục Lục','Mục lục']:break
        if child.tag!=qn('w:sectPr'):cover.append(copy.deepcopy(child))
    for child in list(body):
        if child.tag!=qn('w:sectPr'):body.remove(child)
    for child in cover:body.insert(len(body)-1,child)
    for p in doc.paragraphs:
        if 'Kết quả thực nghiệm ngày' in p.text:p.text='Báo cáo bộ thực nghiệm hoàn tất ngày 02 tháng 12 năm 2026'
    for section in doc.sections:
        section.page_width=Mm(210);section.page_height=Mm(297)
    normal=doc.styles['Normal'];normal.font.name='Times New Roman';normal.font.size=Pt(12)
    normal.paragraph_format.space_after=Pt(5)
    for level in [1,2,3]:
        name=f'Heading {level}'
        if name not in doc.styles:
            style=doc.styles.add_style(name,WD_STYLE_TYPE.PARAGRAPH);style.base_style=normal
            style.font.name='Times New Roman';style.font.size=Pt(16 if level==1 else 14);style.font.bold=True
            outline=OxmlElement('w:outlineLvl');outline.set(qn('w:val'),str(level-1));style.element.get_or_add_pPr().append(outline)
    if 'Table Grid' not in doc.styles:
        style=doc.styles.add_style('Table Grid',WD_STYLE_TYPE.TABLE)
        props=OxmlElement('w:tblPr');borders=OxmlElement('w:tblBorders')
        for edge in ['top','left','bottom','right','insideH','insideV']:
            border=OxmlElement('w:'+edge);border.set(qn('w:val'),'single');border.set(qn('w:sz'),'4');borders.append(border)
        props.append(borders);style.element.append(props)
    files={str(args.template.relative_to(ROOT)):sha(args.template),str((R/'RESULTS_CHECK.json').relative_to(ROOT)):sha(R/'RESULTS_CHECK.json')}
    tables=[];number=0
    def read(path):
        path=Path(path);files[str(path.relative_to(ROOT))]=sha(path);return pd.read_csv(path)
    def para(text):
        text=re.sub(r'(\d)(?=(?:task|seed|node|case|workload|trajectory|cell|contrast|triệu|phép|lần|cặp|cấu hình|mạch|qubit))',r'\1 ',text)
        text=re.sub(r'(?i)(Holm|gamma|beta|seed|task|node|case|workload|contrast|budget|mốc|step|gồm|trên|từ|chọn|chung|tổng|cả)(?=\d)',r'\1 ',text)
        for old,new in {'Statefidelity':'State fidelity','Statefidelity':'State fidelity','statefidelity':'state fidelity','testscore':'test score','rawscore':'raw score','log1p':'log1p','Maskable Proximal Policy Optimization':'Maskable Proximal Policy Optimization','10mean':'10 mean','500workload':'500 workload','5.000lần':'5.000 lần','densitymatrix':'density matrix','percase':'per case','beforeRO':'trước readout','SJF PPO':'PPO SJF','học tăng cườngsâu':'học tăng cường sâu'}.items():text=text.replace(old,new)
        for old,new in {'trainingseed':'training seed','statefidelity':'state fidelity','fakebackend':'fake backend','qubitgốc':'qubit gốc','globalargmax':'global argmax','percase':'per case','state58':'state 58','featuretask':'feature task','gatecounts':'gate counts','data/raw/checkpoint':'data/raw/checkpoint','readout so':'readout so','cả9contrast':'cả 9 contrast','testscore':'test score','modelgốc':'model gốc','mỗicase':'mỗi case','Đâylà':'Đây là','nguồncode':'nguồn code','Hashcheckpoint':'Hash checkpoint','node down':'node ngừng hoạt động'}.items():text=text.replace(old,new)
        doc.add_paragraph(text)
    def heading(text,level=1):doc.add_heading(text,level)
    def equation(i):
        p=doc.add_paragraph();p._p.append(copy.deepcopy(equations[i-1]));p.add_run(f'   ({i})')
    def fmt(value):
        if isinstance(value,(float,np.floating)):
            return (f'{value:.3g}' if value!=0 and abs(value)<1e-4 else f'{value:.5f}').replace('.',',')
        return str(value)
    def table(title,headers,rows,origin=None):
        nonlocal number
        number+=1;para(f'Bảng {number}. {title}')
        t=doc.add_table(rows=1,cols=len(headers));t.style='Table Grid'
        for c,h in zip(t.rows[0].cells,headers):c.text=str(h)
        props=OxmlElement('w:tblHeader');t.rows[0]._tr.get_or_add_trPr().append(props)
        values=[]
        for row in rows:
            rendered=[fmt(x) for x in row];values.append(rendered)
            for c,v in zip(t.add_row().cells,rendered):
                c.text=v
                for p in c.paragraphs:
                    for run in p.runs:run.font.size=Pt(9 if len(headers)>5 else 10)
        tables.append({'number':number,'title':title,'headers':list(headers),'rows':values,'origin':origin})
        if origin:para('Nguồn: '+origin+'. Giá trị trình bày được làm tròn; CSV giữ độ chính xác gốc.')
        return t
    heading('Mục lục')
    p=doc.add_paragraph();field=OxmlElement('w:fldSimple');field.set(qn('w:instr'),'TOC \\o "1-3" \\h \\z \\u');p._p.append(field)
    doc.add_page_break()
    primary=read(S/'primary/comparison.csv');main63=primary[primary.family=='main63']
    metrics=read(S/'primary/metrics_mean_sd.csv');matrix=read(S/'primary/matrix_21x15.csv').set_index('case')
    external=read(S/'external/comparison.csv');ext63=external[external.family=='external_retuned63']
    frozen=read(S/'external/comparison_frozen_external63.csv');aux=read(S/'auxiliary/comparison.csv')
    reduced_path=ROOT/'results_summary/extensions_20261201_reduced_study_v1/analysis_v1/comparisons.csv'
    reduced=read(reduced_path)
    protocol=json.loads((R/'PROTOCOL.json').read_text());selection=json.loads((R/'MODEL_SELECTION.json').read_text());lock=json.loads((R/'FINAL_LOCK.json').read_text())
    for p in [R/'PROTOCOL.json',R/'MODEL_SELECTION.json',R/'FINAL_LOCK.json']:files[str(p.relative_to(ROOT))]=sha(p)
    def metric(case,policy,key):return metrics[(metrics.case==case)&(metrics.policy==policy)&(metrics.metric==key)].iloc[0]['mean']
    heading('1. Câu hỏi nghiên cứu và kết quả nổi bật')
    para('Đồ án nghiên cứu cách lựa chọn node thực thi cho các mạch lượng tử đến theo thời gian. Nhóm so sánh heuristic và học tăng cường sâu (Deep Reinforcement Learning, DRL) trên cùng workload, thông tin hiện tại, điều kiện khả thi và hàm đánh giá. Câu hỏi chính là DRL có lợi trong điều kiện nào và phải đánh đổi điều gì về thời gian hoàn thành và chất lượng ước lượng, thay vì giả định DRL luôn vượt heuristic.')
    para('Báo cáo trình bày bộ thực nghiệm chính 21 case, ba DRL và 12 heuristic cố định; đối chứng cốt lõi là SelectedBaseline được chọn riêng cho từng case trên validation (tập chọn cấu hình) từ 68 ứng viên. Mỗi cặp case–DRL có 10 training seed; mỗi model được đánh giá trên cùng 500 workload. Trong 63 phép so với đối chứng tinh chỉnh, có 22 thắng, 21 thua và 20 trường hợp chưa bác bỏ H₀ sau Holm. Kết quả cho thấy lợi thế có điều kiện, chưa chứng minh DRL vượt trội tổng quát.')
    para('Ba DRL gồm Maskable Proximal Policy Optimization (MaskablePPO, nhãn PPO), Deep Q-Network (DQN) và DDQN3 là tổ hợp tùy biến. H₀ là giả thuyết mean chênh lệch score bằng0; chưa bác bỏH₀ không phải chứng minh tương đương.')
    table('Kết quả chính theo thuật toán sau Holm63',['Thuật toán','Thắng','Thua','Chưa bác bỏ H₀'],[[a,*[int(((main63.algorithm==a)&(main63.label==label)).sum()) for label in ['higher','lower','not_rejected']]] for a in ['PPO','DQN','DDQN3']], 'results_summary/rebuild_20261123_mqt_v3/primary/comparison.csv; family=main63')
    para('Có 19 case cùng reward log1p; riêng nhóm này ghi nhận 18 thắng, 21 thua và 18 chưa bác bỏ. Hai case legacy_clip và linear dùng mục tiêu khác, được tách khi diễn giải. Tổng số phép so không phải số case: một case có ba phép so DRL. Winner theo mean trong bảng 15 policy chỉ là mô tả, khác kết luận kiểm định với SelectedBaseline.')
    para('External MQT cung cấp phân tích chuyển phân phối riêng: 27 thắng, 13 thua và 23 chưa bác bỏ đối với baseline retuned, trong họ Holm63 khác. Nghiên cứu mở rộng rút gọn khảo sát FIFO/SJF, downtime và cooperative multi-agent trên một case, năm seed; nó bổ sung câu hỏi vận hành, không thay thế bộ chính.')
    heading('2. Minh họa hệ thống và đặc tả quyết định')
    para('Xét một task 5 qubit có thể chạy ở hai node. Node A chờ 0 s, thực thi 2 s, chất lượng tương đối f_rel=0,9; node B chờ 3 s, thực thi 1 s, f_rel=1. Với β=1 và t_max=120 s, reward tương ứng xấp xỉ 0,87615 và 0,95269. FastestNode chọn B, GreedyFlow chọn A, GreedyScore chọn B. Ví dụ này minh họa vì sao thời gian ngắn nhất không nhất thiết cho score cao nhất; đây không phải số đo thực nghiệm.')
    equation(1);equation(2)
    para('Ký hiệu a_i là arrival gốc, d_i là độ trễ dispatcher tích lũy sau retry, u_j là thời điểm node j rảnh, b_i/f_i là start/finish, e_ij là runtime mô hình, W_i là thời gian chờ và T_i là thời gian hoàn thành tính từ arrival gốc. FIFO là một server trên mỗi node, không ngắt task đang chạy.')
    para('Một action chọn một node trong tập khả thi về qubit. Mask áp dụng khi chọn action và khi bootstrap target. Nếu policy chẩn đoán chọn node thiếu qubit, simulator phạt retry, tăng dispatcher clock 1 s; tối đa năm retry rồi fallback về node lớn nhất. Carry-over dispatcher được giữ sang task kế tiếp. Agent không được biết workload tương lai. DRLQ_GreedyWait cố ý bỏ qua capacity để chẩn đoán retry; không gọi là tái hiện toàn bộ DRLQ.')
    para('Observation compact58 gồm năm feature task, mười feature cho mỗi node và ba feature horizon/dispatcher age. Base có 58 chiều; ba node có 38 và mười node có 108. Nó chứa capacity, đặc trưng lỗi tĩnh, queue, ước lượng runtime/f_rel và tiến độ episode. Estimates chính xác theo simulator, không phải dự báo hardware bất định; finite-precision/normalization và trạng thái tóm tắt chưa có chứng minh Markov đầy đủ.')
    heading('3. Dữ liệu, thuật toán và nguồn gốc mô hình')
    heading('3.1. Dữ liệu và hiệu chuẩn',2)
    para('Nguồn đầu vào là hai CSV QSimPy chứa đặc trưng MQT Bench đã transpile theo lớp ibmq7/16/27/127. Gộp hai CSV rồi chia theo nhóm (family,width), giữ thứ tự và multiplicity của các bản ghi. Nhóm không giao nhau giữa train/validation/test, nhưng bản ghi lặp không phải ứng dụng độc lập. Đặc trưng không có QASM gốc nên không chứng minh tuyệt đối độc lập identity/semantics mạch.')
    table('Phân chia dữ liệu lịch sử',['Tập','Bản ghi','Nhóm family–width'],[['Train',45236,444],['Validation',7334,72],['Historical held-out',7430,72]],'results/rebuild_20261123_mqt_v3/corpus/MANIFEST.json')
    para('Historical test đã được xem trong phát triển. Đổi workload seed hoặc tăng số workload không làm dữ liệu thành một test mù hoàn toàn mới. Các kết quả chính là phân tích hồi cứu trên nhóm held-out hiện có. External có sáu nhãn family mới, 38 mạch validation và 54 mạch confirmation; các nhóm family–width external không giao nhau. 500 workload external tái sử dụng các mạch này, không phải 500 mạch độc lập.')
    para('Calibration là snapshot tĩnh IBM Qiskit fake backends, không phải đợt đo QPU mới. Runtime dùng depth của lớp sức chứa, chưa transpile theo từng layout/node trong toàn bộ scheduler. CLOPS (Circuit Layer Operations Per Second), QV (Quantum Volume) và hệ số 19,95 truy được đến mã QSimPy tại commit a1b2b84f1c96ff1289be0ef2067a3779f656ac8f; điều đó không xác minh độc lập nguồn đo vật lý hoặc khả năng chuyển giao của các giá trị tốc độ.')
    heading('3.2. Công thức, đơn vị và mức bằng chứng',2)
    for i in range(3,10):equation(i)
    para('D_ij là độ sâu đã transpile theo lớp node, S_i là shots/task, v_j là D1CPS (lớp độ sâu một/giây mô hình) và C_j là CLOPS. Công thức depth×shots/D1CPS kế thừa mô hình DRLQ/QSimPy; hệ số 19,95 có trong upstream nhưng chưa có bằng chứng đo riêng cho mọi node/circuit. QV không đơn vị, khác số qubit; nó được lưu nhưng không quyết định trực tiếp runtime/reward hiện tại.')
    para('F là proxy tích xác suất không lỗi từ counts cổng/phép đo và lỗi median. f_rel chuẩn hóa F theo tập node khả thi của cùng task trong log space. Các đại lượng này khác state fidelity và xác suất đầu ra đúng. Reward log1p, t_max=120 s, penalty retry tăng theo κ và họ heuristic tuned là lựa chọn thiết kế của nhóm. Score episode là trung bình reward task sau khi trừ penalty; γ chỉ chiết khấu return học, không chiết khấu score test.')
    table('Truy vết công thức và giả định',['Đại lượng','Nguồn/mức bằng chứng','Nơi thực thi'],[
      ['Runtime, D1CPS','DRLQ III-B eq.2; QSimPy QNode/IBMQNode;19,95 kế thừa code, chưa xác thực vật lý','src/env.py;data/calibration.json'],
      ['Calibration median','Qiskit fake snapshot; e_2q/e_1q/readout, đơn vị chuyển đổi trong tool','tools/make_calibration.py'],
      ['Proxy F; f_rel','Mô hình no-error được thích nghi bằng gate counts/median; không gán toàn bộ chi tiết cho một paper','src/env.py:_prep;src/data.py'],
      ['Log1p/retry/score','Thiết kế nhóm, giây mô hình; không benchmark latency cloud','src/env.py:step,metrics'],
      ['Hybrid/tuned','Luật nhóm;tham số tuning chỉ trên validation','src/heuristics.py;experiments/baseline_tuning.py'],
      ['Compact58, estimate noise/drift','Phiên bản nhóm cho nghiên cứu mới; checkpoint55 không tương thích','rebuild/research_environment.py;variants.py']], 'docs/MODEL_PROVENANCE.md;results_summary/finalization_20261118/model_quantities.csv')
    heading('3.3. Chính sách và cơ chế chọn node',2)
    # Reuse mechanism text, remove numerical citation assumptions by retaining bibliography below.
    mechanism=[]
    for row in source.tables[1].rows[1:]:
        vals=[cell.text for cell in row.cells]
        vals=[re.sub(r'\s+',' ',v).strip() for v in vals]
        vals[2]=vals[2].replace('algorithms/train.py','rebuild/training.py (runtime mới); algorithms/train.py (lịch sử)')
        mechanism.append(vals)
    table('Mười hai heuristic, họ tuned và ba DRL',['Policy','Cơ chế lựa chọn','Nguồn và triển khai'],mechanism,'src/heuristics.py;algorithms/dqn.py;rebuild/training.py')
    para('Maskable Proximal Policy Optimization (MaskablePPO) được rút gọn thành PPO trong artifact. Ba DRL đều phù hợp action rời rạc chọn node: PPO là actor–critic có policy mask; DQN học Q-value bằng replay/target; DDQN3 thử tổ hợp Double, Dueling và return ba bước. DDQN3 không phải tái hiện đầy đủ Rainbow, và không quy hiệu quả riêng cho từng thành phần nếu ablation không hỗ trợ. Hòa ở argmin/argmax chọn index đầu; GreedyWait/LeastQueue có ưu tiên phụ theo code; Random và RoundRobin có RNG/trạng thái reset riêng.')
    para('GreedyScoreTuned là họ luật do nhóm xây dựng; SelectedBaseline là nhãn đối chứng chọn theo case, không phải thuật toán mới. Lưới gồm 12 fixed + 8 giá trị m × 7 giá trị λ =68 ứng viên. m={0,5;1;1,5;2;3;4;6;8}, λ={0;0,125;0,25;0,5;1;2;4}. Đối chứng được khóa trên validation, không lấy max test. Bảng 15 policy cố định không bao gồm toàn bộ 56 cấu hình tuned.')
    heading('3.4. Thông số và ý nghĩa',2)
    table('Thông số của bộ chính',['Định nghĩa/đơn vị','Base và các mức','Nguồn','Ảnh hưởng'],[
      ['Node/qubit','washington127,kolkata27,hanoi27,perth7,lagos7;3/5/10node','data/calibration.json;configs/official.json','Khả thi,queue,ước lượng chất lượng/tốc độ'],
      ['Width/qubit','Base≤27;7/16/27/50','env.max_width','Lọc mạch,không tạo ngẫu nhiên capacity node'],
      ['Task/episode','60;20/120/300/600','env.n_tasks','Horizon và tích lũy queue'],
      ['Arrival/task·s⁻¹','Poisson0,2;0,05/0,1/0,5/1','env.arrival_rate','Khoảng cách arrival và tải'],
      ['Shots/task','1024','env.shots','Nhân runtime mô hình'],
      ['Training step','1.000.000 sau pilot;trục20k/50k/300k','BUDGET_SELECTION.json','Ngân sách học,không phải số task'],
      ['Training seed','Main2000–2009;tune/pilot1000–1002','PROTOCOL.json','Biến động khởi tạo/thăm dò'],
      ['Workload seed','Val60000–60099;main90000–90499','PROTOCOL.json','Workload ghép cặp100val/500test'],
      ['External seed','Val63000–63099;eval93000–93499','External protocol','Panel transfer riêng'],
      ['β, t_max/giây','β=1;t_max=120;beta study0,5/2','env/config','Trade-off;không so rawscore khácβ'],
      ['γ','Main0,99 cho cả3;pilot/tuning0,9/0,95/0,99','MODEL_SELECTION.json','Chiết khấu học,không phải testscore'],
      ['Replay/network','50.000;MLP128×128','protocol/selectedconfig','Dung lượng nhớ và sức biểu diễn'],
      ['PPO đã chọn','lr3e−4,ent0,01;rollout400,batch200,epochs10','MODEL_SELECTION.json','Chọn trên validation'],
      ['DQN/DDQN3 đã chọn','lr1e−4,target2000,batch128;exploration40k','MODEL_SELECTION.json','Tuning khác bộ lịch sử'],
      ['F,f_rel','F∈[0,1],f_rel chuẩn hóa trong task','_prep/logspace','Proxy,không state fidelity'],
      ['m,λ','8×7 giá trị;khóa riêng mỗi case','BASELINE_SELECTION.json','Đối chứng tinh chỉnh']], 'results/rebuild_20261123_mqt_v3/PROTOCOL.json;MODEL_SELECTION.json')
    para('Một step là một quyết định môi trường; retry có thể dùng thêm step mà chưa đặt xong task. Với 10 step không retry, xử lý 10 task: episode60 chưa kết thúc. Với 100 step không retry và episode60, đi hết một episode rồi 40 task của episode sau. Shots là số lần thực thi mạch cho mỗi task; optimizer update là lần cập nhật tham số, không đồng nghĩa step. PPO cập nhật nhiều minibatch sau rollout; DQN cập nhật theo train_freq. Các con số ví dụ không phải runtime đo thực tế.')
    heading('4. Giao thức và thống kê')
    para('Luồng một case: lấy workload train → dựng state/mask → chọn node → cập nhật FIFO/retry/reward → train và ghi đường học validation → chọn budget/hyperparameter và baseline trên validation → khóa checkpoint/config/split/hash → đánh giá mọi policy trên cùng panel workload → ghép cặp theo seed → tổng hợp. External giữ agent frozen; retuned baseline chỉ chọn trên external validation. Không chọn lại gamma/model sau khi xem kết quả cuối.')
    para('Pilot27trajectory liên tục ghi mốc100k/300k/1M. Quy tắc validation chọn budget chung nhỏ nhất nằm trong0,005 so với các mức lớn hơn ở mọi thuật toán/anchor; kết quả chọn1M. Tuning324job=12ứng viên/thuật toán×3anchor×3seed; chọn một cấu hình/thuật toán bằng mean trên9cell validation, không chọn riêng theo test từngcase.')
    equation(10)
    table('Ngân sách training, không cộng trùng milestone',['Chặng','Job','Triệu step'],[['Pilot',27,27],['Tuning',324,324],['Main',630,551.1],['Auxiliary',720,720],['Tổng',1701,1622.1]],'JOB.json và PROTOCOL.json của primary/auxiliary')
    para('Main551,10triệu gồm18case ngân sách1M và ba case trục20k/50k/300k. Tổng1.622,10triệu không gộp smoke hay nghiên cứu nâng cấp rút gọn. Thời gian theo STATUS là worker wall tích lũy gồm train/validation/checkpoint/reload; không phải elapsed toàn máy hoặc CPU time thuần. Bộ lịch sử67,26triệu và14,12giờ thuộc giao thức khác, không dùng làm thời gian của bộ này.')
    equation(11);equation(12);equation(13)
    para('Mean DRL là trung bình10mean theo training seed, mỗi mean gồm500workload; không coi5.000ô là5.000quan sát độc lập. SD giữa seed khác SD workload sau khi trung bình qua seed. H₀ phát biểu mean chênh lệch theo training seed bằng0, điều kiện trên panel500workload cố định. Paired t-test dùng10mean chênh lệch, không nhầm thống kê t với thời gian T.')
    para('Khoảng tin cậy (confidence interval, CI)95% crossed bootstrap lấy lại training-seed và workload axes của chênh lệch ghép cặp,5.000lần, chưa hiệu chỉnh nhiều so sánh. p_Holm đã hiệu chỉnh theo từng họ; CI và p có phạm vi bất định khác nhau. MainHolm63, so ba heuristic gốcHolm189, external retuned/frozen63 riêng; auxiliary tách7họ. p<0,05 là bằng chứng trong phạm vi kiểm định; chưa bác bỏ H₀ không chứng minh tương đương. Ngưỡng delta thực tiễn0,005 được theo dõi, khác ngưỡng ý nghĩa thống kê.')
    heading('5. Kết quả tổng hợp')
    para('Các bảng sau gồm đủ21case×15policy. Dấu★ đánh dấu mean cao nhất trong nhóm15, không phải thắng kiểm định hoặc thắng mọi cấu hình tuned. Các cột được chia thành bốn bảng để đọc; thứ tựcase thống nhất. Case reward được giữ nhưng không gộp rawscore khác mục tiêu.')
    parts=[['Random','RoundRobin','DRLQ_GreedyWait','FastestNode'],['BestFidelity','GreedyWait','LeastQueue','GreedyFlow'],['HybridQueueSpeed','HybridFidelityQueue','HybridEfficiencyRatio','GreedyScore'],['PPO','DQN','DDQN3']]
    for index,cols in enumerate(parts,1):
        rows=[[case]+[f'{row[c]:.5f}'.replace('.',',')+(' ★' if c in row.winner_by_mean.split(';') else '') for c in cols] for case,row in matrix.iterrows()]
        table(f'Ma trận mean score — phần {index}/4',['Case']+cols,rows,'results_summary/rebuild_20261123_mqt_v3/primary/matrix_21x15.csv')
    heading('5.1. So với ba heuristic được nêu trong đề',2)
    rows=[]
    for algorithm in ['PPO','DQN','DDQN3']:
        for baseline in ['FastestNode','LeastQueue','BestFidelity']:
            sub=primary[(primary.algorithm==algorithm)&(primary.baseline==baseline)&~primary.case.isin(['reward_legacy','reward_linear'])]
            rows.append([algorithm,baseline,int((sub.delta>0).sum()),int((sub.delta<0).sum()),int((sub.delta==0).sum())])
    table('So mean trên19case log1p, không dùng pHolm63 cho phép so này',['DRL','Heuristic','Cao hơn','Thấp hơn','Tie'],rows,'primary/comparison.csv;family=original189;lọc log1p')
    para('Đây là so sánh mô tả theo mean. Kiểm định với ba heuristic gốc có họHolm189 riêng, không lấy p của SelectedBaseline gắn sang. Hai case legacy/linear được giữ trong CSV nhưng không dùng để diễn giải cùng scorelog1p. Vượt ba heuristic đơn giản chưa đủ kết luận đáp ứng đối chứng mạnh nếu chưa xét SelectedBaseline.')
    heading('5.2. So với đối chứng tinh chỉnh',2)
    para('Kết quả Holm63 ở Bảng1 cho thấy DQN/DDQN3 mỗi thuật toán thắng10case, nhưng cũng thua6case. Trong ma trận fixed15, DQN đứng đầu8case, DDQN3 đứng đầu7case và GreedyScore6case; các nhãn này khác kết luận với đối chứng được chọn từ68ứng viên. Bảng chi tiết baseline/m/λ và63contrast ở phụ lục giữ cả case thua và chưa bác bỏ.')
    heading('6. Phân tích theo câu hỏi')
    for case,title in [('base','6.1. Base: score cao hơn có đi cùng thời gian ngắn hơn?'),('tasks_t600','6.2. Episode600task: queue hay runtime chi phối?'),('rate_r0.5','6.3. Tốc độ đến0,5task/s: lợi thế cục bộ'),('interaction_overload','6.4. Giới hạn khi tải cao')]:
        heading(title,2)
        table('Score và phân rã thời gian tại '+case,['Policy','Score','T(s)','Wait(s)','Exec(s)','f_rel'],[[p]+[metric(case,p,key) for key in ['score','mean_T','mean_wait','mean_exec','mean_frel']] for p in ['SelectedBaseline','PPO','DQN','DDQN3','GreedyFlow']], 'primary/metrics_mean_sd.csv;case='+case)
        sub=main63[main63.case==case]
        para('So với đối chứng: '+'; '.join(f'{row.algorithm}: Δ={row.delta:+.5f}, p_Holm={row.p_holm:.4g}, {LABEL[row.label].lower()}' for row in sub.itertuples())+'. Đây là kết luận trên10seed×500workload; một replay trong demo không thay thế bảng thống kê.')
    para('T và score không cùng mục tiêu đơn nhất: GreedyFlow giảm thời gian task hiện tại nhưng có thể hy sinh chất lượng; DRL tối ưu reward tổng hợp. Phân rã wait/exec cho phép nhận diện nơi chênh lệch phát sinh, chưa tự chứng minh cơ chế nhân quả. Overload là ngoại lệ quan trọng: cần giữ trong báo cáo để tránh chọn riêng tình huống thuận lợi.')
    heading('6.5. Width và giới hạn sức chứa',2)
    table('Đối chiếu width7 và50',['Case','DRL','Δscore','pHolm63','Kết luận'],[[x.case,x.algorithm,x.delta,x.p_holm,LABEL[x.label]] for x in main63[main63.case.isin(['width_w07','width_w50'])].itertuples()], 'primary/comparison.csv')
    para('Widthcap thay đổi tập mạch và các node khả thi, không sinh lại sức chứa node. Vì runtime/features/calibration theo lớp được giữ nguyên, kết quả là độ nhạy của mô hình dưới giới hạn tài nguyên, không phải benchmark qubit vật lý.')
    heading('7. External và các nghiên cứu bổ sung')
    heading('7.1. Chuyển sang mạch external',2)
    table('External: baseline retuned và frozen, mỗi nhómHolm63 riêng',['Đối chứng','DRL','Thắng','Thua','Chưa bác bỏ'],[[name,a,*[int(((frame.algorithm==a)&(frame.label==label)).sum()) for label in ['higher','lower','not_rejected']]] for name,frame in [('Retuned',ext63),('Frozen',frozen)] for a in ['PPO','DQN','DDQN3']], 'external/comparison.csv;comparison_frozen_external63.csv')
    para('Agent không fine-tune trên external. Frozen giữ luật chọn từ dữ liệu primary; retuned chọn lại heuristic trên external validation, không gọi là zero-shot baseline. Sáu family external và biên dịch riêng tạo đồng thời dịch chuyển family/compilation; không tách được tác động riêng từng yếu tố. Các số này không thuộc mainHolm63.')
    heading('7.2. Ablation, gamma, beta và tốc độ',2)
    table('Kết quả auxiliary theo họ, không cộng p giữa các họ',['Họ','Số phép so','Dương','Âm','Chưa bác bỏ'],[[study,len(g),int((g.label=='higher').sum()),int((g.label=='lower').sum()),int((g.label=='not_rejected').sum())] for study,g in aux.groupby('study')], 'auxiliary/comparison.csv')
    para('Cả9component-ablation chưa bác bỏH₀; không có cơ sở quy lợi ích riêng cho Double/Dueling/n-step hoặc kết luận chúng tương đương. Bỏ queue làm giảmscore có ý nghĩa ở cả9contrast; horizon/age giảm ở2contrast, còn estimates/node_static không được bác bỏ ở các contrast tương ứng. Feature có thể dư thừa thông tin; không coi ablation là giải thích nhân quả duy nhất.')
    table('Gamma tại tasks600, đối chứng gamma0,90',['DRL','Gamma','Score','Δ','pHolm','Kết luận'],[[x.algorithm,x.variant,x.mean_score,x.delta,x.p_holm,LABEL[x.label]] for x in aux[aux.study=='gamma'].itertuples()], 'auxiliary/comparison.csv;family=gamma')
    para('Trong study mới,0,95 và0,99 đều hơn0,90 ở sáucontrast đã khóa. Main vẫn dùng0,99 chọn bằng validation; không chọn lại0,95 vì đã xem test. Kết quả này không viết đè thí nghiệm gamma ba-seed của bộ lịch sử, vốn có protocol và kết luận khác. Beta khác nhau dùng mục tiêu khác; không so rawscore giữaβ như cùng thước đo.')
    table('Speed sensitivity có retraining, so baseline cùng mức',['DRL','Multiplier','Score','Baseline','Δ','pHolm'],[[x.algorithm,x.variant,x.mean_score,x.control_score,x.delta,x.p_holm] for x in aux[aux.study=='speed_retraining'].itertuples()], 'auxiliary/comparison.csv;family=speed_retraining')
    para('Speed study mới gồm retraining10seed và500workload/cell. Nó khác pilot checkpoint-frozen hai-seed/nămvalidationworkload của bộ lịch sử. Nhân tốc độ đồng loạt chỉ khảo sát mô hình service time; không xác thực CLOPS vật lý hay robustness trước mọi lỗi tốc độ tương đối. Frozen stress và baseline retuned báo riêng trong126contrast stress.')
    para('Out-of-distribution (OOD) là đánh giá khi phân phối workload hoặc điều kiện node khác điều kiện huấn luyện. Các stress này giữ model frozen; baseline retuned chỉ chọn trên validation của điều kiện mới.')
    stress=aux[(aux.study=='stress')&(aux.variant=='rate_0.4')]
    table('OOD rate0,4: đối chứng frozen/retuned',['DRL','Đối chứng','Δ','CI95%','pHolm126','Kết luận'],[[x.algorithm,x.control,x.delta,f'[{x.ci_lo:.5f};{x.ci_hi:.5f}]',x.p_holm,LABEL[x.label]] for x in stress.itertuples()], 'auxiliary/comparison.csv;study=stress;variant=rate_0.4')
    heading('8. Nâng cấp rút gọn: queue, downtime và cooperative agents')
    para('Nghiên cứu này tách khỏi bộ chính: một case rate0,5/tasks60, nămseed4100–4104,49.152step/job và100workload ghép cặp. Môi trường sự kiện có queue thực; reward phát theo completion,γ=1,mask cóWAIT khi không node khả dụng. FIFO/SJF không ngắt; task đang chạy hoàn tất khi node down, task chờ không migration. Observation/version khác compact58, không dùng checkpoint cũ như thể tương thích.')
    para('Multi-agent dùng actor chia sẻ tham số cho node, bid nhị phân từ thông tin cục bộ, critic tập trung và arbiter cố định. Global-bid control giữ arbiter nhưng đọc thông tin toàn cục; categorical control chọn node trực tiếp. Đây là actor–critic tùy biến có phân xử tập trung, không phải MAPPO hoặc hệ hoàn toàn phi tập trung. Số tham số, action factorization và entropy dimension khác nhau nên không quy mọi chênh lệch cho sốagent.')
    table('Kết quả rút gọn theo các họ kiểm định riêng',['Phép so','Δscore','CI95%','pHolm','Kết luận'],[[x.comparison,x.delta_score,f'[{x.ci95_low:.5f};{x.ci95_high:.5f}]',x.p_Holm,LABEL.get(x.decision,'Chưa bác bỏ H₀')] for x in reduced.itertuples()], 'results_summary/extensions_20261201_reduced_study_v1/analysis_v1/comparisons.csv')
    para('PPO SJF cao hơn PPO FIFO trong phạm vi đã thử nhưng vẫn thua SelectedBaseline ởSJF. Multi-agent chưa có bằng chứng vượt hai control sauHolm2; chưa bác bỏ không có nghĩa tương đương. Downtime ở study này chỉ dùng PPOFIFO frozen, không retrain downtime. Khi train, arbiter chọn ngẫu nhiên trong tập offer/fallback; evaluation dùng quy tắc xác định như protocol. Cần đọc tỷ lệfallback và giới hạn nămseed, không suy thành hiệu quả tổng quát.')
    heading('9. Kiểm chứng mô hình bằng Aer và reference độc lập')
    aer=read(S/'engineering/aer36.csv');scope=json.loads((S/'engineering/aer_scope.json').read_text())
    agree=sum(x['proxy_best']==x['fidelity_best'] for x in scope['rankings'])
    para(f'PanelAer gồm36cấu hình: sáufamily×ba width3/5/7×hai fakebackend Perth/Lagos. Mục đích là đối chiếu proxy và mô phỏng noise cổng trên mạch nhỏ, không đưa fidelity mới vào reward. Densitymatrix chỉ mô phỏng số qubit thực tế3–7; không mô phỏng densitymatrix27/127qubit. Statefidelity tính trướcreadout so với trạng thái tham chiếu; TV đầu ra gồmreadout và sampling2048shots. Thứ hạng backend của proxy vàfidelity khớp{agree}/18cặp family–width, chỉ là kết quả mô tả.')
    table('Aer theo family: trung bình qua width/backend',['Family','Fproxy+RO','State fidelity trướcRO','TV đầu ra','Qu bit mô phỏng tối đa'],[[name,g.proxy_with_readout.mean(),g.state_fidelity_before_readout.mean(),g.TV_output_including_readout.mean(),int(g.actually_simulated_qubits.max())] for name,g in aer.groupby('family')], 'engineering/aer36.csv')
    para('Proxy gate-median và fake-noise gate-specific khác assumptions, nên không gọi chênh lệch giữa chúng là sai số đo QPU. Z-success của Bell/GHZ không đồng nhất state fidelity hoặc chứng nhận entanglement; các family khác không dùng chung một định nghĩa success đơn giản. Không hiệu chỉnh proxy theo panelnày và không thay reward scheduler sau khi xem kết quả.')
    parity_path=ROOT/'results/rebuild_20261123_diagnostics_v1/qsimpy_comparison.json'
    parity=json.loads(parity_path.read_text());assert parity['actually_executed_both'] and parity['fixtures']==3
    files[str(parity_path.relative_to(ROOT))]=sha(parity_path)
    para('Đã thực sự chạy QCloudSim và QSimPy tại commit a1b2b84f1c96ff1289be0ef2067a3779f656ac8f trên ba fixture, tổng chín task, cùng arrival/service time/assignment không retry. Start/finish/wait/exec khớp trong tolerance1e−12. Phạm vi này không bao phủ broker/retry/arrival generator/reward khác nhau và không chứng minh hai hệ thống tương đương hoàn toàn.')
    para('Simulator có test tính tay/reference độc lập về FIFO, carry-over retry, runtime/mask/reward và n-step tail/target. Đối chiếu QSimPy chỉ có giá trị trong phần assumptions giao nhau; không tuyên bố hai hệ thống tương đương end-to-end. Hash checkpoint xác minh byte khác việc load/inference: worker có reload-validation; checker tổng xác minh provenance/matrix/delta/Holm/curve, không replay toàn bộ hàng triệu episode.')
    heading('10. Giới hạn và kết luận')
    para('Giới hạn chính gồm dữ liệu lịch sử đã xem; đặc trưng lặp và không có QASMgốc; calibration tĩnh và lớp compilation; estimates chính xác theo simulator; chưa chứng minh Markov đầy đủ; runtime/CLOPS chưa xác thực độc lập trên phần cứng; external ítmạch có tái sử dụng; và nghiên cứu rút gọn chỉ mộtcase/nămseed. Frozen-checkpoint sensitivity, retraining và fake-noise validation là các phạm vi khác nhau, không thay thế nhau.')
    para('Kết luận phù hợp là DRL có lợi ở một số điều kiện, đặc biệt cáccase tải và horizon nhất định, song heuristic tinh chỉnh vẫn mạnh và thắng nhiều case. Thành phầnDDQN3 chưa được tách lợi ích thống kê rõ; cooperative design rút gọn chưa thể hiện lợi thế. Các kết quả âm được giữ để chỉ ra giới hạn áp dụng. Bộ bàn giao tập trung vào so sánh công bằng, khả năng truy nguồn và tái lập; không đòi DRL thắng mọicase hoặc chạyQPU thật mới hoàn thành phạmvi mô phỏng.')
    heading('Tài liệu tham khảo')
    references=[p.text for p in source.paragraphs if re.match(r'^\[\d+\]',p.text.strip())]
    for text in references:para(text)
    if not references:para('Nguồn sơ cấp và đường dẫn chi tiết: docs/MODEL_PROVENANCE.md; DRLQ arXiv:2407.02748; QSimPy arXiv:2405.01021; MQT Bench Quantum7,1062(2023); SB3/sb3-contrib và các paper DQN/Double/Dueling/PPO trong source report.')
    doc.add_page_break();heading('Phụ lục A. Đối chứng và kết quả chi tiết')
    rows=[]
    for case in matrix.index:
        selected=lock['baselines'][case]['selected'];score=float(main63[main63.case==case].baseline_score.iloc[0])
        rows.append([case,selected['name'],selected.get('m','—'),selected.get('lambda','—'),score])
    table('Baseline chọn theo case trên validation',['Case','Ứng viên','m','λ','Mean testscore'],rows,'primary FINAL_LOCK.json;primary/comparison.csv')
    table('Đầy đủ63phép so chính',['Case','DRL','MeanDRL','Δ','CI95%','pHolm63','Kết luận'],[[x.case,x.algorithm,x.mean_score,x.delta,f'[{x.ci_lo:.5f};{x.ci_hi:.5f}]',f'{x.p_holm:.4g}',LABEL[x.label]] for x in main63.itertuples()], 'primary/comparison.csv;family=main63')
    score_rows=metrics[(metrics.metric=='score')&metrics.policy.isin(['PPO','DQN','DDQN3'])]
    table('Độ phân tán score',['Case','DRL','Mean','SD trainingseed','SD workload-mean'],[[x.case,x.policy,x.mean,x.sd_training_seed,x.sd_workload_of_seed_mean] for x in score_rows.itertuples()], 'primary/metrics_mean_sd.csv;metric=score')
    heading('Phụ lục B. Learning curves và mục tiêu học')
    doc.add_picture(str(S/'curves/validation.png'),width=Inches(6.2))
    para('Đườngvalidation làmean±SD giữa10trainingseed theo mốcstep,không phảiCI. Trụcsteps20k/50k/300k là các case riêng; cáccase khác cóbudget1M. Train-recent curves vàraw630job có trongrepo,không chọncheckpointtheofinalscore.')
    for i in [14,15,16,17]:equation(i)
    para('DQN dùng maskedtarget,DDQN3 dùng onlineargmax/targetevaluation vàn-step terminal-tail;Dueling trừmeanadvantage theo implementation;PPO dùng clippedpolicy objective. Implementation cụ thể và normalization là phần thích nghi nhóm,không quy toàn bộ cho một paper. Nâng cấp cooperative cólearnerkhác;không dùng các phương trình này để gọi nó làMAPPO.')
    heading('Phụ lục C. Yêu cầu đề, tái lập và bản đồ bằng chứng')
    table('Đối chiếu phạm vi Project6',['Yêu cầu','Triển khai/kiểm chứng','Giới hạn kết luận'],[
      ['State/action/reward/rescheduling','Compact58,FIFO,retry/mask;unit/reference vàreload','Không chứng minhMarkovđầyđủ/hardware'],
      ['Heuristic mạnh đã tuning','12fixed+56tuned;validationselectedpercase','Không lấymaxtest'],
      ['Nhiều seed/learningcurve','10seed/case;630curve coverage','Không đảm bảo hội tụ tối ưu'],
      ['Held-out/dispersion','Grouped split;500paired workload;SD/CI/Holm','Test lịch sử đãxem'],
      ['Agent học gì/OOD','Feature/component ablation;21stress;external frozen/retuned','Không giải thích nhân quả hoàn chỉnh'],
      ['Stack đề xuất/thay thế','QCloudSim riêng/Gymnasium,SB3/PyTorch thay RayRLlib;QSimPy reference','QCloudSim không phải upstreamQSimPy;CSV curves thay dashboardTensorBoard,không claim tái hiện toàn bộ stack'],
      ['Mở rộng theo góp ý','Queue/downtime/cooperative rútgọn','Thăm dò mộtcase/nămseed']], 'Đề NT409 Project6;code/config/artifact nêu trong các mục')
    para('Luồng tài liệu hiện hành: docs/current/README.md;demo docs/current/demo/index.html;CSV gốc tại results_summary/rebuild_20261123_mqt_v3 và extensionanalysis_v1. Mã tái tạo bảng/báo cáo: scripts/build_current_report.py;demo: scripts/build_current_demo.py. Raw/weights giữ đúng đường dẫn dướiresults và được phân phối kèm manifest; clone source không tự cung cấpmodel. Bản lịch sử nằm ởdocs/release_20261118,không dùng như đối chứnghead-to-head do protocol khác.')
    para('Thứ tự tái lập: tạo môi trường đúngrequirements;khôi phụcdata/raw/checkpoint theo manifest;kiểmhash/lock;dựngbảngtừraw;chạyreplayđốichiếuCSV;rồi dựngDOCX. Không sửa fingerprintmetadata cũ hoặc ghéprawkhácversion. Chi tiếtpath/hash/nhật ký được giữ trongrepo vàmanifest,không đưa lịch sửdebug hay điều phối nội bộ vào phần kết quả.')
    settings=doc.settings.element
    update=OxmlElement('w:updateFields');update.set(qn('w:val'),'true');settings.append(update)
    args.out.parent.mkdir(parents=True,exist_ok=True);doc.save(args.out)
    # Preserve source math1-10,14-17 exactly; update sample sizes/budget only.
    saved=Document(args.out);actual=saved._element.findall('.//m:oMath',NS)
    assert len(actual)==17
    assert all(abs(section.page_width-Mm(210))<Mm(.1) and abs(section.page_height-Mm(297))<Mm(.1) for section in saved.sections)
    atomic_json(args.out.with_name('REPORT_MANIFEST.json'),{'report':args.out.name,'sha256':sha(args.out),
        'template_sha256':sha(args.template),'script_sha256':sha(Path(__file__)),'inputs':files,'tables':tables,
        'native_equations':17,'math_changes':'Equations11/12:200→500;13:budgetnew;otherscopiednative',
        'scope':'Completed main/aux/external and reducedstudy;expanded120training-onlyresults excluded',
        'render_status':'Not rendered; user updates TOC/PAGE/references and exportsPDF'})
    print('Built',args.out,'tables',len(saved.tables),'equations',len(actual),'references',len(references))


if __name__=='__main__':main()
