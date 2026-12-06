"""Academic review DOCX from independently audited raw-derived statistics.

Both input DOCX files are read-only. Text, tables and captions use TNR13; native
OMML is inherited. Final render/TOC updating is performed by a separate UNO tool.
"""
from pathlib import Path
import argparse
import copy,json,math,re,subprocess,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager,ticker
from docx import Document
from docx.shared import Mm,Pt,Inches
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.section import WD_SECTION,WD_ORIENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from rebuild.io import sha,atomic_json

A=ROOT/'results_summary/report_review_20261202';S=ROOT/'results_summary/rebuild_20261123_mqt_v3';R=ROOT/'results/rebuild_20261123_mqt_v3'
OLD=ROOT/'docs/release_20261118/NT409_Project6.docx';NEW=ROOT/'docs/current/NT409_Project6_bao_cao_20261202.docx'
OUT=ROOT/'docs/current/NT409_Project6_bao_cao_chinh_ly_20261202.docx'
NS={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main','m':'http://schemas.openxmlformats.org/officeDocument/2006/math'}
DISPLAY={'base':'Base','width_w07':'W7','width_w16':'W16','width_w50':'W50','nodes_n3':'N3','nodes_n10':'N10','tasks_t20':'T20','tasks_t120':'T120','tasks_t300':'T300','tasks_t600':'T600','rate_r0.05':'R0,05','rate_r0.1':'R0,1','rate_r0.5':'R0,5','rate_r1.0':'R1','steps_s20k':'S20k','steps_s50k':'S50k','steps_s300k':'S300k','interaction_wide_busy':'WB','interaction_overload':'OL','reward_legacy':'Clip','reward_linear':'Linear'}
L={'higher':'Cao hơn','lower':'Thấp hơn','not_rejected':'Chưa bác bỏ','not_testable':'Không kiểm định'}
INPUTS={};TABLES=[];EQUATIONS=[]


def read(path):
    INPUTS[str(path.relative_to(ROOT))]=sha(path);return pd.read_csv(path,float_precision='round_trip')
def txt(value):return str(value).replace('—','-').replace('–','-')
def num(value,dec=5):
    if pd.isna(value):return '-'
    if isinstance(value,(int,np.integer)):return str(value)
    x=float(value)
    if x and abs(x)<1e-4:return f'{x:.3g}'.replace('.',',')
    return f'{x:.{dec}f}'.replace('.',',')
def pvalue(row):return 'Không áp dụng' if row.get('test_status','regular')!='regular' else num(row['p_holm'])


def curves():
    raw=[]
    for f in (R/'jobs/main').rglob('curve.csv'):
        job=json.loads(f.with_name('JOB.json').read_text());d=pd.read_csv(f);d['case']=job['case'];d['algorithm']=job['algorithm'];raw.append(d)
    values=pd.concat(raw).groupby(['case','algorithm','steps']).val_score.agg(['mean','std']).reset_index()
    original=read(S/'curves/curve_mean_sd.csv');merged=values.merge(original,on=['case','algorithm','steps'],validate='one_to_one')
    assert np.allclose(merged['mean'],merged.validation_mean,atol=1e-12,rtol=0)
    assert np.allclose(merged['std'],merged.validation_sd_seed,atol=1e-12,rtol=0)
    path=subprocess.check_output(['fc-match','-f','%{file}','Times New Roman'],text=True);font_manager.fontManager.addfont(path)
    plt.rcParams.update({'font.family':'Times New Roman','font.size':13,'axes.titlesize':13,'axes.labelsize':13,'xtick.labelsize':13,'ytick.labelsize':13,'legend.fontsize':13})
    groups=[('width',['base','width_w07','width_w16','width_w50']),('nodes',['nodes_n3','nodes_n10']),('tasks',['tasks_t20','tasks_t120','tasks_t300','tasks_t600']),('rate',['rate_r0.05','rate_r0.1','rate_r0.5','rate_r1.0']),('budget',['steps_s20k','steps_s50k','steps_s300k']),('interaction',['interaction_wide_busy','interaction_overload']),('reward',['reward_legacy','reward_linear'])]
    out=A/'figures';out.mkdir(exist_ok=True)
    for name,cases in groups:
        rows=math.ceil(len(cases)/2);figure,axes=plt.subplots(rows,2,figsize=(6.6,3.55*rows),squeeze=False)
        handles=[]
        for axis,case in zip(axes.flat,cases):
            for algorithm in ['PPO','DQN','DDQN3']:
                d=values[(values.case==case)&(values.algorithm==algorithm)]
                x=d.steps.to_numpy()/1000;y=d['mean'].to_numpy();sd=d['std'].to_numpy()
                handle,=axis.plot(x,y,label=algorithm);axis.fill_between(x,y-sd,y+sd,alpha=.18)
                if len(handles)<3:handles.append(handle)
            axis.set_title(DISPLAY[case]);axis.set_xlabel('Bước môi trường (nghìn)');axis.set_ylabel('Điểm thẩm định');axis.grid(alpha=.25)
            axis.xaxis.set_major_locator(ticker.MaxNLocator(3));axis.yaxis.set_major_locator(ticker.MaxNLocator(4))
        for axis in axes.flat[len(cases):]:axis.set_visible(False)
        figure.legend(handles,['PPO','DQN','DDQN3'],loc='upper center',ncol=3,frameon=False)
        figure.tight_layout(rect=(0,0,1,.94),h_pad=1.)
        figure.savefig(out/f'validation_{name}.png',dpi=160);plt.close(figure)
    return groups


DISPLAY_TEXT = {'Case': 'Kịch bản',
 'Case/DRL': 'Kịch bản/DRL',
 'Policy': 'Chính sách',
 'Reference': 'Đối chứng',
 'Treatment': 'Biến thể',
 'Mode': 'Chế độ',
 'Mode/budget': 'Chế độ/ngân sách',
 'Mean': 'TB',
 'Mean score': 'Điểm TB',
 'Score': 'Điểm',
 'Δscore': 'Δ điểm',
 'Δ score': 'Δ điểm',
 'Fallback/task': 'Dự phòng/tác vụ',
 'Tie': 'Bằng nhau',
 'Score J': 'Điểm J',
 '(8), gồm penalty': 'Theo (8), gồm hình phạt',
 'Task → episode → seed/panel': 'Tác vụ → phiên → seed/bộ đánh giá',
 'Completion T': 'Hoàn thành T',
 'Finish - arrival gốc': 'Kết thúc - đến gốc',
 'Task; mean trong episode': 'Tác vụ, TB mỗi phiên',
 'Wait W': 'Thời gian chờ W',
 'Start - arrival gốc': 'Bắt đầu - đến gốc',
 'Runtime e': 'Thực thi e',
 'Depth × shots / D1CPS': 'Độ sâu × shots / D1CPS',
 'Task/node': 'Tác vụ/nút',
 'Task; mean episode': 'Tác vụ, TB mỗi phiên',
 'F / max feasible F': 'F / F lớn nhất khả thi',
 'Percentile task trong một workload': 'Phân vị tác vụ trong một workload',
 'Sau đó mean qua workload': 'Sau đó lấy TB qua workload',
 'SD của mean theo seed': 'SD của TB theo seed',
 'Cùng metric': 'Cùng đơn vị chỉ số',
 '10 seed của panel': '10 seed của bộ đánh giá',
 'SD của workload-mean qua seed': 'SD của các TB workload sau lấy TB qua seed',
 'Retry': 'Thử lại',
 'Số lần bị phạt vì infeasible': 'Số lần phạt do không khả thi',
 'Episode': 'Phiên',
 'Bid fallback': 'Dự phòng tín hiệu',
 'Không có offer, dùng arbiter dự phòng': 'Không có tín hiệu, dùng phân xử dự phòng',
 'Tỷ lệ/task': 'Tỷ lệ/tác vụ',
 'Chỉ cooperative': 'Chỉ hệ phối hợp',
 'State fidelity': 'Độ trung thực trạng thái',
 'Chỉ panel Aer mới': 'Chỉ bộ Aer mới',
 'Chỉ panel Aer cũ': 'Chỉ bộ Aer cũ',
 'TV (Total variation)': 'TV (biến phân toàn phần)',
 'rebuild_mqt_aer_probe.py': 'Bộ kiểm Aer mới',
 'repair_quantum.py': 'Bộ kiểm Aer cũ',
 'Ngẫu nhiên đều trên node khả thi': 'Chọn đều trong các nút khả thi',
 'RNG reset theo workload': 'Khởi tạo lại ngẫu nhiên theo workload',
 'Luân phiên node, bỏ qua node infeasible': 'Luân phiên nút, bỏ nút thiếu sức chứa',
 'Wait nhỏ nhất, không xét capacity': 'Chờ ít nhất, bỏ qua sức chứa',
 'Đối chứng chẩn đoán retry': 'Khảo sát thử lại',
 'Runtime e nhỏ nhất': 'Thời gian thực thi e nhỏ nhất',
 'Mask; hòa theo index': 'Lọc khả thi, hòa theo chỉ số',
 'Ưu tiên wait rồi runtime': 'Ưu tiên thời gian chờ, rồi thực thi',
 'Lexicographic tie-break': 'So thứ tự từ điển',
 'Ưu tiên queue count, wait, runtime': 'Ưu tiên số tác vụ chờ, thời gian chờ, rồi thực thi',
 'Wait + execution nhỏ nhất': 'Tổng thời gian chờ và thực thi nhỏ nhất',
 'Không phải score tổng hợp': 'Không tối ưu trực tiếp điểm J',
 'D1CPS / (queue + 1) lớn nhất': 'D1CPS / (q + 1) lớn nhất',
 'Luật nhóm': 'Luật do nhóm thiết kế',
 'Lọc F ≥ 0,9 mean feasible F rồi min wait': 'Lọc F ≥ 0,9 trung bình F khả thi, rồi chọn chờ ít nhất',
 'Luật nhóm, log-space': 'Luật nhóm, tính trong miền logarit',
 'log F - log(wait + exec + 10⁻⁹) lớn nhất': 'log F - log(wait + exec + 10⁻⁹) lớn nhất',
 'Greedy theo reward': 'Tham lam theo phần thưởng',
 'Theo (9), tune m và λ': 'Theo (9), tinh chỉnh m và λ',
 'Họ luật nhóm, không là nhãn SelectedBaseline': 'Họ luật nhóm, khác nhãn SelectedBaseline',
 'Observation': 'Quan sát',
 'Network/replay': 'Mạng/bộ nhớ',
 'M là số node; checkpoint 55 chiều không dùng lại': 'M là số nút, không dùng lại checkpoint 55 chiều',
 'MLP 128×128; replay 50.000': 'MLP 128×128, bộ nhớ 50.000 mẫu',
 'Kiến trúc học, không đổi simulator': 'Kiến trúc học, không đổi simulator',
 'Rollout 400; batch 200; 10 epoch': 'Thu 400 bước, lô 200 mẫu, 10 lượt học trên lô',
 'Exploration': 'Khám phá',
 'Giảm ε trong 40.000 step': 'Giảm ε trong 40.000 bước',
 'Step môi trường, không tỷ lệ theo budget': 'Theo bước môi trường, không tỷ lệ ngân sách',
 'Budget': 'Ngân sách',
 '1 triệu step/cell, trừ trục step riêng': '1 triệu bước/lần chạy, trừ trục ngân sách riêng',
 'Chọn bằng pilot validation': 'Chọn bằng khảo sát thẩm định',
 'Base workload': 'Bộ tác vụ Base',
 '60 task; Poisson 0,2 task/s; 1.024 shots': '60 tác vụ, Poisson 0,2 tác vụ/s, 1.024 shots',
 'Training/workload seed': 'Seed huấn luyện/đánh giá',
 'Train 2000-2009; eval 90000-90499': 'Huấn luyện 2000-2009, đánh giá 90000-90499',
 '10 × 500 trong mỗi case': '10 × 500 trong mỗi kịch bản',
 'Hai nghiên cứu thay β/hàm reward tách riêng': 'Đổi β và đổi hàm phần thưởng là nghiên cứu riêng',
 'Retuned': 'Tinh chỉnh lại',
 'Frozen': 'Giữ nguyên',
 'Components': 'Tách thành phần',
 'Features': 'Nhóm đặc trưng',
 'Estimate noise': 'Nhiễu ước lượng',
 'Speed': 'Tốc độ',
 'Stress': 'Biến động môi trường',
 'DDQN3 đủ thành phần, cùng case/seed': 'DDQN3 đầy đủ, cùng kịch bản/seed',
 'Bỏ một nhóm feature của từng DRL': 'Bỏ một nhóm đặc trưng của từng DRL',
 'Agent đủ feature, cùng case/seed': 'Tác nhân đủ đặc trưng, cùng kịch bản/seed',
 'Retrain 1M': 'Huấn luyện lại 1M',
 'Train lại 1M': 'Huấn luyện 1M',
 'Baseline retuned cùng β': 'Đối chứng tinh chỉnh lại, cùng β',
 'Baseline nhận cùng estimate nhiễu': 'Đối chứng nhận cùng ước lượng nhiễu',
 'Baseline retuned cùng tốc độ': 'Đối chứng tinh chỉnh lại, cùng tốc độ',
 'Agent Base frozen ở 21 shift': 'Giữ mô hình Base ở 21 điều kiện biến động',
 'Baseline frozen/retuned từng shift': 'Đối chứng giữ nguyên/tinh chỉnh lại theo điều kiện',
 'Không retrain agent': 'Không học lại tác nhân',
 'BL retuned': 'BL chỉnh lại',
 'BL frozen': 'BL giữ nguyên',
 'Agent đầy đủ, cùng seed': 'Đầy đủ, cùng seed',
 'Cùng agent, γ = 0,90': 'Cùng DRL, γ = 0,90',
 'Actor quan sát': 'Thông tin chính sách',
 'Action/phân xử': 'Hành động/phân xử',
 'Critic/reward': 'Giá trị/phần thưởng',
 'Local bids': 'Tín hiệu cục bộ',
 'Global bids': 'Tín hiệu toàn cục',
 'Categorical': 'Chọn nút trực tiếp',
 '4 feature chung và feature node mình': '4 đặc trưng chung và đặc trưng nút mình',
 'Mỗi node một Bernoulli offer; actor chia sẻ tham số': 'Mỗi nút một tín hiệu Bernoulli, dùng chung tham số '
                                                        'mạng',
 'Critic tập trung; reward completion chung': 'Mạng giá trị tập trung, phần thưởng hoàn thành chung',
 'Toàn bộ observation': 'Toàn bộ véc-tơ quan sát',
 'Cùng bid và arbiter với local bids': 'Cùng tín hiệu và bộ phân xử như local_bids',
 'Cùng critic, optimizer/budget': 'Cùng mạng giá trị, bộ tối ưu và ngân sách',
 'Chọn node trực tiếp': 'Chọn trực tiếp một nút',
 'Node-ID đầu': 'Nút chỉ số nhỏ nhất',
 '100k, trục20/50/300k': '100k, trục 20/50/300k',
 '100.000 step, trục20/50/300k': '100.000 bước, trục 20k/50k/300k',
 '100.000 step, trục riêng 20k/50k/300k': '100.000 bước, trục riêng 20k/50k/300k',
 '1M sau pilot, giữ trục riêng': '1M bước sau khảo sát, giữ trục riêng',
 'Tuning DRL': 'Tinh chỉnh DRL',
 'Baseline grid': 'Tập đối chứng',
 'Panel đánh giá': 'Bộ đánh giá',
 'Hyperparameter': 'Siêu tham số',
 'SD workload-mean': 'SD trung bình workload',
 'Mean test score': 'Điểm đánh giá TB',
 'PPO frozen downtime - đối chứng retuned': 'PPO giữ nguyên khi gián đoạn - đối chứng chỉnh lại',
 'PPO frozen downtime - đối chứng frozen': 'PPO giữ nguyên khi gián đoạn - đối chứng giữ nguyên',
 'Local - global bids': 'local_bids - global_bids',
 'Local bids - categorical': 'local_bids - categorical',
 'Node': 'Nút',
 'Panel': 'Bộ kiểm',
 'ISA và qubit thực mô phỏng đều là 7; không phải chạy scheduler noisy/noiseless': 'ISA và qubit thực mô '
                                                                                   'phỏng đều 7, không đánh '
                                                                                   'giá bộ điều phối '
                                                                                   'có/không nhiễu',
 'Không đo state fidelity; n = 2 chain/star trùng mạch': 'Không đo độ trung thực trạng thái, chain/star '
                                                         'trùng ở n = 2',
 'State fidelity trước readout; TV gồm readout và lấy mẫu;proxy gate/RO': 'Độ trung thực trước đọc, TV gồm '
                                                                          'lỗi đọc/lấy mẫu, F có/không lỗi '
                                                                          'đọc',
 'Z-success,Wilson CI;proxy layout/median': 'Z-success, CI Wilson, F theo ánh xạ/trung vị'}

def display_text(value):
    value=str(value)
    return DISPLAY_TEXT.get(value,value).replace('Các metric được sử dụng','Các chỉ số được sử dụng')


def main():
    global OUT
    default_output=OUT
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=default_output)
    parser.add_argument('--manifest-out',type=Path)
    args=parser.parse_args()
    OUT=args.out.resolve()
    manifest_path=args.manifest_out or (A/'REPORT_BUILD.json' if OUT==default_output else OUT.with_suffix('.build.json'))
    OUT.parent.mkdir(parents=True,exist_ok=True)
    report_name=str(OUT.relative_to(ROOT)) if OUT.is_relative_to(ROOT) else str(OUT)
    if OUT.exists():raise ValueError('Output exists; keep edited drafts and choose a new version')
    audit=json.loads((A/'RAW_AUDIT.json').read_text());assert audit['corrections']
    primary=read(A/'recomputed/primary/comparison.csv');main=primary[primary.family=='main63'];metrics=read(A/'recomputed/primary/metrics_mean_sd.csv')
    matrix=read(A/'recomputed/primary/matrix_21x15.csv').set_index('case');ext=read(A/'recomputed/external/comparison.csv');ext=ext[ext.family=='external_retuned63'];frozen=read(A/'recomputed/external/comparison_frozen_external63.csv')
    aux=read(A/'recomputed/auxiliary/comparison.csv');small=read(ROOT/'results_summary/extensions_20261201_reduced_study_v1/analysis_v1/comparisons.csv')
    smallmetrics=read(ROOT/'results_summary/extensions_20261201_reduced_study_v1/analysis_v1/policy_metrics.csv')
    olddoc=Document(OLD);newdoc=Document(NEW);doc=Document(NEW)
    INPUTS[str(OLD.relative_to(ROOT))]=sha(OLD);INPUTS[str(NEW.relative_to(ROOT))]=sha(NEW)
    INPUTS[str((A/'RAW_AUDIT.json').relative_to(ROOT))]=sha(A/'RAW_AUDIT.json')
    maths=[copy.deepcopy(x) for x in newdoc._element.findall('.//m:oMath',NS)];assert len(maths)==17
    cover=[]
    for item in doc._element.body:
        value=''.join(x.text or '' for x in item.findall('.//w:t',NS))
        if value.strip().lower()=='mục lục':break
        if item.tag!=qn('w:sectPr'):cover.append(copy.deepcopy(item))
    for item in list(doc._element.body):
        if item.tag!=qn('w:sectPr'):doc._element.body.remove(item)
    for item in cover:doc._element.body.insert(len(doc._element.body)-1,item)
    normal=doc.styles['Normal'];normal.font.name='Times New Roman';normal.font.size=Pt(13)
    normal.paragraph_format.alignment=WD_ALIGN_PARAGRAPH.JUSTIFY;normal.paragraph_format.first_line_indent=Mm(6)
    normal.paragraph_format.keep_with_next=False;normal.paragraph_format.line_spacing=1.15;normal.paragraph_format.space_before=Pt(0);normal.paragraph_format.space_after=Pt(6)
    for name in ['Heading 1','Heading 2','Heading 3','TOC 1','TOC 2','TOC 3']:
        style=doc.styles[name] if name in doc.styles else doc.styles.add_style(name,WD_STYLE_TYPE.PARAGRAPH)
        style.font.name='Times New Roman';style.font.size=Pt(13);style.font.bold=name.startswith('Heading')
        style.paragraph_format.first_line_indent=Mm(0);style.paragraph_format.line_spacing=1.15
        style.paragraph_format.space_before=Pt(12 if name.startswith('Heading') else 0);style.paragraph_format.space_after=Pt(6 if name.startswith('Heading') else 0)
        if name.startswith('Heading'):style.paragraph_format.keep_with_next=True
    for section in doc.sections:
        section.page_width=Mm(210);section.page_height=Mm(297);section.top_margin=Mm(20);section.bottom_margin=Mm(20);section.left_margin=Mm(22);section.right_margin=Mm(20)
    for p in doc.paragraphs:
        p.style=normal;p.paragraph_format.first_line_indent=Mm(0);p.alignment=WD_ALIGN_PARAGRAPH.CENTER
        if 'Báo cáo bộ thực nghiệm' in p.text:p.text='BÁO CÁO CHỈNH LÝ - NGÀY 02 THÁNG 12 NĂM 2026'
    table_number=0
    def paragraph(text,bold=False):
        p=doc.add_paragraph(txt(text));p.style=normal
        if bold:
            p.paragraph_format.keep_with_next=True
            p.paragraph_format.first_line_indent=Mm(0)
            for run in p.runs:run.bold=True
        return p
    def heading(text,level=1):
        if text.startswith(('3.4.', '4.1.', '6.2.', '7.2.', '9.', 'Phụ lục A.', 'Phụ lục B.', 'Phụ lục C.', 'Phụ lục D.')):
            orientation(True)
        return doc.add_heading(txt(text),level)
    def orientation(wide):
        section=doc.sections[-1]
        if (section.page_width>section.page_height)==wide:return
        previous=doc._element.body[-2] if len(doc._element.body)>1 else None
        if previous is not None and previous.tag==qn('w:p') and previous.find('w:pPr/w:sectPr',NS) is not None and not ''.join(previous.itertext()).strip():
            doc._element.body.remove(previous)
            section=doc.sections[-1]
        else:
            section=doc.add_section(WD_SECTION.NEW_PAGE)
            boundary=doc.paragraphs[-1]
            boundary.paragraph_format.space_before=Pt(0);boundary.paragraph_format.space_after=Pt(0)
            boundary.paragraph_format.line_spacing=Pt(1)
        section.orientation=WD_ORIENT.LANDSCAPE if wide else WD_ORIENT.PORTRAIT
        section.page_width=Mm(297 if wide else 210);section.page_height=Mm(210 if wide else 297)
        section.top_margin=Mm(20);section.bottom_margin=Mm(20);section.left_margin=Mm(22);section.right_margin=Mm(20)
    def table(title,headers,rows,widths=None,wide=False,source=None):
        nonlocal table_number
        if title=='Các metric được sử dụng' and len(rows)>8:
            table('Các metric được sử dụng, phần 1/2',headers,rows[:8],widths,wide,source)
            doc.add_page_break()
            return table('Các metric được sử dụng, phần 2/2',headers,rows[8:],widths,wide,source)
        title=display_text(title);headers=[display_text(v) for v in headers];rows=[[display_text(v) for v in row] for row in rows]
        orientation(wide);table_number+=1
        caption=paragraph(f'Bảng {table_number}. {title}',True);caption.paragraph_format.keep_with_next=True
        t=doc.add_table(rows=1,cols=len(headers));t.style='Table Grid';t.autofit=False
        total=(255 if wide else 168);widths=widths or [total/len(headers)]*len(headers)
        assert sum(widths)<=total+.1
        for column,width in zip(t.columns,widths):column.width=Mm(width)
        repeat=OxmlElement('w:tblHeader');t.rows[0]._tr.get_or_add_trPr().append(repeat)
        data=[headers]+[[str(x) for x in row] for row in rows]
        for index,rowvalues in enumerate(data):
            row=t.rows[0] if index==0 else t.add_row()
            no_split=OxmlElement('w:cantSplit');row._tr.get_or_add_trPr().append(no_split)
            for column,(cell,value) in enumerate(zip(row.cells,rowvalues)):
                cell.width=Mm(widths[column]);cell.text=txt(value)
                for p in cell.paragraphs:
                    p.paragraph_format.first_line_indent=Mm(0);p.paragraph_format.line_spacing=1.15;p.paragraph_format.space_after=Pt(0)
                    p.alignment=WD_ALIGN_PARAGRAPH.RIGHT if re.fullmatch(r'[-+0-9.,eE %]+',str(value)) else WD_ALIGN_PARAGRAPH.LEFT
                    for run in p.runs:run.font.name='Times New Roman';run.font.size=Pt(13);run.bold=index==0
        TABLES.append({'number':table_number,'title':title,'headers':headers,'rows':data[1:],'source':source,'wide':wide})
        return t
    def equation(number,explanation):
        p=doc.add_paragraph();p.paragraph_format.first_line_indent=Mm(0);p.alignment=WD_ALIGN_PARAGRAPH.CENTER
        m=copy.deepcopy(maths[number-1]);p._p.append(m);p.add_run(f'   ({number})')
        EQUATIONS.append(number);definition=paragraph(explanation)
        if number>=14:p.paragraph_format.space_after=Pt(0);definition.paragraph_format.space_after=Pt(0)
    def values(case,policy):
        return [float(metrics[(metrics.case==case)&(metrics.policy==policy)&(metrics.metric==key)].iloc[0]['mean']) for key in ['score','mean_T','mean_wait','mean_exec','mean_frel']]
    def counts(frame,algorithm):return [str(int(((frame.algorithm==algorithm)&(frame.label==label)).sum())) for label in ['higher','lower','not_rejected','not_testable']]
    # Actual TOC field, refreshed during render. The title itself is not a Heading.
    p=paragraph('MỤC LỤC',True);p.alignment=WD_ALIGN_PARAGRAPH.CENTER
    p=doc.add_paragraph();p.paragraph_format.first_line_indent=Mm(0)
    begin=OxmlElement('w:fldChar');begin.set(qn('w:fldCharType'),'begin');p.add_run()._r.append(begin)
    instr=OxmlElement('w:instrText');instr.set(qn('xml:space'),'preserve');instr.text=' TOC \\o "1-3" \\h \\z \\u ';p.add_run()._r.append(instr)
    separate=OxmlElement('w:fldChar');separate.set(qn('w:fldCharType'),'separate');p.add_run()._r.append(separate)
    p.add_run('Mục lục tự động')
    end=OxmlElement('w:fldChar');end.set(qn('w:fldCharType'),'end');p.add_run()._r.append(end)
    doc.add_page_break()
    heading('1. Câu hỏi nghiên cứu và kết quả chính')
    paragraph('Đồ án khảo sát bài toán phân bổ tác vụ lượng tử trực tuyến. Mỗi khi một mạch đến hệ thống, bộ điều phối chọn tài nguyên thực thi dựa trên hàng đợi và chất lượng ước lượng. Câu hỏi nghiên cứu là: học tăng cường sâu (Deep Reinforcement Learning, DRL) có lợi trong điều kiện nào so với phương pháp kinh nghiệm (heuristic) đã tinh chỉnh, và lợi ích đó đi kèm đánh đổi thời gian ra sao?')
    paragraph('Bộ thực nghiệm chính gồm 21 kịch bản, ba thuật toán DRL và 12 heuristic cố định. SelectedBaseline là đối chứng mạnh được chọn riêng cho mỗi kịch bản từ 68 ứng viên trên tập thẩm định (validation). Mỗi cặp kịch bản - DRL có 10 seed huấn luyện, tức 10 giá trị khởi tạo bộ sinh số ngẫu nhiên. Mỗi mô hình được đánh giá trên cùng 500 bộ tác vụ (workload). Seed mới không đồng nghĩa với mạch lượng tử mới.')
    paragraph('Ba thuật toán được so sánh là Maskable Proximal Policy Optimization (MaskablePPO, ký hiệu PPO trong bảng), Deep Q-Network (DQN) và DDQN3. DDQN3 là tổ hợp do nhóm triển khai, gồm Double DQN, kiến trúc Dueling và mục tiêu ba bước. Báo cáo tách kết quả cao hơn về trung bình khỏi kết luận có ý nghĩa thống kê và giữ lại các trường hợp DRL thua đối chứng.')
    paragraph('Dữ liệu gốc tái lập bảng ban đầu với 22 thắng, 21 thua và 20 trường hợp chưa bác bỏ H₀. H₀ giả định trung bình chênh lệch điểm theo seed huấn luyện bằng 0, với bộ workload cố định. Một phép so PPO tại W7 có phương sai theo seed bằng 0, khiến kiểm định t không xác định, nhưng mã tổng hợp cũ gán p = 0. Bản chỉnh lý giữ nguyên kết quả đo, đánh dấu phép so này là không kiểm định được và dành cho nó một vị trí bảo thủ trong hiệu chỉnh Holm. Bảng 1 trình bày kết quả đã đính chính.')
    paragraph('Nhãn cao hơn hoặc thấp hơn trong bảng kiểm định yêu cầu p đã hiệu chỉnh Holm nhỏ hơn 0,05. Chưa bác bỏ H₀ không chứng minh tương đương. Trường hợp không kiểm định được vẫn có trung bình, chênh lệch và khoảng tin cậy mô tả, nhưng không được suy diễn ý nghĩa thống kê từ p = 0.')
    table('Kết quả kiểm định chính sau rà soát',['DRL','Cao hơn','Thấp hơn','Chưa bác bỏ','Không kiểm định'],[[a]+counts(main,a) for a in ['PPO','DQN','DDQN3']],widths=[25,30,30,43,40],source='recomputed/primary/comparison.csv')
    heading('2. Hệ thống, hành động và thời gian hoàn thành')
    paragraph('Trong bộ chính, hành động của tác nhân là chọn một nút xử lý. Mỗi nút phục vụ một tác vụ tại một thời điểm theo nguyên tắc đến trước phục vụ trước (First In First Out, FIFO), không ngắt tác vụ đang chạy. Mặt nạ khả thi loại nút thiếu qubit khi chọn hành động và khi tính mục tiêu học. Véc-tơ quan sát compact58 mô tả tác vụ, thuộc tính nút, hàng đợi, thời gian/chất lượng ước lượng và ba đặc trưng tiến độ hoặc tuổi bộ điều phối. Kích thước tương ứng là 58, 38 và 108 với 5, 3 và 10 nút.')
    paragraph('Một tác vụ (task) gồm một mạch và số lần thực thi yêu cầu (shots). Bộ tác vụ (workload) gồm danh sách tác vụ và thời điểm đến. Nút (node) là tài nguyên xử lý lượng tử. Trạng thái đầy đủ của simulator được phân biệt với véc-tơ quan sát mà tác nhân nhận được. Checkpoint là bản lưu mô hình. Các tên trường như state, observation, action và mask được giữ nguyên trong mã và tệp bằng chứng để truy vết.')
    equation(1,'Trong (1), i chỉ tác vụ và j chỉ nút được chọn. aᵢ là thời điểm đến gốc, dᵢ là độ trễ điều phối tích lũy, uⱼ là thời điểm nút j rảnh, còn bᵢ và fᵢ là thời điểm bắt đầu và kết thúc. Tất cả có đơn vị giây mô phỏng. Quy tắc FIFO này do nhóm thực thi với giả định một tác vụ chạy trên mỗi nút. Nó không mô tả độ trễ đám mây đã đo trên phần cứng.')
    equation(2,'Trong (2), Wᵢ = bᵢ - aᵢ là thời gian chờ từ lúc đến đến lúc bắt đầu. Tᵢ = fᵢ - aᵢ là thời gian hoàn thành, gồm thời gian chờ và thời gian thực thi eᵢⱼ. Phép phân rã kế thừa DRLQ, Mục III-B, công thức (1) [2]. T không phải thống kê t của phép kiểm và không phải thời gian kết thúc toàn bộ bộ tác vụ.')
    paragraph('Xét một tác vụ 5 qubit có thể chạy trên hai nút. Nút A chờ 0 s, thực thi 2 s và có f_rel = 0,9. Nút B chờ 3 s, thực thi 1 s và có f_rel = 1. Với β = 1, t_max = 120 s và hàm chi phí log1p, phần thưởng lần lượt xấp xỉ 0,87615 và 0,95269. FastestNode chọn B, GreedyFlow chọn A và GreedyScore chọn B. Ví dụ cho thấy điểm tổng hợp cao hơn có thể đi cùng thời gian hoàn thành dài hơn.')
    paragraph('Khi chọn nút thiếu qubit, simulator áp dụng hình phạt thử lại (retry) và tăng đồng hồ điều phối thêm 1 s. Sau tối đa năm lần thử lại, hệ thống chọn dự phòng nút lớn nhất. Độ trễ điều phối còn lại được chuyển sang tác vụ kế tiếp. DRLQ_GreedyWait cố ý bỏ qua sức chứa để khảo sát cơ chế phân lịch lại. Với chính sách có mặt nạ khả thi, nhánh này thường không xảy ra. Đây không phải bản tái hiện đầy đủ DRLQ.')
    heading('3. Dữ liệu, runtime và chất lượng ước lượng')
    heading('3.1. Dữ liệu và cách phân chia',2)
    paragraph('Hai CSV từ QSimPy chứa đặc trưng MQT Bench đã biên dịch theo lớp tài nguyên ibmq7/16/27/127. Nhóm gộp hai nguồn rồi chia theo cặp họ mạch - độ rộng, giữ nguyên thứ tự và số lần xuất hiện của bản ghi. Tập huấn luyện có 45.236 bản ghi thuộc 444 nhóm, tập thẩm định có 7.334 bản ghi thuộc 72 nhóm và tập giữ ngoài huấn luyện có 7.430 bản ghi thuộc 72 nhóm. Ba tập không giao nhóm. Bản ghi lặp không phải ứng dụng độc lập. Do thiếu QASM gốc, chưa thể chứng minh mọi mạch độc lập hoàn toàn về định danh hoặc chức năng.')
    paragraph('Tập đánh giá lịch sử đã được xem trong quá trình phát triển. Đổi seed hoặc tăng từ 200 lên 500 bộ tác vụ không tạo một tập đánh giá mù mới. Vì vậy, kết quả chính là phân tích hồi cứu trên các nhóm được giữ ngoài huấn luyện. Giới hạn này vẫn được giữ khi diễn giải kết quả và không thay đổi bằng cách đặt lại tên tập dữ liệu.')
    heading('3.2. Thời gian thực thi và nguồn tham số',2)
    equation(3,'Trong (3), Dᵢⱼ là độ sâu mạch sau biên dịch theo lớp tài nguyên của nút j, Sᵢ là số shots và vⱼ là thông lượng lớp độ sâu một mỗi giây mô hình (Depth-1 Circuit Per Second, D1CPS). Cⱼ là CLOPS. Công thức eᵢⱼ = Dᵢⱼ Sᵢ/vⱼ kế thừa DRLQ, Mục III-B, công thức (2) [2]. Riêng phép vⱼ = 19,95 Cⱼ kế thừa mã IBMQNode của QSimPy tại commit đã khóa [12]. Nguồn công thức runtime và nguồn hệ số chuyển đổi là hai mức bằng chứng khác nhau.')
    paragraph('CLOPS (Circuit Layer Operations Per Second) đo thông lượng lớp mạch trong một quy trình chuẩn. Theo Wack và cộng sự, Mục III.3 [11], quy trình này gồm cả chi phí biên dịch và vận hành, không phải xung nhịp cổng vật lý. Phụ lục VI bàn về mạch độ sâu một nhưng không xác minh chính xác hệ số 19,95 cho mười nút của đồ án. Quantum Volume (QV) là chỉ số chuẩn không đơn vị, khác số qubit. QV được lưu nhưng không trực tiếp tham gia phần thưởng hoặc runtime. Tốc độ trong bản chụp tham số chưa được đo độc lập cho workload hiện tại.')
    paragraph('Dữ liệu hiệu chuẩn (calibration) lấy từ các backend giả lập ngoại tuyến của Qiskit. Lỗi một qubit, hai qubit và đọc kết quả được tổng hợp bằng trung vị. T1/T2 và thời lượng cổng được lưu trong JSON. T2 là một đặc trưng quan sát, không phải hạng suy giảm kết hợp tường minh trong chỉ số F. Sức chứa nút là cố định. Điều kiện width ≤ 27 chỉ lọc độ rộng mạch đầu vào, không sinh ngẫu nhiên sức chứa nút.')
    calibration=json.loads((ROOT/'data/calibration.json').read_text())
    INPUTS['data/calibration.json']=sha(ROOT/'data/calibration.json')
    table('Thông số nút trong bản chụp hiệu chuẩn',['Node','Qubit','QV','CLOPS','D1CPS'],[[name,str(v['qubits']),str(v['qv']),num(v['clops'],0),num(v['d1cps'],1)] for name,v in calibration['nodes'].items()],widths=[55,25,25,30,33])
    paragraph('CLOPS giữ nguyên giá trị trong bản chụp tham số. D1CPS được suy ra bằng hệ số 19,95 và có đơn vị lớp độ sâu một mỗi giây mô hình, không phải số cổng lượng tử mỗi giây. T1/T2 tính bằng µs, thời lượng cổng hai qubit tính bằng ns. Các lỗi một qubit, hai qubit và đọc kết quả không có đơn vị. Nhóm không điều chỉnh các giá trị này để khớp kết quả mong muốn.')
    heading('3.3. Chỉ số chất lượng và hàm mục tiêu',2)
    equation(4,'Trong (4), N₂,ᵢⱼ, N₁,ᵢⱼ và Nₘ,ᵢⱼ là số cổng hai qubit, cổng một qubit và phép đo theo lớp tài nguyên. ε₂,ⱼ, ε₁,ⱼ và ε_ro,ⱼ là lỗi trung vị tương ứng của nút. Fᵢⱼ = exp(log Fᵢⱼ) là chỉ số thay thế cho khả năng không lỗi trong một lần thực thi, không phải xác suất cả 1.024 shots đều không lỗi. Ý tưởng tích các xác suất không lỗi liên quan QFOR, Mục 3.3.1 [3]. Cách dùng số cổng theo lớp và lỗi trung vị là phần nhóm thích nghi.')
    equation(5,'Trong (5), Aᵢ là tập nút đủ qubit cho tác vụ i. f_rel,ᵢⱼ chuẩn hóa F của nút j theo F lớn nhất trên cùng tác vụ và tập khả thi. Đại lượng này không đơn vị, nằm trong [0,1]. Tính trong miền logarit giúp ổn định khi F nhỏ. F và f_rel không đồng nhất với độ trung thực trạng thái (state fidelity) hoặc xác suất đầu ra đúng. Giá trị của nút không khả thi không được xem là chất lượng đã đo.')
    equation(6,'Trong (6), c(Tᵢ) là chi phí thời gian không đơn vị và t_max = 120 s là thang chuẩn hóa do nhóm chọn. c(120 s) = 1, nhưng log1p không bị chặn tại 1 nên thời gian lớn hơn 120 s có thể làm phần thưởng âm. Nhóm thiết kế biến thể này bên cạnh chi phí bị chặn và chi phí tuyến tính. Hai kịch bản đổi hàm chi phí có mục tiêu khác, không được so điểm gốc như cùng một thước đo.')
    equation(7,'Trong (7), rᵢ là phần thưởng khi phân bổ thành công tác vụ, β là trọng số thời gian không đơn vị. Kịch bản Base dùng β = 1. Tham số này điều chỉnh đánh đổi giữa chất lượng và thời gian. Ý tưởng kết hợp hai mục tiêu lấy cảm hứng từ bài toán lập lịch quan tâm chất lượng, nhưng chuẩn hóa log1p và tham số của (6)-(7) là thiết kế của nhóm [10].')
    equation(8,'Trong (8), κ đếm số lần thử lại trước lần thất bại đang xét. p₀ = 1 là mức phạt gốc, nên mức phạt tăng theo 1 + 0,1κ. N là số tác vụ của phiên xử lý (episode) và R là tập lần thử lại bị phạt. J là điểm đánh giá phiên (score), bằng tổng phần thưởng tác vụ trừ hình phạt rồi chia N, không chiết khấu. Mẫu số không phải số lần cập nhật tham số hoặc số shots. Cơ chế phạt và chuyển tiếp độ trễ điều phối do nhóm thiết kế.')
    heading('3.4. Chỉ số đánh giá và cấp tổng hợp',2)
    table('Các metric được sử dụng',['Tên/ký hiệu','Định nghĩa','Đơn vị','Chiều tốt','Cấp tổng hợp','Nơi tính'],[
      ['Score J','(8), gồm penalty','Không đơn vị','Cao','Task → episode → seed/panel','src/env.py:metrics'],
      ['Completion T','Finish - arrival gốc','s mô phỏng','Thấp','Task; mean trong episode','src/env.py:step'],
      ['Wait W','Start - arrival gốc','s mô phỏng','Thấp','Task; mean trong episode','src/env.py:step'],
      ['Runtime e','Depth × shots / D1CPS','s mô phỏng','Thấp','Task/node','src/env.py'],
      ['F','exp(log F) theo (4)','Không đơn vị','Cao','Task; mean episode','src/env.py:_prep'],
      ['f_rel','F / max feasible F','Không đơn vị','Cao','Task; mean episode','src/env.py:_prep'],
      ['p95/p99(T)','Percentile task trong một workload','s mô phỏng','Thấp','Sau đó mean qua workload','src/env.py:metrics'],
      ['SD seed','SD của mean theo seed','Cùng metric','Không là mục tiêu','10 seed của panel','Script tổng hợp'],
      ['SD workload','SD của workload-mean qua seed','Cùng metric','Không là mục tiêu','500 workload','Script tổng hợp'],
      ['CI 95%','Khoảng bootstrap chênh lệch ghép cặp','Cùng metric','Diễn giải phạm vi','Seed và workload','Script kiểm toán'],
      ['Retry','Số lần bị phạt vì infeasible','Lần','Thấp','Episode','src/env.py'],
      ['Bid fallback','Không có offer, dùng arbiter dự phòng','Tỷ lệ/task','Chẩn đoán','Chỉ cooperative','extensions/cooperative.py'],
      ['State fidelity','Kỳ vọng ma trận mật độ nhiễu trên trạng thái lý tưởng thuần','Không đơn vị','Cao','Chỉ panel Aer mới','rebuild_mqt_aer_probe.py'],
      ['TV (Total variation)','½ tổng |p_noisy - p_ideal|','Không đơn vị','Thấp','Phân phối đầu ra Aer','rebuild_mqt_aer_probe.py'],
      ['Z-success','Tần suất 0…0 hoặc 1…1 của Bell/GHZ','Xác suất','Cao theo định nghĩa','Chỉ panel Aer cũ','repair_quantum.py']],widths=[30,65,28,25,62,45],wide=True,source='Code metric và protocol từng panel')
    orientation(False)
    paragraph('Độ lệch chuẩn (standard deviation, SD) khác sai số chuẩn. Khoảng tin cậy (confidence interval, CI) không mô tả độ phân tán của từng phiên. p95/p99 được tính trong mỗi workload rồi lấy trung bình, không tính bằng cách gộp mọi tác vụ. Heuristic xác định không có trục seed huấn luyện, nên SD trên trục này được ghi không áp dụng, không điền bằng 0. Nhánh dự phòng do không có tín hiệu nhận tác vụ trong cooperative khác với thử lại vì thiếu qubit và khác nhánh chọn nút lớn nhất của simulator chính.')
    heading('4. Chính sách và cấu hình học')
    heading('4.1. Heuristic và đối chứng tinh chỉnh',2)
    heuristic_rows=[
      ['Random','Ngẫu nhiên đều trên node khả thi','RNG reset theo workload'],['RoundRobin','Luân phiên node, bỏ qua node infeasible','Trạng thái con trỏ riêng'],
      ['DRLQ_GreedyWait','Wait nhỏ nhất, không xét capacity','Đối chứng chẩn đoán retry'],['FastestNode','Runtime e nhỏ nhất','Mask; hòa theo index'],
      ['BestFidelity','log F lớn nhất','Mask; hòa theo index'],['GreedyWait','Ưu tiên wait rồi runtime','Lexicographic tie-break'],
      ['LeastQueue','Ưu tiên queue count, wait, runtime','Lexicographic tie-break'],['GreedyFlow','Wait + execution nhỏ nhất','Không phải score tổng hợp'],
      ['HybridQueueSpeed','D1CPS / (queue + 1) lớn nhất','Luật nhóm, q là số tác vụ chờ'],['HybridFidelityQueue','Lọc F ≥ 0,9 mean feasible F rồi min wait','Luật nhóm, log-space'],
      ['HybridEfficiencyRatio','log F - log(wait + exec + 10⁻⁹) lớn nhất','Luật nhóm'],['GreedyScore','f_rel - β c(T dự đoán) lớn nhất','Greedy theo reward'],
      ['GreedyScoreTuned','Theo (9), tune m và λ','Họ luật nhóm, không là nhãn SelectedBaseline']]
    table('Cơ chế 12 heuristic và họ tinh chỉnh',['Policy','Cơ chế','Lưu ý'],heuristic_rows,widths=[60,110,85],wide=True,source='src/heuristics.py; experiments/baseline_tuning.py')
    orientation(False)
    equation(9,'Trong (9), j* là nút được chọn, Aᵢ là tập khả thi và Tᵢⱼ là thời gian hoàn thành dự đoán từ trạng thái hiện tại cùng tuổi bộ điều phối. m điều chỉnh trọng số thời gian. λ phạt thêm thời gian thực thi đã chuẩn hóa eᵢⱼ/t_max. Hai tham số không có đơn vị. Đây là họ luật do nhóm xây dựng. Tập thẩm định chọn từ 12 heuristic và 56 cặp: m ∈ {0,5;1;1,5;2;3;4;6;8}, λ ∈ {0;0,125;0,25;0,5;1;2;4}. Nếu hòa, chọn ứng viên đứng trước trong thứ tự cố định. SelectedBaseline là tên đối chứng đã khóa theo kịch bản, không phải giá trị lớn nhất trên tập đánh giá.')
    heading('4.2. Ba thuật toán DRL',2)
    paragraph('MaskablePPO dùng SB3-Contrib [5], còn DQN/DDQN3 được triển khai bằng PyTorch. MaskablePPO gồm mạng chính sách (actor) và mạng giá trị (critic), cập nhật theo mục tiêu PPO có chặn tỉ số xác suất, đồng thời loại hành động không khả thi. DQN dùng bộ nhớ kinh nghiệm (replay buffer), mạng chính đang học và mạng mục tiêu được đồng bộ định kỳ. DDQN3 bổ sung phép tách chọn/định giá của Double DQN, kiến trúc Dueling và mục tiêu ba bước. Mạng MLP (Multilayer Perceptron) là mạng nhiều lớp kết nối đầy đủ. Tổ hợp DDQN3 không phải bản tái hiện đầy đủ Rainbow. Phân tích loại bỏ thành phần dùng để kiểm tra vai trò của chúng, không mặc định mọi thành phần đều có lợi. Không gian chọn nút hữu hạn phù hợp với phân phối hành động của PPO và giá trị Q theo từng hành động của DQN. PPO dùng đợt trải nghiệm mới, còn DQN/DDQN3 tái sử dụng kinh nghiệm trong bộ nhớ. Các mục tiêu học được định nghĩa ở Phụ lục D.')
    table('Cấu hình đã chọn trên tập thẩm định',['Tham số','Bộ chính mới','Ý nghĩa/nguồn'],[
      ['Observation','compact58: 5 + 10M + 3','M là số node; checkpoint 55 chiều không dùng lại'],
      ['Network/replay','MLP 128×128; replay 50.000','Kiến trúc học, không đổi simulator'],
      ['PPO','lr 3e-4; γ 0,99; entropy 0,01','Rollout 400; batch 200; 10 epoch'],
      ['DQN/DDQN3','lr 1e-4; γ 0,99; target 2.000 step','Batch 128; train_freq 2; learning_starts 1.000'],
      ['Exploration','Giảm ε trong 40.000 step','Step môi trường, không tỷ lệ theo budget'],
      ['Budget','1 triệu step/cell, trừ trục step riêng','Chọn bằng pilot validation'],
      ['Base workload','60 task; Poisson 0,2 task/s; 1.024 shots','Width ≤ 27. Node: washington, kolkata, hanoi, perth, lagos'],
      ['Training/workload seed','Train 2000-2009; eval 90000-90499','10 × 500 trong mỗi case'],
      ['β và t_max','β = 1; t_max = 120 s','Hai nghiên cứu thay β/hàm reward tách riêng']],widths=[40,100,115],wide=True,source='Protocol, MODEL_SELECTION và config đã khóa')
    paragraph('Trong bảng cấu hình, lr là tốc độ học và entropy là hệ số khuyến khích khám phá của PPO. Thu thập 400 bước tạo dữ liệu cho các lô 200 mẫu, được duyệt qua 10 lượt. Với DQN/DDQN3, train_freq = 2 là chu kỳ cập nhật, learning_starts = 1.000 là số bước trước khi bắt đầu học từ bộ nhớ. ε ở dòng khám phá là xác suất chọn ngẫu nhiên, khác ε chặn tỉ số của PPO trong (17).')
    orientation(False)
    paragraph('Một bước môi trường (step) là một lần tương tác. Thử lại có thể tốn bước mà chưa hoàn tất tác vụ. Nếu không thử lại và mỗi phiên có 60 tác vụ, 10 bước xử lý 10 tác vụ. 100 bước đi hết một phiên rồi xử lý 40 tác vụ của phiên tiếp theo. Shots là số lần thực thi mạch trong một tác vụ. Một lần cập nhật tham số khác một bước môi trường: PPO cập nhật nhiều lô mẫu nhỏ sau một đợt thu thập trải nghiệm, còn DQN cập nhật theo train_freq. Mạng mục tiêu DQN được đồng bộ theo bước môi trường trong phiên bản này.')
    heading('5. Giao thức, thống kê và rà soát tính đúng')
    heading('5.1. Chọn cấu hình trước đánh giá',2)
    paragraph('Quy trình một kịch bản bắt đầu bằng tạo bộ tác vụ, dựng véc-tơ quan sát và mặt nạ khả thi, chọn nút, cập nhật hàng đợi, độ trễ và phần thưởng. Huấn luyện ghi đường học trên tập thẩm định. Sau đó chọn ngân sách, siêu tham số và đối chứng bằng thẩm định, khóa mô hình, cấu hình, phân chia và hash trước khi đánh giá cuối. Trong cùng kịch bản, mọi chính sách nhận cùng danh sách mạch, shots, thời điểm đến và thuộc tính nút. Hàng đợi tiến triển riêng theo chính sách, còn dấu vân tay đầu vào (fingerprint) phải khớp để ghép cặp.')
    paragraph('Thử nghiệm ngân sách gồm 27 quỹ đạo huấn luyện, ghi mốc 100.000/300.000/1.000.000 bước trên cùng đường học. Quy tắc chọn mức nhỏ nhất có điểm thẩm định cách các mức lớn hơn không quá 0,005 trên mọi thuật toán và kịch bản đại diện đã chọn một triệu bước. Tinh chỉnh DRL gồm 324 lần chạy: 12 ứng viên/thuật toán × 3 kịch bản × 3 seed. Cấu hình được chọn theo trung bình chín tổ hợp thẩm định. Kiểm toán tính lại điểm từ 324 CSV thẩm định cuối và 81 CSV tại các mốc, không chỉ đọc tệp trạng thái.')
    paragraph('Tệp COMPLETE gắn kết quả với hash của khóa lựa chọn. Mã thực thi cũng tách lựa chọn cấu hình khỏi đánh giá cuối. Các bằng chứng này kiểm tra tính nhất quán của tệp và quy trình, nhưng không phải dấu thời gian độc lập chứng minh tập đánh giá chưa từng được xem. Vì tập đánh giá lịch sử đã được xem trong phát triển, bộ chính không được mô tả là một xác nhận mù mới.')
    equation(10,'Trong (10), G_t là tổng phần thưởng chiết khấu từ quyết định t, H là số bước còn xét trong quỹ đạo, r_{t+k} là phần thưởng và γ là hệ số chiết khấu. Mục tiêu học này theo Sutton và Barto, Mục 3.3 [13]. γ không chiết khấu điểm đánh giá J. Bộ chính dùng γ = 0,99 đã chọn trước đánh giá. Phân tích gamma bổ sung không được dùng để chọn lại cấu hình chính sau khi xem kết quả.')
    paragraph('Bộ chính có 630 lần huấn luyện (21 × 3 × 10). Các kịch bản ngân sách giữ riêng 20k/50k/300k nên tổng là 551,10 triệu bước. Cộng 27 triệu bước thử ngân sách, 324 triệu bước tinh chỉnh và 720 triệu bước phân tích bổ sung, tổng là 1.622,10 triệu bước. Không cộng trùng các mốc trên cùng quỹ đạo hoặc gộp chạy thử kỹ thuật vào ngân sách khoa học. Thời lượng trong STATUS là tổng thời gian thực của từng tiến trình, gồm huấn luyện, thẩm định và lưu mô hình, không phải thời gian trôi qua toàn máy hay thời gian CPU thuần.')
    heading('5.2. Đơn vị lấy mẫu và họ kiểm định',2)
    equation(11,'Trong (11), s = 1,…,10 đánh số seed huấn luyện 2000-2009. w = 1,…,500 đánh số workload 90000-90499. J_s,w là điểm của mô hình seed s trên workload w. Trung bình chính được lấy qua các trung bình theo seed, không coi 5.000 ô là 5.000 quan sát độc lập. SD huấn luyện tính từ 10 trung bình, còn SD workload tính từ 500 trung bình sau khi lấy trung bình qua seed.')
    equation(12,'Trong (12), Δ_s,w là chênh lệch điểm ghép cặp DRL - đối chứng. Heuristic xác định dùng cùng véc-tơ điểm theo workload ở mọi seed. Δ_s là trung bình chênh lệch trên bộ workload cố định. H₀ xét kỳ vọng Δ_s theo tính ngẫu nhiên của quá trình huấn luyện bằng 0, có điều kiện trên bộ workload này. Kiểm định t dùng 10 trung bình đó, không dùng 5.000 ô như các mẫu độc lập.')
    paragraph('CI 95% dùng bootstrap chéo 5.000 lần trên hai trục seed và workload của chênh lệch ghép cặp. CI chưa hiệu chỉnh đa so sánh. p_Holm được hiệu chỉnh riêng cho main63, original189, external retuned63, external frozen63 và từng họ phân tích bổ sung. CI và p phản ánh các phạm vi bất định khác nhau. Ngưỡng chênh lệch thực tiễn 0,005 được xét cùng dấu và độ lớn, không thay thế ngưỡng p = 0,05 và không phải phép kiểm tương đương.')
    paragraph('Trong trường hợp thông thường, thống kê t bằng trung bình Δ_s chia cho SD của Δ_s/√10, dùng 9 bậc tự do và kiểm hai phía. p-value là xác suất đuôi dưới H₀ theo mô hình kiểm định, không phải xác suất H₀ đúng. Holm sắp các p và điều chỉnh theo số phép so còn lại trong từng họ. Thống kê t khác thời gian hoàn thành T.')
    equation(13,'Trong (13), B là tổng ngân sách tính bằng triệu bước, chỉ gồm bộ chính và phân tích bổ sung mới. Bộ lịch sử có ngân sách và bộ workload khác, nên chi phí của nó không được dùng để mô tả lần thực nghiệm mới.')
    heading('5.3. Trường hợp suy biến PPO ở W7',2)
    paragraph('Mười mô hình PPO W7 có hash tệp và tensor khác nhau, nhưng đều chọn Hanoi trên 30.000 trạng thái của 500 workload, trùng BestFidelity. Vì chính sách truyền thẳng được đánh giá xác định, cùng hành động trên toàn quỹ đạo và cùng quy luật chuyển trạng thái dẫn đến cùng quỹ đạo trong phạm vi này. Các chỉ số đối chiếu lại cũng khớp dữ liệu gốc. Đây là kiểm hành vi có mục tiêu của 10 mô hình W7, không phải chạy lại toàn bộ 630 mô hình.')
    paragraph('Do điểm theo workload giống nhau giữa các seed, độ phân tán seed quan sát bằng 0. SD khoảng 1,17×10⁻¹⁶ trong bảng trước là sai số làm tròn khi tổng hợp. Nhánh mã với SD = 0 và trung bình khác 0 tạo p = 0. Ở bộ ngoài miền, sai số làm tròn tương tự có thể tạo p rất nhỏ. Bản chỉnh lý không áp dụng kiểm định t cho các trường hợp suy biến này, nhưng vẫn giữ trung bình, chênh lệch và CI mô tả theo workload.')
    paragraph('Để giữ nguyên số phép so đã định sau khi xem kết quả, vị trí suy biến vẫn tham gia hiệu chỉnh Holm với giá trị giữ chỗ bảo thủ p_for_holm = 1. Đây không phải p hợp lệ của kiểm định t suy biến. Bảng ban đầu vẫn tái lập được, nhưng không còn cơ sở kết luận PPO W7 thua có ý nghĩa theo seed. Chênh lệch khoảng -0,00224 còn nhỏ hơn ngưỡng thực tiễn 0,005 về độ lớn. Không kiểm định được không đồng nghĩa tương đương.')
    heading('6. Kết quả tổng hợp và đánh đổi vận hành')
    paragraph('Tên kịch bản được viết tắt để tránh ngắt các identifier dài. Phụ lục A ánh xạ tên đầy đủ. Hai bảng sau chứa đủ 21 × 15 điểm trung bình. Dấu * chỉ chính sách có trung bình cao nhất trong nhóm 15 cố định, không biểu thị thắng có ý nghĩa thống kê hoặc vượt mọi đối chứng tinh chỉnh. CSV giữ độ chính xác gốc. Điểm và chênh lệch được làm tròn nhất quán, còn p rất nhỏ dùng ký pháp khoa học.')
    groups=[['Random','RoundRobin','DRLQ_GreedyWait','FastestNode','BestFidelity','GreedyWait','LeastQueue','GreedyFlow'],['HybridQueueSpeed','HybridFidelityQueue','HybridEfficiencyRatio','GreedyScore','PPO','DQN','DDQN3']]
    aliases={'Random':'Random','RoundRobin':'RR','DRLQ_GreedyWait':'GW-DRLQ','FastestNode':'Fastest','BestFidelity':'BestF','GreedyWait':'GWait','LeastQueue':'LeastQ','GreedyFlow':'GFlow','HybridQueueSpeed':'HSpeed','HybridFidelityQueue':'HFQueue','HybridEfficiencyRatio':'Ratio','GreedyScore':'GScore','PPO':'PPO','DQN':'DQN','DDQN3':'DDQN3'}
    for index,cols in enumerate(groups,1):
        if index>1:doc.add_page_break()
        table(f'Điểm trung bình, phần {index}/2',['Case']+[aliases[x] for x in cols],[[DISPLAY[case]]+[num(row[c])+(' *' if c in row.winner_by_mean.split(';') else '') for c in cols] for case,row in matrix.iterrows()],widths=[23]+[232/len(cols)]*len(cols),wide=True,source='Raw primary, tái tổng hợp độc lập')
    orientation(False)
    heading('6.1. So với ba heuristic gốc và đối chứng mạnh',2)
    rows=[]
    for algorithm in ['PPO','DQN','DDQN3']:
        for control in ['FastestNode','LeastQueue','BestFidelity']:
            d=primary[(primary.algorithm==algorithm)&(primary.baseline==control)&~primary.case.isin(['reward_legacy','reward_linear'])]
            rows.append([algorithm,control,str(int((d.delta>0).sum())),str(int((d.delta<0).sum())),str(int((d.delta==0).sum()))])
    table('So sánh trung bình trên 19 kịch bản log1p',['DRL','Heuristic','Cao hơn','Thấp hơn','Tie'],rows,widths=[24,54,30,30,30])
    paragraph('Bảng so ba heuristic gốc mô tả trung bình, không dùng p_Holm63 cho phép so này. Kiểm định với chúng thuộc họ original189. Vượt các luật đơn giản không thay thế yêu cầu so với heuristic mạnh đã tinh chỉnh. Sau rà soát, có 22 trường hợp DRL cao hơn SelectedBaseline có ý nghĩa thống kê. Một số chênh lệch nhỏ hơn 0,005, nên ý nghĩa thống kê không tự chứng minh lợi ích vận hành lớn.')
    heading('6.2. Base, cường độ đến và bộ tác vụ dài',2)
    for case in ['base','rate_r0.5','tasks_t600','interaction_overload']:
        table('Phân rã chỉ số tại '+DISPLAY[case],['Policy','Score','T (s)','Wait (s)','Exec (s)','f_rel'],[[p]+[num(v) for v in values(case,p)] for p in ['SelectedBaseline','PPO','DQN','DDQN3','GreedyFlow']],widths=[50,35,45,45,45,35],wide=True)
    orientation(False)
    base=values('tasks_t600','SelectedBaseline');dqn=values('tasks_t600','DQN')
    paragraph(f'Tại T600, DQN có điểm {num(dqn[0])} so với đối chứng {num(base[0])}, nhưng thời gian hoàn thành trung bình là {num(dqn[1])} s so với {num(base[1])} s. Thời gian chờ tương ứng {num(dqn[2])}/{num(base[2])} s và thời gian thực thi {num(dqn[3])}/{num(base[3])} s. Vì phần thưởng còn ưu tiên f_rel, điểm tốt hơn không có nghĩa mọi chỉ số đều tốt hơn. Phân rã chỉ ra nơi chênh lệch thời gian phát sinh, chưa chứng minh quan hệ nhân quả từ quỹ đạo đơn lẻ.')
    paragraph('Tại R0,5, cả ba DRL cao hơn SelectedBaseline trong họ main63. Tại OL, PPO và DQN thua, còn DDQN3 chưa bác bỏ H₀. Tại Base, DQN/DDQN3 thắng nhưng PPO chưa bác bỏ H₀. Demo dùng một seed và workload cố định để minh họa cả thắng và thua. Một quỹ đạo minh họa không thay thế kết quả trung bình, CI hoặc kiểm định.')
    paragraph('Ở W50, tác vụ rộng hơn 27 qubit chỉ có Washington đủ sức chứa trong cụm Base. Mặt nạ khả thi thu hẹp lựa chọn của mọi chính sách. Học cách chọn nút không thể loại bỏ giới hạn sức chứa này. Đây là ràng buộc cấu trúc của mô hình, không phải bằng chứng độc lập giải thích mọi chênh lệch điểm ở W50.')
    heading('7. Đánh giá ngoài miền và phân tích bổ sung')
    heading('7.1. Nguồn và mức độc lập của bộ ngoài miền',2)
    paragraph('Bộ ngoài miền (external) được sinh bằng MQT Bench 2.2.1, gồm bv, graphstate, qaoa, wstate, cdkm_ripple_carry_adder và draper_qft_adder. Hai họ mạch cộng chỉ hỗ trợ một phần độ rộng dự kiến. Sau kiểm hợp lệ có 38 mạch thẩm định và 54 mạch xác nhận. Độ rộng dự kiến lần lượt là {2,7,12,16,20,27,35,45} và {4,6,9,13,18,23,26,31,37,43,50}. Bảng kê ghi các cặp họ mạch - độ rộng còn lại. Hai tập không giao nhóm.')
    paragraph('Biên dịch dùng liên kết đường thẳng theo lớp 7/16/27/127, mức tối ưu hóa 1, trivial layout và basic routing. Seed sinh mạch là 981001 cho thẩm định và 982001 cho xác nhận. Nhóm kiểm đủ 630 hash để giữ nguyên trọng số từ bộ chính. Đối chứng frozen giữ ứng viên đã chọn ở bộ chính cho từng kịch bản. Đối chứng retuned được chọn lại từ 68 ứng viên trên tập thẩm định ngoài miền. Chỉ trường hợp giữ nguyên mới đánh giá khả năng chuyển giao không thích nghi.')
    table('Bộ ngoài miền sau xử lý kiểm định suy biến',['Đối chứng','DRL','Cao hơn','Thấp hơn','Chưa bác bỏ','Không kiểm định'],[[name,a]+counts(frame,a) for name,frame in [('Retuned',ext),('Frozen',frozen)] for a in ['PPO','DQN','DDQN3']],widths=[40,25,38,38,60,54],wide=True)
    orientation(False)
    paragraph('500 workload ngoài miền tái sử dụng 54 mạch, không phải 500 mạch độc lập. Lọc độ rộng làm một số kịch bản dùng ít mạch hơn. Họ mạch và cách biên dịch cùng thay đổi nên chưa tách được ảnh hưởng riêng. CSV lịch sử thiếu QASM, vì vậy chưa chứng minh tuyệt đối không trùng định danh hoặc chức năng mạch. Đây là bằng chứng chuyển giao theo phân phối đã khai báo, không phải xác nhận phần cứng.')
    heading('7.2. Thiết kế từng phép so bổ sung',2)
    paragraph('Phân tích bổ sung (auxiliary) gồm 195 phép so, mỗi phép so có 10 seed huấn luyện và 500 workload ghép cặp. Chênh lệch Δ luôn là điểm biến thể trừ điểm đối chứng được chỉ rõ. Phụ lục C ghi biến thể, chiều so, ngân sách, chế độ giữ nguyên hay huấn luyện lại và mã đối chứng. Dữ liệu gốc cùng bảng truy vết cho phép lần tới mô hình, cấu hình và seed tương ứng.')
    table('Ý nghĩa các họ phân tích bổ sung',['Họ','Treatment','Reference','Mode/budget','Họ Holm'],[
      ['Components','DDQN3 bỏ Double/Dueling hoặc n-step','DDQN3 đủ thành phần, cùng case/seed','Retrain 1M','9'],
      ['Features','Bỏ một nhóm feature của từng DRL','Agent đủ feature, cùng case/seed','Retrain 1M','36'],
      ['Gamma','γ 0,95 hoặc 0,99 tại T600','Cùng DRL γ 0,90','Retrain 1M','6'],
      ['Beta','β 0,5 hoặc 2 tại Base','Baseline retuned cùng β','Retrain 1M','6'],
      ['Estimate noise','σ 0,1 hoặc 0,3','Baseline nhận cùng estimate nhiễu','Retrain 1M','6'],
      ['Speed','Tốc độ đồng loạt 0,8/1,25','Baseline retuned cùng tốc độ','Retrain 1M','6'],
      ['Stress','Agent Base frozen ở 21 shift','Baseline frozen/retuned từng shift','Không retrain agent','126']],widths=[33,64,73,50,35],wide=True)
    orientation(False)
    paragraph('Chín phép so loại bỏ thành phần DDQN3 đều chưa bác bỏ H₀. Điều đó không chứng minh thành phần vô ích hoặc hai mô hình tương đương. Loại thông tin hàng đợi làm giảm điểm ở cả chín phép so tương ứng. Loại thông tin thời gian còn lại/tuổi điều phối làm giảm điểm ở hai phép so. Các nhóm estimates và node_static có thông tin dư thừa, nên kết quả chưa có ý nghĩa không chứng minh tác nhân không dùng chúng. Gamma 0,95/0,99 cao hơn 0,90 ở sáu phép so đã khóa của bộ mới. Không dùng kết quả này để chọn lại cấu hình chính sau đánh giá hoặc gộp với đợt gamma ba seed của bộ lịch sử.')
    paragraph('Thay β làm đổi chính hàm mục tiêu. Vì vậy chỉ so tác nhân với đối chứng dùng cùng β, không xếp điểm giữa các β như cùng thước đo. Nhiễu ước lượng là nhiễu tổng hợp trong véc-tơ quan sát, không phải nhiễu lượng tử hay lỗi phần cứng đã đo. Khi khảo sát biến động môi trường (stress), mô hình tác nhân được giữ nguyên. Đối chứng retuned thích nghi bằng thẩm định, còn frozen không có bước này. Phụ lục báo cả hai chiều chênh lệch và độ lớn so với 0,005, không chỉ đếm p nhỏ.')
    heading('8. Hàng đợi, gián đoạn tài nguyên và phối hợp tác nhân')
    paragraph('Nghiên cứu rút gọn dùng kịch bản R0,5/T60, năm seed 4100-4104, 49.152 bước mỗi mô hình và 100 workload ghép cặp. Môi trường theo sự kiện khác compact58, phần thưởng phát khi tác vụ hoàn thành và γ = 1. PPO được huấn luyện riêng cho FIFO và Shortest Job First (SJF), tức ưu tiên tác vụ chờ có thời gian thực thi ước lượng ngắn nhất. Khi khảo sát nút ngừng hoạt động, mô hình PPO FIFO được giữ nguyên, không huấn luyện lại. Kết luận ở đây chỉ dựa trên nghiên cứu đã có dữ liệu đánh giá.')
    paragraph('Trong kịch bản ngừng hoạt động, nút tạm dừng nhận và bắt đầu tác vụ mới. Tác vụ đang chạy được hoàn tất, tác vụ chờ giữ trong hàng đợi, không chuyển sang nút khác. Nếu không còn nút khả dụng, WAIT là hành động hợp lệ duy nhất và thời gian tiến tới sự kiện tiếp theo. Tác nhân không biết lịch ngừng hoạt động tương lai. FIFO và SJF đều không ngắt tác vụ đang chạy. SJF dùng thời gian thực thi ước lượng chính xác theo mô hình của các tác vụ đã chờ. Khác biệt về thời điểm phát thưởng, quan sát và WAIT khiến checkpoint bộ chính không tương thích.')
    table('Thông tin quan sát và đối chứng hệ phối hợp',['Chính sách','Actor quan sát','Action/phân xử','Critic/reward'],[
      ['Local bids','4 feature chung và feature node mình','Mỗi node một Bernoulli offer; actor chia sẻ tham số','Critic tập trung; reward completion chung'],
      ['Global bids','Toàn bộ observation','Cùng bid và arbiter với local bids','Cùng critic, optimizer/budget'],
      ['Categorical','Toàn bộ observation','Chọn node trực tiếp','Cùng critic, optimizer/budget']],widths=[40,65,85,65],wide=True)
    orientation(False)
    paragraph('Khi huấn luyện, bộ phân xử chọn đều trong các nút khả thi đã phát tín hiệu nhận tác vụ. Nếu không có tín hiệu, nó chọn đều trong tập khả thi. Nếu tập này rỗng, hệ thống chờ. Khi đánh giá, tín hiệu được xác định bằng ngưỡng và bộ phân xử chọn nút có chỉ số nhỏ nhất, đúng giao thức đã khóa. Không chọn lại quy tắc sau khi xem tập đánh giá. Cùng số bước môi trường không có nghĩa cùng số tham số, chiều hành động hoặc số lần cập nhật giữa PPO và bộ học tùy biến. Hệ vẫn có phân xử tập trung, không phải MAPPO (PPO đa tác nhân) hay hệ hoàn toàn phi tập trung.')
    arbiter=read(A/'ARBITER_SUMMARY.csv')
    arbiter_rows=[]
    for mode,group in arbiter.groupby('mode'):
        means=group.groupby('condition').score_mean.mean()
        first=means['first_node_id'];uniform=means['uniform_among_same_offers_or_fallback_candidates']
        arbiter_rows.append([mode,num(first),num(uniform),num(uniform-first)])
    table('Chẩn đoán phân xử trên thẩm định, không chọn lại chính sách',['Mode','Node-ID đầu','Ngẫu nhiên đều','Δ ngẫu nhiên - đầu'],arbiter_rows,widths=[42,42,42,42])
    paragraph('Chẩn đoán hậu nghiệm giữ luật phát tín hiệu xác định, chỉ đổi quy tắc phân xử thành chọn đều ngẫu nhiên trong tập ứng viên của trạng thái hiện tại. Mỗi chế độ có năm mô hình, 20 workload thẩm định và ba lần lặp ngẫu nhiên, tổng cộng 800 phiên, không huấn luyện mới. Điểm thay đổi cho thấy bộ phân xử có ảnh hưởng. Do quỹ đạo tiến triển riêng, tập tín hiệu sau đó có thể khác nhau. Phép đo không tái hiện đầy đủ huấn luyện vì không lấy mẫu lại tín hiệu Bernoulli. Không dùng chẩn đoán để chọn mô hình hoặc kết luận ưu thế thống kê.')
    table('Tỷ lệ chọn dự phòng trên bộ đánh giá',['Mode','Mean score','Fallback/task'],[[r.policy,num(r.score_mean),num(r.mean_fallback_fraction_per_task)] for r in smallmetrics[smallmetrics.policy.isin(['local_bids','global_bids','categorical'])].itertuples()],widths=[68,50,50])
    table('Các phép so rút gọn, ba họ hiệu chỉnh queue1/MARL2/baseline4',['Phép so','Δ score','CI 95%','p Holm','Diễn giải'],[[{'PPO_SJF_minus_FIFO':'PPO SJF - FIFO','PPO_FIFO_minus_selected':'PPO FIFO - đối chứng tinh chỉnh','PPO_SJF_minus_selected':'PPO SJF - đối chứng tinh chỉnh','PPO_frozen_downtime_minus_retuned':'PPO frozen downtime - đối chứng retuned','PPO_frozen_downtime_minus_frozen':'PPO frozen downtime - đối chứng frozen','local_minus_global_bids':'Local - global bids','local_minus_categorical':'Local bids - categorical'}.get(r.comparison,r.comparison),num(r.delta_score),f'[{num(r.ci95_low)}; {num(r.ci95_high)}]',num(r.p_Holm),{'positive':'Cao hơn','negative':'Thấp hơn','not_rejected':'Chưa bác bỏ'}[r.decision]] for r in small.itertuples()],widths=[94,30,65,30,36],wide=True)
    orientation(False)
    paragraph('PPO với SJF cao hơn PPO với FIFO trong phạm vi khảo sát, nhưng vẫn thấp hơn đối chứng tinh chỉnh cùng dùng SJF. Chưa có bằng chứng local_bids vượt global_bids hoặc categorical sau Holm2. Năm seed hạn chế khả năng phát hiện chênh lệch. Không suy từ một kịch bản rằng nhiều tác nhân tốt hơn hoặc tương đương một tác nhân. Tỷ lệ chọn dự phòng khoảng 6% chỉ phản ánh không có tín hiệu nhận tác vụ, chưa đo toàn bộ bất đồng hay hiệu quả phối hợp.')
    selection_small=json.loads((ROOT/'results/extensions_20261201_reduced_study_v1/BASELINE_SELECTION.json').read_text())
    assert selection_small['selected']['fifo']['policy']==selection_small['selected']['downtime']['policy']
    paragraph('Đối chứng frozen và retuned khi nút ngừng hoạt động cho dữ liệu giống nhau vì hai bước lựa chọn đều chọn ứng viên số 9: GreedyScoreTuned với m = 1 và λ = 1. Điểm thẩm định FIFO và downtime khác nhau, nhưng chính sách cuối giống nhau. Cùng luật xác định, môi trường và bộ tác vụ dẫn đến cùng chỉ số. Đây không phải sao chép nhầm hoặc hai bằng chứng độc lập về thích nghi. Với SJF, đối chứng có m = 4 và λ = 0,5 nên là luật khác.')
    heading('9. Các bộ kiểm chứng Aer và phạm vi kết luận')
    oldaer=read(ROOT/'results/official/quantum_validation_repaired/quantum_validation.csv');aer=read(S/'engineering/aer36.csv')
    assert len(oldaer)==360 and len(aer)==36 and oldaer.missing_error_ops.eq(0).all()
    oldsummary=read(ROOT/'results/official/quantum_validation_repaired/quantum_summary.csv')
    rebuilt=oldaer.groupby(['backend','n','topology','level'])[['proxy_layout','proxy_median','noisy_success']].mean().reset_index()
    check=rebuilt.merge(oldsummary,on=['backend','n','topology','level'],suffixes=('_a','_b'),validate='one_to_one')
    for name in ['proxy_layout','proxy_median','noisy_success']:assert np.allclose(check[name+'_a'],check[name+'_b'],atol=1e-12,rtol=0)
    table('Hai bộ Aer sử dụng các đại lượng riêng',['Panel','Thiết lập','Đại lượng','Giới hạn'],[
      ['Cũ: 360 cấu hình','Perth/Lagos/Nairobi; Bell/GHZ chain/star; n = 2-7; opt = 0/2, 5 seed, 8.192 shots','Z-success,Wilson CI;proxy layout/median','Không đo state fidelity; n = 2: chain/star trùng mạch'],
      ['Mới: 36 cấu hình','6 họ mạch × logical width 3/5/7 × Perth/Lagos, 2.048 shots, ma trận mật độ','State fidelity trước readout; TV gồm readout và lấy mẫu;proxy gate/RO','ISA và qubit thực mô phỏng đều là 7; không phải chạy scheduler noisy/noiseless']],widths=[42,85,65,63],wide=True)
    orientation(False)
    paragraph('Bộ Aer cũ khảo sát vị trí ánh xạ, backend, mức tối ưu hóa và seed trên Bell/GHZ. Z-success là tần suất kết quả 0…0 hoặc 1…1. CI Wilson chỉ phản ánh nhiễu lấy mẫu shots. Bộ Aer mới mở rộng họ mạch và dùng trạng thái tham chiếu để tính độ trung thực trạng thái trước khi đọc kết quả. F ở đây dùng số cổng của mạch đã ánh xạ và lỗi trung vị, còn mô hình nhiễu Aer dùng lỗi theo từng cổng. Chúng không phải cùng một mô hình nhiễu. Khoảng cách biến phân toàn phần (total variation, TV) còn gồm lỗi đọc và sai số lấy mẫu hữu hạn. Các đại lượng này không có cùng định nghĩa, nên không gộp thành một độ trung thực hay một sai số tuyệt đối trung bình chung.')
    scope=json.loads((S/'engineering/aer_scope.json').read_text());agreement=sum(x['proxy_best']==x['fidelity_best'] for x in scope['rankings'])
    paragraph(f'Bộ Aer mới có độ rộng logic 3/5/7, nhưng mạch sau biên dịch theo tập lệnh backend (ISA) và số qubit thực sự mô phỏng đều là 7 trên hai backend giả lập. Cách diễn đạt 3-7 qubit thực mô phỏng ở bản trước chưa chính xác. Thứ hạng theo F có tính lỗi đọc và độ trung thực trạng thái trước đọc khớp {agreement}/18 cặp họ mạch - độ rộng. Đây chỉ là quan sát mô tả, không dùng để hiệu chỉnh F hoặc đổi phần thưởng. Không có so sánh toàn bộ bộ điều phối trong hai môi trường có/không nhiễu và chưa có phép đo QPU thật.')
    heading('10. Giới hạn và kết luận')
    paragraph('Các giới hạn còn lại gồm tập đánh giá lịch sử đã xem, dữ liệu lặp, thiếu QASM gốc, hiệu chuẩn tĩnh và đặc trưng theo lớp tài nguyên. Ước lượng thời gian/chất lượng dựa chính xác vào simulator, còn tính Markov đầy đủ của véc-tơ quan sát chưa được chứng minh. Runtime và hệ số CLOPS chưa có xác thực vật lý độc lập. Bộ ngoài miền có ít mạch và đổi đồng thời họ mạch/cách biên dịch. Nghiên cứu phối hợp rút gọn chỉ có một kịch bản, năm seed và phân xử tập trung. Tăng workload hoặc báo p nhỏ không loại bỏ các giới hạn đó.')
    paragraph('Kết quả ủng hộ lợi thế DRL trong một số điều kiện, chưa chứng minh ưu thế tổng quát so với heuristic tinh chỉnh. T600 cho thấy điểm cao hơn có thể đi cùng thời gian hoàn thành dài hơn. Chưa tách được lợi ích rõ ràng của từng thành phần DDQN3. Hệ phối hợp rút gọn chưa vượt các đối chứng và chịu ảnh hưởng của bộ phân xử. Nhóm giữ các kết quả bất lợi, phân biệt tính đúng của phép tổng hợp với tính xác thực vật lý và giới hạn kết luận trong mô phỏng đã công bố.')
    heading('Tài liệu tham khảo')
    refs=[p.text for p in olddoc.paragraphs if re.match(r'^\[\d+\]',p.text.strip())]
    for value in refs:
        if value.startswith('[10]'):value='[10] Nhóm tác giả. Mã nguồn, protocol và artifact bộ rebuild hoàn tất ngày 02/12/2026. Các đường dẫn và fingerprint tương ứng được liệt kê tại Phụ lục E và manifest kiểm toán. Repository: https://github.com/hoangdonguit/quantum-cloud-task-placement.'
        if value.startswith('[12]'):value='[12] QSimPy, snapshot tại commit a1b2b84f1c96ff1289be0ef2067a3779f656ac8f, tệp IBMQNode.py và QNode.py. https://github.com/qachub/qsimpy/tree/a1b2b84f1c96ff1289be0ef2067a3779f656ac8f.'
        if value.startswith('[11]'):value=value.replace('III-C','III.3')
        if value.startswith('[9]'):value='[9] NT409 Suggested Course Project Topics. Project 6, trang 5-6, đề môn học năm 2026.'
        paragraph(value)
    heading('Phụ lục A. Kịch bản và đối chứng đã chọn')
    table('Ánh xạ tên hiển thị sang mã định danh',['Hiển thị','Identifier'],[[label,case] for case,label in DISPLAY.items()],widths=[40,215],wide=True)
    locked=json.loads((R/'FINAL_LOCK.json').read_text())
    table('SelectedBaseline theo thẩm định từng kịch bản',['Case','Ứng viên','m','λ','Mean test score'],[[DISPLAY[case],record['selected']['name'],str(record['selected'].get('m','-')),str(record['selected'].get('lambda','-')),num(float(main[main.case==case].baseline_score.iloc[0]))] for case,record in locked['baselines'].items()],widths=[25,120,25,25,60],wide=True)
    table('63 phép so chính sau rà soát',['Case','DRL','Mean','Δ','CI 95%','p Holm','Diễn giải'],[[DISPLAY[r.case],r.algorithm,num(r.mean_score),num(r.delta),f'[{num(r.ci_lo)}; {num(r.ci_hi)}]',pvalue(r._asdict()),L[r.label]] for r in main.itertuples()],widths=[25,23,30,30,60,38,49],wide=True,source='Raw-derived corrected table;NA retains conservative Holm slot')
    score=metrics[(metrics.metric=='score')&metrics.policy.isin(['PPO','DQN','DDQN3'])]
    table('Độ phân tán điểm theo hai trục',['Case','DRL','Mean','SD seed','SD workload-mean'],[[DISPLAY[r.case],r.policy,num(r.mean),num(r.sd_training_seed),num(r.sd_workload_of_seed_mean)] for r in score.itertuples()],widths=[35,30,55,60,75],wide=True)
    orientation(False)
    heading('Phụ lục B. Thay đổi giao thức giữa hai bộ')
    table('Khác biệt giao thức, không phải đối chứng kiểm soát',['Thành phần','Bộ cũ','Bộ mới'],[
      ['Observation','55 chiều với 5 node','58 chiều, thêm thời gian còn lại và tuổi dispatcher'],['Budget chính','100.000 step, trục riêng 20k/50k/300k','1M sau pilot, giữ trục riêng'],
      ['Hyperparameter','γ = 0,90. DQN: lr = 5×10⁻⁴, target = 500','γ = 0,99. DQN: lr = 10⁻⁴, target = 2.000'],['Tuning DRL','4 ứng viên × 3 case đại diện × 3 seed, 20.000 step','12 ứng viên × 3 case đại diện × 3 seed, 1 triệu step'],
      ['Baseline grid','12 luật cố định và 30 luật tinh chỉnh','12 luật cố định và 56 luật tinh chỉnh'],['Panel đánh giá','Seed train 0-9. 200 workload, seed 30000-30199','Seed train 2000-2009. 500 workload, seed 90000-90499'],
      ['Thống kê','Kiểm định t theo seed. CI chéo seed/workload. Đã xem test lịch sử','Cùng cấu trúc. Đính chính kiểm định suy biến'],['Chi phí','67,26 triệu step','1.622,10 triệu step, không gồm phần mở rộng']],widths=[45,100,110],wide=True)
    orientation(False)
    paragraph('Ngân sách, gamma và véc-tơ quan sát cùng thay đổi giữa hai bộ, nên không quy cải thiện cho một yếu tố riêng. Bộ cũ được giữ làm mốc lịch sử và tham khảo trình bày. Bảng thay đổi giao thức không phải đối chứng kiểm soát để suy luận nhân quả.')
    heading('Phụ lục C. Các phép so bổ sung theo chiều chênh lệch')
    paragraph('Trong các hàng estimate_noise và estimates_sigma, σ là độ lệch chuẩn của nhiễu Gaussian trong miền logarit. Thời gian thực thi quan sát được nhân với một hệ số lognormal có trung bình 1, còn log F được cộng nhiễu và chặn không vượt 0 trước khi chuẩn hóa f_rel. Nhiễu gắn với tác vụ hiện tại nên các chính sách nhận cùng nhiễu, không phụ thuộc hàng đợi hoặc quyết định riêng. Nó tác động lên thông tin ước lượng, không thay bằng nhiễu vật lý của mạch. Δ dương ở estimate_noise nghĩa là hơn đối chứng cùng điều kiện nhiễu, không chứng minh nhiễu làm tác nhân tốt hơn bản không nhiễu.')
    paragraph('Hệ số speed_uniform nhân D1CPS của mọi nút, nên thời gian thực thi trong (3) chia cho hệ số đó. Thời điểm đến không đổi, vì vậy hàng đợi và phần thưởng vẫn có thể thay đổi. relative_hanoi_slow2 giảm D1CPS Hanoi còn một nửa, còn relative_washington_fast2 tăng D1CPS Washington gấp đôi. quality_static nhân lỗi một qubit, hai qubit và đọc kết quả, có chặn tại 0,5, không nhân trực tiếp F. quality_drift_x2 tăng đôi các lỗi này từ nửa sau phiên. Các nhóm còn lại đổi cường độ đến, số tác vụ, giới hạn độ rộng hoặc dùng tác vụ đến theo cụm. Với stress, Δ so mô hình Base giữ nguyên với đối chứng giữ nguyên hoặc tinh chỉnh lại. Các hàng speed_retraining so mô hình huấn luyện lại với heuristic cùng tốc độ, không phải phép đo riêng lợi ích huấn luyện lại so với chính tác nhân giữ nguyên.')
    source_map=json.loads((A/'AUXILIARY_CONTRAST_MAP.json').read_text())
    rows=[]
    for index,(r,mapping) in enumerate(zip(aux.itertuples(),source_map),1):
        assert r.algorithm==mapping['algorithm'] and r.variant==str(mapping['variant'])
        mode='Frozen' if mapping['treatment_origin']==['main'] else 'Train lại 1M'
        control={'validation_retuned_baseline':'BL retuned','frozen':'BL frozen','retuned':'BL retuned','full_agent_same_seed':'Agent đầy đủ, cùng seed','gamma0.9_same_seed':'Cùng agent, γ = 0,90'}.get(r.control,str(r.control))
        rows.append([str(index),f'{r.study}/{r.variant}',f'{DISPLAY[r.case]}/{r.algorithm}',control,mode,num(r.delta),num(r.p_holm),'>0,005' if r.delta>=.005 else ('<-0,005' if r.delta<=-.005 else '|Δ|<0,005')])
    table('195 phép so, mỗi hàng có 10 seed và 500 workload',['STT','Họ/biến thể','Case/DRL','Reference','Mode','Δscore','pHolm','Độ lớn'],rows,widths=[14,65,32,42,30,25,25,22],wide=True)
    orientation(False)
    paragraph('Nếu đối chứng là tác nhân, bảng truy vết ghi mô hình và seed ghép cặp. Loại bỏ thành phần/đặc trưng dùng tác nhân đầy đủ ở cùng kịch bản và seed. Gamma dùng cùng thuật toán với γ = 0,90. Các họ hiệu chỉnh có số phép so riêng như Mục 7.2. STT chỉ dùng tra bảng, không phải thứ tự chọn kết quả. BL retuned là đối chứng tinh chỉnh lại, còn BL frozen là đối chứng giữ nguyên.')
    heading('Phụ lục D. Mục tiêu học và các đường học')
    orientation(True)
    equation(14,'Trong (14), s, a, r và s′ là quan sát, hành động, phần thưởng và quan sát kế tiếp của mẫu kinh nghiệm. d báo kết thúc phiên, θ là tham số mạng chính và θ⁻ là tham số mạng mục tiêu. A(s′) là tập hành động khả thi. y là mục tiêu DQN, Q là giá trị hành động. Nhóm thích nghi mục tiêu DQN [6] với mặt nạ khả thi. Đây không phải chỉ số độ trung thực. Nhánh kết thúc phiên và mục tiêu học có test độc lập.')
    equation(15,'Trong (15), k là độ dài n-step thực tế, giảm khi chạm cuối phiên. R_t^k là tổng phần thưởng chiết khấu, a* do mạng chính chọn trong tập khả thi của trạng thái kế, còn mạng mục tiêu định giá hành động đó. Phân tách chọn/định giá theo Double DQN [7], mục tiêu nhiều bước theo Sutton và Barto, Chương 7 [13]. DDQN3 ghép ba bước với Dueling, không tái hiện đầy đủ Rainbow.')
    equation(16,'Trong (16), V(s) là giá trị trạng thái, A(s,a) là hàm lợi thế, M là số hành động chọn nút và b chạy từ 1 đến M. Trừ lợi thế trung bình giải quyết bất định của phân rã V/A theo Wang và cộng sự, Mục 3, công thức (9) [8]. Phép kết hợp và mặt nạ theo triển khai của nhóm. A(s,a) khác tập hành động khả thi A(s).')
    equation(17,'Trong (17), θ là tham số chính sách, t là chỉ số mẫu, s_t/a_t là quan sát/hành động. π_θ/π_old là chính sách mới/cũ. ρ_t là tỉ số xác suất, g_t là tỉ số sau chặn với ngưỡng ε = 0,2. A_est,t là lợi thế ước lượng, E_batch là trung bình lô mẫu. L_clip theo PPO [4, Mục 3, công thức (7)], bổ sung mặt nạ [5], không phải mục tiêu MAPPO.')
    orientation(False)
    paragraph('Các hình sau được dựng lại từ 630 curve.csv. PPO là nhãn MaskablePPO. Những kịch bản dùng hàm phần thưởng khác nhau có thang điểm riêng, không gộp thành một mục tiêu chung. Trung bình và SD đã được đối chiếu bảng tổng hợp.')
    groups=curves()
    for index,(name,cases) in enumerate(groups,1):
        paragraph(f'Hình {index}. Đường học trên validation theo nhóm '+{'width':'độ rộng mạch','nodes':'số node','tasks':'số tác vụ','rate':'cường độ đến','budget':'ngân sách huấn luyện','interaction':'tương tác tải và tài nguyên','reward':'hàm mục tiêu'}[name]+'.',True)
        doc.add_picture(str(A/'figures'/f'validation_{name}.png'),width=Mm(168))
        picture=doc.paragraphs[-1];picture.paragraph_format.first_line_indent=Mm(0);picture.alignment=WD_ALIGN_PARAGRAPH.CENTER;picture.paragraph_format.keep_with_next=True
        paragraph('Đường là điểm thẩm định trung bình của 10 seed, vùng tô là ±1 SD giữa seed. Đây không phải CI hoặc đường học trên tập đánh giá. Trục x tính bằng nghìn bước môi trường.')
    heading('Phụ lục E. Truy vết và tái lập')
    paragraph('Dữ liệu gốc của bộ chính, phân tích bổ sung và ngoài miền giữ tại results. Bảng ban đầu nằm ở results_summary/rebuild_20261123_mqt_v3. Bảng tính lại và đính chính nằm ở results_summary/report_review_20261202/recomputed. RAW_AUDIT.json ghi hash đầu vào, fingerprint, lựa chọn cấu hình và sai số đối chiếu. WIDTH7_BEHAVIOR.json ghi phạm vi chạy lại hành vi. AUXILIARY_CONTRAST_MAP.json ghi seed, ngân sách và đối chứng từng phép so. Hash dài và đường dẫn mô hình đầy đủ được giữ trong bảng kê.')
    paragraph('Trong bảng chỉ số, Bộ kiểm Aer mới tương ứng scripts/rebuild_mqt_aer_probe.py và Bộ kiểm Aer cũ tương ứng scripts/repair_quantum.py. Các tên hàm env trong bảng thuộc src/env.py.')
    paragraph('Tái lập cần đúng dữ liệu, hiệu chuẩn, mã thực thi và mô hình. Quy trình là khôi phục bằng chứng, kiểm hash/khóa, tính lại bảng từ dữ liệu gốc, dựng DOCX và render. Kiểm hash khác với chạy lại mô hình. Đã kiểm kích thước đầu vào của 630 checkpoint, nhưng chỉ kiểm hành vi có mục tiêu cho 10 PPO W7 cùng các lần nạp thử đã ghi. Trọng số ngoài miền khớp bộ chính. Các bước này không chứng minh tương đương toàn bộ QSimPy hoặc tính đúng vật lý của hệ số 19,95.')
    paragraph('Nhóm đã thực sự chạy QSimPy [12] và simulator nội bộ trên ba ca kiểm/chín tác vụ không thử lại, dùng cùng thời điểm đến, thời gian phục vụ và cách phân bổ. Thời điểm bắt đầu, kết thúc, thời gian chờ và thực thi khớp trong sai số 10⁻¹². Hai hệ vẫn khác ở thử lại, môi giới tài nguyên, sinh tác vụ và phần thưởng. Phạm vi này rộng hơn đọc mã nhưng chưa phải đối chiếu toàn bộ môi trường.')
    # Apply TNR13 to every normal run, cell and header/footer; math font stays mathematical.
    def format_paragraph(p,in_table=False):
        if in_table:p.paragraph_format.first_line_indent=Mm(0)
        for run in p.runs:
            run.font.name='Times New Roman';run.font.size=Pt(13)
            rpr=run._r.get_or_add_rPr();fonts=rpr.find(qn('w:rFonts'))
            if fonts is not None:
                for key in ['ascii','hAnsi','eastAsia','cs']:fonts.set(qn('w:'+key),'Times New Roman')
    for p in doc.paragraphs:
        format_paragraph(p)
        for node in p._p.findall('.//w:t',NS):
            if node.text:node.text=txt(node.text)
    for t in doc.tables:
        for row in t.rows:
            for cell in row.cells:
                for p in cell.paragraphs:format_paragraph(p,True)
    for section in doc.sections:
        for part in [section.header,section.footer]:
            for p in part.paragraphs:
                format_paragraph(p);p.paragraph_format.first_line_indent=Mm(0)
    for root in [doc._element]+[part._element for section in doc.sections for part in [section.header,section.footer]]:
        for run in root.findall('.//w:r',NS):
            props=run.find('w:rPr',NS)
            if props is None:props=OxmlElement('w:rPr');run.insert(0,props)
            for tag in ['w:sz','w:szCs']:
                size=props.find(tag,NS)
                if size is None:size=OxmlElement(tag);props.append(size)
                size.set(qn('w:val'),'26')
            for node in run.findall('w:t',NS):
                if node.text:node.text=txt(node.text)
    for m in doc._element.findall('.//m:oMath',NS):
        for run in m.findall('.//m:r',NS):
            token=run.find('m:t',NS)
            if token is not None and token.text=='*':
                math_props=run.find('m:rPr',NS)
                if math_props is None:math_props=OxmlElement('m:rPr');run.insert(0,math_props)
                literal=OxmlElement('m:nor');literal.set(qn('m:val'),'1');math_props.append(literal)
            props=run.find('w:rPr',NS)
            if props is None:props=OxmlElement('w:rPr');run.insert(0,props)
            size=OxmlElement('w:sz');size.set(qn('w:val'),'26');props.append(size)
            fonts=OxmlElement('w:rFonts');fonts.set(qn('w:ascii'),'TeX Gyre Termes Math');fonts.set(qn('w:hAnsi'),'TeX Gyre Termes Math');props.append(fonts)
    # ECMA math runs require m:rPr before w:rPr; normal text excludes script/style.
    for run in doc._element.findall('.//m:r',NS):
        math_props=run.find('m:rPr',NS);word_props=run.find('w:rPr',NS)
        if math_props is not None:
            run.remove(math_props);run.insert(0,math_props)
            if math_props.find('m:nor',NS) is not None:
                for child in list(math_props):
                    if child.tag in [qn('m:scr'),qn('m:sty')]:math_props.remove(child)
        if word_props is not None:
            run.remove(word_props);run.insert(1 if math_props is not None else 0,word_props)
            for tag in ['w:rFonts','w:sz','w:szCs']:
                for child in word_props.findall(tag,NS):word_props.remove(child)
            fonts=OxmlElement('w:rFonts')
            for name in ['ascii','hAnsi','eastAsia','cs']:fonts.set(qn('w:'+name),'TeX Gyre Termes Math')
            word_props.insert(0,fonts)
            for tag in ['w:sz','w:szCs']:
                size=OxmlElement(tag);size.set(qn('w:val'),'26');word_props.append(size)
    settings=doc.settings.element
    for font in settings.findall('.//m:mathFont',NS):font.set(qn('m:val'),'TeX Gyre Termes Math')
    update=OxmlElement('w:updateFields');update.set(qn('w:val'),'true');settings.append(update)
    doc.save(OUT)
    assert len(Document(OUT)._element.findall('.//m:oMath',NS))==17
    atomic_json(manifest_path,{'report':report_name,'sha256':sha(OUT),'input_hashes':INPUTS,
              'input_docx_hashes':{str(p.relative_to(ROOT)):sha(p) for p in [OLD,NEW]},'tables':TABLES,'native_equations':EQUATIONS,
              'font':'Times New Roman13;mathCambriaMath13','rendered':False,'script_sha256':sha(Path(__file__))})
    print('Built',OUT,'tables',len(doc.tables),'equations',len(EQUATIONS))


if __name__=='__main__':main()
