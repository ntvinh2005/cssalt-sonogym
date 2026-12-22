"""Render the shared benchmark and the additional cohort in separate Vietnamese tables."""
from pathlib import Path
import json,csv
base=Path(__file__).parent
def main():
    a=json.loads((base/'aggregate.json').read_text())
    with (base/'stage_metrics.csv').open() as f:
        r={(v['cohort'],v['model'],v['metric']):float(v['pooled']) for v in csv.DictReader(f)}
    names={'A':'V42 A (Scratch)','V34':'V34 lịch sử','V431':'V43.1 F','V44':'V44 SonoFormer-MT',
           'dual-small':'Dual + J-Long/E2, tập cũ','dual-expanded':'Dual + J-Long/E2, mở rộng',
           'refit-composed':'F7 học lại + J-Long/E2 mở rộng','frozen-transfer':'V34 đóng băng, nhánh cho ca mới'}
    def pct(x):return f'{100*x:.2f}'
    text=['# Kết quả theo giai đoạn','']
    for cohort,models in [('shared44',a['shared']),('additional33',{'frozen-transfer':a['expansion']})]:
        text+=['## '+('44 ca có chung tham chiếu' if cohort=='shared44' else '33 ca bổ sung, chỉ mô tả'), '']
        def table(labels,get):
            text.extend(['| Mô hình | '+' | '.join(labels)+' |','|---|'+'---:|'*len(labels)])
            for k in names:
                if k in models:text.append('| '+names[k]+' | '+' | '.join(str(v) for v in get(k,models[k]))+' |')
            text.append('')
        table(['F1 bề mặt 1 mm (%)','Có điểm trong 2 mm','Đúng phần','Thêm đúng bên','Thêm đúng số','Điểm đo chưa có số'],
              lambda k,v:[pct(r[cohort,k,'surface']),*[v['lumbar']['counts'][n] for n in ['measured','part_correct','side_correct_after_part','joint','measured_unnumbered']]])
        table(['Đúng thắt lưng (%)','Macro thắt lưng (%)','Số ca dưới 20 / 50 / 80%','Đúng toàn miền','Macro toàn miền (%)','Số ca dưới 20 / 50 / 80% toàn miền'],
              lambda k,v:[pct(r[cohort,k,'joint']),pct(v['lumbar']['macro']),' / '.join(map(str,v['lumbar']['below'])),
                         f"{v['full']['counts']['joint']}/{v['full']['counts']['den']}",pct(v['full']['macro']),' / '.join(map(str,v['full']['below']))])
        table(['Đúng phần khi đã đo (%)','Đúng bên TP/SAP đã đo (%)','Cùng đốt, F1 cặp (%)','Đúng số trên ô đã gán số (%)','Liên kết L5 đúng / có phát L5 / có L5 tham chiếu'],
              lambda k,v:[*[pct(r[cohort,k,n]) for n in ['part_given_measured','side_TP_SAP','unnamed_partition_F1','numbering_given_numbered']],' / '.join(map(str,v['l5']))])
        table(['TP P/R/F1 (%)','SAP P/R/F1 (%)','SP P/R/F1 (%)','Sacrum P/R/F1 (%)'],
              lambda k,v:[' / '.join(map(pct,c)) for c in v['classes']])
        if cohort=='additional33':text+=['Các nhóm theo nguồn gốc được xác định trước khi diễn giải điểm. Không có ca đã xác nhận trùng nguồn V34. Cả 33 khác mã nghiên cứu và dấu vân tay đã kiểm tra. Vì thiếu bảng liên kết người giữa các nguồn, 33/33 vẫn chưa xác định ở mức danh tính người. Nhóm xác nhận độc lập nghiêm ngặt có mẫu số 0.','']
    text+=['Các mẫu số điều kiện, chỉ số tích lũy và khoảng tin cậy ghép cặp có trong [stage_metrics.csv](stage_metrics.csv) và [paired_stages.csv](paired_stages.csv). Quy tắc chấm gom nhóm và liên kết đầu chuỗi được mô tả trong [README](README.md).','']
    (base/'STAGES.md').write_text('\n'.join(text))
if __name__=='__main__':main()
