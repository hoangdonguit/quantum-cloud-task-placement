"""Finalize metadata and ZIP, verify extraction/checksums. No experiment execution."""
from pathlib import Path
import argparse,datetime,hashlib,json,re,shutil,subprocess,sys,zipfile
import pandas as pd

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--repo',type=Path,required=True);parser.add_argument('--bundle',type=Path,required=True);args=parser.parse_args();root=args.repo.resolve();out=args.bundle.resolve();old=root/'results_summary/evidence_inventory_20261203_v1';meta=out/'metadata'
    # Confirm repro output, old inventory, reports, raw/protocols unchanged.
    additions=['gamma_contrast_provenance','aer36_selection_pairs','aer36_selection_rules_long','aer36_selection_summary','priority_tails_comparison_long','priority_tails_comparison_wide','retrained_vs_frozen_existing_raw','retrained_frozen_seed_provenance','retrained_frozen_workload_fingerprints','cost_same_scope']
    for name in additions:assert sha(out/'tables'/f'{name}.csv')==sha(out/'reproduction_check/tables'/f'{name}.csv'),name
    for name,h in json.loads((old/'INVENTORY_MANIFEST.json').read_text())['files_sha256'].items():assert sha(old/name)==h,name
    for _,row in pd.read_csv(old/'documents.csv').iterrows():assert sha(root/row.path)==row.sha256,row.path
    ledger=json.loads((meta/'SOURCE_PATHS.json').read_text())
    # Generated staging paths are not durable source locations. Use actual raw input manifest.
    for item in ledger['sources']:
        if '/generated_final/' in item['repo_source']:
            source=old/Path(item['bundle_path']).name
            if source.exists() and sha(source)==item['sha256']:item['repo_source']=str(source.relative_to(root))
            else:
                item['repo_source']=None;item['derivation']='scripts/generate_additional_tables.py';item['source_manifest']='metadata/SOURCE_INPUTS.json'
    for path in (out/'current_tables_verified').rglob('*'):
        if path.is_file():
            destination=meta/'current_tables'/path.relative_to(out/'current_tables_verified');destination.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,destination)
    shutil.copy2(out/'entrypoint_checks/CHECKS.json',meta/'ENTRYPOINT_CHECKS.json')
    for name in ['scripts/export_current_tables.py','scripts/build_current_report.py']:
        source=root/name;destination=out/'scripts'/Path(name).name;shutil.copy2(source,destination);ledger['sources'].append({'bundle_path':str(destination.relative_to(out)),'repo_source':name,'sha256':sha(source),'role':'Current table entrypoint / guarded historical builder, no report generated'})
    # Remove old v1 state assertions that do not describe v2's authorized CLI/doc changes.
    p=out/'AUDIT_STATUS.md';s=p.read_text().replace('Thư mục này là đầu ra mới của lượt kiểm kê. Không sửa báo cáo, code thực nghiệm, dữ liệu gốc, protocol, checkpoint hoặc lock.','Đây là phiên bản v2, tiếp nối v1 được giữ nguyên. Không sửa báo cáo, code thực nghiệm, dữ liệu gốc, protocol, checkpoint hoặc lock. Có bổ sung CLI xuất bảng và guard cho builder lịch sử, cùng hướng dẫn README.');s=s.replace('`GIT_STATUS_BEFORE.txt` ghi trạng thái đầu lượt.','Trạng thái Git của lượt kiểm kê đầu được lưu ngoài gói tại results_summary/evidence_inventory_20261203_v1/GIT_STATUS_BEFORE.txt.');p.write_text(s)
    # Replace old rendered cost blanks with explicit editorial status.
    p=out/'EXISTING_RESULTS.md';s=p.read_text();start=s.index('| Phạm vi | Bộ cũ - số job');end=s.index('Nguồn raw metadata:',start)
    table='''| Phạm vi | Bộ cũ | Bộ mới |
|---|---|---|
| Main | 630 job, 65,10 triệu bước | 630 job, 551,10 triệu bước |
| Tuning DRL | 108 job, 2,16 triệu bước | 324 job, 324 triệu bước |
| Main + tuning | 738 job, 67,26 triệu bước | 954 job, 875,10 triệu bước |
| Pilot ngân sách | Chưa kiểm kê đầy đủ cùng phạm vi; không điền 0 | 27 job, 27 triệu bước |
| Auxiliary | Đã có nghiên cứu bổ sung, chưa hạch toán đầy đủ cùng phạm vi | 720 job, 720 triệu bước |
| Main + tuning + pilot + auxiliary | Chưa kiểm kê đầy đủ cùng phạm vi | 1.701 job, 1.622,10 triệu bước |
| Extension rút gọn mới | Không áp dụng - thiết kế mới của rebuild | 25 job, 1,2288 triệu bước |
| Expanded mới, chưa evaluation | Không áp dụng - thiết kế mới của rebuild | 120 job, 5,89824 triệu bước |

Không có số liệu được xác minh khác với không áp dụng và khác với chưa kiểm kê. Trong các ô bộ cũ chưa kiểm kê, không có bằng chứng cho giá trị 0. Bộ cũ đã có OOD, ablation, gamma bổ sung, speed sensitivity và Aer, giữ riêng các nguồn đó.

''';s=s[:start]+table+s[end:];p.write_text(s)
    # Plain-language spacing for new brief, without changing identifiers or paths.
    replacements={'30–40trang':'30–40 trang','62trang':'62 trang','195phép':'195 phép','12heuristic':'12 heuristic','3DRL':'3 DRL','10seed':'10 seed','21case':'21 case','3bảng':'3 bảng','5policy':'5 policy','4case':'4 case','7họ':'7 họ','3panel':'3 panel','4quy':'4 quy','18cặp':'18 cặp','7hình':'7 hình','trang Word':'trang Word','0,005, không':'0,005, không','20/22thắng':'20/22 thắng','đều ghi0,90':'đều ghi 0,90','đọc0,90':'đọc 0,90','khoảng32–39trang':'khoảng 32–39 trang','đúng21':'đúng 21','6metric':'6 metric','72hàng':'72 hàng','wide12hàng':'wide 12 hàng','3DRL×4case×6metric':'3 DRL × 4 case × 6 metric','giữ13':'giữ 13','6.000hàng':'6.000 hàng','toàn bộCSV':'toàn bộ CSV','SD10seed':'SD 10 seed','mean±SD10seed':'mean ± SD 10 seed','phép so×':'phép so × ','seed×':'seed × ','1M bước':'1M bước'}
    for name in ['AUDIT_STATUS.md','EXISTING_RESULTS.md','PROPOSED_RUNS.md','REPORT_EDITING_BRIEF.md']:
        p=out/name;s=p.read_text()
        for a,b in replacements.items():s=s.replace(a,b)
        p.write_text(s)
    # Metadata: versions actually used for this data-only analysis.
    import importlib.metadata
    versions={name:importlib.metadata.version(name) for name in ['numpy','pandas','scipy','python-docx','lxml']}
    (meta/'ANALYSIS_VERSION.json').write_text(json.dumps({'python':sys.version,'packages':versions,'git_head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip(),'uncommitted_source_state':'Source ledger SHA256 defines this working-tree version; git HEAD alone is insufficient','no_new_experiment':True,'no_docx_pdf_edit_or_render':True},ensure_ascii=False,indent=2)+'\n')
    (meta/'REPRODUCTION_CHECK.json').write_text(json.dumps({'supplementary_tables_byte_identical':additions,'v1_files_unchanged':True,'reports_unchanged':True,'scope':'Saved-data analysis rerun only; no inference, model loading, Aer or training','out_directory_removed_after_check':True},indent=2)+'\n')
    (meta/'SOURCE_PATHS.json').write_text(json.dumps(ledger,ensure_ascii=False,indent=2)+'\n')
    readme='''# NT409 - gói bằng chứng biên tập, phiên bản v2

Gói này dành cho ChatGPT/nhóm biên tập báo cáo. Không phải gói tái lập toàn bộ training. Không chứa checkpoint, hàng triệu raw row, DOCX hoặc PDF. Không có thực nghiệm/evaluation/inference mới trong lượt đóng gói. Chỉ tính bảng từ raw đã lưu. DOCX/PDF hiện hành giữ nguyên byte.

## Đọc theo thứ tự

1. AUDIT_STATUS.md: phân loại bằng chứng, đính chính gamma, W7, phạm vi kiểm raw/metadata/inference đã có.
2. EXISTING_RESULTS.md: số liệu và các đoạn giải thích dùng khi biên tập, gồm Aer đối chứng cố định và tail latency.
3. REPORT_EDITING_BRIEF.md: đề cương 30–40 trang tham khảo, giữ font13, nguồn công thức và kết quả bất lợi/N/A. Chưa áp dụng vào Word.
4. PROPOSED_RUNS.md: không cần chạy mới để điền các bảng đang có; hai chẩn đoán nhỏ chỉ là tùy chọn.

## Nguồn hiện hành và lịch sử

- Kết quả chính hiện hành: **22 cao hơn / 20 thấp hơn / 20 chưa bác bỏ / 1 không kiểm định**. tables/comparisons_all.csv và metadata/current_tables/ là số đính chính. p_for_holm=1 chỉ là slot bảo thủ cho kiểm định suy biến, không phải p-value hợp lệ. CI chưa hiệu chỉnh, p_Holm hiệu chỉnh riêng theo phạm vi; không nói các họ độc lập thống kê.
- Nguồn repo hiện hành: results_summary/report_review_20261202/recomputed/. Entry point an toàn: scripts/export_current_tables.py, kiểm raw SHA và từ chối count/schema/Holm sai.
- Nguồn lịch sử: results_summary/rebuild_20261123_mqt_v3/ và DOCX trước chỉnh lý giữ số/quy ước cũ. Các summarize CLI lịch sử và pipeline rebuild_full.py vẫn phục vụ tái lập lịch sử. Không dùng chúng để thay bảng hiện hành. build_current_report.py yêu cầu cờ --acknowledge-historical-statistics để tránh dùng nhầm. Không chạy builder trong gói này để biên tập trực tiếp.
- Gamma auxiliary so 0,95/0,99 với 0,90, cả hai nhánh từ auxiliary, không so với main0,99. tables/gamma_contrast_provenance.csv có đủ60cặp seed/raw-ID. Không thay số delta/CI/p vì lỗi v1 chỉ là diễn giải.
- Aer:360 cấu hình lịch sử;72 cấu hình bổ sung/60 sau loại Bell topology trùng;36 cấu hình MQT/18cặp chọn backend.72hàng trong aer36_selection_rules_long là18cặp×4quy tắc, không phải panel72 lịch sử. Hai proxy và luônPerth cùng17/18, không chứng minh proxy hơn luật cố định.
- Tail: mean p95/p99 theo từng episode rồi lấy trung bình; không phải quantile toàn bộ task. Không có metric-specific significance test trong bảng tail mới.
- 12retrained–frozen là hậu kiểm mô tả, không thêm p/Holm/nhãn thắng vào main63 hoặc các họ cũ. Same evaluation env/HP/budget nhưng khác driver origin; xem caveat trong JSON.

## Bố cục và bảng ưu tiên

- tables/: toàn bộ bảng CSV cho báo cáo, không có per-task/per-workload raw hàng triệu dòng. Gồm matrix21×15, main/external/auxiliary, metrics/SD/tails, chi phí, ba panel Aer, gamma-ID và retraining provenance.
- metadata/prior_audit/: RAW_AUDIT.json, WIDTH7_BEHAVIOR.json, kiểm tensor630, reduced raw audit, arbiter và sửa Holm trước đó. Đây là bằng chứng kiểm trước; không nói đã replay630model trong lượt này.
- metadata/protocols/: bản sao nguyên byte của protocol/lock/selection cần truy nguồn. AUX_LOCK khá dài do lặp cấu hình, không phải dữ liệu raw và nén ZIP tốt.
- metadata/RETRAINED_FROZEN_PROVENANCE.json:120cặp model-seed, reward/HP/condition/driver/modelSHA. tables/retrained_frozen_workload_fingerprints.csv:12×500fingerprint chung, áp dụng cho cả10seed/hai nhánh đã kiểm.
- metadata/SOURCE_INPUTS.json: raw/JOB/source hash đọc bởi script bổ sung. metadata/SOURCE_PATHS.json: nguồn repo và SHA cho file sao chép, hoặc derivation/source_manifest cho bảng sinh mới. MANIFEST.json: SHA của toàn bộ nội dung gói.
- figures/: bảy hình validation learning curve đã có, không mới vẽ. CSV learning_curves_validation_mean_sd đi kèm.
- scripts/: script phân tích dữ liệu đã lưu, guard/export checker. metadata/source_reference/ là bản đọc tham khảo; một số audit lịch sử có output cố định, KHÔNG chạy chúng để tránh ghi vào lịch sử.

Các bảng then chốt: aer36_selection_summary/pairs/rules_long; priority_tails_comparison_long/wide; gamma_contrast_provenance; retrained_vs_frozen_existing_raw; retrained_frozen_seed_provenance; cost_same_scope. Bốn tài liệu Markdown tự đủ để hiểu kết luận, CSV dùng đối chiếu chi tiết.

## Kiểm checksum và tái tạo

Giải nén ZIP vào thư mục mới. Chạy từ gốc thư mục đã giải nén:

```bash
python scripts/verify_package.py .
```

Để tính lại các bảng bổ sung, cần repo NT409 đầy đủ artifact lịch sử ngoài gói và đúng dependency trong metadata/environment/. Thay đường dẫn repo nếu khác:

```bash
NT409_REPO=/home/xuandong/3_Quantum/Doan/quantum-cloud-task-placement
"$NT409_REPO/../../../miniforge3/envs/nt409-v2/bin/python" --version
```

Dòng minh họa interpreter tương đối trên không dùng để tái tạo; chọn Python3.12 có numpy/pandas/scipy theo metadata/ANALYSIS_VERSION.json, ví dụ interpreter đã kiểm tại máy nhóm:

```bash
NT409_PYTHON=/home/xuandong/miniforge3/envs/nt409-v2/bin/python
"$NT409_PYTHON" scripts/generate_additional_tables.py \\
  --repo "$NT409_REPO" --base-tables tables \\
  --out /tmp/nt409_evidence_v2_rebuilt
```

Output phải chưa tồn tại. Script chỉ đọc raw/config, không import simulator/agent/Aer. Script sao chép base tables và tính lại gamma/Aer selection/tails/retraining/cost; không tuyên bố tái tính toàn bộ CI lịch sử.12CI hậu kiểm được tính lại bootstrap5000 cùng seed. Gói này không đủ để tái tính từ raw khi không có repo/artifact: cần results/rebuild_20261123_mqt_v3/, results/rebuild_20261123_mqt_aux_v3/ và các đường nguồn trong SOURCE_INPUTS. Checkpoint không cần cho các phân tích này, nhưng cần nếu muốn inference, vốn ngoài phạm vi.

Trong repo, xuất bảng thống kê hiện hành sang thư mục mới bằng:

```bash
python scripts/export_current_tables.py --out /tmp/nt409_current_tables_v2
```

Lệnh này kiểm3.716raw hash và schema/Holm/count rồi xuất bảng đính chính, không chạy bootstrap/inference. Cần raw để kiểm hash; chỉ giải nén ZIP không đồng nghĩa tái lập mô hình.

## Giới hạn

Chưa xác thực phần cứng CLOPS/19,95; không có thêm QPU; Expanded120 chỉ training, chưa evaluation. Bộ lịch sử từng được xem test, workload seed mới không biến thành test mù. Không thể suy p99global từ các per-episode percentile. Không tuyên bố có backup ngoài máy. ZIP là gói bằng chứng để biên tập, không thay việc nhóm đọc duyệt Word và kiểm render sau khi sửa.
'''
    # Keep the supplied interpreter usable; remove a misleading illustrative relative command entirely.
    begin=readme.index('```bash\nNT409_REPO=');end=readme.index('```bash\nNT409_PYTHON=',begin)
    readme=readme[:begin]+'''Chọn Python3.12 có numpy/pandas/scipy theo metadata/ANALYSIS_VERSION.json. Ví dụ trên máy nhóm:\n\n'''+readme[end:]
    readme=readme.replace('NT409_PYTHON=/home/xuandong/miniforge3/envs/nt409-v2/bin/python','NT409_REPO=/home/xuandong/3_Quantum/Doan/quantum-cloud-task-placement\nNT409_PYTHON=/home/xuandong/miniforge3/envs/nt409-v2/bin/python')
    (out/'README.md').write_text(readme)
    # Delete only disposable staging/test copies created by this v2 job, never v1 or historical results.
    for name in ['generated','generated_verified','generated_complete','generated_final','reproduction_check','entrypoint_checks','current_tables_verified']:
        path=out/name
        if path.is_dir():shutil.rmtree(path)
    # Package only declared relevant material; local pre-guard backup stays outside ZIP.
    excluded={'build_current_report_before_guard.py'}
    files=[p for p in out.rglob('*') if p.is_file() and p.name not in excluded and p.suffix not in ['.zip'] and p.name not in ['MANIFEST.json','ZIP_CHECK.json','SHA256SUMS']]
    versions=json.loads((meta/'ANALYSIS_VERSION.json').read_text())
    manifest={'bundle_version':'evidence_inventory_20261203_v2','created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'analysis_versions':versions,'regeneration_command':'python scripts/generate_additional_tables.py --repo /path/to/repo --base-tables tables --out /new/output','external_dependencies':'Original repo raw/JOB/source listed in metadata/SOURCE_INPUTS.json; no checkpoints needed for saved-data tables','files':{str(p.relative_to(out)):sha(p) for p in sorted(files)}}
    (out/'MANIFEST.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n');files.append(out/'MANIFEST.json')
    zip_path=out/'NT409_evidence_for_editing_20261203_v2.zip'
    with zipfile.ZipFile(zip_path,'x',zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for p in sorted(files):z.write(p,p.relative_to(out))
    with zipfile.ZipFile(zip_path) as z:
        assert z.testzip() is None;assert set(z.namelist())=={str(p.relative_to(out)) for p in files};assert all(not name.startswith('/') and '..' not in Path(name).parts for name in z.namelist())
        for name,h in manifest['files'].items():assert hashlib.sha256(z.read(name)).hexdigest()==h,name
        # Extract to an empty directory and verify portable internal references and manifest.
        restore=out/'_zip_restore_check';restore.mkdir();z.extractall(restore)
    subprocess.run([sys.executable,str(restore/'scripts/verify_package.py'),str(restore)],check=True)
    reference_errors=[]
    for p in restore.glob('*.md'):
        for path in re.findall(r'`((?:tables|metadata|scripts|figures)/[^`\n]+)`',p.read_text()):
            # Ignore directory descriptions and repo source references explicitly outside the ZIP.
            if path.endswith('/') or '<' in path or ' ' in path:continue
            if not (restore/path).exists():reference_errors.append((p.name,path))
    assert not reference_errors,reference_errors
    check={'zip':zip_path.name,'sha256':sha(zip_path),'bytes':zip_path.stat().st_size,'files':len(files),'csv_files':sum(p.suffix=='.csv' for p in files),'zip_test_passed':True,'empty_directory_extraction_and_manifest_verified':True,'internal_backtick_path_errors':reference_errors,'v1_preserved':True,'reports_unchanged':True,'no_new_experiment':True,'scope':'Bundle integrity + saved-data/CLI checks, not full project training restore'}
    (out/'ZIP_CHECK.json').write_text(json.dumps(check,ensure_ascii=False,indent=2)+'\n');(out/'SHA256SUMS').write_text(sha(zip_path)+'  '+zip_path.name+'\n');shutil.rmtree(restore);print(json.dumps(check,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
