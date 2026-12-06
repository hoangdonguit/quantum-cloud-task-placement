# SOURCE_MAP - Task Placement Policies: Heuristics versus Deep Reinforcement Learning

- **main_corrected**: [comparison.csv](../../results_summary/report_review_20261202/recomputed/primary/comparison.csv). Source/reference: `scripts/export_current_tables.py`. Main63 current statistics.
- **evidence_v2**: [NT409_evidence_for_editing_20261203_v2.zip](../../results_summary/evidence_inventory_20261203_v2/NT409_evidence_for_editing_20261203_v2.zip). Source/reference: `results_summary/evidence_inventory_20261203_v2/README.md`. Corrected editing evidence, historical audit scope.
- **extension_v3**: [NT409_extension_v3_audited_20261205.zip](../../results_summary/extension_v3_audit_20261205_v1/NT409_extension_v3_audited_20261205.zip). Source/reference: `results_summary/extension_v3_audit_20261205_v1/verify_artifacts.py`. Short Expanded120 and long1M, Aer636, diagnostics.
- **highload_v4b**: [NT409_highload_v4b_audited_20261205.zip](../../results_summary/extension_v4b_audit_20261205_v1/NT409_highload_v4b_audited_20261205.zip). Source/reference: `results_summary/extension_v4b_audit_20261205_v1/verify_saved.py`. Highload500k, paired evaluation.
- **final_analysis**: [FINAL_ANALYSIS_CHECK.md](../../results_summary/final_analysis_check_20261205_v1/FINAL_ANALYSIS_CHECK.md). Source/reference: `results_summary/final_analysis_check_20261205_v1/analyze_saved.py`. Actor checkpoints v3/v4b and posthoc target-specific Aer.
- **release_word**: [NT409_Project6_Report_20261206.docx](../../docs/current/NT409_Project6_Report_20261206.docx). Source/reference: `docs/current/README.md`. Official release06/12; exact Downloads bytes.
- **demo**: [index.html](../../docs/current/demo/index.html). Source/reference: `scripts/check_current_demo.cjs`. Replay main, no runtime inference.
- **release_pdf**: [NT409_Project6_Report_20261206.pdf](../../docs/current/NT409_Project6_Report_20261206.pdf). Source/reference: `docs/latex/README.md`. Exact PDF member extracted from validated incoming ZIP.
- **latex**: [main.tex](../../docs/latex/main.tex). Source/reference: `docs/latex/README.md`. XeLaTeX source and graphics.

Các ZIP evidence và raw/checkpoint không nằm trong source clone. Ba ZIP có trong gói bàn giao local, không coi clone Git tự đủ tái lập. CSV đính chính, bảng mở rộng và nguồn LaTeX nằm trong Git theo COMMIT_FILES. [Archive index được giữ trong Git](../../docs/history/ARCHIVE_INDEX.md). Không cần MOVED_FILES.csv local lớn để tìm báo cáo đã bị thay thế.

Luồng dựng demo hiện hành: render_release_demo.py đọc replay và các CSV, không inference. check_release_numbers.py kiểm các số hiển thị. Builder và checker Word cũ đã archive. Source khoa học, raw và lock giữ nguyên, kể cả tham chiếu báo cáo tại thời điểm lịch sử. Không gộp các họ Holm hoặc thay khóa Aer Perth bằng phân tích hậu kiểm Nairobi.
