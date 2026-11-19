"""Check current DOCX math/tables and the sensitivity table against existing CSV.
Requires lxml and python-docx from requirements-report.txt, plus pandas.
No rendering/field updates. --pdf optionally checks text/footer/TOC of an existing PDF;
visual acceptance and mathematical correctness of that PDF still require human review.
"""
import argparse
import hashlib
import json
import re
import subprocess
import tempfile
import unicodedata
import zipfile
from pathlib import Path

import pandas as pd
from docx import Document
from lxml import etree as E

ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / 'docs/release_20261118'
NS = {'w': 'http://schemas.openxmlformats.org/wordprocessingml/2006/main',
      'm': 'http://schemas.openxmlformats.org/officeDocument/2006/math'}


def normalize(text):
    return re.sub(r'\s+', '', unicodedata.normalize('NFKC', text)).replace('★', '*').replace('—', '-').replace('–', '-').replace('\u00ad', '')


def read_xml(path):
    with zipfile.ZipFile(path) as archive:
        return E.fromstring(archive.read('word/document.xml'))


def check_docx(report, reference, csv_path):
    current_xml = read_xml(report)
    baseline = json.loads(reference.read_text())
    current_math = current_xml.findall('.//m:oMath', NS)
    expected_math = baseline['math_c14n_exclusive_sha256']
    assert len(current_math) == len(expected_math) == 17
    for index, (expected, current) in enumerate(zip(expected_math, current_math), 1):
        actual = hashlib.sha256(E.tostring(current, method='c14n', exclusive=True)).hexdigest()
        assert actual == expected, ('Equation changed from independent historical reference', index)
    current = Document(report)
    assert len(current.tables) == len(baseline['tables_normalized']) == 22
    for index, (expected, table) in enumerate(zip(baseline['tables_normalized'], current.tables), 1):
        actual = [[normalize(cell.text) for cell in row.cells] for row in table.rows]
        assert actual == expected, ('Table content changed from historical reference', index)
    table = next(table for table in current.tables if len(table.rows) == 19 and len(table.columns) == 6 and 'Hệ số' in table.rows[0].cells[1].text)
    data = pd.read_csv(csv_path)
    assert len(data) == 18 and not data.isna().any().any()
    for row, expected in zip(table.rows[1:], data.itertuples(index=False)):
        shown = [cell.text.replace(',', '.').strip() for cell in row.cells]
        assert shown[:3] == [expected.case, f'{expected.speed_multiplier:g}', expected.policy]
        assert all(abs(float(value) - target) <= .5001e-6 for value, target in zip(shown[3:], [expected.score, expected.delta_vs_baseline, expected.mean_T]))
    return {'native_equations_unchanged': 17, 'table_contents_unchanged': 22, 'sensitivity_rows_verified': 18,
            'docx_sha256': hashlib.sha256(report.read_bytes()).hexdigest(), 'PDF_accepted': False}


def check_pdf(pdf, report):
    if not pdf.is_file():
        raise FileNotFoundError(f'PDF not found: {pdf}. Omit --pdf for DOCX-only checks.')
    with tempfile.TemporaryDirectory(prefix='nt409_pdf_check_') as temporary:
        text_path = Path(temporary) / 'pages.txt'
        subprocess.run(['pdftotext', '-layout', str(pdf), str(text_path)], check=True)
        pages = [page for page in text_path.read_text().split('\f') if page.strip()]
    for number, page in enumerate(pages, 1):
        assert re.findall(r'Trang\s+(\d+)\s*$', page) == [str(number)], ('Footer mismatch', number)
    # Read the current DOCX cached TOC instead of a stale render log; pagination may change.
    tree = read_xml(report)
    entries = 0
    for paragraph in tree.findall('.//w:sdt//w:p', NS):
        text = ''.join(paragraph.xpath('.//w:t/text()', namespaces=NS))
        match = re.match(r'^(\d+(?:\.\d+)*\s+.*?)\s*(\d+)$', text)
        if match:
            title, number = match.group(1), int(match.group(2))
            assert 1 <= number <= len(pages) and normalize(title) in normalize(pages[number - 1]), ('TOC mismatch', title, number)
            entries += 1
    return {'PDF_pages': len(pages), 'TOC_entries_checked': entries,
            'PDF_sha256': hashlib.sha256(pdf.read_bytes()).hexdigest(), 'PDF_accepted': False,
            'limit': 'Text/footer/TOC checks only; no visual or math acceptance.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--docx', type=Path, default=REPORT_DIR / 'NT409_Project6_ban_phat_hanh.docx')
    parser.add_argument('--reference', type=Path, default=ROOT / 'docs/reference/report_reference.json')
    parser.add_argument('--pdf', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = check_docx(args.docx, args.reference, ROOT / 'results_summary/release_20261118/speed_sensitivity_release.csv')
    if args.pdf:
        result.update(check_pdf(args.pdf, args.docx))
    encoded = json.dumps(result, indent=2, ensure_ascii=False)
    if args.output:
        args.output.write_text(encoded + '\n')
    print(encoded)


if __name__ == '__main__':
    main()
