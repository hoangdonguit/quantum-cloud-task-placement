"""Check maintained handoff links and artifact paths without model inference.

Historical Markdown, binary DOCX internal hyperlinks, and browser layout are
outside this check. Output is printed as JSON; optional --out writes a new file.
"""
import argparse
import json
import re
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
DOCUMENTS = [
    'README.md', 'docs/HANDOFF.md', 'docs/DEMO_GUIDE.md',
    'docs/REPOSITORY_LAYOUT.md', 'docs/history/README.md',
    'docs/current/README.md', 'docs/current/HANDOFF.md',
    'docs/current/DEMO_GUIDE.md', 'docs/history/ARCHIVE_INDEX.md', 'docs/latex/README.md',
    'results_summary/handoff_cleanup_20261205/SOURCE_MAP.md',
    'results_summary/handoff_cleanup_20261205/CLEANUP_REPORT.md',
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--source-only', action='store_true', help='Skip explicitly external raw roots and ignored evidence ZIPs in a source clone')
    args = parser.parse_args()
    missing = []
    optional = {item['artifact'] for item in json.loads((ROOT / 'results_summary/handoff_cleanup_20261205/SOURCE_MAP.json').read_text())['sources'] if not item.get('required_in_source_clone', True)}
    count = 0
    for name in DOCUMENTS:
        path = ROOT / name
        if not path.is_file():
            missing.append({'source': name, 'target': name})
            continue
        for target in re.findall(r'!?\[[^\]]*\]\(([^\n]+?)\)', path.read_text()):
            target = target.strip().strip('<>')
            if target.startswith(('http:', 'https:', 'mailto:', '#')):
                continue
            target = unquote(target.split('#')[0])
            count += 1
            resolved = (path.parent / target).resolve()
            if args.source_only and resolved in { (ROOT / n).resolve() for n in optional }: continue
            if not resolved.exists():
                missing.append({'source': name, 'target': target})
    mapping = json.loads((ROOT / 'results_summary/handoff_cleanup_20261205/SOURCE_MAP.json').read_text())
    for item in mapping['sources']:
        for field in ['artifact', 'entry_or_reference', 'raw_or_source_root']:
            if args.source_only and (field == 'raw_or_source_root' or (field == 'artifact' and item['artifact'] in optional)): continue
            count += 1
            if not (ROOT / item[field]).exists():
                missing.append({'source': item['name'], 'target': item[field]})
    result = {'passed': not missing, 'checked_links_and_paths': count,
              'missing': missing, 'source_only': args.source_only, 'scope': 'Maintained Markdown and source-map paths only; not historical links, DOCX hyperlinks or browser visual review'}
    if args.out:
        if args.out.exists():
            raise FileExistsError(args.out)
        args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if missing:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
