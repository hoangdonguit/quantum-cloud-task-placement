"""Read-only progress display; use watch -n30 to follow quiet evaluation phases."""
import argparse
import datetime
import json
import time
from pathlib import Path


def auxiliary_labels(root):
    path = root/'AUX_LOCK.json'
    if not path.exists():return {}
    data = json.loads(path.read_text())
    labels = {}
    for comparison in data['comparisons']:
        prefix = '/'.join(str(comparison[key]) for key in ['study','variant','case'])
        for identity in comparison['treatment']:
            model = data['evaluations'][identity].get('model') or {}
            labels.setdefault(identity, f"{prefix}/{model.get('algorithm', comparison['algorithm'])}_seed{model.get('seed', '?')}")
        for identity in comparison['reference']:
            item = data['evaluations'][identity]
            if item.get('model'):
                model = item['model']
                labels.setdefault(identity, f"control/{model['algorithm']}_seed{model['seed']}")
            else:
                labels.setdefault(identity, f"{prefix}/baseline_{comparison['control']}")
    return labels


def follow(args):
    """Print new committed artifacts, not simulated worker stdout."""
    roots = [('primary',args.root),('auxiliary',args.aux),('external',args.external)]
    seen = set()
    for name, root in roots:
        seen.update((name,str(p)) for p in (root/'confirmation').rglob('COMPLETE.json'))
    print('Theo doi artifact moi; Ctrl+C chi dung theo doi, khong dung controller.', flush=True)
    for name, root in roots:
        count = sum(group == name for group,_ in seen)
        print(f'{name}: {count} da hoan tat', flush=True)
    previous_phase = None
    partial_state = {}
    labels = {}
    while True:
        now = datetime.datetime.now().strftime('%H:%M:%S')
        status = args.root/'FULL_STATUS.json'
        if status.exists():
            data = json.loads(status.read_text())
            phase = (data.get('status'),data.get('phase','finished'))
            if phase != previous_phase:
                print(now, 'PHASE', *phase, flush=True)
                previous_phase = phase
        if not labels:labels = auxiliary_labels(args.aux)
        for name, root in roots:
            complete = sorted((root/'confirmation').rglob('COMPLETE.json'), key=lambda p:p.stat().st_mtime)
            total = None
            if name == 'auxiliary' and (root/'AUX_LOCK.json').exists():
                total = len(json.loads((root/'AUX_LOCK.json').read_text())['evaluations'])
            for path in complete:
                key = (name,str(path))
                if key in seen:continue
                seen.add(key)
                label = labels.get(path.parent.name,path.parent.name) if name == 'auxiliary' else str(path.parent.relative_to(root/'confirmation'))
                count = sum(group == name for group,_ in seen)
                print(f'{now} {name}/{label} done [{count}'+(f'/{total}' if total else '')+']', flush=True)
            for path in (root/'confirmation').rglob('per_workload.csv'):
                if path.with_name('COMPLETE.json').exists():continue
                try:
                    with path.open() as stream:rows = max(0,sum(1 for _ in stream)-1)
                except FileNotFoundError:continue
                key = (name,str(path))
                if partial_state.get(key) == rows:continue
                partial_state[key] = rows
                label = labels.get(path.parent.name,path.parent.name) if name == 'auxiliary' else str(path.parent.relative_to(root/'confirmation'))
                print(f'{now} {name}/{label} {rows}/500 workloads saved', flush=True)
        if args.once:return
        time.sleep(args.interval)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--aux', type=Path, required=True)
    parser.add_argument('--external', type=Path, required=True)
    parser.add_argument('--follow', action='store_true', help='Print appended progress lines')
    parser.add_argument('--interval', type=float, default=10)
    parser.add_argument('--once', action='store_true', help='Single follow scan for smoke')
    args = parser.parse_args()
    if args.interval < 1:parser.error('--interval must be >=1')
    if args.follow:
        try:follow(args)
        except KeyboardInterrupt:pass
        return
    print(datetime.datetime.now().astimezone().isoformat(timespec='seconds'))
    status = args.root/'FULL_STATUS.json'
    if status.exists():
        data = json.loads(status.read_text())
        print('Controller:', data.get('status'), '| phase:', data.get('phase', 'finished'))
        if data.get('error'):print('Error:', data['error'])
    for name, root in [('primary',args.root),('auxiliary',args.aux),('external',args.external)]:
        complete = list((root/'confirmation').rglob('COMPLETE.json'))
        expected = None
        lock = root/'AUX_LOCK.json'
        if lock.exists():expected = len(json.loads(lock.read_text())['evaluations'])
        print(f'{name}: {len(complete)} completed evaluation files'+(f' / {expected}' if expected else ''))
        partial = [p for p in (root/'confirmation').rglob('per_workload.csv') if not p.with_name('COMPLETE.json').exists()]
        for path in partial[:2]:
            try:
                with path.open() as stream:rows = max(0,sum(1 for _ in stream)-1)
                print('  partial:', path.parent.name, rows, 'workloads saved')
            except FileNotFoundError:pass
    result = args.root/'RESULTS_CHECK.json'
    print('Final RESULTS_CHECK:', 'exists; inspect result' if result.exists() else 'not yet created')


if __name__ == '__main__':main()
