"""Run one independently trainable QiCore module, or all serially on CPU."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

from tools import runtime as rt
from tools.samples import HEADS, development_pairs, examples, m05_demo, read_dev

MODULES = tuple('m%02d' % i for i in range(1, 8))


def record_fit(folder, task, lines, report):
    loss = [(int(i), float(v)) for i, v in (line.split('\t') for line in lines)]
    if not loss or not all(0 <= value < float('inf') for _, value in loss):
        raise ValueError('bad training log')
    (folder / (task + '.loss.tsv')).write_text(
        'epoch\tloss\n' + '\n'.join(lines) + '\n', encoding='utf-8')
    report['trained'][task] = {'epochs': len(loss), 'initial_epoch_loss': loss[0][1],
                               'last_epoch_loss': loss[-1][1]}


def fit_text(exe, folder, task, rows, report):
    data = ''.join(f'{label}\t{text}\n' for label, text in rows)
    result = rt.run(exe, 'fit', task, folder / (task + '.qcw'), str(report['seed']), text=data)
    record_fit(folder, task, result, report)
    report['trained'][task]['train_sha256'] = hashlib.sha256(data.encode()).hexdigest()


def score_plan(exe, folder, rows):
    lines = rt.run(exe, 'plan', folder, text=''.join(row[-1]+'\n' for row in rows))
    if len(lines) != len(rows):
        raise ValueError('incomplete evaluation')
    plans = [json.loads(line) for line in lines]
    correct = [[plan[key] == row[i] for i, key in enumerate(HEADS)]
               for row, plan in zip(rows, plans)]
    outcomes = list(map(all, correct))
    stats = {'n': len(rows), 'joint': sum(outcomes),
             'errors': {key: sum(not c[i] for c in correct) for i, key in enumerate(HEADS)},
             'count_as_sum': sum(r[0]=='count' and p['intent']=='sum' for r,p in zip(rows,plans)),
             'sum_as_sum': sum(r[0]=='sum' and p['intent']=='sum' for r,p in zip(rows,plans)),
             'sum_total': sum(r[0]=='sum' for r in rows),
             'below_055': sum(p['score'] < 0.55 for p in plans)}
    return stats, outcomes


def fingerprint(rows):
    return hashlib.sha256(json.dumps(rows, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()


def fit_m05(exe, folder, args, report):
    if args.m05_dev:
        train, val = read_dev(args.m05_dev)
        report['data'] = 'local-train-val'
    else:
        train, val = [m05_demo(v) for v in (False, True)]
    report['train_fingerprint'] = fingerprint(train)
    report['val_fingerprint'] = fingerprint(val)
    if args.previous:
        prior = json.loads((args.previous / 'report.json').read_text(encoding='utf-8'))
        if any(prior[k] != report[k] for k in ('data', 'train_fingerprint', 'val_fingerprint')):
            raise ValueError('use the same development split when keeping other heads frozen')
    pairs = development_pairs()
    seen = {r[-1] for r in train + val}
    if (len(pairs) != 24 or len({r[-1] for r in pairs} - seen) != 24 or
            {r[-1] for r in train} & {r[-1] for r in val}):
        raise ValueError('overlap or invalid probes')
    report['train_size'] = len(train)
    for i, key in enumerate(HEADS):
        task = 'm05.' + key
        if not args.head or args.head == key:
            fit_text(exe, folder, task, [(r[i],r[-1]) for r in train], report)
        else:
            old = rt.checkpoint(args.previous, task)
            expected = rt.digest(old)
            copy = folder / old.name
            shutil.copyfile(old, copy)
            if rt.digest(copy) != expected:
                raise RuntimeError('checkpoint copy changed')
            report['frozen'][task] = expected
    report['validation'], _ = score_plan(exe, folder, val)
    probes, ok = score_plan(exe, folder, pairs)
    probes['pairs_correct'] = sum(a and b for a,b in zip(ok[::2], ok[1::2]))
    report['probes'] = probes


def fit_vision(exe, folder, module, args, report):
    parent = []
    if module == 'm02':
        upstream = rt.checkpoint(args.m01 or args.out / 'm01', 'm01')
        report['frozen']['m01'] = rt.digest(upstream)
        parent.append(upstream)
    path = folder / (module + '.qcw')
    lines = rt.run(exe, 'fit', module, path, str(args.seed), *parent)
    record_fit(folder, module, lines, report)
    report.update(train_size=500, data='synthetic-rectangles', validation_seed=20261220)
    report['validation'] = json.loads(rt.run(exe, 'eval', module, path, *parent)[0])
    if parent and rt.digest(parent[0]) != report['frozen']['m01']:
        raise RuntimeError('upstream checkpoint changed')


def run_module(exe, module, args):
    target = args.out / module
    if target.exists():
        raise FileExistsError(f'{target} exists, choose a new output folder')
    report = {'module': module, 'seed': args.seed, 'trained': {}, 'frozen': {},
              'data': 'synthetic-text', 'format': 1}
    # Publish a complete local module directory only after reloading and evaluating.
    with tempfile.TemporaryDirectory(dir=args.out) as spool:
        folder = Path(spool) / module
        folder.mkdir()
        if module in ('m01','m02'):
            fit_vision(exe, folder, module, args, report)
        elif module == 'm05':
            fit_m05(exe, folder, args, report)
        else:
            train, val = [examples(module, x) for x in (False, True)]
            if {x[1] for x in train} & {x[1] for x in val}:
                raise ValueError('train/validation question overlap')
            report['train_size'] = len(train)
            fit_text(exe, folder, module, train, report)
            y = rt.predict(exe, folder, module, [q for _,q in val])
            report['validation'] = dict(correct=sum(a==b for (a,_),b in zip(val,y)), n=len(val))
        report['weights'] = {p.stem: rt.digest(p) for p in folder.glob('*.qcw')}
        (folder/'report.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
        folder.rename(target)
    print(module, report['data'], report['validation'], report.get('probes', ''), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('module', choices=(*MODULES, 'all'))
    p.add_argument('--out', type=Path, required=True, help='run directory, each module uses a fresh subdirectory')
    p.add_argument('--seed', type=int, default=11)
    p.add_argument('--m01', type=Path, help='frozen M01 directory when training M02 separately')
    p.add_argument('--m05-dev', type=Path, help='optional local archive with only data/train.tsv and data/val.tsv')
    p.add_argument('--head', choices=HEADS, help='train just one M05 head')
    p.add_argument('--previous', type=Path, help='unchanged source M05 directory for other heads')
    args = p.parse_args()
    if bool(args.head) != bool(args.previous) or (args.head and args.module != 'm05'):
        p.error('--head and --previous must be used together for m05')
    if args.m01 and args.module != 'm02':
        p.error('--m01 is for a separate m02 run')
    if args.m05_dev and args.module not in ('m05','all'):
        p.error('--m05-dev is for m05 or all')
    if not 0 <= args.seed <= 4294967295:
        p.error('seed must be an unsigned 32-bit integer')
    selected = MODULES if args.module == 'all' else (args.module,)
    if any((args.out/m).exists() for m in selected):
        p.error('output exists, choose another --out')
    args.out.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory() as raw:
        built = {}
        for mod in selected:
            vision = mod in ('m01','m02')
            if vision not in built:
                built[vision] = rt.build(Path(raw), vision)
            run_module(built[vision], mod, args)


if __name__ == '__main__':
    main()
