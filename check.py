"""Read-only verification of a full run. No training and no downloads."""
import argparse
import json
from pathlib import Path
import tempfile

from tools import runtime as rt
from tools.logic import decide
from tools.samples import HEADS, decoder_input, development_pairs, examples, read_dev, m05_demo
from train import MODULES, fingerprint, score_plan


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def logic_cases(exe, folder):
    # Four groups, each exercised with all five comparison labels from the model.
    questions = [q for _,q in examples('m07', True)]
    ops = rt.predict(exe, folder, 'm07', questions)
    numbers = [3, 1, 2, 2, 2]
    false_numbers = [2, 2, 3, 1, 3]
    chain = [(('inside', True), ('accept', True)), (('condition', True), ('inside', True))]
    checks = []
    for i, op in enumerate(ops):
        n, f = numbers[i], false_numbers[i]
        checks.extend([
            (decide(f, f, op, 2), 'false'),
            (decide(n, n, op, 2, chain, 'accept'), 'true'),
            (decide(n, n+1, op, 2), 'conflict'),
            (decide(n, None, op, 2), 'unknown'),
        ])
    correct = sum(result[0] == expected for result, expected in checks)
    print('M07 structured checks (includes deterministic rules):', correct, '/', len(checks))
    require(correct == len(checks), 'M07 structured check failed')


def decode(exe, folder):
    # Free-running check: no gold token is provided after "start".
    seq = ['start']
    for _ in range(6):
        q = decoder_input('rule', 'H', seq[-1])
        seq.extend(rt.predict(exe, folder, 'm03', [q]))
        if seq[-1] == 'end':
            break
    print('M03 slot sequence:', seq[1:])
    require(seq[1:] == ['mask', 'num', 'holes', 'end'], 'M03 sequence failed')


def verify(run, archive=None):
    reports = {}
    for m in MODULES:
        report = json.loads((run/m/'report.json').read_text(encoding='utf-8'))
        for key in (['m05.'+h for h in HEADS] if m == 'm05' else [m]):
            rt.checkpoint(run/m, key)
        reports[m] = report
    require(reports['m02']['frozen']['m01'] == reports['m01']['weights']['m01'],
            'M02 and M01 do not match')
    with tempfile.TemporaryDirectory() as tmp:
        vision = rt.build(Path(tmp), True)
        exe = rt.build(Path(tmp), False)
        for m in MODULES:
            target = run/m
            report = reports[m]
            if m in ('m01', 'm02'):
                parent = [run/'m01'/'m01.qcw'] if m == 'm02' else []
                results = json.loads(rt.run(vision, 'eval', m, target/(m+'.qcw'), *parent)[0])
            elif m == 'm05':
                probes, outcomes = score_plan(exe, target, development_pairs())
                probes['pairs_correct'] = sum(a and b for a,b in zip(outcomes[::2], outcomes[1::2]))
                require(probes == report['probes'], 'changed M05 probes')
                print('M05 public pairs:', probes['pairs_correct'], '/ 12')
                if report['data'] == 'local-train-val':
                    if not archive:
                        print('M05 local validation skipped (no --m05-dev).')
                        continue
                    val = read_dev(archive)[1]
                else:
                    val = m05_demo(True)
                require(fingerprint(val) == report['val_fingerprint'], 'validation data changed')
                results, _ = score_plan(exe, target, val)
            else:
                val = examples(m, True)
                y = rt.predict(exe, target, m, [q for _,q in val])
                results = dict(correct=sum(a == b for (a,_),b in zip(val,y)), n=len(val))
            print(m, results)
            require(results == report['validation'], 'changed validation: ' + m)
        decode(exe, run/'m03')
        logic_cases(exe, run/'m07')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--m05-dev', type=Path)
    args = parser.parse_args()
    verify(args.run, args.m05_dev)
