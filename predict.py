"""M05 question -> a JSON plan. Use one command per batch, or pipe UTF-8 lines."""
import argparse
from pathlib import Path
import subprocess
import tempfile

from tools import runtime as rt
from tools.samples import HEADS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('m05', type=Path, help='directory containing four M05 checkpoints')
    parser.add_argument('question', nargs='*')
    args = parser.parse_args()
    for head in HEADS:
        rt.checkpoint(args.m05, 'm05.' + head)
    with tempfile.TemporaryDirectory() as tmp:
        exe = rt.build(Path(tmp), False)
        payload = None if not args.question else ('\n'.join(args.question)+'\n').encode('utf-8')
        subprocess.run([exe, 'plan', args.m05], input=payload, check=True)


if __name__ == '__main__':
    main()
