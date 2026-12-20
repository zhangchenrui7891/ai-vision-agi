"""Build locally. No pip, network, git operations or pre-trained models."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(folder, vision):
    name = 'vision' if vision else 'qicore'
    sources = ['vision'] if vision else ['main', 'features', 'text']
    files = [ROOT / 'src' / (s + '.cpp') for s in sources]
    exe = folder.resolve() / (name + ('.exe' if os.name == 'nt' else ''))
    if exe.exists():
        raise FileExistsError(exe)
    if shutil.which('cl') and os.name == 'nt':
        cmd = ['cl', '/nologo', '/std:c++20', '/O2', '/EHsc', '/utf-8', '/I' + str(ROOT / 'include'),
               *files, '/Fe:' + exe.name]
    else:
        cmd = [os.environ.get('CXX', 'g++'), '-std=c++20', '-O2', '-Wall', '-Wextra',
               '-Wpedantic', '-I', ROOT / 'include', *files, '-o', exe.name]
    subprocess.run(cmd, cwd=folder, check=True, stdout=sys.stderr)
    return exe


def run(exe, *args, text=''):
    result = subprocess.run([exe, *args], input=text.encode('utf-8'),
                            stdout=subprocess.PIPE, check=True)
    return result.stdout.decode('utf-8').splitlines()


def predict(exe, folder, task, questions):
    output = run(exe, 'predict', task, folder / (task + '.qcw'),
                 text=''.join(q + '\n' for q in questions))
    if len(output) != len(questions):
        raise RuntimeError('wrong number of predictions')
    return [line.split('\t')[0] for line in output]


def checkpoint(folder, task):
    report = json.loads((folder / 'report.json').read_text(encoding='utf-8'))
    path = folder / (task + '.qcw')
    if report['module'] != task.split('.')[0] or report['weights'][task] != digest(path):
        raise ValueError('wrong module or changed upstream weights')
    return path
