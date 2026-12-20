"""Offline integration tests, based solely on newly generated examples."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.logic import decide
from tools.samples import HEADS, read_dev
from tools import runtime as rt


def snapshot(path):
    return {p.relative_to(path): hashlib.sha256(p.read_bytes()).digest()
            for p in path.rglob('*') if p.is_file()}


class Contracts(unittest.TestCase):
    def test_rules(self):
        self.assertEqual(decide(0, 0, 'eq', 0)[0], 'true')
        self.assertEqual(decide(None, 0, 'eq', 0)[0], 'unknown')
        self.assertEqual(decide(0, 1, 'lt', 2)[0], 'conflict')
        self.assertEqual(decide(1, 1, 'gt', 0, goal='absent')[0], 'unknown')
        cycle = [(('condition', True), ('B', True)), (('B', True), ('condition', True))]
        self.assertEqual(decide(1, 1, 'eq', 1, cycle, 'B')[0], 'true')
        cycle.append((('B', True), ('condition', False)))
        self.assertEqual(decide(1, 1, 'eq', 1, cycle)[0], 'conflict')
        for bad in (False, -1, 1.5):
            with self.assertRaises(ValueError):
                decide(bad, 1, 'gt', 0)

    def test_archive_allowlist_and_overlap(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'local.zip'
            with ZipFile(path, 'w') as z:
                for n in ('train','val'):
                    z.writestr('data/'+n+'.tsv', '0\t1\tidentical\t0\t0\tcount\tC\tcurrent\tpred\tQ')
            with self.assertRaisesRegex(ValueError, 'overlap'):
                read_dev(path)
            with ZipFile(path, 'a') as z:
                z.writestr('extra.txt', '')
            with self.assertRaisesRegex(ValueError, 'only'):
                read_dev(path)


class Modules(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.work = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.work.cleanup)
        cls.base = Path(cls.work.name)
        cls.out = cls.base/'a'
        cls.train('all', '--out', cls.out)
        cls.original = snapshot(cls.out)

    @classmethod
    def train(cls, *args, ok=True):
        result = subprocess.run([sys.executable, '-B', ROOT/'train.py', *args], cwd=cls.base,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if (result.returncode == 0) != ok:
            raise RuntimeError(result.stderr.decode(errors='replace') or 'unexpected return code')
        return result

    def test_serial_reload(self):
        subprocess.run([sys.executable, '-B', ROOT/'check.py', self.out], check=True, cwd=self.base)
        self.assertEqual(snapshot(self.out), self.original)
        self.assertEqual(len(list(self.out.glob('*/*.qcw'))), 10)
        for f in self.out.glob('*/report.json'):
            for run in json.loads(f.read_text())['trained'].values():
                self.assertLess(run['last_epoch_loss'], run['initial_epoch_loss'])

    def test_frozen_upstream(self):
        out = self.base/'b'
        self.train('m02','--out',out,'--m01',self.out/'m01','--seed','23')
        report = json.loads((out/'m02'/'report.json').read_text())
        self.assertEqual(report['frozen']['m01'],rt.digest(self.out/'m01'/'m01.qcw'))
        self.assertEqual(snapshot(self.out), self.original)
        bad = self.base/'corrupt'
        shutil.copytree(self.out/'m01', bad)
        (bad/'m01.qcw').write_bytes(b'changed')
        self.train('m02','--out',self.base/'c','--m01',bad,ok=False)
        self.assertFalse((self.base/'c'/'m02').exists())

    def test_retrain_field_only(self):
        out = self.base/'d'
        self.train('m05','--out',out,'--previous',self.out/'m05','--head','field','--seed','23')
        report = json.loads((out/'m05'/'report.json').read_text())
        self.assertEqual(list(report['trained']),['m05.field'])
        for h in HEADS:
            path = Path('m05')/('m05.'+h+'.qcw')
            self.assertEqual(rt.digest(self.out/path)==rt.digest(out/path), h != 'field')
        self.assertEqual(snapshot(self.out),self.original)

    def test_refuse_mixed_data(self):
        bad = self.base/'wrong-data'
        shutil.copytree(self.out/'m05', bad)
        path = bad/'report.json'
        report = json.loads(path.read_text())
        report['train_fingerprint'] = 'different'
        path.write_text(json.dumps(report))
        dest = self.base/'e'
        result = self.train('m05','--out',dest,'--head','field','--previous',bad,ok=False)
        self.assertIn(b'same development split',result.stderr)
        self.assertFalse((dest/'m05').exists())

    def test_no_overwrite(self):
        self.train('m05','--out',self.out,ok=False)
        self.assertEqual(snapshot(self.out),self.original)

    def test_checkpoint_type_and_input(self):
        exe = rt.build(self.base, False)
        model = self.out/'m05'/'m05.field.qcw'
        for task, raw in [('m04', b'hello\n'), ('m05.field',b'\xc0\x80\n'),
                          ('m05.field', b'a'*513+b'\n')]:
            status = subprocess.run([exe,'predict',task,model], input=raw, capture_output=True)
            self.assertNotEqual(status.returncode,0)
        line = rt.run(exe,'plan',self.out/'m05',text='只用模型，这张图有几个孔？\n')
        plan = json.loads(line[0])
        self.assertEqual([plan[h] for h in HEADS],['count','H','current','pred'])
        self.assertTrue(0 <= plan['score'] <= 1)


if __name__ == '__main__':
    unittest.main()
