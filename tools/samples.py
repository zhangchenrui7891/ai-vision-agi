"""Small, original offline exercises. Keep private development inputs separate."""
from itertools import product
from pathlib import Path
from zipfile import ZipFile

HEADS = ('intent', 'field', 'ref', 'source')


def m05_demo(validation):
    pictures = (('current', '此图'), ('previous', '上回那张')) if validation else (
        ('current', '这张图'), ('current', '本图'), ('previous', '上一张图'), ('previous', '前一幅'))
    fields = (('C', '色块'), ('H', '孔洞'), ('both', '块和洞')) if validation else (
        ('C', '连通块'), ('C', '块'), ('H', '孔'), ('H', '空洞'), ('both', '块与孔'))
    sources = (('pred', '采用预测'), ('rule', '用掩码'), ('both', '两路都要')) if validation else (
        ('pred', '只报模型'), ('pred', '按预测来算'), ('rule', '规则复核'), ('rule', '看掩码'),
        ('both', '预测与复核分别说'), ('both', ''))
    rows = []
    for (ref, a), (field, f), (source, src) in product(pictures, fields, sources):
        prefix = src + '，' if src else ''
        def add(intent, order, text):
            rows.append((intent, field, order, source, prefix + text))
        add('count', ref, a + '里有几个' + f)
        if not validation:
            add('count', ref, a + '一共有多少' + f)
            if field != 'both':
                other = '洞' if field == 'C' else '块'
                add('count', ref, a + '别数' + other + '，只说' + f)
        for other, b in pictures:
            if other == ref:
                continue
            order = ref + '_' + other
            add('sum', order, a + '与' + b + '的' + f + '合计是多少')
            add('difference', order, a + '比' + b + '多几个' + f)
            if not validation:
                add('sum', order, a + '加上' + b + '的' + f + '数')
                add('difference', other + '_' + ref, a + '比' + b + '少几个' + f)
    for field, f in fields:
        rows.append(('explain', field, 'unknown', 'unknown',
                     ('怎样定义' if validation else '请解释') + f))
    for intent, texts in [('clarify', ['还有呢', '哪个呀', '再说一次', '那个指什么']),
                          ('unknown', ['我想听歌', '给我唱歌', '现在几点', '今晚几点'])]:
        for t in (texts[-1:] if validation else texts[:-1]):
            rows.append((intent, 'unknown', 'unknown', 'unknown', t))
    return rows


def read_dev(path):
    """The only supported private input is a train/val-only archive."""
    with ZipFile(path) as z:
        names = ['data/train.tsv', 'data/val.tsv']
        if sorted(n for n in z.namelist() if not n.endswith('/')) != names:
            raise ValueError('expected only data/train.tsv and data/val.tsv')
        parts = []
        for name in names:
            if z.getinfo(name).file_size > 32_000_000:
                raise ValueError('development input too large')
            rows = [line.split('\t') for line in z.read(name).decode('utf-8-sig').splitlines()]
            if not rows or any(len(row) != 10 for row in rows):
                raise ValueError('expected ten columns')
            parts.append(rows)
        for column in (2, 9):
            if set(r[column] for r in parts[0]) & set(r[column] for r in parts[1]):
                raise ValueError('train/validation overlap')
    # Never expose IDs, split metadata or templates to the model.
    return [[tuple(r[5:]) for r in rows] for rows in parts]


def development_pairs():
    path = Path(__file__).resolve().parents[1] / 'tests' / 'pairs.tsv'
    return [tuple(line.split('\t')) for line in path.read_text(encoding='utf-8').splitlines()]


def decoder_input(src, field, last):
    return f'来源{src} 字段{field} 上词{last}'


def m03_examples(validation):
    # Hold out one source/field combination. Repeated transitions are shared by design.
    rows = []
    for src, field in product(('pred', 'rule'), ('C', 'H')):
        if ((src, field) == ('rule', 'H')) != validation:
            continue
        seq = ['start', 'model' if src == 'pred' else 'mask', 'num',
               'components' if field == 'C' else 'holes', 'end']
        for prev, nxt in zip(seq, seq[1:]):
            rows.append((nxt, decoder_input(src, field, prev)))
    return rows


# The last expression for each label is for development only.
PHRASES = {
    'm04': {
        'blocks': ('数一下连通块', '几块', '块的个数', '连通块有几个'),
        'holes': ('数孔洞', '几个洞', '孔的个数', '孔洞有几个'),
        'describe': ('描述图案', '整体结构', '讲讲全图', '描述整体结构'),
        'compare': ('比较两张', '对比图案', '两图对照', '比较两图'),
        'reason': ('为何不同', '为什么不一致', '解释差异', '为何有差异'),
        'source': ('依据来自哪里', '谁算出来的', '说明来源', '数字来源是什么'),
        'clarify': ('没有听清', '请澄清', '没听懂', '没听清楚'),
        'outside': ('查天气', '背一首诗', '天气预报', '今晚天气'),
        'locate': ('位置在哪里', '缺口方向', '找出开口位置', '缺口位置'),
        'followup': ('再来一次', '接着算', '仍按刚才的', '再算一次'),
    },
    'm06': {
        'difference': ('相差几个', '减掉', '比它多多少', '两图之差', '差是多少', '求差值'),
        'sum': ('合计多少', '加起来', '求总和', '两图之和', '一共多少', '加起来合计几'),
        'equal': ('数目相等吗', '一样多吗', '完全相同吗', '数量一致吗', '相等不相等', '是否相等'),
        'compare': ('比较大小', '哪个更多', '哪个更少', '比较一下', '谁的多', '比较谁更多'),
    },
    'm07': {
        'gt': ('大于', '超过', '比它大', '严格大于'),
        'lt': ('小于', '低于', '比它小', '严格小于'),
        'eq': ('等于', '恰为', '正好是', '正好等于'),
        'ge': ('不少于', '至少', '大于等于', '至少有'),
        'le': ('不多于', '至多', '小于等于', '至多有'),
    },
}


def examples(task, validation):
    if task == 'm03':
        return m03_examples(validation)
    prefixes = ['请问，', '', '帮我看，', '想知道，'] if not validation else ['请告诉我，']
    return [(label, prefix + phrase)
            for label, phrases in PHRASES[task].items()
            for phrase, prefix in product(phrases[-1:] if validation else phrases[:-1], prefixes)]
