"""
clean_dataset.py
----------------
Phase 1: builds the cleaned dataset used for the "after" experiments.

Run from the project folder:   python clean_dataset.py

Reads   data/raw/bigvul.csv and data/processed/{train,val,test}.json
Writes  data/cleaned/{train,val,test}.json and data/cleaned/report.json

The functions, their order, their labels and the train/val/test split stay the same.
Only comments and formatting change. The original files are not modified.

"use_for_scoring" is false for test functions that nearly copy a train or val function,
for val functions that nearly copy a train function, and for repeats inside a split.
"""

import argparse
import csv
import hashlib
import json
import os
import random
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core.code_cleaner import clean_code, shape, tokenize

csv.field_size_limit(2**31 - 1)
SPLITS = ('train', 'val', 'test')


def old_clean(code):
    """The original cleaning from core/preprocessor.py, used to find each function in the raw file."""
    return '\n'.join(l for l in code.split('\n')
                     if l.strip() and not l.strip().startswith(('//', '/*', '*')))


def key(code, label):
    return hashlib.md5(code.encode('utf-8', 'replace')).hexdigest(), int(label)


def has_stray_space(code):
    """True if any line starts with an odd number of spaces."""
    return any((len(l) - len(l.lstrip(' '))) % 2 for l in code.split('\n'))


def rule_accuracy(flags, labels):
    return round(100 * sum(f == bool(y) for f, y in zip(flags, labels)) / len(labels), 2)


def spacing_check(codes, labels):
    flags = [has_stray_space(c) for c in codes]
    vul = [f for f, y in zip(flags, labels) if y]
    safe = [f for f, y in zip(flags, labels) if not y]
    return {'vulnerable_with_stray_space_%': round(100 * sum(vul) / len(vul), 1),
            'safe_with_stray_space_%': round(100 * sum(safe) / len(safe), 1),
            'stray_space_rule_accuracy_%': rule_accuracy(flags, labels)}


def scramble(code, rng):
    """Same tokens, random formatting. The cleaner must give the same result for it."""
    out = []
    for kind, text, _ in tokenize(code):
        out.append('\n' + text + '\n' if kind == 'directive'
                   else text + rng.choice([' ', '  ', '\n', '\n\t', '\n   ', ' /* x */ ']))
    return ''.join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--project', default='.', help='project folder that contains data/')
    ap.add_argument('--out', default=None, help='output folder (default: <project>/data/cleaned)')
    a = ap.parse_args()
    out_dir = a.out or os.path.join(a.project, 'data', 'cleaned')
    raw_path = os.path.join(a.project, 'data', 'raw', 'bigvul.csv')

    splits = {}
    for name in SPLITS:
        with open(os.path.join(a.project, 'data', 'processed', f'{name}.json'), encoding='utf-8') as f:
            splits[name] = json.load(f)
    wanted = {key(x['code'], x['label']) for d in splits.values() for x in d}

    print('Finding the functions in the raw dataset (about a minute)...')
    raw = {}
    with open(raw_path, encoding='utf-8', newline='') as f:
        for row in csv.DictReader(f):
            k = key(old_clean(row['func_before']), float(row['vul']))
            if k in wanted and k not in raw:
                raw[k] = row
    missing = len(wanted) - len(raw)
    if missing:
        sys.exit(f'ERROR: {missing} functions were not found in {raw_path}. Nothing was written.')

    print('Cleaning...')
    cleaned = {}
    for name in SPLITS:
        cleaned[name] = []
        for i, x in enumerate(splits[name]):
            row = raw[key(x['code'], x['label'])]
            cleaned[name].append({
                'id': f'{name}-{i}', 'code': clean_code(row['func_before']), 'label': int(x['label']),
                'cwe_normalized': x['cwe_normalized'], 'project': row.get('project', ''),
                'commit_id': row.get('commit_id', ''), 'cve_id': row.get('CVE ID', '')})

    shapes = {n: [shape(x['code']) for x in d] for n, d in cleaned.items()}
    earlier = {'train': set(), 'val': set(shapes['train']), 'test': set(shapes['train']) | set(shapes['val'])}
    for name in SPLITS:
        seen = set(earlier[name])
        for x, s in zip(cleaned[name], shapes[name]):
            x['use_for_scoring'] = s not in seen
            seen.add(s)

    rng = random.Random(42)
    sample = rng.sample([x['code'] for d in cleaned.values() for x in d], 3000)
    unstable = sum(clean_code(scramble(c, rng)) != c for c in sample)

    labels_by_code = defaultdict(set)
    for x in cleaned['train']:
        labels_by_code[x['code']].add(x['label'])

    report = {'formatting_test': {'functions_reformatted_at_random': len(sample), 'changed_result': unstable},
              'train_functions_with_conflicting_labels': sum(len(v) > 1 for v in labels_by_code.values()),
              'splits': {}}
    for name in SPLITS:
        y = [x['label'] for x in cleaned[name]]
        keep = [x for x in cleaned[name] if x['use_for_scoring']]
        report['splits'][name] = {
            'functions': len(y), 'vulnerable': sum(y),
            'empty_after_cleaning': sum(not x['code'].strip() for x in cleaned[name]),
            'used_for_scoring': len(keep), 'used_for_scoring_vulnerable': sum(x['label'] for x in keep),
            'before': spacing_check([x['code'] for x in splits[name]], y),
            'after': spacing_check([x['code'] for x in cleaned[name]], y)}

    os.makedirs(out_dir, exist_ok=True)
    for name in SPLITS:
        with open(os.path.join(out_dir, f'{name}.json'), 'w', encoding='utf-8', newline='\n') as f:
            json.dump(cleaned[name], f, indent=1, ensure_ascii=False)
    with open(os.path.join(out_dir, 'report.json'), 'w', encoding='utf-8', newline='\n') as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    print(f'\nSaved to {out_dir}')


if __name__ == '__main__':
    main()
