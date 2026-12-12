"""
check_spacing_origin.py
-----------------------
Shows where the stray spaces in Big-Vul's vulnerable functions come from.

Compares each vulnerable function with its fixed version and counts lines that start with
an odd number of spaces: on changed lines, within 3 lines of a change, and further away.
A diff shows 3 unchanged lines around each change and puts one extra space in front of them.

Run from the project folder:   python check_spacing_origin.py
Writes results/metrics/spacing_origin.json
"""

import argparse
import csv
import difflib
import json
import os

from clean_dataset import SPLITS, key, old_clean

ZONES = ('changed lines', 'within 3 lines of a change', 'further away')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--project', default='.')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    wanted = set()
    for name in SPLITS:
        with open(os.path.join(a.project, 'data', 'processed', f'{name}.json'), encoding='utf-8') as f:
            wanted |= {key(x['code'], 1) for x in json.load(f) if x['label'] == 1}

    total, odd, seen = dict.fromkeys(ZONES, 0), dict.fromkeys(ZONES, 0), set()
    with open(os.path.join(a.project, 'data', 'raw', 'bigvul.csv'), encoding='utf-8', newline='') as f:
        for row in csv.DictReader(f):
            if row['vul'] != '1':
                continue
            k = key(old_clean(row['func_before']), 1)
            if k not in wanted or k in seen:
                continue
            seen.add(k)
            before, after = row['func_before'].split('\n'), row['func_after'].split('\n')
            diff = difflib.SequenceMatcher(None, [l.strip() for l in before], [l.strip() for l in after], autojunk=False)
            changed, near = set(), set()
            for op, i1, i2, _, _ in diff.get_opcodes():
                if op != 'equal':
                    changed.update(range(i1, i2))
                    near.update(range(i1 - 3, i2 + 3))
            for i, line in enumerate(before):
                if line.strip():
                    zone = ZONES[0] if i in changed else ZONES[1] if i in near else ZONES[2]
                    total[zone] += 1
                    odd[zone] += (len(line) - len(line.lstrip(' '))) % 2

    result = {'unique_vulnerable_functions': len(seen),
              'lines': {z: {'total': total[z], 'stray_space': odd[z],
                            'stray_space_%': round(100 * odd[z] / total[z], 1)} for z in ZONES}}
    out = a.out or os.path.join(a.project, 'results', 'metrics', 'spacing_origin.json')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, 'w', encoding='utf-8', newline='\n') as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
