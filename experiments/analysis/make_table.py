# Markdown table of mean +- std error F(x) - F(x*) per function and variant, from a results folder.
# Each cell is marked against DCPSO with a Wilcoxon rank-sum test (p < 0.05):
#   (+) win (lower mean), (=) tie (no significant difference), (-) lose.
# Run: python analysis/make_table.py results/raw/100D > results/tables/results_100D_table.md
#      python analysis/make_table.py results/raw/30D DCPSO,MCPSO,PSO   (optional: only these variants, in this order)
import os, sys, glob, numpy as np
_EXP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
from scipy.stats import ranksums

res = sys.argv[1] if len(sys.argv) > 1 else os.path.join(_EXP, 'results', 'raw', '100D')
ORDER = ['DCPSO', 'MCPSO', 'DCPSO+reinit', 'MCPSO-GS5+reinit', 'MCPSO-DG-GS5+reinit', 'MCPSO-DG-GS5-C20+reinit']
BASE = 'DCPSO'

data = {}
for f in glob.glob(os.path.join(res, '*.csv')):
    for line in open(f):
        if line.startswith('#'): continue
        v, fn, s, e = line.strip().split(',')[:4]
        data.setdefault(v, {}).setdefault(fn, []).append(float(e))
variants = [v for v in ORDER if v in data] + sorted(v for v in data if v not in ORDER)
if len(sys.argv) > 2:
    variants = [v for v in sys.argv[2].split(',') if v in data]
    assert variants[0] == BASE, 'the first variant must be DCPSO (the baseline)'
funcs = sorted(data[BASE], key=lambda x: int(x[1:]))

def cell(v, fn):
    x = np.array(data[v][fn])
    txt = f'{x.mean():.2e} ± {x.std():.2e}'
    if v == BASE: return txt
    y = np.array(data[BASE][fn])
    if ranksums(x, y).pvalue < 0.05:
        return txt + (' (+)' if x.mean() < y.mean() else ' (-)')
    return txt + ' (=)'

print('| Function | ' + ' | '.join(variants) + ' |')
print('|---|' + '---|' * len(variants))
for fn in funcs:
    print(f'| {fn} | ' + ' | '.join(cell(v, fn) for v in variants) + ' |')
wlt = []
for v in variants[1:]:
    w = l = t = 0
    for fn in funcs:
        x, y = np.array(data[v][fn]), np.array(data[BASE][fn])
        if ranksums(x, y).pvalue < 0.05:
            if x.mean() < y.mean(): w += 1
            else: l += 1
        else: t += 1
    wlt.append(f'{w}/{t}/{l}')
print('| **+/=/- vs DCPSO** | - | ' + ' | '.join(wlt) + ' |')
