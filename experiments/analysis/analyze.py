import os, glob, sys, numpy as np, pandas as pd
_EXP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Run: python analysis/analyze.py [save]   (RES=results/raw/30D to analyse 30D; default 100D)
RES = os.environ.get('RES', os.path.join(_EXP, 'results', 'raw', '100D'))
from scipy.stats import ranksums, rankdata
rows = []
for f in glob.glob(os.path.join(RES, '*.csv')):
    for line in open(f):
        if line.startswith('#'): continue
        v, fn, s, e, n = line.strip().split(',')[:5]
        rows.append((v, fn, int(s), float(e), int(n)))
df = pd.DataFrame(rows, columns=['v', 'f', 'seed', 'err', 'fes'])
counts = df.groupby('v').size()
done = counts[counts == counts.max()].index.tolist()
df = df[df.v.isin(done)]
funcs = sorted(df.f.unique(), key=lambda x: int(x[1:]))

def wlt(a, b, alpha=0.05):
    w = l = t = 0
    for fn in funcs:
        x = df[(df.v == a) & (df.f == fn)].err.values; y = df[(df.v == b) & (df.f == fn)].err.values
        p = ranksums(x, y).pvalue
        if p < alpha and np.mean(x) < np.mean(y): w += 1
        elif p < alpha: l += 1
        else: t += 1
    return f"{w}/{l}/{t}"

# Friedman-style mean rank over functions (rank of mean error)
means = df.groupby(['f', 'v']).err.mean().unstack()
ranks = means.apply(lambda r: pd.Series(rankdata(r), index=r.index), axis=1).mean().sort_values()
pairs = {'StagDCPSO+rel': 'StagDCPSO', 'StagDCPSO+rel+mono': 'StagDCPSO+rel', 'StagDCPSO+rel+min3': 'StagDCPSO+rel',
         'DCPSO+mono': 'DCPSO', 'RandMerge+fix': 'RandMerge', 'HighDivMerge': 'RandMerge',
         'RCPSO80+mono': 'RCPSO80', 'RCPSO80+regroup': 'RCPSO80', 'RCPSO10+regroup': 'RCPSO80+regroup', 'MCPSO': 'DCPSO'}
print(f"{'variant':22s} {'mean rank':>9s} {'vs DCPSO W/L/T':>15s}  vs its original")
for v, r in ranks.items():
    vs = wlt(v, 'DCPSO') if v != 'DCPSO' and 'DCPSO' in done else '-'
    orig = f"{wlt(v, pairs[v])} vs {pairs[v]}" if v in pairs and pairs[v] in done else ''
    print(f"{v:22s} {r:9.2f} {vs:>15s}  {orig}")
print("\nvariants done:", len(done), "| FE check (max fes):", df.fes.max())
if len(sys.argv) > 1:
    out = os.path.join(_EXP, 'results', 'tables', f'mean_errors_{os.path.basename(os.path.normpath(RES))}.csv')
    means.to_csv(out); print('saved', out)
