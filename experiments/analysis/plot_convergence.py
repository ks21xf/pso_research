# Convergence plots with default matplotlib settings: mean best error so far over runs, shaded mean +- std, log y.
#   - one figure per function:  <out>/convergence_F<k>.png and .pdf
#   - one grid of all selected functions: <out>/convergence_all.png and .pdf
#     (5 columns for many functions, e.g. 29 -> 6 x 5 with 4 in the last row; 2 x 2 for four functions)
# Needs results/convergence/convergence_F<k>.npz from scripts/run_convergence.py; convergence_F<k>_vmax.npz from
# scripts/run_convergence_vmax.py is added as an extra curve if present.
# Run: python analysis/plot_convergence.py [functions] [data_dir] [out_dir]
#      e.g. python analysis/plot_convergence.py 1,5,14,30     or     python analysis/plot_convergence.py all
import os, sys, math, numpy as np, matplotlib
_EXP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
matplotlib.use('Agg'); import matplotlib.pyplot as plt

ALL = [1] + list(range(3, 31))                       # F1, F3..F30 (F2 is deprecated)
arg = sys.argv[1] if len(sys.argv) > 1 else '1,5,14,30'
FUNCS = ALL if arg == 'all' else [int(k) for k in arg.split(',')]
data_dir = sys.argv[2] if len(sys.argv) > 2 else os.path.join(_EXP, 'results', 'convergence')
out_dir = sys.argv[3] if len(sys.argv) > 3 else os.path.join(_EXP, 'figures', 'convergence')
os.makedirs(out_dir, exist_ok=True)
ALGS = ['DCPSO', 'MCPSO', 'MCPSO-GS5+reinit', 'MCPSO-GS5+reinit+vmax10%']


def load(k):
    path = os.path.join(data_dir, f'convergence_F{k}.npz')
    if not os.path.exists(path):
        return None
    d = dict(np.load(path))
    extra = os.path.join(data_dir, f'convergence_F{k}_vmax.npz')
    if os.path.exists(extra):
        d.update({key: v for key, v in np.load(extra).items() if key != 'grid'})
    return d


def draw(ax, d):
    fes = d['grid']
    names = [n for n in ALGS if n + '|err' in d]
    # Where std > mean (a few very bad runs), mean - std drops to zero or below, which a log axis cannot show.
    # The band is then cut at the lowest error any run reached, so the axis covers only values that occurred.
    floor = min(d[n + '|err'].min() for n in names)
    floor = floor if floor > 0 else 1e-8
    for name in names:
        err = d[name + '|err']                       # shape: runs x checkpoints
        mean, std = err.mean(axis=0), err.std(axis=0)
        ax.plot(fes, mean, label=name, marker='o', markerfacecolor='none', markevery=40)   # hollow circles every 40 points
        ax.fill_between(fes, np.maximum(mean - std, floor), mean + std, alpha=0.2)
    ax.set_yscale('log')
    ax.set_ylim(bottom=floor)


data = {k: load(k) for k in FUNCS}
missing = [k for k in FUNCS if data[k] is None]
if missing:
    print('missing data for:', ', '.join(f'F{k}' for k in missing))

# one figure per function
for k, d in data.items():
    if d is None:
        continue
    fig, ax = plt.subplots()
    draw(ax, d)
    ax.set_xlabel('Function Evaluations')
    ax.set_ylabel('$F(x) - F(x^*)$')
    ax.set_title(f'CEC2017 $F_{{{k}}}$ ($D=100$)')
    ax.legend()
    fig.savefig(os.path.join(out_dir, f'convergence_F{k}.png'))
    fig.savefig(os.path.join(out_dir, f'convergence_F{k}.pdf'))
    plt.close(fig)

# grid of the selected functions
n = len(FUNCS)
cols = 2 if n == 4 else min(5, n)
rows = math.ceil(n / cols)
fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3.6 * rows + 1), squeeze=False)
axes = axes.ravel()
for i, (ax, k) in enumerate(zip(axes, FUNCS)):
    if data[k] is not None:
        draw(ax, data[k])
    ax.set_title(f'$F_{{{k}}}$')
    if i % cols == 0:
        ax.set_ylabel('$F(x) - F(x^*)$')
    if i >= n - cols:                                # bottom plot of each column
        ax.set_xlabel('Function Evaluations')
for ax in axes[n:]:
    ax.set_visible(False)                            # unused slots
handles, labels = axes[0].get_legend_handles_labels()
fig.tight_layout(rect=(0, 0, 1, 0.92))
fig.legend(handles, labels, loc='upper center', ncol=len(labels), bbox_to_anchor=(0.5, 1.0))   # legend on top
fig.suptitle('CEC2017 ($D=100$)', y=0.955)                                                    # title below it
fig.savefig(os.path.join(out_dir, 'convergence_all.png'))
fig.savefig(os.path.join(out_dir, 'convergence_all.pdf'))
print(f'saved {len(FUNCS) - len(missing)} single plots and the grid to {out_dir}/')
