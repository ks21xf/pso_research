import sys, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
fid = int(sys.argv[1]); title = sys.argv[2]
_EXP = __import__('os').path.dirname(__import__('os').path.dirname(__import__('os').path.abspath(__file__)))
d = np.load(f'{_EXP}/results/convergence/convergence_F{fid}.npz'); g = d['grid'] / 1e6
S = [('MCPSO', 'Vanilla MCPSO', '#257de0', '-'),
     ('MCPSO-GS5+reinit', 'MCPSO-GS5+reinit', '#f47230', '-'),
     ('DCPSO', 'Vanilla DCPSO', '#00b894', '--')]
ink, ink2, grid = '#1f1f1f', '#6b6b6b', '#e6e6e6'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': ink2, 'axes.labelcolor': ink, 'xtick.color': ink2,
                     'ytick.color': ink2, 'axes.spines.top': False, 'axes.spines.right': False})
labs2 = []
POS1 = {'MCPSO': (0.02, 102), 'MCPSO-GS5+reinit': (0.32, 22), 'DCPSO': (0.30, 83)}
fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.4))
for k, lab, c, ls in S:
    sw = np.mean(d[k + '|sw'], axis=0)
    a1.step(g, sw, where='post', color=c, lw=2, ls=ls)
    e = d[k + '|err']; med = np.mean(e, 0); sd = np.std(e, 0); lo, hi = np.maximum(med - sd, 1e-12), med + sd
    a2.fill_between(g, lo, hi, color=c, alpha=0.15, lw=0)
    a2.plot(g, med, color=c, lw=2, ls=ls)
    labs2.append([lab, med[-1]])
    a1.annotate(lab, POS1[k], color=ink, fontsize=8.5, va='bottom')
# end labels for (b), pushed apart in log space when they would overlap
labs2.sort(key=lambda t: t[1]); ys = [np.log10(v) for _, v in labs2]
for i in range(1, len(ys)):
    ys[i] = max(ys[i], ys[i - 1] + 0.07)
for (lab, v), y in zip(labs2, ys):
    a2.annotate(f'{lab}  {v:.0f}', (1.0, 10 ** y), xytext=(6, 0), textcoords='offset points', va='center', color=ink, fontsize=8.5, annotation_clip=False)
for ax in (a1, a2):
    ax.grid(axis='y', color=grid, lw=0.8); ax.set_axisbelow(True); ax.set_xlabel('Function Evaluations (millions)')
    ax.set_xlim(0, 1.0)
a1.set_ylabel('Number of swarms'); a1.set_ylim(-3, 112); a1.set_title('(a) Number of swarms', loc='left', color=ink, fontsize=10)
a2.set_yscale('log'); a2.set_ylabel('$F(x) - F(x^*)$ (log)')
a2.set_title('(b) Best error so far', loc='left', color=ink, fontsize=10)
# stop the labels being clipped
fig.subplots_adjust(left=0.07, right=0.80, wspace=0.62, bottom=0.17, top=0.80)
fig.suptitle(f'Swarm count and best error vs FEs, CEC2017 {title}, 100D', x=0.07, ha='left', fontsize=11, color=ink)
fig.text(0.07, 0.885,
         'Mean of 10 runs; shaded band = mean +- std; equal budget of 1M FEs; 30 particles per swarm',
         fontsize=8, color=ink2)
fig.savefig(f'{_EXP}/figures/fig1_F{fid}.png', dpi=200); fig.savefig(f'{_EXP}/figures/fig1_F{fid}.pdf')
