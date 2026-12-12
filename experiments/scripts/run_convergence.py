# Convergence data for one CEC2017 function at 100D, 1M FEs, 10 seeds: best error so far and swarm count vs FEs.
# All algorithms start from the same initial population per seed: 30 random points X0 are evaluated first
# (30 FEs, counted), and every algorithm builds its initial swarms from X0 (each swarm takes X0's columns for
# its variables). So every curve starts at the same value, min F(X0) - F(x*).
# Run: FID=4 python scripts/run_convergence.py   (FID is the 0-based index: 4 = F5).
# Saves results/convergence/convergence_F<k>.npz.
import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); _EXP = _os.path.dirname(_HERE); _SRC = _os.path.join(_EXP, "src"); _REPO = _os.environ.get("PSO_REPO", _os.path.dirname(_EXP))
import os, sys, io, contextlib, warnings, numpy as np
os.environ['DIMS'] = '100'; warnings.filterwarnings('ignore')
sys.path.insert(0, _SRC); sys.argv = ['x']
import mcpso_variants, benchmark as h
from Algorithms.swarm import Swarm

FID, BUDGET, SEEDS = int(os.environ.get('FID', 4)), 1_000_000, range(10)
N0 = 30                                   # size of the shared initial population (= particles per swarm)
grid = np.concatenate([[N0], np.linspace(0, BUDGET, 401)[1:]])   # first point: right after X0 is evaluated

COMMON = {'X0': None}
_orig_init = Swarm.__init__
def _init(self, *args, **kw):
    _orig_init(self, *args, **kw)
    if COMMON['X0'] is not None:          # only while the algorithm builds its initial swarms
        self.position = COMMON['X0'][:, self.indices].copy()
Swarm.__init__ = _init

out = {}
for name in ['MCPSO', 'MCPSO-GS5+reinit', 'DCPSO']:
    it = h.calibrate(name, BUDGET); errs, sw = [], []
    for s in SEEDS:
        X0 = np.random.default_rng(s).uniform(-100, 100, (N0, h.D))   # same X0 for every algorithm
        np.random.seed(1000 + 37 * FID + s)
        o = h.Obj(h.all_functions[FID], BUDGET); a = h.build(name, o, it)
        o(X0)                                                         # evaluate the shared initial population
        tr = [(o.n, o.best, 0)]
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                COMMON['X0'] = X0; a.init(); COMMON['X0'] = None
                tr.append((o.n, o.best, len(a.swarms)))
                for _ in range(it): h.step(a); tr.append((o.n, o.best, len(a.swarms)))
        except h.Budget: pass
        finally: COMMON['X0'] = None
        tr = np.array(tr, dtype=float)
        if len(tr) > 1: tr[0, 2] = tr[1, 2]                          # before init finishes, count the initial swarms
        idx = np.clip(np.searchsorted(tr[:, 0], grid, side='right') - 1, 0, len(tr) - 1)
        e = tr[idx, 1] - 100 * (FID + 1); n = tr[idx, 2]
        errs.append(e); sw.append(n)
    out[name] = (np.array(errs), np.array(sw)); print(name, 'done', np.mean(np.array(errs)[:, -1]), flush=True)
np.savez(_os.path.join(_EXP, 'results', 'convergence', f'convergence_F{FID+1}.npz'), grid=grid, **{k + '|err': v[0] for k, v in out.items()}, **{k + '|sw': v[1] for k, v in out.items()})
