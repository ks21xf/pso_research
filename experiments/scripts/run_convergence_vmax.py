# Adds one curve to the convergence data: MCPSO-GS5+reinit with the velocity limited to 10% of the search range
# (|v_d| <= 0.1 * (upper_d - lower_d)), same shared initial population and seeds as run_convergence.py.
# Run: FID=4 python scripts/run_convergence_vmax.py   (FID is the 0-based index: 4 = F5).
# Saves results/convergence/convergence_F<k>_vmax.npz.
import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); _EXP = _os.path.dirname(_HERE); _SRC = _os.path.join(_EXP, "src"); _REPO = _os.environ.get("PSO_REPO", _os.path.dirname(_EXP))
import os, sys, io, contextlib, warnings, numpy as np
os.environ['DIMS'] = '100'; warnings.filterwarnings('ignore')
sys.path.insert(0, _SRC); sys.argv = ['x']
import mcpso_variants, benchmark as h
from Algorithms.swarm import Swarm

FID, BUDGET, SEEDS = int(os.environ.get('FID', 4)), 1_000_000, range(10)
VMAX = 0.1                                # fraction of the search range
N0 = 30
grid = np.concatenate([[N0], np.linspace(0, BUDGET, 401)[1:]])
ALG, LABEL = 'MCPSO-GS5+reinit', 'MCPSO-GS5+reinit+vmax10%'

COMMON = {'X0': None}
_orig_init, _orig_vel = Swarm.__init__, Swarm.update_velocity
def _init(self, *args, **kw):
    _orig_init(self, *args, **kw)
    if COMMON['X0'] is not None:
        self.position = COMMON['X0'][:, self.indices].copy()
def _vel(self):
    _orig_vel(self)
    vm = VMAX * (np.asarray(self.upper_bounds) - np.asarray(self.lower_bounds))
    self.velocity = np.clip(self.velocity, -vm, vm)
Swarm.__init__, Swarm.update_velocity = _init, _vel

it = h.calibrate(ALG, BUDGET); errs, sw = [], []
for s in SEEDS:
    X0 = np.random.default_rng(s).uniform(-100, 100, (N0, h.D))   # same X0 as run_convergence.py
    np.random.seed(1000 + 37 * FID + s)
    o = h.Obj(h.all_functions[FID], BUDGET); a = h.build(ALG, o, it)
    o(X0)
    tr = [(o.n, o.best, 0)]
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            COMMON['X0'] = X0; a.init(); COMMON['X0'] = None
            tr.append((o.n, o.best, len(a.swarms)))
            for _ in range(it): h.step(a); tr.append((o.n, o.best, len(a.swarms)))
    except h.Budget: pass
    finally: COMMON['X0'] = None
    tr = np.array(tr, dtype=float)
    if len(tr) > 1: tr[0, 2] = tr[1, 2]
    idx = np.clip(np.searchsorted(tr[:, 0], grid, side='right') - 1, 0, len(tr) - 1)
    errs.append(tr[idx, 1] - 100 * (FID + 1)); sw.append(tr[idx, 2])
print(LABEL, 'done', np.mean(np.array(errs)[:, -1]), flush=True)
np.savez(_os.path.join(_EXP, 'results', 'convergence', f'convergence_F{FID+1}_vmax.npz'), grid=grid, **{LABEL + '|err': np.array(errs), LABEL + '|sw': np.array(sw)})
