# Fixed-budget benchmark runner (same number of function evaluations for every algorithm) and fixes to the existing split/merge policies, CEC2017 (30D by default; set DIMS=100 for 100D).
# Usage: [DIMS=100] python benchmark.py <variant> <out.csv> [seeds] [budget]
import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); _REPO = _os.environ.get("PSO_REPO", _os.path.dirname(_os.path.dirname(_HERE)))
import sys, types, io, contextlib, numpy as np
sys.path.insert(0, _REPO)
from Algorithms import dcpso, mcpso
from Algorithms.swarm import Swarm
from cec2017.functions import all_functions
from Policies.interval_based_split_policy import IntervalBasedSplitPolicy
from Policies.interval_based_merge_policy import IntervalBasedMergePolicy
from Policies.stagnation_based_split_policy import StagnationBasedSplitPolicy
from Policies.random_merge_policy import RandomMergePolicy
from Policies.diversity_based_merge_policy import DiversityBasedMergePolicy
from Policies.repeating_interval_based_policy import RepeatingIntervalBasedPolicy

import os
D = int(os.environ.get("DIMS", 30))
P = 30          # particles per swarm
FIDS = [i for i in range(30) if i != 1]   # drop deprecated F2

class Budget(Exception): pass

class Obj:
    """Counts FEs, enforces the budget, records best fitness ever evaluated."""
    def __init__(self, f, budget):
        self.f, self.budget, self.n, self.best = f, budget, 0, np.inf
    def __call__(self, x):
        x = np.atleast_2d(x)
        if self.n + x.shape[0] > self.budget: raise Budget
        self.n += x.shape[0]
        y = self.f(x); self.best = min(self.best, float(np.min(y))); return y

# ---------------- fixes ----------------
def rel_stagnation(swarm, eps):
    """relative-improvement stagnation test instead of absolute threshold"""
    if swarm.prev_gbest_fit is None or not np.isfinite(swarm.prev_gbest_fit):
        swarm.prev_gbest_fit = swarm.gbest_fit; return
    denom = max(abs(swarm.prev_gbest_fit), 1e-12)
    if (swarm.prev_gbest_fit - swarm.gbest_fit) / denom < eps: swarm.stagnation_counter += 1
    else: swarm.stagnation_counter = 0
    swarm.prev_gbest_fit = swarm.gbest_fit

def monotone_set_fitness(self, s, init=False):
    """DCPSO fitness update that only writes the context vector when it really improves it."""
    if not hasattr(self, 'cv_fit'):
        self.cv_fit = float(self.obj_function(np.atleast_2d(self.context_vector))[0])
    cm = np.tile(self.context_vector, (self.swarm_size_pso, 1))
    if not init:
        cm[:, s.indices] = s.pbest_pos; s.pbest_fit = self.obj_function(cm)
    cm[:, s.indices] = s.position; s.fitness = self.obj_function(cm)
    if init: s.pbest_pos = s.position.copy(); s.pbest_fit = s.fitness.copy()
    else:
        imp = s.pbest_fit > s.fitness
        s.pbest_pos = np.where(imp[:, None], s.position, s.pbest_pos); s.pbest_fit = np.where(imp, s.fitness, s.pbest_fit)
    k = int(np.argmin(s.pbest_fit))
    if s.pbest_fit[k] < self.cv_fit:
        self.context_vector[s.indices] = s.pbest_pos[k].copy(); self.cv_fit = float(s.pbest_fit[k])
    s.gbest_pos = self.context_vector[s.indices].copy(); s.gbest_fit = self.cv_fit

class RelStagSplit(StagnationBasedSplitPolicy):
    def __init__(self, patience, eps, split_factor, min_dims=1):
        super().__init__(patience, eps, split_factor); self.eps = eps; self.min_dims = min_dims
    def execute(self, a):
        new = []
        for i, s in enumerate(a.swarms):
            rel_stagnation(s, self.eps)
            if s.stagnation_counter >= self.patience and s.dims > self.min_dims:
                new.extend(self.split_swarm_of_index(i, a))
            else: new.append(s)
        a.swarms = new

class FixedRandomMerge(RandomMergePolicy):
    """relative stagnation + partner drawn from ALL other swarms (stagnated ones included)"""
    def __init__(self, patience, eps):
        super().__init__(patience=patience, stagnation_threshold=eps); self.eps = eps
    def execute(self, a):
        stag = []
        for s in a.swarms:
            rel_stagnation(s, self.eps)
            if s.stagnation_counter >= self.patience: stag.append(s)
        np.random.shuffle(stag)
        for s in stag:
            if len(a.swarms) <= 1: break
            if s not in a.swarms: continue
            others = [o for o in a.swarms if o is not s]
            o = others[np.random.randint(len(others))]
            a.swarms = [x for x in a.swarms if x is not s and x is not o]
            a.swarms.append(self.merge_stagnated_swarms([s, o], a))

class RegroupRCPSO(RepeatingIntervalBasedPolicy):
    """RCPSO whose merges join randomly chosen swarms, so each merge forms new variable groups"""
    def det_groupings_for_merge(self, a):
        order = np.random.permutation(len(a.swarms))
        sw = [a.swarms[i] for i in order]
        return [sw[i:i + self.merge_factor] for i in range(0, len(sw), self.merge_factor)]

class Never:
    def create_swarm(self, a, u, l, idx):
        return Swarm(swarm_size=a.swarm_size_pso, upper_bounds=u, lower_bounds=l, indices=idx, neighborhood_size=a.neighborhood_size_pso)
    def execute(self, a): pass

# --------------- variants ----------------
# kind: 'd' DCPSO driver, 'm' MCPSO driver.  sched: True if the policy needs num_iterations calibrated to the budget
VARIANTS = {
  'PSO':            ('d', lambda: Never(), False, False),
  'DCPSO':          ('d', lambda: IntervalBasedSplitPolicy(3), True, False),
  'DCPSO+mono':     ('d', lambda: IntervalBasedSplitPolicy(3), True, True),
  'MCPSO':          ('m', lambda: IntervalBasedMergePolicy(3), True, False),
  'StagDCPSO':      ('d', lambda: StagnationBasedSplitPolicy(2, 1e-2, 3), False, False),
  'StagDCPSO+rel':  ('d', lambda: RelStagSplit(20, 1e-3, 3), False, False),
  'StagDCPSO+rel+mono': ('d', lambda: RelStagSplit(20, 1e-3, 3), False, True),
  'StagDCPSO+rel+min3': ('d', lambda: RelStagSplit(20, 1e-3, 3, min_dims=3), False, False),
  'RandMerge':      ('m', lambda: RandomMergePolicy(patience=5, stagnation_threshold=1e-8), False, False),
  'HighDivMerge':   ('m', lambda: DiversityBasedMergePolicy(stagnation_threshold=1e-8, patience=5, merge_on_high_diversity=True), False, False),
  'RandMerge+fix':  ('m', lambda: FixedRandomMerge(20, 1e-3), False, False),
  'RCPSO80':        ('d', lambda: RepeatingIntervalBasedPolicy(2, 2, 80, 'split'), True, False),
  'RCPSO80+mono':   ('d', lambda: RepeatingIntervalBasedPolicy(2, 2, 80, 'split'), True, True),
  'RCPSO80+regroup':('d', lambda: RegroupRCPSO(2, 2, 80, 'split'), True, False),
  'RCPSO10+regroup':('d', lambda: RegroupRCPSO(2, 2, 10, 'split'), True, False),
}

def build(name, f, iters):
    kind, mk, _, mono = VARIANTS[name]
    kw = dict(swarm_size=P, dims=D, upper_bounds=[100]*D, lower_bounds=[-100]*D,
              obj_function=f, num_iterations=iters, neighborhood_size=3)
    if kind == 'm':
        a = mcpso.MCPSO(merge_policy=mk(), **kw); a._pol = a.merge_policy
    else:
        a = dcpso.DCPSO(split_policy=mk(), verbose=False, **kw); a._pol = a.split_policy
        if mono: a.set_fitness_of_swarm = types.MethodType(monotone_set_fitness, a)
    a._kind = kind
    return a

def step(a):
    for s in a.swarms: s.update_velocity(); s.update_position()
    if a._kind == 'm': a.set_swarm_fitness()
    else:
        for s in a.swarms: a.set_fitness_of_swarm(s)
    a._pol.execute(a)

def fes_for(name, iters):
    """FEs a schedule-driven variant uses for a given iteration count (sphere, deterministic schedule)"""
    np.random.seed(0)
    o = Obj(lambda x: np.sum(x**2, axis=1), 10**12)
    a = build(name, o, iters)
    with contextlib.redirect_stdout(io.StringIO()):
        a.init()
        for _ in range(iters): step(a)
    return o.n

def calibrate(name, budget):
    lo, hi = 10, 20000
    while hi - lo > 5:
        mid = (lo + hi) // 2
        if fes_for(name, mid) <= budget: lo = mid
        else: hi = mid
    return lo

def run(name, fid, seed, budget, iters):
    np.random.seed(seed)
    o = Obj(all_functions[fid], budget)
    a = build(name, o, iters)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            a.init()
            for _ in range(iters): step(a)
    except Budget: pass
    return o.best - 100 * (fid + 1), o.n

if __name__ == '__main__':
    import warnings; warnings.filterwarnings('ignore')
    name, out = sys.argv[1], sys.argv[2]
    seeds = int(sys.argv[3]) if len(sys.argv) > 3 else 10
    budget = int(sys.argv[4]) if len(sys.argv) > 4 else 300000
    iters = calibrate(name, budget) if VARIANTS[name][2] else 10**7
    with open(out, 'w') as fh:
        fh.write(f"# variant={name} iters={iters} budget={budget}\n")
        for fid in FIDS:
            for s in range(seeds):
                err, n = run(name, fid, 1000 + 37 * fid + s, budget, iters)
                fh.write(f"{name},F{fid+1},{s},{err:.6e},{n}\n"); fh.flush()
