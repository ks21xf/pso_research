# MCPSO-specific ablations on top of benchmark.py (same budget, seeds, functions).
import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); _REPO = _os.environ.get("PSO_REPO", _os.path.dirname(_os.path.dirname(_HERE)))
import sys, types, numpy as np
sys.path.insert(0, _HERE)
import benchmark as H
from Policies.interval_based_merge_policy import IntervalBasedMergePolicy

class MergeX(IntervalBasedMergePolicy):
    """Interval merge with optional random regrouping and elitist re-seeding after each merge."""
    def __init__(self, merge_factor, regroup=False, elite=False, reinit=0.0):
        super().__init__(merge_factor); self.regroup, self.elite, self.reinit = regroup, elite, reinit
    def determine_merge_intervals(self, a):
        # number of merge steps depends on how many swarms we start with, not on D
        n = max(len(a.swarms), 2)
        self.merge_intervals = np.int64(a.num_iterations / (1 + np.log(n) / np.log(self.merge_factor)))
    def det_groupings(self, a):
        sw = list(a.swarms)
        if self.regroup: sw = [sw[i] for i in np.random.permutation(len(sw))]
        return [sw[i:i + self.merge_factor] for i in range(0, len(sw), self.merge_factor)]
    def merge_swarms(self, a):
        super().merge_swarms(a)
        for s in a.swarms:
            s.velocity[:] = 0  # children velocities are unrelated across the new joint space
            if self.reinit > 0:
                # re-spread particles around the context vector so the merged swarm can still search
                c = a.context_vector[s.indices]; sig = self.reinit * (s.upper_bounds - s.lower_bounds)
                s.position = np.clip(c + np.random.normal(size=s.position.shape) * sig, s.lower_bounds, s.upper_bounds)
                s.position[0] = c; s.pbest_pos = s.position.copy()
            if self.elite:
                # put the context vector (best joint solution) into the merged swarm as particle 0
                s.position[0] = a.context_vector[s.indices]; s.pbest_pos[0] = s.position[0].copy()
            s.gbest_pos = a.context_vector[s.indices].copy(); s.gbest_fit = np.inf
            a.set_fitness_of_swarm(s)  # re-score pbests and positions in the current context

def grouped_create(g):
    def create_swarm(self):
        idx = np.random.permutation(self.dims) if g > 1 else np.arange(self.dims)
        for k in range(0, self.dims, g):
            ii = list(idx[k:k + g])
            self.swarms.append(self.merge_policy.create_swarm(self, [self.upper_bounds[i] for i in ii],
                                                              [self.lower_bounds[i] for i in ii], ii))
        self._build_context_vector(False)
    return create_swarm

class SplitX(H.IntervalBasedSplitPolicy):
    """Interval split that re-spreads each new sub-swarm around the context vector (fairness check)."""
    def __init__(self, split_factor, reinit=0.05):
        super().__init__(split_factor); self.reinit = reinit
    def split_swarms(self, a):
        super().split_swarms(a)
        for s in a.swarms:
            c = a.context_vector[s.indices]; sig = self.reinit * (s.upper_bounds - s.lower_bounds)
            s.position = np.clip(c + np.random.normal(size=s.position.shape) * sig, s.lower_bounds, s.upper_bounds)
            s.position[0] = c; s.pbest_pos = s.position.copy(); s.velocity = np.zeros_like(s.position)

NEW = {
  'DCPSO+reinit':       (dict(kind='d'), lambda: SplitX(3)),
  'MCPSO-P10':          (dict(P=10), lambda: H.IntervalBasedMergePolicy(3)),
  'MCPSO-GS5':           (dict(g=5), lambda: MergeX(3)),
  'MCPSO-elite':        (dict(), lambda: MergeX(3, elite=True)),
  'MCPSO-regroup':      (dict(), lambda: MergeX(3, regroup=True)),
  'MCPSO-GS5+elite+rg':  (dict(g=5), lambda: MergeX(3, regroup=True, elite=True)),
  'MCPSO-reinit':       (dict(), lambda: MergeX(3, elite=True, reinit=0.05)),
  'MCPSO-GS5+reinit':    (dict(g=5), lambda: MergeX(3, elite=True, reinit=0.05)),
  'MCPSO-GS5+elite+rg-P10': (dict(g=5, P=10), lambda: MergeX(3, regroup=True, elite=True)),
}
_orig_build = H.build
def build(name, f, iters):
    if name not in NEW: return _orig_build(name, f, iters)
    opt, mk = NEW[name]
    P = opt.get('P', H.P)
    if opt.get('kind') == 'd':
        a = H.dcpso.DCPSO(split_policy=mk(), verbose=False, swarm_size=P, dims=H.D, upper_bounds=[100]*H.D,
                          lower_bounds=[-100]*H.D, obj_function=f, num_iterations=iters, neighborhood_size=3)
        a._pol = a.split_policy; a._kind = 'd'; return a
    a = H.mcpso.MCPSO(merge_policy=mk(), swarm_size=P, dims=H.D, upper_bounds=[100]*H.D, lower_bounds=[-100]*H.D,
                      obj_function=f, num_iterations=iters, neighborhood_size=3)
    a._pol = a.merge_policy; a._kind = 'm'
    if opt.get('g', 1) > 1: a.create_swarm = types.MethodType(grouped_create(opt['g']), a)
    return a
H.build = build
for k in NEW: H.VARIANTS[k] = (NEW[k][0].get('kind','m'), None, True, False)

if __name__ == '__main__':
    import warnings; warnings.filterwarnings('ignore')
    name, out = sys.argv[1], sys.argv[2]
    budget = int(sys.argv[3]) if len(sys.argv) > 3 else 300000
    seeds = int(sys.argv[4]) if len(sys.argv) > 4 else 10
    iters = H.calibrate(name, budget)
    with open(out, 'w') as fh:
        fh.write(f"# variant={name} iters={iters} budget={budget}\n")
        for fid in H.FIDS:
            for s in range(seeds):
                err, n = H.run(name, fid, 1000 + 37 * fid + s, budget, iters)
                fh.write(f"{name},F{fid+1},{s},{err:.6e},{n}\n"); fh.flush()
