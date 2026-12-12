# Interaction-based grouping (DG2-style, exhaustive pairwise) feeding MCPSO with merge re-spread.
# FEs spent on grouping are charged to the same budget through the Obj wrapper.
import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); _REPO = _os.environ.get("PSO_REPO", _os.path.dirname(_os.path.dirname(_HERE)))
import sys, types, numpy as np
sys.path.insert(0, _HERE)
import mcpso_variants as H2
import benchmark as H

def interaction_matrix(f, D, delta=20.0, rel_eps=1e-8, rng=None):
    """Pairwise differential-grouping test. Cost: 1 + D + D(D-1)/2 FEs in one batch."""
    rng = rng or np.random
    x = rng.uniform(-80, 80, D)
    I, J = np.triu_indices(D, 1)
    X = np.empty((1 + D + len(I), D))
    X[0] = x
    X[1:1 + D] = x; X[1 + np.arange(D), np.arange(D)] += delta
    X[1 + D:] = x; X[1 + D + np.arange(len(I)), I] += delta; X[1 + D + np.arange(len(I)), J] += delta
    y = f(X)
    f0, fi, fij = y[0], y[1:1 + D], y[1 + D:]
    d1 = fi[I] - f0                     # effect of moving i
    d2 = fij - fi[J]                    # effect of moving i after j moved
    eps = rel_eps * np.max(np.abs(y))
    A = np.zeros((D, D), bool); hit = np.abs(d1 - d2) > eps
    A[I[hit], J[hit]] = True; A |= A.T
    return A

def make_groups(A, target=5, cap=10):
    """Connected components of the interaction graph, then:
       components larger than cap are cut into BFS-ordered chunks of `target` (keeps neighbours together);
       small components are packed together into groups of about `target`."""
    D = len(A); seen = np.zeros(D, bool); comps = []
    for s in np.random.permutation(D):
        if seen[s]: continue
        order, q = [], [s]; seen[s] = True
        while q:
            u = q.pop(0); order.append(u)
            for v in np.flatnonzero(A[u]):
                if not seen[v]: seen[v] = True; q.append(v)
        comps.append(order)
    big = [c for c in comps if len(c) > cap]; small = [c for c in comps if len(c) <= cap]
    groups = [c[k:k + target] for c in big for k in range(0, len(c), target)]
    small.sort(key=len, reverse=True); bins = []
    for c in small:                     # first-fit packing of whole small components
        for b in bins:
            if len(b) + len(c) <= max(target, len(c)): b.extend(c); break
        else: bins.append(list(c))
    return groups + bins

def dg_create(target, cap):
    def create_swarm(self):
        A = interaction_matrix(self.obj_function, self.dims)
        self._groups_info = make_groups(A, target, cap)
        self._density = A.sum() / (self.dims * (self.dims - 1))
        for ii in self._groups_info:
            ii = [int(i) for i in ii]
            self.swarms.append(self.merge_policy.create_swarm(self, [self.upper_bounds[i] for i in ii],
                                                              [self.lower_bounds[i] for i in ii], ii))
        self._build_context_vector(False)
    return create_swarm

NEW3 = {
    'MCPSO-DG-GS5+reinit':  (5, 10),
    'MCPSO-DG-GS5-C20+reinit': (5, 20),   # allow intact interacting clusters up to 20 variables
}
_b = H.build
def build(name, f, iters):
    if name not in NEW3: return _b(name, f, iters)
    target, cap = NEW3[name]
    a = H.mcpso.MCPSO(merge_policy=H2.MergeX(3, elite=True, reinit=0.05), swarm_size=H.P, dims=H.D,
                      upper_bounds=[100]*H.D, lower_bounds=[-100]*H.D, obj_function=f,
                      num_iterations=iters, neighborhood_size=3)
    a._pol = a.merge_policy; a._kind = 'm'
    a.create_swarm = types.MethodType(dg_create(target, cap), a)
    return a
H.build = build
for k in NEW3: H.VARIANTS[k] = ('m', None, True, False)

# Note: H.calibrate() runs the schedule on a sphere function, where the grouping gives 20 groups of 5
# (same as MCPSO-GS5). On real functions the group count can differ, so the main loop below keeps
# stepping until the FE budget is used up instead of stopping at `iters`.

if __name__ == '__main__':
    import warnings; warnings.filterwarnings('ignore')
    name, out = sys.argv[1], sys.argv[2]
    budget = int(sys.argv[3]); seeds = int(sys.argv[4])
    iters = H.calibrate(name, budget)
    with open(out, 'w') as fh:
        fh.write(f"# variant={name} iters={iters} budget={budget}\n")
        for fid in H.FIDS:
            for s in range(seeds):
                np.random.seed(1000 + 37 * fid + s)
                o = H.Obj(H.all_functions[fid], budget); a = build(name, o, iters)
                import io, contextlib
                try:
                    with contextlib.redirect_stdout(io.StringIO()):
                        a.init()
                        while True: H.step(a)   # run to the full FE budget
                except H.Budget: pass
                ng = len(a._groups_info); mx = max(len(g) for g in a._groups_info)
                fh.write(f"{name},F{fid+1},{s},{o.best - 100*(fid+1):.6e},{o.n},{a._density:.3f},{ng},{mx}\n"); fh.flush()
