# F1 boundary check: velocity limit and absorbing walls on CEC2017 F1 (bent cigar), 100D, 1M FEs, 10 seeds.
# Reports mean error, how many runs repeat the same value, and how many coordinates sit at the bounds. Run: python scripts/check_f1_boundary.py
import os, sys, io, contextlib, warnings, numpy as np
_HERE = os.path.dirname(os.path.abspath(__file__)); _SRC = os.path.join(os.path.dirname(_HERE), 'src')
os.environ['DIMS'] = '100'; warnings.filterwarnings('ignore')
sys.path.insert(0, _SRC); sys.argv = ['x']
import mcpso_variants, benchmark as H
from Algorithms.swarm import Swarm

_orig_vel, _orig_pos = Swarm.update_velocity, Swarm.update_position
MODE = {'vmax': None, 'absorb': False}

def vel(self):
    _orig_vel(self)
    if MODE['vmax'] is not None:
        vm = MODE['vmax'] * (np.asarray(self.upper_bounds) - np.asarray(self.lower_bounds))
        self.velocity = np.clip(self.velocity, -vm, vm)

def pos(self):
    _orig_pos(self)
    if MODE['absorb']:
        # zero the velocity of any coordinate that was clipped, so it does not keep pushing into the wall
        at = (self.position <= self.lower_bounds) | (self.position >= self.upper_bounds)
        self.velocity[at] = 0.0
Swarm.update_velocity, Swarm.update_position = vel, pos

SETTINGS = {
    'no limit (current)':  dict(vmax=None, absorb=False),
    'vmax = 20% of range': dict(vmax=0.2, absorb=False),
    'vmax = 10% of range': dict(vmax=0.1, absorb=False),
    'absorbing walls':     dict(vmax=None, absorb=True),
}
FID, BUDGET = 0, 1_000_000
for alg in ['MCPSO-GS5+reinit', 'DCPSO']:
    iters = H.calibrate(alg, BUDGET)
    for label, cfg in SETTINGS.items():
        MODE.update(cfg)
        errs, cv_bound, part_bound = [], [], []
        for s in range(10):
            np.random.seed(1000 + 37 * FID + s)
            o = H.Obj(H.all_functions[FID], BUDGET); a = H.build(alg, o, iters)
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    a.init()
                    for _ in range(iters): H.step(a)
            except H.Budget: pass
            cv = a.context_vector
            cv_bound.append(np.mean(np.abs(cv) >= 100 - 1e-9))
            P = np.concatenate([sw.position for sw in a.swarms], axis=1) if len(a.swarms) else cv[None]
            part_bound.append(np.mean(np.abs(P) >= 100 - 1e-9))
            errs.append(o.best - 100)
        errs = np.array(errs)
        print(f"{alg:16s} {label:20s} mean={errs.mean():10.3e} "
              f"distinct={len(np.unique(np.round(errs, 6)))}/10  "
              f"best-solution coords at bound={100*np.mean(cv_bound):5.1f}%  particle coords at bound={100*np.mean(part_bound):5.1f}%",
              flush=True)
        print("   errors:", " ".join(f"{e:.4g}" for e in errs), flush=True)
