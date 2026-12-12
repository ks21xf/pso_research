# Differential-grouping style test: fraction of random variable pairs that interact, CEC2017 100D.
import os as _os; _HERE = _os.path.dirname(_os.path.abspath(__file__)); _EXP = _os.path.dirname(_HERE); _SRC = _os.path.join(_EXP, "src"); _REPO = _os.environ.get("PSO_REPO", _os.path.dirname(_EXP))
import sys, warnings, numpy as np
warnings.filterwarnings('ignore'); sys.path.insert(0, _REPO)
from cec2017.functions import all_functions
from cec2017 import simple
D, PAIRS, rng = 100, 300, np.random.default_rng(0)
def frac(f, rot=True):
    x = rng.uniform(-100, 100, D); pairs = set()
    while len(pairs) < PAIRS:
        i, j = rng.choice(D, 2, replace=False); pairs.add((min(i, j), max(i, j)))
    X = []
    for i, j in pairs:
        a = x.copy(); b = x.copy(); b[i] += 20; c = x.copy(); c[j] += 20; d = c.copy(); d[i] += 20
        X += [a, b, c, d]
    X = np.array(X); y = f(X) if rot else f(X, rotation=np.eye(D))
    y = y.reshape(-1, 4); d1 = y[:, 1] - y[:, 0]; d2 = y[:, 3] - y[:, 2]
    eps = 1e-9 * np.abs(y).max(1)
    return np.mean(np.abs(d1 - d2) > eps)
for k in [1, 3, 4, 5, 9, 10, 12, 15, 20, 21, 25, 29]:
    print(f"F{k+1}: {frac(all_functions[k])*100:5.1f}% of pairs interact", flush=True)
print(f"F5 with rotation removed: {frac(simple.f5, rot=False)*100:.1f}%")
