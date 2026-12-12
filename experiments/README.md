# Benchmarking Decomposition- and Merging-Based Cooperative PSO on CEC2017

This folder sits inside the `pso_research` repo, next to `Algorithms/` and `Policies/`.
It does **not modify any repo file**. Every fix is a subclass or a small patch applied at run time, so each
change can be switched on and off and compared against the original code.

## Layout

```
experiments/
├── README.md
├── src/                         algorithm code; each file is also a command-line runner
│   ├── benchmark.py             fixed-budget runner + fixes to the existing split/merge policies
│   ├── mcpso_variants.py        MCPSO redesign (MCPSO-GS5+reinit) and DCPSO+reinit
│   └── interaction_grouping.py  differential-grouping variants (MCPSO-DG-GS5...)
├── scripts/                     scripts that produce new data
│   ├── run_convergence.py       convergence curves for DCPSO, MCPSO, MCPSO-GS5+reinit
│   ├── run_convergence_vmax.py  convergence curve for MCPSO-GS5+reinit+vmax10%
│   ├── check_f1_boundary.py     F1 velocity-limit / boundary-pinning test
│   └── check_interactions.py    share of interacting variable pairs per function
├── analysis/                    tables and figures built from saved results (no optimisation runs)
│   ├── analyze.py               mean ranks and win/lose/tie counts
│   ├── make_table.py            full markdown results tables
│   ├── plot_convergence.py      convergence plots (one per function + grid)
│   └── plot_fig1.py             redo of report Fig. 1 (swarm count and error)
├── results/
│   ├── raw/30D/, raw/100D/      one CSV per variant: variant, function, seed, error, FEs used
│   ├── convergence/             convergence_F<k>.npz and convergence_F<k>_vmax.npz (error vs FEs, every run)
│   └── tables/                  results_30D_table.md, results_100D_table.md, mean_errors_100D.csv
└── figures/
    ├── convergence/             convergence_F<k>.png/.pdf and convergence_all.png/.pdf (grid)
    └── fig1_F5.png/.pdf
```

`src/` files import each other: `mcpso_variants.py` imports `benchmark.py`, and `interaction_grouping.py` imports both.
Every script finds the repo and `src/` from its own location, so it can be run from any folder.

## `src/benchmark.py`: fixed-budget runner + fixes to the existing policies

- **`Obj`** wraps a CEC2017 function. It counts every function evaluation (FE), stops the run with a
  `Budget` exception when the budget is reached, and records the best value ever evaluated.
  Results are reported as error `F(x) - F(x*)` (`F(x*)` = 100 × function number).
- **`step()`** is one iteration: update velocities and positions, evaluate, then run the split/merge policy.
- **`calibrate()`** finds how many iterations a schedule-based policy (interval split/merge, RCPSO)
  can run within the FE budget, so its phases still span the whole run.
- **`FIDS`**: all CEC2017 functions except F2, which is officially deprecated.
- Dimension is set with the `DIMS` environment variable (default 30). Particles per swarm `P = 30`.

| Code | What it changes |
|---|---|
| `rel_stagnation()` | Stagnation test on **relative** improvement `(f_prev - f)/|f_prev| < eps` instead of an absolute threshold. |
| `RelStagSplit` | Stagnation-based split using the relative test, longer patience, optional minimum group size (`min_dims`). |
| `monotone_set_fitness()` | The context vector is only overwritten when its fitness really improves. |
| `FixedRandomMerge` | Stagnation merge with the relative test, choosing a partner from **all** other swarms. |
| `RegroupRCPSO` | RCPSO whose merges join randomly chosen swarms, so merges create new variable groups. |

## `src/mcpso_variants.py`: MCPSO redesign

- **`MergeX`**: interval merge with options `regroup` (merge random swarms), `elite` (keep the best solution
  as particle 0) and `reinit=0.05` (**re-spread** the merged swarm's particles around the best solution with
  Gaussian noise of 5% of the range). The number of merge steps follows the actual number of starting swarms.
- **`grouped_create(g)`**: start MCPSO from randomly assigned groups of `g` variables instead of 1D swarms.
- **`SplitX`**: the same re-spread applied to DCPSO at each split (fairness check).
- Main variant **`MCPSO-GS5+reinit`**: **GS5** = 5 variables per starting swarm (D/5 swarms, 20 at 100D),
  `+reinit` = re-spread at merges.

## `src/interaction_grouping.py`: differential grouping

- **`interaction_matrix()`**: tests every pair of variables at one random point; costs `1 + D + D(D-1)/2` FEs
  (5,051 at 100D), **charged to the budget**. Variables i and j interact if moving j changes the effect of
  moving i by more than `1e-8 × max|f|`.
- **`make_groups()`**: connected components of the interaction graph; components larger than `cap` are cut
  into neighbouring chunks of `target` variables, small ones are packed into groups of about `target`.
- Variants `MCPSO-DG-GS5+reinit` and `MCPSO-DG-GS5-C20+reinit`. **DG** = differential grouping (interaction-based),
  **GS5** = target of 5 variables per group, **C20** = interacting clusters of up to 20 variables kept intact
  (default 10). On most functions the interaction graph is one large cluster that is cut into groups of 5
  either way, so the two give identical results there.
- Output rows have three extra columns: interaction density, number of groups, largest group.

## How to run

Run from the `experiments/` folder (or give the same paths from anywhere).

```bash
# 1. optimisation runs -> results/raw/
python src/benchmark.py DCPSO results/raw/30D/DCPSO.csv 10 300000                              # 30D
DIMS=100 python src/mcpso_variants.py MCPSO-GS5+reinit results/raw/100D/MCPSO-GS5+reinit.csv 1000000 10
DIMS=100 python src/interaction_grouping.py MCPSO-DG-GS5+reinit results/raw/100D/MCPSO-DG-GS5+reinit.csv 1000000 10

# 2. tables -> results/tables/
python analysis/analyze.py save                                    # 100D ranks + W/L/T, saves mean errors
RES=results/raw/30D python analysis/analyze.py
python analysis/make_table.py results/raw/100D > results/tables/results_100D_table.md
python analysis/make_table.py results/raw/30D  > results/tables/results_30D_table.md

# 3. convergence data -> results/convergence/, figures -> figures/
for k in 0 4 13 29; do FID=$k python scripts/run_convergence.py; FID=$k python scripts/run_convergence_vmax.py; done
python analysis/plot_convergence.py 1,5,14,30
python analysis/plot_fig1.py 5 "F5 (rotated Rastrigin)"
```

Note the argument order differs: `benchmark.py <variant> <out> [seeds] [budget]`, while
`mcpso_variants.py` and `interaction_grouping.py` take `<variant> <out> <budget> <seeds>`.
To run two variants at once on two cores, use `xargs -P 2` over a list of variant names.
Run time is about 0.5 s per run at 30D and 3 to 10 s per run at 100D.

## Main results (100D, 1M FEs, 10 seeds; W/L/T against vanilla DCPSO, rank-sum p < 0.05)

| Variant | Mean rank | vs DCPSO |
|---|---|---|
| MCPSO-GS5+reinit | 2.52 | 16/0/13 |
| MCPSO-DG-GS5+reinit | 2.71 | 16/1/12 |
| MCPSO-DG-GS5-C20+reinit | 2.81 | 17/3/9 |
| DCPSO+reinit | 3.97 | 4/3/22 |
| MCPSO | 4.07 | 7/3/19 |
| DCPSO | 4.93 | - |

Full per-function tables are in `results/tables/`. Differential grouping beats random groups on F1, F5, F7 to F10
and F17 (F9: error 44 vs 2.3e4) and loses on F11, F14, F19 and F30, likely because the single relative threshold
misses interactions inside hybrid functions (not yet confirmed).

## Known limitations

- 10 seeds, not the 51 the CEC protocol uses; no multiple-comparison correction.
- Group size 5, re-spread 5%, and the interaction threshold were not tuned.
- The interaction test uses one base point and one step size, so it can miss interactions.
- F1 (bent cigar) can get pinned where its narrow valley meets the box boundary: one coordinate clipped at
  ±100, together with the valley, fixes a single point, so different seeds and algorithms end at the same
  error (for example 61,370). Positions are clipped but velocities are not limited. A velocity limit of 10% of
  the range lowers the mean F1 error from 4.6e7 to 1.6e4 for MCPSO-GS5+reinit (mostly by removing one failed run)
  and from 1.8e4 to 3.0e3 for DCPSO, but does not remove the pinning (`scripts/check_f1_boundary.py`).
  The main tables use the original velocity update.
- DCPSO's first 30 evaluations are at the origin x = 0: `Swarm.pbest_pos` starts as zeros and
  `DCPSO.set_fitness_of_swarm` scores the pbests before the positions (MCPSO does not). Left unchanged here.
- The CEC2017 rotation matrices (official files, identical to the repo's `data.pkl`) are sparse and not
  orthogonal, so many functions are only partly non-separable (`scripts/check_interactions.py`).
