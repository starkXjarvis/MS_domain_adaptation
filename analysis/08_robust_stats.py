"""Step 8: robustness of the Hannover comparisons to the rotation structure of the tasks.

The nine Hannover tasks form three clusters: the three target tools of one machine share the same source set and the
same machine shift. This script adds, for every comparison of Tables 5 and 6:
  * Holm-adjusted Wilcoxon p (within each table)
  * matched-pairs rank-biserial correlation (effect size)
  * a cluster bootstrap CI that resamples rotations, then tools, then seeds
  * the rotation-level sign-flip test (all tools of a rotation flipped together)
  * the number of rotations whose mean favours the first learner
  * the mean within-task seed SD of the paired difference
and the comparisons that involve the no-target multi-source control MS-ERM-noTgt,
plus the shift-difficulty correlation at rotation level.

Inputs:  results/phase6a.csv, results/phase6c_tool_stats.csv (optional), tables/table9_w2_per_task.csv (optional)
Outputs: tables/table5r_mscons_vs_all_robust.csv, tables/table6r_ingredients_robust.csv,
         tables/tableA6_shift_rotation.csv
Run:     python analysis/08_robust_stats.py      (CPU, ~1 min)
"""
import itertools
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

R = os.environ.get('RESULTS', 'results')
TAB = 'tables'
os.makedirs(TAB, exist_ok=True)
B = 10000
rng = np.random.default_rng(0)

ROT_OF = {**{t: 'Severe' for t in ['T1', 'T2', 'T3']},
          **{t: 'Moderate' for t in ['T4', 'T5', 'T6']},
          **{t: 'Mild' for t in ['T7', 'T8', 'T9']}}
NAME = {'P-ERM': 'ERM (pooled)', 'P-ERM-tgtBN': 'ERM + target BN', 'P-ERMwide': 'ERM, param.-matched',
        'P-MMD': 'MMD', 'P-CORAL': 'Deep CORAL', 'MS-ERM-noTgt': 'MS, no target exposure',
        'MS-ERM': 'MS (no consistency)', 'MS-cons': 'MS-Cons',
        # revision runs (experiments/08_revision_grid.ipynb); used automatically once present
        'P-MH': 'Pooled multi-head', 'P-MH-cons': 'Pooled multi-head + consistency', 'MS-MFSAN': 'MFSAN (full)', 'P-ERM-dsBN': 'ERM, per-domain BN batches'}


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.
    for k, i in enumerate(order):
        running = max(running, (len(p) - k) * p[i])
        adj[i] = min(1., running)
    return adj


def rank_biserial(diff):
    """Matched-pairs rank-biserial r = (W+ - W-) / (W+ + W-); negative = first learner has lower error."""
    d = np.asarray(diff, float)
    d = d[d != 0]
    if len(d) == 0:
        return 0.
    ranks = pd.Series(np.abs(d)).rank().values
    wp, wm = ranks[d > 0].sum(), ranks[d < 0].sum()
    return (wp - wm) / (wp + wm)


def paired(a, m1, m2):
    """Seed-level paired differences m1 - m2 on the tasks where both learners have all seeds."""
    x = a[a.method == m1].pivot_table(index='target', columns='seed', values='MAE')
    y = a[a.method == m2].pivot_table(index='target', columns='seed', values='MAE')
    tasks = x.index.intersection(y.index)
    seeds = x.columns.intersection(y.columns)
    D = (x.loc[tasks, seeds] - y.loc[tasks, seeds]).dropna()
    return D                                    # rows = tasks, columns = seeds


def cluster_boot(D):
    """Resample rotations, then tools within each drawn rotation, then seeds within each drawn tool."""
    rots = {}
    for t in D.index:
        rots.setdefault(ROT_OF[t], []).append(D.loc[t].values)
    keys = list(rots)
    out = np.empty(B)
    for b in range(B):
        vals = []
        for r in rng.choice(len(keys), len(keys)):
            tools = rots[keys[r]]
            for ti in rng.choice(len(tools), len(tools)):
                s = tools[ti]
                vals.append(s[rng.integers(0, len(s), len(s))].mean())
        out[b] = np.mean(vals)
    return np.percentile(out, [2.5, 97.5])


def rotation_signflip(task_diff):
    """Exact test flipping the sign of whole rotations; with 3 rotations the smallest two-sided p is 0.25."""
    by_rot = task_diff.groupby(task_diff.index.map(ROT_OF)).sum()
    obs = abs(by_rot.sum())
    stats = [abs((by_rot.values * np.array(s)).sum()) for s in itertools.product([1, -1], repeat=len(by_rot))]
    return float(np.mean([s >= obs - 1e-12 for s in stats]))


def compare(a, m1, m2):
    D = paired(a, m1, m2)
    td = D.mean(axis=1)                         # task-level differences (seeds averaged)
    rot_means = td.groupby(td.index.map(ROT_OF)).mean()
    lo, hi = cluster_boot(D)
    return dict(first=NAME.get(m1, m1), second=NAME.get(m2, m2), n_tasks=len(td), seeds=D.shape[1],
                delta=round(td.mean(), 1),
                better=f'{int((td < 0).sum())}/{len(td)}',
                p_wilcoxon=wilcoxon(td).pvalue if len(td) >= 5 else np.nan,
                r_rank_biserial=round(rank_biserial(td), 2),
                rot_better=f'{int((rot_means < 0).sum())}/{len(rot_means)}',
                p_rotation_signflip=round(rotation_signflip(td), 3),
                ci_cluster_lo=round(lo, 1), ci_cluster_hi=round(hi, 1),
                seed_sd_of_diff=round(D.std(axis=1, ddof=1).mean(), 1))


def table(a, pairs, path):
    pairs = [(x, y) for x, y in pairs if {x, y} <= set(a.method)]
    t = pd.DataFrame([compare(a, x, y) for x, y in pairs])
    t['p_holm'] = holm(t.p_wilcoxon.fillna(1).values).round(3)
    t['p_wilcoxon'] = t.p_wilcoxon.round(3)
    cols = ['first', 'second', 'n_tasks', 'seeds', 'delta', 'better', 'p_wilcoxon', 'p_holm', 'r_rank_biserial',
            'rot_better', 'p_rotation_signflip', 'ci_cluster_lo', 'ci_cluster_hi', 'seed_sd_of_diff']
    t[cols].to_csv(path, index=False)
    return t[cols]


a = pd.read_csv(f'{R}/phase6a.csv')
if os.path.exists(f'{R}/phase8.csv'):              # revision runs: new learners (seeds 0-2) and seeds 3-4 for all
    a = pd.concat([a, pd.read_csv(f'{R}/phase8.csv')], ignore_index=True)
    a = a.drop_duplicates(['method', 'rot', 'target', 'seed'], keep='last')
a = a[a.method.isin(NAME)]

t5 = table(a, [('MS-cons', m) for m in NAME if m != 'MS-cons'], f'{TAB}/table5r_mscons_vs_all_robust.csv')
t6 = table(a, [('P-ERM-tgtBN', 'P-ERM'), ('P-MMD', 'P-ERM'), ('P-CORAL', 'P-ERM'),
               ('P-MMD', 'P-ERM-tgtBN'), ('P-CORAL', 'P-ERM-tgtBN'), ('P-ERMwide', 'P-ERM'),
               ('MS-ERM-noTgt', 'P-ERM'),            # per-source heads, no target exposure
               ('MS-ERM-noTgt', 'P-ERMwide'),        # ... at matched size
               ('MS-ERM', 'MS-ERM-noTgt'),           # target BN exposure inside the MS model
               ('MS-ERM', 'P-ERMwide'), ('MS-cons', 'MS-ERM'),
               ('P-ERM-dsBN', 'P-ERM'),              # per-domain BN batches alone (revision run)
               ('P-MH', 'P-ERMwide'),                # head averaging without source identity (revision run)
               ('P-MH-cons', 'P-MH'),              # consistency without source identity (revision run)
               ('MS-ERM', 'P-MH'),                   # source identity of the heads (revision run)
               ('MS-cons', 'P-MH-cons'),             # same, with consistency (revision run)
               ('MS-MFSAN', 'MS-cons')],             # alignment added back to MS-Cons (revision run)
           f'{TAB}/table6r_ingredients_robust.csv')

pd.set_option('display.width', 250)
pd.set_option('display.max_columns', 20)
print('Table 5 (robust): MS-Cons minus each learner\n', t5.to_string(index=False))
print('\nTable 6 (robust): ingredients\n', t6.to_string(index=False))

# ---------- A6: shift magnitude vs difficulty, task and rotation level ----------
w2_path = f'{TAB}/table9_w2_per_task.csv'
if os.path.exists(w2_path):
    w2 = pd.read_csv(w2_path)
    tcol = 'target' if 'target' in w2 else w2.columns[0]
    vcol = [c for c in w2.columns if c.lower().startswith('w2')][0]
    w2 = w2.set_index(tcol)[vcol]
    tk = a.groupby(['method', 'target']).MAE.mean().unstack()
    erm, gain = tk.loc['P-ERM'], tk.loc['P-ERM'] - tk.loc['MS-cons']
    rows = []
    for lvl, f in [('task (n = 9)', lambda s: s), ('rotation (n = 3)', lambda s: s.groupby(s.index.map(ROT_OF)).mean())]:
        x, e, g = f(w2), f(erm), f(gain)
        rows.append(dict(level=lvl, rho_w2_vs_erm_error=round(spearmanr(x, e.loc[x.index])[0], 2),
                         rho_w2_vs_mscons_gain=round(spearmanr(x, g.loc[x.index])[0], 2)))
    a6 = pd.DataFrame(rows)
    a6.to_csv(f'{TAB}/tableA6_shift_rotation.csv', index=False)
    print('\nA6 shift-difficulty correlation\n', a6.to_string(index=False))
