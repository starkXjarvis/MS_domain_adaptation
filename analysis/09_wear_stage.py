"""Step 9: error by wear stage and tool-change decisions, from per-window test predictions.

Input:  preds/{method}_{target}_s{seed}.npz with p (predicted VB, um), y (true VB, um), t (machining time of the cut)
        written by experiments/08_revision_grid.ipynb.
Output: tables/table11_wear_stage.csv   MAE / RMSE / max error per wear stage (thirds of each target's test VB range)
        tables/table12_tool_change.csv  tool-change call at a VB threshold: lag (+ late, - early) in machining time
                                        and in cuts, per method, target and threshold; plus the share of late calls
Run:    python analysis/09_wear_stage.py [preds_dir]

Decision rule (deployable, no labels): each cut's prediction is the median over its windows; the change is called at
the first cut whose median, averaged with the previous two cuts (a 3-cut moving average), reaches the threshold.
The true change point is the first cut whose interpolated VB reaches the threshold.
"""
import glob
import os
import re
import sys

import numpy as np
import pandas as pd

PRED = sys.argv[1] if len(sys.argv) > 1 else 'preds'
TAB = 'tables'
os.makedirs(TAB, exist_ok=True)
THRESHOLDS = (100.0, 120.0, 140.0)     # um; Hannover tools end near VB = 150 um
SMOOTH = 3                             # cuts in the moving average

rows_stage, rows_dec = [], []
pat = re.compile(r'(?P<method>.+)_(?P<target>T\d)_s(?P<seed>\d+)\.npz$')
files = sorted(glob.glob(f'{PRED}/*.npz'))
if not files:
    sys.exit(f'no prediction files in {PRED}/')

for f in files:
    m = pat.search(os.path.basename(f))
    if m is None:
        continue
    z = np.load(f)
    p, y, t = z['p'].astype(float), z['y'].astype(float), z['t'].astype(float)
    key = dict(method=m['method'], target=m['target'], seed=int(m['seed']))

    # ---- error by wear stage: thirds of this target's test VB range
    edges = np.linspace(y.min(), y.max(), 4)
    stage = np.clip(np.digitize(y, edges[1:-1]), 0, 2)
    for s, name in enumerate(['early', 'middle', 'late']):
        e = (p - y)[stage == s]
        if len(e):
            rows_stage.append({**key, 'stage': name, 'MAE': np.abs(e).mean(), 'RMSE': np.sqrt((e ** 2).mean()),
                               'max_abs': np.abs(e).max(), 'bias': e.mean(), 'n': len(e)})

    # ---- tool-change decision per cut
    cuts = (pd.DataFrame({'t': t, 'p': p, 'y': y}).groupby('t').agg(p=('p', 'median'), y=('y', 'mean'))
            .sort_index())
    cuts['p_s'] = cuts.p.rolling(SMOOTH, min_periods=1).mean()
    tt = cuts.index.values
    for thr in THRESHOLDS:
        if cuts.y.max() < thr:
            continue                                        # this tool never reaches the threshold in its test part
        i_true = int(np.argmax(cuts.y.values >= thr))
        hit = cuts.p_s.values >= thr
        if hit.any():
            i_call = int(np.argmax(hit))
            lag_t, lag_cuts, missed = tt[i_call] - tt[i_true], i_call - i_true, False
        else:
            lag_t, lag_cuts, missed = tt[-1] - tt[i_true], len(tt) - 1 - i_true, True   # never called: at least this late
        rows_dec.append({**key, 'threshold_um': thr, 'lag_time': lag_t, 'lag_cuts': lag_cuts, 'missed': missed,
                         'late': lag_cuts > 0})

st = pd.DataFrame(rows_stage)
st = (st.groupby(['method', 'target', 'stage'])[['MAE', 'RMSE', 'max_abs', 'bias']].mean()      # seeds averaged
      .groupby(['method', 'stage']).mean().round(1).unstack('stage'))
st.to_csv(f'{TAB}/table11_wear_stage.csv')

de = pd.DataFrame(rows_dec)
summ = (de.groupby(['method', 'threshold_um'])
        .agg(median_lag_cuts=('lag_cuts', 'median'), mean_abs_lag_cuts=('lag_cuts', lambda x: np.abs(x).mean()),
             late_share=('late', 'mean'), missed=('missed', 'sum'), n=('lag_cuts', 'size'))
        .round(2))
summ.to_csv(f'{TAB}/table12_tool_change.csv')
pd.set_option('display.width', 220)
print('Error by wear stage (um, seeds then targets averaged)\n', st.to_string())
print('\nTool-change call vs true crossing (positive = late)\n', summ.to_string())
