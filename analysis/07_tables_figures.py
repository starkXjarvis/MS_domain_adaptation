"""Step 7: all tables and figures of the manuscript from the result files.
Inputs (results/): phase6a.csv, phase6b.csv, phase6d.csv, phase6c_tool_stats.csv, phase6c_features.npz
Outputs: tables/*.csv, figures/fig3_rotation_means.png, figures/fig4_rms_per_machine.png"""
import os, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.stats import wilcoxon, spearmanr
from scipy.linalg import sqrtm
R = os.environ.get('RESULTS', 'results'); TAB, FIG = 'tables', 'figures'
os.makedirs(TAB, exist_ok=True); os.makedirs(FIG, exist_ok=True)
ROT = {**{t: 'Severe' for t in ['T1','T2','T3']}, **{t: 'Moderate' for t in ['T4','T5','T6']}, **{t: 'Mild' for t in ['T7','T8','T9']}}
NAME = {'P-ERM': 'ERM (pooled)', 'P-ERM-tgtBN': 'ERM + target BN', 'P-ERMwide': 'ERM, param.-matched',
        'P-MMD': 'MMD', 'P-CORAL': 'Deep CORAL', 'MS-ERM': 'MS (no consistency)', 'MS-cons': 'MS-Cons'}
rng = np.random.default_rng(0)

def task_means(d):  # seeds averaged per task
    return d.groupby(['method', 'target']).MAE.mean().unstack()

def hboot(d, m1, m2, B=10000):  # resample tasks, then seeds within tasks
    D = (d[d.method == m1].pivot_table(index='target', columns='seed', values='MAE')
         - d[d.method == m2].pivot_table(index='target', columns='seed', values='MAE')).values
    n, s = D.shape; out = np.empty(B)
    for b in range(B):
        ti = rng.integers(0, n, n); si = rng.integers(0, s, (n, s)); out[b] = D[ti[:, None], si].mean()
    return np.percentile(out, [2.5, 97.5])

def compare(d, tk, m1, m2):
    diff = tk.loc[m1] - tk.loc[m2]; lo, hi = hboot(d, m1, m2)
    return dict(first=NAME.get(m1, m1), second=NAME.get(m2, m2), delta=round(diff.mean(), 1),
                better=f'{int((diff < 0).sum())}/{len(diff)}', p=round(wilcoxon(tk.loc[m1], tk.loc[m2]).pvalue, 3),
                ci_lo=round(lo, 1), ci_hi=round(hi, 1))

# ---------- Hannover (Tables 4-6, Fig 3) ----------
a = pd.read_csv(f'{R}/phase6a.csv'); a = a[a.method.isin(NAME)]
tk = task_means(a)
t4 = a.groupby(['method', 'target']).MAE.agg(['mean', 'std']).round(1)
t4 = (t4['mean'].astype(str) + ' ± ' + t4['std'].astype(str)).unstack().loc[list(NAME)].rename(index=NAME)
t4['Mean (9 tasks)'] = tk.mean(axis=1).round(1).rename(index=NAME); t4.to_csv(f'{TAB}/table4_hannover.csv'); print(t4)
pd.DataFrame([compare(a, tk, 'MS-cons', m) for m in NAME if m != 'MS-cons']).to_csv(f'{TAB}/table5_mscons_vs_all.csv', index=False)
pairs = [('P-ERM-tgtBN', 'P-ERM'), ('P-MMD', 'P-ERM'), ('P-CORAL', 'P-ERM'), ('P-MMD', 'P-ERM-tgtBN'),
         ('P-CORAL', 'P-ERM-tgtBN'), ('P-ERMwide', 'P-ERM'), ('MS-ERM', 'P-ERMwide'), ('MS-cons', 'MS-ERM')]
pd.DataFrame([compare(a, tk, x, y) for x, y in pairs]).to_csv(f'{TAB}/table6_ingredients.csv', index=False)
fig, axs = plt.subplots(1, 3, figsize=(12, 3.6))
for ax, r in zip(axs, ['Severe', 'Moderate', 'Mild']):
    sub = a[a.target.map(ROT) == r].groupby(['method', 'seed']).MAE.mean().reset_index()
    for i, m in enumerate(NAME):
        v = sub[sub.method == m].MAE; c = 'C3' if m == 'MS-cons' else 'C0'
        ax.barh(i, v.mean(), color=c, alpha=.35); ax.scatter(v, [i] * len(v), color=c, s=14)
        ax.text(v.mean(), i + .3, f'{v.mean():.1f}', fontsize=7)
    ax.set_yticks(range(len(NAME))); ax.set_yticklabels(NAME.values() if r == 'Severe' else [])
    ax.invert_yaxis(); ax.set_title(r); ax.set_xlabel('MAE (µm)')
fig.tight_layout(); fig.savefig(f'{FIG}/fig3_rotation_means.png', dpi=300)

# ---------- Consistency form (Table 7) ----------
b = pd.read_csv(f'{R}/phase6b.csv')
allv = pd.concat([a[a.method == 'MS-cons'], b]); tk7 = task_means(allv); rows = []
share = pd.concat([pd.read_csv(f'{R}/phase6a.csv'), b]).groupby('method').adapt_frac.mean()
for m in ['MS-cons', 'MS-cons-l2', 'MS-cons-var', 'MS-cons-l2-m', 'MS-cons-var-m', 'MS-cons-hv']:
    rm = allv[allv.method == m].assign(R=lambda x: x.target.map(ROT)).groupby('R').MAE.mean()
    row = dict(variant=m, severe=rm['Severe'], moderate=rm['Moderate'], mild=rm['Mild'], all=tk7.loc[m].mean(), share=share[m])
    if m != 'MS-cons':
        d = tk7.loc[m] - tk7.loc['MS-cons']
        row.update(delta=d.mean(), better=f'{int((d < 0).sum())}/9', p=wilcoxon(tk7.loc[m], tk7.loc['MS-cons']).pvalue)
    rows.append(row)
pd.DataFrame(rows).round(3).to_csv(f'{TAB}/table7_consistency.csv', index=False)

# ---------- NASA (Table 8) ----------
n = pd.read_csv(f'{R}/phase6d.csv'); w = n.groupby(['suite', 'target', 'method']).MAE.mean().unstack()
t8 = n.groupby(['method', 'suite']).MAE.mean().unstack().round(1); t8['All'] = w.mean().round(1)
for m in w.columns:
    if m != 'P-ERM':
        d = w[m] - w['P-ERM']; t8.loc[m, 'delta_vs_ERM'] = round(d.mean(), 1)
        t8.loc[m, 'better'] = f'{int((d < 0).sum())}/8'; t8.loc[m, 'p'] = round(wilcoxon(w[m], w['P-ERM']).pvalue, 3)
t8.to_csv(f'{TAB}/table8_nasa.csv')

# ---------- Signal-level shift (Tables 9-10, Fig 4) ----------
z = np.load(f'{R}/phase6c_features.npz', allow_pickle=True)
F = z['F'].astype(float); names = list(z['names']); tool, mach, role = z['tool'], z['machine'], z['role']
st = pd.read_csv(f'{R}/phase6c_tool_stats.csv')
rows = []
for M in ['M1', 'M2', 'M3']:
    row = {'machine': M}
    for c, ch in enumerate('xyz'):
        r = F[:, names.index(f'ch{c}_rms')]; tgt, src = r[mach == M], r[mach != M]; med = np.median(tgt)
        row.update({f'{ch}_median': round(med), f'{ch}_pct': round((src < med).mean() * 100),
                    f'{ch}_below_p5': round((tgt < np.percentile(src, 5)).mean() * 100)})
    rows.append(row)
pd.DataFrame(rows).to_csv(f'{TAB}/table10_rms_position.csv', index=False)
fig, axs = plt.subplots(1, 3, figsize=(12, 2.6))
for c, ax in enumerate(axs):
    r = F[:, names.index(f'ch{c}_rms')]
    ax.boxplot([r[mach == M] for M in ['M1', 'M2', 'M3']], orientation='horizontal', tick_labels=['M1', 'M2', 'M3'], showfliers=False)
    ax.set_title(f'Force channel {"xyz"[c]}'); ax.set_xlabel('Window RMS (raw units)')
fig.tight_layout(); fig.savefig(f'{FIG}/fig4_rms_per_machine.png', dpi=300)

def to_network_scale(idx, tl, support):  # per-domain channel standardisation, as in training
    G = F[idx].copy()
    for c in range(3):
        s = st[(st.tool == tl) & (st.channel == c)].iloc[0]
        m, sd = (s.g_mean_sup, s.g_std_sup) if support else (s.g_mean_all, s.g_std_all)
        j = lambda k: names.index(f'ch{c}_{k}'); mean, std = G[:, j('mean')].copy(), G[:, j('std')].copy()
        G[:, j('rms')] = np.sqrt(std ** 2 + (mean - m) ** 2) / sd; G[:, j('mean')] = (mean - m) / sd
        G[:, j('std')] = std / sd; G[:, j('p2p')] /= sd
        for k in names:
            if k.startswith(f'ch{c}_band'): G[:, names.index(k)] -= 2 * np.log(sd)
    return G

SRC = {'M1': ['M2', 'M3'], 'M2': ['M1', 'M3'], 'M3': ['M1', 'M2']}
TOOLS = {'M1': ['T1', 'T2', 'T3'], 'M2': ['T4', 'T5', 'T6'], 'M3': ['T7', 'T8', 'T9']}
rows = []
for M, src in SRC.items():
    S = np.concatenate([to_network_scale(np.where(tool == t)[0], t, False) for m in src for t in TOOLS[m] if t != 'T8'])
    mu, sd = S.mean(0), S.std(0) + 1e-12; S = (S - mu) / sd
    for tt in TOOLS[M]:
        T = (to_network_scale(np.where((tool == tt) & (role == 'support'))[0], tt, True) - mu) / sd
        Sa, Sb = np.cov(S, rowvar=False), np.cov(T, rowvar=False); ra = sqrtm(Sa)
        rows.append(dict(rotation=M, target=tt, mean_term=((S.mean(0) - T.mean(0)) ** 2).sum(),
                         cov_term=float(np.real(np.trace(Sa + Sb - 2 * sqrtm(ra @ Sb @ ra))))))
w2 = pd.DataFrame(rows); w2['W2'] = w2.mean_term + w2.cov_term; w2['mean_share'] = w2.mean_term / w2.W2
w2.round(3).to_csv(f'{TAB}/table9_w2_per_task.csv', index=False)
print(w2.groupby('rotation')[['mean_term', 'cov_term', 'W2', 'mean_share']].mean().round(2))
w2 = w2.set_index('target'); erm = tk.loc['P-ERM', w2.index]; gain = (tk.loc['P-ERM'] - tk.loc['MS-cons'])[w2.index]
for k in ['W2', 'mean_term']:
    for lab, y in [('source-only error', erm), ('MS-Cons gain', gain)]:
        r_ = spearmanr(w2[k], y); print(f'Spearman {k} vs {lab}: rho={r_.statistic:.2f}, p={r_.pvalue:.2f}')
