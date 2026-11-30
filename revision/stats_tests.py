"""Descriptive SDs, assumption pretests, t-test / ANOVA, and batch-wise stability of the LLM judge."""
import sys, json
import numpy as np, pandas as pd
from scipy import stats
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from pathlib import Path
# Usage: python revision/stats_tests.py [repo_root] [revision_folder]
HERE = Path(__file__).parent
R = (sys.argv[1] if len(sys.argv) > 1 else str(HERE.parent)).replace(chr(92), '/').rstrip('/') + '/outputs/'
REV = sys.argv[2] if len(sys.argv) > 2 else str(HERE)
d = pd.read_parquet(R + 'unified_india_transport-3.parquet')
d['date'] = pd.to_datetime(d.timestamp).dt.date
out = {}

# 1. mean (SD) by city
cols = {'rainfall_mm_last_1hr': 'rain1h', 'rainfall_mm_last_24hr': 'rain24h', 'pothole_count_in_zone': 'potholes',
        'road_safety_composite_score': 'S', 'madrd_score': 'M', 'ride_requests_actual': 'requests',
        'active_drivers_in_zone': 'drivers', 'surge_multiplier': 'surge'}
desc = {}
for c, g in d.groupby('city'):
    desc[c] = {k: (round(float(g[v].mean()), 4), round(float(g[v].std()), 4)) for v, k in cols.items()}
desc['All'] = {k: (round(float(d[v].mean()), 4), round(float(d[v].std()), 4)) for v, k in cols.items()}
out['mean_sd'] = desc
for c in desc:
    print(c, {k: f'{m:.3f} ({s:.3f})' for k, (m, s) in desc[c].items()})

# 2. zone-day aggregates (reduce 15-min autocorrelation): daily maximum M and S per zone
zd = d.groupby(['city', 'zone_id', 'date']).agg(M=('madrd_score', 'max'), S=('road_safety_composite_score', 'max'),
                                                rain=('rainfall_mm_last_1hr', 'max')).reset_index()
print('zone-days', len(zd))
mum, blr = zd[zd.city == 'Mumbai'].M, zd[zd.city == 'Bengaluru'].M
lev_city = stats.levene(mum, blr, center='median')
t = stats.ttest_ind(mum, blr, equal_var=False)
pooled = np.sqrt((mum.var() + blr.var()) / 2)
dcoh = (mum.mean() - blr.mean()) / pooled
mw = stats.mannwhitneyu(mum, blr)
out['city'] = dict(n=[len(mum), len(blr)], mean_sd=[[mum.mean(), mum.std()], [blr.mean(), blr.std()]],
                   levene=[lev_city.statistic, lev_city.pvalue], welch_t=[t.statistic, t.pvalue, float(t.df)],
                   cohen_d=dcoh, mannwhitney_p=mw.pvalue)
print('city', out['city'])

groups = [g.M.values for _, g in zd.groupby('zone_id')]
lev = stats.levene(*groups, center='median')
F = stats.f_oneway(*groups)
grand = zd.M.mean()
ssb = sum(len(g) * (g.mean() - grand) ** 2 for g in groups)
sst = ((zd.M - grand) ** 2).sum()
eta2 = ssb / sst
# Welch ANOVA
k = len(groups); n = np.array([len(g) for g in groups]); m = np.array([g.mean() for g in groups]); v = np.array([g.var(ddof=1) for g in groups])
w = n / v; mw_ = (w * m).sum() / w.sum()
A = (w * (m - mw_) ** 2).sum() / (k - 1)
B = 1 + 2 * (k - 2) / (k ** 2 - 1) * (((1 - w / w.sum()) ** 2) / (n - 1)).sum()
Fw = A / B
df2 = (k ** 2 - 1) / (3 * (((1 - w / w.sum()) ** 2) / (n - 1)).sum())
pw = stats.f.sf(Fw, k - 1, df2)
kw = stats.kruskal(*groups)
sk = stats.skew(zd.M)
out['zones'] = dict(k=k, levene=[lev.statistic, lev.pvalue], anova=[F.statistic, F.pvalue], eta2=eta2,
                    welch=[Fw, pw, k - 1, df2], kruskal=[kw.statistic, kw.pvalue], skew=sk)
print('zones', out['zones'])

# flood-prone vs other, Mumbai only
zm = zd[zd.city == 'Mumbai'].merge(d[['zone_id', 'flood_zone_flag']].drop_duplicates(), on='zone_id')
fp, nf = zm[zm.flood_zone_flag.astype(bool)].M, zm[~zm.flood_zone_flag.astype(bool)].M
tf = stats.ttest_ind(fp, nf, equal_var=False)
out['flood_mumbai'] = dict(n=[len(fp), len(nf)], mean_sd=[[fp.mean(), fp.std()], [nf.mean(), nf.std()]],
                           welch_t=[tf.statistic, tf.pvalue, float(tf.df)], cohen_d=(fp.mean() - nf.mean()) / np.sqrt((fp.var() + nf.var()) / 2))
print('flood', out['flood_mumbai'])

# 3. batch-wise stability of the LLM judge (no training; evaluation in batches)
l = pd.read_excel(R + 'llm_judge_validated_4000.xlsx')
rng = np.random.default_rng(42)
idx = rng.permutation(len(l))
batches = np.array_split(idx, 8)
nud, agr = [], []
for b in batches:
    x = l.iloc[b]
    nud.append((x.llm_action_type == 'NUDGE').mean() * 100)
    agr.append((x.llm_action_type == x.baseline_decision).mean() * 100)
out['batch4000'] = dict(n_batches=8, size=len(batches[0]), nudge=[np.mean(nud), np.std(nud, ddof=1), min(nud), max(nud)],
                        agree=[np.mean(agr), np.std(agr, ddof=1), min(agr), max(agr)])
print('batch4000', out['batch4000'])

rows = pd.read_csv(REV + '/rerun_rows.csv')
for cond in 'BC':
    r = pd.read_csv(f'{REV}/results/llama3-1_8b_{cond}.csv').merge(rows[['row_id', 'madrd_score', 'closure_test']], on='row_id')
    r = r.sample(frac=1, random_state=42).reset_index(drop=True)
    bs = np.array_split(np.arange(len(r)), 5)
    nudge, rec = [], []
    for b in bs:
        x = r.iloc[b]
        nudge.append((x.action == 'NUDGE').mean() * 100)
        hi = x[(x.madrd_score > .6) & ~x.closure_test.astype(bool)]
        rec.append((hi.action == 'REROUTE').mean() * 100)
    out['batch_' + cond] = dict(n_batches=5, size=len(bs[0]), nudge=[np.mean(nudge), np.std(nudge, ddof=1)], reroute_recall_hi=[np.mean(rec), np.std(rec, ddof=1), min(rec), max(rec)])
    print('batch', cond, out['batch_' + cond])
json.dump(out, open(REV + '/stats_tests_results.json', 'w'), indent=1, default=float)
