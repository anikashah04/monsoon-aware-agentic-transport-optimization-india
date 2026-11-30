"""Compare Llama 3.1 8B and Qwen 2.5 7B on the 550-row rerun (Conditions B and C)."""
import json, sys
import numpy as np, pandas as pd
from pathlib import Path
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
HERE = Path(__file__).parent
rows = pd.read_csv(HERE / 'rerun_rows.csv')
rows['grp'] = np.where(rows.closure_test.astype(bool), 'closure', np.where(rows.madrd_score > .6, 'hi', 'other'))
out = {}
for model, tag in [('llama3.1:8b', 'llama3-1_8b'), ('qwen2.5:7b', 'qwen2-5_7b')]:
    for c in 'BC':
        p = HERE / 'results' / f'{tag}_{c}.csv'
        if not p.exists():
            continue
        r = pd.read_csv(p).merge(rows[['row_id', 'grp', 'baseline_decision']], on='row_id')
        g = {k: x for k, x in r.groupby('grp')}
        res = dict(n=len(r), valid=int(r.parse_ok.sum()), actions=r.action.value_counts().to_dict(),
                   nudge_pct=round((r.action == 'NUDGE').mean() * 100, 1),
                   reroute_hi=[int((g['hi'].action == 'REROUTE').sum()), len(g['hi'])] if 'hi' in g else None,
                   reroute_closure=[int((g['closure'].action == 'REROUTE').sum()), len(g['closure'])] if 'closure' in g else None,
                   false_reroute_other=[int((g['other'].action == 'REROUTE').sum()), len(g['other'])] if 'other' in g else None,
                   surge_other=int((g['other'].action == 'SURGE_ALERT').sum()) if 'other' in g else None,
                   mean_seconds=round(r.seconds.mean(), 1))
        # batch stability: 5 random batches
        rr = r.sample(frac=1, random_state=42).reset_index(drop=True)
        nud, rec = [], []
        for b in np.array_split(np.arange(len(rr)), 5):
            x = rr.iloc[b]
            nud.append((x.action == 'NUDGE').mean() * 100)
            h = x[x.grp == 'hi']
            rec.append((h.action == 'REROUTE').mean() * 100 if len(h) else np.nan)
        res['batch_nudge_mean_sd'] = [round(np.mean(nud), 1), round(np.std(nud, ddof=1), 1)]
        res['batch_reroute_hi_mean_sd'] = [round(np.nanmean(rec), 1), round(np.nanstd(rec, ddof=1), 1)]
        out[f'{model} {c}'] = res
        print(model, c, res)
json.dump(out, open(HERE / 'qwen_vs_llama_results.json', 'w'), indent=1, default=int)
