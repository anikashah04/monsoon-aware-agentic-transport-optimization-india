"""Paper numbers from the Colab rerun on published data.

Put the Colab `results/` folder next to this file, then:  python analyse_colab_rerun.py
Writes colab_rerun_summary.json and prints old-vs-new values for Sections V-D to V-G.
"""
import json, math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

HERE = Path(__file__).parent
RES = HERE / 'results'
A = pd.read_csv(HERE / 'inputs_4000_published.csv')
BC = pd.read_csv(HERE / 'inputs_550_published.csv')
LABELS = ['HOLD', 'NUDGE', 'SURGE_ALERT', 'REROUTE']
SAFETY = 'madrd|safety|rain|pothole|flood|road|closure|weather'


def entropy(s):
    p = s.value_counts(normalize=True).values
    return float(-(p * np.log2(p)).sum())


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(100 * (c - h), 1), round(100 * (c + h), 1)]


def kappa(a, b):
    po = (a == b).mean()
    pe = sum((a == l).mean() * (b == l).mean() for l in set(a) | set(b))
    return float((po - pe) / (1 - pe)), float(pe)


def cond_A(path):
    r = pd.read_csv(path).rename(columns={'id': 'sample_id'})
    d = A.merge(r, on='sample_id', validate='1:1')
    y, p = d.baseline_decision, d.action
    agree = int((y == p).sum()); n = len(d)
    k, pe = kappa(y.values, p.values)
    recall = {l: round(100 * ((p == l) & (y == l)).sum() / max((y == l).sum(), 1), 1) for l in ['HOLD', 'NUDGE', 'SURGE_ALERT']}
    by_city = pd.crosstab(d.city, y == p)
    by_alert = pd.crosstab(d.madrd_alert_level, y == p)
    crit = d[d.madrd_alert_level == 'CRITICAL']; hi = d[d.madrd_score > 0.60]
    rng = np.random.default_rng(42); idx = rng.permutation(n)
    bs = n // 8; batches = [d.iloc[idx[i:i + bs]] for i in range(0, bs * 8, bs)]  # 8 batches (500 rows at n=4,000)
    fac = d.primary_factor.fillna('').str.lower()
    out = {
        'rows': n, 'action_counts': p.value_counts().to_dict(),
        'nudge_pct': round(100 * (p == 'NUDGE').mean(), 1),
        'strict_parse_ok_pct': round(100 * d.parse_ok.mean(), 1), 'call_errors': int(d.error.notna().sum()),
        'agreement': agree, 'agreement_pct': round(100 * agree / n, 2), 'agreement_ci95': wilson(agree, n),
        'chance_agreement_pct': round(100 * pe, 2), 'cohens_kappa': round(k, 3),
        'always_label_agreement_pct': {l: round(100 * (y == l).mean(), 2) for l in ['HOLD', 'NUDGE', 'SURGE_ALERT']},
        'recall_pct': recall, 'balanced_accuracy_pct': round(sum(recall.values()) / 3, 1),
        'entropy_llm_bits': round(entropy(p), 3), 'entropy_baseline_bits': round(entropy(y), 3),
        'agreement_by_city_pct': (100 * d.groupby('city').apply(lambda g: (g.baseline_decision == g.action).mean())).round(2).to_dict(),
        'city_chi2': [round(x, 3) for x in chi2_contingency(by_city)[:3]] if by_city.shape == (2, 2) else None,
        'agreement_by_alert_pct': (100 * d.groupby('madrd_alert_level').apply(lambda g: (g.baseline_decision == g.action).mean())).round(1).to_dict(),
        'alert_chi2': [round(x, 3) for x in chi2_contingency(by_alert, correction=False)[:3]] if by_alert.shape[1] == 2 else None,
        'factor_supply_shortage_pct': round(100 * fac.str.contains('supply_shortage|shortage').mean(), 1),
        'factor_demand_pct': round(100 * fac.str.contains('demand|request').mean(), 1),
        'factor_safety_n': int(fac.str.contains(SAFETY).sum()),
        'factor_safety_pct': round(100 * fac.str.contains(SAFETY).mean(), 1),
        'factor_safety_pct_by_alert': (100 * d.assign(s=fac.str.contains(SAFETY)).groupby('madrd_alert_level').s.mean()).round(1).to_dict(),
        'critical_rows': len(crit), 'critical_nudge': int((crit.action == 'NUDGE').sum()),
        'above_threshold_rows': len(hi), 'above_threshold_nudge': int((hi.action == 'NUDGE').sum()),
        'above_threshold_reroute': int((hi.action == 'REROUTE').sum()),
        'batch_nudge_pct_mean_sd': [round(100 * np.mean([(b.action == 'NUDGE').mean() for b in batches]), 1),
                                    round(100 * np.std([(b.action == 'NUDGE').mean() for b in batches], ddof=1), 1)],
        'batch_agreement_pct_mean_sd': [round(100 * np.mean([(b.action == b.baseline_decision).mean() for b in batches]), 1),
                                        round(100 * np.std([(b.action == b.baseline_decision).mean() for b in batches], ddof=1), 1)],
        'same_action_as_old_run_pct': round(100 * (d.action == d.old_llm_action).mean(), 1),
    }
    return out


def cond_BC(path):
    r = pd.read_csv(path).rename(columns={'id': 'row_id'})
    d = BC.merge(r, on='row_id', validate='1:1')
    hi = d[d.madrd_score > 0.60]
    cl = d[d.closure_test.astype(bool)]
    ctrl = d[(d.madrd_score <= 0.60) & ~d.closure_test.astype(bool)]
    rng = np.random.default_rng(42); idx = rng.permutation(len(d))
    batches = [d.iloc[idx[i:i + 110]] for i in range(0, len(d), 110)]
    return {
        'rows': len(d), 'valid': int(d.parse_ok.sum()), 'action_counts': d.action.value_counts().to_dict(),
        'nudge_pct': round(100 * (d.action == 'NUDGE').mean(), 1),
        'high_risk_rows': len(hi), 'high_risk_reroute': int((hi.action == 'REROUTE').sum()),
        'closure_rows': len(cl), 'closure_reroute': int((cl.action == 'REROUTE').sum()),
        'control_rows': len(ctrl), 'control_reroute': int((ctrl.action == 'REROUTE').sum()),
        'control_surge_alert': int((ctrl.action == 'SURGE_ALERT').sum()),
        'batch_nudge_pct_mean_sd': [round(100 * np.mean([(b.action == 'NUDGE').mean() for b in batches]), 1),
                                    round(100 * np.std([(b.action == 'NUDGE').mean() for b in batches], ddof=1), 1)],
        'batch_high_risk_reroute_pct_mean_sd': [
            round(100 * np.mean([(b[b.madrd_score > 0.60].action == 'REROUTE').mean() for b in batches]), 1),
            round(100 * np.std([(b[b.madrd_score > 0.60].action == 'REROUTE').mean() for b in batches], ddof=1), 1)],
    }


PAPER = {  # values in the current manuscript, for side-by-side checking
    'llama3-1_8b_A': {'nudge_pct': 99.7, 'agreement_pct': 26.1, 'cohens_kappa': 0.002, 'entropy_llm_bits': 0.029,
                      'balanced_accuracy_pct': 33.9, 'factor_safety_pct': 2.3, 'critical_nudge': '138/148',
                      'above_threshold_nudge': '178/188'},
    'llama3-1_8b_B': {'nudge_pct': 96.2, 'high_risk_reroute': 2, 'closure_reroute': 11, 'control_reroute': 0},
    'llama3-1_8b_C': {'high_risk_reroute': 187, 'closure_reroute': 50, 'control_reroute': 0},
    'qwen2-5_7b_B': {'nudge_pct': 34.9, 'high_risk_reroute': 85, 'closure_reroute': 38, 'control_reroute': 23, 'control_surge_alert': 113},
    'qwen2-5_7b_C': {'high_risk_reroute': 187, 'closure_reroute': 50, 'control_reroute': 15},
}

if __name__ == '__main__':
    summary = {}
    for p in sorted(RES.glob('*.csv')):
        key = p.stem
        cond = key[-1]
        summary[key] = cond_A(p) if cond == 'A' else cond_BC(p)
        print(f'\n=== {key} ===')
        old = PAPER.get(key, {})
        for k, v in summary[key].items():
            print(f'  {k}: {v}' + (f'   [paper: {old[k]}]' if k in old else ''))
    sub = HERE / 'qwen_A_subset_ids.csv'
    la, qa = RES / 'llama3-1_8b_A.csv', RES / 'qwen2-5_7b_A.csv'
    if sub.exists() and la.exists() and qa.exists():  # both models on the same 1,000 rows
        ids = set(pd.read_csv(sub).sample_id)
        tmp = HERE / '_llama_A_subset.csv'
        pd.read_csv(la).query('id in @ids').to_csv(tmp, index=False)
        summary['llama3-1_8b_A_on_qwen_subset'] = cond_A(tmp); tmp.unlink()
        print('\n=== llama3-1_8b_A on the same 1,000 rows as Qwen ===')
        for k, v in summary['llama3-1_8b_A_on_qwen_subset'].items(): print(f'  {k}: {v}')
    (HERE / 'colab_rerun_summary.json').write_text(json.dumps(summary, indent=1, default=str))
    print('\nwrote colab_rerun_summary.json')
