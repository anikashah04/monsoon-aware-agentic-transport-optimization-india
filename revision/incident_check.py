"""Compare MADRD, MADRD-BR, the static score and a simple rain rule with publicly reported incidents (Section 5.2).

Usage: python revision/incident_check.py [outputs_folder]

A reported incident is a "Direct" zone match in revision/MADRD_incident_records_2023.xlsx (sheet Events).
Each zone-date counts once. Scores are full-precision values recomputed from Eqs. (1)-(6).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
HERE = Path(__file__).parent
R = Path(sys.argv[1] if len(sys.argv) > 1 else HERE.parent / 'outputs')

df = pd.read_parquet(R / 'unified_india_transport-3.parquet')
df['date'] = pd.to_datetime(df.timestamp).dt.date

# MADRD (Eq. 4) and MADRD-BR (Eqs. 5-6), same as revision_analysis.py
lam = df.city.map({'Mumbai': 0.25, 'Bengaluru': 0.45})
S = df.road_safety_composite_score
r = df.rainfall_mm_last_1hr
h = df.hours_since_rain_stopped
raw = S * (1 + (r / 25) ** 1.5) * (1 + df.pothole_count_in_zone * df.rainfall_mm_last_24hr / 500)
M = np.clip(raw * np.exp(-lam * h), 0, 1)
df['M'] = np.where(r > 2.5, np.maximum(M, S), M)
H = np.clip(raw, 0, 1)
df['M_br'] = np.clip(S + (H - S) * np.exp(-lam * h), 0, 1)

zd = df.groupby(['city', 'zone_id', 'ward_name', 'date']).agg(
    M=('M', 'max'), M_br=('M_br', 'max'), S=('road_safety_composite_score', 'max'),
    rain=('rainfall_mm_last_1hr', 'max')).reset_index()

ev = pd.read_excel(HERE / 'MADRD_incident_records_2023.xlsx', sheet_name='Events')
ev = ev[ev['Zone match'] == 'Direct'].copy()
ev['date'] = pd.to_datetime(ev['Date']).dt.date
ev = ev[['Study zone', 'date']].drop_duplicates().rename(columns={'Study zone': 'zone_id'})
ev['reported'] = True

zd = zd.merge(ev, on=['zone_id', 'date'], how='left')
zd['reported'] = zd.reported.fillna(False).astype(bool)
pos = zd[zd.reported]

out = {'reported_zone_dates': len(pos),
       'by_city': pos.city.value_counts().to_dict(),
       'madrd_gt_0.60': int((pos.M > 0.6).sum()),
       'madrd_br_gt_0.60': int((pos.M_br > 0.6).sum()),
       'static_gt_0.60': int((pos.S > 0.6).sum()),
       'rain_gt_2.5': int((pos.rain > 2.5).sum()),
       'missed_by_madrd': pos[pos.M <= 0.6][['ward_name', 'date', 'M']].astype(str).to_dict('records')}


def auc(score, label):
    """ROC AUC as the Mann-Whitney U statistic over n_pos * n_neg (ties count one half)."""
    p, n = score[label], score[~label]
    return float(mannwhitneyu(p, n).statistic / (len(p) * len(n)))


# AUC over the Mumbai zones that have at least one report
zones = pos[pos.city == 'Mumbai'].zone_id.unique()
sub = zd[zd.zone_id.isin(zones)]
out['auc_zones'] = sorted(sub.ward_name.unique().tolist())
out['auc_zone_days'] = [int(sub.reported.sum()), len(sub)]
out['auc'] = {k: round(auc(sub[k], sub.reported), 3) for k in ['M', 'M_br', 'rain', 'S']}

# zone-days over the threshold with no report (cannot be called false alarms: coverage is incomplete)
unrep = (zd.M > 0.6) & ~zd.reported
out['flagged_zone_days_no_report'] = {
    'five_mumbai_zones': int((unrep & zd.zone_id.isin(zones)).sum()),
    'six_reported_zones_incl_whitefield': int((unrep & zd.zone_id.isin(pos.zone_id.unique())).sum()),
    'all_zones': int(unrep.sum())}

print(json.dumps(out, indent=1, default=str))
json.dump(out, open(HERE / 'incident_check_results.json', 'w'), indent=1, default=str)
