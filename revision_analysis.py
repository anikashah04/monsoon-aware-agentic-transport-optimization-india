"""Reproduce the revision numbers. Usage: python revision_analysis.py [outputs_folder]"""
import sys
import pandas as pd, numpy as np, json
from scipy import stats
R=(sys.argv[1] if len(sys.argv)>1 else 'outputs').replace(chr(92),'/').rstrip('/')+'/'
df=pd.read_parquet(R+'unified_india_transport-3.parquet')
llm=pd.read_excel(R+'llm_judge_validated_4000.xlsx')
out={}
lam=df.city.map({'Mumbai':0.25,'Bengaluru':0.45})
S=df.road_safety_composite_score; r=df.rainfall_mm_last_1hr; R24=df.rainfall_mm_last_24hr
p=df.pothole_count_in_zone; h=df.hours_since_rain_stopped
A=1+(r/25)**1.5; P=1+p*R24/500
raw=S*A*P
M=np.clip(raw*np.exp(-lam*h),0,1)
M=np.where(r>2.5,np.maximum(M,S),M)
out['recompute_maxabs_diff']=float(np.abs(M-df.madrd_score).max())
out['recompute_reroutes']=int((M>0.6).sum())
# baseline-returning variant: S + (H-S) e^{-lam h}, H=clip(S*A*P,0,1)
H=np.clip(raw,0,1)
Mb=S+(H-S)*np.exp(-lam*h)
Mb=np.clip(Mb,0,1)
def stats_(m,name):
    m=pd.Series(np.asarray(m),index=df.index)
    d={'mean':m.mean(),'max':m.max(),'reroutes':int((m>0.6).sum()),'share':float((m>0.6).mean()*100),
       'mumbai_mean':m[df.city=='Mumbai'].mean(),'blr_mean':m[df.city=='Bengaluru'].mean(),
       'mumbai_rer':int(((m>0.6)&(df.city=='Mumbai')).sum()),'blr_rer':int(((m>0.6)&(df.city=='Bengaluru')).sum()),
       'critical':int((m>=0.75).sum()), 'delta_mean':float((m-S).mean())}
    return {k:(round(v,4) if isinstance(v,float) else v) for k,v in d.items()}
out['variants']={'static':stats_(S,'s'),'madrd_reported':stats_(M,'m'),'madrd_baseline_returning':stats_(Mb,'b')}
# agreement of reroute sets
a=(M>0.6); b=(Mb>0.6)
out['variant_overlap']={'both':int((a&b).sum()),'only_reported':int((a&~b).sum()),'only_baseline_ret':int((~a&b).sum())}
# sensitivity: lambda scale, threshold
sens=[]
for sc in [0.5,0.75,1.0,1.5,2.0]:
    Ms=np.clip(raw*np.exp(-lam*sc*h),0,1); Ms=np.where(r>2.5,np.maximum(Ms,S),Ms)
    sens.append({'lambda_scale':sc,'reroutes':int((Ms>0.6).sum()),'mumbai':int(((Ms>0.6)&(df.city=='Mumbai')).sum()),'blr':int(((Ms>0.6)&(df.city=='Bengaluru')).sum())})
out['lambda_sens']=sens
th=[]
for t in [0.5,0.6,0.7,0.75,0.8]:
    th.append({'threshold':t,'reroutes':int((M>t).sum())})
out['threshold_sens']=th
out['pothole_scale_sens']={}
for sc in [250,1000]:
    Ms=np.clip(S*A*(1+p*R24/sc)*np.exp(-lam*h),0,1); Ms=np.where(r>2.5,np.maximum(Ms,S),Ms)
    out['pothole_scale_sens'][sc]=int((Ms>0.6).sum())
# same lambda both cities
for l in [0.25,0.45]:
    Ms=np.clip(raw*np.exp(-l*h),0,1); Ms=np.where(r>2.5,np.maximum(Ms,S),Ms)
    out[f'single_lambda_{l}']={'reroutes':int((Ms>0.6).sum()),'mumbai':int(((Ms>0.6)&(df.city=='Mumbai')).sum()),'blr':int(((Ms>0.6)&(df.city=='Bengaluru')).sum())}
# rain facts
out['rain']={c:{'max_1h':float(g.rainfall_mm_last_1hr.max()),'max_24h':float(g.rainfall_mm_last_24hr.max()),'hrs_gt2_5_pct':float((g.rainfall_mm_last_1hr>2.5).mean()*100),'hrs_gt25':int((g.rainfall_mm_last_1hr>25).sum())} for c,g in df.groupby('city')}
out['flood_active_sum']=int(df.flood_active_flag.sum()); out['closure_sum']=int(df.road_closure_flag.sum())
# static score without flood term range
# per month rain & reroutes
mo=df.groupby([df.timestamp.dt.month,'city']).agg(rain_mean=('rainfall_mm_last_1hr','mean'),rer=('recommended_reroute_flag','sum')).reset_index()
out['monthly']=mo.to_dict('records')
# reroute rows: timing relative to rain
rr=df[df.recommended_reroute_flag]
out['reroute_timing']={'active_rain_pct':float((rr.rainfall_mm_last_1hr>2.5).mean()*100),'h_le_1_pct':float((rr.hours_since_rain_stopped<=1).mean()*100),'h_le_3_pct':float((rr.hours_since_rain_stopped<=3).mean()*100),'h_max':float(rr.hours_since_rain_stopped.max())}
# rain-event recall: rows with r>=2.5 and R24 high
for thr in [5,10]:
    hv=df.rainfall_mm_last_1hr>=thr
    out[f'recall_rain_ge_{thr}']={'rows':int(hv.sum()),'flagged_pct':float(((M>0.6)&hv).sum()/max(hv.sum(),1)*100)}
# face validity: concentration in BMC chronic flood zones
fz=df.flood_zone_flag
out['flood_zone']={'share_rows_flood_zone':float(fz.mean()*100),'share_reroutes_in_flood_zone':float(fz[a].mean()*100),
                   'rate_flood_zone':float((M>0.6)[fz].mean()*100),'rate_other':float((M>0.6)[~fz].mean()*100),
                   'rate_flood_zone_mumbai':float((M>0.6)[fz&(df.city=='Mumbai')].mean()*100),'rate_other_mumbai':float((M>0.6)[~fz&(df.city=='Mumbai')].mean()*100)}
out['static_flood_zone_rate']=float((S>0.5)[fz].mean()*100)
# exposure / proxy impact
sub=df[a]
tot_req=df.ride_requests_actual.sum()
out['exposure']={'reroute_rows':int(a.sum()),'requests_in_reroute_rows':int(sub.ride_requests_actual.sum()),'share_requests_pct':float(sub.ride_requests_actual.sum()/tot_req*100),
 'mean_requests_rr':float(sub.ride_requests_actual.mean()),'mean_requests_other':float(df[~a].ride_requests_actual.mean()),
 'mean_active_rr':float(sub.active_drivers_in_zone.mean()),'mean_active_other':float(df[~a].active_drivers_in_zone.mean()),
 'mean_idle_rr':float(sub.idle_drivers_in_zone.mean()),'mean_idle_other':float(df[~a].idle_drivers_in_zone.mean()),
 'mean_surge_rr':float(sub.surge_multiplier.mean()),'mean_surge_other':float(df[~a].surge_multiplier.mean()),
 'shortage_rr':float(sub.supply_shortage_flag.mean()*100),'shortage_other':float(df[~a].supply_shortage_flag.mean()*100),
 'req_per_active_rr':float(sub.ride_requests_actual.sum()/max(sub.active_drivers_in_zone.sum(),1)),'req_per_active_other':float(df[~a].ride_requests_actual.sum()/df[~a].active_drivers_in_zone.sum()),
 'driver_slots_rr':int(sub.active_drivers_in_zone.sum()),
 'baseline_in_rr':sub.baseline_decision.value_counts().to_dict(),
 'baseline_nudge_into_critical':int(((df.baseline_decision=='NUDGE')&(df.madrd_alert_level=='CRITICAL')).sum()),
 'critical_rows':int((df.madrd_alert_level=='CRITICAL').sum()),
 'baseline_hold_or_surge_in_critical_pct':float(df[df.madrd_alert_level=='CRITICAL'].baseline_decision.isin(['HOLD','SURGE_ALERT']).mean()*100)}
out['rr_wait_ratio']= None
# LLM evals
y=llm.baseline_decision; yh=llm.llm_action_type
out['llm_n']=len(llm); out['agree']=int((y==yh).sum())
out['llm_counts']=yh.value_counts().to_dict(); out['base_counts']=y.value_counts().to_dict()
out['const_nudge_agree']=int((y=='NUDGE').sum()); out['const_nudge_pct']=float((y=='NUDGE').mean()*100)
out['const_hold_pct']=float((y=='HOLD').mean()*100)
# kappa
labs=['HOLD','NUDGE','SURGE_ALERT','REROUTE']
cm=pd.crosstab(y,yh).reindex(index=labs,columns=labs,fill_value=0).values
n=cm.sum(); po=np.trace(cm)/n; pe=(cm.sum(0)*cm.sum(1)).sum()/n**2
out['kappa']=float((po-pe)/(1-pe))
# binomial-ish: LLM random-assign with its marginals expected agreement
out['expected_agree_pct_by_chance']=float(pe*100)
# LLM in CRITICAL
crit=llm[llm.madrd_alert_level=='CRITICAL']
out['llm_critical']={'n':len(crit),'llm_nudge':int((crit.llm_action_type=='NUDGE').sum()),'llm_surge':int((crit.llm_action_type=='SURGE_ALERT').sum()),'base':crit.baseline_decision.value_counts().to_dict()}
wc=llm[llm.madrd_score>0.6]
out['llm_reroute_threshold_rows']={'n':len(wc),'nudge':int((wc.llm_action_type=='NUDGE').sum()),'reroute':int((wc.llm_action_type=='REROUTE').sum())}
# chi-squares replicate
ag=(y==yh)
ct=pd.crosstab(llm.city,ag); out['chi_city']=[float(stats.chi2_contingency(ct,correction=True)[0]),float(stats.chi2_contingency(ct,correction=True)[1])]
ct=pd.crosstab(llm.madrd_alert_level,ag); out['chi_alert']=[float(stats.chi2_contingency(ct,correction=False)[0]),float(stats.chi2_contingency(ct,correction=False)[1])]
# alert dist in sample vs full
out['sample_alert']=llm.madrd_alert_level.value_counts().to_dict()
# Wilson CI for agreement
out['agree_ci']=[float(x) for x in stats.binomtest(1043,4000).proportion_ci(method='wilson')]
# entropy
def ent(s):
    pp=s.value_counts(normalize=True).values; return float(-(pp*np.log2(pp)).sum())
out['entropy']={'llm':ent(yh),'base':ent(y)}
# per-city dataset table
rows=[]
for c,g in df.groupby('city'):
    rows.append({'city':c,'rows':len(g),'zones':g.zone_id.nunique(),'flood_prone_zones':int(g.groupby('zone_id').flood_zone_flag.max().sum()),
     'rain_mean':g.rainfall_mm_last_1hr.mean(),'rain_max':g.rainfall_mm_last_1hr.max(),'r24_max':g.rainfall_mm_last_24hr.max(),
     'pct_slots_gt2_5':(g.rainfall_mm_last_1hr>2.5).mean()*100,'festival_slots':int(g.festival_event_flag.sum()),
     'shortage_pct':g.supply_shortage_flag.mean()*100,'req_mean':g.ride_requests_actual.mean(),'surge_ge2_pct':(g.surge_multiplier>=2).mean()*100,
     'static_mean':g.road_safety_composite_score.mean(),'madrd_mean':g.madrd_score.mean(),'reroute_rows':int(g.recommended_reroute_flag.sum()),
     'critical_rows':int((g.madrd_alert_level=='CRITICAL').sum()),'potholes_mean':g.pothole_count_in_zone.mean()})
out['city_table']=rows
# per-zone
z=df.groupby(['city','ward_name']).agg(flood=('flood_zone_flag','max'),rer=('recommended_reroute_flag','sum'),madrd=('madrd_score','mean')).reset_index()
out['zone_table']=z.to_dict('records')
# outcome columns circularity
out['outcome_corr_madrd_wait']=float(df[['outcome_wait_time_min','madrd_score']].corr().iloc[0,1])
out['pothole_rain_corr']=float(df[['pothole_count_in_zone','rainfall_mm_last_24hr']].corr().iloc[0,1])
json.dump(out,open('results.json','w'),indent=1,default=lambda o: o.item() if hasattr(o,'item') else str(o))
print(json.dumps(out,indent=1,default=lambda o: o.item() if hasattr(o,'item') else str(o))[:9000])
