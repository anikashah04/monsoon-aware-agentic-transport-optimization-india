"""
Re-run the LLM judge on the SAME 4,000 records with a split action list and/or another local model.
Requires: Ollama running locally (ollama pull llama3.1:8b qwen2.5:7b mistral:7b), pip install pandas openpyxl ollama

Usage examples:
  python llm_ablation.py --model llama3.1:8b --variant split
  python llm_ablation.py --model qwen2.5:7b  --variant original
  python llm_ablation.py --model mistral:7b  --variant shuffled
Input : final_4k_results_full.xlsx  (from the repo's outputs/ folder; has all 64 columns for the 4,000 records)
Output: ablation_<model>_<variant>.csv  + a printed summary (entropy, class counts, agreement, safety-factor share)
"""
import argparse, re, math, random, pandas as pd

ACTIONS = {
 'original': ['NUDGE','REROUTE','SURGE_ALERT','HOLD'],
 'shuffled': ['HOLD','SURGE_ALERT','REROUTE','NUDGE'],
 'split'   : ['HOLD','REPOSITION','SAFETY_WARN','PRICE_ALERT','REROUTE'],
}
DEFS = {
 'original': '',
 'shuffled': '',
 'split': ("\nACTION DEFINITIONS:\n"
  "- HOLD: no intervention is needed.\n"
  "- REPOSITION: ask idle drivers to move to a zone with a supply shortage; never into a zone with MADRD alert CRITICAL.\n"
  "- SAFETY_WARN: warn drivers or riders about road hazards (rain, potholes, flooding); use when MADRD alert is WARNING or CRITICAL.\n"
  "- PRICE_ALERT: demand is high and the surge multiplier is 2.0x or more, or a festival event is nearby.\n"
  "- REROUTE: a road is closed or the MADRD reroute threshold (0.60) is exceeded.\n"),
}

def flood_ctx(r):
    return 'YES - ACTIVE FLOODING' if r.flood_active_flag else ('Flood-prone but dry now' if r.flood_zone_flag else 'No')

def prompt(r, variant):
    ev = f"{r.event_name} ({r.event_distance_km:.1f}km away)" if r.festival_event_flag else 'None'
    acts = ' / '.join(ACTIONS[variant])
    return f"""You are an LLM Judge for a real-time ride-hailing dispatch system in Indian cities.
Choose the best dispatch action based on the agent reports below.

CONTEXT: {r.city} | {r.ward_name} | {pd.Timestamp(r.timestamp).strftime('%A %H:%M')} | {'Weekend' if r.is_weekend else 'Weekday'} | Monsoon={'YES' if r.monsoon_season_flag else 'No'}

SUPPLY AGENT:
- Active drivers: {int(r.active_drivers_in_zone)} | Idle: {int(r.idle_drivers_in_zone)}
- Shortage: {'YES' if r.supply_shortage_flag else 'No'} | Earnings: Rs.{r.driver_earnings_last_hour_inr:.0f}/hr

DEMAND AGENT:
- Requests: {int(r.ride_requests_actual)} (forecast: {r.ride_requests_forecast:.0f})
- Demand vs avg: {r.demand_vs_avg_pct:+.1f}% | Surge: {r.surge_multiplier:.1f}x
- Festival: {ev} | Train delay: {'YES' if r.train_delay_flag else 'No'}

ROAD SAFETY AGENT:
- MADRD score: {r.madrd_score:.2f}/1.0 | Alert: {r.madrd_alert_level}
- Static score: {r.road_safety_composite_score:.2f} | Delta: {r.madrd_vs_static_delta:+.3f}
- Flood: {flood_ctx(r)} | Potholes: {int(r.pothole_count_in_zone)}

WEATHER: Rain={r.rainfall_mm_last_1hr:.1f}mm/hr | Severity={int(r.weather_severity_code)}/4 | Temp={r.temperature_c:.1f}C
{DEFS[variant]}
OUTPUT -- exactly this format, no extra text before or after:
ACTION: [{acts}]
REASON: [1-2 sentences]
PRIMARY_FACTOR: [one variable name e.g. supply_shortage_flag]"""

def parse(text, variant):
    action, factor = 'INVALID', 'unknown'
    for line in text.strip().splitlines():
        line = line.strip()
        if line.upper().startswith('ACTION:'):
            raw = line.split(':',1)[1].strip().upper()
            found = [a for a in ACTIONS[variant] if re.search(rf'\b{a}\b', raw)]
            if len(found) == 1: action = found[0]
        elif line.upper().startswith('PRIMARY_FACTOR:'):
            factor = line.split(':',1)[1].strip().strip('[]').lower()
    return action, factor

def entropy(s):
    p = s.value_counts(normalize=True).values
    return float(-(p*[math.log2(x) for x in p]).sum())

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True); ap.add_argument('--variant', choices=list(ACTIONS), default='original')
    ap.add_argument('--data', default='final_4k_results_full.xlsx'); ap.add_argument('--limit', type=int, default=None)
    a = ap.parse_args()
    import ollama
    df = pd.read_excel(a.data)
    if a.limit: df = df.head(a.limit)
    rows = []
    for i, r in enumerate(df.itertuples()):
        out = ollama.chat(model=a.model, messages=[{'role':'user','content':prompt(r, a.variant)}],
                          options={'temperature':0,'seed':42,'num_predict':150})
        act, fac = parse(out['message']['content'], a.variant)
        rows.append({'record_id':r.record_id,'baseline_decision':r.baseline_decision,'madrd_alert_level':r.madrd_alert_level,
                     'llm_action':act,'llm_factor':fac})
        if (i+1) % 50 == 0: pd.DataFrame(rows).to_csv(f'ablation_{a.model.replace(":","_")}_{a.variant}.csv', index=False); print(i+1, flush=True)
    res = pd.DataFrame(rows); res.to_csv(f'ablation_{a.model.replace(":","_")}_{a.variant}.csv', index=False)
    safety = res.llm_factor.str.contains('madrd|safety|rain|pothole|flood|road', regex=True).mean()*100
    print('action counts:\n', res.llm_action.value_counts())
    print(f'entropy (bits): {entropy(res.llm_action):.3f}   safety-related factor share: {safety:.1f}%')
    print(f'agreement with rule baseline (only meaningful for shared labels): {(res.llm_action==res.baseline_decision).mean()*100:.1f}%')
