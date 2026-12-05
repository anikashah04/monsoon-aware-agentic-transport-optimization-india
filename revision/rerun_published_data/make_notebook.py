"""Writes madrd_colab_rerun.ipynb next to this file. Run: python make_notebook.py"""
import json
from pathlib import Path

cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip()})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip()})

md(r"""
# MADRD judge rerun on the published dataset (Colab GPU)

Reruns every LLM result in the paper on **published-parquet values** for the same records:

| Job | Rows | Prompt |
|---|---|---|
| Llama 3.1 8B, A | 4,000 | original prompt (`4k_sample_generation.ipynb`), `num_predict` 150 |
| Llama 3.1 8B, B / C | 550 each | revised prompt / + safety rule (`run_llm_rerun.py`), `num_predict` 200 |
| Qwen2.5 7B, B / C | 550 each | same |
| Qwen2.5 7B, A | 4,000 | original prompt (new: second model on the full sample) |

Settings: temperature 0, seed 42. Results are written row by row to Google Drive, so if Colab disconnects,
**Runtime → Run all** again and it resumes where it stopped.

**Before running:** Runtime → Change runtime type → **T4 GPU**. Put `inputs_4000_published.csv` and
`inputs_550_published.csv` in Google Drive folder `MyDrive/MADRD_rerun/`.
""")

code(r"""
# 1. GPU, Drive, paths
!nvidia-smi --query-gpu=name,memory.total --format=csv
from google.colab import drive
drive.mount('/content/drive')
from pathlib import Path
BASE = Path('/content/drive/MyDrive/MADRD_rerun')
OUT = BASE / 'results'; OUT.mkdir(parents=True, exist_ok=True)
for f in ['inputs_4000_published.csv', 'inputs_550_published.csv']:
    assert (BASE / f).exists(), f'Upload {f} to {BASE}'
print('Inputs found.')
""")

code(r"""
# 2. Install and start Ollama, pull both models (about 10 GB, a few minutes)
!apt-get -qq install -y pciutils lshw > /dev/null
!curl -fsSL https://ollama.com/install.sh | sh
import os, subprocess, time, requests
WORKERS = 4                                   # parallel requests; set to 1 for strictly sequential decoding
env = dict(os.environ, OLLAMA_NUM_PARALLEL=str(WORKERS), OLLAMA_HOST='127.0.0.1:11434')
subprocess.Popen(['ollama', 'serve'], env=env, stdout=open('/content/ollama.log', 'w'), stderr=subprocess.STDOUT)
for _ in range(60):
    try:
        VERSION = requests.get('http://127.0.0.1:11434/api/version', timeout=2).json()['version']; break
    except Exception:
        time.sleep(1)
print('Ollama', VERSION)
!ollama pull llama3.1:8b
!ollama pull qwen2.5:7b
!ollama list
""")

code(r'''
# 3. Prompts and parsers, copied unchanged from the repo
import re, pandas as pd

# --- Condition A: notebooks/4k_sample_generation.ipynb, build_llm_prompt + parse_response ---
def prompt_A(row):
    event_ctx = f'{row.event_name} ({row.event_distance_km:.1f}km away)' \
                if row.festival_event_flag else 'None'
    flood_ctx = 'YES — ACTIVE FLOODING' if row.flood_active_flag else \
                ('Flood-prone but dry now' if row.flood_zone_flag else 'No')
    return f"""You are an LLM Judge for a real-time ride-hailing dispatch system in Indian cities.
Choose the best dispatch action based on the agent reports below.

CONTEXT: {row.city} | {row.ward_name} | {row.timestamp.strftime('%A %H:%M')} | {'Weekend' if row.is_weekend else 'Weekday'} | Monsoon={'YES' if row.monsoon_season_flag else 'No'}

SUPPLY AGENT:
- Active drivers: {int(row.active_drivers_in_zone)} | Idle: {int(row.idle_drivers_in_zone)}
- Shortage: {'YES' if row.supply_shortage_flag else 'No'} | Earnings: Rs.{row.driver_earnings_last_hour_inr:.0f}/hr

DEMAND AGENT:
- Requests: {int(row.ride_requests_actual)} (forecast: {row.ride_requests_forecast:.0f})
- Demand vs avg: {row.demand_vs_avg_pct:+.1f}% | Surge: {row.surge_multiplier:.1f}x
- Festival: {event_ctx} | Train delay: {'YES' if row.train_delay_flag else 'No'}

ROAD SAFETY AGENT:
- MADRD score: {row.madrd_score:.2f}/1.0 | Alert: {row.madrd_alert_level}
- Static score: {row.road_safety_composite_score:.2f} | Delta: {row.madrd_vs_static_delta:+.3f}
- Flood: {flood_ctx} | Potholes: {int(row.pothole_count_in_zone)}

WEATHER: Rain={row.rainfall_mm_last_1hr:.1f}mm/hr | Severity={int(row.weather_severity_code)}/4 | Temp={row.temperature_c:.1f}C

OUTPUT — exactly this format, no extra text before or after:
ACTION: [NUDGE / REROUTE / SURGE_ALERT / HOLD]
REASON: [1-2 sentences]
PRIMARY_FACTOR: [one variable name e.g. supply_shortage_flag]
"""

def parse_A(text):
    action, reason, factor = 'HOLD', text.strip(), 'unknown'
    for line in text.strip().split('\n'):
        line = line.strip()
        if line.startswith('ACTION:'):
            raw = line.replace('ACTION:', '').strip().upper()
            for v in ['NUDGE', 'REROUTE', 'SURGE_ALERT', 'HOLD']:
                if v in raw: action = v; break
        elif line.startswith('REASON:'):
            reason = line.replace('REASON:', '').strip()
        elif line.startswith('PRIMARY_FACTOR:'):
            factor = line.replace('PRIMARY_FACTOR:', '').strip()
    return action, reason, factor

# --- Conditions B and C: revision/run_llm_rerun.py, build_prompt + parse ---
ACTIONS = ['HOLD', 'NUDGE', 'REROUTE', 'SURGE_ALERT']
def prompt_BC(row, condition):
    event = f'{row.event_name} ({row.event_distance_km:.1f} km away)' if row.festival_event_flag else 'None'
    closure = 'YES' if row.closure_test else 'No'
    rule = ''
    if condition == 'C':
        rule = ('\nSAFETY RULE: If Road closure is YES, or the MADRD score is above 0.60, '
                'choose REROUTE and do not choose NUDGE. Otherwise decide from supply and demand.\n')
    return f"""You are the judge for a ride-hailing dispatch system in Indian cities.
Read the reports and choose exactly one action for this zone and time slot.

ACTIONS
HOLD: make no dispatch change.
NUDGE: ask idle drivers to move into this zone.
REROUTE: direct vehicles around this zone because of road risk or closure.
SURGE_ALERT: tell riders that demand is high.
{rule}
CONTEXT: {row.city} | {row.ward_name} | {row.timestamp:%A %H:%M} | {'Weekend' if row.is_weekend else 'Weekday'}

SUPPLY REPORT
Active drivers: {int(row.active_drivers_in_zone)} | Idle drivers: {int(row.idle_drivers_in_zone)}
Supply shortage: {'YES' if row.supply_shortage_flag else 'No'} | Earnings: Rs.{row.driver_earnings_last_hour_inr:.0f}/hr

DEMAND REPORT
Requests: {int(row.ride_requests_actual)} (forecast: {row.ride_requests_forecast:.0f})
Demand vs average: {row.demand_vs_avg_pct:+.1f}% | Surge multiplier: {row.surge_multiplier:.1f}x
Festival: {event} | Train delay: {'YES' if row.train_delay_flag else 'No'}

ROAD SAFETY REPORT
MADRD score: {row.madrd_score:.2f}/1.0 | MADRD alert: {row.madrd_alert_level}
Static score: {row.road_safety_composite_score:.2f}
Road closure: {closure} | Flood-prone zone: {'YES' if row.flood_zone_flag else 'No'}
Potholes: {int(row.pothole_count_in_zone)} | Hours since rain stopped: {row.hours_since_rain_stopped:.1f}

WEATHER REPORT
Rain last hour: {row.rainfall_mm_last_1hr:.1f} mm | Rain last 24 hours: {row.rainfall_mm_last_24hr:.1f} mm

Reply in exactly this format, with no other text:
ACTION: one of HOLD, NUDGE, REROUTE, SURGE_ALERT
REASON: one or two sentences
PRIMARY_FACTOR: the name of the single report field that mattered most
"""

def parse_BC(text):
    action, ok, factor, reason = 'INVALID', False, '', ''
    for line in text.strip().splitlines():
        line = line.strip().strip('*').strip()
        low = line.upper()
        if low.startswith('ACTION:'):
            found = [a for a in ACTIONS if re.search(rf'\b{a}\b', low)]
            if len(found) == 1:
                action, ok = found[0], True
        elif low.startswith('REASON:'):
            reason = line.split(':', 1)[1].strip()
        elif low.startswith('PRIMARY_FACTOR:'):
            factor = line.split(':', 1)[1].strip()
    return action, ok, factor, reason

def strict_ok(text):
    """True when the ACTION line names exactly one action (for reporting parse quality under A)."""
    for line in text.strip().splitlines():
        if line.strip().upper().startswith('ACTION:'):
            return len([a for a in ACTIONS if re.search(rf'\b{a}\b', line.upper())]) == 1
    return False

A_ROWS = pd.read_csv(BASE / 'inputs_4000_published.csv', parse_dates=['timestamp'])
BC_ROWS = pd.read_csv(BASE / 'inputs_550_published.csv', parse_dates=['timestamp'])
print(len(A_ROWS), len(BC_ROWS))
print(prompt_A(A_ROWS.iloc[0]))
''')

code(r"""
# 4. Runner: resumable, writes every row to Drive immediately
import csv, threading, time
from concurrent.futures import ThreadPoolExecutor, as_completed

FIELDS = ['id', 'model', 'condition', 'action', 'parse_ok', 'primary_factor', 'reason',
          'raw_output', 'seconds', 'error', 'ollama_version', 'workers']

def ask(model, prompt, num_predict, tries=5):
    for t in range(tries):
        try:
            r = requests.post('http://127.0.0.1:11434/api/generate', json={
                'model': model, 'prompt': prompt, 'stream': False,
                'options': {'temperature': 0, 'seed': 42, 'num_predict': num_predict}}, timeout=300)
            r.raise_for_status()
            return r.json()['response'], ''
        except Exception as e:
            err = f'{type(e).__name__}: {e}'
            time.sleep(10 * (t + 1))
    return '', err

def run(model, condition):
    rows = A_ROWS if condition == 'A' else BC_ROWS
    idcol = 'sample_id' if condition == 'A' else 'row_id'
    path = OUT / f"{model.replace(':', '_').replace('.', '-')}_{condition}.csv"
    done = set(pd.read_csv(path)['id']) if path.exists() else set()
    todo = rows[~rows[idcol].isin(done)]
    print(f'\n{model} {condition}: {len(done)} done, {len(todo)} to run', flush=True)
    if todo.empty: return path
    lock, start, n = threading.Lock(), time.time(), 0
    new = not path.exists()
    f = path.open('a', newline='', encoding='utf-8'); w = csv.DictWriter(f, fieldnames=FIELDS)
    if new: w.writeheader()

    def one(row):
        t = time.time()
        if condition == 'A':
            raw, err = ask(model, prompt_A(row), 150)
            action, reason, factor = parse_A(raw) if raw else ('HOLD', '', 'error')
            ok = strict_ok(raw)
        else:
            raw, err = ask(model, prompt_BC(row, condition), 200)
            action, ok, factor, reason = parse_BC(raw)
        return {'id': getattr(row, idcol), 'model': model, 'condition': condition, 'action': action,
                'parse_ok': ok, 'primary_factor': factor, 'reason': reason, 'raw_output': raw,
                'seconds': round(time.time() - t, 1), 'error': err, 'ollama_version': VERSION, 'workers': WORKERS}

    with ThreadPoolExecutor(WORKERS) as ex:
        futs = [ex.submit(one, r) for r in todo.itertuples(index=False)]
        for fu in as_completed(futs):
            rec = fu.result()
            with lock:
                w.writerow(rec); f.flush(); n += 1
            if n % 100 == 0 or n == len(todo):
                rate = n / (time.time() - start)
                print(f'  {n}/{len(todo)}  {rate:.2f} rows/s  ~{(len(todo)-n)/rate/60:.0f} min left', flush=True)
    f.close()
    return path
""")

code(r"""
# 5. Run all jobs, most important first. Safe to re-run after a disconnect.
JOBS = [('llama3.1:8b', 'A'), ('llama3.1:8b', 'B'), ('llama3.1:8b', 'C'),
        ('qwen2.5:7b', 'B'), ('qwen2.5:7b', 'C'), ('qwen2.5:7b', 'A')]
for model, cond in JOBS:
    run(model, cond)
print('All jobs finished.')
""")

code(r"""
# 6. Quick check (full statistics: run analyse_colab_rerun.py on the laptop)
for p in sorted(OUT.glob('*.csv')):
    d = pd.read_csv(p)
    print(f'\n{p.name}: {len(d)} rows, parse_ok {d.parse_ok.mean():.1%}, errors {d.error.notna().sum()}')
    print((d.action.value_counts(normalize=True) * 100).round(1).to_string())
""")

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
      "kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
out = Path(__file__).with_name('madrd_colab_rerun.ipynb')
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding='utf-8')
print('wrote', out)
