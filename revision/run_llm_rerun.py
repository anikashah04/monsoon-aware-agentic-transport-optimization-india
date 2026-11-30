"""Rerun the MADRD LLM judge with revised prompts. Stop any time; rerunning resumes.

Example:
    python run_llm_rerun.py --model llama3.1:8b --condition B
    python run_llm_rerun.py --model llama3.1:8b --condition C --limit 20
"""
import argparse
import csv
import ctypes
import re
import time
from pathlib import Path

import pandas as pd
import requests

HERE = Path(__file__).parent
ROWS = HERE / 'rerun_rows.csv'
ACTIONS = ['HOLD', 'NUDGE', 'REROUTE', 'SURGE_ALERT']
FIELDS = ['row_id', 'model', 'condition', 'action', 'parse_ok', 'primary_factor',
          'reason', 'raw_output', 'seconds']


def build_prompt(row, condition):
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


def parse(text):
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


def server_version():
    try:
        return requests.get('http://localhost:11434/api/version', timeout=10).json()['version']
    except requests.RequestException:
        return 'unreachable'


def ask(model, prompt, max_wait=1800):
    """Wait out Ollama restarts, such as auto-updates, instead of stopping the run."""
    start = time.time()
    while True:
        try:
            res = requests.post('http://localhost:11434/api/generate', json={
                'model': model, 'prompt': prompt, 'stream': False,
                'options': {'temperature': 0, 'seed': 42, 'num_predict': 200}}, timeout=600)
            res.raise_for_status()
            return res.json()['response']
        except requests.RequestException as e:
            if time.time() - start > max_wait:
                raise
            print(f'{time.strftime("%H:%M:%S")} Ollama unavailable, retrying: {type(e).__name__}', flush=True)
            time.sleep(30)
            print(f'Ollama version now: {server_version()}', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--condition', required=True, choices=['B', 'C'])
    ap.add_argument('--limit', type=int)
    ap.add_argument('--out', default=str(HERE / 'results'))
    a = ap.parse_args()

    df = pd.read_csv(ROWS, parse_dates=['timestamp'])
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    path = out / f"{a.model.replace(':', '_').replace('.', '-')}_{a.condition}.csv"
    done = set(pd.read_csv(path).row_id) if path.exists() else set()
    todo = df[~df.row_id.isin(done)]
    if a.limit:
        todo = todo.head(a.limit)
    print(f'{a.model} condition {a.condition}: {len(done)} done, {len(todo)} to run; '
          f'Ollama {server_version()}', flush=True)
    if hasattr(ctypes, 'windll'):
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)  # no idle sleep during this run

    new = not path.exists()
    with path.open('a', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        for i, row in enumerate(todo.itertuples(index=False), 1):
            t = time.time()
            raw = ask(a.model, build_prompt(row, a.condition))
            action, ok, factor, reason = parse(raw)
            secs = round(time.time() - t, 1)
            w.writerow({'row_id': row.row_id, 'model': a.model, 'condition': a.condition,
                        'action': action, 'parse_ok': ok, 'primary_factor': factor,
                        'reason': reason, 'raw_output': raw, 'seconds': secs})
            f.flush()
            if i % 10 == 0 or i <= 3:
                print(f'{i}/{len(todo)} {action} {secs}s', flush=True)


if __name__ == '__main__':
    main()
