"""Run the same jobs as madrd_colab_rerun.ipynb on this laptop's local Ollama (CPU).

Uses the notebook's own prompt, parser and runner cells, so outputs match the Colab format.
Stop any time; rerunning resumes. Results go to colab_rerun/results/.
    python run_local.py                 # all jobs in priority order
    python run_local.py llama3.1:8b B   # one job
"""
import ctypes, json, sys
from pathlib import Path

import requests

HERE = Path(__file__).parent
nb = json.loads((HERE / 'madrd_colab_rerun.ipynb').read_text(encoding='utf-8'))
src = {i: ''.join(c['source']) if isinstance(c['source'], list) else c['source'] for i, c in enumerate(nb['cells'])}

g = {'BASE': HERE, 'OUT': HERE / 'results', 'WORKERS': 1, 'requests': requests,
     'VERSION': requests.get('http://127.0.0.1:11434/api/version', timeout=10).json()['version']}
g['OUT'].mkdir(exist_ok=True)
exec(src[3].replace('print(prompt_A(A_ROWS.iloc[0]))', ''), g)   # prompts + parsers + inputs
exec(src[4], g)                                                    # resumable runner

if hasattr(ctypes, 'windll'):
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)    # keep the laptop awake while running

JOBS = [('llama3.1:8b', 'B'), ('llama3.1:8b', 'C'), ('qwen2.5:7b', 'B'), ('qwen2.5:7b', 'C'),
        ('llama3.1:8b', 'A'), ('qwen2.5:7b', 'A')]
if len(sys.argv) == 3:
    JOBS = [(sys.argv[1], sys.argv[2])]
# Qwen Condition A runs on a fixed random 1,000 of the 4,000 rows (seed 42); Llama A runs all 4,000.
FULL_A = g['A_ROWS']
SUBSET_PATH = HERE / 'qwen_A_subset_ids.csv'
if not SUBSET_PATH.exists():
    FULL_A[['sample_id']].sample(n=1000, random_state=42).sort_values('sample_id').to_csv(SUBSET_PATH, index=False)
SUBSET_IDS = set(__import__('pandas').read_csv(SUBSET_PATH)['sample_id'])
A_SIZE = {'qwen2.5:7b': SUBSET_IDS}

print('Ollama', g['VERSION'], flush=True)
for model, cond in JOBS:
    g['A_ROWS'] = FULL_A[FULL_A.sample_id.isin(A_SIZE[model])] if cond == 'A' and model in A_SIZE else FULL_A
    g['run'](model, cond)
print('All jobs finished.', flush=True)
