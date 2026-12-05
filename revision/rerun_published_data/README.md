# LLM rerun on the published dataset

The original 4,000-row LLM sample and the first 550-row rerun (`revision/results/`) used inputs from an
earlier build of the dataset (static score, potholes, festival flags and 187 baseline labels differ from
`outputs/unified_india_transport-3.parquet`). This folder reruns every LLM condition on the **published**
values, so the results can be reproduced from the files in this repository.

## Files

| File | What it is |
|---|---|
| `inputs_4000_published.csv` | The same 4,000 zone/time slots as the original sample, with all values taken from the published parquet (joined on `zone_id` + `timestamp`). `old_*` columns keep the earlier-build baseline label and LLM answer for comparison. |
| `inputs_550_published.csv` | The 550-row rerun set (188 rows with MADRD > 0.60, 50 simulated road-closure rows, 312 controls) with published values. |
| `madrd_colab_rerun.ipynb` | Runner (Colab or any machine with Ollama). Condition A prompt/parser copied verbatim from `notebooks/4k_sample_generation.ipynb`; Conditions B/C from `revision/run_llm_rerun.py`. Built by `make_notebook.py`. |
| `run_local.py` | Runs the notebook's own cells on a local Ollama server (one request at a time). Resumable. |
| `qwen_A_subset_ids.csv` | Qwen Condition A uses a fixed random 1,000 of the 4,000 rows (pandas `sample`, `random_state=42`). |
| `results/<model>_<condition>.csv` | Raw outputs: action, parse status, primary factor, reason, full model text, seconds per row. `id` joins to `sample_id` (A) or `row_id` (B/C). |
| `analyse_colab_rerun.py` | Computes every reported number and writes `colab_rerun_summary.json`. |
| `RUN_NOTES.md` | Hardware, settings, Ollama version per row, retried rows. |

Settings: Ollama, temperature 0, seed 42, 150 output tokens (A) or 200 (B/C), CPU only.
The `ollama_version` column in the result files was recorded once at start and is not reliable; use `RUN_NOTES.md`.

```bash
python run_local.py                 # all jobs (needs llama3.1:8b and qwen2.5:7b in Ollama)
python run_local.py llama3.1:8b A   # one job
python analyse_colab_rerun.py       # writes colab_rerun_summary.json
```

## Results

Condition A (original prompt; the rule baseline is HOLD for 61.6% of the 4,000 rows):

| | Llama 3.1 8B (4,000 rows) | Qwen2.5 7B (1,000 rows) |
|---|---|---|
| Actions | NUDGE 56.2%, SURGE_ALERT 43.7%, REROUTE 7 rows, HOLD 0 | SURGE_ALERT 98.1%, NUDGE 1.9%, HOLD 0 |
| Agreement with baseline (95% CI) | 27.2% (25.8-28.6) | 12.2% (10.3-14.4) |
| Always-HOLD agreement | 61.6% | 63.0% |
| Cohen's kappa | 0.090 | -0.004 |
| Balanced accuracy | 46.5% | 33.1% |
| MADRD > 0.60 rows rerouted | 5 / 188 | 0 / 54 |

On the same 1,000 rows as Qwen, Llama agrees 25.8% (kappa 0.085).

Conditions B (revised prompt with action definitions) and C (plus an explicit reroute rule), 550 rows:

| | Llama B | Llama C | Qwen B | Qwen C |
|---|---|---|---|---|
| MADRD > 0.60 rerouted (of 188) | 2 | 187 | 84 | 187 |
| Closure rows rerouted (of 50) | 11 | 50 | 35 | 50 |
| Control rows rerouted (of 312) | 0 | 0 | 22 | 14 |

Conditions B and C match the earlier-build rerun within 1-3 rows. Condition A differs: on earlier-build
inputs Llama chose NUDGE for 99.7% of rows; on published inputs it splits between NUDGE and SURGE_ALERT.
Neither model chooses HOLD under the original prompt.
