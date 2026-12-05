# MADRD: Monsoon-Aware Dynamic Risk Decay for Indian Ride-Hailing

Benchmark dataset, risk score and LLM-judge evaluation for the paper
*MADRD: Monsoon-Aware Risk Decay and LLM Dispatch Evaluation for Indian Ride-Hailing*
(Anushree Revankar, Anika Shah, Kiran Bhowmick).

## What is in this repository

| Path | What it does | Paper |
|---|---|---|
| `notebooks/monsoon_aware_transport_india.ipynb` | Builds the dataset, static score, MADRD, alert levels and rule baseline | Sections 3.1-3.4, 4 |
| `notebooks/4k_sample_generation.ipynb` | Draws the stratified LLM sample | Section 4.4 |
| `notebooks/sample_testing_part1.ipynb`, `sample_testing_part2.ipynb` | Llama 3.1 8B judge through Ollama (temperature 0, seed 42, 150 tokens); prompt is `build_llm_prompt` | Sections 3.5, 5.4-5.6 |
| `outputs/unified_india_transport-3.parquet` | 234,240 rows x 64 columns (20 zones, Mumbai and Bengaluru, 15-minute slots, 1 June-30 September 2023) | Tables 2-4 |
| `outputs/llm_judge_validated_4000.xlsx`, `outputs/final_4k_results_full.xlsx` | The 4,000-row Llama 3.1 8B evaluation | Sections 5.4-5.6, Table 6 |
| `revision_analysis.py` | MADRD recompute, MADRD-BR (Eqs. 5-6), sensitivity, consistency, exposure, agreement, kappa, entropy | Sections 5.1-5.5, Tables 3-6 |
| `revision/stats_tests.py` | Zone-day Levene / Welch / Mann-Whitney / Kruskal-Wallis tests and batch-wise stability | Sections 5.1, 5.4, 5.7 |
| `revision/incident_check.py` | Comparison with 16 publicly reported incident zone-dates and AUCs | Section 5.2 |
| `revision/MADRD_incident_records_2023.xlsx` | Public incident reports used in the comparison, with sources | Section 5.2 |
| `revision/run_llm_rerun.py`, `revision/rerun_rows.csv` | 550-row rerun with revised prompts (Condition B: action definitions; Condition C: plus an explicit reroute rule) | Section 5.7 |
| `revision/results/` | Rerun outputs for Llama 3.1 8B and Qwen2.5 7B, including raw model text | Section 5.7 |
| `revision/analyse_qwen.py` | Summarises the rerun for both models | Section 5.7 |
| `revision/rerun_published_data/` | **All LLM conditions rerun on the published dataset values** (Llama A on 4,000 rows, Qwen A on 1,000, both models B/C on 550), with inputs, raw outputs, analysis and results. Supersedes the earlier-build LLM outputs above. See its README. | LLM results |
| `llm_ablation.py` | Optional future-work script (split action list or another Ollama model). Not used in the paper. | - |

## Read this before using the data

This is a **benchmark for comparing decision rules, not a record of real dispatch operations.**

| Component | Status |
|---|---|
| Weather | Open-Meteo / ERA5 reanalysis, one series per city (not station data) |
| Bengaluru demand | Calibrated on public Namma Yatri ward-level summaries; time series generated |
| Mumbai demand | Synthetic (no observed Mumbai ride records) |
| Supply, earnings, surge | Simulated |
| Flood-prone flags, base accident and pothole values | Hand-curated zone registry |
| Pothole count, pavement, accident score over time | Simulated from the registry and rainfall |
| Events | Hand-curated calendar of 62 events |
| `flood_active_flag`, `road_closure_flag` | Derived; **never true** (hourly rain peaks at 19.8 mm/h, rule needs > 25 mm/h) |
| `outcome_*` columns | **Random placeholders. Do not use as results.** |
| `llm_*` columns in the parquet | Leftover rows from an early exploratory run; the paper's results use the 4,000-row Excel files |

The decay constants (0.25 and 0.45 per hour), the 2.5 mm/h rain cut-off and the 0.60 reroute threshold are assumptions, not fitted values.

The 4,000-row LLM sample comes from an earlier build of the dataset. Rainfall, MADRD and alert level match the parquet, but static score, pothole count, festival flags and 187 baseline labels differ. `record_id` does not link the two files; join on `zone_id` and `timestamp`. The same applies to the first 550-row rerun in `revision/results/`. Every LLM condition has since been rerun on the published values in `revision/rerun_published_data/`; use those results.

## Reproduce

```bash
pip install pandas pyarrow openpyxl scipy requests
python revision_analysis.py outputs          # writes results.json
python revision/stats_tests.py               # writes revision/stats_tests_results.json
python revision/incident_check.py            # writes revision/incident_check_results.json
python revision/analyse_qwen.py              # writes revision/qwen_vs_llama_results.json

# needs Ollama running locally; stop any time, rerunning resumes:
python revision/run_llm_rerun.py --model llama3.1:8b --condition B
python revision/run_llm_rerun.py --model llama3.1:8b --condition C
python revision/run_llm_rerun.py --model qwen2.5:7b --condition B
python revision/run_llm_rerun.py --model qwen2.5:7b --condition C
```

Sensitivity counts use full-precision scores recomputed from the formula, so a few differ by 1 or 2 from counts on the rounded `madrd_score` column.

Exact output text can change across Ollama versions, so record the version you use. The published rerun used 0.40.15 from Llama Condition B row 265 onward and an earlier version before that; the six repeated rows kept the same action.

## Data sources and attribution
- Open-Meteo historical weather API (ERA5-based variables).
- Namma Yatri public ward-level dataset.
- India Meteorological Department rainfall classes (daily totals).
- News reports listed in `revision/MADRD_incident_records_2023.xlsx`.

## License
Not yet chosen. Check the terms of Open-Meteo, ERA5 and Namma Yatri before choosing a data license.

## Citation
Revankar, A., Shah, A., Bhowmick, K. MADRD: Monsoon-Aware Risk Decay and LLM Dispatch Evaluation for Indian Ride-Hailing.
