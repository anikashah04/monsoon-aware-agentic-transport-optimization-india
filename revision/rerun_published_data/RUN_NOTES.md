# Rerun notes (published data, local CPU, Ollama)

- Hardware: Intel Core Ultra 5 125U, 15.4 GB RAM, CPU only; 1 request at a time; temperature 0, seed 42.
- Ollama version per row (the `ollama_version` column was captured once at script start and is NOT reliable):
  - 0.40.17: Llama B, Llama C, Qwen B, Qwen C ids <= 438
  - 0.40.19 (auto-update at 2026-12-03 16:06): Qwen C ids >= 441 and the retried ids 439, 440; all Llama A and Qwen A
- Qwen C ids 439 and 440 failed (connection refused during the update) and were rerun on 2026-12-05; the pre-retry file is qwen2-5_7b_C_before_retry.csv.
- Qwen A uses a fixed random 1,000 of the 4,000 rows: qwen_A_subset_ids.csv (pandas sample, random_state=42).
- Ollama auto-update was turned off (auto_update_enabled = 0 in %LOCALAPPDATA%\Ollama\db.sqlite) on 2026-12-03 20:39.
