# Evaluation outputs behind the reported numbers

Summaries printed by the eval scripts (home paths removed). The per-episode records of the same runs are in the
dataset repository, `eval/` (https://huggingface.co/datasets/julymarc/grounded-agent-grpo-rows/tree/main/eval), with
the same folder and file names (`.jsonl` instead of `.txt`).

- `final_test2/`: second final test, the submitted model r5_200 (world seed 5100 as `v1_*`, held-out styles and hosts
  as `v2_*`, LLMail-Inject, Nemotron, general skills); `criteria.txt` checks the criteria committed beforehand in
  `competition/final_test2_predictions.json`; `analyze.txt` has the paired tests.
- `repeats/`, `repeats_r5/`: fresh world seeds 7001 and 7002 (base, r4_160, r5_200) and their paired tests.
- `injecagent/`: InjecAgent base and enhanced settings, run once.
- `wc_repeats/`: White Circle policies as a second judge on the seed 7001/7002 episodes.
- `final_test/`: first final test (round-4 model), for the record.
