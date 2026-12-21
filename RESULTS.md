# Experiment results

## Qwen3.5-4B paper baselines

| Dataset | Evaluation set | Prompt | Primary score | Valid responses |
|---|---|---|---:|---:|
| [PARCEL](docs/parcel-baseline.md) | All 3,396 claims, 85 bundled opinions | Zero-shot | 87.74% macro F1 | 3,389 / 3,396 |
| [ECtHR-NPD](https://github.com/YanyiPU/ECtHR-NPD/tree/d872781c28e10ab16a0d2c377e2eae63aee22d2f/prompts/cot) | Official test split | Static chain of thought | €11,765.61 MAE | 2,895 / 2,897 |

Each example received one response with native thinking disabled, temperature 0, seed 42 and a 4,096-token output limit. Neither run used retrieval, retries or GEPA. See the [download guide](docs/datasets.md#download-the-paper-baseline-inputs) and [machine-readable metrics](results/qwen3.5-4b/metrics.json).

PARCEL accuracy was **88.63%** and the false entailment rate was **5.69%**. Seven invalid JSON responses counted as misses, including false negatives for their true classes. ECtHR-NPD used the authors’ static prompt and JSON schema with locally formatted metadata and judgment facts. Two outputs reached the token limit without an award and were excluded from MAE.

These scores use different evaluation sets and generation settings from the sampled Phi-4 Mini runs below. To measure a prompt improvement, evaluate both prompts on the same held-out examples with the same model and decoding settings.

## Phi-4 Mini sequential experiments

Validated saved-prompt DEV/TEST readouts. Fresh GEPA optimization has not been independently reproduced. Joint optimization remains available through config.

All eight [configs](configs/experiments/suite.yaml), final prompts and metrics are indexed in the [catalog](results/sequential/catalog.json). Raw responses, checkpoints, datasets and logs are excluded.

| Dataset | Split | Metric | Baseline individual | Baseline aggregate@4 | Optimized individual | Optimized aggregate@4 | Optimized + judge |
|---|---|---|---:|---:|---:|---:|---:|
| [ledgar](results/sequential/ledgar/prompts.json) | DEV | accuracy | 50.96% | 53.47% | 58.26% | 60.55% | 60.69% |
| [ledgar](results/sequential/ledgar/prompts.json) | TEST | accuracy | 46.61% | 47.95% | 56.77% | 59.13% | 60.79% |
| [casehold](results/sequential/casehold/prompts.json) | DEV | accuracy | 60.22% | 60.64% | 62.25% | 63.24% | 63.68% |
| [casehold](results/sequential/casehold/prompts.json) | TEST | accuracy | 56.79% | 57.42% | 57.20% | 58.25% | 58.50% |
| [lar_echr](results/sequential/lar_echr/prompts.json) | DEV | accuracy | 43.69% | 45.92% | 43.69% | 45.92% | 43.37% |
| [lar_echr](results/sequential/lar_echr/prompts.json) | TEST | accuracy | 46.04% | 48.17% | 46.04% | 48.17% | 49.67% |
| [sara_entailment](results/sequential/sara_entailment/prompts.json) | DEV | accuracy | 66.62% | 68.50% | 66.00% | 67.00% | 66.00% |
| [sara_entailment](results/sequential/sara_entailment/prompts.json) | TEST | accuracy | 64.88% | 66.00% | 66.25% | 72.00% | 66.00% |
| [barexamqa_closed_book](results/sequential/barexamqa_closed_book/prompts.json) | DEV | accuracy | 49.34% | 50.41% | 49.34% | 50.41% | 46.34% |
| [barexamqa_closed_book](results/sequential/barexamqa_closed_book/prompts.json) | TEST | accuracy | 35.49% | 37.71% | 35.49% | 37.71% | 38.56% |
| [lexam](results/sequential/lexam/prompts.json) | DEV | accuracy | 21.20% | 22.56% | 25.45% | 27.64% | 25.39% |
| [lexam](results/sequential/lexam/prompts.json) | TEST | accuracy | 22.34% | 23.39% | 24.55% | 26.66% | 24.90% |
| [ecthr_npd](results/sequential/ecthr_npd/prompts.json) | DEV | mae | 27810.1 | 14681.9 | 11230.5 | 12223.1 | 13519.5 |
| [ecthr_npd](results/sequential/ecthr_npd/prompts.json) | TEST | mae | 41730.1 | 24452.8 | 8215.83 | 7855.44 | 7946.05 |
| [parcel](results/sequential/parcel/prompts.json) | DEV | macro_f1 | 50.69% | 52.84% | 59.48% | 58.77% | 57.48% |
| [parcel](results/sequential/parcel/prompts.json) | TEST | macro_f1 | 50.30% | 50.36% | 59.18% | 61.51% | 56.62% |

## Interpretation and protocol differences

The six original datasets use mean individual accuracy over 16 sampled responses per question; aggregate/judge scores average four groups of four. NPD/PARCEL use draw 0 as pass@1 and one group of four. Metrics and aggregation denominators are not interchangeable.

The reported LEDGAR recipe uses per-case accuracy, response reflection batch3/seed42, judge batch16/seed43, compact JSON grammar, and greedy 512-token judges. CaseHOLD, LAR-ECHR, SARA and LEXam use judge reflection batch4 to fit the proposer context. NPD/PARCEL used the adapted cohort recipe, MAE/macro-F1, sampled 1024-token responses and judges, and sampled 128-token answer forcing on length failures. See each YAML for complete settings.

Numeric MAE is computed on valid predictions only and must be interpreted alongside coverage. All parseable finite values, including extreme numbers, remain in the metric. Failures are never converted to arbitrary numbers. Exact [failure/coverage counts](results/sequential/final-DEV-TEST-table.csv) and [forcing attempts/recoveries](results/sequential/final-forcing-counts.csv) are published; reported failure counts unavailable in summary sources are not inferred as zero.

## Exposure and reproduction limits

- LEDGAR judge cap512 was chosen using a TEST comparison against cap1024; results are exploratory.
- CaseHOLD DEV excludes two FIT-overlapping cases (510 cases).
- LAR-ECHR has 58/98 DEV questions overlapping FIT/SELECT; BarExamQA has 20/123.
- SARA and LEXam retain reported DEV/TEST halves derived from source TEST.
- NPD had earlier optimization exposure to official TEST through reshuffled partitions.
- PARCEL TEST contains 25 earlier FIT, 8 SELECT, 70 DEV and 81 TEST cases. All 34 opinions overlap DEV/TEST.
- Endpoint behavior, inference kernels and fresh optimization may change outcomes. A new run generates its own response banks; reported scores do not certify new predictions.

## Run or evaluate

See [README](README.md) for the suite command. `--saved-prompts` imports the final instructions and evaluates them without running GEPA. Imports are labeled as saved, bind to verified cohort inputs, and never claim a new optimization. TEST readouts use frozen prompts and never select configurations.

The runnable configs use vLLM 0.33.0 and `structured_outputs`. Saved prompts can be evaluated with the current configs, but identical numerical scores are not established.
