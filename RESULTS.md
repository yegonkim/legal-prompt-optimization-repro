# Experiment results

See the [Phi-4 Mini prompt analysis](docs/prompt-analysis.md) for actor roles, disagreement, and cases where the judge changed the outcome.

## PARCEL with held-out opinions

We trained fresh programs on a [shared opinion-disjoint split](docs/datasets.md#parcel-with-held-out-opinions). FIT, SELECT, DEV and TEST contain 5, 3, 14 and 14 different opinions respectively. All figures below are macro F1 on 512 TEST claims. The [metrics](results/disjoint/metrics.json) include DEV, invalid counts, SELECT scores and uncertainty estimates. The [selected prompts](results/disjoint/prompts.json) include each starting program.

| Method | Phi vote | Phi judge | Qwen 4B vote | Qwen 4B judge |
|---|---:|---:|---:|---:|
| Sequential | 65.65% | 63.47% | 88.78% | 88.44% |
| Round-robin | 59.76% | 58.70% | 88.47% | 87.35% |
| System-aware round-robin | 49.59% | 53.49% | 86.36% | 83.82% |
| Coordinated | 50.28% | 52.36% | 86.36% | 83.82% |
| Simultaneous with actor feedback | 64.18% | 62.12% | 86.36% | 83.82% |
| Simultaneous seed 42 | 61.57% | 62.36% | 86.36% | 83.82% |
| Simultaneous seed 43 | 62.38% | 59.61% | 86.36% | 83.82% |
| Simultaneous seed 44 | 65.75% | 67.02% | 86.36% | 83.82% |

The initial single answer scored 47.25% for Phi and 80.19% for Qwen. Initial four-answer votes scored 46.23% and 86.36%. Six Qwen searches retained the initial program, explaining their identical scores. All Phi judges returned valid answers. Qwen had eight invalid judgments for round-robin and five for each other run. Invalid labels count as misses.

The Phi simultaneous judge averaged **63.00%** over seeds 42–44. On seed 42 it exceeded coordinated by 10.00 points (95% CI +5.31 to +14.39, p = 0.0034) and round-robin by 3.66 points (−0.73 to +8.34, p = 0.177). The difference from its own vote was +0.80 points (p = 0.643). The evidence that simultaneous optimization improves on round-robin is weaker here than in the earlier claim split.

We resampled whole opinions for 100,000 paired bootstrap draws and enumerated all 16,384 within-opinion program swaps for two-sided permutation tests. The p-values are unadjusted. There are only 14 independent opinion groups in TEST. Previous experiments had access to overlapping opinions, but these runs started with fresh caches and no earlier optimized prompts. The change from the earlier split also changes claim composition and search trajectories.

To reproduce, prepare the [data](docs/datasets.md#parcel-with-held-out-opinions) and use the [follow-up environment](docs/followups.md). Run the Phi pair on GPU 0 and the Qwen pair on GPU 1 with the default ports. The recorded runs used eight concurrent Gemma sequences per GPU. Scheduling can affect outputs. The search budget was 24 response and 16 judge proposals for sequential, 24 for round-robin and coordinated, and 25 for simultaneous. Each actor used temperature 0.7. Search seeds vary only in the three simultaneous runs. Evaluation draws use seed 42 throughout.

```bash
export PYTHONPATH=.
for model in phi qwen; do
  for arm in cold42 generic aware coordinated sequential feedback cold43 cold44; do
    python scripts/run_followups.py "$model" parcel "$arm" --data runs/disjoint --out runs/disjoint
  done
done
python scripts/export_disjoint.py
```

## Follow-up experiments

The [reproduction guide](docs/followups.md) describes the protocols. The [metrics](results/followups/metrics.json) and [selected prompts](results/followups/prompts.json) cover 43 searches. The metrics include DEV, TEST, valid counts, the previous 62-program oracle analysis, actor counts, tokens and latency. Qwen uses 9B for ECtHR and 4B for PARCEL. All Qwen runs here disable native thinking.

### Phi-4 Mini on PARCEL

On 512 TEST claims, the original simultaneous judge (63.44% macro F1) gained **12.97 points** over round-robin (50.48%, 95% CI +8.57 to +17.35) and **10.37 points** over coordinated (53.07%, +5.36 to +15.40). Two-sided paired permutation p-values were 0.00002 and 0.00026. Each draw swapped predictions for whole opinions, grouping by 36 citations. The intervals use paired opinion bootstrap resampling. Both use 100,000 draws and seed 42. These are exploratory, unadjusted comparisons of fixed programs. Opinion overlap across splits limits claims about unseen opinions.

Voting on the same four optimized answers scored 63.55% (judge minus vote −0.11 points, CI −3.15 to +3.02, p = 0.95). The earlier sequential vote also cleared 60% at 61.51%. In the new simultaneous runs the judges averaged 65.85% across seeds 42–44. With seed 42 at least one actor was correct on 430 claims. The judge got 372 right, missing 58 opportunities and recovering none when all actors were wrong. These counts measure accuracy, a different metric from macro F1.

### Full ECtHR-NPD test pool

The official 2,897 cases give MAE €11,006.33 for the €3,200 training median and €11,007.78 for a fixed €3,000. The [paper](https://aclanthology.org/2026.emnlp-main.1323.pdf#page=6) reports €10,782 for static CoT with 9B. Our original prompt did not reproduce it. The largest 9B error alone was €2 million. The following MAEs use valid answers, with 2,895 valid for original 4B and 2,897 for every other run.

| Prompt | 9B | 4B |
|---|---|---|
| Original static CoT | €12,112.82 | €11,765.61 |
| Gravity | €11,242.09 | €11,283.93 |
| Guided | €15,420.89 | — |
| Restrained | €10,784.14 | €10,724.08 |

Restrained is a custom prompt chosen after seeing test results. Its 9B minus 4B difference was €60.06 (paired bootstrap 95% CI −€50.42 to +€170.89). The [full comparison](results/followups/npd/metrics.json) includes every validation check and the prompt changes. Repeated test use makes these results exploratory.

### 9B reruns on the previous Qwen subset

Each row uses the same 512 TEST cases selected with the 4B tokenizer. The original 4B experiments used different award guidance. These comparisons isolate search methods within 9B. All use the restrained prompt as the starting actor. The first two columns after temperature report the initial answers. The remaining columns report the final judge. All 15 judges returned 512 valid awards.

| T | First | Median | Sequential | Round-robin | Aware | All | Coordinated |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | €9,566.25 | €9,548.28 | €9,647.11 | €9,541.45 | €10,059.22 | €9,863.52 | €10,104.73 |
| 0.1 | €9,562.93 | €9,480.36 | €9,954.14 | €10,395.35 | €9,399.45 | €9,730.70 | €10,162.54 |
| 0.7 | €9,610.98 | €9,566.59 | €9,623.96 | €9,597.60 | €9,575.62 | €9,428.75 | €9,368.30 |

### New judge comparisons at actor temperature 0.7

Each column uses a separate set of 512 claims or cases. Within each dataset the same model reuses its cohort. Phi and Qwen have different token-filtered subsets. PARCEL reports macro F1, counting invalid answers as misses. ECtHR reports MAE over valid awards. The 9B seed-44 judge returned 511 valid answers. The remaining ECtHR judges below returned 512.

| Search | Phi PARCEL | Phi ECtHR | 4B PARCEL | 9B ECtHR |
| --- | --- | --- | --- | --- |
| Sequential | 60.63% | €8,986.95 | 89.26% | €9,694.67 |
| Sequential then simultaneous | 60.63% | €8,986.95 | 89.26% | €9,694.67 |
| Simultaneous seed 42 | 64.16% | €9,070.86 | 82.40% | €9,541.64 |
| Simultaneous seed 43 | 66.30% | €10,993.89 | 82.40% | €9,587.34 |
| Simultaneous seed 44 | 67.09% | €16,436.44 | 86.31% | €9,663.05 |
| Actor feedback | 66.29% | €10,726.81 | 82.40% | €9,587.25 |
| 13 rounds | 60.59% | €9,690.07 | 83.01% | €9,594.86 |

Warm starts retained the sequential winner in all four comparisons. Increasing to 13 rounds did not reliably help. These are separate runs. Batching and shared caches can change the early scores, especially on ECtHR. The 13-round runs need not replay the first five rounds exactly. The new runs seed the proposer, so their scores can differ from the historical runs.

### Actor count with a fixed judge

Each size uses the first N draws from the initial actor and the same count-neutral judge. These are TEST judge scores. The latency columns in the linked metrics are medians in seconds on 16 DEV cases.

| Actors | Phi PARCEL | Phi ECtHR | 4B PARCEL | 9B ECtHR |
| --- | --- | --- | --- | --- |
| 1 | 48.94% | €145,532.92 | 82.86% | €9,583.05 |
| 2 | 49.36% | €33,007.27 | 83.19% | €9,544.96 |
| 4 | 50.39% | €10,742.73 | 83.22% | €9,520.25 |
| 8 | 51.73% | €11,060.51 | 84.60% | €9,547.11 |

## Selected prompts

The files below store the selected instructions verbatim, including any components that retained their initial wording. Joint files use the same model, dataset and temperature keys as their metrics. Each `program` contains the final instructions. The `changed` list identifies the components that differ from the starting program. The runners add fixed formatting and case data at inference time.

| Experiment | Prompt files |
|---|---|
| Phi-4 Mini sequential | [Eight datasets](results/sequential/catalog.json), each with a `prompts.json` under [results/sequential](results/sequential). Starting instructions are in the [YAML profiles](configs/experiments). |
| Qwen3.5-4B paper baselines | [System instructions, user templates, schema, sources and initial GEPA judge](results/qwen3.5-4b/prompts.json) |
| Qwen3.5-4B sequential | [Six selected programs](results/qwen3.5-4b/gepa/prompts.json) |
| Generic and system-aware round-robin joint | [28 selected programs](results/joint-reflection/prompts.json) |
| Simultaneous and coordinated joint | [28 selected programs](results/simultaneous/prompts.json) |

## Simultaneous joint GEPA

Each comparison starts from four copies of the original response instruction and the initial judge. GEPA uses FIT for feedback and selects the program on SELECT. The table reports the final judge on DEV and TEST. ECtHR-NPD uses MAE in euros (lower is better), PARCEL uses macro F1, and the other tasks use accuracy.

| Method | Gemma revisions | Programs proposed |
|---|---|---:|
| Round-robin | 24 calls, one component each, using the previous generic joint runs | 24 |
| All | Five separate calls per round using GEPA's generic instructions, with all revisions evaluated together | 5 |
| Coordinated | One call per round using the whole program, feedback and a five-field JSON schema | 24 |

The budget counts reflection calls, including requests that can be satisfied by a matching cache entry. All uses 25 calls and coordinated uses 24. A coordinated call can produce five revisions. The methods differ in proposal content, search depth, token cost and student evaluations. The counts below are descriptive results from one search per setting. Temperatures share the same cases.

| Model | Dataset | Actor temp | Round-robin DEV | All DEV | Coordinated DEV | Round-robin TEST | All TEST | Coordinated TEST |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Phi | BarExamQA | 0.7 | 52.24% | 49.19% | 52.24% | 37.29% | 38.14% | 36.02% |
| Phi | CaseHOLD | 0.7 | 62.30% | 61.76% | 61.76% | 58.01% | 58.98% | 58.98% |
| Phi | ECtHR-NPD | 0.7 | €19,701.62 | €12,163.53 | €10,918.17 | €12,218.67 | €9,081.66 | €9,729.83 |
| Phi | LAR-ECHR | 0.7 | 45.15% | 45.15% | 47.96% | 47.67% | 47.67% | 45.83% |
| Phi | LEDGAR | 0.7 | 56.88% | 54.10% | 54.10% | 55.08% | 51.56% | 51.56% |
| Phi | LEXam | 0.7 | 22.31% | 23.19% | 24.85% | 22.22% | 24.95% | 25.29% |
| Phi | PARCEL | 0.7 | 51.30% | 65.52% | 48.52% | 50.48% | 63.44% | 53.07% |
| Phi | SARA | 0.7 | 67.50% | 62.50% | 68.50% | 59.50% | 63.00% | 64.00% |
| Qwen | ECtHR-NPD | 0 | €8,632.40 | €8,627.21 | €8,362.38 | €9,772.70 | €10,369.38 | €9,973.48 |
| Qwen | ECtHR-NPD | 0.1 | €8,066.03 | €8,197.73 | €9,610.14 | €10,485.20 | €10,089.69 | €9,709.41 |
| Qwen | ECtHR-NPD | 0.7 | €7,934.06 | €7,879.45 | €15,479.05 | €10,580.70 | €9,224.55 | €9,669.02 |
| Qwen | PARCEL | 0 | 92.08% | 91.95% | 89.86% | 91.96% | 91.33% | 88.49% |
| Qwen | PARCEL | 0.1 | 90.58% | 92.24% | 92.24% | 91.14% | 90.84% | 90.84% |
| Qwen | PARCEL | 0.7 | 87.14% | 84.60% | 85.08% | 87.32% | 82.85% | 83.14% |

Against generic round-robin, All won 8 TEST comparisons, lost 5 and tied 1. Coordinated won 7 and lost 7. Each method won 6 DEV comparisons, lost 7 and tied 1. All retained the complete starting program in 6 settings and coordinated retained it in 4. The BarExamQA and CaseHOLD TEST gains for All came from retaining the starting program.

Both methods improved Phi on ECtHR-NPD and LEXam across DEV and TEST. All improved Phi on PARCEL by 12.97 percentage points on TEST. Neither method improved Qwen on PARCEL on TEST. All ECtHR-NPD TEST judge predictions were valid. The [metrics](results/simultaneous/metrics.json) include baseline scores, coverage, selection scores and prompt changes.

### Reproduce the comparison

Follow the [Phi joint setup](#joint-gepa-proposal-comparison) or [Qwen guide](docs/qwen-gepa.md). Use the corresponding launcher and prepared JSONL inputs. Run each flag separately. The examples use GPU 0. For a second pair, pass `--gpu 1` to the matching experiment. Phi outputs are under `<dataset>/all` and `<dataset>/coordinated`. Qwen uses `joint-all` and `joint-coordinated`.

```bash
# Phi-4 Mini with STUDENT=phi
for name in ledgar casehold lar_echr sara_entailment barexamqa_closed_book lexam parcel ecthr_npd; do
  python scripts/run_phi_joint.py "$name" --simultaneous
  python scripts/run_phi_joint.py "$name" --coordinated
done

# Qwen3.5-4B with the Qwen launcher
for name in parcel ecthr_npd; do
  for temp in 0 0.1 0.7; do
    for method in --simultaneous --coordinated; do
      for stage in optimize dev test; do
        python scripts/run_paper_gepa.py "$name" "$stage" --mode joint --temperature "$temp" "$method"
      done
    done
  done
done
```

Both new methods used one GPU per student and proposer pair. Qwen's earlier generic controls used separate GPUs. Identical student requests can reuse cached responses. Batching can affect generation. The initial Qwen All runs were discarded after detecting duplicate proposer cache entries. Each revision now has its own cache slot. A truncated Gemma response interrupted the coordinated Qwen PARCEL 0.7 comparison. The reported replacement search completed all 24 proposals. No incomplete search contributes to the table.

## Qwen3.5-4B paper baselines

| Dataset | Evaluation set | Prompt | Primary score | Valid responses |
|---|---|---|---:|---:|
| [PARCEL](docs/parcel-baseline.md) | All 3,396 claims, 85 bundled opinions | Zero-shot | 87.74% macro F1 | 3,389 / 3,396 |
| [ECtHR-NPD](https://github.com/YanyiPU/ECtHR-NPD/tree/d872781c28e10ab16a0d2c377e2eae63aee22d2f/prompts/cot) | Official test split | Static chain of thought | €11,765.61 MAE | 2,895 / 2,897 |

Each example received one response with native thinking disabled, temperature 0, seed 42 and a 4,096-token output limit. Neither run used retrieval, retries or GEPA. See the [download guide](docs/datasets.md#download-the-paper-baseline-inputs) and [machine-readable metrics](results/qwen3.5-4b/metrics.json).

PARCEL accuracy was **88.63%** and the false entailment rate was **5.69%**. Seven invalid JSON responses counted as misses, including false negatives for their true classes. ECtHR-NPD used the authors’ static prompt and JSON schema with locally formatted metadata and judgment facts. Two outputs reached the token limit without an award and were excluded from MAE.

These scores use different evaluation sets and generation settings from the sampled Phi-4 Mini runs below. To measure a prompt improvement, evaluate both prompts on the same held-out examples with the same model and decoding settings.

## Qwen3.5-4B sequential and joint GEPA

The first table uses temperature 0. Each row covers 512 examples. PARCEL reports macro F1 (higher is better). ECtHR-NPD reports MAE in euros (lower is better). The first two score columns use the paper prompt. The next two use the selected response prompt or prompts. The last column uses the selected judge on four answers.

| Dataset | Split | Search | Paper ×1 | Paper vote/median | Selected ×1 | Selected vote/median | Judge |
|---|---|---|---:|---:|---:|---:|---:|
| PARCEL | DEV | Sequential | 90.85% | 90.99% | 87.72% | 87.54% | 91.75% |
| PARCEL | DEV | Joint | 90.85% | 90.99% | 90.85% | 91.78% | 92.08% |
| PARCEL | TEST | Sequential | 91.55% | 91.55% | 88.62% | 88.52% | 93.78% |
| PARCEL | TEST | Joint | 91.55% | 91.55% | 91.55% | 91.36% | 91.96% |
| ECtHR-NPD | DEV | Sequential | 8,575.66 | 7,639.87 | 10,704.67 | 12,633.09 | 10,933.57 |
| ECtHR-NPD | DEV | Joint | 8,575.66 | 7,639.87 | 8,575.66 | 7,639.87 | 8,632.40 |
| ECtHR-NPD | TEST | Sequential | 10,167.03 | 9,910.63 | 11,172.54 | 11,237.78 | 11,826.65 |
| ECtHR-NPD | TEST | Joint | 10,167.03 | 9,910.63 | 10,167.03 | 9,910.63 | 9,772.70 |

PARCEL sequential search improved TEST results only with the judge. Joint search changed the second response prompt and judge, retaining the paper prompt in the first slot. Both runs used the same baseline answers. Some opinions span multiple splits. The joint judge returned 509 valid DEV answers and 511 valid TEST answers. Invalid classifications count as errors.

ECtHR-NPD sequential search changed the response instruction and kept the original judge. The response search used 22 proposals before reaching the solver budget threshold. Joint search retained the complete starting program. Its TEST result reflects judging four original answers, with no learned prompt change. Sequential TEST MAE uses 511 valid first answers and 511 valid judge answers. The paper baseline and joint TEST judge each had 512 valid answers.

See the [run settings and limitations](docs/qwen-gepa.md) and [metrics, selection scores and coverage](results/qwen3.5-4b/gepa/metrics.json).

### Qwen temperature comparison

Each temperature used fresh sequential and joint searches on the same splits. Both Qwen answers and judging used the indicated temperature. The first two columns of scores are matched baselines. The final column counts valid judge responses out of 512. See the [sampled metrics](results/qwen3.5-4b/gepa/sampled/metrics.json) for coverage, prompt changes and selection scores.

| Dataset | Temp | Split | Search | Paper ×1 | Paper vote/median | Selected ×1 | Selected vote/median | Judge | Valid |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|
| PARCEL | 0.1 | DEV | Sequential | 91.03% | 91.61% | 87.06% | 87.20% | 93.78% | 512 |
| PARCEL | 0.1 | TEST | Sequential | 91.59% | 91.74% | 86.52% | 86.94% | 92.27% | 511 |
| PARCEL | 0.1 | DEV | Joint | 91.03% | 91.61% | 91.03% | 91.89% | 90.58% | 512 |
| PARCEL | 0.1 | TEST | Joint | 91.59% | 91.74% | 91.59% | 91.45% | 91.14% | 512 |
| ECtHR-NPD | 0.1 | DEV | Sequential | 8,415.76 | 7,718.05 | 9,732.17 | 8,556.28 | 8,390.88 | 511 |
| ECtHR-NPD | 0.1 | TEST | Sequential | 10,583.93 | 9,865.52 | 14,464.32 | 12,529.04 | 13,372.94 | 511 |
| ECtHR-NPD | 0.1 | DEV | Joint | 8,415.76 | 7,718.05 | 8,415.76 | 7,718.05 | 8,066.03 | 511 |
| ECtHR-NPD | 0.1 | TEST | Joint | 10,583.93 | 9,865.52 | 10,583.93 | 9,865.52 | 10,485.20 | 512 |
| PARCEL | 0.7 | DEV | Sequential | 81.93% | 86.61% | 82.91% | 86.90% | 90.18% | 506 |
| PARCEL | 0.7 | TEST | Sequential | 83.25% | 87.56% | 83.76% | 85.79% | 88.83% | 511 |
| PARCEL | 0.7 | DEV | Joint | 81.93% | 86.61% | 81.93% | 86.61% | 87.14% | 480 |
| PARCEL | 0.7 | TEST | Joint | 83.25% | 87.56% | 83.25% | 87.56% | 87.32% | 486 |
| ECtHR-NPD | 0.7 | DEV | Sequential | 399,720.00 | 7,940.56 | 11,402.82 | 9,521.56 | 10,150.08 | 512 |
| ECtHR-NPD | 0.7 | TEST | Sequential | 10,068.11 | 9,662.29 | 16,014.52 | 13,798.94 | 13,063.86 | 511 |
| ECtHR-NPD | 0.7 | DEV | Joint | 399,720.00 | 7,940.56 | 8,454.77 | 7,845.24 | 7,934.06 | 512 |
| ECtHR-NPD | 0.7 | TEST | Joint | 10,068.11 | 9,662.29 | 10,508.24 | 9,897.35 | 10,580.70 | 512 |

PARCEL had 1 invalid first TEST response at 0.1 and 32 at 0.7. The sequential judge improved over the matched baseline at both temperatures. The highest observed TEST macro F1 was 93.78% with greedy sequential GEPA.

ECtHR-NPD had the lowest observed TEST MAE with the paper prompt and median of four at 0.7 (€9,662.29). The greedy median performed best on DEV. At 0.7, one valid first DEV response predicted €200 million for a €1,000 award. The reported €399,720 MAE includes that prediction. Joint search at 0.1 retained all original instructions. These are single runs and TEST scores did not guide prompt selection.

## Joint GEPA proposal comparison

Both variants changed one instruction per proposal and selected programs by final judge performance on SELECT. The system-aware [templates](legal_prompt_optimization/pipeline/reflection.py) identify the component, describe the four actors and judge, specify the score, and ask for complementary evidence or better adjudication. They also change the wording around generalization. This tests the combined prompt change. Each search used 24 proposals. All scores below are final judge scores.

| Student | Dataset | Actor temp | Generic DEV | Aware DEV | Generic TEST | Aware TEST |
|---|---|---:|---:|---:|---:|---:|
| Phi | BarExamQA | 0.7 | 52.24% | 49.19% | 37.29% | 38.14% |
| Phi | CaseHOLD | 0.7 | 62.30% | 61.76% | 58.01% | 58.98% |
| Phi | ECtHR-NPD | 0.7 | €19,701.62 | €14,123.36 | €12,218.67 | €10,362.73 |
| Phi | LAR-ECHR | 0.7 | 45.15% | 45.15% | 47.67% | 47.67% |
| Phi | LEDGAR | 0.7 | 56.88% | 55.91% | 55.08% | 51.71% |
| Phi | LEXam | 0.7 | 22.31% | 20.31% | 22.22% | 21.83% |
| Phi | PARCEL | 0.7 | 51.30% | 46.22% | 50.48% | 48.67% |
| Phi | SARA | 0.7 | 67.50% | 59.50% | 59.50% | 65.50% |
| Qwen | ECtHR-NPD | 0 | €8,632.40 | €8,538.07 | €9,772.70 | €10,094.96 |
| Qwen | ECtHR-NPD | 0.1 | €8,066.03 | €8,012.21 | €10,485.20 | €10,357.95 |
| Qwen | ECtHR-NPD | 0.7 | €7,934.06 | €8,810.82 | €10,580.70 | €10,114.39 |
| Qwen | PARCEL | 0 | 92.08% | 91.95% | 91.96% | 91.33% |
| Qwen | PARCEL | 0.1 | 90.58% | 91.98% | 91.14% | 91.01% |
| Qwen | PARCEL | 0.7 | 87.14% | 85.08% | 87.32% | 83.14% |

ECtHR-NPD uses MAE on valid awards (lower is better). PARCEL uses macro F1. Other datasets report accuracy. The [full metrics](results/joint-reflection/metrics.json) include coverage, matched baselines, selected components and SELECT scores.

System-aware prompts improved 4 of 14 DEV comparisons and 6 of 14 TEST comparisons. LAR-ECHR tied on both splits. Phi on ECtHR-NPD and Qwen on ECtHR-NPD at 0.1 improved on both splits. Phi on BarExamQA and CaseHOLD won on TEST by retaining the original five prompts. Each setting has one search per variant. Temperatures reuse the same cases, so the comparisons are descriptive and correlated.

**Phi-4 Mini.** Both variants ran fresh on each of the eight prepared datasets using the [experiment profiles](configs/experiments). The six accuracy tasks use per-case feedback, sampled actors, greedy judges and four groups of four draws. Their feedback already includes the current program and final correctness in both variants. ECtHR-NPD and PARCEL use cohort feedback, one group of four and a sampled judge. Each pair shares exact cached inference requests within a stage. The runner sets both context limits to 65,536, concurrency to 16 and the runtime ceiling to 48 hours. Prior sequential scores used a different protocol.

From the activated environment, run `STUDENT=phi scripts/serve_paper_gepa.sh 0` in a separate terminal. After [downloading the inputs](docs/datasets.md), run the following commands. GPU 1 uses the same launcher with argument 1 and runner option `--gpu 1`.

```bash
mkdir -p runs/phi-joint
for name in ledgar casehold lar_echr sara_entailment barexamqa_closed_book lexam parcel ecthr_npd; do
  legal-prompts prepare --dataset "$name" --out "runs/phi-joint/$name.jsonl"
  python scripts/run_phi_joint.py "$name" --gpu 0
done
```

**Qwen3.5-4B.** The generic controls are the earlier joint runs with separate GPUs. New searches used one GPU per model pair, smaller context and concurrency limits, and the same prepared splits, decoding, budget and shared evaluation cache. Hardware and batching differences may affect results. PARCEL opinions can cross splits. Follow the [Qwen guide](docs/qwen-gepa.md) and add `--system-aware` to the joint optimize, dev and test commands. Results go under `joint-aware/`. The original joint runs remain under `joint/`.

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
