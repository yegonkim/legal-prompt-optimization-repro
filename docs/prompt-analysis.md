# What did joint GEPA teach the four actors?

**Phi-4 Mini learned distinct ways to examine the same legal claim. On PARCEL, asking actors to seek different verdicts produced more disagreement and more cases with a correct candidate. The judge often failed to pick it.** On a second split with unseen opinions, the coordinated prompts divided up the evidence differently and lost their advantage in candidate coverage.

This report examines the selected programs from four joint searches on eight Phi-4 Mini tasks. The detailed behavioral analysis uses saved PARCEL TEST predictions. Each PARCEL test contains 512 claims. The two tests use different split rules and are reported separately.

## A division of labor that changed the answers

In the original claim-level split, coordinated GEPA assigned four distinct jobs. The first column below quotes the [selected actor instructions](../results/simultaneous/prompts.json) under `Phi/parcel → coordinated`. The counts show how often each actor returned each label on the same 512 claims.

| Actor instruction excerpt | Supported | Refuted | Not Found |
|---|---:|---:|---:|
| “identifying explicit support” | **298** | 196 | 18 |
| “identifying explicit refutation” | 106 | **395** | 11 |
| “determining if the claim is 'Not Found.'” | 163 | 73 | **276** |
| “acting as a skeptic” | 178 | 133 | **201** |

The refutation specialist returned Not Found only 11 times. The missing-evidence specialist did so 276 times. The skeptic also looked for procedural reasons to avoid treating a court's silence as a rejection.

The judge acquired a rule for resolving that disagreement. If any actor identified a point as unpreserved, not reached, or not addressed, the judge was instructed to choose Not Found regardless of the other labels. For a direct Supported versus Refuted conflict, it was told to prefer the strongest citation to the holding. A single mistaken procedural claim could therefore override three sound analyses. The saved outcomes do not isolate the effect of this rule.

The [coordinated proposer](../legal_prompt_optimization/pipeline/reflection.py) explicitly asks Gemma to give actors complementary evidence checks. Gemma chose the specific roles and arbitration rule. The actors work independently and cannot read each other's answers. Only the judge sees all four. The four simultaneous prompts instead each asked for a full three-way classification grounded in the opinion.

## Where the correct candidate was lost

| Original PARCEL TEST | Coordinated | Simultaneous |
|---|---:|---:|
| Claims with two or more distinct valid labels | 402 (78.52%) | 205 (40.04%) |
| At least one correct actor | 452 (88.28%) | 422 (82.42%) |
| Judge missed a correct candidate | 136 | 64 |
| Judge correct when all actors missed | 1 | 5 |
| Correct judge answers | 317 | 363 |
| Judge corrected a wrong vote | 54 | 29 |
| Judge overturned a correct vote | 53 | 31 |
| Vote macro F1 | 54.63% | 63.55% |
| Judge macro F1 | 53.07% | 63.44% |

Coordinated GEPA put a correct answer in front of the judge on 30 more claims, yet finished with 46 fewer correct judgments. Its judge missed **30.1%** of available correct answers (136/452), compared with **15.2%** for simultaneous GEPA (64/422). That is evidence of a selection problem in this run. It does not establish that specialization caused it.

The coordinated judge sometimes used dissent productively. It got 36 claims right when exactly one of the four actors was correct. Across all claims it gained only one correct answer over voting. Accuracy counts every claim equally, while macro F1 weights each label equally, so that small accuracy gain can coexist with lower macro F1.

The [voting rule](../legal_prompt_optimization/pipeline/engine.py) takes the most frequent valid label and breaks ties by first occurrence. There were 112 tied votes for coordinated and 43 for simultaneous. Actor order therefore matters when interpreting the voting baseline. Candidate coverage uses the gold label and is only a diagnostic for a selector restricted to the supplied answers.

## Did the pattern survive unseen opinions?

We trained fresh programs with 14 opinions reserved for TEST and no shared opinions between FIT, SELECT, DEV and TEST. The [new coordinated winner](../results/disjoint/prompts.json) assigned the holding, procedural history, omissions, and wording or scope to separate actors. These are different evidence checks. All four actors chose Supported most often, and the omission specialist chose Not Found only 31 times.

| Opinion-disjoint PARCEL TEST | Disagreement | Any actor correct | Vote macro F1 | Judge macro F1 |
|---|---:|---:|---:|---:|
| Coordinated | 268 | 387 | 50.28% | 52.36% |
| Simultaneous, seed 42 | 221 | 420 | 61.57% | 62.36% |
| Simultaneous, seed 43 | 189 | 416 | 62.38% | 59.61% |
| Simultaneous, seed 44 | 221 | 434 | 65.75% | 67.02% |
| Sequential, shared actor instruction | 211 | 421 | 65.65% | 63.47% |

Here the coordinated judge corrected 44 wrong votes and overturned 24 correct ones. Its actors still disagreed more often than the simultaneous actors, but they supplied a correct answer less often. Even a shared instruction produced disagreements on 211 claims through sampling alone.

Across three search seeds the simultaneous judge averaged **63.00%**. The [paired analysis](../results/disjoint/metrics.json) for seed 42 found a 10.00-point advantage over coordinated (exact p = 0.0034), a 3.66-point advantage over round-robin (p = 0.177), and a 0.80-point advantage over its own vote (p = 0.643). The tests swap predictions by opinion over all 16,384 assignments. These exploratory p-values are unadjusted. Different test claims and different learned prompts prevent attributing the change between splits to opinion overlap alone.

## How often did five editable prompts become distinct roles?

Each search starts with four copies of the same actor instruction and one judge. Round-robin revises one component per turn. System-aware adds context about that component's role. Simultaneous makes five separate proposals and evaluates them together. Coordinated proposes a complete program in one call. GEPA chooses the program on SELECT using the judge's score. There is no explicit reward for disagreement.

The table gives **TEST judge score / number of distinct actor instruction strings**. The count excludes the judge and measures exact text, not semantic diversity. PARCEL uses macro F1, ECtHR-NPD uses euro MAE (lower is better), and the remaining tasks use accuracy. These are the original joint comparisons.

| Phi-4 Mini task | Round-robin | System-aware | Simultaneous | Coordinated |
|---|---:|---:|---:|---:|
| BarExamQA | 37.29% / 4 | 38.14% / 1 | 38.14% / 1 | 36.02% / 4 |
| CaseHOLD | 58.01% / 2 | 58.98% / 1 | 58.98% / 1 | 58.98% / 1 |
| ECtHR-NPD | €12,218.67 / 3 | €10,362.73 / 3 | €9,081.66 / 4 | €9,729.83 / 4 |
| LAR-ECHR | 47.67% / 1 | 47.67% / 1 | 47.67% / 1 | 45.83% / 4 |
| LEDGAR | 55.08% / 3 | 51.71% / 2 | 51.56% / 1 | 51.56% / 1 |
| LEXam | 22.22% / 2 | 21.83% / 2 | 24.95% / 4 | 25.29% / 4 |
| PARCEL | 50.48% / 1 | 48.67% / 1 | 63.44% / 4 | 53.07% / 4 |
| SARA | 59.50% / 3 | 65.50% / 3 | 63.00% / 4 | 64.00% / 4 |

Coordinated search selected four different actor instructions on six of eight tasks. Simultaneous did so on four. In CaseHOLD and LEDGAR both methods retained the initial program. A tie between those methods on these datasets is therefore uninformative about specialization.

Three other coordinated programs illustrate what the roles can and cannot do.

- **BarExamQA.** Different actors checked the governing rule, threshold requirements, application of law to facts, and errors in the answer options. The judge scored 36.02%, below the 38.14% from identical simultaneous actor instructions.
- **ECtHR-NPD.** The actors looked for the legal basis, classified monetary figures, assessed severity and duration, and screened out pecuniary losses. The simultaneous program had lower error by €648.17.
- **LEXam.** The actors checked each statement, jurisdiction, logical negation, and mapping to answer options. The last actor was asked to use truth values established by the others, even though it could not see them. Future proposals should reserve such instructions for the judge.

## What to test next

Freeze one bank of candidate responses and compare voting, the existing judge, and a judge trained on FIT disagreements. Select on the full SELECT split and evaluate on held-out opinions. Report how many wrong votes the judge fixes and how many correct votes it overturns. Separately compare full-task prompts against evidence specialists with the same judge. This would help distinguish the value of complementary evidence from a tendency to favor one label.

## Evidence and reproduction

- [Round-robin and system-aware prompts](../results/joint-reflection/prompts.json) and [metrics](../results/joint-reflection/metrics.json).
- [Simultaneous and coordinated prompts](../results/simultaneous/prompts.json) and [metrics](../results/simultaneous/metrics.json).
- [Candidate coverage and disagreement](../results/followups/metrics.json) under `previous_oracle`, calculated by [oracle_analysis.py](../scripts/oracle_analysis.py).
- [Held-out opinion results](../results/disjoint/metrics.json) and [split preparation](datasets.md#parcel-with-held-out-opinions).

For actor label frequencies, ties and vote reversals, align `optimized-bank.json` and `judge-predictions.json` by record ID under each program's `test/` directory. The private archives contain these files under `runs/phi-aware/parcel/` and `runs/disjoint/phi/parcel/`. Compare the vote and the judge separately against the same gold answer. Invalid outputs cannot be correct. Disagreement counts claims with at least two different valid actor labels. The original simultaneous run is named `all`, and the held-out simultaneous runs are `cold42`, `cold43` and `cold44`.
