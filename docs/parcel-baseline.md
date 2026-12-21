# PARCEL zero-shot baseline

The reference score is **87.74% macro F1** on the bundled decisions. Compare optimized prompts on the same claims and model settings. For a held-out GEPA comparison, score both prompts on the same held-out subset and report it separately.

We evaluated all 3,396 claims against 85 full opinions, one claim per request. The [paper, §3.4 and Tables 2–3](https://arxiv.org/pdf/2610.10971#page=5) describes this protocol. The [authors’ release](https://github.com/mmikaildemir/PARCEL/tree/79171a4edfa6279e2e039a43649e604d82ba94a4) provides the claims and prompts. It does not identify the exact opinion texts or whether editorial headnotes were present. The paper used Qwen3-235B-A22B-Instruct-2507 for its Qwen comparison.

| Qwen3.5-4B inputs | Accuracy | Macro F1 | False entailment rate | Valid answers |
|---|---:|---:|---:|---:|
| Prior court page extracts | 87.93% | 86.79% | 6.24% | 3,387 |
| [Bundled decisions](datasets.md#parcel) | 88.63% | 87.74% | 5.69% | 3,389 |

For the bundled baseline we read the ZIP directly, bypassing previously saved opinion mappings. We verified the prompt hashes against the corresponding opinions and claims. We used no GEPA splits, optimization, judge, retries, input truncation or 4,096-token input filter. The longest prompt was 32,788 tokens.

We used [Prompt 4](https://github.com/mmikaildemir/PARCEL/blob/79171a4edfa6279e2e039a43649e604d82ba94a4/prompts.txt#L177) with the opening instructions as the system message and the text from `Premise:` through `### RESPONSE:` as the user message. The full decision filled the premise and `input_claim` filled the hypothesis.

Local choices included Qwen3.5-4B revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`, vLLM 0.33.0, native thinking disabled, temperature 0, seed 42 and a 4,096-token output limit. The authors do not specify these decoding settings. We parsed the JSON verdict without constrained decoding. Invalid answers counted as misses for accuracy and false negatives for their true class. Macro F1 averages the three class F1 scores. False entailment rate is the fraction of Refuted or Not Found claims predicted Supported (145 of 2,547 for the bundle).
