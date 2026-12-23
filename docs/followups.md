# Reproducing the follow-up experiments

Use the [GPU environment](../README.md#install) and [dataset downloads](datasets.md#download-the-paper-baseline-inputs). Run commands from the repository root with the environment activated and `export PYTHONPATH=.`. The private caches and case files stay outside Git.

## Full ECtHR-NPD check

Use this vLLM server for the full pool and the 9B cohort experiments. The maximum context includes room for the longest facts and 4,096 output tokens. The server fits on a 48 GiB GPU.

```bash
CUDA_VISIBLE_DEVICES=0 VLLM_USE_FLASHINFER_SAMPLER=0 vllm serve Qwen/Qwen3.5-9B \
  --revision c202236235762e1c871ad0ccb60c8ee5ba337b9a --host 127.0.0.1 --port 8190 \
  --dtype bfloat16 --language-model-only --max-model-len 131072 --max-num-seqs 64 \
  --gpu-memory-utilization 0.89 --generation-config vllm \
  --structured-outputs-config '{"backend":"xgrammar"}' \
  --default-chat-template-kwargs '{"enable_thinking":false}'
```

In a second terminal run the following commands.

```bash
python scripts/npd_full.py
for variant in original conservative gravity guided restrained; do
  python scripts/npd_full.py --validation --variant "$variant" --out "runs/9b/val-$variant"
done
for variant in gravity guided restrained; do
  python scripts/npd_full.py --variant "$variant" --out "runs/9b/full-$variant"
done
```

To run the 4B checks, replace the served model with `Qwen/Qwen3.5-4B` and revision with `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`. Repeat the last loop for gravity and restrained with `--model Qwen/Qwen3.5-4B --out "runs/9b/4b-$variant"`. In the recorded gravity check part of the 4B batch used the smaller server from the PARCEL run. Two long inputs were deferred to the long-context server. No inputs were clipped. Use a separate directory for each variant. A matching plan resumes cached responses. Use `--score-only` to verify them.

The original prompt follows the released static CoT template with our serialization of metadata and facts. All variants retain the schema, temperature 0, seed 42 and disabled native thinking. Gravity adds severity bands. Guided replaces the user template with rough training-derived guidance. Restrained keeps the original template and adds conservative case-level guidance in the system instruction. See the [exact additions, plans, valid counts and paired comparisons](../results/followups/npd/metrics.json). Only original is a paper-style replication attempt. We tried gravity after comparing three prompts on 384 validation rows sampled with seed 42. After seeing that full-test score we also tried guided and restrained on validation and test. These are exploratory comparisons with repeated test exposure. The bootstrap intervals do not account for that selection.

## Cohort experiments

Keep the [original Qwen inputs](qwen-gepa.md#inputs), including the 4B tokenizer filter for 9B. Phi uses its own prepared files in `runs/phi-aware`. Each source contains 128 FIT, 64 SELECT, 512 DEV and 512 TEST rows. For Phi run `mkdir -p runs/phi-aware` and `for name in parcel ecthr_npd; do legal-prompts prepare --dataset "$name" --out "runs/phi-aware/$name.jsonl"; done`. A run verifies its input file hash on resume.

Start the 9B server above and run `scripts/serve_paper_gepa.sh 1` on GPU 1 for 4B and the shared Gemma proposer. For Phi replace the latter pair with `STUDENT=phi scripts/serve_paper_gepa.sh 1` and export `PHI_PORT=8100` in the experiment terminal. The recorded Phi phase allowed eight concurrent Gemma sequences. The endpoints are 8190 for 9B and 8101 for Gemma. Restart between phases when no proposal calls are active. Batching and scheduling can change outputs even for greedy decoding.

```bash
for t in 0 0.1 0.7; do
  for method in sequential generic aware all coordinated; do
    python scripts/run_followups.py qwen9 ecthr_npd "$method" --historical "$t" --variant restrained
  done
done

study() {
  for arm in sequential warm cold42 large feedback cold43 cold44; do
    python scripts/run_followups.py "$1" "$2" "$arm" --variant "$3"
  done
  python scripts/actor_counts.py "$1" "$2" --variant "$3"
  python scripts/actor_counts.py "$1" "$2" --variant "$3" --latency
}
study qwen9 ecthr_npd restrained
study qwen parcel original
# Switch the GPU 1 pair to Phi before these calls.
export PHI_PORT=8100
study phi parcel original
study phi ecthr_npd original
```

The historical methods use the previous proposal budgets and unseeded proposer requests. All uses five separate revisions per round, coordinated one structured proposal for all five components. Each historical temperature has its own cache. The follow-ups use temperature 0.7 for actors, the profile's judge settings for Phi, and temperature 0.7 for the Qwen judge. The proposer seed offset is 10,000 times the search seed. Incomplete proposals can be retried twice. The sequential stage has budgets of 24 and 16 proposals. Warm starts five simultaneous rounds from its winner. Large uses 13 rounds from scratch. Feedback shows each component its FIT errors and the judge's errors, while SELECT still uses the judge alone. Cold changes the search seed with evaluation draws held at 42. The selected program can retain the initial prompts. No prompt transfer between models is used.

The count comparison uses nested samples from the original actor, with one count-neutral judge. Token counts include all actors and the judge. Latency is the median wall time for 16 DEV cases in randomized size order, with parallel actors and a separate application cache. Server prefix caching remains on. GPU sharing can affect timings.

The oracle picks the best actor using the gold answer. It is a diagnostic upper bound on selecting a candidate, and the judge can produce a new answer. To rebuild the full archive, retain the earlier prediction directories, the earlier 4B CSV under `runs/qwen4b`, and the new caches. Run `python scripts/oracle_analysis.py` followed by `python scripts/export_followups.py`. The latter also runs the paired PARCEL analysis. The public summaries omit per-case output.
