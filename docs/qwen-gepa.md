# Qwen3.5-4B GEPA experiments

This experiment adapts the [paper baselines](../RESULTS.md#qwen35-4b-paper-baselines) to the repository’s FIT, SELECT, DEV and TEST sizes. We use the original system instructions as seeds and keep the papers’ user templates fixed. PARCEL uses Prompt 4 and strict JSON parsing. ECtHR-NPD uses static CoT with the authors’ JSON schema. No retrieval is used.

By default Qwen uses temperature 0 and seed 42. All runs use a 4,096-token output limit and native thinking disabled. No answer forcing or retry is applied to invalid answers. PARCEL did not publish decoding parameters. Four answers plus a judge are local additions to both papers. Comparing the first response on the same split isolates the effect of the response prompt. Comparing the judge to a single answer also changes inference cost.

## Inputs

From the repository root after [installation](../README.md#install), [download both datasets](datasets.md#download-the-paper-baseline-inputs). The Qwen tokenizer filters inputs before sampling. The split recipe matches the Phi workflow, though tokenizer and source text differences can change membership. Do not compare these scores directly to the full paper evaluations or published Phi results.

```bash
mkdir -p runs/paper-gepa
for name in parcel ecthr_npd; do
  legal-prompts prepare --dataset "$name" --out "runs/paper-gepa/$name.jsonl" \
    --tokenizer Qwen/Qwen3.5-4B --tokenizer-revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a \
    --fit-size 128 --select-size 64 --dev-size 512 --test-size 512 --max-input-tokens 4096
done
```

ECtHR-NPD uses the official train pool for FIT and SELECT, validation for DEV and test for TEST. PARCEL is claim-disjoint. In this run 35 opinions appeared in both FIT and TEST, 29 in SELECT and TEST, and 36 in DEV and TEST. This measures transfer to new claims, with exposure to some of the same underlying opinions.

## Servers

From an activated project environment, run `scripts/serve_paper_gepa.sh 0` in a dedicated terminal. Wait for the readiness message. For a second experiment, start `scripts/serve_paper_gepa.sh 1` in another terminal and pass `--gpu 1` to its runner commands. The default for a new experiment is GPU 0. Existing plans reuse their saved layout. The launcher accepts optional `GEMMA_PATH` and `QWEN_PATH` directories for local copies of the pinned weights. Stop the launcher with Ctrl-C. See [memory settings](#running-one-model-pair-per-gpu) below.

### Original two-GPU layout

To reproduce the recorded runs, use `--gpu split` at every stage with the following servers.

Launch the following in separate shells with the project environment activated. Adjust GPU memory fractions and sequence limits for available hardware. The run used vLLM 0.33.0 and two GPUs with about 48 GiB each.

```bash
CUDA_VISIBLE_DEVICES=0 VLLM_USE_FLASHINFER_SAMPLER=0 vllm serve Qwen/Qwen3.5-4B \
  --revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a --host 127.0.0.1 --port 8000 \
  --dtype bfloat16 --language-model-only --max-model-len 262144 --max-num-seqs 96 \
  --gpu-memory-utilization 0.89 --generation-config vllm \
  --structured-outputs-config '{"backend":"xgrammar"}' \
  --default-chat-template-kwargs '{"enable_thinking":false}'
```

```bash
CUDA_VISIBLE_DEVICES=1 VLLM_USE_FLASHINFER_SAMPLER=0 vllm serve google/gemma-4-12B-it \
  --revision 707f0a3b8a3c7ad586ed01e27eafbad8a27dd0f7 --host 127.0.0.1 --port 8001 \
  --dtype bfloat16 --language-model-only --max-model-len 65536 --max-num-seqs 2 \
  --gpu-memory-utilization 0.90 --reasoning-parser gemma4 \
  --default-chat-template-kwargs '{"enable_thinking":true}'
```

## Run

```bash
for name in parcel ecthr_npd; do
  python scripts/run_paper_gepa.py "$name" baseline
  for mode in sequential joint; do
    for stage in optimize dev test; do
      python scripts/run_paper_gepa.py "$name" "$stage" --mode "$mode"
    done
  done
done
```

The runner uses the GEPA budgets in `configs/experiments/`. Gemma proposes instructions using FIT feedback, temperature 0.7 and top-p 0.95. SELECT determines the winner. Sequential search optimizes one response prompt, freezes four draws per FIT and SELECT example, then optimizes the judge. Joint search starts with four copies of the paper prompt and the same initial judge. It updates one instruction per proposal in round-robin order, scoring the judge. A search can retain the seed.

The default launcher uses 32 concurrent inference requests per experiment. The original split layout uses 64. Identical evaluation requests share cached results across modes, with separate slots for each of the four draws. Greedy outputs often coincide. Small differences can occur with batched GPU inference. At temperature 0 the four draws are not independent samples. Invalid PARCEL predictions count as errors. MAE excludes invalid awards. Voting and median aggregation use valid draws only.

Sequential outputs are under `runs/paper-gepa/<name>/` and joint outputs under `runs/paper-gepa/<name>/joint/`. Each includes a resolved plan, winner and DEV/TEST metrics. Use a fresh `--root` with the prepared JSONL files for a new experiment. Keep the same model revisions, dataset files, and templates when reusing a cache.

## Temperature comparison

Repeat the commands above with `--temperature 0.1` or `--temperature 0.7` on **every** baseline, optimize, dev and test invocation. These are additional experiments. Both Qwen responses and the Qwen judge use the requested temperature with top-p 1. Gemma settings stay fixed. The runner derives a reproducible seed from 42, the record ID and the draw index (0–3 for answers, 4 for the judge). Corresponding draws use the same seeds across temperatures and prompts.

Each temperature starts a fresh search and shares the original JSONL inputs. Outputs and caches go under `runs/paper-gepa/temp-0.1/` or `runs/paper-gepa/temp-0.7/`, with the same dataset and mode layout as the greedy run.

## Running one model pair per GPU

The temperature experiments shared one Qwen server on GPU 0 and one Gemma server on GPU 1, with Gemma's `--max-num-seqs` raised to 8 for the sampled runs. A separate smoke test ran both BF16 models on one 48 GiB GPU. All 32 Qwen and two Gemma requests completed, with 45,955 MiB reported in use. Full GEPA throughput in this layout is unmeasured.

For a compact pair, start Gemma first and wait for readiness. Use the server commands above with the same GPU index for both and these overrides.

| Model | Memory fraction | Max model length | Max sequences | Port on GPU 0 | Port on GPU 1 |
|---|---:|---:|---:|---:|---:|
| Gemma | 0.61 | 65536 | 2 | 8001 | 8101 |
| Qwen | 0.34 | 65536 | 32 | 8000 | 8100 |

Pass `--gpu 0` for the first experiment or `--gpu 1` for the second at every stage. This sets the endpoints, Qwen context and client concurrency. Use distinct output directories for concurrent experiments. A compact run needs a fresh plan and inputs that fit the reduced context.
