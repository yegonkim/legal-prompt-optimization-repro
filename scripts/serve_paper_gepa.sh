#!/usr/bin/env bash
# Start a local Gemma and student pair on one 48 GiB GPU. Keep this shell open.
set -euo pipefail
gpu=${1:-0}
[[ $gpu == 0 || $gpu == 1 ]] || { echo "Usage: $0 [0|1]" >&2; exit 2; }
export CUDA_VISIBLE_DEVICES="$gpu" VLLM_USE_FLASHINFER_SAMPLER=0
port=$((8000 + 100 * gpu))
common=(--host 127.0.0.1 --dtype bfloat16 --language-model-only --max-model-len 65536)
pids=()
cleanup() {
    for pid in "${pids[@]}"; do kill -TERM "$pid" 2>/dev/null || true; done
    wait || true
}
trap cleanup EXIT
trap 'exit 130' INT TERM
start_server() {
    local port=$1 model=$2 revision=$3 path=$4
    shift 4
    if curl -sf "http://127.0.0.1:$port/health" >/dev/null; then
        echo "Server already active on port $port" >&2
        exit 1
    fi
    if [[ -z $path ]]; then
        path=$model
        set -- --revision "$revision" "$@"
    fi
    vllm serve "$path" --served-model-name "$model" --port "$port" "${common[@]}" "$@" &
    pids+=("$!")
    until curl -sf "http://127.0.0.1:$port/health" >/dev/null; do
        for pid in "${pids[@]}"; do kill -0 "$pid" || exit 1; done
        sleep 3
    done
}
[[ ${STUDENT:-qwen} == qwen || ${STUDENT:-qwen} == phi ]] || { echo "Use STUDENT=qwen or phi" >&2; exit 2; }
gem_fraction=0.61
if [[ ${STUDENT:-qwen} == phi ]]; then gem_fraction=0.58; fi
start_server "$((port+1))" google/gemma-4-12B-it 707f0a3b8a3c7ad586ed01e27eafbad8a27dd0f7 "${GEMMA_PATH:-}" \
    --max-num-seqs 2 --gpu-memory-utilization "$gem_fraction" --reasoning-parser gemma4 \
    --default-chat-template-kwargs '{"enable_thinking":true}'
if [[ ${STUDENT:-qwen} == phi ]]; then
    start_server "$port" microsoft/Phi-4-mini-instruct cfbefacb99257ffa30c83adab238a50856ac3083 "${PHI_PATH:-}" \
        --max-num-seqs 32 --gpu-memory-utilization 0.38 --generation-config vllm \
        --structured-outputs-config '{"backend":"xgrammar"}'
else
    start_server "$port" Qwen/Qwen3.5-4B 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a "${QWEN_PATH:-}" \
        --max-num-seqs 32 --gpu-memory-utilization 0.34 --generation-config vllm \
        --structured-outputs-config '{"backend":"xgrammar"}' \
        --default-chat-template-kwargs '{"enable_thinking":false}'
fi
echo "Ready for --gpu $gpu"
wait -n
