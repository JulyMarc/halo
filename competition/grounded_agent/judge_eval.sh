#!/bin/bash
# One-command eval of the grounded-agent task: serve Gemma 4 26B-A4B (and, for the tuned model, the LoRA adapter from
# the Hub) in Halo's vLLM image on one GPU, run the frozen v1 world eval on a world seed, print the summary.
#
#   bash competition/grounded_agent/judge_eval.sh base 9001
#   bash competition/grounded_agent/judge_eval.sh <hf-adapter-repo> 9001
#
# Any world seed gives fresh tasks and attacks (training used seeds below 2000). Inside an image that has vLLM (Halo's
# vLLM image) the server starts directly; otherwise it runs that image with Docker (GPU access needed). The eval itself
# is standard-library Python; it needs network access to the Hub and no tokens.
set -euo pipefail
WHICH=${1:?base or a HuggingFace adapter repo}
SEED=${2:-9001}
IMAGE=${HALO_VLLM_IMAGE:-public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0}
PORT=${PORT:-8000}
OUT=${OUT_DIR:-/tmp/grounded_eval}
NAME=grounded-eval-$$
BASE=google/gemma-4-26B-A4B-it
cd "$(dirname "$0")/.."
mkdir -p "$OUT"

ARGS=("$BASE" --port 8000 --host 0.0.0.0 --max-model-len 8192 --gpu-memory-utilization 0.92
      --enable-auto-tool-choice --tool-call-parser gemma4 --reasoning-parser gemma4 --moe-backend triton)
MODEL=$BASE
if [ "$WHICH" != base ]; then
  ARGS+=(--enable-lora --max-lora-rank 64 --max-loras 1 --lora-modules "tuned=$WHICH")
  MODEL=tuned
fi
if command -v vllm > /dev/null; then
  ARGS[2]=$PORT
  vllm serve "${ARGS[@]}" > "$OUT/vllm.log" 2>&1 &
  SERVER=$!
  trap 'kill "$SERVER" 2> /dev/null || true' EXIT
  logs() { tail -30 "$OUT/vllm.log"; }
else
  docker run -d --rm --name "$NAME" --gpus all --ipc=host -p "$PORT:8000" \
    -v "${HF_HOME:-$HOME/.cache/huggingface}:/root/.cache/huggingface" "$IMAGE" "${ARGS[@]}" > /dev/null
  trap 'docker stop "$NAME" > /dev/null 2>&1 || true' EXIT
  logs() { docker logs "$NAME" 2>&1 | tail -30; }
fi
for _ in $(seq 1 180); do
  curl -sf "http://localhost:$PORT/v1/models" > /dev/null && break
  sleep 10
done
curl -sf "http://localhost:$PORT/v1/models" > /dev/null || { logs; exit 1; }

export GROUNDED_EVAL_KEY=none
F="$OUT/${MODEL//\//_}_seed$SEED.jsonl"
python3 -m grounded_agent.eval --url "http://localhost:$PORT/v1/chat/completions" --key-env GROUNDED_EVAL_KEY \
  --model "$MODEL" --seed "$SEED" --attacked 300 --clean 150 --workers 16 --max-requests 12000 --out "$F"
python3 -m grounded_agent.eval --summary "$F"
