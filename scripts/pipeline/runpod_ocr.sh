#!/usr/bin/env bash
# Start olmOCR on this GPU machine, send it the request files, then shut it down.
# Anything after the script name goes to run_vllm_requests.py:
#
#     bash runpod_ocr.sh --limit 2000 output/ocr_frames_t0 output/ocr_frames_t1_k5
#
# Set STOP_POD=1 to stop this RunPod machine when the run ends, however it ends.
# See docs/runpod_ocr.md for the whole process.
set -euo pipefail
cd "$(dirname "$0")"

MODEL="${MODEL:-allenai/olmOCR-2-7B-1025-FP8}"
ENV_DIR="${ENV_DIR:-/workspace/vllm-env}"
PORT="${PORT:-8000}"
STARTUP_LIMIT_S="${STARTUP_LIMIT_S:-1800}"
export HF_HOME="${HF_HOME:-/workspace/hf}"     # the model survives a restart here
export VLLM_IMAGE_FETCH_TIMEOUT=30             # the default of 5 s is tight for R2 links
export VLLM_USE_FLASHINFER_SAMPLER=0           # it compiles itself, and pods have no build tools

if [ ! -x "$ENV_DIR/bin/vllm" ]; then
    echo "Installing vLLM (a few minutes, first run only)"
    python3 -m pip install -q --break-system-packages uv
    python3 -m uv venv "$ENV_DIR" --python 3.12
    python3 -m uv pip install --python "$ENV_DIR/bin/python" --torch-backend=auto vllm httpx
fi

# Record what produced these results, for the methods section.
{ date -u; "$ENV_DIR/bin/vllm" --version; nvidia-smi --query-gpu=name,driver_version --format=csv,noheader || true; } \
    | tee -a run_info.txt

# --generation-config vllm: without it, vLLM applies the sampling defaults shipped
# with the model, which would change our T=0 and T=1 runs without saying so.
"$ENV_DIR/bin/vllm" serve "$MODEL" \
    --port "$PORT" \
    --max-model-len 16384 \
    --gpu-memory-utilization 0.90 \
    --max-num-seqs "${MAX_NUM_SEQS:-512}" \
    --generation-config vllm \
    > vllm.log 2>&1 &
SERVER=$!

finish() {
    kill "$SERVER" 2>/dev/null || true
    if [ "${STOP_POD:-0}" = 1 ]; then
        runpodctl stop pod "$RUNPOD_POD_ID" || echo "Could not stop the machine. Stop it by hand."
    fi
}
trap finish EXIT

echo "Waiting for vLLM to load the model (the first run downloads about 10 GB)"
for ((waited = 0; ; waited += 5)); do
    if python3 -c "import urllib.request as u; u.urlopen('http://localhost:$PORT/health', timeout=3)" 2>/dev/null; then
        break
    fi
    if ! kill -0 "$SERVER" 2>/dev/null || [ "$waited" -ge "$STARTUP_LIMIT_S" ]; then
        echo "vLLM did not start. The end of vllm.log says:"
        tail -n 30 vllm.log
        exit 1
    fi
    sleep 5
done
echo "vLLM is ready"

"$ENV_DIR/bin/python" run_vllm_requests.py --base-url "http://localhost:$PORT/v1" "$@"
echo "Run finished"
