#!/bin/zsh
# Serve Ergo with vLLM's OpenAI/Anthropic-compatible server on one Aurora node
# (12 tiles, TP=4 x PP=3). Routes: /v1/chat/completions, /v1/responses,
# /v1/messages, /health, /metrics.
# usage: scripts/serve_ergo.sh [extra `vllm serve` args]
# env:   PORT (8000), ERGO_MAX_MODEL_LEN (65536), ERGO_MAX_NUM_SEQS (64),
#        ERGO_GRAPHS=1 to capture XPU decode graphs (sizes 1..ERGO_MAX_NUM_SEQS),
#        MODEL (checkpoint dir, from scripts/env.sh),
#        ERGO_PYTHON=<env>/bin/python to use a pip-installed plugin (no PYTHONPATH),
#        ERGO_STRICT_THINKING (1): while a request reasons, <ctrl2> is the only special token it may sample,
#          as upstream vLLM serves Ergo (vllm_ergo_xpu/strict_thinking.py); 0 samples freely
REPO=${0:A:h:h}
source $REPO/scripts/node_env.sh
# The plugin adds the logits processor to every Ergo model config itself; this makes the server's choice explicit.
export ERGO_STRICT_THINKING=${ERGO_STRICT_THINKING:-1}
SEQS=${ERGO_MAX_NUM_SEQS:-64}
if [[ ${ERGO_GRAPHS:-0} == 1 ]]; then
  export VLLM_XPU_ENABLE_XPU_GRAPH=1
  sizes=$(python3 -c "s=[1,2,4,8]+list(range(16,$SEQS+1,16)); print(','.join(map(str,sorted(set(x for x in s if x<=$SEQS)))))")
  GRAPH=(--compilation-config "{\"mode\":0,\"cudagraph_mode\":\"FULL_DECODE_ONLY\",\"cudagraph_capture_sizes\":[$sizes]}")
else
  GRAPH=(--enforce-eager)
fi
# ERGO_PYTHON: serve with that interpreter (a pip-installed plugin); the frameworks `vllm`
# script is tied to the frameworks python and would not see a venv-installed plugin.
if [[ -n $ERGO_PYTHON ]]; then
  # Fail closed unless that python's vLLM registers the plugin installed in its own env: not a
  # checkout, a symlink or .pth to one, or a system-site copy (see scripts/check_plugin.py).
  $ERGO_PYTHON $REPO/scripts/check_plugin.py --installed >&2 ||
    { echo "FATAL: ERGO_PYTHON=$ERGO_PYTHON does not serve its own installed plugin (see above)" >&2; exit 1; }
  VLLM=($ERGO_PYTHON -m vllm.entrypoints.cli.main)
else
  VLLM=(vllm)
fi
exec $VLLM serve $MODEL --served-model-name ergo \
  --tensor-parallel-size 4 --pipeline-parallel-size 3 --distributed-executor-backend mp \
  --max-model-len ${ERGO_MAX_MODEL_LEN:-65536} --max-num-seqs $SEQS --max-num-batched-tokens 2048 \
  --gpu-memory-utilization 0.95 \
  --enable-auto-tool-choice --tool-call-parser ergo --reasoning-parser ergo \
  --host 0.0.0.0 --port ${PORT:-8000} $GRAPH "$@"
