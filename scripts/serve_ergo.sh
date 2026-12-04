#!/bin/zsh
# Serve Ergo with vLLM's OpenAI/Anthropic-compatible server on one Aurora node
# (12 tiles, TP=4 x PP=3). Routes: /v1/chat/completions, /v1/responses,
# /v1/messages, /health, /metrics.
# usage: scripts/serve_ergo.sh [extra `vllm serve` args]
# env:   PORT (8000), ERGO_MAX_MODEL_LEN (65536), ERGO_MAX_NUM_SEQS (64),
#        ERGO_GRAPHS=1 to capture XPU decode graphs (sizes 1..ERGO_MAX_NUM_SEQS),
#        MODEL (checkpoint dir, from scripts/env.sh),
#        ERGO_PYTHON=<env>/bin/python to use a pip-installed plugin (no PYTHONPATH)
REPO=${0:A:h:h}
source $REPO/scripts/node_env.sh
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
  where=$($ERGO_PYTHON -c 'import vllm_ergo_xpu; print(vllm_ergo_xpu.__file__)' 2>/dev/null | tail -n1)
  if [[ -z $where ]]; then
    echo "FATAL: ERGO_PYTHON=$ERGO_PYTHON cannot import vllm_ergo_xpu (pip install the plugin into it)" >&2; exit 1
  elif [[ $where == $REPO/plugin/* ]]; then
    echo "FATAL: installed mode, but vllm_ergo_xpu resolves to the checkout ($where)" >&2; exit 1
  fi
  echo "Ergo plugin: $where (installed mode)" >&2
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
