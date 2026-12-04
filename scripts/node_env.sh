# Environment for running vLLM on an Aurora compute node with this plugin.
# Sourced by scripts/node.sh and scripts/serve_ergo.sh (zsh).
REPO=${REPO:-${0:A:h:h}}
source $REPO/scripts/env.sh; rehash
# ERGO_PYTHON=<env>/bin/python uses a pip-installed plugin from that env instead of this
# checkout (see README "Install the plugin"); then the checkout must not be on PYTHONPATH.
[[ -z $ERGO_PYTHON ]] && export PYTHONPATH=$REPO/plugin${PYTHONPATH:+:$PYTHONPATH}
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export TORCH_COMPILE_DISABLE=1
export VLLM_HOST_IP=$(getent hosts $(hostname).hsn.cm.aurora.alcf.anl.gov | awk '{print $1}' | sort | head -n1)
export CCL_PROCESS_LAUNCHER=None
unset ONEAPI_DEVICE_SELECTOR
