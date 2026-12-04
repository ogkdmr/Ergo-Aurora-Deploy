# Environment for running vLLM on an Aurora compute node with this plugin.
# Sourced by scripts/node.sh and scripts/serve_ergo.sh (zsh).
REPO=${REPO:-${0:A:h:h}}
source $REPO/scripts/env.sh; rehash
# ERGO_PYTHON=<env>/bin/python uses a pip-installed plugin from that env instead of this
# checkout (see README "Install the plugin"). Then drop the inherited PYTHONPATH entries that
# resolve to this checkout's plugin/ and keep all others, which may hold packages the env needs.
# serve_ergo.sh then verifies that the plugin really comes from that env (scripts/check_plugin.py).
if [[ -n $ERGO_PYTHON ]]; then
  typeset -a _ergo_keep=()
  for _p in ${(s.:.)PYTHONPATH}; do
    [[ ${_p:A} == ${REPO:A}/plugin ]] || _ergo_keep+=($_p)
  done
  export PYTHONPATH=${(j.:.)_ergo_keep}
  [[ -z $PYTHONPATH ]] && unset PYTHONPATH
  unset _p _ergo_keep
else
  export PYTHONPATH=$REPO/plugin${PYTHONPATH:+:$PYTHONPATH}
fi
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export TORCH_COMPILE_DISABLE=1
export VLLM_HOST_IP=$(getent hosts $(hostname).hsn.cm.aurora.alcf.anl.gov | awk '{print $1}' | sort | head -n1)
export CCL_PROCESS_LAUNCHER=None
unset ONEAPI_DEVICE_SELECTOR
