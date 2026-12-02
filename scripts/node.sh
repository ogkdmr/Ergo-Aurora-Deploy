#!/bin/zsh
# Run a Python entry point on an Aurora compute node with the plugin enabled.
# usage: scripts/node.sh <logfile> <script.py> [args...]
REPO=${0:A:h:h}
source $REPO/scripts/env.sh; rehash
export PYTHONPATH=$REPO/plugin${PYTHONPATH:+:$PYTHONPATH}
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export TORCH_COMPILE_DISABLE=1
export VLLM_HOST_IP=$(getent hosts $(hostname).hsn.cm.aurora.alcf.anl.gov | awk '{print $1}' | sort | head -n1)
export CCL_PROCESS_LAUNCHER=None
unset ONEAPI_DEVICE_SELECTOR
log=${1:A}; shift
cd $REPO
python "$@" > $log 2>&1
echo "### EXIT $?" >> $log
