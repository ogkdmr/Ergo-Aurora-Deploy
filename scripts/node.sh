#!/bin/zsh
# Run a Python entry point on an Aurora compute node with the plugin enabled.
# usage: scripts/node.sh <logfile> <script.py> [args...]
# ERGO_PYTHON=<env>/bin/python runs it with that interpreter and the plugin installed in its env
# (installed mode, see scripts/node_env.sh); by default, the frameworks python and this checkout.
REPO=${0:A:h:h}
log=${1:A}; shift   # the log path is relative to the caller's directory
cd $REPO            # before node_env.sh, which resolves relative PYTHONPATH entries as python will see them
source $REPO/scripts/node_env.sh
${ERGO_PYTHON:-python} "$@" > $log 2>&1
echo "### EXIT $?" >> $log
