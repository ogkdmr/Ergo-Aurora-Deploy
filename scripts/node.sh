#!/bin/zsh
# Run a Python entry point on an Aurora compute node with the plugin enabled.
# usage: scripts/node.sh <logfile> <script.py> [args...]
# ERGO_PYTHON=<env>/bin/python runs it with that interpreter and the plugin installed in its env
# (installed mode, see scripts/node_env.sh); by default, the frameworks python and this checkout.
REPO=${0:A:h:h}
source $REPO/scripts/node_env.sh
log=${1:A}; shift
cd $REPO
${ERGO_PYTHON:-python} "$@" > $log 2>&1
echo "### EXIT $?" >> $log
