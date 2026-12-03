#!/bin/zsh
# Run a Python entry point on an Aurora compute node with the plugin enabled.
# usage: scripts/node.sh <logfile> <script.py> [args...]
REPO=${0:A:h:h}
source $REPO/scripts/node_env.sh
log=${1:A}; shift
cd $REPO
python "$@" > $log 2>&1
echo "### EXIT $?" >> $log
