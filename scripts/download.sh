#!/bin/zsh
# Download the MXFP4 checkpoint (626 GB, ~2 min from an Aurora login node).
source "${0:A:h}/env.sh"; rehash
export HF_XET_HIGH_PERFORMANCE=1
hf download Amazon-FMR/Ergo --local-dir "$MODEL" --max-workers 16
