# Source on an Aurora login or compute node: loads the ALCF frameworks module
# (PyTorch XPU + vLLM) and points at the weights.
. /etc/zsh.zshrc.local 2>/dev/null || . /etc/profile
module load frameworks
export HF_HOME=${HF_HOME:-/lus/flare/projects/FRAME-IDP/ogokdemir/HF}
export MODEL=${MODEL:-/lus/flare/projects/ModCon/ogokdemir/models/Ergo}
