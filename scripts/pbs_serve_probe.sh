#!/bin/zsh
#PBS -l select=1:ncpus=64
#PBS -l walltime=1:00:00
#PBS -l filesystems=home:flare
#PBS -q debug
#PBS -N ergo_serve
#PBS -j oe
# End-to-end serving check for agent harnesses (issues #2, #3). Submit from the repo root:
#   qsub -A <project> [-v TESTS=0,ERGO_GRAPHS=1,EXAFORGE=<path>] scripts/pbs_serve_probe.sh
# Steps: node facts -> pytest (GPU) -> `vllm serve` (scripts/serve_ergo.sh) -> per-protocol
# probe (scripts/probe_api.py) -> ExaForge tool-call smoke -> headless agents (OpenClaude,
# Claude Code; best effort) -> ExaForge shared-prefix load test -> /metrics snapshot.
# Results: logs/serve/<jobid>/ (summary.txt first).
REPO=${PBS_O_WORKDIR:-${0:A:h:h}}
cd $REPO
OUT=$REPO/logs/serve/${PBS_JOBID%%.*}
mkdir -p $OUT
S=$OUT/summary.txt
EXAFORGE=${EXAFORGE:-$HOME/postdoc/ExaForge}
export no_proxy=localhost,127.0.0.1,.hsn.cm.aurora.alcf.anl.gov NO_PROXY=localhost,127.0.0.1,.hsn.cm.aurora.alcf.anl.gov
source scripts/env.sh; rehash   # frameworks python for the probes
step() { echo "### $1 $(date +%T)" | tee -a $S; }

step "node facts"
{ hostname; date; echo; df -h /tmp /dev/shm; echo; mount | grep -E ' on /tmp | on /dev/shm '; echo;
  free -g; echo; numactl -H 2>/dev/null | head -12; echo; nproc; } > $OUT/node_facts.txt 2>&1
grep -E "^/|tmpfs|Mem:" $OUT/node_facts.txt | head -6 >> $S

if [[ ${TESTS:-1} == 1 ]]; then
  step "pytest"
  scripts/node.sh $OUT/tests.log -m pytest -q -rs tests
  tail -2 $OUT/tests.log | head -1 >> $S
fi

step "vllm serve (ERGO_GRAPHS=${ERGO_GRAPHS:-0})"
PORT=8000 scripts/serve_ergo.sh > $OUT/serve.log 2>&1 &
SPID=$!
t0=$SECONDS
until curl -sf localhost:8000/health >/dev/null 2>&1; do
  sleep 10
  kill -0 $SPID 2>/dev/null || { echo "SERVER DIED (see serve.log)" | tee -a $S; exit 1; }
  (( SECONDS - t0 > 1800 )) && { echo "HEALTH TIMEOUT" | tee -a $S; kill $SPID; exit 1; }
done
echo "healthy after $((SECONDS - t0)) s" | tee -a $S

step "probe_api (chat / responses / messages)"
python3 scripts/probe_api.py http://localhost:8000 --out $OUT/probe_api.json > $OUT/probe_api.log 2>&1
grep -E "^(PASS|FAIL)" $OUT/probe_api.log | cut -c1-160 >> $S

step "ExaForge vllm_probe smoke"
python3 $EXAFORGE/scripts/vllm_probe.py smoke http://localhost:8000 ergo > $OUT/exaforge_smoke.log 2>&1
echo "exit $?" >> $S; tail -5 $OUT/exaforge_smoke.log >> $S

PROMPT="Use the Bash tool to run: python3 -c 'print(17*23)'. Then reply with only the number it printed."
export PATH=$HOME/.nvm/versions/node/v24.14.1/bin:$PATH
mkdir -p /tmp/ergo_agent /tmp/ergo_cc_home
if command -v openclaude >/dev/null; then
  step "agent: OpenClaude (chat completions)"
  ( cd /tmp/ergo_agent && echo "$PROMPT" | timeout 300 env CLAUDE_CODE_USE_OPENAI=1 \
      OPENAI_BASE_URL=http://localhost:8000/v1 OPENAI_API_KEY=x OPENAI_MODEL=ergo \
      openclaude -p --bare --output-format json --no-session-persistence \
      --permission-mode bypassPermissions --tools Bash ) > $OUT/agent_openclaude.json 2> $OUT/agent_openclaude.err
  echo "exit $? $(head -c 400 $OUT/agent_openclaude.json)" >> $S
fi
CC=$(readlink -f $HOME/.local/bin/claude 2>/dev/null)
if [[ -x $CC ]]; then
  step "agent: Claude Code (anthropic messages)"
  ( cd /tmp/ergo_agent && timeout 300 env HOME=/tmp/ergo_cc_home \
      ANTHROPIC_BASE_URL=http://localhost:8000 ANTHROPIC_API_KEY=x ANTHROPIC_MODEL=ergo \
      ANTHROPIC_DEFAULT_HAIKU_MODEL=ergo ANTHROPIC_DEFAULT_SONNET_MODEL=ergo \
      ANTHROPIC_DEFAULT_OPUS_MODEL=ergo ANTHROPIC_SMALL_FAST_MODEL=ergo \
      CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1 DISABLE_TELEMETRY=1 DISABLE_AUTOUPDATER=1 \
      $CC -p "$PROMPT" --output-format json --allowedTools Bash --dangerously-skip-permissions \
  ) > $OUT/agent_claude_code.json 2> $OUT/agent_claude_code.err
  echo "exit $? $(head -c 400 $OUT/agent_claude_code.json)" >> $S
fi

step "ExaForge vllm_probe bench (shared-prefix, 3000-token prompts)"
python3 $EXAFORGE/scripts/vllm_probe.py bench http://localhost:8000 ergo --levels 1,8,32,64 \
    --max-tokens 256 --prompt-tokens 3000 > $OUT/exaforge_bench.log 2>&1
tail -8 $OUT/exaforge_bench.log >> $S

curl -s localhost:8000/metrics > $OUT/metrics.txt
grep -E "^vllm:(prefix_cache_(hits|queries)_total|num_preemptions_total|kv_cache_usage_perc)" $OUT/metrics.txt >> $S
kill $SPID; wait $SPID 2>/dev/null
step "JOB DONE"
