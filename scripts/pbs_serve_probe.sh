#!/bin/zsh
#PBS -l select=1:ncpus=64
#PBS -l walltime=1:00:00
#PBS -l filesystems=home:flare
#PBS -q debug
#PBS -N ergo_serve
#PBS -j oe
# End-to-end serving check for agent harnesses (issues #2, #3, #7, #15, #17).
# Submit from the repo root:
#   qsub -A <project> -v VARIANTS="eager graphs graphs_fp8kv",TESTS=1,AGENTS=1 scripts/pbs_serve_probe.sh
# Per variant: `vllm serve` (scripts/serve_ergo.sh) -> per-protocol probe (scripts/probe_api.py)
# -> ExaForge tool-call smoke -> [headless agents, first variant only, AGENTS=1] -> ExaForge
# shared-prefix load test (BENCH_LEVELS) -> long-context KV probe (scripts/kv_probe.py,
# KV_LEN x KV_LEVELS) -> /metrics snapshot. A variant whose server dies is skipped.
# Variants: eager | fp8kv (--kv-cache-dtype fp8) | graphs (XPU decode graphs) |
#   graphs_long (graphs + one ~22K-token request: the long-context hang repro) | graphs_fp8kv |
#   graphs_cc (graphs + concurrent 22K requests + Claude Code, request logging on) | eager_conc |
#   eager_cap / fp8_cap (KV capacity: KV_CAP_LEVELS contexts held resident, KV_MAX_TOKENS each) |
#   installed (serve with a pip-installed plugin from ERGO_VENV, default ~/.venvs/ergo-plugin).
# Results: logs/serve/<jobid>/<variant>/ (summary.txt at the top level first).
# Exit status: 1 if the tests failed, a variant's server died or stopped answering during any step, a
# probe step (API probe, ExaForge smoke or bench, KV probe) exited non-zero, or a variant is unknown (all
# listed at the end of summary.txt); the agents' exit codes are only recorded. PORT (8000) is the port.
REPO=${PBS_O_WORKDIR:-${0:A:h:h}}
cd $REPO
OUT=$REPO/logs/serve/${PBS_JOBID%%.*}
mkdir -p $OUT
S=$OUT/summary.txt
PORT=${PORT:-8000}
EXAFORGE=${EXAFORGE:-$HOME/postdoc/ExaForge}
export no_proxy=localhost,127.0.0.1,.hsn.cm.aurora.alcf.anl.gov NO_PROXY=localhost,127.0.0.1,.hsn.cm.aurora.alcf.anl.gov
source scripts/env.sh; rehash   # frameworks python for the probes
unset ERGO_PYTHON   # installed mode comes only from the `installed` variant, never from the submitting shell
step() { echo "### $1 $(date +%T)" | tee -a $S; }
FAILED=()   # failed checks, over all variants
fail() { echo "FAIL $1" | tee -a $S; FAILED+=("$1"); }

step "node facts"
{ hostname; date; echo; df -h /tmp /dev/shm; echo; mount | grep -E ' on /tmp | on /dev/shm '; echo;
  free -g; echo; numactl -H 2>/dev/null | head -12; echo; nproc; } > $OUT/node_facts.txt 2>&1
grep -E "^/|tmpfs|Mem:" $OUT/node_facts.txt | head -6 >> $S

if [[ ${TESTS:-1} == 1 ]]; then
  step "pytest"
  scripts/node.sh $OUT/tests.log -m pytest -q -rs tests
  tail -2 $OUT/tests.log | head -1 >> $S
  grep -q '^### EXIT 0$' $OUT/tests.log || fail "pytest (see tests.log)"
fi


has_step() { [[ " ${STEPS} " == *" $1 "* ]]; }

run_variant() {  # $1 = variant name; uses ERGO_GRAPHS, VENV (the server's own env settings), EXTRA and STEPS
  local v=$1 V=$OUT/$1 desc=(ERGO_GRAPHS=$ERGO_GRAPHS $VENV $EXTRA); mkdir -p $V
  step "[$v] vllm serve (${desc[*]})"
  PORT=$PORT setsid env $VENV scripts/serve_ergo.sh $EXTRA > $V/serve.log 2>&1 &
  SPID=$!   # session and process-group leader: stop_server kills the whole group
  local t0=$SECONDS
  until curl -sf localhost:$PORT/health >/dev/null 2>&1; do
    sleep 10
    kill -0 $SPID 2>/dev/null || { fail "[$v] SERVER DIED (see $v/serve.log)"; stop_server; return 1; }
    (( SECONDS - t0 > 1800 )) && { fail "[$v] HEALTH TIMEOUT"; stop_server; return 1; }
  done
  server_is_ours || { fail "[$v] port $PORT is served by a process outside this server's session (one was already running?)"
                      stop_server; return 1; }
  echo "[$v] healthy after $((SECONDS - t0)) s" | tee -a $S
  grep -h -E "GPU KV cache size|Maximum concurrency|CUDAGraph memory" $V/serve.log | sed 's/^.*\] //' | sort -u | head -4 >> $S

  if has_step probe; then
  step "[$v] probe_api (chat / responses / messages)"
  python3 scripts/probe_api.py http://localhost:$PORT --out $V/probe_api.json > $V/probe_api.log 2>&1
  local rc=$?
  grep -E "^(PASS|FAIL)" $V/probe_api.log | cut -c1-150 >> $S
  after_step $v probe_api $rc || return 1
  step "[$v] ExaForge vllm_probe smoke"
  python3 $EXAFORGE/scripts/vllm_probe.py smoke http://localhost:$PORT ergo > $V/exaforge_smoke.log 2>&1
  rc=$?
  echo "exit $rc" >> $S
  after_step $v "ExaForge smoke" $rc || return 1
  fi

  if [[ ${AGENTS:-1} == 1 && $v == $VARIANTS[1] ]]; then   # first variant only
    run_agents $V; after_step $v agents 0 || return 1   # agents: exit codes recorded, not counted
  fi

  if has_step bench; then
  step "[$v] ExaForge vllm_probe bench (shared-prefix, 3000-token prompts, levels ${BENCH_LEVELS:-1,8,32,64})"
  python3 $EXAFORGE/scripts/vllm_probe.py bench http://localhost:$PORT ergo --levels ${BENCH_LEVELS:-1,8,32,64} \
      --max-tokens 256 --prompt-tokens 3000 > $V/exaforge_bench.log 2>&1
  rc=$?
  grep -o '{"concurrency".*' $V/exaforge_bench.log | cut -c1-140 >> $S
  after_step $v "ExaForge bench" $rc || return 1
  fi

  if has_step kvlong; then   # minimal long-context repro: one ~22K-token request
    step "[$v] kv_probe single long request (22000 tokens)"
    timeout 900 python3 scripts/kv_probe.py http://localhost:$PORT --len 22000 --levels 1 \
        --out $V/kv_long.jsonl > $V/kv_long.log 2>&1
    rc=$?
    echo "exit $rc $(cat $V/kv_long.jsonl 2>/dev/null | cut -c1-200)" >> $S
    after_step $v "kv_probe long request" $rc || return 1
  fi
  if has_step kvconc; then   # graph-hang repro: concurrent long prefill + decode
    step "[$v] kv_probe concurrent 22000-token requests x 2,4 (512 new tokens each)"
    timeout 900 python3 scripts/kv_probe.py http://localhost:$PORT --len 22000 --levels 2,4 \
        --max-tokens 512 --out $V/kv_conc.jsonl > $V/kv_conc.log 2>&1
    rc=$?
    echo "exit $rc $(cat $V/kv_conc.jsonl 2>/dev/null | cut -c1-200)" >> $S
    after_step $v "kv_probe concurrent" $rc || return 1
  fi
  if has_step kvcap; then   # capacity: all KV_LEVELS contexts resident at once
    step "[$v] kv_probe capacity (${KV_LEN:-60000} tokens x ${KV_CAP_LEVELS:-16}, ${KV_MAX_TOKENS:-2048} new tokens)"
    timeout 1500 python3 scripts/kv_probe.py http://localhost:$PORT --len ${KV_LEN:-60000} \
        --levels ${KV_CAP_LEVELS:-16} --max-tokens ${KV_MAX_TOKENS:-2048} --require-resident \
        --out $V/kv_cap.jsonl > $V/kv_cap.log 2>&1
    rc=$?
    echo "exit $rc $(cat $V/kv_cap.jsonl 2>/dev/null | cut -c1-260)" >> $S
    after_step $v "kv_probe capacity" $rc || return 1
  fi
  if has_step agents; then run_agents $V; after_step $v agents 0 || return 1; fi
  if has_step kv; then
  step "[$v] kv_probe (${KV_LEN:-60000}-token contexts x ${KV_LEVELS:-1,16})"
  python3 scripts/kv_probe.py http://localhost:$PORT --len ${KV_LEN:-60000} --levels ${KV_LEVELS:-1,16} \
      --out $V/kv_probe.jsonl > $V/kv_probe.log 2>&1
  rc=$?
  cat $V/kv_probe.jsonl 2>/dev/null | cut -c1-200 >> $S
  after_step $v kv_probe $rc || return 1
  fi

  curl -sf -m 10 localhost:$PORT/metrics > $V/metrics.txt || fail "[$v] /metrics (curl exit $?)"
  grep -E "^vllm:(prefix_cache_(hits|queries)_total|num_preemptions_total)" $V/metrics.txt >> $S
  stop_server
}

after_step() {  # $1 = variant, $2 = step, $3 = its exit code. Counts a non-zero exit; if the server died
                # or stops answering /health, the variant fails and stops here (return 1).
  (( $3 )) && fail "[$1] $2 (exit $3)"
  kill -0 $SPID 2>/dev/null && curl -sf -m 60 localhost:$PORT/health >/dev/null 2>&1 && return 0
  fail "[$1] SERVER DIED during $2 (see $1/serve.log)"
  stop_server
  return 1
}

server_is_ours() {  # every process listening on $PORT is in the session that setsid made for our server
  local pids=($(ss -Hltnp "sport = :$PORT" 2>/dev/null | grep -o 'pid=[0-9]*' | cut -d= -f2 | sort -u)) p
  (( ${#pids} )) || return 1   # nothing, or only other users' processes (ss shows their pids to root only)
  for p in $pids; do [[ $(ps -o sid= -p $p | tr -d ' ') == $SPID ]] || return 1; done
}

stop_server() {  # bounded: SIGTERM the server's process group, SIGKILL after 60 s
  kill -TERM -- -$SPID 2>/dev/null
  local i; for i in {1..30}; do kill -0 -- -$SPID 2>/dev/null || break; sleep 2; done
  if kill -0 -- -$SPID 2>/dev/null; then
    echo "server group $SPID ignored SIGTERM for 60 s; SIGKILL" | tee -a $S
    kill -KILL -- -$SPID 2>/dev/null; sleep 5
  fi
  pkill -KILL -s $SPID 2>/dev/null   # stragglers that left the group: only this server's session, never others'
  sleep 20   # let oneCCL/Level Zero release the devices
}

run_agents() {  # $1 = variant dir
  local V=$1
  PROMPT="Use the Bash tool to run: python3 -c 'print(17*23)'. Then reply with only the number it printed."
  export PATH=$HOME/.nvm/versions/node/v24.14.1/bin:$PATH
  mkdir -p /tmp/ergo_agent /tmp/ergo_cc_home
  if command -v openclaude >/dev/null; then
    step "agent: OpenClaude (chat completions)"
    ( cd /tmp/ergo_agent && echo "$PROMPT" | timeout 300 env CLAUDE_CODE_USE_OPENAI=1 \
        OPENAI_BASE_URL=http://localhost:$PORT/v1 OPENAI_API_KEY=x OPENAI_MODEL=ergo \
        openclaude -p --bare --output-format json --no-session-persistence \
        --permission-mode bypassPermissions --tools Bash ) > $V/agent_openclaude.json 2> $V/agent_openclaude.err
    echo "exit $? $(head -c 300 $V/agent_openclaude.json)" >> $S
  fi
  local CC=$(readlink -f $HOME/.local/bin/claude 2>/dev/null)
  if [[ -x $CC ]]; then
    step "agent: Claude Code (anthropic messages)"
    ( cd /tmp/ergo_agent && timeout 300 env HOME=/tmp/ergo_cc_home \
        ANTHROPIC_BASE_URL=http://localhost:$PORT ANTHROPIC_API_KEY=x ANTHROPIC_MODEL=ergo \
        ANTHROPIC_DEFAULT_HAIKU_MODEL=ergo ANTHROPIC_DEFAULT_SONNET_MODEL=ergo \
        ANTHROPIC_DEFAULT_OPUS_MODEL=ergo ANTHROPIC_SMALL_FAST_MODEL=ergo \
        CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1 DISABLE_TELEMETRY=1 DISABLE_AUTOUPDATER=1 \
        $CC -p "$PROMPT" --output-format json --allowedTools Bash --dangerously-skip-permissions \
    ) > $V/agent_claude_code.json 2> $V/agent_claude_code.err
    echo "exit $? $(head -c 300 $V/agent_claude_code.json)" >> $S
  fi
}

VARIANTS=(${=VARIANTS:-eager})
for v in $VARIANTS; do
  unset ERGO_PYTHON   # only the `installed` variant sets it
  VENV=()             # env settings for this variant's server only (env(1) assignments)
  case $v in
    eager)        ERGO_GRAPHS=0; EXTRA=(); STEPS="probe kv";;
    fp8kv)        ERGO_GRAPHS=0; EXTRA=(--kv-cache-dtype fp8); STEPS="probe kv";;
    graphs)       ERGO_GRAPHS=1; EXTRA=(); STEPS="probe bench kv";;
    graphs_long)  ERGO_GRAPHS=1; EXTRA=(); STEPS="probe kvlong";;   # long-context hang repro
    graphs_cc)    ERGO_GRAPHS=1; EXTRA=(--enable-log-requests); STEPS="kvconc agents";;  # concurrency + Claude Code repro
    eager_conc)   ERGO_GRAPHS=0; EXTRA=(); STEPS="kvconc";;          # control for graphs_cc
    eager_cap)    ERGO_GRAPHS=0; EXTRA=(); STEPS="kvcap";;
    fp8_cap)      ERGO_GRAPHS=0; EXTRA=(--kv-cache-dtype fp8); STEPS="kvcap";;
    installed)    ERGO_GRAPHS=0; EXTRA=(); STEPS="probe"   # pip-installed plugin, no PYTHONPATH
                  export ERGO_PYTHON=${ERGO_VENV:-$HOME/.venvs/ergo-plugin}/bin/python;;
    graphs_fp8kv) ERGO_GRAPHS=1; EXTRA=(--kv-cache-dtype fp8); STEPS="probe kv";;
    *) fail "unknown variant $v"; continue;;
  esac
  export ERGO_GRAPHS
  run_variant $v
done
if (( ${#FAILED} )); then
  step "JOB FAILED: ${(j:; :)FAILED}"
  exit 1
fi
step "JOB DONE"
