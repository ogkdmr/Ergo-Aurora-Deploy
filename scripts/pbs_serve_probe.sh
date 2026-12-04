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

run_variant() {  # $1 = variant name; uses ERGO_GRAPHS, EXTRA and STEPS
  local v=$1 V=$OUT/$1; mkdir -p $V
  step "[$v] vllm serve (ERGO_GRAPHS=$ERGO_GRAPHS ${EXTRA[*]})"
  PORT=$PORT setsid scripts/serve_ergo.sh $EXTRA > $V/serve.log 2>&1 &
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
  if has_step toolcall; then toolcall_steps $v $V || return 1; fi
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

# Variant toolcall (#20): scripts/toolcall_probe.py samples the agent request set (scripts/data/
# toolcall_requests.jsonl: OpenClaude, Codex and Claude Code, turn 1 and the turn after a tool result) at the
# harnesses' sampling, up to TOOLCALL_N (500) times each, TOOLCALL_PARALLEL (64) at a time, for at most
# TOOLCALL_BUDGET (720) s, keeping the raw output ids; TOOLCALL_ARGS adds probe options (e.g. --ctrl-logprobs).
# Then it classifies them and replays them through the parser (toolcall_classes.txt, toolcall_report.json; about
# 0.05 s per output, at most TOOLCALL_CLASSIFY_TIMEOUT s; rerun `classify` offline if it ran out). A failed probe
# or classification fails the job; the classes are findings. `toolcall` serves with strict thinking, the default;
# `toolcall_nostrict` serves without it (ERGO_STRICT_THINKING=0), as job 9160006 did. Strict thinking should take
# no_ctrl2 and ctrl3_in_reasoning to 0; its risk is reasoning that runs into max_tokens (finish=length, truncated).
toolcall_steps() {  # $1 = variant, $2 = its dir; 1 if the server died
  local v=$1 V=$2 budget=${TOOLCALL_BUDGET:-720}
  step "[$v] toolcall_probe run (n ${TOOLCALL_N:-500} per request, ${TOOLCALL_PARALLEL:-64} at a time, ${budget} s)"
  timeout $(( budget + 900 )) python3 scripts/toolcall_probe.py run http://localhost:$PORT --n ${TOOLCALL_N:-500} \
      --parallel ${TOOLCALL_PARALLEL:-64} --time-budget $budget ${=TOOLCALL_ARGS} --out $V/toolcall_raw.jsonl \
      > $V/toolcall_run.log 2>&1
  local rc=$?
  { echo "[$v] ERGO_STRICT_THINKING=$ERGO_STRICT_THINKING"
    grep -m1 -o "Ergo strict thinking: .*" $V/serve.log || echo "[$v] the server logged no strict thinking"; } >> $S
  grep -E "^(WARNING|done)|: [0-9]+ outputs" $V/toolcall_run.log | cut -c1-200 >> $S
  grep -c "^ERROR" $V/toolcall_run.log | sed 's/^/request errors: /' >> $S
  after_step $v "toolcall probe" $rc || return 1
  grep -q '"type": "output"' $V/toolcall_raw.jsonl 2>/dev/null || { echo "[$v] no raw outputs to classify" >> $S; return 0; }
  step "[$v] toolcall_probe classify"
  PYTHONPATH=$REPO/plugin${PYTHONPATH:+:$PYTHONPATH} timeout ${TOOLCALL_CLASSIFY_TIMEOUT:-900} python3 \
      scripts/toolcall_probe.py classify $V/toolcall_raw.jsonl --json $V/toolcall_report.json > $V/toolcall_classes.txt 2>&1
  rc=$?
  sed -n '/^classified/,/^## examples/p' $V/toolcall_classes.txt | grep -v '^## examples' | cut -c1-240 >> $S
  (( rc )) && fail "[$v] toolcall classify (exit $rc, see $v/toolcall_classes.txt)"
  return 0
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
STRICT=${ERGO_STRICT_THINKING:-1}   # the job's choice (qsub -v ERGO_STRICT_THINKING=0); toolcall_nostrict turns it off
for v in $VARIANTS; do
  unset ERGO_PYTHON   # only the `installed` variant sets it
  export ERGO_STRICT_THINKING=$STRICT
  case $v in
    eager)        ERGO_GRAPHS=0; EXTRA=(); STEPS="probe kv";;
    fp8kv)        ERGO_GRAPHS=0; EXTRA=(--kv-cache-dtype fp8); STEPS="probe kv";;
    graphs)       ERGO_GRAPHS=1; EXTRA=(); STEPS="probe bench kv";;
    graphs_long)  ERGO_GRAPHS=1; EXTRA=(); STEPS="probe kvlong";;   # long-context hang repro
    graphs_cc)    ERGO_GRAPHS=1; EXTRA=(--enable-log-requests); STEPS="kvconc agents";;  # concurrency + Claude Code repro
    eager_conc)   ERGO_GRAPHS=0; EXTRA=(); STEPS="kvconc";;          # control for graphs_cc
    eager_cap)    ERGO_GRAPHS=0; EXTRA=(); STEPS="kvcap";;
    fp8_cap)      ERGO_GRAPHS=0; EXTRA=(--kv-cache-dtype fp8); STEPS="kvcap";;
    toolcall)     ERGO_GRAPHS=0; EXTRA=(); STEPS="toolcall";;     # raw tool-call outputs and their parse (#20)
    toolcall_nostrict) ERGO_GRAPHS=0; EXTRA=(); STEPS="toolcall"; ERGO_STRICT_THINKING=0;;   # as job 9160006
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
