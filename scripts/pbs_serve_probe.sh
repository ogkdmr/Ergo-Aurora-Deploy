#!/bin/zsh
#PBS -l select=1:ncpus=64
#PBS -l walltime=1:00:00
#PBS -l filesystems=home:flare
#PBS -q debug
#PBS -N ergo_serve
#PBS -j oe
# End-to-end serving check for agent harnesses (issues #2, #3, #6, #7, #15, #16, #17).
# Submit from the repo root:
#   qsub -A <project> -v VARIANTS="eager graphs graphs_fp8kv",TESTS=1,AGENTS=1 scripts/pbs_serve_probe.sh
#   qsub -A <project> -v VARIANTS=quality,AGENTS=0 scripts/pbs_serve_probe.sh   # needles, numerics: BF16 vs FP8 KV
#   qsub -A <project> -v VARIANTS=agent_bench,TESTS=0,AGENTS=0 scripts/pbs_serve_probe.sh   # agent workload
#   qsub -A <project> -v VARIANTS=nanhunt,TESTS=0,AGENTS=0 scripts/pbs_serve_probe.sh   # where NaNs enter (#20)
#   qsub -A <project> -v VARIANTS=hfref,TESTS=0,AGENTS=0 scripts/pbs_serve_probe.sh   # vLLM vs transformers' Ergo
# Per variant: `vllm serve` (scripts/serve_ergo.sh) -> per-protocol probe (scripts/probe_api.py)
# -> ExaForge tool-call smoke -> [headless agents, first variant only, AGENTS=1] -> ExaForge
# shared-prefix load test (BENCH_LEVELS) -> long-context KV probe (scripts/kv_probe.py,
# KV_LEN x KV_LEVELS) -> prefill TTFT -> quality run and comparison -> needle grid (scripts/needle_probe.py,
# scripts/quality_probe.py) -> agent workload (scripts/agent_bench.py) -> /metrics snapshot; each variant
# runs its STEPS of these. A variant whose server dies is skipped.
# Variants: eager | fp8kv (--kv-cache-dtype fp8) | graphs (XPU decode graphs) |
#   graphs_long (graphs + one ~22K-token request: the long-context hang repro) | graphs_fp8kv |
#   graphs_cc (graphs + concurrent 22K requests + Claude Code, request logging on) | eager_conc |
#   eager_cap / fp8_cap (KV capacity: KV_CAP_LEVELS contexts held resident, KV_MAX_TOKENS each) |
#   installed (serve with a pip-installed plugin from ERGO_VENV, default ~/.venvs/ergo-plugin) |
#   quality_bf16 / quality_fp8 (#7, #17, #6: prefill TTFT at PREFILL_LENS, the quality run, then the needle
#   grid NEEDLE_LENGTHS x NEEDLE_DEPTHS; ERGO_MAX_MODEL_LEN defaults to 131072) | quality_torch (the quality
#   run on the torch path, ERGO_TRITON=0) | quality (= quality_bf16 quality_fp8: 35-45 min; pass AGENTS=0) |
#   needle_long (the needle grid alone at ERGO_MAX_MODEL_LEN, default Ergo's full 1048576; e.g.
#   NEEDLE_LENGTHS=256k,512k,1000k NEEDLE_DEPTHS=0.5 NEEDLE_TIMEOUT=2700) |
#   nanhunt_triton / nanhunt_torch (#20: ERGO_NAN_CHECK=1 servers, Triton kernels on / ERGO_TRITON=0, at 131072 tokens;
#   right after startup, scripts/nan_probe.py sends the quality prompt set in NANHUNT_PASSES (default
#   c16x2,c1x1,c24x2,c8x2: 16 at once twice, one at a time, ...) with logprobs and NANHUNT_MAX_TOKENS (96), counts the
#   HTTP 400 NaN responses per prompt and pass, and summarizes the server's ERGO_NAN reports (nanhunt.txt).
#   ERGO_NAN_REPLAY=NANHUNT_REPLAY (1: rerun each kernel and compare bit for bit). No request starts after
#   NANHUNT_DEADLINE (780 s) or after this server's share of NANHUNT_BUDGET (3300 s for the whole job, counted from
#   the job's start) | nanhunt (= nanhunt_triton nanhunt_torch: ~50 min; pass TESTS=0 AGENTS=0).
#   hfref_bf16 / hfref_fp32head (#6: before any server starts, transformers' Ergo runs the real checkpoint on tile 0
#   alone, scripts/hf_reference_logits.py with HFREF_PYTHON (default the ergo-ref venv), ~10-15 min, at most
#   HFREF_TIMEOUT 1500 s. Then each server's prompt logprobs for the same token ids are compared with it: top-1
#   agreement and |dlogprob| per prompt. hfref_fp32head serves FP32 logits, --hf-overrides '{"head_dtype":"float32"}';
#   HFREF_REFERENCE=<an earlier job's hfref/hf_ref.json> skips the reference step) |
#   hfref (= hfref_bf16 hfref_fp32head: ~35 min; pass TESTS=0 AGENTS=0).
#   A quality variant compares its run with the baseline run QUALITY_BASE (default: this job's
#   quality_bf16), which runs twice for the run-to-run noise floor unless QUALITY_NOISE=0. |
#   agent_bench / agent_bench_fp8 (#15, #16: BF16 / FP8 KV; scripts/agent_bench.py runs AGENT_LEVELS concurrent
#   coding-agent sessions, default "8 16 32 64" (spaces: qsub -v splits on commas), AGENT_BUDGET s per level
#   (540), workload seed AGENT_SEED (1); more agent_bench.py flags in AGENT_ARGS. The server runs at
#   ERGO_MAX_MODEL_LEN 131072, as Aegis's 2-node config does, and reports each request's cached tokens and
#   timings. With TESTS=0,AGENTS=0: ~8 min to start, then 4 x 9 min, so ~47 min in all).
# Results: logs/serve/<jobid>/<variant>/ (summary.txt at the top level first).
# Exit status: 1 if the tests failed, a variant's server died or stopped answering during any step, a
# probe step (API probe, ExaForge smoke or bench, KV probe, needle, quality, agent or NaN probe, hfref
# comparison) exited non-zero, the transformers reference failed, a quality comparison had nothing to
# compare, or a variant is unknown (all listed at the end of summary.txt); the agents' exit codes are only
# recorded, and so are failed needles, DRIFT verdicts and NaN responses (findings, not broken steps). PORT
# (8000) is the port.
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

  if has_step nanhunt; then nanhunt_steps $v $V || return 1; fi   # first: right after startup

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
  if has_step prefill; then   # TTFT at bench.py's prefill lengths (#7), through the server: one request each
    step "[$v] prefill TTFT (needle_probe at ${PREFILL_LENS:-2048,8192,16000} tokens)"
    timeout 900 python3 scripts/needle_probe.py http://localhost:$PORT --lengths ${PREFILL_LENS:-2048,8192,16000} \
        --depths 0.5 --seed ${NEEDLE_SEED:-1} --out $V/prefill.jsonl > $V/prefill.log 2>&1
    rc=$?
    grep -v '^#' $V/prefill.log | tail -n 8 | cut -c1-160 >> $S
    after_step $v "prefill TTFT" $rc || return 1
  fi
  # before the needle grid: should a 128K-token request take the server down, the comparison data is saved
  if has_step quality; then quality_steps $v $V || return 1; fi
  if has_step needle; then    # long-context retrieval (#7, #17): lengths x depths, one request at a time
    step "[$v] needle grid (${NEEDLE_LENGTHS:-8k,32k,128k} tokens x depths ${NEEDLE_DEPTHS:-0.1,0.5,0.9})"
    timeout ${NEEDLE_TIMEOUT:-1200} python3 scripts/needle_probe.py http://localhost:$PORT \
        --lengths ${NEEDLE_LENGTHS:-8k,32k,128k} --depths ${NEEDLE_DEPTHS:-0.1,0.5,0.9} --seed ${NEEDLE_SEED:-1} \
        --out $V/needle.jsonl > $V/needle.log 2>&1
    rc=$?
    grep -v '^#' $V/needle.log | tail -n 30 | cut -c1-160 >> $S
    after_step $v "needle probe" $rc || return 1
  fi
  if has_step agentbench; then   # agent workload (#15, #16): concurrent multi-turn sessions with tools, per level
    local levels=${${AGENT_LEVELS:-8 16 32 64}// /,} budget=${AGENT_BUDGET:-540}
    local -a nlev=(${(s:,:)levels})   # an array: ${#...} of a one-element split counts its characters
    step "[$v] agent_bench (sessions $levels, $budget s per level${AGENT_ARGS:+, $AGENT_ARGS})"
    # the bench stops each level at its budget; this bound (plus settling and the JIT warmup) only catches a hang
    timeout $(( ${#nlev} * (budget + 90) + 300 )) python3 scripts/agent_bench.py http://localhost:$PORT \
        --levels $levels --budget $budget --seed ${AGENT_SEED:-1} ${=AGENT_ARGS} --out $V/agent_bench.jsonl \
        > $V/agent_bench.log 2>&1
    rc=$?
    sed -n '/^sessions  turns/,/^$/p; /^sessions  context/,/^$/p; /^agent_bench:/p' $V/agent_bench.log \
        | cut -c1-200 >> $S
    after_step $v "agent_bench" $rc || return 1
  fi

  if has_step hfref; then   # this server's prompt logprobs for the reference's token ids vs transformers' (#6)
    step "[$v] hfref: prompt logprobs vs the transformers reference ${HFREF:t}"
    timeout ${HFREF_COMPARE_TIMEOUT:-600} python3 scripts/hf_reference_logits.py --reference $HFREF \
        --endpoint http://localhost:$PORT --out $V/hf_vs_vllm.json > $V/hf_vs_vllm.log 2>&1
    rc=$?
    grep -v '^wrote' $V/hf_vs_vllm.log | tail -n 12 | sed "s/^/[$v] /" | cut -c1-200 >> $S
    tail -n 1 $V/hf_vs_vllm.log | cut -c1-200 >> $S
    after_step $v "hfref comparison" $rc || return 1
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

quality_steps() {  # $1 = variant, $2 = its dir. The quality run, then: on the baseline (this job's quality_bf16,
                   # unless QUALITY_BASE names a run), a rerun and run-vs-rerun, the noise floor; elsewhere,
                   # baseline vs this run (with that floor when the baseline has one). 1 if the server died.
  local v=$1 V=$2 base=${QUALITY_BASE:-$OUT/quality_bf16/quality.jsonl}
  quality_run $v $V quality || return 1
  if [[ -z $QUALITY_BASE && $v == quality_bf16 ]]; then
    [[ ${QUALITY_NOISE:-1} == 1 ]] || return 0
    quality_run $v $V quality_rerun || return 1
    quality_compare $v $V/quality_noise.txt $V/quality.jsonl $V/quality_rerun.jsonl
  elif [[ -f $base ]]; then
    local noise=(); [[ -f ${base:h}/quality_rerun.jsonl ]] && noise=(--noise ${base:h}/quality_rerun.jsonl)
    quality_compare $v $V/quality_compare.txt $base $V/quality.jsonl $noise
  else
    echo "[$v] no quality baseline to compare with: $base is missing (set QUALITY_BASE)" | tee -a $S
  fi
}

quality_run() {  # $1 = variant, $2 = its dir, $3 = the run's name (its .jsonl and .log); 1 if the server died
  step "[$1] quality run $3 (scripts/data/quality_prompts.jsonl, ${QUALITY_MAX_TOKENS:-128} greedy tokens each)"
  timeout ${QUALITY_TIMEOUT:-1200} python3 scripts/quality_probe.py run http://localhost:$PORT --label $1${3#quality} \
      --max-tokens ${QUALITY_MAX_TOKENS:-128} --out $2/$3.jsonl > $2/$3.log 2>&1
  local rc=$?
  tail -n 1 $2/$3.log | cut -c1-200 >> $S
  after_step $1 "quality run $3" $rc
}

quality_compare() {  # $1 = variant, $2 = report file, then quality_probe.py compare's arguments. Counts only a
                     # broken comparison (exit 1: nothing comparable); a DRIFT verdict is a finding, not a failure.
  local v=$1 f=$2; shift 2
  step "[$v] quality compare A=${1:h:t}/${1:t} B=${2:h:t}/${2:t} -> ${f:t}"
  python3 scripts/quality_probe.py compare "$@" --json ${f:r}.json > $f 2>&1
  local rc=$?
  grep -E '^(WARNING|compared|exact match|\|dlogprob\||divergences|noise floor|verdict)' $f | cut -c1-240 >> $S
  (( rc )) && fail "[$v] quality compare ${f:t} (exit $rc)"
  return 0
}

nanhunt_steps() {  # $1 = variant, $2 = its dir. The NaN probe right after startup (nan.jsonl, nan.log), then the
                   # server's ERGO_NAN reports matched with its NaN responses (nanhunt.txt; the raw lines in
                   # ergo_nan.log). 1 if the server died.
  local v=$1 V=$2 passes=${NANHUNT_PASSES:-c16x2,c1x1,c24x2,c8x2} deadline=$(nanhunt_deadline $1)
  step "[$v] nan probe (passes $passes, ${NANHUNT_MAX_TOKENS:-96} tokens, no new request after $deadline s)"
  timeout $(( deadline + 180 )) python3 scripts/nan_probe.py run http://localhost:$PORT --label $v --passes $passes \
      --max-tokens ${NANHUNT_MAX_TOKENS:-96} --deadline-s $deadline --out $V/nan.jsonl > $V/nan.log 2>&1
  local rc=$?
  grep -E "^(pass |nan failures|nan probe)" $V/nan.log | cut -c1-240 >> $S
  grep -h "ERGO_NAN" $V/serve.log > $V/ergo_nan.log
  python3 scripts/nan_probe.py reports $V/serve.log --requests $V/nan.jsonl > $V/nanhunt.txt 2>&1
  local reports_rc=$?
  head -n 20 $V/nanhunt.txt | cut -c1-400 >> $S
  (( reports_rc )) && fail "[$v] nan_probe.py reports (exit $reports_rc, see $v/nanhunt.txt)"
  after_step $v "nan probe" $rc
}

nanhunt_deadline() {  # $1 = variant: its probe's seconds, NANHUNT_DEADLINE (780) or less, so that the job ends within
                      # NANHUNT_BUDGET (3300 s from its start): every nanhunt server still to go needs a start (~540 s)
                      # and an equal share, and each one a drain and a stop (~210 s)
  local i=${VARIANTS[(ie)$1]} after
  after=${#${(M)VARIANTS[i+1,-1]:#nanhunt*}}
  local share=$(( (${NANHUNT_BUDGET:-3300} - SECONDS - 210 * (after + 1) - 540 * after) / (after + 1) ))
  (( share > ${NANHUNT_DEADLINE:-780} )) && share=${NANHUNT_DEADLINE:-780}
  (( share < 60 )) && share=60
  echo $share
}

hfref_reference() {  # once, before any server starts: transformers' Ergo on tile 0 with nothing else on the node
                     # (#6), writing $HFREF; read-bound, ~10-15 min. On failure the hfref servers are skipped.
  mkdir -p $OUT/hfref
  step "hfref: transformers reference on tile 0, before any server (timeout ${HFREF_TIMEOUT:-1500} s)"
  timeout ${HFREF_TIMEOUT:-1500} env ZE_AFFINITY_MASK=0 ${HFREF_PYTHON:-$HOME/.venvs/ergo-ref/bin/python} \
      scripts/hf_reference_logits.py --top-k ${HFREF_TOP_K:-5} --out $HFREF > $OUT/hfref/hf_ref.log 2>&1
  local rc=$?
  grep -E "^(embeddings|layer 63|total|wrote)" $OUT/hfref/hf_ref.log | cut -c1-200 >> $S
  if (( rc )) || [[ ! -s $HFREF ]]; then
    fail "hfref reference (exit $rc, see hfref/hf_ref.log)"
    rm -f $HFREF
  fi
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
# or classification fails the job; the classes are findings.
toolcall_steps() {  # $1 = variant, $2 = its dir; 1 if the server died
  local v=$1 V=$2 budget=${TOOLCALL_BUDGET:-720}
  step "[$v] toolcall_probe run (n ${TOOLCALL_N:-500} per request, ${TOOLCALL_PARALLEL:-64} at a time, ${budget} s)"
  timeout $(( budget + 900 )) python3 scripts/toolcall_probe.py run http://localhost:$PORT --n ${TOOLCALL_N:-500} \
      --parallel ${TOOLCALL_PARALLEL:-64} --time-budget $budget ${=TOOLCALL_ARGS} --out $V/toolcall_raw.jsonl \
      > $V/toolcall_run.log 2>&1
  local rc=$?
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
VARIANTS=(${VARIANTS/#%quality/quality_bf16 quality_fp8}); VARIANTS=(${=VARIANTS})   # the `quality` pair
# agent_bench servers report per request its cached prompt tokens (the prefix reuse of each turn) and its queue
# and prefill times; neither changes how the server schedules or computes
AGENT_SERVE=(--enable-prompt-tokens-details --enable-per-request-metrics)
VARIANTS=(${VARIANTS/#%nanhunt/nanhunt_triton nanhunt_torch}); VARIANTS=(${=VARIANTS})   # the `nanhunt` pair
VARIANTS=(${VARIANTS/#%hfref/hfref_bf16 hfref_fp32head}); VARIANTS=(${=VARIANTS})   # the `hfref` pair
VARIANTS=(${VARIANTS/#%headbench/bench_bf16head bench_fp32head}); VARIANTS=(${=VARIANTS})   # the `headbench` pair
HFREF=${HFREF_REFERENCE:-$OUT/hfref/hf_ref.json}   # the transformers reference: this job's, or an earlier job's
if (( ${VARIANTS[(I)hfref*]} )); then   # before any server: the reference needs a tile to itself
  if [[ -z $HFREF_REFERENCE ]]; then
    hfref_reference
  elif [[ -s $HFREF ]]; then
    echo "hfref: the transformers reference is $HFREF (HFREF_REFERENCE)" | tee -a $S
  else
    fail "hfref: HFREF_REFERENCE=$HFREF is missing or empty"
  fi
fi
for v in $VARIANTS; do
  unset ERGO_PYTHON   # only the `installed` variant sets it
  VENV=()             # env settings for this variant's server only (env(1) assignments)
  QLEN=ERGO_MAX_MODEL_LEN=${ERGO_MAX_MODEL_LEN:-131072}   # the quality variants' default: 128K needles fit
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
    installed)    ERGO_GRAPHS=0; EXTRA=(); STEPS="probe"   # pip-installed plugin, no PYTHONPATH
                  export ERGO_PYTHON=${ERGO_VENV:-$HOME/.venvs/ergo-plugin}/bin/python;;
    graphs_fp8kv) ERGO_GRAPHS=1; EXTRA=(--kv-cache-dtype fp8); STEPS="probe kv";;
    quality_bf16) ERGO_GRAPHS=0; EXTRA=(); STEPS="prefill needle quality"; VENV=($QLEN);;   # also the baseline
    quality_fp8)  ERGO_GRAPHS=0; EXTRA=(--kv-cache-dtype fp8); STEPS="prefill needle quality"; VENV=($QLEN);;
    quality_torch) ERGO_GRAPHS=0; EXTRA=(); STEPS="quality"; VENV=($QLEN ERGO_TRITON=0);;  # Triton vs torch ops
    needle_long)  ERGO_GRAPHS=0; EXTRA=(); STEPS="needle"   # largest single context (#7): Ergo's full 1M
                  VENV=(ERGO_MAX_MODEL_LEN=${ERGO_MAX_MODEL_LEN:-1048576});;   # e.g. NEEDLE_LENGTHS=256k,512k,1000k
    agent_bench)  ERGO_GRAPHS=0; EXTRA=($AGENT_SERVE); STEPS="agentbench"; VENV=($QLEN);;   # 1-node baseline (#15)
    agent_bench_fp8) ERGO_GRAPHS=0; EXTRA=(--kv-cache-dtype fp8 $AGENT_SERVE); STEPS="agentbench"; VENV=($QLEN);;
    nanhunt_triton|nanhunt_torch)   # where NaNs enter (#20): every stage checked (plugin/vllm_ergo_xpu/nan_check.py)
                  ERGO_GRAPHS=0; EXTRA=(); STEPS="nanhunt"
                  VENV=($QLEN ERGO_NAN_CHECK=1 ERGO_NAN_REPLAY=${NANHUNT_REPLAY:-1} ERGO_NAN_DUMP=$OUT/$v/nan_dump)
                  [[ $v == nanhunt_torch ]] && VENV+=(ERGO_TRITON=0) || VENV+=(ERGO_TRITON=1);;   # never the shell's
    hfref_bf16)   ERGO_GRAPHS=0; EXTRA=(); STEPS="hfref";;   # #6: vs transformers' Ergo, the plugin's BF16 logits
    hfref_fp32head) ERGO_GRAPHS=0; EXTRA=(--hf-overrides '{"head_dtype":"float32"}'); STEPS="hfref";;   # FP32 logits
    # What FP32 logits cost in decode and prefill: the same serving bench with BF16 and with FP32 logits
    # (VARIANTS=headbench runs both; BENCH_LEVELS as for `graphs`).
    bench_bf16head) ERGO_GRAPHS=0; EXTRA=(); STEPS="bench";;
    bench_fp32head) ERGO_GRAPHS=0; EXTRA=(--hf-overrides '{"head_dtype":"float32"}'); STEPS="bench";;
    *) fail "unknown variant $v"; continue;;
  esac
  if [[ $STEPS == hfref && ! -s $HFREF ]]; then
    echo "[$v] skipped: no transformers reference" | tee -a $S
    continue
  fi
  export ERGO_GRAPHS
  run_variant $v
done
if (( ${#FAILED} )); then
  step "JOB FAILED: ${(j:; :)FAILED}"
  exit 1
fi
step "JOB DONE"
