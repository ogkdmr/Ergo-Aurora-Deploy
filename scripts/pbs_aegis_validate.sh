#!/bin/zsh
#PBS -l select=1:ncpus=64
#PBS -l walltime=1:00:00
#PBS -l filesystems=home:flare
#PBS -q debug
#PBS -N ergo_aegis
#PBS -j oe
# Validate launching Ergo through Aegis (MPI-broadcast staging, then vllm serve), unattended.
# Submit from the repo root:
#   qsub -A <project> [-v AEGIS_ENV=<env>,AEGIS_CONFIG=<yaml>,EXAFORGE=<repo>,SERVED=<name>] scripts/pbs_aegis_validate.sh
# Steps: `aegis launch` in this allocation -> on EVERY endpoint at once, ExaForge `vllm_probe.py
# smoke` (plus, for Ergo, scripts/probe_api.py and `--expect-reasoning`) -> optional checks below
# -> shutdown. The job exits 1 if any probe or check fails, or if fewer endpoints come up than
# the config's instances (EXPECT=<n> overrides that count).
# KVCAP=1 adds a KV-capacity probe (KV_LEN, KV_CAP_LEVELS, KV_MAX_TOKENS) on the first endpoint.
# BENCH=1 then runs the agent workload, scripts/agent_bench.py (issues #15, #16), on the first endpoint, as
# pbs_serve_probe.sh's agent_bench variant does on one node: AGENT_LEVELS concurrent sessions (default
# "8 16 32 64"), AGENT_BUDGET s per level (540), workload seed AGENT_SEED (1), other flags in AGENT_ARGS.
# SWARM=1 runs ExaForge's toy swarm from this node with every endpoint as a BASE_URL, once per
# harness in SWARM_HARNESSES (default openclaude; also claude_code, and codex pi hermes, whose
# adapters need an EXAFORGE checkout with ExaForge PR #25: its main once that merges):
# SWARM_ITEMS tasks (default 4 per endpoint) at SWARM_K agents at once (default 2 per endpoint).
# A harness passes when every task ends with an answer and every endpoint served one (given at
# least as many tasks as endpoints); wrong answers (the task's check failed the model's reply)
# are counted but pass, unless SWARM_STRICT=1.
# For multi-node instances submit with -l select=<nodes>, e.g. the 2-node Ergo layout:
#   qsub -l select=2 -v AEGIS_CONFIG=$HOME/wt/aegis-ergo/configs/ergo_2node.yaml,KVCAP=1 ...
#   qsub -l select=2 -v AEGIS_CONFIG=$HOME/wt/aegis-ergo/configs/ergo_2node.yaml,BENCH=1 ...
# and for many endpoints, e.g. ExaForge's 16-node config with a swarm over all of them:
#   qsub -q debug-scaling -l select=16 \
#     -v "AEGIS_CONFIG=<ExaForge>/configs/aegis_configs/ergo_16.yaml,EXAFORGE=<ExaForge>,SWARM=1" ...
# SERVED is the served model name (default ergo). For another model, e.g. the gpt-oss
# regression: -v AEGIS_CONFIG=$HOME/wt/aegis-ergo/configs/gpt_oss_module.yaml,SERVED=openai/gpt-oss-120b
# Results: logs/aegis/<jobid>/ (summary.txt first).
REPO=${PBS_O_WORKDIR:-${0:A:h:h}}
OUT=$REPO/logs/aegis/${PBS_JOBID%%.*}
mkdir -p $OUT && cd $OUT
S=$OUT/summary.txt
AEGIS_ENV=${AEGIS_ENV:-$HOME/.conda/envs/aegis-ergo}
AEGIS_CONFIG=${AEGIS_CONFIG:-$HOME/wt/aegis-ergo/configs/ergo.yaml}
EXAFORGE=${EXAFORGE:-$HOME/wt/exaforge-int}   # a checkout of ExaForge main
PY=$AEGIS_ENV/bin/python
export no_proxy=localhost,127.0.0.1,.hsn.cm.aurora.alcf.anl.gov NO_PROXY=$no_proxy
step() { echo "### $1 $(date +%T)" | tee -a $S; }

# aegis launch drives mpiexec (PALS); a non-login zsh has no Aurora modules (job 9158862
# failed on a missing mpiexec), so load the same environment the instances use.
source $REPO/scripts/env.sh; rehash

step "aegis launch ($AEGIS_CONFIG) on $(sort -u $PBS_NODEFILE 2>/dev/null | wc -l) node(s)"
t0=$SECONDS
$AEGIS_ENV/bin/aegis launch --config $AEGIS_CONFIG --endpoints-file $OUT/endpoints.txt -v \
    > $OUT/aegis_launch.log 2>&1
rc=$?
echo "aegis launch exit=$rc after $((SECONDS - t0)) s" | tee -a $S
# Staging, preflight and readiness; the per-endpoint "not ready" polling is left in the log.
grep -h -E "Staging plan|tmpfs|RAM|Preflight|Staging|Transferred|complete|Linking|healthy|Error|error" \
    $OUT/aegis_launch.log | grep -v "not ready" | cut -c1-200 | head -80 >> $S
grep -h "^\[wait\]" $OUT/aegis_launch.log | tail -1 >> $S
if [[ $rc != 0 || ! -s $OUT/endpoints.txt ]]; then
  echo "no healthy endpoint; see aegis_launch.log and the run dir logs" | tee -a $S
  exit 1
fi
SERVED=${SERVED:-ergo}
EPS=(${(f)"$(grep . $OUT/endpoints.txt)"})
NEP=${#EPS}
# Aegis exits 0 once some instances are healthy; the config says how many should be.
WANT=${EXPECT:-$($PY -c 'import sys
from aegis.config import load_config
print(sum(m.instances for m in load_config(sys.argv[1]).models))' $AEGIS_CONFIG 2>/dev/null)}
echo "endpoints: $NEP of ${WANT:-?} (${EPS[*]})" | tee -a $S
fails=0
if [[ $WANT != <1-> ]] || (( NEP < WANT )); then
  echo "FAIL: $NEP healthy endpoint(s), but the config asks for ${WANT:-an unknown number}" | tee -a $S
  fails=1
fi

# Probe all endpoints at once: about 1.5 min each, so 16 in series would take ~25 min.
probe_one() {   # $1 = HOST:PORT -> $OUT/probe_<tag>.sum (report) and .rc (failure count)
  local EP=$1 tag=${1//[:\/]/_} f=0 rc
  local -a SMOKE=()
  {
    if [[ $SERVED == ergo ]]; then
      echo "### probe_api $EP $(date +%T)"
      $PY $REPO/scripts/probe_api.py http://$EP --out $OUT/probe_api_$tag.json \
          > $OUT/probe_api_$tag.log 2>&1
      rc=$?; (( rc )) && f=$((f + 1))
      grep -E "^(PASS|FAIL)" $OUT/probe_api_$tag.log | cut -c1-150
      echo "exit $rc"
      SMOKE=(--expect-reasoning)
    fi
    echo "### ExaForge vllm_probe smoke $EP ($SERVED ${SMOKE[*]}) $(date +%T)"
    $PY $EXAFORGE/scripts/vllm_probe.py smoke http://$EP $SERVED $SMOKE \
        > $OUT/exaforge_smoke_$tag.log 2>&1
    rc=$?; (( rc )) && f=$((f + 1))
    echo "exit $rc"; tail -6 $OUT/exaforge_smoke_$tag.log
  } > $OUT/probe_$tag.sum 2>&1
  echo $f > $OUT/probe_$tag.rc
}
step "probe $NEP endpoint(s) in parallel"
for EP in $EPS; do probe_one $EP & done
wait
pf=0
for EP in $EPS; do
  tag=${EP//[:\/]/_}
  cat $OUT/probe_$tag.sum >> $S
  f=$(cat $OUT/probe_$tag.rc 2>/dev/null); pf=$((pf + ${f:-1}))   # no .rc: count it failed
done
fails=$((fails + pf))
echo "probe failures: $pf" | tee -a $S

if [[ ${KVCAP:-0} == 1 ]]; then   # KV capacity on the first endpoint (issues #7, #16, #17)
  EP=${EPS[1]}
  step "kv_probe capacity ${KV_LEN:-60000} tokens x ${KV_CAP_LEVELS:-16} on $EP"
  timeout 1500 $PY $REPO/scripts/kv_probe.py http://$EP --len ${KV_LEN:-60000} \
      --levels ${KV_CAP_LEVELS:-16} --max-tokens ${KV_MAX_TOKENS:-2048} \
      --out $OUT/kv_cap.jsonl > $OUT/kv_cap.log 2>&1
  rc=$?; (( rc )) && fails=$((fails + 1))
  echo "exit $rc $(cut -c1-260 $OUT/kv_cap.jsonl 2>/dev/null)" | tee -a $S
  grep -h -E "GPU KV cache size|Maximum concurrency" $OUT/logs/*.out $OUT/logs/*.err 2>/dev/null \
      | sed 's/^.*\] //' | sort -u | head -4 >> $S
fi

if [[ ${BENCH:-0} == 1 ]]; then   # the agent workload on the first endpoint (issues #15, #16)
  EP=${EPS[1]}
  levels=${${AGENT_LEVELS:-8 16 32 64}// /,}; budget=${AGENT_BUDGET:-540}
  nlev=(${(s:,:)levels})   # an array: ${#...} of a one-element split counts its characters
  step "agent_bench on $EP: sessions $levels, $budget s per level${AGENT_ARGS:+, $AGENT_ARGS}"
  # agent_bench.py stops each level at its budget; this bound (plus settling and the JIT warmup) only catches a hang
  timeout $(( ${#nlev} * (budget + 90) + 300 )) $PY $REPO/scripts/agent_bench.py http://$EP \
      --model $SERVED --levels $levels --budget $budget --seed ${AGENT_SEED:-1} ${=AGENT_ARGS} \
      --out $OUT/agent_bench.jsonl > $OUT/agent_bench.log 2>&1
  rc=$?; (( rc )) && fails=$((fails + 1))
  echo "agent_bench exit $rc" | tee -a $S
  sed -n '/^sessions  turns/,/^$/p; /^sessions  context/,/^$/p; /^agent_bench:/p' $OUT/agent_bench.log \
      | cut -c1-200 >> $S
fi

if [[ ${SWARM:-0} == 1 ]]; then   # agents on this node, every endpoint a BASE_URL (ExaForge #19)
  export PATH=$HOME/.nvm/versions/node/v24.14.1/bin:$HOME/.local/bin:$PATH   # the harness CLIs
  SWARM_PY=${SWARM_PY:-$HOME/.conda/envs/exaforge-env/bin/python}
  BUNDLE=$EXAFORGE/examples/toy_echo
  NITEMS=${SWARM_ITEMS:-$((NEP * 4))}
  K=${SWARM_K:-$((NEP * 2))}
  # The toy bundle's words, repeated with fresh ids, so every endpoint gets several tasks.
  [[ $NITEMS == <1-> && $K == <1-> ]] && $PY -c '
import json, sys
words = [json.loads(l)["word"] for l in open(sys.argv[1]) if l.strip()]
for i in range(int(sys.argv[2])):
    print(json.dumps({"id": f"toy-{i + 1:03d}", "word": words[i % len(words)]}))
' $BUNDLE/items.jsonl $NITEMS > $OUT/swarm_items.jsonl
  typeset -aU HARNESSES=(${(s:,:)${SWARM_HARNESSES:-openclaude}// /,})   # -U: once each
  if (( ! ${#HARNESSES} )); then
    echo "FAIL: toy swarm not run: SWARM_HARNESSES=${(q)SWARM_HARNESSES} names no harness" | tee -a $S
    fails=$((fails + 1))
  fi
  ntasks=$(grep -c . $OUT/swarm_items.jsonl 2>/dev/null)
  if [[ $NITEMS != <1-> || $K != <1-> ]] || (( ${ntasks:-0} != NITEMS )); then
    # zero tasks would "pass" without starting an agent
    echo "FAIL: toy swarm not run: SWARM_ITEMS=$NITEMS and SWARM_K=$K must be positive integers" \
         "and the tasks must be generated (see $OUT/swarm_items.jsonl)" | tee -a $S
    fails=$((fails + 1)); HARNESSES=()
  fi
  for h in $HARNESSES; do
    if [[ -e $OUT/swarm_$h ]]; then
      # `exaforge swarm run` resumes an existing --out, whose old records would count here
      echo "FAIL: toy swarm $h not run: $OUT/swarm_$h already exists" | tee -a $S
      fails=$((fails + 1)); continue
    fi
    step "toy swarm $h: $NITEMS tasks, $K at once, over $NEP endpoint(s)"
    bin=()
    [[ $h == hermes ]] && bin=(--harness-bin ${HERMES_BIN:-$HOME/.venvs/hermes-agent/bin/hermes})
    PYTHONPATH=$EXAFORGE/src timeout ${SWARM_TIMEOUT:-900} $SWARM_PY -m exaforge swarm run \
        --bundle $BUNDLE --items $OUT/swarm_items.jsonl --endpoints $OUT/endpoints.txt \
        --model $SERVED --harness $h $bin -k $K --out $OUT/swarm_$h > $OUT/swarm_$h.log 2>&1
    rc=$?
    # Tally the outcomes: answered tasks, quarantined ones, and of those the wrong answers,
    # i.e. "invalid" because the task's check failed the answer. ExaForge's runner also marks
    # "the harness returned no answer" and a crashing check invalid; those count as failed.
    # Endpoints that served a task are counted too: the scheduler skips an endpoint that fails
    # its preflight, and could favour some, so the run must show every endpoint at work.
    read ok bad inv used <<< "$($PY -c '
import json, sys
def records(path):
    try:
        return [json.loads(line) for line in open(path) if line.strip()]
    except FileNotFoundError:
        return []
want = {line.strip() for line in open(sys.argv[1]) if line.strip()}
done, quarantined = records(sys.argv[2]), records(sys.argv[3])
not_answers = ("the harness returned no answer", "validate_result raised")
wrong = [r for r in quarantined if r.get("status") == "invalid"
         and not (r.get("reason") or "").startswith(not_answers)]
used = {(r.get("endpoint") or "").split("//")[-1] for r in done + quarantined} & want
print(len(done), len(quarantined), len(wrong), len(used))
' $OUT/endpoints.txt $OUT/swarm_$h/results.jsonl $OUT/swarm_$h/quarantine.jsonl 2>/dev/null)"
    strict=0; [[ ${SWARM_STRICT:-0} == 1 ]] && strict=1
    verdict=PASS   # every task answered, wrong answers aside (all correct with SWARM_STRICT=1)
    if (( rc != 0 || ${ok:-0} + ${inv:-0} < NITEMS || (strict && ${ok:-0} < NITEMS) )) ||
       (( NITEMS >= NEP && ${used:-0} < NEP )); then
      verdict=FAIL; fails=$((fails + 1))   # 0 results fail too
    fi
    echo "toy swarm $h $verdict exit=$rc ok=$ok/$NITEMS quarantined=$bad (wrong answers: $inv)" \
         "endpoints used: ${used:-?}/$NEP" | tee -a $S
  done
fi

step "shutdown"
$AEGIS_ENV/bin/aegis shutdown --endpoints-file $OUT/endpoints.txt > $OUT/aegis_shutdown.log 2>&1
pkill -KILL -u $USER -f 'vllm serve|vllm.entrypoints|VLLM::' 2>/dev/null
if (( fails )); then step "JOB FAILED ($fails failed check(s))"; exit 1; fi
step "JOB DONE"
