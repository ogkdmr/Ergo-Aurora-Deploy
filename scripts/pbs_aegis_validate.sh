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
# Steps: `aegis launch` in this allocation -> on EVERY endpoint, ExaForge `vllm_probe.py smoke`
# (plus, for Ergo, scripts/probe_api.py and `--expect-reasoning`) -> shutdown.
# KVCAP=1 adds a KV-capacity probe (KV_LEN, KV_CAP_LEVELS, KV_MAX_TOKENS) on the first endpoint.
# BENCH=1 then runs the agent workload, scripts/agent_bench.py (issues #15, #16), on the first endpoint, as
# pbs_serve_probe.sh's agent_bench variant does on one node: AGENT_LEVELS concurrent sessions (default
# "8 16 32 64"), AGENT_BUDGET s per level (540), workload seed AGENT_SEED (1), other flags in AGENT_ARGS.
# If it fails (its timeout included), the job exits 1 after the shutdown.
# For multi-node instances submit with -l select=<nodes>, e.g. the 2-node Ergo layout:
#   qsub -l select=2 -v AEGIS_CONFIG=$HOME/wt/aegis-ergo/configs/ergo_2node.yaml,KVCAP=1 ...
#   qsub -l select=2 -v AEGIS_CONFIG=$HOME/wt/aegis-ergo/configs/ergo_2node.yaml,BENCH=1 ...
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

step "aegis launch ($AEGIS_CONFIG)"
t0=$SECONDS
$AEGIS_ENV/bin/aegis launch --config $AEGIS_CONFIG --endpoints-file $OUT/endpoints.txt -v \
    > $OUT/aegis_launch.log 2>&1
rc=$?
echo "aegis launch exit=$rc after $((SECONDS - t0)) s" | tee -a $S
grep -h -E "Staging plan|tmpfs|RAM|Preflight|Staging|Linking|healthy|ready|Error|error" $OUT/aegis_launch.log \
    | cut -c1-200 | head -30 >> $S
if [[ $rc != 0 || ! -s $OUT/endpoints.txt ]]; then
  echo "no healthy endpoint; see aegis_launch.log and the run dir logs" | tee -a $S
  exit 1
fi
SERVED=${SERVED:-ergo}
echo "endpoints: $(wc -l < $OUT/endpoints.txt) ($(paste -sd' ' $OUT/endpoints.txt))" | tee -a $S
fails=0
while read -r EP; do
  [[ -z $EP ]] && continue
  tag=${EP//[:\/]/_}
  if [[ $SERVED == ergo ]]; then
    step "probe_api $EP"
    $PY $REPO/scripts/probe_api.py http://$EP --out $OUT/probe_api_$tag.json > $OUT/probe_api_$tag.log 2>&1 || fails=$((fails+1))
    grep -E "^(PASS|FAIL)" $OUT/probe_api_$tag.log | cut -c1-150 >> $S
    SMOKE=(--expect-reasoning)
  else
    SMOKE=()
  fi
  step "ExaForge vllm_probe smoke $EP ($SERVED ${SMOKE[*]})"
  $PY $EXAFORGE/scripts/vllm_probe.py smoke http://$EP $SERVED $SMOKE > $OUT/exaforge_smoke_$tag.log 2>&1 || fails=$((fails+1))
  echo "exit $?" >> $S; tail -6 $OUT/exaforge_smoke_$tag.log >> $S
done < $OUT/endpoints.txt
echo "probe failures: $fails" | tee -a $S

if [[ ${KVCAP:-0} == 1 ]]; then   # KV capacity on the first endpoint (issues #7, #16, #17)
  EP=$(head -1 $OUT/endpoints.txt)
  step "kv_probe capacity ${KV_LEN:-60000} tokens x ${KV_CAP_LEVELS:-16} on $EP"
  timeout 1500 $PY $REPO/scripts/kv_probe.py http://$EP --len ${KV_LEN:-60000} \
      --levels ${KV_CAP_LEVELS:-16} --max-tokens ${KV_MAX_TOKENS:-2048} \
      --out $OUT/kv_cap.jsonl > $OUT/kv_cap.log 2>&1
  echo "exit $? $(cut -c1-260 $OUT/kv_cap.jsonl 2>/dev/null)" | tee -a $S
  grep -h -E "GPU KV cache size|Maximum concurrency" $OUT/logs/*.out $OUT/logs/*.err 2>/dev/null \
      | sed 's/^.*\] //' | sort -u | head -4 >> $S
fi

if [[ ${BENCH:-0} == 1 ]]; then   # the agent workload on the first endpoint (issues #15, #16)
  EP=$(head -1 $OUT/endpoints.txt)
  levels=${${AGENT_LEVELS:-8 16 32 64}// /,}; budget=${AGENT_BUDGET:-540}
  nlev=(${(s:,:)levels})   # an array: ${#...} of a one-element split counts its characters
  step "agent_bench on $EP: sessions $levels, $budget s per level${AGENT_ARGS:+, $AGENT_ARGS}"
  # agent_bench.py stops each level at its budget; this bound (plus settling and the JIT warmup) only catches a hang
  timeout $(( ${#nlev} * (budget + 90) + 300 )) $PY $REPO/scripts/agent_bench.py http://$EP \
      --model $SERVED --levels $levels --budget $budget --seed ${AGENT_SEED:-1} ${=AGENT_ARGS} \
      --out $OUT/agent_bench.jsonl > $OUT/agent_bench.log 2>&1
  bench_rc=$?
  echo "agent_bench exit $bench_rc" | tee -a $S
  sed -n '/^sessions  turns/,/^$/p; /^sessions  context/,/^$/p; /^agent_bench:/p' $OUT/agent_bench.log \
      | cut -c1-200 >> $S
fi

step "shutdown"
$AEGIS_ENV/bin/aegis shutdown --endpoints-file $OUT/endpoints.txt > $OUT/aegis_shutdown.log 2>&1
pkill -KILL -u $USER -f 'vllm serve|vllm.entrypoints|VLLM::' 2>/dev/null
if (( bench_rc )); then   # kept through the shutdown: a failed benchmark fails the job
  step "JOB FAILED: agent_bench exit $bench_rc"
  exit 1
fi
step "JOB DONE"
