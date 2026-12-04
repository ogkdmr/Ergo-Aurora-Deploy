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
# -> shutdown. The job exits 1 if any probe or check fails.
# KVCAP=1 adds a KV-capacity probe (KV_LEN, KV_CAP_LEVELS, KV_MAX_TOKENS) on the first endpoint.
# For multi-node instances submit with -l select=<nodes>, e.g. the 2-node Ergo layout:
#   qsub -l select=2 -v AEGIS_CONFIG=$HOME/wt/aegis-ergo/configs/ergo_2node.yaml,KVCAP=1 ...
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
echo "endpoints: $NEP (${EPS[*]})" | tee -a $S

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
fails=0
for EP in $EPS; do
  tag=${EP//[:\/]/_}
  cat $OUT/probe_$tag.sum >> $S
  f=$(cat $OUT/probe_$tag.rc 2>/dev/null); fails=$((fails + ${f:-1}))   # no .rc: count it failed
done
echo "probe failures: $fails" | tee -a $S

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

step "shutdown"
$AEGIS_ENV/bin/aegis shutdown --endpoints-file $OUT/endpoints.txt > $OUT/aegis_shutdown.log 2>&1
pkill -KILL -u $USER -f 'vllm serve|vllm.entrypoints|VLLM::' 2>/dev/null
if (( fails )); then step "JOB FAILED ($fails failed check(s))"; exit 1; fi
step "JOB DONE"
