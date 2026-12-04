#!/bin/zsh
#PBS -l select=1:ncpus=64
#PBS -l walltime=1:00:00
#PBS -l filesystems=home:flare
#PBS -q debug
#PBS -N ergo_aegis
#PBS -j oe
# Validate launching Ergo through Aegis (MPI-broadcast staging, then vllm serve), unattended.
# Submit from the repo root:
#   qsub -A <project> [-v AEGIS_ENV=<env>,AEGIS_CONFIG=<yaml>,EXAFORGE=<repo>] scripts/pbs_aegis_validate.sh
# Steps: `aegis launch` in this allocation -> scripts/probe_api.py and ExaForge
# `vllm_probe.py smoke --expect-reasoning` against the endpoint -> shutdown.
# Results: logs/aegis/<jobid>/ (summary.txt first).
REPO=${PBS_O_WORKDIR:-${0:A:h:h}}
OUT=$REPO/logs/aegis/${PBS_JOBID%%.*}
mkdir -p $OUT && cd $OUT
S=$OUT/summary.txt
AEGIS_ENV=${AEGIS_ENV:-$HOME/.conda/envs/aegis-ergo}
AEGIS_CONFIG=${AEGIS_CONFIG:-$HOME/wt/aegis-ergo/configs/ergo.yaml}
EXAFORGE=${EXAFORGE:-$HOME/wt/exaforge-ergo}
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
EP=$(head -1 $OUT/endpoints.txt)
echo "endpoint $EP" | tee -a $S

step "probe_api"
$PY $REPO/scripts/probe_api.py http://$EP --out $OUT/probe_api.json > $OUT/probe_api.log 2>&1
grep -E "^(PASS|FAIL)" $OUT/probe_api.log | cut -c1-150 >> $S

step "ExaForge vllm_probe smoke --expect-reasoning"
$PY $EXAFORGE/scripts/vllm_probe.py smoke http://$EP ergo --expect-reasoning > $OUT/exaforge_smoke.log 2>&1
echo "exit $?" >> $S; tail -8 $OUT/exaforge_smoke.log >> $S

step "shutdown"
$AEGIS_ENV/bin/aegis shutdown --endpoints-file $OUT/endpoints.txt > $OUT/aegis_shutdown.log 2>&1
pkill -KILL -u $USER -f 'vllm serve|vllm.entrypoints|VLLM::' 2>/dev/null
step "JOB DONE"
