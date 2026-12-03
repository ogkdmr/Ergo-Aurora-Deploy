#!/bin/zsh
#PBS -l select=1:ncpus=64
#PBS -l walltime=1:00:00
#PBS -l filesystems=home:flare
#PBS -q debug
#PBS -N ergo_run
#PBS -j oe
# Run one entry point unattended on a compute node. Submit from the repo root:
#   qsub -A <project> -v CMD="scripts/run_ergo.py --max-tokens 1024",TESTS=1 scripts/pbs_run.sh
# TESTS=1 runs pytest first and aborts if it fails. Logs: logs/run/<jobid>/.
REPO=${PBS_O_WORKDIR:-${0:A:h:h}}
cd $REPO
OUT=$REPO/logs/run/${PBS_JOBID%%.*}
mkdir -p $OUT
if [[ ${TESTS:-0} == 1 ]]; then
  scripts/node.sh $OUT/tests.log -m pytest -q -rs tests
  grep -q "### EXIT 0" $OUT/tests.log || { echo "tests failed"; exit 1; }
fi
scripts/node.sh $OUT/run.log ${=CMD:-scripts/run_ergo.py}
echo "### JOB DONE"
