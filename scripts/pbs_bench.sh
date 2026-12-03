#!/bin/zsh
#PBS -l select=1:ncpus=64
#PBS -l walltime=1:00:00
#PBS -l filesystems=home:flare
#PBS -q debug
#PBS -N ergo_bench
#PBS -j oe
# Non-interactive benchmark job (issue #12). Submit from the repo root:
#   qsub -A <project> -v VARIANTS="torch triton",PROFILE=1,TESTS=1 scripts/pbs_bench.sh
# VARIANTS: space-separated names from the case table below
# (torch | triton | triton_tp2 | graph | graph_small).
# TESTS=1 runs pytest first and drops "triton" if it fails. PROFILE=1 adds a
# torch-profiler window per variant. Each variant costs one model startup
# (~10.5 min). Results: logs/bench/<jobid>/.
REPO=${PBS_O_WORKDIR:-${0:A:h:h}}
cd $REPO
OUT=$REPO/logs/bench/${PBS_JOBID%%.*}
mkdir -p $OUT
VARIANTS=(${=VARIANTS:-torch})
if [[ ${TESTS:-0} == 1 ]]; then
  scripts/node.sh $OUT/tests.log -m pytest -q -rs tests
  if ! grep -q "### EXIT 0" $OUT/tests.log; then
    echo "tests failed; dropping the triton variant"; VARIANTS=(${VARIANTS:#triton})
  fi
fi
for v in $VARIANTS; do
  # variant -> ERGO_TRITON TP PP decode-graph-sizes ("-" = eager)
  case $v in
    torch)        C=(0 4 3 -);;
    triton)       C=(1 4 3 -);;
    triton_tp2)   C=(1 2 6 -);;
    graph)        C=(1 4 3 1,2,4,8,16,32);;
    graph_small)  C=(1 4 3 1,2,4,8);;
    *) echo "unknown variant $v"; exit 2;;
  esac
  PROF=()
  [[ ${PROFILE:-0} == 1 ]] && PROF=(--profile $OUT/profile_$v) && export ERGO_PROFILE_SCOPES=1
  G=(); [[ $C[4] != - ]] && G=(--graph-sizes $C[4])
  ERGO_TRITON=$C[1] ERGO_BENCH_TAG=$v VLLM_XPU_ENABLE_XPU_GRAPH=$([[ $C[4] != - ]] && echo 1 || echo 0) \
    scripts/node.sh $OUT/bench_$v.log scripts/bench.py --tp $C[2] --pp $C[3] $G \
      --out $OUT/bench_$v.json $PROF
  unset ERGO_PROFILE_SCOPES
done
echo "### JOB DONE"
