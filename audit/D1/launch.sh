#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
py=/data/txl/envs/celldect/bin/python
r=runs/audit/D1
mkdir -p "$r"/{continuous,previous,logs,comparison}
exec 9>"$r/logs/lock"
flock -n 9
echo $$ > "$r/logs/pid"
trap 'echo "exit=$? $(date -Is)" >> "$r/logs/state"' EXIT
device=${DEVICE:-cpu}
parts=${PARTS:-6}
if [[ $device == cpu ]];then export CUDA_VISIBLE_DEVICES="";else parts=1;fi
for model in continuous previous; do
  echo "$model $(date -Is)" >> "$r/logs/state"
  opts=(--device "$device" --model "$model")
  "$py" -u -W ignore audit/D1/run_d1.py "${opts[@]}" --debug 8
  pids=()
  for ((i=0;i<parts;i++));do
    "$py" -u -W ignore audit/D1/run_d1.py "${opts[@]}" --parts "$parts" --shard "$i" > "$r/logs/${model}_$i.log" 2>&1 &
    pids+=($!)
  done
  rc=0
  for p in "${pids[@]}";do wait "$p" || rc=1;done
  [[ $rc == 0 ]] || exit 1
  echo "$model extracted $(date -Is)" >> "$r/logs/state"
done
