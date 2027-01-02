#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
py=/data/txl/envs/celldect/bin/python
r=runs/audit/D1
l=$r/logs
exec 8>"$l/post.lock"
flock -n 8
echo $$ > "$l/post.pid"
trap 'echo "post exit=$? $(date -Is)" >> "$l/state"' EXIT
for m in continuous previous;do
  until grep -q "^$m extracted" "$l/state"; do
    kill -0 "$(cat "$l/pid")" || exit 1
    sleep 15
  done
  dir=$r/$m/tables
  mkdir -p "$dir"
  echo "$m tables $(date -Is)" >> "$l/state"
  pids=()
  for phase in coverage ap scores cross; do
    if [[ $phase == cross ]];then
      "$py" -W ignore -u audit/D1/crosscheck.py "$m" >"$l/${m}_cross.log" 2>&1 &
    elif [[ ! -f $dir/$phase.json ]];then
      "$py" -W ignore -u audit/D1/analyze.py --model "$m" --stage "$phase" > "$l/${m}_$phase.log" 2>&1 &
    else continue;fi
    pids+=($!)
  done
  rc=0
  for p in "${pids[@]}";do wait "$p" || rc=1;done
  [[ $rc == 0 ]] || exit 1
  "$py" -W ignore -u audit/D1/analyze.py --model "$m" --stage control
  echo "$m complete $(date -Is)" >> "$l/state"
done
for m in continuous previous;do
  "$py" -W ignore -u audit/D1/speed.py "$m"
done
"$py" -W ignore -u audit/D1/publish.py
