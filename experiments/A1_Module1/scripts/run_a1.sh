#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
t=runs/train/A1_R18_SDUQS_Prototype/logs
mkdir -p "$t"
exec 8>"$t/lock"
flock -n 8
echo $$ >"$t/pid"
trap 'echo "$(date -Is) exit=$?" >>"$t/state"' EXIT
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
stage(){
 local logfile="$t/$1_${2:-main}.log"
 while true; do
   gpu=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | tr -d ',' | sort -nrk2 | awk '$2>=8500{print $1;exit}')
   if [[ -z "$gpu" ]];then sleep 30;continue;fi
   echo "$(date -Is) $* GPU $gpu" >> "$t/state"
   if CUDA_VISIBLE_DEVICES="$gpu" /data/txl/envs/celldect/bin/python -u -W ignore "experiments/A1_Module1/scripts/$1.py" "${@:2}" >"$logfile" 2>&1; then break;fi
   tail -12 "$logfile"
   grep -qi 'out of memory' "$logfile" || return 1
   mv "$logfile" "$logfile.$(date +%s)"
   export STREAM=1
   sleep 20
 done
}
if [[ ${1:-} != continue ]]; then stage extract_supervision; fi
if [[ ${1:-} == extract ]]; then exit 0; fi
stage train_sduqs
stage evaluate_sduqs
stage report
echo "$(date -Is) success" >> "$t/state"
