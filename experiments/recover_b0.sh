set -eu
cd "$(dirname "$0")/.."
c=runs/b0_control
d=runs/train/pannuke_rtdetr_r18_b0
exec 9>"$c/retry.lock"
flock -n 9
export CUDA_VISIBLE_DEVICES=$(nvidia-smi -i 1 --query-gpu=uuid --format=csv,noheader) B0_MEMORY_FRACTION=0.25
py=/data/txl/envs/celldect/bin/python
stalls=0
while [ ! -e "$d/success.json" ]; do
 read p f < "$c/current"
 if kill -0 "$p" 2>/dev/null; then exit 1; fi
 tail -c 1500 "$f"|grep -q 'torch.OutOfMemoryError: CUDA out of memory' || exit 1
 lines=$(wc -l < "$d/results.csv")
 if [ "$stalls" -ge 2 ]; then
    while [ -n "$(nvidia-smi -i 1 --query-compute-apps=pid --format=csv,noheader)" ]; do sleep 60; done
 fi
 while [ "$(nvidia-smi -i 1 --query-gpu=memory.free --format=csv,noheader,nounits)" -lt 10000 ]; do sleep 2; done
 f="$c/resume_$(date +%Y%m%d_%H%M%S).log"
 "$py" -u experiments/train_baseline_r18.py --resume >"$f" 2>&1 </dev/null &
 p=$!
 echo "$p $f" | tee "$c/current"
 if wait "$p"; then break; fi
 if [ "$(wc -l < "$d/results.csv")" -le "$lines" ]; then stalls=$((stalls+1)); else stalls=0; fi
 sleep 120
done
test -f "$d/success.json"
echo $$ > "$c/finish.pid"
exec "$py" -u experiments/finish_b0.py >>"$c/finish.log" 2>&1
