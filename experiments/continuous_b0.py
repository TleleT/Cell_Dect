"""单卡连续复现实验。只对本实验排队，不干预系统或其他用户的进程。"""
import csv
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

os.environ['B0_CONTINUOUS'] = '1'
from train_baseline_r18 import ROOT, NAME, RUN, now

CONTROL = ROOT/'runs/b0_continuous_control'
STATUS = CONTROL/'status.json'
# 这两个平台服务在本机长期驻留。其他计算进程一律等待。
SERVICES = {1212012, 1212180}


def status(stage, **info):
    msg = dict(time=now(), launcher=os.getpid(), stage=stage, **info)
    tmp = STATUS.with_suffix('.tmp')
    tmp.write_text(json.dumps(msg, ensure_ascii=False, indent=2))
    tmp.replace(STATUS)
    print(msg, flush=True)


def query(fields):
    raw = subprocess.check_output(['nvidia-smi', '--query-'+fields,
                                   '--format=csv,noheader,nounits'], text=True, timeout=15)
    return list(csv.reader(raw.splitlines(), skipinitialspace=True))


def eligible(free, utilization, processes):
    return (free >= 28000 and utilization <= 5 and
            all(pid in SERVICES and 0 <= used <= 1700 for pid,used in processes))


def wait_gpu():
    since = {}
    while True:
        try:
            gpus = query('gpu=index,uuid,memory.free,utilization.gpu')
            apps = query('compute-apps=gpu_uuid,pid,used_memory')
            available = {}
            samples = []
            for index, uuid, free, busy in gpus:
                processes = [(int(p),int(m)) for u,p,m in apps if u==uuid]
                if eligible(int(free),int(busy),processes):
                    available[uuid] = since.get(uuid,time.monotonic())
                samples.append(dict(index=index, free_mib=int(free), busy=int(busy),
                                    quiet_seconds=int(time.monotonic()-available.get(uuid,time.monotonic()))))
            since = available
            status('等待显卡',samples=samples)
            for index,uuid,free,busy in sorted(gpus,key=lambda x:-int(x[2])):
                if uuid in since and time.monotonic()-since[uuid]>=120:
                    return index,uuid
        except (ValueError,subprocess.SubprocessError) as exc:
            status('采样异常，重新观察',error=str(exc))
            since.clear()
        time.sleep(10)


def main():
    os.chdir(ROOT)
    CONTROL.mkdir(exist_ok=True,parents=True)
    lock = (CONTROL/'queue.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for p in (RUN, ROOT/'runs/audit'/NAME, ROOT/'runs/audit'/(NAME+'_smoke20')):
        if p.exists():
            raise FileExistsError(p)
    if os.environ.get('B0_START_GPU1') == '1':
        index,uuid,free = next(g for g in query('gpu=index,uuid,memory.free') if g[0]=='1')
        if int(free)<12288:
            raise RuntimeError('GPU 1 启动时不足 12 GiB')
        status('按用户指令直接启动',gpu=index,free_mib=int(free))
    else:
        index,uuid = wait_gpu()
    os.environ.update(CUDA_VISIBLE_DEVICES=uuid,B0_MEMORY_FRACTION='0.25')
    log = CONTROL/'train.log'
    with log.open('x') as f:
        child = subprocess.Popen([sys.executable,'-u','experiments/train_baseline_r18.py'],
                                 stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT)
        status('训练',gpu=index,pid=child.pid,log=str(log))
        code = child.wait()
    if code or not (RUN/'success.json').is_file():
        status('未连续完成，保留现场，不续训或诊断',code=code)
        sys.exit(1)
    status('连续训练成功，开始验证集诊断',pid=child.pid)
    with (CONTROL/'finish.log').open('x') as f:
        code = subprocess.call([sys.executable,'-u','experiments/finish_b0.py'],
                               stdout=f,stderr=subprocess.STDOUT)
    status('诊断成功' if not code else '训练成功，诊断待复核',code=code)
    sys.exit(code)


if __name__=='__main__':
    main()
